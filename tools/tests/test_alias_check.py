#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Test of the aliasing check's configuration enumeration (oracle/alias/alias_check.py).

1. Synthetic operand descriptors: whole-operand VGPR aliases (equal counts and register files)
   and their exclusions (inputs only, unequal counts, file against a fixed operand, never
   accessed), the two VGPRs of a multi-VGPR output with and without a documented ascending
   order, two VGPR outputs, scalar outputs with the "d, exec, scc" sequence, with "SCC ...
   written after d" or without an order and of unequal sizes, element arrays, struct inputs,
   status storage, and scalar-in-VGPR overlaps only where write_order or the contract documents
   them; an unparsed write_order quote is reported.
2. The inventory: every write_order quote parses; every pointer-operand pair of every entry is
   allowed or excluded exactly once (plus one configuration per multi-VGPR output); configuration
   operands have the kinds their class needs; spot checks of documented orders
   (rj_arith_v_add_co_u32_w32 carry after D, rj_arith_s_and_saveexec_b64 exec after d,
   rj_arith_v_div_fixup_f64_w32 D[1] last) and of undocumented ones.
3. Call selection: distinct plan indexes, one mode-0 default call per EXEC pattern first, and
   DPP8, DPP16 and control-bit calls for an entry that accepts them.
4. classification.json: every mismatch item and modelled item names allowed configurations;
   every modelled configuration can be recorded (two whole VGPR operands) and its entries have
   an aliased mirror in RjArithTest/AliasRules.lean.
5. Usage errors and a missing RJ/BUILD exit 2; with --harness PATH (the built
   build/oracle/alias/alias_check), malformed plans (including R lines) make the harness exit 2,
   and an R line makes it print one record per CPU level for every call.

Fails closed: every failed check is printed and the test exits 2.
Usage: test_alias_check.py [--harness PATH]   (from anywhere)
"""
import argparse
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    'alias_check', os.path.join(ROOT, 'oracle', 'alias', 'alias_check.py'))
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)

FAILURES = []


def check(cond, what):
    if not cond:
        FAILURES.append(what)


def op(name, kind, shape='S_RAW', size=0, bound=-1, e0=1):
    return (name, kind, shape, size, bound, e0)


def summary(ops, quotes=(), contract=''):
    """({id: (class, last)}, {pair: reason}, unparsed) of enumerate_configs."""
    cs, xs, unparsed = ac.enumerate_configs(ops, list(quotes), contract)
    return ({c['id']: (c['class'], c['last']) for c in cs}, {x['pair']: x['reason'] for x in xs},
            unparsed)


def synthetic():
    VALU = [op('exec_mask', 'K_EXEC'), op('d', 'K_VOUT'), op('a', 'K_VIN'), op('b', 'K_VIN')]
    c, x, u = summary(VALU)
    check(c == {'d=a': ('vv', '-'), 'd=b': ('vv', '-')}, f'VALU configs {c}')
    check(x == {'a=b': ac.R_INPUTS}, f'VALU excluded {x}')
    check(u == [], f'VALU unparsed {u}')

    F64 = [op('d', 'K_VOUT', e0=2), op('a', 'K_VIN', e0=2), op('b', 'K_VIN', e0=1)]
    c, x, _ = summary(F64)
    check(c == {'d=a': ('vv', '-'), 'd[0]=d[1]': ('vs', '?'), 'd[0]=b[0]': ('vu', '-'),
                'd[1]=b[0]': ('vu', '-')}, f'F64 configs {c}')
    check(x == {'a=b': ac.R_INPUTS}, f'F64 excluded {x}')
    cs, _, _ = ac.enumerate_configs(F64, [], '')
    check({(c['id'], c['sx'], c['sy']) for c in cs if c['class'] == 'vu'} ==
          {('d[0]=b[0]', 0, 0), ('d[1]=b[0]', 1, 0)}, f'F64 offsets {cs}')
    MFMA = [op('d', 'K_VOUT', e0=4), op('a', 'K_VIN', e0=8)]
    c, _, _ = summary(MFMA)
    check(c.get('d[0]=a[0]') == ('vu', '-') and c.get('d[0]=a[4]') == ('vu', '-'),
          f'shorter output {c}')
    c, _, u = summary(F64, ['FP64 writes D[0] before D[1], so D[1] wins if both destination '
                            'pointers alias.'])
    check(c['d[0]=d[1]'] == ('vs', 'y') and u == [], f'F64 documented {c} {u}')

    CARRY = [op('d', 'K_VOUT'), op('carry', 'K_SOUT', 'S_SCALAR', 4), op('a', 'K_VIN'),
             op('b', 'K_VIN')]
    q = ('The scalar output must always be writable and is written after VGPR D; zero EXEC '
         'permits null VGPR pointers.')
    c, x, u = summary(CARRY, [q])
    check(c.get('carry@d') == ('sv', 'x') and c.get('carry@a') == ('sx', '-') and u == [],
          f'carry configs {c} {u}')
    check(x == {'a=b': ac.R_INPUTS}, f'carry excluded {x}')
    c, x, _ = summary(CARRY)
    check(c.get('carry@d') == ('sx', '?') and c.get('carry@b') == ('sx', '-'),
          f'carry undocumented {c}')
    c, _, _ = summary(CARRY, ['The scalar output is stored after all VGPR reads/writes; zero EXEC '
                              'permits null VGPR pointers but still writes carry=0.'])
    check(c.get('carry@d') == ('sv', 'x') and c.get('carry@a') == ('sv', '-') and
          c.get('carry@b') == ('sv', '-'), f'carry after all {c}')

    CMP = [op('d', 'K_SOUT', 'S_SCALAR', 8), op('a', 'K_VIN'), op('b', 'K_VIN'),
           op('trapsts', 'K_STATUS', 'S_SCALAR', 4)]
    c, x, _ = summary(CMP, contract='Inactive bits are zero; d must always be writable and may '
                      'alias any input word.')
    check(c == {'d@a': ('sv', '-'), 'd@b': ('sv', '-')}, f'compare configs {c}')
    check(x.get('d=trapsts') == ac.R_STATUS and x.get('trapsts=a') == ac.R_STATUS_VGPR,
          f'compare excluded {x}')
    c, _, _ = summary(CMP)
    check(c == {'d@a': ('sx', '-'), 'd@b': ('sx', '-')}, f'compare undocumented {c}')
    c, _, _ = summary(CMP, contract='Numeric masks complete before output stores; D or TRAPSTS '
                      'may overlap sources.')
    check(set(c) == {'d@a', 'd@b', 'trapsts@a', 'trapsts@b'}, f'TRAPSTS overlap {c}')

    RCP = [op('d', 'K_VOUT'), op('a', 'K_VIN'), op('trapsts', 'K_STATUS', 'S_SCALAR', 4)]
    c, _, _ = summary(RCP, contract='this instruction also permits it to alias any operand word')
    check(c.get('trapsts@d') == ('sv', 'x') and c.get('trapsts@a') == ('sv', '-'), f'rcp {c}')

    SEQ = [op('d', 'K_SOUT', 'S_SCALAR', 8), op('a', 'K_SIN', size=8),
           op('exec', 'K_SOUT', 'S_SCALAR', 8), op('scc', 'K_SOUT', 'S_SCALAR', 4)]
    c, x, u = summary(SEQ, ['Writes occur in order d, exec, scc; outputs may alias and later '
                            'writes win.'])
    check(c == {'d=exec': ('ss', 'y')} and u == [], f'sequence configs {c} {u}')
    check(x.get('d=scc', '').startswith(ac.R_SIZE) and x.get('exec=scc', '').startswith(ac.R_SIZE),
          f'sequence excluded {x}')
    SCC = [op('d', 'K_SOUT', 'S_SCALAR', 4), op('a', 'K_SIN', size=4),
           op('scc', 'K_SOUT', 'S_SCALAR', 4)]
    c, _, _ = summary(SCC)
    check(c == {'d=scc': ('ss', '?')}, f'scc configs {c}')
    c, _, u = summary(SCC, ['SCC outputs contain 0 or 1 and are written after d; if they alias, '
                            'SCC wins.'])
    check(c == {'d=scc': ('ss', 'y')} and u == [], f'scc after d configs {c} {u}')

    FILES = [op('d', 'K_VOUT', bound=2, e0=16), op('a', 'K_VIN', bound=3, e0=31),
             op('d_count', 'K_SIN', size=4), op('a_count', 'K_SIN', size=4)]
    c, _, _ = summary(FILES)
    check(c == {'d=a': ('vv', '-'), 'd[0]=d[1]': ('vs', '?')}, f'files {c}')
    MOVRELS = [op('d', 'K_VOUT'), op('a', 'K_VIN', bound=2, e0=31), op('a_count', 'K_SIN', size=4)]
    c, x, _ = summary(MOVRELS)
    check(c == {} and x.get('d=a') == ac.R_FILE, f'file against fixed {c} {x}')
    UNUSED = [op('d', 'K_VOUT', e0=0), op('a', 'K_VOUT', e0=0), op('b', 'K_VIN', e0=1)]
    c, x, _ = summary(UNUSED)
    check(c == {} and x.get('d=a') == ac.R_UNUSED and x.get('d=b') == ac.R_UNUSED,
          f'unused {c} {x}')
    SWAP = [op('d', 'K_VOUT'), op('a', 'K_VOUT')]
    c, _, _ = summary(SWAP)
    check(c == {'d=a': ('vo', '?')}, f'swap {c}')

    PERM = [op('d', 'K_SOUT', 'S_ARRAY', 4, e0=32), op('a', 'K_PIN', 'S_U32ARR', 4, e0=32),
            op('selector', 'K_SIN', size=4)]
    c, _, _ = summary(PERM)
    check(c == {'d=a': ('ea', '-')}, f'arrays {c}')
    MOVRELS_S = [op('d', 'K_SOUT', 'S_SCALAR', 4), op('a', 'K_PIN', 'S_U32ARR', 4, bound=2, e0=31),
                 op('a_count', 'K_SIN', size=4)]
    c, x, _ = summary(MOVRELS_S)
    check(c == {} and x.get('d=a') == ac.R_SUBRANGE, f'scalar against array {c} {x}')
    GRAD = [op('d', 'K_VOUT', e0=4), op('g', 'K_PIN', 'S_GRAD'), op('l', 'K_PIN', 'S_LODCTL')]
    c, x, _ = summary(GRAD)
    check(x.get('d=g') == ac.R_STRUCT and x.get('g=l') == ac.R_INPUTS and
          c == {'d[0]=d[1]': ('vs', '?')}, f'struct {c} {x}')

    _, _, u = summary(VALU, ['Some new statement about stores.'])
    check(u == ['Some new statement about stores.'], f'unparsed quote not reported: {u}')


def inventory():
    try:
        infos, configs, excluded = ac.load()
    except ac.Error as e:
        check(False, f'inventory: {e}')
        return
    check(len(infos) == len(configs) and infos, 'inventory: entries')
    classes = set()
    for info in infos:
        ops = info.ops
        ptr = [i for i, o in enumerate(ops) if o[1] in ac.PTR_KINDS]
        pairs = {}
        for c in configs[info.name]:
            classes.add(c['class'])
            X, Y = ops[c['x']], ops[c['y']]
            ok = {'vv': X[1] == 'K_VOUT' and Y[1] == 'K_VIN' and c['last'] == '-' and
                  c['sx'] == c['sy'] == 0 and (X[5] == Y[5] or (X[4] >= 0 and Y[4] >= 0)),
                  'vo': X[1] == Y[1] == 'K_VOUT' and c['x'] != c['y'],
                  'vu': X[1] == 'K_VOUT' and Y[1] in ac.VGPR_KINDS and X[5] != Y[5] and
                  min(X[5], Y[5]) > 0 and (c['sx'], c['sy']) in (
                      (0, 0), (X[5] - Y[5], 0) if X[5] > Y[5] else (0, Y[5] - X[5])),
                  'vs': c['x'] == c['y'] and X[1] == 'K_VOUT' and (c['sx'], c['sy']) == (0, 1),
                  'ss': X[1] == Y[1] == 'K_SOUT' and X[2] == Y[2] == 'S_SCALAR' and X[3] == Y[3],
                  'ea': X[1] == 'K_SOUT' and X[2] == 'S_ARRAY' and Y[2] in ('S_ARRAY', 'S_U32ARR'),
                  'sv': X[1] in ('K_SOUT', 'K_STATUS') and Y[1] in ac.VGPR_KINDS and
                  X[2] == 'S_SCALAR' and c['kind'] == 'S',
                  'sx': X[1] == 'K_SOUT' and Y[1] in ac.VGPR_KINDS and X[2] == 'S_SCALAR' and
                  c['kind'] == 'S' and c['last'] == ('-' if Y[1] == 'K_VIN' else '?'),
                  }.get(c['class'], False)
            check(ok, f'{info.name}: configuration {c}')
            if c['class'] != 'vs':
                key = frozenset((c['x'], c['y']))
                check(key not in pairs or c['class'] == 'vu', f'{info.name}: pair {c["id"]} twice')
                pairs[key] = c['id']
        names = {o[0]: i for i, o in enumerate(ops)}
        for x in excluded[info.name]:
            a, b = x['pair'].split('=')
            key = frozenset((names[a], names[b]))
            check(key not in pairs, f'{info.name}: pair {x["pair"]} allowed and excluded')
            pairs[key] = x['pair']
        want = {frozenset(p) for p in itertools.combinations(ptr, 2)}
        check(set(pairs) == want, f'{info.name}: pairs {sorted(map(sorted, set(pairs) ^ want))}')
        multi = sum(1 for o in ops if o[1] == 'K_VOUT' and (o[5] >= 2 or o[4] >= 0))
        check(sum(c['class'] == 'vs' for c in configs[info.name]) == multi,
              f'{info.name}: multi-VGPR outputs')
    check(classes == set(ac.CLASSES), f'inventory: classes {sorted(classes)}')

    def cfg(entry):
        return {c['id']: (c['class'], c['last']) for c in configs.get(entry, [])}
    spots = {
        'rj_arith_v_add_co_u32_w32': {'carry@d': ('sv', 'x'), 'd=a': ('vv', '-'),
                                      'd=b': ('vv', '-'), 'carry@a': ('sx', '-'),
                                      'carry@b': ('sx', '-')},
        'rj_arith_v_cmp_eq_f16_w32': {'d@a': ('sv', '-'), 'd@b': ('sv', '-')},
        'rj_arith_v_ldexp_f64_w32': {'d=a': ('vv', '-'), 'd[0]=d[1]': ('vs', '?'),
                                     'd[0]=b[0]': ('vu', '-'), 'd[1]=b[0]': ('vu', '-')},
        'rj_arith_s_and_saveexec_b64': {'d=exec': ('ss', 'y')},
        'rj_arith_s_and_saveexec_b32': {'d=exec': ('ss', 'y'), 'd=scc': ('ss', 'y'),
                                        'exec=scc': ('ss', 'y')},
        'rj_arith_v_div_fixup_f64_w32': {'d=a': ('vv', '-'), 'd=b': ('vv', '-'),
                                         'd=c': ('vv', '-'), 'd[0]=d[1]': ('vs', 'y')},
        'rj_arith_v_mad_co_u64_u32_w32': {'carry@d': ('sv', 'x'), 'd=c': ('vv', '-'),
                                          'd[0]=d[1]': ('vs', 'y'), 'd[0]=a[0]': ('vu', '-'),
                                          'd[1]=a[0]': ('vu', '-'), 'd[0]=b[0]': ('vu', '-'),
                                          'd[1]=b[0]': ('vu', '-'), 'carry@a': ('sx', '-'),
                                          'carry@b': ('sx', '-'), 'carry@c': ('sx', '-')},
        'rj_arith_v_swap_b32_w32': {'d=a': ('vo', '?')},
        'rj_arith_s_add_u32': {'d=scc': ('ss', 'y')},
        'rj_arith_v_perm_b32_uniform_w32': {'d=a': ('ea', '-'), 'd=b': ('ea', '-')},
    }
    for entry, want in spots.items():
        check(cfg(entry) == want, f'{entry}: {cfg(entry)}, want {want}')
    return infos


def selection(infos):
    info = next((i for i in infos or [] if i.name == 'rj_arith_v_add_co_u32_w32'), None)
    if not info:
        check(False, 'selection: rj_arith_v_add_co_u32_w32 missing')
        return
    plan = ac.gen_vectors.plan_entry(info, 400, ac.gen_vectors.entry_seed(info.name, 1))
    picks = ac.select_calls(info, plan, 32)
    check(len(picks) == 32 == len(set(picks)), f'selection: {picks}')
    cats = [plan[k][0] for k in picks]
    npats = len(ac.gen_vectors.exec_patterns(info.exec_bits))
    default = [k for k, c in enumerate(plan) if c[0] == 'default']
    check(set(default[:npats]) <= set(picks), 'selection: the first default calls')
    check(len({plan[k][3] for k in default[:npats]}) >= npats - 1, 'selection: EXEC patterns')
    for want in ('dpp8', 'dpp16', 'control_bit', 'dpp_control_bit', 'invalid', 'reserved'):
        check(want in cats, f'selection: no {want} call ({sorted(set(cats))})')
    check(ac.select_calls(info, plan, 3) == sorted(default[:3]), 'selection: small n')


def classification(infos):
    try:
        items, _notes, modelled = ac.load_classification()
    except ac.Error as e:
        check(False, f'classification: {e}')
        return
    _infos, configs, _excluded = ac.load()
    lean = open(os.path.join(ROOT, 'RjArithTest', 'AliasRules.lean')).read()
    kinds = {i.name: [o[1] for o in i.ops] for i in infos or []}
    for it in items + modelled:
        hits = [(e, c) for e, cs in configs.items() for c in cs
                if re.fullmatch(it['entries'], e) and c['id'] == it['config']]
        check(hits, f'classification: {it["title"]} names no allowed configuration')
        if it not in modelled:
            continue
        for e, c in hits:
            check(c['kind'] == 'W' and c['sx'] == 0 and c['sy'] == 0 and
                  all(kinds[e][k] in ac.VGPR_KINDS for k in (c['x'], c['y'])),
                  f'classification: {e} {c["id"]} cannot be recorded')
            check(f'("{e}",' in lean, f'classification: no aliased mirror for {e}')
    for m in modelled:
        check(not any(re.fullmatch(m['entries'], e) and m['config'] == it['config']
                      for it in items for e in configs if re.fullmatch(it['entries'], e)),
              f'classification: {m["title"]} is also a mismatch item')


def cli(harness):
    script = os.path.join(ROOT, 'oracle', 'alias', 'alias_check.py')
    env = {k: v for k, v in os.environ.items() if k not in ('RJ', 'BUILD')}
    for args, needle in ((['--calls', '0'], '--calls'), (['--entries', '('], '--entries'),
                         (['--entries', '^no_such_entry$'], 'no entry selected'),
                         (['--entries', '^rj_arith_s_add_u32$'], 'set RJ and BUILD')):
        p = subprocess.run([sys.executable, '-I', script] + args, capture_output=True, text=True,
                           env=env)
        check(p.returncode == 2 and needle in p.stderr, f'cli {args}: {p.returncode} {p.stderr}')
    if not harness:
        return
    for plan in ('A d=scc W 0 3 0 0 y\n',  # before an entry
                 'X 1\n',
                 'E 0 not_the_name 5\n',
                 'C 0 3 0 0 0\n'):
        p = subprocess.run([harness], input=plan, capture_output=True, text=True)
        check(p.returncode == 2, f'harness accepted {plan!r}: {p.returncode}')
    # R lines on a real entry: rj_arith_v_swap_b16_w32, configuration d=a, one call.
    infos, configs, _excluded = ac.load('^rj_arith_v_swap_b16_w32$')
    seed, budget = ac.plan_params()
    block = ac.plan_block(infos[0], configs[infos[0].name], 1, seed, budget).splitlines()
    head, calls = block[:2], block[2:]
    check(head[1].startswith('A d=a W '), f'harness: unexpected plan {block}')
    for bad in ('R d=b', 'R d=a extra', 'R'):
        plan = '\n'.join(head + [bad] + calls) + '\n'
        p = subprocess.run([harness], input=plan, capture_output=True, text=True)
        check(p.returncode == 2, f'harness accepted {bad!r}: {p.returncode}')
    plan = '\n'.join(head + ['R d=a', 'R d=a'] + calls) + '\n'
    p = subprocess.run([harness], input=plan, capture_output=True, text=True)
    check(p.returncode == 2, f'harness accepted a repeated R line: {p.returncode}')
    plan = '\n'.join(head + ['R d=a'] + calls) + '\n'
    p = subprocess.run([harness], input=plan, capture_output=True, text=True)
    recs = [json.loads(x[8:]) for x in p.stdout.splitlines() if x.startswith('#record ')]
    levels = sorted(int(r['flags'], 16) & 0xf for r in recs)
    check(p.returncode == 0 and levels and levels == list(range(len(levels))) and
          all(len(r['before']) == len(r['after']) == 32 and r['config'] == 'd=a' for r in recs),
          f'harness: records {p.returncode} {levels} {p.stderr[-500:]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--harness', help='the built alias_check harness, for its plan validation')
    args = ap.parse_args()
    synthetic()
    infos = inventory()
    selection(infos)
    classification(infos)
    cli(args.harness)
    for f in FAILURES:
        print(f'test_alias_check: FAIL {f}', file=sys.stderr)
    if FAILURES:
        return 2
    print('test_alias_check: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
