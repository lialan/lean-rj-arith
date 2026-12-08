#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Aliasing check: the pinned library with operands sharing storage against the functional model.

The C contract (rj_arith_common.h:97-98) allows whole-VGPR aliases, forbids partial overlap of
distinct VGPRs and reads sources before writing destinations; instruction contracts define the
write order when outputs alias. The Lean model is purely functional (docs/SPEC.md section 3,
Aliasing), and the Lean mirrors match the separate-storage reference R(e, m) on every committed
vector, so it suffices to show, per entry and allowed configuration, that the library's aliased
result equals the prediction made from a separate-storage call of the same inputs:
  - an output aliased to an input ends holding that output's value (inactive and DPP-preserved
    lanes keep the old destination value, which is the aliased input's value: the
    separate-storage call starts the output from the input's contents);
  - two aliased outputs end holding the value of the one written last, in the write order the
    inventory documents (semantic_mapping write_order); with no documented order both orders are
    predicted and either is accepted, and the run records which one held.
oracle/alias/alias_check.cpp runs the calls (docs there).

Configurations (enumerate_configs; --list-configs prints every pair with its reason). For each
pair of pointer operands of an entry (descriptors of tools/record_tests/gen_wrappers.py, extents
of M8, maximized over modes) and each output of two or more VGPRs:
  vv  VGPR output x VGPR input of equal VGPR count (or two register files bounded by counts):
      every slot shared; rj_arith_common.h:97
  vo  two VGPR outputs of equal count: every slot shared; order documented or not
  vs  VGPRs 0 and 1 of one multi-VGPR output; documented ascending stores (write_order) or not
  ss  two scalar outputs of one size; order from "Writes occur in order ..." or "SCC ... written
      after d", or undocumented
  ea  element-array output x element-array input or output of one element size and count
  sv  a scalar output or status word inside lane storage of VGPR 0 of a VGPR operand (a partial
      overlap of that VGPR), only where the inventory documents it: write_order puts the scalar
      after the VGPR outputs, or the entry contract lets it alias input words
Two extensions beyond whole-operand aliasing, reported separately:
  vu  VGPR operands of unequal counts (one an output): the shorter one on the first VGPRs of
      the longer, and on its last VGPRs (whole-VGPR aliases, rj_arith_common.h:97)
  sx  a scalar output inside VGPR 0 of a VGPR operand where the inventory documents nothing:
      the common contract forbids partial overlap only between distinct VGPRs and for status
      storage, and reads sources before writes; over a VGPR output the order is undocumented
Excluded: inputs only (never written); status storage (common.h:109-110) unless documented as
sv; unequal element sizes; a register file against a fixed operand, a scalar against an array
(sub-range aliases); struct inputs; operands that M8 never accessed.

Calls: per entry the oracle generator's plan (tools/gen_vectors.py plan_entry with the committed
manifest's seed and budget, so a call has the inputs of the vector of the same index) reduced to
--calls calls: the first default calls of mode 0 (one per EXEC pattern), then round robin over
dpp8, dpp16, dpp_control_bit, control_bit, control_combo, fp_field, fp_combo, invalid,
reserved, the other default calls (modes interleaved) and random. Every configuration of the
entry runs every selected call.

Classification (oracle/alias/classification.json): known mismatches, each with its class
(i: upstream writes a destination before reading an aliased source; ii: the inventory's write
order or reads_output is wrong or missing; iii: the functional prediction is wrong) and evidence.
Its observations (notes on undocumented orders, rendered in the report) do not affect the exit
status. A mismatch that no item matches fails the run, and so does an item whose (entry,
configuration) ran --calls 32 or more calls without a mismatch (a stale item; smaller runs may
miss the mismatching call).

Modelled configurations (classification.json `modelled`): configurations whose aliased result
needs an alias rule (the functional prediction does not hold) and that have a Lean aliased-call
mirror. The harness records every aliased call of those configurations at every CPU level of the
host (plan line R, `#record` lines; alias_check.cpp) and `lake exe check_alias_rules`
(RjArithTest/AliasRules.lean) evaluates the mirror on each: rc and the shared VGPR must match.
Their functional-prediction mismatches are expected and need no classification; a mirror
mismatch fails the run, and so does a modelled configuration without records. --smoke always
includes the modelled entries.

--smoke: a few entries per family (covering the family's configuration classes), --calls 12
unless given. --report FILE writes the status report (oracle/alias/status.md), --json FILE the
raw per-configuration results.

Exit: 0 when every mismatch is classified or modelled, every classification holds and every
modelled configuration matches its Lean mirror, 1 otherwise, 2 on errors (usage, unparsed
inventory write orders, build failure, crashed entries, missing results or records, a failing
`lake exe check_alias_rules`).

Usage: alias_check.py [--entries REGEX] [--family NAME] [--smoke] [--calls N] [--jobs N]
                      [--work DIR] [--report FILE] [--json FILE]
       alias_check.py --list-configs [--entries REGEX] [--family NAME]
Environment: RJ (emulation/rocjitsu of the pinned checkout), BUILD (pinned build directory).
"""
import argparse
import collections
import concurrent.futures
import itertools
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'record_tests'))
import gen_vectors  # noqa: E402  (plans, fills and the generated call adapters)

VGPR_KINDS = ('K_VIN', 'K_VOUT')
OUT_KINDS = ('K_VOUT', 'K_SOUT', 'K_STATUS')
PTR_KINDS = ('K_VIN', 'K_VOUT', 'K_SOUT', 'K_STATUS', 'K_PIN')
CLASSES = ('vv', 'vo', 'vs', 'ss', 'ea', 'sv', 'vu', 'sx')
EXTENSIONS = ('vu', 'sx')
CLASS_TEXT = {
    'vv': 'VGPR output x VGPR input, whole operands',
    'vo': 'VGPR output x VGPR output, whole operands',
    'vs': 'VGPRs 0 and 1 of one output',
    'ss': 'scalar output x scalar output',
    'ea': 'element-array output x element array',
    'sv': 'scalar or status word inside a VGPR (documented)',
    'vu': 'extension: whole VGPRs of operands of unequal counts',
    'sx': 'extension: scalar output inside a VGPR (undocumented)',
}
JOB_ENTRIES = 4
SMOKE_PER_FAMILY = 3
SMOKE_CALLS = 12
CALLS = 32
CATEGORY_ORDER = ['dpp8', 'dpp16', 'dpp_control_bit', 'control_bit', 'control_combo', 'fp_field',
                  'fp_combo', 'invalid', 'reserved', 'default', 'random']

# Write-order statements of semantic_mapping write_order quotes. Every quote must match one.
INTRA_ASC = re.compile(r'register order|ascending destination-register stores|D\[1\] wins|'
                       r'D1 wins|high word (?:is written last|wins)|D\[0\] before D\[1\]')
SCALAR_AFTER = re.compile(r'condition is written after VGPR outputs|carry output .*stored last|'
                          r'scalar output .*written after VGPR D|scalar output is stored after all'
                          r' VGPR|then carry are written')
SCALAR_AFTER_ALL = re.compile(r'stored after all VGPR reads/writes')
SEQUENCE = re.compile(r'Writes occur in order ((?:\w+, )+\w+); outputs may alias and later writes'
                      r' win')
SCC_AFTER_D = re.compile(r'\bSCC\b[^.;]*\bwritten after d\b')
# Overlap permissions of the entry contract text (entry_points.jsonl contract).
SCALAR_OVER_INPUTS = re.compile(r'may alias any input word|Scalar destinations may overlap source '
                                r'lane storage|\bD or TRAPSTS may overlap sources')
STATUS_OVER_INPUTS = re.compile(r'\bTRAPSTS may overlap sources')
STATUS_ANY_WORD = re.compile(r'permits it to alias any operand word')

R_INPUTS = 'inputs only: inputs are never written, so shared storage equals equal values'
R_STATUS = 'status storage must not overlap operands: rj_arith_common.h:109-110'
R_COUNT = 'unequal element count: not a whole-operand alias'
R_FILE = 'register file against a fixed operand: a sub-range alias'
R_UNUSED = 'operand never accessed (M8 extent 0)'
R_SIZE = 'unequal element size: partial overlap'
R_SUBRANGE = 'scalar against an element array: a sub-range alias'
R_STRUCT = 'struct or element-array input against an output of another layout'
R_ARRAY_VGPR = 'element array against a VGPR: another layout'
R_STATUS_VGPR = ('status word inside VGPR storage that the contract does not permit: '
                 'rj_arith_common.h:109-110')


def path(*parts):
    return os.path.join(ROOT, *parts)


class Error(Exception):
    """An error that ends the run with exit status 2."""


def write_facts(quotes, contract):
    """(facts, unparsed quotes) of an entry's write_order quotes and contract text."""
    f = {'intra': False, 'scalar_after': False, 'scalar_after_all': False, 'sequence': None,
         'scalar_over_inputs': bool(SCALAR_OVER_INPUTS.search(contract)),
         'status_over_inputs': bool(STATUS_OVER_INPUTS.search(contract)),
         'status_any_word': bool(STATUS_ANY_WORD.search(contract))}
    unparsed = []
    for q in quotes:
        hit = False
        if INTRA_ASC.search(q):
            f['intra'] = hit = True
        if SCALAR_AFTER.search(q):
            f['scalar_after'] = hit = True
        if SCALAR_AFTER_ALL.search(q):
            f['scalar_after_all'] = hit = True
        m = SEQUENCE.search(q)
        if m:
            f['sequence'] = m.group(1).split(', ')
            hit = True
        elif SCC_AFTER_D.search(q):
            f['sequence'] = f['sequence'] or ['d', 'scc']
            hit = True
        if not hit:
            unparsed.append(q)
    return f, unparsed


def config(cid, kind, x, y, last, cls, basis, sx=0, sy=0):
    return {'id': cid, 'kind': kind, 'x': x, 'y': y, 'sx': sx, 'sy': sy, 'last': last,
            'class': cls, 'basis': basis}


def enumerate_configs(ops, quotes, contract):
    """(allowed configurations, excluded pairs, unparsed write-order quotes) of one entry.

    ops: operand descriptors (name, kind, shape, size, bound, e0) of gen_wrappers.describe;
    quotes: its write_order quotes; contract: its contract text."""
    f, unparsed = write_facts(quotes, contract)
    configs, excluded = [], []
    ptr = [i for i, o in enumerate(ops) if o[1] in PTR_KINDS]

    def excl(i, j, why):
        excluded.append({'pair': f'{ops[i][0]}={ops[j][0]}', 'reason': why})

    for i, j in itertools.combinations(ptr, 2):
        oi, oj = ops[i][1] in OUT_KINDS, ops[j][1] in OUT_KINDS
        if not oi and not oj:
            excl(i, j, R_INPUTS)
            continue
        x, y = (i, j) if oi else (j, i)
        X, Y = ops[x], ops[y]
        both = oi and oj
        vx, vy = X[1] in VGPR_KINDS, Y[1] in VGPR_KINDS
        if vx and vy:
            files = X[4] >= 0 and Y[4] >= 0
            if not files and (X[4] >= 0 or Y[4] >= 0):
                excl(x, y, R_FILE)
            elif not files and 0 in (X[5], Y[5]):
                excl(x, y, R_UNUSED)
            elif not files and X[5] != Y[5]:
                # Extension: the shorter operand on the first and on the last VGPRs of the longer.
                n, m = X[5], Y[5]
                for sx, sy in ((0, 0), (n - m, 0) if n > m else (0, m - n)):
                    configs.append(config(f'{X[0]}[{sx}]={Y[0]}[{sy}]', 'W', x, y,
                                          '?' if both else '-', 'vu',
                                          f'whole VGPRs, {X[0]} {n} and {Y[0]} {m} VGPRs; '
                                          'rj_arith_common.h:97', sx, sy))
            else:
                what = 'register files' if files else f'{X[5]} VGPR{"s" if X[5] > 1 else ""} each'
                configs.append(config(f'{X[0]}={Y[0]}', 'W', x, y, '?' if both else '-',
                                      'vo' if both else 'vv',
                                      f'whole VGPRs ({what}); order undocumented' if both else
                                      f'whole VGPRs ({what}); rj_arith_common.h:97'))
        elif vx or vy:
            s, v = (y, x) if vx else (x, y)
            S, V = ops[s], ops[v]
            if S[1] == 'K_PIN':
                excl(v, s, R_STRUCT)
            elif S[2] != 'S_SCALAR':
                excl(v, s, R_ARRAY_VGPR)
            else:
                vin = V[1] == 'K_VIN'
                rule = None
                if S[1] == 'K_SOUT':
                    if not vin and f['scalar_after']:
                        rule = ('x', 'write_order: scalar written after the VGPR outputs')
                    elif vin and (f['scalar_over_inputs'] or f['scalar_after_all']):
                        rule = ('-', 'contract: the scalar may alias input words')
                else:
                    if vin and (f['status_over_inputs'] or f['status_any_word']):
                        rule = ('-', 'contract: the status word may overlap sources')
                    elif not vin and f['status_any_word']:
                        rule = ('x', 'contract: the status word is written last')
                if rule:
                    configs.append(config(f'{S[0]}@{V[0]}', 'S', s, v, rule[0], 'sv', rule[1]))
                elif S[1] == 'K_SOUT':
                    # Extension: the common contract forbids partial overlap of distinct VGPRs and
                    # of status storage only, and reads sources before writes.
                    configs.append(config(f'{S[0]}@{V[0]}', 'S', s, v, '-' if vin else '?', 'sx',
                                          'undocumented scalar-in-VGPR overlap' +
                                          ('' if vin else '; order undocumented')))
                else:
                    excl(s, v, R_STATUS_VGPR)
        elif 'K_STATUS' in (X[1], Y[1]):
            excl(x, y, R_STATUS)
        elif Y[1] == 'K_PIN' and Y[2] != 'S_U32ARR':
            excl(x, y, R_STRUCT)
        elif X[2] == 'S_SCALAR' and Y[2] == 'S_SCALAR':
            if X[3] != Y[3]:
                excl(x, y, f'{R_SIZE} ({X[0]} {X[3]} bytes, {Y[0]} {Y[3]})')
                continue
            seq = f['sequence'] or []
            if X[0] in seq and Y[0] in seq:
                last = 'y' if seq.index(Y[0]) > seq.index(X[0]) else 'x'
                basis = 'write_order: ' + ', '.join(seq) + '; later writes win'
            else:
                last, basis = '?', 'scalar outputs of one size; order undocumented'
            configs.append(config(f'{X[0]}={Y[0]}', 'W', x, y, last, 'ss', basis))
        elif X[2] == 'S_ARRAY' and Y[2] in ('S_ARRAY', 'S_U32ARR'):
            files = X[4] >= 0 and Y[4] >= 0
            if X[3] != Y[3]:
                excl(x, y, f'{R_SIZE} ({X[0]} {X[3]} bytes, {Y[0]} {Y[3]})')
            elif not files and (X[4] >= 0 or Y[4] >= 0):
                excl(x, y, R_FILE)
            elif not files and X[5] != Y[5]:
                excl(x, y, f'{R_COUNT} ({X[0]} {X[5]}, {Y[0]} {Y[5]})')
            else:
                configs.append(config(f'{X[0]}={Y[0]}', 'W', x, y, '?' if both else '-', 'ea',
                                      'element arrays of one layout' +
                                      ('; order undocumented' if both else '')))
        else:
            excl(x, y, R_SUBRANGE)
    for i in ptr:
        o = ops[i]
        if o[1] == 'K_VOUT' and (o[5] >= 2 or o[4] >= 0):
            configs.append(config(f'{o[0]}[0]={o[0]}[1]', 'I', i, i, 'y' if f['intra'] else '?',
                                  'vs', 'write_order: ascending destination stores' if f['intra']
                                  else 'whole VGPRs of one output; order undocumented', 0, 1))
    return configs, excluded, unparsed


# ---------------------------------------------------------------- inventory and plans
def load(entries_re=None, family=None):
    """(infos, configurations by entry, excluded pairs by entry); Error on unparsed quotes."""
    infos = gen_vectors.load_infos(entries_re, family)
    db = path('inventory', 'db')
    quotes, contracts = {}, {}
    for line in open(os.path.join(db, 'semantic_mapping.jsonl')):
        r = json.loads(line)
        wo = r['write_order']
        quotes[r['entry']] = [q['quote'] for q in wo] if isinstance(wo, list) else []
    for line in open(os.path.join(db, 'entry_points.jsonl')):
        r = json.loads(line)
        contracts[r['entry']] = r.get('contract') or ''
    configs, excluded, bad = {}, {}, []
    for info in infos:
        c, x, unparsed = enumerate_configs(info.ops, quotes.get(info.name, []),
                                           contracts.get(info.name, ''))
        configs[info.name], excluded[info.name] = c, x
        bad += [(info.name, q) for q in unparsed]
    if bad:
        raise Error('write_order quotes that no rule of alias_check.py parses: ' +
                    '; '.join(f'{e}: {q!r}' for e, q in bad[:5]) +
                    (f' (and {len(bad) - 5} more)' if len(bad) > 5 else ''))
    return infos, configs, excluded


def select_calls(info, plan, n):
    """Indexes of at most n calls of plan (list of (category, flags, control, exec, inputs))."""
    cats = collections.OrderedDict((c, []) for c in CATEGORY_ORDER)
    for k, call in enumerate(plan):
        cats.setdefault(call[0], []).append(k)
    npats = len(gen_vectors.exec_patterns(info.exec_bits)) if info.has_exec else 1
    picks = cats['default'][:npats][:n]
    rest = cats['default'][npats:]
    rank = collections.Counter()
    order = []
    for k in rest:
        mode = plan[k][1] >> 16 & 7
        order.append((rank[mode], mode, k))
        rank[mode] += 1
    cats['default'] = [k for *_, k in sorted(order)]
    queues = [collections.deque(v) for v in cats.values() if v]
    while len(picks) < n and any(queues):
        for q in queues:
            if q and len(picks) < n:
                picks.append(q.popleft())
    return sorted(picks)


def plan_params():
    """(seed, budget) of the committed oracle vector manifest."""
    try:
        g = json.load(open(path('inventory', 'oracle_vectors.manifest.json')))['generator']
        return int(g['seed']), int(g['budget'])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Error(f'cannot read the generator parameters of the oracle vector manifest: {e}')


def plan_block(info, configs, ncalls, seed, budget, record=()):
    """The harness plan of one entry; `record`: ids of configurations whose aliased calls are
    recorded (R lines)."""
    s = gen_vectors.entry_seed(info.name, seed)
    plan = gen_vectors.plan_entry(info, budget, s)
    lines = [f'E {info.index} {info.name} {s} ' + ' '.join(info.fills)]
    for c in configs:
        lines.append(f'A {c["id"]} {c["kind"]} {c["x"]} {c["y"]} {c["sx"]} {c["sy"]} {c["last"]}')
        if c['id'] in record:
            lines.append(f'R {c["id"]}')
    for k in select_calls(info, plan, ncalls):
        _cat, flags, ctrl, exec_, density = plan[k]
        lines.append(f'C {k} {flags:x} {ctrl:x} {exec_:x} {density}')
    return '\n'.join(lines) + '\n'


def smoke_selection(infos, configs):
    """Up to SMOKE_PER_FAMILY entries per family covering the family's configuration classes,
    the smallest VGPR footprint first."""
    by_family = collections.defaultdict(list)
    for info in infos:
        if configs[info.name]:
            by_family[info.family].append(info)
    chosen = []
    for fam in sorted(by_family):
        cands = by_family[fam]
        need = {c['class'] for i in cands for c in configs[i.name]}
        size = {i.name: sum(o[5] for o in i.ops if o[1] in VGPR_KINDS) * max(i.wave, 1)
                for i in cands}
        picked = []
        while need and len(picked) < SMOKE_PER_FAMILY:
            best = min(cands, key=lambda i: (-len(need & {c['class'] for c in configs[i.name]}),
                                             size[i.name], i.name))
            got = need & {c['class'] for c in configs[best.name]}
            if not got:
                break
            picked.append(best)
            need -= got
        chosen += picked
    return chosen


# ---------------------------------------------------------------- build and run
def build(work):
    """The call adapters through gen_vectors.build, then the harness; return its path."""
    rj, lib = os.environ.get('RJ'), os.environ.get('BUILD')
    if not rj or not lib:
        raise Error('set RJ and BUILD (see scripts/ci.sh)')
    try:
        gen_vectors.build(work)
    except (SystemExit, subprocess.CalledProcessError, OSError) as e:
        raise Error(f'building the call adapters failed: {e}')
    src = path('oracle', 'alias', 'alias_check.cpp')
    deps = [src, path('oracle', 'gen', 'gen_vectors.cpp'),
            path('tools', 'record_tests', 'reference.h'),
            path('tools', 'record_tests', 'recorder.h'), path('oracle', 'probe', 'probe_inputs.h')]
    obj, exe = os.path.join(work, 'alias_check.o'), os.path.join(work, 'alias_check')
    flags = ['g++-13', '-std=gnu++20', '-O2', '-Wall', '-Wextra', '-Werror',
             f'-I{rj}/lib/arith/include', f'-I{rj}/lib/cpu/include',
             f'-I{path("tools", "record_tests")}', f'-I{path("oracle", "probe")}',
             f'-I{path("oracle", "gen")}']
    archives = [f'{lib}/lib/arith/src/librj_arith.a', f'{lib}/lib/cpu/librj_cpu.a']
    try:
        if gen_vectors.newer(obj, deps):
            subprocess.run(flags + ['-c', src, '-o', obj], check=True)
        objs = [os.path.join(work, 'entries.o'), obj]
        if gen_vectors.newer(exe, objs + archives):
            subprocess.run(['g++-13'] + objs + archives + ['-lm', '-o', exe], check=True)
    except (subprocess.CalledProcessError, OSError) as e:
        raise Error(f'building the alias harness failed: {e}')
    return exe


def run_job(exe, plan):
    p = subprocess.run([exe], input=plan, capture_output=True, text=True)
    if p.returncode:
        raise Error(f'alias harness failed (exit {p.returncode}): {p.stderr[-2000:]}')
    results, crashes, records = [], [], []
    for line in p.stdout.splitlines():
        if line.startswith('#crash '):
            crashes.append(json.loads(line[7:]))
        elif line.startswith('#record '):
            records.append(line[8:])
        elif line:
            results.append(json.loads(line))
    return results, crashes, records


def run(exe, blocks, jobs):
    """Run the plan blocks [(entry, cost, text)] in jobs of JOB_ENTRIES entries."""
    groups = []
    blocks = sorted(blocks, key=lambda b: -b[1])
    for k in range(0, len(blocks), JOB_ENTRIES):
        part = blocks[k:k + JOB_ENTRIES]
        groups.append(''.join(t for *_, t in part))
    results, crashes, records = [], [], []
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        for r, c, x in pool.map(lambda g: run_job(exe, g), groups):
            results += r
            crashes += c
            records += x
    return results, crashes, records


def check_records(records, work):
    """Evaluate the Lean aliased-call mirrors on the recorded aliased calls (lake exe
    check_alias_rules): {(entry, configuration): {records, match, first}} and the CPU levels."""
    levels = set()
    for line in records:
        try:
            levels.add(int(json.loads(line)['flags'], 16) & 0xf)
        except (ValueError, KeyError, TypeError) as e:
            raise Error(f'bad record line {line[:200]!r}: {e}')
    os.makedirs(work, exist_ok=True)
    src, out = os.path.join(work, 'records.jsonl'), os.path.join(work, 'records.out.jsonl')
    with open(src, 'w') as fh:
        fh.write(''.join(r + '\n' for r in records))
    if os.path.exists(out):
        os.remove(out)
    try:
        p = subprocess.run(['lake', 'exe', 'check_alias_rules', src, out], cwd=ROOT,
                           capture_output=True, text=True)
    except OSError as e:
        raise Error(f'lake exe check_alias_rules: {e}')
    if p.returncode not in (0, 1) or not os.path.exists(out):
        raise Error(f'lake exe check_alias_rules failed (exit {p.returncode}): '
                    f'{(p.stderr or p.stdout)[-2000:]}')
    got = {}
    with open(out) as fh:
        for line in fh:
            r = json.loads(line)
            got[(r['entry'], r['config'])] = r
    if sum(r['records'] for r in got.values()) != len(records):
        raise Error('check_alias_rules did not check every record')
    return got, sorted(levels)


# ---------------------------------------------------------------- classification and report
def load_classification():
    """(mismatch items, observations, modelled items) of classification.json."""
    p = path('oracle', 'alias', 'classification.json')
    try:
        data = json.load(open(p))
        items, notes = data['mismatches'], data.get('observations', [])
        modelled = data.get('modelled', [])
        for it in items:
            re.compile(it['entries'])
            if (it['class'] not in ('i', 'ii', 'iii') or
                    not all(isinstance(it[k], str) for k in ('config', 'title', 'evidence'))):
                raise ValueError(f'bad item {it}')
        for n in notes:
            if not isinstance(n['title'], str) or not isinstance(n['text'], str):
                raise ValueError(f'bad observation {n}')
        for m in modelled:
            re.compile(m['entries'])
            if not all(isinstance(m[k], str) for k in ('config', 'title', 'mirrors', 'rules',
                                                       'evidence')):
                raise ValueError(f'bad modelled item {m}')
    except (OSError, ValueError, KeyError, TypeError, re.error) as e:
        raise Error(f'cannot read {p}: {e}')
    return items, notes, modelled


def classify(items, entry, cid):
    for it in items:
        if re.fullmatch(it['entries'], entry) and it['config'] == cid:
            return it
    return None


def order_outcome(r):
    """Observed order of an undocumented two-output configuration."""
    n, xy, yx = r['checked'], r['orders']['xy'], r['orders']['yx']
    if r['mismatch']:
        return 'composition' if r.get('composed') == r['mismatch'] else 'neither'
    if xy == n and yx == n:
        return 'indistinguishable'
    if xy == n:
        return 'y last'
    if yx == n:
        return 'x last'
    return 'per call'


def fmt(n):
    return f'{n:,}'


def report(fname, args, infos, configs, excluded, results, items, notes, verdicts, elapsed,
           modelled=(), models=None, levels=()):
    fam = {i.name: i.family for i in infos}
    cfg = {(e, c['id']): c for e, cs in configs.items() for c in cs}
    head = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                          text=True).stdout.strip() or 'unknown'
    lock = json.load(open(path('inventory', 'upstream.lock.json')))
    seed, budget = plan_params()
    lines = ['# Aliasing check status', '',
             f'Generated by `oracle/alias/alias_check.py --report` ({args.calls} calls per entry '
             f'and configuration from the oracle generator plan, seed {seed}, budget {budget}) at '
             f'commit `{head}`, upstream `{lock["rocm_systems"]["commit"][:8]}`, in '
             f'{elapsed:.0f} s with {args.jobs} jobs. Configurations, predictions and '
             'classes: the docstrings of `oracle/alias/alias_check.py` and '
             '`oracle/alias/alias_check.cpp`.', '']
    # Configurations.
    lines += ['## Configurations', '',
              '| class | meaning | entries | configurations | output x input | two outputs, '
              'documented order | two outputs, undocumented order |',
              '|---|---|---:|---:|---:|---:|---:|']
    for cls in CLASSES:
        cs = [c for v in configs.values() for c in v if c['class'] == cls]
        ents = {e for e, v in configs.items() if any(c['class'] == cls for c in v)}
        lines.append(f'| {cls} | {CLASS_TEXT[cls]} | {fmt(len(ents))} | {fmt(len(cs))} | '
                     f'{fmt(sum(c["last"] == "-" for c in cs))} | '
                     f'{fmt(sum(c["last"] in "xy" for c in cs))} | '
                     f'{fmt(sum(c["last"] == "?" for c in cs))} |')

    def count(classes):
        cs = [c for v in configs.values() for c in v if c['class'] in classes]
        return fmt(len(cs)), fmt(len({e for e, v in configs.items()
                                          if any(c['class'] in classes for c in v)}))
    main_n, main_e = count([c for c in CLASSES if c not in EXTENSIONS])
    ext_n, ext_e = count(EXTENSIONS)
    none = [i for i in infos if not configs[i.name]]
    single = sum(1 for i in none if sum(o[1] in PTR_KINDS for o in i.ops) < 2)
    nexcl = sum(len(v) for v in excluded.values())
    lines += ['', f'Allowed (whole operands, sv documented): {main_n} configurations in {main_e} '
              f'entries; extensions (vu, sx): {ext_n} in {ext_e} entries. '
              f'{fmt(len(none))} of {fmt(len(infos))} entries have no configuration '
              f'({fmt(single)} have fewer than two pointer operands; the others only excluded '
              f'pairs). Excluded: {fmt(nexcl)} operand pairs:', '',
              '| reason | pairs | example |', '|---|---:|---|']
    reasons = collections.OrderedDict()
    for e, v in sorted(excluded.items()):
        for x in v:
            key = re.sub(r' \(.*\)$', '', x['reason'])
            reasons.setdefault(key, []).append((e, x['pair'], x['reason']))
    for key, v in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        e, pair, why = v[0]
        lines.append(f'| {key} | {fmt(len(v))} | `{e}` {pair}{why[len(key):]} |')
    # Totals by family.
    lines += ['', '## Results by family', '',
              'Configurations per class, then calls (every configuration runs every selected '
              'call), calls the reference executed (checked), those with rc 0, the modelled '
              'configurations (checked against Lean aliased-call mirrors) and the other (entry, '
              'configuration) pairs with a mismatch.', '',
              '| family | entries | with configurations | ' + ' | '.join(CLASSES) +
              ' | calls | checked | rc 0 | skipped | modelled | mismatching configurations |',
              '|---|---:|---:|' + '---:|' * len(CLASSES) + '---:|---:|---:|---:|---:|---:|']
    models = models or {}
    fam_total = collections.Counter(i.family for i in infos)
    tot = collections.Counter()
    by_fam = collections.defaultdict(list)
    for r in results:
        by_fam[fam[r['entry']]].append(r)
    for f_ in sorted(by_fam):
        rs = by_fam[f_]
        cls = collections.Counter(cfg[(r['entry'], r['config'])]['class'] for r in rs)
        row = collections.Counter(
            entries=len({r['entry'] for r in rs}), calls=sum(r['calls'] for r in rs),
            checked=sum(r['checked'] for r in rs), rc0=sum(r['rc0'] for r in rs),
            skipped=sum(sum(r['skipped'].values()) for r in rs),
            modelled=sum(1 for r in rs if (r['entry'], r['config']) in models),
            mism=sum(1 for r in rs if r['mismatch'] and (r['entry'], r['config']) not in models))
        tot.update(row)
        tot.update({f'c_{k}': v for k, v in cls.items()})
        lines.append(f'| {f_} | {fmt(fam_total[f_])} | {fmt(row["entries"])} | ' +
                     ' | '.join(fmt(cls[c]) for c in CLASSES) +
                     f' | {fmt(row["calls"])} | {fmt(row["checked"])} | {fmt(row["rc0"])} | '
                     f'{fmt(row["skipped"])} | {fmt(row["modelled"])} | {fmt(row["mism"])} |')
    lines.append(f'| all | {fmt(len(infos))} | {fmt(tot["entries"])} | ' +
                 ' | '.join(fmt(tot[f"c_{c}"]) for c in CLASSES) +
                 f' | {fmt(tot["calls"])} | {fmt(tot["checked"])} | {fmt(tot["rc0"])} | '
                 f'{fmt(tot["skipped"])} | {fmt(tot["modelled"])} | {fmt(tot["mism"])} |')
    skipped = collections.Counter()
    for r in results:
        skipped.update(r['skipped'])
    if skipped:
        lines += ['', 'Skipped calls (the separate-storage reference failed, as in the oracle '
                  'generator): ' + ', '.join(f'{k} {fmt(v)}' for k, v in sorted(skipped.items())) +
                  '.']
    # Undocumented orders.
    und = [r for r in results if cfg[(r['entry'], r['config'])]['last'] == '?']
    lines += ['', '## Undocumented write orders', '',
              'Two-output configurations without a documented order: which order held on every '
              'checked call (x: the first operand of the configuration, y: the second; for '
              '`d[0]=d[1]`, y last is ascending stores). Per call: each call matched one of the '
              'orders, not always the same. Composition only: no whole-operand order holds, the '
              'byte-level composition of the two writes does (a mismatch).', '',
              '| class | configuration | entries | y last | x last | indistinguishable | per call '
              '| composition only | neither |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    agg = collections.defaultdict(collections.Counter)
    for r in und:
        c = cfg[(r['entry'], r['config'])]
        key = (c['class'], re.sub(r'[a-z_]+\[', 'D[', r['config']) if c['class'] == 'vs'
               else r['config'])
        agg[key][order_outcome(r)] += 1
        agg[key]['n'] += 1
    for (cls, cid), cnt in sorted(agg.items()):
        lines.append(f'| {cls} | `{cid}` | {fmt(cnt["n"])} | {fmt(cnt["y last"])} | '
                     f'{fmt(cnt["x last"])} | {fmt(cnt["indistinguishable"])} | '
                     f'{fmt(cnt["per call"])} | {fmt(cnt["composition"])} | '
                     f'{fmt(cnt["neither"])} |')
    if notes:
        lines += ['', 'Observations (oracle/alias/classification.json):', '']
        lines += [f'- **{n["title"]}.** {n["text"]}' for n in notes]
    # Modelled configurations.
    mod = [r for r in results if (r['entry'], r['config']) in models]
    lines += ['', '## Modelled configurations', '']
    if not mod:
        lines.append('None.')
    else:
        nrec = sum(models[(r['entry'], r['config'])]['records'] for r in mod)
        nmatch = sum(models[(r['entry'], r['config'])]['match'] for r in mod)
        lines += [f'{fmt(len(mod))} configurations whose aliased result follows an alias rule '
                  'instead of the functional prediction, checked against Lean aliased-call '
                  'mirrors: every checked call ran aliased at CPU levels '
                  f'{", ".join(map(str, levels))} (0 baseline; the host\'s x86-64 levels) and '
                  '`lake exe check_alias_rules` compared rc and the shared VGPR with the mirror: '
                  f'{fmt(nmatch)} of {fmt(nrec)} aliased calls match.', '',
                  '| entry | configuration | Lean mirror | checked calls | functional prediction '
                  'differs | aliased calls (all levels) | match |',
                  '|---|---|---|---:|---:|---:|---:|']
        for r in sorted(mod, key=lambda r: (r['entry'], r['config'])):
            m = models[(r['entry'], r['config'])]
            it = next(x for x in modelled
                      if re.fullmatch(x['entries'], r['entry']) and x['config'] == r['config'])
            short = r['entry'].removeprefix('rj_arith_') + '_aliased'
            mirror = next((x for x in it['mirrors'].split() if x.endswith('.' + short)),
                          it['mirrors'])
            lines.append(f'| `{r["entry"]}` | `{r["config"]}` | `{mirror}` | {fmt(r["checked"])} '
                         f'| {fmt(r["mismatch"])} | {fmt(m["records"])} | {fmt(m["match"])} |')
            if m['match'] != m['records']:
                lines.append(f'| | first Lean mismatch | {json.dumps(m["first"])} | | | | |')
        lines.append('')
        for it in modelled:
            hits = [r for r in mod if re.fullmatch(it['entries'], r['entry']) and
                    it['config'] == r['config']]
            if not hits:
                continue
            lines += [f'**{it["title"]}** ({len(hits)} '
                      f'configuration{"s" if len(hits) != 1 else ""}: '
                      f'`{it["config"]}` of `{it["entries"]}`). Mirrors: '
                      + ', '.join(f'`{x}`' for x in it['mirrors'].split()) + '; rules: '
                      + ', '.join(f'`{x}`' for x in it['rules'].split()) + '.', '',
                      it['evidence'], '']
    # Mismatches.
    mism = [r for r in results if r['mismatch'] and (r['entry'], r['config']) not in models]
    lines += ['', '## Mismatches', '']
    if not mism:
        lines.append('None.')
    else:
        lines += [f'{fmt(len(mism))} (entry, configuration) pairs. Minimal input: the first '
                  'mismatching call (oracle plan index, flags, control word, EXEC, input set '
                  '0..8 of the generator) and its first differing word.', '',
                  '| entry | configuration | class | mismatching calls / checked | first call | '
                  'first difference |', '|---|---|---|---:|---|---|']
        for r in sorted(mism, key=lambda r: (fam[r['entry']], r['entry'], r['config'])):
            it = verdicts.get((r['entry'], r['config']))
            f1 = r.get('first', {})
            call = (f'#{f1.get("index")} flags {f1.get("flags")} control {f1.get("control")} '
                    f'exec {f1.get("exec")} inputs {f1.get("inputs")}'
                    + (f' lane {f1["lane"]}' if 'lane' in f1 else ''))
            if 'operand' in f1:
                where = (f'{f1["operand"]}[{f1["slot"]}] lane {f1["lane_word"]}'
                         if 'slot' in f1 else f'{f1["operand"]} word {f1["word"]}')
                diff = (f'{where}: {f1["observed"]}, predicted {f1["predicted"]} '
                        f'({f1["words"]} words)')
            else:
                diff = f'rc {f1.get("rc_alias")}, predicted {f1.get("rc")}'
            if f1.get('reversed_order_holds'):
                diff += '; the reversed order holds'
            if f1.get('composition_holds'):
                diff += f'; the byte-level composition holds ({f1["composition_holds"]})'
            lines.append(f'| `{r["entry"]}` | `{r["config"]}` | '
                         f'{it["class"] if it else "unclassified"} | '
                         f'{r["mismatch"]} / {r["checked"]} | {call} | {diff} |')
        lines += ['', '### Classification', '']
        for it in items:
            hits = [r for r in mism if verdicts.get((r['entry'], r['config'])) is it]
            if not hits:
                continue
            lines += [f'**({it["class"]}) {it["title"]}** ({len(hits)} '
                      f'configuration{"s" if len(hits) != 1 else ""}: '
                      f'`{it["config"]}` of `{it["entries"]}`)', '', it['evidence'], '']
    os.makedirs(os.path.dirname(os.path.abspath(fname)), exist_ok=True)
    with open(fname, 'w') as fh:
        fh.write('\n'.join(lines).rstrip() + '\n')


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--entries', help='Python regular expression searched in entry names')
    ap.add_argument('--family', help='only entries of this family')
    ap.add_argument('--smoke', action='store_true',
                    help=f'{SMOKE_PER_FAMILY} entries per family covering its configuration '
                    'classes')
    ap.add_argument('--calls', type=int, help=f'calls per entry (default {CALLS}, smoke '
                    f'{SMOKE_CALLS})')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument('--work', default=path('build', 'oracle', 'alias'))
    ap.add_argument('--report', help='write the status report (Markdown) to this file')
    ap.add_argument('--json', help='write the per-configuration results (JSON lines) to this file')
    ap.add_argument('--list-configs', action='store_true',
                    help='print every allowed configuration and excluded pair, then exit')
    args = ap.parse_args()
    if args.entries is not None:
        try:
            re.compile(args.entries)
        except re.error as e:
            ap.error(f'--entries {args.entries!r}: {e}')
    if args.calls is None:
        args.calls = SMOKE_CALLS if args.smoke else CALLS
    if args.calls < 1 or args.jobs < 1:
        ap.error('--calls and --jobs must be positive')
    start = time.time()
    try:
        infos, configs, excluded = load(args.entries, args.family)
        if not infos:
            raise Error('no entry selected')
        if args.list_configs:
            for info in infos:
                for c in configs[info.name]:
                    print(f'{info.name}\tallowed\t{c["id"]}\t{c["class"]}\tlast={c["last"]}\t'
                          f'{c["basis"]}')
                for x in excluded[info.name]:
                    print(f'{info.name}\texcluded\t{x["pair"]}\t\t\t{x["reason"]}')
            return 0
        items, notes, modelled = load_classification()

        def recorded(info):
            return {c['id'] for c in configs[info.name] if classify(modelled, info.name, c['id'])}
        sel = smoke_selection(infos, configs) if args.smoke else [i for i in infos
                                                                  if configs[i.name]]
        if args.smoke:
            sel += [i for i in infos if recorded(i) and i not in sel]
        seed, budget = plan_params()
        exe = build(args.work)
        blocks = []
        for info in sel:
            cost = len(configs[info.name]) * (1 + sum(o[5] for o in info.ops
                                                      if o[1] in VGPR_KINDS)) * max(info.wave, 1)
            blocks.append((info.name, cost, plan_block(info, configs[info.name], args.calls, seed,
                                                       budget, recorded(info))))
        results, crashes, records = run(exe, blocks, args.jobs)
        models, levels = check_records(records, args.work) if records else ({}, [])
    except Error as e:
        print(f'alias_check: {e}', file=sys.stderr)
        return 2
    elapsed = time.time() - start
    want = {(i.name, c['id']) for i in sel for c in configs[i.name]}
    got = {(r['entry'], r['config']) for r in results}
    status = 0
    for c in crashes:
        print(f'alias_check: crashed: {c["entry"]} ({c["why"]})', file=sys.stderr)
        status = 2
    if want - got or got - want:
        print(f'alias_check: {len(want - got)} configurations without a result, '
              f'{len(got - want)} unexpected results', file=sys.stderr)
        status = 2
    for key in set(models) - got:
        print(f'alias_check: records of a configuration without a result: {key}',
              file=sys.stderr)
        status = 2
    verdicts = {}
    for r in results:
        key = (r['entry'], r['config'])
        if classify(modelled, *key):
            m = models.get(key)
            if r['checked'] and not m:
                print(f'alias_check: modelled configuration without records: {key}',
                      file=sys.stderr)
                status = 2
            elif m and m['match'] != m['records']:
                print(f'alias_check: Lean aliased mirror differs: {r["entry"]} {r["config"]}: '
                      f'{m["match"]} of {m["records"]} match; {json.dumps(m["first"])}',
                      file=sys.stderr)
                status = max(status, 1)
            continue
        it = classify(items, r['entry'], r['config'])
        if r['mismatch']:
            if it:
                verdicts[(r['entry'], r['config'])] = it
            else:
                print(f'alias_check: unclassified mismatch: {r["entry"]} {r["config"]}: '
                      f'{json.dumps(r.get("first"))}', file=sys.stderr)
                status = max(status, 1)
        elif it and r['checked'] and args.calls >= CALLS:
            print(f'alias_check: classified mismatch did not occur: {r["entry"]} {r["config"]} '
                  f'({it["title"]})', file=sys.stderr)
            status = max(status, 1)
    if args.json:
        with open(args.json, 'w') as fh:
            for r in sorted(results, key=lambda r: (r['entry'], r['config'])):
                fh.write(json.dumps(r, sort_keys=True) + '\n')
    if args.report:
        report(args.report, args, infos, configs, excluded, results, items, notes, verdicts,
               elapsed, modelled, models, levels)
    calls = sum(r['calls'] for r in results)
    checked = sum(r['checked'] for r in results)
    mism = sum(1 for r in results if r['mismatch'] and (r['entry'], r['config']) not in models)
    nrec = sum(m['records'] for m in models.values())
    nmatch = sum(m['match'] for m in models.values())
    print(f'alias_check: {len(sel)} entries, {len(results)} configurations, {calls:,} calls, '
          f'{checked:,} checked, {mism} mismatching configurations '
          f'({len(verdicts)} classified), {len(models)} modelled ({nmatch:,} of {nrec:,} aliased '
          f'calls match the Lean mirrors, CPU levels {",".join(map(str, levels)) or "-"}), '
          f'{len(crashes)} crashed entries, {elapsed:.0f} s')
    return status


if __name__ == '__main__':
    sys.exit(main())
