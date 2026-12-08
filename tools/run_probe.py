#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M8: build the oracle probe, run it over every arithmetic entry point, fold the results.

Generates oracle/probe/probe.c (tools/gen_probe.py), builds build/oracle/probe against the
pinned archives, runs entry chunks in parallel (raw JSONL in build/oracle/probe_raw/) and
folds them into
  inventory/db/entry_modes.jsonl         one record per (entry, mode)
  inventory/db/entry_probe.jsonl         one record per entry
  inventory/db/discrepancies/M8.jsonl    rows explained by M8.explanations.json, keyed
                                         "M8:<subject>", so regeneration keeps them
With --combinations it runs only the control-combination pass (raw JSONL in
build/oracle/combinations_raw/) and folds it into
  inventory/db/control_combinations.jsonl  one record per entry (below)

Units: write_extent maps a VGPR output to [VGPRs written, lanes written] and a pointer
output to pointee elements written. read_extent (VGPR inputs, in VGPRs) and
read_extent_elems (pointer inputs, in pointee elements) are measured in modes 0 and 7 only.
All extents are empirical maxima over the tested inputs, hence lower bounds on what the
contract allows: e.g. BVH `nodes` reads 63 records at w64 because no input set has
fetch_mask bit 63 set with an intersectable node type, while the contract covers 64.
read_extent_varies names operands whose extent depends on the input set.

In/out operands: reads_output (entry_probe) lists the VGPR/scalar outputs whose initial
contents affect rc or any written output word in mode 0 (outputs seeded from the input-set
stream, then each complemented alone); reads_output_by_mode gives the successful modes
whose list differs. For those operands entry_modes carries, in modes 0 and 7,
output_read_extent (guard-page method; a guard page also faults on writes, so this is the
access extent, at least the write extent) and output_value_extent (smallest k such that
complementing initial VGPRs/elements >= k changes nothing).

accepted_controls[mode] is null when the default-control rc (input set rand1) is not 0;
otherwise each control bit set alone is listed as accepted (rc 0), rejected (rc 2) or
unsupported (rc 1 or 3). A negative rc is a caught fault (-signal). Output hashes (40-bit
FNV-1a over every output buffer) are null where an error left every output at its canary.

control_combinations: on input set rand1, every combination of two or three control bits
(instruction-flag-like parameter bits 0..63, flags bits 19..29) that are accepted alone in mode 0
is run in mode 0; combinations_probed counts those mode 0 accepts, and exceptions lists the ones
whose strict (mode 2) rc disagrees with the single-bit rule "strict rejects a combination exactly
when it rejects one of its bits alone" (accepted_controls) and that contain no listed pair, as
{controls: [control-word mask, flags mask] (hex, the form of semantic_mapping
nan_freedom_controls), rc: {"1": mode-1 rc, "2": mode-2 rc}}. E.g. gfx950 V_MFMA_F32 strict
accepts FLUSH_INPUT with FLUSH_OUTPUT (flush_in == flush_out) and rejects CBSZ 5 and 6
(mfma_f32.cpp:412); gfx950 V_CVT_F16_F32 keeps SDWA, which strict rejects, only with an output
modifier in effect (SDWA, OMOD and FLUSH_OUTPUT, conversion16.cpp:806). combinations_probed and
exceptions are null when the default-control rc of mode 0 or 2 is not 0; crash marks an entry
whose run died. Larger combinations are not probed.

Usage: run_probe.py [--jobs N] [--chunk N] [--fold-only] [--combinations]
Environment: RJ (emulation/rocjitsu of the pinned checkout), BUILD (pinned build directory).
"""
import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import time

SETS = ['rand1', 'rand2', 'rand3', 'qnan', 'snan', 'denorm', 'zero', 'ones']
SUPPORT = {0: 'ok', 1: 'unsupported_semantics', 2: 'invalid', 3: 'unsupported_fp_status'}
EXPLICIT = (0, 1, 2, 3)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts):
    return os.path.join(ROOT, *parts)


def build():
    rj, out = os.environ['RJ'], path('build', 'oracle', 'probe')
    lib = os.environ['BUILD']
    subprocess.run([sys.executable, '-I', path('tools', 'gen_probe.py'),
                    path('inventory', 'db', 'entry_points.jsonl'),
                    path('oracle', 'probe', 'probe.c')], check=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(['gcc-13', '-std=c2x', '-O1', '-Wall', '-Wextra', '-Werror',
                    f'-I{rj}/lib/arith/include', f'-I{rj}/lib/cpu/include',
                    path('oracle', 'probe', 'probe.c'), f'{lib}/lib/arith/src/librj_arith.a',
                    f'{lib}/lib/cpu/librj_cpu.a', '-lm', '-o', out], check=True)
    return out


def run(binary, jobs, chunk, combinations=False):
    count = int(subprocess.run([binary, '--count'], capture_output=True, text=True,
                               check=True).stdout)
    raw = path('build', 'oracle', 'combinations_raw' if combinations else 'probe_raw')
    os.makedirs(raw, exist_ok=True)
    for name in os.listdir(raw):
        os.remove(os.path.join(raw, name))

    def one(start):
        with open(os.path.join(raw, f'{start:05d}.jsonl'), 'w') as f:
            subprocess.run([binary] + (['--combinations'] if combinations else [])
                           + [str(start), str(min(start + chunk, count))], stdout=f, check=True)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, range(0, count, chunk)))


def load_raw(name='probe_raw'):
    raw = path('build', 'oracle', name)
    rows = {}
    for name in sorted(os.listdir(raw)):
        for line in open(os.path.join(raw, name)):
            r = json.loads(line)
            assert r['i'] not in rows, r['i']
            rows[r['i']] = r
    return [rows[i] for i in range(len(rows))]


def support(rcs):
    if any(rc < 0 for rc in rcs):
        return 'crash'
    if len(set(rcs)) > 1:
        return 'data-dependent'
    return SUPPORT.get(rcs[0], f'rc{rcs[0]}')


def mode_records(r, commit):
    """Yield the eight entry_modes records of one raw probe row."""
    if 'crash' in r:
        for m in range(8):
            yield {'entry': r['entry'], 'mode': m, 'upstream_commit': commit, 'rc_by_input': None,
                   'data_dependent_rc': None, 'outputs_hash_by_input': None,
                   'write_extent': None, 'status_written': None, 'scalar_written': None,
                   'crash': True}
        return
    kinds = {name: kind for name, kind, _ in r['ops']}
    for m, x in enumerate(r['modes']):
        hashes = {s: (None if x['rc'][i] != 0 and x['h'][i] == r['h0'] else x['h'][i][:10])
                  for i, s in enumerate(SETS)}
        extent = {n: [v, x['wl'][n]] if n in x['wl'] else v for n, v in x['w'].items()}
        rec = {
            'entry': r['entry'], 'mode': m, 'upstream_commit': commit,
            'rc_by_input': dict(zip(SETS, x['rc'])),
            'data_dependent_rc': len(set(x['rc'])) > 1,
            'outputs_hash_by_input': hashes if any(hashes.values()) else None,
            'write_extent': extent,
            'status_written': any(x['w'][n] for n, k in kinds.items() if k == 'status'),
            'scalar_written': any(x['w'][n] for n, k in kinds.items() if k == 'sout'),
            'crash': any(rc < 0 for rc in x['rc']),
        }
        rx = r['rx'].get(str(m))
        if rx is not None:
            rec['read_extent'] = {n: max(v) for n, v in rx.items() if kinds[n] == 'vin'}
            elems = {n: max(v) for n, v in rx.items() if kinds[n] == 'pin'}
            if elems:
                rec['read_extent_elems'] = elems
            varies = sorted(n for n, v in rx.items() if len(set(v)) > 1)
            if varies:
                rec['read_extent_varies'] = varies
            for key, raw in (('output_read_extent', 'ox'), ('output_value_extent', 'ov')):
                ext = {n: max(v) for n, v in r[raw][str(m)].items()}
                if ext:
                    rec[key] = ext
        yield rec


def probe_record(r, commit):
    if 'crash' in r:
        return {'entry': r['entry'], 'upstream_commit': commit, 'control_param': None,
                'accepted_controls': None, 'mode7_matches': None, 'mode7_numeric_matches': None,
                'mode_support': {str(m): 'crash' for m in range(8)}}
    ms = r['modes']

    def matches(key):
        return [m for m in EXPLICIT if ms[m]['rc'] == ms[7]['rc'] and ms[m][key] == ms[7][key]]

    def seeded_matches(key):
        return [m for m in EXPLICIT if ms[m]['rs'] == ms[7]['rs'] and ms[m][key] == ms[7][key]]

    accepted = {}
    for mode, cc in r['cc'].items():
        accepted[mode] = None if cc['b'] != 0 else {
            'instruction_flags': None if cc['i'] is None else control_lists(cc['i'], 0),
            'flags': control_lists(cc['f'], 19),
        }
    read = {m: sorted(n for n, v in x['ro'].items() if v) for m, x in enumerate(ms)}
    succeeded = [m for m, x in enumerate(ms) if 0 in x['rc'] or 0 in x['rs']]
    rec = {'entry': r['entry'], 'upstream_commit': commit, 'control_param': r['ctrl'],
           'accepted_controls': accepted, 'mode7_matches': matches('h'),
           'mode7_numeric_matches': matches('n'),
           'mode_support': {str(m): support(x['rc']) for m, x in enumerate(ms)},
           'reads_output': read[0],
           'reads_output_by_mode': {str(m): read[m] for m in succeeded if read[m] != read[0]}}
    # Hashes with stream-seeded outputs; kept only where they disagree with the canary runs.
    seeded = {'mode7_matches': seeded_matches('hs'),
              'mode_support': {str(m): support(x['rs']) for m, x in enumerate(ms)}}
    for key, value in seeded.items():
        if value != rec[key]:
            rec[key + '_seeded'] = value
    return rec


def control_lists(rcs, first_bit):
    out = {'accepted': [], 'rejected': [], 'unsupported': [], 'crash': []}
    for b, rc in enumerate(rcs):
        key = 'accepted' if rc == 0 else 'rejected' if rc == 2 else 'crash' if rc < 0 else 'unsupported'
        out[key].append(first_bit + b)
    if not out['crash']:
        del out['crash']
    return out


def wave_of(entry):
    return 32 if '_w32' in entry else 64 if '_w64' in entry else None


def written(extent):
    return extent[0] if isinstance(extent, list) else extent


def discrepancies(r, modes):
    """Rows (subject, issue) for one entry."""
    e = r['entry']
    if 'crash' in r:
        yield f'{e}/crash', f'probe child died ({r["crash"]}) before reporting'
        return
    crashed = [m for m in range(8) if modes[m]['crash']]
    if crashed:
        sigs = sorted({-rc for m in crashed for rc in modes[m]['rc_by_input'].values() if rc < 0})
        yield f'{e}/crash', f'fault (signal {sigs}) in modes {crashed}'
    ok = [m for m in (0, 1, 2, 3, 7) if 0 in modes[m]['rc_by_input'].values()]
    if ok and all(not any(map(written, modes[m]['write_extent'].values())) for m in ok):
        yield f'{e}/no_writes', f'no output written in any successful mode {ok}'
    if not ok:
        yield f'{e}/never_succeeds', 'no input set succeeds in modes 0..3 or 7'
    reserved = [m for m in (4, 5, 6) if set(modes[m]['rc_by_input'].values()) != {2}]
    if reserved:
        yield f'{e}/reserved_mode', f'reserved modes {reserved} did not return INVALID_FLAGS'
    status = [m for m in (0, 1, 2) if modes[m]['status_written']]
    if status:
        names = sorted({n for m in status for n, k, _ in r['ops']
                        if k == 'status' and modes[m]['write_extent'][n]})
        yield f'{e}/status_in_numeric_mode', f'status operand {names} written in modes {status}'
    erred = [m for m in range(8) if r['modes'][m]['em']]
    controls = {mode: cc['ce'] for mode, cc in r['cc'].items() if cc['ce']}
    if erred or controls:
        yield (f'{e}/error_wrote_outputs', f'an error return changed outputs in modes {erred}; '
               f'control bits (flags bit n as 100+n) by mode {controls}')
    accessed = [m for m in (0, 1, 2) if r['sa'] >> m & 1]
    if accessed:
        yield (f'{e}/status_accessed_in_numeric_mode',
               f'a status pointer (PROT_NONE in modes 0..2) was accessed in modes {accessed}')
    nd = [m for m in range(8) if r['modes'][m]['nd']]
    if nd:
        yield f'{e}/nondeterministic', f'rc differed between canary runs in modes {nd}'
    w = wave_of(e)
    wide = sorted({n for m in range(8) for n, lanes in r['modes'][m]['wl'].items()
                   if w and lanes > w})
    if wide:
        yield f'{e}/lanes_beyond_wave', f'VGPR outputs {wide} written beyond lane {w}'


def fold():
    commit = json.load(open(path('inventory', 'upstream.lock.json')))['rocm_systems']['commit']
    names = [json.loads(l)['entry'] for l in open(path('inventory', 'db', 'entry_points.jsonl'))
             if json.loads(l)['category'] == 'arithmetic']
    rows = load_raw()
    assert [r['entry'] for r in rows] == names, 'probe table out of step with entry_points.jsonl'
    disc_dir = path('inventory', 'db', 'discrepancies')
    exp_path = os.path.join(disc_dir, 'M8.explanations.json')
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    all_modes, probes, disc = [], [], []
    for r in rows:
        modes = list(mode_records(r, commit))
        probe = probe_record(r, commit)
        all_modes.extend(modes)
        probes.append(probe)
        for subject, issue in discrepancies(r, modes):
            disc.append({'method': 'M8', 'subject': subject, 'issue': issue,
                         'explanation': explanations.get(f'M8:{subject}')})
    dump = lambda rec: json.dumps(rec, separators=(',', ':')) + '\n'
    with open(path('inventory', 'db', 'entry_modes.jsonl'), 'w') as f:
        f.writelines(map(dump, all_modes))
    with open(path('inventory', 'db', 'entry_probe.jsonl'), 'w') as f:
        f.writelines(map(dump, probes))
    with open(os.path.join(disc_dir, 'M8.jsonl'), 'w') as f:
        f.writelines(json.dumps(d) + '\n' for d in disc)
    stale = sorted(set(explanations) - {f'M8:{d["subject"]}' for d in disc})
    summary(rows, all_modes, probes, disc, stale)


def control_masks(bits):
    """[control-word mask, flags mask] (hex) of probe bit numbers (flags bit n as 100 + n)."""
    return [hex(sum(1 << b for b in bits if b < 100)),
            hex(sum(1 << (b - 100) for b in bits if b >= 100))]


def fold_combinations():
    commit = json.load(open(path('inventory', 'upstream.lock.json')))['rocm_systems']['commit']
    names = [json.loads(l)['entry'] for l in open(path('inventory', 'db', 'entry_points.jsonl'))
             if json.loads(l)['category'] == 'arithmetic']
    rows = load_raw('combinations_raw')
    assert [r['entry'] for r in rows] == names, 'combination table out of step with entry_points'
    out = []
    for r in rows:
        k = r.get('k')
        out.append({'entry': r['entry'], 'upstream_commit': commit, 'crash': 'crash' in r,
                    'combinations_probed': k['n'] if k else None,
                    'exceptions': [{'controls': control_masks(bits), 'rc': {'1': rc1, '2': rc2}}
                                   for bits, rc1, rc2 in k['x']] if k else None})
    with open(path('inventory', 'db', 'control_combinations.jsonl'), 'w') as f:
        f.writelines(json.dumps(rec, separators=(',', ':')) + '\n' for rec in out)
    probed = [x for x in out if x['exceptions'] is not None]
    print(f'control combinations: {len(out)} entries, {len(probed)} probed '
          f'({sum(x["combinations_probed"] for x in probed)} combinations), '
          f'{sum(bool(x["exceptions"]) for x in probed)} with exceptions '
          f'({sum(len(x["exceptions"]) for x in probed)}), {sum(x["crash"] for x in out)} crashed')


def summary(rows, all_modes, probes, disc, stale):
    print(f'entries probed: {len(rows)}; mode records: {len(all_modes)}')
    crashed = {m['entry'] for m in all_modes if m['crash']}
    print(f'entries with a crash: {len(crashed)}')
    print('mode support (entries per mode):')
    for m in range(8):
        hist = collections.Counter(p['mode_support'][str(m)] for p in probes)
        print(f'  mode {m}: ' + ', '.join(f'{k} {v}' for k, v in hist.most_common()))

    def resolution(matches):
        if matches is None:
            return 'crash'
        if not matches:
            return 'none (dedicated)'
        if len(matches) > 1:
            return 'several'
        return {0: 'loose only', 1: 'best-effort only', 2: 'strict only',
                3: 'strict+status only'}[matches[0]]

    for key in ('mode7_matches', 'mode7_numeric_matches'):
        coarse = collections.Counter(resolution(p[key]) for p in probes)
        print(f'{key}: ' + ', '.join(f'{k} {v}' for k, v in coarse.most_common()))
        fine = collections.Counter(tuple(p[key]) for p in probes if p[key] is not None)
        print('  by match set: ' + ', '.join(f'{list(k)} {v}' for k, v in fine.most_common()))
    dd = [m for m in all_modes if m['data_dependent_rc']]
    print(f'data-dependent rc: {len({m["entry"] for m in dd})} entries, {len(dd)} (entry, mode) '
          f'pairs; by mode ' + str(dict(sorted(collections.Counter(m['mode'] for m in dd).items()))))
    for mode in (0, 7):
        ext = collections.Counter(v for m in all_modes if m['mode'] == mode and m.get('read_extent')
                                  for v in m['read_extent'].values())
        varies = sum(len(m.get('read_extent_varies', [])) for m in all_modes if m['mode'] == mode)
        print(f'read extent (VGPRs per input operand), mode {mode}: '
              + ', '.join(f'{k}:{v}' for k, v in sorted(ext.items())) + f'; data-dependent {varies}')
    wext = collections.Counter(v[0] for m in all_modes if m['mode'] == 0 and m['write_extent']
                               for v in m['write_extent'].values() if isinstance(v, list))
    print('write extent (VGPRs per VGPR output), mode 0: '
          + ', '.join(f'{k}:{v}' for k, v in sorted(wext.items())))
    for mode in ('0', '2'):
        acc = [p['accepted_controls'][mode] for p in probes if p['accepted_controls']]
        null = sum(a is None for a in acc)
        forced = sum(1 for a in acc if a and any(
            a[k] and a[k]['unsupported'] for k in ('instruction_flags', 'flags')))
        print(f'accepted_controls mode {mode}: null (default rc != 0) {null}; '
              f'some bit forces rc 1/3 {forced}')
    forced = sum(1 for p in probes if p['accepted_controls'] and any(
        a and a[k] and a[k]['unsupported'] for a in p['accepted_controls'].values()
        for k in ('instruction_flags', 'flags')))
    print(f'entries where a valid-looking control bit forces rc 1/3 (mode 0 or 2): {forced}')
    kinds = {r['entry']: {n: k for n, k, _ in r['ops']} for r in rows if 'ops' in r}
    read0 = collections.Counter(kinds[p['entry']][n] for p in probes for n in p['reads_output'])
    print(f'reads_output, mode 0: {sum(read0.values())} operands ({dict(read0)}) in '
          f'{sum(1 for p in probes if p["reads_output"])} entries; per-mode differences in '
          f'{sum(1 for p in probes if p["reads_output_by_mode"])} entries')
    oext = [(m['entry'], n, v, m['output_value_extent'][n]) for m in all_modes
            if m['mode'] == 0 and m.get('output_read_extent')
            for n, v in m['output_read_extent'].items()]
    print(f'output extents, mode 0: guard-page {collections.Counter(v for _, _, v, _ in oext)}; '
          f'value extent below guard extent for {sum(1 for x in oext if x[3] < x[2])} operands')
    for key in ('mode7_matches_seeded', 'mode_support_seeded'):
        print(f'{key} differing from the canary runs: {sum(1 for p in probes if key in p)}')
    classes = collections.Counter(d['subject'].rsplit('/', 1)[1] for d in disc)
    unexplained = [d['subject'] for d in disc if not d['explanation']]
    print(f'M8 discrepancies: {len(disc)} ' + str(dict(classes)) + f'; unexplained {len(unexplained)}')
    for s in unexplained[:40]:
        print(f'  unexplained: {s}')
    if stale:
        print(f'stale explanations (no matching row): {stale[:20]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--chunk', type=int, default=8)
    ap.add_argument('--fold-only', action='store_true')
    ap.add_argument('--combinations', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    if not args.fold_only:
        run(build(), args.jobs, args.chunk, args.combinations)
        print(f'probe run: {time.time() - t0:.0f} s')
    if args.combinations:
        fold_combinations()
    else:
        fold()


if __name__ == '__main__':
    main()
