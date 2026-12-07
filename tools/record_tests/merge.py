#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""V1: merge per-binary recordings into vectors, the manifest and the V1 discrepancies.

Reads RUN_DIR/out/<binary>/<binary>.<pid>.{rec,stats.json,mis} (recorder.cpp) for the
executables of RUN_DIR/run_tests.txt, in sorted binary order, and writes
  VECTORS/<family>.jsonl.gz      format v1 records (docs/vector-format.md), in first-occurrence
                                 order; gzip with mtime 0
  MANIFEST                       counts, hashes, coverage, drops, mismatches, gtest comparison
                                 of the plain and recorded runs
  DISCREPANCIES/V1.jsonl         one row per (entry, mode, category, nature of the difference)
                                 for category simd in an exact mode (1, 2, 3, 7), for level0 in
                                 any mode, and for aliased_unverified in an exact mode; with the
                                 count and one example; explanations from V1.explanations.json
                                 ({"V1:<subject>": {"issue", "explanation"}}, attached only when
                                 the issue text matches)
  RUN_DIR/mismatch_samples.jsonl up to 4 samples per (entry, mode, category, nature)

Mismatch categories (recorder.cpp), decided per call:
  aliased_outputs, aliased_partial  test operands overlap (two outputs, or an input partially
                     overlapping an output) and a CPU level 0 re-run with the same overlap
                     layout reproduces the test's result: the separate-operand reference
                     differs by construction
  aliased_unverified the overlap layout could not be re-run
  nan_freedom        a NaN-free call (docs/SPEC.md section 3; the entry's nan_freedom in
                     semantic_mapping.jsonl, per-call and mode 1 only when strict rejects the
                     call) whose results differ only in output elements that are NaN in both
                     under the operand's nan_layout, in active lanes, with equal rc and status;
                     counted per mode (nan_freedom_calls_by_mode), never a V1 row. Every level0
                     or simd mismatch with such a NaN-only difference, free or not, is counted per
                     entry and mode in nan_only_calls_by_entry (evidence for entries whose
                     Compatibility promises NaN priority)
  simd_loose_fallback  a Best-effort or Compatibility call whose level-0 result equals Loose at
                     level 0 and whose test result equals Loose at the test's level; for
                     Best-effort, strict must also reject the call
  invalid_cpu_level  the test passed a CPU level above Zen 4
  level0, simd       anything else, by the test's CPU level (compared with the overlap-layout
                     re-run when operands overlap)
Mode 0 is Loose, so its simd mismatches are only counted.

Each binary already deduplicated its calls and applied the caps (64 records per entry, mode
and control word; 2,000 per entry); the merge applies the same rule across binaries on the
recorder's 128-bit key of (entry, flags, instruction_flags, exec, in).

Usage: merge.py [--run-dir DIR] [--vectors DIR] [--manifest FILE] [--discrepancies DIR]
                [--explanations FILE]      (defaults: this repository's locations)
"""
import argparse
import collections
import glob
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP_KEY, CAP_ENTRY = 64, 2000
EXACT_MODES = (1, 2, 3, 7)


def path(*parts):
    return os.path.join(ROOT, *parts)


def gtest_results(p):
    """{suite.test: 'pass'|'fail'|'skip'} from a gtest JSON report, or None if missing."""
    if not os.path.exists(p):
        return None
    with open(p) as f:
        doc = json.load(f)
    out = {}
    for suite in doc.get('testsuites', []):
        for t in suite.get('testsuite', []):
            key = f"{suite['name']}.{t['name']}"
            if t.get('failures'):
                out[key] = 'fail'
            elif t.get('result') == 'SKIPPED' or t.get('status') == 'NOTRUN':
                out[key] = 'skip'
            else:
                out[key] = 'pass'
    return out


def dump_manifest(manifest):
    """JSON with one-space indentation, except one line per entry in the per-entry maps."""
    compact = {'records_by_entry', 'not_recorded_by_entry', 'nan_only_calls_by_entry'}
    parts = []
    for k, v in manifest.items():
        if k in compact and v:
            body = ',\n'.join(f'  {json.dumps(e)}: {json.dumps(x, separators=(", ", ": "))}'
                              for e, x in v.items())
            text = '{\n' + body + '\n }'
        else:
            text = json.dumps(v, indent=1).replace('\n', '\n ')
        parts.append(f' {json.dumps(k)}: {text}')
    return '{\n' + ',\n'.join(parts) + '\n}\n'


def is_row(mode, category):
    return (category == 'level0' or
            (mode in EXACT_MODES and category in ('simd', 'aliased_unverified')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', default=path('build', 'record'))
    ap.add_argument('--vectors', default=path('vectors', 'upstream'))
    ap.add_argument('--manifest', default=path('inventory', 'upstream_vectors.manifest.json'))
    ap.add_argument('--discrepancies', default=path('inventory', 'db', 'discrepancies'))
    ap.add_argument('--explanations',
                    default=path('inventory', 'db', 'discrepancies', 'V1.explanations.json'))
    args = ap.parse_args()
    rec_dir = args.run_dir
    names = sorted(os.path.basename(l.strip())
                   for l in open(os.path.join(rec_dir, 'run_tests.txt')) if l.strip())
    entries = {}
    for line in open(path('inventory', 'db', 'entry_points.jsonl')):
        r = json.loads(line)
        if r['category'] == 'arithmetic':
            entries[r['entry']] = r
    commit = json.load(open(path('inventory', 'upstream.lock.json')))['rocm_systems']['commit']

    # ---- per-binary statistics
    calls = collections.Counter()           # (entry, mode)
    calls_simd = collections.Counter()      # (entry, mode), test CPU level != 0
    nan_only = collections.Counter()        # (entry, mode), NaN-only level0/simd mismatches
    levels = collections.Counter()
    mismatch = collections.Counter()        # (entry, mode, category, nature)
    fails = collections.Counter()           # (entry, reason)
    extended = collections.Counter()        # (entry, operand)
    clipped = collections.Counter()
    shrunk = collections.Counter()
    alias = collections.Counter()           # (entry, reproduced | differs | unverified)
    status_low = collections.Counter()
    dup_bin = collections.Counter()
    cap_bin = collections.Counter()
    nested = 0
    missing = []
    for name in names:
        stats = sorted(glob.glob(os.path.join(rec_dir, 'out', name, f'{name}.*.stats.json')))
        if not stats:
            missing.append(name)
        for sp in stats:
            s = json.load(open(sp))
            nested += s['nested']
            for lvl, n in s['levels'].items():
                levels[int(lvl)] += n
            for e, r in s['entries'].items():
                for m in range(8):
                    calls[(e, m)] += r['calls'][m]
                    calls_simd[(e, m)] += r['calls_simd'][m]
                    nan_only[(e, m)] += r['nan_only'][m]
                for k, n in r['mismatch'].items():
                    m, cat, nat = k.split('/', 2)
                    mismatch[(e, int(m), cat, nat)] += n
                for k, n in r['fail'].items():
                    fails[(e, k)] += n
                for k, n in r['extended'].items():
                    extended[(e, k)] += n
                for k, n in r['clipped'].items():
                    clipped[(e, k)] += n
                for k, n in r['shrunk'].items():
                    shrunk[(e, k)] += n
                for k, n in r['alias'].items():
                    alias[(e, k)] += n
                status_low[e] += r['status_low_mode']
                dup_bin[e] += r['dup']
                cap_bin[e] += r['cap']

    # ---- merge records
    kept = set()
    per_key = collections.Counter()
    per_entry = collections.Counter()
    dup_merge = collections.Counter()
    cap_merge = collections.Counter()
    by_family = collections.defaultdict(list)
    rec_mismatch = collections.Counter()     # kept records with baseline_matches_test false
    rec_by_entry = collections.defaultdict(lambda: [0] * 8)
    for name in names:
        for rp in sorted(glob.glob(os.path.join(rec_dir, 'out', name, f'{name}.*.rec'))):
            with open(rp) as f:
                for line in f:
                    key, entry, mode, ctrl, js = line.rstrip('\n').split('\t', 4)
                    if key in kept:
                        dup_merge[entry] += 1
                        continue
                    ck = (entry, mode, ctrl)
                    if per_key[ck] >= CAP_KEY or per_entry[entry] >= CAP_ENTRY:
                        cap_merge[entry] += 1
                        continue
                    per_key[ck] += 1
                    per_entry[entry] += 1
                    kept.add(key)
                    by_family[entries[entry]['family']].append(js)
                    rec_by_entry[entry][int(mode)] += 1
                    if '"baseline_matches_test":false' in js:
                        rec_mismatch[int(mode)] += 1

    vec_dir = args.vectors
    os.makedirs(vec_dir, exist_ok=True)
    for old in glob.glob(os.path.join(vec_dir, '*.jsonl.gz')):
        os.remove(old)
    files = {}
    for fam in sorted(by_family):
        fp = os.path.join(vec_dir, f'{fam}.jsonl.gz')
        with open(fp, 'wb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=6) as gz:
                for js in by_family[fam]:
                    gz.write(js.encode() + b'\n')
        h = hashlib.sha256()
        with open(fp, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        files[f'{fam}.jsonl.gz'] = {'records': len(by_family[fam]), 'sha256': h.hexdigest(),
                                    'bytes': os.path.getsize(fp)}

    # ---- samples and discrepancies
    samples = []
    for name in names:
        for mp in sorted(glob.glob(os.path.join(rec_dir, 'out', name, f'{name}.*.mis'))):
            samples += [json.loads(l) for l in open(mp)]
    with open(os.path.join(rec_dir, 'mismatch_samples.jsonl'), 'w') as f:
        for s in samples:
            f.write(json.dumps(s, sort_keys=True) + '\n')

    first_sample = {}
    for s in samples:
        k = (s['record']['entry'], s['mode'], s['category'], s['nature'])
        first_sample.setdefault(k, s)
    rows = []
    for (e, m, cat, nat), n in sorted(mismatch.items()):
        if not is_row(m, cat):
            continue
        s = first_sample.get((e, m, cat, nat))
        example = None
        if s:
            r = s['record']
            example = {'test': r['src']['test'], 'cpu_level_in_test': s['cpu_level'],
                       'flags': r['flags'], 'layout': s['layout'],
                       'rc_test': s['rc_test'], 'rc_baseline': s['rc_baseline']}
            for k in ('instruction_flags', 'exec'):
                if k in r:
                    example[k] = r[k]
            for k in ('first_difference', 'diagnosis'):
                if k in s:
                    example[k] = s[k]
        rows.append({'method': 'V1', 'subject': f'{e}/mode{m}/{cat}/{nat}',
                     'issue': (f'{n} of {calls[(e, m)]} mode-{m} calls differ from the CPU level 0 '
                               f're-execution (category {cat}, difference {nat})'),
                     'count': n, 'example': example})
    disc_dir = args.discrepancies
    os.makedirs(disc_dir, exist_ok=True)
    exp_path = args.explanations
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    stale = []
    for r in rows:
        x = explanations.get(f"V1:{r['subject']}")
        ok = isinstance(x, dict) and x.get('issue') == r['issue']
        r['explanation'] = x['explanation'] if ok else None
        if x is not None and not ok:
            stale.append(r['subject'])
    unused = sorted(set(explanations) - {f"V1:{r['subject']}" for r in rows})
    with open(os.path.join(disc_dir, 'V1.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')

    # ---- gtest comparison
    gt = {'binaries': len(names), 'tests': 0, 'plain_passed': 0, 'recorded_passed': 0,
          'differences': [], 'exit_codes': {}}
    runs = {}
    runs_path = os.path.join(rec_dir, 'gtest', 'runs.tsv')
    if os.path.exists(runs_path):
        for line in open(runs_path):
            kind, name, rc, secs = line.rstrip('\n').split('\t')
            runs[(kind, name)] = (int(rc), float(secs))
    for name in names:
        plain = gtest_results(os.path.join(rec_dir, 'gtest', 'plain', f'{name}.json'))
        recd = gtest_results(os.path.join(rec_dir, 'gtest', 'record', f'{name}.json'))
        if plain is None or recd is None:
            gt['differences'].append(f'{name}: missing gtest report')
            continue
        gt['tests'] += len(plain)
        gt['plain_passed'] += sum(v == 'pass' for v in plain.values())
        gt['recorded_passed'] += sum(v == 'pass' for v in recd.values())
        for t in sorted(set(plain) | set(recd)):
            if plain.get(t) != recd.get(t):
                gt['differences'].append(f'{name}:{t}: plain {plain.get(t)}, recorded {recd.get(t)}')
        for kind in ('plain', 'record'):
            rc = runs.get((kind, name), (None, 0))[0]
            if rc != 0:
                gt['exit_codes'][f'{kind}:{name}'] = rc
    gt['identical'] = not gt['differences'] and not gt['exit_codes']

    # ---- manifest
    exercised = sorted({e for (e, m), n in calls.items() if n})
    recorded = {e for e in per_entry}
    by_mode = collections.Counter()
    by_cat = collections.Counter()
    exact_calls = collections.Counter()
    by_mode_cat = collections.Counter()
    by_nature = collections.Counter()
    for (e, m, cat, nat), n in mismatch.items():
        by_mode[m] += n
        by_cat[cat] += n
        by_mode_cat[(m, cat)] += n
        by_nature[(cat, nat)] += n
        if m in EXACT_MODES:
            exact_calls[cat] += n
    alias_total = collections.Counter()
    for (e, k), n in alias.items():
        alias_total[k] += n
    fam_drop = collections.defaultdict(lambda: collections.Counter())
    for e in entries:
        fam = entries[e]['family']
        fam_drop[fam]['duplicate'] += dup_bin[e] + dup_merge[e]
        fam_drop[fam]['cap'] += cap_bin[e] + cap_merge[e]
    manifest = {
        'format': 1,
        'upstream_commit': commit,
        'reference': 'each recorded call re-executed with CPU level 0 (flags bits 3..0 cleared)',
        'caps': {'per_entry_mode_control': CAP_KEY, 'per_entry': CAP_ENTRY},
        'files': files,
        'totals': {
            'binaries': len(names),
            'binaries_without_stats': missing,
            'calls_seen': sum(calls.values()),
            'calls_by_test_cpu_level': {str(k): v for k, v in sorted(levels.items())},
            'nested_calls': nested,
            'records': sum(v['records'] for v in files.values()),
            'bytes_gz': sum(v['bytes'] for v in files.values()),
            'dropped_duplicate': sum(dup_bin.values()) + sum(dup_merge.values()),
            'dropped_by_cap': sum(cap_bin.values()) + sum(cap_merge.values()),
            'dropped_by_cap_in_binaries': sum(cap_bin.values()),
            'dropped_by_cap_in_merge': sum(cap_merge.values()),
            'not_recorded': {k: sum(n for (e, r), n in fails.items() if r == k)
                             for k in sorted({r for _, r in fails})},
        },
        'dropped_by_family': {f: dict(sorted(c.items())) for f, c in sorted(fam_drop.items())},
        'not_recorded_by_entry': {f'{e}/{r}': n for (e, r), n in sorted(fails.items())},
        'entries': {
            'arithmetic': len(entries),
            'exercised': len(exercised),
            'recorded': len(recorded),
            'not_exercised': sorted(set(entries) - set(exercised)),
            'exercised_not_recorded': sorted(set(exercised) - recorded),
        },
        'extents': {
            'calls_extended': sum(extended.values()),
            'calls_clipped': sum(clipped.values()),
            'calls_shrunk': sum(shrunk.values()),
            'extended_by_operand': {f'{e}/{o}': n for (e, o), n in sorted(extended.items())},
            'clipped_by_operand': {f'{e}/{o}': n for (e, o), n in sorted(clipped.items())},
            'status_accessed_in_modes_0_2': {e: n for e, n in sorted(status_low.items()) if n},
        },
        'baseline_matches_test_false': {
            'calls_by_mode': {str(m): by_mode[m] for m in range(8)},
            'calls_by_category': dict(sorted(by_cat.items())),
            'calls_by_mode_and_category': {f'{m}/{c}': n for (m, c), n in sorted(by_mode_cat.items())},
            'calls_by_category_and_nature': {f'{c}/{n}': k for (c, n), k in sorted(by_nature.items())},
            'nan_freedom_calls_by_mode': {str(m): by_mode_cat[(m, 'nan_freedom')] for m in range(8)},
            'calls_in_exact_modes_by_category': dict(sorted(exact_calls.items())),
            'overlapping_operand_calls_rerun_with_test_layout': dict(sorted(alias_total.items())),
            'calls_with_nonzero_test_cpu_level_by_mode': {
                str(m): sum(n for (e, mm), n in calls_simd.items() if mm == m) for m in range(8)},
            'records_by_mode': {str(m): rec_mismatch[m] for m in range(8)},
            'discrepancy_rows': len(rows),
        },
        'gtest': gt,
        # Level0/simd mismatches whose differences are NaN-only under nan_layout, per entry and
        # mode, whether or not the call is NaN-free (read by tools/report.py for finding U4).
        'nan_only_calls_by_entry': {
            e: {str(m): nan_only[(e, m)] for m in range(8) if nan_only[(e, m)]}
            for e in sorted({e for (e, m), n in nan_only.items() if n})},
        # Kept records per entry and semantics mode, for every entry with at least one record
        # (read by tools/build_mapping.py as verification.upstream_vectors).
        'records_by_entry': {e: {'total': sum(v), 'by_mode': {str(m): v[m] for m in range(8)}}
                             for e, v in sorted(rec_by_entry.items())},
    }
    with open(args.manifest, 'w') as f:
        f.write(dump_manifest(manifest))

    t = manifest['totals']
    print(f"calls {t['calls_seen']}, records {t['records']} ({t['bytes_gz']} bytes gz), "
          f"dropped duplicate {t['dropped_duplicate']}, by cap {t['dropped_by_cap']}, "
          f"not recorded {t['not_recorded']}")
    print(f"entries exercised {len(exercised)} of {len(entries)}, recorded {len(recorded)}")
    print(f"mismatches by mode {dict(by_mode)}, by category {dict(by_cat)}; overlap re-runs "
          f"{dict(alias_total)}; V1 rows {len(rows)}, "
          f"unexplained {sum(1 for r in rows if not r['explanation'])}")
    print(f"gtest: {gt['tests']} tests, plain passed {gt['plain_passed']}, recorded passed "
          f"{gt['recorded_passed']}, differences {len(gt['differences'])}, "
          f"nonzero exits {gt['exit_codes']}")
    if stale:
        print(f'stale explanations (issue changed): {stale[:20]}')
    if unused:
        print(f'unused explanations: {unused[:20]}')
    return 0 if gt['identical'] and not missing else 1


if __name__ == '__main__':
    sys.exit(main())
