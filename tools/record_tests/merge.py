#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""V1: merge per-binary recordings into vectors, the manifest and the V1 discrepancies.

Reads build/record/out/<binary>/<binary>.<pid>.{rec,stats.json,mis} (recorder.cpp) for the
executables of build/record/tests.txt, in sorted binary order, and writes
  vectors/upstream/<family>.jsonl.gz          format v1 records (docs/vector-format.md), in
                                              first-occurrence order; gzip with mtime 0
  inventory/upstream_vectors.manifest.json    counts, hashes, coverage, drops, mismatches,
                                              gtest comparison of plain vs recorded runs
  inventory/db/discrepancies/V1.jsonl         SIMD-vs-baseline mismatches (category simd) in
                                              exact modes (1, 2, 3, and 7 unless M8 shows it
                                              resolving to loose) and any mismatch of a
                                              CPU-level-0 test call (category level0);
                                              explanations from V1.explanations.json
                                              ({"V1:<subject>": {"issue", "explanation"}},
                                              attached only when the issue text matches)
  build/record/mismatch_samples.jsonl         up to 4 samples per (entry, mode, category)

Mismatch categories (recorder.cpp): aliased_outputs (two output ranges of the test call
overlap, so the result depends on store order and the separate-operand reference differs by
construction), aliased_partial (an input partially overlaps an output, outside the aliasing
contract), invalid_cpu_level (the test passed a CPU level above Zen 4), simd_loose_fallback (a
Best-effort/Compatibility call that strict rejects and whose result equals Loose on both
paths, i.e. the call resolved to Loose), level0 and simd (anything else, by the test's CPU
level). Only simd in exact modes and level0 are discrepancies; all are counted.

Each binary already deduplicated its calls and applied the caps (64 records per entry, mode
and control word; 2,000 per entry); the merge applies the same rule across binaries on the
recorder's 128-bit key of (entry, flags, instruction_flags, exec, in).

Usage: merge.py
"""
import collections
import glob
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_wrappers import mode7_class  # noqa: E402

CAP_KEY, CAP_ENTRY = 64, 2000
EXACT7 = {'R7_EXACT', 'R7_BEST_EFFORT', 'R7_DEDICATED'}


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


def main():
    rec_dir = path('build', 'record')
    names = [os.path.basename(l.strip()) for l in open(os.path.join(rec_dir, 'tests.txt'))
             if l.strip()]
    entries = {}
    for line in open(path('inventory', 'db', 'entry_points.jsonl')):
        r = json.loads(line)
        if r['category'] == 'arithmetic':
            entries[r['entry']] = r
    resolve7 = {}
    for line in open(path('inventory', 'db', 'entry_probe.jsonl')):
        r = json.loads(line)
        resolve7[r['entry']] = mode7_class(r['mode7_matches'])
    commit = json.load(open(path('inventory', 'upstream.lock.json')))['rocm_systems']['commit']

    # ---- per-binary statistics
    calls = collections.Counter()           # (entry, mode)
    calls_simd = collections.Counter()      # (entry, mode), test CPU level != 0
    levels = collections.Counter()
    mismatch = collections.Counter()        # (entry, mode, category)
    fails = collections.Counter()           # (entry, reason)
    extended = collections.Counter()        # (entry, operand)
    clipped = collections.Counter()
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
                for k, n in r['mismatch'].items():
                    m, cat = k.split('/', 1)
                    mismatch[(e, int(m), cat)] += n
                for k, n in r['fail'].items():
                    fails[(e, k)] += n
                for k, n in r['extended'].items():
                    extended[(e, k)] += n
                for k, n in r['clipped'].items():
                    clipped[(e, k)] += n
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
                    if '"baseline_matches_test":false' in js:
                        rec_mismatch[int(mode)] += 1

    vec_dir = path('vectors', 'upstream')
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

    def exact(entry, mode):
        return mode in (1, 2, 3) or (mode == 7 and resolve7[entry] in EXACT7)

    rows = []
    for (e, m, cat), n in sorted(mismatch.items()):
        if not ((cat == 'simd' and exact(e, m)) or cat == 'level0'):
            continue
        res = f', Compatibility resolution {resolve7[e]}' if m == 7 else ''
        rows.append({'method': 'V1', 'subject': f'{e}/mode{m}/{cat}',
                     'issue': (f'{n} of {calls[(e, m)]} calls in mode {m}{res} differ from the CPU '
                               f'level 0 re-execution (category {cat})')})
    disc_dir = path('inventory', 'db', 'discrepancies')
    exp_path = os.path.join(disc_dir, 'V1.explanations.json')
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
    for (e, m, cat), n in mismatch.items():
        by_mode[m] += n
        by_cat[cat] += n
        by_mode_cat[(m, cat)] += n
        if exact(e, m):
            exact_calls[cat] += n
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
            'extended_by_operand': {f'{e}/{o}': n for (e, o), n in sorted(extended.items())},
            'clipped_by_operand': {f'{e}/{o}': n for (e, o), n in sorted(clipped.items())},
            'status_accessed_in_modes_0_2': {e: n for e, n in sorted(status_low.items()) if n},
        },
        'baseline_matches_test_false': {
            'calls_by_mode': {str(m): by_mode[m] for m in range(8)},
            'calls_by_category': dict(sorted(by_cat.items())),
            'calls_by_mode_and_category': {f'{m}/{c}': n for (m, c), n in sorted(by_mode_cat.items())},
            'calls_in_exact_modes_by_category': dict(sorted(exact_calls.items())),
            'calls_with_nonzero_test_cpu_level_by_mode': {
                str(m): sum(n for (e, mm), n in calls_simd.items() if mm == m) for m in range(8)},
            'records_by_mode': {str(m): rec_mismatch[m] for m in range(8)},
            'discrepancy_rows': len(rows),
        },
        'gtest': gt,
    }
    with open(path('inventory', 'upstream_vectors.manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1, sort_keys=False)
        f.write('\n')

    t = manifest['totals']
    print(f"calls {t['calls_seen']}, records {t['records']} ({t['bytes_gz']} bytes gz), "
          f"dropped duplicate {t['dropped_duplicate']}, by cap {t['dropped_by_cap']}, "
          f"not recorded {t['not_recorded']}")
    print(f"entries exercised {len(exercised)} of {len(entries)}, recorded {len(recorded)}")
    print(f"mismatches by mode {dict(by_mode)}, by category {dict(by_cat)}; V1 rows {len(rows)}, "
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
