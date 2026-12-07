#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate the Phase 0 inventory database and the generated reports.

Checks (each printed as "ok"/"FAIL" with its numbers; exit status 1 on any failure):
  cardinality       4,067 M1 declarations (4,064 arithmetic); impl/closure/semantic_mapping one
                    record per declaration; entry_probe one per arithmetic entry; entry_modes and
                    dynamic_closure 4,064 x 8; gfx1250_coverage one per gfx1250_instructions record,
                    instruction names unique
  commit            every record's upstream_commit (and stats.json's, and the V1 manifest's when
                    present) equals inventory/upstream.lock.json rocm_systems.commit; tables
                    without the field are reported
  entry-coverage    every entry is present in every per-entry table and nowhere else
  closure           no unresolved external; every dynamic (M5b) function lies in the entry's static
                    (M5) closure and every libm call in its libm_shipped
  gfx1250-names     every rj_arith_* name M7 records (rj_direct, rj_wave32_reachable,
                    rj_via_helpers, rj_via_helpers_other_arch_suspect) is an M1 declaration
  discrepancies     every row of every discrepancies/<METHOD>.jsonl has an explanation
  mapping           semantic_mapping covers every entry; tiers, classes and gap references are
                    well formed; text-tier modes have entry-level evidence
  gaps              G1-G6 present; generated rows reference existing (entry, mode) pairs; the G4
                    triples reproduce the M5b m8_outputs:nan_only counts
  primitives        every M5 function is attached to at most one primitive
  stats             reports/stats.json: unique names, integer 0 <= numerator <= denominator > 0;
                    every "N / D (P%)" in reports/*.md is a recorded statistic of that report with P
                    = 100 N / D to one decimal; no other percentage in the reports; every report
                    starts with the generated-file marker at the pinned commit
  size              every JSONL under inventory/db is below 15 MB

Usage: validate_inventory.py [INVENTORY_DIR] [--reports DIR]
  INVENTORY_DIR defaults to inventory/ of this repository.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIERS = {'hw-captured', 'inherited-model', 'isa-identity', 'loose', 'rejected', 'unknown'}
CLASSES = {'rj-arith/exact', 'rj-arith/compat-only', 'rj-arith/host-dependent', 'vm-arith',
           'non-arith', 'unclassified'}
STAT = re.compile(r'(\d[\d,]*) / (\d[\d,]*) \((\d+\.\d)%\)')
MAX_BYTES = 15_000_000


def jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


class Checker:
    def __init__(self):
        self.failed = 0

    def check(self, name, ok, detail):
        print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
        self.failed += not ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inventory', nargs='?', default=os.path.join(ROOT, 'inventory'))
    ap.add_argument('--reports', default=os.path.join(ROOT, 'reports'))
    args = ap.parse_args()
    inv, db = args.inventory, os.path.join(args.inventory, 'db')
    C = Checker()
    commit = json.load(open(os.path.join(inv, 'upstream.lock.json')))['rocm_systems']['commit']
    names = ['entry_points', 'impl', 'functions', 'closure', 'entry_modes', 'entry_probe',
             'dynamic_closure', 'gfx1250_instructions', 'semantic_mapping', 'primitives', 'gaps',
             'gfx1250_coverage']
    t = {n: jsonl(os.path.join(db, n + '.jsonl')) for n in names}
    eps = [r['entry'] for r in t['entry_points']]
    arith = [r['entry'] for r in t['entry_points'] if r['category'] == 'arithmetic']

    # cardinality
    gfx_names = [r['instruction'] for r in t['gfx1250_instructions']]
    card = {
        'entry_points': (len(eps), 4067), 'arithmetic': (len(arith), 4064),
        'impl': (len(t['impl']), len(eps)), 'closure': (len(t['closure']), len(eps)),
        'semantic_mapping': (len(t['semantic_mapping']), len(eps)),
        'entry_probe': (len(t['entry_probe']), len(arith)),
        'entry_modes': (len(t['entry_modes']), len(arith) * 8),
        'dynamic_closure': (len(t['dynamic_closure']), len(arith) * 8),
        'gfx1250_coverage': (len(t['gfx1250_coverage']), len(gfx_names)),
        'gfx1250_instructions unique': (len(set(gfx_names)), len(gfx_names)),
    }
    for k, (got, want) in card.items():
        C.check(f'cardinality {k}', got == want, f'{got:,} (expected {want:,})')

    # commit
    for n, rows in t.items():
        has = [r for r in rows if 'upstream_commit' in r]
        if not has:
            if n == 'functions':
                print(f'info commit functions: no upstream_commit field in {len(rows):,} records '
                      '(M5 ids are keyed through closure.jsonl, which carries it)')
            else:
                C.check(f'commit {n}', False, 'no upstream_commit field')
            continue
        bad = sum(1 for r in rows if r.get('upstream_commit') != commit)
        C.check(f'commit {n}', bad == 0, f'{len(rows) - bad:,} / {len(rows):,} records at {commit[:12]}')
    mpath = os.path.join(inv, 'upstream_vectors.manifest.json')
    if os.path.exists(mpath):
        m = json.load(open(mpath))
        C.check('commit upstream_vectors.manifest', m.get('upstream_commit') == commit,
                str(m.get('upstream_commit')))
    else:
        print('info upstream_vectors.manifest.json absent (V1 pending)')

    # entry coverage
    def keyset(rows, mode=False):
        return collections.Counter((r['entry'], r['mode']) if mode else r['entry'] for r in rows)
    want_all = collections.Counter(eps)
    want_ar = collections.Counter(arith)
    want_mode = collections.Counter((e, m) for e in arith for m in range(8))
    for n, want, mode in (('impl', want_all, False), ('closure', want_all, False),
                          ('semantic_mapping', want_all, False), ('entry_probe', want_ar, False),
                          ('entry_modes', want_mode, True), ('dynamic_closure', want_mode, True)):
        got = keyset(t[n], mode)
        C.check(f'entry-coverage {n}', got == want,
                f'missing {len(want - got)}, extra or duplicate {len(got - want)}')

    # closure
    closure = {r['entry']: r for r in t['closure']}
    unresolved = [e for e, r in closure.items() if r['external'].get('unresolved')]
    C.check('closure unresolved externals', not unresolved, f'{len(unresolved)} entries')
    outside, libm_out = [], []
    for r in t['dynamic_closure']:
        c = closure[r['entry']]
        if not set(r['functions']) <= set(c['functions']):
            outside.append((r['entry'], r['mode']))
        if not set(r['libm_called'] or ()) <= set(c['libm_shipped']):
            libm_out.append((r['entry'], r['mode']))
    C.check('closure dynamic subset of static', not outside,
            f'{len(t["dynamic_closure"]) - len(outside):,} / {len(t["dynamic_closure"]):,} (entry, '
            f'mode) records inside; first violations {outside[:3]}')
    C.check('closure dynamic libm subset of libm_shipped', not libm_out, f'{len(libm_out)} violations')

    # gfx1250 names
    known = set(eps)
    bad = set()
    for r in t['gfx1250_instructions']:
        for e in (r['rj_direct'] + r['rj_wave32_reachable'] + list(r['rj_via_helpers'])
                  + list(r['rj_via_helpers_other_arch_suspect'])):
            if e not in known:
                bad.add((r['instruction'], e))
    C.check('gfx1250-names', not bad, f'{len(bad)} unknown names {sorted(bad)[:3]}')

    # discrepancies
    for p in sorted(glob.glob(os.path.join(db, 'discrepancies', '*.jsonl'))):
        rows = jsonl(p)
        un = [r.get('subject', r.get('entry')) for r in rows if not r.get('explanation')]
        C.check(f'discrepancies {os.path.basename(p)}', not un,
                f'{len(rows) - len(un):,} / {len(rows):,} rows explained; unexplained {un[:3]}')

    # mapping
    mapping = {r['entry']: r for r in t['semantic_mapping']}
    gap_ids = {g['id'] for g in t['gaps']}
    problems = []
    for e, r in mapping.items():
        for key in ('signature', 'declared_at', 'defined_at', 'body_sha256', 'forwards_to', 'wave',
                    'arch_suffix', 'mnemonic', 'architectures', 'gfx1250_instructions', 'modes',
                    'operands', 'closure', 'primitives', 'gaps', 'lean', 'verification'):
            if key not in r:
                problems.append((e, f'missing {key}'))
        if r['utility']:
            continue
        for m, mm in r['modes'].items():
            q = mm['qualification']
            if q['tier'] not in TIERS:
                problems.append((e, f'mode {m} tier {q["tier"]}'))
            if q['evidence'] == 'qualification_text':
                if q['tier'] != r['qualification_text']['tier']:
                    problems.append((e, f'mode {m} text tier differs'))
                if q['tier'] != 'unknown' and not r['qualification_text']['evidence']:
                    problems.append((e, f'mode {m} text tier without evidence'))
            elif not q['evidence'] or not all(x.get('at') and x.get('quote') for x in q['evidence']):
                problems.append((e, f'mode {m} evidence'))
            for gid in mm.get('gaps', []):
                if gid not in gap_ids:
                    problems.append((e, f'unknown gap {gid}'))
        if set(r['gaps']) != {g for mm in r['modes'].values() for g in mm.get('gaps', [])}:
            problems.append((e, 'gap union'))
    for c in t['gfx1250_coverage']:
        if c['class_final'] not in CLASSES:
            problems.append((c['instruction'], c['class_final']))
    C.check('mapping', not problems, f'{len(mapping):,} records; problems {problems[:5]}')

    # gaps
    static = sorted(g['id'] for g in t['gaps'] if g['kind'] == 'gap')
    C.check('gaps G1-G6', static == [f'G{i}' for i in range(1, 7)], str(static))
    pairs = {(e, m) for e in arith for m in range(8)}
    gen = [g for g in t['gaps'] if g.get('entry') is not None]
    bad = [g['id'] for g in gen if (g['entry'], g['mode']) not in pairs]
    C.check('gaps generated rows reference (entry, mode)', not bad, f'{len(gen):,} rows; bad {bad[:3]}')
    m5b = [r for r in jsonl(os.path.join(db, 'discrepancies', 'M5b.jsonl'))
           if r['subject'] == 'm8_outputs:nan_only']
    nan = [g for g in gen if g['kind'] == 'nan-payload']
    got = (sum(len(g['input_sets']) for g in nan), len({g['entry'] for g in nan}))
    if m5b:
        n, k = map(int, re.search(r'in (\d+) \(entry, mode, input set\) triples over (\d+) entries',
                                  m5b[0]['issue']).groups())
        C.check('gaps G4 triples equal M5b nan_only', got == (n, k), f'{got} vs M5b {(n, k)}')
    else:
        C.check('gaps G4 triples equal M5b nan_only', not nan, f'no M5b row, {len(nan)} G4 rows')

    # primitives
    seen = collections.Counter(i for p in t['primitives'] for i in p['functions'])
    multi = [i for i, c in seen.items() if c > 1]
    C.check('primitives single attachment', not multi,
            f'{len(seen):,} / {len(t["functions"]):,} functions attached; multiply attached {len(multi)}')

    # stats
    spath = os.path.join(args.reports, 'stats.json')
    if not os.path.exists(spath):
        C.check('stats', False, f'{spath} missing')
    else:
        stats = json.load(open(spath))
        C.check('stats commit', stats.get('upstream_commit') == commit, str(stats.get('upstream_commit')))
        rows = stats['stats']
        names_ = collections.Counter(s['name'] for s in rows)
        bad = [s['name'] for s in rows if not (isinstance(s['numerator'], int) and
                                              isinstance(s['denominator'], int) and
                                              0 <= s['numerator'] <= s['denominator'] and
                                              s['denominator'] > 0)]
        C.check('stats well formed', not bad and all(c == 1 for c in names_.values()),
                f'{len(rows):,} statistics; malformed {bad[:3]}; duplicate names '
                f'{[n for n, c in names_.items() if c > 1][:3]}')
        by_report = collections.defaultdict(collections.Counter)
        for s in rows:
            by_report[s['report']][(s['numerator'], s['denominator'])] += 1
        marker = (f'<!-- Generated by tools/report.py from inventory/db at {commit}; '
                  'do not edit. -->')
        reports = sorted(glob.glob(os.path.join(args.reports, '*.md')))
        for p in reports:
            name = os.path.basename(p)[:-3]
            text = open(p).read()
            found = collections.Counter()
            badpct = []
            for m in STAT.finditer(text):
                num, den = int(m.group(1).replace(',', '')), int(m.group(2).replace(',', ''))
                found[(num, den)] += 1
                if den == 0 or f'{100.0 * num / den:.1f}' != m.group(3):
                    badpct.append(m.group(0))
            stray = len(re.findall(r'%', STAT.sub('', text)))
            missing = found - by_report[name]
            unused = by_report[name] - found
            C.check(f'stats {name}.md', text.startswith(marker) and not badpct and not stray
                    and not missing and not unused,
                    f'{sum(found.values()):,} statistics; header {"ok" if text.startswith(marker) else "missing"}; '
                    f'bad percentages {badpct[:2]}; stray % {stray}; not in stats.json '
                    f'{list(missing)[:2]}; in stats.json but not rendered {list(unused)[:2]}')
        C.check('stats reports present', set(by_report) <= {os.path.basename(p)[:-3] for p in reports},
                f'{len(reports)} reports; stats for {sorted(by_report)}')

    # size
    for p in sorted(glob.glob(os.path.join(db, '*.jsonl'))):
        size = os.path.getsize(p)
        C.check(f'size {os.path.basename(p)}', size < MAX_BYTES, f'{size:,} bytes')

    print(f'{"FAILED" if C.failed else "PASSED"}: {C.failed} failing check(s)')
    return 1 if C.failed else 0


if __name__ == '__main__':
    sys.exit(main())
