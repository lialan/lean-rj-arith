#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate the Phase 0 inventory database and the generated reports.

Checks (each printed as "ok"/"FAIL" with its numbers; exit status 1 on any failure):
  cardinality       4,067 M1 declarations (4,064 arithmetic); impl/closure/semantic_mapping one
                    record per declaration; entry_probe and control_combinations one per
                    arithmetic entry; entry_modes and
                    dynamic_closure 4,064 x 8; gfx1250_coverage one per gfx1250_instructions record,
                    instruction names unique
  commit            every record's upstream_commit (and stats.json's, and when present the V1
                    manifest's, the oracle vector manifest's, lean_status.json's and
                    g4_verification.json's) equals
                    inventory/upstream.lock.json rocm_systems.commit; tables without the field
                    are reported
  lean-status       when inventory/lean_status.json exists: one record per arithmetic entry with
                    a known status, registered exactly when the status is not not-started
  g4-verification   G4 rows carry oracle_verified and oracle_basis exactly when
                    inventory/g4_verification.json lists their (entry, mode), equal to its
                    verified and basis; when it exists, it lists exactly the nan-candidate rows of
                    modes 2 and 3, each with a boolean verified
  entry-coverage    every entry is present in every per-entry table and nowhere else
  closure           no unresolved external; every dynamic (M5b) function lies in the entry's static
                    (M5) closure and every libm call in its libm_shipped
  gfx1250-names     every rj_arith_* name M7 records (rj_direct, rj_wave32_reachable,
                    rj_via_helpers, rj_via_helpers_other_arch_suspect) is an M1 declaration
  discrepancies     every row of every discrepancies/<METHOD>.jsonl has an explanation
  mapping           semantic_mapping covers every entry; tiers, classes and gap references are
                    well formed; text-tier modes have entry-level evidence; lean.status is
                    utility exactly for utility entries, which have no mirror
  nan-freedom       (SPEC 3) per arithmetic (entry, mode) nan_freedom is absent (none) or loose,
                    per-call or unknown, with a rule for modes 1 and 7, or none with a rule
                    (exact-closure, helper-strict, upstream-nan-priority) and evidence; mode 0 is
                    loose, modes 2 and 3 are none, per-call only in mode 1; control exceptions
                    are {controls [two masks], strict rejects|accepts}, and a strict-combinations
                    row has one strict rejects; utility entries have none; every output operand has a nan_layout {format, width} of a known format
                    (why when format or width is unknown; a clamp format, fp8_e5m3, only with its
                    at/quote); evidence and layout at/quote are cited upstream lines (checked with
                    the citations)
  gaps              G1-G6 present; generated rows reference existing (entry, mode) pairs; the G4
                    triples reproduce the M5b m8_outputs:nan_only counts; every G4 row carries its
                    (entry, mode)'s nan_freedom and covered_by_nan_freedom, covered only for loose
                    or per-call, always in mode 0, never in modes 2 and 3
  primitives        every M5 function is attached to at most one primitive
  stats             reports/stats.json: unique names, integer 0 <= numerator <= denominator > 0;
                    every "N / D (P%)" in reports/*.md is a recorded statistic of that report with P
                    = 100 N / D to one decimal; no other percentage in the reports; every report
                    starts with the generated-file marker at the pinned commit
  size              every JSONL under inventory/db is below 16 MB (a project guideline against
                    bloating git history with regenerated tables; GitHub itself warns at 50 MB;
                    raised from 15 MB when semantic_mapping gained nan_freedom and nan_layout)
  upstream          (needs RJ) git HEAD of $RJ equals the lock's rocm_systems.commit
  citations         (needs RJ) every evidence citation resolves: upstream file:line citations
                    (qualification_text evidence, per-mode evidence, write_order, exec, ambiguous
                    candidates) name an existing line of the pinned checkout and the quoted
                    sentence starts on that line (comment markers stripped, lines joined);
                    inventory/db/*.jsonl:line citations name a record of the same entry (and mode,
                    or a gap row's evidence_mode) whose content the generated quote states;
                    docs/SPEC.md citations name the gap's table row or the decision line
  regenerate        (default; --no-regenerate skips it; needs RJ) copies inventory/ to a temporary
                    directory, reruns tools/build_mapping.py and tools/report.py there and fails
                    on any byte difference from the committed semantic_mapping, primitives, gaps,
                    gfx1250_coverage, views and reports

Usage: validate_inventory.py [INVENTORY_DIR] [--reports DIR] [--no-regenerate]
  INVENTORY_DIR defaults to inventory/ of this repository. RJ is emulation/rocjitsu of the pinned
  checkout; without it the upstream, citation and regeneration checks fail.
"""
import argparse
import collections
import filecmp
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIERS = {'hw-captured', 'inherited-model', 'isa-identity', 'loose', 'rejected', 'unknown'}
CLASSES = {'rj-arith/exact', 'rj-arith/compat-only', 'rj-arith/host-dependent', 'vm-arith',
           'non-arith', 'unclassified'}
STAT = re.compile(r'(\d[\d,]*) / (\d[\d,]*) \((\d+\.\d)%\)')
MAX_BYTES = 16_000_000
FREEDOM = {'loose', 'per-call', 'unknown'}   # "none" is written by omission or with a rule
NONE_RULES = {'exact-closure', 'helper-strict', 'upstream-nan-priority'}
LAYOUTS = {'f16', 'bf16', 'f32', 'f64', 'fp8_e4m3', 'bf8_e5m2', 'fp8_e4m3_fnuz', 'bf8_e5m2_fnuz',
           'fp6', 'fp4', 'int', 'unknown'}
CLAMP_LAYOUTS = {'fp8_e5m3'}   # the format CLAMP selects per call (single NaN encoding)


def jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def load_json(p):
    with open(p) as f:
        return json.load(f)


def read_lines(p):
    with open(p) as f:
        return f.read().splitlines()


class Citations:
    """Resolve file:line citations against the pinned checkout and this repository."""

    def __init__(self, rs, inv):
        self.rs, self.inv, self.cache, self.bad = rs, inv, {}, []

    def lines(self, rel):
        if rel not in self.cache:
            base = self.rs if rel.startswith('emulation/') else os.path.dirname(self.inv)
            if rel.startswith('inventory/'):
                base = os.path.dirname(self.inv)
            p = os.path.join(base, rel)
            self.cache[rel] = read_lines(p) if os.path.exists(p) else None
        return self.cache[rel]

    def fail(self, what, at, why):
        self.bad.append(f'{what} {at}: {why}')

    def upstream(self, what, at, quote=None, contains=None):
        rel, line = at.rsplit(':', 1)
        lines, n = self.lines(rel), int(line)
        if lines is None:
            return self.fail(what, at, 'file missing')
        if not 1 <= n <= len(lines):
            return self.fail(what, at, 'line missing')
        def piece(text):
            t = text.strip()
            return t[2:].strip() if t.startswith('//') else t
        pieces = [piece(x) for x in lines[n - 1:n + 80]]
        if contains is not None and contains not in pieces[0]:
            return self.fail(what, at, f'line does not contain {contains!r}')
        if quote is None:
            return
        joined = ' '.join(pieces)
        k = joined.find(quote)
        if k < 0 or k > len(pieces[0]):
            self.fail(what, at, f'quote not found starting on that line: {quote[:60]!r}')

    def record(self, what, at, entry, mode=None):
        rel, line = at.split(' ')[0].rsplit(':', 1)
        lines, n = self.lines(rel), int(line)
        if lines is None or not 1 <= n <= len(lines):
            self.fail(what, at, 'record missing')
            return None
        r = json.loads(lines[n - 1])
        if r.get('entry') != entry or (mode is not None and r.get('mode') != mode):
            self.fail(what, at, f'record is {r.get("entry")} mode {r.get("mode")}, not {entry} {mode}')
            return None
        return r


class Checker:
    def __init__(self):
        self.failed = 0

    def check(self, name, ok, detail):
        print(f'{"ok  " if ok else "FAIL"} {name}: {detail}')
        self.failed += not ok


DERIVED_DB = ('semantic_mapping.jsonl', 'primitives.jsonl', 'gaps.jsonl', 'gfx1250_coverage.jsonl')
DERIVED_VIEWS = ('public_api.csv', 'semantic_mapping.csv', 'gfx1250_instruction_mapping.csv',
                 'discrepancies.csv', 'primitive_graph.dot')


def regenerate(C, inv, reports):
    """Rerun build_mapping.py and report.py on a copy of inventory/ and diff the outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(inv, os.path.join(tmp, 'inventory'))
        db = os.path.join(tmp, 'inventory', 'db')
        cmd = [sys.executable, '-I', os.path.join(ROOT, 'tools', 'build_mapping.py'), '--db', db,
               '--manifest', os.path.join(tmp, 'inventory', 'upstream_vectors.manifest.json')]
        a = subprocess.run(cmd, capture_output=True, text=True)
        b = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'report.py'), '--db', db,
                            '--out', os.path.join(tmp, 'reports')], capture_output=True, text=True)
        if a.returncode or b.returncode:
            C.check('regenerate', False, (a.stderr + b.stderr)[-500:])
            return
        pairs = [(os.path.join(inv, 'db', n), os.path.join(db, n)) for n in DERIVED_DB]
        pairs += [(os.path.join(inv, 'views', n), os.path.join(tmp, 'inventory', 'views', n))
                  for n in DERIVED_VIEWS]
        names = sorted(set(os.listdir(reports)) | set(os.listdir(os.path.join(tmp, 'reports'))))
        pairs += [(os.path.join(reports, n), os.path.join(tmp, 'reports', n)) for n in names]
        diff = [os.path.relpath(x, ROOT) for x, y in pairs
                if not (os.path.exists(x) and os.path.exists(y) and filecmp.cmp(x, y, shallow=False))]
        C.check('regenerate', not diff, f'{len(pairs) - len(diff)} / {len(pairs)} derived files '
                                        f'identical; differing {diff[:5]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inventory', nargs='?', default=os.path.join(ROOT, 'inventory'))
    ap.add_argument('--reports', default=os.path.join(ROOT, 'reports'))
    ap.add_argument('--no-regenerate', dest='regenerate', action='store_false')
    args = ap.parse_args()
    inv, db = args.inventory, os.path.join(args.inventory, 'db')
    C = Checker()
    commit = json.load(open(os.path.join(inv, 'upstream.lock.json')))['rocm_systems']['commit']
    names = ['entry_points', 'impl', 'functions', 'closure', 'entry_modes', 'entry_probe',
             'control_combinations', 'dynamic_closure', 'gfx1250_instructions',
             'semantic_mapping', 'primitives', 'gaps', 'gfx1250_coverage']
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
        'control_combinations': (len(t['control_combinations']), len(arith)),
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
    for name in ('oracle_vectors.manifest.json', 'lean_status.json', 'g4_verification.json'):
        p = os.path.join(inv, name)
        if os.path.exists(p):
            m = json.load(open(p))
            C.check(f'commit {name}', m.get('upstream_commit') == commit, str(m.get('upstream_commit')))
        else:
            print(f'info {name} absent')
    spath = os.path.join(inv, 'lean_status.json')
    if os.path.exists(spath):
        st = json.load(open(spath))['entries']
        bad = [e for e, r in st.items()
               if r.get('status') not in ('not-started', 'failing', 'partial', 'passing')
               or r.get('registered') != (r.get('status') != 'not-started')]
        C.check('lean-status', list(st) == arith and not bad,
                f'{len(st):,} entries ({len(arith):,} arithmetic); bad {bad[:3]}')

    # entry coverage
    def keyset(rows, mode=False):
        return collections.Counter((r['entry'], r['mode']) if mode else r['entry'] for r in rows)
    want_all = collections.Counter(eps)
    want_ar = collections.Counter(arith)
    want_mode = collections.Counter((e, m) for e in arith for m in range(8))
    for n, want, mode in (('impl', want_all, False), ('closure', want_all, False),
                          ('semantic_mapping', want_all, False), ('entry_probe', want_ar, False),
                          ('control_combinations', want_ar, False),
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
        lean = r.get('lean', {})
        if (lean.get('status') == 'utility') != r['utility'] or (r['utility'] and 'mirror' in lean):
            problems.append((e, 'lean utility status or mirror'))
        if r['utility']:
            continue
        for m, mm in r['modes'].items():
            q = mm['qualification']
            tq = r['qualification_text']
            ev = q.get('evidence')
            if q['tier'] not in TIERS or q['tier'] == 'isa-identity':
                problems.append((e, f'mode {m} tier {q["tier"]}'))
            if ev == 'qualification_text':
                if q['tier'] != tq['tier'] or not tq['evidence']:
                    problems.append((e, f'mode {m} text tier/evidence'))
            elif ev == 'qualification_text.status':
                if m != '3' or q['tier'] != tq['status_tier'] or not tq.get('status_evidence_at'):
                    problems.append((e, f'mode {m} status tier/evidence'))
            elif ev is None:
                if q['tier'] != 'unknown':
                    problems.append((e, f'mode {m} tier without evidence'))
            elif not all(x.get('at') and x.get('quote') for x in ev):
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

    # NaN freedom (SPEC 3)
    problems, outputs = [], 0
    for e, r in mapping.items():
        for o in r['operands']['outputs']:
            outputs += 1
            lay = o.get('nan_layout')
            if not lay or lay.get('format') not in LAYOUTS or not (
                    isinstance(lay.get('width'), int) or lay.get('width') == 'unknown') or \
                    ('unknown' in (lay['format'], lay['width'])) != ('why' in lay) or \
                    ('at' in lay) != ('quote' in lay) or \
                    ('clamp' in lay and (lay['clamp'] not in CLAMP_LAYOUTS or 'at' not in lay)):
                problems.append((e, o['name'], lay))
        for m, mm in r['modes'].items():
            f = mm.get('nan_freedom')
            if r['utility'] or m in ('2', '3'):
                ok = f is None
            elif m == '0':
                ok = f == 'loose'
            elif f == 'none':
                ok = mm.get('nan_freedom_rule') in NONE_RULES and bool(mm.get('nan_freedom_evidence'))
            else:
                ok = f is None or (f in FREEDOM and mm.get('nan_freedom_rule')
                                   and (f != 'per-call' or m == '1'))
            exc = mm.get('nan_freedom_control_exceptions', [])
            if exc and not all(x.get('strict') in ('rejects', 'accepts') and
                               len(x.get('controls', [])) == 2 for x in exc):
                ok = False
            if mm.get('nan_freedom_rule') == 'strict-combinations' and \
                    not any(x['strict'] == 'rejects' for x in exc):
                ok = False
            if not ok:
                problems.append((e, m, f))
    C.check('nan-freedom', not problems, f'{len(mapping):,} records, {outputs:,} output operands; '
                                         f'problems {problems[:5]}')

    # gaps
    static = sorted(g['id'] for g in t['gaps'] if g['kind'] == 'gap')
    C.check('gaps G1-G6', static == [f'G{i}' for i in range(1, 7)], str(static))
    pairs = {(e, m) for e in arith for m in range(8)}
    gen = [g for g in t['gaps'] if g.get('entry') is not None]
    bad = [g['id'] for g in gen if (g['entry'], g['mode']) not in pairs]
    C.check('gaps generated rows reference (entry, mode)', not bad, f'{len(gen):,} rows; bad {bad[:3]}')
    m5b = [r for r in jsonl(os.path.join(db, 'discrepancies', 'M5b.jsonl'))
           if r['subject'] == 'm8_outputs:nan_only']
    nan = [g for g in gen if g['kind'] == 'nan-observed']
    got = (sum(len(g['input_sets']) for g in nan), len({g['entry'] for g in nan}))
    if m5b:
        n, k = map(int, re.search(r'in (\d+) \(entry, mode, input set\) triples over (\d+) entries',
                                  m5b[0]['issue']).groups())
        C.check('gaps G4 triples equal M5b nan_only', got == (n, k), f'{got} vs M5b {(n, k)}')
    else:
        C.check('gaps G4 triples equal M5b nan_only', not nan, f'no M5b row, {len(nan)} G4 rows')

    g4 = [g for g in gen if g['gap'] == 'G4']
    bad = []
    for g in g4:
        f = mapping[g['entry']]['modes'].get(str(g['mode']), {}).get('nan_freedom', 'none')
        cov = g.get('covered_by_nan_freedom')
        if g.get('nan_freedom') != f or not isinstance(cov, bool) or \
                (cov and f not in ('loose', 'per-call')) or (g['mode'] == 0 and not cov) or \
                (g['mode'] in (2, 3) and cov):
            bad.append((g['id'], f, cov))
    C.check('gaps G4 NaN freedom coverage', not bad,
            f'{sum(1 for g in g4 if g.get("covered_by_nan_freedom")):,} / {len(g4):,} G4 rows covered; '
            f'mode-0 rows all covered; inconsistent {bad[:3]}')
    vpath = os.path.join(inv, 'g4_verification.json')
    ver = {}
    if os.path.exists(vpath):
        ver = {(e, int(m)): v for e, ms in json.load(open(vpath))['rows'].items()
               for m, v in ms.items()}
    rows = {(g['entry'], g['mode']) for g in g4 if g['kind'] == 'nan-candidate' and g['mode'] in (2, 3)}
    bad = [k for k, v in ver.items() if not isinstance(v.get('verified'), bool)]
    for g in g4:
        v = ver.get((g['entry'], g['mode'])) if g['kind'] == 'nan-candidate' else None
        got = (g.get('oracle_verified'), g.get('oracle_basis'))
        if got != ((v['verified'], v['basis']) if v else (None, None)) or \
                (v is None and ('oracle_verified' in g or 'oracle_basis' in g)):
            bad.append(g['id'])
    C.check('g4-verification', (not ver or set(ver) == rows) and not bad,
            f'{sum(1 for v in ver.values() if v.get("verified") is True):,} / {len(ver):,} rows of '
            f'g4_verification.json verified ({len(rows):,} nan-candidate rows in modes 2 and 3); '
            f'inconsistent {bad[:3]}')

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

    rj = os.environ.get('RJ')
    if not rj:
        C.check('upstream', False, 'RJ is not set')
    else:
        head = subprocess.run(['git', '-C', rj, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
        C.check('upstream $RJ HEAD', head == commit, f'{head or "no git HEAD"} vs lock {commit[:12]}')
        cite = Citations(os.path.dirname(os.path.dirname(os.path.abspath(rj))), inv)
        n = 0
        for e, r in mapping.items():
            if r['utility']:
                continue
            q = r['qualification_text']
            for x in q['evidence'] + q.get('status_evidence', []):
                cite.upstream(f'{e} text', x['at'], x['quote']); n += 1
            for x in q.get('ambiguous', []):
                cite.upstream(f'{e} ambiguous', x['at']); n += 1
            for x in (r['write_order'] if r['write_order'] != 'unknown' else []):
                cite.upstream(f'{e} write_order', x['at'], x['quote']); n += 1
            cite.upstream(f'{e} exec', r['exec']['at'], contains='exec'); n += 1
            res = r['reserved_modes']
            if 'at' in res:
                rec = cite.record(f'{e} reserved', res['at'], e, 4); n += 1
                if rec and 0 in rec['rc_by_input'].values():
                    cite.fail(f'{e} reserved', res['at'], 'mode 4 has rc 0')
            for o in r['operands']['outputs']:
                if 'at' in o['nan_layout']:
                    cite.upstream(f'{e} nan_layout', o['nan_layout']['at'], o['nan_layout']['quote'])
                    n += 1
            for m, mm in r['modes'].items():
                for x in mm.get('nan_freedom_evidence', []):
                    cite.upstream(f'{e} mode {m} nan_freedom', x['at'], x['quote'])
                    n += 1
                ev = mm['qualification'].get('evidence')
                if not isinstance(ev, list):
                    continue
                for x in ev:
                    n += 1
                    if x['at'].startswith('emulation/'):
                        cite.upstream(f'{e} mode {m}', x['at'], x['quote'])
                        continue
                    if 'entry_probe.jsonl' in x['at']:
                        rec = cite.record(f'{e} mode {m}', x['at'], e)
                        if rec and x['quote'] != f'mode7_matches {rec["mode7_matches"]}':
                            cite.fail(f'{e} mode {m}', x['at'], 'mode7_matches differ')
                        continue
                    rec = cite.record(f'{e} mode {m}', x['at'], e)
                    if not rec:
                        continue
                    rcs = rec['rc_by_input']
                    if x['quote'].startswith('rc '):
                        if rec['mode'] != int(m) or x['quote'] != f'rc {sorted(set(rcs.values()))}':
                            cite.fail(f'{e} mode {m}', x['at'], 'rc summary differs')
                    elif x['quote'].startswith('modes 2 and 3'):
                        if rec['mode'] != 2 or 0 in rcs.values():
                            cite.fail(f'{e} mode {m}', x['at'], 'mode 2 has rc 0')
                    elif x['quote'].startswith('mode 1 rc and outputs'):
                        if rec['mode'] != 1:
                            cite.fail(f'{e} mode {m}', x['at'], 'not the mode-1 record')
                    else:
                        cite.fail(f'{e} mode {m}', x['at'], f'unknown generated quote {x["quote"]!r}')
        spec = os.path.join(ROOT, 'docs', 'SPEC.md')
        for g in t['gaps']:
            n += 1
            if g['kind'] == 'gap':
                line = int(g['source'].rsplit(':', 1)[1])
                if not read_lines(spec)[line - 1].startswith(f'| {g["id"]} |'):
                    cite.fail(g['id'], g['source'], 'not the gap row')
                if g.get('decision'):
                    dl = int(g['decision']['source'].rsplit(':', 1)[1])
                    if not read_lines(spec)[dl - 1].strip().startswith(g['decision']['text'][:30]):
                        cite.fail(g['id'], g['decision']['source'], 'not the decision line')
            elif g.get('entry'):
                cite.record(g['id'], g['evidence'], g['entry'], g.get('evidence_mode', g['mode']))
                if g.get('source_row'):
                    rel, line = g['source_row'].rsplit(':', 1)
                    row = json.loads(cite.lines(rel)[int(line) - 1])
                    if row['subject'] != 'm8_outputs:nan_only':
                        cite.fail(g['id'], g['source_row'], 'not the nan_only row')
        C.check('citations', not cite.bad, f'{n:,} citations; failures {len(cite.bad)} {cite.bad[:3]}')
        if args.regenerate:
            regenerate(C, inv, args.reports)

    # size
    for p in sorted(glob.glob(os.path.join(db, '*.jsonl'))):
        size = os.path.getsize(p)
        C.check(f'size {os.path.basename(p)}', size < MAX_BYTES, f'{size:,} bytes')

    print(f'{"FAILED" if C.failed else "PASSED"}: {C.failed} failing check(s)')
    return 1 if C.failed else 0


if __name__ == '__main__':
    sys.exit(main())
