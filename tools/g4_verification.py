#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""G4 NaN-input verification: the bit-exact G4 rows against the oracle vectors and their replay.

Rows: the (entry, mode) pairs of modes 2 and 3 with a G4 nan-candidate row in
inventory/db/gaps.jsonl (host FP arithmetic on a bit-exact path, nan_freedom none; docs/SPEC.md
section 3 "Effect on gaps"). Per row, from the oracle vectors (vectors/oracle/<family>.jsonl.gz
as inventory/oracle_vectors.manifest.json lists them) and their replay (build/vector_results.jsonl,
scripts/run_vectors.sh):
  fp_inputs   the entry's floating-point inputs with their element formats
              (tools/gen_vectors.py nan_inputs, the operands the nan_pair category fills)
  records     rc-0 records of the mode
  nan_input   rc-0 records with a NaN in an FP input element of an active lane
  nan_pair    rc-0 records with two or more distinct NaNs in one position. A position is (lane,
              element index): the lane's VGPR words concatenated (VGPR 0 lowest) split at the
              operand's format width, as docs/vector-format.md splits outputs; scalar operands
              hold lane-independent values and count in every lane. Two NaNs are distinct when
              their widths or bits differ (the single FNUZ NaN 0x80 of FP8 and BF8 is one NaN).
              Active lanes: EXEC (every lane without an exec operand)
  nan_output  rc-0 records that write a NaN: a NaN in a floating-point output element (the
              operand's nan_layout format) of an active lane that the operand's pre-call value
              (the record's in) does not hold at that position, so elements and lanes the call
              preserves (DPP row masks, unwritten halves) do not count; counted for rows without
              an FP input
  pass        every oracle record of the entry passed: oracle fail 0 and notTranslated 0, or
              every notTranslated record in a decided gap (notTranslatedDecided; docs/SPEC.md
              section 11 decision 3) and the row's (entry, mode) not a decided-gap pair (a G1 or
              G3 row of gaps.jsonl)
  basis       nan-pair for two or more FP inputs (the NaN the arithmetic selects is checked),
              nan-input for one (no NaN to select among; its propagation is checked), no-fp-input
              for none (integer sources: no NaN reaches the arithmetic)
  verified    pass, and nan_pair > 0 (nan-pair), nan_input > 0 (nan-input), or records > 0 and
              nan_output = 0 (no-fp-input)
and writes inventory/g4_verification.json:
  {"format": 1, "upstream_commit", "oracle_manifest_sha256", "selection",
   "summary": {"rows", "verified", "by_mode": {m: {"rows", "verified"}}, "by_basis": {...}},
   "rows": {entry: {mode: {fp_inputs, records, nan_input, nan_pair, nan_output, pass, basis,
                           verified}}}}   (entries in inventory order)
tools/build_mapping.py copies verified and basis into the G4 rows of gaps.jsonl
(oracle_verified, oracle_basis), and tools/report.py counts verified rows as verified for the
pinned build instead of open.

The replay is joined record by record. A record is (family file, line); the results' provenance
(tools/vector_provenance.py) binds the oracle file their counts are of by its record count and
content_sha256, which must equal the file this tool scans (and the manifest), and run_vectors.sh
replays every record of a selected entry, so the row entry's replayed oracle records must equal
its records in that file. The runner names no failing record, so a record counts as passed only
when its entry has no failure and no notTranslated record of its (entry, mode) can exist (pass,
above: notTranslated only in decided-gap pairs, which the row's is not): the records counted in
records, nan_input, nan_pair and nan_output of a passing row are each one that passed in this
replay, and a failure anywhere in the entry leaves every row of it unverified.

Fails closed (exit 2, nothing written): a missing or unreadable input; results without
provenance, unverified (run_vectors.sh --no-manifest-check), or stale: another rjtest than the
current one (RJTEST, else `lake build rjtest` in ROOT and its .lake/build/bin/rjtest), another
entry_points.jsonl, other decided gaps, another oracle manifest, no oracle source, or an oracle
file digest that differs from the manifest or from the file scanned; a manifest that is not the
full set (selection null) or names another upstream commit; a family file whose uncompressed
records differ from the manifest's content_sha256; a row entry missing from the results, without
oracle results, or whose replayed oracle records (pass + fail + notTranslated) differ from the
manifest's records_by_entry total or from its records in the file scanned; a malformed record.

--check compares the derivation with the file instead of writing it (exit 1 when they differ).
--entries REGEX (re.search on entry names) restricts the rows and needs --out outside
inventory/.

Usage: g4_verification.py [--root DIR] [--entries REGEX] [--out FILE] [--check] [--jobs N]
Environment: RJTEST (the runner the results must have been replayed by; default: `lake build
rjtest` in ROOT, then ROOT/.lake/build/bin/rjtest)
"""
import argparse
import collections
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import gen_vectors  # noqa: E402  (Info, nan_inputs; puts tools/record_tests on the path)
import gen_wrappers  # noqa: E402  (load_db)
import vector_provenance as vp  # noqa: E402

FORMAT = 1
MODES = (2, 3)
WIDTH = {'f16': 16, 'bf16': 16, 'f32': 32, 'f64': 64, 'fp8': 8, 'bf8': 8, 'fp8n': 8, 'bf8n': 8,
         'fp8_e4m3': 8, 'bf8_e5m2': 8, 'fp8_e4m3_fnuz': 8, 'bf8_e5m2_fnuz': 8}
PREFIX = re.compile(rb'\{"v":1,"entry":"([^"]+)","flags":"0x([0-9a-f]+)"')


class Fail(Exception):
    """An input the derivation cannot trust (exit 2)."""


def is_nan(fmt, x):
    if fmt == 'f16':
        return x & 0x7c00 == 0x7c00 and x & 0x3ff != 0
    if fmt == 'bf16':
        return x & 0x7f80 == 0x7f80 and x & 0x7f != 0
    if fmt == 'f32':
        return x & 0x7f800000 == 0x7f800000 and x & 0x7fffff != 0
    if fmt == 'f64':
        return x & 0x7ff0000000000000 == 0x7ff0000000000000 and x & 0xfffffffffffff != 0
    if fmt in ('fp8', 'fp8_e4m3'):
        return x & 0x7f == 0x7f
    if fmt in ('bf8', 'bf8_e5m2'):
        return x & 0x7c == 0x7c and x & 3 != 0
    if fmt in ('fp8n', 'bf8n', 'fp8_e4m3_fnuz', 'bf8_e5m2_fnuz'):
        return x == 0x80
    raise Fail(f'no NaN rule for format {fmt}')


def word(x, what):
    if not isinstance(x, str) or not x.startswith('0x'):
        raise Fail(f'{what}: not a hex value: {str(x)[:40]}')
    return int(x, 16)


def nans(value, fmt, size, lanes, active, what):
    """{(lane, element): bits} of the NaN elements of one operand value (module docstring)."""
    w = WIDTH[fmt]
    mask = (1 << w) - 1
    out = {}
    if value is None or value == []:
        return out
    if isinstance(value, str):
        bits = word(value, what)
        for e in range(max(1, size * 8 // w)):
            x = bits >> (e * w) & mask
            if is_nan(fmt, x):
                for lane in active:
                    out[(lane, e)] = x
        return out
    if not isinstance(value, list):
        raise Fail(f'{what}: unexpected value')
    if all(isinstance(v, list) for v in value):  # VGPRs of lane words
        rows = [[word(x, what) for x in v] for v in value]
        if any(len(r) != lanes for r in rows):
            raise Fail(f'{what}: {len(rows[0])} lanes, expected {lanes}')
        for lane in active:
            if w == 64:
                for e in range(len(rows) // 2):
                    x = rows[2 * e][lane] | rows[2 * e + 1][lane] << 32
                    if is_nan(fmt, x):
                        out[(lane, e)] = x
                continue
            per = 32 // w
            for r, row in enumerate(rows):
                v = row[lane]
                for s in range(per):
                    x = v >> (s * w) & mask
                    if is_nan(fmt, x):
                        out[(lane, r * per + s)] = x
        return out
    # An element array (pointer operand): elements in order, lane-independent.
    per = max(1, size * 8 // w)
    for j, v in enumerate(value):
        bits = word(v, what)
        for s in range(per):
            x = bits >> (s * w) & mask
            if is_nan(fmt, x):
                for lane in active:
                    out[(lane, j * per + s)] = x
    return out


def active_lanes(r, lanes):
    if 'exec' not in r:
        return range(lanes)
    ex = word(r['exec'], 'exec')
    return [lane for lane in range(lanes) if ex >> lane & 1]


def classify(r, spec):
    """(nan_input, nan_pair, nan_output) of one rc-0 record."""
    lanes = spec['lanes']
    active = active_lanes(r, lanes)
    pos = collections.defaultdict(set)
    for name, fmt, size in spec['inputs']:
        if name not in r['in']:
            raise Fail(f'{spec["entry"]}: a record without operand {name}')
        for p, x in nans(r['in'][name], fmt, size, lanes, active,
                         f'{spec["entry"]}.{name}').items():
            pos[p].add((WIDTH[fmt], x))
    out = False
    for name, fmt, size in spec['outputs']:
        what = f'{spec["entry"]}.{name}'
        before = nans(r['in'].get(name), fmt, size, lanes, active, what)
        after = nans(r['out'].get(name), fmt, size, lanes, active, what)
        out = out or any(before.get(p) != x for p, x in after.items())
    return bool(pos), any(len(v) > 1 for v in pos.values()), out


def scan_family(job):
    """(file name, sha256 of its uncompressed records, its record count, {(entry, mode):
    [records, nan_input, nan_pair, nan_output]}, {row entry: its records of every mode},
    eligible successful G1/G3 records per entry) of one
    family file."""
    path, specs, decided = job
    eligible = collections.Counter()
    h = hashlib.sha256()
    counts, per_entry, lines = {}, collections.Counter(), 0
    try:
        with gzip.open(path, 'rb') as f:
            for raw in f:
                h.update(raw)
                lines += 1
                m = PREFIX.match(raw)
                if not m:
                    raise Fail(f'{path}: not a format v1 record: {raw[:80]!r}')
                spec = specs.get(m.group(1).decode())
                if spec is not None:
                    per_entry[spec['entry']] += 1
                mode = int(m.group(2), 16) >> 16 & 7
                if spec is None:
                    continue
                gap = (spec['entry'], mode) in decided
                if not gap and mode not in spec['modes']:
                    continue
                r = json.loads(raw)
                if (r.get('out') or {}).get('rc') != 0:
                    continue
                if gap:
                    eligible[spec['entry']] += 1
                if mode not in spec['modes']:
                    continue
                c = counts.setdefault((spec['entry'], mode), [0, 0, 0, 0])
                ni, np_, no = classify(r, spec)
                c[0] += 1
                c[1] += ni
                c[2] += np_
                c[3] += no
    except (OSError, EOFError, ValueError) as e:
        raise Fail(f'{path}: {e}') from e
    return os.path.basename(path), h.hexdigest(), lines, counts, dict(per_entry), eligible


def jsonl(p):
    try:
        with open(p) as f:
            return [json.loads(line) for line in f]
    except (OSError, ValueError) as e:
        raise Fail(f'{p}: {e}') from e


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise Fail(f'{p}: {e}') from e


def row_specs(db, rows):
    """entry -> {entry, modes, lanes, inputs [(name, format, size)], outputs} of the row entries
    (outputs only for entries without an FP input), and entry -> family."""
    try:
        recs, mapping, modes = gen_wrappers.load_db(db)
    except (OSError, ValueError, KeyError) as e:
        raise Fail(f'{db}: {e}') from e
    probe = {r['entry']: r for r in jsonl(os.path.join(db, 'entry_probe.jsonl'))}
    specs, family = {}, {}
    for i, ep in enumerate(recs):
        e = ep['entry']
        if e not in rows:
            continue
        info = gen_vectors.Info(i, ep, mapping[e], probe[e], modes[e])
        size = {op[0]: op[3] for op in info.ops}
        inputs = [(info.ops[k][0], fmt, size[info.ops[k][0]])
                  for k, fmt in gen_vectors.nan_inputs(info.ops, info.fills, mapping[e])]
        outputs = [(o['name'], o['nan_layout']['format'], size.get(o['name']) or 4)
                   for o in mapping[e]['operands']['outputs'] if o['nan_layout']['format'] in WIDTH]
        specs[e] = {'entry': e, 'modes': sorted(rows[e]), 'lanes': info.wave or 1,
                    'inputs': inputs, 'outputs': [] if inputs else outputs}
        family[e] = ep['family']
    missing = sorted(set(rows) - set(specs))
    if missing:
        raise Fail(f'G4 rows of entries outside the arithmetic inventory: {missing[:3]}')
    return specs, family, [r['entry'] for r in recs]


def derive(root, entries_re, jobs):
    """The g4_verification.json content (module docstring); raises Fail."""
    inv = os.path.join(root, 'inventory')
    db = os.path.join(inv, 'db')
    commit = load_json(os.path.join(inv, 'upstream.lock.json'))['rocm_systems']['commit']
    rows, decided = collections.defaultdict(set), set()
    for g in jsonl(os.path.join(db, 'gaps.jsonl')):
        if not g.get('entry'):
            continue
        if g['gap'] == 'G4' and g['kind'] == 'nan-candidate' and g['mode'] in MODES:
            if g.get('covered_by_nan_freedom'):
                raise Fail(f'G4 row {g["id"]} is covered by NaN freedom in a bit-exact mode')
            if not entries_re or re.search(entries_re, g['entry']):
                rows[g['entry']].add(g['mode'])
        if g['gap'] in ('G1', 'G3'):
            decided.add((g['entry'], g['mode']))
    if not rows:
        raise Fail('no G4 row selected')
    specs, family, order = row_specs(db, rows)
    mpath = os.path.join(inv, 'oracle_vectors.manifest.json')
    man = load_json(mpath)
    if man.get('upstream_commit') != commit:
        raise Fail(f'{mpath}: upstream commit {man.get("upstream_commit")}, the lock pins {commit}')
    if (man.get('generator') or {}).get('selection', 'missing') is not None:
        raise Fail(f'{mpath} does not describe the full set (generator.selection)')
    with open(mpath, 'rb') as f:
        man_sha = hashlib.sha256(f.read()).hexdigest()
    by_entry = man.get('records_by_entry') or {}
    rpath = os.path.join(root, 'build', 'vector_results.jsonl')
    try:
        prov, rows = vp.read_results(rpath)
        vp.check_results(prov, rows, root, vp.runner_argv(root), rpath)
    except vp.ProvenanceError as e:
        raise Fail(str(e)) from None
    if 'oracle' not in ((prov.get('selection') or {}).get('sources') or []):
        raise Fail(f'{rpath}: the oracle vectors were not replayed')
    results = {r['entry']: r for r in rows}
    for e in specs:
        o = (results.get(e) or {}).get('oracle')
        if not o:
            raise Fail(f'{rpath}: no oracle results of {e}')
        replayed = o['pass'] + o['fail'] + o['notTranslated']
        want = (by_entry.get(e) or {}).get('total')
        if replayed != want:
            raise Fail(f'{rpath}: {replayed} oracle records of {e} replayed, the manifest has '
                       f'{want} (results of other vectors: rerun scripts/run_vectors.sh)')
    vdir = os.path.join(root, 'vectors', 'oracle')
    work = []
    for fam in sorted({family[e] for e in specs}):
        name = f'{fam}.jsonl.gz'
        if name not in man.get('files', {}):
            raise Fail(f'{mpath} lists no {name}')
        p = os.path.join(vdir, name)
        if not os.path.isfile(p):
            raise Fail(f'{p} is missing')
        work.append((p, {e: s for e, s in specs.items() if family[e] == fam}, decided))
    work.sort(key=lambda w: -os.path.getsize(w[0]))
    with multiprocessing.Pool(max(1, min(jobs, len(work)))) as pool:
        scanned = pool.map(scan_family, work)
    counts = {}
    for name, sha, lines, c, per_entry, eligible in scanned:
        if sha != man['files'][name]['content_sha256']:
            raise Fail(f'{os.path.join(vdir, name)}: records differ from {mpath} (content_sha256)')
        got = (prov.get('files') or {}).get(f'oracle/{name}') or {}
        if (got.get('content_sha256'), got.get('records')) != (sha, lines):
            raise Fail(f'{rpath}: the replayed oracle {name} ({got.get("records")} records, '
                       f'content_sha256 {got.get("content_sha256")}) is not '
                       f'{os.path.join(vdir, name)} ({lines} records, {sha}): rerun '
                       f'scripts/run_vectors.sh')
        for e in (e for e in specs if f'{family[e]}.jsonl.gz' == name):
            n = per_entry.get(e, 0)
            o = results[e]['oracle']
            if o['notTranslatedDecided'] > eligible[e]:
                raise Fail(f'{rpath}: {e} claims more decided gaps than the {eligible[e]} '
                           f'eligible successful oracle records')
            replayed = o['pass'] + o['fail'] + o['notTranslated']
            if replayed != n:
                raise Fail(f'{rpath}: {replayed} oracle records of {e} replayed, '
                           f'{os.path.join(vdir, name)} holds {n}')
        counts.update(c)
    out_rows = {}
    summary = {'rows': 0, 'verified': 0, 'by_mode': {}, 'by_basis': {}}
    for e in order:
        if e not in specs:
            continue
        s, o = specs[e], results[e]['oracle']
        nt, dec = o['notTranslated'], o['notTranslatedDecided']
        k = len(s['inputs'])
        basis = 'nan-pair' if k >= 2 else 'nan-input' if k == 1 else 'no-fp-input'
        for m in s['modes']:
            rec, ni, np_, no = counts.get((e, m), [0, 0, 0, 0])
            passed = (o['fail'] == 0 and o['pass'] >= rec and nt == dec and
                      (nt == 0 or (e, m) not in decided))
            ok = passed and (np_ > 0 if k >= 2 else ni > 0 if k == 1 else rec > 0 and no == 0)
            out_rows.setdefault(e, {})[str(m)] = {
                'fp_inputs': [[n, f] for n, f, _ in s['inputs']], 'records': rec,
                'nan_input': ni, 'nan_pair': np_, 'nan_output': no, 'pass': passed,
                'basis': basis, 'verified': ok}
            for key, group in ((None, summary), (str(m), summary['by_mode']),
                               (basis, summary['by_basis'])):
                t = group if key is None else group.setdefault(key, {'rows': 0, 'verified': 0})
                t['rows'] += 1
                t['verified'] += ok
    summary['by_mode'] = dict(sorted(summary['by_mode'].items()))
    summary['by_basis'] = dict(sorted(summary['by_basis'].items()))
    return {'format': FORMAT, 'upstream_commit': commit, 'oracle_manifest_sha256': man_sha,
            'selection': entries_re, 'summary': summary, 'rows': out_rows}


def dump(doc):
    return json.dumps(doc, indent=1) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--root', default=os.path.dirname(TOOLS))
    ap.add_argument('--entries', help='Python regular expression searched in entry names')
    ap.add_argument('--out', help='output file (default ROOT/inventory/g4_verification.json)')
    ap.add_argument('--check', action='store_true',
                    help='compare the derivation with the file instead of writing it')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    default = os.path.join(args.root, 'inventory', 'g4_verification.json')
    out = args.out or default
    if args.jobs < 1:
        ap.error('--jobs must be positive')
    if args.entries is not None:
        try:
            re.compile(args.entries)
        except re.error as e:
            ap.error(f'--entries {args.entries!r}: {e}')
        if os.path.realpath(out) == os.path.realpath(default):
            ap.error('--entries derives a partial set: pass --out outside inventory/')
    try:
        doc = derive(args.root, args.entries, args.jobs)
    except Fail as e:
        print(f'g4_verification: {e}', file=sys.stderr)
        return 2
    s = doc['summary']
    msg = (f'g4_verification: {s["verified"]} / {s["rows"]} bit-exact G4 rows verified (' +
           ', '.join(f'{b} {v["verified"]}/{v["rows"]}' for b, v in s['by_basis'].items()) + ')')
    if args.check:
        try:
            with open(out) as f:
                committed = f.read()
        except OSError as e:
            print(f'g4_verification: {e}', file=sys.stderr)
            return 2
        if committed != dump(doc):
            print(f'{msg}; {out} differs: rerun tools/g4_verification.py', file=sys.stderr)
            return 1
        print(f'{msg}; {out} matches')
        return 0
    with open(out, 'w') as f:
        f.write(dump(doc))
    print(f'{msg} -> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
