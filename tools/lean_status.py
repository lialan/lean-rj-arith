#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Translation progress: per-entry Lean status from the runner and the vector results.

Reads the registered entries (`rjtest --list`) and build/vector_results.jsonl
(scripts/run_vectors.sh) and writes inventory/lean_status.json:
  {"format": 1, "upstream_commit", "vectors": {upstream/oracle manifest sha256},
   "summary": {"entries", "registered", "by_status"},
   "entries": {entry: {"registered", "status", "upstream": {pass, fail, notTranslated,
                                                          notTranslatedDecided},
                       "oracle": {...}}}}
for every arithmetic entry (inventory order; a source is present when run_vectors replayed it).
Status:
  not-started  no registered Lean mirror
  failing      registered, and a record failed, or was notTranslated outside the decided gaps
               (docs/SPEC.md section 11 decision 3: G1/G3 (entry, mode) pairs), or no record of
               the entry was replayed, or oracle vectors were replayed (the results carry the
               oracle source) but none of the entry (every arithmetic entry has oracle vectors)
  partial      registered, no failure, every notTranslated record in a decided gap with a
               successful reference (out.rc 0; scripts/run_vectors.sh notTranslatedDecided)
  passing      registered, every replayed record passed
tools/build_mapping.py copies the status into semantic_mapping lean.status (not-started when
this file is absent) and tools/report.py reports progress per family and batch.

The results must carry the provenance of a replay of the current tree (tools/vector_provenance.py):
vector files checked against the manifests (not --no-manifest-check), the committed manifests
(the ones "vectors" names), the rjtest this tool runs, the current entry_points.jsonl and decided
gaps, and the digest of every family file the result lines count records of. Results without
provenance, unverified or stale ones exit 2 without writing.

Usage: lean_status.py [--results FILE] [--out FILE]
Environment: RJTEST (runner command; default: `lake build rjtest`, then .lake/build/bin/rjtest)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vector_provenance as vp  # noqa: E402
STATUSES = ('not-started', 'failing', 'partial', 'passing')
SOURCES = ('upstream', 'oracle')
COUNTS = ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')


def path(*parts):
    return os.path.join(ROOT, *parts)


def registered_entries():
    """(the entries `rjtest --list` prints, the runner command)."""
    try:
        argv = vp.runner_argv(ROOT)
    except vp.ProvenanceError as e:
        print(f'lean_status: {e}', file=sys.stderr)
        sys.exit(2)
    try:
        p = subprocess.run(argv + ['--list'], cwd=ROOT, capture_output=True, text=True)
    except OSError as e:
        print(f'lean_status: cannot run {argv[0]}: {e}', file=sys.stderr)
        sys.exit(2)
    if p.returncode:
        print(f'lean_status: rjtest --list failed: {p.stderr[-1000:]}', file=sys.stderr)
        sys.exit(2)
    return {line.strip() for line in p.stdout.splitlines() if line.strip()}, argv


def status(registered, counts):
    """Status of one entry from its per-source counts (see the module docstring)."""
    if not registered:
        return 'not-started'
    def total(c):
        return c['pass'] + c['fail'] + c['notTranslated']
    replayed = sum(total(c) for c in counts.values())
    fail = sum(c['fail'] for c in counts.values())
    nt = sum(c['notTranslated'] for c in counts.values())
    decided = sum(c.get('notTranslatedDecided', 0) for c in counts.values())
    if not replayed or fail or nt > decided or ('oracle' in counts and not total(counts['oracle'])):
        return 'failing'
    return 'partial' if nt else 'passing'


def sha256(p):
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=path('build', 'vector_results.jsonl'))
    ap.add_argument('--out', default=path('inventory', 'lean_status.json'))
    args = ap.parse_args()
    reg, argv = registered_entries()
    results = {}
    if os.path.exists(args.results):
        try:
            prov, rows = vp.read_results(args.results)
            vp.check_results(prov, rows, ROOT, argv, args.results)
        except vp.ProvenanceError as e:
            print(f'lean_status: {e}', file=sys.stderr)
            return 2
        for n, r in enumerate(rows, 2):
            try:
                results[r['entry']] = {s: {k: int(r[s][k]) for k in COUNTS}
                                       for s in SOURCES if s in r}
            except (ValueError, KeyError, TypeError) as e:
                print(f'lean_status: {args.results}:{n}: not a run_vectors.sh result line ({e!r})',
                      file=sys.stderr)
                return 2
    else:
        print(f'lean_status: {args.results} absent: no vector results', file=sys.stderr)
    arith = [json.loads(l) for l in open(path('inventory', 'db', 'entry_points.jsonl'))]
    arith = [r['entry'] for r in arith if r['category'] == 'arithmetic']
    unknown = sorted(reg - set(arith))
    if unknown:
        raise SystemExit(f'lean_status: rjtest registers unknown entries: {unknown[:5]}')
    entries = {}
    for e in arith:
        counts = results.get(e, {})
        rec = {'registered': e in reg, 'status': status(e in reg, counts)}
        rec.update(counts)
        entries[e] = rec
    by_status = {s: sum(1 for r in entries.values() if r['status'] == s) for s in STATUSES}
    lock = json.load(open(path('inventory', 'upstream.lock.json')))
    out = {
        'format': 1,
        'upstream_commit': lock['rocm_systems']['commit'],
        'vectors': {'upstream_manifest_sha256': sha256(path('inventory', 'upstream_vectors.manifest.json')),
                    'oracle_manifest_sha256': sha256(path('inventory', 'oracle_vectors.manifest.json'))},
        'summary': {'entries': len(arith), 'registered': len(reg), 'by_status': by_status},
        'entries': entries,
    }
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1)
        f.write('\n')
    print(f'lean_status: {len(reg)} registered of {len(arith)}; ' +
          ', '.join(f'{s} {n}' for s, n in by_status.items()) + f' -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
