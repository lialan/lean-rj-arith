# SPDX-License-Identifier: MIT
"""Provenance of vector replays: the digests scripts/run_vectors.sh and scripts/run_exhaustive.sh
record, and the checks of the tools that consume their results.

A replay result says nothing without what was replayed and by what. scripts/run_vectors.sh writes
a provenance line first in its results (format FORMAT, below) and scripts/run_exhaustive.sh one
after its totals (EXHAUSTIVE_FORMAT); tools/lean_status.py, tools/g4_verification.py and
tools/exhaustive_coverage.py --results recompute the same digests from the current tree and refuse
results that do not match (ProvenanceError: exit status 2).

Digests (sha256, hex):
  runner        the runner command split into words, each word that names a file as
                'file:<sha256 of the file>' (the first word looked up on PATH) and any other as
                'arg:<word>': where the runner lives does not matter (the rjtest binary links the
                RjArith and RjArithTest objects and the Lean runtime statically). None when the
                first word is lake: the binary lake runs is not named, so not identified.
  inventory     the entry_points.jsonl rjtest reads at run time (RJTEST_INVENTORY, else
                inventory/db/entry_points.jsonl); None when absent.
  decided gaps  the sorted (entry, mode) pairs of the G1 and G3 rows of inventory/db/gaps.jsonl
                (the decided gaps scripts/run_vectors.sh counts notTranslatedDecided in).
  vector file   {"sha256": of the .jsonl.gz bytes, "records": its lines, "content_sha256": of the
                uncompressed records}. inventory/upstream_vectors.manifest.json pins sha256 and
                records per file, inventory/oracle_vectors.manifest.json content_sha256 and
                records (its .gz bytes may differ between compressions).

scripts/run_vectors.sh results: the first line is {"provenance": P}, then one line per selected
entry ({"entry", source: counts}):
  P = {"format": 3,
       "runner": [word digests] | null,  "exact_nan": rjtest ran with --exact-nan,
       "inventory_sha256", "decided_gaps_sha256",
       "manifest_check": false under --no-manifest-check (the results are unverified),
       "verdicts": {source: {entry: P/F/N/D in file order, D for decided notTranslated}},
       "results_sha256": digest of the other provenance fields and all result rows,
       "manifests": {source: sha256 of the manifest the files matched} (when checked),
       "selection": {"entries": REGEX, "family": NAME | null, "registered": bool,
                     "sources": [source], "count": selected entries,
                     "entries_sha256": sha256 of the selected names, one per line},
       "files": {"<source>/<family>.jsonl.gz": vector file digest, of every file replayed
                 (sha256 only when unchecked)}}
The vector file digest binds every record to (file, line): a consumer that finds the same
digest in the file it reads knows which records the counts are of.
"""
import collections
import gzip
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

FORMAT = 3
EXHAUSTIVE_FORMAT = 1
SOURCES = ('upstream', 'oracle')
COUNTS = ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')
MANIFESTS = {'upstream': os.path.join('inventory', 'upstream_vectors.manifest.json'),
             'oracle': os.path.join('inventory', 'oracle_vectors.manifest.json')}
# The field of a manifest's file entry that pins the file's contents, per source.
PINNED = {'upstream': 'sha256', 'oracle': 'content_sha256'}
INVENTORY = os.path.join('inventory', 'db', 'entry_points.jsonl')
GAPS = os.path.join('inventory', 'db', 'gaps.jsonl')
RERUN = 'rerun scripts/run_vectors.sh'


class ProvenanceError(Exception):
    """Results that cannot be trusted for the current tree (exit status 2)."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_or_none(path):
    return sha256_file(path) if os.path.isfile(path) else None


def runner_digest(words):
    """The runner digest of a command (module docstring); None for lake."""
    if not words or os.path.basename(words[0]) == 'lake':
        return None
    out = []
    for i, w in enumerate(words):
        p = shutil.which(w) if i == 0 else w
        out.append(f'file:{sha256_file(p)}' if p and os.path.isfile(p) else f'arg:{w}')
    return out


def runner_argv(root, env=None):
    """The runner a consumer runs: RJTEST (shell words), else `lake build rjtest` in root and
    root/.lake/build/bin/rjtest."""
    env = os.environ if env is None else env
    if env.get('RJTEST'):
        return shlex.split(env['RJTEST'])
    try:
        p = subprocess.run(['lake', 'build', 'rjtest'], cwd=root, stdout=sys.stderr,
                           stderr=sys.stderr)
    except OSError as e:
        raise ProvenanceError(f'cannot run lake build rjtest: {e}') from None
    if p.returncode:
        raise ProvenanceError(f'lake build rjtest exited {p.returncode}')
    return [os.path.join(root, '.lake', 'build', 'bin', 'rjtest')]


def inventory_sha256(root, env=None):
    """The inventory digest of what rjtest reads when run from root."""
    env = os.environ if env is None else env
    return sha256_or_none(os.path.join(root, env.get('RJTEST_INVENTORY') or INVENTORY))


def decided_gaps(path):
    pairs = set()
    with open(path) as f:
        for line in f:
            if line.strip():
                g = json.loads(line)
                if g.get('gap') in ('G1', 'G3') and g.get('entry'):
                    pairs.add((g['entry'], g['mode']))
    return pairs


def decided_gaps_sha256(path):
    return hashlib.sha256(json.dumps(sorted(decided_gaps(path))).encode()).hexdigest()


def file_digest(path):
    """The vector file digest of a .jsonl.gz file (module docstring); ProvenanceError when it
    does not decompress."""
    content, records, last = hashlib.sha256(), 0, b'\n'
    try:
        z = subprocess.Popen(['zcat', '--', path], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    except OSError as e:
        raise ProvenanceError(f'{path}: {e}') from None
    while chunk := z.stdout.read(1 << 22):
        content.update(chunk)
        records += chunk.count(b'\n')
        last = chunk[-1:]
    err = z.stderr.read().decode(errors='replace').strip()
    if z.wait():
        raise ProvenanceError(f'{path} does not decompress: {err[-300:]}')
    return {'sha256': sha256_file(path), 'records': records + (last != b'\n'),
            'content_sha256': content.hexdigest()}


def manifest_problems(source, path, digest, manifest, manifest_path):
    """Why a vector file does not match its manifest entry (empty when it does)."""
    name = os.path.basename(path)
    want = (manifest.get('files') or {}).get(name)
    if not isinstance(want, dict):
        return [f'{path}: {manifest_path} lists no {name}']
    out = []
    field = PINNED[source]
    if digest[field] != want.get(field):
        out.append(f'{path}: {field} {digest[field]} differs from {manifest_path} '
                   f'({want.get(field)})')
    if digest['records'] != want.get('records'):
        out.append(f'{path}: {digest["records"]} records, {manifest_path} has '
                   f'{want.get("records")}')
    return out


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def read_results(path):
    """(provenance, entry lines) of a scripts/run_vectors.sh results file; ProvenanceError when
    it has no provenance line of FORMAT, or a malformed line."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise ProvenanceError(f'{path}: {e}') from None
    try:
        head = json.loads(lines[0], object_pairs_hook=unique_fields) if lines else None
    except ValueError:
        head = None
    if not isinstance(head, dict) or not isinstance(head.get('provenance'), dict):
        raise ProvenanceError(f'{path}: no provenance line (results of an older '
                              f'scripts/run_vectors.sh, or not a results file): {RERUN}')
    prov = head['provenance']
    if prov.get('format') != FORMAT:
        raise ProvenanceError(f'{path}: results format {prov.get("format")!r}, expected '
                              f'{FORMAT}: {RERUN}')
    rows = []
    for n, line in enumerate(lines[1:], 2):
        try:
            r = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(r, dict) or not isinstance(r.get('entry'), str):
                raise ValueError('no entry')
        except ValueError as e:
            raise ProvenanceError(f'{path}:{n}: not a run_vectors.sh result line ({e})') from None
        rows.append(r)
    return prov, rows


def results_digest(prov, rows):
    """Bind ordered verdicts and summaries to the inputs and runner. Like the other
    digests this detects edits, not a malicious producer reissuing the whole report."""
    meta = {k: v for k, v in prov.items() if k != 'results_sha256'}
    return hashlib.sha256(json.dumps([meta, rows], sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def check_results(prov, rows, root, argv, path='results'):
    """Refuse (ProvenanceError) results that are unverified (--no-manifest-check), or whose
    runner, inventory, decided gaps, manifests or vector files differ from the current ones:
    argv is the runner the consumer runs; the manifests, entry_points.jsonl and gaps.jsonl are
    root's. Each source of a result line must have been replayed, with the digest of the entry's
    family file recorded and equal to the manifest's."""
    if prov.get('manifest_check') is not True:
        raise ProvenanceError(f'{path}: unverified results (scripts/run_vectors.sh '
                              f'--no-manifest-check did not check the vector files against the '
                              f'manifests): {RERUN} without --no-manifest-check')
    if prov.get('runner') is None:
        raise ProvenanceError(f'{path}: the runner that replayed is not identified (RJTEST ran '
                              f'lake): {RERUN} with RJTEST unset or naming the rjtest binary')
    problems = []
    try:
        current = runner_digest(argv)
    except OSError as e:
        raise ProvenanceError(f'cannot read the runner {argv}: {e}') from None
    if prov['runner'] != current:
        problems.append(f'rjtest differs (replayed by {" ".join(prov["runner"])}, the current '
                        f'runner is {" ".join(current or ["lake"])})')
    inv, gaps = os.path.join(root, INVENTORY), os.path.join(root, GAPS)
    family = {}
    try:
        if prov.get('inventory_sha256') != sha256_or_none(inv):
            problems.append(f'{inv} differs from the one rjtest read')
        if prov.get('decided_gaps_sha256') != decided_gaps_sha256(gaps):
            problems.append(f'the decided gaps (G1/G3 pairs) of {gaps} changed')
        with open(inv) as f:
            for line in f:
                r = json.loads(line)
                family[r['entry']] = r['family']
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ProvenanceError(f'{e}') from None
    sel, files = prov.get('selection'), prov.get('files')
    sources = sel.get('sources') if isinstance(sel, dict) else None
    if not isinstance(sources, list) or not isinstance(files, dict) or \
            not isinstance(prov.get('manifests'), dict):
        raise ProvenanceError(f'{path}: malformed provenance (selection.sources, files, '
                              f'manifests): {RERUN}')
    if not sources or any(src not in SOURCES for src in sources) or len(set(sources)) != len(sources):
        raise ProvenanceError(f'{path}: invalid replay sources {sources!r}')
    names = [r['entry'] for r in rows]
    if len(set(names)) != len(names):
        raise ProvenanceError(f'{path}: duplicate entry in replay results')
    digest = hashlib.sha256(''.join(e + '\n' for e in names).encode()).hexdigest()
    if type(sel.get('count')) is not int or sel['count'] != len(rows) or \
            sel.get('entries_sha256') != digest:
        raise ProvenanceError(f'{path}: replay rows differ from selected entries')
    for src in sources:
        mpath = os.path.join(root, MANIFESTS[src])
        try:
            msha = sha256_file(mpath)
            with open(mpath) as f:
                man = json.load(f)
        except (OSError, ValueError) as e:
            raise ProvenanceError(f'{mpath}: {e}') from None
        if prov['manifests'].get(src) != msha:
            problems.append(f'the {src} files were checked against another manifest than {mpath}')
            continue
        field = PINNED[src]
        for key, d in sorted(files.items()):
            if key.startswith(src + '/'):
                want = (man.get('files') or {}).get(key[len(src) + 1:]) or {}
                if not isinstance(d, dict) or d.get(field) is None or \
                        d.get(field) != want.get(field) or d.get('records') != want.get('records'):
                    problems.append(f'{key} differs from {mpath}')
    for r in rows:
        e = r['entry']
        if e not in family or set(r) != {'entry', *sources}:
            raise ProvenanceError(f'{path}: {e}: expected entry and sources {sources}')
        for src in sources:
            c = r[src]
            if not isinstance(c, dict) or set(c) != set(COUNTS) or \
                    any(type(v) is not int or v < 0 for v in c.values()) or \
                    c['notTranslatedDecided'] > c['notTranslated']:
                raise ProvenanceError(f'{path}: {e}: invalid {src} counts')
            key = f'{src}/{family[e]}.jsonl.gz'
            if key not in files:
                problems.append(f'{e}: no digest of {key}')
        if len(problems) > 8:
            break
    if problems:
        raise ProvenanceError(f'{path}: stale results: ' + '; '.join(problems[:8]) +
                              (' (and more)' if len(problems) > 8 else '') + f': {RERUN}')

    traces = prov.get('verdicts')
    if not isinstance(traces, dict) or set(traces) != set(sources):
        raise ProvenanceError(f'{path}: missing replay verdicts')
    for src in sources:
        if not isinstance(traces[src], dict) or set(traces[src]) != set(names):
            raise ProvenanceError(f'{path}: {src} verdicts differ from selected entries')
        for row in rows:
            entry = row['entry']
            trace = traces[src][entry]
            if not isinstance(trace, str) or set(trace) - set('PFND'):
                raise ProvenanceError(f'{path}: {entry}: invalid {src} verdicts')
            p, f, n, d = (trace.count(code) for code in 'PFND')
            if row[src] != dict(zip(COUNTS, (p, f, n + d, d))):
                raise ProvenanceError(f'{path}: {entry}: {src} totals differ from replay verdicts')
    if prov.get('results_sha256') != results_digest(prov, rows):
        raise ProvenanceError(f'{path}: replay digest mismatch: {RERUN}')


def check_counts(prov, rows, root, path):
    """Reconcile totals against the manifests. Only successful calls in a declared
    gap mode can contribute to the decided subset. Scan just the files claiming gaps."""
    pairs = decided_gaps(os.path.join(root, GAPS))
    with open(os.path.join(root, INVENTORY)) as f:
        family = {r['entry']: r['family'] for r in map(json.loads, f)}
    for src in prov['selection']['sources']:
        with open(os.path.join(root, MANIFESTS[src])) as f:
            manifest = json.load(f)
        claims = collections.defaultdict(set)
        for r in rows:
            entry, c = r['entry'], r[src]
            total = c['pass'] + c['fail'] + c['notTranslated']
            expected = manifest['records_by_entry'].get(entry, {}).get('total', 0)
            if total != expected:
                raise ProvenanceError(f'{path}: {entry}: {total} {src} records, expected {expected}')
            if c['notTranslated']:
                claims[family[entry]].add(entry)
        for fam, entries in claims.items():
            name = fam + '.jsonl.gz'
            directory = os.environ.get(src.upper() + '_VECTORS') or os.path.join(root, 'vectors', src)
            file = os.path.join(directory, name)
            positions = collections.Counter()
            content = hashlib.sha256()
            try:
                with gzip.open(file, 'rb') as f:
                    for line in f:
                        content.update(line)
                        r = json.loads(line)
                        entry = r['entry']
                        if entry not in entries:
                            continue
                        i = positions[entry]
                        positions[entry] += 1
                        trace = prov['verdicts'][src][entry]
                        if i >= len(trace):
                            raise ProvenanceError(f'{entry}: too many {src} records')
                        eligible = r['out']['rc'] == 0 and (entry, int(r['flags'], 16) >> 16 & 7) in pairs
                        if trace[i] in 'ND' and (trace[i] == 'D') != eligible:
                            raise ProvenanceError(f'{entry}: decided gaps differ from eligible {src} calls at {i}')
                digest = sha256_file(file) if src == 'upstream' else content.hexdigest()
            except (OSError, EOFError, ValueError, KeyError, TypeError) as e:
                raise ProvenanceError(f'{file}: {e}') from None
            if digest != manifest['files'][name][PINNED[src]]:
                raise ProvenanceError(f'{file}: differs from the {src} manifest')
            for entry in entries:
                if positions[entry] != len(prov['verdicts'][src][entry]):
                    raise ProvenanceError(f'{file}: wrong record count for {entry}')


def exhaustive_provenance(argv, harness, root, env=None):
    """The provenance of a scripts/run_exhaustive.sh run of harness by the runner argv."""
    return {'format': EXHAUSTIVE_FORMAT, 'runner': runner_digest(argv),
            'harness_sha256': sha256_file(harness),
            'inventory_sha256': inventory_sha256(root, env)}
