#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the upstream citations of the Lean sources, and the cited text against its manifest.

Every `Upstream: <path>:<lines> @ <sha>` line (also `Upstream contract: ...`) in RjArith/**/*.lean
must resolve: <path> (relative to the rocm-systems root, e.g.
emulation/rocjitsu/lib/arith/src/register/dpp.cpp) is a file of the pinned checkout, <lines> is a
comma-separated list of line numbers and ranges `a-b` (a <= b) within the file, and <sha> is a
prefix of the pinned rocm-systems commit (inventory/upstream.lock.json). A line that mentions
`Upstream` followed by a colon but does not parse is a failure too.

The cited text is pinned as well: inventory/upstream_citations.manifest.json holds, per upstream
file and cited line range (`a` or `a-b`), the sha256 of the range's whitespace-normalised text
(the lines joined with newlines, every run of white space replaced by one space, stripped), and
the rocm-systems commit it was written at. Every cited range must have an entry with the hash of
its text in RJ_DIR, the manifest must hold no other range, and its commit must be the pinned one.
So a re-pin that changes the text of any cited range (a shared template as much as an entry
body), or a citation added or moved without review, fails until the manifest is rewritten.

`--update` rewrites the manifest from the current citations and RJ_DIR (it does not read the old
one, so it also repairs a manifest with merge conflicts); it refuses while a citation does not
resolve. Run it after reviewing the Lean translations against the changed or newly cited text:
deliberately on a re-pin, and when merging a branch that adds or moves citations.

Usage: check_lean_citations.py RJ_DIR [--root REPO] [--update]
  RJ_DIR    emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  REPO      repository root to scan (default: this repository)
  --update  rewrite REPO/inventory/upstream_citations.manifest.json instead of checking it
Exit status 1 lists every failure; 2 usage.
"""
import hashlib
import json
import os
import re
import sys

CITE = re.compile(r'Upstream(?: [a-z]+)?: (\S+?):([0-9][0-9,\-]*) @ ([0-9a-f]+)\b')
MENTION = re.compile(r'Upstream(?: [a-z]+)?:')
PREFIX = 'emulation/rocjitsu/'
MANIFEST = os.path.join('inventory', 'upstream_citations.manifest.json')
NORMALISATION = ('sha256 of the cited lines joined with newlines, every run of white space '
                 'replaced by one space, stripped')
UPDATE = 'python3 tools/check_lean_citations.py "$RJ" --update'


def pinned_commit(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit']
    except (OSError, KeyError, ValueError):
        return 'e74d2436'


def resolve(rj, path):
    if path.startswith(PREFIX):
        return os.path.join(rj, path[len(PREFIX):])
    return os.path.join(rj, '..', '..', path)


def ranges(spec):
    out = []
    for part in spec.split(','):
        m = re.fullmatch(r'([0-9]+)(?:-([0-9]+))?', part)
        if not m:
            return None
        a = int(m.group(1))
        b = int(m.group(2) or a)
        out.append((a, b))
    return out


def range_key(a, b):
    return str(a) if a == b else f'{a}-{b}'


def text_hash(lines, a, b):
    """sha256 of the whitespace-normalised text of 1-based lines a..b."""
    text = ' '.join('\n'.join(lines[a - 1:b]).split())
    return hashlib.sha256(text.encode()).hexdigest()


def read_source(path):
    """The lines of an upstream file (None when it cannot be read)."""
    try:
        with open(path, errors='replace') as f:
            text = f.read()
    except OSError:
        return None
    lines = text.split('\n')
    if text.endswith('\n'):
        lines.pop()
    return lines


def scan(rj, repo):
    """(citation count, resolution failures, {(path, a, b): [citing sites]}, {path: lines})."""
    commit = pinned_commit(repo)
    sources, failures, cited, count = {}, [], {}, 0
    for base, dirs, files in os.walk(os.path.join(repo, 'RjArith')):
        dirs.sort()
        for name in sorted(files):
            if not name.endswith('.lean'):
                continue
            src = os.path.join(base, name)
            rel = os.path.relpath(src, repo)
            with open(src) as f:
                lines = f.read().splitlines()
            for no, line in enumerate(lines, 1):
                if not MENTION.search(line):
                    continue
                where = f'{rel}:{no}'
                m = CITE.search(line)
                if not m:
                    failures.append(f'{where}: unparsable citation: {line.strip()}')
                    continue
                count += 1
                path, spec, sha = m.groups()
                if not commit.startswith(sha):
                    failures.append(f'{where}: {sha} is not the pinned commit {commit[:8]}')
                if path not in sources:
                    sources[path] = read_source(resolve(rj, path))
                if sources[path] is None:
                    failures.append(f'{where}: {path} does not exist under {rj}')
                    continue
                n = len(sources[path])
                rs = ranges(spec)
                if rs is None:
                    failures.append(f'{where}: bad line list {spec}')
                    continue
                for a, b in rs:
                    if not 1 <= a <= b <= n:
                        failures.append(f'{where}: {path}:{a}-{b} outside 1-{n}')
                    else:
                        cited.setdefault((path, a, b), []).append(where)
    return count, failures, cited, sources


def manifest_ranges(cited, sources):
    """{path: {range key: hash}} of the cited ranges, files and ranges in order."""
    out = {}
    for path, a, b in sorted(cited):
        out.setdefault(path, {})[range_key(a, b)] = text_hash(sources[path], a, b)
    return out


def sites(where):
    more = f' and {len(where) - 2} more' if len(where) > 2 else ''
    return ', '.join(where[:2]) + more


def load_manifest(repo):
    """(commit, {path: {range key: hash}}) of the committed manifest; ValueError when it is
    missing or malformed."""
    path = os.path.join(repo, MANIFEST)
    try:
        with open(path) as f:
            manifest = json.load(f)
    except FileNotFoundError:
        raise ValueError(f'{MANIFEST} is missing')
    except (OSError, ValueError) as e:
        raise ValueError(f'{MANIFEST} is unreadable ({type(e).__name__}: {e})')
    commit = manifest.get('upstream_commit') if isinstance(manifest, dict) else None
    recorded = manifest.get('ranges') if isinstance(manifest, dict) else None
    if not (isinstance(commit, str) and isinstance(recorded, dict) and all(
            isinstance(v, dict) and all(isinstance(h, str) for h in v.values())
            for v in recorded.values())):
        raise ValueError(f'{MANIFEST} is malformed (expected upstream_commit and '
                         'ranges: {file: {range: sha256}})')
    return commit, recorded


def check_manifest(repo, cited, sources):
    """Failures of the cited text against the manifest."""
    try:
        commit, recorded = load_manifest(repo)
    except ValueError as e:
        return [str(e)]
    failures = []
    pinned = pinned_commit(repo)
    if commit != pinned:
        failures.append(f'{MANIFEST} was written at rocm-systems {commit[:12]}, the pin is '
                        f'{pinned[:12]}: review the cited texts that changed, then update it')
    current = manifest_ranges(cited, sources)
    for (file, a, b), where in sorted(cited.items()):
        key = range_key(a, b)
        old = recorded.get(file, {}).get(key)
        new = current[file][key]
        if old is None:
            failures.append(f'{file}:{key} (cited at {sites(where)}) has no manifest entry: a new '
                            'or moved citation; check the Lean translation against the cited '
                            'text, then update the manifest')
        elif old != new:
            failures.append(f'{file}:{key} (cited at {sites(where)}): the cited text changed '
                            f'since the manifest was written (sha256 {old[:12]}..., now '
                            f'{new[:12]}...); review the Lean translation against the new text, '
                            'then update the manifest')
    for file in sorted(recorded):
        for key in sorted(set(recorded[file]) - set(current.get(file, {}))):
            failures.append(f'{file}:{key}: stale manifest entry (no citation cites it any '
                            'more); update the manifest')
    return failures


def write_manifest(repo, cited, sources):
    data = {
        'comment': 'The text of every line range an `Upstream:` citation in RjArith/ cites. '
                   f'Written by `{UPDATE}`, checked by tools/check_lean_citations.py.',
        'normalisation': NORMALISATION,
        'upstream_commit': pinned_commit(repo),
        'ranges': manifest_ranges(cited, sources),
    }
    with open(os.path.join(repo, MANIFEST), 'w') as f:
        f.write(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    return sum(len(v) for v in data['ranges'].values())


def main(argv):
    args = argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    update = '--update' in args
    if update:
        args.remove('--update')
    if '--root' in args:
        i = args.index('--root')
        if i + 1 >= len(args):
            print(__doc__, file=sys.stderr)
            return 2
        repo = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or args[0].startswith('-'):
        print(__doc__, file=sys.stderr)
        return 2
    count, failures, cited, sources = scan(args[0], repo)
    for f in failures:
        print(f'FAIL {f}')
    if update:
        if failures:
            print(f'check_lean_citations: {len(failures)} failures; fix the citations first, '
                  f'{MANIFEST} not written')
            return 1
        n = write_manifest(repo, cited, sources)
        print(f'check_lean_citations: wrote {MANIFEST} ({n} cited ranges, {count} citations)')
        return 0
    text = check_manifest(repo, cited, sources)
    for f in text:
        print(f'FAIL {f}')
    if text:
        print(f'check_lean_citations: the cited text needs review; then update the manifest with '
              f'`{UPDATE}` (from the repository root) and commit {MANIFEST}')
    print(f'check_lean_citations: {count} citations, {len(cited)} cited ranges, '
          f'{len(failures) + len(text)} failures')
    return 1 if failures or text else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
