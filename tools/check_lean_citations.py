#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the upstream citations of the Lean sources.

Every `Upstream: <path>:<lines> @ <sha>` line (also `Upstream contract: ...`) in RjArith/**/*.lean
must resolve: <path> (relative to the rocm-systems root, e.g.
emulation/rocjitsu/lib/arith/src/register/dpp.cpp) is a file of the pinned checkout, <lines> is a
comma-separated list of line numbers and ranges `a-b` (a <= b) within the file, and <sha> is a
prefix of the pinned rocm-systems commit (inventory/upstream.lock.json). A line that mentions
`Upstream` followed by a colon but does not parse is a failure too.

Usage: check_lean_citations.py RJ_DIR [--root REPO]
  RJ_DIR  emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  REPO    repository root to scan (default: this repository)
Exit status 1 lists every failure.
"""
import json
import os
import re
import sys

CITE = re.compile(r'Upstream(?: [a-z]+)?: (\S+?):([0-9][0-9,\-]*) @ ([0-9a-f]+)\b')
MENTION = re.compile(r'Upstream(?: [a-z]+)?:')
PREFIX = 'emulation/rocjitsu/'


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


def check(rj, repo):
    commit = pinned_commit(repo)
    lengths, failures, count = {}, [], 0
    for base, _dirs, files in os.walk(os.path.join(repo, 'RjArith')):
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
                target = resolve(rj, path)
                if path not in lengths:
                    try:
                        with open(target, errors='replace') as f:
                            lengths[path] = len(f.read().splitlines())
                    except OSError:
                        lengths[path] = None
                n = lengths[path]
                if n is None:
                    failures.append(f'{where}: {path} does not exist under {rj}')
                    continue
                rs = ranges(spec)
                if rs is None:
                    failures.append(f'{where}: bad line list {spec}')
                    continue
                for a, b in rs:
                    if not 1 <= a <= b <= n:
                        failures.append(f'{where}: {path}:{a}-{b} outside 1-{n}')
    return count, failures


def main(argv):
    args = argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if '--root' in args:
        i = args.index('--root')
        repo = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    count, failures = check(args[0], repo)
    for f in failures:
        print(f'FAIL {f}')
    print(f'check_lean_citations: {count} citations, {len(failures)} failures')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
