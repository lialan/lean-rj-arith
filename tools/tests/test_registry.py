# SPDX-License-Identifier: MIT
"""Registry check: the mirrors `lake exe rjtest --list` prints are the translated entry points.

- names are unique;
- every name is declared upstream (`inventory/db/entry_points.jsonl`);
- every mirror defined in `RjArith/Api/*.lean` (a `def rj_arith_...`) is registered, and every
  family registry (`RjArith/Api/<Family>.lean` defining `registry`) is part of
  `RjArith.Api.registry` (`RjArith/Api/Registry.lean`).

Usage: test_registry.py   (from the repository root, after `lake build rjtest`)
"""
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

p = subprocess.run(['lake', 'exe', 'rjtest', '--list'], cwd=ROOT, capture_output=True, text=True)
assert p.returncode == 0, p.stdout + p.stderr
names = p.stdout.split()
assert names, 'rjtest --list printed no entry'
dups = sorted({n for n in names if names.count(n) > 1})
assert not dups, f'registered twice: {dups}'

declared = set()
with open(os.path.join(ROOT, 'inventory', 'db', 'entry_points.jsonl')) as f:
    for line in f:
        declared.add(json.loads(line)['entry'])
undeclared = sorted(set(names) - declared)
assert not undeclared, f'registered but not declared upstream: {undeclared}'

api = os.path.join(ROOT, 'RjArith', 'Api')
defined, families = set(), []
for fn in sorted(os.listdir(api)):
    if not fn.endswith('.lean') or fn == 'Registry.lean':
        continue
    text = open(os.path.join(api, fn)).read()
    defined |= set(re.findall(r'^def (rj_arith_\w+)', text, re.M))
    if re.search(r'^def registry\b', text, re.M):
        families.append(fn[:-len('.lean')])
unregistered = sorted(defined - set(names))
assert not unregistered, f'mirrors not registered: {unregistered}'
registry = open(os.path.join(api, 'Registry.lean')).read()
missing = [f for f in families if f'{f}.registry' not in registry]
assert not missing, f'family registries missing from RjArith.Api.registry: {missing}'
print(f'test_registry: ok ({len(names)} entries, {len(families)} families)')
