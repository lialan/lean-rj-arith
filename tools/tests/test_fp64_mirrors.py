# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp64_mirrors.py: the committed RjArith/Api/Fp64.lean is the generator's output
(`--check`), generation into an empty tree reproduces it byte for byte, `--check` reports a
changed or missing file with exit status 1, and the NaN-free modes follow the inventory.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_fp64_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'fp64_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'Fp64.lean')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    for name in (os.path.join('inventory', 'upstream.lock.json'), MAPPING):
        shutil.copy(os.path.join(ROOT, name), os.path.join(tmp, name))
    target = os.path.join(tmp, OUT)

    # A missing file fails the check.
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and 'is missing' in out, out

    # Generation reproduces the committed file byte for byte.
    rc, out = run('--root', tmp)
    assert rc == 0, out
    with open(target) as f:
        assert f.read() == committed, 'generated file differs from the committed one'
    rc, out = run('--check', '--root', tmp)
    assert rc == 0, out

    # A hand edit is reported with a diff.
    with open(target, 'w') as f:
        f.write(committed.replace('(Fp.F64.entry2 semStrict .add { rdna3 := true, acceptExact := true })',
                                  '(Fp.F64.entry2 semStrict .add { acceptExact := true })', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    (Fp.F64.entry2 semStrict .add { rdna3' in out and 'differs' in out, out

    # The NaN-free modes come from the inventory: freeing mode 2 of one entry changes its mirror.
    rows = []
    with open(os.path.join(tmp, MAPPING)) as f:
        for line in f:
            r = json.loads(line)
            if r['entry'] == 'rj_arith_v_add_f64_w32':
                r['modes']['2']['nan_freedom'] = 'loose'
            rows.append(json.dumps(r))
    with open(os.path.join(tmp, MAPPING), 'w') as f:
        f.write('\n'.join(rows) + '\n')
    rc, out = run('--root', tmp)
    assert rc == 0, out
    with open(target) as f:
        assert 'Fp64.mirror2 "trapsts" [semLoose, semStrict]' in f.read()

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_fp64_mirrors: ok')
