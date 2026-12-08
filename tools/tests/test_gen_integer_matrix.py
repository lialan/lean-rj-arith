# SPDX-License-Identifier: MIT
"""Test of tools/gen/gen_integer_matrix.py: the committed RjArith/Api/IntegerMatrix.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte, and
`--check` reports a changed or missing file with exit status 1.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_gen_integer_matrix.py   (from anywhere)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'gen_integer_matrix.py')
OUT = os.path.join('RjArith', 'Api', 'IntegerMatrix.lean')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '59 mirrors' in out, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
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
    old = 'Int.mfmaI8 { shape := ⟨32, 8, 1⟩, allowSaturation := false }'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'Int.mfmaI8 { shape := ⟨32, 8, 1⟩ }', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  Int.mfmaI8 { shape := ⟨32, 8, 1⟩, allowSaturation := false }' in out \
        and 'differs' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
p = subprocess.run([sys.executable, '-I', TOOL, '/nonexistent'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
print('test_gen_integer_matrix: ok')
