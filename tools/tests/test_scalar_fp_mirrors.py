# SPDX-License-Identifier: MIT
"""Test of tools/gen/scalar_fp_mirrors.py: the committed RjArith/Api/ScalarFp.lean is exactly
what the generator produces (--check), --check reports a difference as a unified diff, a write
restores the file byte for byte, and an inventory that disagrees with upstream is an input error.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout).
Usage: test_scalar_fp_mirrors.py   (from anywhere)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'scalar_fp_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'ScalarFp.lean')
RJ = os.environ.get('RJ')
assert RJ, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, RJ, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is the generator's output.
rc, out = run('--check')
assert rc == 0 and 'is up to date' in out, out

with tempfile.TemporaryDirectory() as tmp:
    for rel in [os.path.join('inventory', 'db', 'entry_points.jsonl'),
                os.path.join('inventory', 'db', 'semantic_mapping.jsonl'),
                os.path.join('inventory', 'upstream.lock.json'), OUT]:
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))
    scalar = os.path.join(tmp, 'RjArith', 'Scalar')
    os.makedirs(scalar)
    for name in os.listdir(os.path.join(ROOT, 'RjArith', 'Scalar')):
        shutil.copy(os.path.join(ROOT, 'RjArith', 'Scalar', name), scalar)
    committed = open(os.path.join(ROOT, OUT)).read()
    lean = os.path.join(tmp, OUT)

    # A changed line is a difference, shown as a unified diff.
    old = '`S_CMP_EQ_I32`: SCC is the signed 32-bit predicate `a == b`.'
    assert old in committed
    with open(lean, 'w') as f:
        f.write(committed.replace(old, '`S_CMP_EQ_I32`: SCC.', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '-/-- `S_CMP_EQ_I32`: SCC.' in out, out

    # Writing restores it byte for byte.
    rc, out = run('--root', tmp)
    assert rc == 0 and 'wrote' in out, out
    assert open(lean).read() == committed

    # An inventory entry defined at another line than upstream's definition is an input error.
    path = os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl')
    text = open(path).read()
    bad = text.replace('src/scalar/scalar_compare.cpp:126"', 'src/scalar/scalar_compare.cpp:127"', 1)
    assert bad != text
    with open(path, 'w') as f:
        f.write(bad)
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'rj_arith_s_cmp_eq_i32' in out, out

print('test_scalar_fp_mirrors: ok')
