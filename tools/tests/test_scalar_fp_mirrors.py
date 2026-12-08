# SPDX-License-Identifier: MIT
"""Test of tools/gen/scalar_fp_mirrors.py: the committed RjArith/Api/ScalarFp.lean is exactly
what the generator produces (--check), --check reports a difference as a unified diff, a write
restores the file byte for byte, and an inventory that disagrees with upstream, has a NaN freedom
outside a mode's allowed set or a missing or extra mode, or is malformed, and an upstream body
with a statement or argument its shape does not have, are input errors (exit 2, also under
`python3 -O`).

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

# Fail closed on a doctored or malformed inventory and on an upstream body off its shape.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, OUT, RJ, needs=(os.path.join('inventory', 'db', 'entry_points.jsonl'),
                                              os.path.join('RjArith', 'Scalar')))
cli.fail_closed('rj_arith_s_add_f32', drops=('modes', 'defined_at', 'category', 'operands'))
ADD = 'return run_policy<rocjitsu::arith::Binary::Add, false>('
cli.check('a statement before the dispatch', upstream=(
    'lib/arith/src/scalar/scalar_fp.cpp', ADD, 'flags |= RJ_ARITH_FP16_OVFL;\n  ' + ADD),
    needle='rj_arith_s_add_f32: unexpected body')
cli.check('another S_CMPK immediate', upstream=(
    'lib/arith/src/scalar/scalar_compare.cpp', '(immediate & 0x8000U) ? 0xffff0000U : 0',
    '(immediate & 0x8000U) ? 0xfff00000U : 0'), needle='unexpected body')
cli.check('mode 1 per-call', lambda name, row: (
    row['modes']['1'].update(nan_freedom='per-call') if name == 'rj_arith_s_add_f32'
    else None) or row, needle="rj_arith_s_add_f32: mode 1 nan_freedom 'per-call'")

print('test_scalar_fp_mirrors: ok')
