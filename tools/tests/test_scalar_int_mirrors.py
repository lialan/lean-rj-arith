# SPDX-License-Identifier: MIT
"""Test of tools/gen/scalar_int_mirrors.py: the committed RjArith/Api/ScalarInt.lean is exactly
what the generator produces (--check), and --check reports a difference, a write restores the
file, and an inventory that disagrees with the generator's table, NaN freedom outside the allowed
set and a malformed inventory are input errors (exit 2, also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout).
Usage: test_scalar_int_mirrors.py   (from anywhere)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'scalar_int_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'ScalarInt.lean')
RJ = os.environ.get('RJ')
assert RJ, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, RJ, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is the generator's output.
rc, out = run('--check')
assert rc == 0 and 'is up to date (148 entries)' in out, out

with tempfile.TemporaryDirectory() as tmp:
    for rel in [os.path.join('inventory', 'db', 'entry_points.jsonl'),
                os.path.join('inventory', 'db', 'semantic_mapping.jsonl'),
                os.path.join('inventory', 'upstream.lock.json'), OUT]:
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))
    committed = open(os.path.join(ROOT, OUT)).read()
    lean = os.path.join(tmp, OUT)

    # A changed line is a difference, shown as a unified diff.
    with open(lean, 'w') as f:
        f.write(committed.replace('SCC is the carry out.', 'SCC is the carry.', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '-/-- `S_ADD_CO_U32`: `d = a + b`, SCC is the carry.' in out, out

    # Writing restores it byte for byte.
    rc, out = run('--root', tmp)
    assert rc == 0 and 'wrote' in out, out
    assert open(lean).read() == committed

    # An inventory entry the table lacks is an input error.
    sm = os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl')
    rows = open(sm).read().splitlines(True)
    with open(sm, 'w') as f:
        f.writelines(r for r in rows if '"entry":"rj_arith_s_wqm_b64"' not in r.replace(' ', ''))
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and "missing [], extra ['rj_arith_s_wqm_b64']" in out, out

# Fail closed on a doctored inventory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, RJ, needs=[os.path.join('inventory', 'db', 'entry_points.jsonl')]) \
    .fail_closed('rj_arith_s_add_co_u32', drops=('modes', 'category'))

print('test_scalar_int_mirrors: ok')
