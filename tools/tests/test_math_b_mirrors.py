# SPDX-License-Identifier: MIT
"""Test of tools/gen/math_b_mirrors.py: the committed RjArith/Api/MathB.lean is exactly what the
generator produces (--check), and --check reports a difference, a write restores the file, and an
inventory that disagrees with the upstream definitions, has a NaN freedom outside a mode's allowed
set or a missing or extra mode, or is malformed, is an input error (exit 2, also under
`python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout).
Usage: test_math_b_mirrors.py   (from anywhere)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'math_b_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'MathB.lean')
RJ = os.environ.get('RJ')
assert RJ, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, RJ, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is the generator's output.
rc, out = run('--check')
assert rc == 0 and 'is up to date (122 entries)' in out, out

with tempfile.TemporaryDirectory() as tmp:
    for rel in [os.path.join('inventory', 'db', name)
                for name in ('entry_points.jsonl', 'semantic_mapping.jsonl', 'gaps.jsonl')] + \
            [os.path.join('inventory', 'upstream.lock.json'), OUT]:
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))
    committed = open(os.path.join(ROOT, OUT)).read()
    lean = os.path.join(tmp, OUT)

    # A changed line is a difference, shown as a unified diff.
    with open(lean, 'w') as f:
        f.write(committed.replace('gfx942, Wave32: `cdnaEntry .gfx942 (.unary .rcp)`.',
                                  'gfx942, Wave32: `cdnaEntry .gfx942 (.unary .rsq)`.', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and \
        '-/-- `V_RCP_F32`, gfx942, Wave32: `cdnaEntry .gfx942 (.unary .rsq)`.' in out, out

    # Writing restores it byte for byte.
    rc, out = run('--root', tmp)
    assert rc == 0 and 'wrote' in out, out
    assert open(lean).read() == committed

    # An upstream definition the inventory lacks is an input error.
    sm = os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl')
    rows = open(sm).read().splitlines(True)
    with open(sm, 'w') as f:
        f.writelines(r for r in rows
                     if '"entry":"rj_arith_v_tanh_f16_w32_gfx1250"' not in r.replace(' ', ''))
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and "missing ['rj_arith_v_tanh_f16_w32_gfx1250'], extra []" in out, out

# Fail closed on a doctored or malformed inventory (the entry bodies are not parsed).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, OUT, RJ, needs=[os.path.join('inventory', 'db', name)
                                              for name in ('entry_points.jsonl', 'gaps.jsonl')])
cli.fail_closed('rj_arith_v_rcp_f32_w32_gfx942', drops=('modes', 'defined_at', 'category'))
cli.check('mode 7 per-call', lambda name, row: (
    row['modes']['7'].update(nan_freedom='per-call') if name == 'rj_arith_v_rcp_f32_w32_gfx942'
    else None) or row, needle="mode 7 nan_freedom 'per-call'")

print('test_math_b_mirrors: ok')
