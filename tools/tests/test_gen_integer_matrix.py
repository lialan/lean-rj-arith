# SPDX-License-Identifier: MIT
"""Test of tools/gen/gen_integer_matrix.py: the committed RjArith/Api/IntegerMatrix.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and a doctored inventory (NaN
freedom outside the allowed set, template arguments or extents that disagree with upstream, a
malformed row) or upstream body is an input error (exit 2, also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_gen_integer_matrix.py   (from anywhere)
"""
import os
import shutil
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
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    shutil.copy(os.path.join(ROOT, 'inventory', 'db', 'semantic_mapping.jsonl'),
                os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl'))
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
    old = 'Int.mfmaI8 (.binding .gfx908 ⟨32, 8, 1⟩)'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'Int.mfmaI8 (.binding .gfx90a ⟨32, 8, 1⟩)', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  Int.mfmaI8 (.binding .gfx908 ⟨32, 8, 1⟩)' in out \
        and 'differs' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
p = subprocess.run([sys.executable, '-I', TOOL, '/nonexistent'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr

# Fail closed on a doctored inventory or upstream body.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
DOT = 'rj_arith_v_dot4_i32_iu8_w32'
RET = ('  return run<8, false, false, false, false>(flags, exec_mask, instruction_flags, d, a, b, '
       'c);')
gen = gen_cli.Generator(TOOL, OUT, rj)
gen.fail_closed(DOT, drops=('modes', 'defined_at', 'forwards_to', 'operands'),
                body=('lib/arith/src/dot/integer_dot.cpp', RET,
                      '  instruction_flags &= ~RJ_ARITH_ALU_CLAMP;\n' + RET),
                body_needle=f'{DOT}: unexpected definition')


def edit(entry, change):
    def go(name, row):
        if name == entry:
            change(row)
        return row
    return go


# Checks that were `assert`s (dropped by `python3 -O`) and the inventory/upstream agreement.
for what, entry, change in [
        ('inventory template arguments', DOT,
         lambda r: r['forwards_to']['template_args'].__setitem__(1, 'true')),
        ('a dot read extent', DOT,
         lambda r: r['operands']['inputs'][0].__setitem__('read_extent', 2)),
        ('an MFMA write extent', 'rj_arith_v_mfma_i32_32x32x4_2b_i8_w64_gfx908',
         lambda r: r['operands']['outputs'][0]['write_extent'].__setitem__(0, 1)),
        ('a SWMMAC index extent', 'rj_arith_v_swmmac_i32_16x16x32_iu8_w32',
         lambda r: [o.__setitem__('read_extent', 2) for o in r['operands']['inputs']
                    if o['name'] == 'index'])]:
    for optimize in (False, True):
        gen.check(f'{what}{" under python3 -O" if optimize else ""}', edit(entry, change),
                  optimize=optimize, needle=entry)
print('test_gen_integer_matrix: ok')
