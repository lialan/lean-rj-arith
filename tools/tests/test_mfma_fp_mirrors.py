# SPDX-License-Identifier: MIT
"""Test of tools/gen/mfma_fp_mirrors.py: the committed RjArith/Api/MfmaFp.lean is the generator's
output (`--check`), generation into an empty tree reproduces it byte for byte, `--check` reports a
changed or missing file with exit status 1, and an inventory/upstream mismatch is an error.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_mfma_fp_mirrors.py   (from anywhere)
"""
import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'mfma_fp_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'MfmaFp.lean')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '133 mirrors' in out, out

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
    old = 'Mfma.f32Gfx950 ⟨16, 4, 1⟩ f.flags ctl'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'Mfma.f32Gfx950 ⟨16, 4, 4⟩ f.flags ctl', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    Mfma.f32Gfx950 ⟨16, 4, 1⟩ f.flags ctl' in out and 'differs' in out, out

# The generator checks inventory extents against the kernel shapes and the mode-7 NaN freedom.
spec = importlib.util.spec_from_file_location('mfma_fp_mirrors', TOOL)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
xs = {x['entry']: x for x in gen.entries(rj)}
assert len(xs) == 133
x = dict(xs['rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950'])
x['ins'] = dict(x['ins'], a=dict(x['ins']['a'], read_extent=2))
try:
    gen.mirror(x)
    raise AssertionError('a wrong A extent was accepted')
except gen.GenError as err:
    assert 'a extent 2' in str(err), err
x = dict(xs['rj_arith_v_smfmac_f32_16x16x32_f16_w64'], nf7='loose')
try:
    gen.mirror(x)
    raise AssertionError('a loose mode-7 SMFMAC was accepted')
except gen.GenError as err:
    assert 'nan_freedom loose' in str(err), err

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
print('test_mfma_fp_mirrors: ok')
