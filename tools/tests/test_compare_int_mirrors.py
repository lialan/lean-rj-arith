# SPDX-License-Identifier: MIT
"""Test of tools/gen/compare_int_mirrors.py: the committed RjArith/Api/CompareInt.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and a doctored inventory (NaN
freedom outside the allowed set, a malformed row) or upstream body is an input error (exit 2,
also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_compare_int_mirrors.py   (from anywhere)
"""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'compare_int_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'CompareInt.lean')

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
    for rel in ('upstream.lock.json', os.path.join('db', 'semantic_mapping.jsonl')):
        shutil.copy(os.path.join(ROOT, 'inventory', rel), os.path.join(tmp, 'inventory', rel))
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
        f.write(committed.replace('CompareInt.mirrorWave32 .b16 true .less',
                                  'CompareInt.mirrorWave32 .b16 false .less', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '-def rj_arith_v_cmp_lt_i16_w32' in out and 'differs' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out

# Fail closed on a doctored inventory or upstream body.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, rj).fail_closed(
    'rj_arith_v_cmp_lt_i16_w32',
    body=('lib/arith/src/compare/integer_compare.cpp',
          '  return compare_wave32<16, true, rocjitsu::arith::CompareLess>(',
          '  flags |= RJ_ARITH_FP16_OVFL;\n'
          '  return compare_wave32<16, true, rocjitsu::arith::CompareLess>('),
    body_needle='rj_arith_v_cmp_lt_i16_w32: unexpected definition')
print('test_compare_int_mirrors: ok')
