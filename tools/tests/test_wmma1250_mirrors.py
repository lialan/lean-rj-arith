# SPDX-License-Identifier: MIT
"""Test of tools/gen/wmma1250_mirrors.py: the committed RjArith/Api/Wmma1250.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and an unsupported or
inconsistent `nan_freedom` or a malformed row in the inventory (read from `--root`), or an
upstream forwarding body that is not exactly the `evaluate<...>` call of the entry's parameters
or whose arguments disagree with the entry name, fails closed with exit status 2, also under
`python3 -O`.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_wmma1250_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'wmma1250_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'Wmma1250.lean')
WMMA = os.path.join('lib', 'arith', 'src', 'wmma')
HEADER = os.path.join('lib', 'arith', 'include', 'rj_arith', 'detail', 'rj_arith_wmma.h')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')
SOURCES = ['wmma_gfx1250_f32.cpp', 'wmma_gfx1251_f64.cpp', 'wmma_gfx1250_half.cpp',
           'wmma_gfx1250_fp8.cpp', 'wmma_gfx1250_mixed.cpp', 'swmmac_gfx1250_float.cpp']

rj = os.environ.get('RJ')
if not rj:
    sys.exit('set RJ to emulation/rocjitsu of the pinned rocm-systems checkout')


def expect(cond, msg):
    if not cond:
        sys.exit(f'test_wmma1250_mirrors: FAIL: {msg}')


def run(*args, rj_dir=None):
    p = subprocess.run([sys.executable, '-I', '-O', TOOL, rj_dir or rj, *args],
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def tree(tmp):
    """A repository root under `tmp` with the inventory files the generator reads."""
    for rel in (MAPPING, LOCK):
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    return tmp


# The committed file is up to date.
rc, out = run('--check')
expect(rc == 0 and 'is up to date (42 mirrors)' in out, out)

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    tree(tmp)

    # A missing file fails the check.
    rc, out = run('--check', '--root', tmp)
    expect(rc == 1 and 'is missing' in out, out)

    # Generation reproduces the committed file byte for byte.
    rc, out = run('--root', tmp)
    expect(rc == 0 and 'wrote 42 mirrors' in out, out)
    with open(os.path.join(tmp, OUT)) as f:
        expect(f.read() == committed, f'generated {OUT} differs from the committed one')
    rc, out = run('--check', '--root', tmp)
    expect(rc == 0, out)

    # A hand edit is reported with a diff.
    old = ('def rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32 : Mirror := '
           'fp8F32Mirror 64 false false')
    expect(old in committed, old)
    with open(os.path.join(tmp, OUT), 'w') as f:
        f.write(committed.replace(old, old.replace('64 false false', '64 false true'), 1))
    rc, out = run('--check', '--root', tmp)
    expect(rc == 1 and f'+{old}' in out and 'differs' in out, out)


def run_edited(entry, mode, value):
    """Run the tool on a root whose inventory sets `nan_freedom` of `mode` of `entry` to `value`
    (None: unedited)."""
    with tempfile.TemporaryDirectory() as tmp:
        tree(tmp)
        found = False
        with open(os.path.join(ROOT, MAPPING)) as f, open(os.path.join(tmp, MAPPING), 'w') as g:
            for line in f:
                r = json.loads(line)
                if r['entry'] == entry and value is not None:
                    r['modes'][mode]['nan_freedom'] = value
                    line = json.dumps(r) + '\n'
                    found = True
                g.write(line)
        expect(found or value is None, entry)
        return run('--root', tmp)


FP8 = 'rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32'
HALF = 'rj_arith_v_wmma_f32_16x16x32_f16_w32'
SPARSE = 'rj_arith_v_swmmac_f32_16x16x64_f16_w32'
rc, out = run_edited(FP8, '7', None)
expect(rc == 0 and 'wrote 42 mirrors' in out, out)
# Values the templates cannot express, values that disagree with the template's mode-7 model,
# and a NaN-free rejected mode.
for entry, mode, value in ((FP8, '7', 'per-call'), (FP8, '0', 'unknown'), (HALF, '1', 'bogus'),
                           (SPARSE, '7', 'per-call'), (FP8, '7', 'none'), (HALF, '7', 'loose'),
                           (SPARSE, '7', 'loose'), (FP8, '2', 'loose'), (HALF, '0', 'none')):
    rc, out = run_edited(entry, mode, value)
    expect(rc == 2 and f'{entry} mode {mode}: unsupported nan_freedom {value!r}' in out,
           (entry, mode, value, out))

# An upstream forwarding argument that disagrees with the entry name, an unknown form and a
# second forwarding call fail closed.
with tempfile.TemporaryDirectory() as tmp:
    for rel in [os.path.join(WMMA, s) for s in SOURCES] + [HEADER]:
        os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
        shutil.copy(os.path.join(rj, rel), os.path.join(tmp, rel))
    tree(tmp)
    rc, out = run('--root', tmp, rj_dir=tmp)
    expect(rc == 0 and 'wrote 42 mirrors' in out, out)
    for name, old, new in (
            ('wmma_gfx1250_fp8.cpp', 'return evaluate<64, false, false, false>(',
             'return evaluate<64, false, true, false>('),
            ('wmma_gfx1250_half.cpp', 'return evaluate<Wmma1250Form::F16>(',
             'return evaluate<Wmma1250Form::Bf16>('),
            ('swmmac_gfx1250_float.cpp', 'return evaluate<16, false, false, 0>(',
             'return evaluate<16, false, false, 4>('),
            ('wmma_gfx1250_mixed.cpp', 'return evaluate<32>(', 'return evaluate<32, 16>('),
            ('wmma_gfx1250_f32.cpp', '  return RJ_ARITH_SUCCESS;\n}',
             '  return evaluate<16>(flags);\n}')):
        path = os.path.join(tmp, WMMA, name)
        with open(path) as f:
            text = f.read()
        expect(old in text, (name, old))
        with open(path, 'w') as f:
            f.write(text.replace(old, new, 1))
        rc, out = run('--root', tmp, rj_dir=tmp)
        expect(rc == 2 and 'wmma1250_mirrors:' in out, (name, new, out))
        with open(path, 'w') as f:
            f.write(text)

# Fail closed on a doctored or malformed inventory, and on a forwarding body with another
# statement or other arguments.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, OUT, rj)
cli.fail_closed(FP8, drops=('modes', 'defined_at', 'signature', 'operands'))
FWD = 'return evaluate<64, false, false, false>(flags, controls, d, a, b, c);'
cli.check('a statement before the forwarding call', upstream=(
    os.path.join(WMMA, 'wmma_gfx1250_fp8.cpp'), FWD, 'flags |= RJ_ARITH_FP16_OVFL;\n  ' + FWD),
    needle='unexpected forwarding body')
cli.check('swapped forwarding arguments', upstream=(
    os.path.join(WMMA, 'wmma_gfx1250_fp8.cpp'), FWD, FWD.replace('a, b', 'b, a')),
    needle='evaluate gets (flags, controls, d, b, a, c)')

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
expect(p.returncode == 2, p.stdout + p.stderr)
rc, out = run('--root')
expect(rc == 2, out)
rc, out = run('--bogus')
expect(rc == 2, out)
p = subprocess.run([sys.executable, '-I', TOOL, '/nonexistent'], capture_output=True, text=True)
expect(p.returncode == 2, p.stdout + p.stderr)
print('test_wmma1250_mirrors: ok')
