# SPDX-License-Identifier: MIT
"""Test of tools/gen/conversion_lowp_mirrors.py: the committed RjArith/Api/ConversionLowp.lean is
the generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and an unexpected upstream
definition or an inventory disagreement is an error (exit status 2).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_conversion_lowp_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'conversion_lowp_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'ConversionLowp.lean')
FILES = ['fp8_conversion.cpp', 'fp8_narrow.cpp', 'scaled_narrow.cpp', 'scaled_widen.cpp',
         'wide_scaled_narrow.cpp', 'wide_scaled_widen.cpp']

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args, rj_dir=rj):
    p = subprocess.run([sys.executable, '-I', TOOL, rj_dir, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    for name in ('upstream.lock.json', os.path.join('db', 'semantic_mapping.jsonl'),
                 os.path.join('db', 'entry_points.jsonl')):
        shutil.copy(os.path.join(ROOT, 'inventory', name), os.path.join(tmp, 'inventory', name))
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
        f.write(committed.replace('ConversionLowp.widenWave32 1 false false false .gfx942',
                                  'ConversionLowp.widenWave32 1 false false false .gfx950', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '-  ConversionLowp.widenWave32 1 false false false .gfx950' in out, out
    assert 'differs' in out, out

    # An inventory NaN freedom that disagrees with the entry's Compatibility target is an error.
    sem = os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl')
    with open(sem) as f:
        lines = f.read().split('\n')
    for i, line in enumerate(lines):
        if '"rj_arith_v_cvt_f32_fp8_w32"' in line:
            r = json.loads(line)
            r['modes']['7']['nan_freedom'] = 'loose'
            lines[i] = json.dumps(r)
    with open(sem, 'w') as f:
        f.write('\n'.join(lines))
    rc, out = run('--root', tmp)
    assert rc == 2 and 'rj_arith_v_cvt_f32_fp8_w32: inventory NaN freedom' in out, out

# An upstream definition of an unexpected shape is an error.
with tempfile.TemporaryDirectory() as tmp:
    conv = os.path.join(tmp, 'lib', 'arith', 'src', 'conversion')
    os.makedirs(conv)
    for name in FILES:
        shutil.copy(os.path.join(rj, 'lib', 'arith', 'src', 'conversion', name), conv)
    path = os.path.join(conv, 'fp8_conversion.cpp')
    with open(path) as f:
        text = f.read()
    start = text.index('int rj_arith_v_cvt_f32_fp8_w32_gfx942(')
    with open(path, 'w') as f:
        f.write(text[:start] + text[start:].replace('Fp8WidenPolicy::Gfx942', 'Fp8WidenPolicy::Gfx90a', 1))
    rc, out = run('--check', rj_dir=tmp)
    assert rc == 2 and 'rj_arith_v_cvt_f32_fp8_w32_gfx942: unexpected definition' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_conversion_lowp_mirrors: ok')
