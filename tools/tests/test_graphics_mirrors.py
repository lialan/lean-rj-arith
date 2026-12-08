# SPDX-License-Identifier: MIT
"""Test of tools/gen/graphics_mirrors.py: the committed RjArith/Api/Graphics.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1; the NaN-freedom rules accept the
documented inventory values and reject any other value, a mode-1 override whose inventory row
changed, and loose modes that disagree with the body (the overrides are load-bearing); an upstream
body of an unknown shape, or whose template arguments contradict the entry name, fails with exit
status 2; the generator has no `assert` (it fails closed under `python3 -O` too).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_graphics_mirrors.py   (from anywhere)
"""
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'graphics_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'Graphics.lean')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args, rj_dir=None):
    p = subprocess.run([sys.executable, '-I', TOOL, rj_dir or rj, *args], capture_output=True,
                       text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '64 mirrors' in out, out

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
    old = 'interpMirror 32 false true (Amdgpu.Graphics.interpGfx10Entry .p1 false false)'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, old.replace('false true', 'false false'), 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  ' + old in out and 'differs' in out, out

spec = importlib.util.spec_from_file_location('graphics_mirrors', TOOL)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

# The generator fails closed without `assert`.
with open(TOOL) as f:
    assert not re.search(r'^\s*assert\b', f.read(), re.M), 'assert in the generator'


def modes(**nf):
    return {m: ({'nan_freedom': nf[f'm{m}']} if nf.get(f'm{m}') else {})
            for m in ('0', '1', '2', '3', '7')}


def rejects(fn, *args):
    try:
        fn(*args)
    except gen.GenError:
        return True
    return False


# NaN-freedom rules.
assert gen.freedom('e', modes(m0='loose')) == [0]
assert gen.freedom('e', modes(m0='loose', m1='loose', m7='loose')) == [0, 1, 7]
assert gen.freedom('e', modes(m0='loose', m1='unknown', m7='none')) == [0]
for bad in (modes(m0='loose', m1='per-call'), modes(m0='none'), modes(m0='loose', m2='loose'),
            modes(m0='loose', m3='unknown'), modes(m0='loose', m7='bogus'),
            {**modes(m0='loose'), '4': {}}):
    assert rejects(gen.freedom, 'e', bad), f'accepted {bad}'
assert len(gen.MODE1_OVERRIDES) == 4
for name, ((old, rule), new, _, cites) in gen.MODE1_OVERRIDES.items():
    assert cites
    row = modes(m0='loose', m1=old, m7='unknown')
    row['1']['nan_freedom_rule'] = rule
    assert gen.freedom(name, row) == [0, 1], name
    stale = modes(m0='loose', m1='none')
    assert rejects(gen.freedom, name, stale), f'stale override of {name} accepted'
    row['1']['nan_freedom_rule'] = 'best-effort-only'
    assert rejects(gen.freedom, name, row), f'override of {name} accepted with another rule'

# The overrides are load-bearing: without them the unqualified gfx10 P1/P2 rows (mode 1
# `unknown`) contradict their loose-only bodies.
saved = gen.MODE1_OVERRIDES
gen.MODE1_OVERRIDES = {}
try:
    gen.load_entries(rj)
except gen.GenError as e:
    assert 'rj_arith_v_interp_p' in str(e) and 'gfx10' in str(e), e
else:
    raise AssertionError('loose modes not checked against the body')
gen.MODE1_OVERRIDES = saved

# Body shapes: whitespace-normalised full matches; template arguments must match the name.
body = ('{\n  return interpolate<Stage::P1, 32, false>(flags, exec_mask, instruction_flags, d,\n'
        '                                   a, b, c);\n}')
norm = gen.normalise(body)
info = gen.parse_body('interp_gfx10.cpp', 'rj_arith_v_interp_p1_f32_w32_gfx10', norm)
assert info['policy'] == 'lenient' and info['kernel'].endswith('.p1 false false'), info
for name, text in (
        ('rj_arith_v_interp_p1_f32_w32_gfx10', norm.replace('false>', 'true>')),
        ('rj_arith_v_interp_p1_f32_w64_gfx10', norm),
        ('rj_arith_v_interp_p2_f32_w32_gfx10', norm),
        ('rj_arith_v_interp_p1_f32_w32_gfx10', norm.replace('return', 'flags = 0; return')),
        ('rj_arith_v_interp_p1_f32_w32_gfx10', norm.replace(', c)', ', c, nullptr)'))):
    assert rejects(gen.parse_body, 'interp_gfx10.cpp', name, text), (name, text)

# An upstream tree with a changed body fails with exit status 2.
with tempfile.TemporaryDirectory() as tmp:
    src = os.path.join(tmp, 'lib', 'arith', 'src', 'graphics')
    os.makedirs(src)
    for fn in gen.FILES:
        shutil.copy(os.path.join(rj, 'lib', 'arith', 'src', 'graphics', fn), src)
    rc, out = run('--check', rj_dir=tmp)
    assert rc == 0, out
    path = os.path.join(src, 'mullit.cpp')
    with open(path) as f:
        text = f.read()
    old = 'return run<true>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user,'
    assert text.count(old) == 2, 'mullit.cpp gfx10/gfx1150 bodies changed'
    with open(path, 'w') as f:
        f.write(text.replace(old, old.replace('<true>', '<false>'), 1))
    rc, out = run('--check', rj_dir=tmp)
    assert rc == 2 and 'does not match the entry name' in out, out
    with open(path, 'w') as f:
        f.write(text.replace(old, old.replace('return ', 'flags |= 0; return '), 1))
    rc, out = run('--check', rj_dir=tmp)
    assert rc == 2 and 'no known shape' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
p = subprocess.run([sys.executable, '-I', TOOL, rj, '--bogus'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr

print('test_graphics_mirrors: ok')
