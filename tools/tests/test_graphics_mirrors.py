# SPDX-License-Identifier: MIT
"""Test of tools/gen/graphics_mirrors.py: the committed RjArith/Api/Graphics.lean is the
generator's output (`--check`), generation into an empty tree (with the inventory files it reads)
reproduces it byte for byte, `--check` reports a changed or missing file with exit status 1; the
NaN-freedom rules accept the documented inventory values and reject any other value, a missing or
extra mode, a mode-1 override whose inventory row changed, and loose modes that disagree with the
body (the overrides are load-bearing); a malformed inventory, an inventory without the row of an
upstream definition, an upstream body of an unknown shape or whose template arguments contradict
the entry name, and an upstream source file outside the unit are errors (exit status 2, also under
`python3 -O`); the generator has no `assert`.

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
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')
SRC = 'lib/arith/src/graphics/'

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '64 mirrors' in out, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    for name in (LOCK, MAPPING):
        shutil.copy(os.path.join(ROOT, name), os.path.join(tmp, name))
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


# NaN-freedom rules: exactly modes 0, 1, 2, 3 and 7, each a record with an allowed value.
assert gen.freedom('e', modes(m0='loose')) == [0]
assert gen.freedom('e', modes(m0='loose', m1='loose', m7='loose')) == [0, 1, 7]
assert gen.freedom('e', modes(m0='loose', m1='unknown', m7='none')) == [0]
for bad in (modes(m0='loose', m1='per-call'), modes(m0='none'), modes(m0='loose', m2='loose'),
            modes(m0='loose', m3='unknown'), modes(m0='loose', m7='bogus'),
            {**modes(m0='loose'), '4': {}}, {**modes(m0='loose'), '1': 'loose'},
            {**modes(m0='loose'), '1': {'nan_freedom': ['loose']}},
            {m: v for m, v in modes(m0='loose').items() if m != '7'}, ['0']):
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
    gen.load_entries(rj, ROOT)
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

# Fail closed on a doctored or malformed inventory and on a doctored upstream tree.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, OUT, rj)
CUBE = 'rj_arith_v_cubeid_f32_w32'
RET = '  return execute<rocjitsu::arith::Cube::Id, true>('
cli.fail_closed(CUBE, body=(SRC + 'cube.cpp', RET, '  flags |= 0;\n' + RET), body_needle=CUBE,
                drops=('modes', 'defined_at', 'entry', 'operands', 'mnemonic', 'wave', 'utility'))


def edit_row(entry, change):
    def edit(name, row):
        return change(row) if name == entry else row
    return edit


def setter(**fields):
    def change(row):
        row.update(fields)
        return row
    return change


def moved(row):
    path, _, at = row['defined_at'].rpartition(':')
    row['defined_at'] = f'{path}:{int(at) + 1}'
    return row


MULLIT = '  return run<true>(flags, exec_mask, instruction_flags, d, a, b, c, excp_flag_user,'
FOOTPRINT = 'rj_arith_detail_image_footprint'
cli.check_all([
    ('a mirrored row dropped', dict(edit=edit_row(CUBE, lambda row: None)),
     f'{CUBE}: {gen.SRC}cube.cpp defines it, the inventory has no row'),
    ('a utility row dropped', dict(edit=edit_row(FOOTPRINT, lambda row: None)), FOOTPRINT),
    ('a duplicated row', dict(text=lambda t: t + next(
        line + '\n' for line in t.splitlines() if f'"{CUBE}"' in line)), f'{CUBE}: duplicate'),
    ('a moved definition', dict(edit=edit_row(CUBE, moved)), f'{CUBE}: '),
    ('a mirrored row marked a utility', dict(edit=edit_row(CUBE, setter(utility=True))), CUBE),
    ('a utility row not marked one', dict(edit=edit_row(FOOTPRINT, setter(utility=False))),
     FOOTPRINT),
    ('a non-dict modes record', dict(edit=edit_row(CUBE, setter(modes={'0': 'loose'}))),
     f'{CUBE}: malformed modes'),
    ('a non-string NaN freedom', dict(edit=edit_row(CUBE, lambda row: {
        **row, 'modes': {**row['modes'], '1': {'nan_freedom': ['loose']}}})), CUBE),
    ('a gfx10 P1 override whose inventory row changed',
     dict(edit=edit_row('rj_arith_v_interp_p1_f32_w32_gfx10', lambda row: {
         **row, 'modes': {**row['modes'], '1': {'nan_freedom': 'none'}}})),
     'rj_arith_v_interp_p1_f32_w32_gfx10: mode-1 override'),
    ('mullit template arguments contradicting the entry name',
     dict(upstream=(SRC + 'mullit.cpp', MULLIT, MULLIT.replace('<true>', '<false>'))),
     'rj_arith_v_mullit_f32_w32_gfx10: body'),
    ('an upstream definition without an inventory row',
     dict(upstream=(SRC + 'cube.cpp', '\nint rj_arith_v_cubeid_f32_w32(',
                    '\nint rj_arith_v_cubeid_f32_w16() { return 0; }\n'
                    'int rj_arith_v_cubeid_f32_w32(')),
     'rj_arith_v_cubeid_f32_w16: '),
])

# A source file in the unit's directory that the unit does not cover.
with tempfile.TemporaryDirectory() as tmp:
    up = cli.upstream(tmp, SRC + 'cube.cpp', RET, RET)
    open(os.path.join(up, SRC, 'extra.cpp'), 'w').close()
    rc, out = cli.run('--check', rj=up)
    cli.expect_error('a source file outside the unit', rc, out, 'extra.cpp')

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--bogus')
assert rc == 2, out
rc, out = run('--root')
assert rc == 2, out

print('test_graphics_mirrors: ok')
