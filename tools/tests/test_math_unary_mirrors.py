# SPDX-License-Identifier: MIT
"""Test of tools/gen/math_unary_mirrors.py: the committed RjArith/Api/MathUnary.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and an upstream body or inventory
row the generator cannot map (wrong operation, shape or template argument, a statement added
inside a definition, unknown `nan_freedom`, a missing or extra mode, a stale mode-1 override, a
malformed row) is an error (exit 2, also under `python3 -O`), not a silent mirror.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_math_unary_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'math_unary_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'MathUnary.lean')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args, upstream=None):
    p = subprocess.run([sys.executable, '-I', TOOL, upstream or rj, *args], capture_output=True,
                       text=True)
    return p.returncode, p.stdout + p.stderr


def tree(tmp, edit=None):
    """A repository root with the inventory files the generator reads; `edit(rows)` may change
    the mapping rows."""
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    shutil.copy(os.path.join(ROOT, LOCK), os.path.join(tmp, LOCK))
    with open(os.path.join(ROOT, MAPPING)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if edit:
        edit(rows)
    with open(os.path.join(tmp, MAPPING), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    tree(tmp)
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
    old = 'Math.halfUnaryEntry .gfx908Trans .rcp flags'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'Math.halfUnaryEntry .gfx908 .rcp flags', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    Math.halfUnaryEntry .gfx908Trans .rcp' in out and 'differs' in out, out


def row_edit(entry, mode, value):
    def edit(rows):
        for r in rows:
            if r['entry'] == entry:
                r['modes'][mode]['nan_freedom'] = value
                return
        raise AssertionError(entry)
    return edit


# Inventory rows the generator cannot map.
for edit, why in [(row_edit('rj_arith_v_trunc_f32_w32_gfx950', '1', 'sometimes'),
                   'unknown mode 1 nan_freedom'),
                  (row_edit('rj_arith_v_fract_f16_w32_gfx908', '7', 'per-call'),
                   'unknown mode 7 nan_freedom'),
                  (row_edit('rj_arith_v_floor_f16_w32_gfx942', '1', 'unknown'),
                   'unknown mode 1 nan_freedom'),
                  (row_edit('rj_arith_v_rcp_f16_w32_gfx908', '1', None),
                   'MODE1_EXACT overrides'),
                  (row_edit('rj_arith_v_trunc_f16_w32', '2', 'loose'), 'expected bit-exact'),
                  (lambda rows: rows.remove(next(r for r in rows
                                                 if r['entry'] == 'rj_arith_v_log_f32_w32')),
                   'entry sets differ')]:
    with tempfile.TemporaryDirectory() as tmp:
        tree(tmp, edit)
        rc, out = run('--check', '--root', tmp)
        assert rc == 2 and why in out, (why, out)

# Upstream bodies outside the known shapes, or names that disagree with their bodies.
SRC = os.path.join('lib', 'arith', 'src', 'math')
EDITS = [('half_unary.cpp',
          'return run<rocjitsu::arith::Unary::Rcp, true>(flags, exec_mask, core_mode',
          'return run<rocjitsu::arith::Unary::Rsq, true>(flags, exec_mask, core_mode',
          'unexpected definition'),
         ('half_unary.cpp', 'return gfx950_half_unary<rocjitsu::arith::Unary::Trunc>(',
          'return run<rocjitsu::arith::Unary::Trunc>(', 'unexpected definition'),
         ('unary.cpp', 'return unary<rocjitsu::arith::Unary::Trunc, true>(',
          'return unary<rocjitsu::arith::Unary::Trunc>(', 'unexpected definition'),
         # A changed template argument after the operation.
         ('unary.cpp', 'return unary<rocjitsu::arith::Unary::Fract, true, false, true>(',
          'return unary<rocjitsu::arith::Unary::Fract, true, true, true>(',
          'rj_arith_v_fract_f32_w32: unexpected definition')]
for name, old, new, why in EDITS:
    with tempfile.TemporaryDirectory() as fake:
        d = os.path.join(fake, SRC)
        os.makedirs(d)
        for src in ('unary.cpp', 'half_unary.cpp'):
            shutil.copy(os.path.join(rj, SRC, src), d)
        with open(os.path.join(d, name)) as f:
            text = f.read()
        assert old in text, old
        with open(os.path.join(d, name), 'w') as f:
            f.write(text.replace(old, new, 1))
        rc, out = run('--check', upstream=fake)
        assert rc == 2 and why in out, (why, out)

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out

# Fail closed on a doctored inventory or upstream body.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
RET = '  return unary<rocjitsu::arith::Unary::Trunc, true>('
gen_cli.Generator(TOOL, OUT, rj).fail_closed(
    'rj_arith_v_trunc_f32_w32', drops=('modes', 'defined_at'),
    body=('lib/arith/src/math/unary.cpp', RET,
          '  instruction_flags &= ~RJ_ARITH_ALU_CLAMP;\n' + RET),
    body_needle='rj_arith_v_trunc_f32_w32: unexpected definition')
print('test_math_unary_mirrors: ok')
