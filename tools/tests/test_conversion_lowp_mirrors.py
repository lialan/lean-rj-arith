# SPDX-License-Identifier: MIT
"""Test of tools/gen/conversion_lowp_mirrors.py: the committed RjArith/Api/ConversionLowp.lean is
the generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and an unexpected upstream
definition, an inventory disagreement, a malformed or incomplete inventory and a `_gfx9` target
without a basic-conversion mirror are errors (exit status 2, also under `python3 -O`; the common
cases through tools/tests/gen_cli.py).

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
BASIC = os.path.join('RjArith', 'Api', 'ConversionBasic.lean')
FILES = ['fp8_conversion.cpp', 'fp8_narrow.cpp', 'scaled_narrow.cpp', 'scaled_widen.cpp',
         'wide_scaled_narrow.cpp', 'wide_scaled_widen.cpp', 'older_cdna.cpp']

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
    shutil.copy(os.path.join(ROOT, BASIC), os.path.join(tmp, BASIC))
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

    # The inventory's NaN freedom must be the mirror's in every mode (absence means "none"), and
    # `unknown` is accepted only as the NaN layout of a CLAMP (E5M3) entry: anything else is an
    # error.
    sem = os.path.join(tmp, 'inventory', 'db', 'semantic_mapping.jsonl')
    with open(sem) as f:
        pristine = f.read()

    def inventory_error(entry, mutate, message):
        lines = pristine.split('\n')
        hits = 0
        for i, line in enumerate(lines):
            if line and json.loads(line)['entry'] == entry:
                r = json.loads(line)
                mutate(r)
                lines[i] = json.dumps(r)
                hits += 1
        assert hits == 1, entry
        with open(sem, 'w') as f:
            f.write('\n'.join(lines))
        rc, out = run('--root', tmp)
        assert rc == 2 and f'{entry}: {message}' in out, (entry, out)

    def set_freedom(mode, value):
        return lambda r: r['modes'][mode].__setitem__('nan_freedom', value)

    strict, loose = 'rj_arith_v_cvt_f32_fp8_w32', 'rj_arith_v_cvt_f32_bf8_w32_gfx1250'
    for entry, mode, value in ((strict, '7', 'loose'), (strict, '1', 'per-call'),
                               (loose, '1', 'per-call'), (strict, '7', 'unknown'),
                               (loose, '7', 'unknown'), (strict, '2', 'unknown'),
                               (loose, '2', 'unknown'), (strict, '1', 'bogus'),
                               (loose, '1', 'bogus')):
        inventory_error(entry, set_freedom(mode, value), 'inventory NaN freedom')
    for entry in (strict, loose):
        inventory_error(entry, lambda r: r['modes'].pop('1'), 'inventory modes')
    inventory_error(loose, lambda r: r['modes']['1'].pop('nan_freedom'), 'inventory NaN freedom')
    inventory_error(strict, lambda r: r['operands']['outputs'][0]['nan_layout'].update(
        format='unknown'), 'inventory NaN layout unknown')

    # A `_gfx9` wrapper is Loose in modes 0, 1 and 7, calls its target only, and has the target's
    # operands.
    gfx9 = 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9'
    for mode, value in (('1', 'none'), ('7', 'per-call'), ('2', 'loose')):
        inventory_error(gfx9, set_freedom(mode, value), 'inventory NaN freedom')
    inventory_error(gfx9, lambda r: r.__setitem__('public_callees', [gfx9[:-len('_gfx9')]]),
                    'inventory callees')
    inventory_error(gfx9, lambda r: r['operands']['inputs'].pop(), 'inventory operands differ')
    with open(sem, 'w') as f:
        f.write(pristine)

    # The target of a `_gfx9` wrapper needs its basic-conversion mirror.
    with open(os.path.join(tmp, BASIC)) as f:
        basic = f.read()
    with open(os.path.join(tmp, BASIC), 'w') as f:
        f.write(basic.replace('def rj_arith_v_cvt_f32_i32_w64 : Mirror',
                              'def rj_arith_v_cvt_f32_i32_w64_renamed : Mirror', 1))
    rc, out = run('--root', tmp)
    assert rc == 2 and 'rj_arith_v_cvt_f32_i32_w64_gfx9: rj_arith_v_cvt_f32_i32_w64 has no mirror' \
        in out, out


def upstream_edit(fname, entry, edit):
    """--check against a copy of the upstream sources whose `entry` definition is edited."""
    with tempfile.TemporaryDirectory() as tmp:
        conv = os.path.join(tmp, 'lib', 'arith', 'src', 'conversion')
        os.makedirs(conv)
        for name in FILES:
            shutil.copy(os.path.join(rj, 'lib', 'arith', 'src', 'conversion', name), conv)
        path = os.path.join(conv, fname)
        with open(path) as f:
            text = f.read()
        start = text.index(f'int {entry}(')
        end = text.index('\n}\n', start) + 3
        new = edit(text[start:end])
        assert new != text[start:end], entry
        with open(path, 'w') as f:
            f.write(text[:start] + new + text[end:])
        return run('--check', rj_dir=tmp)


def at_start(stmt):
    return lambda d: d.replace(') {', ') {\n  ' + stmt, 1)


def before_call(stmt):
    return lambda d: d.replace('return convert', stmt + '\n  return convert', 1)


# Every definition must have its shape in full: a changed argument, an extra statement anywhere
# (flag or mode rewrite, early return) or a changed policy split is an error.
for fname, entry, edit in (
        ('fp8_conversion.cpp', 'rj_arith_v_cvt_f32_fp8_w32_gfx942',
         lambda d: d.replace('Fp8WidenPolicy::Gfx942', 'Fp8WidenPolicy::Gfx90a', 1)),
        ('fp8_conversion.cpp', 'rj_arith_v_cvt_f32_fp8_w32',
         at_start('instruction_flags |= RJ_ARITH_ALU_CLAMP;')),
        ('fp8_conversion.cpp', 'rj_arith_v_cvt_f32_bf8_w32_gfx1250',
         before_call('flags |= RJ_ARITH_FP16_OVFL;')),
        ('fp8_narrow.cpp', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx942',
         at_start('flags &= ~RJ_ARITH_FP16_OVFL;')),
        ('fp8_narrow.cpp', 'rj_arith_v_cvt_pk_bf8_f32_w32',
         before_call('mode &= ~RJ_ARITH_ALU_CLAMP;')),
        ('fp8_narrow.cpp', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx1250',
         lambda d: d.replace('if (policy == Fp8NarrowPolicy::Gfx12)',
                             'if (policy == Fp8NarrowPolicy::E5M3)', 1)),
        ('fp8_narrow.cpp', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx1250',
         lambda d: d.replace('return convert<false, false>(', 'return convert<true, false>(', 1)),
        ('scaled_narrow.cpp', 'rj_arith_v_cvt_scalef32_pk_fp8_f32_w32_gfx950',
         at_start('flags |= RJ_ARITH_FP16_OVFL;')),
        ('scaled_narrow.cpp', 'rj_arith_v_cvt_scalef32_pk_fp8_f32_w32_gfx950',
         at_start('if (instruction_flags & 1) { return RJ_ARITH_ERROR_INVALID_FLAGS; }')),
        ('scaled_widen.cpp', 'rj_arith_v_cvt_scalef32_pk_f32_fp8_w32_gfx950',
         at_start('instruction_flags |= RJ_ARITH_ALU_CLAMP;')),
        ('wide_scaled_narrow.cpp', 'rj_arith_v_cvt_scalef32_pk16_fp6_f32_w32_gfx1250',
         at_start('flags &= ~RJ_ARITH_FP16_OVFL;')),
        ('wide_scaled_widen.cpp', 'rj_arith_v_cvt_scalef32_pk32_f32_fp6_w32_gfx950',
         at_start('instruction_flags &= ~0x30000ull;')),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         at_start('flags |= RJ_ARITH_FP16_OVFL;')),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         lambda d: d.replace('/*status_operand=*/true', '/*status_operand=*/false', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         lambda d: d.replace('_gfx942(flags, exec_mask', '_gfx950(flags, exec_mask', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         lambda d: d.replace('_gfx942(flags, 0,', '_gfx950(flags, 0,', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         lambda d: d.replace('d, a, b, c,', 'd, b, a, c,', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_pk_u8_f32_w32_gfx9',
         lambda d: d.replace('nullptr, nullptr);', 'nullptr);', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_f32_i32_w32_gfx9',
         lambda d: d.replace('rj_arith_v_cvt_f32_i32_w32(', 'rj_arith_v_cvt_f32_u32_w32(', 1)),
        ('older_cdna.cpp', 'rj_arith_v_cvt_f32_i32_w32_gfx9',
         lambda d: d.replace('return rj_arith', 'if (!exec_mask) { return 0; }\n  return rj_arith',
                             1))):
    rc, out = upstream_edit(fname, entry, edit)
    assert rc == 2 and f'{entry}: unexpected definition' in out, (entry, out)

# Reformatting a definition (line breaks, indentation) keeps its shape: reformatting the last
# definition of a file changes only its `Upstream:` line range; reformatting an earlier one moves
# the definitions after it away from the inventory's `defined_at`, an error.
def reformat(d):
    return d.replace(', ', ',\n      ').replace('(', '(\n    ')


rc, out = upstream_edit('fp8_narrow.cpp', 'rj_arith_v_cvt_sr_bf8_f16_w64', reformat)
changed = [x for x in out.split('\n') if x[:1] in ('-', '+') and x[:2] not in ('--', '++')]
assert rc == 1 and len(changed) == 2 and all(x[1:].startswith('Upstream: ') for x in changed), out
rc, out = upstream_edit('fp8_narrow.cpp', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx1250', reformat)
assert rc == 2 and ': inventory defined_at ' in out, out

# Fail closed on a doctored or malformed inventory (unknown, wrong-case or misplaced NaN freedom,
# a missing or extra mode, rows without the fields the generator reads, malformed, truncated or
# missing mappings) for a strict, a Loose and a `_gfx9` entry, and on a statement added to a body.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen = gen_cli.Generator(TOOL, OUT, rj, needs=(os.path.join('inventory', 'db', 'entry_points.jsonl'),
                                              BASIC))
RET = '  return convert<false, false>(flags, exec_mask, instruction_flags, d, a);'
gen.fail_closed(strict, drops=('modes', 'operands', 'defined_at', 'declared_at'),
                body=('lib/arith/src/conversion/fp8_conversion.cpp', RET,
                      '  flags |= RJ_ARITH_FP16_OVFL;\n' + RET),
                body_needle=f'{strict}: unexpected definition')
gen.fail_closed(loose)
gen.fail_closed(gfx9, drops=('modes', 'public_callees'))

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_conversion_lowp_mirrors: ok')
