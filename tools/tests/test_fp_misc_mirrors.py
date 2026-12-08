# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp_misc_mirrors.py: the committed RjArith/Api/FpMisc.lean is the generator's
output (`--check`), generation into an empty tree (with the inventory files it reads) reproduces
it byte for byte, `--check` reports a changed or missing file with exit status 1, and an inventory
NaN-freedom rule the generator does not know, a missing or extra mode, a malformed inventory and an
upstream entry body with a statement the shapes do not have are errors (exit 2, also under
`python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_fp_misc_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'fp_misc_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'FpMisc.lean')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')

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
    with open(target, 'w') as f:
        f.write(committed.replace('Fp.minmax3EntryF32 .min3Legacy', 'Fp.minmax3EntryF32 .max3Legacy',
                                  1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '.max3Legacy' in out and 'differs' in out, out

    # The NaN freedom follows the inventory. `with_mode` regenerates from the committed inventory
    # with one entry's mode record updated.
    mapping = os.path.join(tmp, MAPPING)
    with open(os.path.join(ROOT, MAPPING)) as f:
        original = [json.loads(line) for line in f]

    def with_mode(entry, mode, update, *args):
        records = json.loads(json.dumps(original))
        for rec in records:
            if rec['entry'] == entry:
                rec['modes'].setdefault(mode, {}).update(update)
        with open(mapping, 'w') as f:
            f.writelines(json.dumps(rec) + '\n' for rec in records)
        with open(target, 'w') as f:
            f.write(committed)
        return run(*args, '--root', tmp)

    def theorems(text):
        return [t.split('\n\n')[0] for t in text.split('\ntheorem ')[1:]]

    # A mode-1 `loose` entry becomes free in mode 1.
    rc, out = with_mode('rj_arith_v_min3_f32_w32', '1', {'nan_freedom': 'loose'}, '--check')
    assert rc == 1 and '+  return FpMisc.out1 .f32 (FpMisc.nanFree f.flags true false)' in out, out
    # A `strict-controls` mask with a flags part reads the mirror's `f.flags` and the theorem's
    # bound `flags`.
    rc, out = with_mode('rj_arith_v_ldexp_f32_w32_gfx950', '1',
                        {'nan_freedom_controls': ['0x500000000', '0x800000']})
    assert rc == 0, out
    with open(target) as f:
        text = f.read()
    mirror = text[text.index('def rj_arith_v_ldexp_f32_w32_gfx950 '):]
    mirror = mirror[:mirror.index('\n\n')]
    assert '(inst &&& 0x500000000 != 0 || f.flags &&& 0x800000 != 0)' in mirror, mirror
    eq = [t for t in theorems(text) if t.startswith('rj_arith_v_ldexp_f32_w32_gfx950_eq ')]
    assert len(eq) == 1 and '(inst &&& 0x500000000 != 0 || flags &&& 0x800000 != 0)' in eq[0], eq
    assert not [t for t in theorems(text) if 'f.flags' in t]
    # `unknown` in modes 1 and 7 is exact: a loose entry's mirror becomes exact in that mode.
    rc, out = with_mode('rj_arith_v_mul_legacy_f32_w32', '1', {'nan_freedom': 'unknown'},
                        '--check')
    assert rc == 1 and '(FpMisc.nanFree f.flags false true)' in out, out
    rc, out = with_mode('rj_arith_v_mul_legacy_f32_w32', '7', {'nan_freedom': 'unknown'},
                        '--check')
    assert rc == 1 and '(FpMisc.nanFree f.flags true false)' in out, out
    rc, out = with_mode('rj_arith_v_ldexp_f16_w32_gfx942', '1', {'nan_freedom': 'unknown'},
                        '--check')
    assert rc == 0, out
    # Unknown values, a NaN-free bit-exact mode and an unknown per-call rule are rejected.
    for mode, value in (('1', 'maybe'), ('7', 'per-call'), ('2', 'loose'), ('3', 'unknown')):
        rc, out = with_mode('rj_arith_v_min3_f32_w32', mode, {'nan_freedom': value})
        assert rc == 2 and f'unexpected mode {mode} NaN freedom {value}' in out, (mode, out)
    rc, out = with_mode('rj_arith_v_min3_f32_w32', '1',
                        {'nan_freedom': 'per-call', 'nan_freedom_rule': 'other'})
    assert rc == 2 and 'unsupported per-call rule other' in out, out
    # A strict-controls mask with control exceptions does not state which calls strict rejects.
    rc, out = with_mode('rj_arith_v_ldexp_f32_w32_gfx950', '1',
                        {'nan_freedom_control_exceptions': [{'controls': ['0x10040', '0x200000'],
                                                             'strict': 'rejects'}]})
    assert rc == 2 and 'the strict-controls mask has control exceptions' in out, out
    # strict-combinations (gfx950 MINIMUM3/MAXIMUM3) is exact, like an absent value.
    rc, out = with_mode('rj_arith_v_maximum3_f32_w32_gfx950', '1', {'nan_freedom': 'none'},
                        '--check')
    assert rc == 0, out

# Fail closed on a doctored or malformed inventory, and on an entry body that differs from its
# shape anywhere (not only in the final return).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
SRC = 'lib/arith/src/fp/'
gen = gen_cli.Generator(TOOL, OUT, rj)
gen.fail_closed('rj_arith_v_min3_f32_w32',
                drops=('modes', 'defined_at', 'declared_at', 'signature', 'mnemonic'))
RET = '  return ldexp<false, true>(flags, exec_mask, instruction_flags, d, a, b);'
gen.check('a statement before the final return', upstream=(
    SRC + 'ldexp.cpp', RET, '  flags |= RJ_ARITH_FP16_OVFL;\n' + RET),
    needle='rj_arith_v_ldexp_f32_w32: unexpected statements before the return')
gen.check('a statement before a gfx1150 kernel call', upstream=(
    SRC + 'gfx1150_fp32.cpp', 'return run32<Operation::Add>(',
    'flags |= RJ_ARITH_FP16_OVFL; return run32<Operation::Add>('),
    needle='rj_arith_v_add_f32_w32_gfx1150')

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_fp_misc_mirrors: ok')
