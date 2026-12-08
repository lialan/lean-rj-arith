# SPDX-License-Identifier: MIT
"""Test of tools/gen/compare_fp_arch_mirrors.py: the committed RjArith/Api/CompareFpArch.lean is
the generator's output (`--check`), generation into an empty tree reproduces it byte for byte,
`--check` reports a changed or missing file with exit status 1, and upstream bodies outside the
four adapter shapes, or whose arguments disagree with the entry name, and inventory outputs that
are not integer words, NaN freedom outside the allowed set and a malformed inventory are errors
(exit status 2, also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_compare_fp_arch_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'compare_fp_arch_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'CompareFpArch.lean')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')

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
    os.makedirs(os.path.join(tmp, 'inventory'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    shutil.copy(os.path.join(ROOT, 'inventory', 'upstream.lock.json'),
                os.path.join(tmp, 'inventory', 'upstream.lock.json'))
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    shutil.copy(os.path.join(ROOT, MAPPING), os.path.join(tmp, MAPPING))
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
        f.write(committed.replace('CompareFpArch.signalingMirrorWave32 true .b32 .alwaysFalse',
                                  'CompareFpArch.signalingMirrorWave32 false .b32 .alwaysFalse', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and 'def rj_arith_v_cmp_f_f32_w32_gfx10 : Mirror :=' in out, out
    assert '-  CompareFpArch.signalingMirrorWave32 false .b32 .alwaysFalse' in out, out
    assert 'differs' in out, out

# Inventory drift: an output that is no longer an integer word (it would need NaN freedom) is an
# error (exit 2), not a silently exact mirror.
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    shutil.copy(os.path.join(ROOT, 'inventory', 'upstream.lock.json'),
                os.path.join(tmp, 'inventory', 'upstream.lock.json'))
    with open(os.path.join(ROOT, MAPPING)) as f, open(os.path.join(tmp, MAPPING), 'w') as g:
        for line in f:
            r = json.loads(line)
            if r['entry'] == 'rj_arith_v_cmp_lt_f32_w64_gfx908':
                for o in r['operands']['outputs']:
                    if o['name'] == 'trapsts':
                        o['nan_layout']['format'] = 'f32'
                line = json.dumps(r) + '\n'
            g.write(line)
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    shutil.copy(os.path.join(ROOT, OUT), os.path.join(tmp, OUT))
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'rj_arith_v_cmp_lt_f32_w64_gfx908' in out and 'not "int"' in out, out

# Each upstream edit must be rejected (exit 2) with the given reason, not mirrored silently.
SRCS = ('float_compare_gfx1150.cpp', 'float_compare_gfx950.cpp', 'float_compare_gfx10.cpp',
        'float_compare_gfx908.cpp', 'float_compare_half_gfx10.cpp')
HEADER = os.path.join('include', 'rj_arith', 'detail', 'rj_arith_compare.h')
EDITS = [
    # gfx10 F without `<true>` (Constant): the F/T policy must match the predicate.
    ('float_compare_gfx10.cpp',
     'compare_with_signaling_clamp<true>(\n      flags, exec_mask, instruction_flags, d, a, b, '
     'trapsts, rj_arith_v_cmp_f_f32_w32,',
     'compare_with_signaling_clamp(\n      flags, exec_mask, instruction_flags, d, a, b, '
     'trapsts, rj_arith_v_cmp_f_f32_w32,', 'name disagrees'),
    # gfx908 never uses `<true>`.
    ('float_compare_gfx908.cpp',
     'compare_with_signaling_clamp(flags, exec_mask, instruction_flags, d, a, b,\n'
     '                                                       trapsts, rj_arith_v_cmp_f_f16_w64,',
     'compare_with_signaling_clamp<true>(flags, exec_mask, instruction_flags, d, a, b,\n'
     '                                                       trapsts, rj_arith_v_cmp_f_f16_w64,',
     'name disagrees'),
    # The unordered comparator must be V_CMP_U of the entry's width and wave.
    ('float_compare_half_gfx10.cpp', 'rj_arith_v_cmp_u_f16_w32);', 'rj_arith_v_cmp_o_f16_w32);',
     'name disagrees'),
    # The numeric comparator must be the entry's own.
    ('float_compare_gfx1150.cpp',
     'flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_cmp_lt_f16_w32);',
     'flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_cmp_le_f16_w32);',
     'name disagrees'),
    # gfx950 relational forms call the gfx12 comparator.
    ('float_compare_gfx950.cpp', 'rj_arith_v_cmp_lt_f16_w32_gfx12);', 'rj_arith_v_cmp_lt_f16_w32);',
     'name disagrees'),
    # A body outside the four shapes.
    ('float_compare_gfx950.cpp',
     'return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, a, b, trapsts,',
     'return compare_constant_gfx950<16, 32>(flags, exec_mask, instruction_flags, d, b, a, trapsts,',
     'unexpected definition'),
]
for name, old, new, why in EDITS:
    with tempfile.TemporaryDirectory() as fake:
        d = os.path.join(fake, 'lib', 'arith', 'src', 'compare')
        os.makedirs(d)
        os.makedirs(os.path.join(fake, 'lib', 'arith', os.path.dirname(HEADER)))
        shutil.copy(os.path.join(rj, 'lib', 'arith', HEADER),
                    os.path.join(fake, 'lib', 'arith', HEADER))
        for src in SRCS:
            shutil.copy(os.path.join(rj, 'lib', 'arith', 'src', 'compare', src), d)
        with open(os.path.join(d, name)) as f:
            text = f.read()
        assert old in text, old
        with open(os.path.join(d, name), 'w') as f:
            f.write(text.replace(old, new, 1))
        p = subprocess.run([sys.executable, '-I', TOOL, fake, '--check'], capture_output=True,
                           text=True)
        assert p.returncode == 2 and why in p.stderr, (name, p.stdout + p.stderr)

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out

# Fail closed on a doctored inventory or upstream body.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
RET = ('  return compare_gfx1150<16, 32, rj_arith_v_cmp_u_f16_w32, rj_arith_v_cmp_class_f16_w32>(\n'
       '      flags, exec_mask, instruction_flags, d, a, b, trapsts, rj_arith_v_cmp_lt_f16_w32);')
gen_cli.Generator(TOOL, OUT, rj).fail_closed(
    'rj_arith_v_cmp_lt_f16_w32_gfx1150',
    body=('lib/arith/src/compare/float_compare_gfx1150.cpp', RET,
          '  flags |= RJ_ARITH_FP16_OVFL;\n' + RET),
    body_needle='rj_arith_v_cmp_lt_f16_w32_gfx1150: unexpected definition')
print('test_compare_fp_arch_mirrors: ok')
