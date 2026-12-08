# SPDX-License-Identifier: MIT
"""Test of tools/gen/gen_matrix_dot_fp.py: the committed RjArith/Api/DotFp.lean and
RjArith/Api/MatrixOlder.lean are the generator's output (`--check`), generation into an empty
tree reproduces them byte for byte, `--check` reports a changed or missing file with exit
status 1, and an unsupported `nan_freedom`, a missing or extra mode or a malformed row in the
inventory (read from `--root`), or an upstream body with a statement or argument the generator
does not expect, fails closed with exit status 2, also under `python3 -O`.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_gen_matrix_dot_fp.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'gen_matrix_dot_fp.py')
DOT = os.path.join('RjArith', 'Api', 'DotFp.lean')
MAT = os.path.join('RjArith', 'Api', 'MatrixOlder.lean')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed files are up to date.
rc, out = run('--check')
assert rc == 0 and '38 mirrors' in out and '50 mirrors' in out, out

committed = {}
for rel in (DOT, MAT):
    with open(os.path.join(ROOT, rel)) as f:
        committed[rel] = f.read()
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    for rel in (MAPPING, LOCK):
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))

    # Missing files fail the check.
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and out.count('is missing') == 2, out

    # Generation reproduces the committed files byte for byte.
    rc, out = run('--root', tmp)
    assert rc == 0, out
    for rel in (DOT, MAT):
        with open(os.path.join(tmp, rel)) as f:
            assert f.read() == committed[rel], f'generated {rel} differs from the committed one'
    rc, out = run('--check', '--root', tmp)
    assert rc == 0, out

    # A hand edit of either file is reported with a diff.
    for rel, old, new in (
            (DOT, 'def rj_arith_v_dot2_f32_f16_w32_gfx942 : Mirror := cdna2 32 false [0, 1, 7]',
             'def rj_arith_v_dot2_f32_f16_w32_gfx942 : Mirror := cdna2 32 false [0]'),
            (MAT, 'def rj_arith_v_wmma_f16_16x16x16_f16_w64 : Mirror := gfx11Packed 64 8 4 false [0]',
             'def rj_arith_v_wmma_f16_16x16x16_f16_w64 : Mirror := gfx11Packed 64 8 4 true [0]')):
        assert old in committed[rel], old
        target = os.path.join(tmp, rel)
        with open(target, 'w') as f:
            f.write(committed[rel].replace(old, new, 1))
        rc, out = run('--check', '--root', tmp)
        assert rc == 1 and f'+{old}' in out and 'differs' in out, out
        with open(target, 'w') as f:
            f.write(committed[rel])



def run_edited(mode, value):
    """Run the tool, with `python3 -I -O`, on a root whose inventory sets `nan_freedom` of `mode`
    of ENTRY to `value` (None: unedited)."""
    with tempfile.TemporaryDirectory() as tmp:
        for d in (('inventory', 'db'), ('RjArith', 'Api')):
            os.makedirs(os.path.join(tmp, *d))
        shutil.copy(os.path.join(ROOT, LOCK), os.path.join(tmp, LOCK))
        db = MAPPING
        found = False
        with open(os.path.join(ROOT, db)) as f, open(os.path.join(tmp, db), 'w') as g:
            for line in f:
                r = json.loads(line)
                if r['entry'] == ENTRY and value is not None:
                    r['modes'][mode]['nan_freedom'] = value
                    line = json.dumps(r) + '\n'
                    found = True
                g.write(line)
        assert found or value is None, ENTRY
        p = subprocess.run([sys.executable, '-I', '-O', TOOL, rj, '--root', tmp],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr


ENTRY = 'rj_arith_v_dot2_f32_f16_w32'
rc, out = run_edited('2', None)
assert rc == 0 and '38 mirrors' in out, out
for mode, value in (('2', 'per-call'), ('0', 'per-call'), ('1', 'bogus')):
    rc, out = run_edited(mode, value)
    assert rc == 2 and 'nan_freedom' in out and repr(value) in out, (mode, value, out)

# Fail closed on a doctored or malformed inventory, and on an upstream body with another statement
# or another argument.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, DOT, rj, needs=[MAT])
cli.fail_closed(ENTRY, drops=('modes', 'signature', 'operands', 'defined_at'))
DOT_CPP = 'lib/arith/src/dot/dot.cpp'
FWD = 'return dot<false, true>(flags, exec_mask, instruction_flags, d, a, b, c);'
cli.check('a statement before the forward', upstream=(
    DOT_CPP, FWD, 'flags |= RJ_ARITH_FP16_OVFL;\n  ' + FWD),
    needle=f'{ENTRY}: unexpected body')
cli.check('a forward with another argument', upstream=(
    DOT_CPP, FWD, FWD.replace('d, a, b, c', 'd, b, a, c')), needle=f'{ENTRY}: unexpected body')
cli.check('a missing prologue statement', upstream=(
    'lib/arith/src/wmma/swmmac8.cpp', 'if (instruction_flags >> 32) {', 'if (false) {'),
    needle='unexpected body')

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
p = subprocess.run([sys.executable, '-I', TOOL, '/nonexistent'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
print('test_gen_matrix_dot_fp: ok')
