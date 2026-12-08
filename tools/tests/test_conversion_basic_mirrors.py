# SPDX-License-Identifier: MIT
"""Test of tools/gen/conversion_basic_mirrors.py: the committed RjArith/Api/ConversionBasic.lean
is the generator's output (`--check`), generation into an empty tree reproduces it byte for
byte, `--check` reports a changed or missing file with exit status 1, and an inventory that
disagrees with the table or the upstream definitions, or is malformed, is an input error (exit
status 2, also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_conversion_basic_mirrors.py   (from anywhere)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'conversion_basic_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'ConversionBasic.lean')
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
    shutil.copy(os.path.join(ROOT, LOCK), os.path.join(tmp, LOCK))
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
        f.write(committed.replace('fun flags exec => Conversion.cvt16W32 .gfx12 .signedToHalf',
                                  'fun flags exec => Conversion.cvt16W32 .gfx12 .unsignedToHalf', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    fun flags exec => Conversion.cvt16W32 .gfx12 .signedToHalf' in out, out
    assert 'differs' in out, out

    # The NaN freedom follows the inventory: loose freedom in mode 1 changes an entry's mirror.
    with open(os.path.join(ROOT, MAPPING)) as f:
        rows = [json.loads(line) for line in f]
    for e in rows:
        if e['entry'] == 'rj_arith_v_cvt_f16_f32_w32_gfx12':
            e['modes']['1']['nan_freedom'] = 'loose'
    with open(os.path.join(tmp, MAPPING), 'w') as f:
        f.writelines(json.dumps(e) + '\n' for e in rows)
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  ConversionBasic.out f exec .f16 [0, 1] false' in out, out
    for e in rows:
        if e['entry'] == 'rj_arith_v_cvt_f16_f32_w32_gfx12':
            del e['modes']['1']['nan_freedom']

    # NaN freedom the mirrors cannot state is an input error: mode 0 not loose (it always runs
    # the loose model), loose freedom in a strict mode, a per-call freedom outside mode 1, and any
    # value outside the mode's allowed set.
    entry = 'rj_arith_v_cvt_f16_f32_w32_gfx12'
    for mode, value, msg in (('0', 'none', "mode 0: nan_freedom 'none', expected one of loose"),
                             ('2', 'loose', "mode 2: nan_freedom 'loose', expected"),
                             ('3', 'loose', "mode 3: nan_freedom 'loose', expected"),
                             ('7', 'per-call', "mode 7: nan_freedom 'per-call', expected"),
                             ('1', 'unknown', "mode 1: nan_freedom 'unknown', expected"),
                             ('0', 'sometimes', "mode 0: nan_freedom 'sometimes', expected")):
        for e in rows:
            if e['entry'] == entry:
                saved = e['modes'][mode].get('nan_freedom')
                e['modes'][mode]['nan_freedom'] = value
        with open(os.path.join(tmp, MAPPING), 'w') as f:
            f.writelines(json.dumps(e) + '\n' for e in rows)
        rc, out = run('--check', '--root', tmp)
        assert rc == 2 and f'{entry}: {msg}' in out, (mode, value, out)
        for e in rows:
            if e['entry'] == entry:
                if saved is None:
                    del e['modes'][mode]['nan_freedom']
                else:
                    e['modes'][mode]['nan_freedom'] = saved

    # An inventory entry without a table row, or a moved definition, is an input error.
    for e in rows:
        if e['entry'] == 'rj_arith_v_cvt_f16_f32_w32_gfx12':
            e['defined_at'] = e['defined_at'].rsplit(':', 1)[0] + ':1'
    with open(os.path.join(tmp, MAPPING), 'w') as f:
        f.writelines(json.dumps(e) + '\n' for e in rows)
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'rj_arith_v_cvt_f16_f32_w32_gfx12: inventory says' in out, out
    os.remove(os.path.join(tmp, MAPPING))
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'cannot read' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
# Fail closed on a doctored or malformed inventory (the entry bodies are not parsed).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, rj).fail_closed(
    'rj_arith_v_cvt_f16_f32_w32_gfx12', drops=('modes', 'operands', 'defined_at'))

print('test_conversion_basic_mirrors: ok')
