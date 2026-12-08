# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp_misc_mirrors.py: the committed RjArith/Api/FpMisc.lean is the generator's
output (`--check`), generation into an empty tree (with the inventory files it reads) reproduces
it byte for byte, `--check` reports a changed or missing file with exit status 1, and an inventory
NaN-freedom rule the generator does not know is an error.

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

    # The NaN freedom follows the inventory: a mode-1 `loose` entry becomes free in mode 1, and an
    # unknown per-call rule is rejected.
    mapping = os.path.join(tmp, MAPPING)
    with open(mapping) as f:
        records = [json.loads(line) for line in f]
    for rec in records:
        if rec['entry'] == 'rj_arith_v_min3_f32_w32':
            rec['modes']['1']['nan_freedom'] = 'loose'
    with open(mapping, 'w') as f:
        f.writelines(json.dumps(rec) + '\n' for rec in records)
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  return FpMisc.out1 .f32 (FpMisc.nanFree f.flags true false)' in out, out
    for rec in records:
        if rec['entry'] == 'rj_arith_v_min3_f32_w32':
            rec['modes']['1'].update({'nan_freedom': 'per-call', 'nan_freedom_rule': 'other'})
    with open(mapping, 'w') as f:
        f.writelines(json.dumps(rec) + '\n' for rec in records)
    rc, out = run('--root', tmp)
    assert rc == 2 and 'unsupported per-call rule other' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_fp_misc_mirrors: ok')
