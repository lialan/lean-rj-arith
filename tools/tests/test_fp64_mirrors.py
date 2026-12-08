# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp64_mirrors.py: the committed RjArith/Api/Fp64.lean is the generator's output
(`--check`), generation into an empty tree reproduces it byte for byte, `--check` reports a
changed or missing file with exit status 1, and the NaN freedom follows the inventory (`loose`
modes, mode-1 `per-call`); other values, a missing or extra mode and a malformed inventory fail
(exit 2, also under `python3 -O`).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_fp64_mirrors.py   (from anywhere)
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'fp64_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'Fp64.lean')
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
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    for name in (os.path.join('inventory', 'upstream.lock.json'), MAPPING):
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
        f.write(committed.replace('(Fp.F64.entry2 semStrict .add { rdna3 := true, acceptExact := true })',
                                  '(Fp.F64.entry2 semStrict .add { acceptExact := true })', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    (Fp.F64.entry2 semStrict .add { rdna3' in out and 'differs' in out, out

    # The NaN freedom comes from the inventory.
    with open(os.path.join(ROOT, MAPPING)) as f:
        base = [json.loads(line) for line in f]

    def generate_with(entry, mode, value):
        rows = []
        for r in base:
            r = json.loads(json.dumps(r))
            if r['entry'] == entry:
                r['modes'][mode]['nan_freedom'] = value
            rows.append(json.dumps(r))
        with open(os.path.join(tmp, MAPPING), 'w') as f:
            f.write('\n'.join(rows) + '\n')
        rc, out = run('--root', tmp)
        with open(target) as f:
            return rc, out, f.read()

    # Freeing mode 7 of one entry changes its mirror.
    rc, out, text = generate_with('rj_arith_v_add_f64_w32', '7', 'loose')
    assert rc == 0, out
    assert 'Fp64.mirror2 "trapsts" [semLoose, semCompatibility]' in text
    # `per-call` in mode 1 reruns the kernel in strict semantics.
    rc, out, text = generate_with('rj_arith_v_add_f64_w32', '1', 'per-call')
    assert rc == 0, out
    assert ('def rj_arith_v_add_f64_w32 : Mirror :=\n  Fp64.mirror2 "trapsts" [semLoose]\n'
            '    (Fp.F64.entry2 semStrict .add { rdna3 := true, acceptExact := true }) '
            '(perCall := true)\n') in text, text[:3000]
    # `per-call` outside mode 1, a NaN-free strict mode, mode 0 not loose and unknown values are
    # errors.
    for mode, value in (('7', 'per-call'), ('1', 'sometimes'), ('7', 'free'), ('2', 'loose'),
                        ('3', 'per-call'), ('0', 'none')):
        rc, out, _ = generate_with('rj_arith_v_add_f64_w32', mode, value)
        assert rc == 2 and f"rj_arith_v_add_f64_w32: unsupported mode {mode} nan_freedom {value!r}" \
            in out, out

# The committed mirrors of the gfx950 RCP/RSQ/SQRT entries are per call (inventory
# `strict-fallback`); no other FP64 mirror is.
per_call = re.findall(r'theorem (\w+)_eq :\n    [^\n]*\(perCall := true\) := rfl', committed)
assert sorted(per_call) == sorted(f'rj_arith_v_{op}_f64_w{w}_gfx950'
                                  for op in ('rcp', 'rsq', 'sqrt') for w in (32, 64)), per_call

# Fail closed on a doctored or malformed inventory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, rj).fail_closed('rj_arith_v_add_f64_w32', drops=('modes', 'entry'))

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
rc, out = run('--root')
assert rc == 2, out
print('test_fp64_mirrors: ok')
