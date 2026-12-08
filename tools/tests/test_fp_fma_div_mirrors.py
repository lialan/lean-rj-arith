# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp_fma_div_mirrors.py: the committed RjArith/Api/FpFmaDiv.lean is the
generator's output (`--check`), generation into an empty tree reproduces it byte for byte, `--check`
reports a changed or missing file with exit status 1, and the NaN-freedom rules accept the
documented inventory values (`per-call` included), reject any other value or a missing or extra
mode, and reject a mode-1 override whose inventory row changed; a doctored or malformed inventory
(read from `--root`) is an error (exit 2, also under `python3 -O`); the gfx950 DIV_FMAS and
DIV_FIXUP rows are per-call in mode 1 straight from the inventory.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_fp_fma_div_mirrors.py   (from anywhere)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'fp_fma_div_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'FpFmaDiv.lean')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '128 mirrors' in out, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    for rel in (os.path.join('inventory', 'db', 'semantic_mapping.jsonl'),
                os.path.join('inventory', 'upstream.lock.json')):
        shutil.copy(os.path.join(ROOT, rel), os.path.join(tmp, rel))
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
    old = 'divScaleMirror32 .f32 1 [0] [1] (Fp.Div.divScaleGfx950Entry .f32)'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'divScaleMirror32 .f32 1 [0, 1] [] '
                                       '(Fp.Div.divScaleGfx950Entry .f32)', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+  ' + old in out and 'differs' in out, out

# NaN-freedom rules.
spec = importlib.util.spec_from_file_location('fp_fma_div_mirrors', TOOL)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def modes(**nf):
    return {m: ({'nan_freedom': nf[f'm{m}']} if nf.get(f'm{m}') else {})
            for m in ('0', '1', '2', '3', '7')}


assert gen.freedom('e', modes(m0='loose')) == ([0], [])
assert gen.freedom('e', modes(m0='loose', m1='per-call', m7='none')) == ([0], [1])
assert gen.freedom('e', modes(m0='loose', m1='loose', m7='loose')) == ([0, 1, 7], [])
assert gen.freedom('e', modes(m0='loose', m1='unknown', m7='unknown')) == ([0], [])
for bad in (modes(m0='loose', m1='bogus'), modes(m0='none'), modes(m0='loose', m2='loose'),
            modes(m0='loose', m7='per-call'), {**modes(m0='loose'), '4': {}},
            {m: v for m, v in modes(m0='loose').items() if m != '7'}, {'0': 'loose'}):
    try:
        gen.freedom('e', bad)
    except gen.GenError:
        pass
    else:
        raise AssertionError(f'accepted {bad}')
for name, (old, new, _) in gen.MODE1_OVERRIDES.items():
    assert gen.freedom(name, modes(m0='loose', m1=old)) == ([0], [1] if new == 'per-call' else [])
    try:
        gen.freedom(name, modes(m0='loose', m1='none' if old != 'none' else 'loose'))
    except gen.GenError:
        pass
    else:
        raise AssertionError(f'stale override of {name} accepted')

# The gfx950 DIV_FMAS and DIV_FIXUP rows are per-call in mode 1 by the inventory's strict-fallback
# rule, with no override.
div950 = {f'rj_arith_v_div_fmas_{f}_w{w}_gfx950' for f in ('f32', 'f64') for w in ('32', '64')}
div950 |= {f'rj_arith_v_div_fixup_{f}_w{w}_gfx950'
           for f in ('f16', 'legacy_f16', 'f32', 'f64') for w in ('32', '64')}
rows = {}
with open(os.path.join(ROOT, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
    for line in f:
        r = json.loads(line)
        if r['entry'] in div950:
            rows[r['entry']] = r['modes']
assert set(rows) == div950, sorted(div950 - set(rows))
for name, m in sorted(rows.items()):
    assert name not in gen.MODE1_OVERRIDES, name
    assert (m['1'].get('nan_freedom'), m['1'].get('nan_freedom_rule')) == \
        ('per-call', 'strict-fallback'), (name, m['1'])
    assert 1 in gen.freedom(name, m)[1], name

# Fail closed on a doctored or malformed inventory (the entry bodies are not parsed).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, rj).fail_closed(
    'rj_arith_v_fma_f32_w32', drops=('modes', 'defined_at', 'operands', 'mnemonic'))

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
p = subprocess.run([sys.executable, '-I', TOOL, rj, '--bogus'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr

print('test_fp_fma_div_mirrors: ok')
