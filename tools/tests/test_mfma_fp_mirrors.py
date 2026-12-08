# SPDX-License-Identifier: MIT
"""Test of tools/gen/mfma_fp_mirrors.py: the committed RjArith/Api/MfmaFp.lean is the generator's
output (`--check`), generation into another root reproduces it byte for byte, `--check` reports a
changed or missing file with exit status 1, an inventory/upstream mismatch (an upstream body that
is not exactly the inventory's forward) is an error, and a doctored inventory (NaN freedom of any
mode, a missing or extra mode, malformed records) exits with status 2, also under `python3 -O`.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_mfma_fp_mirrors.py   (from anywhere)
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'mfma_fp_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'MfmaFp.lean')
INVENTORY = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'

# The inventory records of the MFMA sources (the generator reads no others).
with open(os.path.join(ROOT, INVENTORY)) as f:
    RECORDS = [json.loads(line) for line in f if '/src/mfma/' in line]


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def make_root(tmp, edit=None, extra=''):
    """A repository root at `tmp` whose inventory holds RECORDS, each passed through `edit`,
    followed by the raw text `extra`."""
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'), exist_ok=True)
    os.makedirs(os.path.join(tmp, 'inventory', 'db'), exist_ok=True)
    with open(os.path.join(tmp, INVENTORY), 'w') as f:
        for r in RECORDS:
            r = json.loads(json.dumps(r))
            if edit:
                edit(r)
            f.write(json.dumps(r) + '\n')
        f.write(extra)


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '133 mirrors' in out, out

with open(os.path.join(ROOT, OUT)) as f:
    committed = f.read()
with tempfile.TemporaryDirectory() as tmp:
    make_root(tmp)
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
    old = 'Mfma.f32Gfx950 ⟨16, 4, 1⟩ f.flags ctl'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, 'Mfma.f32Gfx950 ⟨16, 4, 4⟩ f.flags ctl', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    Mfma.f32Gfx950 ⟨16, 4, 1⟩ f.flags ctl' in out and 'differs' in out, out

# The generator checks inventory extents against the kernel shapes.
spec = importlib.util.spec_from_file_location('mfma_fp_mirrors', TOOL)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
xs = {x['entry']: x for x in gen.entries(rj)}
assert len(xs) == 133
x = dict(xs['rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950'])
x['ins'] = dict(x['ins'], a=dict(x['ins']['a'], read_extent=2))
try:
    gen.mirror(x)
    raise AssertionError('a wrong A extent was accepted')
except gen.GenError as err:
    assert 'a extent 2' in str(err), err

# A doctored inventory exits with status 2 through the CLI.
F32 = 'rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950'    # mode 1 per-call, mode 7 loose
HALF = 'rj_arith_v_mfma_f32_32x32x2_2b_bf16_w64_gfx908'  # mode 1 loose, mode 7 loose
SPARSE = 'rj_arith_v_smfmac_f32_16x16x32_f16_w64'       # mode 1 absent, mode 7 none


def set_mode(entry, mode, value, key='nan_freedom'):
    def edit(r):
        if r['entry'] == entry:
            m = r['modes'].setdefault(mode, {})
            if value is None:
                m.pop(key, None)
            else:
                m[key] = value
    return edit


def set_field(entry, update):
    def edit(r):
        if r['entry'] == entry:
            update(r)
    return edit


def first_arg(r):
    r['forwards_to']['template_args'][0] = 'M'


CASES = [
    # NaN freedom of every mode.
    (set_mode(F32, '0', None), f'{F32}: mode 0 nan_freedom absent, expected loose'),
    (set_mode(F32, '1', 'unknown'), f'{F32}: mode 1 nan_freedom unknown, expected loose, per-call'),
    (set_mode(F32, '1', 'loose'), f'{F32}: mode 1 nan_freedom loose, the kernel gives per-call'),
    (set_mode(F32, '1', None), f'{F32}: mode 1 nan_freedom absent, the kernel gives per-call'),
    (set_mode(HALF, '1', 'per-call'), f'{HALF}: mode 1 nan_freedom per-call, the kernel gives loose'),
    (set_mode(SPARSE, '1', 'loose'), f'{SPARSE}: mode 1 nan_freedom loose, the kernel gives absent'),
    (set_mode(F32, '1', 'strict-data', 'nan_freedom_rule'),
     f'{F32}: mode 1 per-call rule strict-data, expected strict-controls'),
    (set_mode(F32, '2', 'loose'), f'{F32}: mode 2 nan_freedom loose, expected absent'),
    (set_mode(HALF, '3', 'none'), f'{HALF}: mode 3 nan_freedom none, expected absent'),
    (set_mode(SPARSE, '7', 'loose'), f'{SPARSE}: mode 7 nan_freedom loose, the kernel gives none'),
    (set_mode(F32, '7', 'unknown'), f'{F32}: mode 7 nan_freedom unknown, the kernel gives loose'),
    (set_mode(HALF, '7', None), f'{HALF}: mode 7 nan_freedom absent, the kernel gives loose'),
    # Malformed records.
    (set_field(F32, lambda r: r.update(defined_at=r['defined_at'].rsplit(':', 1)[0] + ':x')),
     'ValueError: invalid literal'),
    (set_field(F32, first_arg), 'ValueError: invalid literal'),
    (set_field(F32, lambda r: r['signature'].update(params=r['signature']['params'][:1])),
     'IndexError'),
    (set_field(F32, lambda r: r.update(modes=None)), f'{F32}: inventory modes None'),
    (set_field(F32, lambda r: r.pop('operands')), "KeyError: 'operands'"),
]
for i, (edit, want) in enumerate(CASES):
    with tempfile.TemporaryDirectory() as tmp:
        make_root(tmp, edit)
        rc, out = run('--check', '--root', tmp)
        assert rc == 2 and want in out, (i, want, rc, out)
with tempfile.TemporaryDirectory() as tmp:
    make_root(tmp, extra='{"entry": \n')
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'JSONDecodeError' in out, out
with tempfile.TemporaryDirectory() as tmp:
    rc, out = run('--check', '--root', tmp)
    assert rc == 2 and 'FileNotFoundError' in out, out

# Fail closed on a doctored or malformed inventory, and on an upstream body with another statement.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
cli = gen_cli.Generator(TOOL, OUT, rj)
cli.fail_closed(F32, drops=('modes', 'forwards_to', 'defined_at', 'category'))
FWD = 'return evaluate<16, 8, 1, true, true>(flags, controls, d, a, b, c);'
cli.check('a statement before the forward', upstream=(
    'lib/arith/src/mfma/mfma_f32.cpp', FWD, 'flags |= RJ_ARITH_FP16_OVFL;\n  ' + FWD),
    needle='rj_arith_v_mfma_f32_16x16x8_xf32_w64: the upstream body is not the inventory forward')

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
print('test_mfma_fp_mirrors: ok')
