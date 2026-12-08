# SPDX-License-Identifier: MIT
"""Test of tools/gen/fp_half_mirrors.py: the committed RjArith/Api/FpHalf.lean is the generator's
output (`--check`), generation into an empty tree reproduces it byte for byte, `--check` reports
a changed or missing file with exit status 1, and an inventory row whose NaN freedom the mirrors
do not model (a value outside a mode's allowed set, a missing or unknown mode, per-call packed
FP32) or a malformed inventory is an error (exit 2, also under `python3 -O`), while the accepted
spellings of bit-exact modes leave the output unchanged.

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout), like scripts/ci.sh.
Usage: test_fp_half_mirrors.py   (from anywhere)
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'fp_half_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'FpHalf.lean')
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')

rj = os.environ.get('RJ')
assert rj, 'set RJ to emulation/rocjitsu of the pinned rocm-systems checkout'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def tree(tmp, edit=None):
    """A repository root with the inventory mapping the generator reads; `edit(rows)` may change
    the rows."""
    os.makedirs(os.path.join(tmp, 'inventory', 'db'))
    os.makedirs(os.path.join(tmp, 'RjArith', 'Api'))
    with open(os.path.join(ROOT, MAPPING)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if edit:
        edit(rows)
    with open(os.path.join(tmp, MAPPING), 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)


def row(rows, entry):
    for r in rows:
        if r['entry'] == entry:
            return r
    raise AssertionError(f'{entry} not in the inventory')


# The committed file is up to date.
rc, out = run('--check')
assert rc == 0 and '196 mirrors' in out, out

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
    old = '(Fp.HalfFma.halfMadGfx950Wave64)'
    assert old in committed
    with open(target, 'w') as f:
        f.write(committed.replace(old, '(Fp.HalfFma.halfMadWave64 true)', 1))
    rc, out = run('--check', '--root', tmp)
    assert rc == 1 and '+    (Fp.HalfFma.halfMadGfx950Wave64)' in out and 'differs' in out, out

ADD = 'rj_arith_v_add_f16_w32'        # mode 1 absent, mode 7 absent
PK_F32 = 'rj_arith_v_pk_fma_f32_w32_gfx942'


def set_mode(entry, mode, value):
    """An edit setting `modes[mode].nan_freedom` of `entry` (None: drop the field; '-': drop the
    mode)."""
    def edit(rows):
        modes = row(rows, entry)['modes']
        if value == '-':
            modes.pop(mode, None)
        elif value is None:
            modes.setdefault(mode, {}).pop('nan_freedom', None)
        else:
            modes.setdefault(mode, {})['nan_freedom'] = value
    return edit


def doctored(edit):
    """`--check` of the committed file against a doctored inventory."""
    with tempfile.TemporaryDirectory() as tmp:
        tree(tmp, edit)
        with open(os.path.join(tmp, OUT), 'w') as f:
            f.write(committed)
        return run('--check', '--root', tmp)


# Inventory rows the mirrors do not model are errors (exit 2) naming the entry and the mode.
rejected = [
    (set_mode(ADD, '0', 'per-call'), 'mode 0'),
    (set_mode(ADD, '0', 'none'), 'mode 0'),
    (set_mode(ADD, '0', None), 'mode 0'),
    (set_mode(ADD, '0', '-'), 'mode 0'),
    (set_mode(ADD, '1', 'bogus'), 'mode 1'),
    (set_mode(ADD, '2', 'loose'), 'mode 2'),
    (set_mode(ADD, '2', 'unknown'), 'mode 2'),
    (set_mode(ADD, '3', 'per-call'), 'mode 3'),
    (set_mode(ADD, '7', 'per-call'), 'mode 7'),
    (set_mode(ADD, '5', 'none'), "mode '5'"),
    (set_mode(ADD, '1', '-'), 'lack mode 1'),
    (set_mode(ADD, '2', '-'), 'lack mode 2'),
    (set_mode(ADD, '3', '-'), 'lack mode 3'),
    (set_mode(ADD, '7', '-'), 'lack mode 7'),
    (set_mode(ADD, '1', 'Loose'), 'mode 1'),
    (lambda rows: row(rows, ADD)['modes'].update({'1': 'loose'}), 'mode 1'),
    (set_mode(PK_F32, '1', 'per-call'), 'per-call'),
]
for edit, what in rejected:
    rc, out = doctored(edit)
    assert rc == 2, out
    assert 'Traceback' not in out and what in out, out

# The bit-exact spellings are accepted and give the committed output.
for edit in [set_mode(ADD, '1', 'none'), set_mode(ADD, '1', 'unknown'), set_mode(ADD, '2', 'none'),
             set_mode(ADD, '3', 'none'), set_mode(ADD, '7', 'none'), set_mode(ADD, '7', 'unknown')]:
    rc, out = doctored(edit)
    assert rc == 0, out

# A loose mode 7 reaches the mirror's rule.
rc, out = doctored(set_mode(ADD, '7', 'loose'))
assert rc == 1 and '+  halfMirror2 32 "trapsts" false ⟨.exact, .loose⟩' in out, out

# Usage errors.
p = subprocess.run([sys.executable, '-I', TOOL], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr
p = subprocess.run([sys.executable, '-I', TOOL, rj, '--bogus'], capture_output=True, text=True)
assert p.returncode == 2, p.stdout + p.stderr

# Fail closed on a doctored or malformed inventory (the entry bodies are not parsed).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_cli  # noqa: E402
gen_cli.Generator(TOOL, OUT, rj).fail_closed(ADD, drops=('modes', 'defined_at', 'signature'))

print('test_fp_half_mirrors: ok')
