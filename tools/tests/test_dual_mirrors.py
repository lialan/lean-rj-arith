# SPDX-License-Identifier: MIT
"""Test of tools/gen/dual_mirrors.py: the committed RjArith/Api/Dual.lean is exactly what the
generator produces (--check); --check reports a difference and a write restores the file; and
the generator fails closed (exit 2) when the inventory disagrees with the upstream definitions
or is malformed, when an ordinary entry point has no mirror, and when an upstream body leaves the shapes it
translates (an unknown modifier mask, a changed forwarding prologue, a changed inline body, a
changed `execute` template, an operand that is not passed on).

Needs RJ (emulation/rocjitsu of the pinned rocm-systems checkout).
Usage: test_dual_mirrors.py   (from anywhere)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'gen', 'dual_mirrors.py')
OUT = os.path.join('RjArith', 'Api', 'Dual.lean')
DUAL = os.path.join('lib', 'arith', 'src', 'dual')
RJ = os.environ.get('RJ')


def fail(msg):
    print(f'test_dual_mirrors: FAIL: {msg}', file=sys.stderr)
    sys.exit(1)


def run(rj, *args):
    p = subprocess.run([sys.executable, '-I', TOOL, rj, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def expect(cond, what, out):
    if not cond:
        fail(f'{what}\n{out}')


if not RJ:
    fail('set RJ to emulation/rocjitsu of the pinned rocm-systems checkout')

spec = importlib.util.spec_from_file_location('dual_mirrors', TOOL)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
try:
    total = len(gen.load(ROOT, RJ)[0])
except gen.Error as err:
    fail(f'cannot load the dual entries: {err}')
deferred = len(gen.DEFERRED)

# The committed file is the generator's output.
rc, out = run(RJ, '--check')
expect(rc == 0 and f'is up to date ({total - deferred} entries, {deferred} deferred)' in out,
       '--check of the committed file', out)

with tempfile.TemporaryDirectory() as tmp:
    root = os.path.join(tmp, 'repo')
    for rel in [os.path.join('inventory', 'db', name)
                for name in ('entry_points.jsonl', 'semantic_mapping.jsonl')] + \
            [os.path.join('inventory', 'upstream.lock.json')]:
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, rel), os.path.join(root, rel))
    shutil.copytree(os.path.join(ROOT, 'RjArith', 'Api'), os.path.join(root, 'RjArith', 'Api'))
    committed = open(os.path.join(ROOT, OUT)).read()
    lean = os.path.join(root, OUT)

    # A changed line is a difference, shown as a unified diff.
    old = '  Amdgpu.Dual.rdna rj_arith_v_add_f32_w32 .inst []\n'
    if old not in committed:
        fail('the committed file has no rdna forward of rj_arith_v_add_f32_w32')
    with open(lean, 'w') as f:
        f.write(committed.replace(old, '  Amdgpu.Dual.rdna rj_arith_v_sub_f32_w32 .inst []\n', 1))
    rc, out = run(RJ, '--check', '--root', root)
    expect(rc == 1 and '-  Amdgpu.Dual.rdna rj_arith_v_sub_f32_w32 .inst []' in out,
           '--check of a changed file', out)

    # Writing restores it byte for byte.
    rc, out = run(RJ, '--root', root)
    expect(rc == 0 and 'wrote' in out, 'write', out)
    if open(lean).read() != committed:
        fail('the written file differs from the committed one')

    # An ordinary entry point without a mirror is an error (unless the entry is deferred).
    bits = os.path.join(root, 'RjArith', 'Api', 'IntegerBits.lean')
    saved = open(bits).read()
    os.remove(bits)
    rc, out = run(RJ, '--check', '--root', root)
    expect(rc == 2 and 'no mirror of rj_arith_v_lshlrev_b32_w32' in out, 'a missing target', out)
    with open(bits, 'w') as f:
        f.write(saved)

    # An upstream definition the inventory lacks is an input error.
    sm = os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')
    rows = open(sm).read().splitlines(True)
    with open(sm, 'w') as f:
        f.writelines(r for r in rows
                     if '"entry":"rj_arith_v_dual_bitop2_b32_w32"' not in r.replace(' ', ''))
    rc, out = run(RJ, '--check', '--root', root)
    expect(rc == 2 and "missing ['rj_arith_v_dual_bitop2_b32_w32'], extra []" in out,
           'an entry missing from the inventory', out)
    with open(sm, 'w') as f:
        f.writelines(rows)

    def edited(name, entry, change, message, what):
        """Run --check with the inventory row of `entry` in inventory/db/`name` changed by
        `change` (in place on the parsed row), then restore the file."""
        path = os.path.join(root, 'inventory', 'db', name)
        text = open(path).read()
        lines, found = [], False
        for line in text.splitlines(True):
            row = json.loads(line) if line.strip() else None
            if row and row.get('entry') == entry:
                change(row)
                line, found = json.dumps(row) + '\n', True
            lines.append(line)
        if not found:
            fail(f'{name} has no row for {entry}')
        with open(path, 'w') as f:
            f.writelines(lines)
        rc, out = run(RJ, '--check', '--root', root)
        with open(path, 'w') as f:
            f.write(text)
        expect(rc == 2 and message in out, what, out)

    # A malformed inventory row is an input error, not a crash.
    edited('entry_points.jsonl', 'rj_arith_v_dual_bitop2_b32_w32', lambda r: r.pop('mnemonic'),
           "malformed inventory: KeyError: 'mnemonic'", 'a row without its mnemonic')
    edited('entry_points.jsonl', 'rj_arith_v_bitop3_b32_w32',
           lambda r: r.update(params=r['params'][:2]), 'malformed inventory: IndexError',
           'a parameter list without controls')

    # Upstream bodies outside the translated shapes are input errors.
    rj = os.path.join(tmp, 'rocjitsu')
    os.makedirs(os.path.join(rj, DUAL))
    sources = {}
    for name in ('dual.cpp', 'dual_gfx1150.cpp', 'dual_gfx1250.cpp'):
        sources[name] = open(os.path.join(RJ, DUAL, name)).read()

    def mutated(name, old, new, message, what):
        if old not in sources[name]:
            fail(f'{name} has no {old!r}')
        for n, text in sources.items():
            with open(os.path.join(rj, DUAL, n), 'w') as f:
                f.write(text.replace(old, new, 1) if n == name else text)
        rc, out = run(rj, '--check', '--root', root)
        expect(rc == 2 and message in out, what, out)

    mutated('dual_gfx1250.cpp',
            'execute<rj_arith_v_add_f32_w32_gfx12>(flags, exec_mask, instruction_flags,\n'
            '                                               RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_NEG_B,',
            'execute<rj_arith_v_add_f32_w32_gfx12>(flags, exec_mask, instruction_flags,\n'
            '                                               RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_ABS_A,',
            'unknown modifier mask', 'an unknown modifier mask')
    mutated('dual.cpp', 'int error = rj_arith_v_add_f32_w32(flags, 0, 0, d, a, b, trapsts);',
            'int error = rj_arith_v_sub_f32_w32(flags, 0, 0, d, a, b, trapsts);',
            'rj_arith_v_dual_add_f32_w32: not the dual.cpp forwarding shape',
            'a probe of another entry point')
    mutated('dual.cpp', 'const uint32_t zero = (a[0][lane] ^ b[0][lane]) & 0x80000000U;',
            'const uint32_t zero = 0;',
            'rj_arith_v_dual_mul_f32_w32_gfx12: the inline body changed', 'a changed inline body')
    mutated('dual_gfx1250.cpp', 'return error ? error : RJ_ARITH_ERROR_INVALID_FLAGS;',
            'return error;', 'the execute template changed', 'a changed execute template')
    mutated('dual_gfx1150.cpp',
            'return rj_arith_v_fma_f32_w32_gfx1150(flags, exec_mask, 0, d, a, b, &source, trapsts);',
            'return rj_arith_v_fma_f32_w32_gfx1150(flags, exec_mask, 0, d, a, b, b, trapsts);',
            "operands ['literal'] are not passed", 'an operand that is not passed on')

print('test_dual_mirrors: ok')
