#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/IntegerMatrix.lean: the mirrors of the integer DOT and integer matrix
entry points (Batch 1 unit "integer DOT and integer matrices").

The entries are every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in
src/dot/integer_dot.cpp, src/mfma/matrix_i8.cpp, src/mfma/sparse_matrix_i8.cpp or
src/wmma/swmmac_integer.cpp. Per entry the generator checks the upstream body word for word (a
full match after whitespace normalisation: `return run<...>(...)` in integer_dot.cpp,
`return evaluate<...>(...)` in the MFMA files, the strict prologue, the instruction-flags check
and `return swmmac<...>(...)` in swmmac_integer.cpp) and takes the template arguments from it
(they must equal the inventory's `forwards_to.template_args` where it has them), the operand VGPR
counts from the inventory's M8 extents (checked against the shape formulas of the upstream
headers), and the definition's line range from the pinned upstream source (from `defined_at` to
the closing brace), and emits one mirror, its `_eq` theorem and the family registry.

The mirrors write exact integer words in every semantics mode, so each entry's row must have
exactly the modes 0, 1, 2, 3 and 7 with the `nan_freedom` of NAN_FREEDOM (mode 0 `loose`, which
frees no integer word; the others `none` or absent); a missing or extra mode or any other value is
an error.

Usage: gen_integer_matrix.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/IntegerMatrix.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository); the inventory is read from it
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'IntegerMatrix.lean')
SHA = 'e74d2436'
PREFIX = 'emulation/rocjitsu/'
FILES = ['src/dot/integer_dot.cpp', 'src/mfma/matrix_i8.cpp', 'src/mfma/sparse_matrix_i8.cpp',
         'src/wmma/swmmac_integer.cpp']


class GenError(Exception):
    """An upstream definition or inventory record the generator does not recognise."""


def check(cond, what):
    """Fail closed (also under `python3 -O`, which drops `assert`): raise GenError naming `what`
    when `cond` does not hold."""
    if not cond:
        raise GenError(f'unexpected upstream or inventory data: {what!r}')


def lean_bool(s):
    check(s in ('true', 'false'), ('not a bool template argument', s))
    return s


# The inventory `nan_freedom` of each semantics mode (None: absent).
NAN_FREEDOM = {'0': ('loose',), '1': ('none', None), '2': ('none', None), '3': ('none', None),
               '7': ('none', None)}


def nan_freedom(name, modes):
    """Check the `nan_freedom` of every semantics mode of an inventory row against NAN_FREEDOM."""
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        raise GenError(f'{name}: inventory modes '
                       f'{sorted(modes) if isinstance(modes, dict) else modes!r}, '
                       f'expected {sorted(NAN_FREEDOM)}')
    for m, allowed in NAN_FREEDOM.items():
        v = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or v not in allowed:
            raise GenError(f'{name}: mode {m} nan_freedom {v!r}, expected one of '
                           f'{", ".join("absent" if a is None else a for a in allowed)} (the '
                           'mirrors write exact integer words)')


TARGS = r'<(\w+(?:, \w+)*)>'
# The whitespace-normalised bodies (from the brace after the parameter list), per file.
BODIES = {
    'integer_dot.cpp': re.compile(
        r'\{ return run' + TARGS +
        r'\(flags, exec_mask, instruction_flags, d, a, b, (c|nullptr)\); \}'),
    'matrix_i8.cpp': re.compile(
        r'\{ return evaluate' + TARGS + r'\(flags, controls, d, a, b, c\); \}'),
    'sparse_matrix_i8.cpp': re.compile(
        r'\{ return evaluate' + TARGS + r'\(flags, controls, d, a, b, index\); \}'),
    'swmmac_integer.cpp': re.compile(
        r'\{ flags = rocjitsu::arith::resolve_compatibility\(flags, '
        r'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT\); if \(int error = '
        r'rocjitsu::arith::validate_semantics\(flags\)\) \{ return error; \} if '
        r'\(instruction_flags >> 32\) \{ return RJ_ARITH_ERROR_INVALID_FLAGS; \} return swmmac' +
        TARGS + r'\(flags, instruction_flags, d, a, b, index\); \}'),
}


def body_shape(entry, path, lines):
    """The template arguments (and, for integer_dot.cpp, the C argument) of an entry body that
    full-matches its file's shape."""
    text = re.sub(r'\s+', ' ', ' '.join(lines)).strip().replace('( ', '(').replace(' )', ')')
    _, sep, body = text.partition(') { ')
    m = BODIES[path.rsplit('/', 1)[1]].fullmatch('{ ' + body) if sep else None
    if not m:
        raise GenError(f'{entry}: unexpected definition at {path}: {body[:200]}')
    return m.group(1).split(', '), m.group(2) if m.lastindex > 1 else None


def def_range(rj, defined_at):
    path, line = defined_at.rsplit(':', 1)
    start = int(line)
    src = open(os.path.join(rj, path[len(PREFIX):])).read().split('\n')
    for i in range(start - 1, len(src)):
        if src[i] == '}':
            return path, start, i + 1, src[start - 1:i + 1]
    raise GenError(f'no closing brace after {defined_at}')


def vg(n):
    return '1 VGPR' if n == 1 else f'{n} VGPRs'


def mnemonic(entry):
    m = re.fullmatch(r'rj_arith_(v_\w+?)_w(32|64)(?:_(gfx\w+))?', entry)
    check(m, entry)
    return m.group(1).upper(), int(m.group(2)), m.group(3)


def extents(rec):
    ops = rec['operands']
    ins = {o['name']: o.get('read_extent') for o in ops['inputs']}
    outs = {o['name']: o['write_extent'][0] for o in ops['outputs']}
    return ins, outs


def plan(rec, rj):
    """The mirror of one entry: kind, Lean config, operand counts and a description."""
    e = rec['entry']
    path, start, end, body = def_range(rj, rec['defined_at'])
    mn, wave, arch = mnemonic(e)
    ins, outs = extents(rec)
    check(re.match(r'int ' + e + r'\(', body[0]), (e, 'not defined at', rec['defined_at']))
    nan_freedom(e, rec['modes'])
    fw = rec['forwards_to']
    args, c_arg = body_shape(e, path, body)
    if not path.endswith('swmmac_integer.cpp'):
        check(fw['template_args'] == args, (e, 'inventory template_args', fw['template_args'],
                                            'upstream', args))
    where = f'`{mn}`' + (f' ({arch})' if arch else '') + f', Wave{wave}'
    p = {'entry': e, 'cite': f'{path}:{start}-{end} @ {SHA}', 'wave': wave}
    if path.endswith('integer_dot.cpp'):
        check(len(args) == 5, (e, args))
        bits, unsigned, fixed, acc, ignore = args
        check(fw['name'] == 'run' and bits in ('16', '8', '4'), (e, fw['name'], bits))
        check(c_arg == ('nullptr' if acc == 'true' else 'c'), (e, 'C argument', c_arg))
        p['kind'] = 'dot'
        p['cfg'] = (f'⟨{bits}, {lean_bool(unsigned)}, {lean_bool(fixed)}, {lean_bool(acc)}, '
                    f'{lean_bool(ignore)}⟩')
        p['accumulate'] = acc == 'true'
        check(ins == ({'a': 1, 'b': 1} if acc == 'true' else {'a': 1, 'b': 1, 'c': 1}), (e, ins))
        check(outs == {'d': 1}, (e, outs))
        what = {'16': 'two 16-bit', '8': 'four 8-bit', '4': 'eight 4-bit'}[bits]
        sign = ('unsigned factors and C/D' if unsigned == 'true' else
                'signed factors' if fixed == 'true' else 'SIGNED_A/SIGNED_B select signed factors')
        if acc == 'true':
            mods = 'D is the accumulator and every instruction flag is rejected'
        elif ignore == 'true':
            mods = 'half selectors accepted, CLAMP accepted and ignored'
        else:
            mods = 'half selectors and CLAMP accepted'
        p['doc'] = f'{where}: {what} products ({sign}); {mods}.'
        return p
    if path.endswith('matrix_i8.cpp') and 'sparse' not in path:
        check(fw['name'] == 'evaluate' and 4 <= len(args) <= 7, (e, fw['name'], args))
        a = args + ['0', 'true', 'false'][len(args) - 4:]
        m, k, batch, wmma, ablock, allow, gfx950 = a
        m, k, batch, ablock = int(m), int(k), int(batch), int(ablock)
        lean_bool(wmma), lean_bool(allow), lean_bool(gfx950)
        lanes = 32 if wmma == 'true' else 64
        nab = m * k * batch // (4 * lanes)
        ncd = m * m * batch // lanes
        check(ins == {'controls': None, 'a': nab, 'b': nab, 'c': ncd}, (e, ins, nab, ncd))
        check(outs == {'d': ncd}, (e, outs))
        fields = [f'shape := ⟨{m}, {k}, {batch}⟩']
        if wmma == 'true':
            fields.append('wmma := true')
        if ablock:
            fields.append(f'aBlockLanes := {ablock}')
        if allow == 'false':
            fields.append('allowSaturation := false')
        if gfx950 == 'true':
            fields.append('gfx950 := true')
        literal = '{ ' + ', '.join(fields) + ' }'
        if wmma == 'true':
            cfg = literal
        else:
            # CDNA: the binding table `Int.MfmaI8.binding` by target; `mfmaI8_bindings` (emitted
            # below) checks that the table reproduces the upstream template arguments.
            target = arch or ('gfx950' if gfx950 == 'true' else 'gfx942')
            check(target in ('gfx908', 'gfx90a', 'gfx942', 'gfx950'), e)
            cfg = f'(.binding .{target} ⟨{m}, {k}, {batch}⟩)'
            p['binding'] = (f'Int.MfmaI8.binding .{target} ⟨{m}, {k}, {batch}⟩', literal)
        p.update(kind='mfma', cfg=cfg, lanes=lanes, counts={'a': nab, 'b': nab, 'c': ncd})
        if wmma == 'true':
            p['doc'] = (f'{where}: 16×16×{k} IU8 WMMA; A, B, C and D {vg(nab)} each; SIGNED_A/B select '
                        'signed bytes, CLAMP saturates once after dot + C.')
        else:
            blocks = f'{batch} blocks of {m}×{m}' if batch > 1 else f'{m}×{m}'
            bcast = ('full-wave A broadcast' if ablock == 0 else f'A broadcast within {ablock}-lane blocks')
            if gfx950 == 'true':
                ctl = 'CBSZ/ABID/BLGP ignored, FP16_OVFL saturates' + (
                    ' per 16-element K pass' if k > 16 else '')
            else:
                ctl = f'CBSZ/ABID ({bcast}) and BLGP, ' + (
                    'FP16_OVFL saturates the final sum' if allow == 'true' else 'wrapping (FP16_OVFL ignored)')
            p['doc'] = (f'{where}: signed bytes, {blocks}, K = {k}; A and B {vg(nab)} each, C and D {vg(ncd)}; '
                        f'{ctl}.')
        return p
    if path.endswith('sparse_matrix_i8.cpp'):
        check(fw['name'] == 'evaluate' and 3 <= len(args) <= 4, (e, fw['name'], args))
        a = args + ['false'][len(args) - 3:]
        m, k, wmma, gfx950 = a
        m, k = int(m), int(k)
        lean_bool(wmma), lean_bool(gfx950)
        lanes = 32 if wmma == 'true' else 64
        na = m * k // (8 * lanes)
        nb = m * k // (4 * lanes)
        nd = m * m // lanes
        ni = 2 if wmma == 'true' else 1
        check(ins == {'controls': None, 'a': na, 'b': nb, 'index': ni}, (e, ins))
        check(outs == {'d': nd}, (e, outs))
        fields = [f'm := {m}', f'k := {k}']
        if wmma == 'true':
            fields.append('wmma := true')
        if gfx950 == 'true':
            fields.append('gfx950 := true')
        p.update(kind='smfmac', cfg='{ ' + ', '.join(fields) + ' }', lanes=lanes,
                 counts={'d': nd, 'a': na, 'b': nb, 'index': ni})
        if wmma == 'true':
            p['doc'] = (f'{where}: sparse 16×16×{k} IU8; A {vg(na)}, B {vg(nb)}, D {vg(nd)}, index {vg(ni)}; '
                        'SIGNED_A/B, CLAMP once, INDEX_KEY_1 selects the high metadata halfwords.')
        else:
            sat = ('FP16_OVFL saturates per 32-element K pass' if gfx950 == 'true' and k > 32
                   else 'FP16_OVFL saturates the final sum')
            p['doc'] = (f'{where}: sparse signed bytes, {m}×{m}×{k}; A {vg(na)}, B {vg(nb)}, D {vg(nd)}, '
                        f'index 1 VGPR; CBSZ/ABID select metadata, {sat}.')
        return p
    if path.endswith('swmmac_integer.cpp'):
        check(fw['kind'] == 'inline' and 2 <= len(args) <= 3, (e, fw['kind'], args))
        bits, k = int(args[0]), int(args[1])
        ws = int(args[2]) if len(args) > 2 else 32
        check(ws == wave and bits in (4, 8), (e, ws, bits))
        nd = 256 // ws
        check(outs == {'d': nd}, (e, outs))
        check(set(ins) == {'a', 'b', 'index'} and ins['index'] == 1, (e, ins))
        p.update(kind='swmmac', cfg=f'⟨{bits}, {k}, {ws}⟩', lanes=ws,
                 counts={'d': nd, 'a': ins['a'], 'b': ins['b'], 'index': 1})
        p['doc'] = (f'{where}: gfx12 sparse IU{bits}, K = {k}; A {vg(ins["a"])}, B {vg(ins["b"])}, D {vg(nd)}, '
                    'index 1 VGPR; SIGNED_A/B, CLAMP after each of the two stages.')
        return p
    raise GenError(f'unexpected definition site {path}')


def emit_mirror(p):
    e, n = p['entry'], p['wave']
    doc = f'/-- {p["doc"]}\nUpstream: {p["cite"]} -/'
    if p['kind'] == 'dot':
        if p['accumulate']:
            body = (f'def {e} : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do\n'
                    f'  let d ← f.vgpr "d" {n}\n'
                    f'  Int.dot {p["cfg"]} f.flags (← f.instructionFlags) (← f.exec {n}) d\n'
                    f'    (← f.vgpr "a" {n}) (← f.vgpr "b" {n}) d')
            thm = (f'theorem {e}_eq (flags inst : BitVec 64) (exec : BitVec {n}) (d a b : Vgpr {n}) :\n'
                   f'    {e} (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =\n'
                   f'      MirrorOut.vgpr "d" .int <$> Int.dot {p["cfg"]} flags inst exec d a b d := by\n'
                   f'  frame_simp [{e}]')
        else:
            body = (f'def {e} : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do\n'
                    f'  Int.dot {p["cfg"]} f.flags (← f.instructionFlags) (← f.exec {n})\n'
                    f'    (← f.vgpr "d" {n}) (← f.vgpr "a" {n}) (← f.vgpr "b" {n}) (← f.vgpr "c" {n})')
            thm = (f'theorem {e}_eq (flags inst : BitVec 64) (exec : BitVec {n}) (d a b c : Vgpr {n}) :\n'
                   f'    {e} (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =\n'
                   f'      MirrorOut.vgpr "d" .int <$> Int.dot {p["cfg"]} flags inst exec d a b c := by\n'
                   f'  frame_simp [{e}]')
        return f'{doc}\n{body}\n\n{thm}\n'
    lanes, c = p['lanes'], p['counts']
    if p['kind'] == 'mfma':
        body = (f'def {e} : Mirror := fun f => IntegerMatrix.out <$> do\n'
                f'  Int.mfmaI8 {p["cfg"]} f.flags (← f.word "controls" 64)\n'
                f'    (← f.vgprs "a" {lanes} {c["a"]}) (← f.vgprs "b" {lanes} {c["b"]}) '
                f'(← f.vgprs "c" {lanes} {c["c"]})')
        thm = (f'theorem {e}_eq (flags controls : BitVec 64) (a b : Vector (Vgpr {lanes}) {c["a"]})\n'
               f'    (c : Vector (Vgpr {lanes}) {c["c"]}) :\n'
               f'    {e} (.complete flags none none\n'
               f'      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), '
               f'("c", .ofVgprs c)]) =\n'
               f'      IntegerMatrix.out <$> Int.mfmaI8 {p["cfg"]} flags controls a b c := by\n'
               f'  frame_simp [{e}]')
        return f'{doc}\n{body}\n\n{thm}\n'
    if p['kind'] == 'smfmac':
        body = (f'def {e} : Mirror := fun f => IntegerMatrix.out <$> do\n'
                f'  Int.smfmacI8 {p["cfg"]} f.flags (← f.word "controls" 64)\n'
                f'    (← f.vgprs "d" {lanes} {c["d"]}) (← f.vgprs "a" {lanes} {c["a"]}) '
                f'(← f.vgprs "b" {lanes} {c["b"]})\n'
                f'    (← f.vgprs "index" {lanes} {c["index"]})')
        thm = (f'theorem {e}_eq (flags controls : BitVec 64) (d : Vector (Vgpr {lanes}) {c["d"]})\n'
               f'    (a : Vector (Vgpr {lanes}) {c["a"]}) (b : Vector (Vgpr {lanes}) {c["b"]})\n'
               f'    (index : Vector (Vgpr {lanes}) {c["index"]}) :\n'
               f'    {e} (.complete flags none none\n'
               f'      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), '
               f'("b", .ofVgprs b),\n'
               f'        ("index", .ofVgprs index)]) =\n'
               f'      IntegerMatrix.out <$> Int.smfmacI8 {p["cfg"]} flags controls d a b index := by\n'
               f'  frame_simp [{e}]')
        return f'{doc}\n{body}\n\n{thm}\n'
    body = (f'def {e} : Mirror := fun f => IntegerMatrix.out <$> do\n'
            f'  Int.swmmacI32 {p["cfg"]} f.flags (← f.instructionFlags)\n'
            f'    (← f.vgprs "d" {lanes} {c["d"]}) (← f.vgprs "a" {lanes} {c["a"]}) '
            f'(← f.vgprs "b" {lanes} {c["b"]})\n'
            f'    (← f.vgprs "index" {lanes} {c["index"]})')
    thm = (f'theorem {e}_eq (flags inst : BitVec 64) (d : Vector (Vgpr {lanes}) {c["d"]})\n'
           f'    (a : Vector (Vgpr {lanes}) {c["a"]}) (b : Vector (Vgpr {lanes}) {c["b"]})\n'
           f'    (index : Vector (Vgpr {lanes}) {c["index"]}) :\n'
           f'    {e} (.complete flags (some inst) none\n'
           f'      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("index", .ofVgprs index)]) =\n'
           f'      IntegerMatrix.out <$> Int.swmmacI32 {p["cfg"]} flags inst d a b index := by\n'
           f'  frame_simp [{e}]')
    return f'{doc}\n{body}\n\n{thm}\n'


HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/gen_integer_matrix.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Int.Dot
import RjArith.Int.MatrixI8

/-!
Entry-point mirrors of the integer DOT and integer matrix entry points (Batch 1 unit "integer DOT
and integer matrices"): integer DOT2/DOT4/DOT8 and DOTC (`src/dot/integer_dot.cpp`,
`RjArith.Int.dot`), signed-byte MFMA on gfx908/gfx90a/gfx942/gfx950 and the gfx1250 IU8 WMMA
(`src/mfma/matrix_i8.cpp`, `RjArith.Int.mfmaI8`), signed-byte SMFMAC and the gfx1250 IU8 SWMMAC
(`src/mfma/sparse_matrix_i8.cpp`, `RjArith.Int.smfmacI8`), and the gfx12 IU8/IU4 SWMMAC
(`src/wmma/swmmac_integer.cpp`, `RjArith.Int.swmmacI32`). Every result is one integer VGPR operand
`d` without NaN freedom (`IntegerMatrix.results_exact`); every semantics mode gives the same
integer result. Each mirror has an `_eq` theorem: on a complete frame it is its kernel.
-/
namespace RjArith.Api
open RjArith

namespace IntegerMatrix

/-- The result of the matrix entry points: the integer VGPR operand `d` (no NaN freedom).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:88-92 @ e74d2436 -/
def out {n r : Nat} (v : Vector (Vgpr n) r) : MirrorOut := .single (.vgprs (.exact "d" .int v))

theorem out_exact {n r : Nat} {x : Except RjError (Vector (Vgpr n) r)} {m : MirrorOut}
    (h : out <$> x = .ok m) : ∀ o ∈ m.outs, o.Exact := by
  cases x with
  | error e => cases h
  | ok v =>
    cases h
    intro o ho
    cases ho with
    | head => intro _ _; rfl
    | tail _ h => cases h

theorem vgpr_exact {n : Nat} {x : Except RjError (Vgpr n)} {m : MirrorOut}
    (h : MirrorOut.vgpr "d" .int <$> x = .ok m) : ∀ o ∈ m.outs, o.Exact := by
  obtain ⟨v, rfl⟩ := MirrorOut.vgpr_of_map_ok h
  exact MirrorOut.vgpr_exact _ _ _

end IntegerMatrix

'''


def generate(rj, root):
    recs = []
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['category'] == 'arithmetic' and any(
                    r['defined_at'].startswith(PREFIX + 'lib/arith/' + x + ':') for x in FILES):
                recs.append(r)
    order = {x: i for i, x in enumerate(FILES)}

    def key(r):
        path, line = r['defined_at'].rsplit(':', 1)
        return order[path[len(PREFIX + 'lib/arith/'):]], int(line)
    recs.sort(key=key)
    plans = [plan(r, rj) for r in recs]
    parts = [HEADER]
    parts += [emit_mirror(p) + '\n' for p in plans]
    names = [p['entry'] for p in plans]
    reg = ',\n    '.join(', '.join(names[i:i + 2]) for i in range(0, len(names), 2))
    bindings = [p['binding'] for p in plans if 'binding' in p]
    parts.append(
        '/-- The signed-byte MFMA binding table (`Int.MfmaI8.binding`) reproduces the `evaluate`\n'
        'template arguments of every CDNA signed-byte MFMA entry.\n'
        'Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:66-210 @ e74d2436 -/\n'
        'theorem mfmaI8_bindings :\n    ' +
        ' ∧\n    '.join(f'{b} = {lit}' for b, lit in bindings) + ' := by\n  decide\n\n')
    parts.append(
        'namespace IntegerMatrix\n\n'
        '/-- The registry of the integer DOT and integer matrix entry points.\n'
        'Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:193-262 @ e74d2436\n'
        'Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:15-56,88-124,330-364 @ e74d2436\n'
        'Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:16-30,86-125 @ e74d2436 -/\n'
        f'def registry : List (String × Mirror) :=\n  mirrors% [{reg}]\n\n'
        '/-- Every successful result of this family is exact (integer outputs only). -/\n'
        'theorem results_exact : ∀ e ∈ registry, ∀ f m, e.2 f = .ok m → ∀ o ∈ m.outs, o.Exact := by\n'
        '  simp only [registry, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,\n'
        '    and_true]\n'
        '  refine ⟨' + ', '.join(['?_'] * len(names)) + '⟩ <;>\n'
        '  · intro f m h\n'
        '    first\n'
        '    | exact out_exact h\n'
        '    | exact vgpr_exact h\n\n'
        'end IntegerMatrix\n\nend RjArith.Api\n')
    return ''.join(parts), len(plans)


def usage(msg):
    print(f'gen_integer_matrix: {msg}', file=sys.stderr)
    print(__doc__.split('Usage: ', 1)[1].split('Exit status')[0], file=sys.stderr)
    sys.exit(2)


def main(argv):
    check, root, pos = False, ROOT, []
    i = 0
    while i < len(argv):
        if argv[i] == '--check':
            check = True
        elif argv[i] == '--root':
            if i + 1 >= len(argv):
                usage('--root needs a directory')
            root = argv[i + 1]
            i += 1
        elif argv[i].startswith('-'):
            usage(f'unknown option {argv[i]}')
        else:
            pos.append(argv[i])
        i += 1
    if len(pos) != 1:
        usage('expected RJ_DIR')
    rj = pos[0]
    if not os.path.isdir(os.path.join(rj, 'lib', 'arith')):
        usage(f'{rj} is not emulation/rocjitsu of a rocm-systems checkout')
    try:
        text, count = generate(rj, root)
    except (OSError, GenError, KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
        print(f'gen_integer_matrix: {e!r}', file=sys.stderr)
        sys.exit(2)
    target = os.path.join(root, OUT)
    if check:
        if not os.path.exists(target):
            print(f'gen_integer_matrix: {OUT} is missing', file=sys.stderr)
            sys.exit(1)
        old = open(target).read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), f'a/{OUT}', f'b/{OUT}'))
            print(f'gen_integer_matrix: {OUT} differs from the generator output', file=sys.stderr)
            sys.exit(1)
        print(f'gen_integer_matrix: {OUT} is up to date ({count} mirrors)')
        return
    with open(target, 'w') as f:
        f.write(text)
    print(f'gen_integer_matrix: wrote {count} mirrors to {OUT}')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'gen_integer_matrix: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
