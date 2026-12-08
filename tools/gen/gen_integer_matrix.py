#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/IntegerMatrix.lean: the mirrors of the integer DOT and integer matrix
entry points (Batch 1 unit "integer DOT and integer matrices").

The entries are every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in
src/dot/integer_dot.cpp, src/mfma/matrix_i8.cpp, src/mfma/sparse_matrix_i8.cpp or
src/wmma/swmmac_integer.cpp. Per entry the generator takes the template arguments from the
inventory (`forwards_to.template_args`; for the inline gfx12 SWMMAC bodies the `swmmac<...>` call
in the upstream source), the operand VGPR counts from the inventory's M8 extents (checked against
the shape formulas of the upstream headers), and the definition's line range from the pinned
upstream source (from `defined_at` to the closing brace), and emits one mirror, its `_eq` theorem
and the family registry.

Usage: gen_integer_matrix.py [--check] [--rj RJ]
  --check  regenerate in memory and exit 1 if RjArith/Api/IntegerMatrix.lean differs
  --rj     emulation/rocjitsu of the pinned rocm-systems checkout (default: $RJ)
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'RjArith', 'Api', 'IntegerMatrix.lean')
SHA = 'e74d2436'
PREFIX = 'emulation/rocjitsu/'
FILES = ['src/dot/integer_dot.cpp', 'src/mfma/matrix_i8.cpp', 'src/mfma/sparse_matrix_i8.cpp',
         'src/wmma/swmmac_integer.cpp']


def lean_bool(s):
    return {'true': 'true', 'false': 'false'}[s]


def def_range(rj, defined_at):
    path, line = defined_at.rsplit(':', 1)
    start = int(line)
    src = open(os.path.join(rj, path[len(PREFIX):])).read().split('\n')
    for i in range(start - 1, len(src)):
        if src[i] == '}':
            return path, start, i + 1, src[start - 1:i + 1]
    raise SystemExit(f'gen_integer_matrix: no closing brace after {defined_at}')


def mnemonic(entry):
    m = re.fullmatch(r'rj_arith_(v_\w+?)_w(32|64)(?:_(gfx\w+))?', entry)
    assert m, entry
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
    fw = rec['forwards_to']
    args = fw['template_args']
    where = f'`{mn}`' + (f' ({arch})' if arch else '') + f', Wave{wave}'
    p = {'entry': e, 'cite': f'{path}:{start}-{end} @ {SHA}', 'wave': wave}
    if path.endswith('integer_dot.cpp'):
        bits, unsigned, fixed, acc, ignore = args
        assert fw['name'] == 'run'
        p['kind'] = 'dot'
        p['cfg'] = (f'⟨{bits}, {lean_bool(unsigned)}, {lean_bool(fixed)}, {lean_bool(acc)}, '
                    f'{lean_bool(ignore)}⟩')
        p['accumulate'] = acc == 'true'
        assert ins == ({'a': 1, 'b': 1} if acc == 'true' else {'a': 1, 'b': 1, 'c': 1}), (e, ins)
        assert outs == {'d': 1}, (e, outs)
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
        assert fw['name'] == 'evaluate'
        a = args + ['0', 'true', 'false'][len(args) - 4:]
        m, k, batch, wmma, ablock, allow, gfx950 = a
        m, k, batch, ablock = int(m), int(k), int(batch), int(ablock)
        lanes = 32 if wmma == 'true' else 64
        nab = m * k * batch // (4 * lanes)
        ncd = m * m * batch // lanes
        assert ins == {'controls': None, 'a': nab, 'b': nab, 'c': ncd}, (e, ins, nab, ncd)
        assert outs == {'d': ncd}, (e, outs)
        fields = [f'shape := ⟨{m}, {k}, {batch}⟩']
        if wmma == 'true':
            fields.append('wmma := true')
        if ablock:
            fields.append(f'aBlockLanes := {ablock}')
        if allow == 'false':
            fields.append('allowSaturation := false')
        if gfx950 == 'true':
            fields.append('gfx950 := true')
        p.update(kind='mfma', cfg='{ ' + ', '.join(fields) + ' }', lanes=lanes,
                 counts={'a': nab, 'b': nab, 'c': ncd})
        if wmma == 'true':
            p['doc'] = (f'{where}: 16×16×{k} IU8 WMMA; A/B/C/D {nab} VGPRs; SIGNED_A/B select '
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
            p['doc'] = (f'{where}: signed bytes, {blocks}, K = {k}; A/B {nab} VGPRs, C/D {ncd}; '
                        f'{ctl}.')
        return p
    if path.endswith('sparse_matrix_i8.cpp'):
        assert fw['name'] == 'evaluate'
        a = args + ['false'][len(args) - 3:]
        m, k, wmma, gfx950 = a
        m, k = int(m), int(k)
        lanes = 32 if wmma == 'true' else 64
        na = m * k // (8 * lanes)
        nb = m * k // (4 * lanes)
        nd = m * m // lanes
        ni = 2 if wmma == 'true' else 1
        assert ins == {'controls': None, 'a': na, 'b': nb, 'index': ni}, (e, ins)
        assert outs == {'d': nd}, (e, outs)
        fields = [f'm := {m}', f'k := {k}']
        if wmma == 'true':
            fields.append('wmma := true')
        if gfx950 == 'true':
            fields.append('gfx950 := true')
        p.update(kind='smfmac', cfg='{ ' + ', '.join(fields) + ' }', lanes=lanes,
                 counts={'d': nd, 'a': na, 'b': nb, 'index': ni})
        if wmma == 'true':
            p['doc'] = (f'{where}: sparse 16×16×{k} IU8; A/B/D {na}/{nb}/{nd} VGPRs, index {ni}; '
                        'SIGNED_A/B, CLAMP once, INDEX_KEY_1 selects the high metadata halfwords.')
        else:
            sat = ('FP16_OVFL saturates per 32-element K pass' if gfx950 == 'true' and k > 32
                   else 'FP16_OVFL saturates the final sum')
            p['doc'] = (f'{where}: sparse signed bytes, {m}×{m}×{k}; A/B/D {na}/{nb}/{nd} VGPRs, '
                        f'index 1; CBSZ/ABID select metadata, {sat}.')
        return p
    if path.endswith('swmmac_integer.cpp'):
        call = [l for l in body if 'swmmac<' in l]
        assert len(call) == 1, e
        targs = re.search(r'swmmac<([^>]*)>', call[0]).group(1).split(',')
        targs = [x.strip() for x in targs]
        bits, k = int(targs[0]), int(targs[1])
        ws = int(targs[2]) if len(targs) > 2 else 32
        assert ws == wave, e
        nd = 256 // ws
        assert outs == {'d': nd}, (e, outs)
        assert set(ins) == {'a', 'b', 'index'} and ins['index'] == 1, (e, ins)
        p.update(kind='swmmac', cfg=f'⟨{bits}, {k}, {ws}⟩', lanes=ws,
                 counts={'d': nd, 'a': ins['a'], 'b': ins['b'], 'index': 1})
        p['doc'] = (f'{where}: gfx12 sparse IU{bits}, K = {k}; A/B/D {ins["a"]}/{ins["b"]}/{nd} '
                    'VGPRs, index 1; SIGNED_A/B, CLAMP after each of the two stages.')
        return p
    raise SystemExit(f'gen_integer_matrix: unexpected definition site {path}')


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


def generate(rj):
    recs = []
    with open(os.path.join(ROOT, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--rj', default=os.environ.get('RJ'))
    args = ap.parse_args()
    if not args.rj:
        sys.exit('gen_integer_matrix: set RJ or pass --rj')
    text, count = generate(args.rj)
    if args.check:
        old = open(OUT).read() if os.path.exists(OUT) else ''
        if old != text:
            print(f'gen_integer_matrix: {os.path.relpath(OUT, ROOT)} is stale; rerun without --check',
                  file=sys.stderr)
            sys.exit(1)
        print(f'gen_integer_matrix: ok ({count} mirrors)')
        return
    with open(OUT, 'w') as f:
        f.write(text)
    print(f'gen_integer_matrix: wrote {count} mirrors to {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()
