#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/FpHalf.lean: the mirrors of the FP16 and packed arithmetic entry points
(FP Wave 1 unit "FP16 and packed arithmetic").

The entries are every entry of inventory/db/semantic_mapping.jsonl defined in src/fp/
half_binary.cpp, half_fma.cpp, half_mad.cpp, packed_fma.cpp, packed_bf16.cpp or packed_f32.cpp.
Per entry the generator takes the NaN freedom (`modes[m].nan_freedom`), the status operand, the
mnemonic and the wave width from the inventory, the definition's line range from the pinned
upstream source (from `defined_at` to the closing brace), and the kernel from the entry name
(operation, packed form, wave, target suffix), and emits one mirror per entry and the family
registry.

The NaN freedom of every entry must be one the mirrors model (`Math.UnaryFreedom`, docs/SPEC.md
§3), else the generator fails (exit 2): exactly the modes 0, 1, 2, 3 and 7 (a missing or extra
mode is an error), with `nan_freedom` mode 0 `loose`; mode 1 `loose`, `per-call`, `none`,
`unknown` or absent; modes 2 and 3 `none` or absent; mode 7 `loose`, `none`, `unknown` or absent.
Anything but `loose` and `per-call` is bit-exact; packed FP32 has no per-call mode. The entry
bodies are not parsed (the kernel comes from the entry name); each mirror cites its definition,
whose text tools/check_lean_citations.py pins.

Usage: fp_half_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/FpHalf.lean instead of writing it;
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
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'FpHalf.lean')
PREFIX = 'emulation/rocjitsu/'
SRC = 'emulation/rocjitsu/lib/arith/src/fp/'
FILES = ['half_binary.cpp', 'half_fma.cpp', 'half_mad.cpp', 'packed_fma.cpp', 'packed_bf16.cpp',
         'packed_f32.cpp']


class GenError(Exception):
    pass


# The `nan_freedom` values the mirrors model, per semantics mode (None: absent).
NAN_FREEDOM = {
    0: ('loose',),
    1: ('loose', 'per-call', 'none', 'unknown', None),
    2: ('none', None),
    3: ('none', None),
    7: ('loose', 'none', 'unknown', None),
}


def nan_freedom(entry, modes):
    """The `Math.UnaryFreedom` rule (`mode1`, `mode7`: `loose`, `perCall` or `exact`) of an
    entry's inventory modes; a mode or value outside NAN_FREEDOM is a GenError."""
    if not isinstance(modes, dict):
        raise GenError(f'{entry}: modes is not an object')
    missing = sorted(str(m) for m in NAN_FREEDOM if str(m) not in modes)
    if missing:
        raise GenError(f'{entry}: inventory modes lack mode {", ".join(missing)}')
    values = {}
    for m, v in modes.items():
        if not (isinstance(m, str) and m.isdigit() and int(m) in NAN_FREEDOM):
            raise GenError(f'{entry}: unexpected semantics mode {m!r}')
        if not isinstance(v, dict):
            raise GenError(f'{entry}: mode {m} is not an object')
        values[int(m)] = v.get('nan_freedom')
    for m, allowed in NAN_FREEDOM.items():
        v = values.get(m)
        if v not in allowed:
            got = 'absent' if v is None else repr(v)
            expected = ', '.join('absent' if a is None else a for a in allowed)
            raise GenError(f'{entry}: mode {m} nan_freedom {got} (expected {expected})')
    rule = {'loose': 'loose', 'per-call': 'perCall'}
    return rule.get(values.get(1), 'exact'), rule.get(values.get(7), 'exact')


def load_entries(rj, root):
    """The in-scope entries of `root`'s inventory: file, definition span, NaN-freedom rule,
    status operand, mnemonic and wave width."""
    out = {}
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            path, _, at = r['defined_at'].rpartition(':')  # every row has one
            if not path.startswith(SRC) or path[len(SRC):] not in FILES:
                continue
            fn = path[len(SRC):]
            with open(os.path.join(rj, path[len(PREFIX):])) as src:
                lines = src.read().split('\n')
            s = int(at)
            if not re.search(r'\b' + r['entry'] + r'\(', lines[s - 1]):
                raise GenError(f'{r["entry"]}: {path}:{s} does not define it')
            k = s - 1
            while k < len(lines) and lines[k] != '}':
                k += 1
            if k == len(lines):
                raise GenError(f'{r["entry"]}: no closing brace after {path}:{s}')
            mode1, mode7 = nan_freedom(r['entry'], r['modes'])
            status = [p[1] for p in r['signature']['params']
                      if p[1] in ('trapsts', 'excp_flag_user')]
            if len(status) != 1:
                raise GenError(f'{r["entry"]}: expected one status operand')
            out[r['entry']] = {
                'file': fn, 'span': [s, k + 1],
                'mode1': mode1, 'mode7': mode7,
                'status': status[0], 'mnemonic': r['mnemonic'], 'wave': r['wave']}
    return out


HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/fp_half_mirrors.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Api.MathUnary
import RjArith.Amdgpu.Fp.Half
import RjArith.Amdgpu.Fp.HalfFma
import RjArith.Amdgpu.Fp.Packed

/-!
# FP16 and packed arithmetic mirrors

Entry-point mirrors (declared in `rj_arith_fp.h`) of
- `src/fp/half_binary.cpp`: FP16 ADD, SUB, SUBREV and MUL, the FP16 selections, ordinary and
  packed, for gfx10 (gfx1010, gfx1030), gfx11, gfx12, CDNA (gfx908, gfx942, gfx950) and gfx1250;
- `src/fp/half_fma.cpp`: FP16 FMA, FMAC, FMAMK and FMAAK for gfx11 and gfx12;
- `src/fp/half_mad.cpp`: half MAD and MAD_LEGACY (gfx9 legacy, gfx90a, gfx950);
- `src/fp/packed_fma.cpp`: packed FP16 FMA and FMAC for gfx11, gfx12, gfx942 and gfx950;
- `src/fp/packed_bf16.cpp`: packed BF16 FMA, ADD, MUL, MIN_NUM and MAX_NUM (gfx1250);
- `src/fp/packed_f32.cpp`: packed FP32 FMA, ADD and MUL for gfx942, gfx950 and gfx1250.

Each in Wave32 and, where upstream has one, Wave64. The kernels are in the namespaces
`RjArith.Amdgpu.Fp.Half`, `RjArith.Amdgpu.Fp.HalfFma` and `RjArith.Amdgpu.Fp.Packed` (one per
module).

Every mirror returns `d` (FP16 or BF16 elements in one VGPR, or FP32 elements in two VGPRs for
packed FP32) and its status word (`trapsts` or `excp_flag_user`), ORed with the causes the call
reports. NaN freedom follows the inventory (`inventory/db/semantic_mapping.jsonl`,
`modes[m].nan_freedom`, docs/SPEC.md §3) as a `Math.UnaryFreedom` rule
(`UnaryFreedom.nanFreeCall`): the written elements of active lanes are free in mode 0, and in
modes 1 and 7 where the inventory says loose (or, in mode 1, per call when strict semantics
reject the call); every other call is bit-exact.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace FpHalf

/-- The result of an FP16 (or BF16, `fmt`) entry: `d` as 16-bit elements (element 0 the low half),
the elements
`written` of the written lanes free when the call is NaN-free, and the status word `old` ORed
with the call's causes (the C entry ORs into `*trapsts`/`*excp_flag_user`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:604-610 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def halfOut {n : Nat} (free : Bool) (written : Nat → Bool) (statusName : String) (old : BitVec 32)
    (r : Amdgpu.Fp.BinaryResult n) (fmt : ElemFormat := .f16) : MirrorOut :=
  let fr : Freedom n := if free then Freedom.written r.written written else Freedom.exact
  let d : OutOperand n := { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d], free := fr }
  ⟨n, [.vgprs d, .status statusName (old ||| r.causes)]⟩

/-- The FP16 elements an entry writes: both halves (packed), or the half `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:394-403 @ e74d2436 -/
def halfWritten (packed : Bool) (inst : BitVec 64) (e : Nat) : Bool :=
  packed || e == (if inst &&& aluHighD != 0 then 1 else 0)

/-- A two-source 16-bit entry on `n` lanes (`d`, `a`, `b` and the status word `statusName`;
FMAC forms read `d` as the accumulator): run `kernel` on the frame, then `halfOut`, NaN-free per
`rule` (`Math.UnaryFreedom.nanFreeCall`; a per-call mode reruns the kernel in strict semantics).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:784-798 @ e74d2436 -/
def halfMirror2 (n : Nat) (statusName : String) (packed : Bool)
    (rule : Amdgpu.Math.UnaryFreedom)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Amdgpu.Fp.BinaryResult n)) (fmt : ElemFormat := .f16) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let r ← kernel f.flags exec inst d a b
  let free := rule.nanFreeCall f.flags fun _ =>
    kernel (Amdgpu.Math.unaryStrictFlags f.flags) exec inst d a b matches .error _
  return halfOut free (halfWritten packed inst) statusName status r fmt

/-- A three-source 16-bit entry on `n` lanes (`d`, `a`, `b`, `c` and the status word): as
`halfMirror2`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:204-213 @ e74d2436 -/
def halfMirror3 (n : Nat) (statusName : String) (packed : Bool)
    (rule : Amdgpu.Math.UnaryFreedom)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Amdgpu.Fp.BinaryResult n)) (fmt : ElemFormat := .f16) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let c ← f.vgpr "c" n
  let r ← kernel f.flags exec inst d a b c
  let free := rule.nanFreeCall f.flags fun _ =>
    kernel (Amdgpu.Math.unaryStrictFlags f.flags) exec inst d a b c matches .error _
  return halfOut free (halfWritten packed inst) statusName status r fmt

/-- An FP16 FMAMK/FMAAK entry on `n` lanes (`d`, `a`, `b`, the 16-bit `literal` and the status
word): as `halfMirror2`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:245-272 @ e74d2436 -/
def halfMirrorLiteral (n : Nat) (statusName : String) (rule : Amdgpu.Math.UnaryFreedom)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → BitVec 16 →
      Except RjError (Amdgpu.Fp.BinaryResult n)) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let literal ← f.word "literal" 16
  let r ← kernel f.flags exec inst d a b literal
  let free := rule.nanFreeCall f.flags fun _ =>
    kernel (Amdgpu.Math.unaryStrictFlags f.flags) exec inst d a b literal matches .error _
  return halfOut free (halfWritten false inst) statusName status r

/-- A packed FP32 entry on `n` lanes: `d`, `a`, `b` (and `c` when `three`) are two VGPRs; run
`kernel` (a two-source kernel gets `d` as its unused C), then return `d` as FP32 elements with
both elements of active lanes free when the call is NaN-free per `rule` (no per-call modes), and
the unchanged status word (packed FP32 entries never write it).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:141-166 @ e74d2436 -/
def f32PairMirror (n : Nat) (statusName : String) (three : Bool)
    (rule : Amdgpu.Math.UnaryFreedom)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vector (Vgpr n) 2 → Vector (Vgpr n) 2 →
      Vector (Vgpr n) 2 → Vector (Vgpr n) 2 → Except RjError (Vector (Vgpr n) 2)) :
    Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgprs "d" n 2
  let a ← f.vgprs "a" n 2
  let b ← f.vgprs "b" n 2
  let c ← if three then f.vgprs "c" n 2 else pure d
  let r ← kernel f.flags exec inst d a b c
  let fr : Freedom n := if rule.nanFreeCall f.flags (fun _ => false) then
      Freedom.written exec fun _ => true
    else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨.f32, 2⟩, rep := r, free := fr }
  return ⟨n, [.vgprs out, .status statusName status]⟩

end FpHalf

open FpHalf

'''


OPS = {'add': '.add', 'sub': '.sub', 'subrev': '.subrev', 'mul': '.mul', 'min_num': '.minNum',
       'max_num': '.maxNum', 'minimum': '.minimum', 'maximum': '.maximum', 'min': '.minLegacy',
       'max': '.maxLegacy'}


def target(suffix, status):
    if suffix == '':
        return 'gfx11' if status == 'trapsts' else 'gfx12'
    return suffix


def binary_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_(pk_)?([a-z_]+?)_f16_w(32|64)(?:_(gfx\w+))?', name)
    pk, op, wave, suffix = bool(m.group(1)), m.group(2), m.group(3), m.group(4) or ''
    w64 = wave == '64'
    W = 'Wave64' if w64 else ''
    lop = OPS[op]
    packed = 'true' if pk else 'false'
    arith = op in ('add', 'sub', 'subrev', 'mul')
    legacy = op in ('min', 'max')
    status = info['status']
    if suffix in ('', 'gfx12') and arith and not pk:
        rd = 'rdna3 := true, ' if suffix == '' else ''
        k = f'Fp.Half.halfStrictEntry{W} {{ op := {lop}, {rd}exactCapable := true }} false'
        what = 'strict prologue, then `half_binary` (exact stages in the exact modes)'
    elif suffix in ('', 'gfx12') and arith and pk:
        rd = 'rdna3 := true, ' if suffix == '' else ''
        k = (f'Fp.Half.halfPackedLooseEntry{W} '
             f'{{ op := {lop}, packed := true, {rd}exactCapable := true }}')
        what = 'Compatibility resolves to loose, then packed `half_binary`'
    elif suffix == '' and not legacy:
        if pk:
            k = (f'Fp.Half.halfStrictEntry{W} '
                 f'{{ op := {lop}, packed := true, exactCapable := true }} false')
        else:
            k = f'Fp.Half.halfStrictEntry{W} {{ op := {lop} }} false'
        what = 'strict prologue, then the exact selection'
    elif suffix in ('', 'gfx942', 'gfx950') and legacy:
        lop = lop + ('Cdna' if suffix == 'gfx942' else '')
        if pk:
            k = (f'Fp.Half.halfStrictEntry{W} '
                 f'{{ op := {lop}, packed := true, rdna3 := true, exactCapable := true }} false')
            what = 'strict prologue, then the exact legacy selection'
        else:
            k = f'Fp.Half.halfStrictEntry{W} {{ op := {lop}, rdna3 := true }} true'
            what = 'strict prologue, then the exact legacy selection with F16 SDWA output'
        if suffix == 'gfx950':
            what += ' (forwards to the unsuffixed entry)'
    elif suffix == 'gfx1250' and op in ('minimum', 'maximum') and pk:
        k = f'Fp.Half.pkSelectionGfx1250{W} {lop}'
        what = '`cdna_packed_selection` around the packed strict entry'
    elif suffix in ('gfx908', 'gfx942') and arith:
        report = 'true' if (suffix == 'gfx942' and not pk) else 'false'
        k = f'Fp.Half.cdnaBinary{W} {lop} {packed} true {report}'
        what = '`cdna_binary` (no exact model; Compatibility runs the inherited stages' + \
            (', with gfx942 causes)' if report == 'true' else ')')
    elif suffix == 'gfx1250' and op == 'mul':
        k = f'Fp.Half.cdnaBinary{W} {lop} {packed} false false'
        what = '`cdna_binary` (no exact model; Compatibility runs the inherited stages)'
    elif suffix in ('gfx1250', 'gfx10') and arith:
        rd = 'true' if suffix == 'gfx10' else 'false'
        k = f'Fp.Half.looseOnlyBinary{W} {lop} {rd}'
        what = '`loose_only_binary`'
    elif suffix in ('gfx1010', 'gfx1030'):
        g = 'true' if suffix == 'gfx1010' else 'false'
        k = (f'Fp.Half.gfx10BinaryWave64 {lop} {g}' if w64 else
             f'Fp.Half.gfx10BinaryPolicy {lop} {g}')
        what = '`gfx10_binary_policy` (inherited Compatibility causes)'
    elif suffix == 'gfx950' and arith:
        k = f'Fp.Half.gfx950Binary{W} {lop} {packed}'
        what = '`gfx950_binary`'
    else:
        raise GenError('unmapped ' + name)
    return k, what, pk


def suffix_of(name):
    return re.search(r'_w(?:32|64)(?:_(gfx\w+))?$', name).group(1) or ''


def fma_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_(fma|fmac|fmamk|fmaak)_f16_w(32|64)(?:_(gfx\w+))?', name)
    form, w64, suffix = m.group(1), m.group(2) == '64', m.group(3) or ''
    W = 'Wave64' if w64 else ''
    rd = 'true' if suffix == '' else 'false'
    if form == 'fma':
        return f'Fp.HalfFma.halfFmaEntry{W} {rd}', 'halfMirror3', \
            'resolve Compatibility to strict, then `run` (DPP routes A)'
    if form == 'fmac':
        return f'Fp.HalfFma.halfFmacEntry{W} {rd}', 'halfMirror2', \
            'resolve Compatibility to strict, FMAC validation, then `run` with C = D'
    mul = 'true' if form == 'fmamk' else 'false'
    what = 'A*K+B' if form == 'fmamk' else 'A*B+K'
    return f'Fp.HalfFma.halfFmaLiteralEntry{W} {mul} {rd}', 'halfMirrorLiteral', \
        f'resolve Compatibility to strict, no DPP, then `run` on `{what}`'


def mad_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_mad(?:_legacy)?_f16_w(32|64)(?:_(gfx\w+))?', name)
    w64, suffix = m.group(1) == '64', m.group(2) or ''
    W = 'Wave64' if w64 else ''
    if suffix == 'gfx950':
        return f'Fp.HalfFma.halfMadGfx950{W}', 'halfMirror3', \
            '`run_gfx950` (two separately rounded FP16 steps in the exact modes or with a guest ' \
            'rounding)'
    if suffix == 'gfx90a':
        return f'Fp.HalfFma.halfMad{W} true', 'halfMirror3', \
            '`run<true>` (two separately rounded FP16 steps in Compatibility)'
    return f'Fp.HalfFma.halfMad{W} false', 'halfMirror3', '`run` (rounded FP32 intermediate)'


def packed_fma_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_pk_(fma|fmac)_f16_w(32|64)(?:_(gfx\w+))?', name)
    form, w64, suffix = m.group(1), m.group(2) == '64', m.group(3) or ''
    W = 'Wave64' if w64 else ''
    if form == 'fmac' and suffix == 'gfx950':
        return f'Fp.HalfFma.pkFmacGfx950{W}', 'halfMirror2', \
            'CDNA FMAC; a requested strict mode refuses SDWA'
    if form == 'fmac' and suffix == 'gfx942':
        p = '{ rdna3 := true, accumulate := true, cdna := true }'
        return f'Fp.HalfFma.packedFmacEntry{W} {p} true', 'halfMirror2', \
            'CDNA FMAC; a requested strict mode is refused'
    rd = 'false' if suffix == 'gfx12' else 'true'
    if form == 'fmac':
        p = f'{{ rdna3 := {rd}, accumulate := true }}'
        return f'Fp.HalfFma.packedFmacEntry{W} {p} false', 'halfMirror2', \
            'resolve Compatibility to strict, then packed `run` with C = D'
    p = f'{{ rdna3 := {rd} }}'
    what = 'resolve Compatibility to strict, then packed `run`'
    if suffix == 'gfx950':
        what += ' (forwards to the unsuffixed entry)'
    return f'Fp.HalfFma.packedFmaEntry{W} {p} false', 'halfMirror3', what


def bf16_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_pk_(fma|add|mul|min_num|max_num)_bf16_w32', name)
    op = {'fma': '.fma', 'add': '.add', 'mul': '.mul', 'min_num': '.min',
          'max_num': '.max'}[m.group(1)]
    if m.group(1) == 'fma':
        return f'Fp.Packed.packedBf16 {op}', 'halfMirror3', 'packed BF16 `run<Fma>`'
    return f'Fp.Packed.packedBf16Binary {op}', 'halfMirror2', 'packed BF16 `run`'


def f32_kernel(name, info):
    m = re.fullmatch(r'rj_arith_v_pk_(fma|add|mul)_f32_w(32|64)_(gfx\w+)', name)
    op, w64, suffix = m.group(1), m.group(2) == '64', m.group(3)
    W = 'Wave64' if w64 else ''
    old = 'false' if suffix == 'gfx1250' else 'true'
    g950 = 'true' if suffix == 'gfx950' else 'false'
    return f'Fp.Packed.packedF32{W} .{op} {old} {g950}', op == 'fma', '`packed_arithmetic`'


def mnemonic(info):
    return info['mnemonic'].upper()


def kernel_lines(k):
    line = f'    ({k})'
    if len(line) <= 100:
        return line
    head, rest = k.split(' ', 1)
    return f'    ({head}\n      {rest})'


def emit(name, info):
    fmt = ''
    f = info['file']
    if f == 'half_binary.cpp':
        k, what, pk = binary_kernel(name, info)
        builder = 'halfMirror2'
    elif f == 'half_fma.cpp':
        k, builder, what = fma_kernel(name, info)
        pk = False
    elif f == 'half_mad.cpp':
        k, builder, what = mad_kernel(name, info)
        pk = False
    elif f == 'packed_fma.cpp':
        k, builder, what = packed_fma_kernel(name, info)
        pk = True
    elif f == 'packed_bf16.cpp':
        k, builder, what = bf16_kernel(name, info)
        pk = True
        fmt = ' (fmt := .bf16)'
    elif f == 'packed_f32.cpp':
        k, three, what = f32_kernel(name, info)
        builder = 'f32PairMirror'
        pk = True
    else:
        raise GenError('unexpected file ' + f)
    wave = info['wave']
    status = info['status']
    tgt = 'gfx1250' if f == 'packed_bf16.cpp' else \
        target(re.search(r'_w(?:32|64)(?:_(gfx\w+))?$', name).group(1) or '', status)
    s, e = info['span']
    loose = [0] + [m for m in (1, 7) if info[f'mode{m}'] == 'loose']
    rules = [('loose in mode ' if len(loose) == 1 else 'loose in modes ') +
             ', '.join(map(str, loose))]
    if info['mode1'] == 'perCall':
        rules.append('per call in mode 1')
    free = '; NaN-free: ' + '; '.join(rules)
    text = textwrap.fill(f'/-- `{mnemonic(info)}`, {tgt}, Wave{wave}: {what}{free}.', 100,
                         break_on_hyphens=False)
    doc = text + f'\nUpstream: {SRC}{info["file"]}:{s}-{e} @ e74d2436 -/'
    rule = f'⟨.{info["mode1"]}, .{info["mode7"]}⟩'
    if builder == 'f32PairMirror':
        if info['mode1'] == 'perCall':
            raise GenError(name + ': packed FP32 mirrors have no per-call modes')
        head = f'  {builder} {wave} "{status}" {"true" if three else "false"} {rule}'
    elif builder == 'halfMirrorLiteral':
        head = f'  {builder} {wave} "{status}" {rule}'
    else:
        head = f'  {builder} {wave} "{status}" {"true" if pk else "false"} {rule}'
    body = f'def {name} : Mirror :=\n' + head + '\n' + kernel_lines(k) + fmt
    return doc + '\n' + body + '\n'


def generate(rj, root):
    entries = load_entries(rj, root)
    order = sorted(entries, key=lambda n: (FILES.index(entries[n]['file']), entries[n]['span'][0]))
    out = [emit(n, entries[n]) for n in order]
    parts = [HEADER, '\n'.join(out)]
    parts.append('\nnamespace FpHalf\n\n'
                 '/-- Every FP16 and packed arithmetic mirror, by upstream name.\n'
                 f'Upstream: {SRC}half_binary.cpp:779-2464 @ e74d2436\n'
                 f'Upstream: {SRC}half_fma.cpp:204-466 @ e74d2436\n'
                 f'Upstream: {SRC}half_mad.cpp:181-274 @ e74d2436\n'
                 f'Upstream: {SRC}packed_fma.cpp:163-390 @ e74d2436\n'
                 f'Upstream: {SRC}packed_bf16.cpp:142-180 @ e74d2436\n'
                 f'Upstream: {SRC}packed_f32.cpp:160-277 @ e74d2436 -/\n'
                 'def registry : List (String × Mirror) := mirrors% [\n')
    parts.append(',\n'.join('    ' + n for n in order) + ']\n\nend FpHalf\n\nend RjArith.Api\n')
    return ''.join(parts), len(order)


def usage(msg):
    print(f'fp_half_mirrors: {msg}', file=sys.stderr)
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
        print(f'fp_half_mirrors: {e!r}', file=sys.stderr)
        sys.exit(2)
    target = os.path.join(root, OUT)
    if check:
        if not os.path.exists(target):
            print(f'fp_half_mirrors: {OUT} is missing', file=sys.stderr)
            sys.exit(1)
        old = open(target).read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), f'a/{OUT}', f'b/{OUT}'))
            print(f'fp_half_mirrors: {OUT} differs from the generator output', file=sys.stderr)
            sys.exit(1)
        print(f'fp_half_mirrors: {OUT} is up to date ({count} mirrors)')
        return
    with open(target, 'w') as f:
        f.write(text)
    print(f'fp_half_mirrors: wrote {count} mirrors to {OUT}')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'fp_half_mirrors: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
