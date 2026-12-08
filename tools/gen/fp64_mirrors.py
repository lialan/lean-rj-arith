#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/Fp64.lean, the 153 FP64 mirrors, from the pinned upstream sources
emulation/rocjitsu/lib/arith/src/fp/fp64.cpp and src/fp/packed_f64_gfx1251.cpp, the prototypes in
include/rj_arith/detail/rj_arith_fp.h and the NaN-freedom modes of inventory/db/semantic_mapping.jsonl.

Every entry definition must have one of the known shapes: the plain prologue
(`resolve_compatibility(flags, X)`, `validate_semantics`, `instruction_flags >> 32`) and a call of
`fp64` or `fp64_wave64` at template arguments; `cdna_unary<Op, true>`; the gfx908 FREXP_MANT/FRACT
prologue; the gfx942/gfx1250 FMAC bodies; `literal_fma64<Multiply>`; the gfx10 FMA `loose_only`
wrapper; `gfx950_trans_f64` of an unsuffixed RCP/RSQ/SQRT entry; `packed<Op>`; or a forward to
another entry. The generator checks the shape, takes the template arguments, the definition's
lines (its `Upstream:` citation) and the C prototype (EXEC width, sources, status operand), and
writes one mirror per entry (an `Fp64.mirror1`/`mirror2`/`mirror3`/`mirrorLiteral` instance at a
kernel of `RjArith.Amdgpu.Fp.F64`), the per-entry `_eq` theorems and the registry. An output is
NaN-free in the modes whose inventory `nan_freedom` is `loose`, and in mode 1 of an entry marked
`per-call` when the same call fails in strict semantics (`Fp64.nanFree`); absent, `none` and
`unknown` are bit-exact. Each mode allows only its values of NAN_FREEDOM (mode 0 `loose`, modes 2
and 3 exact, `per-call` only in mode 1) and the modes must be exactly 0, 1, 2, 3 and 7; anything
else is an error. The pinned short commit comes from inventory/upstream.lock.json.

Usage: fp64_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/Fp64.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository)
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or
upstream errors.
"""
import difflib
import json
import os
import re
import sys
import textwrap

SRC = 'emulation/rocjitsu/lib/arith/src/fp/fp64.cpp'
PACKED_SRC = 'emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp'
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_fp.h'
OUT = os.path.join('RjArith', 'Api', 'Fp64.lean')
ENTRIES = 153

FLAGS = ['rdna3', 'cdna', 'acceptExact', 'nativeMath', 'legacyRound', 'legacyNative']
TEMPLATE_FLAGS = ['Rdna3', 'Cdna', 'AcceptExact', 'NativeMath', 'LegacyRound', 'LegacyNative']
SEM = {'LOOSE': 'semLoose', 'BIT_EXACT_BEST_EFFORT': 'semBestEffort',
       'BIT_EXACT_STRICT': 'semStrict'}
SEM_WORD = {'LOOSE': 'loose', 'BIT_EXACT_BEST_EFFORT': 'best effort', 'BIT_EXACT_STRICT': 'strict'}
MODE = {'0': 'semLoose', '1': 'semBestEffort', '2': 'semStrict', '3': 'semStrictWithFpStatus',
        '7': 'semCompatibility'}
SOURCES = {'Add': 2, 'Mul': 2, 'Fma': 3, 'MinLegacyCdna': 2, 'MaxLegacyCdna': 2, 'MinLegacy': 2,
           'MaxLegacy': 2, 'MinNum': 2, 'MaxNum': 2, 'Minimum': 2, 'Maximum': 2, 'Trunc': 1,
           'Ceil': 1, 'Rndne': 1, 'Floor': 1, 'Fract': 1, 'FrexpMant': 1, 'Sqrt': 1, 'Rcp': 1,
           'Rsq': 1}

# The bodies of the special entries, normalized (`normalize`); {W} is the wave (32 or 64) and
# {WAVE} the template suffix (`` or `_wave64`).
FMAC_GFX942 = ('if (instruction_flags & (ALU_ABS_C | ALU_NEG_C)) { return ERROR_INVALID_FLAGS; } '
               'if (int error = rj_arith_v_fma_f64_w{W}_gfx942(flags, 0, instruction_flags, '
               'nullptr, nullptr, nullptr, nullptr, state)) { return error; } '
               'if (!exec_mask) { return SUCCESS; } '
               'const uint32_t *accumulator[] = {d[0], d[1]}; '
               'flags = resolve_compatibility(flags, SEMANTICS_BIT_EXACT_STRICT); '
               'return fp64{WAVE}<Fp64::Fma, true, true, true>(flags, exec_mask, '
               'uint32_t(instruction_flags), d, a, b, accumulator); }')
FMAC_GFX1250 = ('if (instruction_flags & (ALU_ABS_C | ALU_NEG_C)) { return ERROR_INVALID_FLAGS; } '
                'if (int error = rj_arith_v_fma_f64_w32_gfx12(flags, 0, instruction_flags, '
                'nullptr, nullptr, nullptr, nullptr, state)) { return error; } '
                'if (!exec_mask) { return SUCCESS; } '
                'const uint32_t *accumulator[] = {d[0], d[1]}; '
                'flags = resolve_compatibility(flags, SEMANTICS_BIT_EXACT_BEST_EFFORT); '
                'return fp64<Fp64::Fma, false, true>(flags, exec_mask, uint32_t(instruction_flags), '
                'd, a, b, accumulator); }')
FMA_GFX10 = ('const uint64_t numeric_flags = flags; if (int error = loose_only(flags, '
             '/*status_operand=*/true)) { return error; } return rj_arith_v_fma_f64_w{W}('
             'numeric_flags, exec_mask, instruction_flags, d, a, b, c, trapsts); }')

# Everything before the per-entry mirrors. @...@ markers are filled in by generate().
HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.PackedF64

/-!
# FP64 mirrors

Entry-point mirrors of `src/fp/fp64.cpp` and `src/fp/packed_f64_gfx1251.cpp` (declared in
`rj_arith_fp.h`): FP64 ADD, MUL, FMA, FMAC, FMAMK/FMAAK, TRUNC/CEIL/RNDNE/FLOOR, FRACT,
FREXP_MANT, SQRT/RCP/RSQ and the MIN/MAX selections for gfx908, gfx10, gfx11, gfx12, gfx942,
gfx950 and gfx1250, Wave32 and Wave64, and the gfx1251 packed FP64 ADD/MUL/FMA/MIN_NUM/MAX_NUM.
The kernels are in `RjArith.Amdgpu.Fp.F64`; every mirror is an `Fp64.mirror1`, `mirror2`,
`mirror3` or `mirrorLiteral` instance at its kernel (`_eq` theorems below).

Every mirror returns `d` (binary64: one element per lane in two VGPRs, two in four for the
packed entries) and its status word (`trapsts`, `excp_flag_user` or `state`), which no FP64 entry
writes. The written lanes of `d` are NaN-free on the calls the inventory makes NaN-free
(`inventory/db/semantic_mapping.jsonl`, docs/SPEC.md §3): every call of a mode marked
`nan_freedom: loose` (mode 0 always, mode 1 where strict rejects every call, mode 7 where
Compatibility resolves to the loose model), and the best-effort calls of an entry whose mode 1 is
`per-call` that fail when rerun in strict semantics (`Fp64.nanFree`; for the gfx950 RCP/RSQ/SQRT
entries exactly the calls with an active OMOD, `Fp.F64.gfx950Trans_strict_fails`); every other
call is bit-exact.

Generated by `tools/gen/fp64_mirrors.py` from the pinned sources and the inventory; regenerate
instead of editing (`--check` compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace Fp64

/-- Whether a call with `flags` is NaN-free: its semantics mode is in `free`, or it is best effort,
the entry's mode 1 is `perCall` and `run` (the same call at other flags) fails at
`Fp.F64.strictFlags flags` (`&&` evaluates the rerun only then).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:16-27 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def nanFree {α : Type} (free : List (BitVec 64)) (perCall : Bool) (flags : BitVec 64)
    (run : BitVec 64 → Except RjError α) : Bool :=
  free.contains (flags &&& semanticsMask) ||
    (perCall && flags &&& semanticsMask == semBestEffort &&
      Fp.F64.fails (run (Fp.F64.strictFlags flags)))

/-- The result of an FP64 entry: `d` as binary64 elements in `r` VGPRs, the written lanes free on a
NaN-free call (`nanFree`), and the status word `old`, unchanged.
Upstream: @SRC@:357-364 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def out {n r : Nat} (nanFree : Bool) (exec : BitVec n) (status : String) (old : BitVec 32)
    (d : Vector (Vgpr n) r) : MirrorOut :=
  let fr : Freedom n := if nanFree then Freedom.written exec fun _ => true else Freedom.exact
  ⟨n, [.vgprs { name := "d", layout := ⟨.f64, r⟩, rep := d, free := fr }, .status status old]⟩

/-- An entry with the source `a` (`r` VGPRs per operand, `w` lanes): read the status word, EXEC,
the instruction flags, `d` and `a`, run `kernel` (flags, instruction flags, EXEC, `d`, `a`), return
`out`; the strict rerun of `nanFree` is `kernel` on the same operands.
Upstream: @HEADER_SRC@:@P1@ @ @SHA@ -/
def mirror1 {w r : Nat} (status : String) (free : List (BitVec 64))
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Except RjError (Vector (Vgpr w) r)) (perCall : Bool := false) : Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec w
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" w r
  let a ← f.vgprs "a" w r
  let res ← kernel f.flags inst exec d a
  let nanFreeCall := nanFree free perCall f.flags fun flags => kernel flags inst exec d a
  return out nanFreeCall exec status old res

/-- An entry with the sources `a` and `b` (also FMAC, whose `d` is the accumulator).
Upstream: @HEADER_SRC@:@P2@ @ @SHA@ -/
def mirror2 {w r : Nat} (status : String) (free : List (BitVec 64))
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Vector (Vgpr w) r → Except RjError (Vector (Vgpr w) r)) (perCall : Bool := false) :
    Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec w
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" w r
  let a ← f.vgprs "a" w r
  let b ← f.vgprs "b" w r
  let res ← kernel f.flags inst exec d a b
  let nanFreeCall := nanFree free perCall f.flags fun flags => kernel flags inst exec d a b
  return out nanFreeCall exec status old res

/-- An entry with the sources `a`, `b` and `c`.
Upstream: @HEADER_SRC@:@P3@ @ @SHA@ -/
def mirror3 {w r : Nat} (status : String) (free : List (BitVec 64))
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Vector (Vgpr w) r → Vector (Vgpr w) r → Except RjError (Vector (Vgpr w) r))
    (perCall : Bool := false) : Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec w
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" w r
  let a ← f.vgprs "a" w r
  let b ← f.vgprs "b" w r
  let c ← f.vgprs "c" w r
  let res ← kernel f.flags inst exec d a b c
  let nanFreeCall := nanFree free perCall f.flags fun flags => kernel flags inst exec d a b c
  return out nanFreeCall exec status old res

/-- A Wave32 entry with the sources `a` and `b` and the 64-bit `literal`.
Upstream: @HEADER_SRC@:@PL@ @ @SHA@ -/
def mirrorLiteral (status : String) (free : List (BitVec 64))
    (kernel : BitVec 64 → BitVec 64 → BitVec 32 → Vector (Vgpr 32) 2 → Vector (Vgpr 32) 2 →
      Vector (Vgpr 32) 2 → BitVec 64 → Except RjError (Vector (Vgpr 32) 2))
    (perCall : Bool := false) : Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 32 2
  let a ← f.vgprs "a" 32 2
  let b ← f.vgprs "b" 32 2
  let literal ← f.word "literal" 64
  let res ← kernel f.flags inst exec d a b literal
  let nanFreeCall := nanFree free perCall f.flags fun flags => kernel flags inst exec d a b literal
  return out nanFreeCall exec status old res

/-! On complete frames each builder is its kernel followed by `out` (the strict rerun of
`nanFree` on the same operands). -/

theorem mirror1_eq {w r : Nat} (status : String) (free : List (BitVec 64)) (perCall : Bool)
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Except RjError (Vector (Vgpr w) r))
    (flags inst : BitVec 64) (exec : BitVec w) (d a : Vector (Vgpr w) r) (old : BitVec 32)
    (hd : (status == "d") = false) (ha : (status == "a") = false) :
    mirror1 status free kernel perCall (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), (status, .ofWord old)]) =
      out (nanFree free perCall flags fun flags => kernel flags inst exec d a) exec status
        old <$> kernel flags inst exec d a := by
  frame_simp [mirror1, hd, ha]

theorem mirror2_eq {w r : Nat} (status : String) (free : List (BitVec 64)) (perCall : Bool)
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Vector (Vgpr w) r → Except RjError (Vector (Vgpr w) r))
    (flags inst : BitVec 64) (exec : BitVec w) (d a b : Vector (Vgpr w) r) (old : BitVec 32)
    (hd : (status == "d") = false) (ha : (status == "a") = false)
    (hb : (status == "b") = false) :
    mirror2 status free kernel perCall (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), (status, .ofWord old)]) =
      out (nanFree free perCall flags fun flags => kernel flags inst exec d a b) exec status
        old <$> kernel flags inst exec d a b := by
  frame_simp [mirror2, hd, ha, hb]

theorem mirror3_eq {w r : Nat} (status : String) (free : List (BitVec 64)) (perCall : Bool)
    (kernel : BitVec 64 → BitVec 64 → BitVec w → Vector (Vgpr w) r → Vector (Vgpr w) r →
      Vector (Vgpr w) r → Vector (Vgpr w) r → Except RjError (Vector (Vgpr w) r))
    (flags inst : BitVec 64) (exec : BitVec w) (d a b c : Vector (Vgpr w) r) (old : BitVec 32)
    (hd : (status == "d") = false) (ha : (status == "a") = false)
    (hb : (status == "b") = false) (hc : (status == "c") = false) :
    mirror3 status free kernel perCall (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        (status, .ofWord old)]) =
      out (nanFree free perCall flags fun flags => kernel flags inst exec d a b c) exec status
        old <$> kernel flags inst exec d a b c := by
  frame_simp [mirror3, hd, ha, hb, hc]

theorem mirrorLiteral_eq (status : String) (free : List (BitVec 64)) (perCall : Bool)
    (kernel : BitVec 64 → BitVec 64 → BitVec 32 → Vector (Vgpr 32) 2 → Vector (Vgpr 32) 2 →
      Vector (Vgpr 32) 2 → BitVec 64 → Except RjError (Vector (Vgpr 32) 2))
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vector (Vgpr 32) 2) (literal : BitVec 64)
    (old : BitVec 32) (hd : (status == "d") = false) (ha : (status == "a") = false)
    (hb : (status == "b") = false) (hl : (status == "literal") = false) :
    mirrorLiteral status free kernel perCall (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("literal", .ofWord literal),
        (status, .ofWord old)]) =
      out (nanFree free perCall flags fun flags => kernel flags inst exec d a b literal) exec status
        old <$> kernel flags inst exec d a b literal := by
  frame_simp [mirrorLiteral, hd, ha, hb, hl]

end Fp64
'''


def fail(msg):
    print(f'fp64_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def read_lines(path):
    try:
        with open(path) as f:
            return f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')


def normalize(lines):
    """The definition without its signature, comments dropped, namespaces and the RJ_ARITH_
    prefix removed, whitespace collapsed."""
    out = [re.sub(r'//.*', '', x).strip() for x in lines]
    body = ' '.join(x for x in out if x)
    body = body.replace('rocjitsu::arith::', '').replace('RJ_ARITH_', '')
    body = re.sub(r'\s+', ' ', body).replace('( ', '(')
    return re.sub(r'^int \w+\([^)]*\) \{ ', '', body)


def helper_lines(path, name):
    """(first, last) of the helper template `name` (from its `template` line)."""
    lines = read_lines(path)
    for i, line in enumerate(lines):
        if re.match(r'int ' + re.escape(name) + r'\(', line):
            first = i if i > 0 and lines[i - 1].startswith('template') else i + 1
            j = i
            while j < len(lines) and lines[j] != '}':
                j += 1
            return first, j + 1
    fail(f'no helper {name} in {path}')


def definitions(path):
    """(name, first line, last line, normalized body) per entry definition."""
    lines = read_lines(path)
    out = []
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: no closing brace after {path}:{i + 1}')
        out.append((m.group(1), i + 1, j + 1, normalize(lines[i:j + 1])))
    return out


def prototypes(rj):
    """name -> (first line, last line, [(type, parameter)]) from rj_arith_fp.h."""
    path = os.path.join(rj, 'lib', 'arith', 'include', 'rj_arith', 'detail', 'rj_arith_fp.h')
    lines = read_lines(path)
    text = '\n'.join(lines)
    out = {}
    for m in re.finditer(r'int\s+(rj_arith_\w+)\s*\(([^)]*)\)\s*;', text):
        first = text.count('\n', 0, m.start()) + 1
        last = text.count('\n', 0, m.end()) + 1
        params = []
        for p in m.group(2).split(','):
            p = re.sub(r'\s+', ' ', p.replace('[[maybe_unused]]', '')).strip()
            pm = re.fullmatch(r'(.*?)[ *]*(\w+)', p)
            params.append((pm.group(1).strip(), pm.group(2)))
        out[m.group(1)] = (first, last, params)
    return out


def cfg_of(args):
    """Template bools (after Op) -> Lean `Cfg` literal and the template's flag names."""
    vals = [a.strip() == 'true' for a in args.split(',') if a.strip()] if args else []
    if len(vals) > len(FLAGS):
        fail(f'too many template arguments: {args}')
    on = [FLAGS[i] for i, v in enumerate(vals) if v]
    names = [TEMPLATE_FLAGS[i] for i, v in enumerate(vals) if v]
    lit = '{}' if not on else '{ ' + ', '.join(f'{x} := true' for x in on) + ' }'
    return lit, names


def lean_op(op):
    if op not in SOURCES:
        fail(f'unknown FP64 operation {op}')
    return '.' + op[0].lower() + op[1:]


def classify(name, body, defs):
    """(builder, kernel expression, description, extra citations) of one entry."""
    wave = re.search(r'_w(32|64)', name).group(1)
    w64 = 'Wave64' if wave == '64' else ''
    m = re.fullmatch(
        r'flags = resolve_compatibility\(flags, SEMANTICS_(LOOSE|BIT_EXACT_STRICT|'
        r'BIT_EXACT_BEST_EFFORT)\); if \(int error = validate_semantics\(flags\)\) \{ return '
        r'error; \} if \(instruction_flags >> 32\) \{ return ERROR_INVALID_FLAGS; \} return '
        r'(fp64|fp64_wave64)<Fp64::(\w+)((?:, (?:true|false))*)>\(flags, exec_mask, '
        r'(?:uint32_t\()?instruction_flags\)?, d, a, (b|nullptr), (c|nullptr)\); \}', body)
    if m:
        sem, tmpl, op, args, b, c = m.groups()
        if (tmpl == 'fp64_wave64') != (wave == '64'):
            fail(f'{name}: {tmpl} disagrees with the wave')
        n = SOURCES[op]
        if (b == 'b') != (n >= 2) or (c == 'c') != (n == 3):
            fail(f'{name}: sources disagree with {op}')
        lit, names = cfg_of(args.lstrip(', '))
        kernel = f'Fp.F64.entry{n if n < 3 else ""}{w64} {SEM[sem]} {lean_op(op)} {lit}'
        tparams = ', '.join([op] + names)
        desc = f'resolve Compatibility to {SEM_WORD[sem]}, then `{tmpl}<{tparams}>`'
        return f'mirror{n}', kernel, desc, []
    m = re.fullmatch(r'return cdna_unary<Fp64::(\w+), true>\(flags, exec_mask, instruction_flags, '
                     r'd, a\); \}', body)
    if m:
        op = m.group(1)
        return ('mirror1', f'Fp.F64.cdnaUnary{w64} {lean_op(op)}',
                f'`cdna_unary<{op}, true>` (strict resolution, `fp64<{op}, Rdna3, Cdna, '
                'AcceptExact>`)', [])
    m = re.fullmatch(
        r'flags = resolve_compatibility\(flags, SEMANTICS_LOOSE\); if \(int error = '
        r'validate_semantics\(flags\)\) \{ return error; \} if \(mode >> 32\) \{ return '
        r'ERROR_INVALID_FLAGS; \} if \(\(flags & SEMANTICS_MASK\) == SEMANTICS_BIT_EXACT_STRICT '
        r'\|\| \(flags & SEMANTICS_MASK\) == SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS\) \{ '
        r'return ERROR_UNSUPPORTED_SEMANTICS; \} return (fp64|fp64_wave64)<Fp64::(\w+), true, '
        r'false, false, false, true>\(flags, exec_mask, uint32_t\(mode\), d, a, nullptr, '
        r'nullptr\); \}', body)
    if m:
        tmpl, op = m.groups()
        if (tmpl == 'fp64_wave64') != (wave == '64'):
            fail(f'{name}: {tmpl} disagrees with the wave')
        return ('mirror1', f'Fp.F64.gfx908Unary{w64} {lean_op(op)}',
                f'loose resolution, both strict modes rejected, then `{tmpl}<{op}, Rdna3, '
                'LegacyRound>`', [])
    if body == FMAC_GFX942.replace('{W}', wave).replace('{WAVE}', '_wave64' if w64 else ''):
        return ('mirror2', f'Fp.F64.fmacGfx942{w64}',
                '`D = A * B + D`: ABS_C/NEG_C rejected, validation through the gfx942 FMA entry, '
                'then strict resolution and `fp64<Fma, Rdna3, Cdna, AcceptExact>` with the old D '
                'as the accumulator', [])
    if wave == '32' and body == FMAC_GFX1250:
        return ('mirror2', 'Fp.F64.fmacGfx1250',
                '`D = A * B + D`: ABS_C/NEG_C rejected, validation through the gfx12 FMA entry, '
                'then best-effort resolution and `fp64<Fma, Cdna>` with the old D as the '
                'accumulator', [])
    m = re.fullmatch(r'return literal_fma64<(true|false)>\(flags, exec_mask, instruction_flags, '
                     r'd, a, b, literal, state\); \}', body)
    if m and wave == '32':
        mult = m.group(1)
        form = '`D = A * K + B`' if mult == 'true' else '`D = A * B + K`'
        return ('mirrorLiteral', f'Fp.F64.literalFma {mult}',
                f'{form} (`literal_fma64<{mult}>`: any instruction flag rejected, the gfx1250 '
                'FMA entry with the literal `K` in every lane)', [])
    if body == FMA_GFX10.replace('{W}', wave):
        target = f'rj_arith_v_fma_f64_w{wave}'
        return ('mirror3', f'Fp.F64.fmaGfx10{w64}',
                f'`loose_only` on the flags, then the gfx11 entry `{target}` on the original '
                'flags', [target])
    m = re.fullmatch(r'return gfx950_trans_f64\((rj_arith_v_(rcp|rsq|sqrt)_f64_w(32|64)), flags, '
                     r'exec_mask, instruction_flags, d, a, trapsts\); \}', body)
    if m:
        target, op, twave = m.groups()
        if twave != wave:
            fail(f'{name}: forwards to the other wave')
        cop = op.capitalize()
        return ('mirror1', f'Fp.F64.gfx950Trans{w64} {lean_op(cop)}',
                f'`gfx950_trans_f64` (an active OMOD is unsupported in strict and loose in best '
                f'effort), then the gfx11 entry `{target}`', [target, 'gfx950_trans_f64'])
    m = re.fullmatch(r'return packed<Fp64::(\w+)>\(flags, exec_mask, instruction_flags, d, a, b, '
                     r'(c|nullptr)\); \}', body)
    if m:
        op, c = m.groups()
        if (c == 'c') != (op == 'Fma'):
            fail(f'{name}: sources disagree with {op}')
        if op == 'Fma':
            return 'mirror3', f'Fp.F64.packed {lean_op(op)}', f'`packed<{op}>`', []
        return 'mirror2', f'Fp.F64.packed2 {lean_op(op)}', f'`packed<{op}>`', []
    m = re.fullmatch(r'return (rj_arith_v_\w+)\(flags, exec_mask, instruction_flags, d, a(?:, b)?'
                     r'(?:, c)?, (?:trapsts|state|excp_flag_user)\); \}', body)
    if m:
        target = m.group(1)
        if target not in defs:
            fail(f'{name}: forwards to unknown {target}')
        builder, kernel, desc, extra = defs[target]
        return builder, kernel, f'the entry `{target}`: {desc}', [target] + extra
    fail(f'{name}: unexpected definition: {body[:200]}')


# The `nan_freedom` values each mode may have (None: absent; `none` and `unknown` are exact).
NAN_FREEDOM = {'0': ('loose',), '1': ('loose', 'per-call', 'none', 'unknown', None),
               '2': ('none', None), '3': ('none', None),
               '7': ('loose', 'none', 'unknown', None)}


def row_freedom(modes):
    """(modes whose nan_freedom is loose, whether mode 1 is per-call) of an inventory row's
    `modes`, or the reason it is unsupported."""
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        return (f'inventory modes {sorted(modes) if isinstance(modes, dict) else modes!r}, '
                f'expected {", ".join(sorted(NAN_FREEDOM))}')
    for k, allowed in NAN_FREEDOM.items():
        value = modes[k].get('nan_freedom') if isinstance(modes[k], dict) else modes[k]
        if not isinstance(modes[k], dict) or value not in allowed:
            return (f'mode {k} nan_freedom {value!r} (expected one of '
                    f'{", ".join(str(a) for a in allowed)})')
    loose = [k for k in NAN_FREEDOM if modes[k].get('nan_freedom') == 'loose']
    return loose, modes['1'].get('nan_freedom') == 'per-call'


def nan_freedom(repo):
    """entry -> (modes whose nan_freedom is loose, whether mode 1 is per-call), or the reason it
    is unsupported (`row_freedom`), from inventory/db/semantic_mapping.jsonl."""
    path = os.path.join(repo, 'inventory', 'db', 'semantic_mapping.jsonl')
    try:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        return {r['entry']: row_freedom(r['modes']) for r in rows}
    except (OSError, KeyError, ValueError, AttributeError, TypeError) as e:
        fail(f'cannot read the NaN-freedom modes from {path}: {type(e).__name__}: {e}')


def parse(rj, repo):
    protos = prototypes(rj)
    entries = []
    for path, src in ((os.path.join(rj, 'lib', 'arith', 'src', 'fp', 'fp64.cpp'), SRC),
                      (os.path.join(rj, 'lib', 'arith', 'src', 'fp', 'packed_f64_gfx1251.cpp'),
                       PACKED_SRC)):
        for name, s, e, body in definitions(path):
            entries.append((name, src, s, e, body))
    if len(entries) != ENTRIES:
        fail(f'expected {ENTRIES} entry points, found {len(entries)}')
    lines = {name: (src, s, e) for name, src, s, e, _ in entries}
    special = {'gfx950_trans_f64': (SRC,) + helper_lines(
        os.path.join(rj, 'lib', 'arith', 'src', 'fp', 'fp64.cpp'), 'gfx950_trans_f64')}
    free = nan_freedom(repo)
    defs, out = {}, []
    pending = list(entries)
    # Forwards refer to entries defined anywhere in the file; resolve them after their targets.
    while pending:
        progress, rest = False, []
        for name, src, s, e, body in pending:
            fwd = re.fullmatch(r'return (rj_arith_v_\w+)\(flags, exec_mask, instruction_flags, '
                               r'd, a.*', body)
            if fwd and fwd.group(1) not in defs:
                rest.append((name, src, s, e, body))
                continue
            defs[name] = classify(name, body, defs)
            progress = True
        if not progress:
            fail('cyclic forwards: ' + ', '.join(x[0] for x in rest))
        pending = rest
    for name, src, s, e, _ in entries:
        if name not in protos:
            fail(f'{name}: no prototype in {HEADER_SRC}')
        params = protos[name][2]
        names = [p for _, p in params]
        status = names[-1]
        if status not in ('trapsts', 'excp_flag_user', 'state'):
            fail(f'{name}: unexpected status operand {status}')
        exec_type = dict((p, t) for t, p in params)['exec_mask']
        wave = re.search(r'_w(32|64)', name).group(1)
        if exec_type != {'32': 'uint32_t', '64': 'uint64_t'}[wave]:
            fail(f'{name}: exec_mask {exec_type} disagrees with the wave')
        builder, kernel, desc, extra = defs[name]
        want = {'mirror1': ['a'], 'mirror2': ['a', 'b'], 'mirror3': ['a', 'b', 'c'],
                'mirrorLiteral': ['a', 'b', 'literal']}[builder]
        got = sorted(set(names) - {'flags', 'exec_mask', 'instruction_flags', 'd', status})
        if got != sorted(want):
            fail(f'{name}: operands {got} disagree with {builder}')
        if name not in free:
            fail(f'{name}: not in inventory/db/semantic_mapping.jsonl')
        if isinstance(free[name], str):
            fail(f'{name}: unsupported {free[name]}')
        cites = [(src, s, e)] + [lines[x] if x in lines else special[x] for x in extra]
        out.append((name, wave, status, builder, kernel, desc, free[name], cites))
    return out, protos


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def mnemonic(name):
    m = re.fullmatch(r'rj_arith_(v_\w+?)_w(32|64)(?:_(gfx\w+))?', name)
    return m.group(1).upper(), m.group(3) or 'unsuffixed'


def modes_text(freedom):
    modes, per_call = freedom
    text = 'mode 0' if modes == ['0'] else 'modes ' + ', '.join(modes[:-1]) + ' and ' + modes[-1]
    if per_call:
        text += ', and in mode 1 when the same call fails in strict semantics'
    return text


def builder_call(builder, status, freedom, kernel):
    """The builder instance (without the kernel's line break) of one mirror."""
    modes, per_call = freedom
    free = '[' + ', '.join(MODE[m] for m in modes) + ']'
    return (f'Fp64.{builder} "{status}" {free}', f'({kernel})' +
            (' (perCall := true)' if per_call else ''))


def generate(entries, protos, sha):
    def span(name):
        first, last, _ = protos[name]
        return f'{first}-{last}'
    out = [HEADER.replace('@HEADER_SRC@', HEADER_SRC).replace('@SRC@', SRC)
           .replace('@P1@', span('rj_arith_v_trunc_f64_w32'))
           .replace('@P2@', span('rj_arith_v_add_f64_w32'))
           .replace('@P3@', span('rj_arith_v_fma_f64_w32'))
           .replace('@PL@', span('rj_arith_v_fmamk_f64_w32_gfx1250'))
           .replace('@SHA@', sha)]
    w = out.append
    for name, wave, status, builder, kernel, desc, modes, cites in entries:
        mnem, target = mnemonic(name)
        text = (f'/-- `{mnem}` ({target}), Wave{wave}: {desc}; `{status}` is never written; '
                f'NaN-free in {modes_text(modes)}.')
        out.extend(textwrap.wrap(text, width=100, break_long_words=False,
                                 break_on_hyphens=False))
        for src, s, e in cites:
            w(f'Upstream: {src}:{s}-{e} @ {sha}' + (' -/' if (src, s, e) == cites[-1] else ''))
        head, tail = builder_call(builder, status, modes, kernel)
        w(f'def {name} : Mirror :=')
        w(f'  {head}')
        w(f'    {tail}')
        w('')
    w('/-! Each mirror is its builder instance (combine with `Fp64.mirror1_eq`, `mirror2_eq`,')
    w('`mirror3_eq` and `mirrorLiteral_eq`). -/')
    w('')
    for name, wave, status, builder, kernel, desc, modes, cites in entries:
        head, tail = builder_call(builder, status, modes, kernel)
        w(f'theorem {name}_eq :')
        w(f'    {name} = {head} {tail} := rfl')
    names = [e[0] for e in entries]
    first = min(protos[n][0] for n in names)
    last = max(protos[n][1] for n in names)
    w('')
    w('namespace Fp64')
    w('')
    w(f'/-- The FP64 registry: the {ENTRIES} entry points of `fp64.cpp` and')
    w('`packed_f64_gfx1251.cpp`.')
    w(f'Upstream: {HEADER_SRC}:{first}-{last} @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('  mirrors% [' + ',\n    '.join(', '.join(names[i:i + 2]) for i in range(0, len(names), 2))
      + ']')
    w('')
    w('end Fp64')
    w('')
    w('end RjArith.Api')
    return '\n'.join(out) + '\n'


def main(argv):
    args = argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check = '--check' in args
    if check:
        args.remove('--check')
    if '--root' in args:
        i = args.index('--root')
        if i + 1 >= len(args):
            fail('--root needs a directory')
        repo = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or args[0].startswith('-'):
        print(__doc__, file=sys.stderr)
        return 2
    entries, protos = parse(args[0], repo)
    text = generate(entries, protos, pinned(repo))
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'fp64_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'fp64_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'fp64_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'fp64_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
