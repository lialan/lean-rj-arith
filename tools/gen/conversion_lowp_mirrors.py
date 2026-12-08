#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/ConversionLowp.lean, the low-precision conversion mirrors, from the pinned
upstream sources emulation/rocjitsu/lib/arith/src/conversion/{fp8_conversion,fp8_narrow,
scaled_narrow,scaled_widen,wide_scaled_narrow,wide_scaled_widen,older_cdna}.cpp.

Each entry point there is an entry prologue (resolve Compatibility to strict and reject reserved
modes, or `loose_only`; none in the scaled files, whose templates validate) and one call of a
`convert`/`convert_wave64` template, sometimes with a policy argument and a `cdna_narrow_mode`
filter. The generator checks that shape on the whole definition (any other statement, such as a
flag or mode rewrite or an early return, is an error; the gfx1250 CLAMP narrowings may split the
call on the policy to set `Gfx12PackedFp8`, which selects the x86-64-v4 kernel only), takes the
template and policy arguments and the definition's lines (its `Upstream:` citation), reads the
operand shapes and NaN freedom from inventory/db/semantic_mapping.jsonl and the instruction-flag
parameter name from inventory/db/entry_points.jsonl (`mode` value parameters are frame operands,
`instruction_flags` the frame's instruction flags), cross-checks them against the templates, and
writes one mirror per entry (a builder of the generated module at those arguments), the per-entry
`_eq` theorems and the registry. The pinned short commit comes from inventory/upstream.lock.json.

Every inventory row needs `modes`, `operands`, `defined_at` (the definition found upstream) and
`declared_at` (inside the registry's declaration ranges), every entry-point row `params` and
`wave`, every `_gfx9` row `public_callees`. The modes must be exactly 0, 1, 2, 3 and 7, each
`nan_freedom` (absent means "none") in the set ALLOWED_FREEDOM allows for the entry's
Compatibility resolution: strict entries are free in mode 0 only, Loose ones (`loose_only`, the
gfx1250 wide forms, the `_gfx9` wrappers) in modes 0, 1 and 7; modes 2 and 3 are never free.

The `_gfx9` entry points of older_cdna.cpp are policy wrappers: `loose_only`, for entries with a
`trapsts` operand the mode-3 call of the target with EXEC 0 and null operands, then the call of the
target with the wrapper's own arguments. The target is the `_gfx942` entry point of the same
instruction (30 entries) or the unsuffixed RDNA one (24); the generator checks that shape in full
and the inventory (callee, NaN freedom Loose in modes 0, 1 and 7, the target's operands and
parameters), requires the target's mirror in RjArith/Api/ConversionBasic.lean, and writes the
mirror as `RjArith.Amdgpu.Conversion.OlderCdna.wrap` of the target's mirror.

Usage: conversion_lowp_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/ConversionLowp.lean instead of writing
           it; print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository); its inventory/ is read
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors (any unexpected exception included).
"""
import difflib
import json
import os
import re
import sys
import textwrap

SRC_DIR = 'emulation/rocjitsu/lib/arith/src/conversion'
FILES = ['fp8_conversion.cpp', 'fp8_narrow.cpp', 'scaled_narrow.cpp', 'scaled_widen.cpp',
         'wide_scaled_narrow.cpp', 'wide_scaled_widen.cpp', 'older_cdna.cpp']
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h'
OUT = os.path.join('RjArith', 'Api', 'ConversionLowp.lean')
BASIC = os.path.join('RjArith', 'Api', 'ConversionBasic.lean')
ENTRIES = 277
# `_gfx9` wrappers per target: the `_gfx942` entry point or the unsuffixed (RDNA) one.
GFX9_TARGETS = {'gfx942': 30, 'unsuffixed': 24}
# Declaration lines (inventory `declared_at`) in HEADER_SRC: the FP8 and scaled entries, then the
# `_gfx9` wrappers; the registry cites both.
DECLARED = {'lowp': (119, 2803), 'gfx9': (2805, 3022)}
WIDTH = 100  # line width of the generated file (citation lines excepted)


def wrap_doc(text):
    """Lines of `text` at most WIDTH wide, broken at spaces."""
    return textwrap.wrap(text, WIDTH, break_long_words=False, break_on_hyphens=False)


def wrap_expr(indent, expr, suffix=''):
    """`expr` (then `suffix`, kept with the last argument) indented by `indent`, broken at spaces
    outside `{ ... }` into lines at most WIDTH wide; continuation lines are indented by 2 more."""
    toks, depth, cur = [], 0, []
    for ch in expr:
        if ch == ' ' and depth == 0:
            toks.append(''.join(cur))
            cur = []
            continue
        depth += {'{': 1, '}': -1}.get(ch, 0)
        cur.append(ch)
    toks.append(''.join(cur))
    if suffix:
        toks[-1] += ' ' + suffix
    lines = [' ' * indent + toks[0]]
    for t in toks[1:]:
        if len(lines[-1]) + 1 + len(t) <= WIDTH:
            lines[-1] += ' ' + t
        else:
            lines.append(' ' * (indent + 2) + t)
    return '\n'.join(lines)

# Everything before the per-entry mirrors. @SHA@ and @SRC_DIR@ are filled in by generate().
HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Conversion.Lowp.Fp8
import RjArith.Amdgpu.Conversion.Lowp.Scaled
import RjArith.Amdgpu.Conversion.Lowp.WideScaled
import RjArith.Amdgpu.Conversion.OlderCdna
import RjArith.Api.ConversionBasic

/-!
# Low-precision conversion mirrors

Entry-point mirrors of the FP8/BF8, scaled and wide scaled conversions (`rj_arith_conversion.h`):
`fp8_conversion.cpp` (FP8/BF8 to FP32/FP16), `fp8_narrow.cpp` (FP32/FP16 to FP8/BF8, nearest even
and stochastic), `scaled_narrow.cpp`/`scaled_widen.cpp` (gfx950 SCALEF32 single and pair forms)
and `wide_scaled_narrow.cpp`/`wide_scaled_widen.cpp` (gfx950 PK32/2XPK16, gfx1250 PK8/PK16), and
the older CDNA (gfx9) wrappers of `older_cdna.cpp`. The kernels are in
`RjArith.Amdgpu.Conversion.Lowp` (`Fp8`, `Scaled`, `WideScaled`); each mirror is one builder below
at the entry's template and policy arguments (`_eq` theorems). Each `_gfx9` mirror is
`RjArith.Amdgpu.Conversion.OlderCdna.wrap` of the basic-conversion mirror it forwards to
(`RjArith.Api.ConversionBasic`: the `_gfx942` entry point of the instruction, or the unsuffixed
one for 24 entries): Loose only, mode 3 refused (after validating through the target when the
entry has a `trapsts` operand), the target's outputs.

The outputs of the FP8 and scaled mirrors are `d` in its element format. NaN freedom follows
`inventory/db/semantic_mapping.jsonl`: the written elements of active lanes are free in mode 0,
and also in modes 1 and 7 for the entries that resolve Compatibility to Loose (`loose_only`, the
gfx1250 wide forms and the `_gfx9` wrappers, which free what a Loose call of their target frees);
the FP8 narrowings whose CLAMP selects the unsigned E5M3 format are exact under CLAMP (`0x7f` is
finite there).

Generated by `tools/gen/conversion_lowp_mirrors.py`; regenerate instead of editing (`--check`
compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith RjArith.Float.Narrow RjArith.Amdgpu.Conversion.Lowp

namespace ConversionLowp

/-- Whether outputs are NaN-free (docs/SPEC.md §3): mode 0, and for entries resolving
Compatibility to Loose (`looseCompat`) also modes 1 and 7 (`nan_freedom` of the inventory).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:16-22 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom" -/
def freeIn (looseCompat : Bool) (flags : BitVec 64) : Bool :=
  let s := flags &&& semanticsMask
  s == semLoose || (looseCompat && (s == semBestEffort || s == semCompatibility))

/-- The result of a conversion: `d` as `fmt` elements; with `nanFree`, the `written` elements of the
written lanes are NaN-free, everything else is exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:88-95 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom" -/
def lowpOut {n r : Nat} (fmt : ElemFormat) (nanFree : Bool) (written : Nat → Bool)
    (res : Amdgpu.Conversion.Result n r) : MirrorOut :=
  let free : Freedom n := if nanFree then Freedom.written res.written written else Freedom.exact
  let d : OutOperand n := { name := "d", layout := ⟨fmt, r⟩, rep := res.d, free }
  .single (.vgprs d)

/-- The instruction controls: the `mode` value parameter (FP8 narrowing with an explicit policy),
or the frame's instruction flags.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h:119-121 @ @SHA@
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h:1696 @ @SHA@ -/
def readMode (f : Frame) (modeWord : Bool) : Except RjError (BitVec 64) :=
  if modeWord then f.word "mode" 64 else f.instructionFlags

/-- Register `k` of a multi-VGPR operand, zero past its last register (A[1] exists only for
stochastic FP32 FP4).
Upstream: @SRC_DIR@/scaled_narrow.cpp:54-57 @ @SHA@ -/
def vgprAt {n r : Nat} (v : Vector (Vgpr n) r) (k : Nat) : Vgpr n :=
  if h : k < r then v[k] else Vector.replicate n 0

/-- All elements written (whole destination registers).
Upstream: @SRC_DIR@/fp8_conversion.cpp:111-117 @ @SHA@ -/
def allElems : Nat → Bool := fun _ => true

/-- The written FP8/BF8 byte(s) of a narrowing: the CVT_BYTE byte (`single`), else the pair in
the low or HIGH_D half.
Upstream: @SRC_DIR@/fp8_narrow.cpp:73-74 @ @SHA@ -/
def byteElems (single : Bool) (mode : BitVec 64) : Nat → Bool :=
  let s := if single then cvtByte mode else if mode &&& aluHighD != 0 then 2 else 0
  if single then (· == s) else fun i => i == s || i == s + 1

/-- The written FP16 half of a single FP16 result (HIGH_D).
Upstream: @SRC_DIR@/fp8_conversion.cpp:100-101 @ @SHA@ -/
def halfElem (mode : BitVec 64) : Nat → Bool :=
  (· == if mode &&& aluHighD != 0 then 1 else 0)

/-- The NaN-freedom element format of an FP8/BF8 narrowing destination.
Upstream: @SRC_DIR@/fp8_narrow.h:16 @ @SHA@ -/
def narrowFormat (bf8 : Bool) (p : Fp8Policy) : ElemFormat :=
  if p == .fnuz then (if bf8 then .bf8E5M2Fnuz else .fp8E4M3Fnuz)
  else if bf8 then .bf8E5M2 else .fp8E4M3

/-- The element format of a scaled narrowing destination.
Upstream: @SRC_DIR@/scaled_narrow.h:11 @ @SHA@ -/
def destFormat : Dest → ElemFormat
  | .fp8 => .fp8E4M3
  | .bf8 => .bf8E5M2
  | .fp4 => .fp4
  | .fp6 | .bf6 => .fp6

/-- The element format of a widening destination.
Upstream: @SRC_DIR@/scaled_widen.h:11 @ @SHA@ -/
def widenFormat : Scaled.WDest → ElemFormat
  | .f32 => .f32
  | .f16 => .f16
  | .bf16 => .bf16

/-! ## Builders -/

/-- An FP8/BF8 widening entry, Wave32: the entry prologue (strict, or `loose_only` when
`looseCompat`), then `Fp8.widenWave32`. `r` is D's VGPR count.
Upstream: @SRC_DIR@/fp8_conversion.cpp:20-119 @ @SHA@ -/
def widenWave32 (r : Nat) (bf8 packed half : Bool) (policy : Fp8.WidenPolicy)
    (looseCompat modeWord : Bool) : Mirror := fun f => do
  let mode ← readMode f modeWord
  let flags ←
    if looseCompat then looseOnly f.flags false else resolveAndValidate f.flags semStrict
  let res ← Fp8.widenWave32 r bf8 packed half policy flags (← f.exec 32) mode
    (← f.vgprs "d" 32 r) (← f.vgpr "a" 32)
  return lowpOut (if half then .f16 else .f32) (freeIn looseCompat f.flags)
    (if half && !packed then halfElem mode else allElems) res

/-- An FP8/BF8 widening entry, Wave64 (`Fp8.widenWave64`).
Upstream: @SRC_DIR@/fp8_conversion.cpp:121-145 @ @SHA@ -/
def widenWave64 (r : Nat) (bf8 packed half : Bool) (policy : Fp8.WidenPolicy)
    (looseCompat modeWord : Bool) : Mirror := fun f => do
  let mode ← readMode f modeWord
  let flags ←
    if looseCompat then looseOnly f.flags false else resolveAndValidate f.flags semStrict
  let res ← Fp8.widenWave64 r bf8 packed half policy flags (← f.exec 64) mode
    (← f.vgprs "d" 64 r) (← f.vgpr "a" 64)
  return lowpOut (if half then .f16 else .f32) (freeIn looseCompat f.flags)
    (if half && !packed then halfElem mode else allElems) res

/-- An FP8/BF8 narrowing entry, Wave32 (`Fp8.narrowEntry`); `hasB` is false for the packed FP16
forms, which have no B. Under the entry's E5M3 policy the output is exact.
Upstream: @SRC_DIR@/fp8_narrow.cpp:20-102 @ @SHA@ -/
def narrowWave32 (bf8 stochastic half : Bool) (e : Fp8.NarrowEntry) (modeWord hasB : Bool) :
    Mirror := fun f => do
  let mode ← readMode f modeWord
  let b ← if hasB then f.vgpr "b" 32 else pure (Vector.replicate 32 0)
  let res ← Fp8.narrowEntry bf8 stochastic half e f.flags (← f.exec 32) mode (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) b
  return lowpOut (narrowFormat bf8 e.base) (freeIn false f.flags && e.policy mode != .e5m3)
    (byteElems stochastic mode) res

/-- An FP8/BF8 narrowing entry, Wave64 (`Fp8.narrowEntryWave64`).
Upstream: @SRC_DIR@/fp8_narrow.cpp:104-128 @ @SHA@ -/
def narrowWave64 (bf8 stochastic half : Bool) (e : Fp8.NarrowEntry) (modeWord hasB : Bool) :
    Mirror := fun f => do
  let mode ← readMode f modeWord
  let b ← if hasB then f.vgpr "b" 64 else pure (Vector.replicate 64 0)
  let res ← Fp8.narrowEntryWave64 bf8 stochastic half e f.flags (← f.exec 64) mode
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) b
  return lowpOut (narrowFormat bf8 e.base) (freeIn false f.flags && e.policy mode != .e5m3)
    (byteElems stochastic mode) res

/-- A scaled narrowing entry on `n` lanes (`Scaled.narrow`): A has `ra` VGPRs (2 for stochastic
FP32 FP4), `hasC` is false for the FP16/BF16 pair forms. Written: the CVT_BYTE byte (stochastic
FP8/BF8), its two FP4 elements (FP4), or the FP8/BF8 pair in the low or HIGH_D half.
Upstream: @SRC_DIR@/scaled_narrow.cpp:36-128 @ @SHA@ -/
def scaledNarrow (n : Nat) (src : Source) (dst : Dest) (stochastic : Bool) (ra : Nat)
    (hasC : Bool) : Mirror := fun f => do
  let mode ← f.instructionFlags
  let a ← f.vgprs "a" n ra
  let c ← if hasC then f.vgpr "c" n else pure (Vector.replicate n 0)
  let res ← Scaled.narrow src dst stochastic f.flags (← f.exec n) mode (← f.vgpr "d" n)
    (vgprAt a 0) (vgprAt a 1) (← f.vgpr "b" n) c
  let written : Nat → Bool :=
    if dst == .fp4 then fun i => i / 2 == cvtByte mode else byteElems stochastic mode
  return lowpOut (destFormat dst) (freeIn false f.flags) written res

/-- A scaled widening entry on `n` lanes (`Scaled.widen`); `r` is D's VGPR count. Written: the
low or HIGH_D half of single FP16 results, else every element.
Upstream: @SRC_DIR@/scaled_widen.cpp:39-118 @ @SHA@ -/
def scaledWiden (n r : Nat) (src : Scaled.WSource) (dst : Scaled.WDest) (packed : Bool) :
    Mirror := fun f => do
  let mode ← f.instructionFlags
  let res ← Scaled.widen r src dst packed f.flags (← f.exec n) mode (← f.vgprs "d" n r)
    (← f.vgpr "a" n) (← f.vgpr "b" n)
  return lowpOut (widenFormat dst) (freeIn false f.flags)
    (if !packed && dst == .f16 then halfElem mode else allElems) res

/-- A wide scaled narrowing entry on `n` lanes (`WideScaled.narrow`): D has `r` VGPRs, A `ra`,
B `rb` (16 for the gfx950 FP32 RNE form), `hasC` is false for forms whose scale is B.
Upstream: @SRC_DIR@/wide_scaled_narrow.cpp:40-142 @ @SHA@ -/
def wideNarrow (n r ra rb : Nat) (src : Source) (dst : Dest) (stochastic gfx1250 hasC : Bool) :
    Mirror := fun f => do
  let mode ← f.instructionFlags
  let c ← if hasC then f.vgpr "c" n else pure (Vector.replicate n 0)
  let res ← WideScaled.narrow r src dst stochastic gfx1250 f.flags (← f.exec n) mode
    (← f.vgprs "d" n r) (← f.vgprs "a" n ra) (← f.vgprs "b" n rb) c
  return lowpOut (destFormat dst) (freeIn gfx1250 f.flags) allElems res

/-- A wide scaled widening entry on `n` lanes (`WideScaled.widen`): D has `r` VGPRs, A `ra`.
Upstream: @SRC_DIR@/wide_scaled_widen.cpp:38-117 @ @SHA@ -/
def wideWiden (n r ra : Nat) (src : Scaled.WSource) (dst : Scaled.WDest) (byteScale : Bool) :
    Mirror := fun f => do
  let mode ← f.instructionFlags
  let res ← WideScaled.widen r src dst byteScale f.flags (← f.exec n) mode (← f.vgprs "d" n r)
    (← f.vgprs "a" n ra) (← f.vgpr "b" n)
  return lowpOut (widenFormat dst) (freeIn byteScale f.flags) allElems res

/-! ## Builders on complete frames -/

/-- On a complete frame an FP8/BF8 widening mirror, Wave32, is the entry prologue and the kernel on
the frame's operands (the controls: `mode` when `modeWord`, else the instruction flags). -/
theorem widenWave32_eq (r : Nat) (bf8 packed half : Bool) (policy : Fp8.WidenPolicy)
    (looseCompat modeWord : Bool) (flags inst mode : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) r) (a : Vgpr 32) :
    widenWave32 r bf8 packed half policy looseCompat modeWord (.complete flags (some inst)
        (some exec.toNat) [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgpr a)]) =
      (do
        let m := if modeWord then mode else inst
        let fl ← if looseCompat then looseOnly flags false else resolveAndValidate flags semStrict
        lowpOut (if half then .f16 else .f32) (freeIn looseCompat flags)
            (if half && !packed then halfElem m else allElems) <$>
          Fp8.widenWave32 r bf8 packed half policy fl exec m d a) := by
  cases modeWord <;> frame_simp [widenWave32, readMode]

/-- On a complete frame an FP8/BF8 widening mirror, Wave64, is the entry prologue and the kernel on
the frame's operands. -/
theorem widenWave64_eq (r : Nat) (bf8 packed half : Bool) (policy : Fp8.WidenPolicy)
    (looseCompat modeWord : Bool) (flags inst mode : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) r) (a : Vgpr 64) :
    widenWave64 r bf8 packed half policy looseCompat modeWord (.complete flags (some inst)
        (some exec.toNat) [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgpr a)]) =
      (do
        let m := if modeWord then mode else inst
        let fl ← if looseCompat then looseOnly flags false else resolveAndValidate flags semStrict
        lowpOut (if half then .f16 else .f32) (freeIn looseCompat flags)
            (if half && !packed then halfElem m else allElems) <$>
          Fp8.widenWave64 r bf8 packed half policy fl exec m d a) := by
  cases modeWord <;> frame_simp [widenWave64, readMode]

/-- On a complete frame an FP8/BF8 narrowing mirror, Wave32, is the kernel on the frame's operands
(B zero when the entry has none). -/
theorem narrowWave32_eq (bf8 stochastic half : Bool) (e : Fp8.NarrowEntry) (modeWord hasB : Bool)
    (flags inst mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    narrowWave32 bf8 stochastic half e modeWord hasB (.complete flags (some inst)
        (some exec.toNat) [("mode", .ofWord mode), ("d", .ofVgpr d), ("a", .ofVgpr a),
          ("b", .ofVgpr b)]) =
      (let m := if modeWord then mode else inst
       lowpOut (narrowFormat bf8 e.base) (freeIn false flags && e.policy m != .e5m3)
           (byteElems stochastic m) <$>
         Fp8.narrowEntry bf8 stochastic half e flags exec m d a
           (if hasB then b else Vector.replicate 32 0)) := by
  cases modeWord <;> cases hasB <;> frame_simp [narrowWave32, readMode]

/-- On a complete frame an FP8/BF8 narrowing mirror, Wave64, is the kernel on the frame's
operands. -/
theorem narrowWave64_eq (bf8 stochastic half : Bool) (e : Fp8.NarrowEntry) (modeWord hasB : Bool)
    (flags inst mode : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    narrowWave64 bf8 stochastic half e modeWord hasB (.complete flags (some inst)
        (some exec.toNat) [("mode", .ofWord mode), ("d", .ofVgpr d), ("a", .ofVgpr a),
          ("b", .ofVgpr b)]) =
      (let m := if modeWord then mode else inst
       lowpOut (narrowFormat bf8 e.base) (freeIn false flags && e.policy m != .e5m3)
           (byteElems stochastic m) <$>
         Fp8.narrowEntryWave64 bf8 stochastic half e flags exec m d a
           (if hasB then b else Vector.replicate 64 0)) := by
  cases modeWord <;> cases hasB <;> frame_simp [narrowWave64, readMode]

/-- On a complete frame a scaled narrowing mirror is the kernel on the frame's operands. -/
theorem scaledNarrow_eq (n : Nat) (src : Source) (dst : Dest) (stochastic : Bool) (ra : Nat)
    (flags inst : BitVec 64) (exec : BitVec n) (d b c : Vgpr n) (a : Vector (Vgpr n) ra) :
    scaledNarrow n src dst stochastic ra true (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      (lowpOut (destFormat dst) (freeIn false flags)
        (if dst == .fp4 then fun i => i / 2 == cvtByte inst else byteElems stochastic inst)) <$>
        Scaled.narrow src dst stochastic flags exec inst d (vgprAt a 0) (vgprAt a 1) b c := by
  frame_simp [scaledNarrow]

/-- On a complete frame a scaled widening mirror is the kernel on the frame's operands. -/
theorem scaledWiden_eq (n r : Nat) (src : Scaled.WSource) (dst : Scaled.WDest) (packed : Bool)
    (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) r) (a b : Vgpr n) :
    scaledWiden n r src dst packed (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      (lowpOut (widenFormat dst) (freeIn false flags)
        (if !packed && dst == .f16 then halfElem inst else allElems)) <$>
        Scaled.widen r src dst packed flags exec inst d a b := by
  frame_simp [scaledWiden]

/-- On a complete frame a wide scaled narrowing mirror is the kernel on the frame's operands. -/
theorem wideNarrow_eq (n r ra rb : Nat) (src : Source) (dst : Dest) (stochastic gfx1250 : Bool)
    (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) r) (a : Vector (Vgpr n) ra)
    (b : Vector (Vgpr n) rb) (c : Vgpr n) :
    wideNarrow n r ra rb src dst stochastic gfx1250 true (.complete flags (some inst)
        (some exec.toNat) [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
          ("c", .ofVgpr c)]) =
      (lowpOut (destFormat dst) (freeIn gfx1250 flags) allElems) <$>
        WideScaled.narrow r src dst stochastic gfx1250 flags exec inst d a b c := by
  frame_simp [wideNarrow]

/-- On a complete frame a wide scaled widening mirror is the kernel on the frame's operands. -/
theorem wideWiden_eq (n r ra : Nat) (src : Scaled.WSource) (dst : Scaled.WDest)
    (byteScale : Bool) (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) r)
    (a : Vector (Vgpr n) ra) (b : Vgpr n) :
    wideWiden n r ra src dst byteScale (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b)]) =
      (lowpOut (widenFormat dst) (freeIn byteScale flags) allElems) <$>
        WideScaled.widen r src dst byteScale flags exec inst d a b := by
  frame_simp [wideWiden]

end ConversionLowp

'''


def fail(msg):
    print(f'conversion_lowp_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def definitions(rj, fname):
    """(name, first line, last line, normalized definition) per `int rj_arith_*(` definition: the
    definition on one line, whitespace runs collapsed to one space, none after `(` or before `)`,
    `rocjitsu::arith::` dropped."""
    path = os.path.join(rj, 'lib', 'arith', 'src', 'conversion', fname)
    try:
        with open(path) as f:
            lines = f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')
    out = []
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: no closing brace after {SRC_DIR}/{fname}:{i + 1}')
        body = re.sub(r'\s+', ' ', ' '.join(lines[i:j + 1]).replace('rocjitsu::arith::', ''))
        body = re.sub(r' \)', ')', re.sub(r'\( ', '(', body)).strip()
        out.append((m.group(1), i + 1, j + 1, body))
    return out


STRICT = ('flags = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT); '
          'if (int error = validate_semantics(flags)) { return error; }')
LOOSE_ONLY = 'if (int error = loose_only(flags, /*status_operand=*/false)) { return error; }'
B = {'true': 'true', 'false': 'false'}
WIDEN_POLICY = {'Gfx12': 'gfx12', 'Gfx942': 'gfx942', 'Gfx950': 'gfx950',
                'OcpSignedNan': 'ocpSignedNan', 'Gfx1250': 'gfx1250'}
NARROW_POLICY = {'Gfx12': 'gfx12', 'Gfx950': 'gfx950', 'Fnuz': 'fnuz', 'Ocp': 'ocp'}
SOURCE = {'F32': 'f32', 'F16': 'f16', 'Bf16': 'bf16'}
DEST = {'Fp8': 'fp8', 'Bf8': 'bf8', 'Fp4': 'fp4', 'Fp6': 'fp6', 'Bf6': 'bf6'}
WSOURCE = {'Fp4': 'fp4', 'Fp8': 'fp8', 'Bf8': 'bf8', 'Fp6': 'fp6', 'Bf6': 'bf6'}
WDEST = {'F32': 'f32', 'F16': 'f16', 'Bf16': 'bf16'}
# Inventory NaN-layout format names per Lean ElemFormat (`unknown`: CLAMP-dependent E5M3).
LAYOUT = {'f32': 'f32', 'f16': 'f16', 'bf16': 'bf16', 'fp8E4M3': 'fp8_e4m3',
          'bf8E5M2': 'bf8_e5m2', 'fp8E4M3Fnuz': 'fp8_e4m3_fnuz', 'bf8E5M2Fnuz': 'bf8_e5m2_fnuz',
          'fp4': 'fp4', 'fp6': 'fp6'}


# Every definition must match one of the shapes below in full (`re.fullmatch` on the normalized
# definition): signature, entry prologue, the single `convert` call. Any other statement (a flag or
# mode rewrite, an early return) is an unexpected definition.


def signature(mode_param):
    """`int rj_arith_*(flags, exec_mask, <mode_param>, d, inputs...) {` (exec_mask width `xw`)."""
    return (r'int rj_arith_\w+\(uint64_t flags, uint(?P<xw>32|64)_t exec_mask, uint64_t '
            + mode_param + r'(?:, (?:const )?uint32_t \*const \*\w+)+\) \{ ')


WIDEN_RE = re.compile(
    signature('instruction_flags') + '(?P<pro>' + re.escape(STRICT) + '|' + re.escape(LOOSE_ONLY)
    + r') return convert(?P<w64>_wave64)?<(?P<bf8>true|false), (?P<packed>true|false)'
    r'(?:, (?P<half>true|false))?>\(flags, exec_mask, instruction_flags, d, a'
    r'(?:, Fp8WidenPolicy::(?P<policy>\w+))?\); \}')

NARROW_POLICY_ARG = r'(?:policy|Fp8NarrowPolicy::\w+)'
NARROW_CALL = (r'return convert(?:_wave64)?<[a-z, ]*>\(flags, exec_mask, (?:mode|cdna_narrow_mode'
               r'<(?:true|false)>\(mode, ' + NARROW_POLICY_ARG + r'\)), d, a, (?:b|nullptr)(?:, '
               + NARROW_POLICY_ARG + r')?\);')
# Strict prologue, an optional policy (CLAMP selects E5M3), and one call, which the CLAMP forms
# of gfx1250 split on the policy (see fp8_narrow).
NARROW_RE = re.compile(
    signature('mode') + re.escape(STRICT) + r'(?: auto policy = (?P<clamp>mode & '
    r'RJ_ARITH_ALU_CLAMP \? Fp8NarrowPolicy::E5M3 : )?Fp8NarrowPolicy::(?P<decl>\w+);)?(?: if '
    r'\(policy == Fp8NarrowPolicy::(?P<ifpol>\w+)\) \{ (?P<first>' + NARROW_CALL + r') \})? '
    r'(?P<last>' + NARROW_CALL + r') \}')
NARROW_CALL_RE = re.compile(
    r'return convert(?P<w64>_wave64)?<(?P<bf8>true|false), (?P<st>true|false)'
    r'(?:, (?P<half>true|false))?(?:, (?P<pk>true|false))?>\(flags, exec_mask, (?:mode|'
    r'cdna_narrow_mode<(?P<cst>true|false)>\(mode, (?P<cpol>' + NARROW_POLICY_ARG + r')\)), d, a, '
    r'(?P<b>b|nullptr)(?:, (?P<pol>' + NARROW_POLICY_ARG + r'))?\);')

# Scaled entries have no prologue of their own (the `convert` templates validate).
SCALED_RE = re.compile(
    signature('instruction_flags') + r'return convert<(?P<lanes>32|64), (?P<sp>(?:Scaled)?)'
    r'Source::(?P<src>\w+), (?P=sp)Destination::(?P<dst>\w+)(?:, (?P<x>true|false))?'
    r'(?:, (?P<y>true|false))?>\(flags, exec_mask, instruction_flags, d, a, b'
    r'(?P<c>, c|, nullptr)?\); \}')


def fp8_widen(name, body):
    t = WIDEN_RE.fullmatch(body)
    if not t:
        return None
    loose = t['pro'] == LOOSE_ONLY
    w64, bf8, packed = t['w64'], t['bf8'], t['packed']
    half = t['half'] or 'false'
    policy = WIDEN_POLICY.get(t['policy'] or 'Gfx12')
    if policy is None or t['xw'] != ('64' if w64 else '32'):
        return None
    r = 2 if packed == 'true' and half == 'false' else 1
    fmt = 'f16' if half == 'true' else 'f32'
    return dict(kind='widen', wave=64 if w64 else 32, r=r, loose=loose, fmt=fmt,
                args=f'{r} {bf8} {packed} {half} .{policy} {B[str(loose).lower()]}',
                bf8=bf8, packed=packed, half=half, policy=policy, mode_param='instruction_flags',
                inputs={'a': 1})


def fp8_narrow(name, body):
    m = NARROW_RE.fullmatch(body)
    if not m:
        return None
    c = NARROW_CALL_RE.fullmatch(m['last'])
    decl, clamp = m['decl'], m['clamp'] is not None
    calls = [c]
    if m['first']:
        # The gfx1250 CLAMP forms take the Gfx12PackedFp8 template under their base policy: the
        # same call but for that flag, which selects the x86-64-v4 kernel only (the reference
        # path, which the mirrors follow, does not read it).
        first = NARROW_CALL_RE.fullmatch(m['first'])
        if not clamp or m['ifpol'] != decl or first['pk'] != 'true' or c['pk'] is not None:
            return None
        def rest(x):
            return {**x.groupdict(), 'half': x['half'] or 'false', 'pk': None}
        if rest(first) != rest(c):
            return None
        calls.append(first)
    bf8, stoch, half = c['bf8'], c['st'], c['half'] or 'false'
    for x in calls:
        if x['pk'] is not None and (x['pk'], bf8, stoch, x['half']) != ('true', 'false', 'false',
                                                                       'false'):
            return None
    cdna = c['cpol'] is not None
    if decl is not None:
        # A declared policy goes to both cdna_narrow_mode and convert.
        if not cdna or c['cpol'] != 'policy' or c['pol'] != 'policy':
            return None
        base = decl
    elif cdna:
        if c['cpol'] == 'policy' or c['pol'] != c['cpol']:
            return None
        base = c['pol'][len('Fp8NarrowPolicy::'):]
    else:
        if c['pol'] is not None:
            return None
        base = 'Gfx12'
    if base not in NARROW_POLICY or (cdna and c['cst'] != stoch):
        return None
    if m['xw'] != ('64' if c['w64'] else '32'):
        return None
    has_b = c['b'] == 'b'
    entry = f'base := .{NARROW_POLICY[base]}'
    if clamp:
        entry += ', clampE5m3 := true'
    if not cdna:
        entry += ', cdna := false'
    fmt = ('bf8E5M2Fnuz' if bf8 == 'true' else 'fp8E4M3Fnuz') if base == 'Fnuz' else (
        'bf8E5M2' if bf8 == 'true' else 'fp8E4M3')
    inputs = {'a': 1, 'b': 1} if has_b else {'a': 1}
    return dict(kind='narrow', wave=64 if c['w64'] else 32, r=1, loose=False,
                fmt=fmt, clamp=clamp, bf8=bf8, stoch=stoch, half=half, base=base,
                args=f'{bf8} {stoch} {half} {{ {entry} }}', has_b=has_b, inputs=inputs)


def scaled(name, body, fname):
    t = SCALED_RE.fullmatch(body)
    if not t or t['xw'] != t['lanes']:
        return None
    src, dst, x, y, c = t['src'], t['dst'], t['x'], t['y'], t['c']
    lanes = int(t['lanes'])
    if fname == 'scaled_narrow.cpp':
        if src not in SOURCE or dst not in DEST or x is None or y is not None or c is None:
            return None
        return dict(kind='scaledNarrow', wave=lanes, src=SOURCE[src], dst=DEST[dst], stoch=x,
                    has_c=c == ', c', loose=False)
    if fname == 'scaled_widen.cpp':
        if src not in WSOURCE or dst not in WDEST or x is None or y is not None or c is not None:
            return None
        return dict(kind='scaledWiden', wave=lanes, src=WSOURCE[src], dst=WDEST[dst], packed=x,
                    loose=False)
    if fname == 'wide_scaled_narrow.cpp':
        if src not in SOURCE or dst not in DEST or x is None or c is None:
            return None
        gfx1250 = y or 'false'
        return dict(kind='wideNarrow', wave=lanes, src=SOURCE[src], dst=DEST[dst], stoch=x,
                    gfx1250=gfx1250, has_c=c == ', c', loose=gfx1250 == 'true')
    if fname == 'wide_scaled_widen.cpp':
        if src not in WSOURCE or dst not in WDEST or y is not None or c is not None:
            return None
        byte = x or 'false'
        return dict(kind='wideWiden', wave=lanes, src=WSOURCE[src], dst=WDEST[dst], byte=byte,
                    loose=byte == 'true')
    return None


# The `_gfx9` wrappers: `loose_only`, with a status operand the mode-3 call of the target with
# EXEC 0 and null operands, then the target with the wrapper's own arguments.
GFX9_RE = re.compile(
    r'int (?P<base>rj_arith_\w+)_gfx9\(uint64_t flags, uint(?P<xw>32|64)_t exec_mask, uint64_t '
    r'instruction_flags(?P<params>(?:, (?:\[\[maybe_unused\]\] )?(?:const )?uint32_t '
    r'\*(?:const \*)?\w+)+)\) \{ if \(int error = loose_only\(flags, '
    r'/\*status_operand=\*/(?P<st>true|false)\)\) \{ return error; \} (?:if '
    r'\(reports_fp_status\(flags\)\) \{ const int error = (?P<probe>rj_arith_\w+)\(flags, 0, '
    r'instruction_flags(?P<nulls>(?:, nullptr)+)\); return error \? error : '
    r'RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; \} )?return (?P<target>rj_arith_\w+)\(flags, '
    r'exec_mask, instruction_flags(?P<args>(?:, \w+)+)\); \}')
GFX9_PARAM = r', (?:\[\[maybe_unused\]\] )?(?:const )?uint32_t \*(?:const \*)?(\w+)'


def gfx9(name, body):
    t = GFX9_RE.fullmatch(body)
    if not t or t['base'] + '_gfx9' != name:
        return None
    base, target = t['base'], t['target']
    params = re.findall(GFX9_PARAM, t['params'])
    status = t['st'] == 'true'
    # Arguments forwarded in order; a status operand exactly for the entries with `trapsts`,
    # whose mode-3 call goes to the same target with one null per operand.
    if t['args'][2:].split(', ') != params or not base.endswith('_w' + t['xw']):
        return None
    if status != (params[-1] == 'trapsts') or status != (t['probe'] is not None):
        return None
    if status and (t['probe'] != target or t['nulls'] != ', nullptr' * len(params)):
        return None
    if target not in (base + '_gfx942', base):
        return None
    return dict(kind='gfx9', wave=int(t['xw']), status=status, target=target, loose=True,
                to='gfx942' if target != base else 'unsuffixed')


def inventory(repo):
    sem, eps = {}, {}
    for fname, into, key in (('semantic_mapping.jsonl', sem, 'entry'),
                             ('entry_points.jsonl', eps, 'entry')):
        path = os.path.join(repo, 'inventory', 'db', fname)
        try:
            with open(path) as f:
                for line in f:
                    r = json.loads(line)
                    into[r[key]] = r
        except (OSError, ValueError, KeyError) as e:
            fail(f'cannot read {path}: {e}')
    return sem, eps


# The NaN freedom the mirrors implement (`freeIn`, `OlderCdna.wrap`): the allowed `nan_freedom`
# values per semantics mode (absent means "none", tools/build_mapping.py) of entries resolving
# Compatibility to strict and to Loose. A mode set other than MODES, or any other value, is an
# error.
MODES = ['0', '1', '2', '3', '7']
ALLOWED_FREEDOM = {
    'strict': {'0': {'loose'}, '1': {'none'}, '2': {'none'}, '3': {'none'}, '7': {'none'}},
    'loose': {'0': {'loose'}, '1': {'loose'}, '2': {'none'}, '3': {'none'}, '7': {'loose'}},
}


def check_freedom(name, r, loose):
    modes = r.get('modes')
    if (not isinstance(modes, dict) or sorted(modes) != MODES
            or not all(isinstance(v, dict) for v in modes.values())):
        got = sorted(modes) if isinstance(modes, dict) else modes
        fail(f'{name}: inventory modes {got}, expected {", ".join(MODES)}')
    allowed = ALLOWED_FREEDOM['loose' if loose else 'strict']
    for m in MODES:
        value = modes[m].get('nan_freedom', 'none')
        if value not in allowed[m]:
            fail(f'{name}: inventory NaN freedom {value!r} in mode {m}, allowed '
                 f'{", ".join(sorted(allowed[m]))}')


def need(name, r, key, kind):
    """Field `key` of inventory row `r` of `name`, which must be a `kind`."""
    value = r.get(key)
    if not isinstance(value, kind):
        fail(f'{name}: inventory field {key} missing or not a {kind.__name__}')
    return value


def check_record(name, fname, first, sem, eps, gfx9):
    """The inventory rows of a definition at `fname:first`: present, with the fields the
    generator reads, defined there and declared inside the registry's declaration range."""
    if name not in sem or name not in eps:
        fail(f'{name}: not in the inventory')
    r = sem[name]
    defined = f'{SRC_DIR}/{fname}:{first}'
    if need(name, r, 'defined_at', str) != defined:
        fail(f'{name}: inventory defined_at {r["defined_at"]}, expected {defined}')
    lo, hi = DECLARED['gfx9' if gfx9 else 'lowp']
    m = re.fullmatch(re.escape(HEADER_SRC) + r':(\d+)', need(name, r, 'declared_at', str))
    if not m or not lo <= int(m[1]) <= hi:
        fail(f'{name}: inventory declared_at {r["declared_at"]}, expected {HEADER_SRC}:{lo}-{hi}')
    ops = need(name, r, 'operands', dict)
    for key in ('inputs', 'outputs'):
        group = ops.get(key)
        if not isinstance(group, list) or not all(
                isinstance(o, dict) and isinstance(o.get('name'), str)
                and isinstance(o.get('role'), str) for o in group):
            fail(f'{name}: inventory operands.{key} missing or malformed')
    params = need(name, eps[name], 'params', list)
    if len(params) < 3 or not all(
            isinstance(p, list) and len(p) == 3 and all(isinstance(x, str) for x in p)
            for p in params):
        fail(f'{name}: entry-point params malformed')
    need(name, eps[name], 'wave', int)
    return r


def basic_mirrors(repo):
    """Names of the mirrors of RjArith/Api/ConversionBasic.lean."""
    path = os.path.join(repo, BASIC)
    try:
        with open(path) as f:
            return set(re.findall(r'^def (rj_arith_\w+) : Mirror', f.read(), re.M))
    except OSError as e:
        fail(f'cannot read {path}: {e}')


def unattributed(params):
    return [[p[0].replace('[[maybe_unused]] ', ''), *p[1:]] for p in params]


def check_gfx9(name, e, sem, eps, basic):
    """Cross-check a `_gfx9` wrapper with the inventory and its target's mirror."""
    t = e['target']
    if t not in sem or t not in eps:
        fail(f'{name}: target {t} not in the inventory')
    r = sem[name]
    if need(name, r, 'public_callees', list) != [t]:
        fail(f'{name}: inventory callees {r["public_callees"]}, forwards to {t}')
    check_freedom(name, r, True)
    if r['operands'] != sem[t].get('operands'):
        fail(f'{name}: inventory operands differ from {t}')
    if (unattributed(eps[name]['params']) != unattributed(eps[t]['params'])
            or eps[name].get('wave') != e['wave'] or eps[t].get('wave') != e['wave']):
        fail(f'{name}: parameters differ from {t}')
    if t not in basic:
        fail(f'{name}: {t} has no mirror in {BASIC}')


def check_inventory(name, e, sem, eps):
    """Cross-check the template reading with the inventory (after `check_record`); returns the
    register counts."""
    r = sem[name]
    params = [p[1] for p in eps[name]['params']]
    if (params[:3] != ['flags', 'exec_mask', params[2]]
            or params[2] not in ('mode', 'instruction_flags')):
        fail(f'{name}: unexpected parameters {params}')
    e['mode_word'] = params[2] == 'mode'
    if e['kind'] not in ('narrow', 'widen') and e['mode_word']:
        fail(f'{name}: scaled forms take instruction_flags')
    ins = {o['name']: o.get('read_extent') for o in r['operands']['inputs']
           if o['role'] == 'vgpr_in'}
    outs = r['operands']['outputs']
    if [o['name'] for o in outs] != ['d']:
        fail(f'{name}: unexpected outputs {[o["name"] for o in outs]}')
    extent = outs[0].get('write_extent')
    if not (isinstance(extent, list) and len(extent) == 2
            and all(isinstance(x, int) for x in extent)):
        fail(f'{name}: inventory write_extent of d missing or malformed')
    if eps[name]['wave'] != e['wave'] or extent[1] != e['wave']:
        fail(f'{name}: wave size disagrees with the inventory')
    regs = extent[0]
    layout = outs[0].get('nan_layout') or {}
    if not isinstance(layout, dict):
        fail(f'{name}: inventory nan_layout of d malformed')
    check_freedom(name, r, e['loose'])
    e['regs'] = regs
    e['ins'] = ins
    e['layout'] = layout.get('format')
    return e


def lean_entry(name, e):
    """(builder expression, element format) of an entry."""
    k, w = e['kind'], e['wave']
    if k == 'gfx9':
        return f'Amdgpu.Conversion.OlderCdna.wrap {B[str(e["status"]).lower()]} {e["target"]}', None
    ins, regs = e['ins'], e['regs']
    mw = B[str(e.get('mode_word', False)).lower()]
    if k == 'widen':
        if set(ins) != {'a'} or ins['a'] != 1 or regs != e['r']:
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        return f'ConversionLowp.widenWave{w} {e["args"]} {mw}', e['fmt']
    if k == 'narrow':
        if ins != e['inputs'] or regs != 1:
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        hb = B[str(e['has_b']).lower()]
        return f'ConversionLowp.narrowWave{w} {e["args"]} {mw} {hb}', e['fmt']
    if k == 'scaledNarrow':
        ra = 2 if e['stoch'] == 'true' and e['src'] == 'f32' and e['dst'] == 'fp4' else 1
        want = {'a': ra, 'b': 1, 'c': 1} if e['has_c'] else {'a': ra, 'b': 1}
        if ins != want or regs != 1:
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        fmt = {'fp8': 'fp8E4M3', 'bf8': 'bf8E5M2', 'fp4': 'fp4'}[e['dst']]
        hc = B[str(e['has_c']).lower()]
        return (f'ConversionLowp.scaledNarrow {w} .{e["src"]} .{e["dst"]} {e["stoch"]} {ra} {hc}',
                fmt)
    if k == 'scaledWiden':
        r = 2 if e['packed'] == 'true' and e['dst'] == 'f32' else 1
        if ins != {'a': 1, 'b': 1} or regs != r:
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        return (f'ConversionLowp.scaledWiden {w} {r} .{e["src"]} .{e["dst"]} {e["packed"]}',
                e['dst'])
    bits = {'fp4': 4, 'fp6': 6, 'bf6': 6, 'fp8': 8, 'bf8': 8}
    if k == 'wideNarrow':
        g = e['gfx1250'] == 'true'
        st = e['stoch'] == 'true'
        n_el = (16 if bits[e['dst']] == 6 else 8) if g else 32
        r = n_el * bits[e['dst']] // 32
        if e['src'] == 'f32':
            ra, rb = (n_el, 1) if st or g else (n_el // 2, n_el // 2)
        else:
            ra, rb = n_el // 2, 1
        want = {'a': ra, 'b': rb}
        if e['has_c']:
            want['c'] = 1
        if ins != want or regs != r or e['has_c'] != (st or (not g and e['src'] == 'f32')):
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        fmt = {'fp8': 'fp8E4M3', 'bf8': 'bf8E5M2', 'fp4': 'fp4', 'fp6': 'fp6',
               'bf6': 'fp6'}[e['dst']]
        hc = B[str(e['has_c']).lower()]
        return (f'ConversionLowp.wideNarrow {w} {r} {ra} {rb} .{e["src"]} .{e["dst"]} '
                f'{e["stoch"]} {e["gfx1250"]} {hc}', fmt)
    if k == 'wideWiden':
        g = e['byte'] == 'true'
        n_el = (16 if bits[e['src']] == 6 else 8) if g else 32
        ra = n_el * bits[e['src']] // 32
        r = n_el if e['dst'] == 'f32' else n_el // 2
        if ins != {'a': ra, 'b': 1} or regs != r:
            fail(f'{name}: operands {ins}, d {regs} disagree with the template')
        return (f'ConversionLowp.wideWiden {w} {r} {ra} .{e["src"]} .{e["dst"]} {e["byte"]}',
                e['dst'])
    fail(f'{name}: unknown kind {k}')


def describe(name, e):
    """One-line docstring summary of an entry."""
    m = re.match(r'(.*)_w(32|64)(?:_(gfx\w+))?$', name[len('rj_arith_'):])
    mnem, wave, arch = m.groups()
    arch = f', {arch}' if arch else ''
    k = e['kind']
    if k == 'gfx9':
        mode3 = ('; mode 3 validates through it, then is unsupported FP status' if e['status']
                 else '')
        to = e['target']
        return f'`{mnem.upper()}`, Wave{wave}{arch}: Loose only, forwarding to `{to}`{mode3}.'
    if k == 'widen':
        what = {'gfx12': 'gfx12 NaNs', 'gfx942': 'FNUZ', 'gfx950': 'gfx950 NaNs',
                'ocpSignedNan': 'OCP, signed NaNs', 'gfx1250': 'E5M3 under CLAMP'}[e['policy']]
        how = 'loose only' if e['loose'] else 'strict'
        return f'`{mnem.upper()}`, Wave{wave}{arch}: widening, {what}; {how}.'
    if k == 'narrow':
        rnd = 'stochastic' if e['stoch'] == 'true' else 'nearest even'
        pol = {'Gfx12': 'gfx12', 'Gfx950': 'gfx950', 'Fnuz': 'FNUZ', 'Ocp': 'OCP'}[e['base']]
        extra = ', E5M3 under CLAMP' if e['clamp'] else ''
        return f'`{mnem.upper()}`, Wave{wave}{arch}: {rnd} narrowing, {pol} policy{extra}.'
    if k in ('scaledNarrow', 'wideNarrow'):
        rnd = 'stochastic' if e['stoch'] == 'true' else 'nearest even'
        return f'`{mnem.upper()}`, Wave{wave}{arch}: scaled {rnd} narrowing.'
    return f'`{mnem.upper()}`, Wave{wave}{arch}: scaled widening.'


def parse(rj, repo):
    sem, eps = inventory(repo)
    basic = basic_mirrors(repo)
    entries = []
    targets = {k: 0 for k in GFX9_TARGETS}
    for fname in FILES:
        for name, s, t, body in definitions(rj, fname):
            if fname == 'fp8_conversion.cpp':
                e = fp8_widen(name, body)
            elif fname == 'fp8_narrow.cpp':
                e = fp8_narrow(name, body)
            elif fname == 'older_cdna.cpp':
                e = gfx9(name, body)
            else:
                e = scaled(name, body, fname)
            if e is None:
                fail(f'{name}: unexpected definition at {SRC_DIR}/{fname}:{s}')
            check_record(name, fname, s, sem, eps, e['kind'] == 'gfx9')
            if e['kind'] == 'gfx9':
                check_gfx9(name, e, sem, eps, basic)
                targets[e['to']] += 1
                expr, _ = lean_entry(name, e)
            else:
                e = check_inventory(name, e, sem, eps)
                expr, fmt = lean_entry(name, e)
                lay = e['layout']
                if not (lay == LAYOUT[fmt] or (lay == 'unknown' and e.get('clamp'))):
                    fail(f'{name}: inventory NaN layout {lay}, mirror {fmt}')
            entries.append((name, fname, s, t, expr, describe(name, e)))
    if targets != GFX9_TARGETS:
        fail(f'expected _gfx9 wrappers per target {GFX9_TARGETS}, found {targets}')
    if len(entries) != ENTRIES:
        fail(f'expected {ENTRIES} entry points, found {len(entries)}')
    return entries


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def generate(entries, sha):
    out = [HEADER.replace('@SRC_DIR@', SRC_DIR).replace('@SHA@', sha)]
    w = out.append
    for name, fname, s, t, expr, doc in entries:
        w('\n'.join(wrap_doc(f'/-- {doc}')))
        w(f'Upstream: {SRC_DIR}/{fname}:{s}-{t} @ {sha} -/')
        w(f'def {name} : Mirror :=')
        w(wrap_expr(2, expr))
        w('')
    w('/-! Each mirror is its builder instance. -/')
    w('')
    for name, _, _, _, expr, _ in entries:
        w(f'theorem {name}_eq :')
        line = f'    {name} = {expr} := rfl'
        w(line if len(line) <= WIDTH else f'    {name} =\n' + wrap_expr(6, expr, ':= rfl'))
    names = [e[0] for e in entries]
    w('')
    w('namespace ConversionLowp')
    w('')
    w(f'/-- The low-precision conversion registry: the {ENTRIES} entry points of')
    w('`fp8_conversion.cpp`, `fp8_narrow.cpp`, `scaled_narrow.cpp`, `scaled_widen.cpp`,')
    w('`wide_scaled_narrow.cpp`, `wide_scaled_widen.cpp` and `older_cdna.cpp`.')
    for k, (lo, hi) in enumerate(DECLARED.values()):
        w(f'Upstream: {HEADER_SRC}:{lo}-{hi} @ {sha}' + (' -/' if k == len(DECLARED) - 1 else ''))
    w('def registry : List (String × Mirror) :=')
    rows, row = [], []
    for n in names:
        if row and len('    ' + ', '.join(row + [n]) + ',') > WIDTH:
            rows.append(', '.join(row))
            row = []
        row.append(n)
    rows.append(', '.join(row))
    w('  mirrors% [\n    ' + ',\n    '.join(rows) + ']')
    w('')
    w('end ConversionLowp')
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
    text = generate(parse(args[0], repo), pinned(repo))
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'conversion_lowp_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'conversion_lowp_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'conversion_lowp_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'conversion_lowp_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
