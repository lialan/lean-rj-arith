-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Matrix.Wmma1250
import RjArith.Amdgpu.Matrix.Swmmac1250

/-!
# gfx1250 floating-point WMMA and SWMMAC mirrors

Entry-point mirrors of Batch 4 unit "gfx1250 FP WMMA/SWMMAC": the gfx1250 dense WMMA with FP32,
FP16 or BF16 results and FP32, FP16, BF16 or OCP FP8/BF8 inputs (`wmma_gfx1250_f32.cpp`,
`wmma_gfx1250_half.cpp`, `wmma_gfx1250_fp8.cpp`), the mixed-format and block-scaled WMMA
(`wmma_gfx1250_mixed.cpp`), the gfx1250 sparse float SWMMAC (`swmmac_gfx1250_float.cpp`) and the
gfx1251 FP64 WMMA (`wmma_gfx1251_f64.cpp`). The kernels are in `RjArith.Amdgpu.Matrix`.

Every mirror returns `d`: FP32, packed FP16/BF16 or FP64 elements. All 42 entries reject modes 2
and 3, so a successful call runs the loose model in modes 0 and 1 (`nanFree`: the written
elements are free when NaN, docs/SPEC.md §3). The FP32 16×16×4, FP64, FP8/BF8 and mixed-format
forms are NaN-free in mode 7 too (their reductions are the loose ones; the packed FP8/BF8 forms
still read C by the Compatibility rules, ignoring ABS_C/NEG_C and taking the inline C word as
FP32); the FP16/BF16-input WMMA and every SWMMAC keep their deterministic compatibility NaN
priority, so their mode-7 results are bit-exact (`inventory/db/semantic_mapping.jsonl`:
`nan_freedom`, `upstream-nan-priority`).
Operands are read with their exact extents: the one-word inline C of the packed-C forms, the
format-dependent A/B sizes of the mixed forms, one or two scale VGPRs. Each mirror has an `_eq`
theorem: on a complete frame it is its kernel.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu.Matrix

namespace Wmma1250

/-- Whether a successful call runs the loose model without a NaN-priority guarantee: modes 0 and
1 (strict rejects every call of these entries, so best effort falls back to Loose), and mode 7
when `compatLoose` (the entry's Compatibility resolves to the loose model).
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:493-494 @ e74d2436 -/
def nanFree (flags : BitVec 64) (compatLoose : Bool) : Bool :=
  let s := flags &&& semanticsMask
  s == semLoose || s == semBestEffort || (compatLoose && s == semCompatibility)

/-- The result `d` of `r` VGPRs of `fmt` elements; when `free`, the elements `written` marks are
free in every lane (matrix forms ignore EXEC), otherwise all are exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:617-626 @ e74d2436 -/
def out {r : Nat} (fmt : ElemFormat) (free : Bool) (written : Nat → Bool)
    (d : Vector (Vgpr 32) r) : MirrorOut :=
  let freedom : Freedom 32 := if free then (fun _ e => written e) else Freedom.exact
  let o : OutOperand 32 := { name := "d", layout := ⟨fmt, r⟩, rep := d, free := freedom }
  ⟨32, [.vgprs o]⟩

/-- The packed output format of a half form: FP16 for `f16`, BF16 otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:72-90 @ e74d2436 -/
def packedFmt (form : HalfForm) : ElemFormat := if form == .f16 then .f16 else .bf16

/-- Mirror template of the FP16/BF16-input forms with FP32 results (`evaluate<F32F16>`,
`<F32Bf16>`): A, B, C and D 8 VGPRs; `instruction_flags`; mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:17-103 @ e74d2436 -/
def halfF32Mirror (form : HalfForm) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (nanFree f.flags false) (fun _ => true) <$>
    wmmaHalfF32 form f.flags inst (← f.vgprs "a" 32 8) (← f.vgprs "b" 32 8) (← f.vgprs "c" 32 8)

theorem halfF32Mirror_eq (form : HalfForm) (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    halfF32Mirror form (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$> wmmaHalfF32 form flags inst a b c := by
  frame_simp [halfF32Mirror]

/-- Mirror template of the FP16/BF16-input forms with packed results (`evaluate<F16>`, `<Bf16>`,
`<Bf16F32>`): A and B 8 VGPRs, D 4; C 4 packed VGPRs (one word with INLINE_C) or 8 FP32 VGPRs
(BF16F32); mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:17-103 @ e74d2436 -/
def halfPackedMirror (form : HalfForm) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out (packedFmt form) (nanFree f.flags false) (fun _ => true) <$>
    wmmaHalfPacked form f.flags inst (← f.vgprs "a" 32 8) (← f.vgprs "b" 32 8)
      (← f.vgprs "c" 32 (form.cRegs inst))

theorem halfPackedMirror_eq (form : HalfForm) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (form.cRegs inst)) :
    halfPackedMirror form (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out (packedFmt form) (nanFree flags false) (fun _ => true) <$>
        wmmaHalfPacked form flags inst a b c := by
  frame_simp [halfPackedMirror]

/-- Mirror template of the FP8/BF8 forms with FP32 results (`evaluate<K, Bf8A, Bf8B, false>`): A
and B `K / 8` VGPRs, C and D 8; `instruction_flags`; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:17-80 @ e74d2436 -/
def fp8F32Mirror (kSize : Nat) (bf8A bf8B : Bool) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaFp8F32 kSize bf8A bf8B f.flags inst (← f.vgprs "a" 32 (kSize / 8))
      (← f.vgprs "b" 32 (kSize / 8)) (← f.vgprs "c" 32 8)

theorem fp8F32Mirror_eq (kSize : Nat) (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) (kSize / 8)) (c : Vector (Vgpr 32) 8) :
    fp8F32Mirror kSize bf8A bf8B (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 kSize bf8A bf8B flags inst a b c := by
  frame_simp [fp8F32Mirror]

/-- Mirror template of the FP8/BF8 forms with packed FP16 results (`evaluate<K, Bf8A, Bf8B,
true>`): A and B `K / 8` VGPRs, D 4, C 4 (one word with INLINE_C); NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:17-80 @ e74d2436 -/
def fp8F16Mirror (kSize : Nat) (bf8A bf8B : Bool) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f16 (nanFree f.flags true) (fun _ => true) <$>
    wmmaFp8F16 kSize bf8A bf8B f.flags inst (← f.vgprs "a" 32 (kSize / 8))
      (← f.vgprs "b" 32 (kSize / 8)) (← f.vgprs "c" 32 (HalfForm.cRegs .f16 inst))

theorem fp8F16Mirror_eq (kSize : Nat) (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) (kSize / 8)) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    fp8F16Mirror kSize bf8A bf8B (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 kSize bf8A bf8B flags inst a b c := by
  frame_simp [fp8F16Mirror]

/-- Mirror template of the unscaled mixed-format forms (`evaluate<M>`): `controls` word; A and B
sizes from their formats (`mixedRegs`), C and D `m / 2` VGPRs; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:13-80 @ e74d2436 -/
def mixedMirror (m : Nat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaMixed ⟨m, 0⟩ f.flags controls (← f.vgprs "a" 32 (mixedRegs ⟨m, 0⟩ controls true))
      (← f.vgprs "b" 32 (mixedRegs ⟨m, 0⟩ controls false)) (← f.vgprs "c" 32 (m / 2)) #v[] #v[]

theorem mixedMirror_eq (m : Nat) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨m, 0⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨m, 0⟩ controls false)) (c : Vector (Vgpr 32) (m / 2)) :
    mixedMirror m (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨m, 0⟩ flags controls a b c #v[] #v[] := by
  frame_simp [mixedMirror]

/-- Mirror template of the block-scaled mixed-format forms (`evaluate<M, Block>`): as
`mixedMirror` plus `scale_a` and `scale_b`, `128 / Block / 4` VGPRs each; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:13-80 @ e74d2436 -/
def scaledMirror (m block : Nat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaMixed ⟨m, block⟩ f.flags controls (← f.vgprs "a" 32 (mixedRegs ⟨m, block⟩ controls true))
      (← f.vgprs "b" 32 (mixedRegs ⟨m, block⟩ controls false)) (← f.vgprs "c" 32 (m / 2))
      (← f.vgprs "scale_a" 32 (128 / block / 4)) (← f.vgprs "scale_b" 32 (128 / block / 4))

theorem scaledMirror_eq (m block : Nat) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨m, block⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨m, block⟩ controls false)) (c : Vector (Vgpr 32) (m / 2))
    (scaleA scaleB : Vector (Vgpr 32) (128 / block / 4)) :
    scaledMirror m block (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨m, block⟩ flags controls a b c scaleA scaleB := by
  frame_simp [scaledMirror]

/-- The result format of a SWMMAC form: FP32, FP16, or BF16 (forms 2 and 3).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:41,78-87 @ e74d2436 -/
def swmmacFmt (s : SwmmacFloat) : ElemFormat :=
  match s.result with | .f32 => .f32 | .f16 => .f16 | _ => .bf16

/-- The written D elements of a SWMMAC form: all, except BF16F32 (8 FP32 VGPRs read, the first 4
written as packed BF16), whose elements 0..7 only.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:78-87 @ e74d2436 -/
def swmmacWritten (s : SwmmacFloat) (e : Nat) : Bool :=
  s.result != .bf16F32 || decide (e < 8)

/-- Mirror template of the gfx1250 float SWMMAC (`evaluate<Bits, BfA, BfB, Form>`): `controls`
word; D `dRegs` VGPRs (BF16F32: 8 read, the first 4 written, so only BF16 elements 0..7 are
written), A 8, B 16, index `indexRegs`; mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:12-52 @ e74d2436 -/
def swmmacMirror (s : SwmmacFloat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out (swmmacFmt s) (nanFree f.flags false) (swmmacWritten s) <$>
    swmmacFloat s f.flags controls (← f.vgprs "d" 32 s.dRegs) (← f.vgprs "a" 32 8)
      (← f.vgprs "b" 32 16) (← f.vgprs "index" 32 s.indexRegs)

theorem swmmacMirror_eq (s : SwmmacFloat) (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) s.dRegs) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) s.indexRegs) :
    swmmacMirror s (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out (swmmacFmt s) (nanFree flags false) (swmmacWritten s) <$>
        swmmacFloat s flags controls d a b index := by
  frame_simp [swmmacMirror]

end Wmma1250

open Wmma1250

/-! ## FP32 and FP64 -/

/-- `V_WMMA_F32_16X16X4_F32`, Wave32: FP32 A/B (2 VGPRs), C/D 8 VGPRs; `controls` accepts the six
WMMA sign bits (only ABS_C/NEG_C act); NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_f32.cpp:16-43 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x4_f32_w32 : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaF32 f.flags controls (← f.vgprs "a" 32 2) (← f.vgprs "b" 32 2) (← f.vgprs "c" 32 8)

theorem rj_arith_v_wmma_f32_16x16x4_f32_w32_eq (flags controls : BitVec 64)
    (a b : Vector (Vgpr 32) 2) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x4_f32_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaF32 flags controls a b c := by
  frame_simp [rj_arith_v_wmma_f32_16x16x4_f32_w32]

/-- `V_WMMA_F64_16X16X4_F64` (gfx1251), Wave32: FP64 register pairs, A/B 4 VGPRs, C/D 16;
NEG_LO_A/NEG_LO_B negate A/B, ABS_C then NEG_C; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1251_f64.cpp:14-44 @ e74d2436 -/
def rj_arith_v_wmma_f64_16x16x4_f64_w32 : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f64 (nanFree f.flags true) (fun _ => true) <$>
    wmmaF64 f.flags inst (← f.vgprs "a" 32 4) (← f.vgprs "b" 32 4) (← f.vgprs "c" 32 16)

theorem rj_arith_v_wmma_f64_16x16x4_f64_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 4) (c : Vector (Vgpr 32) 16) :
    rj_arith_v_wmma_f64_16x16x4_f64_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f64 (nanFree flags true) (fun _ => true) <$> wmmaF64 flags inst a b c := by
  frame_simp [rj_arith_v_wmma_f64_16x16x4_f64_w32]

/-! ## FP16/BF16 inputs -/

/-- `V_WMMA_F32_16X16X32_F16`, Wave32: `halfF32Mirror .f32F16`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:107-111 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x32_f16_w32 : Mirror := halfF32Mirror .f32F16

theorem rj_arith_v_wmma_f32_16x16x32_f16_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x32_f16_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$> wmmaHalfF32 .f32F16 flags inst a b c :=
  halfF32Mirror_eq .f32F16 flags inst a b c

/-- `V_WMMA_F32_16X16X32_BF16`, Wave32: `halfF32Mirror .f32Bf16`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:114-118 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x32_bf16_w32 : Mirror := halfF32Mirror .f32Bf16

theorem rj_arith_v_wmma_f32_16x16x32_bf16_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x32_bf16_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$> wmmaHalfF32 .f32Bf16 flags inst a b c :=
  halfF32Mirror_eq .f32Bf16 flags inst a b c

/-- `V_WMMA_F16_16X16X32_F16`, Wave32: `halfPackedMirror .f16`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:121-125 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x32_f16_w32 : Mirror := halfPackedMirror .f16

theorem rj_arith_v_wmma_f16_16x16x32_f16_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x32_f16_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$> wmmaHalfPacked .f16 flags inst a b c :=
  halfPackedMirror_eq .f16 flags inst a b c

/-- `V_WMMA_BF16_16X16X32_BF16`, Wave32: `halfPackedMirror .bf16`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:128-132 @ e74d2436 -/
def rj_arith_v_wmma_bf16_16x16x32_bf16_w32 : Mirror := halfPackedMirror .bf16

theorem rj_arith_v_wmma_bf16_16x16x32_bf16_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .bf16 inst)) :
    rj_arith_v_wmma_bf16_16x16x32_bf16_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .bf16 (nanFree flags false) (fun _ => true) <$> wmmaHalfPacked .bf16 flags inst a b c :=
  halfPackedMirror_eq .bf16 flags inst a b c

/-- `V_WMMA_BF16F32_16X16X32_BF16`, Wave32: `halfPackedMirror .bf16F32` (FP32 C, 8 VGPRs).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:135-139 @ e74d2436 -/
def rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32 : Mirror := halfPackedMirror .bf16F32

theorem rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .bf16 (nanFree flags false) (fun _ => true) <$>
        wmmaHalfPacked .bf16F32 flags inst a b c :=
  halfPackedMirror_eq .bf16F32 flags inst a b c

/-! ## OCP FP8/BF8 inputs -/

/-- `V_WMMA_F32_16X16X64_FP8_FP8`, Wave32: `fp8F32Mirror 64 false false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:84-88 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32 : Mirror := fp8F32Mirror 64 false false

theorem rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaFp8F32 64 false false flags inst a b c :=
  fp8F32Mirror_eq 64 false false flags inst a b c

/-- `V_WMMA_F16_16X16X64_FP8_FP8`, Wave32: `fp8F16Mirror 64 false false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:91-95 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x64_fp8_fp8_w32 : Mirror := fp8F16Mirror 64 false false

theorem rj_arith_v_wmma_f16_16x16x64_fp8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x64_fp8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$> wmmaFp8F16 64 false false flags inst a b c :=
  fp8F16Mirror_eq 64 false false flags inst a b c

/-- `V_WMMA_F32_16X16X64_FP8_BF8`, Wave32: `fp8F32Mirror 64 false true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:98-102 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x64_fp8_bf8_w32 : Mirror := fp8F32Mirror 64 false true

theorem rj_arith_v_wmma_f32_16x16x64_fp8_bf8_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x64_fp8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaFp8F32 64 false true flags inst a b c :=
  fp8F32Mirror_eq 64 false true flags inst a b c

/-- `V_WMMA_F16_16X16X64_FP8_BF8`, Wave32: `fp8F16Mirror 64 false true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:105-109 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x64_fp8_bf8_w32 : Mirror := fp8F16Mirror 64 false true

theorem rj_arith_v_wmma_f16_16x16x64_fp8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x64_fp8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$> wmmaFp8F16 64 false true flags inst a b c :=
  fp8F16Mirror_eq 64 false true flags inst a b c

/-- `V_WMMA_F32_16X16X64_BF8_FP8`, Wave32: `fp8F32Mirror 64 true false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:112-116 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x64_bf8_fp8_w32 : Mirror := fp8F32Mirror 64 true false

theorem rj_arith_v_wmma_f32_16x16x64_bf8_fp8_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x64_bf8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaFp8F32 64 true false flags inst a b c :=
  fp8F32Mirror_eq 64 true false flags inst a b c

/-- `V_WMMA_F16_16X16X64_BF8_FP8`, Wave32: `fp8F16Mirror 64 true false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:119-123 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x64_bf8_fp8_w32 : Mirror := fp8F16Mirror 64 true false

theorem rj_arith_v_wmma_f16_16x16x64_bf8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x64_bf8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$> wmmaFp8F16 64 true false flags inst a b c :=
  fp8F16Mirror_eq 64 true false flags inst a b c

/-- `V_WMMA_F32_16X16X64_BF8_BF8`, Wave32: `fp8F32Mirror 64 true true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:126-130 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x64_bf8_bf8_w32 : Mirror := fp8F32Mirror 64 true true

theorem rj_arith_v_wmma_f32_16x16x64_bf8_bf8_w32_eq (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x64_bf8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaFp8F32 64 true true flags inst a b c :=
  fp8F32Mirror_eq 64 true true flags inst a b c

/-- `V_WMMA_F16_16X16X64_BF8_BF8`, Wave32: `fp8F16Mirror 64 true true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:133-137 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x64_bf8_bf8_w32 : Mirror := fp8F16Mirror 64 true true

theorem rj_arith_v_wmma_f16_16x16x64_bf8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x64_bf8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$> wmmaFp8F16 64 true true flags inst a b c :=
  fp8F16Mirror_eq 64 true true flags inst a b c

/-- `V_WMMA_F32_16X16X128_FP8_FP8`, Wave32: `fp8F32Mirror 128 false false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:140-144 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x128_fp8_fp8_w32 : Mirror := fp8F32Mirror 128 false false

theorem rj_arith_v_wmma_f32_16x16x128_fp8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x128_fp8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 128 false false flags inst a b c :=
  fp8F32Mirror_eq 128 false false flags inst a b c

/-- `V_WMMA_F16_16X16X128_FP8_FP8`, Wave32: `fp8F16Mirror 128 false false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:147-151 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x128_fp8_fp8_w32 : Mirror := fp8F16Mirror 128 false false

theorem rj_arith_v_wmma_f16_16x16x128_fp8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x128_fp8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 128 false false flags inst a b c :=
  fp8F16Mirror_eq 128 false false flags inst a b c

/-- `V_WMMA_F32_16X16X128_FP8_BF8`, Wave32: `fp8F32Mirror 128 false true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:154-158 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x128_fp8_bf8_w32 : Mirror := fp8F32Mirror 128 false true

theorem rj_arith_v_wmma_f32_16x16x128_fp8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x128_fp8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 128 false true flags inst a b c :=
  fp8F32Mirror_eq 128 false true flags inst a b c

/-- `V_WMMA_F16_16X16X128_FP8_BF8`, Wave32: `fp8F16Mirror 128 false true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:161-165 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x128_fp8_bf8_w32 : Mirror := fp8F16Mirror 128 false true

theorem rj_arith_v_wmma_f16_16x16x128_fp8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x128_fp8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 128 false true flags inst a b c :=
  fp8F16Mirror_eq 128 false true flags inst a b c

/-- `V_WMMA_F32_16X16X128_BF8_FP8`, Wave32: `fp8F32Mirror 128 true false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:168-172 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x128_bf8_fp8_w32 : Mirror := fp8F32Mirror 128 true false

theorem rj_arith_v_wmma_f32_16x16x128_bf8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x128_bf8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 128 true false flags inst a b c :=
  fp8F32Mirror_eq 128 true false flags inst a b c

/-- `V_WMMA_F16_16X16X128_BF8_FP8`, Wave32: `fp8F16Mirror 128 true false`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:175-179 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x128_bf8_fp8_w32 : Mirror := fp8F16Mirror 128 true false

theorem rj_arith_v_wmma_f16_16x16x128_bf8_fp8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x128_bf8_fp8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 128 true false flags inst a b c :=
  fp8F16Mirror_eq 128 true false flags inst a b c

/-- `V_WMMA_F32_16X16X128_BF8_BF8`, Wave32: `fp8F32Mirror 128 true true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:182-186 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x128_bf8_bf8_w32 : Mirror := fp8F32Mirror 128 true true

theorem rj_arith_v_wmma_f32_16x16x128_bf8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x128_bf8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 128 true true flags inst a b c :=
  fp8F32Mirror_eq 128 true true flags inst a b c

/-- `V_WMMA_F16_16X16X128_BF8_BF8`, Wave32: `fp8F16Mirror 128 true true`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:189-193 @ e74d2436 -/
def rj_arith_v_wmma_f16_16x16x128_bf8_bf8_w32 : Mirror := fp8F16Mirror 128 true true

theorem rj_arith_v_wmma_f16_16x16x128_bf8_bf8_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 16) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    rj_arith_v_wmma_f16_16x16x128_bf8_bf8_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 128 true true flags inst a b c :=
  fp8F16Mirror_eq 128 true true flags inst a b c

/-! ## Mixed formats -/

/-- `V_WMMA_F32_16X16X128_F8F6F4`, Wave32: `mixedMirror 16` (A/B formats in `controls[5:0]`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:83-87 @ e74d2436 -/
def rj_arith_v_wmma_f32_16x16x128_f8f6f4_w32 : Mirror := mixedMirror 16

theorem rj_arith_v_wmma_f32_16x16x128_f8f6f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨16, 0⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨16, 0⟩ controls false)) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x128_f8f6f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨16, 0⟩ flags controls a b c #v[] #v[] :=
  mixedMirror_eq 16 flags controls a b c

/-- `V_WMMA_F32_32X16X128_F4`, Wave32: `mixedMirror 32` (FP4 A of 32 rows, 16 VGPRs).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:89-93 @ e74d2436 -/
def rj_arith_v_wmma_f32_32x16x128_f4_w32 : Mirror := mixedMirror 32

theorem rj_arith_v_wmma_f32_32x16x128_f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨32, 0⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨32, 0⟩ controls false)) (c : Vector (Vgpr 32) 16) :
    rj_arith_v_wmma_f32_32x16x128_f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨32, 0⟩ flags controls a b c #v[] #v[] :=
  mixedMirror_eq 32 flags controls a b c

/-- `V_WMMA_SCALE_F32_16X16X128_F8F6F4`, Wave32: `scaledMirror 16 32` (one scale VGPR each).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:96-103 @ e74d2436 -/
def rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32 : Mirror := scaledMirror 16 32

theorem rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨16, 32⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨16, 32⟩ controls false)) (c : Vector (Vgpr 32) 8)
    (scaleA scaleB : Vector (Vgpr 32) 1) :
    rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨16, 32⟩ flags controls a b c scaleA scaleB :=
  scaledMirror_eq 16 32 flags controls a b c scaleA scaleB

/-- `V_WMMA_SCALE16_F32_16X16X128_F8F6F4`, Wave32: `scaledMirror 16 16` (two scale VGPRs each).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:106-113 @ e74d2436 -/
def rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32 : Mirror := scaledMirror 16 16

theorem rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨16, 16⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨16, 16⟩ controls false)) (c : Vector (Vgpr 32) 8)
    (scaleA scaleB : Vector (Vgpr 32) 2) :
    rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨16, 16⟩ flags controls a b c scaleA scaleB :=
  scaledMirror_eq 16 16 flags controls a b c scaleA scaleB

/-- `V_WMMA_SCALE_F32_32X16X128_F4`, Wave32: `scaledMirror 32 32`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:116-122 @ e74d2436 -/
def rj_arith_v_wmma_scale_f32_32x16x128_f4_w32 : Mirror := scaledMirror 32 32

theorem rj_arith_v_wmma_scale_f32_32x16x128_f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨32, 32⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨32, 32⟩ controls false)) (c : Vector (Vgpr 32) 16)
    (scaleA scaleB : Vector (Vgpr 32) 1) :
    rj_arith_v_wmma_scale_f32_32x16x128_f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨32, 32⟩ flags controls a b c scaleA scaleB :=
  scaledMirror_eq 32 32 flags controls a b c scaleA scaleB

/-- `V_WMMA_SCALE16_F32_32X16X128_F4`, Wave32: `scaledMirror 32 16`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:125-131 @ e74d2436 -/
def rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32 : Mirror := scaledMirror 32 16

theorem rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32_eq (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨32, 16⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨32, 16⟩ controls false)) (c : Vector (Vgpr 32) 16)
    (scaleA scaleB : Vector (Vgpr 32) 2) :
    rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨32, 16⟩ flags controls a b c scaleA scaleB :=
  scaledMirror_eq 32 16 flags controls a b c scaleA scaleB

/-! ## Sparse (SWMMAC) -/

/-- `V_SWMMAC_F32_16X16X64_F16`, Wave32: `swmmacMirror ⟨.half, false, false, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:55-59 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x64_f16_w32 : Mirror := swmmacMirror ⟨.half, false, false, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x64_f16_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 1) :
    rj_arith_v_swmmac_f32_16x16x64_f16_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.half, false, false, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.half, false, false, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F32_16X16X64_BF16`, Wave32: `swmmacMirror ⟨.half, true, true, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:61-65 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x64_bf16_w32 : Mirror := swmmacMirror ⟨.half, true, true, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x64_bf16_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 1) :
    rj_arith_v_swmmac_f32_16x16x64_bf16_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.half, true, true, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.half, true, true, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F16_16X16X64_F16`, Wave32: `swmmacMirror ⟨.half, false, false, .f16⟩` (packed FP16 D).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:67-71 @ e74d2436 -/
def rj_arith_v_swmmac_f16_16x16x64_f16_w32 : Mirror := swmmacMirror ⟨.half, false, false, .f16⟩

theorem rj_arith_v_swmmac_f16_16x16x64_f16_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 1) :
    rj_arith_v_swmmac_f16_16x16x64_f16_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.half, false, false, .f16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.half, false, false, .f16⟩ flags controls d a b index

/-- `V_SWMMAC_BF16_16X16X64_BF16`, Wave32: `swmmacMirror ⟨.half, true, true, .bf16⟩` (packed BF16 D).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:73-77 @ e74d2436 -/
def rj_arith_v_swmmac_bf16_16x16x64_bf16_w32 : Mirror := swmmacMirror ⟨.half, true, true, .bf16⟩

theorem rj_arith_v_swmmac_bf16_16x16x64_bf16_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 1) :
    rj_arith_v_swmmac_bf16_16x16x64_bf16_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .bf16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.half, true, true, .bf16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.half, true, true, .bf16⟩ flags controls d a b index

/-- `V_SWMMAC_BF16F32_16X16X64_BF16`, Wave32: `swmmacMirror ⟨.half, true, true, .bf16F32⟩` (FP32 D read
from 8 VGPRs, packed BF16 written to the first 4).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:79-84 @ e74d2436 -/
def rj_arith_v_swmmac_bf16f32_16x16x64_bf16_w32 : Mirror := swmmacMirror ⟨.half, true, true, .bf16F32⟩

theorem rj_arith_v_swmmac_bf16f32_16x16x64_bf16_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 1) :
    rj_arith_v_swmmac_bf16f32_16x16x64_bf16_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .bf16 (nanFree flags false) (fun e => decide (e < 8)) <$>
        swmmacFloat ⟨.half, true, true, .bf16F32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.half, true, true, .bf16F32⟩ flags controls d a b index

/-- `V_SWMMAC_F32_16X16X128_FP8_FP8`, Wave32: `swmmacMirror ⟨.fp8, false, false, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:86-91 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x128_fp8_fp8_w32 : Mirror := swmmacMirror ⟨.fp8, false, false, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x128_fp8_fp8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f32_16x16x128_fp8_fp8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, false, false, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, false, false, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F16_16X16X128_FP8_FP8`, Wave32: `swmmacMirror ⟨.fp8, false, false, .f16⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:93-98 @ e74d2436 -/
def rj_arith_v_swmmac_f16_16x16x128_fp8_fp8_w32 : Mirror := swmmacMirror ⟨.fp8, false, false, .f16⟩

theorem rj_arith_v_swmmac_f16_16x16x128_fp8_fp8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f16_16x16x128_fp8_fp8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, false, false, .f16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, false, false, .f16⟩ flags controls d a b index

/-- `V_SWMMAC_F32_16X16X128_FP8_BF8`, Wave32: `swmmacMirror ⟨.fp8, false, true, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:100-105 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x128_fp8_bf8_w32 : Mirror := swmmacMirror ⟨.fp8, false, true, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x128_fp8_bf8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f32_16x16x128_fp8_bf8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, false, true, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, false, true, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F16_16X16X128_FP8_BF8`, Wave32: `swmmacMirror ⟨.fp8, false, true, .f16⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:107-112 @ e74d2436 -/
def rj_arith_v_swmmac_f16_16x16x128_fp8_bf8_w32 : Mirror := swmmacMirror ⟨.fp8, false, true, .f16⟩

theorem rj_arith_v_swmmac_f16_16x16x128_fp8_bf8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f16_16x16x128_fp8_bf8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, false, true, .f16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, false, true, .f16⟩ flags controls d a b index

/-- `V_SWMMAC_F32_16X16X128_BF8_FP8`, Wave32: `swmmacMirror ⟨.fp8, true, false, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:114-119 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x128_bf8_fp8_w32 : Mirror := swmmacMirror ⟨.fp8, true, false, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x128_bf8_fp8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f32_16x16x128_bf8_fp8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, true, false, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, true, false, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F16_16X16X128_BF8_FP8`, Wave32: `swmmacMirror ⟨.fp8, true, false, .f16⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:121-126 @ e74d2436 -/
def rj_arith_v_swmmac_f16_16x16x128_bf8_fp8_w32 : Mirror := swmmacMirror ⟨.fp8, true, false, .f16⟩

theorem rj_arith_v_swmmac_f16_16x16x128_bf8_fp8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f16_16x16x128_bf8_fp8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, true, false, .f16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, true, false, .f16⟩ flags controls d a b index

/-- `V_SWMMAC_F32_16X16X128_BF8_BF8`, Wave32: `swmmacMirror ⟨.fp8, true, true, .f32⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:128-133 @ e74d2436 -/
def rj_arith_v_swmmac_f32_16x16x128_bf8_bf8_w32 : Mirror := swmmacMirror ⟨.fp8, true, true, .f32⟩

theorem rj_arith_v_swmmac_f32_16x16x128_bf8_bf8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 8) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f32_16x16x128_bf8_bf8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, true, true, .f32⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, true, true, .f32⟩ flags controls d a b index

/-- `V_SWMMAC_F16_16X16X128_BF8_BF8`, Wave32: `swmmacMirror ⟨.fp8, true, true, .f16⟩`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:135-140 @ e74d2436 -/
def rj_arith_v_swmmac_f16_16x16x128_bf8_bf8_w32 : Mirror := swmmacMirror ⟨.fp8, true, true, .f16⟩

theorem rj_arith_v_swmmac_f16_16x16x128_bf8_bf8_w32_eq (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) 2) :
    rj_arith_v_swmmac_f16_16x16x128_bf8_bf8_w32 (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out .f16 (nanFree flags false) (fun _ => true) <$>
        swmmacFloat ⟨.fp8, true, true, .f16⟩ flags controls d a b index :=
  swmmacMirror_eq ⟨.fp8, true, true, .f16⟩ flags controls d a b index

namespace Wmma1250

/-- The registry of the gfx1250 floating-point WMMA/SWMMAC entry points (42 mirrors).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:36-76,250-267,486-631 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_wmma_f32_16x16x4_f32_w32, rj_arith_v_wmma_f64_16x16x4_f64_w32,
    rj_arith_v_wmma_f32_16x16x32_f16_w32, rj_arith_v_wmma_f32_16x16x32_bf16_w32,
    rj_arith_v_wmma_f16_16x16x32_f16_w32, rj_arith_v_wmma_bf16_16x16x32_bf16_w32,
    rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32,
    rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32, rj_arith_v_wmma_f16_16x16x64_fp8_fp8_w32,
    rj_arith_v_wmma_f32_16x16x64_fp8_bf8_w32, rj_arith_v_wmma_f16_16x16x64_fp8_bf8_w32,
    rj_arith_v_wmma_f32_16x16x64_bf8_fp8_w32, rj_arith_v_wmma_f16_16x16x64_bf8_fp8_w32,
    rj_arith_v_wmma_f32_16x16x64_bf8_bf8_w32, rj_arith_v_wmma_f16_16x16x64_bf8_bf8_w32,
    rj_arith_v_wmma_f32_16x16x128_fp8_fp8_w32, rj_arith_v_wmma_f16_16x16x128_fp8_fp8_w32,
    rj_arith_v_wmma_f32_16x16x128_fp8_bf8_w32, rj_arith_v_wmma_f16_16x16x128_fp8_bf8_w32,
    rj_arith_v_wmma_f32_16x16x128_bf8_fp8_w32, rj_arith_v_wmma_f16_16x16x128_bf8_fp8_w32,
    rj_arith_v_wmma_f32_16x16x128_bf8_bf8_w32, rj_arith_v_wmma_f16_16x16x128_bf8_bf8_w32,
    rj_arith_v_wmma_f32_16x16x128_f8f6f4_w32, rj_arith_v_wmma_f32_32x16x128_f4_w32,
    rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32,
    rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32,
    rj_arith_v_wmma_scale_f32_32x16x128_f4_w32, rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32,
    rj_arith_v_swmmac_f32_16x16x64_f16_w32, rj_arith_v_swmmac_f32_16x16x64_bf16_w32,
    rj_arith_v_swmmac_f16_16x16x64_f16_w32, rj_arith_v_swmmac_bf16_16x16x64_bf16_w32,
    rj_arith_v_swmmac_bf16f32_16x16x64_bf16_w32,
    rj_arith_v_swmmac_f32_16x16x128_fp8_fp8_w32, rj_arith_v_swmmac_f16_16x16x128_fp8_fp8_w32,
    rj_arith_v_swmmac_f32_16x16x128_fp8_bf8_w32, rj_arith_v_swmmac_f16_16x16x128_fp8_bf8_w32,
    rj_arith_v_swmmac_f32_16x16x128_bf8_fp8_w32, rj_arith_v_swmmac_f16_16x16x128_bf8_fp8_w32,
    rj_arith_v_swmmac_f32_16x16x128_bf8_bf8_w32, rj_arith_v_swmmac_f16_16x16x128_bf8_bf8_w32]

theorem registry_length : registry.length = 42 := rfl

end Wmma1250

end RjArith.Api
