-- SPDX-License-Identifier: MIT
import RjArith.Float.Host

/-!
# AMDGPU floating-point policies

The guest controls and per-target choices that rj-arith's FP kernels apply on top of the generic
layer (`RjArith.Float`), as explicit, named values:

- `GuestFp`: the guest FP controls of `flags` (rounding, input/output denormal flushing, IEEE
  mode, DX10_CLAMP_OFF, FP16_OVFL, the FP16 input-denormal override), decoded once per call:
  kernels pass this record to every helper and test raw `flags` only for validation and the
  semantics mode;
- NaN policies: `fmaNaN` (the FMA NaN order A, B, C with quieting unless RDNA3 runs without IEEE
  mode), `defaultNaNF32` (the result of invalid operations), and `SelectionNaN` (the NaN rules
  of the min/max families);
- `Fp32Target`: the template parameters of the FP32 families (`Rdna3`, `Gfx1250`);
- the order of modifiers (`RjArith.Amdgpu.Modifiers`): source ABS, then NEG, then input flushing;
  output OMOD, then CLAMP; RDNA3 drops OMOD unless output denormals are flushed outside IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-77 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:61-93 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:19-63 @ e74d2436
-/
namespace RjArith.Amdgpu
open RjArith.Float

/-- The guest FP controls of `flags`, decoded once per call (`GuestFp.ofFlags`). FP kernels take
this record for every guest-control decision and read raw `flags` only for validation and the
semantics mode (`RjArith.Core.Flags`: `validate`, `resolveCompatibility`, `isExact`,
`reportsFpStatus`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-77 @ e74d2436 -/
structure GuestFp where
  /-- `RJ_ARITH_FP_ROUND_*`: rounding of results. -/
  rounding : RoundingMode
  /-- `RJ_ARITH_FP_FLUSH_INPUT_DENORMALS`: subnormal sources read as zeros of their sign. -/
  flushIn : Bool
  /-- `RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS`: tiny results become zeros of their sign. -/
  flushOut : Bool
  /-- `RJ_ARITH_FP_IEEE_MODE`: NaN quieting and signaling-NaN priority (`MODE.IEEE`). -/
  ieee : Bool
  /-- `RJ_ARITH_FP_DX10_CLAMP_OFF`: CLAMP keeps NaNs instead of making them +0 (RDNA3). -/
  dx10ClampOff : Bool
  /-- `RJ_ARITH_FP16_OVFL`: FP16 overflow saturates. -/
  fp16Ovfl : Bool
  /-- `RJ_ARITH_FP_INPUT_DENORMALS_F16_*`: the FP16 input flush, `none` for the invalid
  encoding 3. -/
  flushInF16 : Option Bool
  deriving DecidableEq, Repr

/-- Decode the guest FP controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-77 @ e74d2436 -/
def GuestFp.ofFlags (flags : BitVec 64) : GuestFp :=
  let fields := FlagFields.decode flags
  { rounding := .ofGuest fields.rounding
    flushIn := fields.flushInputDenormals
    flushOut := fields.flushOutputDenormals
    ieee := fields.ieeeMode
    dx10ClampOff := fields.dx10ClampOff
    fp16Ovfl := fields.fp16Ovfl
    flushInF16 := match fields.inputDenormalsF16 with
      | .inherit => some fields.flushInputDenormals
      | .flush => some true
      | .preserve => some false
      | .invalid => none }

/-! ## Targets -/

/-- The target parameters of the FP32 families (`binary<Op, Rdna3>`,
`binary_policy<Op, Rdna3, Gfx1250>`, `fma<Rdna3>`):

- `isRdna3`: gfx11 rules (also used by the gfx942 legacy MIN/MAX entries): DX10_CLAMP_OFF is
  accepted, OMOD applies only with output flushing outside IEEE mode, FMA NaNs are quieted only in
  IEEE mode, the inherited MUL classifier, SDWA output processing;
- `isGfx1250`: strict semantics rejected, range-only MUL causes in Compatibility, no ADD/SUB causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:118-148 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:309-345 @ e74d2436 -/
structure Fp32Target where
  isRdna3 : Bool
  isGfx1250 : Bool
  deriving DecidableEq, Repr

namespace Fp32Target
/-- gfx11 (RDNA3) entries: the unsuffixed `trapsts` forms and `rj_arith_v_fma_f32_w32`. -/
def gfx11 : Fp32Target := ⟨true, false⟩
/-- The gfx942 legacy MIN/MAX entries, which instantiate the RDNA3 template. -/
def gfx942Legacy : Fp32Target := ⟨true, false⟩
/-- gfx12 (RDNA4) entries: `_gfx12` and unsuffixed `excp_flag_user` forms. -/
def gfx12 : Fp32Target := ⟨false, false⟩
/-- gfx1250 entries. -/
def gfx1250 : Fp32Target := ⟨false, true⟩
end Fp32Target

/-! ## NaN policies -/

/-- The AMDGPU default NaN, the result of invalid FP32 operations (`0xffc00000`). -/
def defaultNaNF32 : BitVec 32 := 0xffc00000

/-- The FMA NaN policy of `fma_value_f32` (rocjitsu `shared/fp_mode.h`): an invalid product
(0 × ∞) gives `defaultNaNF32` before any NaN operand is looked at; otherwise the first NaN of
A, B, C, quieted unless the target is RDNA3 without IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:61-72 @ e74d2436 -/
def fmaNaN (t : Fp32Target) (g : GuestFp) : NaNRule .f32 :=
  { quiet := !t.isRdna3 || g.ieee }

/-- NaN rules of the binary selections (`minmax`, `minmax_legacy`). All order `-0` below `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:19-63 @ e74d2436 -/
inductive SelectionNaN where
  /-- `MIN_NUM`/`MAX_NUM`: a NaN, even signaling, loses to a number; two NaNs give A quieted. -/
  | number
  /-- `MINIMUM`/`MAXIMUM`: the first NaN in source order, quieted. -/
  | propagate
  /-- Legacy `MIN`/`MAX`: in IEEE mode a signaling NaN wins (A before B), quieted; two NaNs give
  A (`firstNaN`, RDNA3) or B (CDNA3/4) unchanged; a lone NaN loses to the number. -/
  | legacy (firstNaN : Bool)
  deriving DecidableEq, Repr

/-- The guest controls read only bits 19..27 of `flags`. -/
theorem GuestFp.ofFlags_congr {a b : BitVec 64} (h : a.extractLsb' 19 9 = b.extractLsb' 19 9) :
    GuestFp.ofFlags a = GuestFp.ofFlags b := by
  have h19 : a.getLsbD 19 = b.getLsbD 19 := by bv_decide
  have h20 : a.getLsbD 20 = b.getLsbD 20 := by bv_decide
  have h21 : a.getLsbD 21 = b.getLsbD 21 := by bv_decide
  have h22 : a.getLsbD 22 = b.getLsbD 22 := by bv_decide
  have h23 : a.getLsbD 23 = b.getLsbD 23 := by bv_decide
  have h24 : a.extractLsb' 24 2 = b.extractLsb' 24 2 := by bv_decide
  have h26 : a.extractLsb' 26 2 = b.extractLsb' 26 2 := by bv_decide
  simp only [GuestFp.ofFlags, FlagFields.decode, h19, h20, h21, h22, h23, h24, h26]

/-- Resolving Compatibility to a mode (`resolveCompatibility flags s`, `s` inside the semantics
field) keeps the guest controls: a kernel may decode them before or after resolving. -/
theorem GuestFp.ofFlags_resolveCompatibility (flags s : BitVec 64)
    (hs : s &&& ~~~semanticsMask = 0) :
    GuestFp.ofFlags (resolveCompatibility flags s) = GuestFp.ofFlags flags := by
  apply GuestFp.ofFlags_congr
  unfold resolveCompatibility semanticsMask at *
  split <;> bv_decide

/-- `withoutFpStatus` keeps the guest controls. -/
theorem GuestFp.ofFlags_withoutFpStatus (flags : BitVec 64) :
    GuestFp.ofFlags (withoutFpStatus flags) = GuestFp.ofFlags flags := by
  apply GuestFp.ofFlags_congr
  unfold withoutFpStatus semanticsMask semStrict
  split <;> bv_decide

/-- `GuestFp.ofFlags_resolveCompatibility` for strict, the resolution of the FP32 entries. -/
theorem GuestFp.ofFlags_resolveStrict (flags : BitVec 64) :
    GuestFp.ofFlags (resolveCompatibility flags semStrict) = GuestFp.ofFlags flags :=
  GuestFp.ofFlags_resolveCompatibility flags semStrict (by decide)

theorem GuestFp.ofFlags_examples :
    (GuestFp.ofFlags 0x3700000).rounding = .towardZero ∧
    (GuestFp.ofFlags 0x3700000).flushIn = true ∧ (GuestFp.ofFlags 0x3700000).flushOut = true ∧
    (GuestFp.ofFlags 0x3700000).ieee = true ∧ (GuestFp.ofFlags 0x0c000000).flushInF16 = none ∧
    (GuestFp.ofFlags 0x04000000).flushInF16 = some true ∧
    (GuestFp.ofFlags 0x2000000).rounding = .towardNeg := by
  decide +kernel

end RjArith.Amdgpu
