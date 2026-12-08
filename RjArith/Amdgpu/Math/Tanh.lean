-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.HalfUnary

/-!
# gfx1250 TANH (FP32 and FP16)

The kernel of `src/math/tanh_gfx1250.cpp` at CPU level 0. Upstream evaluates glibc `tanhf`
(`__builtin_tanhf`) in every supported mode (loose and Compatibility, which resolves to loose;
strict modes are rejected). That is gap G1 (SPEC §10/§11 decision 3): an active lane whose input
is not a NaN gives `RjError.notTranslated "G1 tanhf"`. NaN inputs are quieted without calling
`tanhf`, so calls whose active lanes all hold NaNs, empty EXEC and every validation error are
computed.
Upstream: emulation/rocjitsu/lib/arith/src/math/tanh_gfx1250.cpp:1-117 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float
open RjArith.Float.Half (f16ToF32 floatToF16)
open UnaryLane HalfLane

/-- `tanh_bits`: a NaN input is quieted; any other input calls glibc `tanhf` (gap G1).
Upstream: emulation/rocjitsu/lib/arith/src/math/tanh_gfx1250.cpp:20-26 @ e74d2436 -/
def tanhBits (bits : BitVec 32) : Except RjError (BitVec 32) :=
  if bits &&& 0x7fffffff > 0x7f800000 then pure (bits ||| 0x400000)
  else throw (.notTranslated "G1 tanhf")

/-- `run<Half>`: Compatibility resolves to loose; validation (A modifiers, OMOD, CLAMP and, for
FP16, the half selections; guest rounding, IEEE, flushing); strict semantics rejected; an empty
EXEC changes nothing; then on every active lane the (widened) input with ABS and NEG,
`tanhBits`, for FP16 narrowing to nearest (saturating under FP16_OVFL), and the selection
output modifiers in the guest rounding; FP16 writes the selected half of D.
Upstream: emulation/rocjitsu/lib/arith/src/math/tanh_gfx1250.cpp:28-117 @ e74d2436 -/
def tanhRun (half : Bool) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  let flags := resolveCompatibility flags semLoose
  let controls := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp |||
    if half then aluHighA ||| aluHighD else 0
  validate flags (mode &&& ~~~controls)
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  let mode := mode &&& 0xffffffff
  let d ← mapExecM exec d fun i => do
    let bits := if half then f16ToF32 (readHalf mode a[i]) else a[i]
    let bits := if mode &&& aluAbsA != 0 then bits &&& 0x7fffffff else bits
    let bits := if mode &&& aluNegA != 0 then bits ^^^ 0x80000000 else bits
    let bits ← tanhBits bits
    if half then
      let h := floatToF16 bits g.fp16Ovfl
      pure (writeHalf mode d[i] (selectionOutput .f16 h mode g))
    else pure (selectionOutput .f32 bits mode g)
  return ⟨d, exec, 0⟩

/-! ## Checks -/

-- A signaling NaN is quieted without `tanhf`; any other input is gap G1. An FP16 NaN in the low
-- half of A goes to the high half of D (`ALU_HIGH_D`), keeping the low half. Strict semantics are
-- rejected.
example : (tanhBits 0x7f800001).toOption = some 0x7fc00001 := by decide +kernel
example : tanhBits 0x3f800000 matches .error (.notTranslated "G1 tanhf") := by decide +kernel
example : (tanhRun true semLoose 1 aluHighD (Vector.replicate 32 0x12345678)
    (Vector.replicate 32 0x7e01)).toOption.map (·.d[0]) = some 0x7e015678 := by decide +kernel
example : tanhRun false semStrict 1 0 (Vector.replicate 32 0) (Vector.replicate 32 0) matches
    .error .unsupportedSemantics := by decide +kernel

end RjArith.Amdgpu.Math
