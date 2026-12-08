-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Trig
import RjArith.Amdgpu.Math.Tanh

/-!
# gfx1250 BF16 transcendentals

The kernel of `src/math/bf16_gfx1250.cpp` at CPU level 0: BF16 RCP, RSQ, SQRT, EXP, LOG, SIN,
COS and TANH. The selected BF16 half of A is widened to FP32, the inherited FP32 models
(`RjArith.Amdgpu.Math.Models`, quieting NaNs; SIN/COS through `trigEvaluate` with denormals kept)
evaluate it, and `bf16Narrow` scales (host FP32 multiply), clamps and truncates the result to
BF16. TANH calls glibc `tanhf` (gap G1, `tanhBits`). Guest rounding and flushing are accepted and
ignored; no FP status is produced.
Upstream: emulation/rocjitsu/lib/arith/src/math/bf16_gfx1250.cpp:1-225 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float
open UnaryLane HalfLane

/-- The BF16 operations (`Bf16MathOp`).
Upstream: emulation/rocjitsu/lib/arith/src/math/x86_64/bf16_math.h:13 @ e74d2436 -/
inductive Bf16Op where
  | rcp
  | rsq
  | sqrt
  | exp
  | log
  | sin
  | cos
  | tanh
  deriving DecidableEq, Repr

/-- `evaluate<Op>`: the inherited FP32 model of an operation, quieting signaling NaNs.
Upstream: emulation/rocjitsu/lib/arith/src/math/bf16_gfx1250.cpp:26-46 @ e74d2436 -/
def bf16Evaluate (op : Bf16Op) (bits : BitVec 32) : Except RjError (BitVec 32) :=
  match op with
  | .rcp => pure (rcpF32Bits bits true)
  | .rsq => pure (rsqF32Bits bits true)
  | .sqrt => pure (sqrtF32Bits bits true)
  | .exp => pure (expF32Bits bits true)
  | .log => pure (logF32Bits bits true)
  | .sin => pure (trigEvaluate bits false 3 true)
  | .cos => pure (trigEvaluate bits true 3 true)
  | .tanh => tanhBits bits

/-- `narrow(bits, mode)`: OMOD as a host FP32 multiply by 2, 4 or 0.5 with subnormal results
flushed to `+0`; CLAMP (negative values and NaNs to `+0`, above one to one); truncation to the
upper 16 bits; with OMOD, BF16 results below the smallest normal become `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/math/bf16_gfx1250.cpp:74-96 @ e74d2436 -/
def bf16Narrow (bits : BitVec 32) (mode : BitVec 64) : BitVec 16 :=
  let omod := omodField mode
  let bits :=
    if omod ≠ 0 then
      let scale : BitVec 32 := if omod = 3 then 0x3f000000 else if omod = 2 then 0x40800000
        else 0x40000000
      let scaled := Host.mulF32 bits scale
      if scaled &&& 0x7fffffff < 0x800000 then 0 else scaled
    else bits
  let bits :=
    if mode &&& aluClamp != 0 then
      if bits &&& 0x80000000 != 0 || bits &&& 0x7fffffff > 0x7f800000 then 0
      else if bits > 0x3f800000 then 0x3f800000
      else bits
    else bits
  let result : BitVec 16 := (bits >>> 16).setWidth 16
  if omod ≠ 0 && result &&& 0x7fff < 0x80 then 0 else result

/-- `run<Op>` on one Wave32: Compatibility resolves to loose; validation (A modifiers, half
selections, OMOD, CLAMP; guest rounding, IEEE, flushing); strict semantics rejected; an empty
EXEC changes nothing; then on every active lane the selected BF16 half of A widened to FP32,
ABS, NEG, `bf16Evaluate`, `bf16Narrow`, written to the selected half of D.
Upstream: emulation/rocjitsu/lib/arith/src/math/bf16_gfx1250.cpp:98-168 @ e74d2436 -/
def bf16Run (op : Bf16Op) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (mode &&& ~~~(aluAbsA ||| aluNegA ||| aluHighA ||| aluHighD ||| aluOmodMask |||
      aluClamp))
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return .unchanged d
  let d ← mapExecM exec d fun i => do
    let bits : BitVec 32 := (a[i] >>> if mode &&& aluHighA != 0 then 16 else 0) <<< 16
    let bits := if mode &&& aluAbsA != 0 then bits &&& 0x7fffffff else bits
    let bits := if mode &&& aluNegA != 0 then bits ^^^ 0x80000000 else bits
    let r ← bf16Evaluate op bits
    pure (writeHalf mode d[i] (bf16Narrow r mode))
  return ⟨d, exec, 0⟩

/-! ## Checks -/

-- OMOD ×2 of 1.0; CLAMP makes a NaN +0; narrowing truncates; with OMOD a subnormal result is +0.
-- RCP(2) = 0.5 through the FP32 model; TANH is gap G1.
example : bf16Narrow 0x3f800000 aluOmod2 = 0x4000 := by decide +kernel
example : bf16Narrow 0x7fc00000 aluClamp = 0 := by decide +kernel
example : bf16Narrow 0x3fffffff 0 = 0x3fff := by decide +kernel
example : bf16Narrow 0x00ff0000 aluOmodHalf = 0 := by decide +kernel
example : (bf16Evaluate .rcp 0x40000000).toOption = some 0x3f000000 := by decide +kernel
example : bf16Evaluate .tanh 0x3f800000 matches .error (.notTranslated "G1 tanhf") := by
  decide +kernel

end RjArith.Amdgpu.Math
