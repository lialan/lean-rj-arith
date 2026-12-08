-- SPDX-License-Identifier: MIT
import RjArith.Core.Dpp
import RjArith.Amdgpu.Modifiers

/-!
# Cube-map face selection and coordinates

`V_CUBEID_F32`, `V_CUBESC_F32`, `V_CUBETC_F32` and `V_CUBEMA_F32` (`graphics/cube.cpp`). The
model is integer-only in every semantics mode: source ABS/NEG on the raw bits, subnormal
magnitudes compared as zero, the major axis chosen with ties Z before Y before X, then a bitwise
OMOD and CLAMP. Two targets share the template: RDNA3 (`Rdna3 = true`, the unsuffixed entries)
accepts DX10_CLAMP_OFF, drops OMOD in IEEE mode and quiets result NaNs only in IEEE mode; gfx12
(`_gfx12`) always quiets result NaNs.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:1-381 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-- The four cube operations (`rocjitsu::arith::Cube`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.h:1-40 @ e74d2436 -/
inductive Cube where
  | id
  | sc
  | tc
  | ma
  deriving DecidableEq, Repr

/-- The magnitude used for cube comparisons, with subnormals as zero (`cube_magnitude`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:19-24 @ e74d2436 -/
def cubeMagnitude (raw : BitVec 32) : BitVec 32 :=
  let magnitude := raw &&& 0x7fffffff
  if magnitude < 0x00800000 then 0 else magnitude

/-- The directed-overflow result of sign `sign` (`cube_overflow`): the largest finite value when
the guest rounding does not overflow to infinity for that sign, else infinity.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:26-30 @ e74d2436 -/
def cubeOverflow (sign : BitVec 32) (rounding : RoundingMode) : BitVec 32 :=
  sign ||| (if rounding.overflowsToInf (sign != 0) then 0x7f800000 else 0x7f7fffff)

/-- Source ABS then NEG of a cube operand (the modifier bits of operand A shifted by `k`). -/
def cubeInput (bits : BitVec 32) (mode : BitVec 64) (k : Nat) : BitVec 32 :=
  let bits := if (mode >>> k) &&& aluAbsA != 0 then bits &&& 0x7fffffff else bits
  if (mode >>> k) &&& aluNegA != 0 then bits ^^^ 0x80000000 else bits

/-- One lane of a cube operation (`cube_value<Op>`): source modifiers; the major axis (Z when its
magnitude is at least X's and Y's and no magnitude is a NaN, else Y when at least X's, else X);
the face id, the S or T coordinate, or twice the major axis (`MA`, exponent plus one with the
directed-overflow rule; infinities and NaNs kept, zero magnitudes give `+0` or, rounding down,
the signed zero); result NaNs quieted when `quietNaN`; bitwise OMOD (zero exponents `+0`,
halving the smallest normal binade a signed zero, overflow per `cubeOverflow`); CLAMP, which
leaves NaNs alone unless `clampNaN`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:32-96 @ e74d2436 -/
def cubeValue (op : Cube) (x y z : BitVec 32) (mode : BitVec 64) (quietNaN clampNaN : Bool)
    (rounding : RoundingMode) : BitVec 32 :=
  let x := cubeInput x mode 0
  let y := cubeInput y mode 1
  let z := cubeInput z mode 2
  let ax := cubeMagnitude x
  let ay := cubeMagnitude y
  let az := cubeMagnitude z
  let zAxis := az ≤ 0x7f800000 && ax ≤ 0x7f800000 && ay ≤ 0x7f800000 && az ≥ ax && az ≥ ay
  let yAxis := ay ≤ 0x7f800000 && ax ≤ 0x7f800000 && ay ≥ ax
  let major := if zAxis then z else if yAxis then y else x
  let magnitude := cubeMagnitude major
  let negative := major >>> 31 != 0 && magnitude != 0 && magnitude ≤ 0x7f800000
  let sign : BitVec 32 := if negative then 0x80000000 else 0
  let result : BitVec 32 := match op with
    | .id =>
      if zAxis then (if negative then 0x40a00000 else 0x40800000)
      else if yAxis then (if negative then 0x40400000 else 0x40000000)
      else (if negative then 0x3f800000 else 0)
    | .sc => if zAxis then x ^^^ sign else if yAxis then x else z ^^^ sign ^^^ 0x80000000
    | .tc => if !zAxis && yAxis then z ^^^ sign else y ^^^ 0x80000000
    | .ma =>
      if magnitude == 0 then (if rounding == .towardNeg then major &&& 0x80000000 else 0)
      else if magnitude ≥ 0x7f800000 then major
      else if magnitude ≥ 0x7f000000 then cubeOverflow (major &&& 0x80000000) rounding
      else major + 0x00800000
  let result := if quietNaN && result &&& 0x7fffffff > 0x7f800000 then result ||| 0x00400000
    else result
  let omod := omodField mode
  let result :=
    if omod = 0 then result
    else
      let exponent := result &&& 0x7f800000
      let outputSign := result &&& 0x80000000
      if exponent == 0 then 0
      else if exponent == 0x7f800000 then result
      else if omod = 3 then (if exponent == 0x00800000 then outputSign else result - 0x00800000)
      else if exponent ≥ 0x7f800000 - BitVec.ofNat 32 (omod * 0x00800000) then
        cubeOverflow outputSign rounding
      else result + BitVec.ofNat 32 (omod * 0x00800000)
  if mode &&& aluClamp != 0 && (clampNaN || result &&& 0x7fffffff ≤ 0x7f800000) then
    if result >>> 31 != 0 || result > 0x7f800000 then 0
    else if result > 0x3f800000 then 0x3f800000
    else result
  else result

/-- `execute<Op, Rdna3>`: DPP routes A (`Dpp.dispatch`); RDNA3 drops OMOD in IEEE mode; the low
nine modifier bits, the guest rounding, IEEE mode, input/output flushing (both ignored: cube
comparisons always flush) and, on RDNA3, DX10_CLAMP_OFF are accepted; an empty EXEC changes
nothing; active lanes get `cubeValue`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:98-153 @ e74d2436 -/
def cube (op : Cube) (rdna3 : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let mode := if rdna3 && flags &&& fpIeeeMode != 0 then mode &&& ~~~aluOmodMask else mode
    validate flags (mode &&& ~~~0x1ff)
      (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
        (if rdna3 then fpDx10ClampOff else 0))
    if exec == 0 then return d
    let g := GuestFp.ofFlags flags
    let quietNaN := !rdna3 || g.ieee
    return Vgpr.mapExec exec d fun i =>
      cubeValue op a[i] b[i] c[i] mode quietNaN (!g.dx10ClampOff) g.rounding

/-- `execute_wave64<Op, Rdna3>`: validate with EXEC 0, keep D for an empty EXEC, then each
32-lane half with its own two DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:155-183 @ e74d2436 -/
def cubeWave64 (op : Cube) (rdna3 : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => cube op rdna3 flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The public Wave32 entries: Compatibility resolves to strict, reserved semantics are
rejected, then `cube` (the semantics mode does not change the model).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:187-197 @ e74d2436 -/
def cubeEntry (op : Cube) (rdna3 : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags ← resolveAndValidate flags semStrict
  cube op rdna3 flags mode exec d a b c

/-- The public Wave64 entries: as `cubeEntry`, then `cubeWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:237-247 @ e74d2436 -/
def cubeEntryWave64 (op : Cube) (rdna3 : Bool) (flags mode exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) := do
  let flags ← resolveAndValidate flags semStrict
  cubeWave64 op rdna3 flags mode exec d a b c

/-! ## Examples -/

/-- Face ids and coordinates of the three axes, ties Z before Y before X, NaN quieting per target,
the `MA` doubling and its directed overflow, OMOD and CLAMP. -/
theorem cubeValue_examples :
    cubeValue .id 0x3f800000 0x3f800000 0x3f800000 0 true true .nearestEven = 0x40800000 ∧
    cubeValue .id 0x3f800000 0xbf800000 0x00000000 0 true true .nearestEven = 0x40400000 ∧
    cubeValue .id 0xc0000000 0x3f800000 0x00000000 0 true true .nearestEven = 0x3f800000 ∧
    cubeValue .sc 0x3f000000 0x3e800000 0xbf800000 0 true true .nearestEven = 0xbf000000 ∧
    cubeValue .tc 0x3f000000 0x3f800000 0x3e800000 0 true true .nearestEven = 0x3e800000 ∧
    cubeValue .ma 0x3f000000 0x3e800000 0xbf800000 0 true true .nearestEven = 0xc0000000 ∧
    cubeValue .ma 0x7f000000 0 0 0 true true .nearestEven = 0x7f800000 ∧
    cubeValue .ma 0x7f000000 0 0 0 true true .towardZero = 0x7f7fffff ∧
    cubeValue .sc 0x3f800000 0 0x7f800001 0 true true .nearestEven = 0xffc00001 ∧
    cubeValue .sc 0x3f800000 0 0x7f800001 0 false true .nearestEven = 0xff800001 ∧
    cubeValue .ma 0x3f800000 0 0 aluOmodHalf true true .nearestEven = 0x3f800000 ∧
    cubeValue .ma 0x3f800000 0 0 aluClamp true true .nearestEven = 0x3f800000 ∧
    cubeValue .sc 0x3f800000 0 0x7f800001 aluClamp false false .nearestEven = 0xff800001 ∧
    cubeValue .sc 0x3f800000 0 0x7f800001 aluClamp false true .nearestEven = 0 := by
  decide +kernel

end RjArith.Amdgpu.Graphics
