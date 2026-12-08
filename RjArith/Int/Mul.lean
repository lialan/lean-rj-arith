-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Integer multiply (low and high halves)

`V_MUL_LO_U32`, `V_MUL_HI_U32`, `V_MUL_HI_I32` (32-bit factors) and `V_MUL_{I32_I24,
HI_I32_I24, U32_U24, HI_U32_U24}` (24-bit factors). `integerMulLane` is one lane of
`multiply<Bits, Signed, High>`, `integerMul` the Wave32 template (DPP routes A for the 24-bit
forms through `execute_dpp`; the 32-bit forms reject bits 32..63), `integerMulWave64` the Wave64
template `multiply_wave64` (`Dpp.wave64Halves`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:518-551 @ e74d2436
-/
namespace RjArith.Int

open Wide ArithBits in
/-- One lane of `multiply<Bits, Signed, High>`: the 64-bit product of the low `bits` bits of
`a` and `b` (sign-extended, or masked for unsigned forms); CLAMP (accepted only by the low 24-bit
forms) saturates it to the signed or unsigned 32-bit range; the result is its low or high word.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:58-78 @ e74d2436 -/
def integerMulLane (bits : Nat) (signed high clamp : Bool) (a b : BitVec 32) : BitVec 32 :=
  let product : BitVec 64 :=
    if signed then
      let value := extendInteger bits true a * extendInteger bits true b
      if clamp then sclamp value int32Min int32Max else value
    else
      let inputMask : BitVec 32 := if bits == 24 then 0x00ffffff else 0xffffffff
      let p := (a &&& inputMask).setWidth 64 * (b &&& inputMask).setWidth 64
      if clamp then uminimum p uint32Max else p
  if high then product.extractLsb' 32 32 else product.extractLsb' 0 32

/-- `multiply<Bits, Signed, High>` on one Wave32. With bits 32..63 set the 32-bit forms fail and
the 24-bit forms run through `execute_dpp` (`Dpp.dispatch`, routing A). The low 32 bits are
validated (CLAMP accepted only by the low 24-bit forms), an empty EXEC changes nothing, and
active lanes get `integerMulLane`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:22-85 @ e74d2436 -/
def integerMul (bits : Nat) (signed high : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  if mode >>> 32 != 0 && bits != 24 then .error .invalidFlags
  else
    Dpp.dispatch exec mode a fun mode exec a => do
      let known : BitVec 64 := if bits == 24 && !high then aluClamp else 0
      validate flags (mode &&& ~~~known)
      if exec == 0 then return d
      let clamp := mode &&& aluClamp != 0
      return Vgpr.mapExec exec d fun i => integerMulLane bits signed high clamp a[i] b[i]

/-- `multiply_wave64<Bits, Signed, High>`: validate all controls with EXEC 0, keep `d` for an
empty EXEC, then run `integerMul` on both halves, each with its own two DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:89-116 @ e74d2436 -/
def integerMulWave64 (bits : Nat) (signed high : Bool) (flags mode exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      integerMul bits signed high flags mode exec (d.half h) (a.half h) (b.half h))
    Vgpr.ofHalves

/-! ## Lane facts -/

/-- The unsigned 32-bit high and low halves together are the full 64-bit product. -/
theorem integerMulLane_hi_lo (a b : BitVec 32) :
    integerMulLane 32 false true false a b ++ integerMulLane 32 false false false a b =
      a.setWidth 64 * b.setWidth 64 := by
  simp only [integerMulLane]
  bv_decide

/-- The low half of a 32-bit product is the wrapping 32-bit product. -/
theorem integerMulLane_lo (a b : BitVec 32) : integerMulLane 32 false false false a b = a * b := by
  simp only [integerMulLane]
  bv_decide

end RjArith.Int
