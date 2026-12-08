-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Guest MODE setters (`guest_mode.cpp`)

`S_ROUND_MODE` and `S_DENORM_MODE` replace the rounding bits `[3:0]` or the denormal bits
`[7:4]` of the guest MODE register with `immediate[3:0]` and keep every other bit. The register
pointer is optional; a null pointer opts out of the update (the mirror then leaves it
unchanged). Host FP state is never touched.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:1-52 @ e74d2436
-/
namespace RjArith.Scalar

/-- `set_mode<Shift>` after validation: `(mode & ~(15 << Shift)) | ((immediate & 15) << Shift)`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:16-28 @ e74d2436 -/
def setMode (shift : Nat) (imm : BitVec 16) (mode : BitVec 32) : BitVec 32 :=
  (mode &&& ~~~((15 : BitVec 32) <<< shift)) ||| ((imm &&& 15).setWidth 32 <<< shift)

/-- `S_ROUND_MODE`: `set_mode<0>`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:34-41 @ e74d2436 -/
def roundMode (imm : BitVec 16) (mode : BitVec 32) : BitVec 32 := setMode 0 imm mode

/-- `S_DENORM_MODE`: `set_mode<4>`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:45-52 @ e74d2436 -/
def denormMode (imm : BitVec 16) (mode : BitVec 32) : BitVec 32 := setMode 4 imm mode

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The two setters touch disjoint fields and commute; for each, the last write wins; each
keeps every bit outside its field and writes `immediate[3:0]` into it. -/
theorem setMode_fields (i j : BitVec 16) (m : BitVec 32) :
    roundMode i (denormMode j m) = denormMode j (roundMode i m) ∧
      roundMode i (roundMode j m) = roundMode i m ∧
      denormMode i (denormMode j m) = denormMode i m ∧
      (roundMode i m) &&& ~~~0xf = m &&& ~~~0xf ∧ (roundMode i m) &&& 0xf = (i &&& 0xf).setWidth 32 ∧
      (denormMode i m) &&& ~~~0xf0 = m &&& ~~~0xf0 ∧
      (denormMode i m) &&& 0xf0 = (i &&& 0xf).setWidth 32 <<< 4 := by
  simp only [roundMode, denormMode, setMode]
  bv_decide

end RjArith.Scalar
