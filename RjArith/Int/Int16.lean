-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.ArithBits

/-!
# 16-bit integer arithmetic (`integer16.cpp`)

Add/subtract, min/max, multiply and shifts on 16-bit elements, in two forms:

- packed (VOP3P, `V_PK_*_I16`/`_U16`): both halves of every lane, each from the source halves
  that `PK_LO_*_HIGH`/`PK_HI_*_LOW` select, CLAMP from `PK_CLAMP`; DPP is rejected;
- True16 (`V_ADD_NC_I16`, `V_MIN_U16`, ...): one element from the source halves that
  `ALU_HIGH_A`/`ALU_HIGH_B` select, written to the destination half that `ALU_HIGH_D` selects
  while the other half of the old destination word is kept; CLAMP from `ALU_CLAMP`; DPP routes A.

`element` is the per-element kernel of the portable loop: the selected halves widen to `int64_t`
(sign- or zero-extended), the operation is exact there (shifts work on the low 32 bits and use
the low four bits of A as the count), CLAMP saturates ADD, SUB and the gfx942 MULCLAMP to the
16-bit range of the signedness, and the low 16 bits are the element. `lane` applies it to one
lane, `arithmetic` is the Wave32 template and `arithmeticWave64` the Wave64 one.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:15-154 @ e74d2436
-/
namespace RjArith.Int.Int16
open RjArith RjArith.Int.ArithBits

/-- The operation selector `Integer16`. `mul` ignores CLAMP; `mulClamp` (the gfx942 forms)
saturates the full product.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.h:13 @ e74d2436 -/
inductive Op where
  | add
  | sub
  | min
  | max
  | mul
  | mulClamp
  | shiftLeft
  | shiftRight
  deriving DecidableEq, Repr

/-- A 16-bit element widened to `int64_t`: zero-extended, or sign-extended for signed
operations (`x -= (x & 0x8000) ? 65536 : 0`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:66-71 @ e74d2436 -/
def widen (signed : Bool) (x : BitVec 16) : BitVec 64 :=
  if signed then x.signExtend 64 else x.setWidth 64

/-- The low (`high = false`) or high half of a 32-bit word: `uint16_t(word >> (16 * high))`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:66-67 @ e74d2436 -/
def halfOf (w : BitVec 32) (high : Bool) : BitVec 16 :=
  (w >>> (if high then 16 else 0)).setWidth 16

/-- One element of `arithmetic<Op, Signed, Packed>` at CPU level 0, from the selected 16-bit
halves of A and B. Shifts move `uint32_t(y)` by `uint32_t(x) & 15`; signed right shifts see the
sign-extended Y, so they are arithmetic shifts of the 16-bit value. CLAMP saturates ADD, SUB and
MULCLAMP to `[-32768, 32767]` (signed) or `[0, 65535]` (unsigned).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:64-107 @ e74d2436 -/
def element (op : Op) (signed clamp : Bool) (a b : BitVec 16) : BitVec 16 :=
  let x := widen signed a
  let y := widen signed b
  let saturate (v : BitVec 64) : BitVec 64 :=
    if clamp then sclamp v (if signed then -32768 else 0) (if signed then 32767 else 65535) else v
  let value : BitVec 64 :=
    match op with
    | .add => saturate (x + y)
    | .sub => saturate (x - y)
    | .min => sminimum x y
    | .max => smaximum x y
    | .mul => x * y
    | .mulClamp => saturate (x * y)
    | .shiftLeft => (y.setWidth 32 <<< (x.setWidth 32 &&& 15)).setWidth 64
    | .shiftRight => (y.setWidth 32 >>> (x.setWidth 32 &&& 15)).setWidth 64
  value.setWidth 16

/-- The packed selector word that the portable loop reads: the packed controls themselves, or
for True16 forms `ALU_HIGH_A`/`ALU_HIGH_B`/`ALU_CLAMP` translated to
`PK_LO_A_HIGH`/`PK_LO_B_HIGH`/`PK_CLAMP` (`arithmetic_mode`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:55-60 @ e74d2436 -/
def selectorMode (packed : Bool) (mode : BitVec 64) : BitVec 64 :=
  if packed then mode
  else (if mode &&& aluHighA != 0 then pkLoAHigh else 0) |||
    (if mode &&& aluHighB != 0 then pkLoBHigh else 0) |||
    (if mode &&& aluClamp != 0 then pkClamp else 0)

/-- One lane's 32-bit result word before the destination write: the low element from the
halves `PK_LO_A_HIGH`/`PK_LO_B_HIGH` select (`sa = bool(LO_A_HIGH)`) and, packed, the high
element from the halves `PK_HI_A_LOW`/`PK_HI_B_LOW` select (`sa = 1 ^ bool(HI_A_LOW)`); the
True16 result is the low element zero-extended.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:61-109 @ e74d2436 -/
def lane (op : Op) (signed packed : Bool) (am : BitVec 64) (a b : BitVec 32) : BitVec 32 :=
  let clamp := am &&& pkClamp != 0
  let lo := element op signed clamp (halfOf a (am &&& pkLoAHigh != 0))
    (halfOf b (am &&& pkLoBHigh != 0))
  if packed then
    let hi := element op signed clamp (halfOf a (am &&& pkHiALow == 0))
      (halfOf b (am &&& pkHiBLow == 0))
    hi ++ lo
  else lo.setWidth 32

/-- The True16 destination write: the result's low 16 bits go to the half of `old` that
`ALU_HIGH_D` selects (`shift`: 0 or 16), the other half is kept.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:115-116 @ e74d2436 -/
def writeHalf (old r : BitVec 32) (shift : Nat) : BitVec 32 :=
  (old &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (r <<< shift)

/-- The accepted low controls (`known`): the packed half selectors of A and B and `PK_CLAMP`, or
`ALU_HIGH_A/B/D` and `ALU_CLAMP` for True16 forms.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:33-36 @ e74d2436 -/
def accepted (packed : Bool) : BitVec 64 :=
  if packed then pkLoAHigh ||| pkLoBHigh ||| pkHiALow ||| pkHiBLow ||| pkClamp
  else aluHighA ||| aluHighB ||| aluHighD ||| aluClamp

/-- `arithmetic<Op, Signed, Packed>` on one Wave32. Controls above bit 31 are DPP for True16
forms (`Dpp.dispatch` routes A) and `INVALID_FLAGS` for packed forms; the low 32 bits are
validated against the form's accepted selectors and CLAMP; an empty EXEC changes nothing; active
lanes get `lane`, written whole (packed) or into the `ALU_HIGH_D` half (True16).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:17-121 @ e74d2436 -/
def arithmetic (op : Op) (signed packed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  let run (mode : BitVec 64) (exec : BitVec 32) (a : Vgpr 32) : Except RjError (Vgpr 32) := do
    validate flags (mode &&& ~~~accepted packed)
    if exec == 0 then return d
    let am := selectorMode packed mode
    let shift : Nat := if mode &&& aluHighD != 0 then 16 else 0
    return Vgpr.mapExec exec d fun i =>
      let r := lane op signed packed am a[i] b[i]
      if packed then r else writeHalf d[i] r shift
  if packed && mode >>> 32 != 0 then .error .invalidFlags
  else Dpp.dispatch exec mode a run

/-- `arithmetic_wave64<Op, Signed, Packed>`: validate all controls with EXEC 0, keep the
destination for an empty EXEC, then run `arithmetic` on the low and the high 32 lanes, each half
with its own two DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:123-152 @ e74d2436 -/
def arithmeticWave64 (op : Op) (signed packed : Bool) (flags mode exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      arithmetic op signed packed flags mode exec (d.half h) (a.half h) (b.half h))
    Vgpr.ofHalves

/-! ## Element lemmas (all inputs, by `bv_decide`) -/

/-- Without CLAMP, add, subtract and multiply wrap modulo 2^16 for both signednesses, and MUL
ignores CLAMP. -/
theorem element_wrap (s k : Bool) (a b : BitVec 16) :
    element .add s false a b = a + b ∧ element .sub s false a b = a - b ∧
      element .mul s k a b = a * b ∧ element .mulClamp s false a b = a * b := by
  cases s <;> simp only [element, widen] <;> bv_decide

/-- Unsigned CLAMP is the 16-bit unsigned saturating add and subtract. -/
theorem element_usat (a b : BitVec 16) :
    element .add false true a b = (if BitVec.uaddOverflow a b then BitVec.allOnes 16 else a + b) ∧
      element .sub false true a b = (if a.ult b then 0 else a - b) := by
  simp only [element, widen, sclamp]
  bv_decide

/-- Signed CLAMP is the 16-bit signed saturating add and subtract. -/
theorem element_ssat (a b : BitVec 16) :
    element .add true true a b =
        (if BitVec.saddOverflow a b then (if a.msb then 0x8000 else 0x7fff) else a + b) ∧
      element .sub true true a b =
        (if BitVec.ssubOverflow a b then (if a.msb then 0x8000 else 0x7fff) else a - b) := by
  simp only [element, widen, sclamp]
  bv_decide

/-- gfx942 MULCLAMP saturates the full unsigned product (`umulsat`). -/
theorem element_mulClamp (a b : BitVec 16) :
    element .mulClamp false true a b =
      if BitVec.umulOverflow a b then BitVec.allOnes 16 else a * b := by
  simp only [element, widen, sclamp]
  bv_decide

/-- Shifts use the low four bits of A as the count; the signed right shift is arithmetic. CLAMP
has no effect. -/
theorem element_shifts (k : Bool) (a b : BitVec 16) :
    element .shiftLeft false k a b = b <<< (a &&& 15) ∧
      element .shiftRight false k a b = b >>> (a &&& 15) ∧
      element .shiftRight true k a b = b.sshiftRight' (a &&& 15) := by
  simp only [element, widen]
  bv_decide

/-- MIN and MAX select by the signed or unsigned 16-bit order; CLAMP has no effect. -/
theorem element_minmax (k : Bool) (a b : BitVec 16) :
    element .min false k a b = (if b.ult a then b else a) ∧
      element .max false k a b = (if a.ult b then b else a) ∧
      element .min true k a b = (if b.slt a then b else a) ∧
      element .max true k a b = (if a.slt b then b else a) := by
  simp only [element, widen, sminimum, smaximum]
  bv_decide

/-! ## Lane lemmas -/

/-- With no half selector set, the packed lane works on the low halves for the low element and
on the high halves for the high element, with or without `PK_CLAMP` (so `V_PK_ADD_U16` with
CLAMP is the per-element `uaddsat` of `element_usat`). -/
theorem lane_packed_default (op : Op) (s k : Bool) (a b : BitVec 32) :
    lane op s true (if k then pkClamp else 0) a b =
      element op s k (a.extractLsb' 16 16) (b.extractLsb' 16 16) ++
        element op s k (a.extractLsb' 0 16) (b.extractLsb' 0 16) := by
  cases k <;> simp only [lane, halfOf, pkClamp, pkLoAHigh, pkLoBHigh, pkHiALow, pkHiBLow] <;>
    congr 2 <;> bv_decide

/-- The True16 write keeps the half of the old word that `ALU_HIGH_D` does not select, and
writes the low 16 bits of the result to the other. -/
theorem writeHalf_halves (old r : BitVec 32) :
    (writeHalf old (r &&& 0xffff) 0 >>> 16 = old >>> 16 ∧
      writeHalf old (r &&& 0xffff) 0 &&& 0xffff = r &&& 0xffff) ∧
    (writeHalf old (r &&& 0xffff) 16 &&& 0xffff = old &&& 0xffff ∧
      writeHalf old (r &&& 0xffff) 16 >>> 16 = r &&& 0xffff) := by
  simp only [writeHalf]
  bv_decide

/-- The True16 lane result is a zero-extended element, so `writeHalf` changes only the
selected half. -/
theorem lane_true16_low (op : Op) (s : Bool) (am : BitVec 64) (a b : BitVec 32) :
    lane op s false am a b &&& 0xffff = lane op s false am a b := by
  simp only [lane, Bool.false_eq_true, ↓reduceIte]
  generalize element _ _ _ _ _ = e
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, the Wave32 template is the EXEC lifting of `lane`,
written whole (packed) or into the `ALU_HIGH_D` half (True16). -/
theorem arithmetic_lift (op : Op) (s p : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~accepted p) = .ok ()) :
    arithmetic op s p flags mode exec d a b =
      .ok (Vgpr.mapExec exec d fun i =>
        if p then lane op s p (selectorMode p mode) a[i] b[i]
        else writeHalf d[i] (lane op s p (selectorMode p mode) a[i] b[i])
          (if mode &&& aluHighD != 0 then 16 else 0)) := by
  unfold arithmetic
  rw [ite_eq_right (by simp [hdpp]), Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int.Int16
