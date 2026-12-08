-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.ArithBits

/-!
# 32-bit add and subtract (`integer_add.cpp`)

`V_ADD_NC_U32`, `V_SUB_NC_U32`, `V_SUBREV_NC_U32`, `V_ADD_NC_I32`, `V_SUB_NC_I32` and
`V_ADD3_U32`. `lane` is the per-lane kernel (the portable loop body of `arithmetic<Op, Signed>`):
the operands widen to `int64_t` (signed or unsigned), the sum or difference is exact there, CLAMP
saturates it to the 32-bit range of the signedness (not for ADD3, which ignores CLAMP), and the
low 32 bits are the result. `arithmetic` is the Wave32 template (DPP routes A, or B for SUBREV;
CLAMP is the only accepted modifier) and `arithmeticWave64` the Wave64 one.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:16-133 @ e74d2436
-/
namespace RjArith.Int.Add
open RjArith RjArith.Int.ArithBits

/-- The operation selector `IntegerAdd`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.h:13 @ e74d2436 -/
inductive Op where
  | add
  | sub
  | subrev
  | add3
  deriving DecidableEq, Repr

/-- `value<Signed>`: a 32-bit word as a signed or unsigned `int64_t`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:18-21 @ e74d2436 -/
def value (signed : Bool) (x : BitVec 32) : BitVec 64 :=
  if signed then x.signExtend 64 else x.setWidth 64

/-- One lane of `arithmetic<Op, Signed>` at CPU level 0: `x + y`, `x - y`, `y - x` or
`x + y + c` in `int64_t`, saturated by CLAMP to `[INT32_MIN, INT32_MAX]` (signed) or
`[0, UINT32_MAX]` (unsigned) except for ADD3, then truncated to 32 bits. `c` is read by ADD3
only.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:69-89 @ e74d2436 -/
def lane (op : Op) (signed clamp : Bool) (a b c : BitVec 32) : BitVec 32 :=
  let x := value signed a
  let y := value signed b
  let saturate (sum : BitVec 64) : BitVec 64 :=
    if clamp then
      sclamp sum (if signed then -0x80000000 else 0) (if signed then 0x7fffffff else 0xffffffff)
    else sum
  let sum : BitVec 64 :=
    match op with
    | .add => saturate (x + y)
    | .sub => saturate (x - y)
    | .subrev => saturate (y - x)
    | .add3 => x + y + c.setWidth 64
  sum.setWidth 32

/-- `arithmetic<Op, Signed>` on one Wave32: DPP routes A, or B for SUBREV (`Dpp.dispatch`);
the low 32 bits of the controls are validated with CLAMP as the only accepted modifier; an empty
EXEC changes nothing; active lanes get `lane`. `c` is read by ADD3 only (upstream passes no C for
the two-operand forms).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:25-96 @ e74d2436 -/
def arithmetic (op : Op) (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  let run (mode : BitVec 64) (exec : BitVec 32) (a b : Vgpr 32) : Except RjError (Vgpr 32) := do
    validate flags (mode &&& ~~~aluClamp)
    if exec == 0 then return d
    let clamp := mode &&& aluClamp != 0
    return Vgpr.mapExec exec d fun i => lane op signed clamp a[i] b[i] c[i]
  match op with
  | .subrev => Dpp.dispatch exec mode b fun mode exec b => run mode exec a b
  | _ => Dpp.dispatch exec mode a fun mode exec a => run mode exec a b

/-- `arithmetic_wave64<Op, Signed>`: validate all controls with EXEC 0, keep the destination for
an empty EXEC, then run `arithmetic` on the low and the high 32 lanes, each half with its own two
DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:98-131 @ e74d2436 -/
def arithmeticWave64 (op : Op) (signed : Bool) (flags mode exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      arithmetic op signed flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The two-operand forms on one Wave32 (no C operand).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:137-198 @ e74d2436 -/
def binary (op : Op) (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  arithmetic op signed flags mode exec d a b (Vector.replicate 32 0)

/-- The two-operand forms on one Wave64 (no C operand).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:215-276 @ e74d2436 -/
def binaryWave64 (op : Op) (signed : Bool) (flags mode exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  arithmeticWave64 op signed flags mode exec d a b (Vector.replicate 64 0)

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- Without CLAMP, add and subtract wrap modulo 2^32 for both signednesses. -/
theorem lane_wrap (s : Bool) (a b c : BitVec 32) :
    lane .add s false a b c = a + b ∧ lane .sub s false a b c = a - b ∧
      lane .subrev s false a b c = b - a := by
  cases s <;> simp only [lane, value] <;> bv_decide

/-- ADD3 is the wrapping sum of its three operands, with or without CLAMP. -/
theorem lane_add3 (s k : Bool) (a b c : BitVec 32) : lane .add3 s k a b c = a + b + c := by
  cases s <;> cases k <;> simp only [lane, value] <;> bv_decide

/-- ADD3 is two wrapping adds in either association (combine: `add (add a b) c → add3`). -/
theorem lane_add3_assoc (s k : Bool) (a b c z : BitVec 32) :
    lane .add3 s k a b c = lane .add false false (lane .add false false a b z) c z ∧
      lane .add3 s k a b c = lane .add false false a (lane .add false false b c z) z := by
  rw [lane_add3, (lane_wrap false _ _ _).1, (lane_wrap false _ _ _).1, (lane_wrap false _ _ _).1,
    (lane_wrap false _ _ _).1]
  exact ⟨rfl, BitVec.add_assoc _ _ _⟩

/-- ADD3 is symmetric in its operands. -/
theorem lane_add3_comm (s k : Bool) (a b c : BitVec 32) :
    lane .add3 s k a b c = lane .add3 s k b a c ∧ lane .add3 s k a b c = lane .add3 s k a c b := by
  simp only [lane_add3]
  constructor <;> bv_decide

/-- Unsigned CLAMP is the unsigned saturating add (`uaddsat`). -/
theorem lane_add_usat (a b c : BitVec 32) :
    lane .add false true a b c = if BitVec.uaddOverflow a b then BitVec.allOnes 32 else a + b := by
  simp only [lane, value, sclamp]
  bv_decide

/-- Signed CLAMP is the signed saturating add (`saddsat`). -/
theorem lane_add_ssat (a b c : BitVec 32) :
    lane .add true true a b c =
      if BitVec.saddOverflow a b then (if a.msb then 0x80000000 else 0x7fffffff) else a + b := by
  simp only [lane, value, sclamp]
  bv_decide

/-- Unsigned CLAMP of SUB is the unsigned saturating subtract (`usubsat`). -/
theorem lane_sub_usat (a b c : BitVec 32) :
    lane .sub false true a b c = if a.ult b then 0 else a - b := by
  simp only [lane, value, sclamp]
  bv_decide

/-- Signed CLAMP of SUB is the signed saturating subtract (`ssubsat`). -/
theorem lane_sub_ssat (a b c : BitVec 32) :
    lane .sub true true a b c =
      if BitVec.ssubOverflow a b then (if a.msb then 0x80000000 else 0x7fffffff) else a - b := by
  simp only [lane, value, sclamp]
  bv_decide

/-- SUBREV is SUB with the operands swapped, with or without CLAMP. -/
theorem lane_subrev_swap (s k : Bool) (a b c : BitVec 32) :
    lane .subrev s k a b c = lane .sub s k b a c := by
  cases s <;> cases k <;> simp only [lane, value, sclamp] <;> bv_decide

/-- Saturation bounds: the unsigned saturating sum is at least each operand, the unsigned
saturating difference at most the minuend. -/
theorem lane_usat_bounds (a b c : BitVec 32) :
    a.ule (lane .add false true a b c) ∧ b.ule (lane .add false true a b c) ∧
      (lane .sub false true a b c).ule a := by
  simp only [lane, value, sclamp]
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, the Wave32 template is the EXEC lifting of `lane`. -/
theorem arithmetic_lift (op : Op) (s : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~aluClamp) = .ok ()) :
    arithmetic op s flags mode exec d a b c =
      .ok (Vgpr.mapExec exec d fun i => lane op s (mode &&& aluClamp != 0) a[i] b[i] c[i]) := by
  unfold arithmetic
  split <;>
  · rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
    simp only [hv]
    by_cases he : exec = 0
    · subst he
      rw [Vgpr.mapExec_zero]
      rfl
    · simp only [he, beq_iff_eq]
      rfl

end RjArith.Int.Add
