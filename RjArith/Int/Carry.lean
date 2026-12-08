-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Carry and borrow

`V_ADD_CO_U32`, `V_SUB_CO_U32`, `V_SUBREV_CO_U32` and the carry-in forms `V_*_CO_CI_U32`: 32-bit
add or subtract per lane with a carry (borrow) lane mask out and, for the CI forms, in.

- `carryLane` is one lane of `run<Op, WithCarry>`;
- `carry` is the Wave32 template `run<Op, WithCarry>`. It does not use `execute_dpp`: invalid DPP
  controls fail first, then the low 32 control bits are validated, an empty EXEC writes carry 0
  (and no VGPR), and DPP routes A (B for SUBREV) and, for DPP16, filters EXEC, with no early
  return on zero row or bank masks (the routed EXEC is then empty, which again writes carry 0);
  input carry bits stay in their lanes;
- `carryWave64` is `run_wave64<Op, WithCarry>`: `Dpp.wave64Halves` with the result
  `(d, carry)`, `(d, 0)` for an empty EXEC, and the 64-bit carry assembled from the halves.

The scalar carry is written after VGPR D (it matters only when the outputs alias).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:97-130 @ e74d2436
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:969-973 @ e74d2436
-/
namespace RjArith.Int

/-- `CarryOp`: the arithmetic of a carry entry point.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.h:17 @ e74d2436 -/
inductive CarryOp where
  | add
  | sub
  | subrev
  deriving DecidableEq, Repr

/-- One lane of `run<Op, WithCarry>`: the signed 64-bit wide result `a + b + ci`, `a - b - ci`
or `b - a - ci`; the carry (borrow) out is set when it leaves `[0, UINT32_MAX]`; with CLAMP an
out-of-range result saturates to `UINT32_MAX` (ADD) or 0 (SUB, SUBREV), otherwise it wraps.
Returns the result word and the carry-out bit.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:61-77 @ e74d2436 -/
def carryLane (op : CarryOp) (clamp : Bool) (a b : BitVec 32) (ci : Bool) : BitVec 32 × Bool :=
  let av : BitVec 64 := a.setWidth 64
  let bv : BitVec 64 := b.setWidth 64
  let c : BitVec 64 := if ci then 1 else 0
  let wide : BitVec 64 := match op with
    | .add => av + bv + c
    | .sub => av - bv - c
    | .subrev => bv - av - c
  let saturated : BitVec 32 := match op with
    | .add => 0xffffffff
    | .sub | .subrev => 0
  let co := wide.slt 0 || (0xffffffff : BitVec 64).slt wide
  (if clamp && co then saturated else wide.setWidth 32, co)

/-- `run<Op, WithCarry>` on one Wave32: returns the new `d` and the carry mask.

Order: with any of `instruction_flags` bits 32..63 set, no DPP8/DPP16 bit or an invalid DPP
descriptor is `INVALID_FLAGS`; then the low 32 bits are validated with CLAMP accepted; an empty
EXEC leaves `d` and writes carry 0; DPP then routes A (B for SUBREV) with `Dpp.route`, DPP16
also filtering EXEC (upstream recurses with the low 32 control bits, which validates again and
writes carry 0 for an empty routed EXEC, as the lifting below does). Active lanes get
`carryLane`; inactive lanes keep `d` and their carry bits are cleared. The CI forms read
`inputCarry` bit `i` in lane `i`, also under DPP.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:19-87 @ e74d2436 -/
def carry (op : CarryOp) (withCarry : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) (inputCarry : BitVec 32) : Except RjError (Vgpr 32 × BitVec 32) := do
  if mode >>> 32 != 0 && (mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode) then
    throw .invalidFlags
  validate flags ((mode &&& 0xffffffff) &&& ~~~aluClamp)
  if exec == 0 then return (d, 0)
  let (a, b, exec) :=
    if mode >>> 32 != 0 then
      match op with
      | .subrev => let routed := Dpp.route exec mode b; (a, routed.1, routed.2)
      | .add | .sub => let routed := Dpp.route exec mode a; (routed.1, b, routed.2)
    else (a, b, exec)
  let clamp := mode &&& aluClamp != 0
  let lanes : Vector (BitVec 32 × Bool) 32 := Vector.ofFn fun i =>
    carryLane op clamp a[i] b[i] (withCarry && inputCarry[i.val])
  return (Vgpr.mapExec exec d fun i => lanes[i].1, laneMask (fun i => lanes[i].2) &&& exec)

/-- `run_wave64<Op, WithCarry>`: validate the full controls with EXEC 0, return `(d, 0)` for an
empty EXEC (carry 0 is written), otherwise run `carry` on the low and the high 32 lanes, each
with its own two DPP16 rows and its half of `inputCarry`; the 64-bit carry is the high half's
mask above the low half's (`Dpp.wave64Halves`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:969-973 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:91-125 @ e74d2436 -/
def carryWave64 (op : CarryOp) (withCarry : Bool) (flags mode exec : BitVec 64) (d a b : Vgpr 64)
    (inputCarry : BitVec 64) : Except RjError (Vgpr 64 × BitVec 64) :=
  Dpp.wave64Halves exec mode (d, 0)
    (fun h mode exec => carry op withCarry flags mode exec (d.half h) (a.half h) (b.half h)
      (inputCarry.extractLsb' (32 * h) 32))
    fun lo hi => (Vgpr.ofHalves lo.1 hi.1, hi.2 ++ lo.2)

/-! ## Lane facts (all inputs, by `bv_decide`) -/

/-- The carry-out of ADD is unsigned overflow of the 32-bit sum, and the unclamped result is the
wrapping sum. -/
theorem carryLane_add (a b : BitVec 32) :
    carryLane .add false a b false = (a + b, BitVec.uaddOverflow a b) := by
  simp only [carryLane, Prod.mk.injEq]
  bv_decide

/-- With a carry-in, the carry-out is bit 32 of the 33-bit sum `a + b + ci`. -/
theorem carryLane_add_ci (a b : BitVec 32) (ci : Bool) :
    carryLane .add false a b ci =
      (a + b + (if ci then 1 else 0),
        (a.setWidth 33 + b.setWidth 33 + (if ci then 1 else 0)).getLsbD 32) := by
  simp only [carryLane, Prod.mk.injEq]
  bv_decide

/-- The borrow-out of SUB is unsigned underflow `a < b`; the unclamped result wraps. -/
theorem carryLane_sub (a b : BitVec 32) :
    carryLane .sub false a b false = (a - b, BitVec.usubOverflow a b) := by
  simp only [carryLane, Prod.mk.injEq]
  bv_decide

/-- SUBREV is SUB with the operands exchanged, with and without CLAMP and borrow-in. -/
theorem carryLane_subrev (clamp : Bool) (a b : BitVec 32) (ci : Bool) :
    carryLane .subrev clamp a b ci = carryLane .sub clamp b a ci := by
  simp only [carryLane]

/-- CLAMP saturates ADD to `UINT32_MAX` exactly when it carries out. -/
theorem carryLane_add_clamp (a b : BitVec 32) :
    carryLane .add true a b false =
      (if BitVec.uaddOverflow a b then 0xffffffff else a + b, BitVec.uaddOverflow a b) := by
  simp only [carryLane, Prod.mk.injEq]
  bv_decide

/-- `V_ADD_CO_U32` then `V_ADD_CO_CI_U32` on the carry is a 64-bit addition, whose carry-out
is the 64-bit unsigned overflow. -/
theorem carryLane_add64 (a0 a1 b0 b1 : BitVec 32) :
    let lo := carryLane .add false a0 b0 false
    let hi := carryLane .add false a1 b1 lo.2
    hi.1 ++ lo.1 = (a1 ++ a0) + (b1 ++ b0) ∧
      hi.2 = BitVec.uaddOverflow (a1 ++ a0) (b1 ++ b0) := by
  simp only [carryLane]
  bv_decide

/-- `V_SUB_CO_U32` then `V_SUB_CO_CI_U32` on the borrow is a 64-bit subtraction, whose
borrow-out is the 64-bit unsigned underflow. -/
theorem carryLane_sub64 (a0 a1 b0 b1 : BitVec 32) :
    let lo := carryLane .sub false a0 b0 false
    let hi := carryLane .sub false a1 b1 lo.2
    hi.1 ++ lo.1 = (a1 ++ a0) - (b1 ++ b0) ∧
      hi.2 = BitVec.usubOverflow (a1 ++ a0) (b1 ++ b0) := by
  simp only [carryLane]
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, `carry` is the EXEC lifting of `carryLane`: active lanes
get the lane result, the carry mask holds the active lanes' carry-outs (for every EXEC, empty
included). -/
theorem carry_lift (op : CarryOp) (withCarry : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) (ci : BitVec 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags ((mode &&& 0xffffffff) &&& ~~~aluClamp) = .ok ()) :
    carry op withCarry flags mode exec d a b ci =
      .ok (Vgpr.mapExec exec d (fun i =>
            (carryLane op (mode &&& aluClamp != 0) a[i] b[i] (withCarry && ci[i.val])).1),
          laneMask (fun i => (carryLane op (mode &&& aluClamp != 0) a[i] b[i]
            (withCarry && ci[i.val])).2) &&& exec) := by
  unfold carry
  simp only [hdpp, hv, bne_self_eq_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte,
    Fin.getElem_fin, Vector.getElem_ofFn]
  by_cases he : exec = 0
  · subst he
    simp only [beq_self_eq_true, ↓reduceIte, Vgpr.mapExec_zero, Wide.and_zero]
    rfl
  · have h : (exec == 0) = false := by simpa using he
    simp only [h, Bool.false_eq_true, ↓reduceIte]
    rfl

end RjArith.Int
