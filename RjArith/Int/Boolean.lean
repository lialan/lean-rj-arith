-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Wordwise boolean operations

`V_AND/OR/XOR/XNOR/NOT_B32`, the True16 forms `V_AND/OR/XOR/NOT_B16`, and `V_PRNG_B32` (one step
of the inherited stochastic-rounding LFSR), translated from `src/integer/boolean.cpp` at CPU
level 0. `BooleanOp.apply` is the per-lane operation, `boolean` the Wave32 template
`boolean<Op, Half>` (DPP routing of A, True16 half selection, EXEC) and `booleanWave64` the
Wave64 template `boolean_wave64<Op, Half>` (`Dpp.wave64Halves`). Three-input logic (BITOP3) is in
`RjArith.Int.Bitop3`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1001-1027,1085-1108,1230-1235 @ e74d2436
-/
namespace RjArith.Int

/-- `rocjitsu::arith::Boolean`: the wordwise operation of the `boolean` template.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.h:13 @ e74d2436 -/
inductive BooleanOp where
  | and
  | or
  | xor
  | not
  | xnor
  | prng
  deriving DecidableEq, Repr

/-- The operation reads source B (every operation but NOT and PRNG); otherwise `boolean` uses
zero for B, as upstream does with its null `bp`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:41-44 @ e74d2436 -/
def BooleanOp.readsB : BooleanOp → Bool
  | .not | .prng => false
  | _ => true

/-- The instruction bits `boolean` accepts besides CLAMP: for the True16 forms the half selectors
of A, D and, except for NOT, B.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:31-34 @ e74d2436 -/
def BooleanOp.known (op : BooleanOp) (half : Bool) : BitVec 64 :=
  aluClamp ||| (if half then aluHighA ||| aluHighD ||| (if op = .not then 0 else aluHighB) else 0)

/-- One lane of `boolean<Op, Half>` before the True16 merge: `x` and `y` are the (half-shifted)
sources. PRNG is the inherited LFSR step with feedback taps 7, 6, 2 and 0:
`(x << 1) ^ ((0 - (x >> 31)) & 0xc5)`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:72-91 @ e74d2436 -/
def BooleanOp.apply : BooleanOp → BitVec 32 → BitVec 32 → BitVec 32
  | .and, x, y => x &&& y
  | .or, x, y => x ||| y
  | .xor, x, y => x ^^^ y
  | .xnor, x, y => ~~~(x ^^^ y)
  | .not, x, _ => ~~~x
  | .prng, x, _ => (x <<< 1) ^^^ ((0 - (x >>> 31)) &&& 0xc5)

/-- `boolean<Op, Half>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of `mode` are
validated against CLAMP (ignored) and the True16 half selectors (`BooleanOp.known`); an empty
EXEC changes nothing; active lanes get the operation on their (half-selected) sources. The True16
forms write the low 16 bits of the result to the HIGH_D-selected destination half and keep the
other half of the old destination word. `b` is not read when the operation has no B
(`BooleanOp.readsB`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:19-103 @ e74d2436 -/
def boolean (op : BooleanOp) (half : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~op.known half)
    if exec == 0 then return d
    let shift (sel : BitVec 64) : Nat := if half && mode &&& sel != 0 then 16 else 0
    let sa := shift aluHighA
    let sb := shift aluHighB
    let sd := shift aluHighD
    let keep := ~~~((0xffff : BitVec 32) <<< sd)
    return Vgpr.mapExec exec d fun i =>
      let r := op.apply (a[i] >>> sa) (if op.readsB then b[i] >>> sb else 0)
      if half then (d[i] &&& keep) ||| ((r &&& 0xffff) <<< sd) else r

/-- `boolean_wave64<Op, Half>`: validate all controls with EXEC 0, keep the destination for an
empty EXEC, then run `boolean` on the low and the high 32 lanes, each half with its own two DPP16
rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:105-139 @ e74d2436 -/
def booleanWave64 (op : BooleanOp) (half : Bool) (flags mode exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => boolean op half flags mode exec (d.half h) (a.half h) (b.half h))
    Vgpr.ofHalves

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- XNOR is the complement of XOR, and NOT is XNOR with zero (or XOR with all ones). -/
theorem apply_xnor_not (x y : BitVec 32) :
    BooleanOp.apply .xnor x y = BooleanOp.apply .not (BooleanOp.apply .xor x y) y ∧
      BooleanOp.apply .not x y = BooleanOp.apply .xnor x 0 ∧
      BooleanOp.apply .not x y = BooleanOp.apply .xor x 0xffffffff := by
  simp only [BooleanOp.apply]
  bv_decide

/-- The PRNG step is a Galois LFSR step: shift left, and XOR the taps `0xc5` when bit 31 falls
out; it is invertible (the old state is recovered from the new one). -/
theorem apply_prng (x y : BitVec 32) :
    BooleanOp.apply .prng x y = (x <<< 1) ^^^ (if x.getLsbD 31 then 0xc5 else 0) ∧
      (let s := BooleanOp.apply .prng x y
       (if s.getLsbD 0 then ((s ^^^ 0xc5) >>> 1) ||| 0x80000000 else s >>> 1) = x) := by
  simp only [BooleanOp.apply]
  bv_decide

/-- The True16 merge keeps the unselected destination half (HIGH_D clear: high half; set: low
half). -/
theorem boolean_b16_keeps_half (old r : BitVec 32) :
    ((old &&& ~~~((0xffff : BitVec 32) <<< 0)) ||| ((r &&& 0xffff) <<< 0)) >>> 16 = old >>> 16 ∧
    ((old &&& ~~~((0xffff : BitVec 32) <<< 16)) ||| ((r &&& 0xffff) <<< 16)) &&& 0xffff =
      old &&& 0xffff := by
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, a B32 operation is the EXEC lifting of `apply`. -/
theorem boolean_b32_lift (op : BooleanOp) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~op.known false) = .ok ()) :
    boolean op false flags mode exec d a b =
      .ok (Vgpr.mapExec exec d fun i => op.apply a[i] (if op.readsB then b[i] else 0)) := by
  unfold boolean
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and, BitVec.ushiftRight_zero]
  rw [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int
