-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Three-input 32-bit integer operations (`integer_ternary.cpp`)

`V_LSHL_ADD_U32`, `V_ADD_LSHL_U32`, `V_LSHL_OR_B32`, `V_AND_OR_B32`, `V_OR3_B32`, `V_XOR3_B32`,
`V_XAD_U32`, `V_LERP_U8`, `V_MAD_U32` (modulo 2^32) and the scalar-addend
`V_ADD_LSHL_U32` form with a fixed shift of 2. `evaluate` is the per-lane kernel (shift counts are
the low five bits; LERP averages bytes rounding up when the low bit of C's byte is set),
`ternary` the Wave32 template (DPP routes A; CLAMP is accepted and ignored), `ternaryWave64` the
Wave64 one and `addShift2` the scalar-addend entry.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:16-145 @ e74d2436
-/
namespace RjArith.Int.Ternary
open RjArith

/-- The operation selector `IntegerTernary`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.h:14 @ e74d2436 -/
inductive Op where
  | shiftAdd
  | addShift
  | shiftOr
  | andOr
  | or3
  | xor3
  | xorAdd
  | lerp
  | mad
  deriving DecidableEq, Repr

/-- Byte `k` of `LERP_U8`: `((a_k + b_k + (c_k & 1)) >> 1) << 8k`, in `unsigned` arithmetic.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:48-52 @ e74d2436 -/
def lerpByte (a b c : BitVec 32) (shift : BitVec 32) : BitVec 32 :=
  let sum := ((a >>> shift) &&& 255) + ((b >>> shift) &&& 255) + ((c >>> shift) &&& 1)
  (sum >>> 1) <<< shift

/-- `evaluate<Op>`: one lane of the three-input operations, modulo 2^32.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:18-55 @ e74d2436 -/
def evaluate (op : Op) (a b c : BitVec 32) : BitVec 32 :=
  match op with
  | .shiftAdd => (a <<< (b &&& 31)) + c
  | .addShift => (a + b) <<< (c &&& 31)
  | .shiftOr => (a <<< (b &&& 31)) ||| c
  | .andOr => (a &&& b) ||| c
  | .or3 => a ||| b ||| c
  | .xor3 => a ^^^ b ^^^ c
  | .xorAdd => (a ^^^ b) + c
  | .mad => a * b + c
  | .lerp => lerpByte a b c 0 ||| lerpByte a b c 8 ||| lerpByte a b c 16 ||| lerpByte a b c 24

/-- `ternary<Op>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of the controls
are validated with CLAMP (ignored) as the only accepted modifier; an empty EXEC changes nothing;
active lanes get `evaluate`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:57-112 @ e74d2436 -/
def ternary (op : Op) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~aluClamp)
    if exec == 0 then return d
    return Vgpr.mapExec exec d fun i => evaluate op a[i] b[i] c[i]

/-- `ternary_wave64<Op>`: validate all controls with EXEC 0, keep the destination for an empty
EXEC, then run `ternary` on the low and the high 32 lanes, each half with its own two DPP16 rows
(`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:114-143 @ e74d2436 -/
def ternaryWave64 (op : Op) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => ternary op flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- `rj_arith_v_add_lshl_u32_s_v_2_w32`: resolve Compatibility to strict and validate `flags`
(no instruction controls), keep `d` for an empty EXEC, otherwise active lanes get
`(a + b[lane]) << 2` with the scalar addend `a`. `d` and `b` are 32-element arrays.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:159-187 @ e74d2436 -/
def addShift2 (flags : BitVec 64) (exec : BitVec 32) (d : Vector (BitVec 32) 32) (a : BitVec 32)
    (b : Vector (BitVec 32) 32) : Except RjError (Vector (BitVec 32) 32) := do
  validate (resolveCompatibility flags semStrict) 0
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => (a + b[i]) <<< 2

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- OR3 and XOR3 are associative and commutative chains of OR and XOR (combine:
`or (or a b) c → or3`, `xor (xor a b) c → xor3`, any order). -/
theorem evaluate_or3_xor3 (a b c : BitVec 32) :
    evaluate .or3 a b c = (a ||| b) ||| c ∧ evaluate .or3 a b c = evaluate .or3 c b a ∧
      evaluate .or3 a b c = evaluate .or3 b a c ∧ evaluate .xor3 a b c = (a ^^^ b) ^^^ c ∧
      evaluate .xor3 a b c = evaluate .xor3 c b a ∧
      evaluate .xor3 a b c = evaluate .xor3 b a c := by
  simp only [evaluate]
  bv_decide

/-- With a zero third operand the fused forms reduce to their first operation. -/
theorem evaluate_zero_c (a b : BitVec 32) :
    evaluate .shiftAdd a b 0 = a <<< (b &&& 31) ∧ evaluate .shiftOr a b 0 = a <<< (b &&& 31) ∧
      evaluate .andOr a b 0 = a &&& b ∧ evaluate .xorAdd a b 0 = a ^^^ b ∧
      evaluate .mad a b 0 = a * b ∧ evaluate .addShift a b 0 = a + b := by
  simp only [evaluate]
  bv_decide

/-- `LSHL_ADD` and `LSHL_OR` agree when the shifted value and the addend share no bit; for
shifts by a constant below 32 the shift amount is the constant. -/
theorem evaluate_shiftAdd_shiftOr (a b c : BitVec 32) (h : (a <<< (b &&& 31)) &&& c = 0) :
    evaluate .shiftAdd a b c = evaluate .shiftOr a b c := by
  simp only [evaluate]
  bv_decide

/-- `ADD_LSHL` with a shift count of 2 is the scalar-addend form's lane value. -/
theorem evaluate_addShift_two (a b : BitVec 32) : evaluate .addShift a b 2 = (a + b) <<< 2 := by
  simp only [evaluate]
  bv_decide

/-- LERP is symmetric in A and B, and the average of a value with itself is the value. -/
theorem evaluate_lerp (a b c : BitVec 32) :
    evaluate .lerp a b c = evaluate .lerp b a c ∧ evaluate .lerp a a 0 = a := by
  simp only [evaluate, lerpByte]
  bv_decide

/-- Byte `k` of LERP is the rounded average of the bytes, rounding up when bit `8k` of C is
set: `(a_k + b_k + c_k[0]) / 2`, computed in 9 bits. -/
theorem evaluate_lerp_byte (a b c : BitVec 32) :
    (evaluate .lerp a b c).extractLsb' 0 8 =
      (((a.extractLsb' 0 8).setWidth 9 + (b.extractLsb' 0 8).setWidth 9 +
        (c.extractLsb' 0 1).setWidth 9) >>> 1).setWidth 8 := by
  simp only [evaluate, lerpByte]
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, the Wave32 template is the EXEC lifting of
`evaluate`. -/
theorem ternary_lift (op : Op) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (hdpp : mode >>> 32 = 0) (hv : validate flags (mode &&& ~~~aluClamp) = .ok ()) :
    ternary op flags mode exec d a b c =
      .ok (Vgpr.mapExec exec d fun i => evaluate op a[i] b[i] c[i]) := by
  unfold ternary
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int.Ternary
