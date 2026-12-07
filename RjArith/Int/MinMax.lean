-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.ArithBits

/-!
# 32-bit integer selection (`integer_minmax.cpp`)

`V_MIN`/`V_MAX`/`V_MIN3`/`V_MAX3`/`V_MED3`/`V_MINMAX`/`V_MAXMIN` on signed and unsigned 32-bit
values, and the saturating add-then-select `V_ADD_MIN`/`V_ADD_MAX`. `lane` is the per-lane kernel:
signed operands are biased by `0x80000000` into the unsigned order (`x = a ^ bias`), selections
compare unsigned words, ADD_MIN/ADD_MAX undo the bias into `int64_t`, saturate the sum to the
32-bit range and select with C; signed ADD_MIN/ADD_MAX with CLAMP raise negative results to zero.
`minmax` is the Wave32 template (DPP routes A; CLAMP is the only accepted modifier) and
`minmaxWave64` the Wave64 one.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:17-154 @ e74d2436
-/
namespace RjArith.Int.MinMax
open RjArith RjArith.Int.ArithBits

/-- The operation selector `IntegerMinmax`. `minmax` is `max(min(a, b), c)` and `maxmin` is
`min(max(a, b), c)`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.h:13 @ e74d2436 -/
inductive Op where
  | min
  | max
  | min3
  | max3
  | minmax
  | maxmin
  | median
  | addMin
  | addMax
  deriving DecidableEq, Repr

/-- ADD_MIN and ADD_MAX, the operations whose signed forms raise negative results to zero under
CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:103-108 @ e74d2436 -/
def Op.isAddSelect : Op → Bool
  | .addMin | .addMax => true
  | _ => false

/-- The three-operand operations (all but MIN and MAX), which read C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:37-38,61-64 @ e74d2436 -/
def Op.readsC : Op → Bool
  | .min | .max => false
  | _ => true

/-- The saturating sum of ADD_MIN/ADD_MAX in the biased order: the biased operands `x`, `y` go
back to `int64_t` (`int64_t(x) - bias`), their sum is clamped to `[INT32_MIN, INT32_MAX]` or
`[0, UINT32_MAX]`, and the 32-bit result is biased again.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:95-98 @ e74d2436 -/
def biasedSum (signed : Bool) (bias x y : BitVec 32) : BitVec 32 :=
  let lhs : BitVec 64 := x.setWidth 64 - bias.setWidth 64
  let rhs : BitVec 64 := y.setWidth 64 - bias.setWidth 64
  let sum : BitVec 32 := (sclamp (lhs + rhs) (if signed then -0x80000000 else 0)
    (if signed then 0x7fffffff else 0xffffffff)).setWidth 32
  sum ^^^ bias

/-- The selection in the biased (unsigned) order, before the CLAMP step of signed
ADD_MIN/ADD_MAX. `z` is C biased (0 for the two-operand forms, which do not read C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:65-102 @ e74d2436 -/
def select (op : Op) (signed : Bool) (bias x y z : BitVec 32) : BitVec 32 :=
  match op with
  | .min => uminimum x y
  | .max => umaximum x y
  | .min3 => uminimum (uminimum x y) z
  | .max3 => umaximum (umaximum x y) z
  | .minmax => umaximum (uminimum x y) z
  | .maxmin => uminimum (umaximum x y) z
  | .median => umaximum (uminimum (umaximum x y) z) (uminimum x y)
  | .addMin => uminimum (biasedSum signed bias x y) z
  | .addMax => umaximum (biasedSum signed bias x y) z

/-- One lane of `minmax<Op, Signed>` at CPU level 0: bias, `select`, for signed ADD_MIN/ADD_MAX
with CLAMP a maximum with the biased zero, unbias. `c` is read by the three-operand forms only.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:55-110 @ e74d2436 -/
def lane (op : Op) (signed clamp : Bool) (a b c : BitVec 32) : BitVec 32 :=
  let bias : BitVec 32 := if signed then 0x80000000 else 0
  let z : BitVec 32 := if op.readsC then c ^^^ bias else 0
  let v := select op signed bias (a ^^^ bias) (b ^^^ bias) z
  let v := if signed && op.isAddSelect && clamp then umaximum v bias else v
  v ^^^ bias

/-- `minmax<Op, Signed>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of the
controls are validated with CLAMP as the only accepted modifier; an empty EXEC changes nothing;
active lanes get `lane`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:19-117 @ e74d2436 -/
def minmax (op : Op) (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~aluClamp)
    if exec == 0 then return d
    let clamp := mode &&& aluClamp != 0
    return Vgpr.mapExec exec d fun i => lane op signed clamp a[i] b[i] c[i]

/-- `minmax_wave64<Op, Signed>`: validate all controls with EXEC 0, keep the destination for an
empty EXEC, then run `minmax` on the low and the high 32 lanes, each half with its own two DPP16
rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:119-152 @ e74d2436 -/
def minmaxWave64 (op : Op) (signed : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      minmax op signed flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The two-operand forms on one Wave32 (no C operand).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:156-178 @ e74d2436 -/
def binary (op : Op) (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  minmax op signed flags mode exec d a b (Vector.replicate 32 0)

/-- The two-operand forms on one Wave64 (no C operand).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:324-346 @ e74d2436 -/
def binaryWave64 (op : Op) (signed : Bool) (flags mode exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  minmaxWave64 op signed flags mode exec d a b (Vector.replicate 64 0)

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- The bias trick selects by the signed order: MIN/MAX are `smin`/`smax` for signed and
`umin`/`umax` for unsigned operands; CLAMP has no effect. -/
theorem lane_min_max (k : Bool) (a b c : BitVec 32) :
    lane .min true k a b c = (if b.slt a then b else a) ∧
      lane .max true k a b c = (if a.slt b then b else a) ∧
      lane .min false k a b c = (if b.ult a then b else a) ∧
      lane .max false k a b c = (if a.ult b then b else a) := by
  simp only [lane, select, Op.isAddSelect, uminimum, umaximum]
  bv_decide

/-- MIN3/MAX3/MINMAX/MAXMIN are two MIN/MAX operations, A and B first (combines:
`min (min a b) c → min3`, `max (min a b) c → minmax`, ...). -/
theorem lane_chains (s k : Bool) (a b c : BitVec 32) :
    lane .min3 s k a b c = lane .min s false (lane .min s false a b 0) c 0 ∧
      lane .max3 s k a b c = lane .max s false (lane .max s false a b 0) c 0 ∧
      lane .minmax s k a b c = lane .max s false (lane .min s false a b 0) c 0 ∧
      lane .maxmin s k a b c = lane .min s false (lane .max s false a b 0) c 0 := by
  cases s <;> simp only [lane, select, Op.isAddSelect, Op.readsC, uminimum, umaximum] <;> bv_decide

/-- MED3 is symmetric in its three operands. -/
theorem lane_med3_comm (s k : Bool) (a b c : BitVec 32) :
    lane .median s k a b c = lane .median s k b a c ∧
      lane .median s k a b c = lane .median s k a c b := by
  cases s <;> simp only [lane, select, Op.isAddSelect, Op.readsC, uminimum, umaximum] <;> bv_decide

/-- MED3 with ordered bounds is a clamp, signed and unsigned (combine:
`min (max x lo) hi → med3 x lo hi` when `lo ≤ hi`). -/
theorem lane_med3_clamp (k : Bool) (x lo hi : BitVec 32) :
    (lo.sle hi → lane .median true k x lo hi =
      lane .min true false (lane .max true false x lo 0) hi 0) ∧
    (lo.ule hi → lane .median false k x lo hi =
      lane .min false false (lane .max false false x lo 0) hi 0) := by
  simp only [lane, select, Op.isAddSelect, Op.readsC, uminimum, umaximum]
  bv_decide

/-- Unsigned ADD_MIN/ADD_MAX select with the unsigned saturating sum, whatever CLAMP says. -/
theorem lane_addMinMax_u (k : Bool) (a b c : BitVec 32) :
    let sum := if BitVec.uaddOverflow a b then BitVec.allOnes 32 else a + b
    lane .addMin false k a b c = lane .min false false sum c 0 ∧
      lane .addMax false k a b c = lane .max false false sum c 0 := by
  simp only [lane, select, biasedSum, Op.isAddSelect, Op.readsC, uminimum, umaximum, sclamp]
  bv_decide

/-- Signed ADD_MIN/ADD_MAX without CLAMP select with the signed saturating sum. -/
theorem lane_addMinMax_s (a b c : BitVec 32) :
    lane .addMin true false a b c = lane .min true false
        (if BitVec.saddOverflow a b then (if a.msb then 0x80000000 else 0x7fffffff) else a + b)
        c 0 ∧
      lane .addMax true false a b c = lane .max true false
        (if BitVec.saddOverflow a b then (if a.msb then 0x80000000 else 0x7fffffff) else a + b)
        c 0 := by
  simp only [lane, select, biasedSum, Op.isAddSelect, Op.readsC, uminimum, umaximum, sclamp]
  bv_decide

/-- Signed ADD_MIN/ADD_MAX with CLAMP are the unclamped results raised to zero. -/
theorem lane_addMinMax_s_clamp (a b c : BitVec 32) :
    lane .addMin true true a b c = lane .max true false (lane .addMin true false a b c) 0 0 ∧
      lane .addMax true true a b c = lane .max true false (lane .addMax true false a b c) 0 0 := by
  simp only [lane, select, biasedSum, Op.isAddSelect, Op.readsC, uminimum, umaximum, sclamp]
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, the Wave32 template is the EXEC lifting of `lane`. -/
theorem minmax_lift (op : Op) (s : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~aluClamp) = .ok ()) :
    minmax op s flags mode exec d a b c =
      .ok (Vgpr.mapExec exec d fun i => lane op s (mode &&& aluClamp != 0) a[i] b[i] c[i]) := by
  unfold minmax
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int.MinMax
