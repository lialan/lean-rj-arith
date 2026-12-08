-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Int.Int16

/-!
# 16-bit multiply-add and three-input selections (`integer16_ternary.cpp`)

`V_MAD_U16`/`V_MAD_I16`, `V_MIN3`/`V_MAX3`/`V_MED3` on 16-bit elements (True16 forms) and the
packed `V_PK_MAD_*16`, `V_PK_MIN3_*16`, `V_PK_MAX3_*16`, `V_PK_ADD_MIN_*16`,
`V_PK_ADD_MAX_*16`. Half selection, the True16 destination write and DPP follow
`RjArith.Int.Int16` with a third source C (`PK_LO_C_HIGH`/`PK_HI_C_LOW`, `ALU_HIGH_C`).

`element` is the per-element kernel: the selected halves widen to `int64_t`; MAD computes
`x * y + z` exactly and CLAMP saturates it to the 16-bit range; ADD_MIN/ADD_MAX always saturate
`x + y` before selecting with `z`; MIN3/MAX3/MED3 select. Signed ADD_MIN/ADD_MAX with CLAMP, and
signed packed MIN3/MAX3 with CLAMP, additionally raise negative results to zero. The low 16 bits
are the element.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:16-174 @ e74d2436
-/
namespace RjArith.Int.Int16Ternary
open RjArith RjArith.Int.ArithBits
open RjArith.Int.Int16 (widen)
open RjArith.Float.Half (halfOf writeHalf)

/-- The operation selector `Integer16Ternary`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.h:13 @ e74d2436 -/
inductive Op where
  | mad
  | min
  | max
  | median
  | addMin
  | addMax
  deriving DecidableEq, Repr

/-- MIN3 and MAX3: the operations whose signed packed forms raise negative results to zero
under CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:117-123 @ e74d2436 -/
def Op.isMinOrMax : Op → Bool
  | .min | .max => true
  | _ => false

/-- The `int64_t` value of one element before narrowing, from the widened operands `x`, `y`,
`z`: MAD (CLAMP saturates `x * y + z`), ADD_MIN/ADD_MAX (always saturate `x + y`, then select;
signed CLAMP raises negative results to zero), MIN3, MAX3, MED3.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:90-116 @ e74d2436 -/
def value (op : Op) (signed clamp : Bool) (x y z : BitVec 64) : BitVec 64 :=
  let lo : BitVec 64 := if signed then -32768 else 0
  let hi : BitVec 64 := if signed then 32767 else 65535
  match op with
  | .mad => if clamp then sclamp (x * y + z) lo hi else x * y + z
  | .addMin =>
    if signed && clamp then smaximum (sminimum (sclamp (x + y) lo hi) z) 0
    else sminimum (sclamp (x + y) lo hi) z
  | .addMax =>
    if signed && clamp then smaximum (smaximum (sclamp (x + y) lo hi) z) 0
    else smaximum (sclamp (x + y) lo hi) z
  | .min => sminimum (sminimum x y) z
  | .max => smaximum (smaximum x y) z
  | .median => smaximum (sminimum x y) (sminimum (smaximum x y) z)

/-- One element of `ternary<Signed, Op, Packed>` at CPU level 0, from the selected 16-bit halves
of A, B and C: `value` on the widened halves, then for signed packed MIN3/MAX3 with CLAMP a
maximum with zero, then the low 16 bits.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:85-124 @ e74d2436 -/
def element (op : Op) (signed packed clamp : Bool) (a b c : BitVec 16) : BitVec 16 :=
  let v := value op signed clamp (widen signed a) (widen signed b) (widen signed c)
  (if packed && signed && op.isMinOrMax && clamp then smaximum v 0 else v).setWidth 16

/-- The packed selector word of the portable loop: the packed controls, or for True16 forms
`ALU_HIGH_A/B/C` and `ALU_CLAMP` translated to `PK_LO_A/B/C_HIGH` and `PK_CLAMP`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:73-81 @ e74d2436 -/
def selectorMode (packed : Bool) (mode : BitVec 64) : BitVec 64 :=
  if packed then mode
  else (if mode &&& aluHighA != 0 then pkLoAHigh else 0) |||
    (if mode &&& aluHighB != 0 then pkLoBHigh else 0) |||
    (if mode &&& aluHighC != 0 then pkLoCHigh else 0) |||
    (if mode &&& aluClamp != 0 then pkClamp else 0)

/-- One lane's 32-bit result word before the destination write (see `RjArith.Int.Int16.lane`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:82-126 @ e74d2436 -/
def lane (op : Op) (signed packed : Bool) (am : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let clamp := am &&& pkClamp != 0
  let lo := element op signed packed clamp (halfOf a (am &&& pkLoAHigh != 0))
    (halfOf b (am &&& pkLoBHigh != 0)) (halfOf c (am &&& pkLoCHigh != 0))
  if packed then
    let hi := element op signed packed clamp (halfOf a (am &&& pkHiALow == 0))
      (halfOf b (am &&& pkHiBLow == 0)) (halfOf c (am &&& pkHiCLow == 0))
    hi ++ lo
  else lo.setWidth 32

/-- The accepted low controls (`known`): the packed half selectors of A, B and C and
`PK_CLAMP`, or `ALU_HIGH_A/B/C/D` and `ALU_CLAMP` for True16 forms.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:45-50 @ e74d2436 -/
def accepted (packed : Bool) : BitVec 64 :=
  if packed then
    pkLoAHigh ||| pkLoBHigh ||| pkLoCHigh ||| pkHiALow ||| pkHiBLow ||| pkHiCLow ||| pkClamp
  else aluHighA ||| aluHighB ||| aluHighC ||| aluHighD ||| aluClamp

/-- `ternary<Signed, Op, Packed>` on one Wave32: controls above bit 31 are DPP for True16 forms
(`Dpp.dispatch` routes A) and `INVALID_FLAGS` for packed forms; the low 32 bits are validated
against the form's selectors and CLAMP; an empty EXEC changes nothing; active lanes get `lane`,
written whole (packed) or into the `ALU_HIGH_D` half (True16).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:27-138 @ e74d2436 -/
def ternary (op : Op) (signed packed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  let run (mode : BitVec 64) (exec : BitVec 32) (a : Vgpr 32) : Except RjError (Vgpr 32) := do
    validate flags (mode &&& ~~~accepted packed)
    if exec == 0 then return d
    let am := selectorMode packed mode
    let high := mode &&& aluHighD != 0
    return Vgpr.mapExec exec d fun i =>
      let r := lane op signed packed am a[i] b[i] c[i]
      if packed then r else writeHalf d[i] high (r.setWidth 16)
  if packed && mode >>> 32 != 0 then .error .invalidFlags
  else Dpp.dispatch exec mode a run

/-- `ternary_wave64<Signed, Op, Packed>`: validate all controls with EXEC 0, keep the destination
for an empty EXEC, then run `ternary` on the low and the high 32 lanes, each half with its own
two DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:140-172 @ e74d2436 -/
def ternaryWave64 (op : Op) (signed packed : Bool) (flags mode exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      ternary op signed packed flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-! ## Element lemmas (all inputs, by `bv_decide`) -/

/-- Without CLAMP, MAD is the wrapping 16-bit `a * b + c` for both signednesses. -/
theorem element_mad (s p : Bool) (a b c : BitVec 16) :
    element .mad s p false a b c = a * b + c := by
  cases s <;> simp only [element, value, Op.isMinOrMax, widen] <;> bv_decide

/-- MIN3 and MAX3 are two MIN or MAX operations (combine: `min (min a b) c → min3`), for the
True16 forms and for unsigned or unclamped packed forms. -/
theorem element_min3_max3 (s k : Bool) (a b c : BitVec 16) :
    element .min s false k a b c = Int16.element .min s k (Int16.element .min s k a b) c ∧
      element .max s false k a b c = Int16.element .max s k (Int16.element .max s k a b) c := by
  cases s <;>
    simp only [element, value, Op.isMinOrMax, Int16.element, widen, sminimum, smaximum] <;>
    bv_decide

/-- MED3 is symmetric in its three operands. -/
theorem element_med3_comm (s p k : Bool) (a b c : BitVec 16) :
    element .median s p k a b c = element .median s p k b a c ∧
      element .median s p k a b c = element .median s p k a c b := by
  cases s <;> simp only [element, value, Op.isMinOrMax, widen, sminimum, smaximum] <;>
    bv_decide

/-- MED3 with ordered bounds is a clamp (combine: `min (max x lo) hi → med3 x lo hi`), signed
and unsigned. -/
theorem element_med3_clamp (p k : Bool) (x lo hi : BitVec 16) :
    (lo.sle hi → element .median true p k x lo hi =
      Int16.element .min true false (Int16.element .max true false x lo) hi) ∧
    (lo.ule hi → element .median false p k x lo hi =
      Int16.element .min false false (Int16.element .max false false x lo) hi) := by
  simp only [element, value, Op.isMinOrMax, Int16.element, widen, sminimum, smaximum]
  bv_decide

/-- ADD_MIN and ADD_MAX select with the saturating sum, whatever CLAMP says. -/
theorem element_addMinMax_u (p k : Bool) (a b c : BitVec 16) :
    element .addMin false p k a b c =
        Int16.element .min false false (Int16.element .add false true a b) c ∧
      element .addMax false p k a b c =
        Int16.element .max false false (Int16.element .add false true a b) c := by
  simp only [element, value, Op.isMinOrMax, Int16.element, widen, sminimum, smaximum, sclamp]
  bv_decide

/-- Signed ADD_MAX with CLAMP never produces a negative element. -/
theorem element_addMax_s_clamp_nonneg (p : Bool) (a b c : BitVec 16) :
    (element .addMax true p true a b c).msb = false := by
  simp only [element, value, Op.isMinOrMax, widen, smaximum, sclamp]
  bv_decide

/-- Signed packed MIN3 with CLAMP raises negative minima to zero. -/
theorem element_pk_min3_s_clamp (a b c : BitVec 16) :
    element .min true true true a b c =
      Int16.element .max true false (element .min true true false a b c) 0 := by
  simp only [element, value, Op.isMinOrMax, Int16.element, widen, sminimum, smaximum]
  bv_decide

/-! ## Lane lemmas -/

/-- With no half selector set, the packed lane works on the low halves for the low element and
on the high halves for the high element, with or without `PK_CLAMP`. -/
theorem lane_packed_default (op : Op) (s k : Bool) (a b c : BitVec 32) :
    lane op s true (if k then pkClamp else 0) a b c =
      element op s true k (a.extractLsb' 16 16) (b.extractLsb' 16 16) (c.extractLsb' 16 16) ++
        element op s true k (a.extractLsb' 0 16) (b.extractLsb' 0 16) (c.extractLsb' 0 16) := by
  cases k <;>
    simp only [lane, halfOf, pkClamp, pkLoAHigh, pkLoBHigh, pkLoCHigh, pkHiALow, pkHiBLow,
      pkHiCLow] <;>
    congr 2 <;> bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, the Wave32 template is the EXEC lifting of `lane`,
written whole (packed) or into the `ALU_HIGH_D` half (True16). -/
theorem ternary_lift (op : Op) (s p : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~accepted p) = .ok ()) :
    ternary op s p flags mode exec d a b c =
      .ok (Vgpr.mapExec exec d fun i =>
        if p then lane op s p (selectorMode p mode) a[i] b[i] c[i]
        else writeHalf d[i] (mode &&& aluHighD != 0)
          ((lane op s p (selectorMode p mode) a[i] b[i] c[i]).setWidth 16)) := by
  unfold ternary
  rw [ite_eq_right (by simp [hdpp]), Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int.Int16Ternary
