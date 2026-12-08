-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Lane.Common

/-!
# Conditional selection (`V_CNDMASK_B32`, `V_CNDMASK_B16`)

Per-lane selection between A and B by a lane-mask condition (`src/register/cndmask.cpp`): bit
`lane` of `condition` set selects B, clear selects A. ABS clears and NEG toggles the sign bit of
each (selected-half) source; the B16 form writes the HIGH_D half and keeps the other half. CLAMP
is accepted and ignored. DPP8/DPP16 route A only; B and the condition stay in their lanes.

- `cndmaskWord`: the per-lane kernel;
- `cndmask`: the Wave32 template `run<Half>`; `cndmaskWave64`: `run_wave64<Half>`;
- `cndmaskInplaceOnes`: `rj_arith_v_cndmask_b32_inplace_ones_w32`, an in-place fill of the
  selected words of an element array `d` with all ones (the array is both input and output).

Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:265-290 @ e74d2436
-/
namespace RjArith.Lane

/-- `run<Half>` on one lane: the selected source (B when `cond`, else A), after its half shift,
ABS and NEG; B16 writes it to the HIGH_D half of `old` and keeps the other half.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:53-70 @ e74d2436 -/
def cndmaskWord (half : Bool) (mode : BitVec 64) (cond : Bool) (old a b : BitVec 32) :
    BitVec 32 :=
  let sign : BitVec 32 := if half then 0x8000 else 0x80000000
  let shift (sel : BitVec 64) : BitVec 32 := if half && mode &&& sel != 0 then 16 else 0
  let clear (abs : BitVec 64) : BitVec 32 := if mode &&& abs != 0 then ~~~sign else 0xffffffff
  let flip (neg : BitVec 64) : BitVec 32 := if mode &&& neg != 0 then sign else 0
  let x := ((a >>> shift aluHighA) &&& clear aluAbsA) ^^^ flip aluNegA
  let y := ((b >>> shift aluHighB) &&& clear aluAbsB) ^^^ flip aluNegB
  let value := if cond then y else x
  let sd := shift aluHighD
  if half then (old &&& ~~~((0xffff : BitVec 32) <<< sd)) ||| ((value &&& 0xffff) <<< sd)
  else value

/-- `run<Half>` on one Wave32 (after the entry prologue): DPP routes A (`Dpp.dispatch`); the low
controls accept CLAMP (ignored), ABS_A/B and NEG_A/B, and for B16 HIGH_A/B/D; an empty EXEC
changes nothing; active lanes get `cndmaskWord` with condition bit `lane`.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:21-77 @ e74d2436 -/
def cndmask (half : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (condition : BitVec 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let known := aluClamp ||| aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB |||
      (if half then aluHighA ||| aluHighB ||| aluHighD else 0)
    validate flags (mode &&& ~~~known)
    if exec == 0 then return d
    return Vgpr.mapExec exec d fun i => cndmaskWord half mode (condition.getLsbD i) d[i] a[i] b[i]

/-- `run_wave64<Half>`: validate all controls with an empty EXEC, keep `d` for an empty EXEC,
then run `cndmask` on each 32-lane half with that half's EXEC, condition bits and DPP16 rows
(`Dpp.wave64Halves`). Without DPP upstream shares one SIMD call across the wave above CPU level
0; the baseline is the two halves.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:81-128 @ e74d2436 -/
def cndmaskWave64 (half : Bool) (flags mode exec : BitVec 64) (d a b : Vgpr 64)
    (condition : BitVec 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => cndmask half flags mode exec (d.half h) (a.half h) (b.half h)
      (execHalf condition h))
    Vgpr.ofHalves

/-- `rj_arith_v_cndmask_b32_inplace_ones_w32`: resolve Compatibility to strict, validate `flags`
(no controls), then set the words of `d` selected by `lanes` to all ones and keep the others.
`d` is an in-place element array: its old value is an input and the result replaces it; an empty
`lanes` mask touches nothing (upstream accepts a null `d` then).
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:133-159 @ e74d2436 -/
def cndmaskInplaceOnes (flags : BitVec 64) (lanes : BitVec 32) (d : Vector (BitVec 32) 32) :
    Except RjError (Vector (BitVec 32) 32) := do
  let flags := resolveCompatibility flags semStrict
  validate flags 0
  if lanes == 0 then return d
  return Vector.ofFn fun i => if lanes.getLsbD i then BitVec.allOnes 32 else d[i]

/-! ## Lemmas -/

/-- Without modifiers B32 selects B where the condition bit is set and A elsewhere. -/
theorem cndmaskWord_b32_select (cond : Bool) (old a b : BitVec 32) :
    cndmaskWord false 0 cond old a b = if cond then b else a := by
  cases cond <;> simp only [cndmaskWord] <;> bv_decide

/-- B32 with modifiers: the result is the selected source with only its sign bit changed. -/
theorem cndmaskWord_b32_payload (mode : BitVec 64) (cond : Bool) (old a b : BitVec 32) :
    cndmaskWord false mode cond old a b &&& 0x7fffffff =
      (if cond then b else a) &&& 0x7fffffff := by
  cases cond <;> simp only [cndmaskWord, Bool.false_and, Bool.false_eq_true, ↓reduceIte] <;>
    split <;> split <;> bv_decide

/-- B16 keeps the unselected destination half. -/
theorem cndmaskWord_b16_keeps_half (mode : BitVec 64) (cond : Bool) (old a b : BitVec 32) :
    (mode &&& aluHighD = 0 → cndmaskWord true mode cond old a b >>> 16 = old >>> 16) ∧
    (mode &&& aluHighD ≠ 0 → cndmaskWord true mode cond old a b &&& 0xffff = old &&& 0xffff) := by
  constructor
  · intro h
    simp only [cndmaskWord, h, bne_self_eq_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    bv_decide
  · intro h
    have h' : (mode &&& aluHighD != 0) = true := by simpa using h
    simp only [cndmaskWord, h', Bool.and_self, ↓reduceIte]
    bv_decide

/-- Without DPP and with valid controls, B32 is the EXEC lifting of the selection by condition
bit `lane`. -/
theorem cndmask_b32_lift (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (condition : BitVec 32) (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~(aluClamp ||| aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB |||
      0)) = .ok ()) :
    cndmask false flags mode exec d a b condition =
      .ok (Vgpr.mapExec exec d fun i => cndmaskWord false mode (condition.getLsbD i) d[i] a[i] b[i]) := by
  unfold cndmask
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [Bool.false_eq_true, ↓reduceIte, hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

/-- With valid `flags`, the in-place fill writes all ones exactly in the words `lanes` selects. -/
theorem cndmaskInplaceOnes_ok (flags : BitVec 64) (lanes : BitVec 32) (d : Vector (BitVec 32) 32)
    (hv : validate (resolveCompatibility flags semStrict) 0 = .ok ()) :
    cndmaskInplaceOnes flags lanes d =
      .ok (Vector.ofFn fun i => if lanes.getLsbD i then BitVec.allOnes 32 else d[i]) := by
  simp only [cndmaskInplaceOnes, hv, ok_bind]
  split
  · next hl =>
    simp only [beq_iff_eq] at hl
    subst hl
    simp only [pure_eq_ok, Except.ok.injEq]
    apply Vector.ext
    intro i hi
    simp
  · rfl

end RjArith.Lane
