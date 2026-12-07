-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Lane.Common

/-!
# Moves (`V_MOV_B32`, `V_MOV_B16`)

Bit-preserving copies with EXEC masking, DPP8/DPP16 routing of A and the ALU sign modifiers
(`src/register/move.cpp`). Nothing is interpreted as floating point: ABS_A clears and NEG_A
toggles the sign bit of the (selected) source, in that order, and every other bit (NaN payloads
included) is kept. `V_MOV_B16` also accepts and ignores OMOD and CLAMP.

- `movB32Word`, `movB16Word`: the per-lane kernels;
- `vMovB32`, `vMovB16`: the Wave32 entry bodies after the prologue (`Dpp.dispatch`, validation of
  the low controls, EXEC);
- `moveWave64`: `move_wave64<Half>`, the Wave64 template (`Dpp.wave64Halves`).

Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:17-38 @ e74d2436
-/
namespace RjArith.Lane

/-- `V_MOV_B32` on one lane: ABS_A clears bit 31, then NEG_A toggles it. Without modifiers this
is the identity (upstream's plain-copy loops).
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:50-73 @ e74d2436 -/
def movB32Word (mode : BitVec 64) (x : BitVec 32) : BitVec 32 :=
  let keep : BitVec 32 := if mode &&& aluAbsA != 0 then 0x7fffffff else 0xffffffff
  let toggle : BitVec 32 := if mode &&& aluNegA != 0 then 0x80000000 else 0
  (x &&& keep) ^^^ toggle

/-- `V_MOV_B16` on one lane: the HIGH_A half of the source, ABS_A then NEG_A on its bit 15,
written to the HIGH_D half of the old destination word; the other half is kept.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:112-128 @ e74d2436 -/
def movB16Word (mode : BitVec 64) (old x : BitVec 32) : BitVec 32 :=
  let sa : BitVec 32 := if mode &&& aluHighA != 0 then 16 else 0
  let sd : BitVec 32 := if mode &&& aluHighD != 0 then 16 else 0
  let v := (x >>> sa) &&& 0xffff
  let v := if mode &&& aluAbsA != 0 then v &&& 0x7fff else v
  let v := if mode &&& aluNegA != 0 then v ^^^ 0x8000 else v
  (old &&& ~~~((0xffff : BitVec 32) <<< sd)) ||| (v <<< sd)

/-- `rj_arith_v_mov_b32_w32` after its prologue (`flags` resolved to strict and validated): DPP
routes A (`Dpp.dispatch`; the recursive call re-runs the idempotent prologue), the low controls
accept only ABS_A and NEG_A, an empty EXEC changes nothing, and active lanes get `movB32Word` of
their (routed) source.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:18-75 @ e74d2436 -/
def vMovB32 (flags mode : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~(aluAbsA ||| aluNegA))
    if exec == 0 then return d
    return Vgpr.mapExec exec d fun i => movB32Word mode a[i]

/-- `rj_arith_v_mov_b16_w32` after its prologue: as `vMovB32`, with HIGH_A/HIGH_D half selection
and OMOD/CLAMP accepted and ignored (`movB16Word`).
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:79-130 @ e74d2436 -/
def vMovB16 (flags mode : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let known := aluHighA ||| aluHighD ||| aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp
    validate flags (mode &&& ~~~known)
    if exec == 0 then return d
    return Vgpr.mapExec exec d fun i => movB16Word mode d[i] a[i]

/-- `move_wave64<Half>`: validate all controls with an empty EXEC, keep `d` for an empty EXEC,
then run `vMovB16` (`half`) or `vMovB32` on the low and the high 32 lanes, each with its own two
DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:134-191 @ e74d2436 -/
def moveWave64 (half : Bool) (flags mode exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => (if half then vMovB16 else vMovB32) flags mode exec (d.half h) (a.half h))
    Vgpr.ofHalves

/-! ## Lemmas -/

/-- Without modifiers `V_MOV_B32` copies the word. -/
theorem movB32Word_zero (x : BitVec 32) : movB32Word 0 x = x := by
  unfold movB32Word
  bv_decide

/-- `V_MOV_B32` changes at most the sign bit. -/
theorem movB32Word_payload (mode : BitVec 64) (x : BitVec 32) :
    movB32Word mode x &&& 0x7fffffff = x &&& 0x7fffffff := by
  unfold movB32Word
  split <;> split <;> bv_decide

/-- ABS then NEG: the sign bit of the result is NEG_A xor (not ABS_A and the source sign). -/
theorem movB32Word_sign (abs neg : Bool) (x : BitVec 32) :
    movB32Word ((if abs then aluAbsA else 0) ||| (if neg then aluNegA else 0)) x >>> 31 =
      ((if neg then 1 else 0 : BitVec 32) ^^^ (if abs then 0 else x >>> 31 : BitVec 32)) := by
  cases abs <;> cases neg <;> simp only [movB32Word, aluAbsA, aluNegA] <;> bv_decide

/-- `V_MOV_B16` keeps the unselected destination half: the high half with HIGH_D clear, the low
half with HIGH_D set. -/
theorem movB16Word_keeps_half (mode : BitVec 64) (old x : BitVec 32) :
    (mode &&& aluHighD = 0 → movB16Word mode old x >>> 16 = old >>> 16) ∧
    (mode &&& aluHighD ≠ 0 → movB16Word mode old x &&& 0xffff = old &&& 0xffff) := by
  constructor
  · intro h
    simp only [movB16Word, h, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
    split <;> split <;> split <;> bv_decide
  · intro h
    have h' : (mode &&& aluHighD != 0) = true := by simpa using h
    simp only [movB16Word, h', ↓reduceIte]
    split <;> split <;> split <;> bv_decide

/-- Without DPP and with valid controls, `V_MOV_B32` is the EXEC lifting of `movB32Word`. -/
theorem vMovB32_lift (flags mode : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32)
    (hdpp : mode >>> 32 = 0) (hv : validate flags (mode &&& ~~~(aluAbsA ||| aluNegA)) = .ok ()) :
    vMovB32 flags mode exec d a = .ok (Vgpr.mapExec exec d fun i => movB32Word mode a[i]) := by
  unfold vMovB32
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Lane
