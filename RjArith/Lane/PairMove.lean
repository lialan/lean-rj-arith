-- SPDX-License-Identifier: MIT
import RjArith.Lane.Common

/-!
# Pair moves (`V_MOV_B64`, `V_PK_MOV_B32`)

Two-register copies with EXEC masking (`src/register/pair_move.cpp`). `V_MOV_B64` copies A's two
words; `V_PK_MOV_B32` writes D0 from A (A1 with PK_LO_A_HIGH, else A0) and D1 from B (B1 with
PK_LO_B_HIGH, else B0). Raw bits are copied; inactive lanes keep D; both source words of a lane
are read before D is written, so whole-register overlap gives the functional result. Operands
are declared as two VGPRs each; `V_PK_MOV_B32` accesses only the selected word of A and of B.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:292-302 @ e74d2436
-/
namespace RjArith.Lane

/-- `move<Lanes, Packed>`: resolve Compatibility to strict, validate `flags` and `mode` (no
controls for `V_MOV_B64`, PK_LO_A_HIGH and PK_LO_B_HIGH for `V_PK_MOV_B32`; there is no DPP),
keep `d` for an empty EXEC, then copy the selected low and high source registers into D0 and D1
in active lanes. `b` is read only by the packed form.
Upstream: emulation/rocjitsu/lib/arith/src/register/pair_move.cpp:162-202 @ e74d2436 -/
def pairMove {n : Nat} (packed : Bool) (flags mode : BitVec 64) (exec : BitVec n)
    (d a b : Vector (Vgpr n) 2) : Except RjError (Vector (Vgpr n) 2) := do
  let flags := resolveCompatibility flags semStrict
  let known : BitVec 64 := if packed then pkLoAHigh ||| pkLoBHigh else 0
  validate flags (mode &&& ~~~known)
  if exec == 0 then return d
  let low := if packed && mode &&& pkLoAHigh != 0 then a[1] else a[0]
  let high := if packed then (if mode &&& pkLoBHigh != 0 then b[1] else b[0]) else a[1]
  return #v[Vgpr.mapExec exec d[0] fun i => low[i], Vgpr.mapExec exec d[1] fun i => high[i]]

/-! ## Lemmas -/

/-- With valid controls `V_MOV_B64` copies both words of A in active lanes. -/
theorem pairMove_b64_ok {n : Nat} (flags : BitVec 64) (exec : BitVec n) (d a b : Vector (Vgpr n) 2)
    (hv : validate (resolveCompatibility flags semStrict) 0 = .ok ()) :
    pairMove false flags 0 exec d a b =
      .ok #v[Vgpr.mapExec exec d[0] fun i => a[0][i], Vgpr.mapExec exec d[1] fun i => a[1][i]] := by
  have h0 : ((0 : BitVec 64) &&& ~~~(0 : BitVec 64)) = 0 := by decide
  simp only [pairMove, Bool.false_eq_true, ↓reduceIte, h0, hv, ok_bind, Bool.false_and]
  by_cases he : exec = 0
  · subst he
    simp only [beq_self_eq_true, ↓reduceIte, Vgpr.mapExec_zero, pure_eq_ok, Except.ok.injEq]
    apply Vector.ext
    intro i hi
    match i, hi with
    | 0, _ => rfl
    | 1, _ => rfl
  · simp only [he, beq_iff_eq, ↓reduceIte]
    rfl

end RjArith.Lane
