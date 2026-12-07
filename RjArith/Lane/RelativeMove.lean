-- SPDX-License-Identifier: MIT
import RjArith.Lane.Move

/-!
# Relative moves (`V_MOVRELS_B32`, `V_MOVRELD_B32`, `V_MOVRELSD_B32`, `V_MOVRELSD_2_B32`)

`V_MOV_B32` between M0-relative registers of two register files (`src/register/relative_move.cpp`).
`d` and `a` are register-file views starting at VGPR 0 (upstream: `d_count` and `a_count` VGPRs);
`d_base`/`a_base` are the encoded register indices, and the M0 offsets apply to the source (RELS),
the destination (RELD), both (RELSD), or `M0[9:0]` to the source and `M0[25:16]` to the
destination (RELSD_2). Index sums are widened (no wrap). An offset above 255 or an index outside
the allocation redirects a source to VGPR 0 and discards a destination write; a source file of
zero VGPRs reads zeros. DPP and ABS/NEG apply as for `V_MOV_B32` to the selected source.

The kernel works on views of any length holding the accessed registers (`relMoveExtents` gives
the prefixes the reference accesses; registers past a view read as zero, `regAt`), so mirrors
never materialize a whole register file.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:183-223 @ e74d2436
-/
namespace RjArith.Lane

/-- The destination index of a relative move, if the write happens: `d_base + dst_offset` when
the offset is at most 255 and the index is inside the allocation (`d_count`).
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:35-39 @ e74d2436 -/
def relMoveDst (dCount dBase dstOffset : BitVec 32) : Option Nat :=
  let dst := dBase.toNat + dstOffset.toNat
  if dstOffset.toNat > 255 || dst ≥ dCount.toNat then none else some dst

/-- The source index of a relative move: `a_base + src_offset` when the offset is at most 255
and the index is inside the allocation, else VGPR 0; `none` for an empty source file (the source
reads as zeros).
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:36,41 @ e74d2436 -/
def relMoveSrc (aCount aBase srcOffset : BitVec 32) : Option Nat :=
  let src := aBase.toNat + srcOffset.toNat
  if aCount == 0 then none
  else some (if srcOffset.toNat ≤ 255 && src < aCount.toNat then src else 0)

/-- `move<Lanes>`: validate the controls with `mov` (`V_MOV_B32` of the wave size: `vMovB32` or
`moveWave64 false`, with the resolved `flags`) and an empty EXEC, before any index is formed;
then nothing is written for an empty EXEC or a discarded destination (`relMoveDst`); otherwise
`mov` runs on register `dst` of `d` with the selected source (`relMoveSrc`) and its result
replaces that register.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:17-43 @ e74d2436 -/
def relativeMove {n rd ra : Nat}
    (mov : BitVec 64 → BitVec n → Vgpr n → Vgpr n → Except RjError (Vgpr n))
    (mode : BitVec 64) (exec : BitVec n) (dCount aCount dBase aBase dstOffset srcOffset : BitVec 32)
    (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra) : Except RjError (Vector (Vgpr n) rd) := do
  let _ ← mov mode 0 (zeroVgpr n) (zeroVgpr n)
  if exec == 0 then return d
  match relMoveDst dCount dBase dstOffset with
  | none => return d
  | some dst =>
    let source := match relMoveSrc aCount aBase srcOffset with
      | some src => regAt a src
      | none => zeroVgpr n
    return setReg d dst (← mov mode exec (regAt d dst) source)

/-- The register-file prefixes (`d`, `a`) a relative move with valid controls accesses: through
the destination register when it is written (nonempty EXEC), and through the selected source
register then (none for an empty source file).
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:35-42 @ e74d2436 -/
def relMoveExtents {n : Nat} (exec : BitVec n) (dCount aCount dBase aBase dstOffset srcOffset : BitVec 32) :
    Nat × Nat :=
  if exec == 0 then (0, 0)
  else match relMoveDst dCount dBase dstOffset with
    | none => (0, 0)
    | some dst => (dst + 1, match relMoveSrc aCount aBase srcOffset with
      | some src => src + 1
      | none => 0)

/-- The M0 offsets of the four forms as `(dst_offset, src_offset)`: RELS `(0, M0)`, RELD
`(M0, 0)`, RELSD `(M0, M0)`, RELSD_2 `(M0[25:16], M0[9:0])`.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:56-57,69-70,82-83,95-96 @ e74d2436 -/
inductive RelMoveForm where
  | rels
  | reld
  | relsd
  | relsd2
  deriving DecidableEq, Repr

/-- `(dst_offset, src_offset)` of a form for a given M0.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:56-57,69-70,82-83,95-96 @ e74d2436 -/
def RelMoveForm.offsets (form : RelMoveForm) (m0 : BitVec 32) : BitVec 32 × BitVec 32 :=
  match form with
  | .rels => (0, m0)
  | .reld => (m0, 0)
  | .relsd => (m0, m0)
  | .relsd2 => ((m0 >>> 16) &&& 1023, m0 &&& 1023)

/-! ## Lemmas -/

/-- An out-of-range or discarded destination leaves the register file unchanged (validation
aside). -/
theorem relativeMove_discard {n rd ra : Nat}
    (mov : BitVec 64 → BitVec n → Vgpr n → Vgpr n → Except RjError (Vgpr n))
    (mode : BitVec 64) (exec : BitVec n) (dCount aCount dBase aBase dstOffset srcOffset : BitVec 32)
    (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra) (x : Vgpr n)
    (hv : mov mode 0 (zeroVgpr n) (zeroVgpr n) = .ok x)
    (hd : relMoveDst dCount dBase dstOffset = none) :
    relativeMove mov mode exec dCount aCount dBase aBase dstOffset srcOffset d a = .ok d := by
  simp only [relativeMove, hv, ok_bind, hd]
  split <;> rfl

/-- A destination index is always below `d_count`. -/
theorem relMoveDst_lt (dCount dBase dstOffset : BitVec 32) (dst : Nat)
    (h : relMoveDst dCount dBase dstOffset = some dst) : dst < dCount.toNat := by
  simp only [relMoveDst, Bool.or_eq_true, decide_eq_true_eq] at h
  split at h
  · cases h
  · next hc =>
    cases h
    omega

/-- A selected source index is below `a_count`. -/
theorem relMoveSrc_lt (aCount aBase srcOffset : BitVec 32) (src : Nat)
    (h : relMoveSrc aCount aBase srcOffset = some src) : src < aCount.toNat := by
  simp only [relMoveSrc, beq_iff_eq, Bool.and_eq_true, decide_eq_true_eq] at h
  split at h
  · cases h
  · next h0 =>
    have hz : aCount.toNat ≠ 0 := fun hz => h0 (BitVec.eq_of_toNat_eq (by simpa using hz))
    cases h
    split <;> omega

end RjArith.Lane
