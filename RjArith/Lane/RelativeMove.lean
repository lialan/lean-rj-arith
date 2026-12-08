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

/-- The source register of a relative move: register `relMoveSrc` of the view `a`, or zeros for
an empty source file.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:40-41 @ e74d2436 -/
def relMoveSource {n ra : Nat} (aCount aBase srcOffset : BitVec 32) (a : Vector (Vgpr n) ra) :
    Vgpr n :=
  match relMoveSrc aCount aBase srcOffset with
  | some src => regAt a src
  | none => zeroVgpr n

/-- `move<Lanes>`: validate the controls with `mov` (`V_MOV_B32` of the wave size: `vMovB32` or
`moveWave64 false`, with the resolved `flags`) and an empty EXEC, before any index is formed;
then nothing is written for an empty EXEC or a discarded destination (`relMoveDst`); otherwise
`mov` runs on register `dst` of `d` with the selected source (`relMoveSource`) and its result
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
    return setReg d dst (← mov mode exec (regAt d dst) (relMoveSource aCount aBase srcOffset a))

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

/-- `r'`, a result on the register-file view `d'`, extends `r`, a result on a view of `rd`
registers: equal on the first `rd` registers, `d'` unchanged above them, and the same error.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:183-191 @ e74d2436 -/
def ExtendsView {n rd rd' : Nat} (d' : Vector (Vgpr n) rd') :
    Except RjError (Vector (Vgpr n) rd) → Except RjError (Vector (Vgpr n) rd') → Prop
  | .ok r, .ok r' => (∀ i (h : i < rd) (h' : i < rd'), r'[i] = r[i]) ∧
      ∀ i (h : rd ≤ i) (h' : i < rd'), r'[i] = d'[i]
  | .error e, .error e' => e = e'
  | _, _ => False

/-- Prefix independence: a relative move on longer views `d'`, `a'` (for instance whole register
files of `d_count` and `a_count` VGPRs) that extend views `d`, `a` holding the accessed prefixes
(`relMoveExtents`) gives the same error, or the same registers on `d`'s prefix and `d'` unchanged
above it. So the kernel on the accessed prefixes (what mirrors read) determines it on whole
register files. -/
theorem relativeMove_extend {n rd ra rd' ra' : Nat}
    (mov : BitVec 64 → BitVec n → Vgpr n → Vgpr n → Except RjError (Vgpr n))
    (mode : BitVec 64) (exec : BitVec n) (dCount aCount dBase aBase dstOffset srcOffset : BitVec 32)
    (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra) (d' : Vector (Vgpr n) rd')
    (a' : Vector (Vgpr n) ra') (hrd : rd ≤ rd') (hra : ra ≤ ra')
    (hd : ∀ i (h : i < rd) (h' : i < rd'), d'[i] = d[i])
    (ha : ∀ i (h : i < ra) (h' : i < ra'), a'[i] = a[i])
    (hed : (relMoveExtents exec dCount aCount dBase aBase dstOffset srcOffset).1 ≤ rd)
    (hea : (relMoveExtents exec dCount aCount dBase aBase dstOffset srcOffset).2 ≤ ra) :
    ExtendsView d' (relativeMove mov mode exec dCount aCount dBase aBase dstOffset srcOffset d a)
      (relativeMove mov mode exec dCount aCount dBase aBase dstOffset srcOffset d' a') := by
  unfold relativeMove
  cases hv : mov mode 0 (zeroVgpr n) (zeroVgpr n) with
  | error e => simp only [error_bind, ExtendsView]
  | ok x =>
    simp only [ok_bind]
    by_cases he : exec = 0
    · subst he
      simp only [beq_self_eq_true, ↓reduceIte, pure_eq_ok, ExtendsView]
      exact ⟨hd, fun _ _ _ => by simp⟩
    · have hne : (exec == 0) = false := by simpa using he
      simp only [hne, Bool.false_eq_true, ↓reduceIte]
      cases hdst : relMoveDst dCount dBase dstOffset with
      | none =>
        simp only [pure_eq_ok, ExtendsView]
        exact ⟨hd, fun _ _ _ => by simp⟩
      | some dst =>
        have hdl : dst < rd := by
          simp only [relMoveExtents, hne, hdst, Bool.false_eq_true, ↓reduceIte] at hed
          omega
        have hdeq : regAt d' dst = regAt d dst := by
          rw [regAt_lt _ _ hdl, regAt_lt _ _ (by omega), hd dst hdl (by omega)]
        have hseq : relMoveSource aCount aBase srcOffset a' = relMoveSource aCount aBase srcOffset a := by
          unfold relMoveSource
          cases hs : relMoveSrc aCount aBase srcOffset with
          | none => rfl
          | some src =>
            have hsl : src < ra := by
              simp only [relMoveExtents, hne, hdst, hs, Bool.false_eq_true, ↓reduceIte] at hea
              omega
            simp only
            rw [regAt_lt _ _ hsl, regAt_lt _ _ (by omega), ha src hsl (by omega)]
        dsimp only
        rw [hdeq, hseq]
        cases hm : mov mode exec (regAt d dst) (relMoveSource aCount aBase srcOffset a) with
        | error e => simp only [error_bind, ExtendsView]
        | ok y =>
          simp only [ok_bind, pure_eq_ok, ExtendsView, setReg, Vector.getElem_ofFn]
          refine ⟨fun i h h' => ?_, fun i h h' => ?_⟩
          · by_cases hi : i = dst <;> simp [hi, hd i h h']
          · have : i ≠ dst := by omega
            simp [this]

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
