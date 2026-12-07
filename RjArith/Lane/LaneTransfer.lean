-- SPDX-License-Identifier: MIT
import RjArith.Lane.Common

/-!
# Lane transfers (`V_READFIRSTLANE_B32`, `V_READLANE_B32`, `V_WRITELANE_B32`)

Transfers between one VGPR lane and a scalar value (`src/register/lane_transfer.cpp`). All three
copy raw bits and accept no controls (`noDppValidate`). READFIRSTLANE reads the first active lane,
or lane 0 for an empty EXEC; READLANE and WRITELANE ignore EXEC and take the lane index modulo the
wave size; WRITELANE keeps every other lane. The scalar result of a read may share storage with
the source upstream; values are read first, so the functional result is the same.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:241-263 @ e74d2436
-/
namespace RjArith.Lane

/-- The lane READFIRSTLANE reads: the lowest set bit of EXEC (`bit_count_zero<true>`), lane 0
for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:188 @ e74d2436 -/
def firstActiveLane {n : Nat} (exec : BitVec n) : Nat :=
  ((List.range n).find? exec.getLsbD).getD 0

/-- `rj_arith_v_readfirstlane_b32_w32/_w64` after the prologue: validate the controls, then read
A at the first active lane.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:177-191 @ e74d2436 -/
def readFirstLane {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (a : Vgpr n) :
    Except RjError (BitVec 32) := do
  noDppValidate flags mode
  return a.lane (firstActiveLane exec)

/-- `rj_arith_v_readlane_b32_w32/_w64` after the prologue: A at lane `lane mod n`.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:193-206 @ e74d2436 -/
def readLane {n : Nat} (flags mode : BitVec 64) (a : Vgpr n) (lane : BitVec 32) :
    Except RjError (BitVec 32) := do
  noDppValidate flags mode
  return a.lane (lane.toNat % n)

/-- `rj_arith_v_writelane_b32_w32/_w64` after the prologue: D with lane `lane mod n` replaced by
the scalar `x`.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:208-221 @ e74d2436 -/
def writeLane {n : Nat} (flags mode : BitVec 64) (d : Vgpr n) (x lane : BitVec 32) :
    Except RjError (Vgpr n) := do
  noDppValidate flags mode
  return Vector.ofFn fun i => if i.val = lane.toNat % n then x else d[i]

/-! ## Lemmas -/

/-- The first active lane is active (for a nonempty EXEC) and every lower lane is inactive. -/
theorem firstActiveLane_spec {n : Nat} (exec : BitVec n) (h : exec ≠ 0) :
    exec.getLsbD (firstActiveLane exec) = true ∧
      ∀ j < firstActiveLane exec, exec.getLsbD j = false := by
  have hex : ∃ i ∈ List.range n, exec.getLsbD i = true := by
    apply Classical.byContradiction
    intro hne
    apply h
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [List.mem_range, not_exists, not_and, Bool.not_eq_true] at hne
    simp [hne i hi]
  obtain ⟨i, hi, hx⟩ := hex
  unfold firstActiveLane
  cases hf : (List.range n).find? exec.getLsbD with
  | none =>
    rw [List.find?_eq_none] at hf
    exact absurd hx (by simpa using hf i hi)
  | some k =>
    simp only [Option.getD_some]
    rw [List.find?_range_eq_some] at hf
    exact ⟨hf.1, fun j hj => by simpa using hf.2.2 j hj⟩

/-- WRITELANE writes exactly lane `lane mod n`. -/
theorem writeLane_getElem {n : Nat} (flags mode : BitVec 64) (d r : Vgpr n) (x lane : BitVec 32)
    (h : writeLane flags mode d x lane = .ok r) (i : Fin n) :
    r[i] = if i.val = lane.toNat % n then x else d[i] := by
  unfold writeLane at h
  cases hv : noDppValidate flags mode with
  | error e => simp [hv] at h; cases h
  | ok u => simp only [hv] at h; cases h; simp

/-- READLANE after WRITELANE of the same lane returns the written value. -/
theorem readLane_writeLane {n : Nat} (hn : 0 < n) (flags mode : BitVec 64) (d r : Vgpr n)
    (x lane : BitVec 32) (h : writeLane flags mode d x lane = .ok r) :
    readLane flags mode r lane = .ok x := by
  have hv : noDppValidate flags mode = .ok () := by
    unfold writeLane at h
    cases hv : noDppValidate flags mode with
    | error e => simp [hv] at h; cases h
    | ok u => rfl
  have hl : lane.toNat % n < n := Nat.mod_lt _ hn
  have := writeLane_getElem flags mode d r x lane h ⟨_, hl⟩
  simp only [readLane, hv, Vgpr.lane, hl, ↓reduceDIte]
  simp at this
  rw [this]
  rfl

end RjArith.Lane
