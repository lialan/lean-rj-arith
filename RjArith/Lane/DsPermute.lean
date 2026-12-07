-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Lane.Common

/-!
# DS permutes (`DS_PERMUTE_B32`, `DS_BPERMUTE_B32`, `DS_BPERMUTE_FI_B32`)

Register-only DS lane permutations (`src/register/ds_permute.cpp`), no LDS storage. Each lane's
byte address is `addr + offset` (`uint32_t`), and bits `[6:2]` (groups of 32 lanes) or `[7:2]`
(the RDNA4 Wave64 forms, one group of 64) select a lane within the lane's group (`dsLane`).

- BPERMUTE gathers: an active lane reads DATA at its selected lane; an inactive source supplies
  zero, except for the FI form, which reads inactive sources too.
- PERMUTE scatters: every active lane sends DATA to its selected lane; an active destination
  that no active lane selects receives zero, and on collisions the highest active source lane
  wins (rj-arith's deterministic choice, following the ISA pseudocode; upstream's in-order loop
  where the last writer wins). `dsPermute` states it per destination (`scatterSource`).

Inactive destinations are preserved. All sources are read before any store, so whole-register
aliases of D with ADDR or DATA give the functional result.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:71-119 @ e74d2436
-/
namespace RjArith.Lane

/-- The lane a DS permute addresses from `lane`: the lane's group of `group` lanes (a power of
two), at index `(address >> 2) mod group`.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:53-54 @ e74d2436 -/
def dsLane (group lane address : BitVec 32) : BitVec 32 :=
  (lane &&& ~~~(group - 1)) ||| ((address >>> 2) &&& (group - 1))

/-- PERMUTE's source for destination lane `dst`: the highest lane `l` that is active in EXEC and
addresses `dst` (`sel l = dst`), or `none`.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:57-63 @ e74d2436 -/
def scatterSource {n : Nat} (exec : BitVec n) (sel : Nat → Nat) (dst : Nat) : Option Nat :=
  (List.range n).reverse.find? fun l => exec.getLsbD l && sel l == dst

/-- `permute<Backward, Lanes, Group, ReadInactive>`: controls above bit 31 are `INVALID_FLAGS`,
every low control is unsupported, an empty EXEC keeps `d`; otherwise every active lane gets its
gathered (BPERMUTE) or scattered (PERMUTE) DATA word, with `offset` added to every address.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:19-72 @ e74d2436 -/
def dsPermute {n : Nat} (backward readInactive : Bool) (group : BitVec 32) (flags mode : BitVec 64)
    (exec : BitVec n) (d addr data : Vgpr n) (offset : BitVec 16) : Except RjError (Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 then return d
  let sel (l : Nat) : Nat :=
    (dsLane group (BitVec.ofNat 32 l) (addr.lane l + offset.setWidth 32)).toNat
  if backward then
    return Vgpr.mapExec exec d fun i =>
      let s := sel i.val
      if readInactive || exec.getLsbD s then data.lane s else 0
  else
    return Vgpr.mapExec exec d fun i =>
      match scatterSource exec sel i.val with
      | some l => data.lane l
      | none => 0

/-! ## Routing facts -/

/-- A DS permute addresses a lane of the same group: 32-lane groups keep bit 5 of the lane, the
Wave64 RDNA4 forms address all 64 lanes. -/
theorem dsLane_group (lane address : BitVec 32) (hl : lane < 64) :
    dsLane 32 lane address >>> 5 = lane >>> 5 ∧ dsLane 64 lane address < 64 := by
  unfold dsLane
  bv_decide

/-- The selected lane is address bits `[6:2]` within the group of 32. -/
theorem dsLane_index (lane address : BitVec 32) :
    dsLane 32 lane address &&& 31 = (address >>> 2) &&& 31 := by
  unfold dsLane
  bv_decide

/-- A scatter source is active and addresses the destination; no higher active lane does. -/
theorem scatterSource_spec {n : Nat} (exec : BitVec n) (sel : Nat → Nat) (dst l : Nat)
    (h : scatterSource exec sel dst = some l) :
    l < n ∧ exec.getLsbD l = true ∧ sel l = dst ∧
      ∀ m, l < m → m < n → ¬(exec.getLsbD m = true ∧ sel m = dst) := by
  unfold scatterSource at h
  have hmem := List.mem_of_find?_eq_some h
  have hp := List.find?_some h
  simp only [List.mem_reverse, List.mem_range] at hmem
  simp only [Bool.and_eq_true, beq_iff_eq] at hp
  refine ⟨hmem, hp.1, hp.2, ?_⟩
  intro m hlm hm ⟨he, hs⟩
  rw [List.find?_eq_some_iff_append] at h
  obtain ⟨_, as, bs, heq, hbefore⟩ := h
  have hmem' : m ∈ (List.range n).reverse := by simp [hm]
  rw [heq] at hmem'
  rcases List.mem_append.1 hmem' with hin | hin
  · have := hbefore m hin
    simp [he, hs] at this
  · -- after `l` in the reversed list means a smaller lane
    rcases List.mem_cons.1 hin with rfl | hin
    · omega
    · have hsorted : List.Pairwise (· > ·) (List.range n).reverse := by
        rw [List.pairwise_reverse]
        exact List.pairwise_lt_range
      rw [heq] at hsorted
      have := List.pairwise_append.1 hsorted
      have := (List.pairwise_cons.1 this.2.1).1 m hin
      omega

end RjArith.Lane
