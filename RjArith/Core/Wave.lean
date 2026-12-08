-- SPDX-License-Identifier: MIT
import RjArith.Core.BitVecRuntime
/-!
Wave-level operand vocabulary and EXEC lifting.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:87-101 @ e74d2436
-/
namespace RjArith

/-- One VGPR: one 32-bit word per lane, VGPR-major as in the C API. -/
abbrev Vgpr (n : Nat) := Vector (BitVec 32) n

/-- Lift a per-lane function over a wave under EXEC: active lanes get `f`,
inactive lanes keep the old destination word. The old destination is an
explicit input, which is how the functional model represents
"inactive destination lanes are unchanged". -/
def Vgpr.mapExec {n : Nat} (exec : BitVec n) (old : Vgpr n)
    (f : Fin n → BitVec 32) : Vgpr n :=
  Vector.ofFn fun i => if exec[i.val] then f i else old[i]

theorem Vgpr.mapExec_inactive {n : Nat} (exec : BitVec n) (old : Vgpr n)
    (f : Fin n → BitVec 32) (i : Fin n) (h : exec[i.val] = false) :
    (Vgpr.mapExec exec old f)[i] = old[i] := by
  simp [Vgpr.mapExec, h]

theorem Vgpr.mapExec_active {n : Nat} (exec : BitVec n) (old : Vgpr n)
    (f : Fin n → BitVec 32) (i : Fin n) (h : exec[i.val] = true) :
    (Vgpr.mapExec exec old f)[i] = f i := by
  simp [Vgpr.mapExec, h]

/-- With an empty EXEC nothing changes. -/
theorem Vgpr.mapExec_zero {n : Nat} (old : Vgpr n) (f : Fin n → BitVec 32) :
    Vgpr.mapExec 0 old f = old := by
  apply Vector.ext
  intro i hi
  simp [Vgpr.mapExec]

/-- Lane `i` of a VGPR, zero past the last lane. Total, so routing code can index a VGPR with a
computed lane number without a bounds proof. -/
def Vgpr.lane {n : Nat} (a : Vgpr n) (i : Nat) : BitVec 32 :=
  if h : i < n then a[i] else 0

/-- Lanes `32h .. 32h + 31` of a Wave64 VGPR as a Wave32 VGPR (`d[0] + half * 32` upstream). -/
def Vgpr.half (a : Vgpr 64) (h : Nat) : Vgpr 32 :=
  Vector.ofFn fun i => a.lane (32 * h + i.val)

/-- A Wave64 VGPR from its low and high Wave32 halves. -/
def Vgpr.ofHalves (lo hi : Vgpr 32) : Vgpr 64 :=
  Vector.ofFn fun i => if i.val < 32 then lo.lane i.val else hi.lane (i.val - 32)

/-- The low (`h = 0`) or high (`h = 1`) 32 bits of a Wave64 EXEC mask. -/
def execHalf (exec : BitVec 64) (h : Nat) : BitVec 32 := exec.extractLsb' (32 * h) 32

theorem Vgpr.ofHalves_half (a : Vgpr 64) : Vgpr.ofHalves (a.half 0) (a.half 1) = a := by
  apply Vector.ext
  intro i hi
  simp only [Vgpr.ofHalves, Vgpr.half, Vgpr.lane, Vector.getElem_ofFn]
  by_cases h : i < 32
  · simp [h, hi]
  · have h1 : i - 32 < 32 := by omega
    have h2 : 32 * 1 + (i - 32) = i := by omega
    simp [h, h1, h2, hi]

/-- A lane mask from a per-lane predicate: bit `i` is `p i`. Built bit by bit with
`BitVec.cons`, so for a fixed width it unfolds to one Boolean per lane, which `bv_decide`
treats as atoms; `getLsbD_laneMask` states it bit by bit. -/
def laneMask : {n : Nat} → (Fin n → Bool) → BitVec n
  | 0, _ => 0#0
  | n + 1, p => BitVec.cons (p (Fin.last n)) (laneMask fun i => p i.castSucc)

theorem getLsbD_laneMask : ∀ {n : Nat} (p : Fin n → Bool) (i : Nat),
    (laneMask p).getLsbD i = if h : i < n then p ⟨i, h⟩ else false
  | 0, p, i => by simp [laneMask]
  | n + 1, p, i => by
    simp only [laneMask, BitVec.getLsbD_cons, getLsbD_laneMask]
    by_cases hi : i = n
    · subst hi
      simp [Fin.last]
    · by_cases h : i < n
      · simp [hi, h, show i < n + 1 by omega]
      · simp [hi, h, show ¬i < n + 1 by omega]

theorem getElem_laneMask {n : Nat} (p : Fin n → Bool) (i : Nat) (h : i < n) :
    (laneMask p)[i] = p ⟨i, h⟩ := by
  rw [← BitVec.getLsbD_eq_getElem, getLsbD_laneMask, dite_eq_left h]

end RjArith
