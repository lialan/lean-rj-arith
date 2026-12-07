-- SPDX-License-Identifier: MIT
/-!
Wave-level operand vocabulary and EXEC lifting.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:93-104 @ e74d2436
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

end RjArith
