-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar shifts (`scalar_shift.cpp`)

Logical and arithmetic shifts by `b mod w` (SCC `d != 0`) and the shifted additions
`S_LSHL<n>_ADD_U32` (SCC is the carry out of the 33..36-bit sum). The 32- and 64-bit shifts
share their code; the kernels are generic in the word width `w` (32 or 64).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:1-231 @ e74d2436
-/
namespace RjArith.Scalar

/-- The shift count `b & (w - 1)` of a `w`-bit shift (`unsigned count = b & 31` or `& 63`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:29,51 @ e74d2436 -/
def shiftCount (w : Nat) (b : BitVec 32) : BitVec 32 := b &&& BitVec.ofNat 32 (w - 1)

/-- `S_LSHL_B32`/`S_LSHL_B64`: `d = a << count`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:17-57 @ e74d2436 -/
def lshl {w : Nat} (a : BitVec w) (b : BitVec 32) : BitVec w × BitVec 32 :=
  withScc (a <<< shiftCount w b)

/-- `S_LSHR_B32`/`S_LSHR_B64`: `d = a >> count` (logical), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:61-101 @ e74d2436 -/
def lshr {w : Nat} (a : BitVec w) (b : BitVec 32) : BitVec w × BitVec 32 :=
  withScc (a >>> shiftCount w b)

/-- `S_ASHR_I32`/`S_ASHR_I64`: `(a >> count) | (count ? (0 - sign) << (w - count) : 0)` with
`sign = a >> (w - 1)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:105-147 @ e74d2436 -/
def ashr {w : Nat} (a : BitVec w) (b : BitVec 32) : BitVec w × BitVec 32 :=
  let count := shiftCount w b
  let sign := a >>> (w - 1)
  withScc ((a >>> count) |||
    (if count != 0 then (0 - sign) <<< (BitVec.ofNat 32 w - count) else 0))

/-- `S_LSHL<n>_ADD_U32` (`n` = 1..4): the 64-bit sum `(uint64_t(a) << n) + b`; `d` is its low
word and SCC is `sum > UINT32_MAX`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:151-231 @ e74d2436 -/
def lshlAdd (n : Nat) (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let wide : BitVec 64 := (a.setWidth 64 <<< n) + b.setWidth 64
  (wide.setWidth 32, scc ((0xffffffff : BitVec 64).ult wide))

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The arithmetic shifts are `BitVec.sshiftRight'` by the masked count. -/
theorem ashr_eq (a : BitVec 32) (c : BitVec 64) (b : BitVec 32) :
    (ashr a b).1 = a.sshiftRight' (b &&& 31) ∧ (ashr c b).1 = c.sshiftRight' (b &&& 63) := by
  simp only [ashr, shiftCount, withScc]
  bv_decide

/-- `S_LSHL<n>_ADD_U32` is `S_LSHL_B32` by `n` followed by `S_ADD_CO_U32`-style addition; the
carry covers the bits shifted out too. -/
theorem lshlAdd_eq (a b : BitVec 32) :
    (lshlAdd 1 a b).1 = (a <<< 1) + b ∧ (lshlAdd 2 a b).1 = (a <<< 2) + b ∧
      (lshlAdd 3 a b).1 = (a <<< 3) + b ∧ (lshlAdd 4 a b).1 = (a <<< 4) + b ∧
      ((lshlAdd 2 a b).2 = 0 ↔ (a >>> 30 = 0 ∧ BitVec.uaddOverflow (a <<< 2) b = false)) := by
  simp only [lshlAdd, scc]
  bv_decide

/-- Shift counts are taken modulo the width. -/
theorem lshl_mod (a b : BitVec 32) : lshl a (b + 32) = lshl a b ∧ lshr a (b + 32) = lshr a b := by
  simp only [lshl, lshr, shiftCount, withScc, scc, Prod.mk.injEq]
  bv_decide

end RjArith.Scalar
