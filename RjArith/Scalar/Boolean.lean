-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar boolean operations and bit reversal (`scalar_boolean.cpp`)

The B32 and B64 forms run the same code on `uint32_t` and `uint64_t` words, so each kernel is
generic in the word width `w` (32 or 64); SCC is `d != 0` and always a 32-bit word. The legacy
spellings `S_ANDN2_*`/`S_ORN2_*` forward to `S_AND_NOT1_*`/`S_OR_NOT1_*` unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:1-451 @ e74d2436
-/
namespace RjArith.Scalar

/-- `S_AND_B32`/`S_AND_B64`: `d = a & b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:17-55 @ e74d2436 -/
def andB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (a &&& b)

/-- `S_OR_B32`/`S_OR_B64`: `d = a | b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:59-97 @ e74d2436 -/
def orB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (a ||| b)

/-- `S_XOR_B32`/`S_XOR_B64`: `d = a ^ b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:101-139 @ e74d2436 -/
def xorB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (a ^^^ b)

/-- `S_NAND_B32`/`S_NAND_B64`: `d = ~(a & b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:143-181 @ e74d2436 -/
def nandB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (~~~(a &&& b))

/-- `S_NOR_B32`/`S_NOR_B64`: `d = ~(a | b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:185-223 @ e74d2436 -/
def norB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (~~~(a ||| b))

/-- `S_XNOR_B32`/`S_XNOR_B64`: `d = ~(a ^ b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:227-265 @ e74d2436 -/
def xnorB {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (~~~(a ^^^ b))

/-- `S_AND_NOT1_B32`/`S_AND_NOT1_B64` (and `S_ANDN2_*`): `d = a & ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:269-307 @ e74d2436 -/
def andNot1B {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (a &&& ~~~b)

/-- `S_OR_NOT1_B32`/`S_OR_NOT1_B64` (and `S_ORN2_*`): `d = a | ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:311-349 @ e74d2436 -/
def orNot1B {w : Nat} (a b : BitVec w) : BitVec w × BitVec 32 := withScc (a ||| ~~~b)

/-- `S_NOT_B32`/`S_NOT_B64`: `d = ~a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:353-391 @ e74d2436 -/
def notB {w : Nat} (a : BitVec w) : BitVec w × BitVec 32 := withScc (~~~a)

/-- `bit_reverse<uint32_t>`: swap adjacent bits, pairs, nibbles, bytes, then the halfwords.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:88-104 @ e74d2436 -/
def bitReverse32 (x : BitVec 32) : BitVec 32 :=
  let m1 : BitVec 32 := 0x55555555
  let m2 : BitVec 32 := 0x33333333
  let m4 : BitVec 32 := 0x0f0f0f0f
  let m8 : BitVec 32 := 0x00ff00ff
  let x := ((x >>> 1) &&& m1) ||| ((x &&& m1) <<< 1)
  let x := ((x >>> 2) &&& m2) ||| ((x &&& m2) <<< 2)
  let x := ((x >>> 4) &&& m4) ||| ((x &&& m4) <<< 4)
  let x := ((x >>> 8) &&& m8) ||| ((x &&& m8) <<< 8)
  (x >>> 16) ||| (x <<< 16)

/-- `bit_reverse<uint64_t>`: the same swaps, then the halfword pairs and the words.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:88-104 @ e74d2436 -/
def bitReverse64 (x : BitVec 64) : BitVec 64 :=
  let m1 : BitVec 64 := 0x5555555555555555
  let m2 : BitVec 64 := 0x3333333333333333
  let m4 : BitVec 64 := 0x0f0f0f0f0f0f0f0f
  let m8 : BitVec 64 := 0x00ff00ff00ff00ff
  let x := ((x >>> 1) &&& m1) ||| ((x &&& m1) <<< 1)
  let x := ((x >>> 2) &&& m2) ||| ((x &&& m2) <<< 2)
  let x := ((x >>> 4) &&& m4) ||| ((x &&& m4) <<< 4)
  let x := ((x >>> 8) &&& m8) ||| ((x &&& m8) <<< 8)
  let m16 : BitVec 64 := 0x0000ffff0000ffff
  let x := ((x >>> 16) &&& m16) ||| ((x &&& m16) <<< 16)
  (x >>> 32) ||| (x <<< 32)

/-- `S_BREV_B32`: reverse the bits; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:395-409 @ e74d2436 -/
def brevB32 (a : BitVec 32) : BitVec 32 := bitReverse32 a

/-- `S_BREV_B64`: reverse the bits; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:413-427 @ e74d2436 -/
def brevB64 (a : BitVec 64) : BitVec 64 := bitReverse64 a

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The SWAR reversals are `BitVec.reverse`. -/
theorem bitReverse_eq (x : BitVec 32) (y : BitVec 64) :
    bitReverse32 x = x.reverse ∧ bitReverse64 y = y.reverse := by
  simp only [bitReverse32, bitReverse64]
  bv_decide

/-- SCC of every boolean operation is `d != 0`. -/
theorem booleanB_scc {w : Nat} (a b : BitVec w) :
    (andB a b).2 = scc ((andB a b).1 != 0) ∧ (orB a b).2 = scc ((orB a b).1 != 0) ∧
      (xorB a b).2 = scc ((xorB a b).1 != 0) ∧ (nandB a b).2 = scc ((nandB a b).1 != 0) ∧
      (norB a b).2 = scc ((norB a b).1 != 0) ∧ (xnorB a b).2 = scc ((xnorB a b).1 != 0) ∧
      (andNot1B a b).2 = scc ((andNot1B a b).1 != 0) ∧
      (orNot1B a b).2 = scc ((orNot1B a b).1 != 0) ∧ (notB a).2 = scc ((notB a).1 != 0) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `S_NOT` is `S_NAND` and `S_NOR` of a word with itself, value and SCC. -/
theorem notB_eq_nand_nor (a : BitVec 64) : notB a = nandB a a ∧ notB a = norB a a := by
  simp only [notB, nandB, norB, withScc, scc, Prod.mk.injEq]
  bv_decide

/-- `S_XNOR` is `S_NOT` of the `S_XOR` result, value and SCC. -/
theorem xnorB_eq (a b : BitVec 32) : xnorB a b = notB (xorB a b).1 := by
  simp only [xnorB, notB, xorB, withScc, scc, Prod.mk.injEq]
  bv_decide

/-- `S_AND_NOT1 a b` is `S_AND a (S_NOT b)`. -/
theorem andNot1B_eq (a b : BitVec 32) : andNot1B a b = andB a (notB b).1 := by
  simp only [andNot1B, andB, notB, withScc]

end RjArith.Scalar
