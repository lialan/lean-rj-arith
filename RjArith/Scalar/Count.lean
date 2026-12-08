-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic
import RjArith.Int.BitCount

/-!
# Scalar bit counts (`scalar_count.cpp`)

Population counts (with SCC `d != 0`), trailing and leading zero counts and the redundant-sign
count (no SCC). Every result is a 32-bit word; a zero/leading/trailing count of a word without
the searched bit is `UINT32_MAX` (`bit_count_zero`). The legacy spellings `S_FF1_*`,
`S_FLBIT_*` forward to the CTZ/CLZ/CLS entry points, and `S_FF0_*` runs CTZ on `~a`. The
`common/bits.h` counts (`bitPopulation`, `bitPopulation64`, `bitCountZero`) are `RjArith.Int`'s.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:1-247 @ e74d2436
-/
namespace RjArith.Scalar
open RjArith.Int (bitPopulation bitPopulation64 bitCountZero)

/-- `S_BCNT0_I32_B32`/`S_BCNT0_I32_B64`: the number of zero bits of `a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:17-55 @ e74d2436 -/
def bcnt0B32 (a : BitVec 32) : BitVec 32 × BitVec 32 := withScc (bitPopulation (~~~a))

@[inherit_doc bcnt0B32]
def bcnt0B64 (a : BitVec 64) : BitVec 32 × BitVec 32 := withScc (bitPopulation64 (~~~a))

/-- `S_BCNT1_I32_B32`/`S_BCNT1_I32_B64`: the number of set bits of `a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:59-97 @ e74d2436 -/
def bcnt1B32 (a : BitVec 32) : BitVec 32 × BitVec 32 := withScc (bitPopulation a)

@[inherit_doc bcnt1B32]
def bcnt1B64 (a : BitVec 64) : BitVec 32 × BitVec 32 := withScc (bitPopulation64 a)

/-- `S_CTZ_I32_B32`/`S_CTZ_I32_B64` (and `S_FF1_I32_*`): trailing zeros of `a`, `UINT32_MAX`
for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:101-133 @ e74d2436 -/
def ctz {w : Nat} (a : BitVec w) : BitVec 32 := bitCountZero true a

/-- `S_CLZ_I32_U32`/`S_CLZ_I32_U64` (and `S_FLBIT_I32_B32`/`_B64`): leading zeros of `a`,
`UINT32_MAX` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:137-169 @ e74d2436 -/
def clz {w : Nat} (a : BitVec w) : BitVec 32 := bitCountZero false a

/-- `S_CLS_I32` (and `S_FLBIT_I32`): `a ^= 0 - (a >> 31)` (complement negative values), then
leading zeros; `UINT32_MAX` for 0 and -1.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:173-188 @ e74d2436 -/
def clsI32 (a : BitVec 32) : BitVec 32 := bitCountZero false (a ^^^ ((0 : BitVec 32) - (a >>> 31)))

/-- `S_CLS_I32_I64` (and `S_FLBIT_I32_I64`): the 64-bit form of `clsI32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:192-207 @ e74d2436 -/
def clsI32I64 (a : BitVec 64) : BitVec 32 := bitCountZero false (a ^^^ ((0 : BitVec 64) - (a >>> 63)))

/-- `S_FF0_I32_B32`/`S_FF0_I32_B64`: `S_CTZ` of `~a` (the least significant zero bit).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:210-217 @ e74d2436 -/
def ff0 {w : Nat} (a : BitVec w) : BitVec 32 := ctz (~~~a)

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The SWAR population counts are `BitVec.cpop`. -/
theorem bitPopulation_eq (x : BitVec 32) (y : BitVec 64) :
    bitPopulation x = x.cpop ∧ bitPopulation64 y = y.cpop.setWidth 32 := by
  simp only [bitPopulation, bitPopulation64]
  bv_decide

/-- `S_BCNT0` and `S_BCNT1` of a word add up to its width. -/
theorem bcnt0_add_bcnt1 (a : BitVec 32) (b : BitVec 64) :
    (bcnt0B32 a).1 + (bcnt1B32 a).1 = 32 ∧ (bcnt0B64 b).1 + (bcnt1B64 b).1 = 64 := by
  simp only [bcnt0B32, bcnt1B32, bcnt0B64, bcnt1B64, withScc, bitPopulation, bitPopulation64]
  bv_decide

/-- For a nonzero word, CTZ is the index of the lowest set bit: that bit is set and every bit
below it is clear. -/
theorem ctz_lowest (a : BitVec 32) (h : a ≠ 0) :
    (a >>> ctz a) &&& 1 = 1 ∧ a <<< (32 - ctz a) = 0 := by
  simp only [ctz, bitCountZero]
  bv_decide

/-- For a nonzero word, CLZ counts the zero bits above the highest set bit. -/
theorem clz_highest (a : BitVec 32) (h : a ≠ 0) :
    (a <<< clz a) >>> 31 = 1 ∧ a >>> (32 - clz a) = 0 := by
  simp only [clz, bitCountZero]
  bv_decide

/-- For a non-negative word CLS is CLZ, and CLS of `~a` is CLS of `a`. -/
theorem clsI32_eq (a : BitVec 32) :
    (a.msb = false → clsI32 a = clz a) ∧ clsI32 (~~~a) = clsI32 a := by
  simp only [clsI32, clz, bitCountZero]
  bv_decide

end RjArith.Scalar
