-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar bitfields (`scalar_field.cpp`)

Bitfield extraction (`S_BFE_*`, with clipped widths and SCC `d != 0`), bitfield masks (`S_BFM_*`)
and single-bit set/clear of the old destination (`S_BITSET0_*`, `S_BITSET1_*`). The 32- and
64-bit forms share their code; the kernels are generic in the word width `w` (32 or 64), with
shift amounts taken modulo `w` as upstream masks them.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:1-232 @ e74d2436
-/
namespace RjArith.Scalar

/-- `extract<T, Signed>`: the field of `a` at offset `field & (bits - 1)` with width
`min((field >> 16) & 127, bits - offset)` (clipped to the word), 0 for width 0, sign-extended
from its top bit when `signed`. `w` is the word width (32 or 64); widths and offsets are
`unsigned` (32-bit) values.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:19-34 @ e74d2436 -/
def extract (signed : Bool) {w : Nat} (a : BitVec w) (field : BitVec 32) : BitVec w :=
  let bits : BitVec 32 := BitVec.ofNat 32 w
  let offset := field &&& (bits - 1)
  let requested := (field >>> 16) &&& 127
  let room := bits - offset
  let width := if room.ult requested then room else requested
  if width == 0 then 0 else
    let mask : BitVec w := if width == bits then ~~~0 else ((1 : BitVec w) <<< width) - 1
    let result := (a >>> offset) &&& mask
    if signed && result &&& ((1 : BitVec w) <<< (width - 1)) != 0 then result ||| ~~~mask
    else result

/-- `S_BFE_U32`/`S_BFE_U64`: unsigned field extraction, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:40-57,82-99 @ e74d2436 -/
def bfeU {w : Nat} (a : BitVec w) (b : BitVec 32) : BitVec w × BitVec 32 :=
  withScc (extract false a b)

/-- `S_BFE_I32`/`S_BFE_I64`: signed field extraction, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:61-78,103-120 @ e74d2436 -/
def bfeI {w : Nat} (a : BitVec w) (b : BitVec 32) : BitVec w × BitVec 32 :=
  withScc (extract true a b)

/-- `S_BFM_B32`: `((1 << (a & 31)) - 1) << (b & 31)`; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:124-140 @ e74d2436 -/
def bfmB32 (a b : BitVec 32) : BitVec 32 :=
  (((1 : BitVec 32) <<< (a &&& 31)) - 1) <<< (b &&& 31)

/-- `S_BFM_B64`: `((uint64_t(1) << (a & 63)) - 1) << (b & 63)`; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:144-160 @ e74d2436 -/
def bfmB64 (a b : BitVec 32) : BitVec 64 :=
  (((1 : BitVec 64) <<< (a &&& 63)) - 1) <<< (b &&& 63)

/-- `S_BITSET0_B32`/`S_BITSET0_B64`: clear bit `b mod w` of the old `d`; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:164-196 @ e74d2436 -/
def bitset0 {w : Nat} (d : BitVec w) (b : BitVec 32) : BitVec w :=
  d &&& ~~~((1 : BitVec w) <<< (b &&& BitVec.ofNat 32 (w - 1)))

/-- `S_BITSET1_B32`/`S_BITSET1_B64`: set bit `b mod w` of the old `d`; no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:200-232 @ e74d2436 -/
def bitset1 {w : Nat} (d : BitVec w) (b : BitVec 32) : BitVec w :=
  d ||| ((1 : BitVec w) <<< (b &&& BitVec.ofNat 32 (w - 1)))

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The field descriptor `offset | width << 16` of an unclipped field. -/
def field (offset width : BitVec 32) : BitVec 32 := offset ||| (width <<< 16)

/-- An unclipped unsigned field is `(a >> offset) & ((1 << width) - 1)`, i.e. the slice
`extractLsb'`. -/
theorem bfeU32_slice (a offset width : BitVec 32) (ho : offset < 32) (hw : width < 32)
    (hfit : offset + width ≤ 32) :
    (bfeU a (field offset width)).1 = (a >>> offset) &&& (((1 : BitVec 32) <<< width) - 1) := by
  simp only [bfeU, extract, withScc, field]
  bv_decide

/-- A signed field at offset 0 of width 8 or 16 is `S_SEXT_I32_I8`/`S_SEXT_I32_I16`. -/
theorem bfeI32_sext (a : BitVec 32) :
    (bfeI a (field 0 8)).1 = signExtendWord 8 a ∧ (bfeI a (field 0 16)).1 = signExtendWord 16 a := by
  simp only [bfeI, extract, withScc, field, signExtendWord]
  bv_decide

/-- A signed field that reaches the top of the word is an arithmetic shift, an unsigned one a
logical shift (the width clips to `32 - offset`). -/
theorem bfe32_top (a offset : BitVec 32) (ho : offset < 32) :
    (bfeI a (field offset 32)).1 = a.sshiftRight' offset ∧
      (bfeU a (field offset 32)).1 = a >>> offset := by
  simp only [bfeI, bfeU, extract, withScc, field]
  bv_decide

/-- A zero-width field is 0 with SCC 0. -/
theorem bfe_width_zero (a : BitVec 64) (offset : BitVec 32) (ho : offset < 64) :
    bfeU a (field offset 0) = (0, 0) ∧ bfeI a (field offset 0) = (0, 0) := by
  simp only [bfeU, bfeI, extract, withScc, field, scc, Prod.mk.injEq]
  bv_decide

/-- An unsigned field is the field of the mask `S_BFM`: `bfe_u32 a (o, w) = (a & bfm(w, o)) >> o`
for an unclipped field. -/
theorem bfeU32_bfm (a offset width : BitVec 32) (ho : offset < 32) (hw : width < 32)
    (hfit : offset + width ≤ 32) :
    (bfeU a (field offset width)).1 = (a &&& bfmB32 width offset) >>> offset := by
  simp only [bfeU, extract, withScc, field, bfmB32]
  bv_decide

/-- `S_BITSET1` then `S_BITSET0` of the same bit clears it; bit `b` of the result is set by
`S_BITSET1` and clear after `S_BITSET0`. -/
theorem bitset_bit (d b : BitVec 32) :
    bitset0 (bitset1 d b) b = bitset0 d b ∧ (bitset1 d b >>> (b &&& 31)) &&& 1 = 1 ∧
      (bitset0 d b >>> (b &&& 31)) &&& 1 = 0 := by
  simp only [bitset0, bitset1]
  bv_decide

end RjArith.Scalar
