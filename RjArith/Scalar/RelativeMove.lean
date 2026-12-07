-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# M0-relative scalar register moves (`scalar_relative_move.cpp`)

`S_MOVRELS*` read, `S_MOVRELD*` write and `S_MOVRELSD_2_B32` copies one register of a scalar
register file indexed by `base + M0`. A register file of `count` words starts at SGPR0; indexing
cannot cross the SGPR/VCC region (0..107) or the TTMP region (108..123) and must stay below
`count` (`inRange`); out-of-range reads read register 0 (or 0 when the file is empty), and
out-of-range writes are discarded.

A kernel takes a register file as `Vector (BitVec 32) n` holding its first `n` words, with the
upstream `count` beside it. Every word a kernel reads or writes lies below `min count 124`
(`inRange_bound`), so the mirrors pass the first `fileWords count` words, and any longer prefix
gives the same result.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:1-128 @ e74d2436
-/
namespace RjArith.Scalar

/-- The words of a register file of `count` words that relative moves can access:
`min count 124` (the TTMP region ends at 124).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:26-30 @ e74d2436 -/
def fileWords (count : BitVec 32) : Nat := min count.toNat 124

/-- `in_range`: `base + offset + words` (computed in 64 bits) stays inside the region of `base`
(`base < 108`: SGPRs and VCC up to 108; `base < 124`: TTMPs up to 124; otherwise no region) and
inside the `count` words of the file.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:26-30 @ e74d2436 -/
def inRange (base offset count : BitVec 32) (words : Nat) : Bool :=
  let e : BitVec 64 := base.setWidth 64 + offset.setWidth 64 + BitVec.ofNat 64 words
  let regionEnd : BitVec 64 := if base.ult 108 then 108 else if base.ult 124 then 124 else 0
  e.ule regionEnd && e.ule (count.setWidth 64)

/-- Word `i` of a register file prefix (0 beyond the prefix, which no kernel reads when the
prefix has `fileWords count` words).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:36-38 @ e74d2436 -/
def fileWord {n : Nat} (a : Vector (BitVec 32) n) (i : BitVec 32) : BitVec 32 :=
  if h : i.toNat < n then a[i.toNat] else 0

/-- Register `i` of a register file prefix replaced by `x` (`d[i] = x`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:87 @ e74d2436 -/
def setFileWord {n : Nat} (d : Vector (BitVec 32) n) (i : BitVec 32) (x : BitVec 32) :
    Vector (BitVec 32) n :=
  Vector.ofFn fun j => if j.val = i.toNat then x else d[j]

/-- `read`: the register at `base + offset` when in range, else register 0; a missing word
(`index >= count`) reads as 0. Two-word reads put register `index + 1` in the high word when it
exists.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:34-41 @ e74d2436 -/
def read {n : Nat} (a : Vector (BitVec 32) n) (count base offset : BitVec 32) (words : Nat) :
    BitVec 64 :=
  let index : BitVec 32 := if inRange base offset count words then base + offset else 0
  let value : BitVec 64 := if index.ult count then (fileWord a index).setWidth 64 else 0
  if words == 2 && (index + 1).ult count then
    value ||| ((fileWord a (index + 1)).setWidth 64 <<< 32)
  else value

/-- `S_MOVRELS_B32`: `d = a[a_base + m0]` (`read`, one word).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:47-58 @ e74d2436 -/
def movrelsB32 {n : Nat} (a : Vector (BitVec 32) n) (count base m0 : BitVec 32) : BitVec 32 :=
  (read a count base m0 1).setWidth 32

/-- `S_MOVRELS_B64`: the register pair at `a_base + (m0 & ~1)`, low word at the lower index.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:62-73 @ e74d2436 -/
def movrelsB64 {n : Nat} (a : Vector (BitVec 32) n) (count base m0 : BitVec 32) : BitVec 64 :=
  read a count base (m0 &&& ~~~1) 2

/-- `S_MOVRELD_B32`: `d[d_base + m0] = a` when in range; the file is otherwise unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:77-90 @ e74d2436 -/
def movreldB32 {n : Nat} (d : Vector (BitVec 32) n) (a count base m0 : BitVec 32) :
    Vector (BitVec 32) n :=
  if inRange base m0 count 1 then setFileWord d (base + m0) a else d

/-- `S_MOVRELD_B64`: with `m0 & ~1`, the low word of `a` to `d[d_base + m0]` and the high word to
the next register, when the pair is in range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:94-109 @ e74d2436 -/
def movreldB64 {n : Nat} (d : Vector (BitVec 32) n) (a : BitVec 64) (count base m0 : BitVec 32) :
    Vector (BitVec 32) n :=
  let m0 := m0 &&& ~~~1
  if inRange base m0 count 2 then
    setFileWord (setFileWord d (base + m0) (a.setWidth 32)) (base + m0 + 1) ((a >>> 32).setWidth 32)
  else d

/-- `S_MOVRELSD_2_B32`: `d[d_base + M0[25:16]] = a[a_base + M0[9:0]]` (`read`) when the
destination is in range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:113-128 @ e74d2436 -/
def movrelsd2B32 {n k : Nat} (d : Vector (BitVec 32) n) (a : Vector (BitVec 32) k)
    (dCount aCount dBase aBase m0 : BitVec 32) : Vector (BitVec 32) n :=
  let dstOffset := (m0 >>> 16) &&& 1023
  if inRange dBase dstOffset dCount 1 then
    setFileWord d (dBase + dstOffset) ((read a aCount aBase (m0 &&& 1023) 1).setWidth 32)
  else d

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- An in-range access of one or two words ends at or below 124 and at or below `count`, and its
32-bit index does not wrap: the first `fileWords count` words hold every register a kernel
reads or writes (an out-of-range read reads register 0, which `index < count` guards). -/
theorem inRange_bound (base offset count : BitVec 32) :
    (inRange base offset count 1 = true →
      ((base + offset).setWidth 64 + 1).ule 124 ∧ ((base + offset).setWidth 64 + 1).ule (count.setWidth 64)) ∧
    (inRange base offset count 2 = true →
      ((base + offset).setWidth 64 + 2).ule 124 ∧ ((base + offset).setWidth 64 + 2).ule (count.setWidth 64)) := by
  simp only [inRange]
  bv_decide

/-- Region crossing: a pair starting at register 106 fits (it ends at VCC_HI = 107), one starting
at 107 would cross into the TTMPs; `base + offset` must stay in the region of `base` (SGPRs and
VCC below 108, TTMPs below 124) and below `count`. -/
example : inRange 106 0 128 2 = true ∧ inRange 107 0 128 2 = false ∧ inRange 100 7 128 1 = true ∧
    inRange 100 8 128 1 = false ∧ inRange 108 15 128 1 = true ∧ inRange 108 15 123 1 = false ∧
    inRange 124 0 128 1 = false := by decide

end RjArith.Scalar
