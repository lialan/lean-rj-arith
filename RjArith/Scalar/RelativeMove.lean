-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# M0-relative scalar register moves (`scalar_relative_move.cpp`)

`S_MOVRELS*` read, `S_MOVRELD*` write and `S_MOVRELSD_2_B32` copies one register of a scalar
register file indexed by `base + M0`. A register file of `count` words starts at SGPR0; indexing
cannot cross the SGPR/VCC region (0..107) or the TTMP region (108..123) and must stay below
`count` (`inRange`); out-of-range reads read register 0 (or 0 when the file is empty), and
out-of-range writes are discarded.

A kernel takes a register file as an `Array (BitVec 32)` of the words the caller holds, with the
upstream `count` beside it (words past the array read as 0, writes past it are dropped). Every
word a kernel reads or writes lies below `fileWords count = min count 124`: reads depend only on
those words (`read_congr`), and writes change only those words and keep the array's length
(`movreldB32_frame`, `movreldB64_frame`, `movrelsd2B32_frame`). The mirrors therefore read a
register file as the record holds it, extended to at least `fileWords count` words (`readFile`).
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

/-- Register `i` of a register file (0 past the end of the array, which no kernel reads when the
array holds `fileWords count` words).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:36-38 @ e74d2436 -/
def fileWord (a : Array (BitVec 32)) (i : BitVec 32) : BitVec 32 := a.getD i.toNat 0

/-- Register `i` of a register file replaced by `x` (`d[i] = x`; past the end of the array
nothing changes).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:87 @ e74d2436 -/
def setFileWord (d : Array (BitVec 32)) (i : BitVec 32) (x : BitVec 32) : Array (BitVec 32) :=
  d.setIfInBounds i.toNat x

/-- The register `read` starts at: `base + offset` when in range, else register 0.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:35 @ e74d2436 -/
def readIndex (count base offset : BitVec 32) (words : Nat) : BitVec 32 :=
  if inRange base offset count words then base + offset else 0

/-- `read`: the register at `readIndex` (0 when `index >= count`); two-word reads put register
`index + 1` in the high word when it exists.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:34-41 @ e74d2436 -/
def read (a : Array (BitVec 32)) (count base offset : BitVec 32) (words : Nat) : BitVec 64 :=
  let index := readIndex count base offset words
  let value : BitVec 64 := if index.ult count then (fileWord a index).setWidth 64 else 0
  if words == 2 && (index + 1).ult count then
    value ||| ((fileWord a (index + 1)).setWidth 64 <<< 32)
  else value

/-- `S_MOVRELS_B32`: `d = a[a_base + m0]` (`read`, one word).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:47-58 @ e74d2436 -/
def movrelsB32 (a : Array (BitVec 32)) (count base m0 : BitVec 32) : BitVec 32 :=
  (read a count base m0 1).setWidth 32

/-- `S_MOVRELS_B64`: the register pair at `a_base + (m0 & ~1)`, low word at the lower index.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:62-73 @ e74d2436 -/
def movrelsB64 (a : Array (BitVec 32)) (count base m0 : BitVec 32) : BitVec 64 :=
  read a count base (m0 &&& ~~~1) 2

/-- `S_MOVRELD_B32`: `d[d_base + m0] = a` when in range; the file is otherwise unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:77-90 @ e74d2436 -/
def movreldB32 (d : Array (BitVec 32)) (a count base m0 : BitVec 32) : Array (BitVec 32) :=
  if inRange base m0 count 1 then setFileWord d (base + m0) a else d

/-- `S_MOVRELD_B64`: with `m0 & ~1`, the low word of `a` to `d[d_base + m0]` and the high word to
the next register, when the pair is in range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:94-109 @ e74d2436 -/
def movreldB64 (d : Array (BitVec 32)) (a : BitVec 64) (count base m0 : BitVec 32) :
    Array (BitVec 32) :=
  let m0 := m0 &&& ~~~1
  if inRange base m0 count 2 then
    setFileWord (setFileWord d (base + m0) (a.setWidth 32)) (base + m0 + 1) ((a >>> 32).setWidth 32)
  else d

/-- `S_MOVRELSD_2_B32`: `d[d_base + M0[25:16]] = a[a_base + M0[9:0]]` (`read`) when the
destination is in range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:113-128 @ e74d2436 -/
def movrelsd2B32 (d a : Array (BitVec 32)) (dCount aCount dBase aBase m0 : BitVec 32) :
    Array (BitVec 32) :=
  let dstOffset := (m0 >>> 16) &&& 1023
  if inRange dBase dstOffset dCount 1 then
    setFileWord d (dBase + dstOffset) ((read a aCount aBase (m0 &&& 1023) 1).setWidth 32)
  else d

/-! ## Register files in frames -/

/-- A register-file operand as a mirror reads it from operand `op`: every word the record holds,
and at least `fileWords count` words (storage the record lacks is storage outside the record,
`Frame.fill`). A record of the whole file (up to `count` words) is read whole, so a written file
keeps the record's length.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:26-41 @ e74d2436 -/
def fileFrom (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand)
    (count : BitVec 32) : Except RjError (Array (BitVec 32)) :=
  let held := match op with
    | some (.elems v) => v.size
    | _ => 0
  Vector.toArray <$> Frame.readElems fill name op 32 (max held (fileWords count))

/-- Register-file operand `name` of a frame (`fileFrom`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:26-41 @ e74d2436 -/
def readFile (f : Frame) (name : String) (count : BitVec 32) : Except RjError (Array (BitVec 32)) :=
  fileFrom f.fill name (f.find? name) count

theorem toArray_readElems {k n : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (a : Vector (BitVec 32) k) (h : n = k) :
    Vector.toArray <$> Frame.readElems fill name (some (.ofElems a)) 32 n = .ok a.toArray := by
  subst h
  rw [Frame.readElems_ofElems]
  rfl

/-- A complete register-file operand of at least `fileWords count` words reads back as itself. -/
theorem fileFrom_ofElems {k : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (count : BitVec 32) (a : Vector (BitVec 32) k) (hk : fileWords count ≤ k) :
    fileFrom fill name (some (.ofElems a)) count = .ok a.toArray := by
  unfold fileFrom
  apply toArray_readElems
  simp only [Operand.ofElems, Array.size_map, Vector.size_toArray]
  omega

/-! ## Lemmas -/

/-- An in-range access of one or two words ends at or below 124 and at or below `count`, and its
32-bit index does not wrap (by `bv_decide`). -/
theorem inRange_bound (base offset count : BitVec 32) :
    (inRange base offset count 1 = true →
      (base + offset).setWidth 64 + 1 ≤ 124 ∧ (base + offset).setWidth 64 + 1 ≤ count.setWidth 64) ∧
    (inRange base offset count 2 = true →
      (base + offset).setWidth 64 + 2 ≤ 124 ∧ (base + offset).setWidth 64 + 2 ≤ count.setWidth 64) := by
  simp only [inRange]
  bv_decide

/-- An in-range access of `words` (1 or 2) registers at `base + offset` lies inside the first
`fileWords count` registers. -/
theorem inRange_fileWords {base offset count : BitVec 32} {words : Nat}
    (hw : words = 1 ∨ words = 2) (h : inRange base offset count words = true) :
    (base + offset).toNat + words ≤ fileWords count := by
  have hb := inRange_bound base offset count
  unfold fileWords
  rcases hw with rfl | rfl
  · have := hb.1 h
    bv_omega
  · have := hb.2 h
    bv_omega

/-- The registers `read` can access lie below 124: the start below 124 for one word, below 123
for two (by `bv_decide`). -/
theorem readIndex_bound (count base offset : BitVec 32) :
    readIndex count base offset 1 < 124 ∧ readIndex count base offset 2 < 123 := by
  simp only [readIndex, inRange]
  bv_decide

/-- Reads depend only on the first `fileWords count` registers: two files that agree there give
the same `read` (and so the same `S_MOVRELS*` and `S_MOVRELSD_2_B32` source value). -/
theorem read_congr {a b : Array (BitVec 32)} (count base offset : BitVec 32) {words : Nat}
    (hw : words = 1 ∨ words = 2) (h : ∀ i < fileWords count, a.getD i 0 = b.getD i 0) :
    read a count base offset words = read b count base offset words := by
  have hb := readIndex_bound count base offset
  simp only [read, fileWord]
  generalize hidx : readIndex count base offset words = idx
  have hlt : idx.toNat < 124 ∧ (words = 2 → idx.toNat < 123) := by
    rcases hw with rfl | rfl
    · have := hb.1
      rw [hidx] at this
      exact ⟨by bv_omega, by omega⟩
    · have := hb.2
      rw [hidx] at this
      exact ⟨by bv_omega, fun _ => by bv_omega⟩
  have e1 : idx.ult count = true → a.getD idx.toNat 0 = b.getD idx.toNat 0 := by
    intro hc
    simp only [BitVec.ult, decide_eq_true_eq] at hc
    exact h _ (by unfold fileWords; omega)
  have e2 : (words == 2 && (idx + 1).ult count) = true →
      a.getD (idx + 1).toNat 0 = b.getD (idx + 1).toNat 0 := by
    intro hc
    simp only [Bool.and_eq_true, beq_iff_eq, BitVec.ult, decide_eq_true_eq] at hc
    have h2 := hlt.2 hc.1
    have : (idx + 1).toNat = idx.toNat + 1 := by bv_omega
    exact h _ (by unfold fileWords; omega)
  by_cases c1 : idx.ult count <;> by_cases c2 : (words == 2 && (idx + 1).ult count) <;>
    simp only [c1, c2, e1, e2, ite_true, ite_false, Bool.false_eq_true]

theorem setFileWord_size (d : Array (BitVec 32)) (i x : BitVec 32) :
    (setFileWord d i x).size = d.size := by
  simp [setFileWord]

theorem setFileWord_getD (d : Array (BitVec 32)) (i x : BitVec 32) {j : Nat} (hj : i.toNat ≠ j) :
    (setFileWord d i x).getD j 0 = d.getD j 0 := by
  simp only [setFileWord, Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds_ne hj]

/-- `S_MOVRELD_B32` keeps the file's length and changes no register at or above
`fileWords count`. -/
theorem movreldB32_frame (d : Array (BitVec 32)) (a count base m0 : BitVec 32) :
    (movreldB32 d a count base m0).size = d.size ∧
      ∀ j, fileWords count ≤ j → (movreldB32 d a count base m0).getD j 0 = d.getD j 0 := by
  by_cases h : inRange base m0 count 1 = true
  · have := inRange_fileWords (Or.inl rfl) h
    simp only [movreldB32, h, ite_true]
    exact ⟨setFileWord_size _ _ _, fun j hj => setFileWord_getD _ _ _ (by omega)⟩
  · simp [movreldB32, h]

/-- `S_MOVRELD_B64` keeps the file's length and changes no register at or above
`fileWords count`. -/
theorem movreldB64_frame (d : Array (BitVec 32)) (a : BitVec 64) (count base m0 : BitVec 32) :
    (movreldB64 d a count base m0).size = d.size ∧
      ∀ j, fileWords count ≤ j → (movreldB64 d a count base m0).getD j 0 = d.getD j 0 := by
  by_cases h : inRange base (m0 &&& ~~~1) count 2 = true
  · have h2 := inRange_fileWords (Or.inr rfl) h
    unfold fileWords at h2
    have hw : (base + (m0 &&& ~~~1) + 1).toNat = (base + (m0 &&& ~~~1)).toNat + 1 := by bv_omega
    simp only [movreldB64, h, ite_true]
    refine ⟨by simp only [setFileWord_size], fun j hj => ?_⟩
    unfold fileWords at hj
    rw [setFileWord_getD _ _ _ (by omega), setFileWord_getD _ _ _ (by omega)]
  · simp only [movreldB64, h, Bool.false_eq_true, ite_false]
    simp

/-- `S_MOVRELSD_2_B32` keeps the destination file's length and changes no register at or above
`fileWords dCount`. -/
theorem movrelsd2B32_frame (d a : Array (BitVec 32)) (dCount aCount dBase aBase m0 : BitVec 32) :
    (movrelsd2B32 d a dCount aCount dBase aBase m0).size = d.size ∧
      ∀ j, fileWords dCount ≤ j →
        (movrelsd2B32 d a dCount aCount dBase aBase m0).getD j 0 = d.getD j 0 := by
  by_cases h : inRange dBase ((m0 >>> 16) &&& 1023) dCount 1 = true
  · have := inRange_fileWords (Or.inl rfl) h
    simp only [movrelsd2B32, h, ite_true]
    exact ⟨setFileWord_size _ _ _, fun j hj => setFileWord_getD _ _ _ (by omega)⟩
  · simp only [movrelsd2B32, h, Bool.false_eq_true, ite_false]
    simp

/-- Region crossing: a pair starting at register 106 fits (it ends at VCC_HI = 107), one starting
at 107 would cross into the TTMPs; `base + offset` must stay in the region of `base` (SGPRs and
VCC below 108, TTMPs below 124) and below `count`. -/
example : inRange 106 0 128 2 = true ∧ inRange 107 0 128 2 = false ∧ inRange 100 7 128 1 = true ∧
    inRange 100 8 128 1 = false ∧ inRange 108 15 128 1 = true ∧ inRange 108 15 123 1 = false ∧
    inRange 124 0 128 1 = false := by decide

end RjArith.Scalar
