-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Wave

/-!
NaN freedom (SPEC decision 6): element formats, element layouts of VGPR operands,
per-element freedom maps, and the allowed-output relation of VGPR output operands
(`OutOperand`). Whole mirror results, with scalar, element-array and status outputs, are
`MirrorOut` in `RjArith.Core.Output`.

A mirror returns a representative result and, per output operand, a freedom map. The
allowed outputs are those that equal the representative in every element except free
elements where both the representative and the output are NaN. Whether a call is NaN-free
(it executes the loose model) is decided by the mirror; this module only states what
freedom means. Compiled code compares outputs through proved-equal word-level definitions
("Executable fast path").
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
-/
namespace RjArith

/-- Element formats of output operands, for NaN classification.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
inductive ElemFormat where
  /-- IEEE binary16. -/
  | f16
  /-- bfloat16. -/
  | bf16
  /-- IEEE binary32. -/
  | f32
  /-- IEEE binary64. -/
  | f64
  /-- OCP FP8 E4M3: NaN is S.1111.111, no infinities. -/
  | fp8E4M3
  /-- OCP BF8 E5M2: NaN when the exponent is all ones and the mantissa nonzero. -/
  | bf8E5M2
  /-- FNUZ FP8 E4M3: the single NaN encoding `0x80`. -/
  | fp8E4M3Fnuz
  /-- FNUZ BF8 E5M2: the single NaN encoding `0x80`. -/
  | bf8E5M2Fnuz
  /-- OCP FP6 (E2M3 or E3M2): no NaN. -/
  | fp6
  /-- OCP FP4 E2M1: no NaN. -/
  | fp4
  /-- Integer words, lane masks and any other non-floating-point data: no NaN. -/
  | int
  deriving DecidableEq, Repr

/-- Element width in bits. `int` uses 32-bit elements; any width would do, since integer
elements are never NaN and therefore always exact.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
def ElemFormat.width : ElemFormat → Nat
  | .f16 | .bf16 => 16
  | .f32 | .int => 32
  | .f64 => 64
  | .fp8E4M3 | .bf8E5M2 | .fp8E4M3Fnuz | .bf8E5M2Fnuz => 8
  | .fp6 => 6
  | .fp4 => 4

/-- Whether an element encoding is a NaN. Each case binds the element at its literal width and
uses masks and comparisons only, so that `bv_decide` bit-blasts it for a symbolic element.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
def ElemFormat.isNaN : (f : ElemFormat) → BitVec f.width → Bool
  | .f16 => fun (x : BitVec 16) => x &&& 0x7c00 == 0x7c00 && x &&& 0x03ff != 0
  | .bf16 => fun (x : BitVec 16) => x &&& 0x7f80 == 0x7f80 && x &&& 0x007f != 0
  | .f32 => fun (x : BitVec 32) => x &&& 0x7f800000 == 0x7f800000 && x &&& 0x007fffff != 0
  | .f64 => fun (x : BitVec 64) =>
    x &&& 0x7ff0000000000000 == 0x7ff0000000000000 && x &&& 0x000fffffffffffff != 0
  | .fp8E4M3 => fun (x : BitVec 8) => x &&& 0x7f == 0x7f
  | .bf8E5M2 => fun (x : BitVec 8) => x &&& 0x7c == 0x7c && x &&& 0x03 != 0
  | .fp8E4M3Fnuz => fun (x : BitVec 8) => x == 0x80
  | .bf8E5M2Fnuz => fun (x : BitVec 8) => x == 0x80
  | .fp6 => fun _ => false
  | .fp4 => fun _ => false
  | .int => fun _ => false

/-- Element layout of a VGPR operand: element format and number of VGPRs per lane.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
structure ElemLayout where
  fmt : ElemFormat
  regs : Nat
  deriving DecidableEq, Repr

/-- Number of whole elements per lane.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
def ElemLayout.count (l : ElemLayout) : Nat := 32 * l.regs / l.fmt.width

/-- The bits of lane `i` of an `r`-VGPR operand: its words concatenated with `++`, VGPR `r - 1`
highest and VGPR 0 lowest.
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
def laneBits {n : Nat} : {r : Nat} → Vector (Vgpr n) r → Fin n → BitVec (32 * r)
  | 0, _, _ => 0#0
  | r + 1, v, i => laneBits (Vector.ofFn fun k : Fin r => v[k.val + 1]) i ++ v[0][i]

/-- Element `e` of lane `i`: bits `[e * w, e * w + w)` of `laneBits`, where `w` is the format
width. An f64 in two VGPRs is one element; packed f16 is two elements per word.
`elem_one` and `elem_two` rewrite it into a slice of the lane's words that `bv_decide`
bit-blasts; keep `ElemFormat.width` in the simp set so the element width is a literal:
`simp only [ElemLayout.elem_two, ElemFormat.isNaN, ElemFormat.width]; bv_decide`
(see `isNaN_f64_two`).
Spec: docs/SPEC.md §3 NaN freedom, "Element formats" -/
def ElemLayout.elem {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs) (i : Fin n)
    (e : Nat) : BitVec l.fmt.width :=
  (laneBits v i).extractLsb' (e * l.fmt.width) l.fmt.width

/-- Lane bits above the last whole element. They exist whenever `32 * regs` is not a multiple
of the format width (`fp6` in 4 VGPRs: 21 elements and 2 bits; `f64` in an odd number of
VGPRs) and always compare exactly.
Spec: docs/SPEC.md §3 NaN freedom (stricter reading: uncovered bits are not elements) -/
def ElemLayout.rest {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs) (i : Fin n) : Nat :=
  (laneBits v i).toNat >>> (l.count * l.fmt.width)

/-- Freedom map of one output operand: `free i e` lets element `e` of lane `i` be any NaN when
the representative element is a NaN. Elements past `ElemLayout.count` are not consulted.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
abbrev Freedom (n : Nat) := Fin n → Nat → Bool

/-- No element free: integer outputs, bit-exact calls, unwritten operands.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
def Freedom.exact {n : Nat} : Freedom n := fun _ _ => false

/-- The written elements of active lanes free; inactive lanes and unwritten elements (preserved
halves) exact. For floating-point outputs of NaN-free calls.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
def Freedom.written {n : Nat} (exec : BitVec n) (written : Nat → Bool) : Freedom n :=
  fun i e => exec[i.val] && written e

/-- One element is allowed: equal to the representative, or free with both values NaN.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def elemAllowed (f : ElemFormat) (free : Bool) (rep out : BitVec f.width) : Bool :=
  out == rep || (free && f.isNaN rep && f.isNaN out)

/-- `Prop` form of `elemAllowed`.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def ElemAllowed (f : ElemFormat) (free : Bool) (rep out : BitVec f.width) : Prop :=
  out = rep ∨ (free = true ∧ f.isNaN rep = true ∧ f.isNaN out = true)

theorem elemAllowed_iff {f : ElemFormat} {free : Bool} {rep out : BitVec f.width} :
    elemAllowed f free rep out = true ↔ ElemAllowed f free rep out := by
  simp [elemAllowed, ElemAllowed, Bool.and_assoc]

/-- One VGPR output operand of a mirror result: C parameter name, element layout,
representative value (VGPR-major) and freedom map.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
structure OutOperand (n : Nat) where
  name : String
  layout : ElemLayout
  rep : Vector (Vgpr n) layout.regs
  free : Freedom n

/-- An output operand without freedom.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
def OutOperand.exact {n r : Nat} (name : String) (fmt : ElemFormat) (rep : Vector (Vgpr n) r) :
    OutOperand n :=
  { name, layout := ⟨fmt, r⟩, rep, free := .exact }

/-- Lane `i` of `out` is allowed: every whole element passes `elemAllowed`, the rest is equal.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def OutOperand.laneAllowed {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs)
    (i : Fin n) : Bool :=
  (List.range o.layout.count).all (fun e =>
      elemAllowed o.layout.fmt (o.free i e) (o.layout.elem o.rep i e) (o.layout.elem out i e)) &&
    o.layout.rest out i == o.layout.rest o.rep i

/-- `out` is in the allowed set of the operand.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def OutOperand.allowed {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    Bool :=
  (List.finRange n).all (o.laneAllowed out)

/-- `Prop` form of `OutOperand.allowed`.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def OutOperand.Allowed {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    Prop :=
  ∀ i : Fin n,
    (∀ e < o.layout.count,
      ElemAllowed o.layout.fmt (o.free i e) (o.layout.elem o.rep i e) (o.layout.elem out i e)) ∧
    o.layout.rest out i = o.layout.rest o.rep i

/-! ### Bool and Prop forms agree -/

theorem OutOperand.allowed_iff {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    o.allowed out = true ↔ o.Allowed out := by
  simp [OutOperand.allowed, OutOperand.laneAllowed, OutOperand.Allowed, elemAllowed_iff]

/-! ### Lane bits and elements -/

/-- Two numbers agreeing on `c` consecutive `w`-bit chunks and above them are equal. -/
theorem eq_of_chunks (w : Nat) : ∀ (c a b : Nat),
    (∀ e < c, BitVec.ofNat w (a >>> (e * w)) = BitVec.ofNat w (b >>> (e * w))) →
    a >>> (c * w) = b >>> (c * w) → a = b
  | 0, a, b, _, h => by simpa using h
  | c + 1, a, b, hc, h => by
    have h0 : a % 2 ^ w = b % 2 ^ w := by
      simpa using congrArg BitVec.toNat (hc 0 (Nat.succ_pos c))
    have hmul : ∀ e, (e + 1) * w = w + e * w := fun e => by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    have hs : a >>> w = b >>> w := by
      refine eq_of_chunks w c _ _ (fun e he => ?_) ?_
      · have := hc (e + 1) (Nat.succ_lt_succ he)
        rwa [hmul, Nat.shiftRight_add, Nat.shiftRight_add] at this
      · rwa [hmul, Nat.shiftRight_add, Nat.shiftRight_add] at h
    rw [← Nat.mod_add_div a (2 ^ w), ← Nat.mod_add_div b (2 ^ w), h0,
      ← Nat.shiftRight_eq_div_pow, ← Nat.shiftRight_eq_div_pow, hs]

/-- Equal lane bits mean equal lane words. -/
private theorem laneBits_inj {n : Nat} (i : Fin n) : ∀ {r : Nat} (a b : Vector (Vgpr n) r),
    laneBits a i = laneBits b i → ∀ k (hk : k < r), a[k][i] = b[k][i]
  | 0, _, _, _, _, hk => absurd hk (Nat.not_lt_zero _)
  | r + 1, a, b, h, k, hk => by
    simp only [laneBits] at h
    have hn := congrArg BitVec.toNat h
    rw [BitVec.toNat_append_eq_mul_add, BitVec.toNat_append_eq_mul_add] at hn
    have ha := a[0][i].isLt
    have hb := b[0][i].isLt
    have hlo : a[0][i].toNat = b[0][i].toNat := by omega
    have hhi := laneBits_inj i (Vector.ofFn fun k : Fin r => a[k.val + 1])
      (Vector.ofFn fun k : Fin r => b[k.val + 1]) (BitVec.eq_of_toNat_eq (by omega))
    cases k with
    | zero => exact BitVec.eq_of_toNat_eq hlo
    | succ k =>
      have := hhi k (by omega)
      rwa [Vector.getElem_ofFn, Vector.getElem_ofFn] at this

/-- In a one-VGPR operand, element `e` is a slice of the lane's word. -/
theorem ElemLayout.elem_one {n : Nat} (f : ElemFormat) (v : Vector (Vgpr n) 1) (i : Fin n)
    (e : Nat) : ElemLayout.elem ⟨f, 1⟩ v i e = v[0][i].extractLsb' (e * f.width) f.width := by
  apply BitVec.eq_of_toNat_eq
  simp [ElemLayout.elem, laneBits]

/-- In a two-VGPR operand, element `e` is a slice of the lane's words, VGPR 1 high. -/
theorem ElemLayout.elem_two {n : Nat} (f : ElemFormat) (v : Vector (Vgpr n) 2) (i : Fin n)
    (e : Nat) :
    ElemLayout.elem ⟨f, 2⟩ v i e = (v[1][i] ++ v[0][i]).extractLsb' (e * f.width) f.width := by
  apply BitVec.eq_of_toNat_eq
  simp [ElemLayout.elem, laneBits]

/-- Example of the `bv_decide` recipe: an f64 in two VGPRs is NaN iff the high word has an
all-ones exponent and the mantissa (high-word bits 19..0 and the low word) is nonzero. -/
theorem isNaN_f64_two {n : Nat} (v : Vector (Vgpr n) 2) (i : Fin n) :
    ElemFormat.isNaN .f64 (ElemLayout.elem ⟨.f64, 2⟩ v i 0) =
      (v[1][i] &&& 0x7ff00000 == 0x7ff00000 &&
        (v[1][i] &&& 0x000fffff != 0 || v[0][i] != 0)) := by
  simp only [ElemLayout.elem_two, ElemFormat.isNaN, ElemFormat.width]
  bv_decide

/-! ### The allowed set -/

/-- The representative is allowed. -/
theorem OutOperand.allowed_refl {n : Nat} (o : OutOperand n) : o.Allowed o.rep :=
  fun _ => ⟨fun _ _ => Or.inl rfl, rfl⟩

/-- An element that is not free stays exact. -/
theorem OutOperand.allowed_notFree {n : Nat} {o : OutOperand n}
    {out : Vector (Vgpr n) o.layout.regs} (h : o.Allowed out) (i : Fin n) {e : Nat}
    (he : e < o.layout.count) (hf : o.free i e = false) :
    o.layout.elem out i e = o.layout.elem o.rep i e := by
  rcases (h i).1 e he with h | ⟨h, _, _⟩
  · exact h
  · rw [hf] at h; exact absurd h Bool.false_ne_true

/-- An element whose representative is not NaN stays exact (so do infinities, with their sign). -/
theorem OutOperand.allowed_nonNaN {n : Nat} {o : OutOperand n}
    {out : Vector (Vgpr n) o.layout.regs} (h : o.Allowed out) (i : Fin n) {e : Nat}
    (he : e < o.layout.count) (hn : o.layout.fmt.isNaN (o.layout.elem o.rep i e) = false) :
    o.layout.elem out i e = o.layout.elem o.rep i e := by
  rcases (h i).1 e he with h | ⟨_, h, _⟩
  · exact h
  · rw [hn] at h; exact absurd h Bool.false_ne_true

/-- A free element whose representative is NaN stays NaN. -/
theorem OutOperand.allowed_NaN {n : Nat} {o : OutOperand n}
    {out : Vector (Vgpr n) o.layout.regs} (h : o.Allowed out) (i : Fin n) {e : Nat}
    (he : e < o.layout.count) (hn : o.layout.fmt.isNaN (o.layout.elem o.rep i e) = true) :
    o.layout.fmt.isNaN (o.layout.elem out i e) = true := by
  rcases (h i).1 e he with h | ⟨_, _, h⟩
  · rw [h]; exact hn
  · exact h

/-- A lane without free elements keeps every word. -/
theorem OutOperand.allowed_lane_exact {n : Nat} {o : OutOperand n}
    {out : Vector (Vgpr n) o.layout.regs} (h : o.Allowed out) (i : Fin n)
    (hf : ∀ e, o.free i e = false) (k : Nat) (hk : k < o.layout.regs) :
    out[k][i] = o.rep[k][i] :=
  laneBits_inj i out o.rep
    (BitVec.eq_of_toNat_eq (eq_of_chunks o.layout.fmt.width o.layout.count _ _
      (fun e he => allowed_notFree h i he (hf e)) (h i).2)) k hk

/-- Under `Freedom.written`, inactive lanes keep every word. -/
theorem OutOperand.allowed_inactive {n : Nat} {o : OutOperand n}
    {out : Vector (Vgpr n) o.layout.regs} {exec : BitVec n} {written : Nat → Bool}
    (hfree : o.free = Freedom.written exec written) (h : o.Allowed out) (i : Fin n)
    (hi : exec[i.val] = false) (k : Nat) (hk : k < o.layout.regs) :
    out[k][i] = o.rep[k][i] :=
  allowed_lane_exact h i (fun e => by simp [hfree, Freedom.written, hi]) k hk

/-- Without free elements, the allowed set is the representative alone. -/
theorem OutOperand.allowed_exact {n : Nat} (o : OutOperand n) (hf : ∀ i e, o.free i e = false)
    (out : Vector (Vgpr n) o.layout.regs) : o.Allowed out ↔ out = o.rep := by
  constructor
  · intro h
    apply Vector.ext
    intro k hk
    apply Vector.ext
    intro i hi
    exact allowed_lane_exact h ⟨i, hi⟩ (hf _) k hk
  · rintro rfl
    exact o.allowed_refl

/-! ### Executable fast path

`laneBits` concatenates all words of a lane into one `BitVec (32 * regs)`, and `elem`, `rest` and
`allowed` read every element through it: one `allowed` call on a 32-VGPR Wave64 operand took about
35 ms. The definitions below compute the same values from the lane's words, and `@[csimp]`
theorems, proved from the definitions above, make compiled code (`rjtest`) use them. The
definitions above stay the specification that proofs, `decide` and `bv_decide` see; there is no
`implemented_by`, `extern` or axiom. -/

/-- Word `k` of lane `i`, zero past the last VGPR. -/
def laneWord {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) (k : Nat) : BitVec 32 :=
  if h : k < r then v[k][i] else 0

/-- Bit `m` of a lane is bit `m % 32` of its word `m / 32`. -/
theorem getLsbD_laneBits {n : Nat} (i : Fin n) : ∀ {r : Nat} (v : Vector (Vgpr n) r) (m : Nat),
    (laneBits v i).getLsbD m = (laneWord v i (m / 32)).getLsbD (m % 32)
  | 0, v, m => by simp [laneBits, laneWord]
  | r + 1, v, m => by
    rw [laneBits, BitVec.getLsbD_append, getLsbD_laneBits]
    by_cases hm : m < 32
    · simp [hm, laneWord, Nat.div_eq_of_lt hm, Nat.mod_eq_of_lt hm]
    · have h1 : (m - 32) / 32 + 1 = m / 32 := by omega
      have h2 : (m - 32) % 32 = m % 32 := by omega
      by_cases hk : (m - 32) / 32 < r
      · have hk' : m / 32 < r + 1 := by omega
        simp [hm, laneWord, h1, h2, hk, hk']
      · have hk' : ¬m / 32 < r + 1 := by omega
        simp [hm, laneWord, h2, hk, hk']

/-- Lanes with equal words have equal bits. -/
theorem laneBits_congr {n r : Nat} {a b : Vector (Vgpr n) r} {i : Fin n}
    (h : ∀ k (hk : k < r), a[k][i] = b[k][i]) : laneBits a i = laneBits b i := by
  apply BitVec.eq_of_getLsbD_eq
  intro m _
  rw [getLsbD_laneBits, getLsbD_laneBits]
  by_cases hk : m / 32 < r <;> simp [laneWord, hk, h]

/-- A slice of a lane inside one word is a slice of that word. -/
theorem extractLsb'_laneBits_word {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) {s len : Nat}
    (h : s % 32 + len ≤ 32) :
    (laneBits v i).extractLsb' s len = (laneWord v i (s / 32)).extractLsb' (s % 32) len := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rw [BitVec.getLsbD_extractLsb', BitVec.getLsbD_extractLsb', getLsbD_laneBits]
  have h1 : (s + j) / 32 = s / 32 := by omega
  have h2 : (s + j) % 32 = s % 32 + j := by omega
  rw [h1, h2]

/-- A slice of a lane inside two adjacent words is a slice of their concatenation. -/
theorem extractLsb'_laneBits_words {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) {s len : Nat}
    (h : s % 32 + len ≤ 64) :
    (laneBits v i).extractLsb' s len =
      (laneWord v i (s / 32 + 1) ++ laneWord v i (s / 32)).extractLsb' (s % 32) len := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rw [BitVec.getLsbD_extractLsb', BitVec.getLsbD_extractLsb', getLsbD_laneBits,
    BitVec.getLsbD_append]
  by_cases hlo : s % 32 + j < 32
  · have h1 : (s + j) / 32 = s / 32 := by omega
    have h2 : (s + j) % 32 = s % 32 + j := by omega
    simp [h1, h2, hlo]
  · have h1 : (s + j) / 32 = s / 32 + 1 := by omega
    have h2 : (s + j) % 32 = s % 32 + j - 32 := by omega
    simp [h1, h2, hlo]

/-- The lane bits from `s` up, when they lie in word `s / 32`. -/
theorem toNat_laneBits_shiftRight {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) {s : Nat}
    (h : r ≤ s / 32 + 1) :
    (laneBits v i).toNat >>> s = (laneWord v i (s / 32)).toNat >>> (s % 32) := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_shiftRight, Nat.testBit_shiftRight, BitVec.testBit_toNat, BitVec.testBit_toNat,
    getLsbD_laneBits]
  by_cases hj : s % 32 + j < 32
  · have h1 : (s + j) / 32 = s / 32 := by omega
    have h2 : (s + j) % 32 = s % 32 + j := by omega
    rw [h1, h2]
  · have hk : ¬(s + j) / 32 < r := by omega
    rw [BitVec.getLsbD_of_ge (laneWord v i (s / 32)) _ (by omega)]
    simp [laneWord, hk]

/-- `ElemLayout.elem` from the lane's words: a slice of one word, or of two adjacent words for an
element that crosses a VGPR boundary (an `f64`, some `fp6` elements). The last case is never
taken (widths are at most 64, and 64-bit elements are word-aligned). -/
def ElemLayout.elemFast {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs) (i : Fin n)
    (e : Nat) : BitVec l.fmt.width :=
  if e * l.fmt.width % 32 + l.fmt.width ≤ 32 then
    (laneWord v i (e * l.fmt.width / 32)).extractLsb' (e * l.fmt.width % 32) l.fmt.width
  else if e * l.fmt.width % 32 + l.fmt.width ≤ 64 then
    (laneWord v i (e * l.fmt.width / 32 + 1) ++ laneWord v i (e * l.fmt.width / 32)).extractLsb'
      (e * l.fmt.width % 32) l.fmt.width
  else l.elem v i e

theorem ElemLayout.elemFast_eq {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs)
    (i : Fin n) (e : Nat) : l.elemFast v i e = l.elem v i e := by
  unfold elemFast
  split
  · exact (extractLsb'_laneBits_word v i ‹_›).symm
  · split
    · exact (extractLsb'_laneBits_words v i ‹_›).symm
    · rfl

@[csimp] theorem ElemLayout.elem_csimp : @ElemLayout.elem = @ElemLayout.elemFast := by
  funext n l v i e; exact (elemFast_eq l v i e).symm

/-- `ElemLayout.rest` from the lane's words: the bits above the last whole element lie in one
word (fewer than `width` bits remain, and 64-bit elements are word-aligned), so the fallback to
the specification is never taken. -/
def ElemLayout.restFast {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs) (i : Fin n) :
    Nat :=
  if l.regs ≤ l.count * l.fmt.width / 32 + 1 then
    (laneWord v i (l.count * l.fmt.width / 32)).toNat >>> (l.count * l.fmt.width % 32)
  else l.rest v i

theorem ElemLayout.restFast_eq {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs)
    (i : Fin n) : l.restFast v i = l.rest v i := by
  unfold restFast
  split
  · exact (toNat_laneBits_shiftRight v i ‹_›).symm
  · rfl

@[csimp] theorem ElemLayout.rest_csimp : @ElemLayout.rest = @ElemLayout.restFast := by
  funext n l v i; exact (restFast_eq l v i).symm

theorem ElemFormat.width_pos (f : ElemFormat) : 0 < f.width := by
  cases f <;> decide

/-- When the width divides 32, a lane holds `32 / width` elements per word. -/
theorem ElemLayout.count_of_dvd (l : ElemLayout) (hw : 32 % l.fmt.width = 0) :
    l.count = l.regs * (32 / l.fmt.width) := by
  unfold ElemLayout.count
  rw [Nat.mul_comm 32, Nat.mul_div_assoc _ (Nat.dvd_of_mod_eq_zero hw)]

/-- When the width divides 32, whole elements cover the lane. -/
theorem ElemLayout.rest_of_dvd {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs)
    (i : Fin n) (hw : 32 % l.fmt.width = 0) : l.rest v i = 0 := by
  have hc : l.count * l.fmt.width = 32 * l.regs := by
    rw [count_of_dvd l hw, Nat.mul_assoc, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hw),
      Nat.mul_comm]
  unfold ElemLayout.rest
  rw [hc, Nat.shiftRight_eq_div_pow]
  exact Nat.div_eq_of_lt (laneBits v i).isLt

/-- When the width divides 32, element `k * (32 / width) + j` is slice `j` of word `k`. -/
theorem ElemLayout.elem_word {n : Nat} (l : ElemLayout) (v : Vector (Vgpr n) l.regs) (i : Fin n)
    (hw : 32 % l.fmt.width = 0) {k j : Nat} (hk : k < l.regs) (hj : j < 32 / l.fmt.width) :
    l.elem v i (k * (32 / l.fmt.width) + j) =
      v[k][i].extractLsb' (j * l.fmt.width) l.fmt.width := by
  have hqw : 32 / l.fmt.width * l.fmt.width = 32 :=
    Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hw)
  have hle := Nat.mul_le_mul_right l.fmt.width (show j + 1 ≤ 32 / l.fmt.width from hj)
  rw [Nat.succ_mul, hqw] at hle
  have hs : (k * (32 / l.fmt.width) + j) * l.fmt.width = 32 * k + j * l.fmt.width := by
    rw [Nat.add_mul, Nat.mul_assoc, hqw, Nat.mul_comm k 32]
  have hw0 := l.fmt.width_pos
  unfold ElemLayout.elem
  rw [hs]
  generalize j * l.fmt.width = t at hle ⊢
  rw [extractLsb'_laneBits_word v i (s := 32 * k + t) (len := l.fmt.width) (by omega)]
  have h1 : (32 * k + t) / 32 = k := by omega
  have h2 : (32 * k + t) % 32 = t := by omega
  rw [h1, h2]
  simp [laneWord, hk]

/-- `Nat.all` holds iff its predicate holds below the bound. -/
theorem nat_all_iff {n : Nat} {f : (i : Nat) → i < n → Bool} :
    Nat.all n f = true ↔ ∀ i (h : i < n), f i h = true := by
  rw [Nat.all_eq_finRange_all, List.all_eq_true]
  exact ⟨fun h i hi => h ⟨i, hi⟩ (List.mem_finRange _), fun h x _ => h x.1 x.2⟩

/-- `laneAllowed` from the lane's words. When the width divides 32 (f16, bf16, f32, the FP8
formats, fp4, int), no element crosses a word: a word equal to the representative's passes, and
any other word is checked element by element. Otherwise (f64, fp6) a lane whose words all equal
the representative's passes, and any other lane is checked as in `laneAllowed`, whose `elem` and
`rest` compile to `elemFast` and `restFast` here. -/
def OutOperand.laneAllowedFast {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs)
    (i : Fin n) : Bool :=
  if 32 % o.layout.fmt.width = 0 then
    Nat.all o.layout.regs fun k _ =>
      out[k][i] == o.rep[k][i] ||
        Nat.all (32 / o.layout.fmt.width) fun j _ =>
          elemAllowed o.layout.fmt (o.free i (k * (32 / o.layout.fmt.width) + j))
            (o.rep[k][i].extractLsb' (j * o.layout.fmt.width) o.layout.fmt.width)
            (out[k][i].extractLsb' (j * o.layout.fmt.width) o.layout.fmt.width)
  else
    (Nat.all o.layout.regs fun k _ => out[k][i] == o.rep[k][i]) ||
      (List.range o.layout.count).all (fun e =>
          elemAllowed o.layout.fmt (o.free i e) (o.layout.elem o.rep i e)
            (o.layout.elem out i e)) &&
        o.layout.rest out i == o.layout.rest o.rep i

/-- An element equal to the representative is allowed. -/
theorem elemAllowed_self (f : ElemFormat) (free : Bool) (x : BitVec f.width) :
    elemAllowed f free x x = true := by
  simp [elemAllowed]

/-- A lane with the representative's words is allowed. -/
theorem OutOperand.laneAllowed_of_words {n : Nat} (o : OutOperand n)
    {out : Vector (Vgpr n) o.layout.regs} {i : Fin n}
    (h : ∀ k (hk : k < o.layout.regs), out[k][i] = o.rep[k][i]) : o.laneAllowed out i = true := by
  have hb := laneBits_congr h
  simp [laneAllowed, ElemLayout.elem, ElemLayout.rest, hb, elemAllowed_self]

theorem OutOperand.laneAllowedFast_eq {n : Nat} (o : OutOperand n)
    (out : Vector (Vgpr n) o.layout.regs) (i : Fin n) :
    o.laneAllowedFast out i = o.laneAllowed out i := by
  unfold laneAllowedFast
  split
  · next hw =>
    have hq : 0 < 32 / o.layout.fmt.width :=
      Nat.div_pos (Nat.le_of_dvd (by decide) (Nat.dvd_of_mod_eq_zero hw)) o.layout.fmt.width_pos
    apply Bool.eq_iff_iff.mpr
    simp only [laneAllowed, ElemLayout.rest_of_dvd _ _ _ hw, ElemLayout.count_of_dvd _ hw,
      Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_self_eq_true, and_true, nat_all_iff,
      Bool.or_eq_true, beq_iff_eq]
    constructor
    · intro h e he
      have hk : e / (32 / o.layout.fmt.width) < o.layout.regs := by
        rw [Nat.div_lt_iff_lt_mul hq]; exact he
      have hj : e % (32 / o.layout.fmt.width) < 32 / o.layout.fmt.width := Nat.mod_lt _ hq
      have he' := Nat.div_add_mod' e (32 / o.layout.fmt.width)
      rw [← he', ElemLayout.elem_word _ _ _ hw hk hj, ElemLayout.elem_word _ _ _ hw hk hj]
      rcases h _ hk with hx | hx
      · rw [hx]; exact elemAllowed_self _ _ _
      · exact hx _ hj
    · intro h k hk
      refine Or.inr fun j hj => ?_
      have he : k * (32 / o.layout.fmt.width) + j < o.layout.regs * (32 / o.layout.fmt.width) := by
        have := Nat.mul_le_mul_right (32 / o.layout.fmt.width) (show k + 1 ≤ o.layout.regs from hk)
        rw [Nat.succ_mul] at this
        omega
      have := h _ he
      rwa [ElemLayout.elem_word _ _ _ hw hk hj, ElemLayout.elem_word _ _ _ hw hk hj] at this
  · change ((Nat.all o.layout.regs fun k _ => out[k][i] == o.rep[k][i]) || o.laneAllowed out i) =
      o.laneAllowed out i
    by_cases hwe : (Nat.all o.layout.regs fun k _ => out[k][i] == o.rep[k][i]) = true
    · rw [hwe, Bool.true_or, o.laneAllowed_of_words]
      intro k hk
      exact beq_iff_eq.mp (nat_all_iff.mp hwe k hk)
    · rw [Bool.eq_false_iff.mpr hwe, Bool.false_or]

/-- `allowed` from the words: an observed value equal to the representative (in particular every
exact operand that passes) is allowed after one comparison of the word arrays; any other value is
checked lane by lane with `laneAllowedFast`. -/
def OutOperand.allowedFast {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    Bool :=
  out == o.rep || Nat.all n fun i h => o.laneAllowedFast out ⟨i, h⟩

theorem OutOperand.allowedFast_eq {n : Nat} (o : OutOperand n)
    (out : Vector (Vgpr n) o.layout.regs) : o.allowedFast out = o.allowed out := by
  unfold allowedFast
  by_cases h : out = o.rep
  · rw [h, beq_self_eq_true, Bool.true_or]
    exact ((allowed_iff o o.rep).2 o.allowed_refl).symm
  · have hb : (out == o.rep) = false := by simpa using h
    rw [hb, Bool.false_or, Nat.all_eq_finRange_all]
    simp only [laneAllowedFast_eq]
    rfl

theorem OutOperand.allowedFast_iff {n : Nat} (o : OutOperand n)
    (out : Vector (Vgpr n) o.layout.regs) : o.allowedFast out = true ↔ o.Allowed out := by
  rw [allowedFast_eq, allowed_iff]

@[csimp] theorem OutOperand.allowed_csimp : @OutOperand.allowed = @OutOperand.allowedFast := by
  funext n o out; exact (allowedFast_eq o out).symm

/-! ### Observed values of any VGPR count

Defined after `OutOperand.allowed_csimp`, so that its compiled code calls `allowedFast`. -/

/-- `allowed` for an observed value of any VGPR count; a count other than `layout.regs` is not
allowed.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.allowedArray {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) : Bool :=
  if h : a.size = o.layout.regs then o.allowed ⟨a, h⟩ else false

/-- `Prop` form of `OutOperand.allowedArray`.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.AllowedArray {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) : Prop :=
  ∃ h : a.size = o.layout.regs, o.Allowed ⟨a, h⟩

theorem OutOperand.allowedArray_iff {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) :
    o.allowedArray a = true ↔ o.AllowedArray a := by
  unfold allowedArray AllowedArray
  split
  · next h =>
    rw [allowed_iff]
    exact ⟨fun hx => ⟨h, hx⟩, fun ⟨_, hx⟩ => hx⟩
  · next h => exact ⟨fun hx => absurd hx Bool.false_ne_true, fun ⟨h', _⟩ => absurd h' h⟩

/-! ### Format boundaries -/

theorem isNaN_f16 :
    ElemFormat.isNaN .f16 0x7c00 = false ∧ ElemFormat.isNaN .f16 0xfc00 = false ∧
    ElemFormat.isNaN .f16 0x7bff = false ∧ ElemFormat.isNaN .f16 0x7c01 = true ∧
    ElemFormat.isNaN .f16 0x7e00 = true ∧ ElemFormat.isNaN .f16 0xfe00 = true := by
  decide

theorem isNaN_bf16 :
    ElemFormat.isNaN .bf16 0x7f80 = false ∧ ElemFormat.isNaN .bf16 0xff80 = false ∧
    ElemFormat.isNaN .bf16 0x7f7f = false ∧ ElemFormat.isNaN .bf16 0x7f81 = true ∧
    ElemFormat.isNaN .bf16 0x7fc0 = true ∧ ElemFormat.isNaN .bf16 0xffc0 = true := by
  decide

theorem isNaN_f32 :
    ElemFormat.isNaN .f32 0x7f800000 = false ∧ ElemFormat.isNaN .f32 0xff800000 = false ∧
    ElemFormat.isNaN .f32 0x7f7fffff = false ∧ ElemFormat.isNaN .f32 0x7f800001 = true ∧
    ElemFormat.isNaN .f32 0x7fc00000 = true ∧ ElemFormat.isNaN .f32 0xffc00000 = true := by
  decide

theorem isNaN_f64 :
    ElemFormat.isNaN .f64 0x7ff0000000000000 = false ∧
    ElemFormat.isNaN .f64 0xfff0000000000000 = false ∧
    ElemFormat.isNaN .f64 0x7fefffffffffffff = false ∧
    ElemFormat.isNaN .f64 0x7ff0000000000001 = true ∧
    ElemFormat.isNaN .f64 0x7ff8000000000000 = true ∧
    ElemFormat.isNaN .f64 0xfff8000000000000 = true := by
  decide

theorem isNaN_fp8E4M3 :
    ElemFormat.isNaN .fp8E4M3 0x7e = false ∧ ElemFormat.isNaN .fp8E4M3 0xfe = false ∧
    ElemFormat.isNaN .fp8E4M3 0x78 = false ∧ ElemFormat.isNaN .fp8E4M3 0x7f = true ∧
    ElemFormat.isNaN .fp8E4M3 0xff = true := by
  decide

theorem isNaN_bf8E5M2 :
    ElemFormat.isNaN .bf8E5M2 0x7c = false ∧ ElemFormat.isNaN .bf8E5M2 0xfc = false ∧
    ElemFormat.isNaN .bf8E5M2 0x7b = false ∧ ElemFormat.isNaN .bf8E5M2 0x7d = true ∧
    ElemFormat.isNaN .bf8E5M2 0x7f = true ∧ ElemFormat.isNaN .bf8E5M2 0xfd = true := by
  decide

/-- FNUZ formats have exactly one NaN, `0x80`. -/
theorem isNaN_fnuz (x : BitVec 8) :
    ElemFormat.isNaN .fp8E4M3Fnuz x = (x == 0x80) ∧
    ElemFormat.isNaN .bf8E5M2Fnuz x = (x == 0x80) :=
  ⟨rfl, rfl⟩

theorem isNaN_fnuz_boundaries :
    ElemFormat.isNaN .fp8E4M3Fnuz 0x80 = true ∧ ElemFormat.isNaN .fp8E4M3Fnuz 0x00 = false ∧
    ElemFormat.isNaN .fp8E4M3Fnuz 0x7f = false ∧ ElemFormat.isNaN .fp8E4M3Fnuz 0xff = false ∧
    ElemFormat.isNaN .bf8E5M2Fnuz 0x80 = true ∧ ElemFormat.isNaN .bf8E5M2Fnuz 0x7c = false ∧
    ElemFormat.isNaN .bf8E5M2Fnuz 0x7d = false ∧ ElemFormat.isNaN .bf8E5M2Fnuz 0xff = false := by
  decide

/-- `fp6`, `fp4` and `int` elements are never NaN, so they are always exact. -/
theorem isNaN_noNaN (f : ElemFormat) (hf : f = .fp6 ∨ f = .fp4 ∨ f = .int)
    (x : BitVec f.width) : f.isNaN x = false := by
  rcases hf with rfl | rfl | rfl <;> rfl

end RjArith
