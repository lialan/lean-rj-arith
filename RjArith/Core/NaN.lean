-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Wave

/-!
NaN freedom (SPEC decision 6): element formats, element layouts of VGPR operands,
per-element freedom maps, and the allowed-output relation of mirror results.

A mirror returns a representative result and, per output operand, a freedom map. The
allowed outputs are those that equal the representative in every element except free
elements where both the representative and the output are NaN. Whether a call is NaN-free
(it executes the loose model) is decided by the mirror; this module only states what
freedom means.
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

/-- `allowed` for an observed value of any VGPR count; a count other than `layout.regs` is not
allowed.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.allowedArray {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) : Bool :=
  if h : a.size = o.layout.regs then o.allowed ⟨a, h⟩ else false

/-- `Prop` form of `OutOperand.allowedArray`.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.AllowedArray {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) : Prop :=
  ∃ h : a.size = o.layout.regs, o.Allowed ⟨a, h⟩

/-- Operand-wise `allowedArray` over a list of operands and observed values, of equal length.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.allowedAll {n : Nat} : List (OutOperand n) → List (Array (Vgpr n)) → Bool
  | [], [] => true
  | o :: os, a :: as => o.allowedArray a && allowedAll os as
  | _, _ => false

/-- `Prop` form of `OutOperand.allowedAll`.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def OutOperand.AllowedAll {n : Nat} : List (OutOperand n) → List (Array (Vgpr n)) → Prop
  | [], [] => True
  | o :: os, a :: as => o.AllowedArray a ∧ AllowedAll os as
  | _, _ => False

/-- Result of an entry-point mirror: its VGPR output operands in C parameter order, each with
its representative value and freedom. Non-VGPR outputs (lane masks, SCC, status) are exact;
they get plain fields when the first mirror with such an output needs them.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
structure MirrorOut (n : Nat) where
  vgprs : List (OutOperand n)

/-- Observed output values (in the order of `vgprs`) are in the allowed set of the result.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def MirrorOut.allowed {n : Nat} (m : MirrorOut n) (outs : List (Array (Vgpr n))) : Bool :=
  OutOperand.allowedAll m.vgprs outs

/-- `Prop` form of `MirrorOut.allowed`.
Spec: docs/SPEC.md §3 NaN freedom, "Prover" -/
def MirrorOut.Allowed {n : Nat} (m : MirrorOut n) (outs : List (Array (Vgpr n))) : Prop :=
  OutOperand.AllowedAll m.vgprs outs

/-! ### Bool and Prop forms agree -/

theorem OutOperand.allowed_iff {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    o.allowed out = true ↔ o.Allowed out := by
  simp [OutOperand.allowed, OutOperand.laneAllowed, OutOperand.Allowed, elemAllowed_iff]

theorem OutOperand.allowedArray_iff {n : Nat} (o : OutOperand n) (a : Array (Vgpr n)) :
    o.allowedArray a = true ↔ o.AllowedArray a := by
  unfold allowedArray AllowedArray
  split
  · next h =>
    rw [allowed_iff]
    exact ⟨fun hx => ⟨h, hx⟩, fun ⟨_, hx⟩ => hx⟩
  · next h => exact ⟨fun hx => absurd hx Bool.false_ne_true, fun ⟨h', _⟩ => absurd h' h⟩

theorem OutOperand.allowedAll_iff {n : Nat} :
    ∀ (os : List (OutOperand n)) (as : List (Array (Vgpr n))),
      allowedAll os as = true ↔ AllowedAll os as
  | [], [] => by simp [allowedAll, AllowedAll]
  | o :: os, a :: as => by
    simp [allowedAll, AllowedAll, allowedArray_iff, allowedAll_iff os as]
  | [], _ :: _ => by simp [allowedAll, AllowedAll]
  | _ :: _, [] => by simp [allowedAll, AllowedAll]

theorem MirrorOut.allowed_iff {n : Nat} (m : MirrorOut n) (outs : List (Array (Vgpr n))) :
    m.allowed outs = true ↔ m.Allowed outs :=
  OutOperand.allowedAll_iff m.vgprs outs

/-! ### Lane bits and elements -/

/-- Two numbers agreeing on `c` consecutive `w`-bit chunks and above them are equal. -/
private theorem eq_of_chunks (w : Nat) : ∀ (c a b : Nat),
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

/-- The representatives of a mirror result are allowed. -/
theorem MirrorOut.allowed_refl {n : Nat} (m : MirrorOut n) :
    m.Allowed (m.vgprs.map (·.rep.toArray)) := by
  unfold MirrorOut.Allowed
  induction m.vgprs with
  | nil => trivial
  | cons o os ih => exact ⟨⟨o.rep.size_toArray, o.allowed_refl⟩, ih⟩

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
