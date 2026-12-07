-- SPDX-License-Identifier: MIT
import RjArith.Core.Basic
import RjArith.Core.NaN

/-!
# Mirror results

A mirror returns a `MirrorOut`: every output operand of the entry point by C parameter name, as a
representative value with its NaN freedom (SPEC decision 6, `RjArith.Core.NaN`). Output kinds
follow vector format v1 (`docs/vector-format.md`):

- `Output.vgprs`: a VGPR output (`uint32_t *const *`) with element layout and per-(lane, element)
  freedom (`OutOperand`);
- `Output.word`: the pointee of a scalar output pointer (`uint32_t *`, `uint64_t *`: lane masks,
  carry, SCC, scalar results) with an element format and one freedom flag for all its elements
  (scalar FP results such as `s_add_f32`'s `d` can be NaN-free in loose mode);
- `Output.elems`: an element-array output (32-bit words behind a `uint32_t *`), with format and
  per-(word, element) freedom;
- `Output.status`: an FP status register (`trapsts`, `excp_flag_user`, CDNA status words), always
  exact.

Observed values (`Observed`) are matched to outputs positionally; test runners match names first.
Every relation has a `Bool` form for testing and a `Prop` form for proofs, with agreement lemmas
(`Output.allowed_iff`, `MirrorOut.allowed_iff`); the representative is allowed
(`Output.allowed_refl`, `MirrorOut.allowed_refl`), and an output without free elements allows
only its representative (`Output.allowed_exact`).
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
-/
namespace RjArith

/-! ## Words -/

/-- Whole elements of format `fmt` in a `w`-bit word. -/
def wordCount (fmt : ElemFormat) (w : Nat) : Nat := w / fmt.width

/-- Element `e` of a word: bits `[e * width, e * width + width)`. -/
def wordElem (fmt : ElemFormat) {w : Nat} (x : BitVec w) (e : Nat) : BitVec fmt.width :=
  x.extractLsb' (e * fmt.width) fmt.width

/-- Bits of a word above its last whole element; they compare exactly. -/
def wordRest (fmt : ElemFormat) {w : Nat} (x : BitVec w) : Nat :=
  x.toNat >>> (wordCount fmt w * fmt.width)

/-- A word is allowed: every whole element passes `elemAllowed` with freedom `free e`, and the
bits above the last whole element are equal.
Spec: docs/SPEC.md §3 NaN freedom, "Semantics" -/
def wordAllowed (fmt : ElemFormat) {w : Nat} (free : Nat → Bool) (rep out : BitVec w) : Bool :=
  (List.range (wordCount fmt w)).all (fun e =>
      elemAllowed fmt (free e) (wordElem fmt rep e) (wordElem fmt out e)) &&
    wordRest fmt out == wordRest fmt rep

/-- `Prop` form of `wordAllowed`. -/
def WordAllowed (fmt : ElemFormat) {w : Nat} (free : Nat → Bool) (rep out : BitVec w) : Prop :=
  (∀ e < wordCount fmt w, ElemAllowed fmt (free e) (wordElem fmt rep e) (wordElem fmt out e)) ∧
    wordRest fmt out = wordRest fmt rep

theorem wordAllowed_iff {fmt : ElemFormat} {w : Nat} {free : Nat → Bool} {rep out : BitVec w} :
    wordAllowed fmt free rep out = true ↔ WordAllowed fmt free rep out := by
  simp [wordAllowed, WordAllowed, elemAllowed_iff]

theorem WordAllowed.refl (fmt : ElemFormat) {w : Nat} (free : Nat → Bool) (rep : BitVec w) :
    WordAllowed fmt free rep rep :=
  ⟨fun _ _ => Or.inl rfl, rfl⟩

/-- Without free elements a word allows only the representative. -/
theorem wordAllowed_exact {fmt : ElemFormat} {w : Nat} {free : Nat → Bool} {rep out : BitVec w}
    (hf : ∀ e, free e = false) : WordAllowed fmt free rep out ↔ out = rep := by
  constructor
  · intro h
    apply BitVec.eq_of_toNat_eq
    refine eq_of_chunks fmt.width (wordCount fmt w) _ _ (fun e he => ?_) h.2
    rcases h.1 e he with h | ⟨h, _⟩
    · exact h
    · rw [hf] at h; cases h
  · rintro rfl
    exact WordAllowed.refl _ _ _

/-! ## Output kinds -/

/-- A scalar output word of `width` bits, its element format and one freedom flag for all of its
elements. -/
structure OutWord where
  name : String
  width : Nat
  fmt : ElemFormat
  rep : BitVec width
  free : Bool

def OutWord.allowed (o : OutWord) (x : BitVec o.width) : Bool :=
  wordAllowed o.fmt (fun _ => o.free) o.rep x

def OutWord.Allowed (o : OutWord) (x : BitVec o.width) : Prop :=
  WordAllowed o.fmt (fun _ => o.free) o.rep x

/-- An element-array output: 32-bit words, each split into elements of `fmt`; `free i e` frees
element `e` of word `i`. -/
structure OutElems where
  name : String
  fmt : ElemFormat
  rep : Array (BitVec 32)
  free : Nat → Nat → Bool

def OutElems.allowed (o : OutElems) (a : Array (BitVec 32)) : Bool :=
  a.size == o.rep.size &&
    (List.range o.rep.size).all fun i => wordAllowed o.fmt (o.free i) (o.rep.getD i 0) (a.getD i 0)

def OutElems.Allowed (o : OutElems) (a : Array (BitVec 32)) : Prop :=
  a.size = o.rep.size ∧
    ∀ i < o.rep.size, WordAllowed o.fmt (o.free i) (o.rep.getD i 0) (a.getD i 0)

/-- One output operand of a mirror result. -/
inductive Output (n : Nat) where
  /-- A VGPR output with layout and per-(lane, element) freedom. -/
  | vgprs (o : OutOperand n)
  /-- A scalar output word. -/
  | word (o : OutWord)
  /-- An element-array output. -/
  | elems (o : OutElems)
  /-- An FP status register: the whole 32-bit word after OR accumulation, always exact. -/
  | status (name : String) (rep : BitVec 32)

/-- The C parameter name of an output. -/
def Output.name {n : Nat} : Output n → String
  | .vgprs o => o.name
  | .word o => o.name
  | .elems o => o.name
  | .status name _ => name

/-- An observed output value (from an oracle vector): VGPR-major lane words, a scalar word (also
for status), or element-array words. -/
inductive Observed (n : Nat) where
  | vgprs (a : Array (Vgpr n))
  | word (x : Nat)
  | elems (a : Array (BitVec 32))
  deriving BEq

/-- An observed value is in the allowed set of an output. A kind mismatch, a word wider than the
output and a different VGPR or element count are not allowed.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def Output.allowed {n : Nat} : Output n → Observed n → Bool
  | .vgprs o, .vgprs a => o.allowedArray a
  | .word o, .word x => decide (x < 2 ^ o.width) && o.allowed (BitVec.ofNat o.width x)
  | .elems o, .elems a => o.allowed a
  | .status _ rep, .word x => x == rep.toNat
  | _, _ => false

/-- `Prop` form of `Output.allowed`.
Spec: docs/SPEC.md §3 NaN freedom, "Prover" -/
def Output.Allowed {n : Nat} : Output n → Observed n → Prop
  | .vgprs o, .vgprs a => o.AllowedArray a
  | .word o, .word x => x < 2 ^ o.width ∧ o.Allowed (BitVec.ofNat o.width x)
  | .elems o, .elems a => o.Allowed a
  | .status _ rep, .word x => x = rep.toNat
  | _, _ => False

/-- The representative as an observed value. -/
def Output.observed {n : Nat} : Output n → Observed n
  | .vgprs o => .vgprs o.rep.toArray
  | .word o => .word o.rep.toNat
  | .elems o => .elems o.rep
  | .status _ rep => .word rep.toNat

/-- No element of the output is free. -/
def Output.Exact {n : Nat} : Output n → Prop
  | .vgprs o => ∀ i e, o.free i e = false
  | .word o => o.free = false
  | .elems o => ∀ i e, o.free i e = false
  | .status _ _ => True

/-- An exact VGPR output (`fmt` names its elements in diagnostics; integer data use `.int`). -/
def Output.vgpr {n : Nat} (name : String) (fmt : ElemFormat) (v : Vgpr n) : Output n :=
  .vgprs (.exact name fmt #v[v])

/-- An exact scalar output word (lane masks, carry, SCC, integer scalar results). -/
def Output.mask {n w : Nat} (name : String) (x : BitVec w) : Output n :=
  .word { name, width := w, fmt := .int, rep := x, free := false }

theorem Output.allowed_iff {n : Nat} (o : Output n) (x : Observed n) :
    o.allowed x = true ↔ o.Allowed x := by
  cases o <;> cases x <;>
    simp [Output.allowed, Output.Allowed, OutOperand.allowedArray_iff, OutWord.allowed,
      OutWord.Allowed, OutElems.allowed, OutElems.Allowed, wordAllowed_iff]

theorem Output.allowed_refl {n : Nat} (o : Output n) : o.Allowed o.observed := by
  cases o with
  | vgprs o => exact ⟨o.rep.size_toArray, o.allowed_refl⟩
  | word o =>
    refine ⟨o.rep.isLt, ?_⟩
    rw [BitVec.ofNat_toNat, BitVec.setWidth_eq]
    exact WordAllowed.refl _ _ _
  | elems o => exact ⟨rfl, fun _ _ => WordAllowed.refl _ _ _⟩
  | status _ rep => rfl

/-- Without free elements an output allows only its representative. -/
theorem Output.allowed_exact {n : Nat} (o : Output n) (h : o.Exact) (x : Observed n) :
    o.Allowed x ↔ x = o.observed := by
  cases o with
  | vgprs o =>
    cases x with
    | vgprs a =>
      simp only [Output.Allowed, Output.observed, OutOperand.AllowedArray, Observed.vgprs.injEq]
      constructor
      · rintro ⟨hs, ha⟩
        have := (o.allowed_exact h ⟨a, hs⟩).1 ha
        rw [← this]
      · rintro rfl
        exact ⟨o.rep.size_toArray, o.allowed_refl⟩
    | word _ => simp [Output.Allowed, Output.observed]
    | elems _ => simp [Output.Allowed, Output.observed]
  | word o =>
    cases x with
    | word x =>
      simp only [Output.Allowed, Output.observed, Observed.word.injEq, OutWord.Allowed]
      have hf : ∀ _ : Nat, (fun _ => o.free) 0 = false := fun _ => h
      rw [wordAllowed_exact (fun _ => h)]
      constructor
      · rintro ⟨hx, he⟩
        rw [← he, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]
      · rintro rfl
        exact ⟨o.rep.isLt, by simp⟩
    | vgprs _ => simp [Output.Allowed, Output.observed]
    | elems _ => simp [Output.Allowed, Output.observed]
  | elems o =>
    cases x with
    | elems a =>
      simp only [Output.Allowed, Output.observed, Observed.elems.injEq, OutElems.Allowed]
      constructor
      · rintro ⟨hs, hw⟩
        apply Array.ext hs
        intro i hi hi'
        have := (wordAllowed_exact (h i)).1 (hw i hi')
        simpa [Array.getD, hi, hi'] using this
      · rintro rfl
        exact ⟨rfl, fun _ _ => WordAllowed.refl _ _ _⟩
    | vgprs _ => simp [Output.Allowed, Output.observed]
    | word _ => simp [Output.Allowed, Output.observed]
  | status _ rep =>
    cases x with
    | word x => simp [Output.Allowed, Output.observed]
    | vgprs _ => simp [Output.Allowed, Output.observed]
    | elems _ => simp [Output.Allowed, Output.observed]

/-! ## Mirror results -/

/-- Result of an entry-point mirror on success: its output operands (in C parameter order) for
a wave of `lanes` lanes (VGPR outputs have `lanes` lanes; scalar entry points use any value,
conventionally 0). Errors are `RjError`s, without outputs: the C contract leaves every output
unchanged on error.
Spec: docs/SPEC.md §3 "Observable result" and "NaN freedom" -/
structure MirrorOut where
  lanes : Nat
  outs : List (Output lanes)

/-- Operand-wise `Output.allowed` over outputs and observed values of equal length. -/
def Output.allowedAll {n : Nat} : List (Output n) → List (Observed n) → Bool
  | [], [] => true
  | o :: os, x :: xs => o.allowed x && allowedAll os xs
  | _, _ => false

/-- `Prop` form of `Output.allowedAll`. -/
def Output.AllowedAll {n : Nat} : List (Output n) → List (Observed n) → Prop
  | [], [] => True
  | o :: os, x :: xs => o.Allowed x ∧ AllowedAll os xs
  | _, _ => False

theorem Output.allowedAll_iff {n : Nat} :
    ∀ (os : List (Output n)) (xs : List (Observed n)), allowedAll os xs = true ↔ AllowedAll os xs
  | [], [] => by simp [allowedAll, AllowedAll]
  | o :: os, x :: xs => by
    simp [allowedAll, AllowedAll, allowed_iff, allowedAll_iff os xs]
  | [], _ :: _ => by simp [allowedAll, AllowedAll]
  | _ :: _, [] => by simp [allowedAll, AllowedAll]

/-- Observed values (in the order of `outs`) are in the allowed set of the result.
Spec: docs/SPEC.md §3 NaN freedom, "Tests" -/
def MirrorOut.allowed (m : MirrorOut) (obs : List (Observed m.lanes)) : Bool :=
  Output.allowedAll m.outs obs

/-- `Prop` form of `MirrorOut.allowed`.
Spec: docs/SPEC.md §3 NaN freedom, "Prover" -/
def MirrorOut.Allowed (m : MirrorOut) (obs : List (Observed m.lanes)) : Prop :=
  Output.AllowedAll m.outs obs

theorem MirrorOut.allowed_iff (m : MirrorOut) (obs : List (Observed m.lanes)) :
    m.allowed obs = true ↔ m.Allowed obs :=
  Output.allowedAll_iff m.outs obs

/-- The representatives of a mirror result are allowed. -/
theorem MirrorOut.allowed_refl (m : MirrorOut) : m.Allowed (m.outs.map Output.observed) := by
  unfold MirrorOut.Allowed
  induction m.outs with
  | nil => trivial
  | cons o os ih => exact ⟨o.allowed_refl, ih⟩

/-- A result whose outputs are all exact allows only its representatives. -/
theorem MirrorOut.allowed_exact (m : MirrorOut) (h : ∀ o ∈ m.outs, o.Exact)
    (obs : List (Observed m.lanes)) : m.Allowed obs ↔ obs = m.outs.map Output.observed := by
  obtain ⟨n, outs⟩ := m
  unfold MirrorOut.Allowed
  simp only at h obs ⊢
  induction outs generalizing obs with
  | nil => cases obs <;> simp [Output.AllowedAll]
  | cons o os ih =>
    cases obs with
    | nil => simp [Output.AllowedAll]
    | cons x xs =>
      simp only [Output.AllowedAll, List.map_cons, List.cons.injEq]
      rw [o.allowed_exact (h o (by simp)) x, ih (fun o2 ho2 => h o2 (by simp [ho2])) xs]

/-- A result with one output. -/
def MirrorOut.single {n : Nat} (o : Output n) : MirrorOut := ⟨n, [o]⟩

/-- A result with one exact VGPR output, the shape of most integer and bit VALU entry points. -/
def MirrorOut.vgpr {n : Nat} (name : String) (fmt : ElemFormat) (v : Vgpr n) : MirrorOut :=
  .single (Output.vgpr name fmt v)

theorem MirrorOut.vgpr_exact {n : Nat} (name : String) (fmt : ElemFormat) (v : Vgpr n) :
    ∀ o ∈ (MirrorOut.vgpr name fmt v).outs, o.Exact := by
  intro o ho
  simp only [MirrorOut.vgpr, MirrorOut.single] at ho
  cases ho with
  | head => intro _ _; rfl
  | tail _ h => cases h

/-- A successful `MirrorOut.vgpr name fmt <$> r` is one VGPR output. -/
theorem MirrorOut.vgpr_of_map_ok {n : Nat} {name : String} {fmt : ElemFormat}
    {r : Except RjError (Vgpr n)} {m : MirrorOut} (h : MirrorOut.vgpr name fmt <$> r = .ok m) :
    ∃ v : Vgpr n, m = MirrorOut.vgpr name fmt v := by
  cases r with
  | error e => cases h
  | ok v => exact ⟨v, (Except.ok.inj h).symm⟩

end RjArith
