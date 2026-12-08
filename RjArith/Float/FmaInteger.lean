-- SPDX-License-Identifier: MIT
import RjArith.Float.RoundTheory
import RjArith.Float.Host

/-!
# Upstream's integer round-to-odd FMA

Upstream computes the finite `a * b + c` of binary32 values (FP16 sources widened exactly) with
`fma_finite_round_odd`, an integer algorithm that returns the binary64 encoding of the exact sum
rounded to odd at 53 bits. The Lean models state that value as `Exact.roundOdd 53` of the exact sum
(`halfFmaIntermediate`; `round_f64_roundOdd_fma_f32` reduces the FP32 and mixed models to it).

This module transliterates the integer algorithm (`fmaShiftJam`, `fmaDecode`, `fmaNormalize`,
`fmaSignedSum`, `fmaAlignedSum`, `fmaPackRoundOdd`, `fmaFiniteRoundOdd`) and proves the two forms
equal for every nonzero exact sum (`fmaFiniteRoundOdd_eq`, `fmaFiniteRoundOdd_eq_of_equiv` for
widened sources). The key lemmas: a sticky shift is round to odd at a fixed quantum (`jam`,
`roundOdd_jam`), sticky shifts compose (`jam_jam`, `roundOdd_roundOdd`), and an exact sum or
difference with an even term at the coarser quantum commutes with the sticky shift of the other
term (`jam_add_mul`, `jam_mul_sub`, `jam_sub_mul`). `jam_of_near` is the residual step of the mixed
BF16 FMA, which forms its round-to-odd intermediate with host binary64 arithmetic instead; that the
whole host construction is round to odd is the premise
`RjArith.Amdgpu.Fp.MixedBf16Compat.MixedBf16CompatRoundOdd`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:15-87 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:143-152 @ e74d2436
-/
namespace RjArith.Float

/-! ## Sticky shifts -/

/-- `v` shifted right by `t` bits with a sticky low bit (`fma_shift_jam` for 64-bit values,
`fmaShiftJam_eq`): round to odd at quantum `2^t`, the form of `Exact.roundOdd_of_lt`. -/
def jam (v t : Nat) : Nat := v / 2 ^ t ||| (if (v % 2 ^ t != 0) = true then 1 else 0)

theorem jam_zero_right (v : Nat) : jam v 0 = v := by simp [jam, Nat.mod_one]

theorem jam_zero_left (t : Nat) : jam 0 t = 0 := by simp [jam]

/-- A sticky shift that discards only zero bits is exact. -/
theorem jam_of_mod_eq_zero {v t : Nat} (h : v % 2 ^ t = 0) : jam v t = v / 2 ^ t := by
  simp [jam, h]

theorem jam_of_mod_ne_zero {v t : Nat} (h : v % 2 ^ t ≠ 0) : jam v t = v / 2 ^ t ||| 1 := by
  simp [jam, h]

/-- `jam` as arithmetic: twice the bits above position `t`, plus the sticky bit of the rest. -/
theorem jam_eq (v t : Nat) :
    jam v t = 2 * (v / 2 ^ (t + 1)) + (if v % 2 ^ (t + 1) = 0 then 0 else 1) := by
  have hdiv : v / 2 ^ (t + 1) = v / 2 ^ t / 2 := by rw [Nat.pow_succ, Nat.div_div_eq_div_mul]
  have hmod : v % 2 ^ (t + 1) = v % 2 ^ t + 2 ^ t * (v / 2 ^ t % 2) := Nat.mod_pow_succ
  have hpos := Nat.pos_iff_ne_zero.1 (Nat.two_pow_pos t)
  by_cases h : v % 2 ^ t = 0
  · rw [jam_of_mod_eq_zero h, hdiv, hmod, h]
    rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ t) with h2 | h2
    · rw [h2]; simp only [Nat.mul_zero, Nat.zero_add, ↓reduceIte]; omega
    · rw [h2]; simp only [Nat.mul_one, Nat.zero_add, hpos, ↓reduceIte]; omega
  · rw [jam_of_mod_ne_zero h, or_one_eq, hdiv, hmod]
    have : v % 2 ^ t + 2 ^ t * (v / 2 ^ t % 2) ≠ 0 := by omega
    simp only [this, ↓reduceIte]

/-- Sticky shifts compose. -/
theorem jam_jam (v a b : Nat) : jam (jam v a) b = jam v (a + b) := by
  have hw := jam_eq v a
  generalize hQ : v / 2 ^ (a + 1) = Q at hw
  generalize hR : v % 2 ^ (a + 1) = R at hw
  generalize hW : jam v a = w at hw
  have hs : w % 2 = (if R = 0 then 0 else 1) := by rw [hw]; split <;> omega
  have hw2 : w / 2 = Q := by rw [hw]; split <;> omega
  rw [jam_eq w b, jam_eq v (a + b)]
  have e1 : w / 2 ^ (b + 1) = Q / 2 ^ b := by
    rw [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul, hw2]
  have e2 : v / 2 ^ (a + b + 1) = Q / 2 ^ b := by
    rw [← hQ, Nat.div_div_eq_div_mul, ← Nat.pow_add]; congr 2; omega
  have e3 : w % 2 ^ (b + 1) = w % 2 + 2 * (Q % 2 ^ b) := by
    rw [Nat.pow_succ, Nat.mul_comm, Nat.mod_mul, hw2]
  have e4 : v % 2 ^ (a + b + 1) = R + 2 ^ (a + 1) * (Q % 2 ^ b) := by
    rw [show a + b + 1 = (a + 1) + b by omega, Nat.pow_add, Nat.mod_mul, hR, hQ]
  rw [e1, e2, e3, e4, hs]
  by_cases hX : Q % 2 ^ b = 0
  · rw [hX]; by_cases hR0 : R = 0 <;> simp [hR0]
  · have : 2 ^ (a + 1) * (Q % 2 ^ b) ≠ 0 :=
      Nat.mul_ne_zero (Nat.pos_iff_ne_zero.1 (Nat.two_pow_pos _)) hX
    by_cases hR0 : R = 0 <;> simp only [hR0, ↓reduceIte] <;> split <;> split <;> omega

/-- A sticky shift of a value with `k ≤ t` trailing zero bits. -/
theorem jam_mul_two_pow (W : Nat) {k t : Nat} (hk : k ≤ t) : jam (W * 2 ^ k) t = jam W (t - k) := by
  rw [jam_eq, jam_eq, show t + 1 = (t - k + 1) + k by omega, Nat.pow_add 2 (t - k + 1) k,
    Nat.mul_div_mul_right _ _ (Nat.two_pow_pos k), Nat.mul_mod_mul_right]
  have := Nat.pos_iff_ne_zero.1 (Nat.two_pow_pos k)
  simp only [Nat.mul_eq_zero, this, or_false]

theorem jam_mul_two_pow_of_le (W : Nat) {k t : Nat} (h : t ≤ k) : jam (W * 2 ^ k) t = W * 2 ^ (k - t) := by
  have e : W * 2 ^ k = W * 2 ^ (k - t) * 2 ^ t := by
    rw [Nat.mul_assoc, ← Nat.pow_add, Nat.sub_add_cancel h]
  rw [jam_of_mod_eq_zero (by rw [e]; exact Nat.mul_mod_left _ _), e,
    Nat.mul_div_cancel _ (Nat.two_pow_pos t)]

theorem jam_le (v t : Nat) : jam v t ≤ v := by
  rw [jam_eq]
  have h := Nat.div_add_mod v (2 ^ (t + 1))
  have h2 : 2 ≤ 2 ^ (t + 1) := by
    have := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.succ_le_succ (Nat.zero_le t))
    simpa using this
  have : 2 * (v / 2 ^ (t + 1)) ≤ 2 ^ (t + 1) * (v / 2 ^ (t + 1)) := Nat.mul_le_mul_right _ h2
  split <;> omega

/-- `jam` of a value split at bit `t + 1`. -/
theorem jam_split {t q r : Nat} (hr : r < 2 ^ (t + 1)) :
    jam (2 ^ (t + 1) * q + r) t = 2 * q + (if r = 0 then 0 else 1) := by
  have hM := Nat.two_pow_pos (t + 1)
  rw [jam_eq, Nat.add_comm (2 ^ (t + 1) * q) r, Nat.add_mul_div_left _ _ hM,
    Nat.add_mul_mod_self_left, Nat.div_eq_of_lt hr, Nat.mod_eq_of_lt hr, Nat.zero_add]

/-! Sums with a term that is a multiple of `2^(t+1)` (an even significand at the coarser of two
quanta): the sticky shift commutes with the exact sum or difference. -/

theorem jam_add_mul (t A Y : Nat) :
    jam (2 ^ (t + 1) * A + Y) t = 2 * A + jam Y t := by
  have hM := Nat.two_pow_pos (t + 1)
  have hY := Nat.div_add_mod Y (2 ^ (t + 1))
  have hr := Nat.mod_lt Y hM
  generalize Y / 2 ^ (t + 1) = q at hY
  generalize Y % 2 ^ (t + 1) = r at hY hr
  subst hY
  rw [show 2 ^ (t + 1) * A + (2 ^ (t + 1) * q + r) = 2 ^ (t + 1) * (A + q) + r by
    rw [Nat.mul_add]; omega, jam_split hr, jam_split hr]
  omega

theorem jam_mul (t A : Nat) : jam (2 ^ (t + 1) * A) t = 2 * A := by
  have := jam_add_mul t A 0
  rwa [Nat.add_zero, jam_zero_left, Nat.add_zero] at this

theorem jam_mul_sub {t A Y : Nat} (h : Y ≤ 2 ^ (t + 1) * A) :
    jam (2 ^ (t + 1) * A - Y) t = 2 * A - jam Y t := by
  have hM := Nat.two_pow_pos (t + 1)
  have hY := Nat.div_add_mod Y (2 ^ (t + 1))
  have hr := Nat.mod_lt Y hM
  generalize Y / 2 ^ (t + 1) = q at hY
  generalize Y % 2 ^ (t + 1) = r at hY hr
  subst hY
  rw [jam_split hr]
  by_cases hr0 : r = 0
  · subst hr0
    have hq : q ≤ A := (Nat.mul_le_mul_left_iff hM).1 (by omega)
    have e : 2 ^ (t + 1) * A - (2 ^ (t + 1) * q + 0) = 2 ^ (t + 1) * (A - q) + 0 := by
      rw [Nat.mul_sub]; omega
    rw [e, jam_split hr]; simp only [↓reduceIte]; omega
  · have hq : q < A := (Nat.mul_lt_mul_left hM).1 (by omega)
    have hA : 2 ^ (t + 1) * A = 2 ^ (t + 1) * (A - q - 1) + 2 ^ (t + 1) * q + 2 ^ (t + 1) := by
      rw [← Nat.mul_add, ← Nat.mul_succ]; congr 1; omega
    have e : 2 ^ (t + 1) * A - (2 ^ (t + 1) * q + r) =
        2 ^ (t + 1) * (A - q - 1) + (2 ^ (t + 1) - r) := by omega
    rw [e, jam_split (by omega)]
    simp only [hr0, ↓reduceIte, show 2 ^ (t + 1) - r ≠ 0 by omega]
    omega

theorem jam_sub_mul {t A Y : Nat} (h : 2 ^ (t + 1) * A ≤ Y) :
    jam (Y - 2 ^ (t + 1) * A) t = jam Y t - 2 * A := by
  have hM := Nat.two_pow_pos (t + 1)
  have hY := Nat.div_add_mod Y (2 ^ (t + 1))
  have hr := Nat.mod_lt Y hM
  generalize Y / 2 ^ (t + 1) = q at hY
  generalize Y % 2 ^ (t + 1) = r at hY hr
  subst hY
  have hq : A < q + 1 := (Nat.mul_lt_mul_left hM).1 (by rw [Nat.mul_succ]; omega)
  have e : 2 ^ (t + 1) * q + r - 2 ^ (t + 1) * A = 2 ^ (t + 1) * (q - A) + r := by
    rw [Nat.mul_sub]; have := Nat.mul_le_mul_left (2 ^ (t + 1)) (Nat.le_of_lt_succ hq); omega
  rw [e, jam_split hr, jam_split hr]
  split <;> omega

/-- Comparing a sticky shift with an even value at the coarse quantum compares the unshifted
values. -/
theorem jam_lt_mul_iff {t A Y : Nat} : jam Y t < 2 * A ↔ Y < 2 ^ (t + 1) * A := by
  have hM := Nat.two_pow_pos (t + 1)
  have hY := Nat.div_add_mod Y (2 ^ (t + 1))
  have hr := Nat.mod_lt Y hM
  generalize Y / 2 ^ (t + 1) = q at hY
  generalize Y % 2 ^ (t + 1) = r at hY hr
  subst hY
  rw [jam_split hr]
  constructor
  · intro h
    have hq : q + 1 ≤ A := by split at h <;> omega
    have := Nat.mul_le_mul_left (2 ^ (t + 1)) hq
    rw [Nat.mul_succ] at this
    omega
  · intro h
    have hq : q < A := (Nat.mul_lt_mul_left hM).1 (by omega)
    split <;> omega

theorem mul_lt_jam_iff {t A Y : Nat} : 2 * A < jam Y t ↔ 2 ^ (t + 1) * A < Y := by
  have hM := Nat.two_pow_pos (t + 1)
  have hY := Nat.div_add_mod Y (2 ^ (t + 1))
  have hr := Nat.mod_lt Y hM
  generalize Y / 2 ^ (t + 1) = q at hY
  generalize Y % 2 ^ (t + 1) = r at hY hr
  subst hY
  rw [jam_split hr]
  by_cases hr0 : r = 0
  · subst hr0
    simp only [↓reduceIte, Nat.add_zero]
    constructor
    · intro h; exact (Nat.mul_lt_mul_left hM).2 (by omega)
    · intro h; have := (Nat.mul_lt_mul_left hM).1 h; omega
  · simp only [hr0, ↓reduceIte]
    constructor
    · intro h
      have := Nat.mul_le_mul_left (2 ^ (t + 1)) (show A ≤ q by omega)
      omega
    · intro h
      have : A < q + 1 := (Nat.mul_lt_mul_left hM).1 (by rw [Nat.mul_succ]; omega)
      omega

theorem jam_eq_zero_iff {v t : Nat} : jam v t = 0 ↔ v = 0 := by
  constructor
  · intro h
    rw [jam_eq] at h
    have := Nat.div_add_mod v (2 ^ (t + 1))
    split at h
    · have h0 : v / 2 ^ (t + 1) = 0 := by omega
      rw [h0, Nat.mul_zero, Nat.zero_add] at this; omega
    · omega
  · intro h; rw [h, jam_zero_left]

/-! The same facts for two terms one of which is a multiple of `2^(t+1)`. -/

theorem jam_add_of {a b t : Nat} (hab : a % 2 ^ (t + 1) = 0 ∨ b % 2 ^ (t + 1) = 0) :
    jam (a + b) t = jam a t + jam b t := by
  rcases hab with h | h
  · obtain ⟨A, rfl⟩ := Nat.dvd_of_mod_eq_zero h
    rw [jam_add_mul, jam_mul]
  · obtain ⟨B, rfl⟩ := Nat.dvd_of_mod_eq_zero h
    rw [Nat.add_comm, jam_add_mul, jam_mul, Nat.add_comm]

theorem jam_sub_of {a b t : Nat} (hab : a % 2 ^ (t + 1) = 0 ∨ b % 2 ^ (t + 1) = 0) (h : b ≤ a) :
    jam (a - b) t = jam a t - jam b t := by
  rcases hab with h' | h'
  · obtain ⟨A, rfl⟩ := Nat.dvd_of_mod_eq_zero h'
    rw [jam_mul_sub h, jam_mul]
  · obtain ⟨B, rfl⟩ := Nat.dvd_of_mod_eq_zero h'
    rw [jam_sub_mul h, jam_mul]

theorem jam_lt_jam_of {a b t : Nat} (hab : a % 2 ^ (t + 1) = 0 ∨ b % 2 ^ (t + 1) = 0) :
    jam b t < jam a t ↔ b < a := by
  rcases hab with h | h
  · obtain ⟨A, rfl⟩ := Nat.dvd_of_mod_eq_zero h
    rw [jam_mul]; exact jam_lt_mul_iff
  · obtain ⟨B, rfl⟩ := Nat.dvd_of_mod_eq_zero h
    rw [jam_mul]; exact mul_lt_jam_iff

/-! ## Round to odd -/

namespace Exact

theorem roundOdd_of_lt' {p : Nat} {x : Exact} (hx : x.sig ≠ 0) (h : x.exp < x.top - p) :
    x.roundOdd p = ⟨x.neg, jam x.sig (x.top - p - x.exp).toNat, x.top - p⟩ :=
  roundOdd_of_lt hx h

/-- Round to odd depends on the value only. -/
theorem roundOdd_rescale {p : Nat} {x : Exact} (hx : x.sig ≠ 0) {E : Int} (hE : E ≤ x.exp) :
    (x.rescale E).roundOdd p = x.roundOdd p := by
  have h0 : (x.rescale E).sig ≠ 0 := by rwa [ne_eq, rescale_sig_eq_zero]
  unfold roundOdd
  simp only [h0, hx, ↓reduceIte, top_rescale hx hE, roundMag_rescale _ _ hE]
  rfl

theorem roundOdd_congr {p : Nat} {x y : Exact} (h : x.Equiv y) (hx : x.sig ≠ 0) :
    x.roundOdd p = y.roundOdd p := by
  have hy : y.sig ≠ 0 := by rwa [ne_eq, ← h.sig_eq_zero]
  obtain ⟨E, hxE, hyE, he⟩ := h
  rw [← roundOdd_rescale hx hxE, he, roundOdd_rescale hy hyE]

/-- Rounding to odd at `q` bits, then at `p ≤ q` bits, rounds to odd at `p` bits. -/
theorem roundOdd_roundOdd {p q : Nat} (hp : 1 ≤ p) (hq : p ≤ q) {x : Exact} (hx : x.sig ≠ 0) :
    (x.roundOdd q).roundOdd p = x.roundOdd p := by
  by_cases hA : x.top - q ≤ x.exp
  · rw [roundOdd_of_le hx hA, roundOdd_rescale hx hA]
  have hlt : x.exp < x.top - q := by omega
  obtain ⟨he, hl, ht⟩ := roundOdd_spec (by omega : 1 ≤ q) hx
  have hy : (x.roundOdd q).sig ≠ 0 := fun h => by rw [h] at hl; simp [bitLen] at hl; omega
  by_cases hpq : p = q
  · subst hpq
    rw [roundOdd_of_le hy (by rw [ht, he]; omega), ht, ← he, rescale_self]
  rw [roundOdd_of_lt' hy (by rw [ht, he]; omega), ht, he, roundOdd_of_lt' (p := p) hx (by omega),
    roundOdd_of_lt' (p := q) hx hlt]
  dsimp only
  rw [jam_jam]
  congr 2
  omega

/-- A sticky shift by `d` of a significand round to odd at `p` bits: as the unshifted value when
the shift is exact or keeps at least `p` bits. -/
theorem roundOdd_jam {p : Nat} (hp : 1 ≤ p) (neg : Bool) {V : Nat} (d : Nat) (e : Int)
    (hV : V ≠ 0) (h : V % 2 ^ d = 0 ∨ d + p ≤ bitLen V) :
    roundOdd p ⟨neg, jam V d, e + d⟩ = roundOdd p ⟨neg, V, e⟩ := by
  by_cases hd : V % 2 ^ d = 0
  · rw [jam_of_mod_eq_zero hd]
    have hq : V / 2 ^ d * 2 ^ d = V := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hd)
    have h0 : V / 2 ^ d ≠ 0 := fun h0 => by rw [h0, Nat.zero_mul] at hq; exact hV hq.symm
    have hr : (⟨neg, V / 2 ^ d, e + d⟩ : Exact).rescale e = ⟨neg, V, e⟩ := by
      unfold rescale; dsimp only; rw [show (e + d - e).toNat = d by omega, hq]
    rw [← hr, roundOdd_rescale (x := ⟨neg, V / 2 ^ d, e + d⟩) h0 (by show e ≤ e + d; omega)]
  · have h' := h.resolve_left hd
    have hd1 : d ≠ 0 := fun h0 => by subst h0; simp [Nat.mod_one] at hd
    have hlt : (⟨neg, V, e⟩ : Exact).exp < (⟨neg, V, e⟩ : Exact).top - ((bitLen V - d : Nat) : Int) := by
      show e < e + (bitLen V : Int) - ((bitLen V - d : Nat) : Int); omega
    rw [← roundOdd_roundOdd (x := ⟨neg, V, e⟩) hp (show p ≤ bitLen V - d by omega) hV,
      roundOdd_of_lt' hV hlt]
    show roundOdd p ⟨neg, jam V d, e + d⟩ = roundOdd p ⟨neg, jam V
      (e + (bitLen V : Int) - ((bitLen V - d : Nat) : Int) - e).toNat,
      e + (bitLen V : Int) - ((bitLen V - d : Nat) : Int)⟩
    rw [show (e + (bitLen V : Int) - ((bitLen V - d : Nat) : Int) - e).toNat = d by omega,
      show e + (bitLen V : Int) - ((bitLen V - d : Nat) : Int) = e + d by omega]

/-- The exact sum of two values at a common exponent. -/
theorem add_same_exp (rm : RoundingMode) (np nc : Bool) (a b : Nat) (e : Int) :
    add rm ⟨np, a, e⟩ ⟨nc, b, e⟩ =
      if np == nc then ⟨np, a + b, e⟩ else if b < a then ⟨np, a - b, e⟩
      else if a < b then ⟨nc, b - a, e⟩ else ⟨rm == .towardNeg, 0, e⟩ := by
  simp [add, align]

/-- The exact sum after aligning both terms to the smaller exponent. -/
theorem add_eq_aligned (rm : RoundingMode) (x y : Exact) :
    add rm x y = add rm ⟨x.neg, x.sig * 2 ^ (x.exp - min x.exp y.exp).toNat, min x.exp y.exp⟩
      ⟨y.neg, y.sig * 2 ^ (y.exp - min x.exp y.exp).toNat, min x.exp y.exp⟩ := by
  rw [add_same_exp]
  simp [add, align, Nat.shiftLeft_eq]

end Exact

/-- The parity and size facts that make the final sticky shift of the aligned sum harmless: both
terms even, and for an alignment shift of at least 2 the coarser term dominates. -/
theorem sum_roundOdd_cond {a b d V : Nat} (ha : a % 2 = 0) (hb : b % 2 = 0)
    (hbig : 2 ≤ d → (2 ^ (61 + d) ≤ a ∧ b < 2 ^ 62) ∨ (2 ^ (61 + d) ≤ b ∧ a < 2 ^ 62))
    (hV : V = a + b ∨ (b ≤ a ∧ V = a - b) ∨ (a ≤ b ∧ V = b - a)) :
    V % 2 ^ d = 0 ∨ d + 53 ≤ bitLen V := by
  by_cases hd : d ≤ 1
  · left
    have : V % 2 = 0 := by omega
    rcases (show d = 0 ∨ d = 1 by omega) with h | h <;> subst h
    · exact Nat.mod_one V
    · exact this
  · right
    have h2 : 2 ^ 62 ≤ 2 ^ (60 + d) := Nat.pow_le_pow_right (by decide) (by omega)
    have h3 : 2 ^ (61 + d) = 2 * 2 ^ (60 + d) := by
      rw [show 61 + d = (60 + d) + 1 by omega, Nat.pow_succ]; omega
    have : 2 ^ (60 + d) ≤ V := by rcases hbig (by omega) with h | h <;> omega
    have := lt_bitLen_iff.2 this
    omega

/-! ## The integer algorithm

A transliteration of `fma_finite_round_odd` on natural numbers: every intermediate stays below
`2^63` (`fmaAlignedSum_spec`, `fmaPackRoundOdd_eq`), so no 64-bit operation of upstream wraps, except
the left shift in `fma_shift_jam`, which is reduced modulo `2^64` here as upstream. -/

/-- `fma_shift_jam` on a 64-bit value: shift right by `shift`, setting the low bit when a discarded
bit was set. -/
def fmaShiftJam (value shift : Nat) : Nat :=
  if shift = 0 then value
  else if 64 ≤ shift then (if value != 0 then 1 else 0)
  else value >>> shift ||| (if (value <<< (64 - shift)) % 2 ^ 64 != 0 then 1 else 0)

/-- The `decode` lambda: the integer significand and binary scale of binary32 bits, subnormals
kept (`value = significand * 2^scale`). -/
def fmaDecode (bits : Nat) : Nat × Int :=
  let exponent := (bits >>> 23) &&& 255
  let significand := bits &&& 0x7fffff
  if exponent ≠ 0 then (significand ||| 0x800000, (exponent : Int) - 150)
  else (significand, 1 - 150)

/-- The `normalize` lambda: a nonzero value below `2^62` shifted left until its leading bit is
bit 61 (`countl_zero(value) - 2` is `64 - bitLen value - 2`), the scale adjusted. -/
def fmaNormalize (value : Nat) (exponent : Int) : Nat × Int :=
  if value = 0 then (value, exponent)
  else
    let shift := 64 - bitLen value - 2
    (value <<< shift, exponent - shift)

/-- The signed sum of the aligned magnitudes; an exact cancellation gives `+0`. -/
def fmaSignedSum (negative cNegative : Bool) (product mc : Nat) : Nat × Bool :=
  if negative == cNegative then (product + mc, negative)
  else if product > mc then (product - mc, negative)
  else (mc - product, if mc > product then cNegative else false)

/-- Alignment and addition of the normalized terms: the larger scale is the common one, the other
term is shifted right with a sticky bit; returns the sum, its sign and its scale. -/
def fmaAlignedSum (negative cNegative : Bool) (product : Nat) (ep : Int) (mc : Nat) (ec : Int) :
    Nat × Bool × Int :=
  let exponent := if product = 0 then ec else if mc = 0 then ep else if ep > ec then ep else ec
  let product := if product ≠ 0 then fmaShiftJam product (exponent - ep).toNat else product
  let mc := if mc ≠ 0 then fmaShiftJam mc (exponent - ec).toNat else mc
  let s := fmaSignedSum negative cNegative product mc
  (s.1, s.2, exponent)

/-- The tail: a zero sum gives a signed zero; otherwise a carry into bit 62 is shifted out with a
sticky bit, the sum renormalized to bit 61, shifted right by 9 with a sticky bit (53 bits), and
the sign, biased exponent and fraction packed. -/
def fmaPackRoundOdd (sum : Nat) (negative : Bool) (exponent : Int) : BitVec 64 :=
  if sum = 0 then BitVec.ofNat 64 (negative.toNat <<< 63)
  else
    let s := if sum &&& (1 <<< 62) ≠ 0 then (fmaShiftJam sum 1, exponent + 1) else (sum, exponent)
    let s := fmaNormalize s.1 s.2
    let significand := fmaShiftJam s.1 9
    BitVec.ofNat 64 ((negative.toNat <<< 63) ||| ((s.2 + 61 + 1023).toNat <<< 52) |||
      (significand &&& 0xfffffffffffff))

/-- `fma_finite_round_odd`: the finite `a * b + c` of binary32 bits rounded to odd at 53 bits, as
binary64 bits (`+0` for an exact cancellation; callers fix the sign of zero).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:26-87 @ e74d2436 -/
def fmaFiniteRoundOdd (a b c : BitVec 32) : BitVec 64 :=
  let A := fmaDecode a.toNat
  let B := fmaDecode b.toNat
  let C := fmaDecode c.toNat
  let P := fmaNormalize (A.1 * B.1) (A.2 + B.2)
  let C := fmaNormalize C.1 C.2
  let r := fmaAlignedSum (a ^^^ b).msb c.msb P.1 P.2 C.1 C.2
  fmaPackRoundOdd r.1 r.2.1 r.2.2

/-! ### Steps -/

theorem fmaShiftJam_eq {value : Nat} (h : value < 2 ^ 64) (shift : Nat) :
    fmaShiftJam value shift = jam value shift := by
  unfold fmaShiftJam
  by_cases h0 : shift = 0
  · subst h0; simp only [↓reduceIte, jam_zero_right]
  by_cases h64 : 64 ≤ shift
  · have hlt : value < 2 ^ shift := Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (by decide) h64)
    simp only [h0, h64, ↓reduceIte]
    unfold jam
    rw [Nat.div_eq_of_lt hlt, Nat.mod_eq_of_lt hlt, Nat.zero_or]
  · simp only [h0, h64, ↓reduceIte]
    unfold jam
    have e : value <<< (64 - shift) % 2 ^ 64 = value % 2 ^ shift * 2 ^ (64 - shift) := by
      rw [Nat.shiftLeft_eq, show 2 ^ 64 = 2 ^ shift * 2 ^ (64 - shift) by
        rw [← Nat.pow_add]; congr 1; omega, Nat.mul_mod_mul_right]
    have hpos := Nat.pos_iff_ne_zero.1 (Nat.two_pow_pos (64 - shift))
    have hb : (value % 2 ^ shift * 2 ^ (64 - shift) != 0) = (value % 2 ^ shift != 0) :=
      Bool.eq_iff_iff.2 (by simp only [bne_iff_ne, ne_eq, Nat.mul_eq_zero, hpos, or_false])
    rw [e, hb, Nat.shiftRight_eq_div_pow]

theorem fmaDecode_eq (x : BitVec 32) :
    fmaDecode x.toNat = ((Format.f32.finiteValue x).sig, (Format.f32.finiteValue x).exp) := by
  have he : (x.toNat >>> 23) &&& 255 = Format.f32.expField x := by
    rw [show (255 : Nat) = 2 ^ 8 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod,
      Nat.shiftRight_eq_div_pow]
    show x.toNat / 2 ^ 23 % 2 ^ 8 = x.toNat % (2 ^ 23 * 2 ^ 8) / 2 ^ 23
    rw [Nat.mod_mul_right_div_self]
  have hm : x.toNat &&& 0x7fffff = Format.f32.fracField x := by
    rw [show (0x7fffff : Nat) = 2 ^ 23 - 1 by rfl, Nat.and_two_pow_sub_one_eq_mod]; rfl
  have hfr : Format.f32.fracField x < 2 ^ 23 := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hor : Format.f32.fracField x ||| 0x800000 = 2 ^ 23 + Format.f32.fracField x := by
    rw [Nat.or_comm, show (0x800000 : Nat) = 2 ^ 23 * 1 by rfl,
      ← Nat.two_pow_add_eq_or_of_lt hfr, Nat.mul_one]
  unfold fmaDecode Format.finiteValue
  simp only [he, hm, hor]
  by_cases h0 : Format.f32.expField x = 0
  · simp only [h0, ne_eq, not_true_eq_false, ↓reduceIte]; rfl
  · simp only [h0, ne_eq, not_false_eq_true, ↓reduceIte]
    show (2 ^ 23 + Format.f32.fracField x, (Format.f32.expField x : Int) - 150) =
      (2 ^ 23 + Format.f32.fracField x, (Format.f32.expField x : Int) - 127 - 23)
    congr 1; omega

theorem msb_eq_neg (x : BitVec 32) : x.msb = Format.f32.neg x := by
  rw [BitVec.msb_eq_decide]; rfl

theorem fmaNormalize_eq {v : Nat} (hv : v ≠ 0) (e : Int) :
    fmaNormalize v e = (v * 2 ^ (62 - bitLen v), e - ((62 - bitLen v : Nat) : Int)) := by
  simp only [fmaNormalize, hv, ↓reduceIte, Nat.shiftLeft_eq,
    show 64 - bitLen v - 2 = 62 - bitLen v by omega]

/-- Normalizing a term below `2^61` (the product of two binary32 significands, or one): an even
value with its leading bit at bit 61, the same value. -/
theorem fmaNormalize_spec (neg : Bool) {v : Nat} (e : Int) (hv : v < 2 ^ 61) :
    (fmaNormalize v e).1 < 2 ^ 62 ∧ (fmaNormalize v e).1 % 2 = 0 ∧
      ((fmaNormalize v e).1 ≠ 0 → 2 ^ 61 ≤ (fmaNormalize v e).1) ∧
      (⟨neg, (fmaNormalize v e).1, (fmaNormalize v e).2⟩ : Exact).Equiv ⟨neg, v, e⟩ := by
  by_cases h0 : v = 0
  · subst h0
    simp only [fmaNormalize, ↓reduceIte]
    refine ⟨?_, ?_, ?_, Exact.Equiv.refl _⟩ <;> simp
  rw [fmaNormalize_eq h0]
  dsimp only
  have hb := (bitLen_le_iff _ _).2 hv
  have hp := bitLen_pos h0
  have hlen := bitLen_mul_two_pow h0 (62 - bitLen v)
  refine ⟨(bitLen_le_iff _ _).1 (by omega), ?_, fun _ => lt_bitLen_iff.1 (by omega), ?_⟩
  · rw [show 62 - bitLen v = (62 - bitLen v - 1) + 1 by omega, Nat.pow_succ, ← Nat.mul_assoc,
      Nat.mul_mod_left]
  · have : (⟨neg, v * 2 ^ (62 - bitLen v), e - ((62 - bitLen v : Nat) : Int)⟩ : Exact) =
        (⟨neg, v, e⟩ : Exact).rescale (e - ((62 - bitLen v : Nat) : Int)) := by
      unfold Exact.rescale; dsimp only
      rw [show (e - (e - ((62 - bitLen v : Nat) : Int))).toNat = 62 - bitLen v by omega]
    rw [this]
    exact Exact.equiv_rescale _ (by show e - _ ≤ e; omega)

theorem fmaSignedSum_le (n c : Bool) (p m : Nat) : (fmaSignedSum n c p m).1 ≤ p + m := by
  unfold fmaSignedSum
  split
  · exact Nat.le_refl _
  · split <;> dsimp only <;> omega

/-- On sticky-shifted magnitudes at a common scale, one of them a multiple of the next bit, the
signed sum is the sticky shift of the exact sum, with its sign. -/
theorem fmaSignedSum_jam (rm : RoundingMode) (np nc : Bool) {a b d : Nat} (e : Int)
    (hab : a % 2 ^ (d + 1) = 0 ∨ b % 2 ^ (d + 1) = 0)
    (hx : (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).sig ≠ 0) :
    fmaSignedSum np nc (jam a d) (jam b d) =
      (jam (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).sig d, (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).neg) := by
  rw [Exact.add_same_exp] at hx ⊢
  have hba := jam_lt_jam_of (t := d) hab
  have hab' := jam_lt_jam_of (t := d) hab.symm
  unfold fmaSignedSum
  by_cases hs : (np == nc) = true
  · simp only [hs, ↓reduceIte]; rw [jam_add_of hab]
  · simp only [hs, Bool.false_eq_true, ↓reduceIte] at hx ⊢
    by_cases h1 : b < a
    · simp only [h1, ↓reduceIte, show jam a d > jam b d from hba.2 h1]
      rw [jam_sub_of hab (Nat.le_of_lt h1)]
    · by_cases h2 : a < b
      · have : ¬ jam a d > jam b d := fun h => h1 (hba.1 h)
        simp only [h1, h2, this, ↓reduceIte, show jam b d > jam a d from hab'.2 h2]
        rw [jam_sub_of hab.symm (Nat.le_of_lt h2)]
      · simp only [h1, h2, ↓reduceIte] at hx; exact absurd rfl hx

theorem Exact.add_same_exp_spec (rm : RoundingMode) (np nc : Bool) (a b : Nat) (e : Int) :
    (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).exp = e ∧
      ((Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).sig = a + b ∨
        (b ≤ a ∧ (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).sig = a - b) ∨
        (a ≤ b ∧ (Exact.add rm ⟨np, a, e⟩ ⟨nc, b, e⟩).sig = b - a)) := by
  rw [Exact.add_same_exp]
  by_cases h1 : (np == nc) = true
  · simp [h1]
  · by_cases h2 : b < a
    · simp only [h1, h2, Bool.false_eq_true, ↓reduceIte, true_and, and_true]; omega
    · by_cases h3 : a < b
      · simp only [h1, h2, h3, Bool.false_eq_true, ↓reduceIte, true_and, and_true]; omega
      · simp only [h1, h2, h3, Bool.false_eq_true, ↓reduceIte, true_and]; omega

theorem mul_two_pow_mod_two {X : Nat} (hX : X % 2 = 0) (k : Nat) : X * 2 ^ k % 2 = 0 := by
  rw [Nat.mul_mod, hX, Nat.zero_mul, Nat.zero_mod]

theorem mul_two_pow_mod {X : Nat} (hX : X % 2 = 0) (d : Nat) : X * 2 ^ d % 2 ^ (d + 1) = 0 := by
  obtain ⟨Y, rfl⟩ := Nat.dvd_of_mod_eq_zero hX
  rw [Nat.pow_succ, Nat.mul_comm 2 Y, Nat.mul_assoc, Nat.mul_comm 2, Nat.mul_mod_left]

theorem two_pow_le_mul {X : Nat} (hX : 2 ^ 61 ≤ X) (d : Nat) : 2 ^ (61 + d) ≤ X * 2 ^ d := by
  rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ hX

/-- The aligned sum of two normalized terms (even, below `2^62`, leading bit 61 when nonzero):
when the exact sum is nonzero it is nonzero, below `2^63`, and rounds to odd at 53 bits as the
exact sum. -/
theorem fmaAlignedSum_spec (rm : RoundingMode) (np nc : Bool) {Xp Xc : Nat} (ep ec : Int)
    (hp62 : Xp < 2 ^ 62) (hc62 : Xc < 2 ^ 62) (hpe : Xp % 2 = 0) (hce : Xc % 2 = 0)
    (hp61 : Xp ≠ 0 → 2 ^ 61 ≤ Xp) (hc61 : Xc ≠ 0 → 2 ^ 61 ≤ Xc)
    (hx : (Exact.add rm ⟨np, Xp, ep⟩ ⟨nc, Xc, ec⟩).sig ≠ 0) :
    (fmaAlignedSum np nc Xp ep Xc ec).1 ≠ 0 ∧ (fmaAlignedSum np nc Xp ep Xc ec).1 < 2 ^ 63 ∧
      Exact.roundOdd 53 ⟨(fmaAlignedSum np nc Xp ep Xc ec).2.1,
        (fmaAlignedSum np nc Xp ep Xc ec).1, (fmaAlignedSum np nc Xp ep Xc ec).2.2⟩ =
        Exact.roundOdd 53 (Exact.add rm ⟨np, Xp, ep⟩ ⟨nc, Xc, ec⟩) := by
  have h64p : Xp < 2 ^ 64 := by omega
  have h64c : Xc < 2 ^ 64 := by omega
  generalize hE : (if Xp = 0 then ec else if Xc = 0 then ep else if ep > ec then ep else ec) = E
  generalize hP : (if Xp ≠ 0 then fmaShiftJam Xp (E - ep).toNat else Xp) = P'
  generalize hC : (if Xc ≠ 0 then fmaShiftJam Xc (E - ec).toNat else Xc) = C'
  have hfa : fmaAlignedSum np nc Xp ep Xc ec =
      ((fmaSignedSum np nc P' C').1, (fmaSignedSum np nc P' C').2, E) := by
    rw [← hP, ← hC, ← hE]; rfl
  have hPle : P' ≤ Xp := by
    rw [← hP]; split
    · rw [fmaShiftJam_eq h64p]; exact jam_le _ _
    · exact Nat.le_refl _
  have hCle : C' ≤ Xc := by
    rw [← hC]; split
    · rw [fmaShiftJam_eq h64c]; exact jam_le _ _
    · exact Nat.le_refl _
  have hlt63 : (fmaSignedSum np nc P' C').1 < 2 ^ 63 := by
    have := fmaSignedSum_le np nc P' C'; omega
  rw [hfa]
  dsimp only
  rw [Exact.add_eq_aligned rm ⟨np, Xp, ep⟩ ⟨nc, Xc, ec⟩] at hx ⊢
  dsimp only at hx ⊢
  generalize hm : min ep ec = m at hx ⊢
  obtain ⟨d, hEd, hP', hC', hab, hbig⟩ : ∃ d : Nat, E = m + d ∧
      P' = jam (Xp * 2 ^ (ep - m).toNat) d ∧ C' = jam (Xc * 2 ^ (ec - m).toNat) d ∧
      (Xp * 2 ^ (ep - m).toNat % 2 ^ (d + 1) = 0 ∨ Xc * 2 ^ (ec - m).toNat % 2 ^ (d + 1) = 0) ∧
      (2 ≤ d → (2 ^ (61 + d) ≤ Xp * 2 ^ (ep - m).toNat ∧ Xc * 2 ^ (ec - m).toNat < 2 ^ 62) ∨
        (2 ^ (61 + d) ≤ Xc * 2 ^ (ec - m).toNat ∧ Xp * 2 ^ (ep - m).toNat < 2 ^ 62)) := by
    by_cases hp0 : Xp = 0
    · have hc0 : Xc ≠ 0 := by
        intro hc0; subst hp0; subst hc0
        rw [Exact.add_same_exp] at hx
        split at hx <;> (try split at hx) <;> (try split at hx) <;> simp at hx
      simp only [hp0, ↓reduceIte] at hE
      simp only [hp0, ne_eq, not_true_eq_false, ↓reduceIte] at hP
      simp only [hc0, ne_eq, not_false_eq_true, ↓reduceIte] at hC
      subst hp0
      refine ⟨(ec - m).toNat, by omega, ?_, ?_, Or.inl (by simp),
        fun _ => Or.inr ⟨two_pow_le_mul (hc61 hc0) _, by simp⟩⟩
      · rw [← hP, Nat.zero_mul, jam_zero_left]
      · rw [← hC, fmaShiftJam_eq h64c, ← hE, show (ec - ec).toNat = 0 by omega, jam_zero_right,
          jam_mul_two_pow_of_le _ (Nat.le_refl _), Nat.sub_self, Nat.pow_zero, Nat.mul_one]
    · by_cases hc0 : Xc = 0
      · simp only [hp0, hc0, ↓reduceIte] at hE
        simp only [hp0, ne_eq, not_false_eq_true, ↓reduceIte] at hP
        simp only [hc0, ne_eq, not_true_eq_false, ↓reduceIte] at hC
        subst hc0
        refine ⟨(ep - m).toNat, by omega, ?_, ?_, Or.inr (by simp),
          fun _ => Or.inl ⟨two_pow_le_mul (hp61 hp0) _, by simp⟩⟩
        · rw [← hP, fmaShiftJam_eq h64p, ← hE, show (ep - ep).toNat = 0 by omega, jam_zero_right,
            jam_mul_two_pow_of_le _ (Nat.le_refl _), Nat.sub_self, Nat.pow_zero, Nat.mul_one]
        · rw [← hC, Nat.zero_mul, jam_zero_left]
      · simp only [hp0, ne_eq, not_false_eq_true, ↓reduceIte] at hP
        simp only [hc0, ne_eq, not_false_eq_true, ↓reduceIte] at hC
        by_cases hgt : ep > ec
        · simp only [hp0, hc0, hgt, ↓reduceIte] at hE
          have h1 : (ep - m).toNat = (ep - ec).toNat := by omega
          have h2 : (ec - m).toNat = 0 := by omega
          rw [h1, h2, Nat.pow_zero, Nat.mul_one]
          refine ⟨(ep - ec).toNat, by omega, ?_, ?_, Or.inl (mul_two_pow_mod hpe _),
            fun _ => Or.inl ⟨two_pow_le_mul (hp61 hp0) _, hc62⟩⟩
          · rw [← hP, fmaShiftJam_eq h64p, ← hE, show (ep - ep).toNat = 0 by omega, jam_zero_right,
              jam_mul_two_pow_of_le _ (Nat.le_refl _), Nat.sub_self, Nat.pow_zero, Nat.mul_one]
          · rw [← hC, fmaShiftJam_eq h64c, ← hE]
        · simp only [hp0, hc0, hgt, ↓reduceIte] at hE
          have h1 : (ec - m).toNat = (ec - ep).toNat := by omega
          have h2 : (ep - m).toNat = 0 := by omega
          rw [h1, h2, Nat.pow_zero, Nat.mul_one]
          refine ⟨(ec - ep).toNat, by omega, ?_, ?_, Or.inr (mul_two_pow_mod hce _),
            fun _ => Or.inr ⟨two_pow_le_mul (hc61 hc0) _, hp62⟩⟩
          · rw [← hP, fmaShiftJam_eq h64p, ← hE]
          · rw [← hC, fmaShiftJam_eq h64c, ← hE, show (ec - ec).toNat = 0 by omega, jam_zero_right,
              jam_mul_two_pow_of_le _ (Nat.le_refl _), Nat.sub_self, Nat.pow_zero, Nat.mul_one]
  rw [hP', hC'] at hlt63 ⊢
  rw [fmaSignedSum_jam rm np nc m hab hx] at hlt63 ⊢
  dsimp only at hlt63 ⊢
  obtain ⟨hexp, hform⟩ :=
    Exact.add_same_exp_spec rm np nc (Xp * 2 ^ (ep - m).toNat) (Xc * 2 ^ (ec - m).toNat) m
  have hcond := sum_roundOdd_cond (mul_two_pow_mod_two hpe _) (mul_two_pow_mod_two hce _) hbig hform
  generalize Exact.add rm ⟨np, Xp * 2 ^ (ep - m).toNat, m⟩ ⟨nc, Xc * 2 ^ (ec - m).toNat, m⟩ = X
    at hx hexp hcond hlt63 ⊢
  refine ⟨fun h => hx (jam_eq_zero_iff.1 h), hlt63, ?_⟩
  rw [hEd, Exact.roundOdd_jam (by decide) X.neg d m hx hcond, ← hexp]

/-- An IEEE encoding is determined by the number its fields denote (`finiteValue` reads every
encoding, NaNs and infinities included, as a number). -/
theorem Format.IsIeee.eq_of_finiteValue_eq {f : Format} (hf : f.IsIeee) {u v : BitVec f.width}
    (h : f.finiteValue u = f.finiteValue v) : u = v := by
  have hH := Nat.two_pow_pos f.manBits
  have hdec : ∀ x : BitVec f.width, x.toNat =
      (if f.neg x then 2 ^ (f.expBits + f.manBits) else 0) +
        (f.expField x * 2 ^ f.manBits + f.fracField x) := by
    intro x
    have hx : x.toNat < 2 ^ (f.expBits + f.manBits) * 2 := by
      have hw : 2 ^ f.width = 2 ^ (f.expBits + f.manBits) * 2 := by rw [hf.width_eq, Nat.pow_succ]
      have := x.isLt; omega
    have hm : f.expField x * 2 ^ f.manBits + f.fracField x = f.mag x := by
      have hfr : f.fracField x = f.mag x % 2 ^ f.manBits := by
        unfold Format.fracField Format.mag
        rw [Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (Nat.le_add_left _ _))]
      unfold Format.expField; rw [hfr, Nat.mul_comm]; exact Nat.div_add_mod _ _
    rw [hm]
    unfold Format.mag Format.neg
    rw [hf.signed, Bool.true_and]
    by_cases hs : 2 ^ (f.expBits + f.manBits) ≤ x.toNat
    · simp only [hs, decide_true, ↓reduceIte]
      rw [Nat.mod_eq_sub_mod hs, Nat.mod_eq_of_lt (by omega)]; omega
    · simp only [hs, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      rw [Nat.mod_eq_of_lt (by omega)]
  have hfin : ∀ x : BitVec f.width, f.finiteValue x =
      if f.expField x = 0 then ⟨f.neg x, f.fracField x, f.emin - f.manBits⟩
      else ⟨f.neg x, 2 ^ f.manBits + f.fracField x, (f.expField x : Int) - f.bias - f.manBits⟩ := by
    intro x
    unfold Format.finiteValue Format.hidden
    simp only [hf.subnormals, Bool.true_and, decide_eq_true_eq]
  have hfu : f.fracField u < 2 ^ f.manBits := Nat.mod_lt _ hH
  have hfv : f.fracField v < 2 ^ f.manBits := Nat.mod_lt _ hH
  rw [hfin, hfin] at h
  apply BitVec.eq_of_toNat_eq
  rw [hdec u, hdec v]
  split at h <;> split at h <;> simp only [Exact.mk.injEq] at h
  · rw [h.1, h.2.1, ‹f.expField u = 0›, ‹f.expField v = 0›]
  · omega
  · omega
  · have he : f.expField u = f.expField v := by omega
    rw [h.1, he, show f.fracField u = f.fracField v by omega]

theorem Format.finiteValue_sig_lt (f : Format) (x : BitVec f.width) :
    (f.finiteValue x).sig < 2 ^ (f.manBits + 1) := by
  have hfr : f.fracField x < 2 ^ f.manBits := Nat.mod_lt _ (Nat.two_pow_pos _)
  unfold Format.finiteValue Format.hidden
  dsimp only
  rw [Nat.pow_succ]
  split <;> dsimp only <;> omega

theorem Format.finiteValue_neg (f : Format) (x : BitVec f.width) :
    (f.finiteValue x).neg = f.neg x := by
  unfold Format.finiteValue; dsimp only; split <;> rfl

theorem and_two_pow_ne_zero {x i : Nat} : x &&& 2 ^ i ≠ 0 ↔ x.testBit i = true := by
  constructor
  · intro h
    cases hb : x.testBit i
    · exfalso; apply h; apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
      by_cases hj : i = j
      · subst hj; simp [hb]
      · simp [hj]
    · rfl
  · intro hb h0
    have := congrArg (fun y => y.testBit i) h0
    simp [Nat.testBit_and, hb] at this

/-- Upstream's carry test `sum & (1ULL << 62)` on a sum below `2^63`. -/
theorem carry_bit_iff {x : Nat} (h : x < 2 ^ 63) : x &&& (1 <<< 62) ≠ 0 ↔ 2 ^ 62 ≤ x := by
  rw [Nat.shiftLeft_eq, Nat.one_mul, and_two_pow_ne_zero, Nat.testBit_eq_decide_div_mod_eq,
    decide_eq_true_iff]
  have h2 : x / 2 ^ 62 < 2 := Nat.div_lt_of_lt_mul (by rw [← Nat.pow_succ]; exact h)
  have h1 : 1 ≤ x / 2 ^ 62 ↔ 2 ^ 62 ≤ x := by
    rw [Nat.le_div_iff_mul_le (Nat.two_pow_pos _), Nat.one_mul]
  constructor
  · intro h3; exact h1.1 (by omega)
  · intro h3; have := h1.2 h3; omega

/-- The tail of `fma_finite_round_odd` packs the 53-bit round to odd of a nonzero sum below
`2^63` whose leading bit lies in the binary64 normal range. -/
theorem fmaPackRoundOdd_eq {sum : Nat} (neg : Bool) (exponent : Int) (h0 : sum ≠ 0)
    (h63 : sum < 2 ^ 63) (hlo : -1021 ≤ exponent + bitLen sum)
    (hhi : exponent + bitLen sum ≤ 1024) :
    fmaPackRoundOdd sum neg exponent =
      (round .f64 {} (Exact.roundOdd 53 ⟨neg, sum, exponent⟩)).bits := by
  have h64 : sum < 2 ^ 64 := by omega
  obtain ⟨s1, e1, hs1, h1lt, h1ne, hro1⟩ : ∃ (s1 : Nat) (e1 : Int),
      (if sum &&& (1 <<< 62) ≠ 0 then (fmaShiftJam sum 1, exponent + 1) else (sum, exponent)) =
        (s1, e1) ∧ s1 < 2 ^ 62 ∧ s1 ≠ 0 ∧
      Exact.roundOdd 53 ⟨neg, s1, e1⟩ = Exact.roundOdd 53 ⟨neg, sum, exponent⟩ := by
    by_cases hc : 2 ^ 62 ≤ sum
    · refine ⟨jam sum 1, exponent + 1, ?_, ?_, ?_, ?_⟩
      · simp only [(carry_bit_iff h63).2 hc, ne_eq, not_false_eq_true, ↓reduceIte,
          fmaShiftJam_eq h64]
      · rw [jam_eq]
        have : sum / 2 ^ (1 + 1) < 2 ^ 61 :=
          Nat.div_lt_of_lt_mul (by rw [← Nat.pow_add]; exact h63)
        split <;> omega
      · rw [jam_eq]
        have : 2 ^ 60 ≤ sum / 2 ^ (1 + 1) :=
          (Nat.le_div_iff_mul_le (Nat.two_pow_pos _)).2 (by rw [← Nat.pow_add]; exact hc)
        split <;> omega
      · exact Exact.roundOdd_jam (p := 53) (by decide) neg 1 exponent h0
          (Or.inr (by have := lt_bitLen_iff.2 hc; omega))
    · refine ⟨sum, exponent, ?_, by omega, h0, rfl⟩
      have : ¬ (sum &&& (1 <<< 62) ≠ 0) := fun h => hc ((carry_bit_iff h63).1 h)
      simp only [this, ↓reduceIte]
  -- the top bit position is unchanged by the steps
  have hspec := Exact.roundOdd_spec (p := 53) (by decide) (x := ⟨neg, sum, exponent⟩) h0
  unfold fmaPackRoundOdd
  simp only [h0, ↓reduceIte]
  rw [hs1]
  dsimp only
  rw [fmaNormalize_eq h1ne]
  dsimp only
  have hb1 := (bitLen_le_iff _ _).2 h1lt
  have hp1 := bitLen_pos h1ne
  have hlen2 := bitLen_mul_two_pow h1ne (62 - bitLen s1)
  generalize hS2 : s1 * 2 ^ (62 - bitLen s1) = S2 at hlen2 ⊢
  generalize hE2 : e1 - ((62 - bitLen s1 : Nat) : Int) = E2
  have hS2lt : S2 < 2 ^ 64 := by
    have := lt_two_pow_bitLen S2; rw [hlen2, show bitLen s1 + (62 - bitLen s1) = 62 by omega] at this
    omega
  have hS2ne : S2 ≠ 0 := fun h => by rw [h] at hlen2; simp [bitLen] at hlen2; omega
  rw [fmaShiftJam_eq hS2lt]
  -- the 53-bit value
  have hro2 : Exact.roundOdd 53 ⟨neg, sum, exponent⟩ = ⟨neg, jam S2 9, E2 + 9⟩ := by
    rw [← hro1]
    have hr : (⟨neg, S2, E2⟩ : Exact) = (⟨neg, s1, e1⟩ : Exact).rescale E2 := by
      unfold Exact.rescale; dsimp only
      rw [← hS2, ← hE2, show (e1 - (e1 - ((62 - bitLen s1 : Nat) : Int))).toNat = 62 - bitLen s1 by
        omega]
    rw [← Exact.roundOdd_rescale (x := ⟨neg, s1, e1⟩) h1ne (show E2 ≤ e1 by omega), ← hr,
      Exact.roundOdd_of_lt' (x := ⟨neg, S2, E2⟩) hS2ne
        (by show E2 < E2 + (bitLen S2 : Int) - 53; omega)]
    show (⟨neg, jam S2 (E2 + (bitLen S2 : Int) - 53 - E2).toNat, E2 + (bitLen S2 : Int) - 53⟩ :
      Exact) = ⟨neg, jam S2 9, E2 + 9⟩
    rw [show (E2 + (bitLen S2 : Int) - 53 - E2).toNat = 9 by omega,
      show E2 + (bitLen S2 : Int) - 53 = E2 + 9 by omega]
  have hJ : bitLen (jam S2 9) = 53 := bitLen_jam (p := 53) (t := 9) (by omega) (by decide)
  have htop : E2 + 62 = exponent + bitLen sum := by
    have := hspec.2.2; rw [hro2] at this
    simp only [Exact.top, hJ] at this; omega
  rw [hro2]
  generalize jam S2 9 = J at hJ ⊢
  have hJne : J ≠ 0 := fun h => by rw [h] at hJ; simp [bitLen] at hJ
  have hJlo : 2 ^ 52 ≤ J := lt_bitLen_iff.1 (by omega)
  have hJhi : J < 2 ^ 53 := (bitLen_le_iff _ _).1 (by omega)
  have hf := Format.isIeee_f64
  apply hf.eq_of_finiteValue_eq
  -- the encoding of the right-hand side
  have hd := hf.decode_round_fits {} rfl (y := ⟨neg, J, E2 + 9⟩) hJne (by rw [hJ]; decide)
    (by simp only [Format.emin, Format.f64, Bool.cond_true]; omega)
    (by simp only [Exact.top, hJ, Format.expAllOnes, Format.f64]; omega)
  rw [Format.finiteValue_of_decode hd]
  have hmax : max ((⟨neg, J, E2 + 9⟩ : Exact).top - 1 - (Format.f64.manBits : Int))
      (Format.f64.emin - Format.f64.manBits) = E2 + 9 := by
    simp only [Exact.top, hJ, Format.emin, Format.f64, Bool.cond_true]; omega
  rw [hmax]
  -- the packed bits as an encoding
  have hEf : 1 ≤ E2 + 61 + 1023 ∧ E2 + 61 + 1023 < 2047 := by omega
  have hfr : J % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hmag : (E2 + 61 + 1023).toNat * 2 ^ 52 + J % 2 ^ 52 < 2 ^ 63 := by
    have : (E2 + 61 + 1023).toNat ≤ 2046 := by omega
    have := Nat.mul_le_mul_right (2 ^ 52) this
    omega
  have hpack : BitVec.ofNat 64 (neg.toNat <<< 63 ||| (E2 + 61 + 1023).toNat <<< 52 |||
      J &&& 0xfffffffffffff) =
      Format.f64.encode neg ((E2 + 61 + 1023).toNat * 2 ^ Format.f64.manBits + J % 2 ^ 52) := by
    unfold Format.encode
    show BitVec.ofNat 64 _ = BitVec.ofNat 64 ((if neg then 2 ^ 63 else 0) +
      ((E2 + 61 + 1023).toNat * 2 ^ 52 + J % 2 ^ 52) % 2 ^ 63)
    congr 1
    rw [Nat.mod_eq_of_lt hmag, show (0xfffffffffffff : Nat) = 2 ^ 52 - 1 by rfl,
      Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.or_assoc,
      Nat.mul_comm _ (2 ^ 52), ← Nat.two_pow_add_eq_or_of_lt hfr, Nat.mul_comm _ (2 ^ 63),
      ← Nat.two_pow_add_eq_or_of_lt (by rw [Nat.mul_comm]; exact hmag)]
    cases neg <;> simp <;> omega
  rw [hpack, Format.finiteValue_of_decode (hf.decode_encode neg (by
    show (E2 + 61 + 1023).toNat < 2 ^ 11 - 1; omega) hfr)]
  have hne : (E2 + 61 + 1023).toNat ≠ 0 := by omega
  have hrs : (⟨neg, J, E2 + 9⟩ : Exact).rescale (E2 + 9) = ⟨neg, J, E2 + 9⟩ := Exact.rescale_self _
  simp only [hne, ↓reduceIte, hrs]
  show (⟨neg, 2 ^ 52 + J % 2 ^ 52, ((E2 + 61 + 1023).toNat : Int) - 1023 - 52⟩ : Exact) =
    ⟨neg, J, E2 + 9⟩
  rw [show 2 ^ 52 + J % 2 ^ 52 = J by omega, show ((E2 + 61 + 1023).toNat : Int) - 1023 - 52 =
    E2 + 9 by omega]

/-! ### The two forms agree -/

/-- P37: upstream's integer `fma_finite_round_odd` returns the binary64 encoding of the exact
`a * b + c` rounded to odd at 53 bits, the form the Lean FMA models use, for every nonzero exact
result (an exact zero gives `+0` there; callers fix its sign).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:26-87 @ e74d2436 -/
theorem fmaFiniteRoundOdd_eq (rm : RoundingMode) (a b c : BitVec 32)
    (hx : (Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)).sig ≠ 0) :
    fmaFiniteRoundOdd a b c = (round .f64 {} (Exact.roundOdd 53 (Exact.fma rm
      (Format.f32.finiteValue a) (Format.f32.finiteValue b) (Format.f32.finiteValue c)))).bits := by
  have hra := Format.finiteValue_range .f32 a
  have hrb := Format.finiteValue_range .f32 b
  have hrc := Format.finiteValue_range .f32 c
  have hE : Format.f32.emin - Format.f32.manBits = -149 := by decide
  have hT : ((2 ^ Format.f32.expBits : Nat) : Int) - Format.f32.bias = 129 := by decide
  rw [hE, hT] at hra hrb hrc
  have hr := Exact.fma_range rm (L := -149) (U := 129) (by decide) (by decide) hra hrb hrc
  have hsa : (Format.f32.finiteValue a).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 a
  have hsb : (Format.f32.finiteValue b).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 b
  have hsc : (Format.f32.finiteValue c).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 c
  have hna : a.msb = (Format.f32.finiteValue a).neg := by
    rw [msb_eq_neg]; exact (Format.finiteValue_neg .f32 a).symm
  have hnb : b.msb = (Format.f32.finiteValue b).neg := by
    rw [msb_eq_neg]; exact (Format.finiteValue_neg .f32 b).symm
  have hnc : c.msb = (Format.f32.finiteValue c).neg := by
    rw [msb_eq_neg]; exact (Format.finiteValue_neg .f32 c).symm
  unfold fmaFiniteRoundOdd
  simp only [fmaDecode_eq, BitVec.msb_xor, hna, hnb, hnc]
  generalize Format.f32.finiteValue a = A at *
  generalize Format.f32.finiteValue b = B at *
  generalize Format.f32.finiteValue c = C at *
  obtain ⟨na, sa, ea⟩ := A
  obtain ⟨nb, sb, eb⟩ := B
  obtain ⟨nc, sc, ec⟩ := C
  dsimp only at *
  have hxor : (na ^^ nb) = (na != nb) := by cases na <;> cases nb <;> rfl
  rw [hxor]
  -- the normalized terms
  have hprod : sa * sb < 2 ^ 61 := by
    have := Nat.mul_le_mul (Nat.le_of_lt hsa) (Nat.le_of_lt hsb); omega
  obtain ⟨hp62, hpe, hp61, hpeq⟩ := fmaNormalize_spec (na != nb) (ea + eb) hprod
  obtain ⟨hc62, hce, hc61, hceq⟩ := fmaNormalize_spec nc ec (show sc < 2 ^ 61 by omega)
  generalize fmaNormalize (sa * sb) (ea + eb) = P at *
  generalize fmaNormalize sc ec = Q at *
  -- the exact sum of the normalized terms has the value of the exact sum
  have hequiv : (Exact.add rm ⟨na != nb, P.1, P.2⟩ ⟨nc, Q.1, Q.2⟩).Equiv
      (Exact.fma rm ⟨na, sa, ea⟩ ⟨nb, sb, eb⟩ ⟨nc, sc, ec⟩) := Exact.add_equiv rm hpeq hceq
  have hx' : (Exact.add rm ⟨na != nb, P.1, P.2⟩ ⟨nc, Q.1, Q.2⟩).sig ≠ 0 := by
    rwa [ne_eq, hequiv.sig_eq_zero]
  obtain ⟨h0, h63, hro⟩ := fmaAlignedSum_spec rm (na != nb) nc P.2 Q.2 hp62 hc62 hpe hce hp61 hc61 hx'
  rw [Exact.roundOdd_congr hequiv hx'] at hro
  generalize fmaAlignedSum (na != nb) nc P.1 P.2 Q.1 Q.2 = r at *
  -- the leading bit is in the binary64 normal range
  have hy := Exact.roundOdd_spec (p := 53) (by decide)
    (x := (⟨r.2.1, r.1, r.2.2⟩ : Exact)) h0
  have hxs := Exact.roundOdd_spec (p := 53) (by decide) hx
  rw [hro] at hy
  have htop : r.2.2 + bitLen r.1 = (Exact.fma rm ⟨na, sa, ea⟩ ⟨nb, sb, eb⟩ ⟨nc, sc, ec⟩).top := by
    have := hy.2.2; rw [hxs.2.2] at this; exact this.symm
  have hlt := Exact.exp_lt_top hx
  rw [fmaPackRoundOdd_eq r.2.1 r.2.2 h0 h63 (by omega) (by omega), hro]

/-- Sources with the same values give the same intermediate: the integer algorithm of binary32
bits whose values are those of narrower sources (FP16 widened by `f16_to_float`). -/
theorem fmaFiniteRoundOdd_eq_of_equiv (rm : RoundingMode) {a b c : BitVec 32} {x y z : Exact}
    (ha : (Format.f32.finiteValue a).Equiv x) (hb : (Format.f32.finiteValue b).Equiv y)
    (hc : (Format.f32.finiteValue c).Equiv z) (hs : (Exact.fma rm x y z).sig ≠ 0) :
    fmaFiniteRoundOdd a b c = (round .f64 {} (Exact.roundOdd 53 (Exact.fma rm x y z))).bits := by
  have hE : (Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)).Equiv (Exact.fma rm x y z) :=
    Exact.add_equiv rm (Exact.mul_equiv ha hb) hc
  have hx : (Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)).sig ≠ 0 := by rwa [ne_eq, hE.sig_eq_zero]
  rw [fmaFiniteRoundOdd_eq rm a b c hx, Exact.roundOdd_congr hE hx]

theorem Format.decode_of_isFinite {f : Format} {x : BitVec f.width} (h : f.isFinite x = true) :
    f.decode x = .finite (f.finiteValue x) := by
  unfold Format.isFinite at h
  unfold Format.decode
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at h
  simp [h.1, h.2]

/-- `f16_to_float` of a finite FP16 encoding (`Host.convert .f16 .f32`) keeps its value. -/
theorem finiteValue_convert_f16_f32 {h : BitVec 16} (hfin : Format.f16.isFinite h = true) :
    (Format.f32.finiteValue (Host.convert .f16 .f32 h)).Equiv (Format.f16.finiteValue h) := by
  unfold Host.convert
  rw [Format.decode_of_isFinite hfin]
  dsimp only
  unfold Host.roundRne
  have hr := Format.finiteValue_range .f16 h
  have hE : Format.f16.emin - Format.f16.manBits = -24 := by decide
  have hT : ((2 ^ Format.f16.expBits : Nat) : Int) - Format.f16.bias = 17 := by decide
  rw [hE, hT] at hr
  have hs : (Format.f16.finiteValue h).sig < 2 ^ 11 := Format.finiteValue_sig_lt .f16 h
  generalize Format.f16.finiteValue h = v at hr hs ⊢
  by_cases h0 : v.sig = 0
  · rw [Format.finiteValue_of_decode (Format.isIeee_f32.decode_round_zero {} h0)]
    exact Exact.equiv_of_zero rfl h0 rfl
  · have hl : bitLen v.sig ≤ 11 := (bitLen_le_iff _ _).2 hs
    rw [Format.finiteValue_of_decode (Format.isIeee_f32.decode_round_fits {} rfl h0
      (by show bitLen v.sig ≤ 24; omega)
      (by simp only [Format.emin, Format.f32, Bool.cond_true]; omega)
      (by simp only [Format.expAllOnes, Format.f32]; omega))]
    apply Exact.equiv_rescale
    simp only [Exact.top, Format.emin, Format.f32, Bool.cond_true]
    omega

/-! ## The residual step of the mixed BF16 FMA

`mixed_bf16_value` (Compatibility semantics) does not call the integer algorithm: it forms the
binary64 sum `s` of the exact product and the addend in the host's round to nearest, recovers the
residual `x - s` with TwoSum, and moves an even `s` one encoding step toward a nonzero residual.
At a fixed quantum this step is round to odd (`jam_of_near`); TwoSum exactness and the encoding
step are the premise `RjArith.Amdgpu.Fp.MixedBf16Compat.MixedBf16CompatRoundOdd`. -/

/-- The residual step at the significand level: when `m` is within one unit of `V / 2^t` (any
rounding of the sum to the quantum `2^t`, to nearest in particular), moving an even `m` one unit
toward a nonzero residual `V - m * 2^t` gives the sticky shift `jam V t`, round to odd at quantum
`2^t`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:149-152 @ e74d2436 -/
theorem jam_of_near {V m t : Nat} (h1 : V < (m + 1) * 2 ^ t) (h2 : m * 2 ^ t < V + 2 ^ t) :
    jam V t = if V = m * 2 ^ t then m
      else if m % 2 = 0 then (if m * 2 ^ t < V then m + 1 else m - 1) else m := by
  have hT := Nat.two_pow_pos t
  have hV := Nat.div_add_mod V (2 ^ t)
  have hr := Nat.mod_lt V hT
  generalize V / 2 ^ t = q at hV
  generalize V % 2 ^ t = r at hV hr
  subst hV
  have hq1 : q < m + 1 := (Nat.mul_lt_mul_left hT).1 (by rw [Nat.mul_comm (2 ^ t) (m + 1)]; omega)
  have hq2 : m < q + 2 := (Nat.mul_lt_mul_left hT).1 (by
    rw [Nat.mul_comm (2 ^ t) m, Nat.mul_add, Nat.mul_two]; omega)
  have hd : (2 ^ t * q + r) / 2 ^ t = q := by
    rw [Nat.add_comm, Nat.add_mul_div_left _ _ hT, Nat.div_eq_of_lt hr, Nat.zero_add]
  have hm : (2 ^ t * q + r) % 2 ^ t = r := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
  by_cases h0 : r = 0
  · subst h0
    have : m < q + 1 := (Nat.mul_lt_mul_left hT).1 (by
      rw [Nat.mul_comm (2 ^ t) m, Nat.mul_succ]; omega)
    have hqm : q = m := by omega
    subst hqm
    have he : 2 ^ t * q + 0 = q * 2 ^ t := by rw [Nat.add_zero, Nat.mul_comm]
    rw [jam_of_mod_eq_zero (by rw [hm]), hd]
    simp only [he, ↓reduceIte]
  · rw [jam_of_mod_ne_zero (by rw [hm]; exact h0), hd, or_one_eq]
    have hne : 2 ^ t * q + r ≠ m * 2 ^ t := by
      intro h
      have := congrArg (· % 2 ^ t) h
      simp only [hm, Nat.mul_mod_left] at this
      exact h0 this
    simp only [hne, ↓reduceIte]
    rcases (show q = m ∨ q + 1 = m by omega) with hqm | hqm
    · subst hqm
      have : q * 2 ^ t < 2 ^ t * q + r := by rw [Nat.mul_comm]; omega
      simp only [this, ↓reduceIte]
      split <;> omega
    · subst hqm
      have he : (q + 1) * 2 ^ t = 2 ^ t * q + 2 ^ t := by rw [Nat.succ_mul, Nat.mul_comm]
      have : ¬ (q + 1) * 2 ^ t < 2 ^ t * q + r := by omega
      simp only [this, ↓reduceIte]
      split <;> omega

end RjArith.Float
