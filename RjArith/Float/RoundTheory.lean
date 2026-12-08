-- SPDX-License-Identifier: MIT
import RjArith.Float.Round

/-!
# Rounding theory

General facts about `roundMag`, `round` and `Exact.roundOdd`, for the proofs of the fast paths
and of the round-to-odd intermediates:

- `roundMag` depends only on the value `sig * 2^exp` (`roundMag_scale`), so `round` depends only
  on the value and its sign (`Exact.Equiv`, `round_congr_equiv`); exact sums and products respect
  that equivalence (`Exact.add_equiv`, `Exact.mul_equiv`).
- Round to odd at `p` bits followed by rounding to a format of at most `p - 2` significant bits
  is the direct rounding, in every rounding mode, with the same flags, including the subnormal,
  underflow and overflow ranges of the narrow format (`round_roundOdd`).
-/
namespace RjArith.Float

/-! ## `bitLen` -/

theorem lt_two_pow_bitLen (n : Nat) : n < 2 ^ bitLen n := by
  unfold bitLen
  split
  · subst ‹n = 0›; decide
  · exact Nat.lt_log2_self

theorem two_pow_bitLen_le {n : Nat} (h : n ≠ 0) : 2 ^ (bitLen n - 1) ≤ n := by
  unfold bitLen
  simp only [h, ↓reduceIte, Nat.add_sub_cancel]
  exact Nat.log2_self_le h

theorem bitLen_le_iff {n b : Nat} : bitLen n ≤ b ↔ n < 2 ^ b := by
  unfold bitLen
  split
  · subst ‹n = 0›; simp [Nat.two_pow_pos]
  · rw [← Nat.log2_lt ‹_›]; omega

theorem lt_bitLen_iff {n b : Nat} : b < bitLen n ↔ 2 ^ b ≤ n := by
  rw [← Nat.not_le, bitLen_le_iff, Nat.not_lt]

theorem bitLen_eq_of {n b : Nat} (h1 : 2 ^ b ≤ n) (h2 : n < 2 ^ (b + 1)) : bitLen n = b + 1 := by
  have := lt_bitLen_iff.2 h1
  have := bitLen_le_iff.2 h2
  omega

theorem bitLen_pos {n : Nat} (h : n ≠ 0) : 0 < bitLen n := by
  unfold bitLen; simp [h]

theorem bitLen_eq_zero {n : Nat} : bitLen n = 0 ↔ n = 0 := by
  unfold bitLen; split <;> simp_all

theorem bitLen_mul_two_pow {n : Nat} (h : n ≠ 0) (k : Nat) : bitLen (n * 2 ^ k) = bitLen n + k := by
  have h1 := two_pow_bitLen_le h
  have h2 := lt_two_pow_bitLen n
  have hp := bitLen_pos h
  have e : bitLen n + k = (bitLen n - 1 + k) + 1 := by omega
  rw [e]
  apply bitLen_eq_of
  · rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ h1
  · rw [show bitLen n - 1 + k + 1 = bitLen n + k by omega, Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right h2 (Nat.two_pow_pos k)

/-! ## `roundsUp` -/

/-- `roundsUp` sees only whether the discarded part is zero and how it compares with the half
unit. -/
theorem roundsUp_congr (mode : RoundingMode) (neg : Bool) (kept : Nat) {r1 h1 r2 h2 : Nat}
    (hz : r1 = 0 ↔ r2 = 0) (hlt : h1 < r1 ↔ h2 < r2) (heq : r1 = h1 ↔ r2 = h2) :
    roundsUp mode neg kept r1 h1 = roundsUp mode neg kept r2 h2 := by
  have e1 : (r1 == h1) = (r2 == h2) := Bool.eq_iff_iff.2 (by simp [heq])
  have e2 : (r1 != 0) = (r2 != 0) := Bool.eq_iff_iff.2 (by simp [hz])
  have e3 : decide (r1 > h1) = decide (r2 > h2) := Bool.eq_iff_iff.2 (by simp [hlt])
  cases mode <;> simp only [roundsUp, e1, e2, e3]

theorem roundsUp_zero (mode : RoundingMode) (neg : Bool) (kept : Nat) {h : Nat} (hh : 0 < h) :
    roundsUp mode neg kept 0 h = false := by
  cases mode <;> simp [roundsUp] <;> omega

/-! ## `roundMag` -/

/-- Rounding a magnitude `sig` by `s ≥ 1` bits: the kept part, incremented per `roundsUp`, and
whether bits were discarded. -/
def roundShift (mode : RoundingMode) (neg : Bool) (sig s : Nat) : Nat × Bool :=
  (sig / 2 ^ s + (if roundsUp mode neg (sig / 2 ^ s) (sig % 2 ^ s) (2 ^ (s - 1)) then 1 else 0),
    sig % 2 ^ s != 0)

/-- Below the exponent `roundMag` is `roundShift` by `q - exp` bits (its shortcut for values below
half a unit gives the same result). -/
theorem roundMag_of_lt (mode : RoundingMode) (neg : Bool) (sig : Nat) {exp q : Int} (h : exp < q) :
    roundMag mode neg sig exp q = roundShift mode neg sig (q - exp).toNat := by
  unfold roundMag roundShift
  simp only [show ¬ q ≤ exp by omega, ↓reduceIte, Nat.shiftRight_eq_div_pow]
  split
  · rename_i hs
    have hb := lt_two_pow_bitLen sig
    have hlt : sig < 2 ^ ((q - exp).toNat - 1) :=
      Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by decide) (by omega))
    have hlt' : sig < 2 ^ (q - exp).toNat :=
      Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) (by omega))
    rw [Nat.div_eq_of_lt hlt', Nat.mod_eq_of_lt hlt',
      roundsUp_congr mode neg 0 (r2 := sig) (h2 := 2 ^ ((q - exp).toNat - 1)) Iff.rfl
        (by omega) (by omega)]
    simp
  · rfl

theorem roundMag_of_le (mode : RoundingMode) (neg : Bool) (sig : Nat) {exp q : Int} (h : q ≤ exp) :
    roundMag mode neg sig exp q = (sig * 2 ^ (exp - q).toNat, false) := by
  unfold roundMag
  simp [h, Nat.shiftLeft_eq]

/-- `roundShift` of a value scaled by `2^k`, by `k` more bits. -/
theorem roundShift_scale (mode : RoundingMode) (neg : Bool) (sig s k : Nat) (hs : 1 ≤ s) :
    roundShift mode neg (sig * 2 ^ k) (s + k) = roundShift mode neg sig s := by
  unfold roundShift
  have hk := Nat.two_pow_pos k
  have hk0 : 2 ^ k ≠ 0 := Nat.pos_iff_ne_zero.mp hk
  have hdiv : sig * 2 ^ k / 2 ^ (s + k) = sig / 2 ^ s := by
    rw [Nat.pow_add, Nat.mul_div_mul_right _ _ hk]
  have hmod : sig * 2 ^ k % 2 ^ (s + k) = sig % 2 ^ s * 2 ^ k := by
    rw [Nat.pow_add, Nat.mul_mod_mul_right]
  have hhalf : 2 ^ (s + k - 1) = 2 ^ (s - 1) * 2 ^ k := by
    rw [← Nat.pow_add]; congr 1; omega
  rw [hdiv, hmod, hhalf]
  rw [roundsUp_congr mode neg (sig / 2 ^ s) (r2 := sig % 2 ^ s) (h2 := 2 ^ (s - 1))
    (by simp [Nat.mul_eq_zero])
    (Nat.mul_lt_mul_right hk)
    ⟨Nat.eq_of_mul_eq_mul_right hk, fun h => by rw [h]⟩]
  have e : (sig % 2 ^ s * 2 ^ k != 0) = (sig % 2 ^ s != 0) := by
    apply Bool.eq_iff_iff.2; simp only [bne_iff_ne, ne_eq, Nat.mul_eq_zero, hk0, or_false]
  rw [e]

/-- `roundMag` depends only on the value `sig * 2^exp`. -/
theorem roundMag_scale (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) (k : Nat) :
    roundMag mode neg (sig * 2 ^ k) (exp - k) q = roundMag mode neg sig exp q := by
  by_cases h1 : q ≤ exp - k
  · rw [roundMag_of_le _ _ _ h1, roundMag_of_le _ _ _ (by omega), Nat.mul_assoc, ← Nat.pow_add]
    congr 3; omega
  · by_cases h2 : q ≤ exp
    · rw [roundMag_of_lt _ _ _ (by omega), roundMag_of_le _ _ _ h2]
      unfold roundShift
      have e : sig * 2 ^ k = sig * 2 ^ (exp - q).toNat * 2 ^ (q - (exp - k)).toNat := by
        rw [Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
      have hp := Nat.two_pow_pos (q - (exp - ↑k)).toNat
      rw [e, Nat.mul_div_cancel _ hp, Nat.mul_mod_left,
        roundsUp_zero _ _ _ (Nat.two_pow_pos _)]
      simp
    · rw [roundMag_of_lt _ _ _ (by omega), roundMag_of_lt _ _ _ (by omega),
        show (q - (exp - k)).toNat = (q - exp).toNat + k by omega]
      exact roundShift_scale _ _ _ _ _ (by omega)

/-! ## Representations of one value -/

namespace Exact

/-- `x` represented at exponent `E` (meant for `E ≤ x.exp`): the same sign, significand
`x.sig * 2^(x.exp - E)`. A zero gives the zero of its sign at any exponent. -/
def rescale (x : Exact) (E : Int) : Exact := ⟨x.neg, x.sig * 2 ^ (x.exp - E).toNat, E⟩

theorem rescale_rescale (x : Exact) {E E' : Int} (h1 : E' ≤ E) (h2 : E ≤ x.exp) :
    (x.rescale E).rescale E' = x.rescale E' := by
  simp only [rescale, Nat.mul_assoc, ← Nat.pow_add, Exact.mk.injEq, true_and, and_true]
  congr 2; omega

theorem rescale_self (x : Exact) : x.rescale x.exp = x := by simp [rescale]

theorem rescale_sig_eq_zero (x : Exact) (E : Int) : (x.rescale E).sig = 0 ↔ x.sig = 0 := by
  simp [rescale, Nat.mul_eq_zero]

theorem top_rescale {x : Exact} {E : Int} (hx : x.sig ≠ 0) (hE : E ≤ x.exp) :
    (x.rescale E).top = x.top := by
  simp only [top, rescale, bitLen_mul_two_pow hx]; omega

theorem roundMag_rescale (mode : RoundingMode) (neg : Bool) {x : Exact} {E : Int} (hE : E ≤ x.exp)
    (q : Int) :
    roundMag mode neg (x.rescale E).sig (x.rescale E).exp q = roundMag mode neg x.sig x.exp q := by
  have h := roundMag_scale mode neg x.sig x.exp q (x.exp - E).toNat
  rwa [show x.exp - ((x.exp - E).toNat : Int) = E by omega] at h

/-- `x` and `y` have the same value and sign: equal representations at a common exponent. -/
def Equiv (x y : Exact) : Prop := ∃ E, E ≤ x.exp ∧ E ≤ y.exp ∧ x.rescale E = y.rescale E

theorem Equiv.refl (x : Exact) : Equiv x x := ⟨x.exp, Int.le_refl _, Int.le_refl _, rfl⟩

theorem Equiv.symm {x y : Exact} (h : Equiv x y) : Equiv y x := by
  obtain ⟨E, h1, h2, h3⟩ := h
  exact ⟨E, h2, h1, h3.symm⟩

theorem Equiv.rescale_eq {x y : Exact} (h : Equiv x y) {E : Int} (hx : E ≤ x.exp) (hy : E ≤ y.exp) :
    x.rescale E = y.rescale E := by
  obtain ⟨F, h1, h2, h3⟩ := h
  by_cases hEF : E ≤ F
  · rw [← rescale_rescale x hEF h1, ← rescale_rescale y hEF h2, h3]
  · have e1 : (x.rescale F).neg = (y.rescale F).neg := by rw [h3]
    have e2 : (x.rescale F).sig = (y.rescale F).sig := by rw [h3]
    simp only [rescale] at e1 e2
    simp only [rescale, Exact.mk.injEq, e1, true_and, and_true]
    -- x.sig * 2^(x.exp - F) = y.sig * 2^(y.exp - F), with F < E: divide by 2^(E - F).
    have hx' : (x.exp - F).toNat = (x.exp - E).toNat + (E - F).toNat := by omega
    have hy' : (y.exp - F).toNat = (y.exp - E).toNat + (E - F).toNat := by omega
    rw [hx', hy', Nat.pow_add, Nat.pow_add, ← Nat.mul_assoc, ← Nat.mul_assoc] at e2
    exact Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos _) e2

theorem Equiv.trans {x y z : Exact} (h1 : Equiv x y) (h2 : Equiv y z) : Equiv x z := by
  have ⟨E, hx, hy, _⟩ := h1
  have ⟨F, hy', hz, _⟩ := h2
  refine ⟨min E F, by omega, by omega, ?_⟩
  rw [h1.rescale_eq (by omega) (by omega), h2.rescale_eq (by omega) (by omega)]

theorem equiv_rescale (x : Exact) {E : Int} (hE : E ≤ x.exp) : Equiv (x.rescale E) x :=
  ⟨E, Int.le_refl _, hE, rescale_rescale x (Int.le_refl _) hE⟩

theorem equiv_of_zero {x y : Exact} (hx : x.sig = 0) (hy : y.sig = 0) (hn : x.neg = y.neg) :
    Equiv x y :=
  ⟨min x.exp y.exp, Int.min_le_left _ _, Int.min_le_right _ _, by simp [rescale, hx, hy, hn]⟩

theorem Equiv.neg_eq {x y : Exact} (h : Equiv x y) : x.neg = y.neg := by
  obtain ⟨E, _, _, h⟩ := h
  have := congrArg Exact.neg h
  simpa [rescale] using this

theorem Equiv.sig_eq_zero {x y : Exact} (h : Equiv x y) : x.sig = 0 ↔ y.sig = 0 := by
  obtain ⟨E, _, _, h⟩ := h
  rw [← rescale_sig_eq_zero x E, ← rescale_sig_eq_zero y E, h]

end Exact

/-! ## `round` depends only on the value and its sign -/

/-- `roundSigned` agrees on `x` and `y` when they share the sign, the zero test, the leading bit
and every rounding at or below the format's precision. -/
theorem roundSigned_congr (f : Format) (o : RoundOpts) {x y : Exact} (hneg : y.neg = x.neg)
    (hz : y.sig = 0 ↔ x.sig = 0) (htop : x.sig ≠ 0 → y.top = x.top)
    (hm : x.sig ≠ 0 → ∀ mode q, x.top - 1 - f.manBits ≤ q →
      roundMag mode x.neg y.sig y.exp q = roundMag mode x.neg x.sig x.exp q) :
    roundSigned f o y = roundSigned f o x := by
  by_cases hx : x.sig = 0
  · have hy : y.sig = 0 := hz.2 hx
    unfold roundSigned
    simp [hx, hy, hneg]
  · have hy : y.sig ≠ 0 := fun h => hx (hz.1 h)
    unfold roundSigned
    simp only [hx, hy, ↓reduceIte, hneg, htop hx]
    rw [hm hx _ _ (Int.le_refl _)]
    by_cases hs : f.subnormals = true
    · simp only [hs, ↓reduceIte]
      rw [hm hx _ _ (Int.le_max_left _ _)]
    · simp only [hs, ↓reduceIte, Bool.false_eq_true]
      rw [hm hx _ _ (Int.le_refl _)]

/-- `round` agrees on `x` and `y` under the conditions of `roundSigned_congr`, for both signs. -/
theorem round_congr (f : Format) (o : RoundOpts) {x y : Exact} (hneg : y.neg = x.neg)
    (hz : y.sig = 0 ↔ x.sig = 0) (htop : x.sig ≠ 0 → y.top = x.top)
    (hm : x.sig ≠ 0 → ∀ mode neg q, x.top - 1 - f.manBits ≤ q →
      roundMag mode neg y.sig y.exp q = roundMag mode neg x.sig x.exp q) :
    round f o y = round f o x := by
  have h1 := roundSigned_congr f o hneg hz htop (fun h mode q hq => hm h mode x.neg q hq)
  have h2 : roundSigned f o y.abs = roundSigned f o x.abs :=
    roundSigned_congr f o (x := x.abs) (y := y.abs) rfl hz htop
      (fun h mode q hq => hm h mode false q hq)
  unfold round
  rw [hneg, h1, h2]
  simp only [hz]

theorem round_rescale (f : Format) (o : RoundOpts) {x : Exact} {E : Int} (hE : E ≤ x.exp) :
    round f o (x.rescale E) = round f o x :=
  round_congr f o rfl (Exact.rescale_sig_eq_zero x E) (fun h => Exact.top_rescale h hE)
    (fun _ mode neg q _ => Exact.roundMag_rescale mode neg hE q)

/-- `round` depends only on the value and its sign. -/
theorem round_congr_equiv (f : Format) (o : RoundOpts) {x y : Exact} (h : x.Equiv y) :
    round f o x = round f o y := by
  obtain ⟨E, hx, hy, he⟩ := h
  rw [← round_rescale f o hx, ← round_rescale f o hy, he]

/-! ## Round to odd -/

theorem or_one_eq (n : Nat) : n ||| 1 = 2 * (n / 2) + 1 := by
  have hn : n = 2 ^ 1 * (n / 2) ||| n % 2 := by
    rw [← Nat.two_pow_add_eq_or_of_lt (Nat.mod_lt _ (by decide))]; omega
  have hb : n % 2 ||| 1 = 1 := by
    rcases Nat.mod_two_eq_zero_or_one n with h | h <;> rw [h] <;> rfl
  conv => lhs; rw [hn]
  rw [Nat.or_assoc, hb, ← Nat.two_pow_add_eq_or_of_lt (by decide : 1 < 2 ^ 1)]

theorem bit_lt_two_pow (b : Bool) {u : Nat} (hu : 1 ≤ u) : (if b then 1 else 0) < 2 ^ u := by
  have : 2 ≤ 2 ^ u := by
    have := Nat.pow_le_pow_right (n := 2) (by decide) hu; simpa using this
  split <;> omega

/-- Setting a sticky bit does not change the bits from position `u ≥ 1` up. -/
theorem jam_div (K u : Nat) (b : Bool) (hu : 1 ≤ u) :
    (K ||| (if b then 1 else 0)) / 2 ^ u = K / 2 ^ u := by
  rw [Nat.or_div_two_pow, Nat.div_eq_of_lt (bit_lt_two_pow b hu), Nat.or_zero]

/-- The low `u ≥ 1` bits of a value with a sticky bit set: the low bit is set when it was or when
`b` is. -/
theorem jam_mod (K u : Nat) (b : Bool) (hu : 1 ≤ u) :
    (K ||| (if b then 1 else 0)) % 2 ^ u =
      K % 2 ^ u - K % 2 ^ u % 2 + (if b = true ∨ K % 2 ^ u % 2 = 1 then 1 else 0) := by
  rw [Nat.or_mod_two_pow, Nat.mod_eq_of_lt (bit_lt_two_pow b hu)]
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, Nat.or_zero, false_or]
    split <;> omega
  · simp only [↓reduceIte, or_one_eq, true_or]
    omega

/-- Comparing `r + T * R` (`r < T`) with a multiple `T * H`: lexicographic on `(R, r)`. -/
theorem lex_lt {T r R H : Nat} (hr : r < T) : T * H < r + T * R ↔ H < R ∨ (H = R ∧ 0 < r) := by
  rcases Nat.lt_trichotomy R H with h | h | h
  · have : T * (R + 1) ≤ T * H := Nat.mul_le_mul_left _ h
    rw [Nat.mul_succ] at this; omega
  · subst h; omega
  · have : T * (H + 1) ≤ T * R := Nat.mul_le_mul_left _ h
    rw [Nat.mul_succ] at this; omega

theorem lex_eq {T r R H : Nat} (hr : r < T) : r + T * R = T * H ↔ R = H ∧ r = 0 := by
  rcases Nat.lt_trichotomy R H with h | h | h
  · have : T * (R + 1) ≤ T * H := Nat.mul_le_mul_left _ h
    rw [Nat.mul_succ] at this; omega
  · subst h; omega
  · have : T * (H + 1) ≤ T * R := Nat.mul_le_mul_left _ h
    rw [Nat.mul_succ] at this; omega

/-- The round-to-odd step: truncating `t` bits and keeping a sticky last bit, then rounding by
`u ≥ 2` more bits, is rounding by `u + t` bits, in every mode, with the same inexact flag. -/
theorem roundShift_jam (mode : RoundingMode) (neg : Bool) (sig t u : Nat) (hu : 2 ≤ u) :
    roundShift mode neg (sig / 2 ^ t ||| (if (sig % 2 ^ t != 0) = true then 1 else 0)) u =
      roundShift mode neg sig (u + t) := by
  unfold roundShift
  have hT := Nat.two_pow_pos t
  have hdiv : sig / 2 ^ (u + t) = sig / 2 ^ t / 2 ^ u := by
    rw [Nat.div_div_eq_div_mul, ← Nat.pow_add, Nat.add_comm]
  have hmod : sig % 2 ^ (u + t) = sig % 2 ^ t + 2 ^ t * (sig / 2 ^ t % 2 ^ u) := by
    rw [Nat.add_comm u t, Nat.pow_add]; exact Nat.mod_mul
  have hhalf : 2 ^ (u + t - 1) = 2 ^ t * 2 ^ (u - 1) := by
    rw [← Nat.pow_add]; congr 1; omega
  have hH : 2 ^ u = 2 * 2 ^ (u - 1) := by
    rw [← Nat.pow_succ']; congr 1; omega
  have hHe : 2 ^ (u - 1) = 2 * 2 ^ (u - 2) := by
    rw [← Nat.pow_succ']; congr 1; omega
  rw [jam_div _ _ _ (by omega), jam_mod _ _ _ (by omega), hdiv, hmod, hhalf]
  have hR : sig / 2 ^ t % 2 ^ u < 2 ^ u := Nat.mod_lt _ (Nat.two_pow_pos u)
  have hr : sig % 2 ^ t < 2 ^ t := Nat.mod_lt _ hT
  generalize sig / 2 ^ t % 2 ^ u = R at hR ⊢
  generalize sig % 2 ^ t = r at hr ⊢
  generalize 2 ^ (u - 1) = H at hH hHe ⊢
  generalize 2 ^ u = U at hH hR
  generalize 2 ^ t = T at hT hr ⊢
  have hz : (R - R % 2 + (if (r != 0) = true ∨ R % 2 = 1 then 1 else 0) = 0) ↔ r + T * R = 0 := by
    have := lex_eq (H := 0) (R := R) hr
    rw [Nat.mul_zero] at this
    rw [this]
    simp only [bne_iff_ne, ne_eq]
    split <;> omega
  have hlt : H < R - R % 2 + (if (r != 0) = true ∨ R % 2 = 1 then 1 else 0) ↔
      T * H < r + T * R := by
    rw [lex_lt hr]
    simp only [bne_iff_ne, ne_eq]
    split <;> omega
  have heq : R - R % 2 + (if (r != 0) = true ∨ R % 2 = 1 then 1 else 0) = H ↔
      r + T * R = T * H := by
    rw [lex_eq hr]
    simp only [bne_iff_ne, ne_eq]
    split <;> omega
  rw [roundsUp_congr mode neg _ hz hlt heq]
  have hz2 := hz
  simp only [bne_iff_ne, ne_eq] at hz2
  have hb : (R - R % 2 + (if (r != 0) = true ∨ R % 2 = 1 then 1 else 0) != 0) =
      (r + T * R != 0) := Bool.eq_iff_iff.2 (by simp only [bne_iff_ne, ne_eq]; exact not_congr hz2)
  rw [hb]

/-- Truncating `t` bits of a `p + t`-bit significand (`p ≥ 1`) and setting a sticky bit leaves
`p` bits. -/
theorem bitLen_jam {sig p t : Nat} (hlen : bitLen sig = p + t) (hp : 1 ≤ p) :
    bitLen (sig / 2 ^ t ||| (if (sig % 2 ^ t != 0) = true then 1 else 0)) = p := by
  have hsig := lt_two_pow_bitLen sig
  have hx : sig ≠ 0 := fun h => by rw [h] at hlen; simp [bitLen] at hlen; omega
  have hsig' := two_pow_bitLen_le hx
  rw [hlen] at hsig hsig'
  have hT := Nat.two_pow_pos t
  have hK1 : sig / 2 ^ t < 2 ^ p := by
    apply Nat.div_lt_of_lt_mul; rw [← Nat.pow_add, Nat.add_comm]; exact hsig
  have hK2 : 2 ^ (p - 1) ≤ sig / 2 ^ t := by
    rw [Nat.le_div_iff_mul_le hT, ← Nat.pow_add]
    exact Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega)) hsig'
  have hp2 : 2 ^ p = 2 * 2 ^ (p - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  have hM : 2 ^ (p - 1) ≤ sig / 2 ^ t ||| (if (sig % 2 ^ t != 0) = true then 1 else 0) ∧
      sig / 2 ^ t ||| (if (sig % 2 ^ t != 0) = true then 1 else 0) < 2 ^ (p - 1 + 1) := by
    rw [show p - 1 + 1 = p by omega]
    split
    · rw [or_one_eq]; omega
    · rw [Nat.or_zero]; omega
  rw [bitLen_eq_of hM.1 hM.2]; omega

namespace Exact

theorem roundOdd_zero {p : Nat} {x : Exact} (hx : x.sig = 0) : x.roundOdd p = x := by
  simp [roundOdd, hx]

/-- Round to odd of a value with at most `p` significant bits is that value. -/
theorem roundOdd_of_le {p : Nat} {x : Exact} (hx : x.sig ≠ 0) (h : x.top - p ≤ x.exp) :
    x.roundOdd p = x.rescale (x.top - p) := by
  unfold roundOdd rescale
  simp only [hx, ↓reduceIte, roundMag_of_le _ _ _ h, Bool.false_eq_true, Nat.or_zero]

/-- Round to odd of a value with more than `p` significant bits: truncate, keep a sticky bit. -/
theorem roundOdd_of_lt {p : Nat} {x : Exact} (hx : x.sig ≠ 0) (h : x.exp < x.top - p) :
    x.roundOdd p = ⟨x.neg, x.sig / 2 ^ (x.top - p - x.exp).toNat |||
      (if (x.sig % 2 ^ (x.top - p - x.exp).toNat != 0) = true then 1 else 0), x.top - p⟩ := by
  unfold roundOdd
  simp only [hx, ↓reduceIte, roundMag_of_lt _ _ _ h, roundShift, roundsUp, Bool.false_eq_true,
    Nat.add_zero]

theorem roundOdd_neg (p : Nat) (x : Exact) : (x.roundOdd p).neg = x.neg := by
  unfold roundOdd; split <;> rfl

/-- A nonzero value rounded to odd at `p ≥ 1` bits has `p` significant bits at exponent
`top - p`, its sign and its leading-bit position. -/
theorem roundOdd_spec {p : Nat} (hp : 1 ≤ p) {x : Exact} (hx : x.sig ≠ 0) :
    (x.roundOdd p).exp = x.top - p ∧ bitLen (x.roundOdd p).sig = p ∧ (x.roundOdd p).top = x.top := by
  have h2 : (x.roundOdd p).exp = x.top - p ∧ bitLen (x.roundOdd p).sig = p := by
    by_cases hA : x.top - p ≤ x.exp
    · rw [roundOdd_of_le hx hA]
      simp only [rescale, bitLen_mul_two_pow hx, true_and]
      unfold top at *; omega
    · rw [roundOdd_of_lt hx (by omega)]
      refine ⟨rfl, bitLen_jam ?_ hp⟩
      unfold top at *; omega
  refine ⟨h2.1, h2.2, ?_⟩
  show (x.roundOdd p).exp + (bitLen (x.roundOdd p).sig : Int) = x.top
  rw [h2.1, h2.2]; omega

end Exact

/-- Round to odd at `p` bits, then rounding to a format of at most `p - 2` significant bits
(`f.manBits + 3 ≤ p`), is rounding directly: same encoding and same flags (inexact, underflow,
overflow), in every rounding mode (nearest even, nearest up, toward ±∞, toward zero) and for every
option (tininess rule, output flushing, overflow rule), through the narrow format's subnormal,
underflow and overflow ranges. The classical condition for round to odd is `p ≥ prec + 2`
(Boldo and Melquiond); the FP64 intermediate of the FMA kernels has `p = 53`, so it covers
binary32 (24 bits), binary16 and bfloat16. -/
theorem round_roundOdd (f : Format) (o : RoundOpts) {p : Nat} (hp : f.manBits + 3 ≤ p)
    (x : Exact) : round f o (x.roundOdd p) = round f o x := by
  by_cases hx : x.sig = 0
  · rw [Exact.roundOdd_zero hx]
  by_cases hA : x.top - p ≤ x.exp
  · rw [Exact.roundOdd_of_le hx hA, round_rescale f o hA]
  have hB : x.exp < x.top - p := by omega
  rw [Exact.roundOdd_of_lt hx hB]
  have hlen : bitLen x.sig = p + (x.top - p - x.exp).toNat := by unfold Exact.top at *; omega
  generalize ht : (x.top - p - x.exp).toNat = t at hlen ⊢
  have hMlen := bitLen_jam hlen (by omega)
  refine round_congr f o (x := x) rfl ?_ ?_ ?_
  · constructor
    · intro h; dsimp only at h; rw [h] at hMlen; simp [bitLen] at hMlen; omega
    · intro h; exact absurd h hx
  · intro _
    simp only [Exact.top, hMlen]; omega
  · intro _ mode neg q hq
    dsimp only
    rw [roundMag_of_lt _ _ _ (by omega), roundMag_of_lt _ _ _ (by omega),
      show (q - x.exp).toNat = (q - (x.top - p)).toNat + t by omega]
    exact roundShift_jam mode neg x.sig t _ (by omega)

/-! ## Exact sums and products of equivalent values -/

namespace Exact

theorem add_exp (rm : RoundingMode) (x y : Exact) : (add rm x y).exp = min x.exp y.exp := by
  unfold add align
  dsimp only
  split
  · rfl
  · split
    · rfl
    · split <;> rfl

theorem mul_exp (x y : Exact) : (mul x y).exp = x.exp + y.exp := rfl

/-- Representing both operands at a common lower exponent represents their exact sum there. -/
theorem add_rescale (rm : RoundingMode) (x y : Exact) {E : Int} (hx : E ≤ x.exp) (hy : E ≤ y.exp) :
    (add rm x y).rescale E = add rm (x.rescale E) (y.rescale E) := by
  have hP := Nat.two_pow_pos (min x.exp y.exp - E).toNat
  have ea : x.sig * 2 ^ (x.exp - E).toNat =
      x.sig <<< (x.exp - min x.exp y.exp).toNat * 2 ^ (min x.exp y.exp - E).toNat := by
    simp only [Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
  have eb : y.sig * 2 ^ (y.exp - E).toNat =
      y.sig <<< (y.exp - min x.exp y.exp).toNat * 2 ^ (min x.exp y.exp - E).toNat := by
    simp only [Nat.shiftLeft_eq, Nat.mul_assoc, ← Nat.pow_add]; congr 2; omega
  unfold add align
  simp only [rescale, Int.min_self, Int.sub_self, Int.toNat_zero, Nat.shiftLeft_zero]
  rw [ea, eb]
  generalize x.sig <<< (x.exp - min x.exp y.exp).toNat = a
  generalize y.sig <<< (y.exp - min x.exp y.exp).toNat = b
  have hlt1 : ∀ c d : Nat, c * 2 ^ (min x.exp y.exp - E).toNat < d * 2 ^ (min x.exp y.exp - E).toNat ↔
      c < d := fun c d => Nat.mul_lt_mul_right hP
  by_cases hs : (x.neg == y.neg) = true
  · simp only [hs, ↓reduceIte, Nat.add_mul]
  · simp only [hs, Bool.false_eq_true, ↓reduceIte, hlt1]
    split
    · simp only [Nat.sub_mul]
    · split
      · simp only [Nat.sub_mul]
      · simp only [Nat.zero_mul]

theorem mul_rescale (x y : Exact) {E F : Int} (hx : E ≤ x.exp) (hy : F ≤ y.exp) :
    (x.rescale E).mul (y.rescale F) = (x.mul y).rescale (E + F) := by
  simp only [mul, rescale, Exact.mk.injEq, true_and, and_true]
  rw [Nat.mul_mul_mul_comm, ← Nat.pow_add]
  congr 2; omega

/-- Exact sums of equivalent operands are equivalent. -/
theorem add_equiv (rm : RoundingMode) {x x' y y' : Exact} (hx : x.Equiv x') (hy : y.Equiv y') :
    (add rm x y).Equiv (add rm x' y') := by
  refine ⟨min (min x.exp y.exp) (min x'.exp y'.exp), ?_, ?_, ?_⟩
  · rw [add_exp]; omega
  · rw [add_exp]; omega
  · rw [add_rescale rm x y (by omega) (by omega), add_rescale rm x' y' (by omega) (by omega),
      hx.rescale_eq (by omega) (by omega), hy.rescale_eq (by omega) (by omega)]

/-- Exact products of equivalent operands are equivalent. -/
theorem mul_equiv {x x' y y' : Exact} (hx : x.Equiv x') (hy : y.Equiv y') :
    (mul x y).Equiv (mul x' y') := by
  refine ⟨min x.exp x'.exp + min y.exp y'.exp, ?_, ?_, ?_⟩
  · rw [mul_exp]; omega
  · rw [mul_exp]; omega
  · rw [← mul_rescale x y (by omega) (by omega), ← mul_rescale x' y' (by omega) (by omega),
      hx.rescale_eq (by omega) (by omega), hy.rescale_eq (by omega) (by omega)]

end Exact

/-! ## Exactly representable values in IEEE formats -/

theorem bitLen_mono {a b : Nat} (h : a ≤ b) : bitLen a ≤ bitLen b :=
  bitLen_le_iff.2 (Nat.lt_of_le_of_lt h (lt_two_pow_bitLen b))

namespace Format

/-- A signed IEEE format with subnormals and at least two exponent bits (binary16, binary32,
binary64, bfloat16). -/
structure IsIeee (f : Format) : Prop where
  signed : f.signed = true
  specials : f.specials = .ieee
  subnormals : f.subnormals = true
  expBits : 2 ≤ f.expBits

theorem isIeee_f16 : Format.f16.IsIeee := ⟨rfl, rfl, rfl, by decide⟩
theorem isIeee_bf16 : Format.bf16.IsIeee := ⟨rfl, rfl, rfl, by decide⟩
theorem isIeee_f32 : Format.f32.IsIeee := ⟨rfl, rfl, rfl, by decide⟩
theorem isIeee_f64 : Format.f64.IsIeee := ⟨rfl, rfl, rfl, by decide⟩

theorem IsIeee.width_eq {f : Format} (hf : f.IsIeee) : f.width = f.expBits + f.manBits + 1 := by
  simp only [width, signBits, hf.signed, Bool.cond_true]; omega

theorem IsIeee.expAllOnes_ge {f : Format} (hf : f.IsIeee) : 3 ≤ f.expAllOnes := by
  unfold expAllOnes
  have := Nat.pow_le_pow_right (n := 2) (by decide) hf.expBits
  simp only [Nat.reducePow] at this; omega

theorem finiteValue_of_decode {f : Format} {x : BitVec f.width} {v : Exact}
    (h : f.decode x = .finite v) : f.finiteValue x = v := by
  unfold decode at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; rfl

theorem toExact?_of_decode {f : Format} {x : BitVec f.width} {v : Exact}
    (h : f.decode x = .finite v) : f.toExact? x = some v := by
  unfold decode at h
  unfold toExact? isFinite
  split at h
  · cases h
  · split at h
    · cases h
    · cases h; simp_all

theorem isNaN_of_decode {f : Format} {x : BitVec f.width} {v : Exact}
    (h : f.decode x = .finite v) : f.isNaN x = false := by
  unfold decode at h
  split at h
  · cases h
  · simp_all

/-- Decoding the encoding with biased exponent field `e` (not all ones) and fraction `fr`. -/
theorem IsIeee.decode_encode {f : Format} (hf : f.IsIeee) (neg : Bool) {e fr : Nat}
    (he : e < f.expAllOnes) (hfr : fr < 2 ^ f.manBits) :
    f.decode (f.encode neg (e * 2 ^ f.manBits + fr)) =
      .finite (if e = 0 then ⟨neg, fr, f.emin - f.manBits⟩
        else ⟨neg, 2 ^ f.manBits + fr, (e : Int) - f.bias - f.manBits⟩) := by
  have hH := Nat.two_pow_pos f.manBits
  have hE : e + 1 ≤ 2 ^ f.expBits := by unfold expAllOnes at he; omega
  have hmag : e * 2 ^ f.manBits + fr < 2 ^ (f.expBits + f.manBits) := by
    rw [Nat.pow_add]
    have := Nat.mul_le_mul_right (2 ^ f.manBits) hE
    rw [Nat.succ_mul] at this; omega
  have hS : 2 ^ (f.expBits + f.manBits) = 2 ^ f.expBits * 2 ^ f.manBits := Nat.pow_add ..
  have htoNat : (f.encode neg (e * 2 ^ f.manBits + fr)).toNat =
      (if neg then 2 ^ (f.expBits + f.manBits) else 0) + (e * 2 ^ f.manBits + fr) := by
    unfold encode
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hmag]
    simp only [signMask, hf.signed, Bool.cond_true]
    apply Nat.mod_eq_of_lt
    rw [hf.width_eq, Nat.pow_succ]
    split <;> omega
  have hneg : f.neg (f.encode neg (e * 2 ^ f.manBits + fr)) = neg := by
    unfold Format.neg; rw [htoNat, hf.signed]; cases neg <;> simp <;> omega
  have hmagf : f.mag (f.encode neg (e * 2 ^ f.manBits + fr)) = e * 2 ^ f.manBits + fr := by
    unfold mag; rw [htoNat]
    split
    · rw [Nat.add_mod_left, Nat.mod_eq_of_lt hmag]
    · rw [Nat.zero_add, Nat.mod_eq_of_lt hmag]
  have hexp : f.expField (f.encode neg (e * 2 ^ f.manBits + fr)) = e := by
    unfold expField
    rw [hmagf, Nat.add_comm, Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt hfr, Nat.zero_add]
  have hfrac : f.fracField (f.encode neg (e * 2 ^ f.manBits + fr)) = fr := by
    unfold fracField; rw [htoNat, hS]
    split
    · rw [show 2 ^ f.expBits * 2 ^ f.manBits + (e * 2 ^ f.manBits + fr) =
          fr + (2 ^ f.expBits + e) * 2 ^ f.manBits by rw [Nat.add_mul]; omega,
        Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hfr]
    · rw [Nat.zero_add, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hfr]
  have hne : e ≠ f.expAllOnes := by omega
  unfold decode isNaN isInf finiteValue
  simp only [hf.specials, hexp, hfrac, hneg, hf.subnormals, hidden, Bool.true_and]
  by_cases h0 : e = 0
  · subst h0; simp [hne]
  · simp [h0, hne]

/-- The largest finite value of an IEEE format: all-ones significand below the all-ones exponent. -/
theorem IsIeee.maxFinite_eq {f : Format} (hf : f.IsIeee) :
    f.maxFinite = ⟨false, 2 ^ f.manBits + (2 ^ f.manBits - 1),
      ((f.expAllOnes - 1 : Nat) : Int) - f.bias - f.manBits⟩ := by
  have h3 := hf.expAllOnes_ge
  have hH := Nat.two_pow_pos f.manBits
  have hd := hf.decode_encode false (e := f.expAllOnes - 1) (fr := 2 ^ f.manBits - 1)
    (by omega) (by omega)
  have hm : (f.expAllOnes - 1) * 2 ^ f.manBits + (2 ^ f.manBits - 1) = f.maxFiniteMag := by
    unfold maxFiniteMag; rw [hf.specials]; dsimp only
    rw [Nat.sub_one_mul]
    have := Nat.le_mul_of_pos_left (2 ^ f.manBits) (show 0 < f.expAllOnes by omega)
    omega
  rw [hm] at hd
  simp only [show f.expAllOnes - 1 ≠ 0 by omega, ↓reduceIte] at hd
  exact finiteValue_of_decode hd

theorem cmpAbs_of_top_lt {x y : Exact} (hx : x.sig ≠ 0) (hy : y.sig ≠ 0) (h : x.top < y.top) :
    x.cmpAbs y = .lt := by
  unfold Exact.cmpAbs; simp [hx, hy, h]

theorem cmpAbs_ne_gt_of_exp_eq {x y : Exact} (hx : x.sig ≠ 0) (hy : y.sig ≠ 0) (he : x.exp = y.exp)
    (hs : x.sig ≤ y.sig) : x.cmpAbs y ≠ .gt := by
  have hb := bitLen_mono hs
  unfold Exact.cmpAbs Exact.align Exact.top
  simp only [hx, hy, ↓reduceIte, he, Int.min_self, Int.sub_self, Int.toNat_zero,
    Nat.shiftLeft_zero]
  split
  · simp
  · split
    · omega
    · exact Nat.compare_ne_gt.2 hs

/-- Rounding a value that fits an IEEE format (at most `manBits + 1` significant bits, not below
the subnormal quantum, below the overflow threshold) delivers that value: its encoding decodes to
the value at the delivered quantum. -/
theorem IsIeee.decode_round_fits {f : Format} (hf : f.IsIeee) (o : RoundOpts)
    (hfl : o.flushOutput = false) {y : Exact} (hy : y.sig ≠ 0)
    (hlen : bitLen y.sig ≤ f.manBits + 1) (hlo : f.emin - f.manBits ≤ y.exp)
    (hhi : y.top ≤ (f.expAllOnes : Int) - f.bias) :
    f.decode (round f o y).bits =
      .finite (y.rescale (max (y.top - 1 - f.manBits) (f.emin - f.manBits))) := by
  have htop : y.top = y.exp + bitLen y.sig := rfl
  have h3 := hf.expAllOnes_ge
  have hH := Nat.two_pow_pos f.manBits
  have hemin : f.emin = 1 - (f.bias : Int) := by simp [emin, hf.subnormals]
  -- The value with an unbounded exponent and the delivered value.
  have hqU : y.top - 1 - f.manBits ≤ y.exp := by omega
  have hqS : max (y.top - 1 - f.manBits) (f.emin - f.manBits) ≤ y.exp := by omega
  have hlenU : bitLen (y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat) = f.manBits + 1 := by
    rw [bitLen_mul_two_pow hy]; omega
  have hmU := lt_two_pow_bitLen (y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat)
  rw [hlenU] at hmU
  have hmU0 : y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat ≠ 0 := by
    simp [Nat.mul_eq_zero, hy]
  -- No overflow.
  have hov : (Exact.cmpAbs ⟨y.neg, y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat,
      y.top - 1 - f.manBits⟩ f.maxFinite == .gt) = false := by
    rw [hf.maxFinite_eq]
    have hmx : 2 ^ f.manBits + (2 ^ f.manBits - 1) ≠ 0 := by omega
    have hlenM : bitLen (2 ^ f.manBits + (2 ^ f.manBits - 1)) = f.manBits + 1 := by
      apply bitLen_eq_of <;> (try rw [Nat.pow_succ]) <;> omega
    by_cases hlt : y.top < (f.expAllOnes : Int) - f.bias
    · rw [cmpAbs_of_top_lt hmU0 hmx]
      · rfl
      · show (y.top - 1 - f.manBits) + (bitLen (y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat) : Int) <
          ((f.expAllOnes - 1 : Nat) : Int) - f.bias - f.manBits +
            (bitLen (2 ^ f.manBits + (2 ^ f.manBits - 1)) : Int)
        rw [hlenU, hlenM]; omega
    · have := cmpAbs_ne_gt_of_exp_eq (x := ⟨y.neg, y.sig * 2 ^ (y.exp - (y.top - 1 - f.manBits)).toNat,
          y.top - 1 - f.manBits⟩) (y := ⟨false, 2 ^ f.manBits + (2 ^ f.manBits - 1),
          ((f.expAllOnes - 1 : Nat) : Int) - f.bias - f.manBits⟩) hmU0 hmx (by dsimp only; omega)
        (by dsimp only; rw [Nat.pow_succ] at hmU; omega)
      revert this
      cases Exact.cmpAbs _ _ <;> simp
  unfold round
  simp only [hf.signed, Bool.true_or, ↓reduceIte]
  unfold roundSigned
  simp only [hy, ↓reduceIte, roundMag_of_le _ _ _ hqU, hov, Bool.false_eq_true, hf.subnormals,
    roundMag_of_le _ _ _ hqS, hfl, Bool.false_and, Bool.not_true]
  have hm0 : y.sig * 2 ^ (y.exp - max (y.top - 1 - f.manBits) (f.emin - f.manBits)).toNat ≠ 0 := by
    simp [Nat.mul_eq_zero, hy]
  simp only [hm0, ↓reduceIte, hidden, Exact.rescale]
  generalize hq : max (y.top - 1 - f.manBits) (f.emin - f.manBits) = q at *
  have hlenS : bitLen (y.sig * 2 ^ (y.exp - q).toNat) = (y.top - q).toNat := by
    rw [bitLen_mul_two_pow hy]; omega
  have hmS := lt_two_pow_bitLen (y.sig * 2 ^ (y.exp - q).toNat)
  have hmS' := two_pow_bitLen_le hm0
  rw [hlenS] at hmS hmS'
  generalize y.sig * 2 ^ (y.exp - q).toNat = m at *
  obtain ⟨k, hk⟩ : ∃ k : Nat, q + f.manBits + f.bias - 1 = (k : Int) :=
    ⟨(q + f.manBits + f.bias - 1).toNat, by omega⟩
  have he : ((q + f.manBits + f.bias - 1) * ((2 ^ f.manBits : Nat) : Int) + (m : Int)).toNat =
      k * 2 ^ f.manBits + m := by
    rw [hk, ← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast]
  rw [he]
  by_cases hn : f.emin - f.manBits ≤ y.top - 1 - f.manBits
  · -- Normal: biased exponent `k + 1 ≥ 1`, `m` has `manBits + 1` bits.
    have hb : (y.top - q).toNat - 1 = f.manBits := by omega
    rw [hb] at hmS'
    have e2 : k * 2 ^ f.manBits + m = (k + 1) * 2 ^ f.manBits + (m - 2 ^ f.manBits) := by
      rw [Nat.succ_mul]; omega
    have hb' : (y.top - q).toNat = f.manBits + 1 := by omega
    rw [hb', Nat.pow_succ] at hmS
    rw [e2, hf.decode_encode y.neg (by omega) (by omega)]
    simp only [Nat.add_one_ne_zero, ↓reduceIte, Value.finite.injEq, Exact.mk.injEq, true_and]
    constructor <;> omega
  · -- Subnormal: the exponent field is zero and `m < 2^manBits`.
    have hk0 : k = 0 := by omega
    subst hk0
    have hb : (y.top - q).toNat ≤ f.manBits := by omega
    have hm : m < 2 ^ f.manBits :=
      Nat.lt_of_lt_of_le hmS (Nat.pow_le_pow_right (by decide) hb)
    rw [hf.decode_encode y.neg (by omega) hm]
    simp only [↓reduceIte, Value.finite.injEq, Exact.mk.injEq, true_and]
    omega

/-- Rounding a zero delivers the zero of its sign. -/
theorem IsIeee.decode_round_zero {f : Format} (hf : f.IsIeee) (o : RoundOpts) {y : Exact}
    (hy : y.sig = 0) : f.decode (round f o y).bits = .finite ⟨y.neg, 0, f.emin - f.manBits⟩ := by
  unfold round roundSigned
  simp only [hf.signed, Bool.true_or, ↓reduceIte, hy, hf.subnormals]
  unfold zeroBits hasNegZero
  simp only [hf.signed, hf.specials, hf.subnormals, Bool.true_and, Bool.and_true]
  have := hf.decode_encode (y.neg && (Specials.ieee != .fnuz)) (e := 0) (fr := 0)
    (by have := hf.expAllOnes_ge; omega) (Nat.two_pow_pos _)
  simp only [Nat.zero_mul, Nat.add_zero, ↓reduceIte] at this
  rw [this]
  simp

end Format

/-! ## Round-to-odd FP64 intermediates -/

theorem bitLen_mul_le (m n : Nat) : bitLen (m * n) ≤ bitLen m + bitLen n := by
  apply bitLen_le_iff.2
  rw [Nat.pow_add]
  by_cases hn : n = 0
  · subst hn; simp [Nat.two_pow_pos]
  · exact Nat.mul_lt_mul_of_lt_of_le (lt_two_pow_bitLen m) (Nat.le_of_lt (lt_two_pow_bitLen n))
      (Nat.two_pow_pos _)

namespace Exact

theorem exp_le_top (x : Exact) : x.exp ≤ x.top := by unfold top; omega

theorem exp_lt_top {x : Exact} (hx : x.sig ≠ 0) : x.exp < x.top := by
  have := bitLen_pos hx; unfold top; omega

theorem top_mul_le (x y : Exact) : (x.mul y).top ≤ x.top + y.top := by
  have := bitLen_mul_le x.sig y.sig
  simp only [top, mul]; omega

theorem shiftLeft_lt_two_pow_top (x : Exact) {e : Int} (he : e ≤ x.exp) :
    x.sig <<< (x.exp - e).toNat < 2 ^ (x.top - e).toNat := by
  rw [Nat.shiftLeft_eq]
  by_cases h : x.sig = 0
  · simp [h, Nat.two_pow_pos]
  · rw [← bitLen_le_iff, bitLen_mul_two_pow h]; unfold top; omega

theorem top_add_le (rm : RoundingMode) (x y : Exact) :
    (add rm x y).top ≤ max x.top y.top + 1 := by
  have hx := x.shiftLeft_lt_two_pow_top (Int.min_le_left x.exp y.exp)
  have hy := y.shiftLeft_lt_two_pow_top (Int.min_le_right x.exp y.exp)
  have hm1 : 2 ^ (x.top - min x.exp y.exp).toNat ≤ 2 ^ (max x.top y.top - min x.exp y.exp).toNat :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have hm2 : 2 ^ (y.top - min x.exp y.exp).toNat ≤ 2 ^ (max x.top y.top - min x.exp y.exp).toNat :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have hs : 2 ^ ((max x.top y.top - min x.exp y.exp).toNat + 1) =
      2 * 2 ^ (max x.top y.top - min x.exp y.exp).toNat := by rw [Nat.pow_succ]; omega
  have hxe := x.exp_le_top
  have hye := y.exp_le_top
  unfold add align
  dsimp only
  generalize x.sig <<< (x.exp - min x.exp y.exp).toNat = A at hx ⊢
  generalize y.sig <<< (y.exp - min x.exp y.exp).toNat = B at hy ⊢
  have hbound : ∀ n, n ≤ A + B → min x.exp y.exp + (bitLen n : Int) ≤ max x.top y.top + 1 := by
    intro n hn
    have h1 : n < 2 ^ ((max x.top y.top - min x.exp y.exp).toNat + 1) := by rw [hs]; omega
    have := bitLen_le_iff.2 h1
    omega
  split
  · exact hbound (A + B) (Nat.le_refl _)
  · split
    · exact hbound (A - B) (by omega)
    · split
      · exact hbound (B - A) (by omega)
      · exact hbound 0 (by omega)

/-- Range of an exact FMA: exponents at least `2L` (with `L ≤ 0`) and leading bits at most `2U + 1`
(with `U ≥ 0`) for operands with exponents at least `L` and leading bits at most `U`. -/
theorem fma_range (rm : RoundingMode) {a b c : Exact} {L U : Int} (hL : L ≤ 0) (hU : 0 ≤ U)
    (ha : L ≤ a.exp ∧ a.top ≤ U) (hb : L ≤ b.exp ∧ b.top ≤ U) (hc : L ≤ c.exp ∧ c.top ≤ U) :
    2 * L ≤ (fma rm a b c).exp ∧ (fma rm a b c).top ≤ 2 * U + 1 := by
  unfold fma
  have h1 := top_mul_le a b
  have h2 := top_add_le rm (a.mul b) c
  rw [add_exp, mul_exp]
  omega

end Exact

/-- Rounding an FP64 round-to-odd intermediate (`x.roundOdd 53` encoded in binary64, within its
normal range) to any format of at most 50 significant bits (binary32, binary16, bfloat16) equals
rounding the exact value: the encoding is exact (`Format.IsIeee.decode_round_fits`) and
`round_roundOdd` applies. -/
theorem round_f64_roundOdd (f : Format) (o : RoundOpts) (hp : f.manBits + 3 ≤ 53) (x : Exact)
    (hlo : x.sig ≠ 0 → -1021 ≤ x.top) (hhi : x.top ≤ 1024) :
    round f o (Format.f64.finiteValue (round .f64 {} (x.roundOdd 53)).bits) = round f o x := by
  have hf := Format.isIeee_f64
  by_cases hx : x.sig = 0
  · rw [Exact.roundOdd_zero hx, Format.finiteValue_of_decode (hf.decode_round_zero {} hx)]
    exact round_congr_equiv f o (Exact.equiv_of_zero rfl hx rfl)
  obtain ⟨hexp, hlen, htop⟩ := Exact.roundOdd_spec (p := 53) (by decide) hx
  have hy0 : (x.roundOdd 53).sig ≠ 0 := fun h => by rw [h] at hlen; simp [bitLen] at hlen
  have hlo' := hlo hx
  have hd := hf.decode_round_fits {} rfl hy0 (by rw [hlen]; decide)
    (by simp only [Format.emin, Format.f64, Bool.cond_true]; omega)
    (by simp only [Format.expAllOnes, Format.f64]; omega)
  rw [Format.finiteValue_of_decode hd, round_rescale f o
    (by simp only [Format.emin, Format.f64, Bool.cond_true]; omega), round_roundOdd f o hp x]

/-- Exponent and leading-bit range of the finite value of an encoding: the exponent is at least
the subnormal quantum, the leading bit at most `2^expBits - bias`. -/
theorem Format.finiteValue_range (f : Format) (x : BitVec f.width) :
    f.emin - f.manBits ≤ (f.finiteValue x).exp ∧
      (f.finiteValue x).top ≤ (2 ^ f.expBits : Nat) - (f.bias : Int) := by
  have hm : f.mag x < 2 ^ (f.expBits + f.manBits) := Nat.mod_lt _ (Nat.two_pow_pos _)
  have he : f.expField x < 2 ^ f.expBits := by
    unfold expField
    apply Nat.div_lt_of_lt_mul; rw [← Nat.pow_add, Nat.add_comm]; exact hm
  have hfr : f.fracField x < 2 ^ f.manBits := Nat.mod_lt _ (Nat.two_pow_pos _)
  have hl1 : bitLen (f.fracField x) ≤ f.manBits := bitLen_le_iff.2 hfr
  have hl2 : bitLen (f.hidden + f.fracField x) ≤ f.manBits + 1 := by
    apply bitLen_le_iff.2; rw [Nat.pow_succ]; unfold hidden; omega
  unfold finiteValue Exact.top emin
  dsimp only
  by_cases h : (f.subnormals && decide (f.expField x = 0)) = true
  · simp only [h, ↓reduceIte]
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    simp only [h.1, Bool.cond_true]
    have : 1 ≤ 2 ^ f.expBits := Nat.one_le_two_pow
    omega
  · simp only [h, Bool.false_eq_true, ↓reduceIte]
    constructor
    · cases hs : f.subnormals
      · simp only [Bool.cond_false]; omega
      · simp only [hs, Bool.true_and, decide_eq_true_eq] at h; simp only [Bool.cond_true]; omega
    · omega

/-- P11, FP32 sources: upstream's FMA kernels round the exact `a * b + c` of binary32 values to odd
at 53 bits as binary64 bits (`fma_finite_round_odd`) and narrow that value (`fma_narrow_f32` to
binary32, `half_fma_narrow` to binary16); rounding the exact value once in the same mode and
options gives the same encoding and flags, for every narrow format of at most 50 significant bits.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:26-87 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:18-59 @ e74d2436 -/
theorem round_f64_roundOdd_fma_f32 (f : Format) (o : RoundOpts) (hp : f.manBits + 3 ≤ 53)
    (rm : RoundingMode) (a b c : BitVec 32) :
    let x := Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)
    round f o (Format.f64.finiteValue (round .f64 {} (x.roundOdd 53)).bits) = round f o x := by
  dsimp only
  have hE : Format.f32.emin - Format.f32.manBits = -149 := by decide
  have hT : ((2 ^ Format.f32.expBits : Nat) : Int) - Format.f32.bias = 129 := by decide
  have ha := Format.finiteValue_range .f32 a
  have hb := Format.finiteValue_range .f32 b
  have hc := Format.finiteValue_range .f32 c
  rw [hE, hT] at ha hb hc
  have hr := Exact.fma_range rm (L := -149) (U := 129) (by decide) (by decide) ha hb hc
  apply round_f64_roundOdd f o hp
  · intro hx; have := Exact.exp_lt_top hx; omega
  · omega

/-- P11/P37, FP16 sources: the round-to-odd binary64 intermediate of the FP16 FMA
(`half_fma_value` widens the sources and calls `fma_finite_round_odd`) narrowed to any format of
at most 50 significant bits is the exact `a * b + c` rounded once.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:142-151 @ e74d2436 -/
theorem round_f64_roundOdd_fma_f16 (f : Format) (o : RoundOpts) (hp : f.manBits + 3 ≤ 53)
    (rm : RoundingMode) (a b c : BitVec 16) :
    let x := Exact.fma rm (Format.f16.finiteValue a) (Format.f16.finiteValue b)
      (Format.f16.finiteValue c)
    round f o (Format.f64.finiteValue (round .f64 {} (x.roundOdd 53)).bits) = round f o x := by
  dsimp only
  have hE : Format.f16.emin - Format.f16.manBits = -24 := by decide
  have hT : ((2 ^ Format.f16.expBits : Nat) : Int) - Format.f16.bias = 17 := by decide
  have ha := Format.finiteValue_range .f16 a
  have hb := Format.finiteValue_range .f16 b
  have hc := Format.finiteValue_range .f16 c
  rw [hE, hT] at ha hb hc
  have hr := Exact.fma_range rm (L := -24) (U := 17) (by decide) (by decide) ha hb hc
  apply round_f64_roundOdd f o hp
  · intro hx; have := Exact.exp_lt_top hx; omega
  · omega

end RjArith.Float
