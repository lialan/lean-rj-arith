-- SPDX-License-Identifier: MIT
import RjArith.Float.Round

/-!
# Rounding-equivalent exact values

`RoundEq P x y`: `x` and `y` round alike to every precision of at most `P` bits, in every mode,
with any exponent range (`round_congr`). Compiled code uses it to keep exact sums small: when one
addend lies wholly below the other's rounding position, `Exact.addR` replaces it by a sticky bit
instead of shifting the other addend down to its exponent (`roundEq_addR`). The logical
definitions (`Exact.add`, `round`) are unchanged; the `@[csimp]` theorems that switch callers to
`addR` sit next to those callers.
-/
namespace RjArith.Float

/-- `roundMag` without its shortcut for values below half a unit. -/
def roundMagS (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) : Nat × Bool :=
  if q ≤ exp then (sig <<< (exp - q).toNat, false)
  else
    let s := (q - exp).toNat
    let kept := sig >>> s
    let rest := sig % 2 ^ s
    (kept + (if roundsUp mode neg kept rest (2 ^ (s - 1)) then 1 else 0), rest != 0)

/-- `roundsUp` reads its arguments only through the parity of `kept` and how `rest` compares with
`half` and with zero. -/
theorem roundsUp_congr (mode : RoundingMode) (neg : Bool) {k k' r r' h h' : Nat}
    (hk : k % 2 = k' % 2) (hgt : h < r ↔ h' < r') (heq : r = h ↔ r' = h') (hz : r = 0 ↔ r' = 0) :
    roundsUp mode neg k r h = roundsUp mode neg k' r' h' := by
  have e1 : (r == h) = (r' == h') := by
    rw [Bool.eq_iff_iff]; simp only [beq_iff_eq]; exact heq
  have e2 : (r != 0) = (r' != 0) := by
    rw [Bool.eq_iff_iff]; simp only [bne_iff_ne, ne_eq]; exact not_congr hz
  have e3 : decide (h < r) = decide (h' < r') := by
    rw [Bool.eq_iff_iff]; simp only [decide_eq_true_eq]; exact hgt
  cases mode <;> simp only [roundsUp, e1, e2, e3, gt_iff_lt, hk]

theorem roundMag_eq_S (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) :
    roundMag mode neg sig exp q = roundMagS mode neg sig exp q := by
  unfold roundMag roundMagS
  split
  · rfl
  · dsimp only
    generalize (q - exp).toNat = s
    split
    · rename_i h
      have hs := lt_two_pow_bitLen sig
      have hp : 2 ^ bitLen sig * 4 ≤ 2 ^ s := by
        rw [show (4 : Nat) = 2 ^ 2 from rfl, ← Nat.pow_add]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      have hh : 2 ^ (s - 1) * 2 = 2 ^ s := by
        rw [← Nat.pow_succ]; congr 1; omega
      have hk : sig >>> s = 0 := by
        rw [Nat.shiftRight_eq_div_pow]; exact Nat.div_eq_of_lt (by omega)
      have hr : sig % 2 ^ s = sig := Nat.mod_eq_of_lt (by omega)
      rw [hk, hr, Nat.zero_add]
      rw [roundsUp_congr mode neg (k' := 0) (r' := sig) (h' := 2 ^ (s - 1)) rfl (by omega)
        (by omega) Iff.rfl]
    · rfl


theorem shiftRight_twice_add (a b m : Nat) (hb : b < 2) : (a * 2 + b) >>> (m + 1) = a >>> m := by
  have h : (a * 2 + b) >>> 1 = a := by rw [Nat.shiftRight_eq_div_pow]; omega
  rw [Nat.add_comm m 1, Nat.shiftRight_add, h]

theorem mod_twice_add (a b m : Nat) (hb : b < 2) :
    (a * 2 + b) % 2 ^ (m + 1) = a % 2 ^ m * 2 + b := by
  rw [Nat.pow_succ, Nat.mul_comm (2 ^ m) 2, Nat.mod_mul]
  have h1 : (a * 2 + b) % 2 = b := by omega
  have h2 : (a * 2 + b) / 2 = a := by omega
  rw [h1, h2]; omega

/-- Comparisons that a sticky bit preserves: `L + T * R` against `T * H` (with `L < T`) is decided
by `R` against `H` and whether `L` is zero. -/
theorem sticky_cmp {T R H L st : Nat} (hT : 0 < T) (hL : L < T)
    (hst : st = if L = 0 then 0 else 1) :
    (T * H < L + T * R ↔ H * 2 < R * 2 + st) ∧ (L + T * R = T * H ↔ R * 2 + st = H * 2) ∧
      (L + T * R = 0 ↔ R * 2 + st = 0) := by
  have hR : R ≤ T * R := Nat.le_mul_of_pos_left R hT
  have hR0 : R = 0 → T * R = 0 := fun h => by simp [h]
  have hst2 : (L = 0 ∧ st = 0) ∨ (L ≠ 0 ∧ st = 1) := by split at hst <;> omega
  rcases Nat.lt_trichotomy R H with h | h | h
  · have h2 : T * (R + 1) ≤ T * H := Nat.mul_le_mul_left T (by omega)
    rw [Nat.mul_add, Nat.mul_one] at h2
    refine ⟨⟨fun h' => ?_, fun h' => ?_⟩, ⟨fun h' => ?_, fun h' => ?_⟩,
      ⟨fun h' => ?_, fun h' => ?_⟩⟩ <;> omega
  · subst h
    refine ⟨⟨fun h' => ?_, fun h' => ?_⟩, ⟨fun h' => ?_, fun h' => ?_⟩,
      ⟨fun h' => ?_, fun h' => ?_⟩⟩ <;> omega
  · have h2 : T * (H + 1) ≤ T * R := Nat.mul_le_mul_left T (by omega)
    rw [Nat.mul_add, Nat.mul_one] at h2
    refine ⟨⟨fun h' => ?_, fun h' => ?_⟩, ⟨fun h' => ?_, fun h' => ?_⟩,
      ⟨fun h' => ?_, fun h' => ?_⟩⟩ <;> omega

/-- The bits of `sig` below bit `t` folded into a sticky last bit (one bit below bit `t`). -/
def stickySig (sig t : Nat) : Nat := (sig >>> t) * 2 + (if sig % 2 ^ t = 0 then 0 else 1)

theorem roundMagS_sticky (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) (t : Nat)
    (ht : 1 ≤ t) (hq : exp + t < q) :
    roundMagS mode neg (stickySig sig t) (exp + t - 1) q = roundMagS mode neg sig exp q := by
  unfold roundMagS
  rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  dsimp only
  obtain ⟨d, hd⟩ : ∃ d, (q - exp).toNat = d := ⟨_, rfl⟩
  have hd' : (q - (exp + t - 1)).toNat = d - t - 1 + 1 + 1 := by omega
  have hdt : t + 1 ≤ d := by omega
  rw [hd, hd']
  have hst : (if sig % 2 ^ t = 0 then 0 else 1) < 2 := by split <;> omega
  unfold stickySig
  generalize hS : (if sig % 2 ^ t = 0 then 0 else 1) = st at hst
  have hk : (sig >>> t * 2 + st) >>> (d - t - 1 + 1 + 1) = sig >>> d := by
    rw [shiftRight_twice_add _ _ _ hst, ← Nat.shiftRight_add]; congr 1; omega
  have hr' : (sig >>> t * 2 + st) % 2 ^ (d - t - 1 + 1 + 1) =
      sig >>> t % 2 ^ (d - t - 1 + 1) * 2 + st := mod_twice_add _ _ _ hst
  have hpow : (2 : Nat) ^ d = 2 ^ t * 2 ^ (d - t - 1 + 1) := by rw [← Nat.pow_add]; congr 1; omega
  have hr : sig % 2 ^ d = sig % 2 ^ t + 2 ^ t * (sig >>> t % 2 ^ (d - t - 1 + 1)) := by
    rw [hpow, Nat.mod_mul, Nat.shiftRight_eq_div_pow]
  have hh' : (2 : Nat) ^ (d - t - 1 + 1 + 1 - 1) = 2 ^ (d - t - 1) * 2 := by
    rw [← Nat.pow_succ]; congr 1
  have hh : (2 : Nat) ^ (d - 1) = 2 ^ t * 2 ^ (d - t - 1) := by rw [← Nat.pow_add]; congr 1; omega
  rw [hk, hr', hr, hh', hh]
  have hL := Nat.mod_lt sig (Nat.two_pow_pos t)
  obtain ⟨c1, c2, c3⟩ := sticky_cmp (R := sig >>> t % 2 ^ (d - t - 1 + 1)) (H := 2 ^ (d - t - 1))
    (st := st) (Nat.two_pow_pos t) hL hS.symm
  rw [roundsUp_congr mode neg (k' := sig >>> d) rfl c1.symm c2.symm c3.symm]
  congr 1
  have e : (sig >>> t % 2 ^ (d - t - 1 + 1) * 2 + st != 0) =
      (sig % 2 ^ t + 2 ^ t * (sig >>> t % 2 ^ (d - t - 1 + 1)) != 0) := by
    rw [Bool.eq_iff_iff]; simp only [bne_iff_ne, ne_eq]; exact not_congr c3.symm
  exact e

theorem roundMagS_shiftLeft (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) (j : Nat) :
    roundMagS mode neg (sig <<< j) (exp - j) q = roundMagS mode neg sig exp q := by
  unfold roundMagS
  by_cases hA : q ≤ exp - j
  · rw [ite_eq_left hA, ite_eq_left (by omega), ← Nat.shiftLeft_add]
    congr 2; omega
  · rw [ite_eq_right hA]
    dsimp only
    by_cases hB : q ≤ exp
    · rw [ite_eq_left hB]
      obtain ⟨s, hs⟩ : ∃ s, (q - (exp - j)).toNat = s := ⟨_, rfl⟩
      rw [hs]
      have h1 : sig <<< j = sig <<< (exp - q).toNat <<< s := by
        rw [← Nat.shiftLeft_add]; congr 1; omega
      have h2 : sig <<< (exp - q).toNat <<< s % 2 ^ s = 0 := by
        rw [Nat.shiftLeft_eq (sig <<< (exp - q).toNat) s]; exact Nat.mul_mod_left _ _
      rw [h1, Nat.shiftLeft_shiftRight, h2]
      have h3 : 0 < 2 ^ (s - 1) := Nat.two_pow_pos _
      cases mode <;> simp [roundsUp] <;> omega
    · rw [ite_eq_right hB]
      obtain ⟨s, hs⟩ : ∃ s, (q - exp).toNat = s := ⟨_, rfl⟩
      have hs' : (q - (exp - j)).toNat = j + s := by omega
      have hs1 : 1 ≤ s := by omega
      rw [hs, hs', Nat.shiftRight_add, Nat.shiftLeft_shiftRight]
      have hrest : sig <<< j % 2 ^ (j + s) = sig % 2 ^ s * 2 ^ j := by
        rw [Nat.shiftLeft_eq, Nat.add_comm j s, Nat.pow_add, Nat.mul_mod_mul_right]
      have hhalf : (2 : Nat) ^ (j + s - 1) = 2 ^ (s - 1) * 2 ^ j := by
        rw [← Nat.pow_add]; congr 1; omega
      rw [hrest, hhalf]
      have hp := Nat.two_pow_pos j
      rw [roundsUp_congr mode neg (k' := sig >>> s) (r' := sig % 2 ^ s) (h' := 2 ^ (s - 1)) rfl
        (Nat.mul_lt_mul_right hp) ⟨Nat.eq_of_mul_eq_mul_right hp, fun h => by rw [h]⟩
        (by rw [Nat.mul_eq_zero]; omega)]
      congr 1
      rw [Bool.eq_iff_iff]; simp only [bne_iff_ne, ne_eq, Nat.mul_eq_zero]; omega


/-- `x` and `y` round alike to every precision up to `P` bits: same sign, both zero or both
nonzero with the same `top`, and `roundMag` agrees at every quantum `q ≥ x.top - P`. -/
structure RoundEq (P : Nat) (x y : Exact) : Prop where
  neg : x.neg = y.neg
  zero : x.sig = 0 ↔ y.sig = 0
  top : x.sig ≠ 0 → x.top = y.top
  mag : x.sig ≠ 0 → ∀ m n q, x.top - P ≤ q → roundMag m n x.sig x.exp q = roundMag m n y.sig y.exp q

theorem RoundEq.refl (P : Nat) (x : Exact) : RoundEq P x x :=
  ⟨rfl, Iff.rfl, fun _ => rfl, fun _ _ _ _ _ => rfl⟩

theorem RoundEq.abs {P : Nat} {x y : Exact} (h : RoundEq P x y) : RoundEq P x.abs y.abs where
  neg := rfl
  zero := h.zero
  top := h.top
  mag := h.mag

theorem roundEq_shiftLeft (P : Nat) (n : Bool) (s : Nat) (e : Int) (j : Nat) :
    RoundEq P ⟨n, s, e⟩ ⟨n, s <<< j, e - j⟩ where
  neg := rfl
  zero := by
    show s = 0 ↔ s <<< j = 0
    rw [Nat.shiftLeft_eq, Nat.mul_eq_zero]
    have := Nat.two_pow_pos j
    omega
  top hs := by
    have hs' : s ≠ 0 := hs
    show e + (bitLen s : Int) = e - j + (bitLen (s <<< j) : Int)
    rw [bitLen_shiftLeft j hs']; omega
  mag _ m n' q _ := by
    show roundMag m n' s e q = roundMag m n' (s <<< j) (e - j) q
    rw [roundMag_eq_S, roundMag_eq_S, roundMagS_shiftLeft]

theorem roundEq_sticky (P : Nat) (n : Bool) (s : Nat) (e : Int) (t : Nat) (ht : 1 ≤ t)
    (hb : t + P + 1 ≤ bitLen s) : RoundEq P ⟨n, s, e⟩ ⟨n, stickySig s t, e + t - 1⟩ := by
  have hst : (if s % 2 ^ t = 0 then 0 else 1) < 2 := by split <;> omega
  have hsh : bitLen (s >>> t) = bitLen s - t := bitLen_shiftRight s t
  have h0 : bitLen 0 = 0 := rfl
  have ha : s >>> t ≠ 0 := fun h => by rw [h, h0] at hsh; omega
  have hlen : bitLen (stickySig s t) = bitLen s - t + 1 := by
    unfold stickySig; rw [bitLen_twice_add ha hst, hsh]
  have hs : s ≠ 0 := fun h => by subst h; rw [h0] at hb; omega
  have hs' : stickySig s t ≠ 0 := by unfold stickySig; omega
  exact {
    neg := rfl
    zero := ⟨fun h => absurd h hs, fun h => absurd h hs'⟩
    top := fun _ => by
      show e + (bitLen s : Int) = e + t - 1 + (bitLen (stickySig s t) : Int)
      rw [hlen]; omega
    mag := fun _ m n' q hq => by
      show roundMag m n' s e q = roundMag m n' (stickySig s t) (e + t - 1) q
      have hq' : e + t < q := by
        have : (Exact.top ⟨n, s, e⟩ : Int) = e + bitLen s := rfl
        omega
      rw [roundMag_eq_S, roundMag_eq_S, roundMagS_sticky _ _ _ _ _ _ ht hq'] }

theorem roundSigned_congr {f : Format} {o : RoundOpts} {P : Nat} {x y : Exact}
    (h : RoundEq P x y) (hP : f.manBits + 1 ≤ P) : roundSigned f o x = roundSigned f o y := by
  unfold roundSigned
  by_cases hx : x.sig = 0
  · have hy : y.sig = 0 := h.zero.1 hx
    simp only [hx, hy, ↓reduceIte, h.neg]
  · have hy : y.sig ≠ 0 := fun e => hx (h.zero.2 e)
    simp only [hx, hy, ↓reduceIte]
    rw [h.mag hx o.mode x.neg (x.top - 1 - f.manBits) (by omega)]
    rw [h.mag hx o.mode x.neg]
    · rw [h.top hx, h.neg]
    · split <;> omega

theorem round_congr {f : Format} {o : RoundOpts} {P : Nat} {x y : Exact}
    (h : RoundEq P x y) (hP : f.manBits + 1 ≤ P) : round f o x = round f o y := by
  have e1 := roundSigned_congr (o := o) h hP
  have e2 := roundSigned_congr (o := o) h.abs hP
  unfold round
  rw [e1, e2, h.neg]
  simp only [h.zero]


theorem RoundEq.symm {P : Nat} {x y : Exact} (h : RoundEq P x y) : RoundEq P y x where
  neg := h.neg.symm
  zero := h.zero.symm
  top hy := (h.top fun e => hy (h.zero.1 e)).symm
  mag hy m n q hq := by
    have hx : x.sig ≠ 0 := fun e => hy (h.zero.1 e)
    exact (h.mag hx m n q (by rw [h.top hx]; exact hq)).symm

/-- A sticky last bit: `S` with remainder below bit `t` nonzero rounds like `2 * (S >>> t) + 1`. -/
theorem roundEq_far (P : Nat) (n : Bool) (S V t : Nat) (e e' : Int) (ht : 1 ≤ t)
    (hV : S >>> t = V) (hr : S % 2 ^ t ≠ 0) (hb : P + 1 ≤ bitLen V) (he : e' = e + t - 1) :
    RoundEq P ⟨n, S, e⟩ ⟨n, V * 2 + 1, e'⟩ := by
  have hS : t + P + 1 ≤ bitLen S := by
    have := bitLen_shiftRight S t; rw [hV] at this; omega
  have := roundEq_sticky P n S e t ht hS
  unfold stickySig at this
  rw [hV, ite_eq_right hr] at this
  rw [he]; exact this

theorem shiftLeft_add_far (X Y j t : Nat) (hY : Y < 2 ^ t) :
    (X <<< (j + t) + Y) >>> t = X <<< j ∧ (X <<< (j + t) + Y) % 2 ^ t = Y := by
  have h1 : X <<< (j + t) = 2 ^ t * (X <<< j) := by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm (2 ^ t), Nat.mul_assoc]
  rw [h1, Nat.shiftRight_eq_div_pow]
  refine ⟨?_, ?_⟩
  · rw [Nat.mul_add_div (Nat.two_pow_pos t), Nat.div_eq_of_lt hY, Nat.add_zero]
  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hY]

theorem shiftLeft_sub_far (X Y j t : Nat) (hY : Y < 2 ^ t) (hY0 : Y ≠ 0) (hX : X ≠ 0) :
    (X <<< (j + t) - Y) >>> t = X <<< j - 1 ∧ (X <<< (j + t) - Y) % 2 ^ t ≠ 0 := by
  have h1 : X <<< (j + t) = (X <<< j) * 2 ^ t := by
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_assoc]
  have hU : 1 ≤ X <<< j := by
    rw [Nat.shiftLeft_eq]; exact Nat.mul_le_mul (Nat.one_le_iff_ne_zero.2 hX) (Nat.two_pow_pos j)
  generalize X <<< j = U at hU h1
  generalize hT : 2 ^ t = T at hY h1
  have hT0 : 0 < T := by rw [← hT]; exact Nat.two_pow_pos t
  have h2 : (U - 1) * T + T = U * T := by
    rw [← Nat.succ_mul]; congr 1; omega
  have h3 : U * T - Y = (T - Y) + (U - 1) * T := by omega
  rw [h1, h3, Nat.shiftRight_eq_div_pow, hT, Nat.add_mul_div_right _ _ hT0,
    Nat.div_eq_of_lt (by omega), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
  omega

theorem le_bitLen_iff (n k : Nat) : k + 1 ≤ bitLen n ↔ 2 ^ k ≤ n := by
  have := bitLen_le_iff n k
  constructor
  · intro h; exact Nat.le_of_not_lt fun h' => by have := this.2 h'; omega
  · intro h; exact Nat.lt_of_not_le fun h' => by have := this.1 h'; omega

/-- The sum of `x` and a `y` wholly below `x`'s rounding position (`addR`): `x`'s significand
widened to `P + 2` bits, then a sticky bit for `y`, rounded up or down by `y`'s sign. -/
def Exact.farSum (P : Nat) (x y : Exact) : Exact :=
  let j := P + 2 - bitLen x.sig
  ⟨x.neg, if x.neg == y.neg then (x.sig <<< j) * 2 + 1 else (x.sig <<< j) * 2 - 1, x.exp - j - 1⟩

/-- `Exact.add` up to `RoundEq P` (`roundEq_addR`): a zero addend is dropped, and an addend wholly
below the other's rounding position becomes a sticky bit (`farSum`), so no significand is shifted
by the exponent difference. -/
def Exact.addR (P : Nat) (rm : RoundingMode) (x y : Exact) : Exact :=
  if x.sig = 0 then (if y.sig = 0 then add rm x y else y)
  else if y.sig = 0 then x
  else if y.exp + (bitLen y.sig + (P + 2 - bitLen x.sig) : Nat) ≤ x.exp then farSum P x y
  else if x.exp + (bitLen x.sig + (P + 2 - bitLen y.sig) : Nat) ≤ y.exp then farSum P y x
  else add rm x y

theorem Exact.add_comm (rm : RoundingMode) (x y : Exact) : add rm x y = add rm y x := by
  obtain ⟨xn, xs, xe⟩ := x
  obtain ⟨yn, ys, ye⟩ := y
  show (let (a, b, e) := (xs <<< (xe - min xe ye).toNat, ys <<< (ye - min xe ye).toNat, min xe ye)
      if xn == yn then (⟨xn, a + b, e⟩ : Exact) else if b < a then ⟨xn, a - b, e⟩
      else if a < b then ⟨yn, b - a, e⟩ else ⟨rm == RoundingMode.towardNeg, 0, e⟩) =
    (let (a, b, e) := (ys <<< (ye - min ye xe).toNat, xs <<< (xe - min ye xe).toNat, min ye xe)
      if yn == xn then (⟨yn, a + b, e⟩ : Exact) else if b < a then ⟨yn, a - b, e⟩
      else if a < b then ⟨xn, b - a, e⟩ else ⟨rm == RoundingMode.towardNeg, 0, e⟩)
  rw [Int.min_comm ye xe]
  generalize xs <<< (xe - min xe ye).toNat = a
  generalize ys <<< (ye - min xe ye).toNat = b
  dsimp only
  cases xn <;> cases yn <;> rcases Nat.lt_trichotomy a b with h | h | h <;>
    simp [h, Nat.lt_asymm, Nat.add_comm a b]

theorem roundEq_farSum (P : Nat) (rm : RoundingMode) (x y : Exact) (hx : x.sig ≠ 0)
    (hy : y.sig ≠ 0) (h : y.exp + (bitLen y.sig + (P + 2 - bitLen x.sig) : Nat) ≤ x.exp) :
    RoundEq P (Exact.add rm x y) (Exact.farSum P x y) := by
  have hby : bitLen y.sig ≠ 0 := fun e => hy ((bitLen_eq_zero_iff _).1 e)
  obtain ⟨j, hj⟩ : ∃ j, P + 2 - bitLen x.sig = j := ⟨_, rfl⟩
  obtain ⟨t, ht⟩ : ∃ t, (x.exp - y.exp).toNat - j = t := ⟨_, rfl⟩
  have hD : (x.exp - y.exp).toNat = j + t := by omega
  have hal : Exact.align x y = (x.sig <<< (j + t), y.sig, y.exp) := by
    show (x.sig <<< (x.exp - min x.exp y.exp).toNat, y.sig <<< (y.exp - min x.exp y.exp).toNat,
      min x.exp y.exp) = _
    rw [Int.min_eq_right (by omega), Int.sub_self]
    simp only [Int.toNat_zero, Nat.shiftLeft_zero, hD]
  have hY : y.sig < 2 ^ t :=
    Nat.lt_of_lt_of_le (lt_two_pow_bitLen _) (Nat.pow_le_pow_right (by decide) (by omega))
  have hxj : bitLen (x.sig <<< j) = bitLen x.sig + j := bitLen_shiftLeft j hx
  have he : x.exp - (j : Int) - 1 = y.exp + (t : Int) - 1 := by omega
  unfold Exact.add Exact.farSum
  rw [hal, hj]
  dsimp only
  by_cases hn : x.neg = y.neg
  · simp only [hn, beq_self_eq_true, ↓reduceIte]
    obtain ⟨h1, h2⟩ := shiftLeft_add_far x.sig y.sig j t hY
    exact roundEq_far P y.neg _ _ t _ _ (by omega) h1 (by rw [h2]; exact hy) (by omega) he
  · have hn' : (x.neg == y.neg) = false := by simpa using hn
    have hlt : y.sig < x.sig <<< (j + t) := by
      rw [Nat.shiftLeft_eq]
      have h1 : 2 ^ t ≤ 2 ^ (j + t) := Nat.pow_le_pow_right (by decide) (by omega)
      have h2 : 2 ^ (j + t) ≤ x.sig * 2 ^ (j + t) :=
        Nat.le_mul_of_pos_left _ (Nat.pos_of_ne_zero hx)
      omega
    simp only [hn', Bool.false_eq_true, ↓reduceIte, hlt]
    obtain ⟨h1, h2⟩ := shiftLeft_sub_far x.sig y.sig j t hY hy hx
    have h3 : 1 ≤ x.sig <<< j := by
      rw [Nat.shiftLeft_eq]; exact Nat.mul_le_mul (Nat.one_le_iff_ne_zero.2 hx) (Nat.two_pow_pos j)
    have h4 : x.sig <<< j * 2 - 1 = (x.sig <<< j - 1) * 2 + 1 := by omega
    rw [h4]
    refine roundEq_far P x.neg _ _ t _ _ (by omega) h1 h2 ?_ he
    have h5 := (le_bitLen_iff (x.sig <<< j) (P + 1)).1 (by omega)
    apply (le_bitLen_iff _ P).2
    rw [Nat.pow_succ] at h5
    have := Nat.two_pow_pos P
    omega

theorem roundEq_add_zero_left (P : Nat) (rm : RoundingMode) (x y : Exact) (hx : x.sig = 0)
    (hy : y.sig ≠ 0) : RoundEq P (Exact.add rm x y) y := by
  have hal : Exact.align x y =
      (0, y.sig <<< (y.exp - min x.exp y.exp).toNat, min x.exp y.exp) := by
    show (x.sig <<< (x.exp - min x.exp y.exp).toNat, y.sig <<< (y.exp - min x.exp y.exp).toNat,
      min x.exp y.exp) = _
    rw [hx, Nat.zero_shiftLeft]
  have hb : 0 < y.sig <<< (y.exp - min x.exp y.exp).toNat := by
    rw [Nat.shiftLeft_eq]; exact Nat.mul_pos (Nat.pos_of_ne_zero hy) (Nat.two_pow_pos _)
  have hr : Exact.add rm x y =
      ⟨y.neg, y.sig <<< (y.exp - min x.exp y.exp).toNat,
        y.exp - ((y.exp - min x.exp y.exp).toNat : Nat)⟩ := by
    unfold Exact.add
    rw [hal]
    dsimp only
    have he : y.exp - ((y.exp - min x.exp y.exp).toNat : Int) = min x.exp y.exp := by omega
    rw [he]
    by_cases hn : x.neg = y.neg
    · simp [hn]
    · have hn' : (x.neg == y.neg) = false := by simpa using hn
      simp only [hn', Bool.false_eq_true, ↓reduceIte, Nat.not_lt_zero, hb, Nat.sub_zero]
  rw [hr]
  exact (roundEq_shiftLeft P y.neg y.sig y.exp _).symm

theorem roundEq_addR (P : Nat) (rm : RoundingMode) (x y : Exact) :
    RoundEq P (Exact.add rm x y) (Exact.addR P rm x y) := by
  unfold Exact.addR
  by_cases hx : x.sig = 0
  · rw [ite_eq_left hx]
    split
    · exact RoundEq.refl P _
    · rename_i hy; exact roundEq_add_zero_left P rm x y hx hy
  · rw [ite_eq_right hx]
    by_cases hy : y.sig = 0
    · rw [ite_eq_left hy, Exact.add_comm]; exact roundEq_add_zero_left P rm y x hy hx
    · rw [ite_eq_right hy]
      split
      · rename_i h; exact roundEq_farSum P rm x y hx hy h
      · split
        · rename_i h; rw [Exact.add_comm]; exact roundEq_farSum P rm y x hy hx h
        · exact RoundEq.refl P _

/-- `round` of an exact sum through `addR`, for the `@[csimp]` theorems of its callers. -/
theorem round_add_addR (f : Format) (o : RoundOpts) (rm : RoundingMode) (x y : Exact) :
    round f o (Exact.add rm x y) = round f o (Exact.addR (f.manBits + 1) rm x y) :=
  round_congr (roundEq_addR _ rm x y) (Nat.le_refl _)

/-- `round` of an exact FMA through `addR`. -/
theorem round_fma_addR (f : Format) (o : RoundOpts) (rm : RoundingMode) (x y z : Exact) :
    round f o (Exact.fma rm x y z) = round f o (Exact.addR (f.manBits + 1) rm (x.mul y) z) :=
  round_add_addR f o rm (x.mul y) z

end RjArith.Float
