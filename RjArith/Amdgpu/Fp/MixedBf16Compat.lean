-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Mixed
import RjArith.Float.FmaInteger

/-!
# The Compatibility BF16 mixed FMA against one rounding (P37)

For a BF16 destination, Compatibility semantics and finite FP32 sources, upstream's
`mixed_bf16_value` forms `double(a) * double(b)` (exact) and its host sum with `double(c)` (round
to nearest), recovers the sum's residual with TwoSum and moves an even sum one encoding step toward
a nonzero residual, gives an exact zero its IEEE sign in the guest rounding, applies CLAMP to the
FP64 value and narrows it to BF16 in the guest rounding. The mirror
(`RjArith.Amdgpu.Fp.Mixed.mixedBf16Value`) instead rounds the exact `a * b + c` once with
`round .bf16`, after CLAMP on the exact value.

This module transliterates that path (`twoSumNudge`, `compatF64`, `compatBits`, `compatValue`, and
`narrow`) over the host FP64 operations of `RjArith.Float.Host`, and proves it equal to the mirror
(`compatValue_eq`, `mixedBf16Value_compat`) given one named premise, `MixedBf16CompatRoundOdd`:
TwoSum and the nudge, applied to the host round-to-nearest sum, give the FP64 encoding of the
exact sum rounded to odd at 53 bits. Proved here: the product is exact and the host sum is the
exact sum rounded to nearest (`hostSum_eq`); the zero-sign fix gives the exact sum's zero sign in
the guest rounding (`compatBits_eq`); the CLAMP tests on the round-to-odd value agree with the
tests on the exact value (`compat_le_zero`, `compat_gt_one`); `narrow` is `round .bf16` of the FP64
value (`narrow_eq_round`), and narrowing the round-to-odd value is rounding the exact value once
(`compat_narrow`, by `RjArith.Float.round_f64_roundOdd_fma_f32`). The residual step at a fixed
quantum is `RjArith.Float.jam_of_near`; TwoSum exactness under host round to nearest and the
encoding step (`bits ± 1` across a binade) remain assumed.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:29-55 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:120-169 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.MixedBf16Compat
open RjArith RjArith.Float

/-- The finite value of FP64 bits, its fields read by division and remainder. -/
theorem f64_finiteValue (bits : BitVec 64) :
    Format.f64.finiteValue bits =
      if bits.toNat / 2 ^ 52 % 2048 = 0 then
        ⟨decide (2 ^ 63 ≤ bits.toNat), bits.toNat % 2 ^ 52, -1074⟩
      else ⟨decide (2 ^ 63 ≤ bits.toNat), 2 ^ 52 + bits.toNat % 2 ^ 52,
        ((bits.toNat / 2 ^ 52 % 2048 : Nat) : Int) - 1075⟩ := by
  have he : Format.f64.expField bits = bits.toNat / 2 ^ 52 % 2048 := by
    show bits.toNat % 2 ^ (11 + 52) / 2 ^ 52 = _
    rw [Nat.pow_add, Nat.mul_comm, Nat.mod_mul_right_div_self]
  unfold Format.finiteValue
  rw [he]
  have h1 : Format.f64.subnormals = true := rfl
  have h2 : Format.f64.emin - Format.f64.manBits = -1074 := by decide
  have h3 : Format.f64.hidden = 2 ^ 52 := rfl
  have h4 : Format.f64.neg bits = decide (2 ^ 63 ≤ bits.toNat) := by
    simp only [Format.neg, Format.f64, Bool.true_and]; rfl
  have h5 : Format.f64.fracField bits = bits.toNat % 2 ^ 52 := rfl
  have h6 : (Format.f64.bias : Int) + Format.f64.manBits = 1075 := by decide
  simp only [h1, h2, h3, h4, h5, Bool.true_and, decide_eq_true_eq]
  split
  · rfl
  · congr 1; omega

theorem bf16_maxFinite : Format.bf16.maxFinite = ⟨false, 255, 120⟩ := by
  rw [Format.IsIeee.maxFinite_eq Format.isIeee_bf16]; simp [Format.bf16, Format.expAllOnes]

/-- Rounding a nonzero value to BF16 with default options other than the mode, spelled out. -/
theorem round_bf16_bits (rm : RoundingMode) (x : Exact) (hx : x.sig ≠ 0) :
    (round .bf16 { mode := rm } x).bits =
      let sign := if x.neg then 0x8000 else 0
      let qU := x.top - 8
      let mU := (roundMag rm x.neg x.sig x.exp qU).1
      if Exact.cmpAbs ⟨x.neg, mU, qU⟩ ⟨false, 255, 120⟩ == .gt then
        BitVec.ofNat Format.bf16.width (sign + if rm.overflowsToInf x.neg then 0x7f80 else 0x7f7f)
      else
        let qS := max qU (-133)
        let m := (roundMag rm x.neg x.sig x.exp qS).1
        if m = 0 then BitVec.ofNat Format.bf16.width sign
        else
          BitVec.ofNat Format.bf16.width
            (sign + ((qS + 133) * 128 + (m : Int)).toNat % 2 ^ 15) := by
  have hs : Format.bf16.signed = true := rfl
  have hsub : Format.bf16.subnormals = true := rfl
  have hm : (Format.bf16.manBits : Int) = 7 := rfl
  have hq : Format.bf16.emin - Format.bf16.manBits = -133 := by decide
  have hb : (Format.bf16.manBits : Int) + Format.bf16.bias - 1 = 133 := by decide
  unfold round
  simp only [hs, Bool.true_or, ↓reduceIte]
  unfold roundSigned
  simp only [hx, ↓reduceIte, bf16_maxFinite, hsub]
  have htop : x.top - 1 - (Format.bf16.manBits : Int) = x.top - 8 := by rw [hm]; omega
  have hmag : ∀ q : Int,
      (q + Format.bf16.manBits + Format.bf16.bias - 1) * (Format.bf16.hidden : Int) =
      (q + 133) * 128 := by intro q; simp only [Format.bf16, Format.hidden]; omega
  simp only [htop, hq, hmag, Bool.false_and, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  by_cases hov : (Exact.cmpAbs ⟨x.neg, (roundMag rm x.neg x.sig x.exp (x.top - 8)).1, x.top - 8⟩
      ⟨false, 255, 120⟩ == .gt) = true
  · simp only [hov, ↓reduceIte, Format.overflowBits]
    cases x.neg <;> cases hr : rm.overflowsToInf _ <;> rfl
  · simp only [hov, ↓reduceIte, Bool.false_eq_true]
    by_cases hm0 : (roundMag rm x.neg x.sig x.exp (max (x.top - 8) (-133))).1 = 0
    · simp only [hm0, ↓reduceIte]
      cases x.neg <;> rfl
    · simp only [hm0, ↓reduceIte]
      cases x.neg <;> rfl

/-- A zero rounds to the BF16 zero of its sign. -/
theorem round_bf16_zero (rm : RoundingMode) (s : Bool) (e : Int) :
    (round .bf16 { mode := rm } ⟨s, 0, e⟩).bits =
      BitVec.ofNat Format.bf16.width (if s then 0x8000 else 0) := by
  unfold round roundSigned
  cases s <;> rfl

/-- `roundShift` by `t` bits keeps at most `bitLen sig - t + 1` bits. -/
theorem roundShift_le (rm : RoundingMode) (neg : Bool) (sig t : Nat) (ht : t ≤ bitLen sig) :
    (roundShift rm neg sig t).1 ≤ 2 ^ (bitLen sig - t) := by
  unfold roundShift
  have h1 := lt_two_pow_bitLen sig
  have h2 : sig / 2 ^ t < 2 ^ (bitLen sig - t) := by
    apply Nat.div_lt_of_lt_mul
    rw [← Nat.pow_add, Nat.add_sub_cancel' ht]; exact h1
  split <;> omega

/-- The unbounded BF16 rounding `m * 2^q` (`m ≤ 256`, `q ≤ 120`) exceeds the largest finite value
exactly when it is `2^128`. -/
theorem cmpAbs_maxBf16_of_le (s : Bool) {m : Nat} {q : Int} (hm : m ≤ 256) (hq : q ≤ 120) :
    (Exact.cmpAbs ⟨s, m, q⟩ ⟨false, 255, 120⟩ == .gt) = decide (q = 120 ∧ m = 256) := by
  have h9 : bitLen m ≤ 9 := (bitLen_le_iff _ _).2 (by omega)
  have h255 : bitLen 255 = 8 := by decide
  unfold Exact.cmpAbs Exact.top Exact.align
  by_cases h0 : m = 0
  · simp [h0]
  simp only [h0, ↓reduceIte, show (255 : Nat) ≠ 0 by decide, h255]
  by_cases h256 : m = 256
  · subst h256
    have : bitLen 256 = 9 := by decide
    rw [this]
    by_cases hq' : q = 120
    · subst hq'; decide
    · have hlt : q + 9 < 128 ∨ q = 119 := by omega
      rcases hlt with hlt | hlt
      · simp [hlt, hq']
      · subst hlt; decide
  · have hlt : m < 256 := by omega
    have h8 : bitLen m ≤ 8 := (bitLen_le_iff _ _).2 (by omega)
    simp only [h256, and_false, decide_false]
    by_cases ht : q + (bitLen m : Int) < 128
    · simp [ht]
    · have hq120 : q = 120 := by omega
      subst hq120
      have : bitLen m = 8 := by omega
      simp only [this, Int.min_self, Int.sub_self, Int.toNat_zero, Nat.shiftLeft_zero]
      cases h : compare m 255
      · simp
      · simp
      · rw [Nat.compare_eq_gt] at h; omega

/-- An unbounded rounding with at least 8 bits at `q > 120` exceeds the largest finite BF16
value. -/
theorem cmpAbs_maxBf16_of_gt (s : Bool) {m : Nat} {q : Int} (hm : 128 ≤ m) (hq : 120 < q) :
    (Exact.cmpAbs ⟨s, m, q⟩ ⟨false, 255, 120⟩ == .gt) = true := by
  have h8 : 8 ≤ bitLen m := (le_bitLen_iff _ 7).2 (by omega)
  have h255 : bitLen 255 = 8 := by decide
  unfold Exact.cmpAbs Exact.top
  have h0 : m ≠ 0 := by omega
  simp only [h0, ↓reduceIte, show (255 : Nat) ≠ 0 by decide, h255]
  have h1 : ¬ q + (bitLen m : Int) < 128 := by omega
  have h2 : (128 : Int) < q + bitLen m := by omega
  simp [h1, h2]


theorem roundMag_top8_le (rm : RoundingMode) (neg : Bool) (sig : Nat) (exp : Int) :
    (roundMag rm neg sig exp (exp + bitLen sig - 8)).1 ≤ 256 := by
  have hl := lt_two_pow_bitLen sig
  by_cases h : exp + bitLen sig - 8 ≤ exp
  · rw [roundMag_of_le _ _ _ h]
    have hk : (exp - (exp + bitLen sig - 8)).toNat = 8 - bitLen sig := by omega
    rw [hk]
    have : sig * 2 ^ (8 - bitLen sig) < 2 ^ bitLen sig * 2 ^ (8 - bitLen sig) :=
      Nat.mul_lt_mul_of_pos_right hl (Nat.two_pow_pos _)
    rw [← Nat.pow_add, show bitLen sig + (8 - bitLen sig) = 8 by omega] at this
    simp only; omega
  · rw [roundMag_of_lt _ _ _ (by omega)]
    have hk : (exp + bitLen sig - 8 - exp).toNat = bitLen sig - 8 := by omega
    rw [hk]
    have := roundShift_le rm neg sig (bitLen sig - 8) (by omega)
    rw [show bitLen sig - (bitLen sig - 8) = 8 by omega] at this
    omega

/-- A nonzero value below half the smallest BF16 subnormal (`top ≤ -134`) rounds to the signed
zero, or to the smallest subnormal when the rounding is directed away from zero. -/
theorem round_bf16_tiny (rm : RoundingMode) (s : Bool) {sig : Nat} {exp : Int} (h0 : sig ≠ 0)
    (htop : exp + bitLen sig ≤ -134) :
    (round .bf16 { mode := rm } ⟨s, sig, exp⟩).bits =
      BitVec.ofNat Format.bf16.width
        ((if s then 0x8000 else 0) + if rm.awayFromZero s then 1 else 0) := by
  rw [round_bf16_bits rm _ h0]
  simp only [Exact.top]
  simp only [cmpAbs_maxBf16_of_le s (roundMag_top8_le rm s sig exp)
    (show exp + (bitLen sig : Int) - 8 ≤ 120 by omega)]
  have hq : max (exp + (bitLen sig : Int) - 8) (-133) = -133 := by omega
  have hf : decide (exp + (bitLen sig : Int) - 8 = 120 ∧
      (roundMag rm s sig exp (exp + bitLen sig - 8)).1 = 256) = false := by
    simp only [decide_eq_false_iff_not, not_and]; intro h; omega
  simp only [hf, Bool.false_eq_true, ↓reduceIte, hq]
  rw [roundMag_of_lt _ _ _ (show exp < -133 by omega)]
  have hl := lt_two_pow_bitLen sig
  generalize ht : (-133 - exp).toNat = t
  have htl : bitLen sig + 1 ≤ t := by omega
  have hp : 2 ^ bitLen sig ≤ 2 ^ (t - 1) := Nat.pow_le_pow_right (by decide) (by omega)
  have hp' : 2 ^ (t - 1) < 2 ^ t := Nat.pow_lt_pow_right (by decide) (by omega)
  have hd : sig / 2 ^ t = 0 := Nat.div_eq_of_lt (by omega)
  have hmo : sig % 2 ^ t = sig := Nat.mod_eq_of_lt (by omega)
  have hup : roundsUp rm s 0 sig (2 ^ (t - 1)) = rm.awayFromZero s := by
    cases rm <;> cases s <;> simp [roundsUp, RoundingMode.awayFromZero, h0] <;> omega
  simp only [roundShift, hd, hmo, hup, Nat.zero_add]
  cases rm.awayFromZero s <;> cases s <;> rfl

/-- A value at or above `2^128` with 53 significant bits overflows BF16. -/
theorem round_bf16_overflow (rm : RoundingMode) (s : Bool) {sig : Nat} {exp : Int}
    (hlen : bitLen sig = 53) (htop : 129 ≤ exp + 53) :
    (round .bf16 { mode := rm } ⟨s, sig, exp⟩).bits =
      BitVec.ofNat Format.bf16.width
        ((if s then 0x8000 else 0) + if rm.overflowsToInf s then 0x7f80 else 0x7f7f) := by
  have h0 : sig ≠ 0 := by intro h; rw [h] at hlen; simp [bitLen] at hlen
  rw [round_bf16_bits rm _ h0]
  simp only [Exact.top, hlen]
  rw [roundMag_of_lt _ _ _ (by omega)]
  have hk : (exp + ((53 : Nat) : Int) - 8 - exp).toNat = 45 := by omega
  rw [hk]
  have h52 : 2 ^ 52 ≤ sig := (le_bitLen_iff _ 52).1 (by omega)
  have : 128 ≤ (roundShift rm s sig 45).1 := by
    unfold roundShift
    have : 2 ^ 52 / 2 ^ 45 ≤ sig / 2 ^ 45 := Nat.div_le_div_right h52
    simp only at this ⊢; omega
  simp only [cmpAbs_maxBf16_of_gt s this (show 120 < exp + ((53 : Nat) : Int) - 8 by omega),
    ↓reduceIte]


/-- Normal and subnormal BF16 results (`889 ≤ E ≤ 1150` for the FP64 biased exponent `E`): the
significand shifted to the BF16 quantum, rounded per `roundsUp`, the exponent added; an overflow
of the rounded magnitude gives infinity or the largest finite value. -/
theorem round_bf16_mid (rm : RoundingMode) (s : Bool) {F E : Nat} (hF : F < 2 ^ 52)
    (h1 : 889 ≤ E) (h2 : E ≤ 1150) :
    (round .bf16 { mode := rm } ⟨s, 2 ^ 52 + F, (E : Int) - 1075⟩).bits =
      let sig := 2 ^ 52 + F
      let t := if E < 897 then 942 - E else 45
      let m := (roundShift rm s sig t).1
      let mag := (if E ≥ 897 then (E - 897) * 128 else 0) + m
      BitVec.ofNat Format.bf16.width ((if s then 0x8000 else 0) +
        if mag ≥ 0x7f80 then (if rm.overflowsToInf s then 0x7f80 else 0x7f7f) else mag) := by
  have hlen : bitLen (2 ^ 52 + F) = 53 := bitLen_eq_of (by omega) (by omega)
  have h0 : 2 ^ 52 + F ≠ 0 := by omega
  rw [round_bf16_bits rm _ h0]
  simp only [Exact.top, hlen]
  have hq : (E : Int) - 1075 + ((53 : Nat) : Int) - 8 = (E : Int) - 1030 := by omega
  rw [hq, roundMag_of_lt _ _ _ (show (E : Int) - 1075 < E - 1030 by omega)]
  have hk : ((E : Int) - 1030 - (E - 1075)).toNat = 45 := by omega
  rw [hk]
  have hmU := roundShift_le rm s (2 ^ 52 + F) 45 (by omega)
  rw [hlen] at hmU
  simp only [cmpAbs_maxBf16_of_le s (show (roundShift rm s (2 ^ 52 + F) 45).1 ≤ 256 by
    simpa using hmU) (show (E : Int) - 1030 ≤ 120 by omega)]
  by_cases hE : E < 897
  · have hf :
        decide ((E : Int) - 1030 = 120 ∧ (roundShift rm s (2 ^ 52 + F) 45).1 = 256) = false := by
      simp only [decide_eq_false_iff_not, not_and]; intro h; omega
    have hmx : max ((E : Int) - 1030) (-133) = -133 := by omega
    simp only [hf, Bool.false_eq_true, ↓reduceIte, hmx, hE, show ¬ E ≥ 897 by omega, Nat.zero_add]
    rw [roundMag_of_lt _ _ _ (show (E : Int) - 1075 < -133 by omega)]
    have ht : (-133 - ((E : Int) - 1075)).toNat = 942 - E := by omega
    rw [ht]
    have hm := roundShift_le rm s (2 ^ 52 + F) (942 - E) (by omega)
    rw [hlen] at hm
    have h128 : 2 ^ (53 - (942 - E)) ≤ 2 ^ 7 := Nat.pow_le_pow_right (by decide) (by omega)
    generalize roundShift rm s (2 ^ 52 + F) (942 - E) = R at *
    obtain ⟨m, b⟩ := R
    simp only at hm ⊢
    have hlt : ¬ m ≥ 0x7f80 := by omega
    simp only [hlt, ↓reduceIte]
    by_cases hm0 : m = 0
    · simp [hm0]
    · simp only [hm0, ↓reduceIte]
      congr 1
      omega
  · have hmx : max ((E : Int) - 1030) (-133) = (E : Int) - 1030 := by omega
    simp only [hmx, hE, ↓reduceIte, show E ≥ 897 by omega]
    rw [roundMag_of_lt _ _ _ (show (E : Int) - 1075 < E - 1030 by omega), hk]
    have h52 : 2 ^ 52 / 2 ^ 45 ≤ (2 ^ 52 + F) / 2 ^ 45 := Nat.div_le_div_right (by omega)
    have hlo : 128 ≤ (roundShift rm s (2 ^ 52 + F) 45).1 := by
      unfold roundShift; simp only at h52 ⊢; omega
    generalize roundShift rm s (2 ^ 52 + F) 45 = R at *
    obtain ⟨m, b⟩ := R
    simp only at hmU hlo ⊢
    have hm : m ≤ 256 := by simpa using hmU
    by_cases hov : (E : Int) - 1030 = 120 ∧ m = 256
    · obtain ⟨hE', rfl⟩ := hov
      have : (E - 897) * 128 + 256 ≥ 0x7f80 := by omega
      simp only [hE', and_self, decide_true, ↓reduceIte, this]
    · have : ¬ (E - 897) * 128 + m ≥ 0x7f80 := by omega
      simp only [hov, decide_false, Bool.false_eq_true, ↓reduceIte, this,
        show m ≠ 0 by omega]
      congr 1
      omega


/-- `narrow` (`mixed_bf16.cpp`, anonymous namespace): finite FP64 bits to BF16 in the guest
rounding `rounding` (`MODE.FP_ROUND`: 0 nearest even, 1 toward +∞, 2 toward −∞, 3 toward zero),
with gradual underflow: magnitudes below `2^-134` (biased exponent below 889) give the signed zero
or, rounding away from zero, the smallest subnormal; overflow gives infinity, or the largest
finite value when rounding toward zero or toward the other infinity. The masks and shifts of
`bits` are arithmetic on `bits.toNat` (sign bit 63, exponent bits 52..62, fraction bits 0..51),
and `sign | x` is a sum (disjoint bits). It is `round .bf16` of the FP64 value
(`narrow_eq_round`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:29-55 @ e74d2436 -/
def narrow (bits : BitVec 64) (rounding : Nat) : BitVec 16 :=
  let exponent := bits.toNat / 2 ^ 52 % 2048
  let negative := decide (2 ^ 63 ≤ bits.toNat)
  let sign := if negative then 0x8000 else 0
  let away := rounding == if negative then 2 else 1
  let overflow := if rounding != 0 && !away then 0x7f7f else 0x7f80
  if exponent < 889 then
    BitVec.ofNat 16 (sign + if away && bits.toNat % 2 ^ 63 != 0 then 1 else 0)
  else if exponent > 1150 then BitVec.ofNat 16 (sign + overflow)
  else
    let shift := if exponent < 897 then 942 - exponent else 45
    let significand := bits.toNat % 2 ^ 52 + 2 ^ 52
    let result := significand / 2 ^ shift + if exponent ≥ 897 then (exponent - 897) * 128 else 0
    let remainder := significand % 2 ^ shift
    let halfway := 2 ^ (shift - 1)
    let up := if rounding != 0 then away && remainder != 0
      else decide (remainder > halfway) || (remainder == halfway && result % 2 == 1)
    let result := result + if up then 1 else 0
    BitVec.ofNat 16 (sign + if result ≥ 0x7f80 then overflow else result)

/-- `narrow` is `round .bf16` of the finite FP64 value in the guest rounding, for every finite
encoding (biased exponent other than 2047) and every rounding field. -/
theorem narrow_eq_round (bits : BitVec 64) {r : Nat} (hr : r < 4)
    (hfin : bits.toNat / 2 ^ 52 % 2048 ≠ 2047) :
    narrow bits r = (round .bf16 { mode := .ofField r } (Format.f64.finiteValue bits)).bits := by
  have hr4 : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
  have haway : ∀ neg : Bool,
      (r == if neg then 2 else 1) = (RoundingMode.ofField r).awayFromZero neg := by
    intro neg; rcases hr4 with rfl | rfl | rfl | rfl <;> cases neg <;> rfl
  have hovf : ∀ neg : Bool, (if (r != 0 && !(r == if neg then 2 else 1)) = true then 0x7f7f
      else 0x7f80 : Nat) =
        if (RoundingMode.ofField r).overflowsToInf neg then 0x7f80 else 0x7f7f := by
    intro neg; rcases hr4 with rfl | rfl | rfl | rfl <;> cases neg <;> rfl
  have hup : ∀ (neg : Bool) (kept rest half extra : Nat), extra % 2 = 0 →
      (if (r != 0) = true then (r == if neg then 2 else 1) && rest != 0
        else decide (rest > half) || (rest == half && (kept + extra) % 2 == 1)) =
      roundsUp (.ofField r) neg kept rest half := by
    intro neg kept rest half extra he
    have hp : (kept + extra) % 2 = kept % 2 := by omega
    rcases hr4 with rfl | rfl | rfl | rfl <;> cases neg <;>
      simp [roundsUp, RoundingMode.ofField, hp]
  unfold narrow
  rw [f64_finiteValue]
  have hmod : bits.toNat % 2 ^ 63 = bits.toNat / 2 ^ 52 % 2048 * 2 ^ 52 + bits.toNat % 2 ^ 52 := by
    have h := @Nat.mod_mul (2 ^ 52) (2 ^ 11) bits.toNat
    rw [← Nat.pow_add] at h
    simp only [Nat.reduceAdd, Nat.reducePow] at h ⊢
    omega
  simp only [hmod]
  have hF : bits.toNat % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (Nat.two_pow_pos _)
  generalize bits.toNat / 2 ^ 52 % 2048 = E at *
  generalize bits.toNat % 2 ^ 52 = F at *
  generalize decide (2 ^ 63 ≤ bits.toNat) = s
  by_cases h1 : E < 889
  · simp only [h1, ↓reduceIte, haway]
    by_cases hE0 : E = 0
    · subst hE0
      by_cases hF0 : F = 0
      · subst hF0
        simp only [↓reduceIte, Nat.zero_mul, Nat.add_zero, bne_self_eq_false, Bool.and_false,
          Bool.false_eq_true]
        rw [round_bf16_zero]; rfl
      · simp only [↓reduceIte]
        have hl : bitLen F ≤ 52 := (bitLen_le_iff _ _).2 hF
        rw [round_bf16_tiny _ s hF0 (by omega)]
        simp only [Nat.zero_mul, Nat.zero_add, show (F != 0) = true by simpa using hF0,
          Bool.and_true]
        rfl
    · simp only [hE0, ↓reduceIte]
      have hl : bitLen (2 ^ 52 + F) = 53 := bitLen_eq_of (by omega) (by omega)
      rw [round_bf16_tiny _ s (by omega) (by omega)]
      have : (E * 2 ^ 52 + F != 0) = true := by
        have : 2 ^ 52 ≤ E * 2 ^ 52 := Nat.le_mul_of_pos_left _ (by omega)
        simp only [bne_iff_ne, ne_eq]; omega
      simp only [this, Bool.and_true]
      rfl
  · have hE0 : E ≠ 0 := by omega
    simp only [h1, hE0, ↓reduceIte]
    by_cases h2 : E > 1150
    · have hl : bitLen (2 ^ 52 + F) = 53 := bitLen_eq_of (by omega) (by omega)
      simp only [h2, ↓reduceIte]
      rw [round_bf16_overflow _ s hl (by omega), hovf]
      rfl
    · simp only [h2, ↓reduceIte]
      rw [round_bf16_mid _ s hF (by omega) (by omega)]
      simp only [Nat.add_comm F]
      generalize ht : (if E < 897 then 942 - E else 45) = t
      have hx : (if E ≥ 897 then (E - 897) * 128 else 0) % 2 = 0 := by split <;> omega
      generalize (if E ≥ 897 then (E - 897) * 128 else 0) = extra at *
      rw [hup s _ _ _ extra hx, hovf]
      simp only [roundShift]
      show BitVec.ofNat 16 _ = BitVec.ofNat 16 _
      congr 1
      have hc : ∀ u : Nat,
          (2 ^ 52 + F) / 2 ^ t + extra + u = extra + ((2 ^ 52 + F) / 2 ^ t + u) := by
        intro u; omega
      simp only [hc]
      rfl


/-! ## Host FP64 arithmetic of finite FP32 sources -/

/-- The FP32 bits are finite (`(x & 0x7fffffff) < 0x7f800000`, the complement of upstream's
`special` test). -/
def FiniteF32 (x : BitVec 32) : Prop := x &&& 0x7fffffff < 0x7f800000

theorem finiteF32_iff (a : BitVec 32) : FiniteF32 a ↔ a.toNat &&& (2 ^ 31 - 1) < 0x7f800000 := by
  unfold FiniteF32
  rw [BitVec.lt_def, BitVec.toNat_and]
  rfl

theorem decode_f32_of_finite {a : BitVec 32} (ha : FiniteF32 a) :
    Format.f32.decode a = .finite (Format.f32.finiteValue a) := by
  have h := (finiteF32_iff a).1 ha
  have e : @BitVec.toNat Format.f32.width a = a.toNat := rfl
  rw [Host.decode_f32 a (by rw [e]; omega), e]
  simp only [show ¬ (a.toNat &&& (2 ^ 31 - 1) = 0x7f800000) by omega, ↓reduceIte]
  exact congrArg Value.finite (Format.finiteValue_f32 a).symm

/-- A finite FP32 value widened to FP64 (`double(x)`, `cvtss2sd`) decodes to the same value. -/
theorem decode_convert_f32_f64 {a : BitVec 32} (ha : FiniteF32 a) :
    ∃ v, Format.f64.decode (Host.convert .f32 .f64 a) = .finite v ∧
      v.Equiv (Format.f32.finiteValue a) := by
  unfold Host.convert
  rw [decode_f32_of_finite ha]
  dsimp only
  unfold Host.roundRne
  have hr := Format.finiteValue_range .f32 a
  have hE : Format.f32.emin - Format.f32.manBits = -149 := by decide
  have hT : ((2 ^ Format.f32.expBits : Nat) : Int) - Format.f32.bias = 129 := by decide
  rw [hE, hT] at hr
  have hs : (Format.f32.finiteValue a).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 a
  generalize Format.f32.finiteValue a = v at hr hs ⊢
  by_cases h0 : v.sig = 0
  · exact ⟨_, Format.isIeee_f64.decode_round_zero {} h0, Exact.equiv_of_zero rfl h0 rfl⟩
  · have hl : bitLen v.sig ≤ 24 := (bitLen_le_iff _ _).2 hs
    refine ⟨_, Format.isIeee_f64.decode_round_fits {} rfl h0
      (by show bitLen v.sig ≤ 53; omega)
      (by simp only [Format.emin, Format.f64, Bool.cond_true]; omega)
      (by simp only [Format.expAllOnes, Format.f64]; omega), ?_⟩
    apply Exact.equiv_rescale
    simp only [Exact.top, Format.emin, Format.f64, Bool.cond_true] at hr ⊢
    omega


/-- No NaN operand: the NaN rule selects nothing. -/
theorem select_finite {f : Format} (r : NaNRule f) {x y : BitVec f.width} {u v : Exact}
    (hx : f.decode x = .finite u) (hy : f.decode y = .finite v) : r.select [x, y] = none := by
  unfold NaNRule.select
  simp [List.find?, Format.isNaN_of_decode hx, Format.isNaN_of_decode hy]

/-- A finite FP64 value of at most 53 significant bits in the FMA range decodes to itself. -/
theorem decode_round_f64_fits {y : Exact} (hlen : bitLen y.sig ≤ 53) (hlo : -1074 ≤ y.exp)
    (hhi : y.top ≤ 1024) :
    ∃ v, Format.f64.decode (round .f64 {} y).bits = .finite v ∧ v.Equiv y := by
  by_cases h0 : y.sig = 0
  · exact ⟨_, Format.isIeee_f64.decode_round_zero {} h0, Exact.equiv_of_zero rfl h0 rfl⟩
  · refine ⟨_, Format.isIeee_f64.decode_round_fits {} rfl h0 hlen
      (by simp only [Format.emin, Format.f64, Bool.cond_true]; omega)
      (by simp only [Format.expAllOnes, Format.f64]; omega), ?_⟩
    apply Exact.equiv_rescale
    simp only [Exact.top, Format.emin, Format.f64, Bool.cond_true] at hhi ⊢
    omega

/-- The host product of two finite FP32 values widened to FP64 (`double(x) * double(y)`) is
exact: 48 significant bits at an exponent of at least `-298`. -/
theorem decode_hostProduct {a b : BitVec 32} (ha : FiniteF32 a) (hb : FiniteF32 b) :
    ∃ v, Format.f64.decode (Host.mul .f64 (Host.convert .f32 .f64 a)
        (Host.convert .f32 .f64 b)) = .finite v ∧
      v.Equiv ((Format.f32.finiteValue a).mul (Format.f32.finiteValue b)) := by
  obtain ⟨u, hu, hue⟩ := decode_convert_f32_f64 ha
  obtain ⟨w, hw, hwe⟩ := decode_convert_f32_f64 hb
  unfold Host.mul
  rw [select_finite _ hu hw, hu, hw]
  dsimp only
  unfold Host.roundRne
  rw [round_congr_equiv .f64 {} (Exact.mul_equiv hue hwe)]
  have hra := Format.finiteValue_range .f32 a
  have hrb := Format.finiteValue_range .f32 b
  have hE : Format.f32.emin - Format.f32.manBits = -149 := by decide
  have hT : ((2 ^ Format.f32.expBits : Nat) : Int) - Format.f32.bias = 129 := by decide
  rw [hE, hT] at hra hrb
  have hsa : (Format.f32.finiteValue a).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 a
  have hsb : (Format.f32.finiteValue b).sig < 2 ^ 24 := Format.finiteValue_sig_lt .f32 b
  have htop := Exact.top_mul_le (Format.f32.finiteValue a) (Format.f32.finiteValue b)
  generalize Format.f32.finiteValue a = A at *
  generalize Format.f32.finiteValue b = B at *
  have hp : A.sig * B.sig ≤ 2 ^ 48 := by
    have := Nat.mul_le_mul (Nat.le_of_lt hsa) (Nat.le_of_lt hsb); omega
  exact decode_round_f64_fits ((bitLen_le_iff _ _).2 (by show A.sig * B.sig < 2 ^ 53; omega))
    (by show -1074 ≤ A.exp + B.exp; omega) (by show (A.mul B).top ≤ 1024; omega)

/-- `double(x) * double(y) + double(z)` on the host: the exact `x * y + z` rounded to nearest
FP64 (the product is exact, `decode_hostProduct`). -/
theorem hostSum_eq {a b c : BitVec 32} (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    Host.add .f64 (Host.mul .f64 (Host.convert .f32 .f64 a) (Host.convert .f32 .f64 b))
        (Host.convert .f32 .f64 c) =
      (round .f64 {} (Exact.fma .nearestEven (Format.f32.finiteValue a) (Format.f32.finiteValue b)
        (Format.f32.finiteValue c))).bits := by
  obtain ⟨p, hp, hpe⟩ := decode_hostProduct ha hb
  obtain ⟨z, hz, hze⟩ := decode_convert_f32_f64 hc
  unfold Host.add
  rw [select_finite _ hp hz, hp, hz]
  dsimp only
  unfold Host.roundRne
  rw [round_congr_equiv .f64 {} (Exact.add_equiv .nearestEven hpe hze)]
  rfl


/-! ## The Compatibility path (`mixed_bf16_value`, lines 143-168) -/

/-- Lines 147-152 of `mixed_bf16_value`: from the host product `product`, the widened addend `z`
and their host sum `sum`, TwoSum recovers the residual `error` of the sum, and an even `sum` with
a nonzero residual moves one FP64 encoding step toward it (`bits ± 1`, across a binade when the
fraction is zero).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:147-152 @ e74d2436 -/
def twoSumNudge (product z sum : BitVec 64) : BitVec 64 :=
  let virtualZ : BitVec 64 := Host.sub .f64 sum product
  let error : BitVec 64 := Host.add .f64 (Host.sub .f64 product (Host.sub .f64 sum virtualZ))
    (Host.sub .f64 z virtualZ)
  if Host.ne .f64 error 0 && !sum.getLsbD 0 then
    if (sum ^^^ error).msb then sum - 1 else sum + 1
  else sum

/-- Lines 145-152: the FP64 intermediate of finite FP32 sources before the zero-sign fix:
`double(x) * double(y)` (exact), its host sum with `double(z)`, then `twoSumNudge`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:145-152 @ e74d2436 -/
def compatF64 (a b c : BitVec 32) : BitVec 64 :=
  let product := Host.mul .f64 (Host.convert .f32 .f64 a) (Host.convert .f32 .f64 b)
  let z := Host.convert .f32 .f64 c
  twoSumNudge product z (Host.add .f64 product z)

/-- Lines 153-158: a zero intermediate gets the sign of the IEEE exact-zero rule in the guest
rounding `rounding` (the product's sign when the addend is a zero of that sign, else `-0` only
rounding toward −∞).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:153-158 @ e74d2436 -/
def compatBits (rounding : Nat) (a b c : BitVec 32) : BitVec 64 :=
  let bits := compatF64 a b c
  if bits &&& 0x7fffffffffffffff = 0 then
    let negativeProduct := (a ^^^ b).msb
    let matchingZeros := c &&& 0x7fffffff == 0 && negativeProduct == c.msb
    if (if matchingZeros then negativeProduct else rounding == 2) then 0x8000000000000000 else 0
  else bits

/-- Lines 143-168: the Compatibility BF16 result (low 16 bits) of finite FP32 sources: the FP64
intermediate (`compatBits`), CLAMP on its value (`<= 0` gives `+0`, `> 1` gives 1.0), then
`narrow` in the guest rounding.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:143-168 @ e74d2436 -/
def compatValue (rounding : Nat) (clamp : Bool) (a b c : BitVec 32) : BitVec 32 :=
  let bits := compatBits rounding a b c
  if clamp && Host.le .f64 bits 0 then 0
  else if clamp && Host.gt .f64 bits 0x3ff0000000000000 then 0x3f80
  else BitVec.setWidth 32 (narrow bits rounding)

/-- The exact `a * b + c` of FP32 encodings in rounding `rm` (which decides only the sign of an
exact zero). -/
abbrev exactFma (rm : RoundingMode) (a b c : BitVec 32) : Exact :=
  Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b) (Format.f32.finiteValue c)

/-- **P37 premise (not proved).** For finite FP32 sources, upstream's TwoSum and nudge
(`twoSumNudge`, `mixed_bf16.cpp:147-152`) applied to the host sum `s`, the exact `a * b + c`
rounded to nearest FP64 (proved: `hostSum_eq`), give the FP64 encoding of the exact sum rounded to
odd at 53 bits: TwoSum's residual is the exact `x - s`, and moving an even `s` one encoding step
toward a nonzero residual (across a binade at a power of two) is round to odd. The significand
step at a fixed quantum is `RjArith.Float.jam_of_near`; TwoSum exactness under host round to
nearest and the encoding step are what is assumed. An exact zero sum is included (its encoding is
the zero of the round-to-nearest sign, and `twoSumNudge` leaves it). Theorems that tie the
Compatibility BF16 mixed FMA to `round .bf16` take this as a hypothesis
(`compatValue_eq`, `mixedBf16Value_compat`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:143-152 @ e74d2436 -/
def MixedBf16CompatRoundOdd : Prop :=
  ∀ a b c : BitVec 32, FiniteF32 a → FiniteF32 b → FiniteF32 c →
    twoSumNudge (Host.mul .f64 (Host.convert .f32 .f64 a) (Host.convert .f32 .f64 b))
        (Host.convert .f32 .f64 c) (round .f64 {} (exactFma .nearestEven a b c)).bits =
      (round .f64 {} ((exactFma .nearestEven a b c).roundOdd 53)).bits

/-- The FP64 encoding (`BitVec 64`) of `x` rounded to nearest. -/
def f64Bits (x : Exact) : BitVec 64 := (round .f64 {} x).bits

/-- Under the premise, lines 145-152 compute the round-to-odd FP64 encoding of the exact sum. -/
theorem compatF64_eq (hP : MixedBf16CompatRoundOdd) {a b c : BitVec 32} (ha : FiniteF32 a)
    (hb : FiniteF32 b) (hc : FiniteF32 c) :
    compatF64 a b c = f64Bits ((exactFma .nearestEven a b c).roundOdd 53) := by
  unfold compatF64
  dsimp only
  rw [hostSum_eq ha hb hc]
  exact hP a b c ha hb hc


/-! ### Zero sign (lines 153-158) -/

theorem f64Bits_zero (n : Bool) (e : Int) :
    f64Bits ⟨n, 0, e⟩ = if n then 0x8000000000000000 else 0 := by
  unfold f64Bits round roundSigned; cases n <;> rfl

theorem shiftLeft_eq_zero_iff (s k : Nat) : s <<< k = 0 ↔ s = 0 := by
  rw [Nat.shiftLeft_eq]; simp [Nat.mul_eq_zero]

/-- The rounding mode of `Exact.add` decides only the sign of an exact zero. -/
theorem add_eq_of_sig_ne_zero (rm rm' : RoundingMode) (P C : Exact)
    (h : (Exact.add rm P C).sig ≠ 0) : Exact.add rm P C = Exact.add rm' P C := by
  unfold Exact.add at *
  dsimp only at *
  split
  · rfl
  · split
    · rfl
    · split
      · rfl
      · rename_i h1 h2 h3; exfalso; apply h; simp [h1, h2, h3]

theorem add_sig (rm rm' : RoundingMode) (P C : Exact) :
    (Exact.add rm P C).sig = (Exact.add rm' P C).sig := by
  unfold Exact.add
  dsimp only
  split
  · rfl
  · split
    · rfl
    · split <;> rfl

/-- The sign of an exact zero sum. -/
theorem add_zero_neg (rm : RoundingMode) (P C : Exact) (h0 : (Exact.add rm P C).sig = 0) :
    (Exact.add rm P C).neg =
      if (C.sig == 0 && P.neg == C.neg) then P.neg else rm == .towardNeg := by
  unfold Exact.add Exact.align at *
  dsimp only at *
  have hB := shiftLeft_eq_zero_iff C.sig (C.exp - min P.exp C.exp).toNat
  generalize P.sig <<< (P.exp - min P.exp C.exp).toNat = A at *
  generalize C.sig <<< (C.exp - min P.exp C.exp).toNat = B at *
  by_cases hn : P.neg = C.neg
  · have hb : (P.neg == C.neg) = true := beq_iff_eq.2 hn
    simp only [hb, ↓reduceIte] at h0 ⊢
    have hB0 : B = 0 := by omega
    simp [hB.1 hB0, hn]
  · have hb : (P.neg == C.neg) = false := by simpa using hn
    simp only [hb, Bool.false_eq_true, ↓reduceIte, Bool.and_false] at h0 ⊢
    by_cases h1 : B < A
    · simp only [h1, ↓reduceIte] at h0; omega
    · simp only [h1, ↓reduceIte] at h0 ⊢
      by_cases h2 : A < B
      · simp only [h2, ↓reduceIte] at h0; omega
      · simp only [h2, ↓reduceIte]

theorem f32_sig_eq_zero_iff (c : BitVec 32) :
    (Format.f32.finiteValue c).sig = 0 ↔ c &&& 0x7fffffff = 0 := by
  have h1 : Format.f32.finiteValue c = Format.finiteValueF32 c.toNat := Format.finiteValue_f32 c
  rw [h1, Host.finiteValueF32_sig_eq_zero, ← BitVec.toNat_inj, BitVec.toNat_and]
  rfl

theorem f32_neg (c : BitVec 32) : (Format.f32.finiteValue c).neg = c.msb := by
  rw [msb_eq_neg]; exact Format.finiteValue_neg .f32 c

/-- An exact zero `a * b + c` of FP32 values has the sign of lines 154-158: the product's sign
when `c` is a zero of that sign, else negative only rounding toward −∞ (IEEE 754 §6.3). -/
theorem exactFma_zero_neg (rm : RoundingMode) (a b c : BitVec 32)
    (h0 : (exactFma rm a b c).sig = 0) :
    (exactFma rm a b c).neg =
      if (c &&& 0x7fffffff == 0 && (a ^^^ b).msb == c.msb) then (a ^^^ b).msb
      else rm == .towardNeg := by
  have hPn : ((Format.f32.finiteValue a).mul (Format.f32.finiteValue b)).neg = (a ^^^ b).msb := by
    show ((Format.f32.finiteValue a).neg != (Format.f32.finiteValue b).neg) = _
    rw [BitVec.msb_xor, f32_neg, f32_neg]
  have hCz : (c &&& 0x7fffffff == 0) = ((Format.f32.finiteValue c).sig == 0) := by
    rw [Bool.eq_iff_iff]; simp only [beq_iff_eq]; exact (f32_sig_eq_zero_iff c).symm
  unfold exactFma Exact.fma at *
  rw [add_zero_neg rm _ _ h0, hCz, ← hPn, ← f32_neg c]

theorem f64Bits_of_sig_eq_zero {x : Exact} (h : x.sig = 0) :
    f64Bits x = if x.neg then 0x8000000000000000 else 0 := by
  obtain ⟨n, s, e⟩ := x
  simp only at h; subst h
  exact f64Bits_zero n e

theorem ofField_towardNeg {r : Nat} (hr : r < 4) :
    (RoundingMode.ofField r == .towardNeg) = (r == 2) := by
  have : r = 0 ∨ r = 1 ∨ r = 2 ∨ r = 3 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> rfl

theorem exactFma_sig (rm rm' : RoundingMode) (a b c : BitVec 32) :
    (exactFma rm a b c).sig = (exactFma rm' a b c).sig :=
  add_sig rm rm' _ _

theorem exactFma_eq_of_sig_ne_zero (rm rm' : RoundingMode) {a b c : BitVec 32}
    (h : (exactFma rm a b c).sig ≠ 0) : exactFma rm a b c = exactFma rm' a b c :=
  add_eq_of_sig_ne_zero rm rm' _ _ h

theorem exactFma_range (rm : RoundingMode) (a b c : BitVec 32) :
    -298 ≤ (exactFma rm a b c).exp ∧ (exactFma rm a b c).top ≤ 259 := by
  dsimp only [exactFma]
  have hE : Format.f32.emin - Format.f32.manBits = -149 := by decide
  have hT : ((2 ^ Format.f32.expBits : Nat) : Int) - Format.f32.bias = 129 := by decide
  have ha := Format.finiteValue_range .f32 a
  have hb := Format.finiteValue_range .f32 b
  have hc := Format.finiteValue_range .f32 c
  rw [hE, hT] at ha hb hc
  have := Exact.fma_range rm (L := -149) (U := 129) (by decide) (by decide) ha hb hc
  exact ⟨by omega, by omega⟩

theorem roundOdd53_sig_ne_zero {x : Exact} (h0 : x.sig ≠ 0) : (x.roundOdd 53).sig ≠ 0 := by
  obtain ⟨_, hlen, _⟩ := Exact.roundOdd_spec (p := 53) (by decide) h0
  intro h; rw [h] at hlen; simp [bitLen] at hlen

/-- The FP64 encoding of the round-to-odd exact FMA decodes to that value. -/
theorem decode_roundOdd (rm : RoundingMode) (a b c : BitVec 32) :
    ∃ v, Format.f64.decode (f64Bits ((exactFma rm a b c).roundOdd 53)) = .finite v ∧
      v.Equiv ((exactFma rm a b c).roundOdd 53) := by
  unfold f64Bits
  have hr := exactFma_range rm a b c
  generalize exactFma rm a b c = x at *
  by_cases h0 : x.sig = 0
  · rw [Exact.roundOdd_zero h0]
    exact decode_round_f64_fits (by rw [h0]; simp [bitLen]) (by omega)
      (by simp only [Exact.top, h0] at hr ⊢; omega)
  · obtain ⟨hexp, hlen, htop⟩ := Exact.roundOdd_spec (p := 53) (by decide) h0
    have := Exact.exp_lt_top h0
    exact decode_round_f64_fits (by omega) (by omega) (by omega)

theorem f64_mask_eq_zero {bits : BitVec 64} {v : Exact} (h : Format.f64.decode bits = .finite v)
    (hz : bits &&& 0x7fffffffffffffff = 0) : v.sig = 0 := by
  rw [← Format.finiteValue_of_decode h, f64_finiteValue]
  have hn : bits.toNat % 2 ^ 63 = 0 := by
    have := congrArg BitVec.toNat hz
    rw [BitVec.toNat_and] at this
    rw [← Nat.and_two_pow_sub_one_eq_mod]; exact this
  have h1 : bits.toNat / 2 ^ 52 % 2048 = 0 := by
    rw [show (2048 : Nat) = 2 ^ 11 from rfl, ← Nat.mod_mul_right_div_self, ← Nat.pow_add]
    simp [hn]
  have h2 : bits.toNat % 2 ^ 52 = 0 := by
    rw [← Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow 2 (show 52 ≤ 63 by omega)), hn]
  simp [h1, h2]

theorem f64_exp_ne_of_decode {bits : BitVec 64} {v : Exact}
    (h : Format.f64.decode bits = .finite v) : bits.toNat / 2 ^ 52 % 2048 ≠ 2047 := by
  have hn := Format.isNaN_of_decode h
  have hi : Format.f64.isInf bits = false := by
    unfold Format.decode at h
    split at h
    · cases h
    · split at h
      · cases h
      · simp_all
  have he : Format.f64.expField bits = bits.toNat / 2 ^ 52 % 2048 := by
    show bits.toNat % 2 ^ (11 + 52) / 2 ^ 52 = _
    rw [Nat.pow_add, Nat.mul_comm, Nat.mod_mul_right_div_self]
  rw [← he]
  intro h2
  have hfa : Format.f64.expAllOnes = 2047 := rfl
  unfold Format.isNaN at hn
  unfold Format.isInf at hi
  simp only [show Format.f64.specials = .ieee from rfl, h2, hfa] at hn hi
  cases hf : Format.f64.fracField bits == 0 <;> simp_all

/-- Under the premise, lines 145-158 compute the round-to-odd FP64 encoding of the exact sum in
the guest rounding (whose zero sign lines 153-158 restore). -/
theorem compatBits_eq (hP : MixedBf16CompatRoundOdd) {r : Nat} (hr : r < 4) {a b c : BitVec 32}
    (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    compatBits r a b c = f64Bits ((exactFma (.ofField r) a b c).roundOdd 53) := by
  unfold compatBits
  simp only [compatF64_eq hP ha hb hc]
  by_cases h0 : (exactFma .nearestEven a b c).sig = 0
  · have h0' : (exactFma (.ofField r) a b c).sig = 0 := by
      rw [exactFma_sig _ .nearestEven]; exact h0
    simp only [Exact.roundOdd_zero h0, Exact.roundOdd_zero h0', f64Bits_of_sig_eq_zero h0,
      f64Bits_of_sig_eq_zero h0', exactFma_zero_neg _ a b c h0', ofField_towardNeg hr]
    have hz : ∀ n : Bool,
        ((if n then (0x8000000000000000 : BitVec 64) else 0) &&& 0x7fffffffffffffff) = 0 := by
      intro n; cases n <;> decide
    simp only [hz, ↓reduceIte]
  · rw [exactFma_eq_of_sig_ne_zero (.ofField r) .nearestEven
      (by rw [exactFma_sig _ .nearestEven]; exact h0)]
    obtain ⟨v, hd, hv⟩ := decode_roundOdd .nearestEven a b c
    have hnz : ¬(f64Bits ((exactFma .nearestEven a b c).roundOdd 53) &&&
        0x7fffffffffffffff = 0) :=
      fun h => roundOdd53_sig_ne_zero h0 ((hv.sig_eq_zero).1 (f64_mask_eq_zero hd h))
    simp only [hnz, ↓reduceIte]

/-! ### CLAMP (lines 159-167) -/

theorem compare_mul_two_pow (a b k : Nat) : compare (a * 2 ^ k) (b * 2 ^ k) = compare a b := by
  have hk := Nat.two_pow_pos k
  rcases Nat.lt_trichotomy a b with h | h | h
  · rw [Nat.compare_eq_lt.2 h, Nat.compare_eq_lt.2 (Nat.mul_lt_mul_of_pos_right h hk)]
  · subst h; simp
  · rw [Nat.compare_eq_gt.2 h, Nat.compare_eq_gt.2 (Nat.mul_lt_mul_of_pos_right h hk)]

theorem compare_beq_gt (a b : Nat) : (compare a b == .gt) = decide (b < a) := by
  rcases Nat.lt_trichotomy a b with h | h | h
  · simp [Nat.compare_eq_lt.2 h, Nat.not_lt.2 (Nat.le_of_lt h)]
  · subst h; simp
  · simp [Nat.compare_eq_gt.2 h, h]

theorem compare_beq_lt (a b : Nat) : (compare a b == .lt) = decide (a < b) := by
  rcases Nat.lt_trichotomy a b with h | h | h
  · simp [Nat.compare_eq_lt.2 h, h]
  · subst h; simp
  · simp [Nat.compare_eq_gt.2 h, Nat.not_lt.2 (Nat.le_of_lt h)]

/-- `cmpAbs` of nonzero values compares their significands at any common exponent. -/
theorem cmpAbs_eq_compare {x y : Exact} (hx : x.sig ≠ 0) (hy : y.sig ≠ 0) {E : Int}
    (hEx : E ≤ x.exp) (hEy : E ≤ y.exp) :
    x.cmpAbs y = compare (x.rescale E).sig (y.rescale E).sig := by
  have hX : bitLen (x.rescale E).sig = bitLen x.sig + (x.exp - E).toNat :=
    bitLen_mul_two_pow hx _
  have hY : bitLen (y.rescale E).sig = bitLen y.sig + (y.exp - E).toNat :=
    bitLen_mul_two_pow hy _
  unfold Exact.cmpAbs
  simp only [hx, hy, ↓reduceIte]
  by_cases h1 : x.top < y.top
  · simp only [h1, ↓reduceIte]
    have hlt : (x.rescale E).sig < (y.rescale E).sig := by
      refine Nat.lt_of_not_le fun hge => ?_
      have := bitLen_mono hge
      unfold Exact.top at h1; omega
    exact (Nat.compare_eq_lt.2 hlt).symm
  · simp only [h1, ↓reduceIte]
    by_cases h2 : y.top < x.top
    · simp only [h2, ↓reduceIte]
      have hlt : (y.rescale E).sig < (x.rescale E).sig := by
        refine Nat.lt_of_not_le fun hge => ?_
        have := bitLen_mono hge
        unfold Exact.top at h2; omega
      exact (Nat.compare_eq_gt.2 hlt).symm
    · simp only [h2, ↓reduceIte]
      unfold Exact.align
      simp only [Exact.rescale, Nat.shiftLeft_eq]
      have ex : (x.exp - E).toNat =
          (x.exp - min x.exp y.exp).toNat + (min x.exp y.exp - E).toNat := by
        omega
      have ey : (y.exp - E).toNat =
          (y.exp - min x.exp y.exp).toNat + (min x.exp y.exp - E).toNat := by
        omega
      rw [ex, ey, Nat.pow_add, Nat.pow_add, ← Nat.mul_assoc, ← Nat.mul_assoc, compare_mul_two_pow]

theorem cmpAbs_congr {x x' y y' : Exact} (hx : x.Equiv x') (hy : y.Equiv y') (h1 : x.sig ≠ 0)
    (h2 : y.sig ≠ 0) : x.cmpAbs y = x'.cmpAbs y' := by
  have h1' : x'.sig ≠ 0 := mt hx.sig_eq_zero.2 h1
  have h2' : y'.sig ≠ 0 := mt hy.sig_eq_zero.2 h2
  have e1 := Int.min_le_left (min x.exp x'.exp) (min y.exp y'.exp)
  have e2 := Int.min_le_right (min x.exp x'.exp) (min y.exp y'.exp)
  have e3 := Int.min_le_left x.exp x'.exp
  have e4 := Int.min_le_right x.exp x'.exp
  have e5 := Int.min_le_left y.exp y'.exp
  have e6 := Int.min_le_right y.exp y'.exp
  generalize min (min x.exp x'.exp) (min y.exp y'.exp) = E at e1 e2
  rw [cmpAbs_eq_compare h1 h2 (E := E) (by omega) (by omega),
    cmpAbs_eq_compare h1' h2' (E := E) (by omega) (by omega),
    hx.rescale_eq (by omega) (by omega), hy.rescale_eq (by omega) (by omega)]

theorem cmpAbs_beq_lt {x y : Exact} (hx : x.sig ≠ 0) (hy : y.sig ≠ 0) :
    (x.cmpAbs y == .lt) = (y.cmpAbs x == .gt) := by
  rw [cmpAbs_eq_compare hx hy (Int.min_le_left x.exp y.exp) (Int.min_le_right x.exp y.exp),
    cmpAbs_eq_compare hy hx (Int.min_le_right x.exp y.exp) (Int.min_le_left x.exp y.exp),
    compare_beq_lt, compare_beq_gt]

theorem cmpAbs_of_top_gt {x y : Exact} (hx : x.sig ≠ 0) (hy : y.sig ≠ 0) (h : y.top < x.top) :
    x.cmpAbs y = .gt := by
  unfold Exact.cmpAbs; simp [hx, hy, h, Int.not_lt.2 (Int.le_of_lt h)]

theorem pow2_zero_sig : (Exact.pow2 0).sig ≠ 0 := by decide

theorem pow2_zero_top : (Exact.pow2 0).top = 1 := by
  simp [Exact.top, Exact.pow2, bitLen]

/-- Round to odd at 53 bits keeps the comparison of a magnitude with 1: the leading bit is kept,
and at the leading bit of 1 the sticky bit keeps an inexact value above 1. -/
theorem roundOdd_cmpAbs_one {x : Exact} (hx : x.sig ≠ 0) :
    ((x.roundOdd 53).cmpAbs (Exact.pow2 0) == .gt) = (x.cmpAbs (Exact.pow2 0) == .gt) := by
  obtain ⟨hexp, hlen, htop⟩ := Exact.roundOdd_spec (p := 53) (by decide) hx
  have hy := roundOdd53_sig_ne_zero hx
  have h1 := pow2_zero_sig
  have ht1 := pow2_zero_top
  by_cases hlo : x.top < 1
  · rw [Format.cmpAbs_of_top_lt hy h1 (by omega), Format.cmpAbs_of_top_lt hx h1 (by omega)]
  by_cases hhi : 1 < x.top
  · rw [cmpAbs_of_top_gt hy h1 (by omega), cmpAbs_of_top_gt hx h1 (by omega)]
  by_cases hA : x.top - ((53 : Nat) : Int) ≤ x.exp
  · rw [Exact.roundOdd_of_le hx hA,
      cmpAbs_congr (Exact.equiv_rescale x hA) (Exact.Equiv.refl _)
        (by rwa [ne_eq, Exact.rescale_sig_eq_zero]) h1]
  have hlt : x.exp < x.top - ((53 : Nat) : Int) := by omega
  have hs : x.sig < 2 ^ bitLen x.sig := lt_two_pow_bitLen _
  have hb : 2 ^ (bitLen x.sig - 1) ≤ x.sig := two_pow_bitLen_le hx
  rw [Exact.roundOdd_of_lt' hx hlt] at hy ⊢
  rw [cmpAbs_eq_compare hy h1 (E := -52) (by show -52 ≤ x.top - ((53 : Nat) : Int); omega)
      (by simp [Exact.pow2]),
    cmpAbs_eq_compare hx h1 (E := x.exp) (Int.le_refl _)
      (by simp [Exact.pow2]; unfold Exact.top at hlo; omega)]
  simp only [Exact.rescale, Exact.pow2]
  have e1 : (x.top - ((53 : Nat) : Int) - -52).toNat = 0 := by omega
  have e2 : ((0 : Int) - -52).toNat = 52 := by decide
  have e3 : (x.exp - x.exp).toNat = 0 := by omega
  have e4 : ((0 : Int) - x.exp).toNat = (x.top - ((53 : Nat) : Int) - x.exp).toNat + 52 := by
    omega
  rw [e1, e2, e3, e4, compare_beq_gt, compare_beq_gt]
  simp only [Nat.pow_zero, Nat.mul_one, Nat.one_mul, decide_eq_decide]
  generalize (x.top - ((53 : Nat) : Int) - x.exp).toNat = T
  have := mul_lt_jam_iff (t := T) (A := 2 ^ 51) (Y := x.sig)
  rw [← Nat.pow_succ', ← Nat.pow_add, show T + 1 + 51 = T + 52 by omega] at this
  exact this

theorem decode_zero : Format.f64.decode 0 = .finite ⟨false, 0, -1074⟩ := by decide +kernel

theorem decode_one : Format.f64.decode 0x3ff0000000000000 = .finite ⟨false, 2 ^ 52, -52⟩ := by
  decide +kernel

theorem le_zero_of_decode {B : BitVec 64} {v : Exact} (hd : Format.f64.decode B = .finite v) :
    Host.le .f64 B 0 = (v.sig == 0 || v.neg) := by
  unfold Host.le Host.eq Host.compare?
  rw [hd, decode_zero]
  simp only [Exact.cmp, Exact.cmpAbs]
  by_cases h : v.sig = 0
  · simp [h]
  · have h' : (v.sig != 0) = true := by simpa using h
    cases hn : v.neg <;> simp [h, h']

theorem gt_one_of_decode {B : BitVec 64} {v : Exact} (hd : Format.f64.decode B = .finite v) :
    Host.gt .f64 B 0x3ff0000000000000 = ((⟨false, 2 ^ 52, -52⟩ : Exact).cmp v == .lt) := by
  unfold Host.gt Host.lt Host.compare?
  rw [hd, decode_one]
  show (some ((⟨false, 2 ^ 52, -52⟩ : Exact).cmp v) == some .lt) = _
  cases Exact.cmp _ v <;> rfl

theorem one_equiv : (⟨false, 2 ^ 52, -52⟩ : Exact).Equiv (Exact.pow2 0) :=
  Exact.equiv_rescale (Exact.pow2 0) (E := -52) (by decide)

/-- FP64 `1.0 < v` for `v` the round-to-odd value of `x` is `x > 1`. -/
theorem cmp_one_eq {v x : Exact} (hv : v.Equiv (x.roundOdd 53)) :
    ((⟨false, 2 ^ 52, -52⟩ : Exact).cmp v == .lt) = (x.cmp (Exact.pow2 0) == .gt) := by
  by_cases h0 : x.sig = 0
  · have hv0 : v.sig = 0 := hv.sig_eq_zero.2 (by rw [Exact.roundOdd_zero h0]; exact h0)
    simp [Exact.cmp, Exact.cmpAbs, hv0, h0, Exact.pow2]
  · have hy0 := roundOdd53_sig_ne_zero h0
    have hv0 : v.sig ≠ 0 := mt hv.sig_eq_zero.1 hy0
    have hvn : v.neg = x.neg := hv.neg_eq.trans (Exact.roundOdd_neg 53 x)
    cases hn : x.neg
    · have hl : (⟨false, 2 ^ 52, -52⟩ : Exact).cmp v = (⟨false, 2 ^ 52, -52⟩ : Exact).cmpAbs v := by
        simp [Exact.cmp, hv0, hvn, hn]
      have hr : x.cmp (Exact.pow2 0) = x.cmpAbs (Exact.pow2 0) := by
        simp [Exact.cmp, h0, hn, Exact.pow2]
      rw [hl, hr, cmpAbs_congr one_equiv hv (by simp) hv0, cmpAbs_beq_lt pow2_zero_sig hy0,
        roundOdd_cmpAbs_one h0]
    · have h1 : (v.sig != 0) = true := by simpa using hv0
      have h2 : (x.sig != 0) = true := by simpa using h0
      simp [Exact.cmp, hv0, hvn, hn, h0, h1, h2, Exact.pow2]

/-- Under the premise, line 161's `value <= 0` is the mirror's `x` zero or negative. -/
theorem compat_le_zero (hP : MixedBf16CompatRoundOdd) {r : Nat} (hr : r < 4) {a b c : BitVec 32}
    (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    Host.le .f64 (compatBits r a b c) 0 =
      ((exactFma (.ofField r) a b c).sig == 0 || (exactFma (.ofField r) a b c).neg) := by
  rw [compatBits_eq hP hr ha hb hc]
  obtain ⟨v, hd, hv⟩ := decode_roundOdd (.ofField r) a b c
  rw [le_zero_of_decode hd]
  generalize exactFma (.ofField r) a b c = x at hv ⊢
  have hz : (v.sig == 0) = (x.sig == 0) := by
    rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq, hv.sig_eq_zero]
    by_cases h0 : x.sig = 0
    · rw [Exact.roundOdd_zero h0]
    · exact iff_of_false (roundOdd53_sig_ne_zero h0) h0
  rw [hz, hv.neg_eq, Exact.roundOdd_neg]

/-- Under the premise, line 164's `value > 1` is the mirror's `x > 1`. -/
theorem compat_gt_one (hP : MixedBf16CompatRoundOdd) {r : Nat} (hr : r < 4) {a b c : BitVec 32}
    (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    Host.gt .f64 (compatBits r a b c) 0x3ff0000000000000 =
      ((exactFma (.ofField r) a b c).cmp (Exact.pow2 0) == .gt) := by
  rw [compatBits_eq hP hr ha hb hc]
  obtain ⟨v, hd, hv⟩ := decode_roundOdd (.ofField r) a b c
  rw [gt_one_of_decode hd, cmp_one_eq hv]

/-- Under the premise, line 168's narrowing is the exact sum rounded once to BF16. -/
theorem compat_narrow (hP : MixedBf16CompatRoundOdd) {r : Nat} (hr : r < 4) {a b c : BitVec 32}
    (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    BitVec.setWidth 32 (narrow (compatBits r a b c) r) =
      BitVec.setWidth 32 ((round .bf16 { mode := .ofField r } (exactFma (.ofField r) a b c)).bits :
        BitVec 16) := by
  congr 1
  rw [compatBits_eq hP hr ha hb hc]
  obtain ⟨v, hd, _⟩ := decode_roundOdd (.ofField r) a b c
  rw [narrow_eq_round _ hr (f64_exp_ne_of_decode hd)]
  have := round_f64_roundOdd_fma_f32 .bf16 { mode := .ofField r } (by decide) (.ofField r) a b c
  dsimp only at this
  unfold f64Bits
  rw [this]

/-! ### End to end -/

/-- **P37, conditional on `MixedBf16CompatRoundOdd`.** Upstream's Compatibility path for finite
FP32 sources (lines 143-168) is the exact `a * b + c` in the guest rounding, CLAMPed on that
value, rounded once to BF16. -/
theorem compatValue_eq (hP : MixedBf16CompatRoundOdd) {r : Nat} (hr : r < 4) (clamp : Bool)
    {a b c : BitVec 32} (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    compatValue r clamp a b c =
      let x := exactFma (.ofField r) a b c
      if clamp && (x.sig == 0 || x.neg) then 0
      else if clamp && x.cmp (Exact.pow2 0) == .gt then 0x3f80
      else BitVec.setWidth 32 ((round .bf16 { mode := .ofField r } x).bits : BitVec 16) := by
  unfold compatValue
  simp only [compat_le_zero hP hr ha hb hc, compat_gt_one hP hr ha hb hc,
    compat_narrow hP hr ha hb hc]

/-- **P37 end to end, conditional on `MixedBf16CompatRoundOdd`.** For a BF16 destination,
Compatibility semantics, a guest rounding field `r` and finite FP32 sources, the mirror
`mixedBf16Value` (the exact `a * b + c` rounded once by `round .bf16`, after CLAMP) is upstream's
`mixed_bf16_value` (`compatValue`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:120-169 @ e74d2436 -/
theorem mixedBf16Value_compat (hP : MixedBf16CompatRoundOdd) {dst : Mixed.MixedDst}
    (hdst : dst ≠ .float) {flags : BitVec 64} (hsem : flags &&& semanticsMask = semCompatibility)
    {g : Amdgpu.GuestFp} {r : Nat} (hr : r < 4) (hg : g.rounding = .ofField r) (clamp bf16C : Bool)
    {a b c : BitVec 32} (ha : FiniteF32 a) (hb : FiniteF32 b) (hc : FiniteF32 c) :
    Mixed.mixedBf16Value dst flags g clamp bf16C a b c = compatValue r clamp a b c := by
  rw [compatValue_eq hP hr clamp ha hb hc]
  have hd : (dst == .float) = false := by simpa using hdst
  have hs : ∀ x : BitVec 32, FiniteF32 x → decide (x &&& 0x7fffffff ≥ 0x7f800000) = false :=
    fun x hx => decide_eq_false (BitVec.not_le.2 hx)
  unfold Mixed.mixedBf16Value
  simp only [hd, hs a ha, hs b hb, hs c hc, hsem, hg, bne_self_eq_false, Bool.or_false,
    Bool.false_eq_true, ↓reduceIte]

end RjArith.Amdgpu.Fp.MixedBf16Compat
