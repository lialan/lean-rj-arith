-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.HalfUnary

/-!
# FP32 and FP16 sine and cosine

The kernels of `src/math/trig.cpp` and `src/math/half_trig.cpp` at CPU level 0, and the shared
integer model of `math/trig_model.h`. The operand is in turns (`sin(2π·x)`).

- `trigEvaluate` is `trig::evaluate`: the empirical RDNA3/4 model. Inputs are reduced in turns to
  an octant, then a staged fixed-point polynomial over 16 intervals per function (the copied
  `trigCoefficients`) gives the magnitude; small sine inputs use the captured multiplier
  (`smallSine`). All upstream integer widths are explicit: `uint32_t` and `uint64_t` values are
  `BitVec 32`/`BitVec 64`, `int64_t` values are `Int` (no reachable overflow).
- `trigRoundEven` is upstream's `round_even(value, shift)` (gap G6): upstream shifts by
  `shift - 1`, undefined for `shift = 0`; the Lean definition is total (`shift = 0` would round by
  zero bits plus the low bit). The data-dependent shifts are bounded away from 0: the small-sine
  normal path by `smallSineShift_ge` (`≥ 21`), the zero-origin quadratic by
  `trigZeroOriginRoundShift_ge_17` (every input reaching it rounds by 17, 21 or 23 bits; 17 at
  `sin 0x3efffffd`); the other calls use the constants 17, 21 and 22.
- `trigExceptions` is `trig::exceptions<Width>` (FP-status causes).
- `trigF32`/`trigF16` are the `trig<Cosine, Rdna3>` kernels of both files (DPP routing,
  validation, the gfx11 OMOD gate, output modifiers, causes); `trigEntry*` are the public
  prologues (gfx11, gfx12 and the gfx908 FP16 forms).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:1-204 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_coefficients.h:1-41 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_exceptions.h:1-52 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:1-322 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:1-337 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float
open RjArith.Float.Half (f16ToF32 floatToF16)
open HalfLane

/-! ## Integer model (`trig_model.h`) -/

/-- The captured coefficients `coefficients[4][32]` in units of 2^-26, flattened row-major: rows
constant, linear, quadratic, cubic; columns 0..15 sine and 16..31 cosine over the first octant.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_coefficients.h:16-33 @ e74d2436 -/
def trigCoefficients : Vector Int 128 := #v[
  0, 3292874, 6577818, 9846914, 13092288, 16306122, 19480674, 22608294,
  25681450, 28692736, 31634898, 34500850, 37283686, 39976702, 42573412, 45067558,
  67108864, 67028028, 66785716, 66382510, 65819384, 65097694, 64219178, 63185952,
  62000504, 60665694, 59184734, 57561192, 55798980, 53902344, 51875852, 49724388,
  3294200, 3290232, 3278340, 3258548, 3230908, 3195480, 3152356, 3101636,
  3043444, 2977924, 2905224, 2825532, 2739032, 2645928, 2546452, 2440844,
  0, -161636, -322884, -483352, -642664, -800416, -956248, -1109776,
  -1260628, -1408448, -1552872, -1693552, -1830152, -1962348, -2089812, -2212244,
  0, -3968, -7928, -11864, -15778, -19650, -23476, -27246, -30948, -34576, -38122,
  -41576, -44928, -48176, -51304, -54310, -80872, -80774, -80482, -79996, -79318, -78448,
  -77390, -76144, -74716, -73104, -71320, -69364, -67242, -64956, -62514, -59922,
  -1322, -1320, -1312, -1304, -1290, -1274, -1256, -1234, -1210, -1182, -1152,
  -1118, -1082, -1042, -1002, -958, 32, 98, 162, 226, 290, 352,
  414, 476, 536, 594, 652, 708, 762, 814, 864, 912]

/-- Coefficient `row` (0 constant, 1 linear, 2 quadratic, 3 cubic) of interval `column`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:122-124 @ e74d2436 -/
def trigCoefficient (row column : Nat) : Int := trigCoefficients.getD (32 * row + column) 0

/-- `round_even(value, shift)`: `(value + 2^(shift-1) - 1 + bit shift of value) >> shift` in
64-bit arithmetic, rounding the discarded bits to nearest with ties to even. Upstream's
`1 << (shift - 1)` is undefined at `shift = 0`; natural subtraction makes this total, and every
reachable call shifts by 17 to 24 (gap G6: `smallSineShift_ge`,
`trigZeroOriginRoundShift_ge_17`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:28-33 @ e74d2436 -/
def trigRoundEven (value : BitVec 64) (shift : Nat) : BitVec 64 :=
  let half : BitVec 64 := 1 <<< (shift - 1)
  (value + (half - 1) + ((value >>> shift) &&& 1)) >>> shift

/-- `fixed_to_float(value, fractional)`: a positive fixed-point value with `fractional` fraction
bits to FP32, truncating to 24 significant bits (32-bit wrap-around as upstream).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:35-44 @ e74d2436 -/
def trigFixedToFloat (value : BitVec 64) (fractional : Nat) : BitVec 32 :=
  if value == 0 then 0
  else
    let zeros := 64 - bitLen value.toNat
    let significand : BitVec 32 := ((value <<< zeros) >>> 40).setWidth 32
    let exponent : BitVec 32 := 127 + 63 - BitVec.ofNat 32 zeros - BitVec.ofNat 32 fractional
    ((exponent - 1) <<< 23) + significand

/-- `linear_fraction(fraction, shift, reflected)`: round the linear coordinate to `shift` fewer
bits, saturating within its 2^20 block, then scale back.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:46-54 @ e74d2436 -/
def trigLinearFraction (fraction : BitVec 32) (shift : Nat) (reflected : Bool) : BitVec 32 :=
  let value := fraction - if reflected then 1 else 0
  let block := value >>> (20 + shift)
  let rounded := (value + ((1 : BitVec 32) <<< (shift - 1))) >>> shift
  let limit := ((block + 1) <<< 20) - 1
  (if rounded ≤ limit then rounded else limit) <<< shift

/-- The 48-bit product of `small_sine`: the 24-bit significand of the input (subnormals without
the hidden bit) times the captured multiplier `0xc90fd5`. -/
def smallSineProduct (bits : BitVec 32) : Nat :=
  let magnitude := bits &&& 0x7fffffff
  let exponentBits := (magnitude >>> 23).toNat
  ((magnitude &&& 0x7fffff).toNat ||| if exponentBits ≠ 0 then 0x800000 else 0) * 0xc90fd5

/-- The unbiased exponent of the `small_sine` input (`-126` for subnormals). -/
def smallSineExponent (bits : BitVec 32) : Int :=
  let exponentBits := ((bits &&& 0x7fffffff) >>> 23).toNat
  if exponentBits ≠ 0 then (exponentBits : Int) - 127 else -126

/-- The exponent of the `small_sine` result before rounding (`leading` is `bit_width - 1`). -/
def smallSineResultExponent (bits : BitVec 32) : Int :=
  smallSineExponent bits - 44 + (smallSineProduct bits).log2

/-- The rounding shift of a normal `small_sine` result: `leading - 23`. -/
def smallSineShift (bits : BitVec 32) : Nat := (smallSineProduct bits).log2 - 23

/-- `small_sine(bits, denorm)`: sine of a small input as the product with the captured FP32
multiplier, rounded to nearest even; subnormal results are kept only when `denorm` has bit 1
(output denormals preserved).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:56-85 @ e74d2436 -/
def smallSine (bits : BitVec 32) (denorm : Nat) : BitVec 32 :=
  let sign := bits &&& 0x80000000
  let product := smallSineProduct bits
  if product = 0 then sign
  else
    let resultExponent := smallSineResultExponent bits
    if resultExponent < -126 then
      let result := (trigRoundEven (BitVec.ofNat 64 product) 21).setWidth 32
      (if denorm &&& 2 = 0 && result < 0x800000 then 0 else result) ||| sign
    else
      let rounded := (trigRoundEven (BitVec.ofNat 64 product) (smallSineShift bits)).setWidth 32
      let (rounded, resultExponent) :=
        if rounded == 0x1000000 then (rounded >>> 1, resultExponent + 1)
        else (rounded, resultExponent)
      ((BitVec.ofInt 32 (resultExponent + 127) <<< 23) ||| (rounded &&& 0x7fffff)) ||| sign

/-- The normalization of the zero-origin sine interval: groups of four leading zero bits of the
24-bit fraction. -/
def trigNormalization (width : Nat) : Nat := 4 * (if width < 24 then (24 - width) / 4 else 0)

/-- The normalization at the zero-origin call site: interval 0 normalizes the fraction width,
interval 1 uses 0. -/
def trigZeroOriginNormalization (index width : Nat) : Nat :=
  if index ≠ 0 then 0 else trigNormalization width

/-- The rounding shift of the zero-origin quadratic product: `33 + square_precision -
quadratic_precision` with `square_precision = min(34, 24 + n)` and
`quadratic_precision = 34 + n`. -/
def zeroOriginShift (normalization : Nat) : Nat :=
  33 + min 34 (24 + normalization) - (34 + normalization)

/-- The unbiased exponent of a normal `trig::evaluate` input (`magnitude >> 23` less the bias).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:106 @ e74d2436 -/
def trigExponent (magnitude : BitVec 32) : Int := ((magnitude >>> 23).toNat : Int) - 127

/-- The phase of an input below 2^23 turns: the 24-bit significand shifted by `exponent + 8` to
31 fraction bits of a turn (left within 64 bits, or right with truncation).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:110-114 @ e74d2436 -/
def trigPhase (magnitude : BitVec 32) : BitVec 32 :=
  let mantissa : Nat := (magnitude &&& 0x7fffff).toNat ||| 0x800000
  let shift : Int := trigExponent magnitude + 8
  if 0 ≤ shift then BitVec.ofNat 32 (mantissa * 2 ^ shift.toNat % 2 ^ 64 &&& 0x7fffffff)
  else if 64 ≤ -shift then 0
  else BitVec.ofNat 32 (mantissa / 2 ^ (-shift).toNat)

/-- A phase reduced to an octant: the quadrant, the reflection of the upper half of the quarter
turn (`r` its unsigned value), the reduced phase, the table (0 sine, 1 cosine), the interval and
the fraction within it. -/
structure TrigOctant where
  quadrant : BitVec 32
  reflected : Bool
  r : BitVec 32
  reduced : BitVec 32
  table : Nat
  index : Nat
  fraction : BitVec 32

/-- The octant reduction of `trig::evaluate`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:115-121 @ e74d2436 -/
def trigOctant (phase : BitVec 32) (cosine : Bool) : TrigOctant :=
  let quadrant := phase >>> 29
  let quarterPhase := phase &&& 0x1fffffff
  let reflected := decide (quarterPhase ≥ 0x10000000)
  let r : BitVec 32 := if reflected then 1 else 0
  let reduced := if reflected then 0x20000000 - quarterPhase else quarterPhase
  let table : Nat := (if cosine then 1 else 0) ^^^ (quadrant &&& 1).toNat ^^^ r.toNat
  let index := ((reduced - r) >>> 24).toNat
  let fraction := reduced - BitVec.ofNat 32 (index * 2 ^ 24)
  { quadrant, reflected, r, reduced, table, index, fraction }

/-- The `round_even` shift of the zero-origin quadratic product of octant `o`:
`33 + square_precision - quadratic_precision` at the normalization of `o`'s fraction width.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:149-171 @ e74d2436 -/
def trigZeroOriginRoundShift (o : TrigOctant) : Nat :=
  zeroOriginShift (trigZeroOriginNormalization o.index (bitLen o.fraction.toNat))

/-! ### Gap G6: `round_even` shifts -/

/-- A normal `small_sine` result (the only data-dependent shift of `round_even`) rounds by at
least 21 bits, so upstream's `1 << (shift - 1)` is defined there: a normal input has a product
of at least `2^46`, and a subnormal one reaches this path only with `leading ≥ 44`. -/
theorem smallSineShift_ge (bits : BitVec 32) (hp : smallSineProduct bits ≠ 0)
    (hn : ¬ smallSineResultExponent bits < -126) : 21 ≤ smallSineShift bits := by
  unfold smallSineShift
  unfold smallSineResultExponent at hn
  by_cases he : ((bits &&& 0x7fffffff) >>> 23).toNat = 0
  · have hx : smallSineExponent bits = -126 := by
      simp only [smallSineExponent]
      exact ite_eq_right (fun h => h he)
    rw [hx] at hn
    omega
  · have hm : 0x800000 * 0xc90fd5 ≤ smallSineProduct bits := by
      simp only [smallSineProduct]
      rw [ite_eq_left he]
      exact Nat.mul_le_mul_right _ Nat.right_le_or
    have h46 : 46 ≤ (smallSineProduct bits).log2 :=
      (Nat.le_log2 hp).2 (Nat.le_trans (by decide) hm)
    omega

/-- At its call site the zero-origin quadratic product rounds by at least 9 bits, for every
interval and fraction width (the normalization is at most 24). -/
theorem zeroOriginShift_ge (index width : Nat) :
    9 ≤ zeroOriginShift (trigZeroOriginNormalization index width) := by
  unfold zeroOriginShift trigZeroOriginNormalization trigNormalization
  split <;> (try split) <;> omega

/-- In interval 1, or with a fraction of at least 5 bits, the zero-origin shift is at least 17
(normalization at most 16). Every input reaching the call satisfies one or the other
(`trigZeroOriginRoundShift_ge_17`). -/
theorem zeroOriginShift_ge_17 (index width : Nat) (h : index ≠ 0 ∨ 5 ≤ width) :
    17 ≤ zeroOriginShift (trigZeroOriginNormalization index width) := by
  unfold zeroOriginShift trigZeroOriginNormalization trigNormalization
  split <;> (try split) <;> omega

/-- The phase of an input past `trigEvaluate`'s small-sine and large-exponent guards is a
multiple of 32 (`exponent + 8 ≥ 5`, or a zero phase), or below 2^28, and then at least 2^19 for
sine (`exponent ≥ -12` there). -/
theorem trigPhase_shape (magnitude : BitVec 32) (cosine : Bool)
    (hsmall : ¬ (!cosine && magnitude < 0x39c00000)) (hexp : ¬ 23 ≤ trigExponent magnitude) :
    (trigPhase magnitude).toNat % 32 = 0 ∨
      ((trigPhase magnitude).toNat < 2 ^ 28 ∧ (cosine = false → 2 ^ 19 ≤ (trigPhase magnitude).toNat)) := by
  show let exponent : Int := ((magnitude >>> 23).toNat : Int) - 127
    let mantissa : Nat := (magnitude &&& 0x7fffff).toNat ||| 0x800000
    let shift : Int := exponent + 8
    let phase : BitVec 32 :=
      if 0 ≤ shift then BitVec.ofNat 32 (mantissa * 2 ^ shift.toNat % 2 ^ 64 &&& 0x7fffffff)
      else if 64 ≤ -shift then 0
      else BitVec.ofNat 32 (mantissa / 2 ^ (-shift).toNat)
    phase.toNat % 32 = 0 ∨ (phase.toNat < 2 ^ 28 ∧ (cosine = false → 2 ^ 19 ≤ phase.toNat))
  intro exponent mantissa shift phase
  have hexp : ¬ 23 ≤ exponent := hexp
  have hm1 : 2 ^ 23 ≤ mantissa := Nat.right_le_or
  have hm2 : mantissa < 2 ^ 24 := by
    apply Nat.or_lt_two_pow _ (by decide)
    have : (magnitude &&& 0x7fffff).toNat ≤ 0x7fffff := by
      rw [BitVec.toNat_and]; exact Nat.and_le_right
    omega
  have he : (magnitude >>> 23).toNat = magnitude.toNat / 2 ^ 23 := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hexp' : (magnitude.toNat / 2 ^ 23 : Int) < 150 := by
    simp only [exponent, he] at hexp; omega
  by_cases h0 : 0 ≤ shift
  · have hph : phase.toNat = mantissa * 2 ^ shift.toNat % 2 ^ 31 := by
      have hs : shift.toNat ≤ 30 := by simp only [shift, exponent, he] at h0 ⊢; omega
      have hp : mantissa * 2 ^ shift.toNat < 2 ^ 64 :=
        Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_lt_of_le hm2
          (Nat.pow_le_pow_right (by decide) hs) (Nat.two_pow_pos _)) (by decide)
      simp only [phase, h0, ↓reduceIte, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hp]
      rw [show (0x7fffffff : Nat) = 2 ^ 31 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))
    by_cases h5 : 5 ≤ shift.toNat
    · left
      rw [hph, Nat.mod_mod_of_dvd _ (by decide : 32 ∣ 2 ^ 31)]
      apply Nat.mod_eq_zero_of_dvd
      exact Nat.dvd_trans (Nat.pow_dvd_pow 2 h5) (Nat.dvd_mul_left _ _)
    · right
      have hs4 : 2 ^ shift.toNat ≤ 2 ^ 4 := Nat.pow_le_pow_right (by decide) (by omega)
      have hs1 : 1 ≤ 2 ^ shift.toNat := Nat.one_le_two_pow
      have hlt : mantissa * 2 ^ shift.toNat < 2 ^ 28 :=
        Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_lt_of_le hm2 hs4 (by decide)) (by decide)
      have hge : mantissa ≤ mantissa * 2 ^ shift.toNat := Nat.le_mul_of_pos_right _ hs1
      rw [hph, Nat.mod_eq_of_lt (by omega)]
      omega
  · by_cases h64 : 64 ≤ -shift
    · left
      simp [phase, h0, h64]
    · right
      have hph : phase.toNat = mantissa / 2 ^ (-shift).toNat := by
        simp only [phase, h0, h64, ↓reduceIte, BitVec.toNat_ofNat]
        exact Nat.mod_eq_of_lt (by have := Nat.div_le_self mantissa (2 ^ (-shift).toNat); omega)
      rw [hph]
      refine ⟨by have := Nat.div_le_self mantissa (2 ^ (-shift).toNat); omega, fun hc => ?_⟩
      have hmag : 0x39c00000 ≤ magnitude.toNat := by
        subst hc
        have : ¬ magnitude < 0x39c00000 := by simpa using hsmall
        rw [BitVec.lt_def] at this
        exact Nat.le_of_not_lt this
      have hk : (-shift).toNat ≤ 4 := by simp only [shift, exponent, he]; omega
      rw [Nat.le_div_iff_mul_le (Nat.two_pow_pos _)]
      exact Nat.le_trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hk))
        (by omega)

/-- The octant reduction (`trigOctant`): in interval 0 of the zero-origin branch (`table = 0`, a
nonzero `reduced`) the fraction of a phase of `trigPhase_shape`'s form is at least 32. A multiple of
32 stays one through the reflection `2^29 - quarterPhase`; a phase below 2^28 is not reflected, has
quadrant 0, and reaches `table = 0` only for sine, where it is at least 2^19. -/
theorem trigOctant_fraction_ge (phase : BitVec 32) (cosine : Bool)
    (hphase : phase.toNat % 32 = 0 ∨
      (phase.toNat < 2 ^ 28 ∧ (cosine = false → 2 ^ 19 ≤ phase.toNat))) :
    ¬ ((trigOctant phase cosine).table = 0 && (trigOctant phase cosine).reduced == 0) →
      (trigOctant phase cosine).table = 0 → (trigOctant phase cosine).index = 0 →
      32 ≤ (trigOctant phase cosine).fraction.toNat := by
  show let quadrant := phase >>> 29
    let quarterPhase := phase &&& 0x1fffffff
    let reflected := decide (quarterPhase ≥ 0x10000000)
    let r : BitVec 32 := if reflected then 1 else 0
    let reduced := if reflected then 0x20000000 - quarterPhase else quarterPhase
    let table : Nat := (if cosine then 1 else 0) ^^^ (quadrant &&& 1).toNat ^^^ r.toNat
    let index := ((reduced - r) >>> 24).toNat
    let fraction := reduced - BitVec.ofNat 32 (index * 2 ^ 24)
    ¬ (table = 0 && reduced == 0) → table = 0 → index = 0 → 32 ≤ fraction.toNat
  intro quadrant quarterPhase reflected r reduced table index fraction hz ht hi
  have hq : quarterPhase.toNat = phase.toNat % 2 ^ 29 := by
    simp only [quarterPhase, BitVec.toNat_and]
    exact Nat.and_two_pow_sub_one_eq_mod _ 29
  have hquad : (quadrant &&& 1).toNat = phase.toNat / 2 ^ 29 % 2 := by
    simp only [quadrant, BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    exact Nat.and_two_pow_sub_one_eq_mod _ 1
  have hlt := phase.isLt
  have hfr : fraction = reduced := by
    simp only [fraction, hi, Nat.zero_mul, BitVec.sub_zero]
  rw [hfr]
  have hred0 : reduced ≠ 0 := by
    intro h; apply hz; simp [ht, h]
  have hred0' : reduced.toNat ≠ 0 := fun h => hred0 (BitVec.eq_of_toNat_eq (by simpa using h))
  by_cases hrefl : reflected = true
  · have hrefl' : 0x10000000 ≤ quarterPhase.toNat := of_decide_eq_true hrefl
    have hrd : reduced.toNat = 2 ^ 29 - quarterPhase.toNat := by
      simp only [reduced, hrefl, ↓reduceIte]
      rw [BitVec.toNat_sub]
      have : (0x20000000 : BitVec 32).toNat = 2 ^ 29 := rfl
      rw [this]
      omega
    omega
  · have hrefl' : ¬ 0x10000000 ≤ quarterPhase.toNat := fun h => hrefl (decide_eq_true h)
    have hrd : reduced.toNat = quarterPhase.toNat := by
      simp only [reduced, hrefl, Bool.false_eq_true, ↓reduceIte]
    rcases hphase with h | ⟨h1, h2⟩
    · omega
    · have hr : r.toNat = 0 := by simp [r, hrefl]
      have hc : cosine = false := by
        cases cosine
        · rfl
        · exfalso
          have h0 : phase.toNat / 2 ^ 29 % 2 = 0 := by omega
          simp only [table, hquad, h0, hr, ↓reduceIte] at ht
          simp at ht
      have := h2 hc
      omega

/-- Gap G6 at the zero-origin call site: every input of `trigEvaluate` reaching the zero-origin
quadratic (past the small-sine and `23 ≤ exponent` guards, with `table = 0`, a nonzero `reduced` and
interval 0 or 1) rounds its product by 17, 21 or 23 bits, so upstream's `round_even`
(`1 << (shift - 1)`) is defined there. `trigEvaluate` uses this bound at the call, from its own
branch conditions. In interval 0 the fraction is at least 32 (`trigPhase_shape`,
`trigOctant_fraction_ge`), so the normalization is at most 16 (`zeroOriginShift_ge_17`). -/
theorem trigZeroOriginRoundShift_ge_17 (bits : BitVec 32) (cosine : Bool)
    (hsmall : ¬ (!cosine && (bits &&& 0x7fffffff) < 0x39c00000))
    (hexp : ¬ 23 ≤ trigExponent (bits &&& 0x7fffffff))
    (hz : ¬ ((trigOctant (trigPhase (bits &&& 0x7fffffff)) cosine).table = 0 &&
      (trigOctant (trigPhase (bits &&& 0x7fffffff)) cosine).reduced == 0))
    (hb : (trigOctant (trigPhase (bits &&& 0x7fffffff)) cosine).table = 0 &&
      (trigOctant (trigPhase (bits &&& 0x7fffffff)) cosine).index < 2) :
    let o := trigOctant (trigPhase (bits &&& 0x7fffffff)) cosine
    (o.index = 0 → 32 ≤ o.fraction.toNat) ∧ 17 ≤ trigZeroOriginRoundShift o ∧
      (trigZeroOriginRoundShift o = 17 ∨ trigZeroOriginRoundShift o = 21 ∨
        trigZeroOriginRoundShift o = 23) := by
  intro o
  have hfr : o.table = 0 → o.index = 0 → 32 ≤ o.fraction.toNat :=
    trigOctant_fraction_ge _ cosine (trigPhase_shape _ cosine hsmall hexp) hz
  have ht : o.table = 0 ∧ o.index < 2 := by
    have h := hb; simp only [Bool.and_eq_true, decide_eq_true_eq] at h; exact h
  have hw : o.index = 0 → 6 ≤ bitLen o.fraction.toNat := by
    intro hi
    have h32 : 32 ≤ o.fraction.toNat := hfr ht.1 hi
    have hne : o.fraction.toNat ≠ 0 := by omega
    have : 5 ≤ o.fraction.toNat.log2 := (Nat.le_log2 hne).2 h32
    simp only [bitLen, hne, ↓reduceIte]
    omega
  refine ⟨hfr ht.1, ?_⟩
  simp only [trigZeroOriginRoundShift, zeroOriginShift, trigZeroOriginNormalization,
    trigNormalization]
  by_cases hi : o.index = 0
  · have := hw hi
    simp only [hi, ne_eq, not_true_eq_false, ↓reduceIte]
    split <;> omega
  · simp only [hi, ne_eq, not_false_eq_true, ↓reduceIte]
    omega


/-- `trig::evaluate(bits, cosine, denorm, quiet_snan)`: infinities give the default NaN, NaNs
pass (quieted when `quietSnan`); zeros (and subnormals without input denormals, `denorm` bit 0)
give 1 or the signed zero; small sine inputs use `smallSine`; inputs of at least 2^23 turns are
integral (1 or +0). Otherwise the phase (31 fraction bits, `trigPhase`) is reduced to an octant
(`trigOctant`), and the interval polynomial evaluated in fixed point: near-zero sine intervals keep
extra product bits, the others round the linear term to 28 or 29 bits and floor the quadratic
correction. The zero-origin `round_even` shift carries its gap-G6 bound, proved from the branch
conditions (`trigZeroOriginRoundShift_ge_17`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_model.h:87-201 @ e74d2436 -/
def trigEvaluate (bits : BitVec 32) (cosine : Bool) (denorm : Nat := 3) (quietSnan : Bool := true) :
    BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  if magnitude ≥ 0x7f800000 then
    if magnitude == 0x7f800000 then 0xffc00000
    else bits ||| if quietSnan then 0x00400000 else 0
  else if magnitude == 0 || (magnitude < 0x00800000 && denorm &&& 1 = 0) then
    if cosine then 0x3f800000 else bits &&& 0x80000000
  else if hsmall : !cosine && magnitude < 0x39c00000 then smallSine bits denorm
  else
  if hexp : 23 ≤ trigExponent magnitude then (if cosine then 0x3f800000 else 0)
  else
  let o := trigOctant (trigPhase magnitude) cosine
  let quadrant := o.quadrant
  let reflected := o.reflected
  let r := o.r
  let reduced := o.reduced
  let table := o.table
  let index := o.index
  let fraction := o.fraction
  let column := table * 16 + index
  let constant := trigCoefficient 0 column
  let linearC := trigCoefficient 1 column
  let quadraticC := trigCoefficient 2 column
  let cubic := trigCoefficient 3 column
  let result : BitVec 32 :=
    if table ≠ 0 && reduced - r < 46592 then 0x3f800000
    else if hzero : table = 0 && reduced == 0 then 0
    else
      let squareInput := (fraction - r) >>> 7
      let innerCoordinate := ((fraction - r) &&& ~~~63) + if 0 < cubic then 64 else 0
      let innerValue := BitVec.ofInt 64 (-quadraticC * 2 ^ 24 - cubic * innerCoordinate.toNat)
      let stagedInner := trigRoundEven innerValue 17
      if horigin : table = 0 && index < 2 then
        let width := bitLen fraction.toNat
        let normalization := trigZeroOriginNormalization index width
        let offsetShift := if index ≠ 0 then 0 else 4 * (if width < 25 then (25 - width) / 4 else 0)
        let linearInput : BitVec 64 :=
          if index ≠ 0 then (trigLinearFraction fraction 2 reflected).setWidth 64
          else fraction.setWidth 64 <<< offsetShift
        let linearInput :=
          if index = 0 && reflected &&
              (fraction.setWidth 64 <<< normalization) &&& 0xfffff == 0 then
            linearInput - 1
          else linearInput
        let linearPrecision := if index ≠ 0 then 30 else 32 + normalization
        let quadraticPrecision := 34 + normalization
        let linear : Int :=
          (((BitVec.ofInt 32 linearC).setWidth 64 * linearInput) >>>
            (50 + offsetShift - linearPrecision)).toInt
        let squarePrecision := min 34 (24 + normalization)
        let stagedSquare := (squareInput.setWidth 64 * squareInput.setWidth 64) >>>
          (34 - squarePrecision)
        -- The shift carries its gap-G6 bound: an edit that loses it fails here.
        let roundShift : { s : Nat // 17 ≤ s } := ⟨trigZeroOriginRoundShift o,
          (trigZeroOriginRoundShift_ge_17 bits cosine hsmall hexp hzero horigin).2.1⟩
        let quadratic : Int := -(trigRoundEven (stagedInner * stagedSquare) roundShift.val).toInt
        let sum : Int := constant * 2 ^ (quadraticPrecision - 26) +
          linear * 2 ^ (quadraticPrecision - linearPrecision) + quadratic
        trigFixedToFloat (BitVec.ofInt 64 sum) quadraticPrecision
      else
        let linearInput := trigLinearFraction fraction 4 reflected
        let product : Int := linearC * linearInput.toNat
        let absolute := BitVec.ofNat 64 product.natAbs
        let precision := if absolute.toNat ≥ 2 ^ 45 then 28 else 29
        let linear : Int := (trigRoundEven absolute (50 - precision)).toInt *
          (if product < 0 then -1 else 1) * (if precision = 28 then 2 else 1)
        let stagedSquare := (squareInput.setWidth 64 * squareInput.setWidth 64) >>> 10
        let quadraticProduct := stagedInner * stagedSquare
        let bias : BitVec 64 := 1 <<< (if quadraticProduct.toNat ≥ 2 ^ 47 then 23 else 22)
        let quadratic : Int :=
          if quadraticProduct ≤ bias then 0
          else -((quadraticProduct - bias + (1 <<< 29) - 1) >>> 29).toInt
        trigFixedToFloat (BitVec.ofInt 64 (constant * 8 + linear + quadratic * 2)) 29
  if result == 0 then 0
  else
    let negative := (quadrant >>> 1).toNat ^^^
      ((if cosine then 1 else 0) &&& quadrant.toNat &&& 1) ^^^
      (if !cosine && bits >>> 31 != 0 then 1 else 0)
    result ||| BitVec.ofNat 32 (negative * 2 ^ 31)

-- sin(1/4 turn) = 1, cos(0) = 1, sin(1/2 turn) = +0, sin(1/8 turn) = 0x3f3504f4 (one ulp above the
-- correctly rounded value), sin(+inf) = the default NaN.
example : trigEvaluate 0x3e800000 false = 0x3f800000 := by decide +kernel
example : trigEvaluate 0x00000000 true = 0x3f800000 := by decide +kernel
example : trigEvaluate 0x3f000000 false = 0x00000000 := by decide +kernel
example : trigEvaluate 0x3e000000 false = 0x3f3504f4 := by decide +kernel
example : trigEvaluate 0x7f800000 false = 0xffc00000 := by decide +kernel

/-! ## Exceptions (`trig_exceptions.h`) -/

/-- `trig::exceptions<Width>(input, result, cosine, mode)`: the FP-status causes of one lane of
SIN/COS (signs ignored): none under CLAMP; INVALID for infinities and signaling NaNs; nothing for
zeros (and FP32 COS of subnormals); INPUT_DENORM for subnormals; with OMOD only that; otherwise
INEXACT unless the input is a multiple of a quarter turn, plus UNDERFLOW for a tiny SIN result.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_exceptions.h:16-50 @ e74d2436 -/
def trigExceptions (width : Nat) (input result : BitVec 32) (cosine : Bool) (mode : BitVec 64) :
    BitVec 32 :=
  let fraction := if width = 16 then 10 else 23
  let bias := if width = 16 then 15 else 127
  let sign : BitVec 32 := 1 <<< (width - 1)
  let infinity : BitVec 32 := BitVec.ofNat 32 ((2 * bias + 1) * 2 ^ fraction)
  let input := input &&& (sign - 1)
  let small : BitVec 32 := 1 <<< fraction
  if mode &&& aluClamp != 0 then 0
  else if input ≥ infinity then
    if input == infinity || input &&& (1 <<< (fraction - 1)) == 0 then exceptionInvalid else 0
  else if input == 0 || (width = 32 && cosine && input < small) then 0
  else
    let flags := if input < small then exceptionInputDenorm else 0
    if mode &&& aluOmodMask != 0 then flags
    else
      let shift : Int := ((fraction + bias - 2 : Nat) : Int) - (input >>> fraction).toNat
      if shift ≤ 0 || (shift ≤ fraction && input &&& ((1 <<< shift.toNat) - 1) == 0) then flags
      else
        let flags := flags ||| exceptionInexact
        if !cosine && (result &&& (sign - 1)) < small then flags ||| exceptionUnderflow else flags

/-! ## FP32 (`trig.cpp`) -/

/-- Whether `validate_semantics` rejects the flags (reserved semantics). -/
def trigSemanticsInvalid (flags : BitVec 64) : Bool :=
  match validateSemantics flags with
  | .ok _ => false
  | .error _ => true

/-- `output<Rdna3, Cosine>(bits, mode, preserve_nan)`: exact power-of-two OMOD scaling of a
finite result (gfx11: flush before scaling, halving to a signed zero below twice the smallest
normal; gfx12: subnormal results to `+0`, then integer scaling with nearest-even halving), CLAMP
(NaNs kept when `preserveNaN`), and the gfx12 tiny-result policy (SIN halving keeps the sign).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:19-71 @ e74d2436 -/
def trigOutputF32 (rdna3 cosine : Bool) (bits : BitVec 32) (mode : BitVec 64) (preserveNaN : Bool) :
    BitVec 32 :=
  let scale := omodField mode
  let (bits, magnitude) : BitVec 32 × BitVec 32 :=
    if rdna3 then
      let magnitude := bits &&& 0x7fffffff
      let bits :=
        if scale ≠ 0 && magnitude < 0x7f800000 then
          if magnitude < 0x800000 then 0
          else if scale = 3 && magnitude < 0x1000000 then bits &&& 0x80000000
          else bits + if scale = 3 then 0xff800000 else BitVec.ofNat 32 (scale * 0x800000)
        else bits
      (bits, bits &&& 0x7fffffff)
    else
      let magnitude := bits &&& 0x7fffffff
      if magnitude < 0x7f800000 then
        let (bits, magnitude) :=
          if scale ≠ 0 && magnitude < 0x800000 then ((0 : BitVec 32), (0 : BitVec 32))
          else (bits, magnitude)
        let magnitude :=
          if scale = 3 then
            if magnitude < 0x1000000 then
              (magnitude >>> 1) + if magnitude &&& 3 == 3 then 1 else 0
            else magnitude - 0x800000
          else
            (List.range scale).foldl (fun m _ => if m < 0x800000 then m * 2 else m + 0x800000)
              magnitude
        ((bits &&& 0x80000000) ||| magnitude, magnitude)
      else (bits, magnitude)
  if mode &&& aluClamp != 0 && (!preserveNaN || magnitude ≤ 0x7f800000) &&
      (bits >>> 31 != 0 || magnitude > 0x7f800000) then 0
  else if mode &&& aluClamp != 0 && (!preserveNaN || magnitude ≤ 0x7f800000) &&
      magnitude > 0x3f800000 then 0x3f800000
  else if !rdna3 && mode &&& aluOmodMask != 0 && bits &&& 0x7fffffff < 0x800000 then
    if !cosine && mode &&& aluOmodMask == aluOmodHalf then bits &&& 0x80000000 else 0
  else bits

/-- `trig<Cosine, Rdna3>` on one Wave32 (FP32): FP-status semantics are rejected on gfx11, with
guest flushing, or with reserved semantics; DPP routing of A; validation (A modifiers, OMOD,
CLAMP; flushing, IEEE, and DX10_CLAMP_OFF on gfx11); the gfx11 OMOD gate (IEEE mode, or SIN
without output flushing); an empty EXEC changes nothing; then on every active lane ABS, NEG,
`trigEvaluate` with the guest denormal and NaN-quieting policy, `trigOutputF32`, and the causes in
FP-status mode. Raw `flags` serve validation and the semantics mode; the guest controls come
from `g` (`GuestFp.ofFlags flags`, decoded once per call by the entry).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:97-183 @ e74d2436 -/
def trigF32 (cosine rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  let report := reportsFpStatus flags
  if report && (rdna3 || g.flushIn || g.flushOut || trigSemanticsInvalid flags) then
    throw .unsupportedFpStatus
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~(aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp))
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
        if rdna3 then fpDx10ClampOff else 0)
    let mode :=
      if rdna3 && (g.ieee || (!cosine && !g.flushOut)) then mode &&& ~~~aluOmodMask else mode
    if exec == 0 then return .unchanged d
    let denorm := 3 ^^^ (if g.flushIn then 1 else 0) ^^^ (if g.flushOut then 2 else 0)
    let quiet := !rdna3 || g.ieee
    let input (i : Fin 32) : BitVec 32 :=
      (a[i] &&& if mode &&& aluAbsA != 0 then 0x7fffffff else 0xffffffff) ^^^
        if mode &&& aluNegA != 0 then 0x80000000 else 0
    let rounded (i : Fin 32) := trigEvaluate (input i) cosine denorm quiet
    let causes : BitVec 32 :=
      if report then
        (List.finRange 32).foldl (fun acc i =>
          if exec[i.val] then acc ||| trigExceptions 32 (input i) (rounded i) cosine mode
          else acc) 0
      else 0
    return ⟨Vgpr.mapExec exec d fun i =>
      trigOutputF32 rdna3 cosine (rounded i) mode g.dx10ClampOff, exec, causes⟩

/-- `trig_wave64<Cosine, Rdna3>` (FP32): validate with EXEC 0, keep D for an empty EXEC, then
each half with its own DPP16 rows; causes are ORed.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:185-220 @ e74d2436 -/
def trigF32Wave64 (cosine rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec mode : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => trigF32 cosine rdna3 flags g exec mode (d.half h) (a.half h))
    MathResult.ofHalves

/-- The prologue of the SIN/COS entries (`rdna3` gfx11, else gfx12): Compatibility resolves to
strict, reserved semantics are rejected, then `run flags g` with the guest controls decoded once.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:224-322 @ e74d2436 -/
def trigPrologue {α : Type} (flags : BitVec 64) (run : BitVec 64 → GuestFp → Except RjError α) :
    Except RjError α := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  run flags (.ofFlags flags)

/-- A Wave32 FP32 SIN/COS entry (`rj_arith_v_{sin,cos}_f32_w32{,_gfx12}`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:224-322 @ e74d2436 -/
def trigEntry (cosine rdna3 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (MathResult 32) :=
  trigPrologue flags fun flags g => trigF32 cosine rdna3 flags g exec inst d a

/-- A Wave64 FP32 SIN/COS entry (`rj_arith_v_{sin,cos}_f32_w64{,_gfx12}`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig.cpp:224-322 @ e74d2436 -/
def trigEntryWave64 (cosine rdna3 : Bool) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (MathResult 64) :=
  trigPrologue flags fun flags g => trigF32Wave64 cosine rdna3 flags g exec inst d a

/-! ## FP16 (`half_trig.cpp`) -/

/-- `output(bits, mode, preserve_nan)` of the FP16 kernel: OMOD on a finite rounded result
(subnormal inputs to `+0`, nearest-even halving, a newly tiny result to the signed zero), then
CLAMP (NaNs kept when `preserveNaN`).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:21-49 @ e74d2436 -/
def trigOutputF16 (bits : BitVec 16) (mode : BitVec 64) (preserveNaN : Bool) : BitVec 16 :=
  let magnitude := bits &&& 0x7fff
  let scale := omodField mode
  let bits : BitVec 16 :=
    if scale ≠ 0 && magnitude < 0x7c00 then
      if magnitude < 0x400 then 0
      else
        let magnitude :=
          if scale = 3 then
            if magnitude < 0x800 then (magnitude >>> 1) + if magnitude &&& 3 == 3 then 1 else 0
            else magnitude - 0x400
          else magnitude + BitVec.ofNat 16 (scale * 0x400)
        (bits &&& 0x8000) ||| if magnitude < 0x400 then 0 else magnitude
    else bits
  if mode &&& aluClamp != 0 && (!preserveNaN || bits &&& 0x7fff ≤ 0x7c00) then
    if bits &&& 0x8000 != 0 || bits &&& 0x7fff > 0x7c00 then 0
    else if bits > 0x3c00 then 0x3c00
    else bits
  else bits

/-- `trig<Cosine, Rdna3>` on one Wave32 (FP16): as `trigF32` with the half selections; each lane
takes the selected half of A, applies ABS, NEG and guest input flushing, evaluates the FP32 model
on the widened value (all denormals kept, NaNs quieted unless gfx11 outside IEEE mode), rounds to
FP16 (nearest even), applies guest output flushing and `trigOutputF16`, and writes the selected
half of D. Raw `flags` serve validation and the semantics mode; the guest controls come from `g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:51-138 @ e74d2436 -/
def trigF16 (cosine rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  let report := reportsFpStatus flags
  if report && (rdna3 || g.flushIn || g.flushOut || trigSemanticsInvalid flags) then
    throw .unsupportedFpStatus
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~(aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp ||| aluHighA |||
        aluHighD))
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
        if rdna3 then fpDx10ClampOff else 0)
    let mode := if rdna3 && (!g.flushOut || g.ieee) then mode &&& ~~~aluOmodMask else mode
    if exec == 0 then return .unchanged d
    let quiet := !rdna3 || g.ieee
    let input (i : Fin 32) : BitVec 16 :=
      let half := readHalf mode a[i]
      let half := if mode &&& aluAbsA != 0 then half &&& 0x7fff else half
      let half := if mode &&& aluNegA != 0 then half ^^^ 0x8000 else half
      if g.flushIn && half &&& 0x7fff < 0x400 then half &&& 0x8000
      else half
    let rounded (i : Fin 32) : BitVec 16 :=
      let r := floatToF16 (trigEvaluate (f16ToF32 (input i)) cosine 3 quiet)
      if g.flushOut && r &&& 0x7fff < 0x400 then r &&& 0x8000 else r
    let causes : BitVec 32 :=
      if report then
        (List.finRange 32).foldl (fun acc i =>
          if exec[i.val] then
            acc ||| trigExceptions 16 ((input i).setWidth 32) ((rounded i).setWidth 32) cosine mode
          else acc) 0
      else 0
    return ⟨Vgpr.mapExec exec d fun i =>
      writeHalf mode d[i] (trigOutputF16 (rounded i) mode g.dx10ClampOff),
      exec, causes⟩

/-- `trig_wave64<Cosine, Rdna3>` (FP16): validate with EXEC 0, keep D for an empty EXEC, then
each half with its own DPP16 rows; causes are ORed.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:140-175 @ e74d2436 -/
def trigF16Wave64 (cosine rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec mode : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => trigF16 cosine rdna3 flags g exec mode (d.half h) (a.half h))
    MathResult.ofHalves

/-- A Wave32 FP16 SIN/COS entry (`rj_arith_v_{sin,cos}_f16_w32{,_gfx12}`): Compatibility
resolves to strict.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:194-289 @ e74d2436 -/
def halfTrigEntry (cosine rdna3 : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  trigPrologue flags fun flags g => trigF16 cosine rdna3 flags g exec inst d a

/-- A Wave64 FP16 SIN/COS entry (`rj_arith_v_{sin,cos}_f16_w64{,_gfx12}`).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:194-289 @ e74d2436 -/
def halfTrigEntryWave64 (cosine rdna3 : Bool) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (MathResult 64) :=
  trigPrologue flags fun flags g => trigF16Wave64 cosine rdna3 flags g exec inst d a

/-- A Wave32 gfx908 FP16 SIN/COS entry: `older_half_trig_flags` (= `prepareOlderHalfTransFlags`:
strict rejected, Compatibility to strict, guest rounding dropped), then the gfx11 kernel behind
the legacy SDWA half finalization.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:177-187 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:291-337 @ e74d2436 -/
def halfTrigEntryGfx908 (cosine : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  let flags ← prepareOlderHalfTransFlags flags
  let g := GuestFp.ofFlags flags
  withSdwaHalfFinalization g exec inst fun mode => trigF16 cosine true flags g exec mode d a

/-- A Wave64 gfx908 FP16 SIN/COS entry.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:291-337 @ e74d2436 -/
def halfTrigEntryGfx908Wave64 (cosine : Bool) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (MathResult 64) := do
  let flags ← prepareOlderHalfTransFlags flags
  let g := GuestFp.ofFlags flags
  withSdwaHalfFinalization g exec inst fun mode => trigF16Wave64 cosine true flags g exec mode d a

end RjArith.Amdgpu.Math
