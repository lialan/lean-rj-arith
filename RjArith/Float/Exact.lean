-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags

/-!
# Exact values

`Exact` is a finite binary floating-point value of unbounded precision and range:
`(-1)^neg * sig * 2^exp` with a natural significand and an integer exponent. Zeros keep their
sign (`sig = 0`). Addition, subtraction, multiplication and fused multiply-add are exact on these
values; division and square root return *sticky proxies* (`Exact.div`, `Exact.sqrt`): a value with
at least `prec + 2` significant bits whose last bit is set exactly when the true result is not
representable, so that rounding the proxy to at most `prec` bits (at any exponent) gives the same
result and the same inexact and tininess decisions as rounding the true result.

`RoundingMode` is the rounding vocabulary of the whole layer; the sign of an exact zero sum
depends on it (IEEE 754 §6.3), so it lives here.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:29-89 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:26-37 @ e74d2436
-/
namespace RjArith.Float

/-- Rounding directions: the four `MODE.FP_ROUND` encodings (0 nearest even, 1 toward +∞,
2 toward −∞, 3 toward zero) and `nearestUp` (`floor(x + 0.5)`, ties toward +∞, of integer
conversions such as `V_CVT_NEAREST_I32_F32`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:26-37 @ e74d2436 -/
inductive RoundingMode where
  | nearestEven
  | towardPos
  | towardNeg
  | towardZero
  | nearestUp
  deriving DecidableEq, Repr

/-- The rounding a `MODE.FP_ROUND` field selects (`mode_rounding`; only the low two bits count).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:39-42 @ e74d2436 -/
def RoundingMode.ofField (r : Nat) : RoundingMode :=
  match r % 4 with
  | 0 => .nearestEven
  | 1 => .towardPos
  | 2 => .towardNeg
  | _ => .towardZero

/-- The rounding of a decoded guest rounding field (`RjArith.Rounding`). -/
def RoundingMode.ofGuest : RjArith.Rounding → RoundingMode
  | .nearestEven => .nearestEven
  | .up => .towardPos
  | .down => .towardNeg
  | .zero => .towardZero

/-- Whether an overflow of sign `neg` goes to infinity: nearest rounding, and directed rounding
away from zero (`rounding == 0 || rounding == (negative ? 2 : 1)` upstream).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:39-48 @ e74d2436 -/
def RoundingMode.overflowsToInf (rm : RoundingMode) (neg : Bool) : Bool :=
  match rm with
  | .nearestEven | .nearestUp => true
  | .towardPos => !neg
  | .towardNeg => neg
  | .towardZero => false

/-- Whether the rounding is directed away from zero for sign `neg`
(`rounding == (negative ? 2 : 1)` upstream).
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:68-69 @ e74d2436 -/
def RoundingMode.awayFromZero (rm : RoundingMode) (neg : Bool) : Bool :=
  match rm with
  | .towardPos => !neg
  | .towardNeg => neg
  | _ => false

/-- Number of bits of `n` (`0` for `0`): `n < 2 ^ bitLen n` and, for `n > 0`,
`2 ^ (bitLen n - 1) ≤ n` (`bit_width`). -/
def bitLen (n : Nat) : Nat := if n = 0 then 0 else n.log2 + 1

theorem bitLen_le_iff (n k : Nat) : bitLen n ≤ k ↔ n < 2 ^ k := by
  unfold bitLen
  split
  · subst_vars; simp [Nat.two_pow_pos]
  · rename_i h
    rw [← Nat.log2_lt h]; omega

theorem lt_two_pow_bitLen (n : Nat) : n < 2 ^ bitLen n := (bitLen_le_iff n _).1 (Nat.le_refl _)

theorem bitLen_eq_zero_iff (n : Nat) : bitLen n = 0 ↔ n = 0 := by
  have := bitLen_le_iff n 0; simp at this; omega

private theorem eq_of_le_iff {a b : Nat} (h : ∀ k, a ≤ k ↔ b ≤ k) : a = b :=
  Nat.le_antisymm ((h b).2 (Nat.le_refl b)) ((h a).1 (Nat.le_refl a))

theorem bitLen_shiftRight (n k : Nat) : bitLen (n >>> k) = bitLen n - k := by
  apply eq_of_le_iff
  intro m
  rw [bitLen_le_iff, Nat.shiftRight_eq_div_pow, Nat.div_lt_iff_lt_mul (Nat.two_pow_pos k),
    ← Nat.pow_add, Nat.sub_le_iff_le_add, bitLen_le_iff]

theorem bitLen_shiftLeft {n : Nat} (k : Nat) (h : n ≠ 0) : bitLen (n <<< k) = bitLen n + k := by
  have h1 := bitLen_shiftRight (n <<< k) k
  rw [Nat.shiftLeft_shiftRight] at h1
  have h2 : ¬ bitLen (n <<< k) ≤ k := by
    rw [bitLen_le_iff, Nat.shiftLeft_eq]
    have := Nat.mul_le_mul_right (2 ^ k) (Nat.one_le_iff_ne_zero.2 h)
    omega
  omega

theorem bitLen_twice_add {a b : Nat} (ha : a ≠ 0) (hb : b < 2) :
    bitLen (a * 2 + b) = bitLen a + 1 := by
  have h1 := bitLen_shiftRight (a * 2 + b) 1
  have h2 : (a * 2 + b) >>> 1 = a := by
    rw [Nat.shiftRight_eq_div_pow]; omega
  rw [h2] at h1
  have h3 : bitLen (a * 2 + b) ≠ 0 := fun h => by rw [bitLen_eq_zero_iff] at h; omega
  omega

/-! ### Compiled `bitLen`

The runtime's `Nat.log2` tests one bit per iteration (about 145 instructions for a 32-bit value);
`bitLenFast` binary-searches a `UInt64` instead (`bitLen_csimp`). -/

/-- One binary-search step of `bitLenU64`: `k` when `x >>> k` is nonzero, else 0. -/
@[inline] def bitLenShift (k x : UInt64) : UInt64 := if x >>> k = 0 then 0 else k

theorem bitLenShift_spec (k x : UInt64) (hk : k.toNat < 64) :
    (bitLenShift k x).toNat + bitLen (x >>> bitLenShift k x).toNat = bitLen x.toNat := by
  unfold bitLenShift
  split
  · simp
  · rename_i h
    have hx : (x >>> k).toNat = x.toNat >>> k.toNat := by
      rw [UInt64.toNat_shiftRight, Nat.mod_eq_of_lt hk]
    have hne : x.toNat >>> k.toNat ≠ 0 := by
      intro h0; apply h; apply UInt64.toNat_inj.1; rw [hx, h0]; rfl
    rw [hx, bitLen_shiftRight]
    have : bitLen (x.toNat >>> k.toNat) ≠ 0 := fun h => hne ((bitLen_eq_zero_iff _).1 h)
    rw [bitLen_shiftRight] at this
    omega

theorem bitLenShift_le (k x : UInt64) : (bitLenShift k x).toNat ≤ k.toNat := by
  unfold bitLenShift; split <;> simp

theorem bitLen_shift_step (k x : UInt64) (hk : k.toNat < 64) (h : bitLen x.toNat ≤ 2 * k.toNat) :
    bitLen (x >>> bitLenShift k x).toNat ≤ k.toNat := by
  have e := bitLenShift_spec k x hk
  by_cases h0 : x >>> k = 0
  · have hs : bitLenShift k x = 0 := ite_eq_left h0
    have hx : (x >>> k).toNat = x.toNat >>> k.toNat := by
      rw [UInt64.toNat_shiftRight, Nat.mod_eq_of_lt hk]
    have : bitLen (x >>> k).toNat = 0 := by rw [h0]; rfl
    rw [hx, bitLen_shiftRight] at this
    rw [hs] at e ⊢
    simp only [UInt64.toNat_zero, Nat.zero_add] at e
    omega
  · have hs : bitLenShift k x = k := ite_eq_right h0
    rw [hs] at e ⊢
    omega

theorem bitLen_of_le_one {n : Nat} (h : bitLen n ≤ 1) : bitLen n = n := by
  have h1 := (bitLen_le_iff n 1).1 h
  have h2 := bitLen_eq_zero_iff n
  omega

/-- `bitLen` of a `UInt64` by binary search. -/
def bitLenU64 (x : UInt64) : Nat :=
  let s1 := bitLenShift 32 x
  let x1 := x >>> s1
  let s2 := bitLenShift 16 x1
  let x2 := x1 >>> s2
  let s3 := bitLenShift 8 x2
  let x3 := x2 >>> s3
  let s4 := bitLenShift 4 x3
  let x4 := x3 >>> s4
  let s5 := bitLenShift 2 x4
  let x5 := x4 >>> s5
  let s6 := bitLenShift 1 x5
  (s1 + s2 + s3 + s4 + s5 + s6 + (x5 >>> s6)).toNat

theorem bitLenU64_eq (x : UInt64) : bitLenU64 x = bitLen x.toNat := by
  unfold bitLenU64
  dsimp only
  have b0 : bitLen x.toNat ≤ 2 * (32 : UInt64).toNat := (bitLen_le_iff _ _).2 x.toNat_lt
  have e1 := bitLenShift_spec 32 x (by decide)
  have b1 := bitLen_shift_step 32 x (by decide) b0
  have l1 := bitLenShift_le 32 x
  generalize bitLenShift 32 x = s1 at *
  generalize x >>> s1 = x1 at *
  have e2 := bitLenShift_spec 16 x1 (by decide)
  have b2 := bitLen_shift_step 16 x1 (by decide) (by simpa using b1)
  have l2 := bitLenShift_le 16 x1
  generalize bitLenShift 16 x1 = s2 at *
  generalize x1 >>> s2 = x2 at *
  have e3 := bitLenShift_spec 8 x2 (by decide)
  have b3 := bitLen_shift_step 8 x2 (by decide) (by simpa using b2)
  have l3 := bitLenShift_le 8 x2
  generalize bitLenShift 8 x2 = s3 at *
  generalize x2 >>> s3 = x3 at *
  have e4 := bitLenShift_spec 4 x3 (by decide)
  have b4 := bitLen_shift_step 4 x3 (by decide) (by simpa using b3)
  have l4 := bitLenShift_le 4 x3
  generalize bitLenShift 4 x3 = s4 at *
  generalize x3 >>> s4 = x4 at *
  have e5 := bitLenShift_spec 2 x4 (by decide)
  have b5 := bitLen_shift_step 2 x4 (by decide) (by simpa using b4)
  have l5 := bitLenShift_le 2 x4
  generalize bitLenShift 2 x4 = s5 at *
  generalize x4 >>> s5 = x5 at *
  have e6 := bitLenShift_spec 1 x5 (by decide)
  have b6 := bitLen_shift_step 1 x5 (by decide) (by simpa using b5)
  have l6 := bitLenShift_le 1 x5
  generalize bitLenShift 1 x5 = s6 at *
  generalize x5 >>> s6 = x6 at *
  have h6 := bitLen_of_le_one (by simpa using b6)
  simp only [UInt64.toNat_add, UInt64.reduceToNat, Nat.reducePow] at *
  omega

/-- `bitLen` through `bitLenU64` for values below `2^62` (unboxed scalars). -/
def bitLenFast (n : Nat) : Nat := if n < 2 ^ 62 then bitLenU64 n.toUInt64 else bitLen n

@[csimp] theorem bitLen_csimp : @bitLen = @bitLenFast := by
  funext n
  unfold bitLenFast
  split
  · rename_i h
    rw [bitLenU64_eq]
    show bitLen n = bitLen (UInt64.ofNat n).toNat
    rw [UInt64.toNat_ofNat', Nat.mod_eq_of_lt (Nat.lt_trans h (by decide))]
  · rfl

/-- A finite value `(-1)^neg * sig * 2^exp`; `sig = 0` is a zero of sign `neg`. Representations
are not unique (`⟨s, 2m, e⟩` and `⟨s, m, e + 1⟩` are the same value); compare values with
`Exact.cmp`. -/
structure Exact where
  neg : Bool
  sig : Nat
  exp : Int
  deriving DecidableEq, Repr

namespace Exact

/-- The zero of sign `neg`. -/
def zero (neg : Bool := false) : Exact := ⟨neg, 0, 0⟩

/-- `±2^e`. -/
def pow2 (e : Int) (neg : Bool := false) : Exact := ⟨neg, 1, e⟩

/-- Whether the value is zero. -/
def isZero (x : Exact) : Bool := x.sig == 0

/-- Negation (also of zeros). -/
def negate (x : Exact) : Exact := { x with neg := !x.neg }

/-- Absolute value. -/
def abs (x : Exact) : Exact := { x with neg := false }

/-- `x * 2^k`. -/
def scale (x : Exact) (k : Int) : Exact := { x with exp := x.exp + k }

/-- Exponent of the leading bit plus one (`exp + bitLen sig`): `|x| < 2^top`, and
`2^(top - 1) ≤ |x|` for nonzero `x`. -/
def top (x : Exact) : Int := x.exp + bitLen x.sig

/-- Significands of `x` and `y` at their common (smaller) exponent. -/
def align (x y : Exact) : Nat × Nat × Int :=
  let e := min x.exp y.exp
  (x.sig <<< (x.exp - e).toNat, y.sig <<< (y.exp - e).toNat, e)

/-- Order of magnitudes `|x|` and `|y|`. -/
def cmpAbs (x y : Exact) : Ordering :=
  if x.sig = 0 then (if y.sig = 0 then .eq else .lt)
  else if y.sig = 0 then .gt
  else if x.top < y.top then .lt
  else if y.top < x.top then .gt
  else
    let (a, b, _) := align x y
    compare a b

/-- Order of values; zeros of either sign are equal. -/
def cmp (x y : Exact) : Ordering :=
  if x.sig = 0 && y.sig = 0 then .eq
  else
    match x.neg && x.sig != 0, y.neg && y.sig != 0 with
    | false, false => cmpAbs x y
    | true, true => cmpAbs y x
    | true, false => .lt
    | false, true => .gt

/-- Exact product (the sign of a zero product is the XOR of the signs). -/
def mul (x y : Exact) : Exact := ⟨x.neg != y.neg, x.sig * y.sig, x.exp + y.exp⟩

/-- Exact sum. An exact zero sum of operands of opposite sign, or of a cancelling pair, is `+0`
except under `towardNeg`, where it is `-0`; a sum of two zeros of the same sign keeps that sign
(IEEE 754 §6.3). -/
def add (rm : RoundingMode) (x y : Exact) : Exact :=
  let (a, b, e) := align x y
  if x.neg == y.neg then ⟨x.neg, a + b, e⟩
  else if b < a then ⟨x.neg, a - b, e⟩
  else if a < b then ⟨y.neg, b - a, e⟩
  else ⟨rm == .towardNeg, 0, e⟩

/-- Exact difference `x - y`. -/
def sub (rm : RoundingMode) (x y : Exact) : Exact := add rm x y.negate

/-- Exact fused multiply-add `x * y + z`, with the zero-sign rule of `add` (a zero product and
a zero addend of the same sign keep that sign). -/
def fma (rm : RoundingMode) (x y z : Exact) : Exact := add rm (mul x y) z

/-- Sticky proxy of `x / y`: `2q + s` at exponent `x.exp - y.exp - k - 1`, where
`q = ⌊x.sig * 2^k / y.sig⌋ ≥ 2^prec` and `s` is 1 exactly when the division leaves a remainder.
Rounding the proxy to at most `prec` significant bits equals rounding `x / y`. Division by zero
has no finite value: callers decide it first (∞ or NaN); for a zero `y` this returns the zero of
sign `x.neg != y.neg`, so the function stays total. -/
def div (x y : Exact) (prec : Nat) : Exact :=
  if y.sig = 0 then ⟨x.neg != y.neg, 0, 0⟩
  else
    let k := prec + 1 + bitLen y.sig - bitLen x.sig
    let n := x.sig <<< k
    let q := n / y.sig
    let r := n % y.sig
    ⟨x.neg != y.neg, 2 * q + (if r = 0 then 0 else 1), x.exp - y.exp - k - 1⟩

/-- `⌊√n⌋`, bit by bit from bit `k - 1` down (`isqrt n (bitLen n / 2 + 1)`). -/
def isqrtAux (n : Nat) : Nat → Nat → Nat
  | 0, r => r
  | i + 1, r =>
    let c := r + 2 ^ i
    isqrtAux n i (if c * c ≤ n then c else r)

/-- Integer square root `⌊√n⌋`. -/
def isqrt (n : Nat) : Nat := isqrtAux n (bitLen n / 2 + 1) 0

/-- Sticky proxy of `√x` (`x` not negative; a negative `x` is treated as `|x|`): `2r + s`, where
`r = ⌊√(x.sig * 2^j)⌋ ≥ 2^prec` for an even scaled exponent, and `s` is 1 exactly when the root is
inexact. Rounding the proxy to at most `prec` significant bits equals rounding `√x`. The square
root of a zero is that zero. -/
def sqrt (x : Exact) (prec : Nat) : Exact :=
  if x.sig = 0 then x
  else
    -- Make the exponent even and give the radicand at least 2 * prec + 2 bits.
    let odd := x.exp % 2 != 0
    let sig := if odd then 2 * x.sig else x.sig
    let exp := if odd then x.exp - 1 else x.exp
    let k := (2 * prec + 3 - bitLen sig) / 2 + 1
    let n := sig <<< (2 * k)
    let r := isqrt n
    ⟨false, 2 * r + (if r * r = n then 0 else 1), exp / 2 - k - 1⟩

end Exact

/-! ## Examples -/

theorem bitLen_examples :
    bitLen 0 = 0 ∧ bitLen 1 = 1 ∧ bitLen 2 = 2 ∧ bitLen 255 = 8 ∧ bitLen 256 = 9 ∧
    bitLen 0xffffffffffffffffffffffff = 96 := by
  decide +kernel

theorem Exact.isqrt_examples :
    Exact.isqrt 0 = 0 ∧ Exact.isqrt 1 = 1 ∧ Exact.isqrt 15 = 3 ∧ Exact.isqrt 16 = 4 ∧
    Exact.isqrt 0xffffffffffffffff = 0xffffffff := by
  decide +kernel

/-- `1.5 + (-1.5) = +0` (`-0` toward −∞); `(-0) + (-0) = -0`; `0.75 * 4 = 3`. -/
theorem Exact.add_examples :
    Exact.add .nearestEven ⟨false, 3, -1⟩ ⟨true, 3, -1⟩ = ⟨false, 0, -1⟩ ∧
    Exact.add .towardNeg ⟨false, 3, -1⟩ ⟨true, 3, -1⟩ = ⟨true, 0, -1⟩ ∧
    Exact.add .nearestEven (.zero true) (.zero true) = .zero true ∧
    Exact.cmp (Exact.mul ⟨false, 3, -2⟩ ⟨false, 1, 2⟩) ⟨false, 3, 0⟩ = .eq ∧
    Exact.cmp (.zero true) (.zero false) = .eq ∧
    Exact.cmp ⟨true, 1, 0⟩ ⟨false, 1, -100⟩ = .lt := by
  decide +kernel

/-- `1 / 3` and `√2`: proxies with a set sticky bit; `9 / 3` and `√4` are exact. -/
theorem Exact.div_sqrt_examples :
    Exact.div ⟨false, 1, 0⟩ ⟨false, 3, 0⟩ 4 = ⟨false, 0b101011, -7⟩ ∧
    Exact.cmp (Exact.div ⟨false, 9, 0⟩ ⟨false, 3, 0⟩ 4) ⟨false, 3, 0⟩ = .eq ∧
    Exact.div ⟨false, 1, 0⟩ ⟨true, 0, 0⟩ 4 = ⟨true, 0, 0⟩ ∧
    Exact.sqrt ⟨false, 2, 0⟩ 4 = ⟨false, 0b1011011, -6⟩ ∧
    Exact.cmp (Exact.sqrt ⟨false, 4, 0⟩ 4) ⟨false, 2, 0⟩ = .eq := by
  decide +kernel

end RjArith.Float
