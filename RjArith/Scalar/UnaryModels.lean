-- SPDX-License-Identifier: MIT
import RjArith.Float.Exact
import RjArith.Scalar.UnaryTables

/-!
# FP32 RCP, RSQ, SQRT, EXP and LOG bit models

The integer FP32 transcendental models of `math/{rcp,rsq,sqrt,exp,log}_model.h` (rocjitsu's
empirical RDNA3/4 mappings: fixed-point polynomials per interval plus sparse one-ULP
corrections), used by the exact unary paths (`unary_exact_value`, `half_unary_exact_value`):
`rcpF32Bits`, `rsqF32Bits`, `sqrtF32Bits`, `expF32Bits`, `logF32Bits`, each taking the FP32
input and upstream's `quiet_snan` choice. Every model flushes subnormal inputs itself.

Fixed-point steps are written on `Nat`/`Int` as upstream computes them on `uint64_t`/`int64_t`:
`u64` reproduces `uint64_t` wraparound where a subtraction appears (upstream's operands never
make it wrap), right shifts of signed values are floor divisions (arithmetic shifts), and the
final casts to `uint32_t` keep the low 32 bits (`BitVec.ofInt 32`). The coefficient and
correction tables are in `RjArith.Scalar.UnaryTables`.

These are unit-owned translations of `src/math` models for the scalar pseudo-scalar entries; the
math unit may reuse or merge them.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:57-395 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:71-412 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:114-206 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:41-108 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:17-185 @ e74d2436
-/
namespace RjArith.Scalar.UnaryModels
open RjArith.Float RjArith.Scalar.UnaryTables

/-! ## Fixed-point helpers -/

/-- `uint64_t` wraparound of an integer result.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:73 @ e74d2436 -/
def u64 (x : Int) : Nat := (x % 2 ^ 64).toNat

/-- `static_cast<int64_t>` of a `uint64_t` value (two's complement).
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:136-137 @ e74d2436 -/
def i64 (x : Nat) : Int := if x < 2 ^ 63 then x else (x : Int) - 2 ^ 64

/-- `round_even(value, shift)` (`shift ≥ 1`): shift right, rounding the discarded bits to nearest
even.
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:41-46 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:46-51 @ e74d2436 -/
def roundEven (value shift : Nat) : Nat :=
  let whole := value >>> shift
  let rest := value % 2 ^ shift
  let half := 2 ^ (shift - 1)
  whole + if rest > half || (rest == half && whole % 2 == 1) then 1 else 0

/-- The binary search of the correction lookups: the first index in `[first, last)` whose key
(`keyOf`) is not below `key` (`last` when there is none), halving as upstream does.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:345-355 @ e74d2436 -/
def lowerBound (keyOf : Nat → Nat) (key first last : Nat) : Nat :=
  if first < last then
    let middle := first + (last - first) / 2
    if keyOf middle < key then lowerBound keyOf key (middle + 1) last
    else lowerBound keyOf key first middle
  else first
termination_by last - first
decreasing_by all_goals omega

/-- Exponent parity and the even remainder of an unbiased FP32 exponent (`exponent & 1`,
`(exponent - parity) / 2` exactly), as RSQ and SQRT reduce their input.
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:392-397 @ e74d2436 -/
def parityHalf (exponent : Int) : Nat × Int :=
  let parity := (exponent % 2).toNat
  (parity, Int.tdiv (exponent - parity) 2)

/-! ## RCP -/

/-- `amdgpu_rcp_polynomial`: the cubic of interval `mantissa >> 18` at the 18-bit fraction,
returning the normalized result bits (exponent field of `0.25`, plus the significand offset).
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:57-79 @ e74d2436 -/
def rcpPolynomial (mantissa : Nat) : Nat :=
  let index := mantissa >>> 18
  let constant := rcpCoefficients[index]!
  let linearCoefficient := rcpCoefficients[32 + index]!
  let packed := rcpCoefficients[64 + index]!
  let quadraticCoefficient := packed &&& 0xffff
  let cubic := packed >>> 16
  let fraction := mantissa &&& 0x3ffff
  let linearProduct := linearCoefficient * fraction
  let shift := if linearProduct ≥ 2 ^ 38 then 15 else 14
  let quotient := linearProduct >>> shift
  let remainder := linearProduct % 2 ^ shift
  let midpoint := 2 ^ (shift - 1)
  let rounded := quotient +
    if remainder > midpoint || (remainder == midpoint && quotient % 2 == 1) then 1 else 0
  let linear := rounded <<< (shift - 14)
  let inner := u64 ((quadraticCoefficient <<< 18 : Nat) - (cubic * fraction : Nat))
  let squareInput := fraction - fraction % 2
  let quadratic := ((inner * squareInput * squareInput) >>> 51) % 2 ^ 64
  let value := (u64 ((constant * 16 : Nat) - (linear : Int) + (quadratic * 2 + 32 : Nat)) >>> 6) % 2 ^ 32
  (0x3e800000 + value) % 2 ^ 32

/-- `amdgpu_rcp_correct`: look the mantissa up in its bucket (top eight bits) of the correction
table and add or subtract one ULP on a hit.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:341-360 @ e74d2436 -/
def rcpCorrect (mantissa result : Nat) : Nat :=
  let bucket := mantissa >>> 15
  let key := mantissa &&& 0x7fff
  let last := rcpCorrectionOffsets[bucket + 1]!
  let first := lowerBound (fun i => rcpCorrections[i]! &&& 0x7fff) key
    rcpCorrectionOffsets[bucket]! last
  if first != last && rcpCorrections[first]! &&& 0x7fff == key then
    if rcpCorrections[first]! &&& 0x8000 != 0 then (result + 1) % 2 ^ 32
    else (result + 2 ^ 32 - 1) % 2 ^ 32
  else result

/-- `rcp_f32_bits(bits, quiet_snan)`: NaNs keep sign and payload (quieted on request);
subnormals and zeros give the signed infinity, infinities the signed zero; otherwise the
corrected polynomial of the mantissa with the exponent `normalized + 127 - e`, flushing to the
signed zero or overflowing to the signed infinity.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:362-395 @ e74d2436 -/
def rcpF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let sign := bits &&& 0x80000000
  let magnitude := bits &&& 0x7fffffff
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign ||| 0x7f800000
  else if magnitude == 0x7f800000 then sign
  else
    let mantissa := (magnitude &&& 0x7fffff).toNat
    let normalized := rcpCorrect mantissa (rcpPolynomial mantissa)
    let exponent : Int := (normalized >>> 23 : Nat) + 127 - ((magnitude >>> 23).toNat : Int)
    if exponent ≤ 0 then sign
    else if 255 ≤ exponent then sign ||| 0x7f800000
    else sign ||| BitVec.ofNat 32 (exponent.toNat <<< 23) ||| BitVec.ofNat 32 (normalized &&& 0x7fffff)

/-! ## RSQ -/

/-- `amdgpu_rsq_polynomial`: the cubic of segment `index >> 18` (exponent parity and the top
mantissa bits) at the 18-bit fraction.
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:71-93 @ e74d2436 -/
def rsqPolynomial (index : Nat) : Nat :=
  let segment := index >>> 18
  let constant := rsqCoefficients[segment]!
  let linearCoefficient := rsqCoefficients[64 + segment]!
  let packed := rsqCoefficients[128 + segment]!
  let quadraticCoefficient := packed &&& 0xffff
  let cubic := packed >>> 16
  let fraction := index &&& 0x3ffff
  let product := linearCoefficient * fraction
  let shift := if product ≥ 2 ^ 37 then 14 else 13
  let quotient := product >>> shift
  let remainder := product % 2 ^ shift
  let midpoint := 2 ^ (shift - 1)
  let linear := (quotient +
    if remainder > midpoint || (remainder == midpoint && quotient % 2 == 1) then 1 else 0) <<<
      (shift - 13)
  let inner := u64 ((quadraticCoefficient <<< 18 : Nat) - (cubic * fraction : Nat))
  let squareInput := fraction - fraction % 2
  let quadratic := ((inner * squareInput * squareInput) >>> 51) % 2 ^ 64
  let value := (u64 ((constant * 32 : Nat) - (linear : Int) + (quadratic * 4 + 64 : Nat)) >>> 7) % 2 ^ 32
  (0x3e800000 + value) % 2 ^ 32

/-- `amdgpu_rsq_normalized_bits`: the polynomial with the one-ULP correction of the index's
bucket (both exponent parities have their own buckets).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:352-372 @ e74d2436 -/
def rsqNormalizedBits (index : Nat) : Nat :=
  let result := rsqPolynomial index
  let bucket := index >>> 15
  let key := index &&& 0x7fff
  let last := rsqCorrectionOffsets[bucket + 1]!
  let first := lowerBound (fun i => rsqCorrections[i]! &&& 0x7fff) key
    rsqCorrectionOffsets[bucket]! last
  if first != last && rsqCorrections[first]! &&& 0x7fff == key then
    if rsqCorrections[first]! &&& 0x8000 != 0 then (result + 1) % 2 ^ 32
    else (result + 2 ^ 32 - 1) % 2 ^ 32
  else result

/-- `rsq_f32_bits(bits, quiet_snan)` (`amdgpu_rsq_bits`): NaNs keep sign and payload (quieted on
request); subnormals and zeros give the signed infinity; other negative inputs `0xffc00000`;
`+∞` gives `+0`; otherwise the corrected polynomial of (exponent parity, mantissa) with the
exponent `normalized - (e - parity) / 2`.
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:374-412 @ e74d2436 -/
def rsqF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  let sign := bits &&& 0x80000000
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign ||| 0x7f800000
  else if sign != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then 0
  else
    let exponent : Int := ((magnitude >>> 23).toNat : Int) - 127
    let (parity, halfExponent) := parityHalf exponent
    let normalized := rsqNormalizedBits ((parity <<< 23) ||| (magnitude &&& 0x7fffff).toNat)
    let resultExponent : Int := (normalized >>> 23 : Nat) - halfExponent
    (BitVec.ofInt 32 resultExponent <<< 23) ||| BitVec.ofNat 32 (normalized &&& 0x7fffff)

/-! ## SQRT -/

/-- `amdgpu_sqrt_correct`: binary search of the sorted residual keys `index << 1` over the whole
table; a hit adds (low bit set) or subtracts one ULP.
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:114-132 @ e74d2436 -/
def sqrtCorrect (index : Nat) (result : BitVec 32) : BitVec 32 :=
  let key := (index <<< 1) % 2 ^ 32
  let keyOf (i : Nat) : Nat := sqrtCorrections[i]! - sqrtCorrections[i]! % 2
  let first := lowerBound keyOf key 0 sqrtCorrections.size
  if first != sqrtCorrections.size && keyOf first == key then
    if sqrtCorrections[first]! % 2 == 1 then result + 1 else result - 1
  else result

/-- `amdgpu_sqrt_normalized_bits`: the staged fixed-point cubic of segment `index >> 19`
(signed 64-bit arithmetic, arithmetic right shifts), rounded half-to-even to a mantissa; only
sums within `2^13` of a rounding midpoint consult the correction table.
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:134-167 @ e74d2436 -/
def sqrtNormalizedBits (index : Nat) : BitVec 32 :=
  let segment := index >>> 19
  let constant : Int := sqrtCoefficients[segment]!
  let linearCoefficient := sqrtCoefficients[32 + segment]!
  let packed := sqrtCoefficients[64 + segment]!
  let quadraticCoefficient : Int := ((packed &&& 0xffff : Nat) : Int)
  let cubic : Int := ((packed >>> 16 : Nat) : Int)
  let fractionN := index &&& 0x7ffff
  let fraction : Int := fractionN
  let product := linearCoefficient * fractionN
  let bias := if product ≥ 2 ^ 40 then 2 ^ 16 else 2 ^ 15
  let linear : Int := (product + bias) >>> 17
  let squareInput : Int := fraction - fraction % 4
  let square : Int := Int.fdiv (squareInput * squareInput) (2 ^ 14)
  let inner : Int := quadraticCoefficient * 2 ^ 8 + Int.fdiv (256 - cubic * fraction) (2 ^ 10)
  let quadratic := inner * square
  let negated : Int :=
    if 2 ^ 47 ≤ quadratic then Int.fdiv (2 ^ 23 - quadratic) (2 ^ 24) * 2
    else Int.fdiv (2 ^ 22 - quadratic) (2 ^ 23)
  let sum := constant * 2 ^ 22 + linear * 2 ^ 19 + negated * 4096
  let quotient := Int.fdiv sum (2 ^ 24)
  let remainder := Int.emod sum (2 ^ 24)
  let midpoint : Int := 2 ^ 23
  let mantissa := quotient +
    if remainder > midpoint || (remainder == midpoint && quotient % 2 == 1) then 1 else 0
  let result : BitVec 32 := 0x3f800000 + BitVec.ofInt 32 mantissa
  if remainder < midpoint - 8192 || remainder > midpoint + 8192 then result
  else sqrtCorrect index result

/-- `sqrt_f32_bits(bits, quiet_snan)` (`amdgpu_sqrt_bits`): NaNs keep sign and payload
(quieted on request); subnormals and zeros give the signed zero; other negative inputs
`0xffc00000`; `+∞` is kept; otherwise the corrected cubic of (exponent parity, mantissa) with the
exponent `normalized + (e - parity) / 2`.
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:169-206 @ e74d2436 -/
def sqrtF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  let sign := bits &&& 0x80000000
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign
  else if sign != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then bits
  else
    let exponent : Int := ((magnitude >>> 23).toNat : Int) - 127
    let (parity, halfExponent) := parityHalf exponent
    let normalized := sqrtNormalizedBits ((parity <<< 23) ||| (magnitude &&& 0x7fffff).toNat)
    let resultExponent : Int := ((normalized >>> 23).toNat : Int) + halfExponent
    (BitVec.ofInt 32 resultExponent <<< 23) ||| (normalized &&& 0x7fffff)

/-! ## EXP -/

/-- `exp_f32_bits(bits, quiet_snan)` (`detail::exp::evaluate`): NaNs keep sign and payload
(quieted on request); `+∞` gives `+∞`, `-∞` gives `+0`; magnitudes below `2^-24` give 1;
`x ≥ 128` overflows, `x < -126` gives `+0`; otherwise a 29-bit fixed-point phase (ones'
complement for negative inputs) selects one of 32 intervals of the fraction, whose staged cubic
(linear term rounded to Q29 or Q28, quadratic term from an 18-bit coordinate) is rounded once to
the FP32 significand, with the integer part of the phase as exponent.
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:48-108 @ e74d2436 -/
def expF32Bits (input : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let mag := input &&& 0x7fffffff
  if mag ≥ 0x7f800000 then
    if mag > 0x7f800000 then input ||| (if quietSnan then 0x400000 else 0)
    else if input >>> 31 != 0 then 0 else 0x7f800000
  else if mag < 0x33800000 then 0x3f800000
  else
    let negative := input >>> 31 != 0
    if !negative && mag ≥ 0x43000000 then 0x7f800000
    else if negative && mag > 0x42fc0000 then 0
    else
      let exponent : Int := ((mag >>> 23).toNat : Int) - 127
      let mantissa := (mag &&& 0x7fffff).toNat ||| 0x800000
      let shift := exponent + 6
      let absolute : Nat :=
        if 0 ≤ shift then mantissa <<< shift.toNat else mantissa >>> (-shift).toNat
      let phase : Int := if negative then -(absolute : Int) - 1 else absolute
      let fraction := (Int.emod phase (2 ^ 24)).toNat
      let index := (Int.emod (Int.fdiv phase (2 ^ 24)) 32).toNat
      let constant := expCoefficients[4 * index]!
      let linearCoefficient := expCoefficients[4 * index + 1]!
      let quadraticCoefficient := expCoefficients[4 * index + 2]!
      let cubic := expCoefficients[4 * index + 3]!
      let lp := linearCoefficient * fraction
      let linear := if lp ≥ 2 ^ 47 then roundEven lp 24 else roundEven lp 23 >>> 1
      let coordinate := fraction >>> 6
      let square := (coordinate * coordinate) >>> 12
      let inner := roundEven ((quadraticCoefficient <<< 7) + cubic * coordinate) 7
      let product := inner * square
      let quad := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
      let sum := ((constant + linear) <<< 8) + quad
      BitVec.ofInt 32 ((Int.fdiv phase (2 ^ 29) + 126) * 0x800000 + (roundEven sum 13 : Int))

/-! ## LOG -/

/-- LOG below one (`near_one_negative`, inputs in `[0x3f7c0000, 0x3f800000)`): the distance `k`
in units of `2^-24`, products normalized in four-bit groups, the magnitude rounded upward.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:53-84 @ e74d2436 -/
def logNearOneNegative (bits : Nat) : BitVec 32 :=
  let k := 0x3f800000 - bits
  let upper := k ≥ 0x20000
  let c1 := if upper then 12102221 else 12102203
  let c2 := if upper then 12097323 else 12101979
  let c3 := if upper then 2088428 else 2035248
  let width := bitLen k
  let normalization := if width < 18 then 4 * ((18 - width) / 4) else 0
  let linearShift := if normalization < 14 then 14 - normalization else 0
  let squareShift := if normalization < 12 then 12 - normalization else 0
  let linear := ((2 * c1 * k) >>> linearShift) <<< linearShift
  let square := ((k * k) >>> squareShift) <<< squareShift
  let inner := roundEven ((c2 <<< 22) + c3 * (k - 1)) 22
  let productShift := 38 - normalization
  let quadratic := ((inner * square + (2 ^ productShift - 1)) % 2 ^ 64) >>> productShift
  let fixed := u64 (((linear <<< 2) + (quadratic <<< (16 - normalization)) : Nat) -
    (if upper then (100 <<< 16 : Nat) else 0))
  let leading := bitLen fixed - 1
  let shift := leading - 23
  let mantissa := ((fixed + (2 ^ shift - 1)) % 2 ^ 64) >>> shift
  let (mantissa, leading) :=
    if mantissa = 2 ^ 24 then (mantissa >>> 1, leading + 1) else (mantissa, leading)
  0x80000000 ||| (BitVec.ofInt 32 ((leading : Int) - 50 + 127) <<< 23) |||
    BitVec.ofNat 32 (mantissa &&& 0x7fffff)

/-- LOG above one (`near_one_positive`, inputs in `(0x3f800000, 0x3f840000)`): the distance `i`
in units of `2^-23` in one of three rows, the zero-origin row normalized in four-bit groups, the
truncated significand advanced by one.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:86-117 @ e74d2436 -/
def logNearOnePositive (bits : Nat) : BitVec 32 :=
  let i := bits - 0x3f800000
  let row := if i < 0x10000 then 0 else if i < 0x20000 then 1 else 2
  let constant := if row = 0 then 0 else if row = 1 then 192 else 2856
  let linearC := if row = 0 then 12102203 else if row = 1 then 12102186 else 12102072
  let quadraticC := if row = 0 then 12102094 else if row = 1 then 12097614 else 12084310
  let cubicC := if row = 0 then 1999052 else if row = 1 then 1948887 else 1883467
  let width := bitLen i
  let normalization := if row != 0 then 0 else 4 * ((18 - width) / 4)
  let normalized := i <<< normalization
  let linear := ((linearC * normalized) >>> 13) <<< 2
  let square := (normalized * i) >>> 12
  let inner := roundEven (u64 ((quadraticC <<< 22 : Nat) - (cubicC * (2 * i + 1) : Nat))) 22
  let product := inner * square
  let quadratic := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
  let fixed := u64 ((constant + linear : Nat) - (quadratic : Int))
  let leading := bitLen fixed - 1
  let shift := leading - 23
  let mantissa := (fixed >>> shift) + 1
  let (mantissa, leading) :=
    if mantissa = 2 ^ 24 then (mantissa >>> 1, leading + 1) else (mantissa, leading)
  (BitVec.ofInt 32 ((leading : Int) - 35 - normalization + 127) <<< 23) |||
    BitVec.ofNat 32 (mantissa &&& 0x7fffff)

/-- LOG elsewhere (`ordinary`): the cubic of the mantissa interval (entry 32 for the upper half
of interval 1) accumulated with the unbiased exponent in signed Q35, rounded downward (toward
−∞, also for negative results) to an FP32 significand.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:119-149 @ e74d2436 -/
def logOrdinary (bits : Nat) : BitVec 32 :=
  let fraction := bits &&& 0x3ffff
  let index := (bits >>> 18) &&& 31
  let index := if index = 1 && fraction ≥ 0x20000 then 32 else index
  let constant := logCoefficients[4 * index]!
  let linearC := logCoefficients[4 * index + 1]!
  let quadraticC := logCoefficients[4 * index + 2]!
  let cubic := logCoefficients[4 * index + 3]!
  let linear := (linearC * fraction) >>> 16
  let inner := roundEven (u64 ((quadraticC <<< 22 : Nat) - (cubic * (2 * fraction + 1) : Nat))) 22
  let square := (fraction * fraction) >>> 12
  let product := inner * square
  let quadratic := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
  let exponent : Int := ((bits >>> 23 : Nat) : Int) - 127
  let fixed : Int := exponent * 2 ^ 35 + i64 (u64 ((((constant + linear) <<< 5) : Nat) - (quadratic : Int)))
  let negative := fixed < 0
  let magnitude := fixed.natAbs
  let leading := bitLen magnitude - 1
  let shift := leading - 23
  let mantissa := (magnitude + if negative then 2 ^ shift - 1 else 0) >>> shift
  let (mantissa, leading) :=
    if mantissa = 2 ^ 24 then (mantissa >>> 1, leading + 1) else (mantissa, leading)
  (if negative then 0x80000000 else 0) ||| (BitVec.ofInt 32 ((leading : Int) - 35 + 127) <<< 23) |||
    BitVec.ofNat 32 (mantissa &&& 0x7fffff)

/-- `log_f32_bits(bits, quiet_snan)` (`detail::log::evaluate`): NaNs keep sign and payload
(quieted on request); subnormals and zeros of either sign give `-∞`; negative inputs
`0xffc00000`; `+∞` gives `+∞`; one gives `+0`; then the near-one models or the ordinary path.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:151-185 @ e74d2436 -/
def logF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then 0xff800000
  else if bits &&& 0x80000000 != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then 0x7f800000
  else if bits == 0x3f800000 then 0
  else if bits ≥ 0x3f7c0000 && bits < 0x3f800000 then logNearOneNegative bits.toNat
  else if bits > 0x3f800000 && bits < 0x3f840000 then logNearOnePositive bits.toNat
  else logOrdinary bits.toNat

end RjArith.Scalar.UnaryModels
