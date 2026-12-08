-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Tables
import RjArith.Float.Round

/-!
# Integer models of the FP32 math instructions

The fixed-point models that `src/math/unary.cpp` and `src/math/half_unary.cpp` evaluate in their
bit-exact modes, translated over `Nat`/`Int` with the upstream integer widths made explicit:

- the empirical RDNA3/4 EXP, LOG, RCP, RSQ and SQRT models (`math/{exp,log,rcp,rsq,sqrt}_model.h`):
  staged fixed-point polynomials plus sparse one-ULP correction tables. The coefficient and
  correction tables and the LOG near-one constants are the verbatim copies of
  `RjArith.Amdgpu.Math.Tables`; the binary searches are the upstream lower bounds.
- integral rounding (`common/round_integral.h`) and FREXP_MANT (`math/unary_impl.h`).
- the FP16 encodings used by the FP16 paths: `f16_to_float`, `float_to_f16`
  (`common/float_encoding.h`) and `half_fma_narrow` (`fp/half_fma_scalar.h`).

`uint64_t` arithmetic that can wrap is reduced modulo 2^64 (`Fixed.wrap64`), and signed shifts
are floor divisions, as on the x86-64 reference. The generic fixed-point helpers live in the
`Fixed` sub-namespace (opened only inside this module).
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:1-109 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:1-186 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:1-397 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:1-414 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:1-208 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-! ## Fixed-point helpers -/

namespace Fixed

/-- Reduce an integer modulo 2^64 (`uint64_t` wrap-around). -/
def wrap64 (x : Int) : Nat := (x % 2 ^ 64).toNat

/-- Right shift by `shift ≥ 1` rounding the discarded bits to nearest, ties to even
(`round_even`).
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:42-46 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:47-51 @ e74d2436 -/
def roundEven (value shift : Nat) : Nat :=
  let whole := value / 2 ^ shift
  let rest := value % 2 ^ shift
  let midpoint := 2 ^ (shift - 1)
  whole + if rest > midpoint || (rest == midpoint && whole % 2 == 1) then 1 else 0

/-- `std::lower_bound` over the indices `[first, last)`: the first index whose element is not
below the key (`below i`), by bisection; `fuel` bounds the halvings (64 covers every table). -/
def lowerBound (below : Nat → Bool) (first last : Nat) : Nat → Nat
  | 0 => first
  | fuel + 1 =>
    if first < last then
      let middle := first + (last - first) / 2
      if below middle then lowerBound below (middle + 1) last fuel
      else lowerBound below first middle fuel
    else first

/-- Count of leading zero bits of a 32-bit word (`countl_zero`). -/
def clz32 (x : BitVec 32) : Nat := 32 - bitLen x.toNat

end Fixed

open Fixed

/-! ## EXP -/

/-- Empirical FP32 `exp2` of the RDNA3/4 captures (`exp::evaluate`): NaNs keep their payload
(quieted when `quietSnan`), infinities give `+0`/`+∞`, magnitudes below 2^-24 give 1.0, the range
ends saturate, otherwise a ones-complement reduction to a 29-bit fractional phase and a staged
cubic of the phase's interval.
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:49-101 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/exp_model.h:106-108 @ e74d2436 -/
def expF32Bits (input : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let mag := input &&& 0x7fffffff
  let negative := input >>> 31 != 0
  if mag ≥ 0x7f800000 then
    if mag > 0x7f800000 then input ||| (if quietSnan then 0x400000 else 0)
    else if negative then 0 else 0x7f800000
  else if mag < 0x33800000 then 0x3f800000
  else if !negative && mag ≥ 0x43000000 then 0x7f800000
  else if negative && mag > 0x42fc0000 then 0
  else
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127
    let mantissa := (mag &&& 0x7fffff).toNat + 0x800000
    let shift := exponent + 6
    let absolute := if shift ≥ 0 then mantissa * 2 ^ shift.toNat else mantissa / 2 ^ (-shift).toNat
    let phase : Int := if negative then -(absolute : Int) - 1 else absolute
    let fraction := (phase % 2 ^ 24).toNat
    let index := (phase / 2 ^ 24 % 32).toNat
    let c (k : Nat) : Nat := Tables.expCoefficients.getD (4 * index + k) 0
    let lp := c 1 * fraction
    let linear := if lp ≥ 2 ^ 47 then roundEven lp 24 else roundEven lp 23 / 2
    let coordinate := fraction / 2 ^ 6
    let square := coordinate * coordinate / 2 ^ 12
    let inner := roundEven (c 2 * 2 ^ 7 + c 3 * coordinate) 7
    let product := inner * square
    let quad := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
    let sum := (c 0 + linear) * 2 ^ 8 + quad
    BitVec.ofInt 32 ((phase / 2 ^ 29 + 126) * 0x800000 + roundEven sum 13)

/-! ## LOG -/

/-- LOG just below one (`near_one_negative`): the distance `k` in units of 2^-24, linear and
squared products normalized in four-bit groups, the magnitude rounded upward.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:58-84 @ e74d2436 -/
def logNearOneNegative (bits : BitVec 32) : BitVec 32 :=
  let k := (0x3f800000 - bits).toNat
  let upper := k ≥ 0x20000
  let pick (t : Vector Nat 2) : Nat := t.getD (if upper then 0 else 1) 0
  let c1 := pick Tables.logNearOneNegativeC1
  let c2 := pick Tables.logNearOneNegativeC2
  let c3 := pick Tables.logNearOneNegativeC3
  let width := bitLen k
  let normalization := if width < 18 then 4 * ((18 - width) / 4) else 0
  let linearShift := 14 - normalization
  let squareShift := 12 - normalization
  let linear := 2 * c1 * k / 2 ^ linearShift * 2 ^ linearShift
  let square := k * k / 2 ^ squareShift * 2 ^ squareShift
  let inner := roundEven (c2 * 2 ^ 22 + c3 * (k - 1)) 22
  let productShift := 38 - normalization
  let quadratic := (inner * square + (2 ^ productShift - 1)) / 2 ^ productShift
  let fixed := wrap64 ((linear * 4 + quadratic * 2 ^ (16 - normalization) : Nat) -
    (if upper then 100 * 2 ^ 16 else 0 : Nat))
  let leading := bitLen fixed - 1
  let shift := leading - 23
  let mantissa := (fixed + (2 ^ shift - 1)) / 2 ^ shift
  let (mantissa, leading) := if mantissa = 2 ^ 24 then (mantissa / 2, leading + 1)
    else (mantissa, leading)
  0x80000000 ||| (BitVec.ofNat 32 (leading + 77) <<< 23) ||| BitVec.ofNat 32 (mantissa % 2 ^ 23)

/-- LOG just above one (`near_one_positive`): the distance `i` in units of 2^-23, three rows of
Q35 constants, the truncated significand advanced by one.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:90-117 @ e74d2436 -/
def logNearOnePositive (bits : BitVec 32) : BitVec 32 :=
  let i := (bits - 0x3f800000).toNat
  let row := if i < 0x10000 then 0 else if i < 0x20000 then 1 else 2
  let constant := Tables.logNearOnePositiveConstants.getD row 0
  let linearC := Tables.logNearOnePositiveLinears.getD row 0
  let quadraticC := Tables.logNearOnePositiveQuadratics.getD row 0
  let cubicC := Tables.logNearOnePositiveCubics.getD row 0
  let width := bitLen i
  let normalization := if row = 0 then 4 * ((18 - width) / 4) else 0
  let normalized := i * 2 ^ normalization
  let linear := linearC * normalized / 2 ^ 13 * 4
  let square := normalized * i / 2 ^ 12
  let inner := roundEven (wrap64 ((quadraticC * 2 ^ 22 : Nat) - (cubicC * (2 * i + 1) : Nat))) 22
  let product := inner * square
  let quadratic := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
  let fixed := wrap64 ((constant + linear : Nat) - (quadratic : Nat))
  let leading := bitLen fixed - 1
  let shift := leading - 23
  let mantissa := fixed / 2 ^ shift + 1
  let (mantissa, leading) := if mantissa = 2 ^ 24 then (mantissa / 2, leading + 1)
    else (mantissa, leading)
  BitVec.ofInt 32 (((leading : Int) - 35 - normalization + 127) * 2 ^ 23) |||
    BitVec.ofNat 32 (mantissa % 2 ^ 23)

/-- LOG away from one (`ordinary`): the interval polynomial of the mantissa plus the exponent,
accumulated signed in Q35, the conversion rounding downward.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:122-149 @ e74d2436 -/
def logOrdinary (bits : BitVec 32) : BitVec 32 :=
  let fraction := (bits &&& 0x3ffff).toNat
  let index := ((bits >>> 18) &&& 31).toNat
  let index := if index = 1 && fraction ≥ 0x20000 then 32 else index
  let c (k : Nat) : Nat := Tables.logCoefficients.getD (4 * index + k) 0
  let linear := c 1 * fraction / 2 ^ 16
  let inner := roundEven (wrap64 ((c 2 * 2 ^ 22 : Nat) - (c 3 * (2 * fraction + 1) : Nat))) 22
  let square := fraction * fraction / 2 ^ 12
  let product := inner * square
  let quadratic := if product ≥ 2 ^ 47 then roundEven product 24 * 2 else roundEven product 23
  let exponent : Int := ((bits >>> 23).toNat : Int) - 127
  let fixed : Int := exponent * 2 ^ 35 + ((((c 0 + linear) * 2 ^ 5 : Nat) : Int) - quadratic)
  let negative := fixed < 0
  let magnitude := fixed.natAbs
  let leading := bitLen magnitude - 1
  let shift := leading - 23
  let mantissa := (magnitude + if negative then 2 ^ shift - 1 else 0) / 2 ^ shift
  let (mantissa, leading) := if mantissa = 2 ^ 24 then (mantissa / 2, leading + 1)
    else (mantissa, leading)
  (if negative then 0x80000000 else 0) ||| (BitVec.ofNat 32 (leading + 92) <<< 23) |||
    BitVec.ofNat 32 (mantissa % 2 ^ 23)

/-- Empirical FP32 `log2` of the RDNA3/4 captures (`log::evaluate`): NaNs keep their payload
(quieted when `quietSnan`), subnormals and zeros of either sign give `-∞`, negative inputs the
default NaN, `+∞` itself, 1.0 gives `+0`; the two bands next to one have their own models.
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:152-178 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/log_model.h:183-185 @ e74d2436 -/
def logF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then 0xff800000
  else if bits &&& 0x80000000 != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then 0x7f800000
  else if bits == 0x3f800000 then 0
  else if bits ≥ 0x3f7c0000 && bits < 0x3f800000 then logNearOneNegative bits
  else if bits > 0x3f800000 && bits < 0x3f840000 then logNearOnePositive bits
  else logOrdinary bits

/-! ## RCP -/

/-- The RCP cubic at a normalized 23-bit mantissa (`amdgpu_rcp_polynomial`); the quadratic term
is a 128-bit product.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:58-79 @ e74d2436 -/
def rcpPolynomial (mantissa : Nat) : Nat :=
  let index := mantissa / 2 ^ 18
  let constant := Tables.rcpCoefficients.getD index 0
  let linearC := Tables.rcpCoefficients.getD (32 + index) 0
  let quadraticC := Tables.rcpCoefficients.getD (64 + index) 0 % 2 ^ 16
  let cubic := Tables.rcpCoefficients.getD (64 + index) 0 / 2 ^ 16
  let fraction := mantissa % 2 ^ 18
  let product := linearC * fraction
  let shift := if product ≥ 2 ^ 38 then 15 else 14
  let linear := roundEven product shift * 2 ^ (shift - 14)
  let inner : Nat := wrap64 ((quadraticC * 2 ^ 18 : Nat) - (cubic * fraction : Nat))
  let squareInput := fraction - fraction % 2
  let quadratic : Nat := inner * squareInput * squareInput % 2 ^ 128 / 2 ^ 51 % 2 ^ 64
  let value := wrap64 ((constant * 16 : Nat) - (linear : Nat) + quadratic * 2 + 32) / 2 ^ 6
  (0x3e800000 + value) % 2 ^ 32

namespace Fixed

/-- Apply a one-ULP residual from bucketed tables (`amdgpu_rcp_correct`,
`amdgpu_rsq_normalized_bits`): bisect bucket `bucket` for the residual whose low fifteen bits are
`key`; bit 15 of a match adds one ULP, otherwise one is subtracted. -/
def correctBucketed {m k : Nat} (offsets : Vector Nat m) (corrections : Vector Nat k)
    (bucket key : Nat) (result : BitVec 32) : BitVec 32 :=
  let first := offsets.getD bucket 0
  let last := offsets.getD (bucket + 1) 0
  let found := lowerBound (fun i => corrections.getD i 0 % 2 ^ 15 < key) first last 64
  if found != last && corrections.getD found 0 % 2 ^ 15 == key then
    if corrections.getD found 0 &&& 0x8000 != 0 then result + 1 else result - 1
  else result

end Fixed

/-- The corrected RCP of a normalized mantissa (`amdgpu_rcp_normalized_bits`,
`amdgpu_rcp_correct`): bucket by the top eight of the 23 mantissa bits.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:342-365 @ e74d2436 -/
def rcpNormalizedBits (mantissa : Nat) : BitVec 32 :=
  correctBucketed Tables.rcpCorrectionOffsets Tables.rcpCorrections (mantissa / 2 ^ 15)
    (mantissa % 2 ^ 15)
    (BitVec.ofNat 32 (rcpPolynomial mantissa))

/-- Empirical FP32 reciprocal of the RDNA3/4 captures (`rcp_f32_bits`): NaNs keep their payload
(quieted when `quietSnan`), zeros and subnormals give signed infinity, infinities signed zero, out
of range exponents flush to signed zero or signed infinity.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:374-395 @ e74d2436 -/
def rcpF32Bits (bits : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let sign := bits &&& 0x80000000
  let magnitude := bits &&& 0x7fffffff
  if magnitude > 0x7f800000 then bits ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign ||| 0x7f800000
  else if magnitude == 0x7f800000 then sign
  else
    let normalized := rcpNormalizedBits (magnitude &&& 0x7fffff).toNat
    let exponent : Int := ((normalized >>> 23).toNat : Int) + 127 - (magnitude >>> 23).toNat
    if exponent ≤ 0 then sign
    else if exponent ≥ 255 then sign ||| 0x7f800000
    else sign ||| (BitVec.ofNat 32 exponent.toNat <<< 23) ||| (normalized &&& 0x7fffff)

/-! ## RSQ -/

/-- The RSQ cubic at a reduced index (`amdgpu_rsq_polynomial`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:72-93 @ e74d2436 -/
def rsqPolynomial (index : Nat) : Nat :=
  let segment := index / 2 ^ 18
  let constant := Tables.rsqCoefficients.getD segment 0
  let linearC := Tables.rsqCoefficients.getD (64 + segment) 0
  let quadraticC := Tables.rsqCoefficients.getD (128 + segment) 0 % 2 ^ 16
  let cubic := Tables.rsqCoefficients.getD (128 + segment) 0 / 2 ^ 16
  let fraction := index % 2 ^ 18
  let product := linearC * fraction
  let shift := if product ≥ 2 ^ 37 then 14 else 13
  let linear := roundEven product shift * 2 ^ (shift - 13)
  let inner : Nat := wrap64 ((quadraticC * 2 ^ 18 : Nat) - (cubic * fraction : Nat))
  let squareInput := fraction - fraction % 2
  let quadratic : Nat := inner * squareInput * squareInput % 2 ^ 128 / 2 ^ 51 % 2 ^ 64
  (0x3e800000 + wrap64 ((constant * 32 : Nat) - (linear : Nat) + quadratic * 4 + 64) / 2 ^ 7 %
    2 ^ 32) % 2 ^ 32

/-- The corrected RSQ at a reduced index (`amdgpu_rsq_normalized_bits`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:353-372 @ e74d2436 -/
def rsqNormalizedBits (index : Nat) : BitVec 32 :=
  correctBucketed Tables.rsqCorrectionOffsets Tables.rsqCorrections (index / 2 ^ 15)
    (index % 2 ^ 15)
    (BitVec.ofNat 32 (rsqPolynomial index))

/-- Empirical FP32 reciprocal square root of the RDNA3/4 captures (`amdgpu_rsq_bits`): NaNs keep
their payload (quieted when `quietSnan`), zeros and subnormals give signed infinity, negative
inputs the default NaN, `+∞` gives `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:376-399 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:410-412 @ e74d2436 -/
def rsqF32Bits (input : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := input &&& 0x7fffffff
  let sign := input &&& 0x80000000
  if magnitude > 0x7f800000 then input ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign ||| 0x7f800000
  else if sign != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then 0
  else
    let exponent : Int := ((magnitude >>> 23).toNat : Int) - 127
    let parity := (exponent % 2).toNat
    let normalized := rsqNormalizedBits (parity * 2 ^ 23 + (magnitude &&& 0x7fffff).toNat)
    let resultExponent : Int := ((normalized >>> 23).toNat : Int) - (exponent - parity) / 2
    BitVec.ofInt 32 (resultExponent * 2 ^ 23) ||| (normalized &&& 0x7fffff)

/-! ## SQRT -/

/-- Apply the SQRT residual of a reduced index (`amdgpu_sqrt_correct`).
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:115-132 @ e74d2436 -/
def sqrtCorrect (index : Nat) (result : BitVec 32) : BitVec 32 :=
  let key := index * 2 % 2 ^ 32
  let even (i : Nat) : Nat :=
    Tables.sqrtCorrections.getD i 0 - Tables.sqrtCorrections.getD i 0 % 2
  let last := Tables.sqrtCorrections.size
  let found := lowerBound (fun i => even i < key) 0 last 64
  if found != last && even found == key then
    if Tables.sqrtCorrections.getD found 0 % 2 == 1 then result + 1 else result - 1
  else result

/-- The SQRT staged cubic at a reduced index, with the residual lookup only within 1/2048 ULP of
a rounding midpoint (`amdgpu_sqrt_normalized_bits`).
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:135-167 @ e74d2436 -/
def sqrtNormalizedBits (index : Nat) : BitVec 32 :=
  let segment := index / 2 ^ 19
  let constant : Int := Tables.sqrtCoefficients.getD segment 0
  let linearC := Tables.sqrtCoefficients.getD (32 + segment) 0
  let quadraticC : Int := (Tables.sqrtCoefficients.getD (64 + segment) 0 % 2 ^ 16 : Nat)
  let cubic : Int := (Tables.sqrtCoefficients.getD (64 + segment) 0 / 2 ^ 16 : Nat)
  let fraction := index % 2 ^ 19
  let product := linearC * fraction
  let bias := if product ≥ 2 ^ 40 then 2 ^ 16 else 2 ^ 15
  let linear : Int := ((product + bias) / 2 ^ 17 : Nat)
  let squareInput := fraction - fraction % 4
  let square : Int := (squareInput * squareInput / 2 ^ 14 : Nat)
  let inner : Int := quadraticC * 2 ^ 8 + (256 - cubic * fraction) / 2 ^ 10
  let quadratic := inner * square
  let negated : Int := if quadratic ≥ 2 ^ 47 then (2 ^ 23 - quadratic) / 2 ^ 24 * 2
    else (2 ^ 22 - quadratic) / 2 ^ 23
  let sum := constant * 2 ^ 22 + linear * 2 ^ 19 + negated * 4096
  let quotient := sum / 2 ^ 24
  let remainder := sum % 2 ^ 24
  let midpoint : Int := 2 ^ 23
  let mantissa := quotient +
    if remainder > midpoint || (remainder == midpoint && quotient % 2 == 1) then 1 else 0
  let result := BitVec.ofInt 32 (0x3f800000 + mantissa)
  if remainder < midpoint - 8192 || remainder > midpoint + 8192 then result
  else sqrtCorrect index result

/-- Empirical FP32 square root of the RDNA3/4 captures (`amdgpu_sqrt_bits`): NaNs keep their
payload (quieted when `quietSnan`), zeros and subnormals give signed zero, negative inputs the
default NaN, `+∞` itself.
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:170-193 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:204-206 @ e74d2436 -/
def sqrtF32Bits (input : BitVec 32) (quietSnan : Bool) : BitVec 32 :=
  let magnitude := input &&& 0x7fffffff
  let sign := input &&& 0x80000000
  if magnitude > 0x7f800000 then input ||| (if quietSnan then 0x400000 else 0)
  else if magnitude < 0x800000 then sign
  else if sign != 0 then 0xffc00000
  else if magnitude == 0x7f800000 then input
  else
    let exponent : Int := ((magnitude >>> 23).toNat : Int) - 127
    let parity := (exponent % 2).toNat
    let normalized := sqrtNormalizedBits (parity * 2 ^ 23 + (magnitude &&& 0x7fffff).toNat)
    let resultExponent : Int := ((normalized >>> 23).toNat : Int) + (exponent - parity) / 2
    BitVec.ofInt 32 (resultExponent * 2 ^ 23) ||| (normalized &&& 0x7fffff)

/-! ## Integral rounding and FREXP_MANT -/

/-- The integral rounding directions (`IntegralRound`).
Upstream: emulation/rocjitsu/lib/arith/src/common/round_integral.h:14 @ e74d2436 -/
inductive IntegralRound where
  | ceil
  | floor
  | trunc
  | nearest
  deriving DecidableEq, Repr

/-- Round raw FP16 (`half`, low 16 bits) or FP32 bits to an integral value
(`round_integral_bits<Op, Half>`): signed zeros kept, NaNs quieted, subnormals flushed to signed
zero first when `flushInput`.
Upstream: emulation/rocjitsu/lib/arith/src/common/round_integral.h:20-64 @ e74d2436 -/
def roundIntegralBits (op : IntegralRound) (half : Bool) (a : BitVec 32) (flushInput : Bool) :
    BitVec 32 :=
  let fraction := if half then 10 else 23
  let bias := if half then 15 else 127
  let signBit : BitVec 32 := if half then 0x8000 else 0x80000000
  let inf : BitVec 32 := if half then 0x7c00 else 0x7f800000
  let a := if half then a &&& 0xffff else a
  let a := if flushInput && a &&& inf == 0 then a &&& signBit else a
  let magnitude := a &&& (signBit - 1)
  let sign := a &&& signBit
  let exponent := (magnitude >>> fraction).toNat
  if magnitude ≥ inf then a ||| (if magnitude > inf then (1 : BitVec 32) <<< (fraction - 1) else 0)
  else if exponent ≥ bias + fraction then a
  else if exponent < bias then
    let up := match op with
      | .ceil => sign == 0 && magnitude != 0
      | .floor => sign != 0 && magnitude != 0
      | .trunc => false
      | .nearest => magnitude.toNat > (bias - 1) * 2 ^ fraction
    sign ||| if up then BitVec.ofNat 32 (bias * 2 ^ fraction) else 0
  else
    let unit : BitVec 32 := (1 : BitVec 32) <<< (bias + fraction - exponent)
    let tail := magnitude &&& (unit - 1)
    let rounded := magnitude &&& ~~~(unit - 1)
    let up := match op with
      | .ceil => sign == 0 && tail != 0
      | .floor => sign != 0 && tail != 0
      | .trunc => false
      | .nearest => tail > unit >>> 1 || (tail == unit >>> 1 && rounded &&& unit != 0)
    sign ||| (rounded + if up then unit else 0)

/-- The FP32 mantissa in [0.5, 1) with the sign (`frexp_mant_f32_bits`): infinities kept, NaNs
quieted, zeros (and subnormals when `flushInput`) give the signed zero.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_impl.h:29-40 @ e74d2436 -/
def frexpMantF32Bits (bits : BitVec 32) (flushInput : Bool) : BitVec 32 :=
  let magnitude := bits &&& 0x7fffffff
  let exponent := (magnitude >>> 23).toNat
  if exponent = 255 then bits ||| (if magnitude > 0x7f800000 then 0x400000 else 0)
  else if magnitude == 0 || (exponent = 0 && flushInput) then bits &&& 0x80000000
  else
    let shift := if exponent ≠ 0 then 0 else clz32 magnitude - 8
    (bits &&& 0x80000000) ||| 0x3f000000 ||| ((magnitude <<< shift) &&& 0x7fffff)

/-! ## FP16 encodings -/

/-- Widen FP16 bits to FP32 bits exactly (`f16_to_float`); NaN payloads move to the top of the
FP32 fraction.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:22-41 @ e74d2436 -/
def f16ToF32 (bits : BitVec 16) : BitVec 32 :=
  let sign : BitVec 32 := (bits.setWidth 32 &&& 0x8000) <<< 16
  let exponent := ((bits >>> 10) &&& 31).toNat
  let fraction := (bits &&& 1023).toNat
  if exponent = 31 then sign ||| 0x7f800000 ||| BitVec.ofNat 32 (fraction * 2 ^ 13)
  else if exponent = 0 then
    if fraction = 0 then sign
    else
      let shifts := 11 - bitLen fraction
      sign ||| BitVec.ofNat 32 ((113 - shifts) * 2 ^ 23) |||
        BitVec.ofNat 32 (fraction * 2 ^ shifts % 1024 * 2 ^ 13)
  else sign ||| BitVec.ofNat 32 ((exponent + 112) * 2 ^ 23) ||| BitVec.ofNat 32 (fraction * 2 ^ 13)

/-- Narrow FP32 bits to FP16, nearest even (`float_to_f16`): NaN payloads keep their top ten bits
(a NaN whose kept payload is zero becomes payload 1); finite overflow gives infinity, or the
largest finite value when `saturate`.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:45-77 @ e74d2436 -/
def f32ToF16 (bits : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  let sign := (bits >>> 16).toNat &&& 0x8000
  let exponent := ((bits >>> 23) &&& 255).toNat
  let fraction := (bits &&& 0x7fffff).toNat
  let overflow := BitVec.ofNat 16 (sign ||| if saturate then 0x7bff else 0x7c00)
  if exponent = 255 then
    let payload := fraction / 2 ^ 13
    BitVec.ofNat 16 (sign ||| 0x7c00 ||| if fraction ≠ 0 then (if payload ≠ 0 then payload else 1)
      else 0)
  else if exponent ≤ 112 then
    if exponent + 10 < 112 then BitVec.ofNat 16 sign
    else
      let significand := fraction ||| 0x800000
      let shift := 126 - exponent
      let rounded := significand / 2 ^ shift
      let tail := significand % 2 ^ shift
      let half := 2 ^ (shift - 1)
      let rounded := rounded + if tail > half || (tail == half && rounded % 2 == 1) then 1 else 0
      BitVec.ofNat 16 (sign ||| rounded)
  else if exponent - 112 ≥ 31 then overflow
  else
    let rounded := fraction / 2 ^ 13
    let tail := fraction % 2 ^ 13
    let rounded := rounded + if tail > 4096 || (tail == 4096 && rounded % 2 == 1) then 1 else 0
    let (rounded, adjusted) := if rounded = 1024 then (0, exponent - 111) else (rounded, exponent - 112)
    if adjusted ≥ 31 then overflow
    else BitVec.ofNat 16 (sign ||| adjusted * 2 ^ 10 ||| rounded)

/-- Round finite FP64 bits to FP16 (`half_fma_narrow`) in the guest rounding `rounding`:
magnitudes below 2^-25 give the signed zero or, rounding away from zero, the smallest subnormal;
overflow gives infinity, or the largest finite value when `saturate` or when the rounding does not
overflow to infinity (`RoundingMode.overflowsToInf`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:32-57 @ e74d2436 -/
def halfFmaNarrow (bits : BitVec 64) (saturate : Bool) (rounding : RoundingMode := .nearestEven) :
    BitVec 16 :=
  let exponent := ((bits >>> 52) &&& 2047).toNat
  let sign := ((bits >>> 48) &&& 0x8000).toNat
  let away := rounding.awayFromZero (sign ≠ 0)
  let overflow := sign ||| if saturate || !rounding.overflowsToInf (sign ≠ 0) then 0x7bff else 0x7c00
  if exponent < 998 then
    BitVec.ofNat 16 (sign ||| if away && bits &&& 0x7fffffffffffffff != 0 then 1 else 0)
  else if exponent > 1038 then BitVec.ofNat 16 overflow
  else
    let shift := if exponent < 1009 then 1051 - exponent else 42
    let significand := (bits &&& 0x000fffffffffffff).toNat + 2 ^ 52
    let rounded := significand / 2 ^ shift + if exponent ≥ 1009 then (exponent - 1009) * 2 ^ 10 else 0
    let remainder := significand % 2 ^ shift
    let halfway := 2 ^ (shift - 1)
    let up := match rounding with
      | .nearestEven => remainder > halfway || (remainder == halfway && rounded % 2 == 1)
      | .nearestUp => remainder ≥ halfway
      | _ => away && remainder != 0
    let rounded := rounded + if up then 1 else 0
    if rounded ≥ 0x7c00 then BitVec.ofNat 16 overflow else BitVec.ofNat 16 (sign ||| rounded)

/-- The FP64 bits of the finite fractional part `x - floor(x)` of an FP16-representable value
given as FP32 bits, exact in FP64 (every FP16 value is a multiple of 2^-24 below 2^16); integers
and zeros give `+0`. -/
def fractF64Bits (x : BitVec 32) : BitVec 64 :=
  let v := Format.f32.finiteValue x
  -- `v = ±sig * 2^exp`; scale to a multiple of 2^-149 to take the floor exactly.
  let n : Int := (if v.neg then -1 else 1) * ((v.sig * 2 ^ (v.exp + 149).toNat : Nat) : Int)
  let frac := (n % 2 ^ 149).toNat
  (round .f64 {} ⟨false, frac, -149⟩).bits

/-! ## Examples -/

/-- Integral rounding: ties, signed zeros, NaN quieting, FP16 and flushing. -/
theorem roundIntegralBits_examples :
    roundIntegralBits .nearest false 0x3fc00000 false = 0x40000000 ∧
    roundIntegralBits .nearest false 0x40200000 false = 0x40000000 ∧
    roundIntegralBits .floor false 0xbf000000 false = 0xbf800000 ∧
    roundIntegralBits .ceil false 0xbf000000 false = 0x80000000 ∧
    roundIntegralBits .trunc false 0x7f800001 false = 0x7fc00001 ∧
    roundIntegralBits .ceil true 0x0001 false = 0x3c00 ∧
    roundIntegralBits .ceil true 0x0001 true = 0x0000 ∧
    roundIntegralBits .nearest true 0x3e00 false = 0x4000 := by
  decide +kernel

/-- FP16 encodings: subnormal widening, NaN payloads, ties and saturation. -/
theorem f16_examples :
    f16ToF32 0x0001 = 0x33800000 ∧ f16ToF32 0x7e01 = 0x7fc02000 ∧ f16ToF32 0xbc00 = 0xbf800000 ∧
    f32ToF16 0x33800000 = 0x0001 ∧ f32ToF16 0x33000000 = 0x0000 ∧
    f32ToF16 0x7f800001 = 0x7c01 ∧ f32ToF16 0x477ff000 = 0x7c00 ∧
    f32ToF16 0x477ff000 true = 0x7bff ∧ f32ToF16 0x3f801000 = 0x3c00 :=
  by decide +kernel

/-- `half_fma_narrow`: nearest even, directed rounding away, underflow and overflow. -/
theorem halfFmaNarrow_examples :
    halfFmaNarrow 0x3ff0000000000000 false = 0x3c00 ∧
    halfFmaNarrow 0x3e60000000000000 false = 0x0000 ∧
    halfFmaNarrow 0x3e60000000000001 false = 0x0001 ∧
    halfFmaNarrow 0x3e50000000000000 false .towardPos = 0x0001 ∧
    halfFmaNarrow 0x40f0000000000000 false = 0x7c00 ∧
    halfFmaNarrow 0x40f0000000000000 true = 0x7bff ∧
    halfFmaNarrow 0x40f0000000000000 false .towardZero = 0x7bff := by
  decide +kernel

end RjArith.Amdgpu.Math
