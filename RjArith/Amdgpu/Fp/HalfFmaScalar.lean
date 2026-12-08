-- SPDX-License-Identifier: MIT
import RjArith.Float.Round

/-!
# FP16 FMA narrowing and clamp (`fp/half_fma_scalar.h`)

The helpers of `fp/half_fma_scalar.h` that the FP16 families share (FP16 arithmetic, FMA and MAD,
mixed FMA, LDEXP, the FP16 unary math):

- `halfFmaNarrow`: `half_fma_narrow` of finite FP64 bits, upstream's integer rounding;
- `halfFmaNarrowOpts`, `halfFmaNarrowExact`: the same rounding of an exact value through
  `Float.round`, for callers holding one (`half_fma_narrow` of a widened `float`, LDEXP);
- `halfFmaClamp`: `half_fma_clamp`.

The tininess tests `half_rounds_below` and `half_fma_tiny` are `RjArith.Amdgpu.Fp.Half`'s.
-/
namespace RjArith.Amdgpu.Fp.HalfFmaScalar
open RjArith.Float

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

/-- The rounding of `half_fma_narrow` as `Float.round` options: the guest rounding, gradual
underflow, and overflow to infinity (nearest, or directed away from zero) or the largest finite
value (toward zero, or FP16_OVFL saturation).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:32-57 @ e74d2436 -/
def halfFmaNarrowOpts (saturate : Bool) (rounding : RoundingMode) : RoundOpts :=
  { mode := rounding, overflow := if saturate then .saturate else .ieee }

/-- `half_fma_narrow` of an exact value: one rounding to FP16 with `halfFmaNarrowOpts`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436 -/
def halfFmaNarrowExact (saturate : Bool) (rounding : RoundingMode) (x : Exact) : BitVec 16 :=
  (round .f16 (halfFmaNarrowOpts saturate rounding) x).bits

/-- FP16 CLAMP (`half_fma_clamp`): negatives and NaNs become `+0`, values above 1.0 become 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:74-77 @ e74d2436 -/
def halfFmaClamp (v : BitVec 16) : BitVec 16 :=
  if v &&& 0x8000 != 0 || v &&& 0x7fff > 0x7c00 then 0 else if v > 0x3c00 then 0x3c00 else v

/-! ## Examples -/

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

/-- The exact form on the same inputs (1.0, a tie at half the smallest subnormal, rounding up to
it, overflow to infinity or the largest finite value). -/
theorem halfFmaNarrowExact_examples :
    halfFmaNarrowExact false .nearestEven (Format.f64.finiteValue 0x3ff0000000000000) = 0x3c00 ∧
    halfFmaNarrowExact false .nearestEven (Format.f64.finiteValue 0x3e60000000000000) = 0x0000 ∧
    halfFmaNarrowExact false .towardPos (Format.f64.finiteValue 0x3e50000000000000) = 0x0001 ∧
    halfFmaNarrowExact false .nearestEven (Format.f64.finiteValue 0x40f0000000000000) = 0x7c00 ∧
    halfFmaNarrowExact true .nearestEven (Format.f64.finiteValue 0x40f0000000000000) = 0x7bff ∧
    halfFmaNarrowExact false .towardZero (Format.f64.finiteValue 0x40f0000000000000) = 0x7bff := by
  decide +kernel

/-- CLAMP: negatives and NaNs to `+0`, above 1.0 (infinity included) to 1.0, others kept. -/
theorem halfFmaClamp_examples :
    halfFmaClamp 0xbc00 = 0 ∧ halfFmaClamp 0x8000 = 0 ∧ halfFmaClamp 0x7e00 = 0 ∧
    halfFmaClamp 0x7c00 = 0x3c00 ∧ halfFmaClamp 0x4000 = 0x3c00 ∧
    halfFmaClamp 0x3800 = 0x3800 := by
  decide +kernel

end RjArith.Amdgpu.Fp.HalfFmaScalar
