-- SPDX-License-Identifier: MIT
import RjArith.Float.Round

/-!
# Format conversions of exact values

The format-generic part of upstream's conversion model (`conversion/model/conversion.h`):

- `FloatRounding` and `FloatRounding.opts`: the rounding of a float destination (direction,
  flushing of tiny results, saturation, an exact power-of-two prescale) as `RoundOpts`;
- `narrow`, `widen`, `fromInteger`: one rounding of the exact source value with
  `RjArith.Float.round` (unbounded-exponent tininess, so `flush_tiny` flushes exactly the results
  that are tiny after rounding with an unbounded exponent); NaNs keep sign and payload, quieted;
- `f32ToInteger` and `NanResult`: saturating FP32 to integer conversion in any `RoundingMode`.

The AMDGPU output modifiers and guest-control decoding stay in `RjArith.Amdgpu` (`ToFloat`,
`floatPolicy` in `RjArith.Amdgpu.Conversion`). The FP16 encoders of `common/float_encoding.h` are
in `RjArith.Float.Half`.
-/
namespace RjArith.Float.Convert
open RjArith RjArith.Float

/-- Rounding of a float destination (`FloatRounding`): direction, flushing of tiny results,
saturation instead of overflow to infinity, and an exact power-of-two prescale (SDWA OMOD).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:166-172 @ e74d2436 -/
structure FloatRounding where
  direction : RoundingMode := .nearestEven
  flushTiny : Bool := false
  saturate : Bool := false
  prescale : Int := 0
  deriving DecidableEq, Repr

/-- The `round` options of a float destination: `round_magnitude` flushes a result unless the
value is normal or rounds (at the destination precision, unbounded exponent) to the smallest
normal, which is unbounded-exponent tininess; `resolve_overflow` is the IEEE overflow rule of
the direction, or the largest finite value when saturating.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:209-269 @ e74d2436 -/
def FloatRounding.opts (p : FloatRounding) : RoundOpts :=
  { mode := p.direction, tininess := .unboundedExponent, flushOutput := p.flushTiny,
    overflow := if p.saturate then .saturate else .ieee }

/-- Narrow to a format with fewer fraction bits (`narrow<From, To>`): a NaN becomes the quiet
NaN of its sign keeping the top payload bits, an infinity stays, a finite value is scaled by
`2^prescale` and rounded once (`round_finite`, `resolve_overflow`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:279-321 @ e74d2436 -/
def narrow (src dst : Format) (p : FloatRounding) (x : BitVec src.width) : BitVec dst.width :=
  match src.decode x with
  | .nan neg _ payload =>
    dst.encode neg (dst.expAllOnes * dst.hidden ||| dst.quietMask |||
      payload >>> (src.manBits - dst.manBits))
  | .inf neg => dst.infBits neg
  | .finite v => (round dst p.opts (v.scale p.prescale)).bits

/-- Widen exactly to a format with more fraction bits (`widen<From, To>`, then the `quiet_nan`
choice of `ToFloat::convert`): a NaN keeps its sign and payload and is quieted unless
`quietNaN` is false and it is signaling.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:326-351 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:449-456 @ e74d2436 -/
def widen (src dst : Format) (quietNaN : Bool) (x : BitVec src.width) : BitVec dst.width :=
  match src.decode x with
  | .nan neg quiet payload =>
    dst.encode neg (dst.expAllOnes * dst.hidden |||
      (if quietNaN || quiet then dst.quietMask else 0) ||| payload <<< (dst.manBits - src.manBits))
  | .inf neg => dst.infBits neg
  | .finite v => (round dst {} v).bits

/-- An integer magnitude of sign `neg`, scaled by `2^prescale` and rounded once
(`from_integer`); zero is `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:355-370 @ e74d2436 -/
def fromInteger (dst : Format) (p : FloatRounding) (neg : Bool) (mag : Nat) : BitVec dst.width :=
  (round dst p.opts ⟨neg, mag, p.prescale⟩).bits

/-- The NaN result of an FP32-to-integer conversion (`NanResult`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:45-49 @ e74d2436 -/
inductive NanResult where
  | zero
  | saturateBySign
  deriving DecidableEq, Repr

/-- Saturating FP32 to a `width`-bit integer (`f32_to_integer<Int>`), as 32-bit two's
complement: the value rounded to an integer in `rounding` (`nearestUp` for NEAREST_UP), clamped
to the integer's range (an unsigned destination clamps negative values to 0); infinities
saturate by sign; NaNs give 0 or saturate by sign.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:87-130 @ e74d2436 -/
def f32ToInteger (signed : Bool) (width : Nat) (rounding : RoundingMode) (nan : NanResult)
    (bits : BitVec 32) : BitVec 32 :=
  let highest : Nat := if signed then 2 ^ (width - 1) - 1 else 2 ^ width - 1
  let negativeLimit : Nat := if signed then 2 ^ (width - 1) else 0
  let saturated (neg : Bool) : BitVec 32 :=
    if neg then -BitVec.ofNat 32 negativeLimit else BitVec.ofNat 32 highest
  match Format.f32.decode bits with
  | .nan neg _ _ => if nan == .saturateBySign then saturated neg else 0
  | .inf neg => saturated neg
  | .finite v =>
    let units := (roundMag rounding v.neg v.sig v.exp 0).1
    if v.neg then -BitVec.ofNat 32 (min units negativeLimit)
    else BitVec.ofNat 32 (min units highest)

end RjArith.Float.Convert
