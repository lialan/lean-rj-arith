-- SPDX-License-Identifier: MIT
import RjArith.Float.Unpacked
import RjArith.Float.Status

/-!
# Rounding

`round f opts x` rounds an exact value to format `f` and reports the inexact, underflow and
overflow flags. `RoundOpts` makes every choice explicit:

- `mode`: the rounding direction (`RoundingMode`);
- `tininess`: when a nonzero result counts as tiny (below the smallest normal `2^emin`):
  `beforeRounding` (the exact value), `unboundedExponent` (the value rounded to the format's
  precision with an unbounded exponent range: IEEE 754's "after rounding", and the rule upstream
  states in `rounding_status.h`), or `afterRounding` (the delivered result, rounded with gradual
  underflow, is subnormal or zero);
- `flushOutput`: a tiny result becomes a zero of its sign (flags inexact and underflow);
- `overflow`: `ieee` gives infinity (or the format's NaN without infinities; the largest finite
  value without either) for nearest rounding and rounding away from zero, and the largest finite
  value otherwise; `saturate` always gives the largest finite value;
- `underflowNeedsInexact`: IEEE 754 raises underflow only for an inexact tiny result.

Overflow is judged on the value rounded with an unbounded exponent: it is raised when that value
exceeds the largest finite value (with inexact). Inexact compares the delivered result with the
exact value. Formats without subnormals deliver their smallest normal for results below it.

`roundOdd` (round to odd with an unbounded exponent) and `roundPrec` (round to a precision with
an unbounded exponent) are the intermediate roundings upstream builds exact models on, and
`roundingCauses` is upstream's classification of one rounding (`rounding_causes`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:18-59 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:14-89 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/rounding_status.h:1-68 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/round_increment.h:13-35 @ e74d2436
-/
namespace RjArith.Float

/-- When a nonzero result is tiny. -/
inductive Tininess where
  /-- The exact value is below `2^emin`. -/
  | beforeRounding
  /-- The value rounded to the format's precision with an unbounded exponent range is below
  `2^emin` (IEEE 754 "after rounding"; upstream's unbounded-exponent rule). -/
  | unboundedExponent
  /-- The delivered result (rounded with gradual underflow) is subnormal or zero. -/
  | afterRounding
  deriving DecidableEq, Repr

/-- The result of an overflow. -/
inductive OverflowRule where
  /-- Infinity for nearest rounding and for directed rounding away from zero, the largest finite
  value for rounding toward zero. -/
  | ieee
  /-- Always the largest finite value. -/
  | saturate
  deriving DecidableEq, Repr

/-- Options of `round`. -/
structure RoundOpts where
  mode : RoundingMode := .nearestEven
  tininess : Tininess := .unboundedExponent
  flushOutput : Bool := false
  overflow : OverflowRule := .ieee
  underflowNeedsInexact : Bool := true
  deriving DecidableEq, Repr

/-- A rounded result: the encoding and the flags. -/
structure Rounded (f : Format) where
  bits : BitVec f.width
  status : Status

/-- Whether rounding a magnitude with discarded part `rest` (half weight `half`) increments the
kept part (`round_increment::rounds_up`, plus `nearestUp`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/round_increment.h:18-34 @ e74d2436 -/
def roundsUp (mode : RoundingMode) (neg : Bool) (kept rest half : Nat) : Bool :=
  match mode with
  | .nearestEven => rest > half || (rest == half && kept % 2 == 1)
  | .nearestUp => rest > half || (rest == half && rest != 0 && !neg)
  | .towardPos => rest != 0 && !neg
  | .towardNeg => rest != 0 && neg
  | .towardZero => false

/-- Round the magnitude `sig * 2^exp` (of sign `neg`) to a multiple of `2^q`: the multiple (in
units of `2^q`) and whether bits were discarded. -/
def roundMag (mode : RoundingMode) (neg : Bool) (sig : Nat) (exp q : Int) : Nat × Bool :=
  if q ≤ exp then (sig <<< (exp - q).toNat, false)
  else
    let s := (q - exp).toNat
    if bitLen sig + 1 < s then
      -- Everything is discarded and below half a unit.
      (if roundsUp mode neg 0 sig (sig + 1) then 1 else 0, sig != 0)
    else
      let kept := sig >>> s
      let rest := sig % 2 ^ s
      (kept + (if roundsUp mode neg kept rest (2 ^ (s - 1)) then 1 else 0), rest != 0)

namespace Exact

/-- Round to `p ≥ 1` significant bits with an unbounded exponent range: the rounded value and
whether it is inexact. Zeros are unchanged. -/
def roundPrec (mode : RoundingMode) (p : Nat) (x : Exact) : Exact × Bool :=
  if x.sig = 0 then (x, false)
  else
    let q := x.top - p
    let (m, inexact) := roundMag mode x.neg x.sig x.exp q
    (⟨x.neg, m, q⟩, inexact)

/-- Round to odd at `p ≥ 2` significant bits with an unbounded exponent range: truncate, then
set the last kept bit when anything was discarded. Rounding the result again to at most `p - 2`
bits, in any mode, equals rounding `x` directly; upstream's integer FMA model
(`fma_finite_round_odd`, `fma_shift_jam`) produces this value as FP64 bits.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:14-89 @ e74d2436 -/
def roundOdd (p : Nat) (x : Exact) : Exact :=
  if x.sig = 0 then x
  else
    let q := x.top - p
    let (m, inexact) := roundMag .towardZero x.neg x.sig x.exp q
    ⟨x.neg, m ||| (if inexact then 1 else 0), q⟩

end Exact

namespace Format

/-- The encoding of an overflowing result of sign `neg`. -/
def overflowBits (f : Format) (o : RoundOpts) (neg : Bool) : BitVec f.width :=
  let away := match o.mode with
    | .nearestEven | .nearestUp => true
    | .towardPos => !neg
    | .towardNeg => neg
    | .towardZero => false
  if o.overflow == .ieee && away then
    (if f.hasInf then f.infBits neg else f.nanBits neg)
  else f.maxFiniteBits neg

end Format

/-- Round an exact value to format `f` (see the module docstring).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:18-59 @ e74d2436 -/
def round (f : Format) (o : RoundOpts) (x : Exact) : Rounded f :=
  if x.sig = 0 then ⟨f.zeroBits x.neg, {}⟩
  else
    -- Rounded to the format's precision with an unbounded exponent range.
    let qU : Int := x.top - 1 - f.manBits
    let (mU, _) := roundMag o.mode x.neg x.sig x.exp qU
    let unbounded : Exact := ⟨x.neg, mU, qU⟩
    if unbounded.cmpAbs f.maxFinite == .gt then
      ⟨f.overflowBits o x.neg, { overflow := true, inexact := true }⟩
    else
      let qS : Int := if f.subnormals then max qU (f.emin - f.manBits) else qU
      let (m, inexact) := roundMag o.mode x.neg x.sig x.exp qS
      let tiny := match o.tininess with
        | .beforeRounding => x.top - 1 < f.emin
        | .unboundedExponent => qU + bitLen mU - 1 < f.emin
        | .afterRounding => qS + bitLen m - 1 < f.emin
      if o.flushOutput && tiny then
        ⟨f.zeroBits x.neg, { inexact := true, underflow := true }⟩
      else
        let status := { inexact, underflow := tiny && (inexact || !o.underflowNeedsInexact) }
        if m = 0 then ⟨f.zeroBits x.neg, status⟩
        else
          -- Biased exponent and fraction in one linear formula: a subnormal quantum gives field
          -- 0 (or 1 after rounding up to the smallest normal), a carry gives the next binade.
          let mag : Int := (qS + f.manBits + f.bias - 1) * f.hidden + m
          ⟨f.encode x.neg mag.toNat, status⟩

/-- Upstream's classification of one rounding of a nonzero exact value to `f` in `mode`
(`rounding_causes`): overflow (with inexact) when the value rounded with an unbounded exponent
exceeds the largest finite value; nothing when the delivered `result` equals the exact value;
otherwise inexact, with underflow when the unbounded rounding is below the smallest normal.
`result` is the delivered encoding before output modifiers (it may be flushed).
Upstream: emulation/rocjitsu/lib/arith/src/fp/rounding_status.h:45-66 @ e74d2436 -/
def roundingCauses (f : Format) (mode : RoundingMode) (exact : Exact) (result : BitVec f.width) :
    Status :=
  let (unbounded, _) := exact.roundPrec mode (f.manBits + 1)
  if unbounded.cmpAbs f.maxFinite == .gt then { overflow := true, inexact := true }
  else if (f.toExact? result).any (fun r => r.cmp exact == .eq && (r.sig != 0 || exact.sig == 0)) then {}
  else { inexact := true, underflow := unbounded.cmpAbs f.minNormal == .lt }

/-! ## Boundary examples (binary32 unless stated) -/

/-- Below the smallest subnormal: `2^-150` is a tie and rounds to `+0` (nearest even), `1.5 *
2^-150` rounds to `2^-149`; toward +∞ every positive tiny value gives `2^-149`. -/
theorem round_f32_subnormal :
    (round .f32 {} (.pow2 (-150))).bits = 0x00000000 ∧
    (round .f32 {} (.pow2 (-150))).status = { inexact := true, underflow := true } ∧
    (round .f32 {} ⟨false, 3, -151⟩).bits = 0x00000001 ∧
    (round .f32 { mode := .towardPos } (.pow2 (-1000))).bits = 0x00000001 ∧
    (round .f32 { mode := .towardNeg } (.pow2 (-1000) true)).bits = 0x80000001 ∧
    (round .f32 { mode := .towardZero } (.pow2 (-1000) true)).bits = 0x80000000 ∧
    (round .f32 {} (.pow2 (-149))).status = {} := by
  decide +kernel

/-- The largest finite value plus half a unit is a tie that rounds to infinity (overflow); toward
zero, and toward −∞ for a positive value, it rounds to the largest finite value without overflow;
a quarter unit above the largest finite value rounds back to it. -/
theorem round_f32_overflow :
    (round .f32 {} ⟨false, 0x1ffffff, 103⟩).bits = 0x7f800000 ∧
    (round .f32 {} ⟨false, 0x1ffffff, 103⟩).status = { overflow := true, inexact := true } ∧
    (round .f32 { mode := .towardZero } ⟨false, 0x1ffffff, 103⟩).bits = 0x7f7fffff ∧
    (round .f32 { mode := .towardNeg } ⟨false, 0x1ffffff, 103⟩).bits = 0x7f7fffff ∧
    (round .f32 { mode := .towardNeg } ⟨true, 0x1ffffff, 103⟩).bits = 0xff800000 ∧
    (round .f32 { mode := .towardZero } ⟨false, 0x1ffffff, 103⟩).status = { inexact := true } ∧
    (round .f32 {} ⟨false, 0x3fffffd, 102⟩).bits = 0x7f7fffff ∧
    (round .f32 {} ⟨false, 0x3fffffd, 102⟩).status = { inexact := true } ∧
    (round .f32 { overflow := .saturate } (.pow2 200)).bits = 0x7f7fffff := by
  decide +kernel

/-- `(2^24 - 1) * 2^-150` is just below `2^-126`. Rounded to 24 bits it is `2^-126` (not tiny
with the unbounded-exponent rule, so it survives output flushing) but it is tiny before rounding;
the delivered result is the smallest normal, so it is not tiny after rounding either. -/
theorem round_f32_tininess :
    (round .f32 {} ⟨false, 0x1ffffff, -151⟩).bits = 0x00800000 ∧
    (round .f32 { flushOutput := true } ⟨false, 0x1ffffff, -151⟩).bits = 0x00800000 ∧
    (round .f32 { flushOutput := true, tininess := .beforeRounding } ⟨false, 0x1ffffff, -151⟩).bits =
      0x00000000 ∧
    (round .f32 { tininess := .afterRounding } ⟨false, 0x1ffffff, -151⟩).status = { inexact := true } ∧
    (round .f32 { tininess := .beforeRounding } ⟨false, 0x1ffffff, -151⟩).status =
      { inexact := true, underflow := true } ∧
    (round .f32 { flushOutput := true } ⟨true, 0x1fffffd, -151⟩).bits = 0x80000000 ∧
    (round .f32 { flushOutput := true } ⟨true, 0x1fffffd, -151⟩).status =
      { inexact := true, underflow := true } := by
  decide +kernel

/-- Other formats: f16 65520 overflows (nearest even), 65519 does not; OCP E4M3 has no infinity,
so its overflow is the NaN (`ieee`) or 448 (`saturate`); FNUZ has no negative zero; E2M1 has no
NaN and saturates at 6. -/
theorem round_small_formats :
    (round .f16 {} ⟨false, 65520, 0⟩).bits = 0x7c00 ∧
    (round .f16 {} ⟨false, 65519, 0⟩).bits = 0x7bff ∧
    (round .fp8E4M3 {} ⟨false, 480, 0⟩).bits = 0x7f ∧
    (round .fp8E4M3 {} ⟨false, 464, 0⟩).bits = 0x7e ∧
    (round .fp8E4M3 { overflow := .saturate } ⟨true, 1000, 0⟩).bits = 0xfe ∧
    (round .fp8E4M3Fnuz {} (.pow2 (-100) true)).bits = 0x00 ∧
    (round .fp4E2M1 {} ⟨false, 7, 0⟩).bits = 0x7 ∧
    (round .fp4E2M1 {} ⟨false, 5, 0⟩).bits = 0x6 ∧
    (round .bf16 {} ⟨false, 0x10180, -16⟩).bits = 0x3f81 ∧
    (round .f64 {} ⟨false, 1, -1074⟩).bits = 0x0000000000000001 := by
  decide +kernel

/-- Ties: nearest even, and `nearestUp` (ties toward +∞). -/
theorem round_ties :
    (round .f32 {} ⟨false, 0x1000001, 0⟩).bits = 0x4b800000 ∧
    (round .f32 {} ⟨false, 0x1000003, 0⟩).bits = 0x4b800002 ∧
    (round .f32 { mode := .nearestUp } ⟨false, 0x1000001, 0⟩).bits = 0x4b800001 ∧
    (round .f32 { mode := .nearestUp } ⟨true, 0x1000001, 0⟩).bits = 0xcb800000 := by
  decide +kernel

/-- Round to odd keeps a sticky last bit; `roundPrec` rounds with an unbounded exponent. -/
theorem roundOdd_roundPrec_examples :
    Exact.roundOdd 4 ⟨false, 0b100001, 0⟩ = ⟨false, 0b1001, 2⟩ ∧
    Exact.roundOdd 4 ⟨false, 0b100000, 0⟩ = ⟨false, 0b1000, 2⟩ ∧
    Exact.roundPrec .nearestEven 4 ⟨false, 0b100110, 0⟩ = (⟨false, 0b1010, 2⟩, true) ∧
    Exact.roundPrec .nearestEven 24 (.pow2 (-1000)) = (⟨false, 0x800000, -1023⟩, false) := by
  decide +kernel

/-- `roundingCauses`: exact results raise nothing, tiny inexact ones underflow, overflow comes
with inexact. -/
theorem roundingCauses_examples :
    roundingCauses .f32 .nearestEven (.pow2 (-149)) 0x00000001 = {} ∧
    roundingCauses .f32 .nearestEven ⟨false, 3, -151⟩ 0x00000001 =
      { inexact := true, underflow := true } ∧
    roundingCauses .f32 .nearestEven ⟨false, 3, -151⟩ 0x00000000 =
      { inexact := true, underflow := true } ∧
    roundingCauses .f32 .towardZero (.pow2 128) 0x7f7fffff = { overflow := true, inexact := true } ∧
    roundingCauses .f32 .nearestEven ⟨false, 3, 0⟩ 0x40400000 = {} := by
  decide +kernel

end RjArith.Float
