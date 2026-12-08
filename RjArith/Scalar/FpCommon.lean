-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary
import RjArith.Scalar.Basic

/-!
# Scalar FP16/FP32: shared encodings, conversions, FP16 FMA and status classifiers

Helpers shared by the scalar FP kernels (`RjArith.Scalar.{Fp,FpCompare,Convert,Round,Fma,Pseudo}`):

- FP16/FP32 encoding constants of a 32-bit scalar word (upstream's `template <bool Half>`
  parameters; an FP16 operand occupies the low half of its word);
- `f16ToF32` (`f16_to_float`, exact, NaN payloads kept unquieted), `floatToF16`
  (`float_to_f16`, nearest even, NaN payloads kept, optional finite saturation) and `halfRtz`
  (`half_rtz`, toward zero with saturation);
- `halfFmaValue`: the FP16 FMA model of `half_fma_value` without instruction modifiers (every
  scalar caller passes `instruction_flags = 0`);
- `prepareGfx1150` (`prepare_gfx1150_scalar`), the semantics policy of the gfx1150 forms;
- the scalar FP status classifiers of `scalar/fp_status.h` (`scalarInputCauses`,
  `scalarResultCauses`, `scalarFmaCauses`);
- `belowFlushThreshold`, the exact-value tininess test of the loose MUL and FMA output flush.

The FP32 cases reuse the shared VALU helpers (`Amdgpu.flushDenormF32`, `Amdgpu.Fp.isNaNF32`,
`Amdgpu.Fp.binaryInputCausesF32`); the FP16 cases, the conversions and `halfFmaValue` are
unit-owned translations of `common/float_encoding.h`, `common/half_conversion.h` and
`fp/half_fma_scalar.h`, which no shared module translates on main.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-77 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/half_conversion.h:14-36 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-201 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/fp_status.h:20-123 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/gfx1150_policy.h:12-19 @ e74d2436
-/
namespace RjArith.Scalar
open RjArith.Float RjArith.Amdgpu

/-! ## Encodings of a scalar word -/

/-- The sign bit (`Half ? 0x8000 : 0x80000000`). -/
def fpSign (half : Bool) : BitVec 32 := if half then 0x8000 else 0x80000000
/-- The magnitude mask (`sign - 1`). -/
def fpMag (half : Bool) : BitVec 32 := if half then 0x7fff else 0x7fffffff
/-- The infinity magnitude, also the exponent mask. -/
def fpInf (half : Bool) : BitVec 32 := if half then 0x7c00 else 0x7f800000
/-- The quiet bit of a NaN. -/
def fpQuiet (half : Bool) : BitVec 32 := if half then 0x200 else 0x400000
/-- The smallest normal magnitude. -/
def fpNormal (half : Bool) : BitVec 32 := if half then 0x400 else 0x800000
/-- The encoding of 1.0. -/
def fpOne (half : Bool) : BitVec 32 := if half then 0x3c00 else 0x3f800000

/-- The operand bits of a scalar word: FP16 operands keep the low half (`a &= 65535`). -/
def fpWord (half : Bool) (x : BitVec 32) : BitVec 32 := if half then x &&& 0xffff else x

/-- Guest input flushing of a scalar operand: a zero exponent field keeps only the sign
(`if (!(x & inf)) x &= sign`); FP32 is `flush_denorm_f32`. -/
def flushInput (half : Bool) (x : BitVec 32) : BitVec 32 :=
  if half then (if x &&& 0x7c00 == 0 then x &&& 0x8000 else x) else flushDenormF32 x

/-- Whether the operand bits encode a NaN (`(x & magnitude) > infinity`). -/
def isNaNBits (half : Bool) (x : BitVec 32) : Bool :=
  if half then x &&& 0x7fff > 0x7c00 else Amdgpu.Fp.isNaNF32 x

/-- The value of finite operand bits (`scalar_fp_value<Half>`: the FP16 low half or the FP32
word; garbage for NaNs and infinities, which callers exclude).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/fp_status.h:20-23 @ e74d2436 -/
def fpValue (half : Bool) (bits : BitVec 32) : Exact :=
  if half then Format.f16.finiteValue (bits.setWidth 16) else Format.f32.finiteValue bits

/-- The finite value of result bits, `none` for NaNs and infinities. -/
def fpValue? (half : Bool) (bits : BitVec 32) : Option Exact :=
  if half then Format.f16.toExact? (bits.setWidth 16) else Format.f32.toExact? bits

/-! ## gfx1150 policy -/

/-- `prepare_gfx1150_scalar`: mode 3 is UNSUPPORTED_FP_STATUS; Compatibility resolves to strict;
reserved modes are INVALID_FLAGS. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/gfx1150_policy.h:12-19 @ e74d2436 -/
def prepareGfx1150 (flags : BitVec 64) : Except RjError (BitVec 64) := do
  if flags &&& semanticsMask == semStrictWithFpStatus then throw .unsupportedFpStatus
  resolveAndValidate flags semStrict

/-! ## Conversions -/

/-- `f16_to_float`: the exact FP32 encoding of an FP16 encoding. Subnormals normalize (a
fraction of bit length `p` has value `2^(p - 25)` times `1.f`, exponent field `p + 102`);
NaN payloads move up 13 bits unquieted.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (x : BitVec 16) : BitVec 32 :=
  let sign : BitVec 32 := (x &&& 0x8000).setWidth 32 <<< 16
  let e := ((x >>> 10) &&& 31).toNat
  let frac : BitVec 32 := (x &&& 1023).setWidth 32
  if e = 31 then sign ||| 0x7f800000 ||| (frac <<< 13)
  else if e = 0 then
    if frac = 0 then sign
    else
      let p := bitLen frac.toNat
      sign ||| BitVec.ofNat 32 ((p + 102) * 2 ^ 23) ||| ((frac <<< (24 - p)) &&& 0x7fffff)
  else sign ||| BitVec.ofNat 32 ((e + 112) * 2 ^ 23) ||| (frac <<< 13)

/-- `f16_to_float` of the low half of a scalar word. -/
def wordF16ToF32 (x : BitVec 32) : BitVec 32 := f16ToF32 (x.setWidth 16)

/-- `float_to_f16(value, saturate)`: FP32 to FP16, nearest even. A NaN keeps its sign and the top
ten payload bits (or payload 1 when those are zero), unquieted; finite overflow gives infinity
or, with `saturate`, the largest finite value.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (x : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  let sign : BitVec 16 := (x >>> 16).setWidth 16 &&& 0x8000
  let e := ((x >>> 23) &&& 255).toNat
  let frac := (x &&& 0x7fffff).toNat
  let overflow : BitVec 16 := sign ||| (if saturate then 0x7bff else 0x7c00)
  if e = 255 then
    let payload := frac >>> 13
    sign ||| 0x7c00 ||| BitVec.ofNat 16 (if frac = 0 then 0 else if payload = 0 then 1 else payload)
  else if e ≤ 112 then
    -- `adjusted = exponent - 112 <= 0`: below `-10` (exponent < 102) the value rounds to zero.
    if e < 102 then sign
    else
      let sig := frac ||| 0x800000
      let shift := 126 - e
      let rounded := sig >>> shift
      let tail := sig % 2 ^ shift
      let half := 2 ^ (shift - 1)
      sign ||| BitVec.ofNat 16
        (rounded + if tail > half || (tail == half && rounded % 2 == 1) then 1 else 0)
  else if 31 ≤ e - 112 then overflow
  else
    let rounded := frac >>> 13
    let tail := frac % 8192
    let rounded := rounded + if tail > 4096 || (tail == 4096 && rounded % 2 == 1) then 1 else 0
    let adjusted := if rounded = 1024 then e - 112 + 1 else e - 112
    let rounded := if rounded = 1024 then 0 else rounded
    if 31 ≤ adjusted then overflow
    else sign ||| BitVec.ofNat 16 (adjusted * 1024 + rounded)

/-- `float_to_f16` zero-extended to a scalar word. -/
def floatToF16Word (x : BitVec 32) (saturate : Bool := false) : BitVec 32 :=
  (floatToF16 x saturate).setWidth 32

/-- `half_rtz<QuietNaN>`: FP32 to FP16 toward zero, finite overflow saturating to `0x7bff`. A NaN
keeps its top ten payload bits, with the quiet bit set (`quietNaN`) or else payload 1 when
those bits are zero.
Upstream: emulation/rocjitsu/lib/arith/src/common/half_conversion.h:14-36 @ e74d2436 -/
def halfRtz (quietNaN : Bool) (raw : BitVec 32) : BitVec 16 :=
  let sign : BitVec 16 := (raw >>> 16).setWidth 16 &&& 0x8000
  let e := ((raw >>> 23) &&& 255).toNat
  let frac := (raw &&& 0x7fffff).toNat
  if e = 255 then
    let payload := frac >>> 13
    let payload := if frac = 0 then payload
      else if quietNaN then payload ||| 0x200 else if payload = 0 then 1 else payload
    sign ||| 0x7c00 ||| BitVec.ofNat 16 payload
  else if e ≤ 112 then
    sign ||| BitVec.ofNat 16 (if e < 102 then 0 else (frac ||| 0x800000) >>> (126 - e))
  else if 31 ≤ e - 112 then sign ||| 0x7bff
  else sign ||| BitVec.ofNat 16 ((e - 112) * 1024 + (frac >>> 13))

/-! ## FP16 FMA -/

/-- `half_fma_value<Rdna3>(a, b, c, 0, flags)`, the FP16 FMA of the scalar callers (no
instruction modifiers): guest input flushing; 0 × ∞ gives `0xfe00`; the first NaN of A, B, C,
quieted unless `rdna3` runs without IEEE mode; an infinite product (`0xfe00` against an
opposite infinite C); an infinite C; otherwise `a * b + c` rounded once to FP16 in the guest
rounding mode.

Upstream rounds an integer round-to-odd FP64 intermediate (`fma_finite_round_odd`) with
`half_fma_narrow` (overflow gives the largest finite value toward zero, infinity otherwise),
saturates an infinite result under FP16_OVFL, and flushes the result to its sign under
FLUSH_OUTPUT_DENORMALS when `half_fma_tiny` holds: the encoding is subnormal, or it is the
smallest normal and the value rounded to 11 bits with an unbounded exponent is below `2^-14`.
That is `RjArith.Float.round` of the exact value with unbounded-exponent tininess and output
flushing, overflow `.saturate` under FP16_OVFL; exact zeros follow `Exact.fma` (upstream:
matching zero signs kept, other zero sums `+0`, `-0` toward −∞).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-72 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:84-201 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:26-86 @ e74d2436 -/
def halfFmaValue (rdna3 : Bool) (g : GuestFp) (a b c : BitVec 16) : BitVec 16 :=
  let flush (x : BitVec 16) : BitVec 16 :=
    if g.flushIn && x &&& 0x7fff < 0x400 then x &&& 0x8000 else x
  let a := flush a
  let b := flush b
  let c := flush c
  let quiet := !rdna3 || g.ieee
  let ma := a &&& 0x7fff
  let mb := b &&& 0x7fff
  let mc := c &&& 0x7fff
  let aNaN := ma > 0x7c00
  let bNaN := mb > 0x7c00
  let cNaN := mc > 0x7c00
  let nan := aNaN || bNaN || cNaN
  let invalidProduct := (ma == 0 && mb == 0x7c00) || (mb == 0 && ma == 0x7c00)
  let opposite := !nan && (ma == 0x7c00 || mb == 0x7c00) && mc == 0x7c00 &&
    (a ^^^ b ^^^ c) &&& 0x8000 != 0
  if invalidProduct then 0xfe00
  else if nan then (if aNaN then a else if bNaN then b else c) ||| (if quiet then 0x200 else 0)
  else if ma == 0x7c00 || mb == 0x7c00 then
    if opposite then 0xfe00 else ((a ^^^ b) &&& 0x8000) ||| 0x7c00
  else if mc == 0x7c00 then c
  else
    let x := Exact.fma g.rounding (Format.f16.finiteValue a) (Format.f16.finiteValue b)
      (Format.f16.finiteValue c)
    let opts : RoundOpts :=
      { mode := g.rounding, tininess := .unboundedExponent, flushOutput := g.flushOut,
        overflow := if g.fp16Ovfl then .saturate else .ieee }
    (round .f16 opts x).bits

/-! ## Loose output flush -/

/-- Whether an exact value is below the output-flush threshold of the loose MUL and FMA models
(`2^-14 - 2^-26` for FP16 results, `2^-126 - 2^-151` for FP32): a quarter subnormal ULP below
the smallest normal, the values that round to it only by unbounded-exponent rounding. MUL tests
the magnitude of the product, FMA the sum with the result's sign folded in.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:123-130 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:88-99 @ e74d2436 -/
def belowFlushThreshold (half : Bool) (x : Exact) : Bool :=
  let threshold :=
    if half then Exact.sub .nearestEven (.pow2 (-14)) (.pow2 (-26))
    else Exact.sub .nearestEven (.pow2 (-126)) (.pow2 (-151))
  x.cmp threshold == .lt

/-! ## FP status (`scalar/fp_status.h`) -/

/-- `scalar_input_causes<Half>`: INVALID for a signaling NaN, else INPUT_DENORM for a nonzero
subnormal unless the guest flushes input denormals (FP32: `binary_input_causes_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/fp_status.h:25-38 @ e74d2436 -/
def scalarInputCauses (half : Bool) (bits : BitVec 32) (g : GuestFp) : BitVec 32 :=
  if half then
    let m := bits &&& 0x7fff
    if m > 0x7c00 && m &&& 0x200 == 0 then exceptionInvalid
    else if !g.flushIn && m != 0 && m < 0x400 then exceptionInputDenorm
    else 0
  else Amdgpu.Fp.binaryInputCausesF32 bits g

/-- `scalar_result_causes<Half>`, gfx1150's inherited classifier of a finite exact value against
the stored result: nothing when the result has the exact value (zeros of either sign are equal,
as `double` comparison makes them); otherwise INEXACT with OVERFLOW by rocjitsu's thresholds
(`|exact| ≥ 2^16 - 2^4` (FP16) or `2^128 - 2^103` (FP32) to nearest, `> limit - ulp` when
rounding outward, `≥ limit` otherwise), else UNDERFLOW when the stored magnitude is below the
smallest normal.

Upstream passes a 53-bit round-to-odd `double` of the exact value; the equality and the
threshold comparisons (thresholds of at most 25 significant bits) agree on the exact value.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/fp_status.h:40-61 @ e74d2436 -/
def scalarResultCauses (half : Bool) (exact : Exact) (result : BitVec 32) (rounding : RoundingMode) :
    BitVec 32 :=
  if (fpValue? half result).any (fun r => r.cmp exact == .eq) then 0
  else
    let limitExp : Int := if half then 16 else 128
    let ulpExp : Int := if half then 5 else 104
    let limit := Exact.pow2 limitExp
    let mag := exact.abs
    let positive := exact.sig != 0 && !exact.neg
    let negative := exact.sig != 0 && exact.neg
    let outward := (rounding == .towardPos && positive) || (rounding == .towardNeg && negative)
    let overflow :=
      if rounding == .nearestEven then
        mag.cmp (Exact.sub .nearestEven limit (.pow2 (ulpExp - 1))) != .lt
      else if outward then mag.cmp (Exact.sub .nearestEven limit (.pow2 ulpExp)) == .gt
      else mag.cmp limit != .lt
    exceptionInexact |||
      (if overflow then exceptionOverflow
       else if result &&& fpMag half < fpNormal half then exceptionUnderflow else 0)

/-- `scalar_fma_causes<Half, Inherited>(flags, a, b, c, result)`: the causes of the scalar FMA
model (also used for ADD/SUB/MUL lowered to FMA). Inputs are cut to their format, flushed under
FLUSH_INPUT_DENORMALS and classified (`scalarInputCauses`); INVALID for 0 × ∞ and for an
infinite product against an opposite infinite C (non-NaN operands); for finite operands the
rounding of the exact `a * b + c` against `result`: gfx1150's inherited rule
(`scalarResultCauses`, `inherited`) or the shared rule (`RjArith.Float.roundingCauses`, skipped
for an exact zero). A NaN result drops INPUT_DENORM.

The inherited rule's FP64 TwoSum with an odd-nudged sum is the 53-bit round-to-odd value of the
exact sum (operands of FP16/FP32 cannot overflow FP64), on which `scalarResultCauses` decides as
on the exact value; the shared rule's `fma_finite_round_odd` likewise.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/fp_status.h:63-123 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/rounding_status.h:42-66 @ e74d2436 -/
def scalarFmaCauses (half inherited : Bool) (g : GuestFp) (a b c result : BitVec 32) : BitVec 32 :=
  let s := fpSign half
  let m := fpMag half
  let inf := fpInf half
  let prep (x : BitVec 32) : BitVec 32 :=
    let x := x &&& (s ||| m)
    if g.flushIn then flushInput half x else x
  let a := prep a
  let b := prep b
  let c := prep c
  let causes := scalarInputCauses half a g ||| scalarInputCauses half b g |||
    scalarInputCauses half c g
  let x := a &&& m
  let y := b &&& m
  let z := c &&& m
  let invalid := (x == 0 && y == inf) || (x == inf && y == 0) ||
    ((x == inf || y == inf) && x ≤ inf && y ≤ inf && z == inf && (a ^^^ b ^^^ c) &&& s != 0)
  let causes := if invalid then causes ||| exceptionInvalid else causes
  let causes :=
    if x < inf && y < inf && z < inf then
      let exact := Exact.fma g.rounding (fpValue half a) (fpValue half b) (fpValue half c)
      if inherited then causes ||| scalarResultCauses half exact result g.rounding
      else if exact.sig = 0 then causes
      else if half then causes ||| (roundingCauses .f16 g.rounding exact (result.setWidth 16)).causes
      else causes ||| (roundingCauses .f32 g.rounding exact result).causes
    else causes
  if result &&& m > inf then causes &&& ~~~exceptionInputDenorm else causes

/-! ## Examples -/

theorem f16ToF32_examples :
    f16ToF32 0x3c00 = 0x3f800000 ∧ f16ToF32 0x0001 = 0x33800000 ∧ f16ToF32 0x03ff = 0x387fc000 ∧
    f16ToF32 0x8200 = 0xb8000000 ∧ f16ToF32 0x7c01 = 0x7f802000 ∧ f16ToF32 0xfc00 = 0xff800000 ∧
    f16ToF32 0x7bff = 0x477fe000 := by
  decide +kernel

theorem floatToF16_examples :
    floatToF16 0x3f800000 = 0x3c00 ∧ floatToF16 0x33000000 = 0 ∧ floatToF16 0x33000001 = 1 ∧
    floatToF16 0x477ff000 = 0x7c00 ∧ floatToF16 0x477ff000 true = 0x7bff ∧
    floatToF16 0x477fefff = 0x7bff ∧ floatToF16 0x7f800001 = 0x7c01 ∧
    floatToF16 0xffc00000 = 0xfe00 ∧ floatToF16 0x387fe000 = 0x0400 := by
  decide +kernel

theorem halfRtz_examples :
    halfRtz true 0x3f800000 = 0x3c00 ∧ halfRtz true 0x477fffff = 0x7bff ∧
    halfRtz true 0x7f800001 = 0x7e00 ∧ halfRtz false 0x7f800001 = 0x7c01 ∧
    halfRtz true 0x387fffff = 0x03ff ∧ halfRtz true 0xc7800000 = 0xfbff := by
  decide +kernel

theorem halfFmaValue_examples :
    halfFmaValue false (.ofFlags 0) 0x3c00 0x3c00 0x3c00 = 0x4000 ∧
    halfFmaValue false (.ofFlags 0) 0x0000 0x7c00 0x7e01 = 0xfe00 ∧
    halfFmaValue true (.ofFlags 0) 0x3c00 0x7c01 0x3c00 = 0x7c01 ∧
    halfFmaValue false (.ofFlags 0) 0x3c00 0x7c01 0x3c00 = 0x7e01 ∧
    halfFmaValue false (.ofFlags 0) 0x7bff 0x4000 0x0000 = 0x7c00 ∧
    halfFmaValue false (.ofFlags fp16Ovfl) 0x7bff 0x4000 0x0000 = 0x7bff ∧
    halfFmaValue false (.ofFlags fpRoundZero) 0x7bff 0x4000 0x0000 = 0x7bff ∧
    halfFmaValue false (.ofFlags fpRoundDown) 0x3c00 0x3c00 0xbc00 = 0x8000 ∧
    halfFmaValue false (.ofFlags fpFlushOutputDenormals) 0x3c00 0x03ff 0x0000 = 0x0000 := by
  decide +kernel

end RjArith.Scalar
