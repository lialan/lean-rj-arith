-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon
import RjArith.Amdgpu.Conversion.Basic

/-!
# Scalar FP conversions (`src/scalar/scalar_convert.cpp`)

`S_CVT_F32_I32`/`U32`, `S_CVT_I32_F32`/`U32_F32`, `S_CVT_F16_F32`, `S_CVT_F32_F16`,
`S_CVT_HI_F32_F16` and `S_CVT_PK_RTZ_F16_F32` on scalar words (`run`):

- integer → FP32 rounds once in the guest rounding mode (host `float(int)` to nearest even, the
  VALU lane `convert32` otherwise; both are `Amdgpu.Conversion.convert32Lane`);
- FP32 → integer truncates and saturates, a NaN giving 0 (`convert32Lane` without guest
  controls);
- FP32 → FP16 to nearest even uses `float_to_f16` (`Float.Half.floatToF16`, FP16_OVFL
  saturating) with upstream's output flush; a directed mode uses the VALU lane `convert16`
  (`Amdgpu.Conversion.convert16Lane`);
- FP16 → FP32 is exact (`f16_to_float`, `wordF16ToF32`);
- the packed form converts both words toward zero (`half_rtz`, `halfRtz`), flushing each half
  separately.

Inputs are flushed under FLUSH_INPUT_DENORMALS; the unsuffixed forms quiet a NaN source first,
the gfx1250 forms keep legacy NaN payloads.

Entry policies: the unsuffixed forms (`policyEntry`) resolve Compatibility to strict, reject mode
3 (UNSUPPORTED_FP_STATUS) and in Compatibility OR the conversion causes (`conversionCauses`)
into the status (the packed form reports nothing); the gfx1250 forms (`entryGfx1250`) resolve
Compatibility to loose (dropping both flush controls), reject strict modes and report nothing;
the gfx1150 forms (`entryGfx1150`) evaluate the conversion model through
`Amdgpu.Conversion.floatPolicy` with MODE.IEEE choosing NaN quieting for FP16 → FP32, and in
Compatibility OR the inherited causes.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:26-268 @ e74d2436
-/
namespace RjArith.Scalar.Convert
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar.FpCommon

/-! ## FP16 narrowing toward zero -/

/-- `half_rtz<QuietNaN>`: FP32 to FP16 toward zero, finite overflow giving the largest finite
value; a NaN keeps its sign and top ten payload bits, quieted (`quietNaN`, as the conversion
model's `narrow` does) or else unquieted with payload 1 when those bits are zero (as
`float_to_f16`).
Upstream: emulation/rocjitsu/lib/arith/src/common/half_conversion.h:14-36 @ e74d2436 -/
def halfRtz (quietNaN : Bool) (raw : BitVec 32) : BitVec 16 :=
  if !quietNaN && raw &&& 0x7fffffff > 0x7f800000 then Float.Half.floatToF16 raw
  else Float.Convert.narrow .f32 .f16 { direction := .towardZero } raw

/-! ## Scalar conversions -/

/-- The scalar conversions (`Convert`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:26-35 @ e74d2436 -/
inductive Op where
  | signedToFloat
  | unsignedToFloat
  | floatToSigned
  | floatToUnsigned
  | floatToHalf
  | halfToFloat
  | highHalfToFloat
  | packedHalfRtz
  deriving DecidableEq, Repr

/-- Conversions that round once into the destination (and so accept a guest rounding mode).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:42-43 @ e74d2436 -/
def Op.rounded : Op → Bool
  | .signedToFloat | .unsignedToFloat | .floatToHalf => true
  | _ => false

/-- Conversions with an FP16 source (`half`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:82 @ e74d2436 -/
def Op.halfSource : Op → Bool
  | .halfToFloat | .highHalfToFloat => true
  | _ => false

/-- `run<Op, LegacyNaN>(flags, mode, d, a, b)` with the guest controls `g` of `flags` decoded by
the caller: validate (flush controls, the rounding mode for rounded conversions; no
`instruction_flags` bit), then:

- integer → FP32: `convert32Lane` in the guest rounding mode;
- FP32 → FP16 with a directed mode: `convert16Lane` (input flushing, FP16_OVFL saturating,
  FLUSH_OUTPUT_DENORMALS flushing tiny results);
- FP32 → FP16 to nearest even: flush, quiet a NaN unless `legacyNaN`, `float_to_f16`, then under
  FLUSH_OUTPUT_DENORMALS a zero-exponent result, or the smallest normal reached from below
  `0x387ff000`, keeps only its sign;
- otherwise the source (the high half for `HI`, the low half for FP16) and `b` are flushed, a NaN
  source quieted unless `legacyNaN`; FP32 → integer gives `convert32Lane` without guest
  controls, FP16 → FP32
  `f16_to_float`, and the packed form `half_rtz(a) | half_rtz(b) << 16` (quieting NaNs unless
  `legacyNaN`) with each half of zero exponent flushed under FLUSH_OUTPUT_DENORMALS.

Returns `d` (FP16 results zero-extended).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:37-125 @ e74d2436 -/
def runG (op : Op) (legacyNaN : Bool) (flags : BitVec 64) (g : GuestFp) (inst : BitVec 64)
    (a b : BitVec 32) : Except RjError (BitVec 32) := do
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    (if op.rounded then fpRoundMask else 0))
  match op with
  | .signedToFloat => return Amdgpu.Conversion.convert32Lane .signedToFloat g 0 a
  | .unsignedToFloat => return Amdgpu.Conversion.convert32Lane .unsignedToFloat g 0 a
  | .floatToHalf =>
    if g.rounding != .nearestEven then
      return Amdgpu.Conversion.convert16Lane .floatToHalf g 0 true a
    let x := if g.flushIn then flushInput false a else a
    let x := if !legacyNaN && isNaNBits false x then x ||| fpQuiet false else x
    let result := floatToF16Word x g.fp16Ovfl
    if g.flushOut && (result &&& 0x7c00 == 0 ||
        (result &&& 0x7fff == 0x400 && x &&& 0x7fffffff < 0x387ff000)) then
      return result &&& 0x8000
    return result
  | _ =>
    let half := op.halfSource
    let a := if op == .highHalfToFloat then a >>> 16 else a
    let a := fpWord half a
    let a := if g.flushIn then flushInput half a else a
    let b := if g.flushIn then flushInput false b else b
    let a := if !legacyNaN && isNaNBits half a then a ||| fpQuiet half else a
    match op with
    | .floatToSigned => return Amdgpu.Conversion.convert32Lane .floatToSigned (.ofFlags 0) 0 a
    | .floatToUnsigned =>
      return Amdgpu.Conversion.convert32Lane .floatToUnsigned (.ofFlags 0) 0 a
    | .packedHalfRtz =>
      let result := (halfRtz (!legacyNaN) a).setWidth 32 |||
        ((halfRtz (!legacyNaN) b).setWidth 32 <<< 16)
      if !g.flushOut then return result
      let result := if result &&& 0x7c00 == 0 then result &&& 0xffff8000 else result
      return if result &&& 0x7c000000 == 0 then result &&& 0x8000ffff else result
    | _ => return wordF16ToF32 a

/-- `runG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:37-125 @ e74d2436 -/
def run (op : Op) (legacyNaN : Bool) (flags inst : BitVec 64) (a b : BitVec 32) :
    Except RjError (BitVec 32) :=
  runG op legacyNaN flags (GuestFp.ofFlags flags) inst a b

/-- `conversion_causes<Op, FractionalInexact, Inherited>(flags, a, result)` with the guest
controls `g` of `flags`: the packed form
reports nothing; integer → FP32 classifies the exact integer against `result`
(`scalarResultCauses` when `inherited`, else `roundingCauses` of a nonzero source); the FP
sources (the high half for `HI`) give `scalarInputCauses`, are flushed under
FLUSH_INPUT_DENORMALS, then FP32 → integer reports INVALID alone for a non-finite value, a value
below the destination range or a truncation above it, and with `fractionalInexact` INEXACT for
a discarded fraction; FP ↔ FP classifies a finite value against `result` (inherited), or a
finite nonzero one (`roundingCauses`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:127-178 @ e74d2436 -/
def conversionCauses (op : Op) (fractionalInexact inherited : Bool) (g : GuestFp)
    (a result : BitVec 32) : BitVec 32 :=
  match op with
  | .packedHalfRtz => 0
  | .signedToFloat | .unsignedToFloat =>
    let neg := op == .signedToFloat && a.msb
    let exact : Exact := ⟨neg, if neg then (0 - a).toNat else a.toNat, 0⟩
    if inherited then scalarResultCauses false exact result g.rounding
    else if a == 0 then 0
    else (roundingCauses .f32 g.rounding exact result).causes
  | _ =>
    let half := op.halfSource
    let a := if op == .highHalfToFloat then a >>> 16 else a
    let a := a &&& (fpSign half ||| fpMag half)
    let causes := scalarInputCauses half a g
    let a := if g.flushIn && a &&& fpMag half < fpNormal half then a &&& fpSign half else a
    let finite := a &&& fpMag half < fpInf half
    let exact := fpValue half a
    match op with
    | .floatToSigned | .floatToUnsigned =>
      let signed := op == .floatToSigned
      let low : Exact := if signed then ⟨true, 2 ^ 31, 0⟩ else .zero
      let high : Nat := if signed then 2 ^ 31 - 1 else 2 ^ 32 - 1
      -- `trunc(exact)` and whether it discards a fraction.
      let (units, fraction) := roundMag .towardZero exact.neg exact.sig exact.exp 0
      if !finite || exact.cmp low == .lt || (!exact.neg && units > high) then exceptionInvalid
      else if fractionalInexact && fraction then causes ||| exceptionInexact
      else causes
    | _ =>
      if inherited then
        if finite then causes ||| scalarResultCauses (!half) exact result g.rounding else causes
      else if finite && exact.sig != 0 then
        if half then causes ||| (roundingCauses .f32 g.rounding exact result).causes
        else causes ||| (roundingCauses .f16 g.rounding exact (result.setWidth 16)).causes
      else causes

/-- `run_policy<Op>`: Compatibility resolves to strict; reserved modes are INVALID_FLAGS, mode 3
UNSUPPORTED_FP_STATUS, a high `instruction_flags` word INVALID_FLAGS; then `run`. In
Compatibility (except the packed form) the status ORs `conversionCauses` of the raw source.
Returns `d` and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:180-202 @ e74d2436 -/
def policyEntry (op : Op) (flags inst : BitVec 64) (a b status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  let g := GuestFp.ofFlags flags
  let d ← runG op false flags g inst a b
  if op != .packedHalfRtz && compatibility then
    return (d, status ||| conversionCauses op false false g a d)
  return (d, status)

/-- `run_gfx1250<Op>`: resolve Compatibility to loose, validate (flush controls, the whole 64-bit
`instruction_flags`), reject strict modes; Compatibility drops both flush controls (in `g`, not
`flags`; FP16_OVFL stays); then `runG` with legacy NaNs and no modifiers.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:204-221 @ e74d2436 -/
def entryGfx1250 (op : Op) (flags inst : BitVec 64) (a b : BitVec 32) :
    Except RjError (BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let g := GuestFp.ofFlags flags
  let g := if compatibility then { g with flushIn := false, flushOut := false } else g
  runG op true flags g 0 a b

/-- `run_gfx1150<Op>`: `prepareGfx1150`, validate (flush controls, IEEE mode, the rounding mode
for rounded conversions; no `instruction_flags` bit), then the conversion model `ToFloat` of
`float_policy(flags, 0, quiet)` (`Amdgpu.Conversion.floatPolicy`: input flush, rounding mode,
FLUSH_OUTPUT_DENORMALS flushing tiny results, FP16_OVFL saturating FP16, MODE.IEEE quieting NaNs
of FP16 → FP32) for integer → FP32, FP32 → FP16, FP16 → FP32 and the packed form (both words
toward zero); FP32 → integer is `runG` without IEEE mode (cleared in the validated `flags` and in
`g`). In Compatibility the status ORs `conversionCauses` with gfx1150's inherited rule and
fractional INEXACT (the packed form classifies each half as FP32 → FP16 toward zero). Returns `d`
and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:223-268 @ e74d2436 -/
def entryGfx1150 (op : Op) (flags inst : BitVec 64) (a b status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← prepareGfx1150 flags
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
    (if op.rounded then fpRoundMask else 0))
  let g := GuestFp.ofFlags flags
  let g := if op == .packedHalfRtz then { g with rounding := .towardZero } else g
  let toHalf (x : BitVec 32) : BitVec 32 :=
    ((Amdgpu.Conversion.floatPolicy g 0 g.fp16Ovfl g.ieee).float .f32 .f16 x).setWidth 32
  let d : BitVec 32 ← match op with
    | .signedToFloat | .unsignedToFloat =>
      pure ((Amdgpu.Conversion.floatPolicy g 0 false g.ieee).integer (op == .signedToFloat) 32
        .f32 a)
    | .floatToHalf => pure (toHalf a)
    | .halfToFloat | .highHalfToFloat =>
      let input := if op == .highHalfToFloat then a >>> 16 else a
      pure ((Amdgpu.Conversion.floatPolicy g 0 false g.ieee).float .f16 .f32 (input.setWidth 16))
    | .packedHalfRtz => pure (toHalf a ||| (toHalf b <<< 16))
    | _ =>
      runG op false (flags &&& ~~~fpIeeeMode) { g with ieee := false } (inst &&& 0xffffffff) a b
  if !compatibility then return (d, status)
  if op == .packedHalfRtz then
    return (d, status ||| conversionCauses .floatToHalf false true g a (d &&& 0xffff) |||
      conversionCauses .floatToHalf false true g b (d >>> 16))
  return (d, status ||| conversionCauses op true true g a d)

/-! ## Examples -/

theorem halfRtz_examples :
    halfRtz true 0x3f800000 = 0x3c00 ∧ halfRtz true 0x477fffff = 0x7bff ∧
    halfRtz true 0x7f800001 = 0x7e00 ∧ halfRtz false 0x7f800001 = 0x7c01 ∧
    halfRtz true 0x387fffff = 0x03ff ∧ halfRtz true 0xc7800000 = 0xfbff := by
  decide +kernel

theorem run_examples :
    (run .floatToHalf false 0 0 0x7f800001 0).toOption = some 0x7e00 ∧
    (run .floatToHalf true 0 0 0x7f800001 0).toOption = some 0x7c01 ∧
    (run .highHalfToFloat false 0 0 0x3c000000 0).toOption = some 0x3f800000 ∧
    (run .packedHalfRtz false 0 0 0x3f800000 0x477fffff).toOption = some 0x7bff3c00 ∧
    (run .floatToSigned false 0 0 0x4f800000 0).toOption = some 0x7fffffff ∧
    (run .floatToSigned false 0 0 0xbfc00000 0).toOption = some 0xffffffff ∧
    (run .floatToUnsigned false 0 0 0xbf800000 0).toOption = some 0 ∧
    (run .floatToUnsigned false 0 0 0x7fc00000 0).toOption = some 0 ∧
    (run .signedToFloat false 0 0 0xffffffff 0).toOption = some 0xbf800000 ∧
    (run .unsignedToFloat false fpRoundZero 0 0xffffffff 0).toOption = some 0x4f7fffff ∧
    (run .floatToHalf false fpRoundZero 0 0x47800000 0).toOption = some 0x7bff ∧
    (run .floatToHalf false fpRoundUp 0 0x47800000 0).toOption = some 0x7c00 ∧
    (run .floatToHalf false fpRoundZero 0 0x7f800001 0).toOption = some 0x7e00 := by
  decide +kernel

end RjArith.Scalar.Convert
