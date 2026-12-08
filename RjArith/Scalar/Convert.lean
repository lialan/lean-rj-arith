-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon

/-!
# Scalar FP conversions (`src/scalar/scalar_convert.cpp`)

`S_CVT_F32_I32`/`U32`, `S_CVT_I32_F32`/`U32_F32`, `S_CVT_F16_F32`, `S_CVT_F32_F16`,
`S_CVT_HI_F32_F16` and `S_CVT_PK_RTZ_F16_F32` on scalar words (`run`):

- integer → FP32 rounds once in the guest rounding mode (host `float(int)` to nearest even, the
  conversion model's `from_integer` otherwise; both are `fromInteger`);
- FP32 → integer truncates and saturates, a NaN giving 0 (`f32ToInteger`);
- FP32 → FP16 to nearest even uses `float_to_f16` (`floatToF16`, FP16_OVFL saturating) with
  upstream's output flush; a directed mode uses the conversion model's `narrow` (`narrowF16`);
- FP16 → FP32 is exact (`f16_to_float`);
- the packed form converts both words toward zero (`half_rtz`), flushing each half separately.

Inputs are flushed under FLUSH_INPUT_DENORMALS; the unsuffixed forms quiet a NaN source first,
the gfx1250 forms keep legacy NaN payloads.

Entry policies: the unsuffixed forms (`policyEntry`) resolve Compatibility to strict, reject mode
3 (UNSUPPORTED_FP_STATUS) and in Compatibility OR the conversion causes (`conversionCauses`)
into the status (the packed form reports nothing); the gfx1250 forms (`entryGfx1250`) resolve
Compatibility to loose (dropping both flush controls), reject strict modes and report nothing;
the gfx1150 forms (`entryGfx1150`) evaluate the conversion model (`ToFloat`) with MODE.IEEE
choosing NaN quieting for FP16 → FP32, and in Compatibility OR the inherited causes.

The conversion-model pieces (`narrowF16`, `widenF16`, `fromInteger`, `f32ToInteger`) are
unit-owned scalar copies of `conversion/model/conversion.h` (the VALU conversion unit translates
the same header for its lanes).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:26-268 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:83-130 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:153-460 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:21-96 @ e74d2436
-/
namespace RjArith.Scalar.Convert
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar

/-! ## Conversion model (`conversion/model/conversion.h`) -/

/-- A `FloatRounding` as `RjArith.Float.round` options: one rounding in `direction` with
unbounded-exponent tininess (`round_magnitude`); `flushTiny` makes a tiny result a zero of its
sign; on overflow `resolve_overflow` gives infinity to nearest and toward the value's sign, the
largest finite value otherwise and always with `saturate`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:153-172 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:205-269 @ e74d2436 -/
def roundOpts (direction : RoundingMode) (flushTiny saturate : Bool) : RoundOpts :=
  { mode := direction, tininess := .unboundedExponent, flushOutput := flushTiny,
    overflow := if saturate then .saturate else .ieee }

/-- `narrow<F32, F16>`: a finite FP32 encoding rounded once to FP16 (`round_finite`,
`resolve_overflow`); infinity stays infinite; a NaN is quieted and keeps its sign and top ten
payload bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:279-321 @ e74d2436 -/
def narrowF16 (o : RoundOpts) (x : BitVec 32) : BitVec 16 :=
  let sign : BitVec 16 := (x >>> 16).setWidth 16 &&& 0x8000
  let fraction := x &&& 0x7fffff
  if x &&& 0x7f800000 == 0x7f800000 then
    let nan : BitVec 16 := 0x7e00 ||| (fraction >>> 13).setWidth 16
    sign ||| (if fraction == 0 then 0x7c00 else nan)
  else (round .f16 o (Format.f32.finiteValue x)).bits

/-- `widen<F16, F32>` as `ToFloat` applies it: exact; a NaN keeps its payload and is quieted
when `quietNaN` (a signaling NaN otherwise keeps its quiet bit clear, as `f16_to_float` does).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:326-351 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:446-456 @ e74d2436 -/
def widenF16 (quietNaN : Bool) (x : BitVec 16) : BitVec 32 :=
  let w := f16ToF32 x
  if quietNaN && x &&& 0x7fff > 0x7c00 then w ||| 0x400000 else w

/-- `ToFloat<I32/U32, F32>` (`from_integer`): the 32-bit integer (two's complement when
`signed`) rounded once to FP32 in `direction`; zero is `+0`. Host `float(int32_t)` /
`float(uint32_t)` is the nearest-even case.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:355-370 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:427-441 @ e74d2436 -/
def fromInteger (signed : Bool) (direction : RoundingMode) (a : BitVec 32) : BitVec 32 :=
  let neg := signed && a.msb
  let mag := if neg then (0 - a).toNat else a.toNat
  (round .f32 { mode := direction } ⟨neg, mag, 0⟩).bits

/-- `f32_to_integer<Int>(bits, TOWARD_ZERO, NanResult::ZERO)` with `Int` = `int32_t` when
`signed`, else `uint32_t`: a NaN gives 0; other values truncate toward zero and saturate to
`Int`'s range (infinities included; a negative value gives 0 for `uint32_t`), as
two's-complement bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:83-130 @ e74d2436 -/
def f32ToInteger (signed : Bool) (x : BitVec 32) : BitVec 32 :=
  let mag := x &&& 0x7fffffff
  if mag > 0x7f800000 then 0
  else
    let highest : Nat := if signed then 2 ^ 31 - 1 else 2 ^ 32 - 1
    let negativeLimit : Nat := if signed then 2 ^ 31 else 0
    -- Infinity is beyond both bounds.
    let v := Format.f32.finiteValue x
    let units := if mag == 0x7f800000 then 2 ^ 32 else (roundMag .towardZero false v.sig v.exp 0).1
    if x.msb then 0 - BitVec.ofNat 32 (min units negativeLimit)
    else BitVec.ofNat 32 (min units highest)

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

- integer → FP32: `fromInteger` in the guest rounding mode;
- FP32 → FP16 with a directed mode: `narrowF16` of the flushed source (FP16_OVFL saturating,
  FLUSH_OUTPUT_DENORMALS flushing tiny results);
- FP32 → FP16 to nearest even: flush, quiet a NaN unless `legacyNaN`, `float_to_f16`, then under
  FLUSH_OUTPUT_DENORMALS a zero-exponent result, or the smallest normal reached from below
  `0x387ff000`, keeps only its sign;
- otherwise the source (the high half for `HI`, the low half for FP16) and `b` are flushed, a NaN
  source quieted unless `legacyNaN`; FP32 → integer gives `f32ToInteger`, FP16 → FP32
  `f16_to_float`, and the packed form `half_rtz(a) | half_rtz(b) << 16` (quieting NaNs unless
  `legacyNaN`) with each half of zero exponent flushed under FLUSH_OUTPUT_DENORMALS.

Returns `d` (FP16 results zero-extended).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:37-125 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:21-96 @ e74d2436 -/
def runG (op : Op) (legacyNaN : Bool) (flags : BitVec 64) (g : GuestFp) (inst : BitVec 64)
    (a b : BitVec 32) : Except RjError (BitVec 32) := do
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    (if op.rounded then fpRoundMask else 0))
  match op with
  | .signedToFloat => return fromInteger true g.rounding a
  | .unsignedToFloat => return fromInteger false g.rounding a
  | .floatToHalf =>
    if g.rounding != .nearestEven then
      let x := if g.flushIn then flushInput false a else a
      return (narrowF16 (roundOpts g.rounding g.flushOut g.fp16Ovfl) x).setWidth 32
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
    | .floatToSigned => return f32ToInteger true a
    | .floatToUnsigned => return f32ToInteger false a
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
for rounded conversions; no `instruction_flags` bit), then the conversion model `ToFloat` with
the guest controls (`float_policy`: input flush, rounding mode, FLUSH_OUTPUT_DENORMALS flushing
tiny results, FP16_OVFL saturating FP16): integer → FP32 `fromInteger`, FP32 → FP16
`narrowF16`, FP16 → FP32 `widenF16` quieting NaNs under MODE.IEEE, the packed form `narrowF16`
of both words toward zero; FP32 → integer is `runG` without IEEE mode (cleared in the
validated `flags` and in `g`). In Compatibility the
status ORs `conversionCauses` with gfx1150's inherited rule and fractional INEXACT (the packed
form classifies each half as FP32 → FP16 toward zero). Returns `d` and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_convert.cpp:223-268 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:21-39 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:395-460 @ e74d2436 -/
def entryGfx1150 (op : Op) (flags inst : BitVec 64) (a b status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← prepareGfx1150 flags
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
    (if op.rounded then fpRoundMask else 0))
  let g := GuestFp.ofFlags flags
  let g := if op == .packedHalfRtz then { g with rounding := .towardZero } else g
  let flush (half : Bool) (x : BitVec 32) : BitVec 32 := if g.flushIn then flushInput half x else x
  let toHalf (x : BitVec 32) : BitVec 32 :=
    (narrowF16 (roundOpts g.rounding g.flushOut g.fp16Ovfl) (flush false x)).setWidth 32
  let d ← match op with
    | .signedToFloat => pure (fromInteger true g.rounding a)
    | .unsignedToFloat => pure (fromInteger false g.rounding a)
    | .floatToHalf => pure (toHalf a)
    | .halfToFloat | .highHalfToFloat =>
      let input := if op == .highHalfToFloat then a >>> 16 else a
      pure (widenF16 g.ieee ((flush true (input &&& 0xffff)).setWidth 16))
    | .packedHalfRtz => pure (toHalf a ||| (toHalf b <<< 16))
    | _ =>
      runG op false (flags &&& ~~~fpIeeeMode) { g with ieee := false } (inst &&& 0xffffffff) a b
  if !compatibility then return (d, status)
  if op == .packedHalfRtz then
    return (d, status ||| conversionCauses .floatToHalf false true g a (d &&& 0xffff) |||
      conversionCauses .floatToHalf false true g b (d >>> 16))
  return (d, status ||| conversionCauses op true true g a d)

/-! ## Examples -/

theorem model_examples :
    fromInteger true .nearestEven 0xffffffff = 0xbf800000 ∧
    fromInteger false .nearestEven 0xffffffff = 0x4f800000 ∧
    fromInteger false .towardZero 0xffffffff = 0x4f7fffff ∧
    f32ToInteger true 0x4f000000 = 0x7fffffff ∧
    f32ToInteger true 0xcf000000 = 0x80000000 ∧
    f32ToInteger true 0xbfc00000 = 0xffffffff ∧
    f32ToInteger false 0xbf800000 = 0 ∧
    f32ToInteger true 0xff800000 = 0x80000000 ∧
    f32ToInteger false 0x7fc00000 = 0 ∧
    narrowF16 (roundOpts .towardZero false false) 0x47800000 = 0x7bff ∧
    narrowF16 (roundOpts .towardPos false false) 0x47800000 = 0x7c00 ∧
    narrowF16 (roundOpts .towardPos true false) 0x33800001 = 0 ∧
    narrowF16 (roundOpts .towardZero false false) 0x7f800001 = 0x7e00 ∧
    widenF16 false 0x7c01 = 0x7f802000 ∧
    widenF16 true 0x7c01 = 0x7fc02000 := by
  decide +kernel

theorem run_examples :
    (run .floatToHalf false 0 0 0x7f800001 0).toOption = some 0x7e00 ∧
    (run .floatToHalf true 0 0 0x7f800001 0).toOption = some 0x7c01 ∧
    (run .highHalfToFloat false 0 0 0x3c000000 0).toOption = some 0x3f800000 ∧
    (run .packedHalfRtz false 0 0 0x3f800000 0x477fffff).toOption = some 0x7bff3c00 ∧
    (run .floatToSigned false 0 0 0x4f800000 0).toOption = some 0x7fffffff := by
  decide +kernel

end RjArith.Scalar.Convert
