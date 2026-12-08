-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon

/-!
# Scalar fused multiply-add (`src/scalar/scalar_fma.cpp`)

`S_FMAC_F32/F16` (`d = a * b + d`), `S_FMAAK_F32` (`a * b + K`) and `S_FMAMK_F32` (`a * K + c`),
unsuffixed, gfx1150 and gfx1250 (`run`): input flushing, then either the loose model (host
`fmaf`, FP16 widened exactly and narrowed by `float_to_f16`, with an output flush whose tininess
is decided on the exact sum) or the exact FMA models (`halfFmaValue`, `Amdgpu.Fp.fmaValueF32`).
The loose model runs in mode 0 with nearest-even rounding, and always on the gfx1250 forms
outside the exact modes (`Legacy`, any rounding mode for FP32) and for gfx1250 FP16.

Entry policies: the unsuffixed and gfx1150 forms (`policyEntry`) resolve Compatibility to strict,
reject mode 3, and in Compatibility OR `scalarFmaCauses` (gfx1150's inherited rule) into the
status; the gfx1250 forms (`entryGfx1250`) resolve Compatibility to loose (FP16, dropping the
guest flush controls and FP16_OVFL) or strict (FP32), reject the strict modes as requested, and
report nothing.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:21-169 @ e74d2436
-/
namespace RjArith.Scalar.Fma
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar

/-- Whether the exact `x * y + z` of finite FP32 operands, negated when `negative`, is below the
FMA output-flush threshold (`2^-14 - 2^-26` for FP16 results, `2^-126 - 2^-151` for FP32).
Upstream decides it with an exact FP64 product, a rounded FP64 sum and its TwoSum residual:
`absolute < threshold || (absolute == threshold && tail < 0)`; as nearest-even rounding is
monotone and the threshold is an FP64 value, that is the exact comparison.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:88-99 @ e74d2436 -/
def exactSumBelow (half negative : Bool) (x y z : BitVec 32) : Bool :=
  let threshold :=
    if half then Exact.sub .nearestEven (.pow2 (-14)) (.pow2 (-26))
    else Exact.sub .nearestEven (.pow2 (-126)) (.pow2 (-151))
  let e := Exact.fma .nearestEven (Format.f32.finiteValue x) (Format.f32.finiteValue y)
    (Format.f32.finiteValue z)
  (if negative then e.negate else e).cmp threshold == .lt

/-- `run<Half, Accumulate, Legacy, Gfx1150>(flags, mode, d, a, b, c)`: validate (flush
controls, the rounding mode, IEEE mode on gfx1150; no `instruction_flags` bit); C is the old `d`
when accumulating; cut FP16 operands; input flushing. The loose model runs for gfx1250 FP16
(`half && legacy`) and outside the exact modes when `legacy` or the rounding is nearest even:
FP16 outside `legacy` first returns `0xfe00` for 0 × ∞ and the first NaN of A, B, C (quieted
unless gfx1150 runs without IEEE mode); then host `fmaf` (`Host.fma`) on the widened operands,
narrowed by `float_to_f16` (FP16_OVFL saturating); under FLUSH_OUTPUT_DENORMALS a subnormal
result keeps its sign, and so does a smallest-normal result whose exact value lies below
the tininess threshold (`exactSumBelow`). Otherwise the exact models: `halfFmaValue` or
`fmaValueF32` (RDNA3 NaN rules on gfx1150).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:23-111 @ e74d2436 -/
def run (half accumulate legacy gfx1150 : Bool) (flags inst : BitVec 64) (d a b c : BitVec 32) :
    Except RjError (BitVec 32) := do
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpRoundMask |||
    (if gfx1150 then fpIeeeMode else 0))
  let g := GuestFp.ofFlags flags
  let c := if accumulate then d else c
  let s := fpSign half
  let inf := fpInf half
  let a := fpWord half a
  let b := fpWord half b
  let c := fpWord half c
  let a := if g.flushIn then flushInput half a else a
  let b := if g.flushIn then flushInput half b else b
  let c := if g.flushIn then flushInput half c else c
  if (half && legacy) || (!isExact flags && (legacy || g.rounding == .nearestEven)) then
    let ma := a &&& 0x7fff
    let mb := b &&& 0x7fff
    let mc := c &&& 0x7fff
    if half && !legacy && ((ma == 0 && mb == inf) || (mb == 0 && ma == inf)) then
      return 0xfe00
    if half && !legacy && (ma > inf || mb > inf || mc > inf) then
      let nan := if ma > inf then a else if mb > inf then b else c
      return nan ||| (if !gfx1150 || g.ieee then 0x200 else 0)
    let x := if half then wordF16ToF32 a else a
    let y := if half then wordF16ToF32 b else b
    let z := if half then wordF16ToF32 c else c
    let value := Host.fma .f32 x y z
    let result := if half then floatToF16Word value g.fp16Ovfl else value
    if g.flushOut then
      let magnitude := result &&& fpMag half
      if magnitude < fpNormal half then return result &&& s
      if magnitude == fpNormal half && exactSumBelow half (result &&& s != 0) x y z then
        return result &&& s
    return result
  if half then
    return (halfFmaValue gfx1150 g (a.setWidth 16) (b.setWidth 16) (c.setWidth 16)).setWidth 32
  return Amdgpu.Fp.fmaValueF32 a b c g ⟨gfx1150, false⟩

/-- `run_policy<Half, Accumulate, Gfx1150>`: gfx1150 first applies `prepareGfx1150`;
Compatibility resolves to strict; reserved modes are INVALID_FLAGS, mode 3 UNSUPPORTED_FP_STATUS,
a high `instruction_flags` word INVALID_FLAGS; C is the old `d` when accumulating; then `run`
(neither legacy nor accumulating). Compatibility ORs `scalarFmaCauses` of the raw operands and
the result into the status. Returns `d` and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:113-141 @ e74d2436 -/
def policyEntry (half accumulate gfx1150 : Bool) (flags inst : BitVec 64)
    (d a b c status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← if gfx1150 then prepareGfx1150 flags else pure flags
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  let c := if accumulate then d else c
  let r ← run half false false gfx1150 flags inst d a b c
  if !compatibility then return (r, status)
  return (r, status ||| scalarFmaCauses half gfx1150 (GuestFp.ofFlags flags) a b c r)

/-- `run_gfx1250<Half, Accumulate>`: resolve Compatibility to loose (FP16) or strict (FP32),
validate (flush controls, and the rounding mode for FP32; the whole 64-bit `instruction_flags`),
reject a requested strict mode (2 or 3), drop the flush controls and FP16_OVFL for FP16 in
Compatibility, then the legacy `run` without modifiers.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fma.cpp:143-167 @ e74d2436 -/
def entryGfx1250 (half accumulate : Bool) (flags inst : BitVec 64) (d a b c : BitVec 32) :
    Except RjError (BitVec 32) := do
  let semantics := flags &&& semanticsMask
  let flags := resolveCompatibility flags (if half then semLoose else semStrict)
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    (if half then 0 else fpRoundMask))
  if semantics == semStrict || semantics == semStrictWithFpStatus then
    throw .unsupportedSemantics
  let flags := if half && semantics == semCompatibility then
      flags &&& ~~~(fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fp16Ovfl)
    else flags
  run half accumulate true false flags 0 d a b c

/-! ## Examples -/

theorem run_examples :
    (run false false false false 0 0 0 0x3f800000 0x40000000 0x3f800000).toOption =
      some 0x40400000 ∧
    (run true false false false 0 0 0 0x0000 0x7c00 0x7e01).toOption = some 0xfe00 ∧
    (run true false false true 0 0 0 0x3c00 0x7c01 0x3c00).toOption = some 0x7c01 ∧
    (run true false true false 0 0 0 0x0000 0x7c00 0x3c00).toOption = some 0xfe00 ∧
    (run false true false false 0x20000 0 0x3f800000 0x3f800000 0x3f800000 0).toOption =
      some 0x40000000 ∧
    (run false false false false fpFlushOutputDenormals 0 0 0x00800000 0x3f800000 0x80000001).toOption
      = some 0 := by
  decide +kernel

end RjArith.Scalar.Fma
