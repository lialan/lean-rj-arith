-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Graphics.Rounding

/-!
# Mixed FP16/FP32 FMA (the RDNA3 entries interpolation calls)

Interpolation repairs guest-controlled and nonfinite cases through the public mixed-precision FMA
entries `rj_arith_v_fma_mix_f32_w32`, `rj_arith_v_fma_mixlo_f16_w32` and
`rj_arith_v_fma_mixhi_f16_w32` (and their Wave64 forms), the RDNA3 instances of
`mixed_fma<Dst, Rdna3 = true>` in `fp/mixed_fma.cpp`. This module translates exactly those entries
at CPU level 0, for the graphics unit's own use: `fp/mixed_fma.cpp` belongs to the FP FMA unit,
which had not translated it when this unit was written; the two translations should be unified
when that unit lands (the `_gfx12` and gfx908 entries are not translated here).

Per lane: sources decoded by `mixedFmaInput` (FP16 selected by `MIX_F16`, half by `HIGH`, input
flushing per element type, then ABS and NEG); an FP32 destination takes the exact FMA model
(`RjArith.Amdgpu.Fp.fmaValueF32`, target gfx11) in the exact modes and host `fmaf` in Loose; an
FP16 destination half takes `mixedFmaHalfValue` in every mode (Loose only drops the guest
rounding).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:18-179 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:272-354 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:1-100 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_control.h:1-23 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-- The destination of a mixed FMA (`MixedFma`): FP32, or the low or high FP16 half (the other
half is kept).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.h:1-50 @ e74d2436 -/
inductive MixDst where
  | float
  | low
  | high
  deriving DecidableEq, Repr

/-- Whether a mixed source is flushed (`mixed_fma_flush_input`, modifiers at operand A's
positions): an FP16 source follows the FP16 input-denormal policy when one is set, else (and for
FP32 sources) FLUSH_INPUT_DENORMALS.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_control.h:14-21 @ e74d2436 -/
def mixedFmaFlushInput (g : GuestFp) (mode : BitVec 64) : Bool :=
  if mode &&& mixF16A != 0 then g.flushInF16.getD false else g.flushIn

/-- Decode one mixed source (`mixed_fma_input`, modifiers at operand A's positions): flushing (an
FP16 subnormal half becomes the zero of its sign, an FP32 subnormal likewise), FP16 widening of
the half `HIGH_A` selects, then ABS and NEG.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:21-43 @ e74d2436 -/
def mixedFmaInput (raw : BitVec 32) (mode : BitVec 64) (flush : Bool) : BitVec 32 :=
  let shift : Nat := if mode &&& aluHighA != 0 then 16 else 0
  let f16 := mode &&& mixF16A != 0
  let raw :=
    if !flush then raw
    else if f16 then
      (if (raw >>> shift) &&& 0x7c00 == 0 then raw &&& ~~~((0x7fff : BitVec 32) <<< shift) else raw)
    else if raw &&& 0x7f800000 == 0 then raw &&& 0x80000000
    else raw
  let raw := if f16 then f16ToF32 ((raw >>> shift).setWidth 16) else raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  if mode &&& aluNegA != 0 then raw ^^^ 0x80000000 else raw

/-- The FP16 result of an FMA with a nonfinite FP32 operand (`mixed_fma_special`): 0 × ∞ gives
`0xfe00`; then the first NaN (A, B, C) narrowed with its sign and top payload bits and the quiet
bit set; then infinite products (`0xfe00` against an opposite infinite C); then C's infinity.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:45-63 @ e74d2436 -/
def mixedFmaSpecial (a b c : BitVec 32) : BitVec 16 :=
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let mc := c &&& 0x7fffffff
  if (ma == 0 && mb == 0x7f800000) || (mb == 0 && ma == 0x7f800000) then 0xfe00
  else if ma > 0x7f800000 || mb > 0x7f800000 || mc > 0x7f800000 then
    let nan := if ma > 0x7f800000 then a else if mb > 0x7f800000 then b else c
    (((nan >>> 16) &&& 0x8000) ||| 0x7e00 ||| ((nan >>> 13) &&& 1023)).setWidth 16
  else if ma == 0x7f800000 || mb == 0x7f800000 then
    let sign := (a ^^^ b) &&& 0x80000000
    if mc == 0x7f800000 && (sign ^^^ c) &&& 0x80000000 != 0 then 0xfe00
    else ((sign >>> 16) ||| 0x7c00).setWidth 16
  else (((c >>> 16) &&& 0x8000) ||| 0x7c00).setWidth 16

/-- The FP16 FMA of decoded FP32 sources (`mixed_fma_half_value`): nonfinite operands by
`mixedFmaSpecial`; otherwise the exact `a * b + c` (IEEE zero signs) rounded once to binary16 in
the guest rounding, FP16_OVFL saturating overflow, and output flushing of results that are tiny
with an unbounded exponent (upstream: the FP64 round-to-odd intermediate, `half_fma_narrow` and
its rounding-dependent tininess threshold). CLAMP (`half_fma_clamp`) keeps a NaN under
DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:65-98 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436 -/
def mixedFmaHalfValue (a b c : BitVec 32) (clamp : Bool) (g : GuestFp) : BitVec 16 :=
  let result : BitVec 16 :=
    if nonfiniteF32 a || nonfiniteF32 b || nonfiniteF32 c then mixedFmaSpecial a b c
    else
      let x := Exact.fma g.rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
        (Format.f32.finiteValue c)
      (round .f16 { mode := g.rounding, flushOutput := g.flushOut,
                    overflow := if g.fp16Ovfl then .saturate else .ieee } x).bits
  let keepNaN := g.dx10ClampOff && result &&& 0x7fff > 0x7c00
  if clamp && !keepNaN then halfFmaClamp result else result

/-- The instruction controls mixed FMA accepts (`known`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:36-40 @ e74d2436 -/
def mixKnown : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluNegC ||| aluAbsA ||| aluAbsB ||| aluAbsC ||| aluClamp ||| aluHighA |||
    aluHighB ||| aluHighC ||| mixF16A ||| mixF16B ||| mixF16C

/-- One lane of the RDNA3 mixed FMA at CPU level 0 (the scalar loop of `mixed_fma`): decoded
sources; FP32 destination: `fmaValueF32` (gfx11) and `fmaClampF32` when `exact`, else host
`fmaf`, output flushing and the host CLAMP (kept NaN under DX10_CLAMP_OFF); FP16 destination:
`mixedFmaHalfValue` into the selected half of `old`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:109-145 @ e74d2436 -/
def mixedFmaLane (dst : MixDst) (exact : Bool) (g : GuestFp) (mode : BitVec 64)
    (old a b c : BitVec 32) : BitVec 32 :=
  let x := mixedFmaInput a mode (mixedFmaFlushInput g mode)
  let y := mixedFmaInput b (mode >>> 1) (mixedFmaFlushInput g (mode >>> 1))
  let z := mixedFmaInput c (mode >>> 2) (mixedFmaFlushInput g (mode >>> 2))
  let clamp := mode &&& aluClamp != 0
  match dst with
  | .float =>
    if exact then
      let v := Fp.fmaValueF32 x y z g .gfx11
      if clamp then Fp.fmaClampF32 v g else v
    else
      let v := Host.fma .f32 x y z
      let v := if g.flushOut then flushDenormF32 v else v
      if clamp && !(g.dx10ClampOff && Format.f32.isNaN v) then hostClampF32 v else v
  | .low => (old &&& 0xffff0000) ||| (mixedFmaHalfValue x y z clamp g).setWidth 32
  | .high => (old &&& 0x0000ffff) ||| ((mixedFmaHalfValue x y z clamp g).setWidth 32 <<< 16)

/-- `mixed_fma<Dst, Rdna3 = true>`: DPP routes A (`Dpp.dispatch`); unknown controls, the FP16
input-denormal encoding 3 and FP-status semantics are rejected; an empty EXEC changes nothing;
Loose drops the guest rounding; active lanes get `mixedFmaLane`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:23-152 @ e74d2436 -/
def mixedFma (dst : MixDst) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~mixKnown)
      (kFmaGuestFpFlags ||| fpInputDenormalsF16Mask ||| fpDx10ClampOff)
    if flags &&& fpInputDenormalsF16Mask == fpInputDenormalsF16Mask then throw .invalidFlags
    if reportsFpStatus flags then throw .unsupportedFpStatus
    if exec == 0 then return d
    let flags := if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags
    let g := GuestFp.ofFlags flags
    let exact := isExact flags
    return Vgpr.mapExec exec d fun i => mixedFmaLane dst exact g mode d[i] a[i] b[i] c[i]

/-- `mixed_fma_wave64<Dst, Rdna3 = true>`: validate with EXEC 0, keep D for an empty EXEC, then
each half with its own two DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:154-179 @ e74d2436 -/
def mixedFmaWave64 (dst : MixDst) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => mixedFma dst flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The public RDNA3 Wave32 entries (`rj_arith_v_fma_mix_f32_w32`, `..._mixlo_f16_w32`,
`..._mixhi_f16_w32`): Compatibility resolves to strict, then `mixedFma`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:272-312 @ e74d2436 -/
def mixedFmaEntry (dst : MixDst) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  let flags ← resolveAndValidate flags semStrict
  mixedFma dst flags mode exec d a b c

/-- The public RDNA3 Wave64 entries: Compatibility resolves to strict, then `mixedFmaWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:314-354 @ e74d2436 -/
def mixedFmaEntryWave64 (dst : MixDst) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  let flags ← resolveAndValidate flags semStrict
  mixedFmaWave64 dst flags mode exec d a b c

/-! ## Examples -/

/-- Source decoding (FP16 halves, flushing, modifiers), the nonfinite FP16 results, rounding,
saturation, output flushing at the unbounded-exponent threshold, CLAMP. -/
theorem mixedFma_examples :
    mixedFmaInput 0x3c000000 (mixF16A ||| aluHighA) false = 0x3f800000 ∧
    mixedFmaInput 0x00000001 mixF16A true = 0x00000000 ∧
    mixedFmaInput 0x00008001 (mixF16A ||| aluNegA) true = 0x00000000 ∧
    mixedFmaInput 0x00000001 aluNegA true = 0x80000000 ∧
    mixedFmaSpecial 0 0x7f800000 0x7fc00000 = 0xfe00 ∧
    mixedFmaSpecial 0x3f800000 0xff800001 0x7fc00000 = 0xfe00 ∧
    mixedFmaSpecial 0x7f800000 0x3f800000 0xff800000 = 0xfe00 ∧
    mixedFmaSpecial 0x7f800000 0xbf800000 0 = 0xfc00 ∧
    mixedFmaHalfValue 0x3f800000 0x3f800000 0x3f800000 false (.ofFlags 0) = 0x4000 ∧
    mixedFmaHalfValue 0x47800000 0x3f800000 0 false (.ofFlags 0) = 0x7c00 ∧
    mixedFmaHalfValue 0x47800000 0x3f800000 0 false (.ofFlags fp16Ovfl) = 0x7bff ∧
    mixedFmaHalfValue 0x387ff000 0x3f800000 0 false (.ofFlags fpFlushOutputDenormals) = 0x0400 ∧
    mixedFmaHalfValue 0x387fe000 0x3f800000 0 false (.ofFlags fpFlushOutputDenormals) = 0 ∧
    mixedFmaHalfValue 0x387fe000 0x3f800000 0 false (.ofFlags 0) = 0x0400 ∧
    mixedFmaHalfValue 0x387fc000 0x3f800000 0 false (.ofFlags fpFlushOutputDenormals) = 0 ∧
    mixedFmaHalfValue 0x3f800000 0x3f800000 0xbf800000 false (.ofFlags fpRoundDown) = 0x8000 ∧
    mixedFmaHalfValue 0x7f800001 0x3f800000 0 true (.ofFlags fpDx10ClampOff) = 0x7e00 ∧
    mixedFmaHalfValue 0x7f800001 0x3f800000 0 true (.ofFlags 0) = 0 := by
  decide +kernel

end RjArith.Amdgpu.Graphics
