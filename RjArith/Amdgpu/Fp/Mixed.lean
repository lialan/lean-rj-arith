-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.FmaFamily

/-!
# Mixed-precision FMA and MAD

The kernels of `src/fp/mixed_fma.cpp` (gfx11/gfx12 `V_FMA_MIX_F32`, `V_FMA_MIXLO_F16`,
`V_FMA_MIXHI_F16`), `src/fp/mixed_mad.cpp` (CDNA `V_MAD_MIX*` and the gfx950 forms that select
between MAD and the gfx11 FMA), `src/fp/mixed_fma_gfx908.cpp` (gfx908 two-stage MAD_MIX) and
`src/fp/mixed_bf16.cpp` (gfx1250 BF16 mixed FMA), at CPU level 0.

Sources are FP32 words or, with `MIX_F16`/`MIX_BF16`, a selected FP16/BF16 half widened exactly
(`mixedFmaInput`, `bf16Input`). FP32 results use the FMA model of `RjArith.Amdgpu.Fp.Fma`
(`fmaValueF32`) or host `fmaf` (`RjArith.Float.Host.fma`); FP16 results round the exact
`a * b + c` once (`mixedFmaHalfValue`: upstream narrows an integer round-to-odd FP64 intermediate,
`RjArith.Float.fmaFiniteRoundOdd_eq`, which equals rounding the exact value,
`RjArith.Float.round_f64_roundOdd_fma_f32`) or narrow an FP32
intermediate (`halfNarrowF32`, `half_fma_narrow` of a widened `float`). The written half of `d`
is selected by the destination (`MixedDst`); the other half is preserved.

Helpers missing from the shared Float layer, defined here: `f16ToF32Bits` (`f16_to_float`, NaN
bits kept), `floatToF16Special` (`float_to_f16` of an infinity or NaN), `floatToBf16`
(`float_to_bf16` of a non-NaN), `halfFmaClamp`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:1-354 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:1-100 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:1-244 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:1-148 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:1-195 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.Mixed
open RjArith.Float

/-- Destination of a mixed FMA (`rocjitsu::arith::MixedFma`): the FP32 word, or the low or high
FP16/BF16 half (the other half is preserved).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.h:13 @ e74d2436 -/
inductive MixedDst where
  | float
  | low
  | high
  deriving DecidableEq, Repr

/-- Bit position of a half destination (`High` 16, otherwise 0). -/
def MixedDst.shift : MixedDst → Nat
  | .high => 16
  | _ => 0

/-- Write a mixed result: the FP32 word, or `half` into the selected half of `old`. -/
def MixedDst.write (dst : MixedDst) (old : BitVec 32) (value : BitVec 32) : BitVec 32 :=
  match dst with
  | .float => value
  | _ => (old &&& ~~~((0xffff : BitVec 32) <<< dst.shift)) ||| ((value &&& 0xffff) <<< dst.shift)

/-- The written FP16/BF16 element of a half destination (element 0 low, 1 high); every element
for an FP32 word. -/
def MixedDst.written (dst : MixedDst) (e : Nat) : Bool :=
  match dst with
  | .float => true
  | .low => e == 0
  | .high => e == 1

/-! ## Format helpers -/

/-- `f16_to_float`: widen FP16 bits to FP32 exactly; infinities and NaNs keep sign and payload
(`fraction << 13`, a signaling NaN stays signaling).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32Bits (h : BitVec 16) : BitVec 32 :=
  if h &&& 0x7c00 == 0x7c00 then
    ((h.setWidth 32 &&& 0x8000) <<< 16) ||| 0x7f800000 ||| ((h.setWidth 32 &&& 0x3ff) <<< 13)
  else Host.convert .f16 .f32 h

/-- `float_to_f16` of an FP32 infinity or NaN: the sign, the FP16 infinity exponent and the top
ten fraction bits (1 when they are zero but the fraction is not); no quieting.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-51 @ e74d2436 -/
def floatToF16Special (bits : BitVec 32) : BitVec 16 :=
  let sign := (bits >>> 16) &&& 0x8000
  let fraction := bits &&& 0x7fffff
  let payload := fraction >>> 13
  (sign ||| 0x7c00 ||| (if fraction == 0 then 0 else if payload == 0 then 1 else payload)).setWidth 16

/-- `float_to_bf16` of a non-NaN FP32 value: round to nearest even by adding `0x7fff` plus the
kept LSB (infinities stay infinite).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:80-86 @ e74d2436 -/
def floatToBf16 (bits : BitVec 32) : BitVec 16 :=
  ((bits + 0x7fff + ((bits >>> 16) &&& 1)) >>> 16).setWidth 16

/-- `half_fma_narrow` of a finite FP32 value widened to FP64: round to FP16 in `rounding` with
gradual underflow; overflow gives infinity, or the largest finite value when rounding toward zero
or with `saturate` (FP16_OVFL).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436 -/
def halfNarrowF32 (bits : BitVec 32) (saturate : Bool) (rounding : RoundingMode) : BitVec 16 :=
  (round .f16 { mode := rounding, overflow := if saturate then .saturate else .ieee }
    (Format.f32.finiteValue bits)).bits

/-- Clamp FP16 bits to [0, 1]; negatives and NaNs become `+0` (`half_fma_clamp`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:74-77 @ e74d2436 -/
def halfFmaClamp (v : BitVec 16) : BitVec 16 :=
  if v &&& 0x8000 != 0 || v &&& 0x7fff > 0x7c00 then 0 else if v > 0x3c00 then 0x3c00 else v

/-! ## Host operand orders (gap G4)

Host `fmaf` returns the first NaN of its arguments in a fixed order (`RjArith.Float.Host.fma`), so
the NaN result of the loose mixed paths depends on the argument order the compiler emitted, which
differs between inlined and out-of-line copies of the same source call. Each order below is
binary-observed (G4), pinned e74d2436: read from the pinned library at CPU level 0
(`oracle/fma_argorder` re-checks it on a re-pin).
-/

/-- The loose FP32 mixed FMA's host call (`mixed_fma<Float>`, also the gfx908 MAD_MIX FP32 step):
binary-observed (G4), pinned e74d2436: `fmaf(A, B, C)` (`oracle/fma_argorder` re-checks it on a
re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:128-129 @ e74d2436 -/
def mixedFmaHostFma (x y z : BitVec 32) : BitVec 32 := Host.fma .f32 x y z

/-- `mixed_mad_value`'s host call: binary-observed (G4), pinned e74d2436. The source writes
`__builtin_fmaf(x, y, z)`; the copy the FP32 destination runs calls `fmaf(A, B, C)`, the out-of-line
copy the FP16 destinations call `fmaf(B, A, C)` (`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:23 @ e74d2436 -/
def mixedMadHostFma (dst : MixedDst) (x y z : BitVec 32) : BitVec 32 :=
  match dst with
  | .float => Host.fma .f32 x y z
  | _ => Host.fma .f32 y x z

/-- `mixed_bf16_value`'s host call: binary-observed (G4), pinned e74d2436. The source writes
`__builtin_fmaf(x, y, z)`; the copy for a BF16 source C (`bf16C`) calls `fmaf(A, B, C)`, the copy
for an FP32 C `fmaf(B, A, C)` (`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:129 @ e74d2436 -/
def mixedBf16HostFma (bf16C : Bool) (a b c : BitVec 32) : BitVec 32 :=
  if bf16C then Host.fma .f32 a b c else Host.fma .f32 b a c

/-! ## Mixed FP16/FP32 FMA (`mixed_fma.cpp`) -/

/-- Instruction controls of the mixed FMA/MAD instructions: NEG/ABS per source, CLAMP, HIGH per
source and MIX_F16 per source.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:36-40 @ e74d2436 -/
def mixedKnown : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluNegC ||| aluAbsA ||| aluAbsB ||| aluAbsC ||| aluClamp |||
    aluHighA ||| aluHighB ||| aluHighC ||| mixF16A ||| mixF16B ||| mixF16C

/-- Input flushing of a mixed source (`mixed_fma_flush_input`): an FP16 source follows the FP16
input-denormal policy when one is set, every other source FLUSH_INPUT_DENORMALS. `mode` holds the
source's controls at operand A's positions.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_control.h:14-21 @ e74d2436 -/
def mixedFmaFlushInput (g : GuestFp) (mode : BitVec 64) : Bool :=
  if mode &&& mixF16A != 0 then g.flushInF16.getD false else g.flushIn

/-- Decode one mixed source (`mixed_fma_input`): optional flushing of the selected FP16 half or
of the FP32 word (keeping the sign), FP16 widening of the selected half, then ABS and NEG.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:21-43 @ e74d2436 -/
def mixedFmaInput (raw : BitVec 32) (mode : BitVec 64) (flush : Bool := false) : BitVec 32 :=
  let shift := if mode &&& aluHighA != 0 then 16 else 0
  let half := mode &&& mixF16A != 0
  let raw :=
    if flush then
      if half then (if (raw >>> shift) &&& 0x7c00 == 0 then raw &&& ~~~((0x7fff : BitVec 32) <<< shift) else raw)
      else if raw &&& 0x7f800000 == 0 then raw &&& 0x80000000 else raw
    else raw
  let raw := if half then f16ToF32Bits ((raw >>> shift).setWidth 16) else raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  if mode &&& aluNegA != 0 then raw ^^^ 0x80000000 else raw

/-- The FP16 result of FP32 sources with an infinity or NaN (`mixed_fma_special`): 0 × ∞ gives
`0xfe00` (even with a NaN C); the first NaN of A, B, C narrowed and quieted; an infinite product
(`0xfe00` against an opposite infinite C); else C's infinity.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:45-63 @ e74d2436 -/
def mixedFmaSpecial (a b c : BitVec 32) : BitVec 16 :=
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let mc := c &&& 0x7fffffff
  let r : BitVec 32 :=
    if (ma == 0 && mb == 0x7f800000) || (mb == 0 && ma == 0x7f800000) then 0xfe00
    else if ma > 0x7f800000 || mb > 0x7f800000 || mc > 0x7f800000 then
      let nan := if ma > 0x7f800000 then a else if mb > 0x7f800000 then b else c
      ((nan >>> 16) &&& 0x8000) ||| 0x7e00 ||| ((nan >>> 13) &&& 1023)
    else if ma == 0x7f800000 || mb == 0x7f800000 then
      let sign := (a ^^^ b) &&& 0x80000000
      if mc == 0x7f800000 && (sign ^^^ c) &&& 0x80000000 != 0 then 0xfe00
      else (sign >>> 16) ||| 0x7c00
    else ((c >>> 16) &&& 0x8000) ||| 0x7c00
  r.setWidth 16

/-- `mixed_fma_half_value`: FP32 sources fused and rounded once to FP16 in the guest rounding
mode (IEEE exact-zero signs), FP16_OVFL saturating, output flushing with unbounded-exponent
tininess; then CLAMP, which keeps a NaN under DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_scalar.h:65-98 @ e74d2436 -/
def mixedFmaHalfValue (a b c : BitVec 32) (clamp : Bool) (g : GuestFp) : BitVec 16 :=
  let result :=
    if a &&& 0x7fffffff ≥ 0x7f800000 || b &&& 0x7fffffff ≥ 0x7f800000 ||
        c &&& 0x7fffffff ≥ 0x7f800000 then mixedFmaSpecial a b c
    else
      let x := Exact.fma g.rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
        (Format.f32.finiteValue c)
      let opts : RoundOpts :=
        { mode := g.rounding, tininess := .unboundedExponent, flushOutput := g.flushOut,
          overflow := if g.fp16Ovfl then .saturate else .ieee }
      (round .f16 opts x).bits
  let keepNaN := g.dx10ClampOff && result &&& 0x7fff > 0x7c00
  if clamp && !keepNaN then halfFmaClamp result else result

/-- `mixedFmaHalfValue` as compiled (`mixedFmaHalfValue_csimp`): the sum through `Exact.addR`. -/
def mixedFmaHalfValueImpl (a b c : BitVec 32) (clamp : Bool) (g : GuestFp) : BitVec 16 :=
  let result :=
    if a &&& 0x7fffffff ≥ 0x7f800000 || b &&& 0x7fffffff ≥ 0x7f800000 ||
        c &&& 0x7fffffff ≥ 0x7f800000 then mixedFmaSpecial a b c
    else
      let x := Exact.addR (Format.f16.manBits + 1) g.rounding
        ((Format.f32.finiteValue a).mul (Format.f32.finiteValue b)) (Format.f32.finiteValue c)
      let opts : RoundOpts :=
        { mode := g.rounding, tininess := .unboundedExponent, flushOutput := g.flushOut,
          overflow := if g.fp16Ovfl then .saturate else .ieee }
      (round .f16 opts x).bits
  let keepNaN := g.dx10ClampOff && result &&& 0x7fff > 0x7c00
  if clamp && !keepNaN then halfFmaClamp result else result

@[csimp] theorem mixedFmaHalfValue_csimp : @mixedFmaHalfValue = @mixedFmaHalfValueImpl := by
  funext a b c clamp g
  simp only [mixedFmaHalfValue, mixedFmaHalfValueImpl, round_fma_addR]

/-- One lane of `mixed_fma<Dst, Rdna3>` (`flags` with ROUND already cleared in loose mode): decode
the sources; an FP32 destination takes `fmaValueF32` and `fmaClampF32` in exact modes, host `fmaf`
(`mixedFmaHostFma`), output flushing and CLAMP (NaN kept under DX10_CLAMP_OFF) in loose mode; a half
destination takes `mixedFmaHalfValue` in every mode. `g` is the decoded guest controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:109-145 @ e74d2436 -/
def mixedFmaLane (dst : MixedDst) (t : Fp32Target) (flags : BitVec 64) (g : GuestFp)
    (inst : BitVec 64) (old a b c : BitVec 32) : BitVec 32 :=
  let x := mixedFmaInput a inst (mixedFmaFlushInput g inst)
  let y := mixedFmaInput b (inst >>> 1) (mixedFmaFlushInput g (inst >>> 1))
  let z := mixedFmaInput c (inst >>> 2) (mixedFmaFlushInput g (inst >>> 2))
  let clamp := inst &&& aluClamp != 0
  match dst with
  | .float =>
    if isExact flags then
      let r := fmaValueF32 x y z g t
      if clamp then fmaClampF32 r g else r
    else
      let v := mixedFmaHostFma x y z
      let v := if g.flushOut then flushDenormF32 v else v
      if clamp then clampF32Bits v g.dx10ClampOff else v
  | _ => dst.write old (BitVec.setWidth 32 (mixedFmaHalfValue x y z clamp g))

/-- The arithmetic controls of `mixed_fma<Dst, Rdna3>`: loose mode drops ROUND.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:56-58 @ e74d2436 -/
def mixedFmaArithmetic (flags : BitVec 64) : BitVec 64 :=
  if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags

/-- `mixed_fma<Dst, Rdna3>`: with DPP, `execute_dpp` first (routing A); validate (mixed controls,
guest FP controls, the FP16 input-denormal policy, DX10_CLAMP_OFF on RDNA3); the reserved FP16
policy is invalid; FP-status reporting is rejected on RDNA3 and for FP32 destinations (gfx12
MIXLO/MIXHI compute without writing status); keep D for an empty EXEC; loose mode drops ROUND
(`mixedFmaArithmetic`); then `mixedFmaLane` on the active lanes. `g` is the decoded guest
controls of `mixedFmaArithmetic flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:23-152 @ e74d2436 -/
def mixedFmaG (dst : MixedDst) (t : Fp32Target) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec inst a fun inst exec a => do
    validate flags (inst &&& ~~~mixedKnown)
      (kFmaGuestFpFlags ||| fpInputDenormalsF16Mask ||| if t.isRdna3 then fpDx10ClampOff else 0)
    if flags &&& fpInputDenormalsF16Mask == fpInputDenormalsF16Mask then throw .invalidFlags
    if (t.isRdna3 || dst == .float) && reportsFpStatus flags then throw .unsupportedFpStatus
    if exec == 0 then return d
    let flags := mixedFmaArithmetic flags
    return Vgpr.mapExec exec d fun i => mixedFmaLane dst t flags g inst d[i] a[i] b[i] c[i]

/-- `mixedFmaG` with the guest controls decoded from `mixedFmaArithmetic flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:23-152 @ e74d2436 -/
def mixedFma (dst : MixedDst) (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  mixedFmaG dst t flags (GuestFp.ofFlags (mixedFmaArithmetic flags)) exec inst d a b c

/-- The mixed FMA entries, Wave32 (`rj_arith_v_fma_mix{,lo,hi}_*_w32{,_gfx12}`): resolve
Compatibility to strict, reject reserved semantics, then `mixedFma`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:183-225 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:272-312 @ e74d2436 -/
def mixedFmaEntry (dst : MixedDst) (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags ← resolveAndValidate flags semStrict
  mixedFma dst t flags exec inst d a b c

/-- The mixed FMA entries, Wave64 (`mixed_fma_wave64`): resolve Compatibility to strict, reject
reserved semantics, validate with EXEC 0, keep D for an empty EXEC, then each half with
`dpp_half_wave_instruction_flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:154-179 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:227-270 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:314-354 @ e74d2436 -/
def mixedFmaEntryWave64 (dst : MixedDst) (t : Fp32Target) (flags exec inst : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) := do
  let flags ← resolveAndValidate flags semStrict
  let g := GuestFp.ofFlags (mixedFmaArithmetic flags)
  Dpp.wave64Halves exec inst d
    (fun h mode e => mixedFmaG dst t flags g e mode (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-! ## Mixed MAD (`mixed_mad.cpp`) -/

/-- `mixed_mad_value`: unflushed mixed sources, host `fmaf` (`mixedMadHostFma`), CLAMP on the FP32
value (NaN kept under DX10_CLAMP_OFF); an FP32 destination returns it, a half destination narrows it
(`floatToF16Special` for infinities and NaNs, else `halfNarrowF32` with FP16_OVFL and ROUND), in the
low 16 bits.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:15-35 @ e74d2436 -/
def mixedMadValue (dst : MixedDst) (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) :
    BitVec 32 :=
  let x := mixedFmaInput a mode
  let y := mixedFmaInput b (mode >>> 1)
  let z := mixedFmaInput c (mode >>> 2)
  let bits := mixedMadHostFma dst x y z
  let bits := if mode &&& aluClamp != 0 then clampF32Bits bits g.dx10ClampOff else bits
  match dst with
  | .float => bits
  | _ =>
    BitVec.setWidth 32 (if bits &&& 0x7fffffff ≥ 0x7f800000 then floatToF16Special bits
      else halfNarrowF32 bits g.fp16Ovfl g.rounding)

/-- `run<Destination>` of `mixed_mad.cpp` (Wave32 or Wave64): resolve Compatibility to loose;
validate (mixed controls, guest FP controls, DX10_CLAMP_OFF, FP16 input-denormal policy); the
reserved FP16 policy is invalid; strict modes are unsupported; keep D for an empty EXEC; then
`mixedMadValue` on the active lanes. `g` is the decoded guest controls of `flags` (resolving
keeps them, `GuestFp.ofFlags_resolveCompatibility`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:39-103 @ e74d2436 -/
def mixedMadRunG {n : Nat} (dst : MixedDst) (flags : BitVec 64) (g : GuestFp) (exec : BitVec n)
    (mode : BitVec 64) (d a b c : Vgpr n) : Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (mode &&& ~~~mixedKnown)
    (kFmaGuestFpFlags ||| fpDx10ClampOff ||| fpInputDenormalsF16Mask)
  if flags &&& fpInputDenormalsF16Mask == fpInputDenormalsF16Mask then throw .invalidFlags
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => dst.write d[i] (mixedMadValue dst g mode a[i] b[i] c[i])

/-- `mixedMadRunG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:39-103 @ e74d2436 -/
def mixedMadRun {n : Nat} (dst : MixedDst) (flags : BitVec 64) (exec : BitVec n)
    (mode : BitVec 64) (d a b c : Vgpr n) : Except RjError (Vgpr n) :=
  mixedMadRunG dst flags (GuestFp.ofFlags flags) exec mode d a b c

/-- Whether a gfx950 mixed-MAD call with guest controls `g` leaves the gfx11 FMA
(`run_gfx950`'s `unqualified_mode`): IEEE mode off, input and output FP32 flushing differ, or the
FP16 input policy differs from the FP32 input flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:172-179 @ e74d2436 -/
def mixedMadGfx950Unqualified (g : GuestFp) : Bool :=
  !g.ieee || g.flushIn != g.flushOut || g.flushInF16.getD g.flushIn != g.flushIn

/-- `run_gfx950(mad, fma)`: Loose and Compatibility run the MAD entry; DPP controls are
validated by the FMA entry (EXEC 0) and then invalid; an unqualified guest mode is unsupported in
strict (after the FMA entry's validation) and runs the MAD entry with loose semantics in
best-effort; everything else runs the gfx11 FMA entry (`fma`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:157-194 @ e74d2436 -/
def mixedMadGfx950 {n : Nat} (dst : MixedDst)
    (fma : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Vgpr n))
    (flags : BitVec 64) (exec : BitVec n) (inst : BitVec 64) (d a b c : Vgpr n) :
    Except RjError (Vgpr n) := do
  let semantics := flags &&& semanticsMask
  -- Changing the semantics keeps the guest controls, so `g` serves every MAD run.
  let g := GuestFp.ofFlags flags
  if semantics == semCompatibility || semantics == semLoose then
    return ← mixedMadRunG dst flags g exec inst d a b c
  if inst >>> 32 != 0 then
    let _ ← fma flags 0 (inst &&& 0xffffffff) d a b c
    throw .invalidFlags
  if mixedMadGfx950Unqualified g then
    if semantics == semStrict then
      let _ ← fma flags 0 inst d a b c
      throw .unsupportedSemantics
    if semantics == semBestEffort then
      return ← mixedMadRunG dst ((flags &&& ~~~semanticsMask) ||| semLoose) g exec inst d a b c
  fma flags exec inst d a b c

/-! ## gfx908 MAD_MIX (`mixed_fma_gfx908.cpp`) -/

/-- `run<Destination>` of `mixed_fma_gfx908.cpp`: resolve Compatibility to best-effort; validate
(mixed controls, guest FP controls, DX10_CLAMP_OFF, and ROUND_INTERMEDIATE_F32 for half
destinations); strict modes are unsupported; keep D for an empty EXEC. Each 32-lane block with
active lanes runs the gfx11 FP32 mixed FMA entry with FP16 input denormals preserved and without
FP16_OVFL and ROUND_INTERMEDIATE_F32 (a half destination rounds the FP32 step with
ROUND_INTERMEDIATE_F32); a half destination then narrows the FP32 intermediate: infinities and
NaNs (quieted first) by `floatToF16Special`, finite values by `halfNarrowF32` with the call's
FP16_OVFL and ROUND.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:15-92 @ e74d2436 -/
def mixedFmaGfx908 {n : Nat} (dst : MixedDst) (flags : BitVec 64) (exec : BitVec n)
    (mode : BitVec 64) (d a b c : Vgpr n) : Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semBestEffort
  let half := dst != .float
  validate flags (mode &&& ~~~mixedKnown)
    (kFmaGuestFpFlags ||| fpDx10ClampOff ||| if half then fpRoundIntermediateF32Mask else 0)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return d
  let arithmetic := (flags &&& ~~~(fpRoundIntermediateF32Mask ||| fp16Ovfl)) |||
    fpPreserveInputDenormalsF16
  let arithmetic := if half then
      (arithmetic &&& ~~~fpRoundMask) ||| ((flags &&& fpRoundIntermediateF32Mask) >>> 4)
    else arithmetic
  -- The FP32 step accepts these validated controls; its only failure modes are excluded here.
  validate arithmetic (mode &&& ~~~mixedKnown)
    (kFmaGuestFpFlags ||| fpInputDenormalsF16Mask ||| fpDx10ClampOff)
  let arithmetic := if arithmetic &&& semanticsMask == semLoose then arithmetic &&& ~~~fpRoundMask
    else arithmetic
  let g := GuestFp.ofFlags flags
  let ga := GuestFp.ofFlags arithmetic
  return Vgpr.mapExec exec d fun i =>
    let bits := mixedFmaLane .float .gfx11 arithmetic ga mode 0 a[i] b[i] c[i]
    match dst with
    | .float => bits
    | _ =>
      let q := if bits &&& 0x7fffff != 0 then bits ||| 0x00400000 else bits
      dst.write d[i] (BitVec.setWidth 32 (if bits &&& 0x7fffffff ≥ 0x7f800000 then
        floatToF16Special q else halfNarrowF32 bits g.fp16Ovfl g.rounding))

/-! ## BF16 mixed FMA (`mixed_bf16.cpp`) -/

/-- Instruction controls of the BF16 mixed FMA (MIX_BF16 per source).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:63-67 @ e74d2436 -/
def mixedBf16Known : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluNegC ||| aluAbsA ||| aluAbsB ||| aluAbsC ||| aluClamp |||
    aluHighA ||| aluHighB ||| aluHighC ||| mixBf16A ||| mixBf16B ||| mixBf16C

/-- Decode one BF16 mixed source (`input`): the selected BF16 half widened (no flushing), then ABS
and NEG.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:18-27 @ e74d2436 -/
def bf16Input (raw : BitVec 32) (mode : BitVec 64) : BitVec 32 :=
  let raw := if mode &&& mixBf16A != 0 then
      (raw >>> (if mode &&& aluHighA != 0 then 16 else 0)) <<< 16
    else raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  raw ^^^ (if mode &&& aluNegA != 0 then 0x80000000 else 0)

/-- `mixed_bf16_value` (result in the low 16 bits for half destinations): an FP32 destination,
special sources or non-Compatibility semantics take host `fmaf` and CLAMP (NaN to `+0`); a half
narrows a NaN by truncation with a sticky LSB and anything else by `float_to_bf16`. Compatibility
half results of finite sources round the exact `a * b + c` once (upstream's TwoSum round-to-odd
intermediate: its residual step is round to odd at a fixed quantum, `RjArith.Float.jam_of_near`;
host round-to-nearest, TwoSum exactness and the encoding step are not modelled) after CLAMP on
that value, in the guest rounding mode with gradual underflow.
`bf16C` (source C is BF16) selects the host operand order (`mixedBf16HostFma`). `g` is the
decoded guest controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:120-169 @ e74d2436 -/
def mixedBf16Value (dst : MixedDst) (flags : BitVec 64) (g : GuestFp) (clamp bf16C : Bool)
    (a b c : BitVec 32) : BitVec 32 :=
  let special := a &&& 0x7fffffff ≥ 0x7f800000 || b &&& 0x7fffffff ≥ 0x7f800000 ||
    c &&& 0x7fffffff ≥ 0x7f800000
  let loose := flags &&& semanticsMask != semCompatibility
  if dst == .float || special || loose then
    let v := mixedBf16HostFma bf16C a b c
    let v := if clamp then clampF32Bits v false else v
    if dst == .float then v
    else if v &&& 0x7fffffff > 0x7f800000 then (v >>> 16) ||| (if v &&& 0xffff != 0 then 1 else 0)
    else BitVec.setWidth 32 (floatToBf16 v)
  else
    let x := Exact.fma g.rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)
    if clamp && (x.sig == 0 || x.neg) then 0
    else if clamp && x.cmp (Exact.pow2 0) == .gt then 0x3f80
    else BitVec.setWidth 32 ((round .bf16 { mode := g.rounding } x).bits : BitVec 16)

/-- `run`'s validation: resolve Compatibility to loose; validate the low 32 control bits and the
guest FP controls; reject strict modes; return the flags with the caller's semantics restored
(Compatibility keeps its own narrowing).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:61-76 @ e74d2436 -/
def mixedBf16Validate (flags mode : BitVec 64) : Except RjError (BitVec 64) := do
  let semantics := flags &&& semanticsMask
  let resolved := resolveCompatibility flags semLoose
  validate resolved ((mode &&& 0xffffffff) &&& ~~~mixedBf16Known) kFmaGuestFpFlags
  if semBestEffort < resolved &&& semanticsMask then throw .unsupportedSemantics
  return (resolved &&& ~~~semanticsMask) ||| semantics

/-- The active lanes of a validated BF16 mixed FMA: D for an empty EXEC, else `mixedBf16Value`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:83-115 @ e74d2436 -/
def mixedBf16Lanes (dst : MixedDst) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  if exec == 0 then d
  else
    let g := GuestFp.ofFlags flags
    Vgpr.mapExec exec d fun i =>
      dst.write d[i] (mixedBf16Value dst flags g (mode &&& aluClamp != 0) (mode &&& mixBf16C != 0)
        (bf16Input a[i] mode) (bf16Input b[i] (mode >>> 1)) (bf16Input c[i] (mode >>> 2)))

/-- `run` of `mixed_bf16.cpp` (`rj_arith_v_fma_mix{_f32,lo,hi}_bf16_w32`): validate, then with
DPP `execute_dpp` (the routed call validates again with the low 32 control bits), else the
active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:57-116 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:171-195 @ e74d2436 -/
def mixedBf16 (dst : MixedDst) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags ← mixedBf16Validate flags mode
  if mode >>> 32 != 0 then
    Dpp.execute exec mode a fun e source => do
      let flags ← mixedBf16Validate flags (mode &&& 0xffffffff)
      return mixedBf16Lanes dst flags e (mode &&& 0xffffffff) d source b c
  else return mixedBf16Lanes dst flags exec mode d a b c

/-! ## Examples -/

/-- `mixedFmaHalfValue`: `1 + 2^-11` rounds to even under nearest and up under ROUND_UP; FP16_OVFL
saturates; a value rounding up to the smallest normal survives output flushing; 0 × ∞ beats a NaN.
-/
theorem mixedFmaHalfValue_examples :
    mixedFmaHalfValue 0x3f800000 0x3f800000 0x3a000000 false (.ofFlags 0) = 0x3c00 ∧
    mixedFmaHalfValue 0x3f800000 0x3f800000 0x3a000000 false (.ofFlags fpRoundUp) = 0x3c01 ∧
    mixedFmaHalfValue 0x47800000 0x3f800000 0x00000000 false (.ofFlags fp16Ovfl) = 0x7bff ∧
    mixedFmaHalfValue 0x387ff000 0x3f800000 0x00000000 false (.ofFlags fpFlushOutputDenormals) =
      0x0400 ∧
    mixedFmaHalfValue 0x387fe000 0x3f800000 0x00000000 false (.ofFlags fpFlushOutputDenormals) =
      0x0000 ∧
    mixedFmaHalfValue 0x00000000 0x7f800000 0x7fc00001 false (.ofFlags 0) = 0xfe00 := by
  decide +kernel

/-- `f16ToF32Bits` keeps a signaling NaN; `mixedFmaInput` selects the high FP16 half. -/
theorem mixedFmaInput_examples :
    f16ToF32Bits 0x7c01 = 0x7f802000 ∧ f16ToF32Bits 0x0001 = 0x33800000 ∧
    mixedFmaInput 0x3c000000 (mixF16A ||| aluHighA) = 0x3f800000 ∧
    mixedFmaInput 0x00000001 mixF16A true = 0x00000000 := by
  decide +kernel

end RjArith.Amdgpu.Fp.Mixed
