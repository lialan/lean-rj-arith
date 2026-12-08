-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Basic
import RjArith.Float.Narrow
import RjArith.Float.Half

/-!
# FP16 and BF16 conversions

The kernels of `src/conversion/float16_conversion.cpp` at CPU level 0, Wave32 and Wave64:
`V_CVT_F32_BF16` (BF16 widening), `V_CVT_PK_{BF16,F16}_F32` (nearest-even packing),
`V_CVT_SR_{BF16,F16}_F32` (seeded stochastic narrowing into one half),
`V_CVT_SR_PK_{BF16,F16}_F32` (stochastic packing) and the gfx950 variants.

The format-level rules of `float16_conversion_impl.h` are in the Float layer: the bit-level
BF16/FP16 narrowings in `RjArith.Float.Narrow` (`narrowBf16`, `narrowF16Sr`, `narrowBf16Gfx950`,
`narrowF16SrGfx950`; not correctly rounded: stochastic rounding adds a seed, BF16 rounding keeps
FP32 subnormals, NaN encodings differ) and nearest-even FP16 narrowing in `RjArith.Float.Half`
(`floatToF16`). The rules that read guest controls stay here: `widenBf16Gfx950` and
`narrowF16PkGfx950` (`RjArith.Float.Convert.narrow` with the guest rounding).
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float RjArith.Float.Convert

/-- The FP16/BF16 destination formats (`Float16Format`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.h:13 @ e74d2436 -/
inductive F16Format where
  | f16
  | bf16
  deriving DecidableEq, Repr

/-- The inherited narrowing of a format (`narrow_float16<Format>`), in the low half of a word:
BF16 by `narrowBf16`; FP16 by `narrowF16Sr` when stochastic, else by `floatToF16`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:71-79 @ e74d2436 -/
def narrowFloat16 (fmt : F16Format) (r : Narrow.Rounding) (raw : BitVec 32) (saturate : Bool) :
    BitVec 32 :=
  let h : BitVec 16 := match fmt, r with
    | .bf16, r => Narrow.narrowBf16 r raw saturate
    | .f16, .stochastic seed => Narrow.narrowF16Sr seed raw saturate
    | .f16, .nearestEven => Half.floatToF16 raw saturate
  h.setWidth 32

/-- gfx950 BF16-to-FP32 widening (`widen_bf16_gfx950`): the selected half, ABS and NEG, input
flushing, NaN quieting, the RDNA3-gated OMOD and CLAMP on FP32, then output flushing. `g` is the
call's decoded guest controls and `effective` the low word of its instruction controls after the
RDNA3 OMOD gate (`rdna3OutputModifiers g mode`), both decoded once per call by `f16Core`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:92-117 @ e74d2436 -/
def widenBf16Gfx950 (g : GuestFp) (effective : BitVec 64) (raw : BitVec 32) : BitVec 32 :=
  let x := (raw >>> (if effective &&& aluHighA != 0 then 16 else 0)) <<< 16
  let x := if effective &&& aluAbsA != 0 then x &&& 0x7fffffff else x
  let x := if effective &&& aluNegA != 0 then x ^^^ 0x80000000 else x
  let x := if g.flushIn then flushDenormF32 x else x
  let x := if x &&& 0x7fffffff > 0x7f800000 then x ||| 0x400000 else x
  let x := ({ sdwaOutputPolicy g effective with fp16Ovfl := false } : OutputPolicy).apply .f32 x
  if g.flushOut then flushDenormF32 x else x

/-- gfx950 packed FP32-to-FP16 narrowing (`narrow_f16_pk_gfx950`): the model `narrow` with the
guest rounding, output flushing as tiny-result flushing and `FP16_OVFL` saturation, from the
call's decoded guest controls `g`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:148-158 @ e74d2436 -/
def narrowF16PkGfx950 (g : GuestFp) (raw : BitVec 32) : BitVec 32 :=
  let r : BitVec 16 :=
    narrow .f32 .f16 { direction := g.rounding, flushTiny := g.flushOut, saturate := g.fp16Ovfl } raw
  r.setWidth 32

/-- The FP16/BF16 conversions (`Float16Conversion`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.h:14 @ e74d2436 -/
inductive F16Op where
  | widen
  | pack
  | stochastic
  | stochasticPack
  deriving DecidableEq, Repr

/-- `convert<Format, Op, Gfx950>` below DPP routing: validation (every ABS/NEG, CLAMP and OMOD;
half selection and SDWA for widening, `ALU_HIGH_D` for stochastic narrowing; the guest FP
controls each variant honors, all of them for SDWA widening), then the EXEC-masked loop.
Widening: legacy SDWA output (`sdwa_output_f32`) when SDWA keeps OMOD or before gfx950, the
gfx950 rule, or the selected half shifted up. Stochastic: source A (ABS/NEG) narrowed with seed
B into the half `ALU_HIGH_D` selects. Stochastic packing: A and B with the halves of seed C,
without modifiers. Packing: A and B (ABS/NEG) narrowed with the gfx950 rules, or nearest even
then FP16 output flushing of each half.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.cpp:34-157 @ e74d2436 -/
def f16Core (fmt : F16Format) (op : F16Op) (gfx950 : Bool) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b c : Vgpr 32) : Except RjError (Result 32 1) := do
  let arith : BitVec 64 := aluAbsA ||| aluAbsB ||| aluAbsC ||| aluNegA ||| aluNegB ||| aluNegC |||
    aluClamp ||| aluOmodMask
  let known : BitVec 64 := arith ||| (match op with
    | .widen => aluHighA ||| cvtSdwa
    | .stochastic => aluHighD
    | _ => 0)
  let sdwa := inst &&& cvtSdwa != 0
  let allFp : BitVec 64 := fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
    fpDx10ClampOff ||| fpRoundMask
  let supported : BitVec 64 :=
    if gfx950 then
      (if fmt == .bf16 then (if op == .widen then allFp else fpFlushInputDenormals)
       else if op == .pack then fpFlushOutputDenormals ||| fpRoundMask else 0)
    else if fmt == .f16 && op == .pack then fpFlushOutputDenormals else 0
  let supported := if op == .widen && sdwa then supported ||| allFp else supported
  validate flags (inst &&& ~~~known) supported
  if exec == 0 then return Result.unchanged #v[d]
  let g := GuestFp.ofFlags flags
  let saturate := g.fp16Ovfl
  let flushIn := g.flushIn
  let effective := rdna3OutputModifiers g inst &&& 0xffffffff
  let output := sdwaOutputPolicy g effective
  let legacy := sdwa && (!gfx950 || effective &&& aluOmodMask != 0)
  let source (raw : BitVec 32) (operand : Nat) : BitVec 32 :=
    if op == .pack || op == .stochastic then
      let raw := if inst &&& (aluAbsA <<< operand) != 0 then raw &&& 0x7fffffff else raw
      if inst &&& (aluNegA <<< operand) != 0 then raw ^^^ 0x80000000 else raw
    else raw
  let selected (raw : BitVec 32) : BitVec 32 :=
    (raw >>> (if inst &&& aluHighA != 0 then 16 else 0)) <<< 16
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    match op with
    | .widen =>
      if legacy then sdwaScaleWord .f32Mode (selected a[i]) inst output
      else if gfx950 then widenBf16Gfx950 g effective a[i]
      else selected a[i]
    | .stochastic =>
      let value :=
        if gfx950 then
          let h : BitVec 16 :=
            if fmt == .bf16 then Narrow.narrowBf16Gfx950 (.stochastic b[i]) (source a[i] 0) saturate flushIn
            else Narrow.narrowF16SrGfx950 b[i] (source a[i] 0) saturate
          h.setWidth 32
        else narrowFloat16 fmt (.stochastic b[i]) (source a[i] 0) saturate
      let shift := if inst &&& aluHighD != 0 then 16 else 0
      (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (value <<< shift)
    | .stochasticPack =>
      narrowFloat16 fmt (.stochastic (c[i] <<< 16)) a[i] saturate |||
        (narrowFloat16 fmt (.stochastic (c[i] &&& 0xffff0000)) b[i] saturate <<< 16)
    | .pack =>
      if gfx950 then
        if fmt == .bf16 then
          let half (x : BitVec 32) : BitVec 32 :=
            (Narrow.narrowBf16Gfx950 .nearestEven x saturate flushIn).setWidth 32
          half (source a[i] 0) ||| (half (source b[i] 1) <<< 16)
        else narrowF16PkGfx950 g (source a[i] 0) ||| (narrowF16PkGfx950 g (source b[i] 1) <<< 16)
      else
        let low := narrowFloat16 fmt .nearestEven (source a[i] 0) saturate
        let high := narrowFloat16 fmt .nearestEven (source b[i] 1) saturate
        let flush (x : BitVec 32) : BitVec 32 :=
          (Format.f16.flushSubnormal (x.setWidth 16)).setWidth 32
        if g.flushOut then flush low ||| (flush high <<< 16) else low ||| (high <<< 16)],
    exec⟩

/-- `convert<Format, Op, Gfx950>` on one Wave32: DPP with SDWA is invalid; DPP routes source A.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.cpp:21-33 @ e74d2436 -/
def f16W32 (fmt : F16Format) (op : F16Op) (gfx950 : Bool) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b c : Vgpr 32) : Except RjError (Result 32 1) := do
  if inst >>> 32 != 0 && inst &&& cvtSdwa != 0 then throw .invalidFlags
  Dpp.dispatch exec inst a fun inst exec a => f16Core fmt op gfx950 flags inst exec d a b c

/-- The prologue of `execute<Format, Op, Lanes, Gfx950>`: an entry is qualified unless it is a
pre-gfx950 FP16 (stochastic) packing or an SDWA widening whose output is uncaptured (pre-gfx950,
or OMOD surviving the RDNA3 gate). Compatibility resolves to strict when qualified, else to
loose, where exact requests other than best effort are unsupported.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.cpp:165-185 @ e74d2436 -/
def f16Prologue (fmt : F16Format) (op : F16Op) (gfx950 : Bool) (flags mode : BitVec 64) :
    Except RjError (BitVec 64) := do
  let uncaptured := mode &&& cvtSdwa != 0 &&
    (!gfx950 || rdna3OutputModifiers (GuestFp.ofFlags flags) mode &&& aluOmodMask != 0)
  let qualified := (gfx950 || fmt != .f16 || (op != .pack && op != .stochasticPack)) &&
    (op != .widen || !uncaptured)
  let flags := resolveCompatibility flags (if qualified then semStrict else semLoose)
  if !qualified && isExact flags && flags &&& semanticsMask != semBestEffort then
    throw .unsupportedSemantics
  validateSemantics flags
  return flags

/-- `execute<Format, Op, 32, Gfx950>`: the prologue, validation with EXEC 0, then one run with
the half-wave controls of half 0 (`Dpp.halfWaveFlags`). Unused sources are ignored.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.cpp:161-204 @ e74d2436 -/
def cvtF16W32 (fmt : F16Format) (op : F16Op) (gfx950 : Bool) (flags mode : BitVec 64)
    (exec : BitVec 32) (d a b c : Vgpr 32) : Except RjError (Result 32 1) := do
  let flags ← f16Prologue fmt op gfx950 flags mode
  let _ ← f16W32 fmt op gfx950 flags mode 0 d a b c
  if exec == 0 then return Result.unchanged #v[d]
  f16W32 fmt op gfx950 flags (Dpp.halfWaveFlags mode 0) exec d a b c

/-- `execute<Format, Op, 64, Gfx950>`: the prologue, then the Wave64 template.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.cpp:161-204 @ e74d2436 -/
def cvtF16W64 (fmt : F16Format) (op : F16Op) (gfx950 : Bool) (flags mode : BitVec 64)
    (exec : BitVec 64) (d a b c : Vgpr 64) : Except RjError (Result 64 1) := do
  let flags ← f16Prologue fmt op gfx950 flags mode
  wave64Dpp exec mode #v[d] fun h mode e =>
    f16W32 fmt op gfx950 flags mode e (d.half h) (a.half h) (b.half h) (c.half h)

end RjArith.Amdgpu.Conversion
