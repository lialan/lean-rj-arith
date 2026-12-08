-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Basic

/-!
# FP16 and BF16 conversions

The kernels of `src/conversion/float16_conversion.cpp` at CPU level 0, Wave32 and Wave64:
`V_CVT_F32_BF16` (BF16 widening), `V_CVT_PK_{BF16,F16}_F32` (nearest-even packing),
`V_CVT_SR_{BF16,F16}_F32` (seeded stochastic narrowing into one half),
`V_CVT_SR_PK_{BF16,F16}_F32` (stochastic packing) and the gfx950 variants.

The narrowing rules are the bit-level models of `float16_conversion_impl.h` inherited from
rocjitsu (`narrowBf16`, `narrowF16Sr`, `floatToF16`, and the gfx950 `widenBf16Gfx950`,
`narrowBf16Gfx950`, `narrowF16SrGfx950`); they are transcribed as 32-bit word arithmetic, not
expressed through `RjArith.Float.round`, because they are not correctly rounded (stochastic
rounding adds a seed, BF16 rounding keeps FP32 subnormals, NaN encodings differ). Only the gfx950
packed FP16 narrowing (`narrow` with the guest rounding) and the nearest-even FP16 narrowing of
finite values (`floatToF16`) use the Float layer.
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float

/-- An FP32 subnormal replaced by the zero of its sign (`denormal::flush<F32>`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/denormal.h:29-32 @ e74d2436 -/
def flushF32 (x : BitVec 32) : BitVec 32 :=
  if x &&& 0x7f800000 == 0 then x &&& 0x80000000 else x

/-- An FP16 subnormal (held in a word) replaced by the zero of its sign (`denormal::flush<F16>`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/denormal.h:29-32 @ e74d2436 -/
def flushF16 (x : BitVec 32) : BitVec 32 :=
  if x &&& 0x7c00 == 0 then x &&& 0x8000 else x

/-- Nearest-even FP32 to FP16 (`float_to_f16`): NaNs keep the sign and the top 10 payload bits
(at least 1) without quieting, infinities stay, finite values round to nearest even without
flushing, overflowing to infinity or, when `saturate`, the largest finite value.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (raw : BitVec 32) (saturate : Bool) : BitVec 32 :=
  match Format.f32.decode raw with
  | .nan .. =>
    let payload := (raw &&& 0x7fffff) >>> 13
    ((raw >>> 16) &&& 0x8000) ||| 0x7c00 ||| (if payload == 0 then 1 else payload)
  | _ =>
    let r : BitVec 16 := narrow .f32 .f16 { saturate } raw
    r.setWidth 32

/-- The inherited BF16 narrowing (`narrow_bf16`). Stochastic: a NaN gets all payload bits set,
zeros and infinities truncate, otherwise the seed's high half is added below the kept bits
(FP32 subnormals keep their exponent). Nearest even: NaNs and infinities truncate, a NaN whose
payload is only in the low half keeping bit 0. With `saturate` a finite result rounding to
infinity becomes the largest finite value.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:17-40 @ e74d2436 -/
def narrowBf16 (raw seed : BitVec 32) (stochastic saturate : Bool) : BitVec 32 :=
  let mag := raw &&& 0x7fffffff
  let finish (result : BitVec 32) : BitVec 32 :=
    if saturate && mag < 0x7f800000 && result &&& 0x7fff == 0x7f80 then
      (result &&& 0x8000) ||| 0x7f7f
    else result
  if stochastic then
    if mag > 0x7f800000 then (raw >>> 16) ||| 0x7fff
    else if mag == 0 || mag == 0x7f800000 then raw >>> 16
    else finish ((raw + (seed >>> 16)) >>> 16)
  else if mag ≥ 0x7f800000 then
    finish ((raw >>> 16) ||| (if raw &&& 0xffff != 0 then 1 else 0))
  else finish ((raw + 0x7fff + ((raw >>> 16) &&& 1)) >>> 16)

/-- The inherited seeded FP16 narrowing (`narrow_f16_sr`): NaNs become `0x7fff` and infinities
infinity (keeping the sign); finite values above the FP16 range overflow (to the largest finite
value when `saturate`); subnormal results align the significand (hidden bit included, also for
FP32 subnormals) before the seed's top 13 bits are added; a carry increments the exponent.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:42-69 @ e74d2436 -/
def narrowF16Sr (raw seed : BitVec 32) (saturate : Bool) : BitVec 32 :=
  let mag := raw &&& 0x7fffffff
  let sign := (raw >>> 16) &&& 0x8000
  let overflow := sign ||| (if saturate then 0x7bff else 0x7c00)
  if mag ≥ 0x7f800000 then sign ||| (if mag > 0x7f800000 then 0x7fff else 0x7c00)
  else if mag == 0 then sign
  else
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127
    if exponent > 15 then overflow
    else
      let subnormal := decide (exponent < -14)
      let mantissa : Nat := (raw &&& 0x7fffff).toNat
      let (mantissa, exponent) : Nat × Int :=
        if subnormal then
          let shift := (-14 - exponent).toNat
          (if shift ≥ 32 then 0 else (mantissa ||| 0x800000) >>> shift, 0)
        else (mantissa, exponent)
      let mantissa := mantissa + (seed >>> 19).toNat
      let exponent := exponent + (if mantissa ≥ 0x800000 then 1 else 0)
      if exponent > 15 then overflow
      else
        let field := (if subnormal then exponent else exponent + 15).toNat
        sign ||| BitVec.ofNat 32 (field <<< 10) ||| BitVec.ofNat 32 ((mantissa >>> 13) % 1024)

/-- The FP16/BF16 destination formats (`Float16Format`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion.h:13 @ e74d2436 -/
inductive F16Format where
  | f16
  | bf16
  deriving DecidableEq, Repr

/-- The inherited narrowing of a format (`narrow_float16<Format>`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:71-79 @ e74d2436 -/
def narrowFloat16 (fmt : F16Format) (raw seed : BitVec 32) (sr saturate : Bool) : BitVec 32 :=
  match fmt with
  | .bf16 => narrowBf16 raw seed sr saturate
  | .f16 => if sr then narrowF16Sr raw seed saturate else floatToF16 raw saturate

/-- gfx950 BF16-to-FP32 widening (`widen_bf16_gfx950`): the selected half, ABS and NEG, input
flushing, NaN quieting, the RDNA3-gated OMOD and CLAMP on FP32, then output flushing.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:92-117 @ e74d2436 -/
def widenBf16Gfx950 (raw : BitVec 32) (flags mode : BitVec 64) : BitVec 32 :=
  let g := GuestFp.ofFlags flags
  let effective := rdna3OutputModifiers g mode &&& 0xffffffff
  let x := (raw >>> (if effective &&& aluHighA != 0 then 16 else 0)) <<< 16
  let x := if effective &&& aluAbsA != 0 then x &&& 0x7fffffff else x
  let x := if effective &&& aluNegA != 0 then x ^^^ 0x80000000 else x
  let x := if g.flushIn then flushF32 x else x
  let x := if x &&& 0x7fffffff > 0x7f800000 then x ||| 0x400000 else x
  let x := ({ sdwaOutputPolicy g effective with fp16Ovfl := false } : OutputPolicy).apply .f32 x
  if g.flushOut then flushF32 x else x

/-- gfx950 FP32-to-BF16 narrowing (`narrow_bf16_gfx950`): optional input flushing; stochastic
(seed high half added, zero stays zero) or nearest even on the magnitude; with `saturate`
results at or above infinity become the largest finite value; infinities stay (saturating under
stochastic rounding with `saturate`); NaNs are quieted keeping sign and top payload bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:119-146 @ e74d2436 -/
def narrowBf16Gfx950 (raw seed : BitVec 32) (sr saturate flushIn : Bool) : BitVec 32 :=
  let raw := if flushIn then flushF32 raw else raw
  let sign := (raw >>> 16) &&& 0x8000
  let mag := raw &&& 0x7fffffff
  let res : BitVec 32 := if sr then (if mag == 0 then 0 else (mag + (seed >>> 16)) >>> 16)
    else (mag + 0x7fff + ((mag >>> 16) &&& 1)) >>> 16
  let res := if saturate && res ≥ 0x7f80 then 0x7f7f else res
  let res := sign ||| res
  if mag > 0x7f800000 then (raw >>> 16) ||| 0x40
  else if mag == 0x7f800000 then sign ||| (if sr && saturate then 0x7f7f else 0x7f80)
  else res

/-- gfx950 packed FP32-to-FP16 narrowing (`narrow_f16_pk_gfx950`): the model `narrow` with the
guest rounding, output flushing as tiny-result flushing and `FP16_OVFL` saturation.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:148-158 @ e74d2436 -/
def narrowF16PkGfx950 (raw : BitVec 32) (flags : BitVec 64) : BitVec 32 :=
  let g := GuestFp.ofFlags flags
  let r : BitVec 16 :=
    narrow .f32 .f16 { direction := g.rounding, flushTiny := g.flushOut, saturate := g.fp16Ovfl } raw
  r.setWidth 32

/-- gfx950 stochastic FP32-to-FP16 narrowing (`narrow_f16_sr_gfx950`): the significand aligned
to the FP16 exponent (shift capped at 25), the seed's top 13 bits added, results limited to
infinity or (with `saturate`) the largest finite value, infinities to the limit, NaNs quieted
keeping sign and top payload bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:160-183 @ e74d2436 -/
def narrowF16SrGfx950 (raw seed : BitVec 32) (saturate : Bool) : BitVec 32 :=
  let sign := (raw >>> 16) &&& 0x8000
  let mag := raw &&& 0x7fffffff
  let field := mag >>> 23
  let sig := (mag &&& 0x7fffff) ||| (if field == 0 then 0 else 0x800000)
  let sub := field < 113
  let sh : BitVec 32 := if sub then 113 - field else 0
  let sh := if sh > 25 then 25 else sh
  let aligned := sig >>> sh
  let expBits : BitVec 32 := if sub then 0 else (field - 113) <<< 10
  let res := expBits + ((aligned + (seed >>> 19)) >>> 13)
  let res := if field ≥ 143 then 0x7c00 else res
  let limit : BitVec 32 := if saturate then 0x7bff else 0x7c00
  let res := if res > limit then limit else res
  let res := if mag == 0 then 0 else res
  let res := sign ||| res
  if mag > 0x7f800000 then sign ||| 0x7e00 ||| ((mag >>> 13) &&& 0x1ff)
  else if mag == 0x7f800000 then sign ||| limit
  else res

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
      else if gfx950 then widenBf16Gfx950 a[i] flags inst
      else selected a[i]
    | .stochastic =>
      let value :=
        if gfx950 then
          (if fmt == .bf16 then narrowBf16Gfx950 (source a[i] 0) b[i] true saturate flushIn
           else narrowF16SrGfx950 (source a[i] 0) b[i] saturate)
        else narrowFloat16 fmt (source a[i] 0) b[i] true saturate
      let shift := if inst &&& aluHighD != 0 then 16 else 0
      (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (value <<< shift)
    | .stochasticPack =>
      narrowFloat16 fmt a[i] (c[i] <<< 16) true saturate |||
        (narrowFloat16 fmt b[i] (c[i] &&& 0xffff0000) true saturate <<< 16)
    | .pack =>
      if gfx950 then
        if fmt == .bf16 then
          narrowBf16Gfx950 (source a[i] 0) 0 false saturate flushIn |||
            (narrowBf16Gfx950 (source b[i] 1) 0 false saturate flushIn <<< 16)
        else narrowF16PkGfx950 (source a[i] 0) flags ||| (narrowF16PkGfx950 (source b[i] 1) flags <<< 16)
      else
        let low := narrowFloat16 fmt (source a[i] 0) 0 false saturate
        let high := narrowFloat16 fmt (source b[i] 1) 0 false saturate
        if g.flushOut then flushF16 low ||| (flushF16 high <<< 16) else low ||| (high <<< 16)],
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
