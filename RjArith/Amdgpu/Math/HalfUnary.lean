-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Unary
import RjArith.Amdgpu.Math.CorrectExp2Log2

/-!
# FP16 unary math

The kernels of `src/math/half_unary.cpp` at CPU level 0: FP16 TRUNC, CEIL, RNDNE, FLOOR, SQRT,
RCP, RSQ, EXP, LOG, FRACT and FREXP_MANT for gfx11 (`rdna3`), gfx12, gfx942, gfx908 and gfx950,
Wave32 and Wave64. Operand A and the destination select their 16-bit half with `ALU_HIGH_A` and
`ALU_HIGH_D`; the other destination half is kept.

- `halfUnaryExactValue` is `half_unary_exact_value<Op, Rdna3, PreserveClampNan>`: the integer
  models (RCP/RSQ/SQRT through the FP32 models and FP16 narrowing, FRACT through the exact FP64
  difference and `halfFmaNarrow`), and EXP/LOG as correctly rounded FP16 `exp2`/`log2` (gap G2,
  `RjArith.Amdgpu.Math.CorrectExp2Log2`) where upstream calls host `exp2`/`log2`.
- `halfUnaryExact` and `halfUnaryLoose` are the `unary_exact` and `unary` loops; loose EXP and
  LOG of finite non-special inputs call glibc `exp2f`/`log2f` (gap G3, `notTranslated`).
- `halfRun` and `halfRunWave64` are `run<Op, Rdna3, QuietNan, AcceptExact, OlderProfile, Gfx950>`
  and `unary_wave64`; `gfx950HalfUnary` is the gfx950 policy; `halfUnaryEntry` and its Wave64 form
  are the public prologues.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1-1626 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-! ## G2: FP16 EXP and LOG -/

/-- FP16 EXP inputs where upstream (`half_fma_narrow` of glibc `exp2` in binary64, nearest even)
differs from the correctly rounded `exp2`, with the upstream result. Found by the exhaustive
comparison of `oracle/exhaustive/math_unary_f16.c`. -/
def exp2F16Exceptions : List (BitVec 16 × BitVec 16) := []

/-- FP16 LOG inputs where upstream (`half_fma_narrow` of glibc `log2` in binary64, nearest even)
differs from the correctly rounded `log2`, with the upstream result. -/
def log2F16Exceptions : List (BitVec 16 × BitVec 16) := []

/-- FP16 `exp2` of a finite input as upstream computes it (gap G2): the listed exceptions, else
the correctly rounded value.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:73-77 @ e74d2436 -/
def exp2F16 (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) :=
  match exp2F16Exceptions.lookup x with
  | some r => pure r
  | none => correctExp2F16 x saturate

/-- FP16 `log2` of a positive finite nonzero input as upstream computes it (gap G2): the listed
exceptions, else the correctly rounded value.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:66-70 @ e74d2436 -/
def log2F16 (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) :=
  match log2F16Exceptions.lookup x with
  | some r => pure r
  | none => correctLog2F16 x saturate

/-! ## Exact models -/

/-- Operations whose OMOD makes subnormal results `+0` and halving below twice the minimum normal
a signed zero (RCP, EXP, LOG, FRACT). -/
def UnaryOp.halfTiny (op : UnaryOp) : Bool :=
  op == .rcp || op == .exp || op == .log || op == .fract

/-- One FP16 lane of the inherited models (`half_unary_exact_value<Op, Rdna3, PreserveClampNan>`):
ABS, then NEG; EXP/LOG specials, input flushing, `exp2F16`/`log2F16` (G2) and output flushing;
RCP/RSQ/SQRT through the FP32 models and `f32ToF16` (FP16_OVFL saturating, also for an infinite
FP32 result of a finite input); FRACT through the exact FP64 difference and `halfFmaNarrow` in the
guest rounding, capped below one; FREXP_MANT; integral rounding. RDNA3 without IEEE mode returns a
NaN input. Then OMOD (zero and tiny results `+0`, halving, overflow per FP16_OVFL and the guest
rounding of the integral roundings) and CLAMP (NaNs kept under `preserveClampNan`).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:27-182 @ e74d2436 -/
def halfUnaryExactValue (op : UnaryOp) (rdna3 preserveClampNan : Bool) (flags mode : BitVec 64)
    (raw : BitVec 16) : Except RjError (BitVec 16) := do
  let omod := ((mode >>> 6) &&& 3).toNat
  let input : BitVec 32 := raw.setWidth 32
  let input := if mode &&& aluAbsA != 0 then input &&& 0x7fff else input
  let input := if mode &&& aluNegA != 0 then input ^^^ 0x8000 else input
  let magnitude := input &&& 0x7fff
  let flushIn := flags &&& fpFlushInputDenormals != 0
  let flushOut := flags &&& fpFlushOutputDenormals != 0
  let ovfl := flags &&& fp16Ovfl != 0
  let ieee := flags &&& fpIeeeMode != 0
  let rounding := ((flags &&& fpRoundMask) >>> 24).toNat
  let flushOutput (v : BitVec 32) : BitVec 32 := if flushOut && v &&& 0x7fff < 0x400 then
      v &&& 0x8000
    else v
  let value : BitVec 32 ← match op with
    | .exp | .log =>
      if magnitude > 0x7c00 then pure (input ||| if !rdna3 || ieee then 0x200 else 0)
      else if magnitude == 0x7c00 then
        pure <| if input &&& 0x8000 != 0 then (if op == .log then 0xfe00 else 0) else input
      else
        let (input, magnitude) := if flushIn && magnitude < 0x400 then (input &&& 0x8000, 0)
          else (input, magnitude)
        let v ←
          if op == .log then
            if magnitude == 0 then pure (if ovfl then 0xfbff else 0xfc00)
            else if input &&& 0x8000 != 0 then pure 0xfe00
            else (·.setWidth 32) <$> log2F16 (input.setWidth 16) ovfl
          else (·.setWidth 32) <$> exp2F16 (input.setWidth 16) ovfl
        pure (flushOutput v)
    | .rcp | .rsq | .sqrt =>
      let input := if flushIn && magnitude < 0x400 then input &&& 0x8000 else input
      let wide := f16ToF32 (input.setWidth 16)
      let quiet := !rdna3 || ieee
      let wideResult := match op with
        | .rcp => rcpF32Bits wide quiet
        | .rsq => rsqF32Bits wide quiet
        | _ => sqrtF32Bits wide quiet
      let v := (f32ToF16 wideResult ovfl).setWidth 32
      let v := if ovfl && wideResult &&& 0x7fffffff == 0x7f800000 && magnitude < 0x7c00 then
          (v &&& 0x8000) ||| 0x7bff
        else v
      pure (flushOutput v)
    | .fract =>
      if magnitude ≥ 0x7c00 then pure (if magnitude == 0x7c00 then 0xfe00 else input ||| 0x200)
      else
        let input := if flushIn && magnitude < 0x400 then input &&& 0x8000 else input
        let v := (halfFmaNarrow (fractF64Bits (f16ToF32 (input.setWidth 16))) false rounding).setWidth
          32 &&& 0x7fff
        let v : BitVec 32 := if v > 0x3bff then 0x3bff else v
        pure (if flushOut && v < 0x400 then 0 else v)
    | .frexpMant =>
      pure <| if magnitude ≥ 0x7c00 then input ||| (if magnitude > 0x7c00 then 0x200 else 0)
        else if magnitude ≥ 0x400 then (input &&& 0x83ff) ||| 0x3800
        else if flushIn then input &&& 0x8000
        else if magnitude != 0 then
          (input &&& 0x8000) ||| 0x3800 ||| ((magnitude <<< (clz32 magnitude - 21)) &&& 0x3ff)
        else input
    | .trunc => pure (roundIntegralBits .trunc true input flushIn)
    | .ceil => pure (roundIntegralBits .ceil true input flushIn)
    | .floor => pure (roundIntegralBits .floor true input flushIn)
    | .rndne => pure (roundIntegralBits .nearest true input flushIn)
  let value := if rdna3 && !ieee && input &&& 0x7fff > 0x7c00 then input else value
  let magnitude := value &&& 0x7fff
  let value :=
    if omod ≠ 0 && magnitude < 0x7c00 then
      if magnitude == 0 || (op.halfTiny && magnitude < 0x400) then 0
      else if omod = 3 && op.halfTiny && magnitude < 0x800 then value &&& 0x8000
      else if omod = 3 then value - 0x400
      else if (magnitude >>> 10).toNat + omod ≥ 31 then
        let r := if op.rounds then rounding else 0
        let away := r == if value &&& 0x8000 != 0 then 2 else 1
        let finite := ovfl || (r != 0 && !away)
        (value &&& 0x8000) ||| if finite then 0x7bff else 0x7c00
      else value + BitVec.ofNat 32 (omod * 2 ^ 10)
    else value
  let value :=
    if mode &&& aluClamp != 0 && (!preserveClampNan || value &&& 0x7fff ≤ 0x7c00) then
      if value &&& 0x8000 != 0 || value &&& 0x7fff > 0x7c00 then 0
      else if value > 0x3c00 then 0x3c00
      else value
    else value
  return value.setWidth 16

/-- The guest FP controls every FP16 unary kernel validates.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:40-42 @ e74d2436 -/
def halfFpFlags : BitVec 64 :=
  fpRoundMask ||| fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpDx10ClampOff

/-- The instruction controls every FP16 unary kernel accepts: A modifiers, OMOD, CLAMP and the
half selections. -/
def halfKnown : BitVec 64 :=
  aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp ||| aluHighA ||| aluHighD

/-- Write a 16-bit result into the half of `old` that `ALU_HIGH_D` selects. -/
def writeHalf (mode : BitVec 64) (old : BitVec 32) (r : BitVec 16) : BitVec 32 :=
  let shift := if mode &&& aluHighD != 0 then 16 else 0
  (old &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (r.setWidth 32 <<< shift)

/-- The 16-bit half of `a` that `ALU_HIGH_A` selects. -/
def readHalf (mode : BitVec 64) (a : BitVec 32) : BitVec 16 :=
  (a >>> if mode &&& aluHighA != 0 then 16 else 0).setWidth 16

/-- FP16 `unary_exact<Op, Rdna3, PreserveClampNan>` on one Wave32: DPP routing of A, validation,
an empty EXEC changes nothing, loose semantics drop a directed guest rounding, then
`halfUnaryExactValue` on the selected half of every active lane.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:44-116 @ e74d2436 -/
def halfUnaryExact (op : UnaryOp) (rdna3 preserveClampNan : Bool) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~halfKnown) halfFpFlags
    if exec == 0 then return .unchanged d
    let flags := if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags
    let d ← mapExecM exec d fun i =>
      writeHalf mode d[i] <$> halfUnaryExactValue op rdna3 preserveClampNan flags mode
        (readHalf mode a[i])
    return ⟨d, exec, 0⟩

/-! ## Loose host arithmetic -/

/-- One FP16 lane of the scalar loop of the loose `unary` (CPU level 0). Guest input flushing
(`guestDenormals`) of RCP/RSQ/SQRT/FRACT/EXP/LOG; EXP and LOG apply ABS and NEG, give specials
(and negative or zero LOG inputs) to `halfUnaryExactValue` without the source modifiers, and call
glibc `exp2f`/`log2f` otherwise (gap G3); the other operations widen to FP32 with ABS and NEG and
take the loose value (`looseValue`), RCP/RSQ of zero saturating to ±65504 under FP16_OVFL, a root
rounded to FP16 first under OMOD without CLAMP; FRACT of a finite input narrows the exact FP64
difference in the guest rounding and stays below one; output flushing; CLAMP off for NaNs under
`preserveClampNan`; `aluOutputF16`; narrowing in the guest rounding (`halfFmaNarrow`) or nearest
(`f32ToF16`); FRACT returns a NaN input outside IEEE mode unless CLAMP applies.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:190-302 @ e74d2436 -/
def halfLooseLane (op : UnaryOp) (guestDenormals preserveClampNan : Bool)
    (flags modifiers : BitVec 64) (word : BitVec 32) : Except RjError (BitVec 16) := do
  let g := GuestFp.ofFlags flags
  let rounding := ((flags &&& fpRoundMask) >>> 24).toNat
  let raw : BitVec 32 := (readHalf modifiers word).setWidth 32
  let input := if (op.flushes || op == .fract) && guestDenormals && g.flushIn &&
      raw &&& 0x7fff < 0x400 then raw &&& 0x8000
    else raw
  if op == .exp || op == .log then
    let input := if modifiers &&& aluAbsA != 0 then input &&& 0x7fff else input
    let input := if modifiers &&& aluNegA != 0 then input ^^^ 0x8000 else input
    let magnitude := input &&& 0x7fff
    if magnitude ≥ 0x7c00 || (op == .log && (input &&& 0x8000 != 0 || magnitude == 0)) then
      return ← halfUnaryExactValue op false preserveClampNan flags
        (modifiers &&& ~~~(aluAbsA ||| aluNegA)) (input.setWidth 16)
    else throw (.notTranslated (if op == .exp then "G3: loose FP16 EXP calls glibc exp2f"
      else "G3: loose FP16 LOG calls glibc log2f"))
  let x := aluInputBits (f16ToF32 (input.setWidth 16)) modifiers
  let value ← looseValue op x
  let root := op == .rcp || op == .rsq || op == .sqrt
  let value := if (op == .rcp || op == .rsq) && g.fp16Ovfl && Host.eq .f32 x 0 then
      (value &&& 0x80000000) ||| 0x477fe000
    else value
  let value := if root && modifiers &&& aluOmodMask != 0 && modifiers &&& aluClamp == 0 then
      f16ToF32 (f32ToF16 value g.fp16Ovfl)
    else value
  let value :=
    if op == .fract then
      let v := if Host.isFinite .f32 x then f16ToF32 (halfFmaNarrow (fractF64Bits x) g.fp16Ovfl rounding)
        else value
      if Host.gt .f32 v 0x3f7fe000 then 0x3f7fe000 else v
    else value
  let value := if guestDenormals && g.flushOut && Host.lt .f32 (Host.fabs .f32 value) 0x38800000 then
      value &&& 0x80000000
    else value
  let outputMode := if preserveClampNan && isNaN32 value then modifiers &&& ~~~aluClamp
    else modifiers
  let output := aluOutputF16 false value outputMode
  let result := if rounding != 0 && Host.isFinite .f32 output then
      halfFmaNarrow (Host.convert .f32 .f64 output) g.fp16Ovfl rounding
    else f32ToF16 output g.fp16Ovfl
  if op == .fract then
    let r := if modifiers &&& aluAbsA != 0 then raw &&& 0x7fff else raw
    let r := if modifiers &&& aluNegA != 0 then r ^^^ 0x8000 else r
    if !g.ieee && r &&& 0x7fff > 0x7c00 && (modifiers &&& aluClamp == 0 || preserveClampNan) then
      return r.setWidth 16
  return result

/-- The loose FP16 `unary<Op, GuestDenormals, PreserveClampNan, AcceptExact>` on one Wave32: DPP
routing of A, validation, exact semantics rejected unless `acceptExact`, fixed rounding for the
TRANS operations, an empty EXEC changes nothing, loose semantics drop a directed rounding; the
integral roundings and FREXP_MANT run `halfUnaryExact` (keeping NaNs under DX10_CLAMP_OFF), the
other operations `halfLooseLane` on the active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:118-309 @ e74d2436 -/
def halfUnaryLoose (op : UnaryOp) (guestDenormals preserveClampNan acceptExact : Bool)
    (flags : BitVec 64) (exec : BitVec 32) (modifiers : BitVec 64) (d a : Vgpr 32) :
    Except RjError (MathResult 32) :=
  Dpp.dispatch exec modifiers a fun modifiers exec a => do
    validate flags (modifiers &&& ~~~halfKnown) halfFpFlags
    if !acceptExact && semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
    let flags := if op.flushes then flags &&& ~~~fpRoundMask else flags
    if exec == 0 then return .unchanged d
    let flags := if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags
    if op.rounds || op == .frexpMant then
      return ← halfUnaryExact op false (flags &&& fpDx10ClampOff != 0) flags exec modifiers d a
    let d ← mapExecM exec d fun i =>
      writeHalf modifiers d[i] <$> halfLooseLane op guestDenormals preserveClampNan flags modifiers a[i]
    return ⟨d, exec, 0⟩

/-! ## Dispatch -/

/-- The template parameters of `run<Op, Rdna3, QuietNan, AcceptExact, OlderProfile, Gfx950>`. -/
structure HalfCfg where
  rdna3 : Bool := false
  quietNan : Bool := false
  acceptExact : Bool := false
  older : Bool := false
  gfx950 : Bool := false
  deriving DecidableEq, Repr

/-- `run<Op, Rdna3, QuietNan, AcceptExact, OlderProfile, Gfx950>` on one Wave32: FP-status
semantics rejected; older profiles reject strict; gfx12 rejects DX10_CLAMP_OFF; the RDNA3/older
OMOD gate; CDNA NaN quieting; the exact models for integral rounding and FREXP_MANT, under NaN
quieting, exact semantics or older profiles (FRACT too on older profiles and gfx950); otherwise
the loose loop (IEEE mode outside RDNA3; EXP/LOG without guest flushing skip the guest
denormal handling).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:312-371 @ e74d2436 -/
def halfRun (op : UnaryOp) (cfg : HalfCfg) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if cfg.older && semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if !cfg.rdna3 && !cfg.older && flags &&& fpDx10ClampOff != 0 then throw .invalidFlags
  let mode := if (cfg.rdna3 || cfg.older) &&
      (flags &&& fpIeeeMode != 0 || flags &&& fpFlushOutputDenormals == 0) then
      mode &&& ~~~aluOmodMask
    else mode
  let flags := if cfg.quietNan then flags ||| fpIeeeMode else flags
  let dx10 := flags &&& fpDx10ClampOff != 0
  if op != .fract || ((cfg.older || cfg.gfx950) && op == .fract) then
    if op.rounds || op == .frexpMant || cfg.quietNan || isExact flags || cfg.older then
      return ← halfUnaryExact op cfg.rdna3 dx10 flags exec mode d a
  let flags := if !cfg.rdna3 then flags ||| fpIeeeMode else flags
  if (op == .exp || op == .log) &&
      flags &&& (fpFlushInputDenormals ||| fpFlushOutputDenormals) == 0 then
    return ← halfUnaryLoose op false dx10 cfg.acceptExact flags exec mode d a
  halfUnaryLoose op true dx10 cfg.acceptExact flags exec mode d a

/-- FP16 `unary_wave64`: validate with EXEC 0, keep D for an empty EXEC, then each half with its
own DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:373-404 @ e74d2436 -/
def halfRunWave64 (op : UnaryOp) (cfg : HalfCfg) (flags exec mode : BitVec 64) (d a : Vgpr 64) :
    Except RjError (MathResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => halfRun op cfg flags exec mode (d.half h) (a.half h)) MathResult.ofHalves

/-- `prepare_older_half_trans_flags`: strict semantics rejected, Compatibility resolves to strict,
reserved semantics rejected, the guest rounding dropped.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:406-421 @ e74d2436 -/
def prepareOlderHalfTransFlags (flags : BitVec 64) : Except RjError (BitVec 64) := do
  let semantics := flags &&& semanticsMask
  if semantics == semStrict || semantics == semStrictWithFpStatus then throw .unsupportedSemantics
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  return flags &&& ~~~fpRoundMask

/-- The legacy SDWA finalization of FP16 results (`finalize_sdwa_half_wave` at CPU level 0): the
RDNA3 OMOD gate, then on the selected half of each active lane OMOD makes zero-exponent values
`+0` and CLAMP applies.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.cpp:31-53 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:97-113 @ e74d2436 -/
def finalizeSdwaHalfWave {n : Nat} (g : GuestFp) (exec : BitVec n) (mode : BitVec 64)
    (d : Vgpr n) : Vgpr n :=
  let mode := rdna3OutputModifiers g (mode &&& 0xffffffff)
  if mode &&& (aluOmodMask ||| aluClamp) == 0 then d
  else
    let p := sdwaOutputPolicy g mode
    Vgpr.mapExec exec d fun i =>
      let half : BitVec 16 := (d[i] >>> if mode &&& aluHighD != 0 then 16 else 0).setWidth 16
      let half : BitVec 16 := if p.omod ≠ 0 && half &&& 0x7c00 == 0 then 0 else half
      writeHalf mode d[i] (p.clampBits .f16 half)

/-- `with_sdwa_half_finalization`: without `ALU_SDWA` run `evaluate mode`; with it, DPP bits are
invalid, the core runs without SDWA (keeping OMOD and CLAMP), and a successful result with a
nonempty EXEC gets `finalizeSdwaHalfWave`.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.h:44-58 @ e74d2436 -/
def withSdwaHalfFinalization {n : Nat} (g : GuestFp) (exec : BitVec n) (mode : BitVec 64)
    (evaluate : BitVec 64 → Except RjError (MathResult n)) : Except RjError (MathResult n) := do
  if mode &&& aluSdwa == 0 then evaluate mode
  else if mode >>> 32 != 0 then throw .invalidFlags
  else
    let r ← evaluate (mode &&& ~~~aluSdwa)
    if exec != 0 then return r.mapD (finalizeSdwaHalfWave g exec mode) else return r

/-- `gfx950_half_unary<Op>`: as `gfx950UnaryF32` with FP16 SDWA output and `halfRun` (gfx11
rules, exact semantics accepted, FRACT exact in exact modes).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:423-457 @ e74d2436 -/
def gfx950HalfUnary {n : Nat} (op : UnaryOp) (flags inst : BitVec 64) (exec : BitVec n)
    (run : BitVec 64 → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  let coreFlags := if op == .fract then flags else sdwaFixedRoundFlags flags inst
  let cfg : HalfCfg := { rdna3 := true, acceptExact := true, gfx950 := true }
  withSdwaOutput .f16 (.ofFlags flags) exec inst (fun coreMode => do
    let _ ← halfRun op cfg coreFlags 0 coreMode (Vector.replicate 32 0) (Vector.replicate 32 0)
    let activeSdwaOmod := inst &&& aluSdwa != 0 &&
      rdna3OutputModifiers (.ofFlags flags) inst &&& aluOmodMask != 0
    if requestedMode2 && (inst >>> 32 != 0 || activeSdwaOmod) then throw .unsupportedSemantics
    run coreFlags coreMode) MathResult.mapD

/-! ## Entry prologues -/

/-- The entry families of `half_unary.cpp`, by prologue. -/
inductive HalfEntry where
  /-- Unsuffixed (gfx11, `rdna3`) or `_gfx12`: Compatibility resolves to strict. -/
  | rdna (rdna3 : Bool)
  /-- `_gfx942`: strict rejected, Compatibility resolves to strict (FRACT: best effort), FP16
  SDWA output pass, CDNA NaN quieting. -/
  | gfx942
  /-- `_gfx908` integral rounding, FREXP_MANT and FRACT: Compatibility resolves to best effort,
  older profile. -/
  | gfx908
  /-- `_gfx908` RCP, RSQ, SQRT, EXP and LOG: `prepareOlderHalfTransFlags`, SDWA half
  finalization, gfx11 rules. -/
  | gfx908Trans
  /-- `_gfx950`: `gfx950HalfUnary`. -/
  | gfx950
  deriving DecidableEq, Repr

/-- The prologue of an FP16 entry and its evaluation by `run cfg flags mode` (`halfRun` on
Wave32 or `halfRunWave64`).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:464-1048 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1052-1270 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1274-1541 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1544-1625 @ e74d2436 -/
def halfUnaryEntryCore {n : Nat} (entry : HalfEntry) (op : UnaryOp) (flags inst : BitVec 64)
    (exec : BitVec n) (run : HalfCfg → BitVec 64 → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) := do
  match entry with
  | .rdna rdna3 =>
    let flags := resolveCompatibility flags semStrict
    validateSemantics flags
    run { rdna3, acceptExact := op == .fract } flags inst
  | .gfx942 =>
    if op != .fract && flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
    let flags := resolveCompatibility flags (if op == .fract then semBestEffort else semStrict)
    validateSemantics flags
    let core := if op == .fract then flags else sdwaFixedRoundFlags flags inst
    withSdwaOutput .f16 (.ofFlags flags) exec inst
      (fun coreMode => run { rdna3 := true, quietNan := true } core coreMode) MathResult.mapD
  | .gfx908 =>
    let flags := resolveCompatibility flags semBestEffort
    validateSemantics flags
    run { older := true } flags inst
  | .gfx908Trans =>
    let flags ← prepareOlderHalfTransFlags flags
    withSdwaHalfFinalization (.ofFlags flags) exec inst (run { rdna3 := true } flags)
  | .gfx950 =>
    let cfg : HalfCfg := { rdna3 := true, acceptExact := true, gfx950 := true }
    gfx950HalfUnary op flags inst exec (run cfg)

/-- A Wave32 FP16 unary entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:464-1625 @ e74d2436 -/
def halfUnaryEntry (entry : HalfEntry) (op : UnaryOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  halfUnaryEntryCore entry op flags inst exec fun cfg flags mode => halfRun op cfg flags exec mode d a

/-- A Wave64 FP16 unary entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:464-1625 @ e74d2436 -/
def halfUnaryEntryWave64 (entry : HalfEntry) (op : UnaryOp) (flags inst exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  halfUnaryEntryCore entry op flags inst exec fun cfg flags mode =>
    halfRunWave64 op cfg flags exec mode d a

end RjArith.Amdgpu.Math
