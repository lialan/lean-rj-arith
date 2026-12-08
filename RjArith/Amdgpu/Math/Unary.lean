-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fma
import RjArith.Amdgpu.Math.Models

/-!
# FP32 unary math

The kernels of `src/math/unary.cpp` at CPU level 0: FP32 TRUNC, CEIL, RNDNE, FLOOR, SQRT, RCP,
RSQ, EXP, LOG, FRACT and FREXP_MANT for gfx11 (`rdna3`), gfx12, gfx942, gfx908 and gfx950, Wave32
and Wave64.

- `unaryExact` is `unary_exact<Op, QuietNan>`: the integer models of `RjArith.Amdgpu.Math.Models`
  with source modifiers, the RDNA3 OMOD gate and `unaryExactOutput`; SQRT reports INVALID for
  negative inputs in FP-status mode.
- `unaryLoose` is `unary_loose<Op, PreserveClampNan, AcceptExact>`: host `float` arithmetic
  (`RjArith.Float.Host`) with guest flushing, the FRACT directed-rounding FMA, and the ALU, SDWA
  or inherited output modifiers. Loose EXP and LOG call glibc `exp2f`/`log2f` (gap G3): an active
  lane that reaches them gives `notTranslated`.
- `unary` and `unaryWave64` are the `unary<Op, Rdna3, QuietNan, AcceptExact, AllowSdwa>` dispatch
  and its Wave64 form; `gfx950UnaryF32` is the gfx950 SDWA/strict policy; the `entry*` functions
  are the prologues of the public entry points.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1-1572 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-- The unary operations (`rocjitsu::arith::Unary`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:12 @ e74d2436 -/
inductive UnaryOp where
  | trunc
  | ceil
  | rndne
  | floor
  | sqrt
  | rcp
  | rsq
  | exp
  | log
  | fract
  | frexpMant
  deriving DecidableEq, Repr

/-- Operations that flush FP32 subnormal inputs and outputs unconditionally
(`unary_flushes_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:14-16 @ e74d2436 -/
def UnaryOp.flushes : UnaryOp → Bool
  | .sqrt | .rcp | .rsq | .exp | .log => true
  | _ => false

/-- The integral rounding of TRUNC, CEIL, FLOOR and RNDNE (`unary_rounds_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:18-20 @ e74d2436 -/
def UnaryOp.integral? : UnaryOp → Option IntegralRound
  | .trunc => some .trunc
  | .ceil => some .ceil
  | .floor => some .floor
  | .rndne => some .nearest
  | _ => none

/-- Whether the operation rounds to an integral value (`unary_rounds_f32`). -/
def UnaryOp.rounds (op : UnaryOp) : Bool := op.integral?.isSome

/-- A kernel result: the destination VGPR, the lanes the call wrote, and the exception causes the
call ORs into its status word. -/
structure MathResult (n : Nat) where
  d : Vgpr n
  written : BitVec n
  causes : BitVec 32

/-- An unchanged destination: nothing written, no causes. -/
def MathResult.unchanged {n : Nat} (d : Vgpr n) : MathResult n := ⟨d, 0, 0⟩

/-- Wave64 result from two Wave32 halves (low half first); causes are ORed. -/
def MathResult.ofHalves (lo hi : MathResult 32) : MathResult 64 :=
  ⟨Vgpr.ofHalves lo.d hi.d, hi.written ++ lo.written, lo.causes ||| hi.causes⟩

/-- Transform the destination (SDWA output processing). -/
def MathResult.mapD {n : Nat} (g : Vgpr n → Vgpr n) (r : MathResult n) : MathResult n :=
  { r with d := g r.d }

namespace UnaryLane

/-- Compute the active lanes of a destination with a lane function that may fail (the first
failing active lane fails the call); inactive lanes keep `old`. -/
def mapExecM {n : Nat} (exec : BitVec n) (old : Vgpr n) (f : Fin n → Except RjError (BitVec 32)) :
    Except RjError (Vgpr n) :=
  (Vector.ofFn fun i : Fin n => i).mapM fun i => if exec.getLsbD i.val then f i else pure old[i]

/-- Whether FP32 bits are a NaN. -/
def isNaN32 (x : BitVec 32) : Bool := x &&& 0x7fffffff > 0x7f800000

end UnaryLane

open UnaryLane

/-- `sdwa_fixed_round_flags`: SDWA forms evaluate with nearest-even rounding.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.h:38-40 @ e74d2436 -/
def sdwaFixedRoundFlags (flags mode : BitVec 64) : BitVec 64 :=
  if mode &&& aluSdwa != 0 then flags &&& ~~~fpRoundMask else flags

/-- `sdwaFixedRoundFlags` on decoded guest controls: SDWA forms round to nearest even.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.h:38-40 @ e74d2436 -/
def sdwaFixedRoundG (g : GuestFp) (mode : BitVec 64) : GuestFp :=
  if mode &&& aluSdwa != 0 then { g with rounding := .nearestEven } else g

/-! ## Exact models -/

/-- Output flushing, OMOD and CLAMP of an inherited FP32 unary result (`unary_exact_output`): a
zero exponent always flushes; OMOD makes subnormals `+0`, halving the smallest normal binade a
signed zero, and overflow infinity or the largest finite value per the guest rounding; CLAMP maps
negative values and NaNs (all NaNs unless DX10_CLAMP_OFF) to `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:24-51 @ e74d2436 -/
def unaryExactOutput (g : GuestFp) (mode : BitVec 64) (value : BitVec 32) : BitVec 32 :=
  let omod := ((mode >>> 6) &&& 3).toNat
  let value := if value &&& 0x7f800000 == 0 then value &&& 0x80000000 else value
  let magnitude := value &&& 0x7fffffff
  let value :=
    if omod ≠ 0 && magnitude < 0x7f800000 then
      let exponent := (magnitude >>> 23).toNat
      if exponent = 0 then 0
      else if omod = 3 && exponent = 1 then value &&& 0x80000000
      else if omod ≠ 3 && exponent + omod ≥ 255 then
        (value &&& 0x80000000) |||
          if g.rounding.overflowsToInf (value >>> 31 != 0) then 0x7f800000 else 0x7f7fffff
      else if omod = 3 then value - 0x800000 else value + BitVec.ofNat 32 (omod * 2 ^ 23)
    else value
  if mode &&& aluClamp != 0 && (!g.dx10ClampOff || value &&& 0x7fffffff ≤ 0x7f800000) then
    if value &&& 0x80000000 != 0 || value &&& 0x7fffffff > 0x7f800000 then 0
    else if value > 0x3f800000 then 0x3f800000
    else value
  else value

/-- One lane of the inherited FP32 models (`unary_exact_value<Op>`) under the decoded guest
controls `g`: ABS, then NEG; the integral rounding, FREXP_MANT or the RCP/SQRT/RSQ/EXP/LOG model,
quieting signaling NaNs unless RDNA3 runs without IEEE mode (which then returns the NaN input);
the flushing operations ignore the guest rounding in their output scaling; then
`unaryExactOutput`. FRACT has no exact model.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:56-97 @ e74d2436 -/
def unaryExactValue (op : UnaryOp) (rdna3 : Bool) (g : GuestFp) (mode : BitVec 64)
    (input : BitVec 32) : BitVec 32 :=
  let input := if mode &&& aluAbsA != 0 then input &&& 0x7fffffff else input
  let input := if mode &&& aluNegA != 0 then input ^^^ 0x80000000 else input
  let quietSnan := !rdna3 || g.ieee
  let flushIn := g.flushIn
  let value := match op with
    | .trunc => roundIntegralBits .trunc false input flushIn
    | .ceil => roundIntegralBits .ceil false input flushIn
    | .floor => roundIntegralBits .floor false input flushIn
    | .rndne => roundIntegralBits .nearest false input flushIn
    | .frexpMant => frexpMantF32Bits input flushIn
    | .rcp => rcpF32Bits input quietSnan
    | .sqrt => sqrtF32Bits input quietSnan
    | .rsq => rsqF32Bits input quietSnan
    | .exp => expF32Bits input quietSnan
    | .log => logF32Bits input quietSnan
    | .fract => input
  let value := if !quietSnan && isNaN32 input then input else value
  let g := if op.flushes then { g with rounding := .nearestEven } else g
  unaryExactOutput g mode value

/-- The SQRT FP-status cause of one lane: INVALID for a negative nonzero non-NaN input after ABS
and NEG.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:161-176 @ e74d2436 -/
def sqrtInvalid (mode : BitVec 64) (input : BitVec 32) : Bool :=
  let input := if mode &&& aluAbsA != 0 then input &&& 0x7fffffff else input
  let input := if mode &&& aluNegA != 0 then input ^^^ 0x80000000 else input
  let magnitude := input &&& 0x7fffffff
  input >>> 31 != 0 && magnitude != 0 && magnitude ≤ 0x7f800000

/-- `unary_exact<Op, QuietNan>` on one Wave32: DPP routing of A, validation (A modifiers, OMOD,
CLAMP; guest rounding, IEEE, flushing, and DX10_CLAMP_OFF on RDNA3), an empty EXEC changes
nothing, the RDNA3 OMOD gate (IEEE mode, or a non-flushing operation without output flushing),
CDNA NaN quieting, then `unaryExactValue` on every active lane; SQRT ORs INVALID causes in
FP-status mode. Raw `flags` serve validation and the semantics mode; the guest controls come from
`g` (`GuestFp.ofFlags flags`, decoded once per call by the entry).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:30-191 @ e74d2436 -/
def unaryExact (op : UnaryOp) (quietNan rdna3 : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let known := aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp
    validate flags (mode &&& ~~~known) (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals |||
      fpFlushOutputDenormals ||| if rdna3 then fpDx10ClampOff else 0)
    if exec == 0 then return .unchanged d
    let mode := if rdna3 && (g.ieee || (!op.flushes && !g.flushOut)) then mode &&& ~~~aluOmodMask
      else mode
    let g := if quietNan then { g with ieee := true } else g
    let g := if op.flushes then { g with rounding := .nearestEven } else g
    let causes : BitVec 32 :=
      if op == .sqrt && reportsFpStatus flags &&
          (List.finRange 32).any fun i => exec.getLsbD i.val && sqrtInvalid mode a[i] then 1
      else 0
    return ⟨Vgpr.mapExec exec d fun i => unaryExactValue op rdna3 g mode a[i], exec, causes⟩

/-! ## Loose host arithmetic -/

/-- `__builtin_truncf`, `__builtin_ceilf` or `__builtin_floorf` of FP32 bits at CPU level 0: the
integral rounding, with every NaN, signaling ones included, returned unchanged (the pinned
baseline build expands them inline and passes NaNs through without an FP operation: a signaling
NaN input of loose gfx12 TRUNC, CEIL or FLOOR comes back as is, while RNDNE and FRACT quiet it).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_impl.h:58-69 @ e74d2436 -/
def hostIntegralF32 (r : IntegralRound) (x : BitVec 32) : BitVec 32 :=
  if isNaN32 x then x else roundIntegralBits r false x false

/-- Host `floorf` of FP32 bits at CPU level 0 (`hostIntegralF32 .floor`). -/
def floorF32 (x : BitVec 32) : BitVec 32 := hostIntegralF32 .floor x

/-- The loose value of one operation (`unary_value<Op>`): negative SQRT, RSQ and LOG inputs give
the default NaN and zero LOG inputs `-∞`; integral rounding (`hostIntegralF32`, NaNs unchanged,
or the integer nearest-even rounding, which quiets them), FREXP_MANT, host SQRT, `1.0f / x`, `1.0f / sqrtf(x)`,
`x - floorf(x)` capped below one; EXP and LOG call glibc `exp2f`/`log2f` (gap G3,
`notTranslated`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_impl.h:43-89 @ e74d2436 -/
def looseValue (op : UnaryOp) (value : BitVec 32) : Except RjError (BitVec 32) :=
  if (op == .sqrt || op == .rsq || op == .log) && Host.lt .f32 value 0 then pure 0xffc00000
  else if op == .log && Host.eq .f32 value 0 then pure 0xff800000
  else match op with
    | .frexpMant => pure (frexpMantF32Bits value false)
    | .trunc => pure (hostIntegralF32 .trunc value)
    | .ceil => pure (hostIntegralF32 .ceil value)
    | .floor => pure (floorF32 value)
    | .rndne => pure (roundIntegralBits .nearest false value false)
    | .sqrt => pure (Host.sqrt .f32 value)
    | .rcp => pure (Host.div .f32 0x3f800000 value)
    | .rsq => pure (Host.div .f32 0x3f800000 (Host.sqrt .f32 value))
    | .fract =>
      let r := Host.sub .f32 value (floorF32 value)
      pure (if Host.gt .f32 r 0x3f7fffff then 0x3f7fffff else r)
    | .exp => throw (.notTranslated "G3: loose FP32 EXP calls glibc exp2f")
    | .log => throw (.notTranslated "G3: loose FP32 LOG calls glibc log2f")

/-- One lane of the scalar loop of `unary_loose` (CPU level 0): ABS and NEG; flushing of the
input (always for the flushing operations, else per the guest); the loose value, where FRACT with
a directed guest rounding computes `x - floor(x)` through the FP32 FMA in that rounding; FRACT of
an infinity gives the default NaN and of a NaN the NaN (quieted in IEEE mode); output flushing;
CLAMP off for NaNs under DX10_CLAMP_OFF (`preserveClampNan`); then the SDWA output, the inherited
output of the integral roundings, or `aluOutputF32`; FRACT and FREXP_MANT return a NaN input
unchanged outside IEEE mode unless CLAMP applies.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:250-321 @ e74d2436 -/
def looseLane (op : UnaryOp) (preserveClampNan : Bool) (g : GuestFp) (modifiers : BitVec 64)
    (sdwa : OutputPolicy) (a : BitVec 32) : Except RjError (BitVec 32) := do
  let raw := aluInputBits a modifiers
  let value := if op.flushes || g.flushIn then flushDenormF32 raw else raw
  let value ←
    if op == .fract && g.rounding != .nearestEven && Host.isFinite .f32 value then
      let bits := Fp.fmaValueF32 value 0x3f800000 (floorF32 value ^^^ 0x80000000) g .gfx12
      let v : BitVec 32 := if bits &&& 0x7fffffff != 0 then bits else 0
      pure (if Host.gt .f32 v 0x3f7fffff then 0x3f7fffff else v)
    else looseValue op value
  let value :=
    if op == .fract && raw &&& 0x7fffffff ≥ 0x7f800000 then
      if raw &&& 0x7fffffff == 0x7f800000 then 0xffc00000
      else raw ||| if g.ieee then 0x400000 else 0
    else value
  let value :=
    if op.flushes then flushDenormF32 value
    else if op == .fract && g.flushOut &&
        (modifiers &&& aluOmodMask == 0 || modifiers &&& aluSdwa != 0) then flushDenormF32 value
    else value
  let outputMode := if preserveClampNan && isNaN32 value then modifiers &&& ~~~aluClamp
    else modifiers
  let result :=
    if modifiers &&& aluSdwa != 0 then sdwaScaleWord .f32Mode value modifiers sdwa
    else if op.rounds then unaryExactOutput g outputMode value
    else aluOutputF32 value outputMode
  if (op == .fract || op == .frexpMant) && !g.ieee && isNaN32 raw &&
      (modifiers &&& aluClamp == 0 || preserveClampNan) then return raw
  return result

/-- `unary_loose<Op, PreserveClampNan, AcceptExact>` on one Wave32: DPP routing of A, validation
(A modifiers, OMOD, CLAMP, SDWA for FRACT; guest rounding, flushing, IEEE, and DX10_CLAMP_OFF
when `preserveClampNan`), exact semantics rejected unless `acceptExact`, an empty EXEC changes
nothing, then `looseLane` on the active lanes. Raw `flags` serve validation and the semantics
mode; the guest controls come from `g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:197-338 @ e74d2436 -/
def unaryLoose (op : UnaryOp) (preserveClampNan acceptExact : Bool) (flags : BitVec 64)
    (g : GuestFp) (exec : BitVec 32) (modifiers : BitVec 64) (d a : Vgpr 32) :
    Except RjError (MathResult 32) :=
  Dpp.dispatch exec modifiers a fun modifiers exec a => do
    let known := aluNegA ||| aluAbsA ||| aluOmodMask ||| aluClamp |||
      if op == .fract then aluSdwa else 0
    validate flags (modifiers &&& ~~~known) (fpRoundMask ||| fpFlushInputDenormals |||
      fpFlushOutputDenormals ||| fpIeeeMode ||| if preserveClampNan then fpDx10ClampOff else 0)
    if !acceptExact && semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
    if exec == 0 then return .unchanged d
    let sdwa := sdwaOutputPolicy g (modifiers &&& 0xffffffff)
    let d ← mapExecM exec d fun i => looseLane op preserveClampNan g modifiers sdwa a[i]
    return ⟨d, exec, 0⟩

/-! ## Dispatch -/

/-- The template parameters of `unary<Op, Rdna3, QuietNan, AcceptExact, AllowSdwa>`. -/
structure UnaryCfg where
  rdna3 : Bool := false
  quietNan : Bool := false
  acceptExact : Bool := false
  allowSdwa : Bool := false
  deriving DecidableEq, Repr

/-- `unary<Op, Rdna3, QuietNan, AcceptExact, AllowSdwa>` on one Wave32: SDWA only where allowed
and without DPP (FREXP_MANT drops it), FP-status semantics only for exact SQRT, the exact models
for every operation but FRACT under CDNA NaN quieting or exact semantics; otherwise RDNA3 applies
its OMOD gate and NaN quieting and selects the DX10_CLAMP_OFF loop, and other targets run the
loose loop in IEEE mode. Raw `flags` serve validation and the semantics mode; the guest controls
come from `g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:342-385 @ e74d2436 -/
def unary (op : UnaryOp) (cfg : UnaryCfg) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (modifiers : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  if modifiers &&& aluSdwa != 0 then
    if !cfg.allowSdwa || modifiers >>> 32 != 0 then throw .invalidFlags
  let modifiers := if modifiers &&& aluSdwa != 0 && op == .frexpMant then
      modifiers &&& ~~~aluSdwa
    else modifiers
  if reportsFpStatus flags && (op != .sqrt || !isExact flags) then throw .unsupportedFpStatus
  if op != .fract && (cfg.quietNan || isExact flags) then
    return ← unaryExact op cfg.quietNan cfg.rdna3 flags g exec modifiers d a
  if cfg.rdna3 then
    let modifiers := if g.ieee || (!op.flushes && !g.flushOut) then modifiers &&& ~~~aluOmodMask
      else modifiers
    let g := if cfg.quietNan then { g with ieee := true } else g
    unaryLoose op g.dx10ClampOff cfg.acceptExact flags g exec modifiers d a
  else unaryLoose op false cfg.acceptExact flags { g with ieee := true } exec modifiers d a

/-- `unary_wave64`: validate with EXEC 0, keep D for an empty EXEC, then each half with its own
DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:387-417 @ e74d2436 -/
def unaryWave64 (op : UnaryOp) (cfg : UnaryCfg) (flags : BitVec 64) (g : GuestFp)
    (exec mode : BitVec 64) (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => unary op cfg flags g exec mode (d.half h) (a.half h)) MathResult.ofHalves

/-- `gfx950_unary_f32<Op>`: Compatibility resolves to strict, FP-status semantics are rejected,
SDWA forms other than FRACT round to nearest even; behind the SDWA output pass (F32 guest-mode
scaling) the controls are validated with EXEC 0, strict requests with DPP or an effective SDWA
OMOD are rejected, then `run` evaluates (`unary` or `unaryWave64` with gfx11 rules and exact
semantics accepted). The guest controls are decoded once here.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:419-455 @ e74d2436 -/
def gfx950UnaryF32 {n : Nat} (op : UnaryOp) (flags inst : BitVec 64) (exec : BitVec n)
    (run : BitVec 64 → GuestFp → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let g := GuestFp.ofFlags flags
  let coreFlags := if op == .fract then flags else sdwaFixedRoundFlags flags inst
  let coreG := if op == .fract then g else sdwaFixedRoundG g inst
  let cfg : UnaryCfg := { rdna3 := true, acceptExact := true }
  withSdwaOutput .f32Mode g exec inst (fun coreMode => do
    let _ ← unary op cfg coreFlags coreG 0 coreMode (Vector.replicate 32 0)
      (Vector.replicate 32 0)
    let activeSdwaOmod := inst &&& aluSdwa != 0 &&
      rdna3OutputModifiers g inst &&& aluOmodMask != 0
    if requestedMode2 && (inst >>> 32 != 0 || activeSdwaOmod) then throw .unsupportedSemantics
    run coreFlags coreG coreMode) MathResult.mapD

/-! ## Entry prologues -/

/-- The entry families of `unary.cpp`, by prologue. -/
inductive UnaryEntry where
  /-- Unsuffixed (gfx11, `rdna3`) or `_gfx12`: Compatibility resolves to strict (SQRT: strict
  with FP status); FP-status semantics are rejected except for SQRT. -/
  | rdna (rdna3 : Bool)
  /-- `_gfx942`: strict rejected, Compatibility resolves to strict (FRACT: loose), SDWA output
  pass, CDNA NaN quieting. -/
  | gfx942
  /-- `_gfx908`: Compatibility resolves to best effort (FRACT, FREXP_MANT: loose); strict
  semantics rejected; FRACT and FREXP_MANT accept SDWA. -/
  | gfx908
  /-- `_gfx950`: `gfx950UnaryF32`. -/
  | gfx950
  deriving DecidableEq, Repr

/-- The prologue of an entry and its evaluation by `run cfg flags g mode`, where `run` is `unary`
on Wave32 or `unaryWave64`; the prologue decodes the guest controls `g` once, after resolving
the semantics.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:460-1092 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1095-1312 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1315-1488 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1490-1572 @ e74d2436 -/
def unaryEntryCore {n : Nat} (entry : UnaryEntry) (op : UnaryOp) (flags inst : BitVec 64)
    (exec : BitVec n)
    (run : UnaryCfg → BitVec 64 → GuestFp → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) := do
  match entry with
  | .rdna rdna3 =>
    let flags := resolveCompatibility flags (if op == .sqrt then semStrictWithFpStatus else semStrict)
    validateSemantics flags
    if op != .sqrt && reportsFpStatus flags then throw .unsupportedFpStatus
    run { rdna3, acceptExact := op == .fract } flags (.ofFlags flags) inst
  | .gfx942 =>
    if op != .fract && flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
    let flags := resolveCompatibility flags (if op == .fract then semLoose else semStrict)
    validateSemantics flags
    let g := GuestFp.ofFlags flags
    let core := if op == .fract then flags else sdwaFixedRoundFlags flags inst
    let coreG := if op == .fract then g else sdwaFixedRoundG g inst
    withSdwaOutput .f32Mode g exec inst
      (fun coreMode => run { rdna3 := true, quietNan := true } core coreG coreMode) MathResult.mapD
  | .gfx908 =>
    let older := op == .fract || op == .frexpMant
    let flags := resolveCompatibility flags (if older then semLoose else semBestEffort)
    validateSemantics flags
    let semantics := flags &&& semanticsMask
    if (older && (semantics == semStrict || semantics == semStrictWithFpStatus)) ||
        (!older && semStrict ≤ semantics) then throw .unsupportedSemantics
    run { rdna3 := true, quietNan := true, allowSdwa := older } flags (.ofFlags flags) inst
  | .gfx950 => gfx950UnaryF32 op flags inst exec (run { rdna3 := true, acceptExact := true })

/-- A Wave32 FP32 unary entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:460-1572 @ e74d2436 -/
def unaryEntry (entry : UnaryEntry) (op : UnaryOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  unaryEntryCore entry op flags inst exec fun cfg flags g mode => unary op cfg flags g exec mode d a

/-- A Wave64 FP32 unary entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:460-1572 @ e74d2436 -/
def unaryEntryWave64 (entry : UnaryEntry) (op : UnaryOp) (flags inst exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  unaryEntryCore entry op flags inst exec fun cfg flags g mode =>
    unaryWave64 op cfg flags g exec mode d a

/-! ## Examples -/

/-- Loose TRUNC, CEIL and FLOOR return signaling NaNs unchanged at CPU level 0, while RNDNE and
FRACT quiet them (pinned binary, gfx12 mode 0: `0x7f800001` and `0xff812345`). -/
theorem looseNaN_examples :
    hostIntegralF32 .floor 0x7f800001 = 0x7f800001 ∧
    hostIntegralF32 .trunc 0xff812345 = 0xff812345 ∧
    hostIntegralF32 .ceil 0xbf000000 = 0x80000000 ∧
    (looseValue .rndne 0x7f800001).toOption = some 0x7fc00001 ∧
    (looseValue .fract 0xff812345).toOption = some 0xffc12345 := by
  decide +kernel

end RjArith.Amdgpu.Math
