-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Trig

/-!
# CDNA FP32 and FP16 math

The forwarding policies of `src/math/cdna_unary.cpp` and `src/math/cdna_half.cpp`: the gfx942,
gfx1250 and gfx950 RCP, RSQ, SQRT, EXP, LOG, SIN and COS entries (and the gfx942 legacy EXP/LOG
encodings) call the public gfx11 or gfx12 entry points (`unaryEntry`, `halfUnaryEntry`,
`trigEntry`, `halfTrigEntry` and their Wave64 forms) under an inherited semantics policy:

- `inheritedMath`/`inheritedHalfMath`: strict semantics rejected (reserved semantics too, except
  that Compatibility passes to the callee, which resolves it itself); FP16 gfx942 forms finalize
  SDWA halves;
- `sdwaMath`: the gfx942 FP32 SDWA output pass around `inheritedMath`;
- `gfx950Math`/`gfx950HalfMath`: the MI350X policies (uncaptured effective OMOD rejected in strict
  semantics and evaluated loose in best effort; explicit FP-status semantics rejected for SQRT).

A callee is `call flags exec mode`, with D and A bound; calls with EXEC 0 only validate.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:1-368 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_half.cpp:1-308 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-! ## FP32 (`cdna_unary.cpp`) -/

/-- `inherited_math`: outside Compatibility reserved semantics are rejected; strict semantics
are rejected; then the inherited entry `call flags mode`.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:17-34 @ e74d2436 -/
def inheritedMath {α : Type} (call : BitVec 64 → BitVec 64 → Except RjError α)
    (flags inst : BitVec 64) : Except RjError α := do
  let semantics := flags &&& semanticsMask
  if semantics != semCompatibility then validateSemantics flags
  if semantics == semStrict || semantics == semStrictWithFpStatus then throw .unsupportedSemantics
  call flags inst

/-- `sdwa_math<Output>`: SDWA forms round to nearest even and get the SDWA output pass (`output`)
around `inheritedMath`.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:36-47 @ e74d2436 -/
def sdwaMath {n : Nat} (output : SdwaOutput)
    (call : BitVec 64 → BitVec 64 → Except RjError (MathResult n)) (flags inst : BitVec 64)
    (exec : BitVec n) : Except RjError (MathResult n) :=
  let core := sdwaFixedRoundFlags flags inst
  withSdwaOutput output (.ofFlags flags) exec inst
    (fun coreMode => inheritedMath call core coreMode) MathResult.mapD

/-- The template parameters of `gfx950_math<RegisterOmodCaptured, SdwaOmodCaptured,
DenormGatesOmod, RejectExplicitStatus>`. -/
structure Gfx950MathCfg where
  regOmodCaptured : Bool := false
  sdwaOmodCaptured : Bool := false
  denormGatesOmod : Bool := false
  rejectExplicitStatus : Bool := false
  deriving DecidableEq, Repr

/-- `gfx950_math<...>`: SDWA forms round to nearest even; behind the SDWA output pass (guest-mode
FP32 when `denormGatesOmod`, else nearest), explicit FP-status semantics are rejected after a
strict check call (`rejectExplicitStatus`); an effective OMOD (outside IEEE mode, and with output
flushing when `denormGatesOmod`) without a capture (register, or SDWA without guest flushing) is
rejected in strict semantics after a check call and evaluated loose in best effort; otherwise
`call` with the flags.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:49-95 @ e74d2436 -/
def gfx950Math {n : Nat} (cfg : Gfx950MathCfg)
    (call : BitVec 64 → BitVec n → BitVec 64 → Except RjError (MathResult n))
    (flags inst : BitVec 64) (exec : BitVec n) : Except RjError (MathResult n) :=
  let semantics := flags &&& semanticsMask
  let omodCaptured :=
    if inst &&& aluSdwa != 0 then
      cfg.sdwaOmodCaptured && flags &&& (fpFlushInputDenormals ||| fpFlushOutputDenormals) == 0
    else cfg.regOmodCaptured
  let activeOmod := inst &&& aluOmodMask != 0 && flags &&& fpIeeeMode == 0 &&
    (!cfg.denormGatesOmod || flags &&& fpFlushOutputDenormals != 0)
  let output : SdwaOutput := if cfg.denormGatesOmod then .f32Mode else .f32Nearest
  let core := sdwaFixedRoundFlags flags inst
  withSdwaOutput output (.ofFlags flags) exec inst (fun coreMode => do
    if cfg.rejectExplicitStatus && semantics == semStrictWithFpStatus then
      let _ ← call ((core &&& ~~~semanticsMask) ||| semStrict) 0 coreMode
      throw .unsupportedFpStatus
    if !omodCaptured && activeOmod then
      if semantics == semStrict then
        let _ ← call core 0 coreMode
        throw .unsupportedSemantics
      if semantics == semBestEffort then
        return ← call ((core &&& ~~~semanticsMask) ||| semLoose) exec coreMode
    call core exec coreMode) MathResult.mapD

/-- The FP32 operations of `cdna_unary.cpp`. -/
inductive CdnaOp where
  | rcp
  | rsq
  | sqrt
  | exp
  | log
  | sin
  | cos
  deriving DecidableEq, Repr

/-- The CDNA targets of `cdna_unary.cpp` and `cdna_half.cpp`. -/
inductive CdnaTarget where
  | gfx942
  | gfx1250
  | gfx950
  deriving DecidableEq, Repr

/-- The `gfx950_math` parameters of each FP32 operation.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:283-368 @ e74d2436 -/
def CdnaOp.gfx950Cfg : CdnaOp → Gfx950MathCfg
  | .rcp => { regOmodCaptured := true, sdwaOmodCaptured := true }
  | .rsq => { sdwaOmodCaptured := true }
  | .sqrt => { rejectExplicitStatus := true }
  | .exp => { regOmodCaptured := true }
  | .log => {}
  | .sin => { denormGatesOmod := true }
  | .cos => {}

/-- The `UnaryOp` of a non-trigonometric operation; SIN and COS map to an unused `.rcp` (their
callees are the trig entries). -/
def CdnaOp.unaryOp : CdnaOp → UnaryOp
  | .rcp => .rcp
  | .rsq => .rsq
  | .sqrt => .sqrt
  | .exp => .exp
  | .log => .log
  | .sin | .cos => .rcp

/-- The inherited public entry of an operation: the gfx11 (`rdna3`) or gfx12 Wave32 entry. -/
def cdnaCallee (op : CdnaOp) (rdna3 : Bool) (d a : Vgpr 32) :
    BitVec 64 → BitVec 32 → BitVec 64 → Except RjError (MathResult 32) :=
  fun flags exec mode => match op with
    | .sin => trigEntry false rdna3 flags mode exec d a
    | .cos => trigEntry true rdna3 flags mode exec d a
    | op => unaryEntry (.rdna rdna3) op.unaryOp flags mode exec d a

/-- The inherited public gfx11 Wave64 entry of an operation. -/
def cdnaCalleeWave64 (op : CdnaOp) (d a : Vgpr 64) :
    BitVec 64 → BitVec 64 → BitVec 64 → Except RjError (MathResult 64) :=
  fun flags exec mode => match op with
    | .sin => trigEntryWave64 false true flags mode exec d a
    | .cos => trigEntryWave64 true true flags mode exec d a
    | op => unaryEntryWave64 (.rdna true) op.unaryOp flags mode exec d a

/-- A Wave32 FP32 entry of `cdna_unary.cpp`: gfx942 `sdwaMath` over the gfx11 entry (SDWA output
in the guest rounding for SIN, nearest otherwise), gfx1250 `inheritedMath` over the gfx12 entry,
gfx950 `gfx950Math` over the gfx11 entry. The legacy EXP/LOG encodings are the gfx942 EXP/LOG.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:99-368 @ e74d2436 -/
def cdnaEntry (target : CdnaTarget) (op : CdnaOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  match target with
  | .gfx942 =>
    sdwaMath (if op == .sin then .f32Mode else .f32Nearest)
      (fun flags mode => cdnaCallee op true d a flags exec mode) flags inst exec
  | .gfx1250 => inheritedMath (fun flags mode => cdnaCallee op false d a flags exec mode) flags inst
  | .gfx950 => gfx950Math op.gfx950Cfg (cdnaCallee op true d a) flags inst exec

/-- A Wave64 FP32 entry of `cdna_unary.cpp` (gfx942 and gfx950 only).
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_unary.cpp:99-368 @ e74d2436 -/
def cdnaEntryWave64 (target : CdnaTarget) (op : CdnaOp) (flags inst exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  match target with
  | .gfx950 => gfx950Math op.gfx950Cfg (cdnaCalleeWave64 op d a) flags inst exec
  | _ =>
    sdwaMath (if op == .sin then .f32Mode else .f32Nearest)
      (fun flags mode => cdnaCalleeWave64 op d a flags exec mode) flags inst exec

/-! ## FP16 (`cdna_half.cpp`) -/

/-- `inherited_half_math<AllowSdwa>`: as `inheritedMath`; with `allowSdwa` the legacy SDWA half
finalization wraps the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_half.cpp:16-37 @ e74d2436 -/
def inheritedHalfMath {n : Nat} (allowSdwa : Bool)
    (call : BitVec 64 → BitVec 64 → Except RjError (MathResult n)) (flags inst : BitVec 64)
    (exec : BitVec n) : Except RjError (MathResult n) := do
  let semantics := flags &&& semanticsMask
  if semantics != semCompatibility then validateSemantics flags
  if semantics == semStrict || semantics == semStrictWithFpStatus then throw .unsupportedSemantics
  if allowSdwa then withSdwaHalfFinalization (.ofFlags flags) exec inst (call flags)
  else call flags inst

/-- `gfx950_half_math`: behind the legacy SDWA half finalization, an effective OMOD (output
flushing outside IEEE mode) is rejected in strict semantics after a check call with EXEC 0 and
evaluated loose in best effort.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_half.cpp:39-63 @ e74d2436 -/
def gfx950HalfMath {n : Nat}
    (call : BitVec 64 → BitVec n → BitVec 64 → Except RjError (MathResult n)) (flags inst : BitVec 64) (exec : BitVec n) : Except RjError (MathResult n) :=
  let semantics := flags &&& semanticsMask
  let activeOmod := inst &&& aluOmodMask != 0 && flags &&& fpFlushOutputDenormals != 0 &&
    flags &&& fpIeeeMode == 0
  withSdwaHalfFinalization (.ofFlags flags) exec inst fun coreMode => do
    if activeOmod && semantics == semStrict then
      let _ ← call flags 0 coreMode
      throw .unsupportedSemantics
    let callFlags := if activeOmod && semantics == semBestEffort then
        (flags &&& ~~~semanticsMask) ||| semLoose
      else flags
    call callFlags exec coreMode

/-- The inherited public FP16 entry of an operation: the gfx11 (`rdna3`) or gfx12 Wave32 entry. -/
def cdnaHalfCallee (op : CdnaOp) (rdna3 : Bool) (d a : Vgpr 32) :
    BitVec 64 → BitVec 32 → BitVec 64 → Except RjError (MathResult 32) :=
  fun flags exec mode => match op with
    | .sin => halfTrigEntry false rdna3 flags mode exec d a
    | .cos => halfTrigEntry true rdna3 flags mode exec d a
    | op => halfUnaryEntry (.rdna rdna3) op.unaryOp flags mode exec d a

/-- The inherited public gfx11 FP16 Wave64 entry of an operation. -/
def cdnaHalfCalleeWave64 (op : CdnaOp) (d a : Vgpr 64) :
    BitVec 64 → BitVec 64 → BitVec 64 → Except RjError (MathResult 64) :=
  fun flags exec mode => match op with
    | .sin => halfTrigEntryWave64 false true flags mode exec d a
    | .cos => halfTrigEntryWave64 true true flags mode exec d a
    | op => halfUnaryEntryWave64 (.rdna true) op.unaryOp flags mode exec d a

/-- A Wave32 FP16 entry of `cdna_half.cpp`: gfx942 `inheritedHalfMath` with SDWA over the gfx11
entry, gfx1250 without SDWA over the gfx12 entry, gfx950 `gfx950HalfMath` over the gfx11 entry.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_half.cpp:67-308 @ e74d2436 -/
def cdnaHalfEntry (target : CdnaTarget) (op : CdnaOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  match target with
  | .gfx942 =>
    inheritedHalfMath true (fun flags mode => cdnaHalfCallee op true d a flags exec mode) flags inst
      exec
  | .gfx1250 =>
    inheritedHalfMath false (fun flags mode => cdnaHalfCallee op false d a flags exec mode) flags
      inst exec
  | .gfx950 => gfx950HalfMath (cdnaHalfCallee op true d a) flags inst exec

/-- A Wave64 FP16 entry of `cdna_half.cpp` (gfx942 and gfx950 only).
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_half.cpp:67-308 @ e74d2436 -/
def cdnaHalfEntryWave64 (target : CdnaTarget) (op : CdnaOp) (flags inst exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  match target with
  | .gfx950 => gfx950HalfMath (cdnaHalfCalleeWave64 op d a) flags inst exec
  | _ =>
    inheritedHalfMath true (fun flags mode => cdnaHalfCalleeWave64 op d a flags exec mode) flags
      inst exec

end RjArith.Amdgpu.Math
