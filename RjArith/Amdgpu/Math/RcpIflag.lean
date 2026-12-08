-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Unary

/-!
# RCP_IFLAG (FP32)

The kernels of `src/math/rcp_iflag.cpp` at CPU level 0: `V_RCP_IFLAG_F32` for gfx11 (`rdna3`),
gfx12, gfx942 and gfx1250 (the inherited CDNA policy, `cdna`) and gfx950 (`gfx950`), Wave32 and
Wave64. The exact path is the inherited RCP model (`unaryExactValue .rcp`) plus the INT_DIV0
cause of zero inputs in FP-status semantics; the loose path is host `1.0f / x` with flushing,
host OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:1-386 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-- The template parameters of `rcp_iflag<Rdna3, Cdna, Gfx950>`. -/
structure RcpIflagCfg where
  rdna3 : Bool
  cdna : Bool := false
  gfx950 : Bool := false
  deriving DecidableEq, Repr

/-- One lane of the loose loop: input zero/subnormal test before ABS and NEG; a tiny input keeps
only its sign; host `1.0f / x`; a zero-exponent result keeps only its sign; OMOD (zero results
`+0`) as a host multiply; CLAMP (unless DX10_CLAMP_OFF keeps a NaN) with `!(v > 0) → 0`; a final
zero-exponent flush.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:133-169 @ e74d2436 -/
def rcpIflagLooseLane (g : GuestFp) (mode : BitVec 64) (raw : BitVec 32) : BitVec 32 :=
  let omod := omodField mode
  let tiny := raw &&& 0x7f800000 == 0
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  let raw := if mode &&& aluNegA != 0 then raw ^^^ 0x80000000 else raw
  let raw := if tiny then raw &&& 0x80000000 else raw
  let bits := Host.div .f32 0x3f800000 raw
  let bits := if bits &&& 0x7f800000 == 0 then bits &&& 0x80000000 else bits
  let bits :=
    if omod ≠ 0 then
      let bits := if Host.eq .f32 bits 0 then 0 else bits
      Host.mulF32 bits (if omod = 1 then 0x40000000 else if omod = 2 then 0x40800000
        else 0x3f000000)
    else bits
  let bits :=
    if mode &&& aluClamp != 0 &&
        !(g.dx10ClampOff && bits &&& 0x7fffffff > 0x7f800000) then
      if !Host.gt .f32 bits 0 then 0
      else if Host.gt .f32 bits 0x3f800000 then 0x3f800000
      else bits
    else bits
  if bits &&& 0x7f800000 == 0 then bits &&& 0x80000000 else bits

/-- The lanes of `rcp_iflag` after validation and DPP routing (`mode` without DPP bits): in exact
semantics the inherited RCP model (NaN quieting per target) and, in FP-status semantics (gfx12
only without CLAMP), INT_DIV0 when an active input is a signed zero (gfx12: has a zero exponent);
otherwise `rcpIflagLooseLane`. Raw `flags` give the semantics mode; the guest controls come from
`g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:64-175 @ e74d2436 -/
def rcpIflagLanes (cfg : RcpIflagCfg) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (mode : BitVec 64) (d a : Vgpr 32) : MathResult 32 :=
  if isExact flags then
    let zeroMask : BitVec 32 := if cfg.rdna3 || cfg.cdna then 0x7fffffff else 0x7f800000
    let generated : BitVec 32 :=
      if reportsFpStatus flags && (cfg.rdna3 || cfg.cdna || mode &&& aluClamp == 0) &&
          (List.finRange 32).any (fun i => exec[i.val] && a[i] &&& zeroMask == 0) then
        exceptionIntDiv0
      else 0
    let rdna3Nan := cfg.rdna3 && (!cfg.cdna || cfg.gfx950)
    ⟨Vgpr.mapExec exec d fun i => unaryExactValue .rcp rdna3Nan g mode a[i], exec, generated⟩
  else ⟨Vgpr.mapExec exec d fun i => rcpIflagLooseLane g mode a[i], exec, 0⟩

/-- `rcp_iflag<Rdna3, Cdna, Gfx950>` on one Wave32: DPP bits without a valid DPP form are
invalid; validation of the low 32 control bits (A modifiers, OMOD, CLAMP; flushing, IEEE, and
DX10_CLAMP_OFF on gfx11 rules); the gfx11 OMOD gate (IEEE mode, or CDNA without output flushing);
an empty EXEC changes nothing; DPP8/DPP16 route A (DPP16 also masks EXEC) and the routed call
repeats the same validation, so an empty routed EXEC changes nothing; then `rcpIflagLanes`.
Raw `flags` serve validation and the semantics mode; the guest controls come from `g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:25-63 @ e74d2436 -/
def rcpIflag (cfg : RcpIflagCfg) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (mode : BitVec 64) (d a : Vgpr 32) : Except RjError (MathResult 32) := do
  if mode >>> 32 != 0 && (mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode) then
    throw .invalidFlags
  let known := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp
  validate flags (mode &&& 0xffffffff &&& ~~~known)
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
      if cfg.rdna3 then fpDx10ClampOff else 0)
  let mode :=
    if cfg.rdna3 && (g.ieee || (cfg.cdna && !g.flushOut)) then mode &&& ~~~aluOmodMask else mode
  if exec == 0 then return .unchanged d
  if mode >>> 32 != 0 then
    let (a, exec) := Dpp.route exec mode a
    if exec == 0 then return .unchanged d
    return rcpIflagLanes cfg flags g exec (mode &&& 0xffffffff) d a
  return rcpIflagLanes cfg flags g exec mode d a

/-- `rcp_iflag_wave64<Rdna3, Cdna, Gfx950>`: validate with EXEC 0, keep D for an empty EXEC,
then each half with its own DPP16 rows; causes are ORed.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:178-219 @ e74d2436 -/
def rcpIflagWave64 (cfg : RcpIflagCfg) (flags : BitVec 64) (g : GuestFp) (exec mode : BitVec 64)
    (d a : Vgpr 64) : Except RjError (MathResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => rcpIflag cfg flags g exec mode (d.half h) (a.half h)) MathResult.ofHalves

/-- The prologue of the gfx11 and gfx12 entries: Compatibility resolves to strict with FP status,
reserved semantics rejected, then `run flags g` with the guest controls decoded once.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:292-344 @ e74d2436 -/
def rcpIflagRdna {α : Type} (flags : BitVec 64) (run : BitVec 64 → GuestFp → Except RjError α) :
    Except RjError α := do
  let flags := resolveCompatibility flags semStrictWithFpStatus
  validateSemantics flags
  run flags (.ofFlags flags)

/-- `cdna_rcp_iflag<Gfx1250>`: strict semantics rejected, Compatibility resolves to strict with
FP status, reserved semantics rejected, then `run flags g` with the CDNA rules (gfx11 OMOD gate
and DX10_CLAMP_OFF except on gfx1250); `g` are the caller's decoded guest controls (resolving the
semantics does not change them).
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:221-241 @ e74d2436 -/
def cdnaRcpIflag {α : Type} (flags : BitVec 64) (g : GuestFp)
    (run : BitVec 64 → GuestFp → Except RjError α) : Except RjError α := do
  let semantics := flags &&& semanticsMask
  if semantics == semStrict || semantics == semStrictWithFpStatus then throw .unsupportedSemantics
  let flags := resolveCompatibility flags semStrictWithFpStatus
  validateSemantics flags
  run flags g

/-- `rj_arith_v_rcp_iflag_f32_w{32,64}_gfx942`: SDWA forms round to nearest even and get the FP32
guest-mode SDWA output pass around `cdnaRcpIflag`; the guest controls are decoded once here.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:346-366 @ e74d2436 -/
def rcpIflagGfx942 {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (run : BitVec 64 → GuestFp → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) :=
  let g := GuestFp.ofFlags flags
  let core := sdwaFixedRoundFlags flags inst
  withSdwaOutput .f32Mode g exec inst
    (fun coreMode => cdnaRcpIflag core (sdwaFixedRoundG g inst) fun flags g => run flags g coreMode)
    MathResult.mapD

/-- `gfx950_rcp_iflag`: SDWA forms round to nearest even; Compatibility resolves to strict with FP
status; behind the FP32 guest-mode SDWA output pass, explicit FP-status semantics are rejected
after a strict check call with EXEC 0, and an effective OMOD (output flushing outside IEEE mode)
is rejected in strict semantics (after the check) and evaluated loose in best effort; `run`
evaluates with the gfx950 rules. The guest controls are decoded once here.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:243-288 @ e74d2436 -/
def gfx950RcpIflag {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (run : BitVec 64 → GuestFp → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) := do
  let g := GuestFp.ofFlags flags
  let core := sdwaFixedRoundFlags flags inst
  let coreG := sdwaFixedRoundG g inst
  let semantics := core &&& semanticsMask
  let resolved := resolveCompatibility core semStrictWithFpStatus
  validateSemantics resolved
  let activeOmod := inst &&& aluOmodMask != 0 && g.flushOut && !g.ieee
  let cfg : RcpIflagCfg := { rdna3 := true, cdna := true, gfx950 := true }
  let zero : Vgpr 32 := Vector.replicate 32 0
  withSdwaOutput .f32Mode g exec inst (fun coreMode => do
    let checkFlags := (core &&& ~~~semanticsMask) ||| semStrict
    if semantics == semStrictWithFpStatus then
      let _ ← rcpIflag cfg checkFlags coreG 0 coreMode zero zero
      throw .unsupportedFpStatus
    if activeOmod && semantics == semStrict then
      let _ ← rcpIflag cfg checkFlags coreG 0 coreMode zero zero
      throw .unsupportedSemantics
    let callFlags := if activeOmod && semantics == semBestEffort then
        (core &&& ~~~semanticsMask) ||| semLoose
      else resolved
    run callFlags coreG coreMode) MathResult.mapD

/-- The targets of `rcp_iflag.cpp` by entry prologue. -/
inductive RcpIflagEntry where
  /-- Unsuffixed (gfx11 rules) or `_gfx12`. -/
  | rdna (rdna3 : Bool)
  | gfx942
  | gfx1250
  | gfx950
  deriving DecidableEq, Repr

/-- The prologue of an entry and its evaluation by `run cfg flags g mode` (`rcpIflag` on Wave32,
`rcpIflagWave64` on Wave64); the prologue decodes the guest controls `g` once.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:292-386 @ e74d2436 -/
def rcpIflagEntryCore {n : Nat} (entry : RcpIflagEntry) (flags inst : BitVec 64) (exec : BitVec n)
    (run : RcpIflagCfg → BitVec 64 → GuestFp → BitVec 64 → Except RjError (MathResult n)) :
    Except RjError (MathResult n) :=
  match entry with
  | .rdna rdna3 => rcpIflagRdna flags fun flags g => run { rdna3 } flags g inst
  | .gfx942 => rcpIflagGfx942 flags inst exec (run { rdna3 := true, cdna := true })
  | .gfx1250 =>
    cdnaRcpIflag flags (.ofFlags flags) fun flags g =>
      run { rdna3 := false, cdna := true } flags g inst
  | .gfx950 => gfx950RcpIflag flags inst exec (run { rdna3 := true, cdna := true, gfx950 := true })

/-- A Wave32 RCP_IFLAG entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:292-386 @ e74d2436 -/
def rcpIflagEntry (entry : RcpIflagEntry) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (MathResult 32) :=
  rcpIflagEntryCore entry flags inst exec fun cfg flags g mode =>
    rcpIflag cfg flags g exec mode d a

/-- A Wave64 RCP_IFLAG entry point.
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_iflag.cpp:292-386 @ e74d2436 -/
def rcpIflagEntryWave64 (entry : RcpIflagEntry) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (MathResult 64) :=
  rcpIflagEntryCore entry flags inst exec fun cfg flags g mode =>
    rcpIflagWave64 cfg flags g exec mode d a

/-! ## Checks -/

-- Loose lanes: a zero or tiny input gives an infinity of its sign; CLAMP makes a NaN +0; OMOD
-- halving scales the host quotient. In FP-status semantics a zero input reports INT_DIV0: gfx12
-- only without CLAMP, gfx11 also with it.
example : rcpIflagLooseLane (.ofFlags 0) 0 0 = 0x7f800000 := by decide +kernel
example : rcpIflagLooseLane (.ofFlags 0) 0 0x80000001 = 0xff800000 := by decide +kernel
example : rcpIflagLooseLane (.ofFlags 0) aluClamp 0xffc00000 = 0 := by decide +kernel
example : rcpIflagLooseLane (.ofFlags 0) aluOmodHalf 0x40000000 = 0x3e800000 := by decide +kernel
example : (rcpIflagEntry (.rdna false) semStrictWithFpStatus 0 1 (Vector.replicate 32 0)
    (Vector.replicate 32 0)).toOption.map (·.causes) = some exceptionIntDiv0 := by decide +kernel
example : (rcpIflagEntry (.rdna false) semStrictWithFpStatus aluClamp 1 (Vector.replicate 32 0)
    (Vector.replicate 32 0)).toOption.map (·.causes) = some 0 := by decide +kernel
example : (rcpIflagEntry (.rdna true) semStrictWithFpStatus aluClamp 1 (Vector.replicate 32 0)
    (Vector.replicate 32 0)).toOption.map (·.causes) = some exceptionIntDiv0 := by decide +kernel

end RjArith.Amdgpu.Math
