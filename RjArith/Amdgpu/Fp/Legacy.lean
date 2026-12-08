-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary

/-!
# Legacy multiply and inherited FP32 status policies

The kernels of `src/fp/legacy_mul.cpp`, `src/fp/gfx1150_fp32.cpp` and `src/fp/gfx908_fp32.cpp`, at
CPU level 0.

- V_MUL_LEGACY_F32 (gfx942 rules, unsuffixed) and V_MUL_DX9_ZERO_F32 on gfx1250 (`legacyMulRun`):
  Compatibility resolves to loose, strict modes are unsupported; a zero (or flushed) operand gives
  `+0` even against an infinity or NaN; infinite and NaN operands use host `float` multiplication
  in the binary's operand order (`legacyHostMul`, G4 binary-observed);
  finite products round once in the guest mode; then output flushing, bitwise OMOD and CLAMP.
  The gfx950 V_MUL_LEGACY_F32 is the gfx11 V_MUL_DX9_ZERO_F32 entry behind the gfx950 prologue.
- gfx1150 ADD/SUB/SUBREV/MUL/FMA and gfx908 ADD/MUL (`compatRun`): the numerical result is the
  gfx11 entry (`binaryEntry`, `binaryPolicy`, `fmaEntry` with Compatibility resolved to strict); in
  Compatibility (gfx1150: only with DX10_CLAMP_OFF) the call also reports the inherited FMA
  classifier (`compatibilityFmaCauses`, `fp/compatibility_fma_status.h`) of an intermediate result
  without OMOD and CLAMP, and of the OMOD scaling step; gfx908 adds raw input-denormal causes and
  explicit output flushing (`gfx908IeeeCauses`).

The FP32 FMA Wave64 entry `rj_arith_v_fma_f32_w64` belongs to the FMA family; `fmaWave64Gfx11`
models it here for the gfx1150 FMA (flagged in the unit report).
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:1-198 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:1-285 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:1-208 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float

/-! ## Legacy multiply -/

/-- The host `float` product `a * b` of the legacy multiply's infinite or NaN operands, with the
operand order of the pinned binary at CPU level 0 (gap G4, binary-observed in
`librj_arith.a` `legacy_mul.cpp.o`, rule re-probed on every re-pin): GCC unswitches the lane loops
of `run<false>` and `run<true>` on `ALU_ABS_A`; the copy with ABS_A computes `mulss` with first
source `a`, the other with first source `b`. When both operands are NaN the first source's NaN
wins (`Host.mulF32`), so `b`'s quieted NaN is the result unless ABS_A is set.
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:27 @ e74d2436 -/
def legacyHostMul (mode : BitVec 64) (a b : BitVec 32) : BitVec 32 :=
  if mode &&& aluAbsA != 0 then Host.mulF32 a b else Host.mulF32 b a

/-- One lane of the legacy multiply (`legacy_mul_value`): modified, flushed operands; a zero
operand gives `+0`; an infinite or NaN operand uses host `float` multiplication
(`legacyHostMul`); finite products round once in the guest mode with gradual underflow; then
output flushing of a zero exponent field, bitwise OMOD (`scaleOmodF32Bits`) and CLAMP
(`fma_clamp_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:18-40 @ e74d2436 -/
def legacyMulValue (g : GuestFp) (mode : BitVec 64) (a b : BitVec 32) : BitVec 32 :=
  let a := aluInputBits a mode g.flushIn
  let b := aluInputBits b (mode >>> 1) g.flushIn
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let value : BitVec 32 :=
    if ma == 0 || mb == 0 then 0
    else if ma ≥ 0x7f800000 || mb ≥ 0x7f800000 then legacyHostMul mode a b
    else
      (round .f32 { mode := g.rounding }
        (Exact.mul (Format.f32.finiteValue a) (Format.f32.finiteValue b))).bits
  let value := if g.flushOut && value &&& 0x7f800000 == 0 then value &&& 0x80000000 else value
  let value := scaleOmodF32Bits value (omodField mode) g.rounding
  if mode &&& aluClamp != 0 then fmaClampF32 value g else value

/-- The core of the legacy-multiply `run<Older>` without its SDWA wrapper: Compatibility resolves
to loose; validation (ABS/NEG of A and B, OMOD, CLAMP; FMA guest controls, DX10_CLAMP_OFF when
`older`); strict modes are unsupported; DPP routing of A; the RDNA3 OMOD gate when `older`; an
empty EXEC changes nothing; then `legacyMulValue` per active lane.
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:44-101 @ e74d2436 -/
def legacyMulCore (older : Bool) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let flags := resolveCompatibility flags semLoose
  let check (mode : BitVec 64) : Except RjError Unit := do
    validate flags ((mode &&& 0xffffffff) &&&
        ~~~(aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB ||| aluOmodMask ||| aluClamp))
      (kFmaGuestFpFlags ||| if older then fpDx10ClampOff else 0)
    if semBestEffort < flags &&& semanticsMask then throw .unsupportedSemantics
  check mode
  Dpp.dispatch exec mode a fun mode exec a => do
    check mode
    let g := GuestFp.ofFlags flags
    let mode := if older then rdna3OutputModifiers g mode else mode
    if exec == 0 then return .unchanged d
    return ⟨Vgpr.mapExec exec d fun i => legacyMulValue g mode a[i] b[i], exec, 0⟩

/-- `run<Older>`: the older form (V_MUL_LEGACY_F32) defers SDWA output processing
(`withSdwaOutput`, F32 guest-mode scaling) after the RDNA3 OMOD gate; then `legacyMulCore`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:44-101 @ e74d2436 -/
def legacyMulRun (older : Bool) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  if older && mode &&& aluSdwa != 0 then
    let mode := rdna3OutputModifiers (.ofFlags flags) mode
    withSdwaOutput .f32Mode (.ofFlags flags) exec mode
      (fun core => legacyMulCore older flags exec core d a b) BinaryResult.mapD
  else legacyMulCore older flags exec mode d a b

/-- `wave64<Older>` (`Dpp.wave64Halves` over `legacyMulRun`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:103-124 @ e74d2436 -/
def legacyMulWave64 (older : Bool) (flags exec mode : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => legacyMulRun older flags exec mode (d.half h) (a.half h) (b.half h))
    BinaryResult.ofHalves

/-- The prologue of `run_gfx950`: requested strict semantics, resolution to strict, reserved
semantics, the entry's validation with strict semantics (`validation`), FP-status reporting
unsupported, and requested strict semantics with DPP unsupported. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:126-148 @ e74d2436 -/
def gfx950LegacyPrologue (flags inst : BitVec 64) (validation : BitVec 64 → Except RjError Unit) :
    Except RjError (BitVec 64) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  validation ((flags &&& ~~~semanticsMask) ||| semStrict)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if requestedMode2 && inst >>> 32 != 0 then throw .unsupportedSemantics
  return flags

/-- gfx950 V_MUL_LEGACY_F32, Wave32: `gfx950LegacyPrologue`, then the gfx11 V_MUL_DX9_ZERO_F32
entry (`binaryEntry .mulDx9Zero .gfx11`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:166-173 @ e74d2436 -/
def mulLegacyGfx950 (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let flags ← gfx950LegacyPrologue flags inst fun check => do
    let _ ← binaryEntry .mulDx9Zero .gfx11 false check inst 0 d a b
  binaryEntry .mulDx9Zero .gfx11 false flags inst exec d a b

/-- gfx950 V_MUL_LEGACY_F32, Wave64: `gfx950LegacyPrologue`, then the gfx11 Wave64
V_MUL_DX9_ZERO_F32 entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/legacy_mul.cpp:175-182 @ e74d2436 -/
def mulLegacyGfx950Wave64 (flags inst exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags ← gfx950LegacyPrologue flags inst fun check => do
    let _ ← binaryEntryWave64 .mulDx9Zero .gfx11 false check inst 0 d a b
  binaryEntryWave64 .mulDx9Zero .gfx11 false flags inst exec d a b

/-! ## Inherited FMA classifier -/

/-- Rocjitsu's after-rounding result classifier (`compatibility_result_causes<false>`): nothing when
the round-to-odd FP64 intermediate `exact` equals the FP32 result; otherwise INEXACT with OVERFLOW
past the guest rounding's threshold (nearest: `2^128 - 2^103`; outward: above `2^128 - 2^104`;
else `2^128`), or UNDERFLOW for a result below the smallest normal.
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_fma_status.h:37-57 @ e74d2436 -/
def compatibilityResultCauses (rm : RoundingMode) (exact : Exact) (result : BitVec 32) :
    BitVec 32 :=
  let rmag := result &&& 0x7fffffff
  if rmag < 0x7f800000 && exact.cmp (Format.f32.finiteValue result) == .eq then 0
  else
    let overflow :=
      if rm == .nearestEven then exact.cmpAbs ⟨false, 2 ^ 25 - 1, 103⟩ != .lt
      else if rm.awayFromZero exact.neg then exact.cmpAbs ⟨false, 2 ^ 24 - 1, 104⟩ == .gt
      else exact.cmpAbs (.pow2 128) != .lt
    exceptionInexact |||
      if overflow then exceptionOverflow else if rmag < 0x800000 then exceptionUnderflow else 0

/-- The inherited FP32 FMA classifier (`compatibility_fma_causes<false>`): input flushing, input
causes (`binaryInputCausesF32`), INVALID for `0 × ∞` and for an infinite product against an
opposite infinite C (NaN operands excluded); for finite operands the round-to-odd FP64 sum (the
host-double TwoSum with its sticky nudge) classified against `result`
(`compatibilityResultCauses`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_fma_status.h:59-103 @ e74d2436 -/
def compatibilityFmaCauses (g : GuestFp) (a b c result : BitVec 32) : BitVec 32 :=
  let flush (x : BitVec 32) : BitVec 32 :=
    if g.flushIn && x &&& 0x7fffffff < 0x800000 then x &&& 0x80000000 else x
  let a := flush a
  let b := flush b
  let c := flush c
  let causes := binaryInputCausesF32 a g ||| binaryInputCausesF32 b g ||| binaryInputCausesF32 c g
  let x := a &&& 0x7fffffff
  let y := b &&& 0x7fffffff
  let z := c &&& 0x7fffffff
  let inf : BitVec 32 := 0x7f800000
  let invalid := (x == 0 && y == inf) || (x == inf && y == 0) ||
    ((x == inf || y == inf) && x ≤ inf && y ≤ inf && z == inf &&
      (a ^^^ b ^^^ c) &&& 0x80000000 != 0)
  let causes := causes ||| if invalid then exceptionInvalid else 0
  if x < inf && y < inf && z < inf then
    let exact := Exact.roundOdd 53 (Exact.fma .nearestEven (Format.f32.finiteValue a)
      (Format.f32.finiteValue b) (Format.f32.finiteValue c))
    causes ||| compatibilityResultCauses g.rounding exact result
  else causes

/-- The OMOD factor as FP32 bits: ×2, ×4 or ×0.5. -/
def omodScaleF32 (omod : Nat) : BitVec 32 :=
  if omod = 1 then 0x40000000 else if omod = 2 then 0x40800000 else 0x3f000000

/-! ## gfx1150 and gfx908 -/

/-- The operations of the gfx1150 and gfx908 FP32 entries. -/
inductive CompatOp where
  | add
  | sub
  | subrev
  | mul
  | fma
  deriving DecidableEq, Repr

/-- The inherited targets: gfx1150 (`gfx1150_fp32.cpp`) and gfx908 (`gfx908_fp32.cpp`). -/
inductive CompatTarget where
  | gfx1150
  | gfx908
  deriving DecidableEq, Repr

/-- Whether the call reports inherited causes: Compatibility, on gfx1150 only with
DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:64-68 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:103-103 @ e74d2436 -/
def CompatTarget.reporting (t : CompatTarget) (flags : BitVec 64) : Bool :=
  flags &&& semanticsMask == semCompatibility &&
    (t == .gfx908 || flags &&& fpDx10ClampOff != 0)

namespace Legacy

/-- The lanes a Wave32 call with DPP routing of A writes after a successful run: EXEC without
DPP; nothing for a zero DPP16 row or bank mask; else the routed EXEC (`Dpp.route`). -/
def dppWritten (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) : BitVec 32 :=
  if inst >>> 32 == 0 then exec
  else if inst &&& dpp16 != 0 && (inst &&& dppRowMask == 0 || inst &&& dppBankMask == 0) then 0
  else (Dpp.route exec inst a).2

end Legacy

/-- `rj_arith_v_fma_f32_w64` (`fma_wave64<true, false>`): Compatibility resolves to strict, then
`fmaWithDpp` (gfx11) validates on EXEC 0 and runs each half with its DPP16 rows. Defined here for
the gfx1150 FMA; the FMA family owns the public entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:258-283 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:445-450 @ e74d2436 -/
def fmaWave64Gfx11 (flags exec inst : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  let flags := resolveCompatibility flags semStrict
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => do
      let r ← fmaWithDpp .gfx11 false flags exec inst (d.half h) (a.half h) (b.half h) (c.half h)
      return ⟨r, Legacy.dppWritten exec inst (a.half h), 0⟩)
    BinaryResult.ofHalves

/-- The numerical model of one Wave32 (`numeric<Op, 32>`): the gfx11 entries
`rj_arith_v_{add,sub,subrev}_f32_w32` (`binaryEntry`, SDWA output), `rj_arith_v_mul_f32_w32`
(`binaryPolicy`) and `rj_arith_v_fma_f32_w32` (`fmaEntry`), called without a status word.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:25-62 @ e74d2436 -/
def compatNumeric32 (op : CompatOp) (flags : BitVec 64) (exec : BitVec 32) (mods : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let r ← match op with
    | .add => binaryEntry .add .gfx11 true flags mods exec d a b
    | .sub => binaryEntry .sub .gfx11 true flags mods exec d a b
    | .subrev => binaryEntry .subrev .gfx11 true flags mods exec d a b
    | .mul => binaryPolicy .mul .gfx11 flags exec mods d a b
    | .fma => do
      let r ← fmaEntry .gfx11 flags exec mods d a b c
      pure ⟨r, Legacy.dppWritten exec mods a, 0⟩
  return { r with causes := 0 }

/-- The numerical model of one Wave64 (`numeric<Op, 64>`): the gfx11 Wave64 entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:25-62 @ e74d2436 -/
def compatNumeric64 (op : CompatOp) (flags exec mods : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let r ← match op with
    | .add => binaryEntryWave64 .add .gfx11 true flags mods exec d a b
    | .sub => binaryEntryWave64 .sub .gfx11 true flags mods exec d a b
    | .subrev => binaryEntryWave64 .subrev .gfx11 true flags mods exec d a b
    | .mul => binaryPolicyWave64 .mul .gfx11 flags exec mods d a b
    | .fma => fmaWave64Gfx11 flags exec mods d a b c
  return { r with causes := 0 }

/-- gfx1150 causes of the active lanes (`causes<Op>`): the modified (unflushed) operands as an FMA
triple (ADD `a * 1 + b`, SUB `a * 1 - b`, SUBREV `-a * 1 + b`, MUL `a * b ± 0`) against the
intermediate result, then with OMOD the scaling step `result * scale + ±0` evaluated by
`fmaInstructionValue` with output flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:70-105 @ e74d2436 -/
def gfx1150Causes (op : CompatOp) (g : GuestFp) (exec : BitVec 32) (mods : BitVec 64)
    (a b c results : Vgpr 32) : BitVec 32 :=
  let omod := omodField mods
  (List.finRange 32).foldl (init := 0) fun status (i : Fin 32) =>
    if !exec.getLsbD i.val then status
    else
      let x := aluInputBits a[i] mods
      let y := aluInputBits b[i] (mods >>> 1)
      let (x, y, z) : BitVec 32 × BitVec 32 × BitVec 32 :=
        match op with
        | .fma => (x, y, aluInputBits c[i] (mods >>> 2))
        | .mul => (x, y, (x ^^^ y) &&& 0x80000000)
        | .add => (x, 0x3f800000, y)
        | .sub => (x, 0x3f800000, y ^^^ 0x80000000)
        | .subrev => (x ^^^ 0x80000000, 0x3f800000, y)
      let r := results[i]
      let status := status ||| compatibilityFmaCauses g x y z r
      if omod = 0 then status
      else
        let scale := omodScaleF32 omod
        let zero := r &&& 0x80000000
        let scaled := fmaInstructionValue r scale zero { g with flushOut := true } 0 .gfx11 false
        status ||| compatibilityFmaCauses g r scale zero scaled

/-- gfx908 IEEE classification of one operation (`ieee_causes`): `compatibilityFmaCauses`; an
inexact result at the smallest normal that flushes when rounded with output flushing is also
UNDERFLOW; with output flushing a subnormal result is UNDERFLOW and INEXACT and becomes the zero of
its sign. Returns the causes and the (flushed) result.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:37-57 @ e74d2436 -/
def gfx908IeeeCauses (g : GuestFp) (a b c result : BitVec 32) : BitVec 32 × BitVec 32 :=
  let causes := compatibilityFmaCauses g a b c result
  let magnitude := result &&& 0x7fffffff
  let causes :=
    if causes &&& exceptionInexact != 0 && magnitude == 0x00800000 then
      let exact := Exact.fma g.rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
        (Format.f32.finiteValue c)
      let opts : RoundOpts :=
        { mode := g.rounding, tininess := .unboundedExponent, flushOutput := true }
      if (round .f32 opts exact).bits &&& 0x7fffffff == 0 then causes ||| exceptionUnderflow
      else causes
    else causes
  if g.flushOut && magnitude != 0 && magnitude < 0x00800000 then
    (causes ||| exceptionUnderflow ||| exceptionInexact, result &&& 0x80000000)
  else (causes, result)

/-- gfx908 causes of the active lanes (`causes<Multiply>`): INPUT_DENORM for raw subnormal
operands; the modified, flushed operands as ADD `a * 1 + b` or MUL `a * b ± 0` against the IEEE
intermediate (`gfx908IeeeCauses`); then with OMOD the scaling step of the flushed result
(`fmaValueF32` without output flushing).
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:59-87 @ e74d2436 -/
def gfx908Causes (multiply : Bool) (g : GuestFp) (exec : BitVec 32) (mods : BitVec 64)
    (a b results : Vgpr 32) : BitVec 32 :=
  let omod := omodField mods
  (List.finRange 32).foldl (init := 0) fun status (i : Fin 32) =>
    if !exec.getLsbD i.val then status
    else
      let rawA := a[i] &&& 0x7fffffff
      let rawB := b[i] &&& 0x7fffffff
      let status := status |||
        if (rawA != 0 && rawA < 0x00800000) || (rawB != 0 && rawB < 0x00800000) then
          exceptionInputDenorm
        else 0
      let x := aluInputBits a[i] mods g.flushIn
      let y := aluInputBits b[i] (mods >>> 1) g.flushIn
      let (causes, result) := gfx908IeeeCauses g x (if multiply then y else 0x3f800000)
        (if multiply then (x ^^^ y) &&& 0x80000000 else y) results[i]
      let status := status ||| causes
      if omod = 0 then status
      else
        let scale := omodScaleF32 omod
        let zero := result &&& 0x80000000
        let scaled := fmaValueF32 result scale zero { g with flushOut := false } .gfx11
        status ||| (gfx908IeeeCauses g result scale zero scaled).1

/-- `run32<Op>` of gfx1150 and gfx908: DPP routing of A; Compatibility resolves to strict for the
numerical model; outside the reporting policy, the gfx11 entry. When reporting: the entry
validates on EXEC 0; an empty EXEC changes nothing; the RDNA3 OMOD gate; the intermediate result
without OMOD and CLAMP (gfx1150: output flushing forced by OMOD; gfx908: without output
flushing) is classified (`gfx1150Causes`, `gfx908Causes`); then the gfx11 entry writes D and the
causes are reported.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:107-154 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:89-135 @ e74d2436 -/
def compatRun (t : CompatTarget) (op : CompatOp) (flags : BitVec 64) (exec : BitVec 32)
    (mods : BitVec 64) (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) :=
  Dpp.dispatch exec mods a fun mods exec a => do
    let numericFlags := resolveCompatibility flags semStrict
    if !t.reporting flags then return (← compatNumeric32 op numericFlags exec mods d a b c)
    let _ ← compatNumeric32 op numericFlags 0 mods d a b c
    if exec == 0 then return .unchanged d
    let g := GuestFp.ofFlags numericFlags
    let mods := rdna3OutputModifiers g mods
    let intermediateFlags :=
      match t with
      | .gfx1150 => numericFlags ||| if mods &&& aluOmodMask != 0 then fpFlushOutputDenormals else 0
      | .gfx908 => numericFlags &&& ~~~fpFlushOutputDenormals
    let intermediate ← compatNumeric32 op intermediateFlags exec
      (mods &&& ~~~(aluOmodMask ||| aluClamp)) (Vector.replicate 32 0) a b c
    let status :=
      match t with
      | .gfx1150 => gfx1150Causes op g exec mods a b c intermediate.d
      | .gfx908 => gfx908Causes (op == .mul) g exec mods a b intermediate.d
    let r ← compatNumeric32 op numericFlags exec mods d a b c
    return ⟨r.d, r.written, status⟩

/-- `run64<Op>` of gfx1150 and gfx908: outside the reporting policy, the gfx11 Wave64 entry;
when reporting, `compatRun` validates on EXEC 0 with the full controls, an empty EXEC changes
nothing, and each half with a nonempty EXEC runs `compatRun` with its DPP16 rows; D and the ORed
causes are published together.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:156-199 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx908_fp32.cpp:137-176 @ e74d2436 -/
def compatRunWave64 (t : CompatTarget) (op : CompatOp) (flags exec mods : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let numericFlags := resolveCompatibility flags semStrict
  if !t.reporting flags then return (← compatNumeric64 op numericFlags exec mods d a b c)
  let _ ← compatRun t op flags 0 mods (d.half 0) (a.half 0) (b.half 0) (c.half 0)
  if exec == 0 then return .unchanged d
  let half (h : Nat) : Except RjError (BinaryResult 32) :=
    if execHalf exec h == 0 then pure (.unchanged (d.half h))
    else compatRun t op flags (execHalf exec h) (Dpp.halfWaveFlags mods h) (d.half h) (a.half h)
      (b.half h) (c.half h)
  let lo ← half 0
  let hi ← half 1
  return BinaryResult.ofHalves lo hi

/-! ## Examples -/

/-- Legacy multiply: a zero beats infinity and NaN; finite products round in the guest mode;
infinite products; two NaNs give `b`'s, quieted, unless ABS_A (the binary's operand order);
output flushing; OMOD; CLAMP. -/
theorem legacyMulValue_examples :
    legacyMulValue (.ofFlags 0) 0 0x00000000 0x7f800000 = 0 ∧
    legacyMulValue (.ofFlags 0) 0 0x80000000 0x7fc00000 = 0 ∧
    legacyMulValue (.ofFlags 0) 0 0x3fc00000 0x40000000 = 0x40400000 ∧
    legacyMulValue (.ofFlags 0) 0 0x3f800001 0x3f800001 = 0x3f800002 ∧
    legacyMulValue (.ofFlags fpRoundUp) 0 0x3f800001 0x3f800001 = 0x3f800003 ∧
    legacyMulValue (.ofFlags 0) 0 0xbf800000 0x7f800000 = 0xff800000 ∧
    legacyMulValue (.ofFlags 0) 0 0xffc00000 0x7fbfffff = 0x7fffffff ∧
    legacyMulValue (.ofFlags 0) aluAbsA 0xffc00000 0x7fbfffff = 0x7fc00000 ∧
    legacyMulValue (.ofFlags 0) 0 0x3f800000 0x7fa5a5a5 = 0x7fe5a5a5 ∧
    legacyMulValue (.ofFlags fpFlushOutputDenormals) 0 0x00800000 0x3f000000 = 0 ∧
    legacyMulValue (.ofFlags 0) 0 0x00800000 0x3f000000 = 0x00400000 ∧
    legacyMulValue (.ofFlags 0) aluOmod2 0x3f800000 0x3f800000 = 0x40000000 ∧
    legacyMulValue (.ofFlags 0) aluClamp 0x40000000 0x40000000 = 0x3f800000 := by
  decide +kernel

/-- Inherited FMA causes: exact results, inexact, overflow per rounding, underflow, input
denormals (suppressed by flushing), signaling NaNs, `0 × ∞`, `∞ − ∞`. -/
theorem compatibilityFmaCauses_examples :
    compatibilityFmaCauses (.ofFlags 0) 0x3f800000 0x3f800000 0x3f800000 0x40000000 = 0 ∧
    compatibilityFmaCauses (.ofFlags 0) 0x3f800001 0x3f800001 0 0x3f800002 = exceptionInexact ∧
    compatibilityFmaCauses (.ofFlags 0) 0x7f7fffff 0x40000000 0 0x7f800000 =
      exceptionInexact ||| exceptionOverflow ∧
    compatibilityFmaCauses (.ofFlags fpRoundZero) 0x7f7fffff 0x3f800000 0x73000000 0x7f7fffff =
      exceptionInexact ∧
    compatibilityFmaCauses (.ofFlags 0) 0x00800001 0x3f000000 0 0x00400000 =
      exceptionInexact ||| exceptionUnderflow ∧
    compatibilityFmaCauses (.ofFlags 0) 0x00000001 0x3f800000 0 0x00000001 = exceptionInputDenorm ∧
    compatibilityFmaCauses (.ofFlags fpFlushInputDenormals) 0x00000001 0x3f800000 0 0 = 0 ∧
    compatibilityFmaCauses (.ofFlags 0) 0x7f800001 0x3f800000 0 0x7fc00001 = exceptionInvalid ∧
    compatibilityFmaCauses (.ofFlags 0) 0 0x7f800000 0 0xffc00000 = exceptionInvalid ∧
    compatibilityFmaCauses (.ofFlags 0) 0x7f800000 0x3f800000 0xff800000 0xffc00000 =
      exceptionInvalid := by
  decide +kernel

/-- gfx908: an inexact result rounded up to the smallest normal flushes under output flushing
(UNDERFLOW); explicit output flushing of a subnormal result. -/
theorem gfx908IeeeCauses_examples :
    gfx908IeeeCauses (.ofFlags 0) 0x3f7fffff 0x00800000 0 0x00800000 =
      (exceptionInexact ||| exceptionUnderflow, 0x00800000) ∧
    gfx908IeeeCauses (.ofFlags 0) 0x00800000 0x3f000000 0 0x00400000 = (0, 0x00400000) ∧
    gfx908IeeeCauses (.ofFlags fpFlushOutputDenormals) 0x00800000 0x3f000000 0 0x00400000 =
      (exceptionUnderflow ||| exceptionInexact, 0) := by
  decide +kernel

end RjArith.Amdgpu.Fp
