-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fma

/-!
# FP32 FMA entry family and separately rounded MAD

The entry templates of `src/fp/fma.cpp` around the shared FMA model of
`RjArith.Amdgpu.Fp.Fma` (`fmaWithDpp`, reused as is): FMA, FMA_DX9_ZERO, FMAC (C is the
destination), FMAC_DX9_ZERO, the literal forms FMAMK (`A * K + B`) and FMAAK (`A * B + K`), and
the Wave64 templates `fma_wave64` and `literal_fma_wave64`.

Separately rounded MAD (`src/fp/separately_rounded_mad.cpp`): the product is rounded and flushed
before C is added. At the CPU baseline with round-to-nearest-even (`flags` CPU level and ROUND
both 0) upstream computes it with host `float` `*` and `+` in every semantics mode, so the
host NaN rule of `RjArith.Float.Host` reaches bit-exact outputs (gap G4); otherwise both steps run
through the gfx12 FP32 FMA entry. The gfx1010 entries run both steps through the RDNA3 FMA entry
in exact modes.

`dppWritten` computes the lanes an FMA call writes, for NaN freedom of loose calls.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:131-574 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:1-289 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.FmaFamily
open RjArith.Float

/-! ## Written lanes -/

/-- The lanes a Wave32 instruction whose source A accepts DPP writes: EXEC without DPP; with DPP
(`Dpp.dispatch`), nothing for an empty EXEC or a zero DPP16 row or bank mask, else the routed
EXEC (DPP16 drops lanes whose source row is masked or out of range without BOUND_CTRL). Invalid
controls write nothing.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.h:62-91 @ e74d2436 -/
def dppWritten (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) : BitVec 32 :=
  match Dpp.dispatch exec inst a (fun _ e _ => (.ok e : Except RjError (BitVec 32))) with
  | .ok e => e
  | .error _ => 0

/-- `dppWritten` for Wave64: nothing for an empty EXEC, else the halves with
`Dpp.halfWaveFlags` (high half in the upper 32 bits).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:258-281 @ e74d2436 -/
def dppWrittenWave64 (exec : BitVec 64) (inst : BitVec 64) (a : Vgpr 64) : BitVec 64 :=
  if exec == 0 then 0
  else dppWritten (execHalf exec 1) (Dpp.halfWaveFlags inst 1) (a.half 1) ++
    dppWritten (execHalf exec 0) (Dpp.halfWaveFlags inst 0) (a.half 0)

/-! ## FMA entry templates (`fma.cpp`) -/

/-- `fma_wave64<Rdna3, Dx9Zero>`: validate the full controls on one Wave32 with EXEC 0, keep D for
an empty EXEC, then `fmaWithDpp` on each half with `dpp_half_wave_instruction_flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:258-281 @ e74d2436 -/
def fmaWave64 (t : Fp32Target) (dx9 : Bool) (flags exec inst : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec inst d
    (fun h mode e => fmaWithDpp t dx9 flags e mode (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The DX9 FMA entries (`rj_arith_v_fma_dx9_zero_f32_w32{,_gfx12}`): resolve Compatibility to
strict, then `fmaWithDpp` with the DX9 zero-product rule (FP-status reporting is not rejected).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:320-328 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:478-485 @ e74d2436 -/
def fmaDx9Entry (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  fmaWithDpp t true (resolveCompatibility flags semStrict) exec inst d a b c

/-- Wave64 FMA entries (`rj_arith_v_fma{,_dx9_zero}_f32_w64{,_gfx12}`): resolve Compatibility to
strict, then `fmaWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:372-390 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:443-450 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:487-494 @ e74d2436 -/
def fmaEntryWave64 (t : Fp32Target) (dx9 : Bool) (flags exec inst : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) :=
  fmaWave64 t dx9 (resolveCompatibility flags semStrict) exec inst d a b c

/-- FMAC (`rj_arith_v_fmac_f32_w32{,_gfx12}`): resolve Compatibility to strict; C modifiers are
invalid (C is the destination); then `fmaWithDpp` with C = D.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:330-342 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:452-463 @ e74d2436 -/
def fmacEntry (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags := resolveCompatibility flags semStrict
  if inst &&& (aluNegC ||| aluAbsC) != 0 then throw .invalidFlags
  fmaWithDpp t false flags exec inst d a b d

/-- Wave64 FMAC (`rj_arith_v_fmac_f32_w64{,_gfx12}`): as `fmacEntry` through `fmaWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:392-404 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:465-476 @ e74d2436 -/
def fmacEntryWave64 (t : Fp32Target) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  let flags := resolveCompatibility flags semStrict
  if inst &&& (aluNegC ||| aluAbsC) != 0 then throw .invalidFlags
  fmaWave64 t false flags exec inst d a b d

/-- The controls FMAC_DX9_ZERO accepts: A/B NEG and ABS, OMOD, CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:502-503 @ e74d2436 -/
def fmacDx9Known : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluAbsA ||| aluAbsB ||| aluOmodMask ||| aluClamp

/-- FMAC_DX9_ZERO, Wave32 (`rj_arith_v_fmac_dx9_zero_f32_w32`): resolve Compatibility to strict,
reject other controls (DPP included), then the gfx11 DX9 FMA entry with C = D.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:496-508 @ e74d2436 -/
def fmacDx9Entry (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64) (d a b : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  let flags := resolveCompatibility flags semStrict
  if inst &&& ~~~fmacDx9Known != 0 then throw .invalidFlags
  fmaDx9Entry .gfx11 flags exec inst d a b d

/-- FMAC_DX9_ZERO, Wave64 (`rj_arith_v_fmac_dx9_zero_f32_w64`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:510-522 @ e74d2436 -/
def fmacDx9EntryWave64 (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  let flags := resolveCompatibility flags semStrict
  if inst &&& ~~~fmacDx9Known != 0 then throw .invalidFlags
  fmaEntryWave64 .gfx11 true flags exec inst d a b d

/-! ## Host operand orders (gap G4)

The loose and baseline paths call host `fmaf` and host `float` `*` and `+`, whose NaN result depends
on the argument order the compiler emitted. Each order below is binary-observed (G4), pinned
e74d2436: read from the pinned library at CPU level 0 (`oracle/fma_argorder` re-checks it on a
re-pin).
-/

/-- FMAMK's loose host call: binary-observed (G4), pinned e74d2436. The source writes
`__builtin_fmaf(x, k, y)`; the binary calls `fmaf(K, A, B)` (`oracle/fma_argorder` re-checks it on a
re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:184-186 @ e74d2436 -/
def fmamkHostFma (a k b : BitVec 32) : BitVec 32 := Host.fma .f32 k a b

/-- FMAAK's loose host call: binary-observed (G4), pinned e74d2436: `fmaf(A, B, K)`
(`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:184-186 @ e74d2436 -/
def fmaakHostFma (a b k : BitVec 32) : BitVec 32 := Host.fma .f32 a b k

/-- The baseline product of separately rounded MAD: binary-observed (G4), pinned e74d2436: host
`A * B` (`mulss` keeps A's NaN over B's) (`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:48 @ e74d2436 -/
def madHostProduct (x y : BitVec 32) : BitVec 32 := Host.mulF32 x y

/-- The baseline sum of separately rounded MAD: binary-observed (G4), pinned e74d2436: host `P + C`
(`addss` keeps the product's NaN over C's) (`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:51 @ e74d2436 -/
def madHostSum (p z : BitVec 32) : BitVec 32 := Host.addF32 p z

/-! ## Literal FMA (FMAMK, FMAAK) -/

/-- One lane of `literal_fma_scalar<Operands, Rdna3>`: the literal K and both sources flushed
under FLUSH_INPUT_DENORMALS (no source modifiers, OMOD or CLAMP); exact modes evaluate
`fmaValueF32` (`A * K + B` for FMAMK, `A * B + K` for FMAAK), loose mode host `fmaf`
(`fmamkHostFma`, `fmaakHostFma`) with output flushing. `g` is the decoded guest controls of
`flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:157-198 @ e74d2436 -/
def literalFmaLane (mk : Bool) (t : Fp32Target) (flags : BitVec 64) (g : GuestFp)
    (x y k : BitVec 32) : BitVec 32 :=
  let flush (v : BitVec 32) : BitVec 32 := if g.flushIn then flushDenormF32 v else v
  let k := flush k
  let x := flush x
  let y := flush y
  if isExact flags then
    if mk then fmaValueF32 x k y g t else fmaValueF32 x y k g t
  else
    let value := if mk then fmamkHostFma x k y else fmaakHostFma x y k
    if g.flushOut then flushDenormF32 value else value

/-- `literal_fma<Operands, Rdna3>`: validate (every instruction control is invalid; guest FP
controls, DX10_CLAMP_OFF on RDNA3), reject FP-status reporting, keep D for an empty EXEC, then
`literalFmaLane` on the active lanes. `g` is the decoded guest controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:200-256 @ e74d2436 -/
def literalFmaG (mk : Bool) (t : Fp32Target) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) (k : BitVec 32) : Except RjError (Vgpr 32) := do
  validate flags (inst &&& 0xffffffff)
    (kFmaGuestFpFlags ||| if t.isRdna3 then fpDx10ClampOff else 0)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => literalFmaLane mk t flags g a[i] b[i] k

/-- `literalFmaG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:200-256 @ e74d2436 -/
def literalFma (mk : Bool) (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) (k : BitVec 32) : Except RjError (Vgpr 32) :=
  literalFmaG mk t flags (GuestFp.ofFlags flags) exec inst d a b k

/-- The literal FMA entries, Wave32 (`rj_arith_v_fmamk_f32_w32{,_gfx12}`,
`rj_arith_v_fmaak_f32_w32{,_gfx12}`): resolve Compatibility to strict, reject controls above bit
31, then `literalFma`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:344-370 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:524-548 @ e74d2436 -/
def literalFmaEntry (mk : Bool) (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) (k : BitVec 32) : Except RjError (Vgpr 32) := do
  let flags := resolveCompatibility flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  literalFma mk t flags exec inst d a b k

/-- The literal FMA entries, Wave64 (`literal_fma_wave64`): resolve Compatibility to strict,
reject controls above bit 31, validate with EXEC 0, keep D for an empty EXEC, then each half with
the same controls.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:283-306 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:406-432 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:550-574 @ e74d2436 -/
def literalFmaEntryWave64 (mk : Bool) (t : Fp32Target) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) (k : BitVec 32) : Except RjError (Vgpr 64) := do
  let flags := resolveCompatibility flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  let g := GuestFp.ofFlags flags
  let _ ← literalFmaG mk t flags g 0 inst (d.half 0) (a.half 0) (b.half 0) k
  if exec == 0 then return d
  let lo ← literalFmaG mk t flags g (execHalf exec 0) inst (d.half 0) (a.half 0) (b.half 0) k
  let hi ← literalFmaG mk t flags g (execHalf exec 1) inst (d.half 1) (a.half 1) (b.half 1) k
  return Vgpr.ofHalves lo hi

/-! ## Separately rounded MAD (`separately_rounded_mad.cpp`) -/

/-- MAD sources: ABS/NEG per operand (`modifiers >> k`) and unconditional input flushing; the
legacy form replaces the multipliers by `+0, 1.0` when either is zero.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:28-39 @ e74d2436 -/
def madInputs (legacy : Bool) (a b c : BitVec 32) (modifiers : BitVec 64) :
    BitVec 32 × BitVec 32 × BitVec 32 :=
  let x := aluInputBits a modifiers true
  let y := aluInputBits b (modifiers >>> 1) true
  let z := aluInputBits c (modifiers >>> 2) true
  let (x, y) := if legacy && (x &&& 0x7fffffff == 0 || y &&& 0x7fffffff == 0) then (0, 0x3f800000)
    else (x, y)
  (x, y, z)

/-- One lane of the gfx12 FP32 FMA entry with no instruction controls
(`rj_arith_v_fma_f32_w32_gfx12(flags, all, 0, ...)` on validated flags): the exact model in exact
modes, the loose model (host `fmaf`) otherwise; the per-lane form of `fmaCore .gfx12 false`.
`g` is the decoded guest controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:56-129 @ e74d2436 -/
def fmaLaneGfx12 (flags : BitVec 64) (g : GuestFp) (x y z : BitVec 32) : BitVec 32 :=
  if isExact flags then fmaInstructionValue x y z g 0 .gfx12 false
  else fmaLooseLane x y z g 0 false

/-- The controls of `fallback<Legacy>`'s FMA steps off the baseline: output-flush, DX10 and
semantics controls replaced (strict in exact modes, loose otherwise) and input flushing forced.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:54-58 @ e74d2436 -/
def madNumericFlags (flags : BitVec 64) : BitVec 64 :=
  (flags &&& ~~~(fpDx10ClampOff ||| semanticsMask ||| fpFlushOutputDenormals)) |||
    (if isExact flags then semStrict else semLoose) ||| fpFlushInputDenormals

/-- One lane of `fallback<Legacy>`: the product rounded and flushed, then the sum rounded and
flushed, then OMOD (`scale_omod_f32_bits`) and CLAMP when either is set. At the baseline (CPU level
0 and ROUND 0) both steps are host `float` operations, `x * y` then `p + z` (x86 SSE NaN rule,
`madHostProduct` and `madHostSum`); otherwise two gfx12 FMA steps, `x * y + (±0)` (the zero has the
product's sign) and `p * 1 + z`, with the controls `numeric` (`madNumericFlags flags`). `g` and
`gn` are the decoded guest controls of `flags` and `numeric`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:18-108 @ e74d2436 -/
def madLane (legacy : Bool) (flags : BitVec 64) (g : GuestFp) (numeric : BitVec 64)
    (gn : GuestFp) (modifiers : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let (x, y, z) := madInputs legacy a b c modifiers
  let extra := (x ^^^ y) &&& 0x80000000
  let result :=
    if flags &&& (cpuLevelMask ||| fpRoundMask) == cpuBaseline then
      let p := flushDenormF32 (madHostProduct x y)
      madHostSum p z
    else
      let p := flushDenormF32 (fmaLaneGfx12 numeric gn x y extra)
      fmaLaneGfx12 numeric gn p 0x3f800000 z
  let result := flushDenormF32 result
  if modifiers &&& (aluOmodMask ||| aluClamp) != 0 then
    let result := scaleOmodF32Bits result (omodField modifiers) g.rounding
    if modifiers &&& aluClamp != 0 then clampF32Bits result g.dx10ClampOff else result
  else result

/-- `run<Legacy>`: resolve Compatibility to strict; validate (FP32 FMA controls, guest FP controls
and DX10_CLAMP_OFF); reject FP-status reporting; keep D for an empty EXEC; the RDNA3 OMOD gate on
the guest MODE; then `madLane` on the active lanes (Wave32 or Wave64).
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:110-153 @ e74d2436 -/
def madRun {n : Nat} (legacy : Bool) (flags : BitVec 64) (exec : BitVec n) (inst : BitVec 64)
    (d a b c : Vgpr n) : Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (inst &&& ~~~kFma32InstructionFlags) (kFmaGuestFpFlags ||| fpDx10ClampOff)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return d
  let g := GuestFp.ofFlags flags
  let numeric := madNumericFlags flags
  let gn := GuestFp.ofFlags numeric
  let modifiers := rdna3OutputModifiers g (inst &&& 0xffffffff)
  return Vgpr.mapExec exec d fun i => madLane legacy flags g numeric gn modifiers a[i] b[i] c[i]

/-- `run_gfx1010<Legacy>`: the `run` prologue; loose mode runs `madRun`; exact modes run two
RDNA3 FMA steps (`rj_arith_v_fma_f32_w32`) with strict semantics and forced input and output
flushing: `x * y + (±0)` without controls, then `p * 1 + z` with the call's OMOD and CLAMP
(subject to the RDNA3 OMOD gate under the forced flushing, so IEEE mode alone disables OMOD).
Sources take the call's ABS/NEG.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:155-229 @ e74d2436 -/
def madRunGfx1010 {n : Nat} (legacy : Bool) (flags : BitVec 64) (exec : BitVec n)
    (inst : BitVec 64) (d a b c : Vgpr n) : Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (inst &&& ~~~kFma32InstructionFlags) (kFmaGuestFpFlags ||| fpDx10ClampOff)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return d
  if !isExact flags then return ← madRun legacy flags exec inst d a b c
  let step := (flags &&& ~~~semanticsMask) ||| semStrict ||| fpFlushInputDenormals |||
    fpFlushOutputDenormals
  let g := GuestFp.ofFlags step
  let outputModifiers := rdna3OutputModifiers g (inst &&& (aluOmodMask ||| aluClamp))
  return Vgpr.mapExec exec d fun i =>
    let (x, y, z) := madInputs legacy a[i] b[i] c[i] (inst &&& 0xffffffff)
    let extra := (x ^^^ y) &&& 0x80000000
    let p := fmaInstructionValue x y extra g 0 .gfx11 false
    fmaInstructionValue p 0x3f800000 z g outputModifiers .gfx11 false

/-! ## Examples -/

/-- Separately rounded MAD at the baseline: the product rounds before the sum (FMA would give
`2^-46` here); a NaN product keeps the first NaN multiplier, quieted; the legacy form turns
`0 * ∞` into `+0`. -/
theorem madLane_examples :
    let n := madNumericFlags 0
    madLane false 0 (.ofFlags 0) n (.ofFlags n) 0 0x3f800001 0x3f800001 0xbf800002 = 0x00000000 ∧
    madLane false 0 (.ofFlags 0) n (.ofFlags n) 0 0x7f800001 0x7fc00002 0x3f800000 = 0x7fc00001 ∧
    madLane true 0 (.ofFlags 0) n (.ofFlags n) 0 0x00000000 0x7f800000 0x3f800000 = 0x3f800000 ∧
    madLane false 0 (.ofFlags 0) n (.ofFlags n) 0 0x00000000 0x7f800000 0x3f800000 =
      0xffc00000 := by
  decide +kernel

/-- FMAMK and FMAAK put the literal in the multiplier or the addend. -/
theorem literalFmaLane_examples :
    literalFmaLane true .gfx12 semStrict (.ofFlags semStrict) 0x40000000 0x3f800000 0x40400000 =
      0x40e00000 ∧
    literalFmaLane false .gfx12 semStrict (.ofFlags semStrict) 0x40000000 0x3f800000 0x40400000 =
      0x40a00000 := by
  decide +kernel

end RjArith.Amdgpu.Fp.FmaFamily
