-- SPDX-License-Identifier: MIT
import RjArith.Core.Dpp
import RjArith.Amdgpu.Modifiers

/-!
# FP32 FMA

The FP32 FMA model of `fp/fma_scalar.h` and the FMA templates of `fp/fma.cpp` that the FP32
binary family calls: `binary_exact` evaluates ADD as `FMA(A, 1, B)` and MUL as
`FMA(A, B, ±0)` through the public entries `rj_arith_v_fma_f32_w32` (RDNA3) and
`rj_arith_v_fma_f32_w32_gfx12` (`fmaEntry`).

`fmaValueF32` is the exact model: special operands per the FMA NaN policy
(`RjArith.Amdgpu.fmaNaN`), then the exact `a * b + c` rounded to binary32 in the guest rounding
mode, with tininess judged after rounding with an unbounded exponent, so that output flushing
keeps a value that rounds up to the smallest normal. Upstream computes the same value through an
integer round-to-odd FP64 intermediate (`fma_finite_round_odd`, 53 ≥ 24 + 2 bits) narrowed by
`fma_narrow_f32`; rounding the exact value directly is the specification form of that pipeline:
narrowing the binary64 encoding of `RjArith.Float.Exact.roundOdd 53` of the exact value equals
rounding the exact value, in every mode and option (`RjArith.Float.round_f64_roundOdd_fma_f32`),
and the integer algorithm computes exactly that encoding for nonzero results
(`RjArith.Float.fmaFiniteRoundOdd_eq`).

The loose branch of `fma` (host `fmaf`) is modelled with `RjArith.Float.Host.fma`; the binary
family never reaches it (it always passes exact semantics).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:1-127 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:17-155 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float

/-- FP32 FMA of decoded, modified and flushed sources (`fma_value_f32`): 0 × ∞ gives
`0xffc00000` (even with a NaN C); then the first NaN of A, B, C (`fmaNaN`: quieted unless RDNA3
runs without IEEE mode); then infinite products (∞ − ∞ with C gives `0xffc00000`); then an
infinite C; otherwise `a * b + c` rounded in the guest mode, flushing tiny results
(unbounded-exponent tininess) when the guest flushes output denormals. Exact zeros follow IEEE 754:
matching zero terms keep their sign, cancellation gives `-0` only toward −∞.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:61-93 @ e74d2436 -/
def fmaValueF32 (a b c : BitVec 32) (g : GuestFp) (t : Fp32Target) : BitVec 32 :=
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let mc := c &&& 0x7fffffff
  if (ma == 0 && mb == 0x7f800000) || (mb == 0 && ma == 0x7f800000) then defaultNaNF32
  else match (fmaNaN t g).select [a, b, c] with
  | some n => n
  | none =>
    if ma == 0x7f800000 || mb == 0x7f800000 then
      let r := ((a ^^^ b) &&& 0x80000000) ||| 0x7f800000
      if mc == 0x7f800000 && (r ^^^ c) &&& 0x80000000 != 0 then defaultNaNF32 else r
    else if mc == 0x7f800000 then c
    else
      let x := Exact.fma g.rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
        (Format.f32.finiteValue c)
      let opts : RoundOpts :=
        { mode := g.rounding, tininess := .unboundedExponent, flushOutput := g.flushOut }
      (round .f32 opts x).bits

/-- `fmaValueF32` as compiled (`fmaValueF32_csimp`): the sum through `Exact.addR`. -/
def fmaValueF32Impl (a b c : BitVec 32) (g : GuestFp) (t : Fp32Target) : BitVec 32 :=
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let mc := c &&& 0x7fffffff
  if (ma == 0 && mb == 0x7f800000) || (mb == 0 && ma == 0x7f800000) then defaultNaNF32
  else match (fmaNaN t g).select [a, b, c] with
  | some n => n
  | none =>
    if ma == 0x7f800000 || mb == 0x7f800000 then
      let r := ((a ^^^ b) &&& 0x80000000) ||| 0x7f800000
      if mc == 0x7f800000 && (r ^^^ c) &&& 0x80000000 != 0 then defaultNaNF32 else r
    else if mc == 0x7f800000 then c
    else
      let x := Exact.addR (Format.f32.manBits + 1) g.rounding
        ((Format.f32.finiteValue a).mul (Format.f32.finiteValue b)) (Format.f32.finiteValue c)
      let opts : RoundOpts :=
        { mode := g.rounding, tininess := .unboundedExponent, flushOutput := g.flushOut }
      (round .f32 opts x).bits

@[csimp] theorem fmaValueF32_csimp : @fmaValueF32 = @fmaValueF32Impl := by
  funext a b c g t
  simp only [fmaValueF32, fmaValueF32Impl, round_fma_addR]

/-- CLAMP of an FMA result, keeping NaNs only under DX10_CLAMP_OFF (`fma_clamp_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:95-98 @ e74d2436 -/
def fmaClampF32 (value : BitVec 32) (g : GuestFp) : BitVec 32 :=
  clampF32Bits value g.dx10ClampOff

/-- One lane of ordinary FP32 FMA (`fma_instruction_value`): source modifiers and input
flushing per operand, the DX9 zero product (a zero A or B gives `+0 * 1`), `fmaValueF32` with
output flushing forced by OMOD, then bitwise OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_scalar.h:100-127 @ e74d2436 -/
def fmaInstructionValue (a b c : BitVec 32) (g : GuestFp) (inst : BitVec 64) (t : Fp32Target)
    (dx9 : Bool) : BitVec 32 :=
  let omod := omodField inst
  let x := aluInputBits a inst g.flushIn
  let y := aluInputBits b (inst >>> 1) g.flushIn
  let z := aluInputBits c (inst >>> 2) g.flushIn
  let (x, y) := if dx9 && (x &&& 0x7fffffff == 0 || y &&& 0x7fffffff == 0) then (0, 0x3f800000)
    else (x, y)
  let value := fmaValueF32 x y z { g with flushOut := g.flushOut || omod ≠ 0 } t
  let value := scaleOmodF32Bits value omod g.rounding
  if inst &&& aluClamp != 0 then fmaClampF32 value g else value

/-- `fma_exact<Rdna3, Dx9Zero>` at CPU level 0: every active lane gets `fmaInstructionValue`
(DX9 forces input and output flushing).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:19-54 @ e74d2436 -/
def fmaExact (t : Fp32Target) (dx9 : Bool) (g : GuestFp) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  let g := if dx9 then { g with flushIn := true, flushOut := true } else g
  Vgpr.mapExec exec d fun i => fmaInstructionValue a[i] b[i] c[i] g inst t dx9

/-- One lane of the loose FMA at CPU level 0: modified, flushed sources (DX9 flushes inputs and
replaces a zero product by `+0 * 1`), host `fmaf`, output flushing (forced by DX9), host OMOD
(`scale_omod_f32`) and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:95-121 @ e74d2436 -/
def fmaLooseLane (a b c : BitVec 32) (g : GuestFp) (inst : BitVec 64) (dx9 : Bool) : BitVec 32 :=
  let flushIn := g.flushIn || dx9
  let x := aluInputBits a inst flushIn
  let y := aluInputBits b (inst >>> 1) flushIn
  let z := aluInputBits c (inst >>> 2) flushIn
  let (x, y) := if dx9 && (Host.eq .f32 x 0 || Host.eq .f32 y 0) then (0, 0x3f800000) else (x, y)
  let value := Host.fma .f32 x y z
  let value := if dx9 || g.flushOut then flushDenormF32 value else value
  let value := scaleOmodF32 value inst
  if inst &&& aluClamp != 0 then clampF32Bits value g.dx10ClampOff else value

/-- `fmaCore` with the guest controls `g` of `flags` (`GuestFp.ofFlags flags`) decoded by the
caller, which threads one decoding through its helpers.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:56-129 @ e74d2436 -/
def fmaCoreG (t : Fp32Target) (dx9 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Vgpr 32 :=
  let inst := if t.isRdna3 then
      rdna3OutputModifiers { g with flushOut := g.flushOut || dx9 } inst
    else inst
  if isExact flags then fmaExact t dx9 g exec inst d a b c
  else Vgpr.mapExec exec d fun i => fmaLooseLane a[i] b[i] c[i] g inst dx9

/-- `fma<Rdna3, Dx9Zero>` with validated controls and a nonempty EXEC: decode the guest controls
once, apply the RDNA3 OMOD gate (DX9 forces output flushing for it), then the exact model in exact
modes or the loose model (`fmaCoreG`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:56-129 @ e74d2436 -/
def fmaCore (t : Fp32Target) (dx9 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  fmaCoreG t dx9 flags (GuestFp.ofFlags flags) exec inst d a b c

/-- `fmaWithDpp` with the guest controls `g` of `flags` decoded by the caller (`fmaCoreG`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:131-155 @ e74d2436 -/
def fmaWithDppG (t : Fp32Target) (dx9 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let check (inst : BitVec 64) : Except RjError Unit :=
    validate flags ((inst &&& 0xffffffff) &&& ~~~kFma32InstructionFlags)
      (kFmaGuestFpFlags ||| if t.isRdna3 then fpDx10ClampOff else 0)
  check inst
  Dpp.dispatch exec inst a fun inst exec a => do
    check inst
    if !dx9 && reportsFpStatus flags then throw .unsupportedFpStatus
    if exec == 0 then return d
    return fmaCoreG t dx9 flags g exec inst d a b c

/-- `fma_with_dpp<Rdna3, Dx9Zero>`: validate the controls (`kFma32InstructionFlags`, guest FP
controls, DX10_CLAMP_OFF on RDNA3), route A through DPP, reject FP-status reporting (except DX9),
keep D for an empty EXEC, then `fmaCore` (`fmaWithDppG` with the controls decoded once).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:131-155 @ e74d2436 -/
def fmaWithDpp (t : Fp32Target) (dx9 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  fmaWithDppG t dx9 flags (GuestFp.ofFlags flags) exec inst d a b c

/-- `fmaEntry` with the guest controls `g` of `flags` decoded by the caller; with
`g = GuestFp.ofFlags flags` it is `fmaEntry` (`fmaEntryG_ofFlags`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:310-318 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:434-441 @ e74d2436 -/
def fmaEntryG (t : Fp32Target) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  fmaWithDppG t false (resolveCompatibility flags semStrict) g exec inst d a b c

/-- The public FP32 FMA entry the binary family calls: `rj_arith_v_fma_f32_w32` (RDNA3) or
`rj_arith_v_fma_f32_w32_gfx12`: resolve Compatibility to strict, then `fmaWithDpp`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:310-318 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:434-441 @ e74d2436 -/
def fmaEntry (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  fmaWithDpp t false (resolveCompatibility flags semStrict) exec inst d a b c

/-- The guest controls of the unresolved flags are those `fmaEntry` decodes: `fmaEntryG` with
them is the public entry. -/
theorem fmaEntryG_ofFlags (t : Fp32Target) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) :
    fmaEntryG t flags (GuestFp.ofFlags flags) exec inst d a b c = fmaEntry t flags exec inst d a b c := by
  simp only [fmaEntryG, fmaEntry, fmaWithDpp, GuestFp.ofFlags_resolveStrict]

/-! ## Examples -/

/-- `fmaValueF32`: 0 × ∞ beats a NaN C; NaN order and quieting; ∞ − ∞; exact zeros; output
flushing keeps a result that rounds up to the smallest normal; directed rounding. -/
theorem fmaValueF32_examples :
    fmaValueF32 0x00000000 0x7f800000 0x7fc00001 (.ofFlags 0) .gfx12 = 0xffc00000 ∧
    fmaValueF32 0x3f800000 0x7f800001 0x7fc00002 (.ofFlags 0) .gfx12 = 0x7fc00001 ∧
    fmaValueF32 0x3f800000 0x7f800001 0x7fc00002 (.ofFlags 0) .gfx11 = 0x7f800001 ∧
    fmaValueF32 0x3f800000 0x7f800001 0x7fc00002 (.ofFlags fpIeeeMode) .gfx11 = 0x7fc00001 ∧
    fmaValueF32 0x7f800000 0x3f800000 0xff800000 (.ofFlags 0) .gfx12 = 0xffc00000 ∧
    fmaValueF32 0x3f800000 0x3f800000 0xbf800000 (.ofFlags 0) .gfx12 = 0x00000000 ∧
    fmaValueF32 0x3f800000 0x3f800000 0xbf800000 (.ofFlags fpRoundDown) .gfx12 = 0x80000000 ∧
    fmaValueF32 0x80000000 0x3f800000 0x80000000 (.ofFlags 0) .gfx12 = 0x80000000 ∧
    fmaValueF32 0x3f800000 0x007fffff 0x00000000 (.ofFlags fpFlushOutputDenormals) .gfx12 =
      0x00000000 ∧
    fmaValueF32 0x3f7fffff 0x00800001 0x00000000 (.ofFlags fpFlushOutputDenormals) .gfx12 =
      0x00800000 ∧
    fmaValueF32 0x3f800001 0x3f800001 0xbf800000 (.ofFlags fpRoundUp) .gfx12 = 0x34800001 := by
  decide +kernel

/-- `fmaInstructionValue`: ADD as `A * 1 + B` with B's modifiers moved to C; OMOD forces output
flushing before halving; CLAMP. -/
theorem fmaInstructionValue_examples :
    fmaInstructionValue 0x3f800000 0x3f800000 0x40000000 (.ofFlags 0) aluNegC .gfx12 false =
      0xbf800000 ∧
    fmaInstructionValue 0x00800000 0x3f000000 0x00000000 (.ofFlags 0) aluOmod2 .gfx12 false =
      0x00000000 ∧
    fmaInstructionValue 0x40000000 0x40000000 0x00000000 (.ofFlags 0) aluClamp .gfx12 false =
      0x3f800000 ∧
    fmaInstructionValue 0x7f800001 0x3f800000 0x00000000 (.ofFlags 0) aluClamp .gfx12 false =
      0x00000000 ∧
    fmaInstructionValue 0x7f800001 0x3f800000 0x00000000 (.ofFlags fpDx10ClampOff) aluClamp .gfx12
      false = 0x7fc00001 ∧
    fmaInstructionValue 0x00000000 0x7fc00000 0x3f800000 (.ofFlags 0) 0 .gfx12 true =
      0x3f800000 := by
  decide +kernel

end RjArith.Amdgpu.Fp
