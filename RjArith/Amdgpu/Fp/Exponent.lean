-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Select

/-!
# Exponent scaling and extraction

The kernels of `src/fp/ldexp.cpp`, `src/fp/frexp_exp.cpp` and `src/fp/half_exponent.cpp`:
V_LDEXP_F32/F64/F16 and V_FREXP_EXP_I32_F32/I32_F64/I16_F16 for gfx11 (`rdna3`, the unsuffixed
`trapsts` entries), gfx12 (`_gfx12`), gfx942 and gfx950, Wave32 and Wave64, at CPU level 0.

- FP32/FP64 LDEXP is upstream's integer model in every mode (`Exponent.ldexpBits`: input flushing,
  normalization, the exponent adjustment clamped to ±4096, overflow per the guest rounding, and the
  subnormal rounding with guard and sticky bits), then the separate OMOD/CLAMP stage
  (`ldexpOutput`, `floatOutput`); OMOD flushes the tiny domain.
- FP16 LDEXP in exact modes, or with guest rounding, is `ldexp_rounded`: the exact value
  `a * 2^clamp(b, -64, 64)` rounded once to FP16 in the guest mode (`half_fma_narrow`, saturating
  under FP16_OVFL), tininess before rounding, OMOD on the rounded result and CLAMP. In loose mode
  without guest rounding it is the host-`float` loop (`ldexpLooseF16`: `ldexpf`, OMOD tininess,
  `alu_output_f16`, `float_to_f16`), with the guest-denormal variant when the guest flushes or
  turns DX10 clamping off.
- FREXP_EXP is the exponent of `frexp`: zero for zeros, infinities, NaNs and flushed subnormals.

The FP16 FREXP_EXP entries (`frexp_exp_i16_f16`, Wave32 and Wave64, gfx11 and gfx12) are checked
exhaustively by `oracle/exhaustive/frexp_exp_i16_f16.c`: all 65,536 inputs per semantics mode,
input flushing and HIGH_A/HIGH_D selection (202,752 records). From the repository root, with `RJ`
and `BUILD` as for `scripts/ci.sh`:
```
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/exhaustive/frexp_exp_i16_f16.c "$BUILD/lib/arith/src/librj_arith.a" \
  "$BUILD/lib/cpu/librj_cpu.a" -lm -o build/oracle/frexp_exp_i16_f16
build/oracle/frexp_exp_i16_f16 | lake exe rjtest -
```

Upstream also selects SIMD paths by the CPU level in `flags`; the CPU-level-0 model ignores them
(upstream's loose FP16 LDEXP at levels ≥ V4 uses `ldexp_rounded`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:18-306 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:17-92 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:19-273 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float
open RjArith.Float.Half (f16ToF32 floatToF16)

/-! ## Results -/

/-- A kernel result with a two-VGPR destination (FP64): both registers and the lanes written. -/
structure PairResult (n : Nat) where
  d : Vector (Vgpr n) 2
  written : BitVec n

/-- An unchanged two-VGPR destination. -/
def PairResult.unchanged {n : Nat} (d : Vector (Vgpr n) 2) : PairResult n := ⟨d, 0⟩

/-- Wave64 result from two Wave32 halves (low half first). -/
def PairResult.ofHalves (lo hi : PairResult 32) : PairResult 64 :=
  ⟨Vector.ofFn fun k => Vgpr.ofHalves lo.d[k] hi.d[k], hi.written ++ lo.written⟩

/-- Half `h` of every VGPR of a Wave64 operand. -/
def vgprsHalf {r : Nat} (v : Vector (Vgpr 64) r) (h : Nat) : Vector (Vgpr 32) r :=
  v.map (·.half h)

/-- The entry families of LDEXP: gfx12 (`_gfx12`), gfx11 (`rdna3`: unsuffixed, DX10_CLAMP_OFF and
the OMOD gate) and gfx942 (`Rdna3` and `Cdna`: NaNs always quieted, strict rejected, no DPP). -/
inductive LdexpTarget where
  | gfx12
  | rdna3
  | gfx942
  deriving DecidableEq, Repr

/-- The `Rdna3` template argument. -/
def LdexpTarget.isRdna3 : LdexpTarget → Bool
  | .gfx12 => false
  | _ => true

/-- The `Cdna` template argument. -/
def LdexpTarget.isCdna : LdexpTarget → Bool
  | .gfx942 => true
  | _ => false

/-! ## FP32/FP64 LDEXP -/

namespace Exponent

/-- `ldexp_bits<Width>`: NaN and infinity unchanged (a signaling NaN quieted when `quietSnan`);
zeros and flushed subnormals become the zero of their sign; subnormals are normalized; the
adjustment is clamped to ±4096; past the range the result is infinity or the largest finite value
per the guest rounding; a normal result is exact; a subnormal result rounds with guard and sticky
bits (nearest even, or outward for directed rounding away from zero) and becomes a signed zero
when `flushOut`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:20-70 @ e74d2436 -/
def ldexpBits (f : Format) (bits : BitVec f.width) (adjustment : Int) (g : GuestFp)
    (flushOut quietSnan : Bool) : BitVec f.width :=
  let inf := f.expAllOnes * f.hidden
  let mag := f.mag bits
  let neg := f.neg bits
  let sign := if neg then f.signMask else 0
  if mag ≥ inf then (if mag > inf && quietSnan then bits ||| BitVec.ofNat _ f.quietMask else bits)
  else
    let field := f.expField bits
    if mag = 0 || (field = 0 && g.flushIn) then BitVec.ofNat _ sign
    else
      let (significand, exponent) : Nat × Int :=
        if field ≠ 0 then (f.fracField bits + f.hidden, field)
        else
          let shift := f.manBits + 1 - bitLen (f.fracField bits)
          (f.fracField bits <<< shift, 1 - (shift : Int))
      let outward := g.rounding.awayFromZero neg
      let overflow := sign + if g.rounding == .nearestEven || outward then inf else inf - 1
      let exponent := exponent + max (-4096) (min 4096 adjustment)
      if exponent ≥ 2 * (f.bias : Int) + 1 then BitVec.ofNat _ overflow
      else if exponent > 0 then
        BitVec.ofNat _ (sign + exponent.toNat * f.hidden + significand % f.hidden)
      else
        let shift := (1 - exponent).toNat
        let w := f.width
        let kept := if shift ≥ w then 0 else significand >>> shift
        let guard := shift ≤ w && (significand >>> (shift - 1)) % 2 = 1
        let sticky :=
          if shift > w then significand ≠ 0 else shift > 1 && significand % 2 ^ (shift - 1) ≠ 0
        let kept :=
          if (g.rounding == .nearestEven && guard && (sticky || kept % 2 = 1)) ||
              (outward && (guard || sticky)) then kept + 1
          else kept
        BitVec.ofNat _ (sign + if flushOut then 0 else kept)

end Exponent

/-- The separate OMOD/CLAMP stage of LDEXP (`ldexp_output`): `floatOutput` with finite overflow
per the guest rounding; DX10_CLAMP_OFF keeps a NaN through CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:72-86 @ e74d2436 -/
def ldexpOutput (f : Format) (value : BitVec f.width) (g : GuestFp) (inst : BitVec 64) :
    BitVec f.width :=
  let inf := f.expAllOnes * f.hidden
  let overflow :=
    if g.rounding == .nearestEven || g.rounding.awayFromZero (f.neg value) then inf else inf - 1
  let preserveNaN := g.dx10ClampOff && f.mag value > inf
  floatOutput f value (if preserveNaN then inst &&& ~~~aluClamp else inst) overflow

namespace Exponent

/-- One lane of LDEXP (`ldexp_value`): ABS and NEG of A, `Exponent.ldexpBits` (OMOD forces output
flushing), then `ldexpOutput`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:88-107 @ e74d2436 -/
def ldexpValue (f : Format) (input : BitVec f.width) (adjustment : Int) (g : GuestFp)
    (inst : BitVec 64) (quietSnan : Bool) : BitVec f.width :=
  let input := if inst &&& aluAbsA != 0 then BitVec.ofNat _ (f.mag input) else input
  let input := if inst &&& aluNegA != 0 then input ^^^ BitVec.ofNat _ f.signMask else input
  let value :=
    Exponent.ldexpBits f input adjustment g (g.flushOut || inst &&& aluOmodHalf != 0) quietSnan
  ldexpOutput f value g inst

end Exponent

/-- Validation of the `ldexp` template (32-bit controls: ABS/NEG of A, OMOD, CLAMP; guest IEEE,
flushing, rounding, and DX10_CLAMP_OFF on RDNA3).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:202-211 @ e74d2436 -/
def ldexpCheck (rdna3 : Bool) (flags inst : BitVec 64) : Except RjError Unit :=
  validate flags ((inst &&& 0xffffffff) &&& ~~~(aluNegA ||| aluAbsA ||| aluOmodHalf ||| aluClamp))
    (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpRoundMask |||
      if rdna3 then fpDx10ClampOff else 0)

/-- `ldexp<false, Rdna3, Cdna>` (FP32) at CPU level 0: validation, the RDNA3 OMOD gate, an empty
EXEC changes nothing, then `Exponent.ldexpValue` per active lane with B as a signed 32-bit
adjustment; signaling NaNs are quieted except for exact gfx11 semantics without IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:200-258 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:109-137 @ e74d2436 -/
def ldexpF32 (t : LdexpTarget) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let inst := inst &&& 0xffffffff
  ldexpCheck t.isRdna3 flags inst
  let g := GuestFp.ofFlags flags
  let inst := if t.isRdna3 then rdna3OutputModifiers g inst else inst
  if exec == 0 then return .unchanged d
  let quiet := t.isCdna || !t.isRdna3 || g.ieee || !isExact flags
  return ⟨Vgpr.mapExec exec d fun i =>
    Exponent.ldexpValue .f32 a[i] b[i].toInt g inst quiet, exec, 0⟩

/-- `ldexp<true, Rdna3, Cdna>` (FP64, A and D in two VGPRs, low word first, B one VGPR).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:200-258 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:109-137 @ e74d2436 -/
def ldexpF64 (t : LdexpTarget) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a : Vector (Vgpr 32) 2) (b : Vgpr 32) : Except RjError (PairResult 32) := do
  let inst := inst &&& 0xffffffff
  ldexpCheck t.isRdna3 flags inst
  let g := GuestFp.ofFlags flags
  let inst := if t.isRdna3 then rdna3OutputModifiers g inst else inst
  if exec == 0 then return .unchanged d
  let quiet := t.isCdna || !t.isRdna3 || g.ieee || !isExact flags
  let value (i : Fin 32) : BitVec 64 :=
    let input : BitVec 64 := a[1][i] ++ a[0][i]
    Exponent.ldexpValue .f64 input b[i].toInt g inst quiet
  return ⟨#v[Vgpr.mapExec exec d[0] fun i => (value i).setWidth 32,
    Vgpr.mapExec exec d[1] fun i => (value i >>> 32).setWidth 32], exec⟩

/-- The gfx942 LDEXP prologue: requested strict semantics are unsupported, then `strictPrologue`;
DPP is invalid.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:463-476 @ e74d2436 -/
def ldexpGfx942Prologue (flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  if flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
  let flags ← strictPrologue flags
  if inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- An FP32 LDEXP Wave32 entry: `strictPrologue` and DPP routing of A (gfx12, gfx11), or the gfx942
prologue; then `ldexpF32`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:320-339 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:390-409 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:460-477 @ e74d2436 -/
def ldexpF32Entry (t : LdexpTarget) (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  if t == .gfx942 then
    ldexpF32 t (← ldexpGfx942Prologue flags inst) exec inst d a b
  else
    let flags ← strictPrologue flags
    Dpp.dispatch exec inst a fun inst exec a => ldexpF32 t flags exec inst d a b

/-- An FP64 LDEXP Wave32 entry: `strictPrologue` with DPP invalid (gfx12, gfx11), or the gfx942
prologue; then `ldexpF64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:344-359 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:428-443 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:502-519 @ e74d2436 -/
def ldexpF64Entry (t : LdexpTarget) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vector (Vgpr 32) 2) (b : Vgpr 32) : Except RjError (PairResult 32) := do
  if t == .gfx942 then
    ldexpF64 t (← ldexpGfx942Prologue flags inst) exec inst d a b
  else
    let flags ← strictPrologue flags
    if inst >>> 32 != 0 then throw .invalidFlags
    ldexpF64 t flags exec inst d a b

/-- The prologue of the Wave64 LDEXP entries: resolution to strict and reserved semantics (gfx12,
gfx11; FP-status semantics are rejected by the Wave32 validation call), or the gfx942 prologue,
whose Wave64 template receives the requested flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:364-372 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:480-499 @ e74d2436 -/
def ldexpWave64Prologue (t : LdexpTarget) (flags inst : BitVec 64) :
    Except RjError (BitVec 64) := do
  if t == .gfx942 then
    let _ ← ldexpGfx942Prologue flags inst
    return flags
  else resolveAndValidate flags semStrict

/-- An FP32 LDEXP Wave64 entry: `ldexpWave64Prologue`, then `ldexp_wave64<false>`, which runs the
Wave32 entry on EXEC 0 and on each half (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:260-306 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:364-372 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:414-423 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:480-499 @ e74d2436 -/
def ldexpF32Wave64Entry (t : LdexpTarget) (flags inst exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags ← ldexpWave64Prologue t flags inst
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => ldexpF32Entry t flags inst exec (d.half h) (a.half h) (b.half h))
    BinaryResult.ofHalves

/-- An FP64 LDEXP Wave64 entry: `ldexpWave64Prologue`; the Wave32 entry validates on EXEC 0; an
empty EXEC changes nothing; then `ldexpF64` per half with resolved flags and the half's 32-bit
controls.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:260-306 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:377-385 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:448-457 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:522-541 @ e74d2436 -/
def ldexpF64Wave64Entry (t : LdexpTarget) (flags inst exec : BitVec 64) (d a : Vector (Vgpr 64) 2)
    (b : Vgpr 64) : Except RjError (PairResult 64) := do
  let flags ← ldexpWave64Prologue t flags inst
  let _ ← ldexpF64Entry t flags inst 0 (vgprsHalf d 0) (vgprsHalf a 0) (b.half 0)
  if exec == 0 then return .unchanged d
  let flags := resolveCompatibility flags semStrict
  let half (h : Nat) : Except RjError (PairResult 32) :=
    ldexpF64 t flags (execHalf exec h) (Dpp.halfWaveFlags inst h &&& 0xffffffff) (vgprsHalf d h)
      (vgprsHalf a h) (b.half h)
  return PairResult.ofHalves (← half 0) (← half 1)

/-- gfx950 FP32 LDEXP, Wave32: the gfx11 entry validates on EXEC 0; requested strict semantics with
DPP are unsupported; then the gfx11 entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:543-556 @ e74d2436 -/
def ldexpF32Gfx950 (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let _ ← ldexpF32Entry .rdna3 flags inst 0 d a b
  if requestedMode2 && inst >>> 32 != 0 then throw .unsupportedSemantics
  ldexpF32Entry .rdna3 flags inst exec d a b

/-- gfx950 FP32 LDEXP, Wave64: the gfx11 Wave32 entry validates on EXEC 0; requested strict
semantics with DPP are unsupported; then the gfx11 Wave64 entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:558-571 @ e74d2436 -/
def ldexpF32Gfx950Wave64 (flags inst exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let _ ← ldexpF32Entry .rdna3 flags inst 0 (d.half 0) (a.half 0) (b.half 0)
  if requestedMode2 && inst >>> 32 != 0 then throw .unsupportedSemantics
  ldexpF32Wave64Entry .rdna3 flags inst exec d a b

/-! ## FP32/FP64 FREXP_EXP -/

/-- The FP32 frexp exponent: `field - 126` for normals, `-117 - clz(magnitude)` for preserved
subnormals, else 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:63-71 @ e74d2436 -/
def frexpExpF32 (bits : BitVec 32) (flushIn : Bool) : BitVec 32 :=
  let mag := (bits &&& 0x7fffffff).toNat
  let field := mag >>> 23
  BitVec.ofInt 32 <|
    if field ≠ 0 && field ≠ 255 then (field : Int) - 126
    else if field = 0 && mag ≠ 0 && !flushIn then (bitLen mag : Int) - 149
    else 0

/-- The FP64 frexp exponent: `field - 1022` for normals, `-1010 - clz64(magnitude)` for preserved
subnormals, else 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:52-62 @ e74d2436 -/
def frexpExpF64 (bits : BitVec 64) (flushIn : Bool) : BitVec 32 :=
  let mag := (bits &&& 0x7fffffffffffffff).toNat
  let field := mag >>> 52
  BitVec.ofInt 32 <|
    if field ≠ 0 && field ≠ 2047 then (field : Int) - 1022
    else if field = 0 && mag ≠ 0 && !flushIn then (bitLen mag : Int) - 1074
    else 0

/-- Validation of the `frexp_exp` template (32-bit controls: ABS/NEG of A, OMOD, CLAMP; guest IEEE
and flushing).
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:22-29 @ e74d2436 -/
def frexpCheck (flags inst : BitVec 64) : Except RjError Unit :=
  validate flags ((inst &&& 0xffffffff) &&& ~~~(aluNegA ||| aluAbsA ||| aluOmodHalf ||| aluClamp))
    (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)

/-- `frexp_exp<false>`: validation, an empty EXEC changes nothing, then the exponent of every
active lane (modifiers do not change it).
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:19-81 @ e74d2436 -/
def frexpF32 (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64) (d a : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  frexpCheck flags inst
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  return ⟨Vgpr.mapExec exec d fun i => frexpExpF32 a[i] g.flushIn, exec, 0⟩

/-- `frexp_exp<true>`: A in two VGPRs (low word first), D one VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:19-81 @ e74d2436 -/
def frexpF64 (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64) (d : Vgpr 32)
    (a : Vector (Vgpr 32) 2) : Except RjError (BinaryResult 32) := do
  frexpCheck flags inst
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  return ⟨Vgpr.mapExec exec d fun i =>
    let input : BitVec 64 := a[1][i] ++ a[0][i]
    frexpExpF64 input g.flushIn, exec, 0⟩

/-- The FP32 FREXP_EXP Wave32 entry: gfx12 is `strictPrologue` and DPP routing of A; gfx11 is
`strictPrologue`, then the gfx12 entry without DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:99-134 @ e74d2436 -/
def frexpF32Entry (gfx12 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let flags ← strictPrologue flags
  let flags := if gfx12 then flags else flags &&& ~~~fpDx10ClampOff
  Dpp.dispatch exec inst a fun inst exec a => frexpF32 flags exec inst d a

/-- The FP64 FREXP_EXP Wave32 entry: gfx12 is `strictPrologue` with DPP invalid; gfx11 resolves
and validates the semantics, then runs the gfx12 entry without DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:139-154 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:234-243 @ e74d2436 -/
def frexpF64Entry (gfx12 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d : Vgpr 32)
    (a : Vector (Vgpr 32) 2) : Except RjError (BinaryResult 32) := do
  let flags ←
    if gfx12 then pure flags
    else pure ((← resolveAndValidate flags semStrict) &&& ~~~fpDx10ClampOff)
  let flags ← strictPrologue flags
  if inst >>> 32 != 0 then throw .invalidFlags
  frexpF64 flags exec inst d a

/-- The FP32 FREXP_EXP Wave64 entry: resolution and reserved semantics, then `frexp_exp_wave64`
over the Wave32 entry of the same target.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:160-216 @ e74d2436 -/
def frexpF32Wave64Entry (gfx12 : Bool) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags ← resolveAndValidate flags semStrict
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => frexpF32Entry gfx12 flags inst exec (d.half h) (a.half h))
    BinaryResult.ofHalves

/-- The FP64 FREXP_EXP Wave64 entry: resolution and reserved semantics (gfx11 then drops
DX10_CLAMP_OFF), then `frexp_exp_wave64<true>` over the gfx12 Wave32 entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:160-188 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:221-229 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/frexp_exp.cpp:248-257 @ e74d2436 -/
def frexpF64Wave64Entry (gfx12 : Bool) (flags inst exec : BitVec 64) (d : Vgpr 64)
    (a : Vector (Vgpr 64) 2) : Except RjError (BinaryResult 64) := do
  let flags ← resolveAndValidate flags semStrict
  let flags := if gfx12 then flags else flags &&& ~~~fpDx10ClampOff
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => frexpF64Entry true flags inst exec (d.half h) (vgprsHalf a h))
    BinaryResult.ofHalves

/-! ## FP16 LDEXP and FREXP_EXP -/

namespace Exponent

/-- FP16 CLAMP of an LDEXP result (`half_fma_clamp`): negatives and NaNs become `+0`, values above
1.0 become 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:74-77 @ e74d2436 -/
def halfFmaClamp (v : BitVec 16) : BitVec 16 :=
  if v &&& 0x8000 != 0 || v &&& 0x7fff > 0x7c00 then 0 else if v > 0x3c00 then 0x3c00 else v

end Exponent

/-- The rounding of `half_fma_narrow`: the guest rounding, gradual underflow, and overflow to
infinity (nearest, or directed away from zero) or the largest finite value (toward zero, or
FP16_OVFL saturation).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:32-57 @ e74d2436 -/
def halfNarrowOpts (g : GuestFp) : RoundOpts :=
  { mode := g.rounding, overflow := if g.fp16Ovfl then .saturate else .ieee }

/-- `half_fma_narrow` of an exact FP64 value; `none` is an infinity of sign `neg`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:32-57 @ e74d2436 -/
def halfNarrow (g : GuestFp) (x : Option Exact) (neg : Bool) : BitVec 16 :=
  match x with
  | some x => (round .f16 (halfNarrowOpts g) x).bits
  | none => Format.f16.overflowBits (halfNarrowOpts g) neg

/-- One lane of the exact FP16 LDEXP (`ldexp_rounded`): ABS and NEG of the selected A half; NaN and
infinity pass (signaling NaNs quieted when `quiet`) with CLAMP unless DX10_CLAMP_OFF keeps a NaN;
otherwise input flushing, the exact `a * 2^clamp(b, -64, 64)` with B the selected signed half,
tininess before rounding, `half_fma_narrow`, output flushing of tiny results, OMOD on the rounded
result (a tiny result becomes `+0`, results below 2^-14 after scaling signed zeros) and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:20-86 @ e74d2436 -/
def ldexpRoundedF16 (g : GuestFp) (inst : BitVec 64) (quiet : Bool) (a b : BitVec 32) :
    BitVec 16 :=
  let bits := Select.halfOf a (inst &&& aluHighA != 0)
  let bits := if inst &&& aluAbsA != 0 then bits &&& 0x7fff else bits
  let bits := if inst &&& aluNegA != 0 then bits ^^^ 0x8000 else bits
  let mag := bits &&& 0x7fff
  if mag ≥ 0x7c00 then
    let encoded := bits ||| (if mag > 0x7c00 && quiet then 0x200 else 0)
    if inst &&& aluClamp != 0 && !(mag > 0x7c00 && g.dx10ClampOff) then
      Exponent.halfFmaClamp encoded
    else encoded
  else
    let bits := Select.flushF16 g.flushIn bits
    let exponent := max (-64) (min 64 (Select.halfOf b (inst &&& aluHighB != 0)).toInt)
    let value := (Format.f16.finiteValue bits).scale exponent
    let tiny := value.cmpAbs (.pow2 (-14)) == .lt
    let encoded := halfNarrow g (some value) false
    let encoded := if tiny && g.flushOut then encoded &&& 0x8000 else encoded
    let omod := omodField inst
    let encoded :=
      if omod ≠ 0 then
        let k : Int := if omod = 1 then 1 else if omod = 2 then 2 else -1
        if tiny then 0
        else if encoded &&& 0x7fff == 0x7c00 then halfNarrow g none (encoded &&& 0x8000 != 0)
        else
          let scaled := (Format.f16.finiteValue encoded).scale k
          let narrowed := halfNarrow g (some scaled) false
          if scaled.cmpAbs (.pow2 (-14)) == .lt then narrowed &&& 0x8000 else narrowed
      else encoded
    if inst &&& aluClamp != 0 then Exponent.halfFmaClamp encoded else encoded

/-- One lane of the loose FP16 LDEXP (the scalar loop of `half_exponent<true, GuestDenormals>`):
guest input flushing when `guest`; host `ldexpf` (`Host.ldexp`) of the widened, modified A by the
clamped signed B; with OMOD a value below 2^-14 becomes `+0`, else it is rounded to FP16 first;
`alu_output_f16` (CLAMP keeps a NaN under DX10_CLAMP_OFF) and `float_to_f16` (saturating under
FP16_OVFL); output flushing of values tiny before rounding when `guest`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:179-210 @ e74d2436 -/
def ldexpLooseF16 (g : GuestFp) (guest : Bool) (inst : BitVec 64) (a b : BitVec 32) : BitVec 16 :=
  let bits := Select.halfOf a (inst &&& aluHighA != 0)
  let bits := if guest then Select.flushF16 g.flushIn bits else bits
  let exponent := max (-64) (min 64 (Select.halfOf b (inst &&& aluHighB != 0)).toInt)
  let value := Host.ldexp .f32 (aluInputBits (f16ToF32 bits) inst) exponent
  let tinyBefore := value &&& 0x7fffffff < 0x38800000
  let value :=
    if inst &&& aluOmodHalf != 0 then
      (if tinyBefore then 0 else f16ToF32 (floatToF16 value g.fp16Ovfl))
    else value
  let modifiers := if g.dx10ClampOff && isNaNF32 value then inst &&& ~~~aluClamp else inst
  let result := floatToF16 (aluOutputF16 false value modifiers) g.fp16Ovfl
  if guest && g.flushOut && tinyBefore then result &&& 0x8000 else result

/-- The FP16 frexp exponent: `field - 14` for normals, `-24 + bitLength(fraction)` for preserved
subnormals, else 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:211-226 @ e74d2436 -/
def frexpExpF16 (bits : BitVec 16) (flushIn : Bool) : BitVec 16 :=
  let field := ((bits >>> 10) &&& 31).toNat
  let fraction := (bits &&& 1023).toNat
  BitVec.ofInt 16 <|
    if field = 31 || bits &&& 0x7fff == 0 || (field = 0 && flushIn) then 0
    else if field = 0 then -24 + (bitLen fraction : Int)
    else (field : Int) - 14

/-- `half_exponent<Ldexp>` at CPU level 0: DPP routing of A; validation (ABS/NEG of A, OMOD, CLAMP,
`ALU_HIGH_A/D`, and `ALU_HIGH_B` for LDEXP; guest IEEE and flushing, rounding for LDEXP,
DX10_CLAMP_OFF on RDNA3); the RDNA3 OMOD gate for LDEXP; an empty EXEC changes nothing; LDEXP in
exact modes or with guest rounding is `ldexpRoundedF16`, otherwise `ldexpLooseF16` (the
guest-denormal variant, `ldexp_guest`, when the guest flushes or turns DX10 clamping off);
FREXP_EXP is `frexpExpF16`. The result goes to the half of D that `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:93-244 @ e74d2436 -/
def halfExponent (ldexp rdna3 forceQuiet : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  Dpp.dispatch exec inst a fun inst exec a => do
    let known := aluAbsA ||| aluNegA ||| aluOmodHalf ||| aluClamp ||| aluHighA ||| aluHighD |||
      if ldexp then aluHighB else 0
    validate flags (inst &&& 0xffffffff &&& ~~~known)
      (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
        (if ldexp then fpRoundMask else 0) ||| if rdna3 then fpDx10ClampOff else 0)
    let g := GuestFp.ofFlags flags
    let inst := if rdna3 && ldexp then rdna3OutputModifiers g inst else inst
    if exec == 0 then return .unchanged d
    let lane : Fin 32 → BitVec 16 :=
      if ldexp then
        if isExact flags || flags &&& fpRoundMask != 0 then
          let quiet := forceQuiet || !rdna3 || g.ieee || !isExact flags
          fun i => ldexpRoundedF16 g inst quiet a[i] b[i]
        else
          let guest := flags &&& (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
            fpDx10ClampOff) != 0
          fun i => ldexpLooseF16 g guest inst a[i] b[i]
      else fun i => frexpExpF16 (Select.halfOf a[i] (inst &&& aluHighA != 0)) g.flushIn
    let high := inst &&& aluHighD != 0
    return ⟨Vgpr.mapExec exec d fun i => Select.writeHalf d[i] high (lane i), exec, 0⟩

/-- `half_exponent_wave64<Ldexp>` (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:246-273 @ e74d2436 -/
def halfExponentWave64 (ldexp rdna3 forceQuiet : Bool) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => halfExponent ldexp rdna3 forceQuiet flags exec inst (d.half h) (a.half h)
      (b.half h))
    BinaryResult.ofHalves

/-- The FP16 LDEXP prologue: gfx942 rejects requested strict semantics; then `strictPrologue`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:410-424 @ e74d2436 -/
def ldexpF16Prologue (t : LdexpTarget) (flags : BitVec 64) : Except RjError (BitVec 64) := do
  if t == .gfx942 && flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
  strictPrologue flags

/-- An FP16 LDEXP Wave32 entry: `ldexpF16Prologue`, then `half_exponent<true>` (RDNA3 rules for
gfx11 and gfx942; gfx942 always quiets signaling NaNs).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:280-292 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:348-360 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:410-426 @ e74d2436 -/
def ldexpF16Entry (t : LdexpTarget) (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  halfExponent true t.isRdna3 t.isCdna (← ldexpF16Prologue t flags) exec inst d a b

/-- An FP16 LDEXP Wave64 entry: `ldexpF16Prologue`, then `half_exponent_wave64<true>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:314-326 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:365-377 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:429-445 @ e74d2436 -/
def ldexpF16Wave64Entry (t : LdexpTarget) (flags inst exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  halfExponentWave64 true t.isRdna3 t.isCdna (← ldexpF16Prologue t flags) exec inst d a b

/-- gfx950 FP16 LDEXP prologue: `strictPrologue`; `half_exponent<true>` (RDNA3) validates on
EXEC 0; requested strict semantics with DPP are unsupported. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:447-467 @ e74d2436 -/
def ldexpF16Gfx950Prologue (flags inst : BitVec 64) (d a b : Vgpr 32) :
    Except RjError (BitVec 64) := do
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags ← strictPrologue flags
  let _ ← halfExponent true true false flags 0 inst d a b
  if requestedMode2 && inst >>> 32 != 0 then throw .unsupportedSemantics
  return flags

/-- gfx950 FP16 LDEXP, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:447-467 @ e74d2436 -/
def ldexpF16Gfx950 (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  halfExponent true true false (← ldexpF16Gfx950Prologue flags inst d a b) exec inst d a b

/-- gfx950 FP16 LDEXP, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:469-489 @ e74d2436 -/
def ldexpF16Gfx950Wave64 (flags inst exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags ← ldexpF16Gfx950Prologue flags inst (d.half 0) (a.half 0) (b.half 0)
  halfExponentWave64 true true false flags exec inst d a b

/-- The FP16 FREXP_EXP Wave32 entry: gfx12 is `strictPrologue`, then `half_exponent<false>`; gfx11
resolves and validates the semantics, then runs the gfx12 entry without DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:297-309 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:382-393 @ e74d2436 -/
def frexpF16Entry (gfx12 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let flags ←
    if gfx12 then pure flags
    else pure ((← resolveAndValidate flags semStrict) &&& ~~~fpDx10ClampOff)
  halfExponent false false false (← strictPrologue flags) exec inst d a a

/-- The FP16 FREXP_EXP Wave64 entry: as `frexpF16Entry`, then `half_exponent_wave64<false>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:331-343 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:398-407 @ e74d2436 -/
def frexpF16Wave64Entry (gfx12 : Bool) (flags inst exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags ←
    if gfx12 then pure flags
    else pure ((← resolveAndValidate flags semStrict) &&& ~~~fpDx10ClampOff)
  halfExponentWave64 false false false (← strictPrologue flags) exec inst d a a

/-! ## Examples -/

/-- FP32 LDEXP: scaling, overflow per rounding, subnormal rounding (ties to even, outward), signed
zero for flushed results, quieting, the ±4096 clamp. -/
theorem ldexpBits_examples :
    Exponent.ldexpBits .f32 0x3f800000 1 (.ofFlags 0) false true = 0x40000000 ∧
    Exponent.ldexpBits .f32 0x3f800000 128 (.ofFlags 0) false true = 0x7f800000 ∧
    Exponent.ldexpBits .f32 0x3f800000 128 (.ofFlags fpRoundZero) false true = 0x7f7fffff ∧
    Exponent.ldexpBits .f32 0x3fc00000 (-150) (.ofFlags 0) false true = 0x00000001 ∧
    Exponent.ldexpBits .f32 0x3f800000 (-150) (.ofFlags 0) false true = 0x00000000 ∧
    Exponent.ldexpBits .f32 0x3f800000 (-150) (.ofFlags fpRoundUp) false true = 0x00000001 ∧
    Exponent.ldexpBits .f32 0xbf800000 (-130) (.ofFlags 0) true true = 0x80000000 ∧
    Exponent.ldexpBits .f32 0x7f800001 3 (.ofFlags 0) false true = 0x7fc00001 ∧
    Exponent.ldexpBits .f32 0x00000001 100000 (.ofFlags 0) false true = 0x7f800000 ∧
    Exponent.ldexpBits .f64 0x3ff0000000000000 (-1075) (.ofFlags 0) false true = 0 := by
  decide +kernel

/-- FREXP_EXP: normals, subnormals (preserved and flushed), specials. -/
theorem frexp_examples :
    frexpExpF32 0x3f800000 false = 1 ∧ frexpExpF32 0x00000001 false = BitVec.ofInt 32 (-148) ∧
    frexpExpF32 0x00000001 true = 0 ∧ frexpExpF32 0x7f800000 false = 0 ∧
    frexpExpF64 0x0000000000000001 false = BitVec.ofInt 32 (-1073) ∧
    frexpExpF16 0x3c00 false = 1 ∧ frexpExpF16 0x0001 false = BitVec.ofInt 16 (-23) ∧
    frexpExpF16 0x7c00 false = 0 := by
  decide +kernel

/-- Exact FP16 LDEXP: scaling, overflow and saturation, subnormal rounding, flushing, OMOD,
signaling-NaN quieting. -/
theorem ldexpRoundedF16_examples :
    ldexpRoundedF16 (.ofFlags 0) 0 true 0x3c00 1 = 0x4000 ∧
    ldexpRoundedF16 (.ofFlags 0) 0 true 0x3c00 16 = 0x7c00 ∧
    ldexpRoundedF16 (.ofFlags fp16Ovfl) 0 true 0x3c00 16 = 0x7bff ∧
    ldexpRoundedF16 (.ofFlags 0) 0 true 0x3e00 0xffe7 = 0x0001 ∧
    ldexpRoundedF16 (.ofFlags fpFlushOutputDenormals) 0 true 0x3c00 0xfff0 = 0x0000 ∧
    ldexpRoundedF16 (.ofFlags 0) aluOmod2 true 0x3c00 0 = 0x4000 ∧
    ldexpRoundedF16 (.ofFlags 0) 0 true 0x7d00 0 = 0x7f00 ∧
    ldexpRoundedF16 (.ofFlags 0) 0 false 0x7d00 0 = 0x7d00 := by
  decide +kernel

end RjArith.Amdgpu.Fp
