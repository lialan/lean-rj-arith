-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Half
import RjArith.Float.FmaInteger

/-!
# FP16 FMA, packed FP16 FMA and half MAD

The kernels of `src/fp/half_fma.cpp` (FP16 FMA, FMAC, FMAMK and FMAAK for gfx11 and gfx12),
`src/fp/packed_fma.cpp` (packed FP16 FMA and FMAC for gfx11, gfx12, gfx942 and gfx950) and
`src/fp/half_mad.cpp` (legacy half MAD/MAC with its rounded FP32 intermediate, and the two
separately rounded models of gfx90a and gfx950), Wave32 and Wave64, at CPU level 0.

- `halfFmaValue` is `half_fma_value<Rdna3>`: source modifiers, the exceptional operands, then the
  exact `a * b + c` as a round-to-odd FP64 intermediate (`fma_finite_round_odd`, computed here as
  `RjArith.Float.Exact.roundOdd 53` of the exact value), narrowed to FP16 in the guest rounding
  mode (`halfFmaNarrow`), with saturation, output flushing, OMOD and CLAMP, and the FP-status
  causes of gfx12 reporting.
- `halfFma` is the `run<Operands, Rdna3>` template (DPP routing of A for register forms,
  validation, the RDNA3 OMOD gate, the reporting domain), `packedFma` is packed FMA's
  `run<Rdna3, Accumulate, Cdna>` (with the CDNA SDWA finalization), and `halfMad`/`halfMadGfx950`
  are the half MAD templates; the separately rounded models call the FP16 MUL and ADD entry kernels
  of `RjArith.Amdgpu.Fp.Half` as upstream calls the public entries.

Kernels return a `BinaryResult`: the destination, the lanes the call may write and the exception
causes to OR into the status word.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:1-466 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:21-201 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:1-390 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:1-274 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.HalfFma
open RjArith.Float RjArith.Amdgpu.Fp.Half
open RjArith.Amdgpu.Math (f16ToF32 f32ToF16 halfFmaNarrow)
open RjArith.Amdgpu.Fp.Select (halfOf writeHalf)
open RjArith.Amdgpu.Fp.Exponent (halfFmaClamp)

/-! ## Shared helpers -/

/-- A Wave32 of zero words (upstream's zero-initialized staging arrays). -/
def zeroVgpr32 : Vgpr 32 := Vector.replicate 32 0

/-- A Wave32 of all-ones EXEC (`~0U`). -/
def allLanes32 : BitVec 32 := BitVec.allOnes 32

/-- The OR of `causes i` over the active lanes of `exec`. -/
def orActive {n : Nat} (exec : BitVec n) (causes : Fin n → BitVec 32) : BitVec 32 :=
  (List.finRange n).foldl (init := 0) fun c i => if exec[i.val] then c ||| causes i else c

/-! ## `half_fma_value` -/

/-- Whether required FP-status reporting is outside the FP16 FMA domain
(`half_fma_reporting_unsupported`): strict-with-status semantics on RDNA3, or with input or output
flushing or a directed guest rounding.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:21-27 @ e74d2436 -/
def halfFmaReportingUnsupported (flags : BitVec 64) (rdna3 : Bool) : Bool :=
  flags &&& semanticsMask == semStrictWithFpStatus &&
    (rdna3 || flags &&& (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpRoundMask) != 0)

/-- The finite `a * b + c` of FP16 sources as upstream's round-to-odd FP64 intermediate
(`fma_finite_round_odd` of the widened sources): the exact value rounded to odd at 53 bits (all
values lie in FP64's normal range); exact zeros follow IEEE 754 in `rm` (matching zero terms keep
their sign, cancellation gives `-0` only toward −∞), which is upstream's integer zero rule followed
by its `rounding == 2` correction. Upstream's integer algorithm computes these bits for nonzero
results (`halfFmaIntermediate_eq_fmaFiniteRoundOdd`). Narrowing its value in any mode equals
rounding the exact value (`RjArith.Float.round_f64_roundOdd_fma_f16`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma_integer.h:26-87 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:142-151 @ e74d2436 -/
def halfFmaIntermediate (rm : RoundingMode) (a b c : BitVec 16) : BitVec 64 :=
  let x := Exact.fma rm (Format.f16.finiteValue a) (Format.f16.finiteValue b)
    (Format.f16.finiteValue c)
  (round .f64 {} (Exact.roundOdd 53 x)).bits

/-- P37: for finite sources with a nonzero exact `a * b + c`, `halfFmaIntermediate` is upstream's
integer `fma_finite_round_odd` (`RjArith.Float.fmaFiniteRoundOdd`) of the sources widened by
`f16_to_float` (`Host.convert .f16 .f32` on finite values). An exact zero is `+0` there and gets
its sign from `half_fma_value` afterwards.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:147-148 @ e74d2436 -/
theorem halfFmaIntermediate_eq_fmaFiniteRoundOdd (rm : RoundingMode) {a b c : BitVec 16}
    (ha : Format.f16.isFinite a = true) (hb : Format.f16.isFinite b = true)
    (hc : Format.f16.isFinite c = true)
    (hs : (Exact.fma rm (Format.f16.finiteValue a) (Format.f16.finiteValue b)
      (Format.f16.finiteValue c)).sig ≠ 0) :
    halfFmaIntermediate rm a b c = fmaFiniteRoundOdd (Host.convert .f16 .f32 a)
      (Host.convert .f16 .f32 b) (Host.convert .f16 .f32 c) :=
  (fmaFiniteRoundOdd_eq_of_equiv rm (finiteValue_convert_f16_f32 ha)
    (finiteValue_convert_f16_f32 hb) (finiteValue_convert_f16_f32 hc) hs).symm

/-- One FP16 FMA (`half_fma_value<Rdna3>`), returning the result and, when `report` (the lane
reports FP status), its causes. Per source: ABS, NEG, input flushing. A CLAMP suppresses every
cause. Invalid: 0 × ∞, any signaling NaN, ∞ − ∞; else input-denormal for a subnormal source without
NaNs. Exceptional values: 0 × ∞ gives `0xfe00`; then the first NaN (quieted unless RDNA3 runs
without IEEE mode); infinite products (∞ − ∞ gives `0xfe00`); an infinite C; CLAMP applies unless
RDNA3 keeps a NaN under DX10_CLAMP_OFF. Finite values: the round-to-odd intermediate
(`halfFmaIntermediate`) narrowed in the guest mode; overflow (inexact without OMOD), the
`roundingCauses` classification without OMOD, and OMOD ×2/×4 overflow; FP16_OVFL saturation;
output flushing (tininess after rounding) without OMOD; with OMOD a tiny result becomes `+0`,
halving the smallest normal binade keeps the sign only, other finite results are scaled exactly
and narrowed again; CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:79-201 @ e74d2436 -/
def halfFmaValue (rdna3 : Bool) (a b c : BitVec 16) (inst : BitVec 64) (g : GuestFp)
    (report : Bool) : BitVec 16 × BitVec 32 :=
  let input (x : BitVec 16) (i : Nat) : BitVec 16 :=
    let x := if inst &&& (aluAbsA <<< i) != 0 then x &&& 0x7fff else x
    let x := if inst &&& (aluNegA <<< i) != 0 then x ^^^ 0x8000 else x
    if g.flushIn && x &&& 0x7fff < 0x400 then x &&& 0x8000 else x
  let a := input a 0
  let b := input b 1
  let c := input c 2
  let quietNaN := !rdna3 || g.ieee
  let ma := a &&& 0x7fff
  let mb := b &&& 0x7fff
  let mc := c &&& 0x7fff
  let aNaN : Bool := ma > 0x7c00
  let bNaN : Bool := mb > 0x7c00
  let cNaN : Bool := mc > 0x7c00
  let nan := aNaN || bNaN || cNaN
  let invalidProduct := (ma == 0 && mb == 0x7c00) || (mb == 0 && ma == 0x7c00)
  let oppositeInfinities := !nan && (ma == 0x7c00 || mb == 0x7c00) && mc == 0x7c00 &&
    (a ^^^ b ^^^ c) &&& 0x8000 != 0
  let report := report && inst &&& aluClamp == 0
  let subnormal (m : BitVec 16) : Bool := m != 0 && m < 0x400
  let inputCauses : BitVec 32 :=
    if !report then 0
    else if invalidProduct || (aNaN && ma &&& 0x200 == 0) || (bNaN && mb &&& 0x200 == 0) ||
        (cNaN && mc &&& 0x200 == 0) || oppositeInfinities then exceptionInvalid
    else if !nan && (subnormal ma || subnormal mb || subnormal mc) then exceptionInputDenorm
    else 0
  let exceptional : BitVec 16 :=
    if invalidProduct then 0xfe00
    else if nan then (if aNaN then a else if bNaN then b else c) ||| (if quietNaN then 0x200 else 0)
    else if ma == 0x7c00 || mb == 0x7c00 then
      if oppositeInfinities then 0xfe00 else ((a ^^^ b) &&& 0x8000) ||| 0x7c00
    else if mc == 0x7c00 then c
    else 0
  if exceptional != 0 then
    let keepNaN := rdna3 && g.dx10ClampOff && exceptional &&& 0x7fff > 0x7c00
    (if inst &&& aluClamp != 0 && !keepNaN then halfFmaClamp exceptional else exceptional,
      inputCauses)
  else
    let rm := g.rounding
    let saturate := g.fp16Ovfl
    let bits := halfFmaIntermediate rm a b c
    let result := halfFmaNarrow bits false rm
    let omod := omodField inst
    let causes : BitVec 32 :=
      if !report then 0
      else
        let rounded := if rm != .nearestEven then halfFmaNarrow bits false else result
        let magnitude := rounded &&& 0x7fff
        let main : BitVec 32 :=
          if magnitude == 0x7c00 then
            exceptionOverflow ||| (if omod ≠ 0 then 0 else exceptionInexact)
          else if omod = 0 then
            (roundingCauses .f16 rm (Format.f64.finiteValue bits) rounded).causes
          else 0
        let scaled : BitVec 32 :=
          if (omod = 1 || omod = 2) && magnitude < 0x7c00 && (magnitude >>> 10).toNat + omod ≥ 31
          then exceptionOverflow else 0
        main ||| scaled
    let saturateBits (r : BitVec 16) : BitVec 16 :=
      if saturate && r &&& 0x7fff == 0x7c00 then (r &&& 0x8000) ||| 0x7bff else r
    let result := saturateBits result
    let result :=
      if omod = 0 && g.flushOut && halfFmaTiny bits result rm then result &&& 0x8000 else result
    let result :=
      if omod = 0 then result
      else
        let magnitude := result &&& 0x7fff
        if halfFmaTiny bits result rm then 0
        else if omod = 3 && magnitude < 0x800 then result &&& 0x8000
        else if magnitude < 0x7c00 then
          saturateBits
            (halfFmaNarrow (Host.mulF64 (f16ToF64 result) (f64OmodScale omod)) saturate rm)
        else result
    (if inst &&& aluClamp != 0 then halfFmaClamp result else result, inputCauses ||| causes)

/-! ## FP16 FMA (`half_fma.cpp`) -/

/-- The operand shapes of the FP16 FMA template (`FmaOperands`): three registers, `A * K + B`
(FMAMK) or `A * B + K` (FMAAK) with a 16-bit literal `K`. -/
inductive HalfFmaOperands where
  | registers
  | multiplyLiteral
  | addLiteral
  deriving DecidableEq, Repr

/-- The body of `run<Operands, Rdna3>` after DPP routing: validation (all FP16 FMA modifiers for
register forms, only the half selectors for literal forms; guest flushing, IEEE and rounding,
DX10_CLAMP_OFF on RDNA3), the RDNA3 OMOD gate, the reporting domain
(`halfFmaReportingUnsupported`), an empty EXEC changes nothing, loose semantics drop the guest
rounding; then every active lane gets `halfFmaValue` in the half `ALU_HIGH_D` selects, and the
causes of the active lanes are reported in strict-with-status semantics.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:21-163 @ e74d2436 -/
def halfFmaBody (ops : HalfFmaOperands) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) (literal : BitVec 16) :
    Except RjError (BinaryResult 32) := do
  let report := reportsFpStatus flags
  let known :=
    if ops == .registers then kFma16InstructionFlags else aluHighA ||| aluHighB ||| aluHighD
  validate flags (inst &&& ~~~known) (kFmaGuestFpFlags ||| if rdna3 then fpDx10ClampOff else 0)
  let inst := if rdna3 then rdna3OutputModifiers (.ofFlags flags) inst else inst
  if report && halfFmaReportingUnsupported flags rdna3 then throw .unsupportedFpStatus
  if exec == 0 then return .unchanged d
  let flags := if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags
  let g := GuestFp.ofFlags flags
  let lane (i : Fin 32) : BitVec 16 × BitVec 32 :=
    let x := halfOf a[i] (inst &&& aluHighA != 0)
    let y := halfOf b[i] (inst &&& aluHighB != 0)
    let (y, z) := match ops with
      | .registers => (y, halfOf c[i] (inst &&& aluHighC != 0))
      | .multiplyLiteral => (literal, y)
      | .addLiteral => (y, literal)
    halfFmaValue rdna3 x y z inst g report
  let results : Vector (BitVec 16 × BitVec 32) 32 := Vector.ofFn lane
  let high := inst &&& aluHighD != 0
  let d := Vgpr.mapExec exec d fun i => writeHalf d[i] high results[i].1
  return ⟨d, exec, if report then orActive exec fun i => results[i].2 else 0⟩

/-- `run<Operands, Rdna3>` on one Wave32: register forms route A through DPP (`execute_dpp`),
literal forms refuse DPP controls; then `halfFmaBody`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:21-40 @ e74d2436 -/
def halfFma (ops : HalfFmaOperands) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) (literal : BitVec 16) :
    Except RjError (BinaryResult 32) :=
  if ops != .registers && inst >>> 32 != 0 then throw .invalidFlags
  else Dpp.dispatch exec inst a fun inst exec a =>
    halfFmaBody ops rdna3 flags exec inst d a b c literal

/-- `run_wave64<Operands, Rdna3>`: validate with EXEC 0, keep D for an empty EXEC, then run the low
and the high half with their own DPP16 rows; causes are ORed.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:165-200 @ e74d2436 -/
def halfFmaWave64 (ops : HalfFmaOperands) (rdna3 : Bool) (flags exec inst : BitVec 64)
    (d a b c : Vgpr 64) (literal : BitVec 16) : Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun k inst exec => halfFma ops rdna3 flags exec inst (d.half k) (a.half k) (b.half k)
      (c.half k) literal)
    BinaryResult.ofHalves

/-- The modifiers FMAC accepts (`known` of the FMAC entries): ABS/NEG of A and B, OMOD, CLAMP and
the A, B and D half selectors. -/
def halfFmacKnown : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluAbsA ||| aluAbsB ||| aluOmodMask ||| aluClamp ||| aluHighA |||
    aluHighB ||| aluHighD

/-- FP16 FMA entries (`rj_arith_v_fma_f16_w32[_gfx12]`): resolve Compatibility to strict, then
`halfFma` on three registers.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:207-213 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:341-347 @ e74d2436 -/
def halfFmaEntry (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) :=
  halfFma .registers rdna3 (resolveCompatibility flags semStrict) exec inst d a b c 0

/-- `halfFmaEntry` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:277-283 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:351-357 @ e74d2436 -/
def halfFmaEntryWave64 (rdna3 : Bool) (flags exec inst : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  halfFmaWave64 .registers rdna3 (resolveCompatibility flags semStrict) exec inst d a b c 0

/-- FP16 FMAC entries on one Wave32: resolve Compatibility to strict; DPP controls re-enter the
entry through `execute_dpp`; validate the FMAC modifiers; `ALU_HIGH_D` also selects the high half
of the accumulator; then `halfFma` with C = D.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:218-243 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:361-388 @ e74d2436 -/
def halfFmacEntry (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  let flags := resolveCompatibility flags semStrict
  Dpp.dispatch exec inst a fun inst exec a => do
    validate flags (inst &&& ~~~halfFmacKnown)
      (kFmaGuestFpFlags ||| if rdna3 then fpDx10ClampOff else 0)
    let inst := if inst &&& aluHighD != 0 then inst ||| aluHighC else inst
    halfFma .registers rdna3 flags exec inst d a b d 0

/-- FP16 FMAC entries on a Wave64: resolve Compatibility to strict, refuse invalid DPP controls,
validate the low 32 bits of the controls, `ALU_HIGH_D` adds `ALU_HIGH_C`, then `halfFmaWave64`
with C = D.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:288-308 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:392-414 @ e74d2436 -/
def halfFmacEntryWave64 (rdna3 : Bool) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let flags := resolveCompatibility flags semStrict
  if inst >>> 32 != 0 && !Dpp.valid inst then throw .invalidFlags
  validate flags ((inst &&& 0xffffffff) &&& ~~~halfFmacKnown)
    (kFmaGuestFpFlags ||| if rdna3 then fpDx10ClampOff else 0)
  let inst := if inst &&& aluHighD != 0 then inst ||| aluHighC else inst
  halfFmaWave64 .registers rdna3 flags exec inst d a b d 0

/-- FP16 FMAMK/FMAAK entries on one Wave32: resolve Compatibility to strict, refuse DPP controls,
then `halfFma` with the literal as B (FMAMK, the register B becoming the addend) or C (FMAAK).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:248-272 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:418-466 @ e74d2436 -/
def halfFmaLiteralEntry (multiply rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) (literal : BitVec 16) :
    Except RjError (BinaryResult 32) := do
  let flags := resolveCompatibility flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  halfFma (if multiply then .multiplyLiteral else .addLiteral) rdna3 flags exec inst d a b d literal

/-- `halfFmaLiteralEntry` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:313-337 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:431-466 @ e74d2436 -/
def halfFmaLiteralEntryWave64 (multiply rdna3 : Bool) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) (literal : BitVec 16) : Except RjError (BinaryResult 64) := do
  let flags := resolveCompatibility flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  halfFmaWave64 (if multiply then .multiplyLiteral else .addLiteral) rdna3 flags exec inst d a b d
    literal

/-! ## Packed FP16 FMA (`packed_fma.cpp`) -/

/-- The template parameters of packed FMA's `run<Rdna3, Accumulate, Cdna>`: RDNA3 NaN and
DX10_CLAMP_OFF rules, FMAC (ordinary ABS/NEG/CLAMP on both halves, the high half reading high
halves), and the CDNA FMAC (gated OMOD and SDWA). -/
structure PackedFma where
  rdna3 : Bool
  accumulate : Bool := false
  cdna : Bool := false
  deriving DecidableEq, Repr

/-- Packed FMA's `run<Rdna3, Accumulate, Cdna>` on one Wave32: validation (packed modifiers, or the
FMAC modifiers; OMOD and SDWA on CDNA), the CDNA OMOD gate, the reporting domain, an empty EXEC
changes nothing, loose semantics drop the guest rounding; then each half of every lane is
`halfFmaValue` with the half's modes (`packed_half_instruction_flags`, or the FMAC modes), SDWA
finalizes both halves, active lanes get the whole word and the causes of active lanes are reported.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:17-115 @ e74d2436 -/
def packedFma (p : PackedFma) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let inst := inst &&& 0xffffffff
  let report := reportsFpStatus flags
  let packedModifiers := pkNegLoA ||| pkNegLoB ||| pkNegLoC ||| pkNegHiA ||| pkNegHiB |||
    pkNegHiC ||| pkClamp ||| pkLoAHigh ||| pkLoBHigh ||| pkLoCHigh ||| pkHiALow ||| pkHiBLow |||
    pkHiCLow
  let fmacModifiers := aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB ||| aluClamp
  let allowed := (if p.accumulate then fmacModifiers else packedModifiers) |||
    (if p.cdna then aluOmodMask ||| aluSdwa else 0)
  validate flags (inst &&& ~~~allowed) (kFmaGuestFpFlags ||| if p.rdna3 then fpDx10ClampOff else 0)
  let inst := if p.cdna then rdna3OutputModifiers (.ofFlags flags) inst else inst
  if report && halfFmaReportingUnsupported flags p.rdna3 then throw .unsupportedFpStatus
  if exec == 0 then return .unchanged d
  let flags := if flags &&& semanticsMask == semLoose then flags &&& ~~~fpRoundMask else flags
  let g := GuestFp.ofFlags flags
  let modes (high : Bool) : BitVec 64 :=
    if p.accumulate then (if high then inst ||| aluHighA ||| aluHighB ||| aluHighC else inst)
    else packedHalfInstructionFlags inst high
  let output := sdwaOutputPolicy g inst
  let lane (i : Fin 32) : BitVec 32 × BitVec 32 :=
    let half (high : Bool) : BitVec 16 × BitVec 32 :=
      let m := modes high &&& ~~~aluSdwa
      halfFmaValue p.rdna3 (halfOf a[i] (m &&& aluHighA != 0)) (halfOf b[i] (m &&& aluHighB != 0))
        (halfOf c[i] (m &&& aluHighC != 0)) m g report
    let (lo, causesLo) := half false
    let (hi, causesHi) := half true
    let word := hi ++ lo
    let word := if inst &&& aluSdwa != 0 then sdwaFinalizePackedF16 word output else word
    (word, causesLo ||| causesHi)
  let results : Vector (BitVec 32 × BitVec 32) 32 := Vector.ofFn lane
  return ⟨Vgpr.mapExec exec d fun i => results[i].1, exec,
    if report then orActive exec fun i => results[i].2 else 0⟩

/-- Packed FMA's `run_wave64`: validate with EXEC 0, keep D for an empty EXEC, then each half;
causes are ORed.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:117-148 @ e74d2436 -/
def packedFmaWave64 (p : PackedFma) (flags exec inst : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun k inst exec => packedFma p flags exec inst (d.half k) (a.half k) (b.half k) (c.half k))
    BinaryResult.ofHalves

/-- The prologue of the packed FMA entries: optionally refuse a requested strict mode (gfx942's
FMAC: inherited Compatibility arithmetic is not CDNA qualification), resolve Compatibility to
strict, reject reserved semantics, refuse DPP controls. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:166-178 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:293-309 @ e74d2436 -/
def packedFmaPrologue (refuseStrict : Bool) (flags inst : BitVec 64) :
    Except RjError (BitVec 64) := do
  if refuseStrict && flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- Packed FMA/FMAC entries on one Wave32 (gfx11, gfx12 and gfx950 FMA; gfx942 FMAC when
`refuseStrict`): `packedFmaPrologue`, then `packedFma` (FMAC passes C = D).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:166-258 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:293-336 @ e74d2436 -/
def packedFmaEntry (p : PackedFma) (refuseStrict : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let flags ← packedFmaPrologue refuseStrict flags inst
  packedFma p flags exec inst d a b c

/-- `packedFmaEntry` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:199-289 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:313-343 @ e74d2436 -/
def packedFmaEntryWave64 (p : PackedFma) (refuseStrict : Bool) (flags exec inst : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let flags ← packedFmaPrologue refuseStrict flags inst
  packedFmaWave64 p flags exec inst d a b c

/-- Packed FMAC entries on one Wave32 (gfx11 and gfx12 FMAC; gfx942's CDNA FMAC when
`refuseStrict`): `packedFmaEntry` with C = D.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:183-194 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:247-258 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:293-309 @ e74d2436 -/
def packedFmacEntry (p : PackedFma) (refuseStrict : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  packedFmaEntry p refuseStrict flags exec inst d a b d

/-- `packedFmacEntry` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:216-227 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:278-289 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:313-329 @ e74d2436 -/
def packedFmacEntryWave64 (p : PackedFma) (refuseStrict : Bool) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) :=
  packedFmaEntryWave64 p refuseStrict flags exec inst d a b d

/-- The CDNA packed FMAC of gfx950 (`packedFmaEntry`'s parameters with C = D): the prologue, a
validation run with EXEC 0, a requested strict mode refuses SDWA, then the CDNA FMAC.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:345-366 @ e74d2436 -/
def pkFmacGfx950 (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64) (d a b : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let p : PackedFma := { rdna3 := true, accumulate := true, cdna := true }
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags ← packedFmaPrologue false flags inst
  let _ ← packedFma p flags 0 inst d a b d
  if requestedMode2 && inst &&& aluSdwa != 0 then throw .unsupportedSemantics
  packedFma p flags exec inst d a b d

/-- `pkFmacGfx950` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:368-390 @ e74d2436 -/
def pkFmacGfx950Wave64 (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let p : PackedFma := { rdna3 := true, accumulate := true, cdna := true }
  let requestedMode2 := flags &&& semanticsMask == semStrict
  let flags ← packedFmaPrologue false flags inst
  let _ ← packedFma p flags 0 inst (d.half 0) (a.half 0) (b.half 0) (d.half 0)
  if requestedMode2 && inst &&& aluSdwa != 0 then throw .unsupportedSemantics
  packedFmaWave64 p flags exec inst d a b d

/-! ## Half MAD (`half_mad.cpp`) -/

/-- `validate_mad`: resolve Compatibility to loose, validate the FP16 FMA modifiers with guest
flushing, IEEE, rounding and DX10_CLAMP_OFF, and refuse strict semantics. Returns the resolved
flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:20-33 @ e74d2436 -/
def validateMad (flags mode : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (mode &&& ~~~kFma16InstructionFlags) (kFmaGuestFpFlags ||| fpDx10ClampOff)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  return flags

/-- The selected half of a source with ABS and NEG, payloads untouched (`input_half`); `mode`
holds the operand's modifiers at operand A's positions.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:35-45 @ e74d2436 -/
def madInputHalf (word : BitVec 32) (mode : BitVec 64) : BitVec 16 :=
  let bits := halfOf word (mode &&& aluHighA != 0)
  let bits := if mode &&& aluAbsA != 0 then bits &&& 0x7fff else bits
  if mode &&& aluNegA != 0 then bits ^^^ 0x8000 else bits

/-- One lane of legacy half MAD: the sources widened to `float`, host `x * y + z` (the product is
exact in FP32, then one FP32 rounding), `float_to_f16` with FP16_OVFL saturation, then
`selection_output` (OMOD and CLAMP of the FP16 result).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:61-69 @ e74d2436 -/
def madLane (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) : BitVec 16 :=
  let x := f16ToF32 (madInputHalf a mode)
  let y := f16ToF32 (madInputHalf b (mode >>> 1))
  let z := f16ToF32 (madInputHalf c (mode >>> 2))
  let value := Host.addF32 (Host.mulF32 x y) z
  selectionOutput .f16 (f32ToF16 value g.fp16Ovfl) mode g

/-- `mad` at CPU level 0: active lanes get `madLane` in the half `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:46-77 @ e74d2436 -/
def mad (g : GuestFp) (exec : BitVec 32) (mode : BitVec 64) (d a b c : Vgpr 32) : Vgpr 32 :=
  Vgpr.mapExec exec d fun i =>
    writeHalf d[i] (mode &&& aluHighD != 0) (madLane g mode a[i] b[i] c[i])

/-- The staged modified source halves of the separately rounded models (low halves of zeroed
words).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:82-86 @ e74d2436 -/
def madStaged (mode : BitVec 64) (a : Vgpr 32) : Vgpr 32 :=
  Vector.ofFn fun i => (madInputHalf a[i] mode).setWidth 32

/-- The destination of an FP16 entry called on all lanes of zeroed staging words; upstream ignores
the entry's return code, so a failing call leaves the zeros. -/
def stagedResult (r : Except RjError (BinaryResult 32)) : Vgpr 32 :=
  match r with
  | .ok r => r.d
  | .error _ => zeroVgpr32

/-- gfx90a's separately rounded MAD (Compatibility): the staged sources, then the FP16 MUL and ADD
entries of gfx11 (`rj_arith_v_mul_f16_w32`, `rj_arith_v_add_f16_w32`) on all lanes in
Compatibility with input and output flushing, then `selection_output` of the sum for active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:78-103 @ e74d2436 -/
def separatelyRoundedMad (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  let x := madStaged mode a
  let y := madStaged (mode >>> 1) b
  let z := madStaged (mode >>> 2) c
  let arithmetic := (flags &&& ~~~semanticsMask) ||| semCompatibility ||| fpFlushInputDenormals |||
    fpFlushOutputDenormals
  let entry (op : BinaryOp) :=
    halfStrictEntry { op, rdna3 := true, exactCapable := true } false arithmetic allLanes32 0
      zeroVgpr32
  let product := stagedResult (entry .mul x y)
  let result := stagedResult (entry .add product z)
  let g := GuestFp.ofFlags flags
  Vgpr.mapExec exec d fun i =>
    writeHalf d[i] (mode &&& aluHighD != 0) (selectionOutput .f16 (halfOf result[i] false) mode g)

/-- The half MAD template `run<Gfx90a>` on one Wave32 (`rj_arith_v_mad[_legacy]_f16_w32[_gfx90a]`):
gfx90a Compatibility selects the separately rounded model (decided before resolution),
`validateMad`, an empty EXEC changes nothing, the RDNA3 OMOD gate, then `separatelyRoundedMad` or
`mad`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:105-124 @ e74d2436 -/
def halfMad (gfx90a : Bool) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let separatelyRounded := gfx90a && flags &&& semanticsMask == semCompatibility
  let flags ← validateMad flags mode
  if exec == 0 then return .unchanged d
  let mode := rdna3OutputModifiers (.ofFlags flags) mode
  let d := if separatelyRounded then separatelyRoundedMad flags exec mode d a b c
    else mad (.ofFlags flags) exec mode d a b c
  return ⟨d, exec, 0⟩

/-- `run<Gfx90a>` on a Wave64: one validation, then each 32-lane block.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:105-124 @ e74d2436 -/
def halfMadWave64 (gfx90a : Bool) (flags exec mode : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let separatelyRounded := gfx90a && flags &&& semanticsMask == semCompatibility
  let flags ← validateMad flags mode
  if exec == 0 then return .unchanged d
  let mode := rdna3OutputModifiers (.ofFlags flags) mode
  let block (k : Nat) : Vgpr 32 :=
    if separatelyRounded then
      separatelyRoundedMad flags (execHalf exec k) mode (d.half k) (a.half k) (b.half k) (c.half k)
    else mad (.ofFlags flags) (execHalf exec k) mode (d.half k) (a.half k) (b.half k) (c.half k)
  return ⟨Vgpr.ofHalves (block 0) (block 1), exec, 0⟩

/-- gfx950's separately rounded MAD: the staged sources, then gfx950's FP16 MUL (no modifiers) and
ADD (the gated OMOD and CLAMP) entries on all lanes in strict semantics with input and output
flushing; active lanes get the low half of the sum.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:126-151 @ e74d2436 -/
def separatelyRoundedMadGfx950 (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  let x := madStaged mode a
  let y := madStaged (mode >>> 1) b
  let z := madStaged (mode >>> 2) c
  let arithmetic := (flags &&& ~~~semanticsMask) ||| semStrict ||| fpFlushInputDenormals |||
    fpFlushOutputDenormals
  let addModifiers := mode &&& (aluOmodMask ||| aluClamp)
  let product := stagedResult (gfx950Binary .mul false arithmetic allLanes32 0 zeroVgpr32 x y)
  let result :=
    stagedResult (gfx950Binary .add false arithmetic allLanes32 addModifiers zeroVgpr32 product z)
  Vgpr.mapExec exec d fun i => writeHalf d[i] (mode &&& aluHighD != 0) (halfOf result[i] false)

/-- The prologue of `run_gfx950`: resolve Compatibility to strict, validate the FP16 FMA modifiers
with guest flushing, IEEE, rounding and DX10_CLAMP_OFF, refuse FP-status reporting. Returns the
resolved flags and whether the separately rounded model runs (exact modes or a guest rounding).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:153-168 @ e74d2436 -/
def halfMadGfx950Prologue (flags mode : BitVec 64) : Except RjError (BitVec 64 × Bool) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~kFma16InstructionFlags) (kFmaGuestFpFlags ||| fpDx10ClampOff)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (flags, isExact flags || (GuestFp.ofFlags flags).rounding != .nearestEven)

/-- `run_gfx950` on one Wave32: the prologue, an empty EXEC changes nothing, the RDNA3 OMOD gate,
then `separatelyRoundedMadGfx950` or `mad`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:153-174 @ e74d2436 -/
def halfMadGfx950 (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64) (d a b c : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  let (flags, exact) ← halfMadGfx950Prologue flags mode
  if exec == 0 then return .unchanged d
  let mode := rdna3OutputModifiers (.ofFlags flags) mode
  let d := if exact then separatelyRoundedMadGfx950 flags exec mode d a b c
    else mad (.ofFlags flags) exec mode d a b c
  return ⟨d, exec, 0⟩

/-- `run_gfx950` on a Wave64: one validation, then each 32-lane block.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:153-174 @ e74d2436 -/
def halfMadGfx950Wave64 (flags exec mode : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let (flags, exact) ← halfMadGfx950Prologue flags mode
  if exec == 0 then return .unchanged d
  let mode := rdna3OutputModifiers (.ofFlags flags) mode
  let block (k : Nat) : Vgpr 32 :=
    if exact then
      separatelyRoundedMadGfx950 flags (execHalf exec k) mode (d.half k) (a.half k) (b.half k)
        (c.half k)
    else mad (.ofFlags flags) (execHalf exec k) mode (d.half k) (a.half k) (b.half k) (c.half k)
  return ⟨Vgpr.ofHalves (block 0) (block 1), exec, 0⟩

/-! ## Examples -/

/-- `halfFmaValue`: `1 * 1 + 1 = 2`; 0 × ∞ beats a NaN C; RDNA3 keeps a signaling NaN outside IEEE
mode; ∞ − ∞; cancellation gives `+0`, or `-0` toward −∞; CLAMP of `-2` and of NaN; FP16_OVFL. -/
theorem halfFmaValue_examples :
    let g := GuestFp.ofFlags 0
    halfFmaValue false 0x3c00 0x3c00 0x3c00 0 g false = (0x4000, 0) ∧
    halfFmaValue false 0x0000 0x7c00 0x7d00 0 g true = (0xfe00, exceptionInvalid) ∧
    halfFmaValue true 0x7d00 0x3c00 0x3c00 0 g false = (0x7d00, 0) ∧
    halfFmaValue false 0x7d00 0x3c00 0x3c00 0 g false = (0x7f00, 0) ∧
    halfFmaValue false 0x7c00 0x3c00 0xfc00 0 g false = (0xfe00, 0) ∧
    halfFmaValue false 0x3c00 0x3c00 0xbc00 0 g false = (0x0000, 0) ∧
    halfFmaValue false 0x3c00 0x3c00 0xbc00 0 (GuestFp.ofFlags fpRoundDown) false =
      (0x8000, 0) ∧
    halfFmaValue false 0xc000 0x3c00 0x0000 aluClamp g false = (0x0000, 0) ∧
    halfFmaValue false 0x7bff 0x4000 0x0000 0 (GuestFp.ofFlags fp16Ovfl) false = (0x7bff, 0) ∧
    halfFmaValue false 0x3c00 0x3c00 0x0001 0 g true =
      (0x3c00, exceptionInputDenorm ||| exceptionInexact) := by
  decide +kernel

end RjArith.Amdgpu.Fp.HalfFma
