-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary

/-!
# FP32 and FP16 three-input selection

The kernels of `src/fp/minmax.cpp` and `src/fp/half_minmax.cpp`: MIN3/MAX3/MED3, MINMAX/MAXMIN,
MINIMUM3/MAXIMUM3 and MINIMUMMAXIMUM/MAXIMUMMINIMUM, in the number, propagating, legacy (RDNA3)
and CDNA forms, FP32 and FP16, Wave32 and Wave64, plus the packed FP16 MINIMUM3/MAXIMUM3 and
MIN3_NUM/MAX3_NUM of gfx1250 and gfx950, at CPU level 0.

- `Minmax3` is upstream's operation enum with its `MinmaxPolicy` (`fp/minmax.h`); `Minmax3.select`
  is `minmax3_value` or `minmax3_legacy` (`fp/minmax_impl.h`) over the binary selections of
  `RjArith.Amdgpu.Fp.Binary` (`minmax`, `minmaxLegacy`).
- `minmax3F32`/`minmax3F16` are the `minmax3` templates: DPP routing of A, validation, the RDNA3
  OMOD gate for legacy output, then per lane source modifiers, input flushing, the selection and
  `selectionOutput`; FP16 selects in FP32 (`Select.f16ToF32`, exact) and narrows back
  (`Select.floatToF16`, exact for every selected value), reading and writing the halves that
  `ALU_HIGH_*` name.
- `packedSelection` is `packed_selection<Lanes, Maximum, Propagate, Gfx950>`: per result half the
  packed selectors and negations (`packedHalfFlags`) drive the FP16 `minmax3`, then the inherited
  gfx1250 form canonicalizes NaNs to `0x7e00` and honours Compatibility output flushing; strict
  semantics reject an active selected NaN operand (`packedHasNaN`, the data-dependent strict
  rejection of `rj_arith_fp.h`).

The FP16 encodings `Select.f16ToF32` and `Select.floatToF16` translate `common/float_encoding.h`
bit for bit; the Float layer has no FP16 ↔ FP32 encoding conversion with upstream's NaN-payload
rule. The FP16 helpers live in `Select` (unit-local names) so they do not clash with other units'
FP16 helpers in `RjArith.Amdgpu.Fp`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:19-127 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:20-215 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float

/-! ## FP16 encodings (`common/float_encoding.h`) -/

namespace Select

/-- Widen an FP16 encoding to FP32 (`f16_to_float`): exact for every value; subnormals are
normalized; infinities and NaNs keep sign and payload (`fraction << 13`), so a signaling NaN stays
signaling.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (bits : BitVec 16) : BitVec 32 :=
  let b := bits.toNat
  let sign := (b &&& 0x8000) <<< 16
  let exponent := (b >>> 10) &&& 31
  let fraction := b &&& 1023
  BitVec.ofNat 32 <|
    if exponent = 31 then sign ||| 0x7f800000 ||| (fraction <<< 13)
    else if exponent = 0 then
      if fraction = 0 then sign
      else
        -- The loop shifts the leading fraction bit into the implicit position.
        let shift := 11 - bitLen fraction
        sign ||| ((113 - shift) <<< 23) ||| (((fraction <<< shift) &&& 1023) <<< 13)
    else sign ||| ((exponent + 112) <<< 23) ||| (fraction <<< 13)

/-- Narrow FP32 bits to FP16 with nearest-even rounding (`float_to_f16`): a NaN keeps the top ten
payload bits (a zero payload becomes 1); finite overflow gives infinity, or the largest finite
value when `saturate`; FP32 subnormals become signed zeros.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (value : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let bits := value.toNat
  let sign := (bits >>> 16) &&& 0x8000
  let exponent := (bits >>> 23) &&& 255
  let fraction := bits &&& 0x7fffff
  let overflow := sign ||| (if saturate then 0x7bff else 0x7c00)
  BitVec.ofNat 16 <|
    if exponent = 255 then
      let payload := fraction >>> 13
      sign ||| 0x7c00 ||| (if fraction ≠ 0 then (if payload ≠ 0 then payload else 1) else 0)
    else if exponent ≤ 112 then
      -- `adjusted = exponent - 112 ≤ 0`: an FP16 subnormal, or a signed zero below `-10`.
      if exponent < 102 then sign
      else
        let significand := fraction ||| 0x800000
        let shift := 14 + (112 - exponent)
        let rounded := significand >>> shift
        let tail := significand % 2 ^ shift
        let half := 2 ^ (shift - 1)
        sign ||| (rounded + if tail > half || (tail == half && rounded % 2 == 1) then 1 else 0)
    else
      let adjusted := exponent - 112
      if adjusted ≥ 31 then overflow
      else
        let rounded := fraction >>> 13
        let tail := fraction &&& 8191
        let rounded := rounded + if tail > 4096 || (tail == 4096 && rounded % 2 == 1) then 1 else 0
        let (rounded, adjusted) := if rounded = 1024 then (0, adjusted + 1) else (rounded, adjusted)
        if adjusted ≥ 31 then overflow else sign ||| (adjusted <<< 10) ||| rounded

/-- The FP16 half of a word that `high` selects (`uint16_t(word >> shift)`). -/
def halfOf (w : BitVec 32) (high : Bool) : BitVec 16 := (if high then w >>> 16 else w).setWidth 16

/-- Replace the FP16 half of `old` that `high` selects by `v`, keeping the other half
(`(d & ~(0xffff << shift)) | (v << shift)`). -/
def writeHalf (old : BitVec 32) (high : Bool) (v : BitVec 16) : BitVec 32 :=
  if high then (old &&& 0x0000ffff) ||| (v.setWidth 32 <<< 16)
  else (old &&& 0xffff0000) ||| v.setWidth 32

/-- Guest input flushing of FP16 bits: a subnormal becomes the zero of its sign. -/
def flushF16 (flushIn : Bool) (bits : BitVec 16) : BitVec 16 :=
  if flushIn && bits &&& 0x7fff < 0x400 then bits &&& 0x8000 else bits

end Select

/-! ## Ternary selection -/

/-- The three-input selection operations (`rocjitsu::arith::Minmax3`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:8-26 @ e74d2436 -/
inductive Minmax3 where
  | min3Cdna
  | max3Cdna
  | medianCdna
  | min3Legacy
  | max3Legacy
  | minmaxLegacy
  | maxminLegacy
  | medianLegacy
  | medianNum
  | min3Num
  | max3Num
  | minmaxNum
  | maxminNum
  | minimum3
  | maximum3
  | minimumMaximum
  | maximumMinimum
  deriving DecidableEq, Repr

namespace Minmax3

/-- The first (A, B) step selects the maximum (`MinmaxPolicy::first_maximum`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:28-31 @ e74d2436 -/
def firstMaximum : Minmax3 → Bool
  | .max3Cdna | .max3Legacy | .maxminLegacy | .max3Num | .maxminNum | .maximum3 | .maximumMinimum =>
    true
  | _ => false

/-- The second (result, C) step selects the maximum (`MinmaxPolicy::second_maximum`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:32-35 @ e74d2436 -/
def secondMaximum : Minmax3 → Bool
  | .max3Cdna | .max3Legacy | .minmaxLegacy | .max3Num | .minmaxNum | .maximum3 | .minimumMaximum =>
    true
  | _ => false

/-- NaN-propagating MINIMUM/MAXIMUM forms (`MinmaxPolicy::propagate_nan`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:36-38 @ e74d2436 -/
def propagateNaN : Minmax3 → Bool
  | .minimum3 | .maximum3 | .minimumMaximum | .maximumMinimum => true
  | _ => false

/-- Median forms (`MinmaxPolicy::median`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:39-40 @ e74d2436 -/
def median : Minmax3 → Bool
  | .medianCdna | .medianLegacy | .medianNum => true
  | _ => false

/-- CDNA3/4 forms: two NaNs give B, the median matches the largest operand numerically
(`MinmaxPolicy::cdna`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:41-42 @ e74d2436 -/
def cdna : Minmax3 → Bool
  | .min3Cdna | .max3Cdna | .medianCdna => true
  | _ => false

/-- Legacy forms with IEEE-mode signaling-NaN priority (`MinmaxPolicy::legacy`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.h:43-45 @ e74d2436 -/
def legacy (op : Minmax3) : Bool :=
  op.cdna || match op with
    | .min3Legacy | .max3Legacy | .minmaxLegacy | .maxminLegacy | .medianLegacy => true
    | _ => false

end Minmax3

/-- `minmax3_value<FirstMaximum, SecondMaximum, PropagateNaN, Median>`: the median orders `-0`
below `+0` and is the chained minimum number when any input is NaN; otherwise A/B then C.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:65-86 @ e74d2436 -/
def minmax3Value (firstMax secondMax propagate median : Bool) (x y z : BitVec 32) : BitVec 32 :=
  if median then
    if isNaNF32 x || isNaNF32 y || isNaNF32 z then minmax false false (minmax false false x y) z
    else minmax true false (minmax false false x y) (minmax false false (minmax true false x y) z)
  else minmax secondMax propagate (minmax firstMax propagate x y) z

/-- `minmax3_legacy<FirstMaximum, SecondMaximum, Median, FirstNaN>`: the legacy binary NaN rule at
each step; with a NaN input the median is the chained legacy minimum; the CDNA median
(`firstNaN = false`) finds the largest operand and selects the larger of the other two, comparing
with host `==` (signed zeros equal).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:88-110 @ e74d2436 -/
def minmax3Legacy (firstMax secondMax median firstNaN : Bool) (x y z : BitVec 32) (ieee : Bool) :
    BitVec 32 :=
  if median then
    if isNaNF32 x || isNaNF32 y || isNaNF32 z then
      minmaxLegacy false firstNaN (minmaxLegacy false firstNaN x y ieee) z ieee
    else if !firstNaN then
      let largest := minmaxLegacy true false (minmaxLegacy true false x y ieee) z ieee
      if Host.eq .f32 largest x then minmaxLegacy true false y z ieee
      else if Host.eq .f32 largest y then minmaxLegacy true false x z ieee
      else minmaxLegacy true false x y ieee
    else
      minmaxLegacy true true (minmaxLegacy false true x y ieee)
        (minmaxLegacy false true (minmaxLegacy true true x y ieee) z ieee) ieee
  else minmaxLegacy secondMax firstNaN (minmaxLegacy firstMax firstNaN x y ieee) z ieee

/-- The selection of `minmax3`: `minmax3_legacy` (first-NaN rule unless CDNA) for legacy
operations, else `minmax3_value`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:77-87 @ e74d2436 -/
def Minmax3.select (op : Minmax3) (ieee : Bool) (x y z : BitVec 32) : BitVec 32 :=
  if op.legacy then minmax3Legacy op.firstMaximum op.secondMaximum op.median (!op.cdna) x y z ieee
  else minmax3Value op.firstMaximum op.secondMaximum op.propagateNaN op.median x y z

/-! ## FP32 `minmax3` -/

/-- One FP32 lane of `minmax3`: ABS, NEG and input flushing of each source, the selection, then
`selectionOutput`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:66-89 @ e74d2436 -/
def minmax3LaneF32 (op : Minmax3) (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) :
    BitVec 32 :=
  let x := aluInputBits a mode g.flushIn
  let y := aluInputBits b (mode >>> 1) g.flushIn
  let z := aluInputBits c (mode >>> 2) g.flushIn
  selectionOutput .f32 (op.select g.ieee x y z) mode g

/-- `minmax3<Op, LegacyOutput>` on FP32: DPP routing of A (`Dpp.dispatch`), validation (source
modifiers, OMOD, CLAMP; guest flushing, IEEE, rounding, and DX10_CLAMP_OFF with legacy output),
FP-status semantics rejected, the RDNA3 OMOD gate with legacy output, an empty EXEC changes
nothing, then every active lane (`minmax3LaneF32`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:19-97 @ e74d2436 -/
def minmax3F32 (op : Minmax3) (legacyOutput : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& 0xfffffe00)
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
        if legacyOutput then fpDx10ClampOff else 0)
    if semStrict < flags &&& semanticsMask then throw .unsupportedSemantics
    let g := GuestFp.ofFlags flags
    let mode := if legacyOutput then rdna3OutputModifiers g mode else mode
    if exec == 0 then return .unchanged d
    return ⟨Vgpr.mapExec exec d fun i => minmax3LaneF32 op g mode a[i] b[i] c[i], exec, 0⟩

/-- `minmax3_wave64<Op, LegacyOutput>` on FP32 (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:99-127 @ e74d2436 -/
def minmax3F32Wave64 (op : Minmax3) (legacyOutput : Bool) (flags exec mode : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => minmax3F32 op legacyOutput flags exec mode (d.half h) (a.half h) (b.half h)
      (c.half h))
    BinaryResult.ofHalves

/-- An FP32 selection entry: `strictPrologue`, then `minmax3` (legacy output as the operation's
policy).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:134-146 @ e74d2436 -/
def minmax3EntryF32 (op : Minmax3) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  minmax3F32 op op.legacy (← strictPrologue flags) exec inst d a b c

/-- A Wave64 FP32 selection entry: `strictPrologue`, then `minmax3_wave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:369-381 @ e74d2436 -/
def minmax3EntryF32Wave64 (op : Minmax3) (flags inst exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  minmax3F32Wave64 op op.legacy (← strictPrologue flags) exec inst d a b c

/-- The gfx950 MINIMUM3/MAXIMUM3 prologue: requested strict semantics with an OMOD that survives
the RDNA3 gate are unsupported; then `strictPrologue`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:741-753 @ e74d2436 -/
def gfx950MinimumPrologue (flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  if flags &&& semanticsMask == semStrict &&
      rdna3OutputModifiers (.ofFlags flags) inst &&& aluOmodMask != 0 then
    throw .unsupportedSemantics
  strictPrologue flags

/-- gfx950 MINIMUM3/MAXIMUM3, Wave32: `gfx950MinimumPrologue`, then `minmax3` with legacy output
(DX10_CLAMP_OFF accepted, the RDNA3 OMOD gate).
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:737-755 @ e74d2436 -/
def minimum3EntryGfx950 (op : Minmax3) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  minmax3F32 op true (← gfx950MinimumPrologue flags inst) exec inst d a b c

/-- gfx950 MINIMUM3/MAXIMUM3, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:758-777 @ e74d2436 -/
def minimum3EntryGfx950Wave64 (op : Minmax3) (flags inst exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  minmax3F32Wave64 op true (← gfx950MinimumPrologue flags inst) exec inst d a b c

/-! ## FP16 `minmax3` -/

/-- One FP16 lane of `minmax3`: the halves `ALU_HIGH_A/B/C` select, FP16 input flushing, widening,
ABS and NEG, the selection in FP32, nearest-even narrowing and `selectionOutput` on FP16.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:66-105 @ e74d2436 -/
def minmax3LaneF16 (op : Minmax3) (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) :
    BitVec 16 :=
  let ab := Select.flushF16 g.flushIn (Select.halfOf a (mode &&& aluHighA != 0))
  let bb := Select.flushF16 g.flushIn (Select.halfOf b (mode &&& aluHighB != 0))
  let cb := Select.flushF16 g.flushIn (Select.halfOf c (mode &&& aluHighC != 0))
  let x := aluInputBits (Select.f16ToF32 ab) mode
  let y := aluInputBits (Select.f16ToF32 bb) (mode >>> 1)
  let z := aluInputBits (Select.f16ToF32 cb) (mode >>> 2)
  selectionOutput .f16 (Select.floatToF16 (op.select g.ieee x y z) false) mode g

/-- `minmax3<Op>` on FP16: as `minmax3F32` (validation also accepts `ALU_HIGH_*`; DX10_CLAMP_OFF
and the RDNA3 OMOD gate for legacy operations), writing the half of D that `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:24-112 @ e74d2436 -/
def minmax3F16 (op : Minmax3) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& 0xffffe000)
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
        if op.legacy then fpDx10ClampOff else 0)
    if semStrict < flags &&& semanticsMask then throw .unsupportedSemantics
    let g := GuestFp.ofFlags flags
    let mode := if op.legacy then rdna3OutputModifiers g mode else mode
    if exec == 0 then return .unchanged d
    let high := mode &&& aluHighD != 0
    return ⟨Vgpr.mapExec exec d fun i =>
      Select.writeHalf d[i] high (minmax3LaneF16 op g mode a[i] b[i] c[i]), exec, 0⟩

/-- `minmax3_wave64<Op>` on FP16 (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:116-141 @ e74d2436 -/
def minmax3F16Wave64 (op : Minmax3) (flags exec mode : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => minmax3F16 op flags exec mode (d.half h) (a.half h) (b.half h) (c.half h))
    BinaryResult.ofHalves

/-- An FP16 selection entry: `strictPrologue`, then `minmax3`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:222-234 @ e74d2436 -/
def minmax3EntryF16 (op : Minmax3) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (BinaryResult 32) := do
  minmax3F16 op (← strictPrologue flags) exec inst d a b c

/-- A Wave64 FP16 selection entry: `strictPrologue`, then `minmax3_wave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:457-470 @ e74d2436 -/
def minmax3EntryF16Wave64 (op : Minmax3) (flags inst exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  minmax3F16Wave64 op (← strictPrologue flags) exec inst d a b c

/-! ## Packed FP16 selection -/

/-- The FP16 `minmax3` controls of one packed result half (`packed_half_instruction_flags`): the
three operand-half selectors (`OP_SEL` for the low result, inverted `OP_SEL_HI` for the high) at
`ALU_HIGH_A..C`, the half's NEG bits at `ALU_NEG_A..C`, and `ALU_CLAMP` for `PK_CLAMP`.
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:17-23 @ e74d2436 -/
def packedHalfFlags (mode : BitVec 64) (high : Bool) : BitVec 64 :=
  let selected := if high then ~~~(mode >>> 10) &&& 7 else (mode >>> 7) &&& 7
  let negation := (mode >>> (if high then 3 else 0)) &&& 7
  negation ||| (selected <<< 9) ||| (if mode &&& pkClamp != 0 then aluClamp else 0)

/-- Whether an active lane has a selected NaN source half (`packed_f16_has_nan`).
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:25-44 @ e74d2436 -/
def packedHasNaN {n : Nat} (exec : BitVec n) (mode : BitVec 64) (a b c : Vgpr n) : Bool :=
  (List.finRange n).any fun i =>
    exec.getLsbD i.val && [false, true].any fun high =>
      let selected := packedHalfFlags mode high >>> 9
      let nanAt (w : BitVec 32) (k : Nat) : Bool :=
        Select.halfOf w (selected.getLsbD k) &&& 0x7fff > 0x7c00
      nanAt a[i] 0 || nanAt b[i] 1 || nanAt c[i] 2

/-- The FP16 selection of a packed form: MINIMUM3/MAXIMUM3 when propagating, else
MIN3_NUM/MAX3_NUM.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:170-173 @ e74d2436 -/
def packedOp (maximum propagate : Bool) : Minmax3 :=
  if propagate then (if maximum then .maximum3 else .minimum3)
  else if maximum then .max3Num else .min3Num

/-- The post-selection rule of one packed half: the inherited propagating form (not gfx950) makes
a NaN `0x7e00`; `PK_CLAMP` clamps to [+0, 1.0] (a NaN to `+0` unless DX10_CLAMP_OFF keeps it); in
Compatibility with output flushing the inherited propagating form flushes subnormals.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:186-201 @ e74d2436 -/
def packedFinish (propagate gfx950 compatibility : Bool) (g : GuestFp) (mode : BitVec 64)
    (value : BitVec 32) : BitVec 32 :=
  let inherited := propagate && !gfx950
  let nan := value &&& 0x7fff > 0x7c00
  let value := if inherited && nan then 0x7e00 else value
  let value :=
    if mode &&& pkClamp != 0 && !(nan && g.dx10ClampOff) then
      (if nan || value &&& 0x8000 != 0 then 0 else if value > 0x3c00 then 0x3c00 else value)
    else value
  if inherited && compatibility && g.flushOut && value &&& 0x7c00 == 0 then value &&& 0x8000
  else value

/-- Both result halves of one 32-lane block: the FP16 `minmax3` with the half's controls (CLAMP
removed, arithmetic flags without DX10_CLAMP_OFF and FP16_OVFL) into a zeroed buffer, then
`packedFinish`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:174-204 @ e74d2436 -/
def packedBlock (op : Minmax3) (propagate gfx950 compatibility : Bool) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let g := GuestFp.ofFlags flags
  let arithmetic := flags &&& ~~~(fpDx10ClampOff ||| fp16Ovfl)
  let half (high : Bool) : Except RjError (Vgpr 32) := do
    let selection := packedHalfFlags mode high &&& ~~~aluClamp
    let r ← minmax3F16 op arithmetic exec selection (Vector.replicate 32 0) a b c
    return Vector.ofFn fun i =>
      packedFinish propagate gfx950 compatibility g mode (r.d[i] &&& 0xffff)
  let lo ← half false
  let hi ← half true
  return Vector.ofFn fun i => lo[i] ||| (hi[i] <<< 16)

/-- The prologue of `packed_selection`: the requested strict and Compatibility modes, resolution to
strict, validation (no DPP; packed selectors and NEG bits, PK_CLAMP; every guest FP control,
DX10_CLAMP_OFF and FP16_OVFL), and FP-status semantics rejected. Returns the resolved flags,
whether strict was requested, and whether Compatibility was requested.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:148-161 @ e74d2436 -/
def packedPrologue (flags mode : BitVec 64) : Except RjError (BitVec 64 × Bool × Bool) := do
  let strictNumeric := flags &&& semanticsMask == semStrict
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~0x1fff)
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpRoundMask ||| fpIeeeMode |||
      fpDx10ClampOff ||| fp16Ovfl)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (flags, strictNumeric, compatibility)

/-- `packed_selection<32, Maximum, Propagate, Gfx950>`: `packedPrologue`, an empty EXEC changes
nothing, the inherited propagating form rejects requested strict semantics when an active selected
source half is NaN, then both halves of every active lane.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:146-215 @ e74d2436 -/
def packedSelection (maximum propagate gfx950 : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let (flags, strictNumeric, compatibility) ← packedPrologue flags inst
  if exec == 0 then return .unchanged d
  if propagate && !gfx950 && strictNumeric && packedHasNaN exec inst a b c then
    throw .unsupportedSemantics
  let r ←
    packedBlock (packedOp maximum propagate) propagate gfx950 compatibility flags exec inst a b c
  return ⟨Vgpr.mapExec exec d fun i => r[i], exec, 0⟩

/-- `packed_selection<64, Maximum, Propagate, Gfx950>`: as `packedSelection`, the two 32-lane
blocks staged before D is written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:146-215 @ e74d2436 -/
def packedSelectionWave64 (maximum propagate gfx950 : Bool) (flags inst exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let (flags, strictNumeric, compatibility) ← packedPrologue flags inst
  if exec == 0 then return .unchanged d
  if propagate && !gfx950 && strictNumeric && packedHasNaN exec inst a b c then
    throw .unsupportedSemantics
  let op := packedOp maximum propagate
  let block (h : Nat) : Except RjError (Vgpr 32) :=
    packedBlock op propagate gfx950 compatibility flags (execHalf exec h) inst (a.half h) (b.half h)
      (c.half h)
  let r := Vgpr.ofHalves (← block 0) (← block 1)
  return ⟨Vgpr.mapExec exec d fun i => r[i], exec, 0⟩

/-! ## Examples -/

/-- FP16 widening and narrowing: one, the smallest subnormal, a signaling NaN (payload kept),
infinity; rounding ties to even, overflow with and without saturation, a NaN whose top payload
bits are zero. -/
theorem f16_encoding_examples :
    Select.f16ToF32 0x3c00 = 0x3f800000 ∧ Select.f16ToF32 0x0001 = 0x33800000 ∧
    Select.f16ToF32 0x7d00 = 0x7fa00000 ∧ Select.f16ToF32 0xfc00 = 0xff800000 ∧
    Select.f16ToF32 0x83ff = 0xb87fc000 ∧
    Select.floatToF16 0x3f800000 false = 0x3c00 ∧ Select.floatToF16 0x33800000 false = 0x0001 ∧
    Select.floatToF16 0x3f801000 false = 0x3c00 ∧ Select.floatToF16 0x3f803000 false = 0x3c02 ∧
    Select.floatToF16 0x47800000 false = 0x7c00 ∧ Select.floatToF16 0x47800000 true = 0x7bff ∧
    Select.floatToF16 0x7f800001 false = 0x7c01 ∧ Select.floatToF16 0x33000000 false = 0x0000 ∧
    Select.floatToF16 0x33000001 false = 0x0001 := by
  decide +kernel

/-- Ternary selections: number rule medians, propagation, CDNA median with signed zeros, legacy
two-NaN choices. -/
theorem select3_examples :
    Minmax3.medianNum.select false 0x3f800000 0x40000000 0x40400000 = 0x40000000 ∧
    Minmax3.medianNum.select false 0x7fc00000 0x40000000 0x3f800000 = 0x3f800000 ∧
    Minmax3.maximum3.select false 0x3f800000 0x7f800001 0x40000000 = 0x7fc00001 ∧
    Minmax3.max3Num.select false 0x3f800000 0x7f800001 0x40000000 = 0x40000000 ∧
    Minmax3.medianCdna.select false 0x80000000 0x00000000 0x3f800000 = 0x00000000 ∧
    Minmax3.medianLegacy.select false 0x80000000 0x00000000 0x3f800000 = 0x00000000 ∧
    Minmax3.min3Legacy.select false 0x7fc00001 0x7fc00002 0x7fc00003 = 0x7fc00001 ∧
    Minmax3.min3Cdna.select false 0x7fc00001 0x7fc00002 0x7fc00003 = 0x7fc00003 := by
  decide +kernel

/-- Packed controls: the default selectors take the low halves for the low result and the high
halves for the high result; PK_CLAMP becomes CLAMP. -/
theorem packedHalfFlags_examples :
    packedHalfFlags 0 false = 0 ∧ packedHalfFlags 0 true = 0xe00 ∧
    packedHalfFlags (pkClamp ||| pkNegHiB) true = 0xf02 := by
  decide +kernel

end RjArith.Amdgpu.Fp
