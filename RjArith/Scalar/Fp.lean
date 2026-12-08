-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCompare
import RjArith.Amdgpu.Fp.HalfFma

/-!
# Scalar FP arithmetic and selection (`src/scalar/scalar_fp.cpp`)

`S_ADD`, `S_SUB`, `S_MUL`, `S_MIN_NUM`/`S_MAX_NUM` (`S_MIN`/`S_MAX` on gfx1150) and
`S_MINIMUM`/`S_MAXIMUM` on FP16 and FP32 scalar words (`run`): input flushing; ADD/SUB/MUL with a
directed guest rounding mode, or in an exact mode with a NaN or infinite operand, run the VALU
FMA models (`fusedValue`: `FMA(A, 1, ±B)`, `FMA(A, B, ±0)`); everything else evaluates in host
`float` (`RjArith.Float.Host`; FP16 widens exactly and narrows with `float_to_f16`), followed by
the arithmetic output flush (MUL also flushes products below the unbounded-exponent tininess
threshold). Selection uses the VALU `minmax` model (legacy `minmax_legacy` on gfx1150).

Entry policies: the unsuffixed and gfx1150 forms (`policyEntry`) resolve Compatibility to strict,
reject mode 3 (UNSUPPORTED_FP_STATUS), and in Compatibility OR the causes of the FMA lowering
(`scalarFmaCauses`, gfx1150's inherited rule) or of the compare classification into the status;
the gfx1250 forms (`entryGfx1250`) resolve Compatibility to loose (dropping FP16_OVFL, and the
flush controls for arithmetic), reject strict modes and report nothing.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:26-200 @ e74d2436
-/
namespace RjArith.Scalar.Fp
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar.FpCommon

/-- The scalar binary operations (`Binary` of `fp/binary.h` restricted to this file).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:49-54 @ e74d2436 -/
inductive Op where
  | add
  | sub
  | mul
  | minNum
  | maxNum
  | minimum
  | maximum
  deriving DecidableEq, Repr

/-- ADD, SUB and MUL (as opposed to the selections).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:55 @ e74d2436 -/
def Op.isArithmetic : Op → Bool
  | .add | .sub | .mul => true
  | _ => false

/-- `fused_value<Op, Half, Gfx1150>`: ADD/SUB as `FMA(A, 1, ±B)` (SUB negates B before NaN
selection) and MUL as `FMA(A, B, ±0)` with the product's sign, through the FP16 FMA model
(`Amdgpu.Fp.HalfFma.halfFmaValue` without instruction modifiers or status) or the FP32 one
(`Amdgpu.Fp.fmaValueF32`, RDNA3 NaN rules on gfx1150).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:28-46 @ e74d2436 -/
def fusedValue (op : Op) (half gfx1150 : Bool) (g : GuestFp) (a b : BitVec 32) : BitVec 32 :=
  let s := fpSign half
  let (b, c) := match op with
    | .mul => (b, (a ^^^ b) &&& s)
    | .sub => (fpOne half, b ^^^ s)
    | _ => (fpOne half, b)
  if half then
    (Amdgpu.Fp.HalfFma.halfFmaValue gfx1150 (a.setWidth 16) (b.setWidth 16) (c.setWidth 16) 0 g
      false).1.setWidth 32
  else Amdgpu.Fp.fmaValueF32 a b c g ⟨gfx1150, false⟩

/-- `run<Op, Half, Gfx1150>(flags, mode, d, a, b)` with the guest controls `g` of `flags`
decoded by the caller: validate (flush controls, the rounding mode
for arithmetic, IEEE mode on gfx1150; no `instruction_flags` bit); cut FP16 operands; input
flushing; ADD/SUB/MUL with a directed rounding mode, or in an exact mode with a NaN or infinite
operand, give `fusedValue`; otherwise the host `float` operation (FP16 widened by
`f16_to_float`) or selection, narrowed by `float_to_f16` (FP16_OVFL saturating), then for
arithmetic under FLUSH_OUTPUT_DENORMALS a zero-exponent result keeps its sign, and a MUL whose
exact product of finite operands has a magnitude below `belowFlushThreshold` flushes too.
Returns `d` (FP16 zero-extended).

Binary-observed NaN rule (docs/SPEC.md §10 G4): `x + y` and `x * y` compile to an SSE
`addss`/`mulss` whose first source is `y` in the FP16 instantiations (`addss %xmm0,%xmm1`) and `x`
in the FP32 ones (`addss %xmm1,%xmm0`), so with two NaN operands FP16 ADD and MUL return the
quieted NaN of B: `s_add_f16(0x7e01, 0xfe02)` and `s_mul_f16(0x7e01, 0xfe02)` give `0xfe02` in
mode 0, as do the gfx1150 forms in mode 0 and the gfx1250 forms in modes 0 and 7 (oracle build
`build-e74d2436`, every pair of quiet and signaling NaNs). The model swaps the operands of the
commutative FP16 ADD and MUL (`Host.addF32 y x`, `Host.mulF32 y x`); SUB and FP32 keep `x` first.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:48-136 @ e74d2436 -/
def runG (op : Op) (half gfx1150 : Bool) (flags : BitVec 64) (g : GuestFp) (inst : BitVec 64)
    (a b : BitVec 32) : Except RjError (BitVec 32) := do
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    (if op.isArithmetic then fpRoundMask else 0) ||| (if gfx1150 then fpIeeeMode else 0))
  let inf := fpInf half
  let s := fpSign half
  let a := fpWord half a
  let b := fpWord half b
  let a := if g.flushIn then flushInput half a else a
  let b := if g.flushIn then flushInput half b else b
  let finite := a &&& inf != inf && b &&& inf != inf
  if op.isArithmetic && (g.rounding != .nearestEven || (isExact flags && !finite)) then
    return fusedValue op half gfx1150 g a b
  let x := if half then wordF16ToF32 a else a
  let y := if half then wordF16ToF32 b else b
  let value := match op with
    | .add => if half then Host.addF32 y x else Host.addF32 x y
    | .sub => Host.subF32 x y
    | .mul => if half then Host.mulF32 y x else Host.mulF32 x y
    | .minNum => if gfx1150 then Amdgpu.Fp.minmaxLegacy false true x y g.ieee
        else Amdgpu.Fp.minmax false false x y
    | .maxNum => if gfx1150 then Amdgpu.Fp.minmaxLegacy true true x y g.ieee
        else Amdgpu.Fp.minmax true false x y
    | .minimum => Amdgpu.Fp.minmax false true x y
    | .maximum => Amdgpu.Fp.minmax true true x y
  let result := if half then floatToF16Word value g.fp16Ovfl else value
  if op.isArithmetic && g.flushOut then
    let result := if result &&& inf == 0 then result &&& s else result
    let tiny := op == .mul && Format.f32.isFinite x && Format.f32.isFinite y &&
      belowFlushThreshold half (Exact.mul (Format.f32.finiteValue x) (Format.f32.finiteValue y)).abs
    return if tiny then result &&& s else result
  return result

/-- `runG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:48-136 @ e74d2436 -/
def run (op : Op) (half gfx1150 : Bool) (flags inst : BitVec 64) (a b : BitVec 32) :
    Except RjError (BitVec 32) :=
  runG op half gfx1150 flags (GuestFp.ofFlags flags) inst a b

/-- `run_policy<Op, Half, Gfx1150>`: gfx1150 first applies `prepareGfx1150`; Compatibility
resolves to strict; reserved modes are INVALID_FLAGS, mode 3 UNSUPPORTED_FP_STATUS, a high
`instruction_flags` word INVALID_FLAGS; then `run`. In Compatibility the status ORs the causes
of the raw operands: `scalarFmaCauses` of the FMA lowering (gfx1150's inherited rule) for
arithmetic, `FpCompare.compareExceptions` for selections. Returns `d` and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:138-175 @ e74d2436 -/
def policyEntry (op : Op) (half gfx1150 : Bool) (flags inst : BitVec 64) (a b status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← if gfx1150 then prepareGfx1150 flags else pure flags
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  let g := GuestFp.ofFlags flags
  let d ← runG op half gfx1150 flags g inst a b
  if !compatibility then return (d, status)
  let causes :=
    if op.isArithmetic then
      let s := fpSign half
      let c := match op with
        | .mul => (a ^^^ b) &&& s
        | .sub => b ^^^ s
        | _ => b
      scalarFmaCauses half gfx1150 g a (if op == .mul then b else fpOne half) c d
    else FpCompare.compareExceptions half a b g.flushIn
  return (d, status ||| causes)

/-- `run_gfx1250<Op, Half>`: resolve Compatibility to loose, validate (flush controls, the whole
64-bit `instruction_flags`), reject strict modes; Compatibility drops FP16_OVFL and, for
arithmetic, both flush controls (in `g`, not `flags`); then `runG` without modifiers.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_fp.cpp:177-198 @ e74d2436 -/
def entryGfx1250 (op : Op) (half : Bool) (flags inst : BitVec 64) (a b : BitVec 32) :
    Except RjError (BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let g := GuestFp.ofFlags flags
  let g :=
    if compatibility then
      let g := { g with fp16Ovfl := false }
      if op.isArithmetic then { g with flushIn := false, flushOut := false } else g
    else g
  runG op half false flags g 0 a b

/-! ## Examples -/

theorem run_examples :
    (run .add false false 0 0 0x3f800000 0x3f800000).toOption = some 0x40000000 ∧
    (run .add true false 0 0 0x3c00 0x3c00).toOption = some 0x4000 ∧
    (run .sub true false 0x20000 0 0x7c00 0x7c00).toOption = some 0xfe00 ∧
    (run .mul false false fpFlushOutputDenormals 0 0x00800000 0x3f7fffff).toOption = some 0 ∧
    (run .mul false false fpRoundUp 0 0x3f800001 0x3f800001).toOption = some 0x3f800003 ∧
    (run .minNum true false 0 0 0x7c01 0x3c00).toOption = some 0x3c00 ∧
    (run .maximum true false 0 0 0x3c00 0x7c01).toOption = some 0x7e01 := by
  decide +kernel

end RjArith.Scalar.Fp
