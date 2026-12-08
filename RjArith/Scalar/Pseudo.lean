-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon
import RjArith.Amdgpu.Math.HalfUnary

/-!
# Scalar-result FP16/FP32 transcendentals (`src/scalar/pseudo_scalar.cpp`)

`V_S_{EXP,LOG,RCP,RSQ,SQRT}_F{16,32}`, unsuffixed and `_gfx1250`: one FP operand in a scalar
word, the result in the 32-bit word `d` (FP16 results zero-extended); errors return before any
output is written and the status word is never touched.

Controls: `flags` accepts the guest flush controls (`validate(flags, mode & ~kModifiers,
FLUSH_INPUT_DENORMALS | FLUSH_OUTPUT_DENORMALS)`), `instruction_flags` the source ABS/NEG and the
output OMOD/CLAMP. The unsuffixed forms resolve Compatibility to strict and reject FP status and
any upper `instruction_flags` word; the exact modes run the inherited unary models
(`Amdgpu.Math.unaryExactValue` for FP32 with `rdna3 = false`, `Amdgpu.Math.halfUnaryExactValue`
for FP16 with `rdna3 = preserveClampNan = false`), and Loose runs `evaluate_loose`, which narrows
host `double` arithmetic (`Host.div`/`Host.sqrt` at `.f64`). The gfx1250 forms resolve Compatibility to Loose, reject strict modes, return NaN
inputs directly, and run the exact models only for Compatibility requests.

Gaps: Loose EXP/LOG call FP32 libm (`__builtin_exp2f`/`__builtin_log2f`, gap G3) and return
`notTranslated`, except for the operands whose results C Annex F fixes (`exactLibmValue`); the
exact FP16 EXP/LOG narrow a host FP64 `exp2`/`log2` (gap G2, `Amdgpu.Math.correctExp2F16` and
`correctLog2F16`) and propagate its result.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:20-451 @ e74d2436
-/
namespace RjArith.Scalar.Pseudo
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar.FpCommon

/-- The five pseudo-scalar operations (`rocjitsu::arith::Unary::{Exp,Log,Rcp,Rsq,Sqrt}`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:12 @ e74d2436 -/
inductive Op
  | exp
  | log
  | rcp
  | rsq
  | sqrt
  deriving DecidableEq, Repr

/-- The operation as a `Math.UnaryOp`, for the inherited exact models. -/
def Op.unary : Op → Math.UnaryOp
  | .exp => .exp
  | .log => .log
  | .rcp => .rcp
  | .rsq => .rsq
  | .sqrt => .sqrt

/-- The accepted `instruction_flags`: source ABS/NEG, OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:23-24 @ e74d2436 -/
def kModifiers : BitVec 64 := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp

/-- `nan_result<Half>(raw, mode)`: the word (low half for FP16) with ABS and NEG applied, quieted,
or `+0` under CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:26-37 @ e74d2436 -/
def nanResult (half : Bool) (raw : BitVec 32) (mode : BitVec 64) : BitVec 32 :=
  let raw := fpWord half raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& fpMag half else raw
  let raw := if mode &&& aluNegA != 0 then raw ^^^ fpSign half else raw
  if mode &&& aluClamp != 0 then 0 else raw ||| fpQuiet half

/-- `infinite_result<Half>(negative, flags, mode)`: the infinity of a finite input's pole,
`0x7bff` for FP16 under `FP16_OVFL`; under CLAMP `+0` when negative, else one.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:39-48 @ e74d2436 -/
def infiniteResult (half negative : Bool) (g : GuestFp) (mode : BitVec 64) : BitVec 32 :=
  if mode &&& aluClamp != 0 then (if negative then 0 else fpOne half)
  else (if negative then fpSign half else 0) ||| (if half && g.fp16Ovfl then 0x7bff else fpInf half)

/-- The OMOD multiplier widened to `double` (exact).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:122 @ e74d2436 -/
def omodScaleF64 (omod : Nat) : BitVec 64 :=
  if omod = 1 then 0x4000000000000000 else if omod = 2 then 0x4010000000000000
  else 0x3fe0000000000000

/-- The FP32 libm results of EXP and LOG that C Annex F fixes (C11 F.10.3.2: `exp2(±0) = 1`,
`exp2(-∞) = +0`, `exp2(+∞) = +∞`; F.10.3.10: `log2(1) = +0`, `log2(+∞) = +∞`), as the `double`
that `evaluate_loose` widens the `float` result to; `none` for every other operand (gap G3).
`x` is the operand after ABS/NEG and input flushing, so a flushed subnormal is a zero; EXP's clamp
to `±32` (FP16) or `±256` (FP32) keeps zeros and skips infinities. LOG never reaches libm with a
zero or negative operand (`log2(±0) = -∞` and `log2(x < 0)` are returned before the call, the
latter as `inf | quiet`, `0x7fc00000` where glibc 2.35's `log2f(-1.0f)` gives `0xffc00000`).
glibc 2.35 returns these values on the oracle host.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:97-104 @ e74d2436 -/
def exactLibmValue (op : Op) (half : Bool) (x : BitVec 32) : Option (BitVec 64) :=
  let inf := fpInf half
  match op with
  | .exp =>
    if x &&& fpMag half == 0 then some 0x3ff0000000000000
    else if x == inf then some 0x7ff0000000000000
    else if x == fpSign half ||| inf then some 0
    else none
  | .log =>
    if x == fpOne half then some 0 else if x == inf then some 0x7ff0000000000000 else none
  | _ => none

/-- `evaluate_loose<Op, Half>(flags, mode, d, raw)`. NaNs of FP16 and of EXP/LOG take
`nan_result`; the word is masked (FP16), ABS/NEG applied, and inputs with a zero exponent field
flushed to their sign (FP32 always, FP16 under FLUSH_IN). Except for EXP, zeros give `±0` (SQRT;
`+0` under CLAMP, or OMOD for FP32) or the pole's infinity, and negative inputs other than RCP's
the quiet NaN (`+0` under CLAMP). The FP64 operand `x` (exact widening) gives `1 / x`,
`1 / sqrt(x)` or `sqrt(x)` in host `double`; EXP/LOG call FP32 libm (gap G3: `notTranslated`
unless `exactLibmValue` gives the result). FP16 scales and
clamps the `double`, narrows once through `float`, saturates an overflow of a finite input under
`FP16_OVFL`, and flushes tiny results under OMOD or FLUSH_OUT; FP32 rounds to `float`, flushes,
scales in `float` (a zero product becomes `+0`), clamps and flushes again, which is
`alu_output_f32` (`Amdgpu.aluOutputF32`) of the flushed `float`: after the first flush, OMOD's
host product is subnormal only when halving the lowest binade, which `scaleOmodF32` makes the
signed zero that the second flush gives.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:50-156 @ e74d2436 -/
def evaluateLoose (op : Op) (half : Bool) (g : GuestFp) (mode : BitVec 64) (raw : BitVec 32) :
    Except RjError (BitVec 32) := do
  let sign := fpSign half
  let mag := fpMag half
  let inf := fpInf half
  if (half || op == .exp || op == .log) && raw &&& mag > inf then
    return nanResult half raw mode
  let raw := fpWord half raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& mag else raw
  let raw := if mode &&& aluNegA != 0 then raw ^^^ sign else raw
  let finite := raw &&& mag < inf
  let raw := if (!half || g.flushIn) && raw &&& inf == 0 then raw &&& sign else raw
  if op != .exp then
    if raw &&& mag == 0 then
      if op == .sqrt then
        return if mode &&& (aluClamp ||| (if half then 0 else aluOmodMask)) != 0 then 0 else raw
      return infiniteResult half (op == .log || raw &&& sign != 0) g mode
    if op != .rcp && raw &&& sign != 0 then
      return if mode &&& aluClamp != 0 then 0 else inf ||| fpQuiet half
  let x : BitVec 64 := Host.convert .f32 .f64 (if half then wordF16ToF32 raw else raw)
  let one : BitVec 64 := 0x3ff0000000000000
  let value : BitVec 64 ← match op with
    | .exp => (exactLibmValue op half raw).elim (throw (.notTranslated "G3 exp2f")) pure
    | .log => (exactLibmValue op half raw).elim (throw (.notTranslated "G3 log2f")) pure
    | .rcp => pure (Host.div .f64 one x)
    | .rsq => pure (Host.div .f64 one (Host.sqrt .f64 x))
    | .sqrt => pure (Host.sqrt .f64 x)
  let omod := omodField mode
  if half then
    let value : BitVec 64 := if omod != 0 then Host.mul .f64 value (omodScaleF64 omod) else value
    let value : BitVec 64 :=
      if mode &&& aluClamp != 0 then
        if !Host.gt .f64 value 0 then 0 else if Host.gt .f64 value one then one else value
      else value
    let result := Float.Half.floatToF16 (Host.convert .f64 .f32 value) g.fp16Ovfl
    let result :=
      if g.fp16Ovfl && finite && value &&& 0x7fffffffffffffff == 0x7ff0000000000000 then
        (if value.msb then 0x8000 else 0) ||| 0x7bff
      else result
    let result :=
      if (omod != 0 || g.flushOut) && result &&& 0x7c00 == 0 then result &&& 0x8000 else result
    return result.setWidth 32
  else return aluOutputF32 (flushDenormF32 (Host.convert .f64 .f32 value)) mode

/-- The exact models as the pseudo-scalar forms call them: `unary_exact_value<Op>(flags, mode, raw,
false)` (`Math.unaryExactValue` with `rdna3 = false`) or `half_unary_exact_value<Op>(flags, mode,
raw)` (`Math.halfUnaryExactValue`, `Rdna3 = PreserveClampNan = false`) on the low half, the result
zero-extended.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:168-175 @ e74d2436 -/
def exactValue (op : Op) (half : Bool) (g : GuestFp) (mode : BitVec 64) (raw : BitVec 32) :
    Except RjError (BitVec 32) := do
  if half then
    return (← Math.halfUnaryExactValue op.unary false false g mode (raw.setWidth 16)).setWidth 32
  return Math.unaryExactValue op.unary false g mode raw

/-- `run<Op, Half>(flags, mode, d, raw)` with resolved `flags`: validate the controls, then the
exact model (exact modes: `Math.unaryExactValue` / `Math.halfUnaryExactValue`, FP16 zero-extended)
or `evaluate_loose`. `mode` is the 32-bit
`instruction_flags`, whose upper word the entries have rejected.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:158-177 @ e74d2436 -/
def run (op : Op) (half : Bool) (flags mode : BitVec 64) (raw : BitVec 32) :
    Except RjError (BitVec 32) := do
  validate flags (mode &&& ~~~kModifiers) (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  let g := GuestFp.ofFlags flags
  if isExact flags then return ← exactValue op half g mode raw
  evaluateLoose op half g mode raw

/-- The unsuffixed entries (`rj_arith_v_s_{exp,log,rcp,rsq,sqrt}_f{16,32}`): resolve
Compatibility to strict, validate the semantics, reject FP status and any upper
`instruction_flags` word, then `run`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:213-391 @ e74d2436 -/
def entry (op : Op) (half : Bool) (flags inst : BitVec 64) (a : BitVec 32) :
    Except RjError (BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  run op half flags inst a

/-- `run_gfx1250<Op, Half>` (the `_gfx1250` entries): resolve Compatibility to Loose, validate,
reject strict modes, return a NaN input through `nan_result`, then the exact model for a
Compatibility request or `evaluate_loose` (semantics bits cleared) otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:179-209 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:393-451 @ e74d2436 -/
def entryGfx1250 (op : Op) (half : Bool) (flags inst : BitVec 64) (a : BitVec 32) :
    Except RjError (BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags (inst &&& ~~~kModifiers) (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if a &&& fpMag half > fpInf half then return nanResult half a inst
  let g := GuestFp.ofFlags flags
  if compatibility then return ← exactValue op half g inst a
  evaluateLoose op half g inst a

end RjArith.Scalar.Pseudo
