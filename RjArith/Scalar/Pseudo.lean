-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon
import RjArith.Scalar.HalfExpLog
import RjArith.Scalar.UnaryModels

/-!
# Scalar-result FP16/FP32 transcendentals (`src/scalar/pseudo_scalar.cpp`)

`V_S_{EXP,LOG,RCP,RSQ,SQRT}_F{16,32}`, unsuffixed and `_gfx1250`: one FP operand in a scalar
word, the result in the 32-bit word `d` (FP16 results zero-extended); errors return before any
output is written and the status word is never touched.

Controls: `flags` accepts the guest flush controls (`validate(flags, mode & ~kModifiers,
FLUSH_INPUT_DENORMALS | FLUSH_OUTPUT_DENORMALS)`), `instruction_flags` the source ABS/NEG and the
output OMOD/CLAMP. The unsuffixed forms resolve Compatibility to strict and reject FP status and
any upper `instruction_flags` word; the exact modes run the integer models of `math/unary_exact.h`
(FP32, `rdna3 = false`) and `math/half_unary_exact.h` (FP16, `Rdna3 = PreserveClampNan = false`),
and Loose runs `evaluate_loose`, which narrows host `double` arithmetic (`Host.div`/`Host.sqrt`
at `.f64`). The gfx1250 forms resolve Compatibility to Loose, reject strict modes, return NaN
inputs directly, and run the exact models only for Compatibility requests.

Gaps: Loose EXP/LOG call FP32 libm (`__builtin_exp2f`/`__builtin_log2f`, gap G3) and return
`notTranslated`; the exact FP16 EXP/LOG narrow a host FP64 `exp2`/`log2`
(`RjArith.Scalar.HalfExpLog`, gap G2) and propagate its result.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:20-451 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:23-97 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:24-182 @ e74d2436
-/
namespace RjArith.Scalar.Pseudo
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar RjArith.Scalar.UnaryModels

/-- The five pseudo-scalar operations (`rocjitsu::arith::Unary::{Exp,Log,Rcp,Rsq,Sqrt}`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:12 @ e74d2436 -/
inductive Op
  | exp
  | log
  | rcp
  | rsq
  | sqrt
  deriving DecidableEq, Repr

/-- The FP32 bit model of an operation (`rcp_f32_bits`, `sqrt_f32_bits`, `rsq_f32_bits`,
`exp_f32_bits`, `log_f32_bits`), given the input and `quiet_snan`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:79-89 @ e74d2436 -/
def Op.f32Bits : Op → BitVec 32 → Bool → BitVec 32
  | .exp => expF32Bits
  | .log => logF32Bits
  | .rcp => rcpF32Bits
  | .rsq => rsqF32Bits
  | .sqrt => sqrtF32Bits

/-- The accepted `instruction_flags`: source ABS/NEG, OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:23-24 @ e74d2436 -/
def kModifiers : BitVec 64 := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp

/-- The OMOD field `(mode >> 6) & 3`: 0 none, 1 `×2`, 2 `×4`, 3 `×0.5`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:118 @ e74d2436 -/
def omodOf (mode : BitVec 64) : Nat := ((mode >>> 6) &&& 3).toNat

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

/-- The OMOD multiplier `omod == 1 ? 2 : omod == 2 ? 4 : 0.5f` as an FP32 encoding.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:122 @ e74d2436 -/
def omodScaleF32 (omod : Nat) : BitVec 32 :=
  if omod = 1 then 0x40000000 else if omod = 2 then 0x40800000 else 0x3f000000

/-- The OMOD multiplier widened to `double` (exact).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:122 @ e74d2436 -/
def omodScaleF64 (omod : Nat) : BitVec 64 :=
  if omod = 1 then 0x4000000000000000 else if omod = 2 then 0x4010000000000000
  else 0x3fe0000000000000

/-- `evaluate_loose<Op, Half>(flags, mode, d, raw)`. NaNs of FP16 and of EXP/LOG take
`nan_result`; the word is masked (FP16), ABS/NEG applied, and inputs with a zero exponent field
flushed to their sign (FP32 always, FP16 under FLUSH_IN). Except for EXP, zeros give `±0` (SQRT;
`+0` under CLAMP, or OMOD for FP32) or the pole's infinity, and negative inputs other than RCP's
the quiet NaN (`+0` under CLAMP). The FP64 operand `x` (exact widening) gives `1 / x`,
`1 / sqrt(x)` or `sqrt(x)` in host `double`; EXP/LOG call FP32 libm (gap G3). FP16 scales and
clamps the `double`, narrows once through `float`, saturates an overflow of a finite input under
`FP16_OVFL`, and flushes tiny results under OMOD or FLUSH_OUT; FP32 rounds to `float`, flushes,
scales in `float` (a zero product becomes `+0`), clamps and flushes again.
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
    | .exp => throw (.notTranslated "G3 exp2f")
    | .log => throw (.notTranslated "G3 log2f")
    | .rcp => pure (Host.div .f64 one x)
    | .rsq => pure (Host.div .f64 one (Host.sqrt .f64 x))
    | .sqrt => pure (Host.sqrt .f64 x)
  let omod := omodOf mode
  if half then
    let value : BitVec 64 := if omod != 0 then Host.mul .f64 value (omodScaleF64 omod) else value
    let value : BitVec 64 :=
      if mode &&& aluClamp != 0 then
        if !Host.gt .f64 value 0 then 0 else if Host.gt .f64 value one then one else value
      else value
    let result := floatToF16 (Host.convert .f64 .f32 value) g.fp16Ovfl
    let result :=
      if g.fp16Ovfl && finite && value &&& 0x7fffffffffffffff == 0x7ff0000000000000 then
        (if value.msb then 0x8000 else 0) ||| 0x7bff
      else result
    let result :=
      if (omod != 0 || g.flushOut) && result &&& 0x7c00 == 0 then result &&& 0x8000 else result
    return result.setWidth 32
  else
    let rounded : BitVec 32 := Host.convert .f64 .f32 value
    let rounded := if rounded &&& 0x7f800000 == 0 then rounded &&& 0x80000000 else rounded
    let rounded : BitVec 32 :=
      if omod != 0 then
        let product : BitVec 32 := Host.mul .f32 rounded (omodScaleF32 omod)
        if Host.eq .f32 product 0 then 0 else product
      else rounded
    let rounded : BitVec 32 :=
      if mode &&& aluClamp != 0 then
        if !Host.gt .f32 rounded 0 then 0
        else if Host.gt .f32 rounded 0x3f800000 then 0x3f800000 else rounded
      else rounded
    return if rounded &&& 0x7f800000 == 0 then rounded &&& 0x80000000 else rounded

/-- `unary_exact_output(flags, mode, value)`: flush a subnormal value to its sign; OMOD on finite
values (a zero exponent field gives `+0`, halving exponent 1 the signed zero, overflow the
infinity or, when `rounding` (the `RJ_ARITH_FP_ROUND_*` field) is directed away from it, the
largest finite value); CLAMP (sign or NaN to `+0`, above one to one), keeping NaNs under
DX10_CLAMP_OFF.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:23-51 @ e74d2436 -/
def unaryExactOutput (rounding : Nat) (dx10ClampOff : Bool) (mode : BitVec 64)
    (value : BitVec 32) : BitVec 32 :=
  let omod := omodOf mode
  let value := if value &&& 0x7f800000 == 0 then value &&& 0x80000000 else value
  let magnitude := value &&& 0x7fffffff
  let value :=
    if omod != 0 && magnitude < 0x7f800000 then
      let exponent := (magnitude >>> 23).toNat
      if exponent = 0 then 0
      else if omod = 3 && exponent = 1 then value &&& 0x80000000
      else if omod != 3 && exponent + omod ≥ 255 then
        let away := rounding == (if value >>> 31 != 0 then 2 else 1)
        (value &&& 0x80000000) ||| (if rounding != 0 && !away then 0x7f7fffff else 0x7f800000)
      else if omod = 3 then value - 0x800000 else value + BitVec.ofNat 32 (omod <<< 23)
    else value
  if mode &&& aluClamp != 0 && (!dx10ClampOff || value &&& 0x7fffffff ≤ 0x7f800000) then
    if value &&& 0x80000000 != 0 || value &&& 0x7fffffff > 0x7f800000 then 0
    else if value > 0x3f800000 then 0x3f800000 else value
  else value

/-- `unary_exact_value<Op>(flags, mode, input, false)`: ABS/NEG, the FP32 model with
`quiet_snan` (always set when `rdna3` is false), then `unary_exact_output` with the rounding
field cleared (every operation here flushes: `unary_flushes_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_exact.h:53-97 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.h:14-16 @ e74d2436 -/
def unaryExactValue (op : Op) (g : GuestFp) (mode : BitVec 64) (input : BitVec 32) :
    BitVec 32 :=
  let input := if mode &&& aluAbsA != 0 then input &&& 0x7fffffff else input
  let input := if mode &&& aluNegA != 0 then input ^^^ 0x80000000 else input
  unaryExactOutput 0 g.dx10ClampOff mode (op.f32Bits input true)

/-- `half_unary_exact_value<Op, false, false>(flags, mode, raw)`. After ABS/NEG: EXP/LOG quiet
NaNs, map infinities (`-∞` to `+0` for EXP, to the quiet NaN for LOG), flush the input under
FLUSH_IN, give LOG of zero `-∞` (`0xfbff` under `FP16_OVFL`) and of negatives the quiet NaN, and
otherwise narrow the FP64 `exp2`/`log2` (`HalfExpLog`, gap G2), flushing under FLUSH_OUT.
RCP/RSQ/SQRT flush the input under FLUSH_IN, run the FP32 model on the widened input, narrow it
(`float_to_f16`, `FP16_OVFL` saturating, also an infinity from a finite input), and flush under
FLUSH_OUT. OMOD then applies to finite results (tiny results of RCP/EXP/LOG become `+0`, halving
their smallest normals the signed zero; overflow the infinity or `0x7bff` under `FP16_OVFL`),
CLAMP last. The arithmetic is on the 32-bit `value`, truncated at the end.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:24-104 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:148-182 @ e74d2436 -/
def halfUnaryExactValue (op : Op) (g : GuestFp) (mode : BitVec 64) (raw : BitVec 16) :
    Except RjError (BitVec 16) := do
  let omod := omodOf mode
  let input : BitVec 32 := raw.setWidth 32
  let input := if mode &&& aluAbsA != 0 then input &&& 0x7fff else input
  let input := if mode &&& aluNegA != 0 then input ^^^ 0x8000 else input
  let magnitude := input &&& 0x7fff
  let value : BitVec 32 ←
    if op == .exp || op == .log then
      if magnitude > 0x7c00 then pure (input ||| 0x200)
      else if magnitude == 0x7c00 then
        pure (if input &&& 0x8000 != 0 then (if op == .log then 0xfe00 else 0) else input)
      else do
        let flush := g.flushIn && magnitude < 0x400
        let input := if flush then input &&& 0x8000 else input
        let magnitude := if flush then 0 else magnitude
        let value : BitVec 32 ←
          if op == .log then
            if magnitude == 0 then pure (if g.fp16Ovfl then 0xfbff else 0xfc00)
            else if input &&& 0x8000 != 0 then pure 0xfe00
            else (·.setWidth 32) <$> HalfExpLog.log2Half (input.setWidth 16) g.fp16Ovfl
          else (·.setWidth 32) <$> HalfExpLog.exp2Half (input.setWidth 16) g.fp16Ovfl
        pure (if g.flushOut && value &&& 0x7fff < 0x400 then value &&& 0x8000 else value)
    else
      let input := if g.flushIn && magnitude < 0x400 then input &&& 0x8000 else input
      let wideResult := op.f32Bits (f16ToF32 (input.setWidth 16)) true
      let value : BitVec 32 := (floatToF16 wideResult g.fp16Ovfl).setWidth 32
      let value :=
        if g.fp16Ovfl && wideResult &&& 0x7fffffff == 0x7f800000 && magnitude < 0x7c00 then
          (value &&& 0x8000) ||| 0x7bff
        else value
      pure (if g.flushOut && value &&& 0x7fff < 0x400 then value &&& 0x8000 else value)
  -- OMOD: the overflow rounding is 0 (`unary_rounds_f32` is false), so only FP16_OVFL saturates.
  let magnitude := value &&& 0x7fff
  let tinyToZero := op == .rcp || op == .exp || op == .log
  let value :=
    if omod != 0 && magnitude < 0x7c00 then
      if magnitude == 0 || (tinyToZero && magnitude < 0x400) then 0
      else if omod = 3 && tinyToZero && magnitude < 0x800 then value &&& 0x8000
      else if omod = 3 then value - 0x400
      else if (magnitude >>> 10).toNat + omod ≥ 31 then
        (value &&& 0x8000) ||| (if g.fp16Ovfl then 0x7bff else 0x7c00)
      else value + BitVec.ofNat 32 (omod <<< 10)
    else value
  let value :=
    if mode &&& aluClamp != 0 then
      if value &&& 0x8000 != 0 || value &&& 0x7fff > 0x7c00 then 0
      else if value > 0x3c00 then 0x3c00 else value
    else value
  return value.setWidth 16

/-- `run<Op, Half>(flags, mode, d, raw)` with resolved `flags`: validate the controls, then the
exact model (exact modes; FP16 zero-extended) or `evaluate_loose`. `mode` is the 32-bit
`instruction_flags`, whose upper word the entries have rejected.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/pseudo_scalar.cpp:158-177 @ e74d2436 -/
def run (op : Op) (half : Bool) (flags mode : BitVec 64) (raw : BitVec 32) :
    Except RjError (BitVec 32) := do
  validate flags (mode &&& ~~~kModifiers) (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  let g := GuestFp.ofFlags flags
  if isExact flags then
    if half then return (← halfUnaryExactValue op g mode (raw.setWidth 16)).setWidth 32
    return unaryExactValue op g mode raw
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
  if compatibility then
    if half then return (← halfUnaryExactValue op g inst (a.setWidth 16)).setWidth 32
    return unaryExactValue op g inst a
  evaluateLoose op half g inst a

end RjArith.Scalar.Pseudo
