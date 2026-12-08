-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fma

/-!
# Graphics rounding helpers

The FP16 encoding helpers of `common/float_encoding.h` (`f16_to_float`, `float_to_f16`) and
`half_fma_clamp`, and the inherited compensated rounding of `graphics/rounding.h` that gfx10
interpolation and the BVH kernel use, in specification form:

- upstream's FP64 TwoSum with a round-to-odd residual (`add_exact`, `round_to_odd`, which uses
  libm `nextafter`) followed by `narrow_f32_bits` is the FP64 round-to-odd value of the exact
  result (`RjArith.Float.Exact.roundOdd 53`); narrowing it to FP32 (24 + 2 ≤ 53 bits) equals
  rounding the exact value directly, so these helpers round the exact value with `round`
  (tininess judged after rounding with an unbounded exponent, as `narrow_f32_bits` does when it
  flushes);
- exact zero sums follow IEEE 754 (`Exact.add`): matching zeros keep their sign, cancellation is
  `-0` only when rounding toward −∞;
- nonfinite operands take the host operation (`a + b`, `a - b`, `a * b`, `fma`), modelled by
  `RjArith.Float.Host`.

These primitives are not in the shared Float layer; they live here, owned by the graphics unit.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:1-289 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-77 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-! ## FP16 encodings -/

/-- Widen FP16 bits to FP32 exactly (`f16_to_float`): NaN payloads move up 13 bits without
quieting.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (h : BitVec 16) : BitVec 32 :=
  if h &&& 0x7c00 == 0x7c00 then
    ((h &&& 0x8000).setWidth 32 <<< 16) ||| 0x7f800000 ||| ((h &&& 0x3ff).setWidth 32 <<< 13)
  else (round .f32 {} (Format.f16.finiteValue h)).bits

/-- FP32 to FP16, nearest even (`float_to_f16`): finite overflow gives infinity, or the largest
finite value when `saturate`; NaNs keep the top ten payload bits without quieting (a payload
that truncates to zero becomes 1).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (v : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  if v &&& 0x7f800000 == 0x7f800000 then
    let sign : BitVec 16 := (v >>> 16).setWidth 16 &&& 0x8000
    let fraction := v &&& 0x7fffff
    let payload : BitVec 16 := (fraction >>> 13).setWidth 16
    sign ||| 0x7c00 ||| (if fraction == 0 then 0 else if payload == 0 then 1 else payload)
  else
    (round .f16 { overflow := if saturate then .saturate else .ieee }
      (Format.f32.finiteValue v)).bits

/-- Clamp FP16 bits to [0, 1], NaNs to `+0` (`half_fma_clamp`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:74-77 @ e74d2436 -/
def halfFmaClamp (v : BitVec 16) : BitVec 16 :=
  if v &&& 0x8000 != 0 || v &&& 0x7fff > 0x7c00 then 0
  else if v > 0x3c00 then 0x3c00
  else v

/-- Whether FP32 bits are infinite or NaN. -/
def nonfiniteF32 (v : BitVec 32) : Bool := v &&& 0x7fffffff ≥ 0x7f800000

/-- The host `float` CLAMP of the graphics loose paths: `!(v > 0) ? 0 : v > 1 ? 1 : v` (NaNs
become `+0`). -/
def hostClampF32 (v : BitVec 32) : BitVec 32 :=
  if !Host.gt .f32 v 0 then 0
  else if Host.gt .f32 v 0x3f800000 then 0x3f800000
  else v

/-! ## `graphics_rounding` -/

/-- `narrow_f32_bits` of the round-to-odd FP64 value of `x`: round to binary32 in `rounding`,
flushing results that are tiny with an unbounded exponent when `flushOutput` (keeping the sign).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:35-76 @ e74d2436 -/
def narrowF32 (x : Exact) (flushOutput : Bool) (rounding : RoundingMode) : BitVec 32 :=
  (round .f32 { mode := rounding, flushOutput } x).bits

/-- `add_f32`: the host sum when an operand is nonfinite, else the exact sum rounded in
`rounding` (`sum_f32` without flushing; matching zeros keep their sign).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:78-97 @ e74d2436 -/
def addF32 (rounding : RoundingMode) (a b : BitVec 32) : BitVec 32 :=
  if nonfiniteF32 a || nonfiniteF32 b then Host.addF32 a b
  else narrowF32 (Exact.add rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b))
    false rounding

/-- `subtract_f32`: `add_f32(a, -b)` for finite operands, else the host difference (a NaN
subtrahend keeps its sign).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:99-102 @ e74d2436 -/
def subF32 (rounding : RoundingMode) (a b : BitVec 32) : BitVec 32 :=
  if nonfiniteF32 a || nonfiniteF32 b then Host.subF32 a b
  else addF32 rounding a (b ^^^ 0x80000000)

/-- `multiply_f32`: the host product when an operand is nonfinite, else the exact product
rounded in `rounding`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:104-111 @ e74d2436 -/
def mulF32 (rounding : RoundingMode) (a b : BitVec 32) : BitVec 32 :=
  if nonfiniteF32 a || nonfiniteF32 b then Host.mulF32 a b
  else narrowF32 (Exact.mul (Format.f32.finiteValue a) (Format.f32.finiteValue b)) false rounding

/-- `graphics_rounding::fma_f32`: inputs flushed (keeping the sign) when `flushIn`; then the
RDNA3 FP32 FMA model (`RjArith.Amdgpu.Fp.fmaValueF32` with target gfx11): 0 × ∞ gives
`0xffc00000`, the first NaN is quieted only in IEEE mode, infinities by the IEEE rules (upstream's
host `fma` of infinities, whose NaN becomes `0xffc00000`), finite values rounded in `rounding`
with tiny results flushed when `flushOut` (`fma_finite_f32`, unbounded-exponent tininess).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:113-122 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:260-287 @ e74d2436 -/
def fmaF32 (a b c : BitVec 32) (rounding : RoundingMode) (flushIn flushOut ieee : Bool) :
    BitVec 32 :=
  let input (x : BitVec 32) : BitVec 32 := if flushIn then flushDenormF32 x else x
  let g : GuestFp := { rounding, flushIn := false, flushOut, ieee, dx10ClampOff := false,
                       fp16Ovfl := false, flushInF16 := some false }
  Fp.fmaValueF32 (input a) (input b) (input c) g .gfx11

/-- `round_f64_to_f16` of a finite value: rounding to binary16 in `rounding` (gradual underflow,
no flushing); overflow gives infinity or, with `fp16Ovfl` or a rounding that does not overflow
to infinity, the largest finite value. Upstream reaches the correctly rounded result through
`float_to_f16(float(value))` and a neighbor search.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:152-212 @ e74d2436 -/
def roundF16 (x : Exact) (rounding : RoundingMode) (fp16Ovfl : Bool) : BitVec 16 :=
  (round .f16 { mode := rounding, overflow := if fp16Ovfl then .saturate else .ieee } x).bits

/-- `fma_f32_to_f16_nearest_environment`, then `round_f16_result`: for finite operands the exact
`a * b + c` (IEEE zero signs), clamped to [0, 1] when `clamp` (≤ 0 gives `+0`), rounded by
`roundF16`; otherwise the FP64 value of the nonfinite FMA (the FP64 default NaN for 0 × ∞, else
the host FP64 `fma` of the widened operands), clamped when `clamp` (a NaN only when
`clampNaNToZero`), then narrowed by `float_to_f16(float(value))`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/rounding.h:216-258 @ e74d2436 -/
def fmaF32ToF16Nearest (a b c : BitVec 32) (rounding : RoundingMode)
    (clamp fp16Ovfl clampNaNToZero : Bool) : BitVec 16 :=
  if !nonfiniteF32 a && !nonfiniteF32 b && !nonfiniteF32 c then
    let x := Exact.fma rounding (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)
    let x :=
      if clamp then
        (if x.cmp (Exact.zero) != .gt then Exact.zero
         else if x.cmp (Exact.pow2 0) == .gt then Exact.pow2 0 else x)
      else x
    roundF16 x rounding fp16Ovfl
  else
    let aAbs := a &&& 0x7fffffff
    let bAbs := b &&& 0x7fffffff
    let invalidProduct := (aAbs == 0 && bAbs == 0x7f800000) || (bAbs == 0 && aAbs == 0x7f800000)
    let value : BitVec 64 :=
      if invalidProduct then 0xfff8000000000000
      else Host.fma .f64 (Host.f32ToF64 a) (Host.f32ToF64 b) (Host.f32ToF64 c)
    let nan := Format.f64.isNaN value
    let value : BitVec 64 :=
      if clamp && (clampNaNToZero || !nan) then
        (if nan || Host.le .f64 value 0 then 0
         else if Host.gt .f64 value 0x3ff0000000000000 then 0x3ff0000000000000 else value)
      else value
    if Format.f64.isFinite value then roundF16 (Format.f64.finiteValue value) rounding fp16Ovfl
    else floatToF16 (Host.f64ToF32 value)

/-! ## Examples -/

/-- FP16 widening and narrowing (subnormals, ties, saturation, NaN payloads), the graphics
rounding helpers' directed rounding and zero signs. -/
theorem rounding_examples :
    f16ToF32 0x0001 = 0x33800000 ∧ f16ToF32 0x7c01 = 0x7f802000 ∧ f16ToF32 0xbc00 = 0xbf800000 ∧
    floatToF16 0x3f800000 = 0x3c00 ∧ floatToF16 0x477ff000 = 0x7c00 ∧
    floatToF16 0x477ff000 true = 0x7bff ∧ floatToF16 0x7f800001 = 0x7c01 ∧
    floatToF16 0xff802000 = 0xfc01 ∧ floatToF16 0x33000000 = 0x0000 ∧
    floatToF16 0x33000001 = 0x0001 ∧
    addF32 .nearestEven 0x3f800000 0xbf800000 = 0 ∧ addF32 .towardNeg 0x3f800000 0xbf800000 =
      0x80000000 ∧ addF32 .towardZero 0x3f800000 0x33800000 = 0x3f800000 ∧
    addF32 .towardPos 0x3f800000 0x33800000 = 0x3f800001 ∧
    mulF32 .towardZero 0x7f000000 0x40000000 = 0x7f7fffff ∧
    fmaF32 0x00000001 0x3f800000 0 .nearestEven true false false = 0 ∧
    fmaF32 0x7f800001 0x3f800000 0 .nearestEven false false true = 0x7fc00001 ∧
    fmaF32ToF16Nearest 0x3f800000 0x3f800000 0x3f800000 .nearestEven false false true = 0x4000 ∧
    fmaF32ToF16Nearest 0x3f800000 0x3f800000 0x3f800000 .nearestEven true false true = 0x3c00 ∧
    fmaF32ToF16Nearest 0x47800000 0x3f800000 0 .nearestEven false true true = 0x7bff ∧
    fmaF32ToF16Nearest 0x47800000 0x3f800000 0 .towardZero false false true = 0x7bff ∧
    fmaF32ToF16Nearest 0x7f800001 0x3f800000 0 .nearestEven false false true = 0x7e00 := by
  decide +kernel

end RjArith.Amdgpu.Graphics
