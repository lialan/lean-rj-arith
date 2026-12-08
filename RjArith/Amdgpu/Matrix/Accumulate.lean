-- SPDX-License-Identifier: MIT
import RjArith.Float.Host
import RjArith.Matrix.Layout

/-!
# Matrix element widening and host accumulation

Format-generic pieces of the floating-point matrix kernels (gfx1250 WMMA/SWMMAC here; meant for
reuse by the MFMA, older WMMA and FP DOT kernels):

* element widening to FP32 as upstream's `float_encoding.h` and `mixed_formats.h` do it, NaNs
  included (`bf16ToF32`, `f16ToF32`, `fp8ToF32`, `matrixDecodeSubbyte`, `matrixDecode`), and the
  final FP32 → FP16 narrowing (`f32ToF16`);
* `matrixNanFma`, the inherited deterministic NaN priority of the compatibility reductions;
* ordered reductions over `k = 0, 1, …, n - 1` with the host operations of `RjArith.Float.Host`
  (`loop`, `fmaChain`, `mulAddChain`, `nanFmaChain`).

Gap G4 (docs/SPEC.md §10): when two NaNs meet in a host `float` operation, the x86 SSE rule
returns the operation's first source, and which C++ operand the compiler makes the first source is
a property of the pinned binary (for a `fmaf`/`fma` call the host library's NaN choice too,
`hostFmaCall`). `FmaOrder` and `MulAddOrder` name that choice; each kernel uses a
named rule, marked "binary-observed", read from the disassembly of the pinned CPU-level-0 objects
(`build-e74d2436/lib/arith/src/CMakeFiles/rj_arith.dir/wmma/*.cpp.o`). On NaN-free calls
(docs/SPEC.md §3) the choice is irrelevant; it decides the NaN bits only on the bit-exact
compatibility paths. Every rule must be re-read on a re-pin.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)", §10 G4
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:18-125 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:10-26 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix
open RjArith RjArith.Float

/-! ## Element widening and narrowing -/

/-- Whether an FP32 encoding is a NaN (`(as_bits(x) & 0x7fffffff) > 0x7f800000`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:13 @ e74d2436 -/
def isNaNF32 (x : BitVec 32) : Bool := x.toNat % 0x80000000 > 0x7f800000

/-- The subnormal normalisation loop of upstream's widenings (`exponent = 1; while (!(fraction &
(1 << bits))) { fraction <<= 1; --exponent; }`), with `fuel` bounding the iterations: returns the
shifted fraction and the exponent. A nonzero `bits`-bit fraction needs at most `bits` steps.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:33-37,116-120 @ e74d2436 -/
def normalizeSubnormal (bits : Nat) : Nat → Nat → Int → Nat × Int
  | 0, f, e => (f, e)
  | fuel + 1, f, e =>
    if f &&& 2 ^ bits != 0 then (f, e) else normalizeSubnormal bits fuel (f <<< 1) (e - 1)

/-- `bf16_to_float`: the BF16 encoding in the high half (sign, payload and subnormals kept).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:18-19 @ e74d2436 -/
def bf16ToF32 (x : BitVec 16) : BitVec 32 := BitVec.ofNat 32 (x.toNat <<< 16)

/-- `f16_to_float`: exact widening; NaNs keep sign and payload (signaling NaNs are not quieted).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (x : BitVec 16) : BitVec 32 :=
  let b := x.toNat
  let sign := (b &&& 0x8000) <<< 16
  let exponent := b >>> 10 &&& 31
  let fraction := b &&& 1023
  BitVec.ofNat 32 <|
    if exponent = 31 then sign ||| 0x7f800000 ||| fraction <<< 13
    else if exponent = 0 then
      if fraction = 0 then sign
      else
        let (f, e) := normalizeSubnormal 10 11 fraction 1
        sign ||| (e + 112).toNat <<< 23 ||| (f &&& 1023) <<< 13
    else sign ||| (exponent + 112) <<< 23 ||| fraction <<< 13

/-- `fp8_to_float<Bf8>` (OCP, `Fnuz = false`): OCP E4M3 (`bf8 = false`; NaN `S.1111.111`, no
infinities) or BF8 E5M2 (`bf8 = true`); NaNs become `sign | 0x7fc00000`; finite values widen
exactly.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:88-125 @ e74d2436 -/
def fp8ToF32 (bf8 : Bool) (x : BitVec 8) : BitVec 32 :=
  let b := x.toNat
  let fractionBits := if bf8 then 2 else 3
  let bias := if bf8 then 15 else 7
  let maxExponent := if bf8 then 31 else 15
  let sign := (b &&& 0x80) <<< 24
  let exponent := (b &&& 0x7f) >>> fractionBits
  let fraction := b &&& (2 ^ fractionBits - 1)
  BitVec.ofNat 32 <|
    if exponent = maxExponent ∧ ((bf8 ∧ fraction ≠ 0) ∨ (!bf8 ∧ fraction = 7)) then
      sign ||| 0x7fc00000
    else if exponent = maxExponent ∧ bf8 then sign ||| 0x7f800000
    else if exponent = 0 then
      if fraction = 0 then sign
      else
        let (f, e) := normalizeSubnormal fractionBits (fractionBits + 1) fraction 1
        sign ||| (e + 127 - bias).toNat <<< 23 ||| (f &&& (2 ^ fractionBits - 1)) <<< (23 - fractionBits)
    else sign ||| (exponent + 127 - bias) <<< 23 ||| fraction <<< (23 - fractionBits)

/-- `float_to_f16(value, saturate)`: nearest-even FP32 → FP16; NaNs keep sign and the top
payload bits (a payload that vanishes becomes 1); overflow gives infinity, or the largest finite
value when `saturate` (finite overflow only; infinities stay infinite).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def f32ToF16 (x : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let bits := x.toNat
  let sign := bits >>> 16 &&& 0x8000
  let exponent := bits >>> 23 &&& 255
  let fraction := bits &&& 0x7fffff
  let overflow := sign ||| (if saturate then 0x7bff else 0x7c00)
  BitVec.ofNat 16 <|
    if exponent = 255 then
      let payload := fraction >>> 13
      sign ||| 0x7c00 ||| (if fraction ≠ 0 then (if payload ≠ 0 then payload else 1) else 0)
    else
      let adjusted : Int := exponent - 112
      if adjusted ≤ 0 then
        if adjusted < -10 then sign
        else
          let significand := fraction ||| 0x800000
          let shift := (14 - adjusted).toNat
          let rounded := significand >>> shift
          let tail := significand &&& (2 ^ shift - 1)
          let half := 2 ^ (shift - 1)
          let up := decide (tail > half) || (decide (tail = half) && rounded % 2 == 1)
          sign ||| (rounded + if up then 1 else 0)
      else if adjusted ≥ 31 then overflow
      else
        let rounded := fraction >>> 13
        let tail := fraction &&& 8191
        let up := decide (tail > 4096) || (decide (tail = 4096) && rounded % 2 == 1)
        let rounded := rounded + if up then 1 else 0
        let (rounded, adjusted) := if rounded = 1024 then (0, adjusted + 1) else (rounded, adjusted)
        if adjusted ≥ 31 then overflow else sign ||| adjusted.toNat <<< 10 ||| rounded

/-- The FP32 encoding of `fraction * 2^-shift` for a small `fraction` (`float(fraction) *
0x1p-<shift>f`, an exact product).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:24-25 @ e74d2436 -/
def f32OfScaledNat (fraction shift : Nat) : BitVec 32 := Host.roundRne .f32 ⟨false, fraction, -shift⟩

/-- `matrix_decode_subbyte`: an FP6 E2M3 (`format` 2), BF6 E3M2 (3) or FP4 E2M1 (4) code (no
infinities or NaNs) widened exactly; subnormals are `float(fraction) * 2^-k` with the sign ORed in.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:14-29 @ e74d2436 -/
def matrixDecodeSubbyte (value format : Nat) : BitVec 32 :=
  let fractionBits := if format = 2 then 3 else if format = 3 then 2 else 1
  let bits := Matrix.matrixFormatBits format
  let bias := if format = 3 then 3 else 1
  let sign := value >>> (bits - 1) <<< 31
  let magnitude := value &&& (2 ^ (bits - 1) - 1)
  let exponent := magnitude >>> fractionBits
  let fraction := magnitude &&& (2 ^ fractionBits - 1)
  if exponent = 0 then
    let shift := if format = 2 then 3 else if format = 3 then 4 else 1
    f32OfScaledNat fraction shift ||| BitVec.ofNat 32 sign
  else
    BitVec.ofNat 32 (sign ||| (exponent + 127 - bias) <<< 23 ||| fraction <<< (23 - fractionBits))

/-- The value decoding of `matrix_read_packed`: format 0 OCP FP8 E4M3, 1 BF8 E5M2, otherwise
`matrixDecodeSubbyte`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:39-45 @ e74d2436 -/
def matrixDecode (value format : Nat) : BitVec 32 :=
  if format = 0 then fp8ToF32 false (BitVec.ofNat 8 value)
  else if format = 1 then fp8ToF32 true (BitVec.ofNat 8 value)
  else matrixDecodeSubbyte value format

/-! ## Deterministic NaN priority -/

/-- Binary-observed: a compiled call `fmaf(x, y, z)` (or `fma`) of the pinned binary. glibc 2.35
on the oracle host dispatches to `__fmaf_fma3`/`__fma_fma3` (`vfmadd213ss`/`sd` with `x` as
destination), which computes the correctly rounded `y * x + z` and, with NaN operands, returns
the quieted NaN of `y` first, then `x`, then `z` (observed on the oracle host for every
combination of 1, 0, ∞, quiet and signaling NaN operands: `fmaf(n1, n2, n3) = n2`,
`fmaf(n1, 1, n3) = n1`, `fma(n1, n2, 1) = n2`). `Host.fma` returns the first NaN of its own
operand list, so the call is `Host.fma f y x z`; every other result is symmetric in `x`, `y`. -/
def hostFmaCall (f : Format) (x y z : BitVec f.width) : BitVec f.width := Host.fma f y x z

/-- `matrix_nan_fma(a, b, c)`: the host `fmaf(a, b, c)`; a NaN result becomes the first NaN of
`a`, `b`, `c`, quieted, or the default NaN `0xffc00000` when no operand is a NaN.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:10-26 @ e74d2436 -/
def matrixNanFma (a b c : BitVec 32) : BitVec 32 :=
  let result := hostFmaCall .f32 a b c
  if !isNaNF32 result then result
  else if isNaNF32 a then a ||| 0x00400000
  else if isNaNF32 b then b ||| 0x00400000
  else if isNaNF32 c then c ||| 0x00400000
  else 0xffc00000

/-! ## Ordered reductions -/

/-- The C loop `for (k = 0; k < n; ++k) acc = step(k, acc);` over an accumulator. -/
def loop {α : Type} (n : Nat) (step : Nat → α → α) (init : α) : α :=
  Nat.fold n (fun k _ acc => step k acc) init

/-- Which factor a compiled `fma(x, y, acc)` call passes first (`ab`: the A factor `x`; `ba`:
the B factor `y`). With two NaN factors the order decides the NaN (`hostFmaCall`, gap G4). -/
inductive FmaOrder where
  | ab
  | ba
  deriving DecidableEq, Repr

/-- One FMA step `acc = fma(x, y, acc)` with the factors in compiled order. -/
def FmaOrder.step (o : FmaOrder) (f : Format) (x y acc : BitVec f.width) : BitVec f.width :=
  match o with
  | .ab => hostFmaCall f x y acc
  | .ba => hostFmaCall f y x acc

/-- `acc = fma(x(k), y(k), acc)` for `k = 0 … n - 1` (`__builtin_fmaf`/`::fma` chains). -/
def fmaChain (f : Format) (o : FmaOrder) (n : Nat) (x y : Nat → BitVec f.width)
    (init : BitVec f.width) : BitVec f.width :=
  loop n (fun k acc => o.step f (x k) (y k) acc) init

/-- The compiled operand order of `acc += x * y` (`-ffp-contract=off`: a rounded product, then a
rounded sum): whether the product's first source is the B factor `y`, and whether step `k`'s sum
takes the product as first source (`product + acc`) or the accumulator (`acc + product`). -/
structure MulAddOrder where
  mulBFirst : Bool
  productFirst : Nat → Bool

/-- One step `acc += x * y` in compiled order. -/
def MulAddOrder.step (o : MulAddOrder) (f : Format) (k : Nat) (x y acc : BitVec f.width) :
    BitVec f.width :=
  let p := if o.mulBFirst then Host.mul f y x else Host.mul f x y
  if o.productFirst k then Host.add f p acc else Host.add f acc p

/-- `acc += x(k) * y(k)` for `k = 0 … n - 1`. -/
def mulAddChain (f : Format) (o : MulAddOrder) (n : Nat) (x y : Nat → BitVec f.width)
    (init : BitVec f.width) : BitVec f.width :=
  loop n (fun k acc => o.step f k (x k) (y k) acc) init

/-- `acc = matrix_nan_fma(x(k), y(k), acc)` for `k = 0 … n - 1`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:121-126 @ e74d2436 -/
def nanFmaChain (n : Nat) (x y : Nat → BitVec 32) (init : BitVec 32) : BitVec 32 :=
  loop n (fun k acc => matrixNanFma (x k) (y k) acc) init

/-! ## Binary-observed operand orders (gap G4)

Each rule below was read from the pinned CPU-level-0 object of its kernel (`objdump -d`; AT&T
syntax, so the destination register, which is the first source, is listed last). -/

/-- Binary-observed: the baseline gfx1250 FP16 → FP32 reduction (`acc += x * y`,
`evaluate<F32F16>` in `wmma_gfx1250_half.cpp`) and the FP8/BF8 K = 64 FP32-output reductions
(`evaluate<64, *, *, false>` in `wmma_gfx1250_fp8.cpp`) vectorise four K at a time: `mulps` with
the B values as first source, then four `addss` with the product first for `k % 4` in {0, 1, 2}
and the accumulator first for `k % 4 = 3`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:81-88 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:72-74 @ e74d2436 -/
def gfx1250AddOrderP : MulAddOrder := ⟨true, fun k => k % 4 != 3⟩

/-- Binary-observed: the baseline gfx1250 FP16 → packed FP16 reduction (`evaluate<F16>`) and the
other FP8/BF8 reductions (K = 128, and every packed FP16 output): `mulps` with the B values first,
then `addss` with the accumulator first for `k % 4` in {0, 3} and the product first for {1, 2}.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:81-88 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:72-74 @ e74d2436 -/
def gfx1250AddOrderQ : MulAddOrder := ⟨true, fun k => k % 4 == 1 || k % 4 == 2⟩

/-- Binary-observed: the unscaled gfx1250 mixed-format reduction (`gfx1250_mixed_kernel<M, 0>`)
vectorises over columns: `mulps` with the A value first, then `addps` with the accumulator first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:97-101 @ e74d2436 -/
def gfx1250MixedAddOrder : MulAddOrder := ⟨false, fun _ => false⟩

/-- Binary-observed: `V_WMMA_F32_16X16X4_F32`'s baseline `__builtin_fmaf(rows[row][k],
columns[k][col], acc)` calls `fmaf` with the B value first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_f32.h:38-44 @ e74d2436 -/
def wmmaF32FmaOrder : FmaOrder := .ba

/-- Binary-observed: the BF16-input WMMA reductions (`evaluate<F32Bf16>`, `<Bf16>`, `<Bf16F32>`)
call `fmaf(x, y, acc)` with the A value first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:84-86 @ e74d2436 -/
def wmmaBf16FmaOrder : FmaOrder := .ab

/-- Binary-observed: the scaled mixed-format block dots (`gfx1250_mixed_kernel<M, Block>`) call
`fmaf` with the B value first; the scaled block sum is then added with the scaled value as first
source (`addss scaled, result`), see `gfx1250ScaledAddFirst`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:81-94 @ e74d2436 -/
def gfx1250ScaledFmaOrder : FmaOrder := .ba

/-- Binary-observed: `result[row][col] += scaled` of the scaled mixed-format kernel compiles to
`scaled + result` (the scaled block value is the first source).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:91-93 @ e74d2436 -/
def gfx1250ScaledAddFirst : Bool := true

/-- Binary-observed: the gfx1251 FP64 WMMA baseline `::fma(rows[row][k], columns[k][col], acc)`
calls `fma` with the B value first.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:136-143 @ e74d2436 -/
def wmmaF64FmaOrder : FmaOrder := .ba

/-- Binary-observed: the loose gfx1250 SWMMAC baseline `__builtin_fmaf(values[t],
right[selected[t]][col], acc)` calls `fmaf` with the A value first.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:121-126 @ e74d2436 -/
def swmmacFmaOrder : FmaOrder := .ab

/-! ## Checks -/

/-- Widening examples: FP16 1.0, the smallest FP16 subnormal `2^-24`, a signaling FP16 NaN (kept
signaling), FP8 E4M3 448 and NaN, BF8 infinity and NaN (payload dropped), the smallest E4M3
subnormal `2^-9`, FP6 E2M3 subnormal 0.875 and FP4 E2M1 −0.5. -/
theorem widen_examples :
    f16ToF32 0x3c00 = 0x3f800000 ∧ f16ToF32 0x0001 = 0x33800000 ∧
    f16ToF32 0x7c01 = 0x7f802000 ∧ fp8ToF32 false 0x7e = 0x43e00000 ∧
    fp8ToF32 false 0xff = 0xffc00000 ∧ fp8ToF32 true 0x7c = 0x7f800000 ∧
    fp8ToF32 true 0x7d = 0x7fc00000 ∧ fp8ToF32 false 0x01 = 0x3b000000 ∧
    matrixDecode 0x07 2 = 0x3f600000 ∧ matrixDecode 0x9 4 = 0xbf000000 := by
  decide +kernel

/-- Narrowing examples: 1.0, 65520 overflows (or saturates to 65504), a NaN keeps its top payload
bits, `2^-25` ties to zero and `3 * 2^-26` rounds up to the smallest subnormal. -/
theorem f32ToF16_examples :
    f32ToF16 0x3f800000 false = 0x3c00 ∧ f32ToF16 0x477ff000 false = 0x7c00 ∧
    f32ToF16 0x477ff000 true = 0x7bff ∧ f32ToF16 0x7fc02000 false = 0x7e01 ∧
    f32ToF16 0x7f800001 false = 0x7c01 ∧ f32ToF16 0x33000000 false = 0x0000 ∧
    f32ToF16 0x33400000 false = 0x0001 := by
  decide +kernel

/-- The observed host `fmaf` NaN choices of `hostFmaCall`: `fmaf(n1, n2, n3) = n2`,
`fmaf(n1, 1, n3) = n1`, `fmaf(1, qNaN, sNaN)` keeps the quiet `y`, and `fmaf(0, ∞, qNaN)` returns
the quieted addend. -/
theorem hostFmaCall_examples :
    hostFmaCall .f32 0x7fc00001 0x7fc00002 0x7fc00003 = 0x7fc00002 ∧
    hostFmaCall .f32 0x7fc00001 0x3f800000 0x7fc00003 = 0x7fc00001 ∧
    hostFmaCall .f32 0x3f800000 0x7fc00011 0x7f800102 = 0x7fc00011 ∧
    hostFmaCall .f32 0x00000000 0x7f800000 0x7fc00101 = 0x7fc00101 := by
  decide +kernel

/-- `matrixNanFma` picks A, then B, then C, quieted; an invalid product gives `0xffc00000`. -/
theorem matrixNanFma_examples :
    matrixNanFma 0x7f800001 0x7fc00002 0x7fc00003 = 0x7fc00001 ∧
    matrixNanFma 0x3f800000 0xff800005 0x7fc00003 = 0xffc00005 ∧
    matrixNanFma 0x7f800000 0x00000000 0x3f800000 = 0xffc00000 ∧
    matrixNanFma 0x3f800000 0x40000000 0x3f800000 = 0x40400000 := by
  decide +kernel

end RjArith.Amdgpu.Matrix
