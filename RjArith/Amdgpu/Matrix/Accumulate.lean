-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary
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
  (`fmaChain`, `mulAddChain`, `nanFmaChain`, `Nat.fold` loops).

Gap G4 (docs/SPEC.md §10): when two NaNs meet in a host `float` operation, the x86 SSE rule
returns the operation's first source, and which C++ operand the compiler makes the first source is
a property of the pinned binary. For a `fmaf`/`fma` call the compiler may likewise swap the two
factors (the multiplication is commutative), and libm then picks the NaN among the call's
arguments (`Host.fma`: `y`, `x`, `z`). `FmaOrder` and `MulAddOrder` name the compiled order; each
kernel module defines its own named rules, marked "binary-observed", read from the disassembly of
the pinned CPU-level-0 objects. On NaN-free calls (docs/SPEC.md §3) the choice is irrelevant
(`FmaOrder.step_comm`, `fmaChain_comm`, `MulAddOrder.step_comm`); it decides the NaN bits only on
the bit-exact compatibility paths. Every rule must be re-read on a
re-pin.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)", §10 G4
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:18-125 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:10-26 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix
open RjArith RjArith.Float

/-! ## Element widening and narrowing -/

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

/-- `matrix_nan_fma(a, b, c)`: the host `fmaf(a, b, c)`; a NaN result (`(as_bits(x) & 0x7fffffff)
> 0x7f800000`, `Fp.isNaNF32`) becomes the first NaN of `a`, `b`, `c`, quieted, or the default NaN
`0xffc00000` when no operand is a NaN.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:10-26 @ e74d2436 -/
def matrixNanFma (a b c : BitVec 32) : BitVec 32 :=
  let result := Host.fma .f32 a b c
  if !Fp.isNaNF32 result then result
  else if Fp.isNaNF32 a then a ||| 0x00400000
  else if Fp.isNaNF32 b then b ||| 0x00400000
  else if Fp.isNaNF32 c then c ||| 0x00400000
  else 0xffc00000

/-! ## Ordered reductions -/

/-- Which factor a compiled `fma(x, y, acc)` call passes as its first argument (`ab`: the A
factor `x`; `ba`: the B factor `y`). With two NaN factors the order decides the NaN: glibc's
`fmaf`/`fma` (`Host.fma`) returns the second argument's NaN first (gap G4). -/
inductive FmaOrder where
  | ab
  | ba
  deriving DecidableEq, Repr

/-- One FMA step `acc = fma(x, y, acc)` with the factors in compiled argument order. -/
def FmaOrder.step (o : FmaOrder) (f : Format) (x y acc : BitVec f.width) : BitVec f.width :=
  match o with
  | .ab => Host.fma f x y acc
  | .ba => Host.fma f y x acc

/-- `acc = fma(x(k), y(k), acc)` for `k = 0 … n - 1` (`__builtin_fmaf`/`::fma` chains; the C
loop `for (k = 0; k < n; ++k)` is `Nat.fold`). -/
def fmaChain (f : Format) (o : FmaOrder) (n : Nat) (x y : Nat → BitVec f.width)
    (init : BitVec f.width) : BitVec f.width :=
  Nat.fold n (fun k _ acc => o.step f (x k) (y k) acc) init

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
  Nat.fold n (fun k _ acc => o.step f k (x k) (y k) acc) init

/-- `acc = matrix_nan_fma(x(k), y(k), acc)` for `k = 0 … n - 1`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:121-126 @ e74d2436 -/
def nanFmaChain (n : Nat) (x y : Nat → BitVec 32) (init : BitVec 32) : BitVec 32 :=
  Nat.fold n (fun k _ acc => matrixNanFma (x k) (y k) acc) init

/-! ## Order independence

The compiled operand order of a step decides only which of two NaN operands survives. -/

/-- `Exact.mul` is commutative. -/
theorem exact_mul_comm (a b : Exact) : a.mul b = b.mul a := by
  simp only [Exact.mul, Nat.mul_comm, Int.add_comm, bne_comm]

/-- `Exact.add` is commutative (also the sign of an exact zero sum). -/
theorem exact_add_comm (rm : RoundingMode) (a b : Exact) : a.add rm b = b.add rm a := by
  unfold Exact.add Exact.align
  simp only [Int.min_comm b.exp a.exp]
  generalize a.sig <<< (a.exp - min a.exp b.exp).toNat = p
  generalize b.sig <<< (b.exp - min a.exp b.exp).toNat = q
  by_cases hs : a.neg = b.neg
  · simp [hs, Nat.add_comm]
  · have h1 : (b.neg == a.neg) = false := by simp; exact fun h => hs h.symm
    have h2 : (a.neg == b.neg) = false := by simp [hs]
    simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
    by_cases hpq : p < q <;> by_cases hqp : q < p <;> simp [hpq, hqp] <;> omega

/-- The first NaN of `y :: x :: rest` and of `x :: y :: rest` agree unless both `x` and `y` are
NaNs. -/
theorem select_swap {f : Format} (r : NaNRule f) (x y : BitVec f.width) (rest : List (BitVec f.width))
    (h : ¬(f.isNaN x = true ∧ f.isNaN y = true)) :
    r.select (y :: x :: rest) = r.select (x :: y :: rest) := by
  unfold NaNRule.select
  cases hx : f.isNaN x <;> cases hy : f.isNaN y <;> simp_all [List.find?]

/-- `Host.fma` is symmetric in its factors unless both are NaNs. -/
theorem host_fma_swap (f : Format) (x y z : BitVec f.width)
    (h : ¬(f.isNaN x = true ∧ f.isNaN y = true)) : Host.fma f y x z = Host.fma f x y z := by
  unfold Host.fma
  rw [select_swap _ y x _ (fun h2 => h ⟨h2.2, h2.1⟩), select_swap _ x y _ h]
  split
  · rfl
  · cases f.isInf x <;> cases f.isInf y <;> cases f.isZero x <;> cases f.isZero y <;>
      simp only [Bool.or_false, Bool.and_true, Bool.and_false, Bool.or_true,
        bne_comm (a := f.neg y)] <;>
      cases f.toExact? x <;> cases f.toExact? y <;> cases f.toExact? z <;>
      simp [Exact.fma, exact_mul_comm]

/-- `Host.mul` is commutative unless both operands are NaNs. -/
theorem host_mul_swap (f : Format) (x y : BitVec f.width)
    (h : ¬(f.isNaN x = true ∧ f.isNaN y = true)) : Host.mul f y x = Host.mul f x y := by
  unfold Host.mul
  rw [select_swap _ x y _ h]
  split
  · rfl
  · cases f.decode x <;> cases f.decode y <;> simp [exact_mul_comm, bne_comm]

/-- An FP32 infinity of a given sign has one encoding. -/
theorem f32_inf_eq {x y : BitVec Format.f32.width} {s t : Bool}
    (hx : Format.f32.decode x = .inf s) (hy : Format.f32.decode y = .inf t) (hst : s = t) : x = y := by
  have hxl := x.isLt
  have hyl := y.isLt
  simp only [Format.decode] at hx hy
  split at hx <;> (try contradiction)
  split at hx <;> (try contradiction)
  split at hy <;> (try contradiction)
  split at hy <;> (try contradiction)
  rename_i _ hix _ hiy
  simp only [Value.inf.injEq] at hx hy
  subst hst
  simp [Format.isInf, Format.expField, Format.fracField, Format.mag, Format.expAllOnes, Format.f32,
    Format.neg, Format.width, Format.signBits] at hix hiy hx hy hxl hyl
  apply BitVec.eq_of_toNat_eq
  simp only [Bool.cond_true, Nat.reduceAdd, Format.width, Format.f32, Format.signBits] at *
  cases s <;> simp only [decide_eq_true_eq, decide_eq_false_iff_not] at hx hy <;> omega

/-- FP32 `Host.add` is commutative unless both operands are NaNs. -/
theorem host_add_swap_f32 (x y : BitVec Format.f32.width)
    (h : ¬(Format.f32.isNaN x = true ∧ Format.f32.isNaN y = true)) :
    Host.add .f32 y x = Host.add .f32 x y := by
  unfold Host.add
  rw [select_swap _ x y _ h]
  split
  · rfl
  · cases hx : Format.f32.decode x <;> cases hy : Format.f32.decode y <;> simp [exact_add_comm]
    rename_i s t
    by_cases hst : s = t
    · subst hst; simp; exact f32_inf_eq hy hx rfl
    · simp [hst, Ne.symm hst]

/-- The factor order of an FMA step matters only when both factors are NaNs. -/
theorem FmaOrder.step_comm (o o' : FmaOrder) (f : Format) (x y acc : BitVec f.width)
    (h : ¬(f.isNaN x = true ∧ f.isNaN y = true)) : o.step f x y acc = o'.step f x y acc := by
  have := host_fma_swap f x y acc h
  cases o <;> cases o' <;> simp [FmaOrder.step, this]

/-- An FMA chain is independent of the factor order when no step has two NaN factors. -/
theorem fmaChain_comm (f : Format) (o o' : FmaOrder) (n : Nat) (x y : Nat → BitVec f.width)
    (init : BitVec f.width) (h : ∀ k < n, ¬(f.isNaN (x k) = true ∧ f.isNaN (y k) = true)) :
    fmaChain f o n x y init = fmaChain f o' n x y init := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [fmaChain, Nat.fold_succ] at *
    rw [ih (fun k hk => h k (by omega))]
    exact FmaOrder.step_comm o o' f _ _ _ (h n (by omega))

/-- The operand orders of an FP32 multiply-add step (`acc += x * y`) matter only when both factors
are NaNs or both the product and the accumulator are NaNs. -/
theorem MulAddOrder.step_comm (o o' : MulAddOrder) (k : Nat) (x y acc : BitVec Format.f32.width)
    (hxy : ¬(Format.f32.isNaN x = true ∧ Format.f32.isNaN y = true))
    (hpa : ¬(Format.f32.isNaN (Host.mul .f32 x y) = true ∧ Format.f32.isNaN acc = true)) :
    o.step .f32 k x y acc = o'.step .f32 k x y acc := by
  have hm := host_mul_swap .f32 x y hxy
  have ha := host_add_swap_f32 (Host.mul .f32 x y) acc hpa
  unfold MulAddOrder.step
  simp only [hm, ha, ite_self]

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

/-- Two NaN factors in an FMA step: the compiled `fmaf(x, y, acc)` (`ab`, the BF16 WMMA order)
returns the B factor's NaN, `fmaf(y, x, acc)` (`ba`) the A factor's; a NaN addend survives an
invalid product. -/
theorem fmaStep_nan_examples :
    FmaOrder.step .ab .f32 0x7fc00001 0x7fc00002 0x7fc00003 = 0x7fc00002 ∧
    FmaOrder.step .ba .f32 0x7fc00001 0x7fc00002 0x7fc00003 = 0x7fc00001 ∧
    FmaOrder.step .ab .f32 0x7fc00001 0x3f800000 0x7fc00003 = 0x7fc00001 ∧
    FmaOrder.step .ab .f32 0x00000000 0x7f800000 0x7fc00101 = 0x7fc00101 := by
  decide +kernel

/-- `matrixNanFma` picks A, then B, then C, quieted; an invalid product gives `0xffc00000`. -/
theorem matrixNanFma_examples :
    matrixNanFma 0x7f800001 0x7fc00002 0x7fc00003 = 0x7fc00001 ∧
    matrixNanFma 0x3f800000 0xff800005 0x7fc00003 = 0xffc00005 ∧
    matrixNanFma 0x7f800000 0x00000000 0x3f800000 = 0xffc00000 ∧
    matrixNanFma 0x3f800000 0x40000000 0x3f800000 = 0x40400000 := by
  decide +kernel

end RjArith.Amdgpu.Matrix
