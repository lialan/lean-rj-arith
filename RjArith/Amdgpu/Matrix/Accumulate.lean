-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary
import RjArith.Float.Host
import RjArith.Float.RoundTheory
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
  (`fmaChain`, `mulAddChain`, `nanFmaChain`, `Nat.fold` loops), and their decode-once forms on
  tabulated `Option Exact` inputs (`fmaChainDec`, `nanFmaChainDec`, `mulAddChainDec`).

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

/-! ## Decode-once fast paths

The kernels decode every A/B element once into a table of `Option Exact` and run a step with
finite operands as one exact multiply-add and one rounding, skipping `Host`'s classification of
each operand (`toExactF32` decodes the accumulator). The fused chains are proved equal to their
reference chains (`fmaChainDec_eq`, `nanFmaChainDec_eq`). The unfused fast step
(`MulAddOrder.stepDec`) rounds the exact `acc + x * y` once, which equals `MulAddOrder.step` when
the rounded product is exact: its factors come from `exactProductFactor?`, which accepts only
values whose pairwise products are exact in binary32 (`roundRne_mul_exactProductFactor`), so the
unfused chain equals its reference too (`MulAddOrder.stepDec_eq`, `mulAddChainDec_eq`). The
compiled check `check_wmma1250_fastpath` (`RjArithTest/Wmma1250FastPath.lean`, run by
scripts/ci.sh) stays as a differential smoke test of the compiled code. -/

/-- `Host.fma` on three finite operands is its finite case: one rounding of the exact
`x * y + z`. -/
theorem host_fma_finite {f : Format} {x y z : BitVec f.width} {a b c : Exact}
    (hx : f.toExact? x = some a) (hy : f.toExact? y = some b) (hz : f.toExact? z = some c) :
    Host.fma f x y z = Host.roundRne f (Exact.fma .nearestEven a b c) := by
  have fin : ∀ {w : BitVec f.width} {v : Exact}, f.toExact? w = some v →
      f.isNaN w = false ∧ f.isInf w = false := by
    intro w v h
    unfold Format.toExact? Format.isFinite at h
    cases hn : f.isNaN w <;> cases hi : f.isInf w <;> simp_all
  obtain ⟨nx, ix⟩ := fin hx
  obtain ⟨ny, iy⟩ := fin hy
  obtain ⟨nz, iz⟩ := fin hz
  unfold Host.fma NaNRule.select
  simp [List.find?, nx, ny, nz, ix, iy, iz, hx, hy, hz]

/-- The finite value of an FP32 factor whose products with every other such factor are exact in
binary32: a zero, or a normal of at most 11 significant bits (fraction bits 12..0 clear) with
`2^-24 ≤ |x| < 2^16`; such products have at most 22 significant bits and `2^-48 ≤ |p| < 2^32`.
Every FP16, FP8/BF8, FP6 and FP4 value widened to FP32 qualifies; BF16 values outside that range
and FP32 subnormals give `none`, the reference step. -/
def exactProductFactor? (x : BitVec 32) : Option Exact :=
  let mag := x.toNat % 0x80000000
  if mag = 0 then toExactF32 x
  else
    let e := mag / 0x800000
    if 103 ≤ e ∧ e < 143 ∧ mag % 0x2000 = 0 then toExactF32 x else none

theorem exactProductFactor?_some {x : BitVec 32} {v : Exact} (h : exactProductFactor? x = some v) :
    Format.f32.toExact? x = some v := by
  rw [← toExactF32_eq]
  unfold exactProductFactor? at h
  dsimp only at h
  split at h
  · exact h
  · split at h
    · exact h
    · cases h

/-- One `fmaChain` step on pre-decoded factors (`a`, `b`): with a finite accumulator too,
`Host.fma`'s finite case, symmetric in the factors (`FmaOrder.stepDec_eq`); else `o.step`. -/
def FmaOrder.stepDec (o : FmaOrder) (x y : BitVec 32) (a b : Option Exact) (acc : BitVec 32) :
    BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c => Host.roundRne .f32 (Exact.fma .nearestEven a b c)
  | _, _, _ => o.step .f32 x y acc

/-- `FmaOrder.stepDec` as compiled (`FmaOrder.stepDec_csimp`): the sum through `Exact.addR`. -/
def FmaOrder.stepDecImpl (o : FmaOrder) (x y : BitVec 32) (a b : Option Exact) (acc : BitVec 32) :
    BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c =>
    Host.roundRne .f32 (Exact.addR (Format.f32.manBits + 1) .nearestEven (a.mul b) c)
  | _, _, _ => o.step .f32 x y acc

@[csimp] theorem FmaOrder.stepDec_csimp : @FmaOrder.stepDec = @FmaOrder.stepDecImpl := by
  funext o x y a b acc
  unfold FmaOrder.stepDec FmaOrder.stepDecImpl
  cases a <;> cases b <;> cases toExactF32 acc <;>
    simp only [Host.roundRne, round_fma_addR] <;> rfl

theorem FmaOrder.stepDec_eq (o : FmaOrder) (x y acc : BitVec 32) (a b : Option Exact)
    (ha : ∀ v, a = some v → Format.f32.toExact? x = some v)
    (hb : ∀ v, b = some v → Format.f32.toExact? y = some v) :
    o.stepDec x y a b acc = o.step .f32 x y acc := by
  unfold FmaOrder.stepDec
  cases a with
  | none => rfl
  | some a =>
    cases b with
    | none => rfl
    | some b =>
      cases hc : toExactF32 acc with
      | none => rfl
      | some c =>
        rw [toExactF32_eq] at hc
        have hx := ha a rfl
        have hy := hb b rfl
        cases o
        · exact (host_fma_finite hx hy hc).symm
        · show Host.roundRne .f32 (Exact.fma .nearestEven a b c) = Host.fma .f32 y x acc
          rw [host_fma_finite hy hx hc, Exact.fma, Exact.fma, exact_mul_comm a b]

/-- `fmaChain .f32` on pre-decoded factors (`xe`, `ye`: the finite values of `x`, `y` or `none`). -/
def fmaChainDec (o : FmaOrder) (n : Nat) (x y : Nat → BitVec 32) (xe ye : Nat → Option Exact)
    (init : BitVec 32) : BitVec 32 :=
  Nat.fold n (fun k _ acc => o.stepDec (x k) (y k) (xe k) (ye k) acc) init

theorem fmaChainDec_eq (o : FmaOrder) (n : Nat) (x y : Nat → BitVec 32)
    (xe ye : Nat → Option Exact) (init : BitVec 32)
    (hx : ∀ k v, xe k = some v → Format.f32.toExact? (x k) = some v)
    (hy : ∀ k v, ye k = some v → Format.f32.toExact? (y k) = some v) :
    fmaChainDec o n x y xe ye init = fmaChain .f32 o n x y init := by
  unfold fmaChainDec fmaChain
  congr 1
  funext k _ acc
  exact FmaOrder.stepDec_eq o _ _ _ _ _ (hx k) (hy k)

/-- One `nanFmaChain` step on pre-decoded factors: with a finite accumulator too, the rounded
exact `a * b + acc` unless it is a NaN (`nanFmaStepDec_eq`); else `matrixNanFma`. -/
def nanFmaStepDec (x y : BitVec 32) (a b : Option Exact) (acc : BitVec 32) : BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c =>
    let r := Host.roundRne .f32 (Exact.fma .nearestEven a b c)
    if Fp.isNaNF32 r then matrixNanFma x y acc else r
  | _, _, _ => matrixNanFma x y acc

/-- `nanFmaStepDec` as compiled (`nanFmaStepDec_csimp`): the sum through `Exact.addR`. -/
def nanFmaStepDecImpl (x y : BitVec 32) (a b : Option Exact) (acc : BitVec 32) : BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c =>
    let r := Host.roundRne .f32 (Exact.addR (Format.f32.manBits + 1) .nearestEven (a.mul b) c)
    if Fp.isNaNF32 r then matrixNanFma x y acc else r
  | _, _, _ => matrixNanFma x y acc

@[csimp] theorem nanFmaStepDec_csimp : @nanFmaStepDec = @nanFmaStepDecImpl := by
  funext x y a b acc
  unfold nanFmaStepDec nanFmaStepDecImpl
  cases a <;> cases b <;> cases toExactF32 acc <;>
    simp only [Host.roundRne, round_fma_addR] <;> rfl

theorem nanFmaStepDec_eq (x y acc : BitVec 32) (a b : Option Exact)
    (ha : ∀ v, a = some v → Format.f32.toExact? x = some v)
    (hb : ∀ v, b = some v → Format.f32.toExact? y = some v) :
    nanFmaStepDec x y a b acc = matrixNanFma x y acc := by
  unfold nanFmaStepDec
  cases a with
  | none => rfl
  | some a =>
    cases b with
    | none => rfl
    | some b =>
      cases hc : toExactF32 acc with
      | none => rfl
      | some c =>
        rw [toExactF32_eq] at hc
        have hf := host_fma_finite (ha a rfl) (hb b rfl) hc
        show (if Fp.isNaNF32 (Host.roundRne .f32 (Exact.fma .nearestEven a b c)) then
            matrixNanFma x y acc else Host.roundRne .f32 (Exact.fma .nearestEven a b c)) =
          matrixNanFma x y acc
        rw [← hf]
        cases hn : Fp.isNaNF32 (Host.fma .f32 x y acc)
        · simp [matrixNanFma, hn] <;> rfl
        · rfl

/-- `nanFmaChain` on pre-decoded factors. -/
def nanFmaChainDec (n : Nat) (x y : Nat → BitVec 32) (xe ye : Nat → Option Exact)
    (init : BitVec 32) : BitVec 32 :=
  Nat.fold n (fun k _ acc => nanFmaStepDec (x k) (y k) (xe k) (ye k) acc) init

theorem nanFmaChainDec_eq (n : Nat) (x y : Nat → BitVec 32) (xe ye : Nat → Option Exact)
    (init : BitVec 32) (hx : ∀ k v, xe k = some v → Format.f32.toExact? (x k) = some v)
    (hy : ∀ k v, ye k = some v → Format.f32.toExact? (y k) = some v) :
    nanFmaChainDec n x y xe ye init = nanFmaChain n x y init := by
  unfold nanFmaChainDec nanFmaChain
  congr 1
  funext k _ acc
  exact nanFmaStepDec_eq _ _ _ _ _ (hx k) (hy k)

/-- One `mulAddChain .f32` step on factors decoded by `exactProductFactor?`: with a finite
accumulator, the exact `acc + a * b` rounded once (the product needs no rounding, and the sum is
symmetric); else `o.step`. Equal to `o.step` (`MulAddOrder.stepDec_eq`). -/
def MulAddOrder.stepDec (o : MulAddOrder) (k : Nat) (x y : BitVec 32) (a b : Option Exact)
    (acc : BitVec 32) : BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c => Host.roundRne .f32 (c.add .nearestEven (a.mul b))
  | _, _, _ => o.step .f32 k x y acc

/-- `MulAddOrder.stepDec` as compiled (`MulAddOrder.stepDec_csimp`): the sum through
`Exact.addR`. -/
def MulAddOrder.stepDecImpl (o : MulAddOrder) (k : Nat) (x y : BitVec 32) (a b : Option Exact)
    (acc : BitVec 32) : BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c =>
    Host.roundRne .f32 (c.addR (Format.f32.manBits + 1) .nearestEven (a.mul b))
  | _, _, _ => o.step .f32 k x y acc

@[csimp] theorem MulAddOrder.stepDec_csimp : @MulAddOrder.stepDec = @MulAddOrder.stepDecImpl := by
  funext o k x y a b acc
  unfold MulAddOrder.stepDec MulAddOrder.stepDecImpl
  cases a <;> cases b <;> cases toExactF32 acc <;>
    simp only [Host.roundRne, round_add_addR] <;> rfl

/-- `mulAddChain .f32` on factors decoded by `exactProductFactor?` (`MulAddOrder.stepDec`). -/
def mulAddChainDec (o : MulAddOrder) (n : Nat) (x y : Nat → BitVec 32)
    (xe ye : Nat → Option Exact) (init : BitVec 32) : BitVec 32 :=
  Nat.fold n (fun k _ acc => o.stepDec k (x k) (y k) (xe k) (ye k) acc) init

/-! ### The unfused fast step -/

theorem decode_of_toExact? {f : Format} {x : BitVec f.width} {v : Exact}
    (h : f.toExact? x = some v) : f.decode x = .finite v := by
  unfold Format.toExact? Format.isFinite at h
  unfold Format.decode
  cases hn : f.isNaN x <;> cases hi : f.isInf x <;> simp_all

/-- `Host.mul` of two finite encodings is the rounded exact product. -/
theorem host_mul_finite {f : Format} {x y : BitVec f.width} {a b : Exact}
    (hx : f.decode x = .finite a) (hy : f.decode y = .finite b) :
    Host.mul f x y = Host.roundRne f (a.mul b) := by
  have nx := Format.isNaN_of_decode hx
  have ny := Format.isNaN_of_decode hy
  unfold Host.mul NaNRule.select
  simp [List.find?, nx, ny, hx, hy]

/-- `Host.add` of two finite encodings is the rounded exact sum. -/
theorem host_add_finite {f : Format} {x y : BitVec f.width} {a b : Exact}
    (hx : f.decode x = .finite a) (hy : f.decode y = .finite b) :
    Host.add f x y = Host.roundRne f (a.add .nearestEven b) := by
  have nx := Format.isNaN_of_decode hx
  have ny := Format.isNaN_of_decode hy
  unfold Host.add NaNRule.select
  simp [List.find?, nx, ny, hx, hy]

/-- A factor accepted by `exactProductFactor?` is a zero, or a multiple of `2^13` below `2^24`
(at most 11 significant bits) at an exponent in `[-47, -8]` (`2^-24 ≤ |x| < 2^16`). -/
theorem exactProductFactor?_spec {x : BitVec 32} {v : Exact} (h : exactProductFactor? x = some v) :
    v.sig = 0 ∨ (v.sig % 2 ^ 13 = 0 ∧ v.sig < 2 ^ 24 ∧ -47 ≤ v.exp ∧ v.exp ≤ -8) := by
  unfold exactProductFactor? toExactF32 at h
  generalize x.toNat = b at h
  dsimp only at h
  split at h
  · split at h
    · cases h
    · split at h
      · cases h; left; dsimp only; omega
      · omega
  · split at h
    · split at h
      · cases h
      · split at h
        · omega
        · cases h; right; dsimp only; omega
    · cases h

/-- The product of two factors accepted by `exactProductFactor?` is exact in binary32: rounding it
delivers an encoding of the same value (at most 22 significant bits, `2^-48 ≤ |p| < 2^32`). -/
theorem roundRne_mul_exactProductFactor {x y : BitVec 32} {a b : Exact}
    (ha : exactProductFactor? x = some a) (hb : exactProductFactor? y = some b) :
    ∃ p, Format.f32.decode (Host.roundRne .f32 (a.mul b)) = .finite p ∧ p.Equiv (a.mul b) := by
  unfold Host.roundRne
  have hf := Format.isIeee_f32
  by_cases h0 : (a.mul b).sig = 0
  · refine ⟨_, hf.decode_round_zero {} h0, Exact.equiv_of_zero rfl h0 rfl⟩
  have ha0 : a.sig ≠ 0 := fun h => h0 (by simp [Exact.mul, h])
  have hb0 : b.sig ≠ 0 := fun h => h0 (by simp [Exact.mul, h])
  obtain ⟨ha1, ha2, ha3, ha4⟩ := (exactProductFactor?_spec ha).resolve_left ha0
  obtain ⟨hb1, hb2, hb3, hb4⟩ := (exactProductFactor?_spec hb).resolve_left hb0
  -- The factors without their 13 trailing zero bits.
  let a' : Exact := ⟨a.neg, a.sig / 2 ^ 13, a.exp + 13⟩
  let b' : Exact := ⟨b.neg, b.sig / 2 ^ 13, b.exp + 13⟩
  have hra : a'.rescale a.exp = a := by
    simp only [a', Exact.rescale, show (a.exp + 13 - a.exp).toNat = 13 by omega]
    congr 1; omega
  have hrb : b'.rescale b.exp = b := by
    simp only [b', Exact.rescale, show (b.exp + 13 - b.exp).toNat = 13 by omega]
    congr 1; omega
  have hab : a.mul b = (a'.mul b').rescale (a.exp + b.exp) := by
    rw [← Exact.mul_rescale a' b' (by simp only [a']; omega) (by simp only [b']; omega), hra, hrb]
  have hA : a.sig / 2 ^ 13 < 2 ^ 11 := by omega
  have hB : b.sig / 2 ^ 13 < 2 ^ 11 := by omega
  have hA0 : a.sig / 2 ^ 13 ≠ 0 := by omega
  have hB0 : b.sig / 2 ^ 13 ≠ 0 := by omega
  have hsig : (a'.mul b').sig < 2 ^ 22 := by
    show a.sig / 2 ^ 13 * (b.sig / 2 ^ 13) < 2 ^ 22
    exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_lt_of_le hA (Nat.le_of_lt hB) (by omega))
      (by decide)
  have hsig0 : (a'.mul b').sig ≠ 0 := by
    show a.sig / 2 ^ 13 * (b.sig / 2 ^ 13) ≠ 0
    simp [Nat.mul_eq_zero, hA0, hB0]
  have hlen : bitLen (a'.mul b').sig ≤ 22 := bitLen_le_iff'.2 hsig
  have hexp : (a'.mul b').exp = a.exp + b.exp + 26 := by
    simp only [Exact.mul, a', b']; omega
  have hfits := hf.decode_round_fits {} rfl hsig0 (by simp only [Format.f32]; omega)
    (by simp only [Format.emin, Format.f32, Bool.cond_true]; omega)
    (by simp only [Exact.top, Format.expAllOnes, Format.f32]; omega)
  refine ⟨(a'.mul b').rescale (max ((a'.mul b').top - 1 - Format.f32.manBits)
    (Format.f32.emin - Format.f32.manBits)), ?_, Exact.Equiv.trans (Exact.equiv_rescale _ ?_) ?_⟩
  · rw [hab, round_rescale _ _ (by rw [hexp]; omega)]; exact hfits
  · simp only [Exact.top, Format.emin, Format.f32, Bool.cond_true]; omega
  · rw [hab]; exact (Exact.equiv_rescale _ (by rw [hexp]; omega)).symm

/-- The unfused fast step on factors decoded by `exactProductFactor?` is the reference step: the
rounded product is exact, so rounding `acc + x * y` once is rounding the sum of the rounded
product (in either product or sum operand order). -/
theorem MulAddOrder.stepDec_eq (o : MulAddOrder) (k : Nat) (x y acc : BitVec 32)
    (a b : Option Exact) (ha : ∀ v, a = some v → exactProductFactor? x = some v)
    (hb : ∀ v, b = some v → exactProductFactor? y = some v) :
    o.stepDec k x y a b acc = o.step .f32 k x y acc := by
  unfold MulAddOrder.stepDec
  cases a with
  | none => rfl
  | some a =>
    cases b with
    | none => rfl
    | some b =>
      cases hc : toExactF32 acc with
      | none => rfl
      | some c =>
        rw [toExactF32_eq] at hc
        have hfa := ha a rfl
        have hfb := hb b rfl
        have hx := decode_of_toExact? (exactProductFactor?_some hfa)
        have hy := decode_of_toExact? (exactProductFactor?_some hfb)
        have hacc := decode_of_toExact? hc
        obtain ⟨p, hp, hpe⟩ := roundRne_mul_exactProductFactor hfa hfb
        have hprod : (if o.mulBFirst then Host.mul .f32 y x else Host.mul .f32 x y) =
            Host.roundRne .f32 (a.mul b) := by
          split
          · rw [host_mul_finite hy hx, exact_mul_comm]
          · exact host_mul_finite hx hy
        have hsum : Host.roundRne .f32 (c.add .nearestEven p) =
            Host.roundRne .f32 (c.add .nearestEven (a.mul b)) := by
          unfold Host.roundRne
          rw [round_congr_equiv _ _ (Exact.add_equiv _ (Exact.Equiv.refl c) hpe)]
        show Host.roundRne .f32 (c.add .nearestEven (a.mul b)) = o.step .f32 k x y acc
        unfold MulAddOrder.step
        simp only [hprod]
        split
        · rw [host_add_finite hp hacc, exact_add_comm _ p c, hsum]
        · rw [host_add_finite hacc hp, hsum]

theorem mulAddChainDec_eq (o : MulAddOrder) (n : Nat) (x y : Nat → BitVec 32)
    (xe ye : Nat → Option Exact) (init : BitVec 32)
    (hx : ∀ k v, xe k = some v → exactProductFactor? (x k) = some v)
    (hy : ∀ k v, ye k = some v → exactProductFactor? (y k) = some v) :
    mulAddChainDec o n x y xe ye init = mulAddChain .f32 o n x y init := by
  unfold mulAddChainDec mulAddChain
  congr 1
  funext k _ acc
  exact MulAddOrder.stepDec_eq o k _ _ _ _ _ (hx k) (hy k)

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
