-- SPDX-License-Identifier: MIT
import RjArith.Float.Half
import RjArith.Amdgpu.Fp.Binary
import RjArith.Float.Host
import RjArith.Matrix.Layout

/-!
# Matrix element widening and host accumulation

Format-generic pieces of the floating-point matrix kernels (gfx1250 WMMA/SWMMAC here; meant for
reuse by the MFMA, older WMMA and FP DOT kernels):

* element widening to FP32 as upstream's `mixed_formats.h` does it, NaNs included
  (`matrixDecodeSubbyte`, `matrixDecode`), over the `float_encoding.h` widenings and the final
  FP32 → FP16 narrowing of `RjArith.Float.Half` (`bf16ToF32`, `f16ToF32`, `fp8ToF32`,
  `floatToF16`);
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
Upstream: emulation/rocjitsu/lib/arith/src/mfma/nan_fma.h:10-26 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix
open RjArith RjArith.Float
open RjArith.Float.Half (fp8ToF32)

/-! ## Element widening -/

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
values whose pairwise products are exact in binary32. That equality is not proved; the compiled
check `check_wmma1250_fastpath` (`RjArithTest/Wmma1250FastPath.lean`, run by scripts/ci.sh)
compares it with `MulAddOrder.step` on boundary and random operands. -/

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
symmetric); else `o.step`. Unproved equal to `o.step` (see above); checked by
`check_wmma1250_fastpath`. -/
def MulAddOrder.stepDec (o : MulAddOrder) (k : Nat) (x y : BitVec 32) (a b : Option Exact)
    (acc : BitVec 32) : BitVec 32 :=
  match a, b, toExactF32 acc with
  | some a, some b, some c => Host.roundRne .f32 (c.add .nearestEven (a.mul b))
  | _, _, _ => o.step .f32 k x y acc

/-- `mulAddChain .f32` on factors decoded by `exactProductFactor?` (`MulAddOrder.stepDec`). -/
def mulAddChainDec (o : MulAddOrder) (n : Nat) (x y : Nat → BitVec 32)
    (xe ye : Nat → Option Exact) (init : BitVec 32) : BitVec 32 :=
  Nat.fold n (fun k _ acc => o.stepDec k (x k) (y k) (xe k) (ye k) acc) init

/-! ## Checks -/

/-- Widening examples (the `float_encoding.h` ones are `RjArith.Float.Half`'s): FP8 E4M3 448 and
BF8 NaN through `matrixDecode`, FP6 E2M3 subnormal 0.875 and FP4 E2M1 −0.5. -/
theorem widen_examples :
    matrixDecode 0x7e 0 = 0x43e00000 ∧ matrixDecode 0x7d 1 = 0x7fc00000 ∧
    matrixDecode 0x07 2 = 0x3f600000 ∧ matrixDecode 0x9 4 = 0xbf000000 := by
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
