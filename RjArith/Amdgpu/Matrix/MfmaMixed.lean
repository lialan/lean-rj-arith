-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Mfma

/-!
# gfx950 mixed-format MFMA

`V_MFMA_F32_{16X16X128,32X32X64}_F8F6F4` and the block-scaled `V_MFMA_SCALE_F32_*_F8F6F4`
(`mfma_mixed.cpp`): A and B in independently selected formats (controls `[2:0]` and `[5:3]`: 0 FP8,
1 BF8, 2 FP6, 3 BF6, 4 FP4), FP32 C and D; the scaled forms take one E8M0 exponent per 32
products from `scale_a`/`scale_b` (byte selected by controls `[7:6]`/`[9:8]`) and accept
SCALE_NEG_C/SCALE_ABS_C (bits 10, 11).

* `exact`: the MI350X-calibrated integer model `mfma_mixed_exact` (exact modes; the scaled forms
  only without the C modifiers);
* `loose`: the baseline `mfma_mixed_kernel`: rounded products and sums from C, or for the scaled
  forms `fmaf` blocks of 32 products scaled by `ldexpf` and added to C, with the FP16_OVFL clamp.

Every loose call is NaN-free (docs/SPEC.md §3; Compatibility resolves to Loose), so the loose
model uses the C++ source operand order.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_mixed.cpp:1-127 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:17-34 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:397-478 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:1-265 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Mfma.Mixed
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Matrix RjArith.Amdgpu.Matrix.Mfma

/-- `RJ_ARITH_MFMA_SCALE_NEG_C`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:545 @ e74d2436 -/
def scaleNegC : BitVec 64 := 0x400

/-- `RJ_ARITH_MFMA_SCALE_ABS_C`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:546 @ e74d2436 -/
def scaleAbsC : BitVec 64 := 0x800

/-- `mfma_decode_mixed<M, K>`: element (`row`, `k`) of an A row or B column of format `format`,
read at `mfmaMixedInput` and widened to FP32 by `matrix_read_packed`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:17-34 @ e74d2436 -/
def input {r : Nat} (s : MfmaShape) (format : Nat) (v : Vector (Vgpr 64) r) (row k : Nat) :
    BitVec 32 :=
  let p := mfmaMixedInput s.m s.k format row k
  matrixDecode (readPacked v 0 p.1 p.2 (matrixFormatBits format)) format

/-- The E8M0 exponent byte `select` of scale word `i`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:441-443 @ e74d2436 -/
def scaleExponent (scale : Vector (BitVec 32) 64) (select i : Nat) : Nat :=
  (scale[i % 64]'(Nat.mod_lt _ (by decide))).toNat >>> (8 * select) % 256

/-- `ldexpf(x, e)` (glibc `scalbnf`): a NaN is quieted, infinities and zeros are kept, and a finite
`x * 2^e` is rounded to FP32 nearest even (glibc's subnormal path is one exact-input multiply, so
the result is correctly rounded).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:445-447 @ e74d2436 -/
def ldexpF32 (x : BitVec 32) (e : Int) : BitVec 32 :=
  match Format.toExact? .f32 x with
  | some v => if v.sig = 0 then x else Host.roundRne .f32 (v.scale e)
  | none => if isNaNF32 x then x ||| 0x00400000 else x

/-- `mfma_mixed_kernel` (scalar build) for output (`row`, `col`): unscaled, C plus the `K` rounded
products in order; scaled, C after SCALE_ABS_C then SCALE_NEG_C, plus each block of 32 products
(an `fmaf` chain from `+0`) scaled by `2^(ea + eb - 254)` (the default NaN when either exponent is
255); with `clamp` (FP16_OVFL), an infinite result of a finite C whose block sums are all finite
becomes the largest finite value of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:397-478 @ e74d2436 -/
def looseDot (s : MfmaShape) (scaled clamp : Bool) (controls : BitVec 64) (x y : Nat → BitVec 32)
    (initial : BitVec 32) (exps : Nat → Nat × Nat) : BitVec 32 :=
  if !scaled then loop s.k (fun k acc => Host.add .f32 acc (Host.mul .f32 (x k) (y k))) initial
  else
    let initial := if controls &&& scaleAbsC != 0 then initial &&& 0x7fffffff else initial
    let initial := if controls &&& scaleNegC != 0 then initial ^^^ 0x80000000 else initial
    let r := loop (s.k / 32) (fun blk (st : BitVec 32 × Bool) =>
      let sums : BitVec 32 :=
        fmaChain .f32 .ab 32 (fun i => x (32 * blk + i)) (fun i => y (32 * blk + i)) 0
      let e := exps blk
      let scaledSum : BitVec 32 :=
        if e.1 = 255 ∨ e.2 = 255 then 0x7fc00000
        else ldexpF32 sums (((e.1 + e.2 : Nat) : Int) - 254)
      (Host.add .f32 st.1 scaledSum, st.2 && isFiniteF32 sums)) (initial, clamp && isFiniteF32 initial)
    if r.2 && isInfF32 r.1 then r.1 - 1 else r.1

/-- `format_subnormal_exponent`: the exponent below which a widened element of `format` was
subnormal (FP8 -6, BF8 -14, FP6 0, BF6 -2, FP4 0).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:23-25 @ e74d2436 -/
def subnormalExponent (format : Nat) : Int :=
  if format = 0 then -6 else if format = 1 then -14 else if format = 3 then -2 else 0

/-- `decode_sources` of one widened element: `Gfx942.decodeSource`, except that an infinite or
NaN element has mantissa 0 and the zero-product exponent.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:27-44 @ e74d2436 -/
def decode (format : Nat) (x : BitVec 32) : Gfx942.Elem :=
  let e := Gfx942.decodeSource ⟨subnormalExponent format, false⟩ x
  if e.special then { e with mantissa := 0, exponent := Gfx942.zeroProductExponent } else e

/-- `sum_chunk8` for one column: eight products aligned to their largest exponent, each truncated
toward zero to 13 fraction bits (shifts of at most 40), summed exactly and rescaled to 24 fraction
bits; returns the sum and the top exponent.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:46-83 @ e74d2436 -/
def sumChunk8 (p : Nat → Int × Int) : Int × Int :=
  let top := loop 8 (fun i t => max t (p i).2) Gfx942.zeroProductExponent
  let sum := loop 8 (fun i acc =>
    let shift := (min (top - (p i).2 + 11) 40).toNat
    let scaled := (p i).1 * 16
    acc + ((scaled + (if scaled < 0 then 2 ^ shift - 1 else 0)) >>> shift)) 0
  (sum * 2 ^ 11, top)

/-- The special-value override of one output and pass: a scale exponent of 255 (`scaleNan`), a
NaN factor, `0 × ∞`, a NaN C, or infinities of both signs (infinite factors, an infinite C) give
`0xffc00000`; infinities of one sign give that infinity; otherwise `none`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:211-249 @ e74d2436 -/
def nonFinite (products : Nat) (x y : Nat → Gfx942.Elem) (c : BitVec 32) (scaleNan : Bool) :
    Option (BitVec 32) :=
  let st := loop products (fun i (st : Bool × Bool × Bool) =>
    let ab := (x i).bits
    let bb := (y i).bits
    let aSpec := ab >>> 23 % 256 == 255
    let bSpec := bb >>> 23 % 256 == 255
    let aZero := ab % 0x80000000 == 0
    let bZero := bb % 0x80000000 == 0
    if (aSpec && ab % 0x800000 != 0) || (bSpec && bb % 0x800000 != 0) || (aSpec && bZero) ||
        (bSpec && aZero) then (true, st.2)
    else if aSpec || bSpec then
      (if (ab ^^^ bb) >>> 31 % 2 == 1 then (st.1, st.2.1, true) else (st.1, true, st.2.2))
    else st) (scaleNan, false, false)
  let cb := c.toNat
  let st :=
    if cb >>> 23 % 256 != 255 then st
    else if cb % 0x800000 != 0 then (true, st.2)
    else if cb >>> 31 == 1 then (st.1, st.2.1, true)
    else (st.1, true, st.2.2)
  if st.1 || (st.2.1 && st.2.2) then some 0xffc00000
  else if st.2.1 then some 0x7f800000
  else if st.2.2 then some 0xff800000
  else none

/-- One output of `mfma_mixed_exact`: C followed by passes of `pps` products (16 when either
format is 8-bit, else 32), each summed as `sumChunk8` chunks combined at the larger exponent
(rounding down, shifts of at most 63); a scaled pass with nonzero products and both scale
exponents below 255 has its exponent moved by `ea + eb - 254`; the pass result is `nonFinite` or
else `Gfx942.addAccumulator` (a far C dropped), and with `noInfNan` (FP16_OVFL) a NaN becomes `+0`
and an infinity the largest finite value of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:146-256 @ e74d2436 -/
def exactDot (s : MfmaShape) (pps : Nat) (scaled noInfNan : Bool) (x y : Nat → Gfx942.Elem)
    (c : BitVec 32) (exps : Nat → Nat × Nat) : BitVec 32 :=
  loop (s.k / pps) (fun pass acc =>
    let start := pass * pps
    let d := loop (pps / 8) (fun g (d : Int × Int) =>
      let chunk := sumChunk8 fun i =>
        Gfx942.product (x (start + 8 * g + i)) (y (start + 8 * g + i))
      let e := max d.2 chunk.2
      ((d.1 >>> (min (e - d.2) 63).toNat) + (chunk.1 >>> (min (e - chunk.2) 63).toNat), e))
      (0, Gfx942.zeroProductExponent)
    let e := if scaled then exps (start / 32) else (127, 127)
    let dotExponent :=
      if scaled && e.1 < 255 && e.2 < 255 && d.2 > Gfx942.zeroProductExponent then
        d.2 + e.1 + e.2 - 254
      else d.2
    let bits :=
      match nonFinite pps (fun i => x (start + i)) (fun i => y (start + i)) acc
          (e.1 == 255 || e.2 == 255) with
      | some r => r
      | none => Gfx942.addAccumulator d.1 dotExponent acc true
    if noInfNan && bits &&& 0x7f800000 == 0x7f800000 then
      (if bits &&& 0x7fffff != 0 then 0 else bits - 1)
    else bits) c

/-- `mfma_mixed_kernel` / `mfma_mixed_exact` over all outputs (`exact` selects the model); each
element is widened (and for the exact model decoded) once.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:397-478 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:146-263 @ e74d2436 -/
def kernel {ar br cr : Nat} (s : MfmaShape) (scaled exact flag : Bool) (controls : BitVec 64)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr)
    (scaleA scaleB : Vector (BitVec 32) 64) : Vector (Vgpr 64) s.outRegs :=
  let ctl := controls.toNat
  let fmtA := ctl % 8
  let fmtB := ctl >>> 3 % 8
  let exps (row col blk : Nat) : Nat × Nat :=
    (scaleExponent scaleA (ctl >>> 6 % 4) (s.m * blk + row),
     scaleExponent scaleB (ctl >>> 8 % 4) (s.m * blk + col))
  if exact then
    let pps := if fmtA < 2 ∨ fmtB < 2 then 16 else 32
    let xF row k := decode fmtA (input s fmtA a row k)
    let yF col k := decode fmtB (input s fmtB b col k)
    let xs := tabulate2 s.m s.k xF
    let ys := tabulate2 s.m s.k yF
    gather s.outRegs 64 (mfmaOutputCoord s) fun p =>
      exactDot s pps scaled flag (Tab2.get xs xF p.2.1) (Tab2.get ys yF p.2.2)
        (word c (mfmaOutput s p.2.1 p.2.2 0)) (exps p.2.1 p.2.2)
  else
    let xF row k := input s fmtA a row k
    let yF col k := input s fmtB b col k
    let xs := tabulate2 s.m s.k xF
    let ys := tabulate2 s.m s.k yF
    gather s.outRegs 64 (mfmaOutputCoord s) fun p =>
      looseDot s scaled flag controls (Tab2.get xs xF p.2.1) (Tab2.get ys yF p.2.2)
        (word c (mfmaOutput s p.2.1 p.2.2 0)) (exps p.2.1 p.2.2)

/-- `evaluate<M, K, Scaled>`: the prologue accepts controls `0x3f` (scaled: `0xfff`); a format
above 4 is INVALID_FLAGS; the exact modes run the exact model (scaled forms only without
SCALE_NEG_C/SCALE_ABS_C, FP16_OVFL as its clamp); otherwise strict modes are rejected and the loose
model runs (scaled forms clamp with FP16_OVFL). The unscaled forms ignore `scaleA`/`scaleB`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_mixed.cpp:21-93 @ e74d2436 -/
def mfmaMixed {ar br cr : Nat} (s : MfmaShape) (scaled : Bool) (flags controls : BitVec 64)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr)
    (scaleA scaleB : Vector (BitVec 32) 64) : Except RjError (Out s.outRegs) := do
  let flags ← prologue flags controls (if scaled then 0xfff else 0x3f)
  if controls.toNat % 8 > 4 ∨ controls.toNat >>> 3 % 8 > 4 then throw .invalidFlags
  if isExact flags && (!scaled || controls &&& (scaleNegC ||| scaleAbsC) == 0) then
    return ⟨kernel s scaled true (fp16OvflSet flags) controls a b c scaleA scaleB, false⟩
  rejectStrict flags
  return ⟨kernel s scaled false (scaled && fp16OvflSet flags) controls a b c scaleA scaleB, true⟩

/-- `ldexpF32`: exact scaling, rounding of a subnormal result, overflow, and NaN quieting. -/
theorem ldexpF32_examples :
    ldexpF32 0x3f800000 3 = 0x41000000 ∧
    ldexpF32 0x3fc00000 (-149) = 0x00000002 ∧
    ldexpF32 0x3f800000 128 = 0x7f800000 ∧
    ldexpF32 0x7f800001 5 = 0x7fc00001 ∧
    ldexpF32 0x80000000 7 = 0x80000000 := by
  decide +kernel

/-- `sumChunk8`: `1.0 * 1.0` (mantissas `2^10`, exponents 0) at 24 fraction bits, and a product
`2^14` smaller truncated away at 13 fraction bits. -/
theorem sumChunk8_examples :
    sumChunk8 (fun i => if i = 0 then (2 ^ 20, 0) else (0, Gfx942.zeroProductExponent)) =
      (2 ^ 24, 0) ∧
    sumChunk8 (fun i => if i = 0 then (2 ^ 20, 0) else if i = 1 then (1, -14)
      else (0, Gfx942.zeroProductExponent)) = (2 ^ 24, 0) := by
  decide +kernel

end RjArith.Amdgpu.Matrix.Mfma.Mixed
