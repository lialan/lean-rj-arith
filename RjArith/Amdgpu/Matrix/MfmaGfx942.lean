-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Accumulate

/-!
# CDNA3 (gfx942) MFMA integer model

The exact modes of the captured gfx942 FP16, BF16, XF32 and FNUZ FP8/BF8 MFMA forms with default
source controls, and of the gfx942 floating-point SMFMAC forms (`gfx942_exact.cpp`): upstream's
integer model of the MI300X matrix pipeline (Xie et al., MICRO 2026, extended with MI300X
captures). Each output takes its K products in steps of 4 (XF32), 8 (FP16/BF16) or 16 (FP8/BF8);
in each step the products are aligned to the largest and truncated toward zero to 24 fraction bits
(FP8/BF8: even and odd positions separately), the sum and C are added at 32 fraction bits relative
to the larger exponent, and the result is normalised and rounded to FP32 (`addAccumulator`).
Infinite or NaN inputs and products of at least `2^128` decide the step's result instead
(`nonFiniteResult`); MODE.FP16_OVFL clamps every step's result.

Everything is integer arithmetic (`Int`, with C's arithmetic right shifts as `Int.shiftRight`);
no host floating point is involved, so these paths are deterministic. Also here: the CDNA FP8/BF8
widening `decodeFp8` (`mfma_decode_fp8`), shared with the loose MFMA and SMFMAC kernels.

Upstream computes every output column of a step at once and calls `non_finite_result` only when
some input of the whole matrix, some product of the step or some accumulator of the row is
infinite or NaN; `non_finite_result` changes an output only when its own step has such an input,
product or accumulator, which implies that guard, so the Lean model (`dot`) computes each output
on its own and applies `nonFiniteResult` to every step.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:1-478 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/fp8_formats.h:1-29 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Mfma
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Matrix
open RjArith.Float.Half (bf16ToF32 f16ToF32 fp8ToF32)

/-- `mfma_decode_fp8<Bf8, Fnuz>`: OCP FP8/BF8 (`fnuz = false`, `fp8ToF32`) or the gfx942 FNUZ
encodings: `0x80` is the NaN `0xffc00000`, there are no infinities or negative zero, the biases
are 8 (FP8 E4M3) and 16 (BF8 E5M2), and subnormals are `float(fraction) * 2^-10` (FP8) or
`2^-17` (BF8) with the sign ORed in.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/fp8_formats.h:10-27 @ e74d2436 -/
def decodeFp8 (bf8 fnuz : Bool) (x : BitVec 8) : BitVec 32 :=
  if !fnuz then fp8ToF32 bf8 x
  else if x = 0x80 then 0xffc00000
  else
    let b := x.toNat
    let fractionBits := if bf8 then 2 else 3
    let bias := if bf8 then 16 else 8
    let sign := (b &&& 0x80) <<< 24
    let exponent := (b &&& 0x7f) >>> fractionBits
    let fraction := b &&& (2 ^ fractionBits - 1)
    if exponent = 0 then f32OfScaledNat fraction (if bf8 then 17 else 10) ||| BitVec.ofNat 32 sign
    else BitVec.ofNat 32 (sign ||| (exponent + 127 - bias) <<< 23 ||| fraction <<< (23 - fractionBits))

/-- FNUZ widening examples: FP8 1.0 (`0x40`), the NaN `0x80`, the smallest FP8 subnormal
`2^-10`, BF8 −1.0 (`0xc0`) and the largest BF8 value `57344` (`0x7f`). -/
theorem decodeFp8_examples :
    decodeFp8 false true 0x40 = 0x3f800000 ∧ decodeFp8 false true 0x80 = 0xffc00000 ∧
    decodeFp8 false true 0x01 = 0x3a800000 ∧ decodeFp8 true true 0xc0 = 0xbf800000 ∧
    decodeFp8 true true 0x7f = 0x47600000 := by
  decide +kernel

namespace Gfx942

/-- `MfmaGfx942Format`: the input formats of the gfx942 model (FP8/BF8 as FNUZ, A then B).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.h:9 @ e74d2436 -/
inductive Format where
  | f16
  | bf16
  | xf32
  | fp8Fp8
  | fp8Bf8
  | bf8Fp8
  | bf8Bf8
  deriving DecidableEq, Repr

/-- `Cdna3MfmaSource`: the exponent below which an input source is subnormal, and whether it
ignores the low 13 bits of its FP32 encoding (XF32).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:15-25 @ e74d2436 -/
structure Source where
  subnormalExponent : Int
  ignoresLow13 : Bool
  deriving DecidableEq, Repr

/-- `Cdna3MfmaArithmetic`: the two sources, the products per step, and whether FP8/BF8 sums the
even and odd positions of a step separately.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:27-43 @ e74d2436 -/
structure Arithmetic where
  sourceA : Source
  sourceB : Source
  productsPerStep : Nat
  evenOddGroups : Bool
  deriving DecidableEq, Repr

namespace Format

/-- Whether operand B (`operandB`) or A is BF8 (`source_value`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:330-333 @ e74d2436 -/
def bf8 (f : Format) (operandB : Bool) : Bool :=
  f = .bf8Bf8 || (f = .fp8Bf8 && operandB) || (f = .bf8Fp8 && !operandB)

/-- Elements per 32-bit word: 1 (XF32), 2 (FP16/BF16) or 4 (FP8/BF8).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:348-350 @ e74d2436 -/
def perWord : Format → Nat
  | .xf32 => 1
  | .f16 | .bf16 => 2
  | _ => 4

/-- The arithmetic of a format: FP16 (subnormal below `2^-14`), BF16 (`2^-126`) and XF32
(`2^-126`, low 13 bits ignored) with 8, 8 and 4 products per step; FNUZ FP8 (`2^-7`) and BF8
(`2^-15`) with 16 products per step in even/odd groups.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:21-43,341-347 @ e74d2436 -/
def arithmetic (f : Format) : Arithmetic :=
  let fp8 : Source := ⟨-7, false⟩
  let bf8 : Source := ⟨-15, false⟩
  match f with
  | .f16 => ⟨⟨-14, false⟩, ⟨-14, false⟩, 8, false⟩
  | .bf16 => ⟨⟨-126, false⟩, ⟨-126, false⟩, 8, false⟩
  | .xf32 => ⟨⟨-126, true⟩, ⟨-126, true⟩, 4, false⟩
  | _ => ⟨if f.bf8 false then bf8 else fp8, if f.bf8 true then bf8 else fp8, 16, true⟩

end Format

/-- `kZeroProductExponent`: the exponent of a zero product.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:50 @ e74d2436 -/
def zeroProductExponent : Int := -999

/-- `63 - countl_zero(x | 1)`: the position of the top set bit of `x | 1`. -/
def topBit (x : Nat) : Int := (x ||| 1).log2

/-- A staged input element: its encoding after `source_bits` (XF32 drops the low 13 bits) and the
signed mantissa and exponent `decode_sources` gives it (at most 11 mantissa bits; the exponent is
at least the source's subnormal exponent). The mantissa and exponent of an infinite or NaN
element are unused.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:58-84 @ e74d2436 -/
structure Elem where
  bits : Nat
  mantissa : Int
  exponent : Int
  deriving DecidableEq, Repr

/-- `source_bits` then `decode_sources` of one FP32-staged element.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:61-84 @ e74d2436 -/
def decodeSource (src : Source) (x : BitVec 32) : Elem :=
  let bits := (if src.ignoresLow13 then x &&& 0xffffe000 else x).toNat
  let exponentField : Int := (bits >>> 23 % 256 : Nat)
  let exponent := max exponentField 1 - 127
  let f32Mantissa := bits % 0x800000 ||| (if exponentField ≠ 0 then 0x800000 else 0)
  let belowFormat := (max (min (src.subnormalExponent - exponent) 31) 0).toNat
  let magnitude : Int := (f32Mantissa >>> belowFormat >>> 13 : Nat)
  ⟨bits, if bits >>> 31 ≠ 0 then -magnitude else magnitude, max exponent src.subnormalExponent⟩

/-- Whether an element's exponent field is all ones (infinite or NaN). -/
def Elem.special (x : Elem) : Bool := x.bits >>> 23 % 256 == 255

/-- One product's mantissa and exponent (`kZeroProductExponent` for a zero product).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:106-107 @ e74d2436 -/
def product (x y : Elem) : Int × Int :=
  let m := x.mantissa * y.mantissa
  (m, if m ≠ 0 then x.exponent + y.exponent else zeroProductExponent)

/-- `sum_products` for one column: align `count` products (four extra fraction bits) to the largest
exponent, truncate each toward zero at `drop` bits below the 24-fraction-bit product scale
(`(scaled + toward_zero) >> shift`, shifts of at most `cap`), and sum them exactly; returns the sum
and the top exponent. gfx942 keeps 24 fraction bits (`drop` 0, `cap` 30); the gfx950 mixed-format
`sum_chunk8` keeps 13 (`drop` 11, `cap` 40).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:86-127 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_exact.h:46-83 @ e74d2436 -/
def sumProducts (count drop cap : Nat) (p : Nat → Int × Int) : Int × Int :=
  let top := Nat.fold count (fun i _ t => max t (p i).2) zeroProductExponent
  let sum := Nat.fold count (fun i _ s =>
    let shift := (min (top - (p i).2 + drop) cap).toNat
    let scaled := (p i).1 * 16
    s + ((scaled + (if scaled < 0 then 2 ^ shift - 1 else 0)) >>> shift)) 0
  (sum, top)

/-- The aligned sum of one step of `products` products: `sumProducts`, or for FP8/BF8 the even and
odd positions summed separately and added after aligning both to the larger exponent (rounding
down, shifts of at most 31).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:277-294 @ e74d2436 -/
def stepSum (ar : Arithmetic) (products : Nat) (p : Nat → Int × Int) : Int × Int :=
  if ar.evenOddGroups then
    let (d, de) := sumProducts ((products + 1) / 2) 0 30 (fun i => p (2 * i))
    let (o, oe) := sumProducts (products / 2) 0 30 (fun i => p (2 * i + 1))
    let e := max de oe
    ((d >>> (min (e - de) 31).toNat) + (o >>> (min (e - oe) 31).toNat), e)
  else sumProducts products 0 30 p

/-- `add_accumulators` for one column: the dot (24 fraction bits at `dotExponent`) and C, both
relative to the larger exponent in units of `2^-32` (right shifts round down; with
`dropFarAccumulator` a C more than 25 bits below is dropped), are added, normalised rounding down
to 31 fraction bits and rounded to FP32 nearest even; magnitudes saturate at the infinity encoding
and every zero result is `+0`. The left shift (by at most 31, only for sums below `2^31`) cannot
overflow, so it is a multiplication here.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:129-183 @ e74d2436 -/
def addAccumulator (dot dotExponent : Int) (c : BitVec 32) (dropFarAccumulator : Bool) :
    BitVec 32 :=
  let cBits := c.toNat
  let cExponentField : Int := (cBits >>> 23 % 256 : Nat)
  let cExponent := max cExponentField 1 - 127
  let cMagnitude : Int := (cBits % 0x800000 ||| (if cExponentField ≠ 0 then 0x800000 else 0) : Nat)
  let cMantissa := if cBits >>> 31 ≠ 0 then -cMagnitude else cMagnitude
  let topExponent := max dotExponent cExponent
  let dotPart := (dot * 256) >>> (min (topExponent - dotExponent) 63).toNat
  let cPart := ((cMantissa * 2) >>> (min (topExponent - cExponent) 63).toNat) * 256
  let cPart := if dropFarAccumulator ∧ cExponent < topExponent - 25 then 0 else cPart
  let total := dotPart + cPart
  let normalExponent := max (topBit total.natAbs + topExponent - 32) (-126)
  let right := normalExponent - topExponent + 1
  let leftShift := (max (min (-right) 31) 0).toNat
  let rightShift := (max (min right 63) 0).toNat
  let fixed := (total * 2 ^ leftShift) >>> rightShift
  let magnitude := fixed.natAbs
  let exponent := max (topBit magnitude + normalExponent - 31) (-126)
  let dropped := (max (min (exponent - 23 - normalExponent + 31) 63) 1).toNat
  let kept := magnitude >>> dropped
  let remainder := magnitude % 2 ^ dropped
  let half := 2 ^ (dropped - 1)
  let roundUp := if remainder > half ∨ (remainder = half ∧ kept % 2 = 1) then 1 else 0
  let bits := ((exponent + 126).toNat <<< 23) + kept + roundUp
  let bounded := min bits 0x7f800000
  if magnitude ≠ 0 ∧ bounded ≠ 0 then
    BitVec.ofNat 32 (bounded ||| (if fixed < 0 then 0x80000000 else 0))
  else 0

/-- `non_finite_result` for one output and step: a NaN factor, `0 × ∞`, a NaN C, or infinities of
both signs (infinite factors, products of at least `2^128`, an infinite C) give `0xffc00000`;
infinities of one sign give that infinity; otherwise `none`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:185-234 @ e74d2436 -/
def nonFiniteResult (products : Nat) (x y : Nat → Elem) (c : BitVec 32) : Option (BitVec 32) :=
  let (nan, pos, neg) := Nat.fold products (fun i _ (st : Bool × Bool × Bool) =>
    let a := x i
    let b := y i
    let addInf (sign : Bool) : Bool × Bool × Bool :=
      if sign then (st.1, st.2.1, true) else (st.1, true, st.2.2)
    let sign := (a.bits ^^^ b.bits) >>> 31 ≠ 0
    let aNan := a.special && a.bits % 0x800000 != 0
    let bNan := b.special && b.bits % 0x800000 != 0
    let aZero := a.bits % 0x80000000 == 0
    let bZero := b.bits % 0x80000000 == 0
    if aNan || bNan || (a.special && bZero) || (b.special && aZero) then (true, st.2)
    else if a.special || b.special then addInf sign
    else if !aZero && !bZero then
      let m := a.mantissa * b.mantissa
      if m ≠ 0 ∧ a.exponent + b.exponent + (m.natAbs >>> 21 : Nat) ≥ 128 then addInf sign else st
    else st) (false, false, false)
  let cBits := c.toNat
  let (nan, pos, neg) :=
    if cBits >>> 23 % 256 = 255 then
      if cBits % 0x800000 ≠ 0 then (true, pos, neg)
      else if cBits >>> 31 ≠ 0 then (nan, pos, true) else (nan, true, neg)
    else (nan, pos, neg)
  if nan || (pos && neg) then some 0xffc00000
  else if pos then some 0x7f800000
  else if neg then some 0xff800000
  else none

/-- One output of `cdna3_mfma_matmul`: C followed by the steps over `n` products of A factors `x`
and B factors `y`; each step's result is `nonFiniteResult` or else `addAccumulator` (FP8/BF8 drop a
far C), and with `noInfNan` (MODE.FP16_OVFL) a NaN step result becomes `+0` and an infinity the
largest finite value of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:237-312 @ e74d2436 -/
def dot (ar : Arithmetic) (n : Nat) (x y : Nat → Elem) (c : BitVec 32) (noInfNan : Bool) :
    BitVec 32 :=
  let pps := ar.productsPerStep
  Nat.fold ((n + pps - 1) / pps) (fun s _ acc =>
    let start := s * pps
    let products := min (n - start) pps
    let xs i := x (start + i)
    let ys i := y (start + i)
    let (sum, sumExponent) := stepSum ar products (fun i => product (xs i) (ys i))
    let bits := match nonFiniteResult products xs ys acc with
      | some r => r
      | none => addAccumulator sum sumExponent acc ar.evenOddGroups
    if noInfNan && bits &&& 0x7f800000 == 0x7f800000 then
      (if bits &&& 0x7fffff != 0 then 0 else bits - 1)
    else bits) c

/-- `source_value`: flat element `i` of a packed factor operand staged as FP32: the raw word
(XF32), the widened FP16/BF16 half, or the FNUZ-widened FP8/BF8 byte.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:316-334 @ e74d2436 -/
def sourceValue {r : Nat} (f : Format) (operandB : Bool) (v : Vector (Vgpr 64) r) (i : Nat) :
    BitVec 32 :=
  match f with
  | .xf32 => word v ⟨i / 64, i % 64⟩
  | .f16 => f16ToF32 ((Field.ofFlat 64 2 i).bits v 16)
  | .bf16 => bf16ToF32 ((Field.ofFlat 64 2 i).bits v 16)
  | _ => decodeFp8 (f.bf8 operandB) true ((Field.ofFlat 64 4 i).bits v 8)

/-- `mfma_gfx942_exact`: every output of every batch is `dot` over the K inputs of its row and
column (at `mfmaInputIndex`, no lane controls; upstream's `per_lane = K * M * Batch / 64` is the
shape's `perLane` for these shapes), each input decoded once.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:336-385 @ e74d2436 -/
def denseExact {ar br cr : Nat} (f : Format) (s : MfmaShape) (noInfNan : Bool)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Vector (Vgpr 64) s.outRegs :=
  let arith := f.arithmetic
  let xF batch row depth :=
    decodeSource arith.sourceA (sourceValue f false a (mfmaInputIndex s f.perWord row depth batch))
  let yF batch col depth :=
    decodeSource arith.sourceB (sourceValue f true b (mfmaInputIndex s f.perWord col depth batch))
  let xs := tabulate3 s.batch s.m s.k xF
  let ys := tabulate3 s.batch s.m s.k yF
  gather s.outRegs 64 (mfmaOutputCoord s) fun p =>
    dot arith s.k (Tab3.get xs xF p.1 p.2.1) (Tab3.get ys yF p.1 p.2.2)
      (word c (mfmaOutput s p.2.1 p.2.2 p.1)) noInfNan

/-- `smfmac_gfx942_exact_shape<M, K, Half>`: the CDNA3 sparse layouts (`cdna3F16`, `cdna3Fp8`);
the metadata is shifted by `smfmacIndexShift`; row `row` reduces its `K / 2` compressed A
elements against the dense B rows its 2:4 selectors pick, as a one-row `dot`. 16×16×64 FP8/BF8
visits the 4-groups in the order of the 16×16×32 pipeline's two lane halves (`q = {0..3, 8..11}`,
then `{4..7, 12..15}`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx942_exact.cpp:388-449 @ e74d2436 -/
def sparseExact {dr ar br ir : Nat} (f : Format) (m k : Nat) (controls : BitVec 64)
    (noInfNan : Bool) (d : Vector (Vgpr 64) dr) (a : Vector (Vgpr 64) ar)
    (b : Vector (Vgpr 64) br) (index : Vector (Vgpr 64) ir) : Vector (Vgpr 64) (m * m / 64) :=
  let half := f = .f16 ∨ f = .bf16
  let layout := if half then SmfmacLayout.cdna3F16 else SmfmacLayout.cdna3Fp8
  let perWord := if half then 2 else 4
  let arith := f.arithmetic
  let shift := smfmacIndexShift (m * k / 64) controls
  let rightF depth col :=
    let loc := smfmacDenseLoc layout m depth col
    decodeSource arith.sourceB (sourceValue f true b (flatIndex 64 perWord loc.1 loc.2))
  let right := tabulate2 k m rightF
  let rowF row t :=
    let ql := t / 2
    let q := if m = 16 ∧ k = 64 then ql % 4 + (ql &&& 4) * 2 + (ql &&& 8) / 2 else ql
    let loc := smfmacSparseLoc layout m k row q (t % 2)
    let selector := (word index ⟨0, loc.lane⟩).toNat >>> shift >>> (4 * loc.nibble + 2 * (t % 2)) % 4
    (decodeSource arith.sourceA (sourceValue f false a (flatIndex 64 perWord loc.lane loc.element)),
      4 * q + selector)
  let rows := tabulate2 m (k / 2) rowF
  gather (m * m / 64) 64 (mfmaOutputCoord ⟨m, k, 1⟩) fun p =>
    let row := p.2.1
    let col := p.2.2
    dot arith (k / 2) (fun t => (Tab2.get rows rowF row t).1)
      (fun t => Tab2.get right rightF (Tab2.get rows rowF row t).2 col)
      (word d (mfmaOutput ⟨m, k, 1⟩ row col 0)) noInfNan

/-- FP16 `1 * 1 + 1 = 2`, `1 * 1 + 0 = 1`, `∞ * 0` is the NaN `0xffc00000`, and FP16_OVFL clamps
an infinite C to the largest finite value. -/
theorem dot_examples :
    let one := decodeSource (Format.arithmetic .f16).sourceA 0x3f800000
    let zero := decodeSource (Format.arithmetic .f16).sourceA 0
    let inf := decodeSource (Format.arithmetic .f16).sourceA 0x7f800000
    dot (Format.arithmetic .f16) 1 (fun _ => one) (fun _ => one) 0x3f800000 false = 0x40000000 ∧
    dot (Format.arithmetic .f16) 1 (fun _ => one) (fun _ => one) 0 false = 0x3f800000 ∧
    dot (Format.arithmetic .f16) 1 (fun _ => inf) (fun _ => zero) 0 false = 0xffc00000 ∧
    dot (Format.arithmetic .f16) 1 (fun _ => one) (fun _ => zero) 0x7f800000 true = 0x7f7fffff := by
  decide +kernel

end Gfx942

end RjArith.Amdgpu.Matrix.Mfma
