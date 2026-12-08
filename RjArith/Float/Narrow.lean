-- SPDX-License-Identifier: MIT
import RjArith.Float.Unpacked

/-!
# Bit-level narrowing with nearest-even and stochastic rounding

rj-arith's FP32 → FP8/BF8/FP6/BF6/FP4 conversions do not round exact values: they narrow the FP32
source *encoding* with integer operations, and their stochastic rounding (SR) adds a 32-bit seed to
the discarded significand bits before truncating. This module translates those procedures bit for
bit; `RjArith.Float.round` stays the exact-value path for everything else.

The shared shape (`finite_narrow.h`, `fp8_narrow_impl.h`, `scaled_narrow_impl.h`):

1. NaN codes are decided on the FP32 magnitude first (per format and policy), and so is overflow
   in `narrowFinite` (a magnitude above the largest value saturates); FP8 and scaled FP8
   (`narrowFp8`, `scaledNarrowFp8Gfx950`) decide overflow after rounding, by the clamp of step 4,
   except that a target exponent at or above the top of the range (16 for E4M3, 31 for BF8, 32
   for E5M3 and FNUZ BF8; infinities included) gives the limit directly (`fp8_narrow_impl.h`:
   "Overflow is decided after rounding near the boundary");
2. the significand gets its hidden bit and the exponent is rebiased to the target; a target
   subnormal has `alignment = 1 - exponent`;
3. rounding, by `Rounding`:
   - `nearestEven`: `(sig + (1 << (shift - 1)) - 1 + ((sig >> shift) & 1)) >> shift` with
     `shift = 23 - F + alignment`;
   - `stochastic seed`, in one of two forms:
     *aligned* (inherited CDNA and non-gfx950 forms): the seed's top `shift` bits are the addend,
     `(sig + (seed >> (32 - shift))) >> shift`, so the addend is aligned to the discarded bits of
     the source significand at the target's (possibly subnormal) position;
     *fixed-width* (gfx12/gfx950 RDNA forms and gfx950 scaled forms): the significand is first
     truncated by the alignment (and, for scaled sources, masked to the source format's precision,
     `sigMask`), then `(aligned + (seed >> (9 + F))) >> (23 - F)`;
4. the target exponent is added (`(exponent - 1) << F` for normals) and the code is clamped to the
   largest code (`max_code`, or the policy's `limit`);
5. per-form tails: the tiny-value cutoff of the inherited FP4/FP6 forms (below half the smallest
   nonzero value a signed zero), FP8 output flushing (gfx950), FNUZ encoding of zero and overflow.

Packed SR forms advance the seed between elements with `nextSeed` (`narrow_next_seed`:
`(s << 1) ^ (s >> 31 ? 0xc5 : 0)`).

The FP16/BF16 conversions' narrowings (`narrowBf16`, `narrowF16Sr`, `narrowBf16Gfx950`,
`narrowF16SrGfx950`, `float16_conversion_impl.h`) are bit-level in the same way.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/finite_narrow.h:9-63 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow_impl.h:10-86 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow_impl.h:12-66 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.h:9-18 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:17-183 @ e74d2436
-/
namespace RjArith.Float.Narrow

/-- How a narrowing rounds the discarded source bits: nearest even, or stochastically with a
32-bit seed (the `Stochastic` template parameter and the `seed` argument upstream). -/
inductive Rounding where
  | nearestEven
  | stochastic (seed : BitVec 32)
  deriving DecidableEq, Repr

/-- The next architectural seed of a packed stochastic conversion (`narrow_next_seed`): shift
left, folding the outgoing top bit back in as `0xc5`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/finite_narrow.h:61-63 @ e74d2436 -/
def nextSeed (s : BitVec 32) : BitVec 32 :=
  (s <<< 1) ^^^ (if s >>> 31 != 0 then 0xc5 else 0)

/-- Source formats of scaled narrowing (`ScaledNarrowSource`). -/
inductive Source where
  | f32
  | f16
  | bf16
  deriving DecidableEq, Repr

/-- The FP32 significand bits a scaled source format actually carries (`scaled_sig_mask`): the
fixed-width SR forms mask the aligned significand with it.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.h:13-18 @ e74d2436 -/
def sigMask : Source → BitVec 32
  | .f32 => 0xffffffff
  | .f16 => 0xffffe000
  | .bf16 => 0xffff0000

/-- Nearest-even increment of `sig` at `shift` discarded bits (`shift ≥ 1`). -/
def nearestIncrement (sig : BitVec 32) (shift : Nat) : BitVec 32 :=
  ((1 : BitVec 32) <<< (shift - 1)) - 1 + ((sig >>> shift) &&& 1)

/-- The target code of a rounded significand `result`: the target exponent added for normals
(`(exponent - 1) << F`). -/
def withExponent (result : BitVec 32) (exponent : Int) (fBits : Nat) : BitVec 32 :=
  if exponent > 0 then result + BitVec.ofNat 32 ((exponent - 1).toNat * 2 ^ fBits) else result

/-- FP32 bits to a finite-only signed format with `eBits` exponent and `fBits` fraction bits
(FP4 E2M1, FP6 E2M3, BF6 E3M2) (`narrow_finite<E, F, Stochastic, Gfx950>`). NaN gives `+0`, or the
signed largest code on gfx950; magnitudes above the largest value saturate to the signed largest
code. gfx950 SR is fixed-width (the aligned significand masked by `sigMask`) without a tiny cutoff;
otherwise a magnitude below half the smallest nonzero value is a signed zero and SR adds the seed's
top `shift` bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/finite_narrow.h:10-59 @ e74d2436 -/
def narrowFinite (eBits fBits : Nat) (gfx950 : Bool) (r : Rounding) (raw : BitVec 32)
    (sigMask : BitVec 32 := 0xffffffff) : BitVec 32 :=
  let bias : Nat := 2 ^ (eBits - 1) - 1
  let signBit : BitVec 32 := BitVec.ofNat 32 (2 ^ (eBits + fBits))
  let maxCode := signBit - 1
  let maxValue : BitVec 32 := BitVec.ofNat 32
    ((127 + 2 ^ eBits - 1 - bias) * 2 ^ 23 + (2 ^ fBits - 1) * 2 ^ (23 - fBits))
  let cutoff : BitVec 32 := BitVec.ofNat 32 ((127 - bias - fBits) * 2 ^ 23)
  let mag := raw &&& 0x7fffffff
  let sign := (raw >>> (31 - eBits - fBits)) &&& signBit
  if mag > 0x7f800000 then (if gfx950 then sign ||| maxCode else 0)
  else if mag > maxValue then sign ||| maxCode
  else
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127 + bias
    let significand := (raw &&& 0x7fffff) ||| 0x800000
    let clamp (result : BitVec 32) : BitVec 32 := sign ||| (if result < maxCode then result else maxCode)
    match gfx950, r with
    | true, .stochastic seed =>
      let alignment : Nat := if exponent < 1 then (1 - exponent).toNat else 0
      let aligned := if alignment < 25 then (significand >>> alignment) &&& sigMask else 0
      let result := (aligned + (seed >>> (9 + fBits))) >>> (23 - fBits)
      clamp (withExponent result exponent fBits)
    | _, _ =>
      if mag < cutoff then sign
      else
        let shift : Nat := if exponent ≤ 0 then (24 - fBits - exponent).toNat else 23 - fBits
        let increment := match r with
          | .stochastic seed => seed >>> (32 - shift)
          | .nearestEven => nearestIncrement significand shift
        clamp (withExponent ((significand + increment) >>> shift) exponent fBits)

/-- The numeric policies of FP8/BF8 narrowing (`Fp8NarrowPolicy`): gfx12 (also gfx1250), gfx950
(adds output flushing), FNUZ (CDNA3), OCP, and the unsigned E5M3 scale format.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.h:13-16 @ e74d2436 -/
inductive Fp8Policy where
  | gfx12
  | gfx950
  | fnuz
  | ocp
  | e5m3
  deriving DecidableEq, Repr

/-- FP32 bits to FP8 E4M3 or BF8 E5M2 (`bf8`) under a policy (`narrow_fp8<Bf8, Stochastic>`):
NaN codes per policy (FNUZ `0x80`, E5M3 `0xff`, RDNA `0xff`/`0xfe`, else `sign | 0x7f`); overflow
to the terminal code, one below it when saturating (RDNA keeps infinities even when saturating);
nearest even or SR (RDNA forms fixed-width after truncating the alignment, CDNA forms aligned);
clamp to the limit; gfx950 output flushing (`flushOut`); FNUZ zero and overflow encodings.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow_impl.h:12-86 @ e74d2436 -/
def narrowFp8 (bf8 : Bool) (r : Rounding) (raw : BitVec 32) (saturate : Bool)
    (policy : Fp8Policy := .gfx12) (flushOut : Bool := false) : BitVec 32 :=
  let fBits : Nat := if bf8 then 2 else 3
  let fnuz := policy == .fnuz
  let unsignedFormat := policy == .e5m3
  let rdna := policy == .gfx12 || policy == .gfx950
  let terminal : Nat := if fnuz then 128 else if unsignedFormat then 255 else if bf8 then 124 else 127
  let mag := raw &&& 0x7fffffff
  let sign : BitVec 32 := if unsignedFormat then 0 else (raw >>> 24) &&& 128
  if mag > 0x7f800000 then
    if fnuz then 0x80 else if unsignedFormat then 0xff
    else if rdna then (if bf8 then 0xfe else 0xff) else sign ||| 0x7f
  else
    let limit : BitVec 32 :=
      BitVec.ofNat 32 (terminal - if saturate && (!rdna || mag != 0x7f800000) then 1 else 0)
    let bias : Int := if unsignedFormat then 15 else (if bf8 then 15 else 7) + (if fnuz then 1 else 0)
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127 + bias
    let top : Int := if unsignedFormat || (fnuz && bf8) then 32 else if bf8 then 31 else 16
    let result : BitVec 32 :=
      if exponent ≥ top then limit
      else
        let significand := (mag &&& 0x7fffff) ||| 0x800000
        let alignment : Nat := if exponent < 1 then (1 - exponent).toNat else 0
        let shift : Nat := 23 - fBits + alignment
        let rounded : BitVec 32 := match r with
          | .stochastic seed =>
            if rdna then
              -- gfx12/gfx950 truncate alignment bits before adding a fixed-width seed.
              let sig := if alignment < 32 then significand >>> alignment else 0
              (sig + (seed >>> (9 + fBits))) >>> (23 - fBits)
            else if shift > 24 then 0
            else (significand + (seed >>> (32 - shift))) >>> shift
          | .nearestEven =>
            if shift > 24 then 0 else (significand + nearestIncrement significand shift) >>> shift
        let result := withExponent rounded exponent fBits
        let result := if result < limit then result else limit
        if flushOut then
          match r with
          | .stochastic _ => if result >>> fBits == 0 then 0 else result
          | .nearestEven =>
            if mag < (if bf8 then 0x38700000 else 0x3c780000) then 0 else result
        else result
    if fnuz && result.toNat ≥ terminal then 0x80
    else if fnuz && result == 0 then 0
    else sign ||| result

/-- FP32 bits to OCP FP8/BF8 with the gfx950 SCALEF32 rules (`scaled_narrow_fp8_gfx950`): unsigned
canonical NaN (`0xff` FP8, `0xfe` BF8), infinities saturate under FP16_OVFL (`saturate`), SR is
fixed-width in the source format's precision (`sigMask`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow_impl.h:12-48 @ e74d2436 -/
def scaledNarrowFp8Gfx950 (bf8 : Bool) (r : Rounding) (raw : BitVec 32) (saturate : Bool)
    (sigMask : BitVec 32) : BitVec 32 :=
  let fBits : Nat := if bf8 then 2 else 3
  let bias : Int := if bf8 then 15 else 7
  let terminal : Nat := if bf8 then 124 else 127
  let mag := raw &&& 0x7fffffff
  let sign := (raw >>> 24) &&& 128
  if mag > 0x7f800000 then (if bf8 then 0xfe else 0xff)
  else
    let limit : BitVec 32 := BitVec.ofNat 32 (if saturate then terminal - 1 else terminal)
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127 + bias
    if exponent ≥ (if bf8 then 31 else 16) then sign ||| limit
    else
      let significand := (mag &&& 0x7fffff) ||| 0x800000
      let alignment : Nat := if exponent < 1 then (1 - exponent).toNat else 0
      let result : BitVec 32 := match r with
        | .stochastic seed =>
          let aligned := if alignment < 25 then (significand >>> alignment) &&& sigMask else 0
          (aligned + (seed >>> (9 + fBits))) >>> (23 - fBits)
        | .nearestEven =>
          let shift := 23 - fBits + alignment
          if shift > 24 then 0 else (significand + nearestIncrement significand shift) >>> shift
      let result := withExponent result exponent fBits
      sign ||| (if result < limit then result else limit)

/-- Destination formats of scaled narrowing (`ScaledNarrowDestination`). -/
inductive Dest where
  | fp8
  | bf8
  | fp4
  | fp6
  | bf6
  deriving DecidableEq, Repr

/-- The format rounding of one scaled value (`scaled_narrow_encode<Dst, Stochastic, Gfx950>`):
FP4/FP6/BF6 through `narrowFinite`, FP8/BF8 through `scaledNarrowFp8Gfx950` on gfx950 and
`narrowFp8` with the OCP policy otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow_impl.h:50-66 @ e74d2436 -/
def scaledNarrowEncode (dst : Dest) (gfx950 : Bool) (r : Rounding) (raw : BitVec 32)
    (saturate : Bool) (sigMask : BitVec 32 := 0xffffffff) : BitVec 32 :=
  match dst with
  | .fp4 => narrowFinite 2 1 gfx950 r raw sigMask
  | .fp6 => narrowFinite 2 3 gfx950 r raw sigMask
  | .bf6 => narrowFinite 3 2 gfx950 r raw sigMask
  | .fp8 => if gfx950 then scaledNarrowFp8Gfx950 false r raw saturate sigMask
    else narrowFp8 false r raw saturate .ocp
  | .bf8 => if gfx950 then scaledNarrowFp8Gfx950 true r raw saturate sigMask
    else narrowFp8 true r raw saturate .ocp

/-! ## Examples -/

/-- Nearest even agrees with `RjArith.Float.round` on ordinary values (1.0625 ties to 1.0 in E4M3,
1.1875 to 1.25); SR with a zero seed truncates and with an all-ones seed rounds every inexact
value up; the seed recurrence folds the top bit back as `0xc5`. -/
theorem narrow_examples :
    narrowFp8 false .nearestEven 0x3f880000 false = 0x38 ∧
    narrowFp8 false .nearestEven 0x3f980000 false = 0x3a ∧
    narrowFp8 false (.stochastic 0) 0x3f980000 false = 0x39 ∧
    narrowFp8 false (.stochastic 0xffffffff) 0x3f880000 false = 0x39 ∧
    narrowFp8 false .nearestEven 0x7fc00000 false .fnuz = 0x80 ∧
    narrowFp8 true .nearestEven 0x7f800000 true .gfx12 = 0x7c ∧
    narrowFp8 true .nearestEven 0x7f800000 true .ocp = 0x7b ∧
    narrowFinite 2 1 false .nearestEven 0x40400000 = 0x5 ∧
    narrowFinite 2 1 false .nearestEven 0xc1000000 = 0xf ∧
    narrowFinite 2 1 false .nearestEven 0x3e000000 = 0x0 ∧
    narrowFinite 2 1 true .nearestEven 0x7fc00000 = 0x7 ∧
    nextSeed 0x80000001 = 0x000000c7 ∧ nextSeed 0x00000003 = 0x00000006 := by
  decide +kernel


/-! ## FP16 and BF16 narrowing (`float16_conversion_impl.h`)

The FP32 to BF16/FP16 rules of the FP16/BF16 conversions, inherited from rocjitsu
(`narrow_bf16`, `narrow_f16_sr`) and for gfx950 (`narrow_bf16_gfx950`, `narrow_f16_sr_gfx950`),
from the FP32 encoding to the 16-bit encoding. Like the narrowings above they work on the source
encoding and are not correctly rounded: stochastic rounding adds seed bits to the FP32 encoding
(BF16 keeps the FP32 exponent, FP32 subnormals included), and each rule has its own NaN and
infinity encodings. Nearest-even FP16 narrowing is `RjArith.Float.Half.floatToF16`; gfx950
packed FP16 narrowing is `RjArith.Float.Convert.narrow` with the guest rounding. -/

/-- The inherited BF16 narrowing (`narrow_bf16`). Stochastic: a NaN gets all payload bits set,
zeros and infinities truncate, otherwise the seed's high half is added below the kept bits
(FP32 subnormals keep their exponent). Nearest even: NaNs and infinities truncate to the high
half, ORed with 1 when any low-half bit is set (`0x7fc00001` gives `0x7fc1`); finite values add
`0x7fff` plus the lowest kept bit, then truncate. With `saturate` a finite result rounding to
infinity becomes the largest finite value.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:17-40 @ e74d2436 -/
def narrowBf16 (r : Rounding) (raw : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let mag := raw &&& 0x7fffffff
  let finish (result : BitVec 32) : BitVec 16 :=
    let result :=
      if saturate && mag < 0x7f800000 && result &&& 0x7fff == 0x7f80 then
        (result &&& 0x8000) ||| 0x7f7f
      else result
    result.setWidth 16
  match r with
  | .stochastic seed =>
    if mag > 0x7f800000 then ((raw >>> 16) ||| 0x7fff).setWidth 16
    else if mag == 0 || mag == 0x7f800000 then (raw >>> 16).setWidth 16
    else finish ((raw + (seed >>> 16)) >>> 16)
  | .nearestEven =>
    if mag ≥ 0x7f800000 then finish ((raw >>> 16) ||| (if raw &&& 0xffff != 0 then 1 else 0))
    else finish ((raw + 0x7fff + ((raw >>> 16) &&& 1)) >>> 16)

/-- The inherited seeded FP16 narrowing (`narrow_f16_sr`): NaNs become `0x7fff` and infinities
infinity (keeping the sign); finite values above the FP16 range overflow (to the largest finite
value when `saturate`); subnormal results align the significand (hidden bit included, also for
FP32 subnormals) before the seed's top 13 bits are added; a carry increments the exponent.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:42-69 @ e74d2436 -/
def narrowF16Sr (seed raw : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let mag := raw &&& 0x7fffffff
  let sign : BitVec 16 := ((raw >>> 16) &&& 0x8000).setWidth 16
  let overflow := sign ||| (if saturate then 0x7bff else 0x7c00)
  if mag ≥ 0x7f800000 then sign ||| (if mag > 0x7f800000 then 0x7fff else 0x7c00)
  else if mag == 0 then sign
  else
    let exponent : Int := ((mag >>> 23).toNat : Int) - 127
    if exponent > 15 then overflow
    else
      let subnormal := decide (exponent < -14)
      let mantissa : Nat := (raw &&& 0x7fffff).toNat
      let (mantissa, exponent) : Nat × Int :=
        if subnormal then
          let shift := (-14 - exponent).toNat
          (if shift ≥ 32 then 0 else (mantissa ||| 0x800000) >>> shift, 0)
        else (mantissa, exponent)
      let mantissa := mantissa + (seed >>> 19).toNat
      let exponent := exponent + (if mantissa ≥ 0x800000 then 1 else 0)
      if exponent > 15 then overflow
      else
        let field := (if subnormal then exponent else exponent + 15).toNat
        sign ||| BitVec.ofNat 16 (field <<< 10) ||| BitVec.ofNat 16 ((mantissa >>> 13) % 1024)

/-- gfx950 FP32-to-BF16 narrowing (`narrow_bf16_gfx950`): FP32 subnormals flushed to the zero of
their sign first when `flushIn`; stochastic (the seed's high half added to the magnitude, a zero
stays zero) or nearest even on the magnitude; with `saturate` results at or above infinity become
the largest finite value; infinities stay (saturating under stochastic rounding with `saturate`);
NaNs are quieted keeping sign and top payload bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:119-146 @ e74d2436 -/
def narrowBf16Gfx950 (r : Rounding) (raw : BitVec 32) (saturate flushIn : Bool) : BitVec 16 :=
  let raw : BitVec 32 := if flushIn then Format.f32.flushSubnormal raw else raw
  let sign := (raw >>> 16) &&& 0x8000
  let mag := raw &&& 0x7fffffff
  let res : BitVec 32 := match r with
    | .stochastic seed => if mag == 0 then 0 else (mag + (seed >>> 16)) >>> 16
    | .nearestEven => (mag + 0x7fff + ((mag >>> 16) &&& 1)) >>> 16
  let res := if saturate && res ≥ 0x7f80 then 0x7f7f else res
  let res := sign ||| res
  let infinity : BitVec 32 := match r with
    | .stochastic _ => if saturate then 0x7f7f else 0x7f80
    | .nearestEven => 0x7f80
  let out :=
    if mag > 0x7f800000 then (raw >>> 16) ||| 0x40
    else if mag == 0x7f800000 then sign ||| infinity
    else res
  out.setWidth 16

/-- gfx950 stochastic FP32-to-FP16 narrowing (`narrow_f16_sr_gfx950`): the significand aligned
to the FP16 exponent (shift capped at 25), the seed's top 13 bits added, results limited to
infinity or (with `saturate`) the largest finite value, infinities to the limit, NaNs quieted
keeping sign and top payload bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float16_conversion_impl.h:160-183 @ e74d2436 -/
def narrowF16SrGfx950 (seed raw : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let sign := (raw >>> 16) &&& 0x8000
  let mag := raw &&& 0x7fffffff
  let field := mag >>> 23
  let sig := (mag &&& 0x7fffff) ||| (if field == 0 then 0 else 0x800000)
  let sub := field < 113
  let sh : BitVec 32 := if sub then 113 - field else 0
  let sh := if sh > 25 then 25 else sh
  let aligned := sig >>> sh
  let expBits : BitVec 32 := if sub then 0 else (field - 113) <<< 10
  let res := expBits + ((aligned + (seed >>> 19)) >>> 13)
  let res : BitVec 32 := if field ≥ 143 then 0x7c00 else res
  let limit : BitVec 32 := if saturate then 0x7bff else 0x7c00
  let res := if res > limit then limit else res
  let res := if mag == 0 then 0 else res
  let res := sign ||| res
  let out :=
    if mag > 0x7f800000 then sign ||| 0x7e00 ||| ((mag >>> 13) &&& 0x1ff)
    else if mag == 0x7f800000 then sign ||| limit
    else res
  out.setWidth 16

/-- BF16 nearest even ties to even, keeps a NaN's low-half bits as bit 0 and saturates at
`0x7f7f`; an all-ones seed rounds every inexact value up; the inherited FP16 rule gives a NaN
`0x7fff`, the gfx950 rules quiet it keeping the top payload bits. -/
theorem narrow_float16_examples :
    narrowBf16 .nearestEven 0x3f808000 false = 0x3f80 ∧
    narrowBf16 .nearestEven 0x3f818000 false = 0x3f82 ∧
    narrowBf16 .nearestEven 0x7fc00001 false = 0x7fc1 ∧
    narrowBf16 .nearestEven 0x7f7fffff true = 0x7f7f ∧
    narrowBf16 .nearestEven 0x7f7fffff false = 0x7f80 ∧
    narrowBf16 (.stochastic 0xffffffff) 0x3f800001 false = 0x3f81 ∧
    narrowBf16 (.stochastic 0) 0xffc00000 false = 0xffff ∧
    narrowBf16Gfx950 .nearestEven 0x7f800001 false false = 0x7fc0 ∧
    narrowBf16Gfx950 (.stochastic 0) 0x7f800000 true false = 0x7f7f ∧
    narrowBf16Gfx950 .nearestEven 0x00000001 false true = 0x0000 ∧
    narrowF16Sr 0 0x7fc00000 false = 0x7fff ∧
    narrowF16Sr 0xffffffff 0x3fffe001 false = 0x4000 ∧
    narrowF16SrGfx950 0 0x7fc00000 false = 0x7e00 ∧
    narrowF16SrGfx950 0xffffffff 0x3fffe001 false = 0x4000 ∧
    narrowF16SrGfx950 0 0x7f800000 true = 0x7bff := by
  decide +kernel

end RjArith.Float.Narrow
