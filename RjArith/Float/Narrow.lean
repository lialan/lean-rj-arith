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
Upstream: emulation/rocjitsu/lib/arith/src/conversion/finite_narrow.h:9-63 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow_impl.h:10-86 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow_impl.h:12-66 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.h:9-18 @ e74d2436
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

end RjArith.Float.Narrow
