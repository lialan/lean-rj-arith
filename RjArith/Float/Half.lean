-- SPDX-License-Identifier: MIT
import RjArith.Float.Convert

/-!
# FP16, BF16 and FP8 encodings

The encoding conversions upstream shares between instruction families (`common/float_encoding.h`),
as functions of encodings, and the 16-bit halves of a register word; every kernel calls these
copies. An FP16 value is its 16-bit encoding
`BitVec 16` (`Format.f16`): sign in bit 15, biased exponent (bias 15) in bits 14-10, fraction in
bits 9-0. An FP32 value is its 32-bit encoding (`as_bits(value)` upstream). A caller holding an
FP16 result in a 32-bit register widens it with `setWidth 32` (high half zero).

- `bf16ToF32`: `bf16_to_float`, the BF16 encoding in the high half (sign, payload, subnormals kept).
- `f16ToF32`: `f16_to_float`, exact FP16 to FP32 widening; NaNs keep sign and payload
  (`fraction << 13`) and are not quieted.
- `floatToF16`: `float_to_f16`, FP32 to FP16 rounding to nearest even without flushing; NaN
  payloads truncated to their top 10 bits (at least 1) and not quieted.
- `floatToBf16`: `float_to_bf16`, FP32 to BF16 rounding to nearest even; NaNs quieted.
- `fp8ToF32`: `fp8_to_float<Bf8>` (OCP, not FNUZ), exact FP8 E4M3 / BF8 E5M2 widening.
- `halfOf`, `writeHalf`: read or replace the low or high 16-bit half of a register word.
- `flushF16`: an FP16 subnormal replaced by the zero of its sign (guest flushing), also on the
  low half of a wider word.

The functions are upstream's integer code, translated bit for bit; `floatToF16` equals
`Convert.narrow .f32 .f16 { saturate }` on every non-NaN input.
-/
namespace RjArith.Float.Half
open RjArith RjArith.Float

/-! ## `common/float_encoding.h` -/

/-- `bf16_to_float`: the BF16 encoding in the high half (sign, payload and subnormals kept).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:18-19 @ e74d2436 -/
def bf16ToF32 (x : BitVec 16) : BitVec 32 := BitVec.ofNat 32 (x.toNat <<< 16)

/-- Widen an FP16 encoding to FP32 (`f16_to_float`): exact for every value; subnormals are
normalized; infinities and NaNs keep sign and payload (`fraction << 13`), so a signaling NaN stays
signaling.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (bits : BitVec 16) : BitVec 32 :=
  let b := bits.toNat
  let sign := (b &&& 0x8000) <<< 16
  let exponent := (b >>> 10) &&& 31
  let fraction := b &&& 1023
  BitVec.ofNat 32 <|
    if exponent = 31 then sign ||| 0x7f800000 ||| (fraction <<< 13)
    else if exponent = 0 then
      if fraction = 0 then sign
      else
        -- The loop shifts the leading fraction bit into the implicit position.
        let shift := 11 - bitLen fraction
        sign ||| ((113 - shift) <<< 23) ||| (((fraction <<< shift) &&& 1023) <<< 13)
    else sign ||| ((exponent + 112) <<< 23) ||| (fraction <<< 13)

/-- Nearest-even FP32 to FP16 (`float_to_f16`), from the FP32 encoding `value` to the FP16
encoding: a NaN keeps its sign and the top 10 payload bits, at least 1 (so it stays a NaN), and is
not quieted; infinities stay; finite values (FP32 subnormals included) round once to nearest even
with gradual underflow and no flushing, overflowing to the infinity of their sign or, when
`saturate`, to the largest finite value `0x7bff` of their sign.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (value : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  let bits := value.toNat
  let sign := (bits >>> 16) &&& 0x8000
  let exponent := (bits >>> 23) &&& 255
  let fraction := bits &&& 0x7fffff
  let overflow := sign ||| (if saturate then 0x7bff else 0x7c00)
  BitVec.ofNat 16 <|
    if exponent = 255 then
      let payload := fraction >>> 13
      sign ||| 0x7c00 ||| (if fraction ≠ 0 then (if payload ≠ 0 then payload else 1) else 0)
    else if exponent ≤ 112 then
      -- `adjusted = exponent - 112 ≤ 0`: an FP16 subnormal, or a signed zero below `-10`.
      if exponent < 102 then sign
      else
        let significand := fraction ||| 0x800000
        let shift := 14 + (112 - exponent)
        let rounded := significand >>> shift
        let tail := significand % 2 ^ shift
        let half := 2 ^ (shift - 1)
        sign ||| (rounded + if tail > half || (tail == half && rounded % 2 == 1) then 1 else 0)
    else
      let adjusted := exponent - 112
      if adjusted ≥ 31 then overflow
      else
        let rounded := fraction >>> 13
        let tail := fraction &&& 8191
        let rounded := rounded + if tail > 4096 || (tail == 4096 && rounded % 2 == 1) then 1 else 0
        let (rounded, adjusted) := if rounded = 1024 then (0, adjusted + 1) else (rounded, adjusted)
        if adjusted ≥ 31 then overflow else sign ||| (adjusted <<< 10) ||| rounded

/-- `float_to_bf16`: nearest-even FP32 → BF16; a NaN keeps its high half and is quieted.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:80-86 @ e74d2436 -/
def floatToBf16 (x : BitVec 32) : BitVec 16 :=
  let bits := x.toNat
  if bits % 0x80000000 > 0x7f800000 then BitVec.ofNat 16 (bits >>> 16 ||| 0x40)
  else BitVec.ofNat 16 ((bits + 0x7fff + (bits >>> 16 &&& 1)) >>> 16)

/-- The subnormal normalisation loop of upstream's widenings (`exponent = 1; while (!(fraction &
(1 << bits))) { fraction <<= 1; --exponent; }`), with `fuel` bounding the iterations: returns the
shifted fraction and the exponent. A nonzero `bits`-bit fraction needs at most `bits` steps.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:33-37,116-120 @ e74d2436 -/
def normalizeSubnormal (bits : Nat) : Nat → Nat → Int → Nat × Int
  | 0, f, e => (f, e)
  | fuel + 1, f, e =>
    if f &&& 2 ^ bits != 0 then (f, e) else normalizeSubnormal bits fuel (f <<< 1) (e - 1)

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

/-! ## Halves of a register word -/

/-- The 16-bit half of a word that `high` selects (`uint16_t(word >> (16 * high))`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:66-67 @ e74d2436 -/
def halfOf (w : BitVec 32) (high : Bool) : BitVec 16 := (if high then w >>> 16 else w).setWidth 16

/-- Replace the 16-bit half of `old` that `high` selects by `v`, keeping the other half
(`(d & ~(0xffff << shift)) | (v << shift)`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:115-116 @ e74d2436 -/
def writeHalf (old : BitVec 32) (high : Bool) (v : BitVec 16) : BitVec 32 :=
  if high then (old &&& 0x0000ffff) ||| (v.setWidth 32 <<< 16)
  else (old &&& 0xffff0000) ||| v.setWidth 32

/-- Replace an FP16 subnormal by the zero of its sign (guest input or output flushing,
`if (!(x & 0x7c00)) x &= 0x8000`); on a wider word `x` holds the encoding in its low 16 bits and a
flushed word keeps only bit 15. -/
@[inline] def flushF16 {w : Nat} (x : BitVec w) : BitVec w :=
  if x &&& 0x7fff < 0x400 then x &&& 0x8000 else x

/-! ## Examples -/

/-- FP16 widening: one, the smallest subnormal, the largest subnormal, negative subnormals and
one, infinity, NaNs keeping their payload (a signaling NaN stays signaling). -/
theorem f16ToF32_examples :
    f16ToF32 0x3c00 = 0x3f800000 ∧ f16ToF32 0x0001 = 0x33800000 ∧
    f16ToF32 0x03ff = 0x387fc000 ∧ f16ToF32 0x83ff = 0xb87fc000 ∧
    f16ToF32 0xbc00 = 0xbf800000 ∧ f16ToF32 0xfc00 = 0xff800000 ∧
    f16ToF32 0x7c01 = 0x7f802000 ∧ f16ToF32 0x7d00 = 0x7fa00000 ∧
    f16ToF32 0x7e01 = 0x7fc02000 := by
  decide +kernel

/-- Nearest even (a tie at half the smallest subnormal goes to zero), overflow to infinity or
`0x7bff`, infinities kept under `saturate`, NaN payloads truncated but nonzero and unquieted. -/
theorem floatToF16_examples :
    floatToF16 0x3f800000 = 0x3c00 ∧ floatToF16 0x3f801000 = 0x3c00 ∧
    floatToF16 0x3f803000 = 0x3c02 ∧ floatToF16 0x47800000 = 0x7c00 ∧
    floatToF16 0x47800000 true = 0x7bff ∧ floatToF16 0x7f800000 true = 0x7c00 ∧
    floatToF16 0x477ff000 = 0x7c00 ∧ floatToF16 0x477ff000 true = 0x7bff ∧
    floatToF16 0xff800001 = 0xfc01 ∧ floatToF16 0x7fa00000 = 0x7d00 ∧
    floatToF16 0x7f800001 = 0x7c01 ∧ floatToF16 0x7fc02000 = 0x7e01 ∧
    floatToF16 0xffc00000 = 0xfe00 ∧ floatToF16 0x33800000 = 0x0001 ∧
    floatToF16 0x33000000 = 0x0000 ∧ floatToF16 0x33000001 = 0x0001 ∧
    floatToF16 0x33400000 = 0x0001 := by
  decide +kernel

/-- BF16: widening keeps every bit; narrowing ties to even, keeps infinities and quiets NaNs. -/
theorem bf16_examples :
    bf16ToF32 0x3f80 = 0x3f800000 ∧ bf16ToF32 0xff81 = 0xff810000 ∧
    floatToBf16 0x3f808000 = 0x3f80 ∧ floatToBf16 0x3f818000 = 0x3f82 ∧
    floatToBf16 0x7f7fffff = 0x7f80 ∧ floatToBf16 0xff800000 = 0xff80 ∧
    floatToBf16 0x7f800001 = 0x7fc0 ∧ floatToBf16 0xff812345 = 0xffc1 := by
  decide +kernel

/-- FP8 widening: E4M3 448 and NaN, BF8 infinity and NaN (payload dropped), the smallest E4M3
subnormal `2^-9`. -/
theorem fp8ToF32_examples :
    fp8ToF32 false 0x7e = 0x43e00000 ∧ fp8ToF32 false 0xff = 0xffc00000 ∧
    fp8ToF32 true 0x7c = 0x7f800000 ∧ fp8ToF32 true 0x7d = 0x7fc00000 ∧
    fp8ToF32 false 0x01 = 0x3b000000 := by
  decide +kernel

/-- `writeHalf` keeps the half of the old word that `high` does not select and writes `v` to the
other, where `halfOf` reads it back. -/
theorem writeHalf_halves (old : BitVec 32) (v : BitVec 16) :
    (writeHalf old false v >>> 16 = old >>> 16 ∧ halfOf (writeHalf old false v) false = v) ∧
      (writeHalf old true v &&& 0xffff = old &&& 0xffff ∧
        halfOf (writeHalf old true v) true = v) := by
  have lo : ∀ i, i < 32 → (0x0000ffff#32).getLsbD i = decide (i < 16) := by decide
  have hi : ∀ i, i < 32 → (0xffff0000#32).getLsbD i = decide (16 ≤ i) := by decide
  simp only [writeHalf, halfOf, Bool.false_eq_true, ↓reduceIte]
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> ext i h <;>
    simp [← BitVec.getLsbD_eq_getElem, BitVec.getLsbD_and, BitVec.getLsbD_or,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth] <;>
    (try simp (disch := omega) only [lo]) <;> (try simp (disch := omega) only [hi]) <;>
    by_cases h16 : i < 16 <;>
    simp (disch := omega) [h16, show i < 32 by omega, show ¬ 16 + i < 16 by omega] <;>
    simp_all <;> omega

/-- Flushing keeps normals, infinities and NaNs and maps subnormals to the zero of their sign. -/
theorem flushF16_examples :
    flushF16 (0x03ff : BitVec 16) = 0x0000 ∧ flushF16 (0x8001 : BitVec 16) = 0x8000 ∧
    flushF16 (0x0400 : BitVec 16) = 0x0400 ∧ flushF16 (0xfc00 : BitVec 16) = 0xfc00 ∧
    flushF16 (0x7e00 : BitVec 16) = 0x7e00 ∧ flushF16 (0xabcd8001 : BitVec 32) = 0x8000 ∧
    flushF16 (0xabcd0400 : BitVec 32) = 0xabcd0400 := by
  decide +kernel

end RjArith.Float.Half
