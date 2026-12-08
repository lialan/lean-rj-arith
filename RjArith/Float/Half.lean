-- SPDX-License-Identifier: MIT
import RjArith.Float.Convert

/-!
# FP16 encoders

The FP16 encoders upstream shares between instruction families (`common/float_encoding.h`,
`common/half_conversion.h`), as functions of encodings. An FP16 value is its 16-bit encoding
`BitVec 16` (`Format.f16`): sign in bit 15, biased exponent (bias 15) in bits 14-10, fraction in
bits 9-0. An FP32 value is its 32-bit encoding (`as_bits(value)` upstream). A caller holding an
FP16 result in a 32-bit register widens it with `setWidth 32` (high half zero).

- `floatToF16`: `float_to_f16`, FP32 to FP16 rounding to nearest even without flushing; NaN
  payloads truncated to their top 10 bits (at least 1) and not quieted.
-/
namespace RjArith.Float.Half
open RjArith RjArith.Float

/-- Nearest-even FP32 to FP16 (`float_to_f16`), from the FP32 encoding `raw` to the FP16
encoding: a NaN keeps its sign and the top 10 payload bits, at least 1 (so it stays a NaN), and is
not quieted; infinities stay; finite values (FP32 subnormals included) round once to nearest even
with gradual underflow and no flushing, overflowing to the infinity of their sign or, when
`saturate`, to the largest finite value `0x7bff` of their sign.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16 (raw : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  match Format.f32.decode raw with
  | .nan .. =>
    let payload := ((raw &&& 0x7fffff) >>> 13).setWidth 16
    ((raw >>> 16).setWidth 16 &&& 0x8000) ||| 0x7c00 ||| (if payload == 0 then 1 else payload)
  | _ => Convert.narrow .f32 .f16 { saturate } raw

/-- Nearest even (a tie at half the smallest subnormal goes to zero), overflow to infinity or
`0x7bff`, infinities kept under `saturate`, NaN payloads truncated but nonzero and unquieted. -/
theorem floatToF16_examples :
    floatToF16 0x3f800000 = 0x3c00 ∧ floatToF16 0x3f801000 = 0x3c00 ∧
    floatToF16 0x3f803000 = 0x3c02 ∧ floatToF16 0x47800000 = 0x7c00 ∧
    floatToF16 0x47800000 true = 0x7bff ∧ floatToF16 0x7f800000 true = 0x7c00 ∧
    floatToF16 0xff800001 = 0xfc01 ∧ floatToF16 0x7fa00000 = 0x7d00 ∧
    floatToF16 0x33000000 = 0x0000 ∧ floatToF16 0x33000001 = 0x0001 := by
  decide +kernel

end RjArith.Float.Half
