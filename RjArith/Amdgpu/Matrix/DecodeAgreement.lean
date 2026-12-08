-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.MfmaGfx942
import RjArith.Amdgpu.Conversion.Lowp.Encoding

/-!
# The duplicate low-precision decoders agree

Upstream widens FNUZ FP8/BF8 and the FP6/BF6/FP4 codes to FP32 in two places: the matrix kernels
(`mfma_decode_fp8` in `mfma/fp8_formats.h`, `matrix_decode_subbyte` in `mfma/mixed_formats.h`) and
the conversion kernels (`fp8_to_float` and the subbyte decoders of `common/float_encoding.h`). The
Lean models keep both: the bit-level `RjArith.Amdgpu.Matrix.Mfma.decodeFp8` and
`RjArith.Amdgpu.Matrix.matrixDecodeSubbyte`, and the specification-form
`RjArith.Amdgpu.Conversion.Lowp.toF32` (decode, then round exactly to FP32). The theorems below
check, in the kernel, that the two agree bit for bit on every encoding of each format (256 FNUZ
FP8, 256 FNUZ BF8, 64 FP6 E2M3, 64 BF6 E3M2 and 16 FP4 E2M1 codes: 656), so an edit to one copy
that changes a result breaks the build.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/fp8_formats.h:10-27 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:14-29 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:88-125 @ e74d2436
-/
namespace RjArith.Amdgpu.DecodeAgreement
open RjArith.Float
open RjArith.Amdgpu.Matrix (matrixDecodeSubbyte)
open RjArith.Amdgpu.Conversion.Lowp (toF32)

/-- FNUZ FP8 E4M3: `mfma_decode_fp8<false, true>` is `fp8_to_float<false, true>` (256 codes). -/
theorem decodeFp8_fnuz_fp8 :
    ∀ x : BitVec 8, Matrix.Mfma.decodeFp8 false true x = toF32 .fp8E4M3Fnuz x := by
  decide +kernel

/-- FNUZ BF8 E5M2: `mfma_decode_fp8<true, true>` is `fp8_to_float<true, true>` (256 codes). -/
theorem decodeFp8_fnuz_bf8 :
    ∀ x : BitVec 8, Matrix.Mfma.decodeFp8 true true x = toF32 .bf8E5M2Fnuz x := by
  decide +kernel

/-- FP6 E2M3: `matrix_decode_subbyte` with format 2 is the FP6 decoder (64 codes). -/
theorem matrixDecodeSubbyte_fp6 :
    ∀ x : BitVec 6, matrixDecodeSubbyte x.toNat 2 = toF32 .fp6E2M3 x := by
  decide +kernel

/-- BF6 E3M2: `matrix_decode_subbyte` with format 3 is the BF6 decoder (64 codes). -/
theorem matrixDecodeSubbyte_bf6 :
    ∀ x : BitVec 6, matrixDecodeSubbyte x.toNat 3 = toF32 .fp6E3M2 x := by
  decide +kernel

/-- FP4 E2M1: `matrix_decode_subbyte` with format 4 is the FP4 decoder (16 codes). -/
theorem matrixDecodeSubbyte_fp4 :
    ∀ x : BitVec 4, matrixDecodeSubbyte x.toNat 4 = toF32 .fp4E2M1 x := by
  decide +kernel

end RjArith.Amdgpu.DecodeAgreement
