-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon

/-!
# FP16 EXP and LOG of the exact pseudo-scalar models (gap G2)

`half_unary_exact_value<Exp/Log>` narrows a host `double` `exp2`/`log2` of the FP16 input to FP16
(`half_fma_narrow`, nearest even). This module defines that result as the correctly rounded FP16
`2^x` and `log2 x` (docs/SPEC.md gap G2), validated exhaustively against upstream.

Not yet translated: both functions return `notTranslated`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:41-78 @ e74d2436
-/
namespace RjArith.Scalar.HalfExpLog
open RjArith

/-- `half_fma_narrow(bits(exp2(clamp(double(x), -32, 32))), saturate)` for a finite FP16
encoding `x`: the FP16 nearest-even rounding of `2^x`, overflow giving `0x7bff` under `saturate`
and infinity otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:69-74 @ e74d2436 -/
def exp2Half (_x : BitVec 16) (_saturate : Bool) : Except RjError (BitVec 16) :=
  .error (.notTranslated "G2 FP16 exp2 (pending)")

/-- `half_fma_narrow(bits(log2(double(x))), saturate)` for a positive finite nonzero FP16
encoding `x`: the FP16 nearest-even rounding of `log2 x`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:59-68 @ e74d2436 -/
def log2Half (_x : BitVec 16) (_saturate : Bool) : Except RjError (BitVec 16) :=
  .error (.notTranslated "G2 FP16 log2 (pending)")

end RjArith.Scalar.HalfExpLog
