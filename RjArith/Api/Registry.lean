-- SPDX-License-Identifier: MIT
import RjArith.Api.Integer
import RjArith.Api.FpBinary
import RjArith.Api.FpHalf
import RjArith.Api.IntegerBits
import RjArith.Api.CompareInt
import RjArith.Api.IntegerArith
import RjArith.Api.IntegerWide
import RjArith.Api.Register
import RjArith.Api.ScalarInt
import RjArith.Api.IntegerMatrix
import RjArith.Api.Graphics
import RjArith.Api.MathUnary
import RjArith.Api.CompareFp
import RjArith.Api.CompareFpArch
import RjArith.Api.FpMisc
import RjArith.Api.MathB
import RjArith.Api.FpFmaDiv
import RjArith.Api.ConversionBasic
import RjArith.Api.Dual
import RjArith.Api.Wmma1250
import RjArith.Api.Fp64
import RjArith.Api.DotFp
import RjArith.Api.MatrixOlder
import RjArith.Api.MfmaFp
import RjArith.Api.ScalarFp
import RjArith.Api.ConversionLowp

namespace RjArith.Api

/-- Every translated entry point, by upstream name: the concatenation of the family registries
(`RjArith.Api.<Family>.registry`). Test runners look entries up here; an entry point that is not
registered is not translated.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/rj_arith.h:7-21 @ e74d2436 -/
def registry : List (String × Mirror) :=
  Integer.registry ++ IntegerBits.registry ++ CompareInt.registry ++ IntegerArith.registry ++ IntegerWide.registry ++ Register.registry ++ ScalarInt.registry ++ IntegerMatrix.registry ++ FpBinary.registry ++ MathUnary.registry ++ CompareFp.registry ++ CompareFpArch.registry ++ FpMisc.registry ++ MathB.registry ++ FpFmaDiv.registry ++ ConversionBasic.registry ++ Dual.registry ++ Wmma1250.registry ++ FpHalf.registry ++ Fp64.registry ++ DotFp.registry ++ MatrixOlder.registry ++ MfmaFp.registry ++ ScalarFp.registry ++ Graphics.registry ++ ConversionLowp.registry

end RjArith.Api
