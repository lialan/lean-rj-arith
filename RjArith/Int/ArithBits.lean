-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.BitVecRuntime

/-!
# Selection and saturation helpers of `bits.h`

`maximum`, `minimum` and `clamp` of upstream's `src/common/bits.h`, over `BitVec`: the unsigned
order for `uint32_t` operands (`umaximum`, `uminimum`) and the signed order for the `int64_t`
intermediates of the integer kernels (`smaximum`, `sminimum`, `sclamp`). Ties keep the first
operand, as upstream does. Every helper is a comparison and a selection, so `bv_decide`
bit-blasts the kernels built on them.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:31-40 @ e74d2436
-/
namespace RjArith.Int.ArithBits

/-- `maximum` of two unsigned values: `a < b ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:32 @ e74d2436 -/
def umaximum {w : Nat} (a b : BitVec w) : BitVec w := if a.ult b then b else a

/-- `minimum` of two unsigned values: `b < a ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:35 @ e74d2436 -/
def uminimum {w : Nat} (a b : BitVec w) : BitVec w := if b.ult a then b else a

/-- `maximum` of two signed (`int64_t`) values: `a < b ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:32 @ e74d2436 -/
def smaximum {w : Nat} (a b : BitVec w) : BitVec w := if a.slt b then b else a

/-- `minimum` of two signed (`int64_t`) values: `b < a ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:35 @ e74d2436 -/
def sminimum {w : Nat} (a b : BitVec w) : BitVec w := if b.slt a then b else a

/-- `clamp` of a signed (`int64_t`) value to `[lo, hi]`:
`value < low ? low : high < value ? high : value`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:38-40 @ e74d2436 -/
def sclamp {w : Nat} (v lo hi : BitVec w) : BitVec w :=
  if v.slt lo then lo else if hi.slt v then hi else v

end RjArith.Int.ArithBits
