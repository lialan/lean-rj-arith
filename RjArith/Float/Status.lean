-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags

/-!
# Floating-point status flags

`Status` holds the IEEE 754 exception flags of one operation plus the input-denormal flag that
AMD GPUs report: invalid operation, input denormal, division by zero, overflow, underflow and
inexact. Operations of the generic layer return them (`RjArith.Float.round` sets inexact,
underflow and overflow); kernels OR them together (`Status.or`) and convert them to rj-arith's
exception-cause bits (`Status.causes`, the `RJ_ARITH_EXCEPTION_*` bits of the `trapsts` and
`excp_flag_user` words).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:148-156 @ e74d2436
-/
namespace RjArith.Float

/-- Exception flags of a floating-point operation. -/
structure Status where
  invalid : Bool := false
  inputDenorm : Bool := false
  div0 : Bool := false
  overflow : Bool := false
  underflow : Bool := false
  inexact : Bool := false
  deriving DecidableEq, Repr

namespace Status

/-- No exception. -/
def none : Status := {}

/-- Flags raised by either operand (bitwise OR). -/
def or (a b : Status) : Status where
  invalid := a.invalid || b.invalid
  inputDenorm := a.inputDenorm || b.inputDenorm
  div0 := a.div0 || b.div0
  overflow := a.overflow || b.overflow
  underflow := a.underflow || b.underflow
  inexact := a.inexact || b.inexact

instance : OrOp Status := ⟨Status.or⟩

/-- The `RJ_ARITH_EXCEPTION_*` cause bits of the flags.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:148-156 @ e74d2436 -/
def causes (s : Status) : BitVec 32 :=
  (if s.invalid then exceptionInvalid else 0) |||
  (if s.inputDenorm then exceptionInputDenorm else 0) |||
  (if s.div0 then exceptionFloatDiv0 else 0) |||
  (if s.overflow then exceptionOverflow else 0) |||
  (if s.underflow then exceptionUnderflow else 0) |||
  (if s.inexact then exceptionInexact else 0)

/-- The flags of a cause word (bits other than the six FP causes are ignored).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:148-156 @ e74d2436 -/
def ofCauses (c : BitVec 32) : Status where
  invalid := c &&& exceptionInvalid != 0
  inputDenorm := c &&& exceptionInputDenorm != 0
  div0 := c &&& exceptionFloatDiv0 != 0
  overflow := c &&& exceptionOverflow != 0
  underflow := c &&& exceptionUnderflow != 0
  inexact := c &&& exceptionInexact != 0

/-- Converting flags to cause bits and back is the identity. -/
theorem ofCauses_causes (s : Status) : ofCauses s.causes = s := by
  cases s with
  | mk i d z o u x =>
    cases i <;> cases d <;> cases z <;> cases o <;> cases u <;> cases x <;> decide

end Status

end RjArith.Float
