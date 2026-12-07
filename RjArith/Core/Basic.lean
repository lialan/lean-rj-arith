-- SPDX-License-Identifier: MIT
/-!
Core vocabulary shared by every rj-arith translation.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:20-85 @ e74d2436
-/
namespace RjArith

/-- Error codes of rj-arith entry points (`rj_arith_common.h:80-85`), plus
`notTranslated`, which only the Lean port produces: a control combination or
entry point that has not been translated yet. It never equals an oracle result. -/
inductive RjError where
  | unsupportedSemantics
  | invalidFlags
  | unsupportedFpStatus
  | notTranslated (detail : String)
  deriving DecidableEq, Repr

/-- Upstream return code; `none` for the Lean-only `notTranslated`. -/
def RjError.code? : RjError → Option Nat
  | .unsupportedSemantics => some 1
  | .invalidFlags => some 2
  | .unsupportedFpStatus => some 3
  | .notTranslated _ => none

/-- Semantics selector, `flags` bits 16..18 (`RJ_ARITH_SEMANTICS_MASK`). -/
inductive Semantics where
  | loose
  | bitExactBestEffort
  | bitExactStrict
  | bitExactStrictWithFpStatus
  | compatibility
  deriving DecidableEq, Repr

/-- Raw 3-bit semantics field; values 4..6 are reserved. -/
def Semantics.ofField : Nat → Option Semantics
  | 0 => some .loose
  | 1 => some .bitExactBestEffort
  | 2 => some .bitExactStrict
  | 3 => some .bitExactStrictWithFpStatus
  | 7 => some .compatibility
  | _ => none

def semanticsField (flags : BitVec 64) : Nat :=
  ((flags >>> 16) &&& 7#64).toNat

end RjArith
