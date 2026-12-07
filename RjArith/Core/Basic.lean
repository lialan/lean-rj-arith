-- SPDX-License-Identifier: MIT
import RjArith.Core.BitVecRuntime
/-!
Core vocabulary shared by every rj-arith translation.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-85 @ e74d2436
-/
namespace RjArith

/-- Error codes of rj-arith entry points (`rj_arith_common.h:79-85`), plus two that only the
Lean port produces and that never equal an oracle result:
- `notTranslated`: a control combination or entry point that has not been translated yet;
- `badFrame`: a mirror's call frame (`RjArith.Frame`) lacks an operand or holds one of the
  wrong shape (a malformed record, or a mirror that reads an operand its entry does not have).
Test runners count both as failures. -/
inductive RjError where
  | unsupportedSemantics
  | invalidFlags
  | unsupportedFpStatus
  | notTranslated (detail : String)
  | badFrame (msg : String)
  deriving DecidableEq, Repr

/-- Upstream return code; `none` for the Lean-only `notTranslated` and `badFrame`. -/
def RjError.code? : RjError → Option Nat
  | .unsupportedSemantics => some 1
  | .invalidFlags => some 2
  | .unsupportedFpStatus => some 3
  | .notTranslated _ => none
  | .badFrame _ => none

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

/-- Canonical hexadecimal rendering (`0x`, lowercase, no leading zeros), as in vector format v1;
used in diagnostics. -/
def hexNat (n : Nat) : String :=
  "0x" ++ String.ofList (Nat.toDigits 16 n)

end RjArith
