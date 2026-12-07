-- SPDX-License-Identifier: MIT
import RjArith.Core.Basic

/-!
Shared control validation, mirroring the upstream helpers.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:46-114 @ e74d2436
Upstream: emulation/rocjitsu/lib/cpu/include/rj_cpu/rj_cpu.h:21-25 @ e74d2436
-/
namespace RjArith

def cpuLevelMask : BitVec 64 := 0xf
def cpuZen4 : Nat := 3
def semanticsMask : BitVec 64 := 0x70000
def semStrict : BitVec 64 := 0x20000
def semStrictWithFpStatus : BitVec 64 := 0x30000
def semCompatibility : BitVec 64 := 0x70000
def fp16Ovfl : BitVec 64 := 0x80000

/-- Replace Compatibility by `target`; explicit modes are unchanged (`resolve_compatibility`). -/
def resolveCompatibility (flags target : BitVec 64) : BitVec 64 :=
  if flags &&& semanticsMask == semCompatibility then (flags &&& ~~~semanticsMask) ||| target
  else flags

/-- Reject reserved or unresolved semantics (`validate_semantics`). -/
def validateSemantics (flags : BitVec 64) : Except RjError Unit :=
  if (flags &&& semanticsMask).toNat > semStrictWithFpStatus.toNat then .error .invalidFlags
  else .ok ()

/-- Reject unknown `flags` bits, CPU levels above Zen 4, unsupported instruction bits and
reserved semantics (`validate`). -/
def validate (flags unsupportedInstructionFlags : BitVec 64) (supportedFpFlags : BitVec 64 := 0) :
    Except RjError Unit :=
  let known := cpuLevelMask ||| semanticsMask ||| fp16Ovfl
  if flags &&& ~~~(known ||| supportedFpFlags) != 0 ||
      (flags &&& cpuLevelMask).toNat > cpuZen4 ||
      unsupportedInstructionFlags != 0 ||
      (flags &&& semanticsMask).toNat > semStrictWithFpStatus.toNat then
    .error .invalidFlags
  else .ok ()

end RjArith
