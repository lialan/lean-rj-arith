-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Core.Frame

/-!
# Older CDNA (gfx9) conversion policy wrappers

`src/conversion/older_cdna.cpp` defines the `_gfx9` entry points as policy wrappers around the
corresponding `_gfx942` entry points (the inherited pre-qualification numeric targets): Loose is
the only model (`loose_only`: Compatibility resolves to Loose, modes 2 and 3 are unsupported),
except that entries with a `trapsts` operand answer mode 3 by validating through an empty call of
the target (EXEC 0) and then refusing with `UNSUPPORTED_FP_STATUS`; every other call is the
target's with the resolved flags.

`wrap` is that policy over a target mirror. The empty call keeps the operands of the frame
(upstream passes null pointers; with EXEC 0 the targets return after validation without touching
operands, so the operands cannot matter) and its outputs are discarded.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/older_cdna.cpp:1-26 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.Lowp.OlderCdna
open RjArith

/-- The `_gfx9` wrapper of `target` (the `_gfx942` entry's mirror): `loose_only(flags,
statusOperand)`; with a status operand, mode 3 runs `target` with EXEC 0 and returns its error, or
`UNSUPPORTED_FP_STATUS` when it succeeds; otherwise `target` with the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/older_cdna.cpp:12-26 @ e74d2436 -/
def wrap (statusOperand : Bool) (target : Mirror) : Mirror := fun f => do
  let flags ← looseOnly f.flags statusOperand
  if statusOperand && reportsFpStatus flags then
    match target { f with flags, exec? := some 0 } with
    | .error e => throw e
    | .ok _ => throw .unsupportedFpStatus
  else target { f with flags }

/-! ## Examples -/

/-- A target that rejects nonzero instruction flags and reports the flags and EXEC it ran with. -/
private def probe : Mirror := fun f => do
  if (← f.instructionFlags) != 0 then throw .invalidFlags
  return ⟨32, [.status "flags" (f.flags.setWidth 32), .status "exec" (BitVec.ofNat 32 (f.exec?.getD 0))]⟩

/-- The flags and EXEC a successful wrapped call ran the target with, or the error. -/
private def ran (r : Except RjError MirrorOut) : Sum RjError (List (String × BitVec 32)) :=
  match r with
  | .ok o => .inr (o.outs.filterMap fun
      | .status name v => some (name, v)
      | _ => none)
  | .error e => .inl e

/-- Mode 7 resolves to Loose before the target runs and mode 1 is passed through; mode 2 is
unsupported; mode 3 with a status operand validates through the target (its error wins) and is
otherwise unsupported FP status; mode 3 without one is unsupported semantics. -/
example :
    ran (wrap true probe { flags := 0x70000, instructionFlags? := some 0, exec? := some 5 }) =
      .inr [("flags", 0), ("exec", 5)] ∧
    ran (wrap false probe { flags := 0x10000, instructionFlags? := some 0, exec? := some 5 }) =
      .inr [("flags", 0x10000), ("exec", 5)] ∧
    ran (wrap true probe { flags := 0x20000, instructionFlags? := some 0, exec? := some 5 }) =
      .inl .unsupportedSemantics ∧
    ran (wrap true probe { flags := 0x30000, instructionFlags? := some 0, exec? := some 5 }) =
      .inl .unsupportedFpStatus ∧
    ran (wrap true probe { flags := 0x30000, instructionFlags? := some 1, exec? := some 5 }) =
      .inl .invalidFlags ∧
    ran (wrap false probe { flags := 0x30000, instructionFlags? := some 0, exec? := some 5 }) =
      .inl .unsupportedSemantics := by
  decide +kernel

end RjArith.Amdgpu.Conversion.Lowp.OlderCdna
