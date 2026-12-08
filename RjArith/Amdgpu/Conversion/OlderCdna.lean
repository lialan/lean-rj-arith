-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Core.Frame

/-!
# Older CDNA (gfx9) conversion policy wrappers

`src/conversion/older_cdna.cpp` defines the `_gfx9` entry points as policy wrappers around the
inherited pre-qualification numeric targets: 30 forward to the `_gfx942` entry point of the same
instruction, 24 (`V_CVT_{F32,F64}_{I32,U32}`, `V_CVT_{I32,U32}_{F32,F64}`,
`V_CVT_{FLOOR,NEAREST}_I32_F32`, `V_CVT_F32_F64`, `V_CVT_F64_F32`) to the unsuffixed (RDNA) one.
Loose is the only model (`loose_only`: Compatibility resolves to Loose, modes 2 and 3 are
unsupported), except that entries with a `trapsts` operand answer mode 3 by validating through an
empty call of the target (EXEC 0) and then refusing with `UNSUPPORTED_FP_STATUS`; every other call
is the target's with the resolved flags.

`wrap` is that policy over a target mirror; each `_gfx9` mirror (`RjArith.Api.ConversionLowp`) is
`wrap` of the basic-conversion mirror its entry forwards to. The empty call keeps the operands of
the frame (upstream passes null pointers; with EXEC 0 the targets return after validation without
touching operands, so the operands cannot matter) and its outputs are discarded.

Every call that reaches the target (modes 0, 1 and 7) is NaN-free under the wrapper's own Loose
contract (the inventory's `loose` in modes 0, 1 and 7), whatever the target's freedom in mode 1:
`wrap` frees the written elements of active lanes, which it takes from the target's freedom on a
Loose call of the same frame (same EXEC and instruction flags, so the same written elements).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/older_cdna.cpp:1-26 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.OlderCdna
open RjArith

/-- The freedom map of `o` (an operand on `m` lanes) on `n` lanes; lanes past `m` exact.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
def freedomOf {n m : Nat} (o : OutOperand m) : Freedom n :=
  fun i e => if h : i.val < m then o.free ⟨i.val, h⟩ e else false

/-- `outs` with each VGPR operand's freedom replaced by that of the operand at the same position
and with the same name in `loose`; other outputs, and operands without such a counterpart, keep
theirs.
Spec: docs/SPEC.md §3 NaN freedom, "What it frees" -/
def withFreedom {n m : Nat} : List (Output n) → List (Output m) → List (Output n)
  | [], _ => []
  | os, [] => os
  | .vgprs o :: os, .vgprs l :: ls =>
    (if o.name == l.name then .vgprs { o with free := freedomOf l } else .vgprs o) ::
      withFreedom os ls
  | o :: os, _ :: ls => o :: withFreedom os ls

/-- The `_gfx9` wrapper of `target` (the mirror of the `_gfx942` or unsuffixed entry it forwards
to): `loose_only(flags, statusOperand)`; with a status operand, mode 3 runs `target` with EXEC 0
and returns its error, or `UNSUPPORTED_FP_STATUS` when it succeeds; otherwise `target` with the
resolved flags, its VGPR outputs free on the elements a Loose call of `target` frees (the
target's own freedom when that call fails).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/older_cdna.cpp:12-26 @ e74d2436
Spec: docs/SPEC.md §3 NaN freedom -/
def wrap (statusOperand : Bool) (target : Mirror) : Mirror := fun f => do
  let flags ← looseOnly f.flags statusOperand
  if statusOperand && reportsFpStatus flags then
    match target { f with flags, exec? := some 0 } with
    | .error e => throw e
    | .ok _ => throw .unsupportedFpStatus
  else
    let res ← target { f with flags }
    if flags &&& semanticsMask == semLoose then return res
    match target { f with flags := (flags &&& ~~~semanticsMask) ||| semLoose } with
    | .ok loose => return { res with outs := withFreedom res.outs loose.outs }
    | .error _ => return res

/-! ## Examples -/

/-- A target that rejects nonzero instruction flags and reports the flags and EXEC it ran with. -/
private def probe : Mirror := fun f => do
  if (← f.instructionFlags) != 0 then throw .invalidFlags
  return ⟨32, [.status "flags" (f.flags.setWidth 32),
    .status "exec" (BitVec.ofNat 32 (f.exec?.getD 0))]⟩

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

/-- A target with an FP16 result whose low half is free on active lanes in mode 0 only. -/
private def probeNaN : Mirror := fun f => do
  let exec := BitVec.ofNat 32 (f.exec?.getD 0)
  let free : Freedom 32 :=
    if f.flags &&& semanticsMask == semLoose then Freedom.written exec (· == 0) else .exact
  let d : OutOperand 32 :=
    { name := "d", layout := ⟨.f16, 1⟩, rep := Vector.replicate 1 (Vector.replicate 32 0), free }
  return ⟨32, [.vgprs d]⟩

/-- A frame with `flags`, no instruction flags and EXEC lanes 0 and 2. -/
private def frameAt (flags : BitVec 64) : Frame :=
  { flags, instructionFlags? := some 0, exec? := some 5 }

/-- The freedom of elements 0 and 1 of lanes 0 and 1 of the VGPR outputs. -/
private def freeBits (r : Except RjError MirrorOut) : List Bool :=
  match r with
  | .ok o => o.outs.flatMap fun
      | .vgprs d => [0, 1].flatMap fun i => [0, 1].map fun e =>
          if h : i < o.lanes then d.free ⟨i, h⟩ e else false
      | _ => []
  | .error _ => []

/-- Mode 1 frees what the target frees in Loose (lane 0's low half; lane 1 is inactive, the high
half unwritten) although the target alone is exact there; modes 0 and 7 keep the Loose freedom. -/
example :
    freeBits (probeNaN (frameAt 0x10000)) = [false, false, false, false] ∧
    freeBits (wrap false probeNaN (frameAt 0x10000)) = [true, false, false, false] ∧
    freeBits (wrap true probeNaN (frameAt 0x70000)) = [true, false, false, false] ∧
    freeBits (wrap true probeNaN (frameAt 0)) = [true, false, false, false] := by
  decide +kernel

end RjArith.Amdgpu.Conversion.OlderCdna
