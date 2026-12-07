-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Int.Bitop3
import RjArith.Int.Bitop3Wave64

/-!
Entry-point mirrors of the integer family (`rj_arith_integer.h`).
-/
namespace RjArith.Api
open RjArith

/-- `V_BITOP3_B32`, Wave32: truth table in `instruction_flags[7:0]`, CLAMP ignored, DPP routes A.
`d` is one integer VGPR (no NaN freedom); all semantics are exact.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:470-479 @ e74d2436 -/
def rj_arith_v_bitop3_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitop3 false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BITOP3_B32`, Wave64: two Wave32 halves after validating all controls.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:481-490 @ e74d2436 -/
def rj_arith_v_bitop3_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitop3Wave64 false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_BITOP3_B16`, Wave32: HIGH_A/B/C select source halves, HIGH_D the destination half; the
other destination half is kept.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:492-501 @ e74d2436 -/
def rj_arith_v_bitop3_b16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitop3 true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BITOP3_B16`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:503-512 @ e74d2436 -/
def rj_arith_v_bitop3_b16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitop3Wave64 true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- Every successful BITOP3 result is the single exact integer VGPR `d`, so its allowed set is
the representative alone (`MirrorOut.allowed_exact`). -/
theorem bitop3_results_exact (f : Frame) (m : MirrorOut)
    (h : rj_arith_v_bitop3_b32_w32 f = .ok m ∨ rj_arith_v_bitop3_b32_w64 f = .ok m ∨
      rj_arith_v_bitop3_b16_w32 f = .ok m ∨ rj_arith_v_bitop3_b16_w64 f = .ok m) :
    ∀ o ∈ m.outs, o.Exact := by
  rcases h with h | h | h | h <;>
  · obtain ⟨_, rfl⟩ := MirrorOut.vgpr_of_map_ok h
    exact MirrorOut.vgpr_exact _ _ _

/-! On complete frames each mirror is its entry prologue followed by the typed kernel. -/

theorem rj_arith_v_bitop3_b32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_bitop3_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitop3 false flags inst exec d a b c) := by
  simp [rj_arith_v_bitop3_b32_w32, Frame.exec_ofVgprs, Frame.instructionFlags_ofVgprs, Frame.vgpr_ofVgprs, List.lookup]
  rfl

theorem rj_arith_v_bitop3_b32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_bitop3_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitop3Wave64 false flags inst exec d a b c) := by
  simp [rj_arith_v_bitop3_b32_w64, Frame.exec_ofVgprs, Frame.instructionFlags_ofVgprs, Frame.vgpr_ofVgprs, List.lookup]
  rfl

theorem rj_arith_v_bitop3_b16_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_bitop3_b16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitop3 true flags inst exec d a b c) := by
  simp [rj_arith_v_bitop3_b16_w32, Frame.exec_ofVgprs, Frame.instructionFlags_ofVgprs, Frame.vgpr_ofVgprs, List.lookup]
  rfl

theorem rj_arith_v_bitop3_b16_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_bitop3_b16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitop3Wave64 true flags inst exec d a b c) := by
  simp [rj_arith_v_bitop3_b16_w64, Frame.exec_ofVgprs, Frame.instructionFlags_ofVgprs, Frame.vgpr_ofVgprs, List.lookup]
  rfl

namespace Integer

/-- The integer-family registry: every translated `rj_arith_integer.h` entry point.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1236-1256 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_bitop3_b32_w32, rj_arith_v_bitop3_b32_w64, rj_arith_v_bitop3_b16_w32,
    rj_arith_v_bitop3_b16_w64]

end Integer

end RjArith.Api
