-- SPDX-License-Identifier: MIT
import RjArith.Core.NaN
import RjArith.Core.Validation
import RjArith.Core.Wave
import RjArith.Int.Bitop3

namespace RjArith.Api
open RjArith

/-- `V_BITOP3_B32`, Wave32: truth table in `instruction_flags[7:0]`, `CLAMP` ignored.
DPP routing of A (`instruction_flags[63:32] ≠ 0`) is not translated yet.
The result is the output operand `d` (one VGPR); it is an integer result, so it has no
NaN freedom.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:381-441,471-479 @ e74d2436 -/
def rj_arith_v_bitop3_b32_w32 (flags instructionFlags : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (MirrorOut 32) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if instructionFlags >>> 32 != 0 then
    throw (.notTranslated "DPP routing (execute_dpp)")
  validate flags (instructionFlags &&& ~~~0x1ff)
  let d := if exec == 0 then d
    else Vgpr.mapExec exec d fun i => Int.bitop3 (instructionFlags.setWidth 8) a[i] b[i] c[i]
  return { vgprs := [.exact "d" .int #v[d]] }

/-- A successful BITOP3 result is the single integer operand `d` (one VGPR). -/
theorem rj_arith_v_bitop3_b32_w32_shape (flags instructionFlags : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) (m : MirrorOut 32)
    (h : rj_arith_v_bitop3_b32_w32 flags instructionFlags exec d a b c = .ok m) :
    ∃ d' : Vgpr 32, m.vgprs = [.exact "d" .int #v[d']] := by
  simp only [rj_arith_v_bitop3_b32_w32, validateSemantics, validate] at h
  repeat' split at h
  all_goals cases h
  all_goals exact ⟨_, rfl⟩

/-- BITOP3 results have no NaN freedom, so their allowed set is the representative alone
(`OutOperand.allowed_exact`). -/
theorem rj_arith_v_bitop3_b32_w32_exact (flags instructionFlags : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) (m : MirrorOut 32)
    (h : rj_arith_v_bitop3_b32_w32 flags instructionFlags exec d a b c = .ok m) :
    ∀ o ∈ m.vgprs, ∀ i e, o.free i e = false := by
  obtain ⟨d', hd⟩ := rj_arith_v_bitop3_b32_w32_shape flags instructionFlags exec d a b c m h
  simp [hd, OutOperand.exact, Freedom.exact]

end RjArith.Api
