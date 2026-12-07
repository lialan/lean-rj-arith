-- SPDX-License-Identifier: MIT
import RjArith.Core.Validation
import RjArith.Core.Wave
import RjArith.Int.Bitop3

namespace RjArith.Api
open RjArith

/-- `V_BITOP3_B32`, Wave32: truth table in `instruction_flags[7:0]`, `CLAMP` ignored.
DPP routing of A (`instruction_flags[63:32] ≠ 0`) is not translated yet.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:381-441,471-479 @ e74d2436 -/
def rj_arith_v_bitop3_b32_w32 (flags instructionFlags : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if instructionFlags >>> 32 != 0 then
    throw (.notTranslated "DPP routing (execute_dpp)")
  validate flags (instructionFlags &&& ~~~0x1ff)
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => Int.bitop3 (instructionFlags.setWidth 8) a[i] b[i] c[i]

end RjArith.Api
