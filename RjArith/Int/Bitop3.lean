-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide

/-!
BITOP3 per-lane kernel (truth-table bitwise function of three sources).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1230-1248 @ e74d2436
-/
namespace RjArith.Int

/-- Bit `i` of the result is `table[(a_i << 2) | (b_i << 1) | c_i]`.
Written as an OR of explicit minterms so that `bv_decide` can bit-blast it,
including for a symbolic `table`. -/
def bitop3 (table : BitVec 8) (a b c : BitVec 32) : BitVec 32 :=
  let t (k : Nat) (m : BitVec 32) : BitVec 32 := if table.getLsbD k then m else 0
  t 0 (~~~a &&& ~~~b &&& ~~~c) ||| t 1 (~~~a &&& ~~~b &&& c) |||
  t 2 (~~~a &&& b &&& ~~~c) ||| t 3 (~~~a &&& b &&& c) |||
  t 4 (a &&& ~~~b &&& ~~~c) ||| t 5 (a &&& ~~~b &&& c) |||
  t 6 (a &&& b &&& ~~~c) ||| t 7 (a &&& b &&& c)

/-- The usual source-selector tables. -/
theorem bitop3_selects (a b c : BitVec 32) :
    bitop3 0xf0 a b c = a ∧ bitop3 0xcc a b c = b ∧ bitop3 0xaa a b c = c := by
  simp only [bitop3]
  bv_decide

/-- A combine-style identity, proved for all 2^96 inputs. -/
theorem bitop3_xor3 (a b c : BitVec 32) : bitop3 0x96 a b c = a ^^^ b ^^^ c := by
  simp only [bitop3]
  bv_decide

/-- Swapping `b` and `c` swaps table bits 1<->2 and 5<->6, for every table
(2^8 * 2^96 cases). -/
theorem bitop3_swap_bc (t : BitVec 8) (a b c : BitVec 32) :
    bitop3 t a b c =
      bitop3 ((t &&& 0x99) ||| ((t &&& 0x22) <<< 1) ||| ((t &&& 0x44) >>> 1)) a c b := by
  simp only [bitop3]
  bv_decide

end RjArith.Int
