-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Lane.Common

/-!
# Screen partition (`V_SCREEN_PARTITION_4SE_B32`)

CDNA Wave64 screen-partition coverage (`src/register/screen_partition.cpp`): the low eight bits of
each source lane select a rectangle, and the result is its four-bit shader-engine coverage from
rocjitsu's inherited CDNA2 table (`screenPartitionTable`, copied verbatim; 256 four-bit entries,
eight per word, entry `s` in bits `[4(s mod 8) + 3 : 4(s mod 8)]` of word `s / 8`).
Compatibility resolves to Loose; Loose and best-effort use the table, the strict modes are
`UNSUPPORTED_SEMANTICS` (the model is not qualified for them). The output is an integer, so no
element is NaN-free in any mode.

The table is checked against the pinned source by `tools/tests/test_screen_partition_table.py`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:387-393 @ e74d2436
-/
namespace RjArith.Lane

/-- `screen_partition_table`, verbatim: eight four-bit coverage masks per word.
Upstream: emulation/rocjitsu/lib/arith/src/register/screen_partition.cpp:19-25 @ e74d2436 -/
def screenPartitionTable : Vector (BitVec 32) 32 := #v[
  0xfff5f731, 0xfffffff7, 0xffafe62f, 0xffffffbf, 0xf5ffc4fd, 0xfffffdff, 0xafff8fb9,
  0xffffefff, 0xfdc4ffff, 0xfffefff6, 0xb98fffff, 0xffdff99f, 0x31f7ffff, 0xfbfff9ff,
  0x2fe6ffff, 0x7fff6ff6, 0xfffffffb, 0xfffafb32, 0xffffff7f, 0xff5fd91f, 0xfffffeff,
  0xfaffc8fe, 0xffffdfff, 0x5fff4f76, 0xfffdfff9, 0xfec8ffff, 0xffeff66f, 0x764fffff,
  0xf7fff6ff, 0x32fbffff, 0xbfff9ff9, 0x1fd9ffff]

/-- One lane: the coverage of rectangle `x[7:0]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/screen_partition.cpp:60-61 @ e74d2436 -/
def screenPartitionWord (x : BitVec 32) : BitVec 32 :=
  let selector := x &&& 255
  (screenPartitionTable.getD (selector >>> 3).toNat 0 >>> ((selector &&& 7) * 4)) &&& 15

/-- `rj_arith_v_screen_partition_4se_b32_w64`: resolve Compatibility to Loose, validate `flags`
and all controls (none is supported), reject the strict modes with `UNSUPPORTED_SEMANTICS`, keep
`d` for an empty EXEC, then `screenPartitionWord` in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/screen_partition.cpp:30-69 @ e74d2436 -/
def screenPartition (flags mode exec : BitVec 64) (d a : Vgpr 64) : Except RjError (Vgpr 64) := do
  let flags := resolveCompatibility flags semLoose
  validate flags mode
  let semantics := flags &&& semanticsMask
  if semantics == semStrict || semantics == semStrictWithFpStatus then
    throw .unsupportedSemantics
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => screenPartitionWord a[i]

/-! ## Lemmas -/

/-- Coverage masks have four bits. -/
theorem screenPartitionWord_lt (x : BitVec 32) : screenPartitionWord x &&& ~~~15 = 0 := by
  unfold screenPartitionWord
  generalize screenPartitionTable.getD _ 0 = w
  bv_decide

/-- Only the low eight source bits matter. -/
theorem screenPartitionWord_low (x : BitVec 32) :
    screenPartitionWord x = screenPartitionWord (x &&& 255) := by
  simp only [screenPartitionWord, BitVec.and_assoc, BitVec.and_self]

end RjArith.Lane
