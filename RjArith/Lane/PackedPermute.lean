-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.NaN
import RjArith.Lane.Common

/-!
# Packed permutes (`V_PERM_PK16_B4_U4`, `V_PERM_PK16_B6_U4`, `V_PERM_PK16_B8_U4`)

Sixteen `bits`-wide elements (4, 6 or 8) selected from a packed table by sixteen 4-bit selectors
(`src/register/packed_permute.cpp`). Per lane, the table is B's words followed by A's words
(B4: B0 A0, B6: B0 B1 A0, B8: B0 B1 A0 A1; words and elements least significant first), the
selectors are C's two words (C0 low), and element `e` of the result (D, 2/3/4 words) is table
element `selector[e]`. Elements may straddle word boundaries; `16 * bits` is exactly the width of
both the table and D, so every selected element lies inside the table (upstream's extra zero
table word is never observable). Inactive lanes keep D; all sources are read before D is
written, so whole-VGPR aliases give the functional result.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:363-385 @ e74d2436
-/
namespace RjArith.Lane

/-- One lane of `permute<Bits, Lanes>` on the bit vectors of the table (`32 * w` bits, B's words
then A's, lowest first) and the selectors (C1:C0): element `e` of the result is the `bits`-wide
table element at index `selectors[4e+3:4e]`. Shift amounts are bit vectors, so `bv_decide`
handles symbolic selectors (`packedPermuteBits_b4_broadcast`).
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:44-65 @ e74d2436 -/
def packedPermuteBits (bits w : Nat) (table : BitVec (32 * w)) (selectors : BitVec 64) :
    BitVec (32 * w) :=
  (List.range 16).foldl (init := 0) fun acc e =>
    let sel : BitVec (32 * w) := (selectors.extractLsb' (4 * e) 4).setWidth (32 * w)
    let value := (table >>> (sel * BitVec.ofNat (32 * w) bits)) &&& ((1 <<< bits) - 1)
    acc ||| (value <<< (e * bits))

/-- `permute<Bits, Lanes>`: controls above bit 31 are `INVALID_FLAGS`, every low control is
unsupported, an empty EXEC keeps `d`; otherwise every active lane gets the `w` words of
`packedPermuteBits` of its table (`b`'s `rb` words then `a`'s `ra` words, `rb + ra = w`) and
selectors.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:14-67 @ e74d2436 -/
def packedPermute {n ra rb w : Nat} (bits : Nat) (flags mode : BitVec 64) (exec : BitVec n)
    (d : Vector (Vgpr n) w) (a : Vector (Vgpr n) ra) (b : Vector (Vgpr n) rb)
    (c : Vector (Vgpr n) 2) : Except RjError (Vector (Vgpr n) w) := do
  noDppValidate flags mode
  if exec == 0 then return d
  let lane (i : Fin n) : BitVec (32 * w) :=
    let table : BitVec (32 * w) := ((laneBits a i).setWidth (32 * w) <<< (32 * rb)) |||
      (laneBits b i).setWidth (32 * w)
    packedPermuteBits bits w table (laneBits c i)
  let results : Vector (BitVec (32 * w)) n := Vector.ofFn lane
  return Vector.ofFn fun r : Fin w =>
    Vgpr.mapExec exec d[r] fun i => results[i].extractLsb' (32 * r.val) 32

/-! ## Lemmas -/

/-- B8 with selectors `0, 1, ..., 15` is the identity on the 128-bit table. -/
theorem packedPermuteBits_b8_identity (table : BitVec 128) :
    packedPermuteBits 8 4 table 0xfedcba9876543210 = table := by
  simp only [packedPermuteBits, List.range, List.range.loop, List.foldl]
  bv_decide

/-- B4 with every selector equal to `k` broadcasts table element `k`, for every `k` and table. -/
theorem packedPermuteBits_b4_broadcast (table : BitVec 64) (k : BitVec 4) :
    packedPermuteBits 4 2 table (k.setWidth 64 * 0x1111111111111111) =
      ((table >>> (k.setWidth 64 * 4)) &&& 0xf) * 0x1111111111111111 := by
  simp only [packedPermuteBits, List.range, List.range.loop, List.foldl]
  bv_decide

end RjArith.Lane
