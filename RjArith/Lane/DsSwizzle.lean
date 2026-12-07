-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Lane.Common

/-!
# DS swizzle (`DS_SWIZZLE_B32`)

Register-only lane swizzles within each 32-lane row (`src/register/ds_swizzle.cpp`). The 16-bit
`offset` selects the mode: bit-mask (`offset < 0x8000`: and/or/xor masks on the lane index),
quad permutation (`< 0xc000`), masked rotate (`< 0xe000`, wrapping within the row) or FFT
(bit-reversed lane index). An inactive source supplies zero, inactive destinations are kept, and
every source is read before any write.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:121-132 @ e74d2436
-/
namespace RjArith.Lane

/-- The source lane of `lane` for a swizzle `offset`, in upstream's unsigned arithmetic; the
result keeps bit 5 of the lane (the 32-lane row) and takes the mode's five-bit row index.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_swizzle.cpp:217-239 @ e74d2436 -/
def swizzleSource (offset : BitVec 16) (lane : BitVec 32) : BitVec 32 :=
  let off : BitVec 32 := offset.setWidth 32
  let mask := off &&& 31
  let maskBits : BitVec 32 := (mask &&& 1) + ((mask >>> 1) &&& 1) + ((mask >>> 2) &&& 1) +
    ((mask >>> 3) &&& 1) + ((mask >>> 4) &&& 1)
  let source :=
    if off ≥ 0xe000 then
      let reversed := ((lane &&& 1) <<< 4) ||| ((lane &&& 2) <<< 2) ||| (lane &&& 4) |||
        ((lane &&& 8) >>> 2) ||| ((lane &&& 16) >>> 4)
      (reversed >>> maskBits) ||| (lane &&& mask)
    else if off ≥ 0xc000 then
      let r := (off >>> 5) &&& 31
      let rotate := if off &&& 1024 != 0 then 0 - r else r
      (lane &&& mask) ||| ((lane + rotate) &&& ~~~mask)
    else if off &&& 0x8000 != 0 then
      (lane &&& ~~~3) ||| ((off >>> ((lane &&& 3) * 2)) &&& 3)
    else ((lane &&& mask) ||| ((off >>> 5) &&& 31)) ^^^ ((off >>> 10) &&& 31)
  (lane &&& 32) ||| (source &&& 31)

/-- `swizzle<Lanes>`: controls above bit 31 are `INVALID_FLAGS`, every low control is
unsupported, an empty EXEC keeps `d`; otherwise every active lane reads A at its
`swizzleSource` when that lane is active, else zero.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_swizzle.cpp:192-248 @ e74d2436 -/
def dsSwizzle {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a : Vgpr n)
    (offset : BitVec 16) : Except RjError (Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i =>
    let s := (swizzleSource offset (BitVec.ofNat 32 i.val)).toNat
    if exec.getLsbD s then a.lane s else 0

/-! ## Routing facts -/

/-- Every swizzle reads within the lane's 32-lane row, for every offset. -/
theorem swizzleSource_row (offset : BitVec 16) (lane : BitVec 32) (hl : lane < 64) :
    swizzleSource offset lane >>> 5 = lane >>> 5 := by
  unfold swizzleSource
  bv_decide

/-- Quad mode (`0x8000 ≤ offset < 0xc000`): lane `4q + k` reads lane `4q + offset[2k+1:2k]`. -/
theorem swizzleSource_quad (offset : BitVec 16) (lane : BitVec 32) (hl : lane < 64)
    (h1 : 0x8000 ≤ offset) (h2 : offset < 0xc000) :
    swizzleSource offset lane =
      (lane &&& ~~~3) ||| ((offset.setWidth 32 >>> ((lane &&& 3) * 2)) &&& 3) := by
  unfold swizzleSource
  bv_decide

/-- Bit-mask mode with and-mask 31 and or-mask 0 is the xor-mask butterfly
`lane xor offset[14:10]` within the row. -/
theorem swizzleSource_xor (x : BitVec 5) (lane : BitVec 32) (hl : lane < 64) :
    swizzleSource ((x.setWidth 16 <<< 10) ||| 31) lane = lane ^^^ (x.setWidth 32) := by
  unfold swizzleSource
  bv_decide

end RjArith.Lane
