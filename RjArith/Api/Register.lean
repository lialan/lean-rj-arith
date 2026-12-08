-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Lane.Common
import RjArith.Lane.Move
import RjArith.Lane.Cndmask
import RjArith.Lane.Swap
import RjArith.Lane.LaneTransfer
import RjArith.Lane.Permlane
import RjArith.Lane.DsPermute
import RjArith.Lane.DsSwizzle
import RjArith.Lane.RelativeMove
import RjArith.Lane.PackedPermute
import RjArith.Lane.PairMove
import RjArith.Lane.ScreenPartition

/-!
Entry-point mirrors of the register family (`rj_arith_register.h`, `src/register/*.cpp`): moves,
conditional selection, swaps, lane permutations, DS permutes and swizzles, relative moves, lane
transfers, packed permutes, pair moves and the screen partition.

Every output is raw integer data, so every result is exact (no NaN freedom in any mode). Most
entries resolve Compatibility to strict and validate the semantics first
(`resolveAndValidate f.flags semStrict`); the exceptions follow upstream: the in-place CNDMASK,
the pair moves and PERMLANE_IDX_GEN resolve inside the kernel and validate with `validate`, and
the screen partition resolves to Loose and rejects the strict modes.

Register-file operands of the relative moves and swaps are read as the prefix the reference
accesses (`Lane.relMoveExtents`, `Register.swapRelExtents`), never as whole `d_count`/`a_count`
files.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:17-393 @ e74d2436
-/
namespace RjArith.Api
open RjArith

/-! ## Moves -/

/-- `V_MOV_B32`, Wave32: DPP routes A, ABS_A/NEG_A on bit 31.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:16-75 @ e74d2436 -/
def rj_arith_v_mov_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.vMovB32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_MOV_B32`, Wave64: two Wave32 halves after validating all controls.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:171-180 @ e74d2436 -/
def rj_arith_v_mov_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.moveWave64 false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64)

/-- `V_MOV_B16`, Wave32: HIGH_A/HIGH_D halves, ABS_A/NEG_A on bit 15, OMOD/CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:77-130 @ e74d2436 -/
def rj_arith_v_mov_b16_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.vMovB16 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_MOV_B16`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/move.cpp:182-191 @ e74d2436 -/
def rj_arith_v_mov_b16_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.moveWave64 true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64)

/-! ## Swaps -/

/-- `V_SWAP_B16`, Wave32: exchange the HIGH_D half of D with the HIGH_A half of A.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:181-190 @ e74d2436 -/
def rj_arith_v_swap_b16_w32 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapHalf flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_SWAP_B16`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:192-201 @ e74d2436 -/
def rj_arith_v_swap_b16_w64 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapHalf flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)

/-- `V_SWAP_B32`, Wave32: exchange D and A in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:159-168 @ e74d2436 -/
def rj_arith_v_swap_b32_w32 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swap flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_SWAP_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:170-179 @ e74d2436 -/
def rj_arith_v_swap_b32_w64 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swap flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)

/-- `V_PERMLANE16_SWAP_B32`, Wave32: exchange A's row 0 with D's row 1.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:229-238 @ e74d2436 -/
def rj_arith_v_permlane16_swap_b32_w32 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapRows 16 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_PERMLANE16_SWAP_B32`, Wave64: rows 0/1 and 2/3.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:240-249 @ e74d2436 -/
def rj_arith_v_permlane16_swap_b32_w64 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapRows 16 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)

/-- `V_PERMLANE32_SWAP_B32`, Wave32: a no-op after validation (no row pair).
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:251-260 @ e74d2436 -/
def rj_arith_v_permlane32_swap_b32_w32 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapRows 32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)

/-- `V_PERMLANE32_SWAP_B32`, Wave64: exchange A's lanes 0..31 with D's lanes 32..63.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:262-271 @ e74d2436 -/
def rj_arith_v_permlane32_swap_b32_w64 : Mirror := fun f => (fun r => Lane.outSwap r.1 r.2) <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.swapRows 32 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)

/-! ### Aliased swaps: D and A the same VGPR

The swaps whose shared VGPR is neither separate-storage output, as typed calls on the one VGPR
`r` that the C caller passes as both `d[0]` and `a[0]` (for example `v_swap_b16 v1.l, v1.h`,
`v_permlane16_swap v1, v1`): the entry prologue, then `Lane.SwapAlias.swapHalfShared` or
`Lane.SwapAlias.swapRowsShared`. `.ok r'` is rc 0 with `r'` the final contents of the VGPR; an
error is its rc (`RjError.code?`) with the VGPR unchanged. The alias rules relating them to the
separate-storage mirrors are `SwapAlias.*_aliased_rule` below. Frame mirrors cannot express the
call (a frame holds D and A as separate operands), so these are not registered; `lake exe
check_alias_rules` checks them against upstream's aliased calls (`oracle/alias/alias_check.py`). -/

namespace SwapAlias

/-- `rj_arith_v_swap_b16_w32` with D and A the same VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:181-190 @ e74d2436 -/
def rj_arith_v_swap_b16_w32_aliased (flags inst : BitVec 64) (exec : BitVec 32) (r : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  Lane.SwapAlias.swapHalfShared (← resolveAndValidate flags semStrict) inst exec r

/-- `rj_arith_v_swap_b16_w64` with D and A the same VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:192-201 @ e74d2436 -/
def rj_arith_v_swap_b16_w64_aliased (flags inst : BitVec 64) (exec : BitVec 64) (r : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  Lane.SwapAlias.swapHalfShared (← resolveAndValidate flags semStrict) inst exec r

/-- `rj_arith_v_permlane16_swap_b32_w32` with D and A the same VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:229-238 @ e74d2436 -/
def rj_arith_v_permlane16_swap_b32_w32_aliased (flags inst : BitVec 64) (exec : BitVec 32)
    (r : Vgpr 32) : Except RjError (Vgpr 32) := do
  Lane.SwapAlias.swapRowsShared 16 (← resolveAndValidate flags semStrict) inst exec r

/-- `rj_arith_v_permlane16_swap_b32_w64` with D and A the same VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:240-249 @ e74d2436 -/
def rj_arith_v_permlane16_swap_b32_w64_aliased (flags inst : BitVec 64) (exec : BitVec 64)
    (r : Vgpr 64) : Except RjError (Vgpr 64) := do
  Lane.SwapAlias.swapRowsShared 16 (← resolveAndValidate flags semStrict) inst exec r

/-- `rj_arith_v_permlane32_swap_b32_w64` with D and A the same VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:262-271 @ e74d2436 -/
def rj_arith_v_permlane32_swap_b32_w64_aliased (flags inst : BitVec 64) (exec : BitVec 64)
    (r : Vgpr 64) : Except RjError (Vgpr 64) := do
  Lane.SwapAlias.swapRowsShared 32 (← resolveAndValidate flags semStrict) inst exec r

end SwapAlias

namespace Register

/-- The register-file prefixes (`d`, `a`) `V_SWAPREL_B32` accesses: through both indices when
they are in range and EXEC is not empty, else none.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:65-72 @ e74d2436 -/
def swapRelExtents {n : Nat} (exec : BitVec n) (dCount aCount dBase aBase m0 : BitVec 32) :
    Nat × Nat :=
  match Lane.swapRelIndices dCount aCount dBase aBase m0 with
  | some (dst, src) => if exec == 0 then (0, 0) else (dst + 1, src + 1)
  | none => (0, 0)

/-- The frame adapter of `V_SWAPREL_B32` for a wave of `n` lanes: read the scalar operands, then
the accessed prefixes of both register files (`swapRelExtents`).
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:203-227 @ e74d2436 -/
def swapRel (n : Nat) : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  let exec ← f.exec n
  let dCount ← f.word "d_count" 32
  let aCount ← f.word "a_count" 32
  let dBase ← f.word "d_base" 32
  let aBase ← f.word "a_base" 32
  let m0 ← f.word "m0" 32
  let extents := swapRelExtents exec dCount aCount dBase aBase m0
  let d ← f.vgprs "d" n extents.1
  let a ← f.vgprs "a" n extents.2
  (fun r => Lane.outSwapRegs r.1 r.2) <$>
    Lane.swapRelative flags (← f.instructionFlags) exec dCount aCount dBase aBase m0 d a

/-- The frame adapter of the relative moves for a wave of `n` lanes and the wave's `V_MOV_B32`
(`mov`, given the resolved `flags`): read the scalar operands, then the accessed prefixes of both
register files (`Lane.relMoveExtents`).
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:17-149 @ e74d2436 -/
def relMove (n : Nat) (form : Lane.RelMoveForm)
    (mov : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Except RjError (Vgpr n)) :
    Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  let exec ← f.exec n
  let dCount ← f.word "d_count" 32
  let aCount ← f.word "a_count" 32
  let dBase ← f.word "d_base" 32
  let aBase ← f.word "a_base" 32
  let offsets := form.offsets (← f.word "m0" 32)
  let extents := Lane.relMoveExtents exec dCount aCount dBase aBase offsets.1 offsets.2
  let d ← f.vgprs "d" n extents.1
  let a ← f.vgprs "a" n extents.2
  Lane.outRegs "d" <$> Lane.relativeMove (mov flags) (← f.instructionFlags) exec dCount aCount
    dBase aBase offsets.1 offsets.2 d a

end Register

/-- `V_SWAPREL_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:203-214 @ e74d2436 -/
def rj_arith_v_swaprel_b32_w32 : Mirror := Register.swapRel 32

/-- `V_SWAPREL_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:216-227 @ e74d2436 -/
def rj_arith_v_swaprel_b32_w64 : Mirror := Register.swapRel 64

/-! ## Relative moves -/

/-- `V_MOVRELS_B32`, Wave32: source index offset by M0.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:47-58 @ e74d2436 -/
def rj_arith_v_movrels_b32_w32 : Mirror := Register.relMove 32 .rels Lane.vMovB32

/-- `V_MOVRELD_B32`, Wave32: destination index offset by M0.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:60-71 @ e74d2436 -/
def rj_arith_v_movreld_b32_w32 : Mirror := Register.relMove 32 .reld Lane.vMovB32

/-- `V_MOVRELSD_B32`, Wave32: both indices offset by M0.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:73-84 @ e74d2436 -/
def rj_arith_v_movrelsd_b32_w32 : Mirror := Register.relMove 32 .relsd Lane.vMovB32

/-- `V_MOVRELSD_2_B32`, Wave32: source offset `M0[9:0]`, destination offset `M0[25:16]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:86-97 @ e74d2436 -/
def rj_arith_v_movrelsd_2_b32_w32 : Mirror := Register.relMove 32 .relsd2 Lane.vMovB32

/-- `V_MOVRELS_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:99-110 @ e74d2436 -/
def rj_arith_v_movrels_b32_w64 : Mirror := Register.relMove 64 .rels (Lane.moveWave64 false)

/-- `V_MOVRELD_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:112-123 @ e74d2436 -/
def rj_arith_v_movreld_b32_w64 : Mirror := Register.relMove 64 .reld (Lane.moveWave64 false)

/-- `V_MOVRELSD_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:125-136 @ e74d2436 -/
def rj_arith_v_movrelsd_b32_w64 : Mirror := Register.relMove 64 .relsd (Lane.moveWave64 false)

/-- `V_MOVRELSD_2_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:138-149 @ e74d2436 -/
def rj_arith_v_movrelsd_2_b32_w64 : Mirror := Register.relMove 64 .relsd2 (Lane.moveWave64 false)

/-! ## Lane permutations -/

/-- `V_PERMLANE64_B32`, Wave32: a no-op that validates its controls; `d` is unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:295-307 @ e74d2436 -/
def rj_arith_v_permlane64_b32_w32 : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlane64Wave32 flags (← f.instructionFlags)
  Lane.out1 "d" <$> f.vgpr "d" 32

/-- `V_PERMLANE64_B32`, Wave64: lane `l` reads A's lane `l xor 32`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:309-343 @ e74d2436 -/
def rj_arith_v_permlane64_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlane64 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)

/-- `V_PERMLANE16_B32`, Wave32: selectors from the nibbles of `lo`/`hi`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:187-200 @ e74d2436 -/
def rj_arith_v_permlane16_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let a ← f.vgpr "a" 32
  Lane.permlaneWave32 false false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) a a
    (← f.word "lo" 32) (← f.word "hi" 32)

/-- `V_PERMLANEX16_B32`, Wave32: as PERMLANE16, reading the other row.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:202-215 @ e74d2436 -/
def rj_arith_v_permlanex16_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let a ← f.vgpr "a" 32
  Lane.permlaneWave32 true false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) a a
    (← f.word "lo" 32) (← f.word "hi" 32)

/-- `V_PERMLANE16_VAR_B32`, Wave32: selectors from B.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:217-230 @ e74d2436 -/
def rj_arith_v_permlane16_var_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlaneWave32 false true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.vgpr "b" 32) 0 0

/-- `V_PERMLANEX16_VAR_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:232-245 @ e74d2436 -/
def rj_arith_v_permlanex16_var_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlaneWave32 true true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.vgpr "b" 32) 0 0

/-- `V_PERMLANE16_B32`, Wave64: two 32-lane halves.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:247-257 @ e74d2436 -/
def rj_arith_v_permlane16_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let a ← f.vgpr "a" 64
  Lane.permlaneWave64 false false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) a a
    (← f.word "lo" 32) (← f.word "hi" 32)

/-- `V_PERMLANE16_VAR_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:259-269 @ e74d2436 -/
def rj_arith_v_permlane16_var_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlaneWave64 false true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.vgpr "b" 64) 0 0

/-- `V_PERMLANEX16_B32`, Wave64: rows 0/1 and 2/3 exchange independently.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:271-281 @ e74d2436 -/
def rj_arith_v_permlanex16_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let a ← f.vgpr "a" 64
  Lane.permlaneWave64 true false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) a a
    (← f.word "lo" 32) (← f.word "hi" 32)

/-- `V_PERMLANEX16_VAR_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:283-293 @ e74d2436 -/
def rj_arith_v_permlanex16_var_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.permlaneWave64 true true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.vgpr "b" 64) 0 0

/-- `V_PERMLANE_BCAST_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:345-356 @ e74d2436 -/
def rj_arith_v_permlane_bcast_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .bcast flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_BCAST_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:358-369 @ e74d2436 -/
def rj_arith_v_permlane_bcast_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .bcast flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_UP_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:371-381 @ e74d2436 -/
def rj_arith_v_permlane_up_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .up flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_UP_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:383-393 @ e74d2436 -/
def rj_arith_v_permlane_up_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .up flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_DOWN_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:395-405 @ e74d2436 -/
def rj_arith_v_permlane_down_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .down flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_DOWN_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:407-417 @ e74d2436 -/
def rj_arith_v_permlane_down_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .down flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_XOR_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:419-429 @ e74d2436 -/
def rj_arith_v_permlane_xor_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .xor flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_XOR_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:431-441 @ e74d2436 -/
def rj_arith_v_permlane_xor_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.groupPermutation .xor flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.word "selector" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_IDX_GEN_B32`, Wave32: the kernel resolves Compatibility and validates `controls`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:443-448 @ e74d2436 -/
def rj_arith_v_permlane_idx_gen_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  Lane.indexGeneration f.flags (← f.word "controls" 64) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.word "group_width" 32)

/-- `V_PERMLANE_IDX_GEN_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:450-455 @ e74d2436 -/
def rj_arith_v_permlane_idx_gen_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  Lane.indexGeneration f.flags (← f.word "controls" 64) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.word "group_width" 32)

/-! ## DS permutes and swizzles -/

/-- `DS_PERMUTE_B32`, Wave32: scatter by address bits `[6:2]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:76-86 @ e74d2436 -/
def rj_arith_ds_permute_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute false false 32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "addr" 32) (← f.vgpr "data" 32) (← f.word "offset" 16)

/-- `DS_PERMUTE_B32`, RDNA3 Wave64: each 32-lane half independently.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:88-98 @ e74d2436 -/
def rj_arith_ds_permute_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute false false 32 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "addr" 64) (← f.vgpr "data" 64) (← f.word "offset" 16)

/-- `DS_PERMUTE_B32`, RDNA4 Wave64: across all 64 lanes (address bits `[7:2]`).
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:100-111 @ e74d2436 -/
def rj_arith_ds_permute_b32_w64_gfx12 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute false false 64 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "addr" 64) (← f.vgpr "data" 64) (← f.word "offset" 16)

/-- `DS_BPERMUTE_B32`, Wave32: gather by address bits `[6:2]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:113-123 @ e74d2436 -/
def rj_arith_ds_bpermute_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute true false 32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "addr" 32) (← f.vgpr "data" 32) (← f.word "offset" 16)

/-- `DS_BPERMUTE_B32`, RDNA3 Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:125-135 @ e74d2436 -/
def rj_arith_ds_bpermute_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute true false 32 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "addr" 64) (← f.vgpr "data" 64) (← f.word "offset" 16)

/-- `DS_BPERMUTE_B32`, RDNA4 Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:137-148 @ e74d2436 -/
def rj_arith_ds_bpermute_b32_w64_gfx12 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute true false 64 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "addr" 64) (← f.vgpr "data" 64) (← f.word "offset" 16)

/-- `DS_BPERMUTE_FI_B32`, Wave32: reads inactive sources too.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:150-160 @ e74d2436 -/
def rj_arith_ds_bpermute_fi_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute true true 32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "addr" 32) (← f.vgpr "data" 32) (← f.word "offset" 16)

/-- `DS_BPERMUTE_FI_B32`, Wave64: across all 64 lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_permute.cpp:162-172 @ e74d2436 -/
def rj_arith_ds_bpermute_fi_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsPermute true true 64 flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "addr" 64) (← f.vgpr "data" 64) (← f.word "offset" 16)

/-- `DS_SWIZZLE_B32`, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_swizzle.cpp:80-89 @ e74d2436 -/
def rj_arith_ds_swizzle_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsSwizzle flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.word "offset" 16)

/-- `DS_SWIZZLE_B32`, Wave64: each 32-lane row independently.
Upstream: emulation/rocjitsu/lib/arith/src/register/ds_swizzle.cpp:91-100 @ e74d2436 -/
def rj_arith_ds_swizzle_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.dsSwizzle flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.word "offset" 16)

/-! ## Lane transfers -/

/-- `V_READFIRSTLANE_B32`, Wave32: the scalar `d` from the first active lane (lane 0 for an
empty EXEC).
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:28-42 @ e74d2436 -/
def rj_arith_v_readfirstlane_b32_w32 : Mirror := fun f => Lane.outWord 32 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.readFirstLane flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "a" 32)

/-- `V_READFIRSTLANE_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:74-88 @ e74d2436 -/
def rj_arith_v_readfirstlane_b32_w64 : Mirror := fun f => Lane.outWord 64 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.readFirstLane flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "a" 64)

/-- `V_READLANE_B32`, Wave32: the scalar `d` from lane `lane mod 32` (EXEC is not an input).
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:44-57 @ e74d2436 -/
def rj_arith_v_readlane_b32_w32 : Mirror := fun f => Lane.outWord 32 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.readLane flags (← f.instructionFlags) (← f.vgpr "a" 32) (← f.word "lane" 32)

/-- `V_READLANE_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:90-103 @ e74d2436 -/
def rj_arith_v_readlane_b32_w64 : Mirror := fun f => Lane.outWord 64 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.readLane flags (← f.instructionFlags) (← f.vgpr "a" 64) (← f.word "lane" 32)

/-- `V_WRITELANE_B32`, Wave32: the scalar `a` into lane `lane mod 32` of D.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:59-72 @ e74d2436 -/
def rj_arith_v_writelane_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.writeLane flags (← f.instructionFlags) (← f.vgpr "d" 32) (← f.word "a" 32)
    (← f.word "lane" 32)

/-- `V_WRITELANE_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:105-118 @ e74d2436 -/
def rj_arith_v_writelane_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.writeLane flags (← f.instructionFlags) (← f.vgpr "d" 64) (← f.word "a" 32)
    (← f.word "lane" 32)

/-! ## Conditional selection -/

/-- `V_CNDMASK_B32`, Wave32: B where the condition bit is set, else A.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:161-171 @ e74d2436 -/
def rj_arith_v_cndmask_b32_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.cndmask false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.word "condition" 32)

/-- `V_CNDMASK_B16`, Wave32: half selection, the other destination half kept.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:173-183 @ e74d2436 -/
def rj_arith_v_cndmask_b16_w32 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.cndmask true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
    (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.word "condition" 32)

/-- `V_CNDMASK_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:185-195 @ e74d2436 -/
def rj_arith_v_cndmask_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.cndmaskWave64 false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.word "condition" 64)

/-- `V_CNDMASK_B16`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:197-207 @ e74d2436 -/
def rj_arith_v_cndmask_b16_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.cndmaskWave64 true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.word "condition" 64)

/-- `rj_arith_v_cndmask_b32_inplace_ones_w32`: the in-place element array `d` (32 words, input
and output) with the words `lanes` selects set to all ones.
Upstream: emulation/rocjitsu/lib/arith/src/register/cndmask.cpp:132-159 @ e74d2436 -/
def rj_arith_v_cndmask_b32_inplace_ones_w32 : Mirror := fun f => Lane.outElems "d" <$> do
  Lane.cndmaskInplaceOnes f.flags (← f.word "lanes" 32) (← f.elems "d" 32 32)

/-! ## Pair moves, packed permutes, screen partition -/

/-- `V_MOV_B64`, Wave32: both words of A.
Upstream: emulation/rocjitsu/lib/arith/src/register/pair_move.cpp:53-57 @ e74d2436 -/
def rj_arith_v_mov_b64_w32 : Mirror := fun f => Lane.outRegs "d" <$> do
  let a ← f.vgprs "a" 32 2
  Lane.pairMove false f.flags (← f.word "mode" 64) (← f.exec 32) (← f.vgprs "d" 32 2) a a

/-- `V_PK_MOV_B32`, Wave32: D0 from A, D1 from B, words chosen by PK_LO_A_HIGH/PK_LO_B_HIGH.
Upstream: emulation/rocjitsu/lib/arith/src/register/pair_move.cpp:59-63 @ e74d2436 -/
def rj_arith_v_pk_mov_b32_w32 : Mirror := fun f => Lane.outRegs "d" <$> do
  Lane.pairMove true f.flags (← f.word "mode" 64) (← f.exec 32) (← f.vgprs "d" 32 2)
    (← f.vgprs "a" 32 2) (← f.vgprs "b" 32 2)

/-- `V_MOV_B64`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/pair_move.cpp:65-69 @ e74d2436 -/
def rj_arith_v_mov_b64_w64 : Mirror := fun f => Lane.outRegs "d" <$> do
  let a ← f.vgprs "a" 64 2
  Lane.pairMove false f.flags (← f.word "mode" 64) (← f.exec 64) (← f.vgprs "d" 64 2) a a

/-- `V_PK_MOV_B32`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/pair_move.cpp:71-75 @ e74d2436 -/
def rj_arith_v_pk_mov_b32_w64 : Mirror := fun f => Lane.outRegs "d" <$> do
  Lane.pairMove true f.flags (← f.word "mode" 64) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgprs "a" 64 2) (← f.vgprs "b" 64 2)

/-- `V_PERM_PK16_B4_U4`, Wave32: table B0 A0, D two words.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:70-79 @ e74d2436 -/
def rj_arith_v_perm_pk16_b4_u4_w32 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 4 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
    (← f.vgprs "a" 32 1) (← f.vgprs "b" 32 1) (← f.vgprs "c" 32 2)

/-- `V_PERM_PK16_B4_U4`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:81-90 @ e74d2436 -/
def rj_arith_v_perm_pk16_b4_u4_w64 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 4 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgprs "a" 64 1) (← f.vgprs "b" 64 1) (← f.vgprs "c" 64 2)

/-- `V_PERM_PK16_B6_U4`, Wave32: table B0 B1 A0, D three words.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:92-101 @ e74d2436 -/
def rj_arith_v_perm_pk16_b6_u4_w32 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 6 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 3)
    (← f.vgprs "a" 32 1) (← f.vgprs "b" 32 2) (← f.vgprs "c" 32 2)

/-- `V_PERM_PK16_B6_U4`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:103-112 @ e74d2436 -/
def rj_arith_v_perm_pk16_b6_u4_w64 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 6 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 3)
    (← f.vgprs "a" 64 1) (← f.vgprs "b" 64 2) (← f.vgprs "c" 64 2)

/-- `V_PERM_PK16_B8_U4`, Wave32: table B0 B1 A0 A1, D four words.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:114-123 @ e74d2436 -/
def rj_arith_v_perm_pk16_b8_u4_w32 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 8 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 4)
    (← f.vgprs "a" 32 2) (← f.vgprs "b" 32 2) (← f.vgprs "c" 32 2)

/-- `V_PERM_PK16_B8_U4`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/register/packed_permute.cpp:125-134 @ e74d2436 -/
def rj_arith_v_perm_pk16_b8_u4_w64 : Mirror := fun f => Lane.outRegs "d" <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Lane.packedPermute 8 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 4)
    (← f.vgprs "a" 64 2) (← f.vgprs "b" 64 2) (← f.vgprs "c" 64 2)

/-- `V_SCREEN_PARTITION_4SE_B32`, Wave64: Compatibility resolves to Loose; the strict modes are
`UNSUPPORTED_SEMANTICS`; the integer output is exact in every mode.
Upstream: emulation/rocjitsu/lib/arith/src/register/screen_partition.cpp:29-69 @ e74d2436 -/
def rj_arith_v_screen_partition_4se_b32_w64 : Mirror := fun f => Lane.out1 "d" <$> do
  Lane.screenPartition f.flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
    (← f.vgpr "a" 64)

namespace Register

/-- The register-family registry: every translated `rj_arith_register.h` entry point.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:17-393 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_mov_b32_w32, rj_arith_v_mov_b32_w64, rj_arith_v_mov_b16_w32,
    rj_arith_v_mov_b16_w64, rj_arith_v_swap_b16_w32, rj_arith_v_swap_b16_w64,
    rj_arith_v_swap_b32_w32, rj_arith_v_swap_b32_w64, rj_arith_v_permlane64_b32_w32,
    rj_arith_v_permlane64_b32_w64, rj_arith_ds_permute_b32_w32, rj_arith_ds_permute_b32_w64,
    rj_arith_ds_permute_b32_w64_gfx12, rj_arith_ds_bpermute_b32_w32, rj_arith_ds_bpermute_b32_w64,
    rj_arith_ds_bpermute_b32_w64_gfx12, rj_arith_ds_bpermute_fi_b32_w32,
    rj_arith_ds_bpermute_fi_b32_w64, rj_arith_ds_swizzle_b32_w32, rj_arith_ds_swizzle_b32_w64,
    rj_arith_v_permlane16_b32_w32, rj_arith_v_permlanex16_b32_w32,
    rj_arith_v_permlane16_var_b32_w32, rj_arith_v_permlanex16_var_b32_w32,
    rj_arith_v_permlane16_b32_w64, rj_arith_v_permlane16_var_b32_w64,
    rj_arith_v_permlanex16_b32_w64, rj_arith_v_permlanex16_var_b32_w64,
    rj_arith_v_movrels_b32_w32, rj_arith_v_movrels_b32_w64, rj_arith_v_movreld_b32_w32,
    rj_arith_v_movreld_b32_w64, rj_arith_v_movrelsd_b32_w32, rj_arith_v_movrelsd_b32_w64,
    rj_arith_v_movrelsd_2_b32_w32, rj_arith_v_movrelsd_2_b32_w64, rj_arith_v_swaprel_b32_w32,
    rj_arith_v_swaprel_b32_w64, rj_arith_v_readfirstlane_b32_w32, rj_arith_v_readlane_b32_w32,
    rj_arith_v_writelane_b32_w32, rj_arith_v_readfirstlane_b32_w64, rj_arith_v_readlane_b32_w64,
    rj_arith_v_writelane_b32_w64, rj_arith_v_cndmask_b32_w32, rj_arith_v_cndmask_b16_w32,
    rj_arith_v_cndmask_b32_w64, rj_arith_v_cndmask_b32_inplace_ones_w32,
    rj_arith_v_cndmask_b16_w64, rj_arith_v_mov_b64_w32, rj_arith_v_pk_mov_b32_w32,
    rj_arith_v_mov_b64_w64, rj_arith_v_pk_mov_b32_w64, rj_arith_v_permlane_idx_gen_b32_w32,
    rj_arith_v_permlane_idx_gen_b32_w64, rj_arith_v_permlane16_swap_b32_w32,
    rj_arith_v_permlane16_swap_b32_w64, rj_arith_v_permlane32_swap_b32_w32,
    rj_arith_v_permlane32_swap_b32_w64, rj_arith_v_permlane_bcast_b32_w32,
    rj_arith_v_permlane_bcast_b32_w64, rj_arith_v_permlane_up_b32_w32,
    rj_arith_v_permlane_up_b32_w64, rj_arith_v_permlane_down_b32_w32,
    rj_arith_v_permlane_down_b32_w64, rj_arith_v_permlane_xor_b32_w32,
    rj_arith_v_permlane_xor_b32_w64, rj_arith_v_perm_pk16_b4_u4_w32,
    rj_arith_v_perm_pk16_b4_u4_w64, rj_arith_v_perm_pk16_b6_u4_w32,
    rj_arith_v_perm_pk16_b6_u4_w64, rj_arith_v_perm_pk16_b8_u4_w32,
    rj_arith_v_perm_pk16_b8_u4_w64, rj_arith_v_screen_partition_4se_b32_w64]

end Register

/-! ## Mirror equations

On complete frames every mirror is its entry prologue followed by its typed kernel, proved by
`frame_simp`. The relative moves and swaps read register-file prefixes whose length depends on
the scalar operands, so their equations take frames with exactly those prefixes (`he`). -/

namespace Register

/-- The operands of a complete relative-move or relative-swap frame: register-file views `d`
and `a` and the scalar operands.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:193-239 @ e74d2436 -/
def relOperands {n rd ra : Nat} (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra)
    (dCount aCount dBase aBase m0 : BitVec 32) : List (String × Operand) :=
  [("d", .ofVgprs d), ("a", .ofVgprs a), ("d_count", .ofWord dCount), ("a_count", .ofWord aCount),
   ("d_base", .ofWord dBase), ("a_base", .ofWord aBase), ("m0", .ofWord m0)]

theorem relMove_eq {n rd ra : Nat} (form : Lane.RelMoveForm)
    (mov : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Except RjError (Vgpr n))
    (flags inst : BitVec 64) (exec : BitVec n) (dCount aCount dBase aBase m0 : BitVec 32)
    (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase (form.offsets m0).1
      (form.offsets m0).2 = (rd, ra)) :
    relMove n form mov
      (.complete flags (some inst) (some exec.toNat) (relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (mov flags) inst exec dCount aCount dBase aBase (form.offsets m0).1
          (form.offsets m0).2 d a) := by
  have hd : rd = (Lane.relMoveExtents exec dCount aCount dBase aBase (form.offsets m0).1
      (form.offsets m0).2).1 := by rw [he]
  have ha : ra = (Lane.relMoveExtents exec dCount aCount dBase aBase (form.offsets m0).1
      (form.offsets m0).2).2 := by rw [he]
  subst hd ha
  frame_simp [relMove, relOperands]

theorem swapRel_eq {n rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra)
    (he : swapRelExtents exec dCount aCount dBase aBase m0 = (rd, ra)) :
    swapRel n
      (.complete flags (some inst) (some exec.toNat) (relOperands d a dCount aCount dBase aBase m0)) =
      (fun r => Lane.outSwapRegs r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRelative flags inst exec dCount aCount dBase aBase m0 d a) := by
  have hd : rd = (swapRelExtents exec dCount aCount dBase aBase m0).1 := by rw [he]
  have ha : ra = (swapRelExtents exec dCount aCount dBase aBase m0).2 := by rw [he]
  subst hd ha
  frame_simp [swapRel, relOperands]

end Register

theorem rj_arith_v_mov_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_mov_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.vMovB32 flags inst exec d a) := by
  frame_simp [rj_arith_v_mov_b32_w32]

theorem rj_arith_v_mov_b16_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_mov_b16_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.vMovB16 flags inst exec d a) := by
  frame_simp [rj_arith_v_mov_b16_w32]

theorem rj_arith_v_swap_b16_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_swap_b16_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapHalf flags inst exec d a) := by
  frame_simp [rj_arith_v_swap_b16_w32]

theorem rj_arith_v_swap_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_swap_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swap flags inst exec d a) := by
  frame_simp [rj_arith_v_swap_b32_w32]

theorem rj_arith_v_permlane16_swap_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_permlane16_swap_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 16 flags inst exec d a) := by
  frame_simp [rj_arith_v_permlane16_swap_b32_w32]

theorem rj_arith_v_permlane32_swap_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) :
    rj_arith_v_permlane32_swap_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 32 flags inst exec d a) := by
  frame_simp [rj_arith_v_permlane32_swap_b32_w32]

namespace SwapAlias

/-! The alias rules of the aliased swaps. Each `*_aliased_rule` computes the separate-storage
mirror on `d = a = r` and the aliased call from one typed call `k` (the entry prologue, then
`Lane.swapHalf` or `Lane.swapRows` on `(r, r)`): the mirror's outputs are `k`'s pair `(d', a')`,
and the aliased VGPR is `Lane.SwapAlias.mergeHalves inst d' a'` (V_SWAP_B16: A's selected half
of `a'`, the rest of `d'`) or `Lane.SwapAlias.mergeRows stride d' a'` (V_PERMLANE16/32_SWAP: the
lower row of each row pair from `a'`, the upper row from `d'`); both fail with `k`'s error. Lane
by lane: `Lane.SwapAlias.swapHalfShared_exchange`, `Lane.SwapAlias.swapHalfShared_same`,
`Lane.SwapAlias.swapRowsShared_pair`. -/

theorem rj_arith_v_swap_b16_w32_aliased_rule (flags inst : BitVec 64) (exec : BitVec 32)
    (r : Vgpr 32) :
    rj_arith_v_swap_b16_w32 (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr r), ("a", .ofVgpr r)]) =
      (fun p => Lane.outSwap p.1 p.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapHalf flags inst exec r r) ∧
    rj_arith_v_swap_b16_w32_aliased flags inst exec r =
      (fun p => Lane.SwapAlias.mergeHalves inst p.1 p.2) <$>
        (resolveAndValidate flags semStrict >>= fun flags =>
          Lane.swapHalf flags inst exec r r) := by
  refine ⟨by frame_simp [rj_arith_v_swap_b16_w32], ?_⟩
  simp only [rj_arith_v_swap_b16_w32_aliased, Lane.SwapAlias.swapHalfShared_eq_merge]
  cases resolveAndValidate flags semStrict <;> rfl

theorem rj_arith_v_swap_b16_w64_aliased_rule (flags inst : BitVec 64) (exec : BitVec 64)
    (r : Vgpr 64) :
    rj_arith_v_swap_b16_w64 (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr r), ("a", .ofVgpr r)]) =
      (fun p => Lane.outSwap p.1 p.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapHalf flags inst exec r r) ∧
    rj_arith_v_swap_b16_w64_aliased flags inst exec r =
      (fun p => Lane.SwapAlias.mergeHalves inst p.1 p.2) <$>
        (resolveAndValidate flags semStrict >>= fun flags =>
          Lane.swapHalf flags inst exec r r) := by
  refine ⟨by frame_simp [rj_arith_v_swap_b16_w64], ?_⟩
  simp only [rj_arith_v_swap_b16_w64_aliased, Lane.SwapAlias.swapHalfShared_eq_merge]
  cases resolveAndValidate flags semStrict <;> rfl

theorem rj_arith_v_permlane16_swap_b32_w32_aliased_rule (flags inst : BitVec 64) (exec : BitVec 32)
    (r : Vgpr 32) :
    rj_arith_v_permlane16_swap_b32_w32 (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr r), ("a", .ofVgpr r)]) =
      (fun p => Lane.outSwap p.1 p.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 16 flags inst exec r r) ∧
    rj_arith_v_permlane16_swap_b32_w32_aliased flags inst exec r =
      (fun p => Lane.SwapAlias.mergeRows 16 p.1 p.2) <$>
        (resolveAndValidate flags semStrict >>= fun flags =>
          Lane.swapRows 16 flags inst exec r r) := by
  refine ⟨by frame_simp [rj_arith_v_permlane16_swap_b32_w32], ?_⟩
  simp only [rj_arith_v_permlane16_swap_b32_w32_aliased, Lane.SwapAlias.swapRowsShared_eq_merge]
  cases resolveAndValidate flags semStrict <;> rfl

theorem rj_arith_v_permlane16_swap_b32_w64_aliased_rule (flags inst : BitVec 64) (exec : BitVec 64)
    (r : Vgpr 64) :
    rj_arith_v_permlane16_swap_b32_w64 (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr r), ("a", .ofVgpr r)]) =
      (fun p => Lane.outSwap p.1 p.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 16 flags inst exec r r) ∧
    rj_arith_v_permlane16_swap_b32_w64_aliased flags inst exec r =
      (fun p => Lane.SwapAlias.mergeRows 16 p.1 p.2) <$>
        (resolveAndValidate flags semStrict >>= fun flags =>
          Lane.swapRows 16 flags inst exec r r) := by
  refine ⟨by frame_simp [rj_arith_v_permlane16_swap_b32_w64], ?_⟩
  simp only [rj_arith_v_permlane16_swap_b32_w64_aliased, Lane.SwapAlias.swapRowsShared_eq_merge]
  cases resolveAndValidate flags semStrict <;> rfl

theorem rj_arith_v_permlane32_swap_b32_w64_aliased_rule (flags inst : BitVec 64) (exec : BitVec 64)
    (r : Vgpr 64) :
    rj_arith_v_permlane32_swap_b32_w64 (.complete flags (some inst) (some exec.toNat)
        [("d", .ofVgpr r), ("a", .ofVgpr r)]) =
      (fun p => Lane.outSwap p.1 p.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 32 flags inst exec r r) ∧
    rj_arith_v_permlane32_swap_b32_w64_aliased flags inst exec r =
      (fun p => Lane.SwapAlias.mergeRows 32 p.1 p.2) <$>
        (resolveAndValidate flags semStrict >>= fun flags =>
          Lane.swapRows 32 flags inst exec r r) := by
  refine ⟨by frame_simp [rj_arith_v_permlane32_swap_b32_w64], ?_⟩
  simp only [rj_arith_v_permlane32_swap_b32_w64_aliased, Lane.SwapAlias.swapRowsShared_eq_merge]
  cases resolveAndValidate flags semStrict <;> rfl

end SwapAlias

theorem rj_arith_v_permlane16_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (lo : BitVec 32) (hi : BitVec 32) :
    rj_arith_v_permlane16_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("lo", .ofWord lo), ("hi", .ofWord hi)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave32 false false flags inst exec d a a lo hi) := by
  frame_simp [rj_arith_v_permlane16_b32_w32]

theorem rj_arith_v_permlane16_var_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) (b : Vgpr 32) :
    rj_arith_v_permlane16_var_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave32 false true flags inst exec d a b 0 0) := by
  frame_simp [rj_arith_v_permlane16_var_b32_w32]

theorem rj_arith_v_permlanex16_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (lo : BitVec 32) (hi : BitVec 32) :
    rj_arith_v_permlanex16_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("lo", .ofWord lo), ("hi", .ofWord hi)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave32 true false flags inst exec d a a lo hi) := by
  frame_simp [rj_arith_v_permlanex16_b32_w32]

theorem rj_arith_v_permlanex16_var_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) (b : Vgpr 32) :
    rj_arith_v_permlanex16_var_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave32 true true flags inst exec d a b 0 0) := by
  frame_simp [rj_arith_v_permlanex16_var_b32_w32]

theorem rj_arith_v_permlane_bcast_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_bcast_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .bcast flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_bcast_b32_w32]

theorem rj_arith_v_permlane_up_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_up_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .up flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_up_b32_w32]

theorem rj_arith_v_permlane_down_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (d : Vgpr 32) (a : Vgpr 32) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_down_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .down flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_down_b32_w32]

theorem rj_arith_v_permlane_xor_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_xor_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .xor flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_xor_b32_w32]

theorem rj_arith_v_permlane_idx_gen_b32_w32_eq (flags : BitVec 64) (exec : BitVec 32)
    (controls : BitVec 64) (d : Vgpr 32) (a : Vgpr 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_idx_gen_b32_w32 (.complete flags none (some exec.toNat)
      [("controls", .ofWord controls), ("d", .ofVgpr d), ("a", .ofVgpr a),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> Lane.indexGeneration flags controls exec d a groupWidth := by
  frame_simp [rj_arith_v_permlane_idx_gen_b32_w32]

theorem rj_arith_ds_permute_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (addr : Vgpr 32) (data : Vgpr 32) (offset : BitVec 16) :
    rj_arith_ds_permute_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute false false 32 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_permute_b32_w32]

theorem rj_arith_ds_bpermute_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (addr : Vgpr 32) (data : Vgpr 32) (offset : BitVec 16) :
    rj_arith_ds_bpermute_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute true false 32 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_bpermute_b32_w32]

theorem rj_arith_ds_bpermute_fi_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (addr : Vgpr 32) (data : Vgpr 32) (offset : BitVec 16) :
    rj_arith_ds_bpermute_fi_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute true true 32 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_bpermute_fi_b32_w32]

theorem rj_arith_ds_swizzle_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (offset : BitVec 16) :
    rj_arith_ds_swizzle_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsSwizzle flags inst exec d a offset) := by
  frame_simp [rj_arith_ds_swizzle_b32_w32]

theorem rj_arith_v_readfirstlane_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 32) (a : Vgpr 32) :
    rj_arith_v_readfirstlane_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("a", .ofVgpr a)]) =
      Lane.outWord 32 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.readFirstLane flags inst exec a) := by
  frame_simp [rj_arith_v_readfirstlane_b32_w32]

theorem rj_arith_v_readlane_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (a : Vgpr 32)
    (lane : BitVec 32) :
    rj_arith_v_readlane_b32_w32 (.complete flags (some inst) none
      [("a", .ofVgpr a), ("lane", .ofWord lane)]) =
      Lane.outWord 32 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.readLane flags inst a lane) := by
  frame_simp [rj_arith_v_readlane_b32_w32]

theorem rj_arith_v_writelane_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (d : Vgpr 32)
    (a : BitVec 32) (lane : BitVec 32) :
    rj_arith_v_writelane_b32_w32 (.complete flags (some inst) none
      [("d", .ofVgpr d), ("a", .ofWord a), ("lane", .ofWord lane)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.writeLane flags inst d a lane) := by
  frame_simp [rj_arith_v_writelane_b32_w32]

theorem rj_arith_v_cndmask_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (b : Vgpr 32) (condition : BitVec 32) :
    rj_arith_v_cndmask_b32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("condition", .ofWord condition)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.cndmask false flags inst exec d a b condition) := by
  frame_simp [rj_arith_v_cndmask_b32_w32]

theorem rj_arith_v_cndmask_b16_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vgpr 32) (a : Vgpr 32) (b : Vgpr 32) (condition : BitVec 32) :
    rj_arith_v_cndmask_b16_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("condition", .ofWord condition)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.cndmask true flags inst exec d a b condition) := by
  frame_simp [rj_arith_v_cndmask_b16_w32]

theorem rj_arith_v_mov_b64_w32_eq (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d : Vector (Vgpr 32) 2) (a : Vector (Vgpr 32) 2) :
    rj_arith_v_mov_b64_w32 (.complete flags none (some exec.toNat)
      [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgprs a)]) =
      Lane.outRegs "d" <$> Lane.pairMove false flags mode exec d a a := by
  frame_simp [rj_arith_v_mov_b64_w32]

theorem rj_arith_v_pk_mov_b32_w32_eq (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d : Vector (Vgpr 32) 2) (a : Vector (Vgpr 32) 2) (b : Vector (Vgpr 32) 2) :
    rj_arith_v_pk_mov_b32_w32 (.complete flags none (some exec.toNat)
      [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      Lane.outRegs "d" <$> Lane.pairMove true flags mode exec d a b := by
  frame_simp [rj_arith_v_pk_mov_b32_w32]

theorem rj_arith_v_perm_pk16_b4_u4_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) 2) (a : Vector (Vgpr 32) 1) (b : Vector (Vgpr 32) 1)
    (c : Vector (Vgpr 32) 2) :
    rj_arith_v_perm_pk16_b4_u4_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 4 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b4_u4_w32]

theorem rj_arith_v_perm_pk16_b6_u4_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) 3) (a : Vector (Vgpr 32) 1) (b : Vector (Vgpr 32) 2)
    (c : Vector (Vgpr 32) 2) :
    rj_arith_v_perm_pk16_b6_u4_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 6 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b6_u4_w32]

theorem rj_arith_v_perm_pk16_b8_u4_w32_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 2) (b : Vector (Vgpr 32) 2)
    (c : Vector (Vgpr 32) 2) :
    rj_arith_v_perm_pk16_b8_u4_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b8_u4_w32]

theorem rj_arith_v_mov_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_mov_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.moveWave64 false flags inst exec d a) := by
  frame_simp [rj_arith_v_mov_b32_w64]

theorem rj_arith_v_mov_b16_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_mov_b16_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.moveWave64 true flags inst exec d a) := by
  frame_simp [rj_arith_v_mov_b16_w64]

theorem rj_arith_v_swap_b16_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_swap_b16_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapHalf flags inst exec d a) := by
  frame_simp [rj_arith_v_swap_b16_w64]

theorem rj_arith_v_swap_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_swap_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swap flags inst exec d a) := by
  frame_simp [rj_arith_v_swap_b32_w64]

theorem rj_arith_v_permlane16_swap_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_permlane16_swap_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 16 flags inst exec d a) := by
  frame_simp [rj_arith_v_permlane16_swap_b32_w64]

theorem rj_arith_v_permlane32_swap_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_permlane32_swap_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (fun r => Lane.outSwap r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRows 32 flags inst exec d a) := by
  frame_simp [rj_arith_v_permlane32_swap_b32_w64]

theorem rj_arith_v_permlane16_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (lo : BitVec 32) (hi : BitVec 32) :
    rj_arith_v_permlane16_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("lo", .ofWord lo), ("hi", .ofWord hi)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave64 false false flags inst exec d a a lo hi) := by
  frame_simp [rj_arith_v_permlane16_b32_w64]

theorem rj_arith_v_permlane16_var_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) (b : Vgpr 64) :
    rj_arith_v_permlane16_var_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave64 false true flags inst exec d a b 0 0) := by
  frame_simp [rj_arith_v_permlane16_var_b32_w64]

theorem rj_arith_v_permlanex16_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (lo : BitVec 32) (hi : BitVec 32) :
    rj_arith_v_permlanex16_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("lo", .ofWord lo), ("hi", .ofWord hi)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave64 true false flags inst exec d a a lo hi) := by
  frame_simp [rj_arith_v_permlanex16_b32_w64]

theorem rj_arith_v_permlanex16_var_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) (b : Vgpr 64) :
    rj_arith_v_permlanex16_var_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlaneWave64 true true flags inst exec d a b 0 0) := by
  frame_simp [rj_arith_v_permlanex16_var_b32_w64]

theorem rj_arith_v_permlane_bcast_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_bcast_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .bcast flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_bcast_b32_w64]

theorem rj_arith_v_permlane_up_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_up_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .up flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_up_b32_w64]

theorem rj_arith_v_permlane_down_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_down_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .down flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_down_b32_w64]

theorem rj_arith_v_permlane_xor_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (selector : BitVec 32) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_xor_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("selector", .ofWord selector),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.groupPermutation .xor flags inst exec d a selector groupWidth) := by
  frame_simp [rj_arith_v_permlane_xor_b32_w64]

theorem rj_arith_v_permlane_idx_gen_b32_w64_eq (flags : BitVec 64) (exec : BitVec 64)
    (controls : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) (groupWidth : BitVec 32) :
    rj_arith_v_permlane_idx_gen_b32_w64 (.complete flags none (some exec.toNat)
      [("controls", .ofWord controls), ("d", .ofVgpr d), ("a", .ofVgpr a),
       ("group_width", .ofWord groupWidth)]) =
      Lane.out1 "d" <$> Lane.indexGeneration flags controls exec d a groupWidth := by
  frame_simp [rj_arith_v_permlane_idx_gen_b32_w64]

theorem rj_arith_ds_permute_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (addr : Vgpr 64) (data : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_permute_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute false false 32 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_permute_b32_w64]

theorem rj_arith_ds_bpermute_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (addr : Vgpr 64) (data : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_bpermute_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute true false 32 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_bpermute_b32_w64]

theorem rj_arith_ds_bpermute_fi_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (addr : Vgpr 64) (data : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_bpermute_fi_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute true true 64 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_bpermute_fi_b32_w64]

theorem rj_arith_ds_permute_b32_w64_gfx12_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (addr : Vgpr 64) (data : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_permute_b32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute false false 64 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_permute_b32_w64_gfx12]

theorem rj_arith_ds_bpermute_b32_w64_gfx12_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (addr : Vgpr 64) (data : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_bpermute_b32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("addr", .ofVgpr addr), ("data", .ofVgpr data),
       ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsPermute true false 64 flags inst exec d addr data offset) := by
  frame_simp [rj_arith_ds_bpermute_b32_w64_gfx12]

theorem rj_arith_ds_swizzle_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (offset : BitVec 16) :
    rj_arith_ds_swizzle_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("offset", .ofWord offset)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.dsSwizzle flags inst exec d a offset) := by
  frame_simp [rj_arith_ds_swizzle_b32_w64]

theorem rj_arith_v_readfirstlane_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (a : Vgpr 64) :
    rj_arith_v_readfirstlane_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("a", .ofVgpr a)]) =
      Lane.outWord 64 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.readFirstLane flags inst exec a) := by
  frame_simp [rj_arith_v_readfirstlane_b32_w64]

theorem rj_arith_v_readlane_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (a : Vgpr 64)
    (lane : BitVec 32) :
    rj_arith_v_readlane_b32_w64 (.complete flags (some inst) none
      [("a", .ofVgpr a), ("lane", .ofWord lane)]) =
      Lane.outWord 64 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.readLane flags inst a lane) := by
  frame_simp [rj_arith_v_readlane_b32_w64]

theorem rj_arith_v_writelane_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (d : Vgpr 64)
    (a : BitVec 32) (lane : BitVec 32) :
    rj_arith_v_writelane_b32_w64 (.complete flags (some inst) none
      [("d", .ofVgpr d), ("a", .ofWord a), ("lane", .ofWord lane)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.writeLane flags inst d a lane) := by
  frame_simp [rj_arith_v_writelane_b32_w64]

theorem rj_arith_v_cndmask_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (b : Vgpr 64) (condition : BitVec 64) :
    rj_arith_v_cndmask_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("condition", .ofWord condition)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.cndmaskWave64 false flags inst exec d a b condition) := by
  frame_simp [rj_arith_v_cndmask_b32_w64]

theorem rj_arith_v_cndmask_b16_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) (b : Vgpr 64) (condition : BitVec 64) :
    rj_arith_v_cndmask_b16_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("condition", .ofWord condition)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.cndmaskWave64 true flags inst exec d a b condition) := by
  frame_simp [rj_arith_v_cndmask_b16_w64]

theorem rj_arith_v_mov_b64_w64_eq (flags : BitVec 64) (exec : BitVec 64) (mode : BitVec 64)
    (d : Vector (Vgpr 64) 2) (a : Vector (Vgpr 64) 2) :
    rj_arith_v_mov_b64_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgprs a)]) =
      Lane.outRegs "d" <$> Lane.pairMove false flags mode exec d a a := by
  frame_simp [rj_arith_v_mov_b64_w64]

theorem rj_arith_v_pk_mov_b32_w64_eq (flags : BitVec 64) (exec : BitVec 64) (mode : BitVec 64)
    (d : Vector (Vgpr 64) 2) (a : Vector (Vgpr 64) 2) (b : Vector (Vgpr 64) 2) :
    rj_arith_v_pk_mov_b32_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord mode), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      Lane.outRegs "d" <$> Lane.pairMove true flags mode exec d a b := by
  frame_simp [rj_arith_v_pk_mov_b32_w64]

theorem rj_arith_v_perm_pk16_b4_u4_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) 2) (a : Vector (Vgpr 64) 1) (b : Vector (Vgpr 64) 1)
    (c : Vector (Vgpr 64) 2) :
    rj_arith_v_perm_pk16_b4_u4_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 4 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b4_u4_w64]

theorem rj_arith_v_perm_pk16_b6_u4_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) 3) (a : Vector (Vgpr 64) 1) (b : Vector (Vgpr 64) 2)
    (c : Vector (Vgpr 64) 2) :
    rj_arith_v_perm_pk16_b6_u4_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 6 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b6_u4_w64]

theorem rj_arith_v_perm_pk16_b8_u4_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) 4) (a : Vector (Vgpr 64) 2) (b : Vector (Vgpr 64) 2)
    (c : Vector (Vgpr 64) 2) :
    rj_arith_v_perm_pk16_b8_u4_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.packedPermute 8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_pk16_b8_u4_w64]

theorem rj_arith_v_permlane64_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64) (exec : BitVec 64)
    (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_permlane64_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlane64 flags inst exec d a) := by
  frame_simp [rj_arith_v_permlane64_b32_w64]

theorem rj_arith_v_permlane64_b32_w32_eq (flags : BitVec 64) (inst : BitVec 64) (d : Vgpr 32)
    (a : Vgpr 32) :
    rj_arith_v_permlane64_b32_w32 (.complete flags (some inst) none
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.permlane64Wave32 flags inst >>= fun _ => .ok (Lane.out1 "d" d)) := by
  frame_simp [rj_arith_v_permlane64_b32_w32]

theorem rj_arith_v_cndmask_b32_inplace_ones_w32_eq (flags : BitVec 64) (lanes : BitVec 32)
    (d : Vector (BitVec 32) 32) :
    rj_arith_v_cndmask_b32_inplace_ones_w32 (.complete flags none none
      [("lanes", .ofWord lanes), ("d", .ofElems d)]) =
      Lane.outElems "d" <$> Lane.cndmaskInplaceOnes flags lanes d := by
  frame_simp [rj_arith_v_cndmask_b32_inplace_ones_w32]

theorem rj_arith_v_screen_partition_4se_b32_w64_eq (flags : BitVec 64) (inst : BitVec 64)
    (exec : BitVec 64) (d : Vgpr 64) (a : Vgpr 64) :
    rj_arith_v_screen_partition_4se_b32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      Lane.out1 "d" <$> Lane.screenPartition flags inst exec d a := by
  frame_simp [rj_arith_v_screen_partition_4se_b32_w64]

theorem rj_arith_v_movrels_b32_w32_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 32)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 32) rd) (a : Vector (Vgpr 32) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase 0 m0 = (rd, ra)) :
    rj_arith_v_movrels_b32_w32
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.vMovB32 flags) inst exec dCount aCount dBase aBase 0 m0 d a) :=
  Register.relMove_eq .rels Lane.vMovB32
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movreld_b32_w32_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 32)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 32) rd) (a : Vector (Vgpr 32) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase m0 0 = (rd, ra)) :
    rj_arith_v_movreld_b32_w32
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.vMovB32 flags) inst exec dCount aCount dBase aBase m0 0 d a) :=
  Register.relMove_eq .reld Lane.vMovB32
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movrelsd_b32_w32_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 32)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 32) rd) (a : Vector (Vgpr 32) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase m0 m0 = (rd, ra)) :
    rj_arith_v_movrelsd_b32_w32
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.vMovB32 flags) inst exec dCount aCount dBase aBase m0 m0 d a) :=
  Register.relMove_eq .relsd Lane.vMovB32
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movrelsd_2_b32_w32_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 32)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 32) rd) (a : Vector (Vgpr 32) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase ((m0 >>> 16) &&& 1023)
      (m0 &&& 1023) = (rd, ra)) :
    rj_arith_v_movrelsd_2_b32_w32
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.vMovB32 flags) inst exec dCount aCount dBase aBase
          ((m0 >>> 16) &&& 1023) (m0 &&& 1023) d a) :=
  Register.relMove_eq .relsd2 Lane.vMovB32
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_swaprel_b32_w32_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 32)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 32) rd) (a : Vector (Vgpr 32) ra)
    (he : Register.swapRelExtents exec dCount aCount dBase aBase m0 = (rd, ra)) :
    rj_arith_v_swaprel_b32_w32
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      (fun r => Lane.outSwapRegs r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRelative flags inst exec dCount aCount dBase aBase m0 d a) :=
  Register.swapRel_eq
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movrels_b32_w64_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 64)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 64) rd) (a : Vector (Vgpr 64) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase 0 m0 = (rd, ra)) :
    rj_arith_v_movrels_b32_w64
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.moveWave64 false flags) inst exec dCount aCount dBase aBase
          0 m0 d a) :=
  Register.relMove_eq .rels (Lane.moveWave64 false)
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movreld_b32_w64_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 64)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 64) rd) (a : Vector (Vgpr 64) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase m0 0 = (rd, ra)) :
    rj_arith_v_movreld_b32_w64
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.moveWave64 false flags) inst exec dCount aCount dBase aBase
          m0 0 d a) :=
  Register.relMove_eq .reld (Lane.moveWave64 false)
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movrelsd_b32_w64_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 64)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 64) rd) (a : Vector (Vgpr 64) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase m0 m0 = (rd, ra)) :
    rj_arith_v_movrelsd_b32_w64
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.moveWave64 false flags) inst exec dCount aCount dBase aBase
          m0 m0 d a) :=
  Register.relMove_eq .relsd (Lane.moveWave64 false)
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_movrelsd_2_b32_w64_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 64)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 64) rd) (a : Vector (Vgpr 64) ra)
    (he : Lane.relMoveExtents exec dCount aCount dBase aBase ((m0 >>> 16) &&& 1023)
      (m0 &&& 1023) = (rd, ra)) :
    rj_arith_v_movrelsd_2_b32_w64
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      Lane.outRegs "d" <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.relativeMove (Lane.moveWave64 false flags) inst exec dCount aCount dBase aBase
          ((m0 >>> 16) &&& 1023) (m0 &&& 1023) d a) :=
  Register.relMove_eq .relsd2 (Lane.moveWave64 false)
    flags inst exec dCount aCount dBase aBase m0 d a he

theorem rj_arith_v_swaprel_b32_w64_eq {rd ra : Nat} (flags inst : BitVec 64) (exec : BitVec 64)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr 64) rd) (a : Vector (Vgpr 64) ra)
    (he : Register.swapRelExtents exec dCount aCount dBase aBase m0 = (rd, ra)) :
    rj_arith_v_swaprel_b32_w64
      (.complete flags (some inst) (some exec.toNat)
        (Register.relOperands d a dCount aCount dBase aBase m0)) =
      (fun r => Lane.outSwapRegs r.1 r.2) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Lane.swapRelative flags inst exec dCount aCount dBase aBase m0 d a) :=
  Register.swapRel_eq
    flags inst exec dCount aCount dBase aBase m0 d a he


end RjArith.Api
