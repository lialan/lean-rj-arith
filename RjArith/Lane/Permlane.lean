-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Lane.Common

/-!
# Lane permutations (`src/register/permlane.cpp`)

- PERMLANE16/PERMLANEX16 and their VAR forms (`permlane`, the Wave32 template `run<Cross, Var>`;
  `permlaneWave32`, `permlaneWave64`): every lane reads the lane of its own 16-lane row (X forms:
  of the other row of its 32-lane half) named by the low four bits of its selector, which comes
  from the nibbles of `lo`/`hi` or from B (VAR). An inactive source reads as the old destination
  word, or zero with BOUND_CTRL, unless FI permits reading it. Sources never leave the 32-lane
  half (`permlaneLane_row`, `permlaneLane_cross`), so Wave64 is the two halves.
- PERMLANE64 (`permlane64`): Wave64 lane `l` reads A's lane `l xor 32`, inactive sources too.
  The Wave32 form `rj_arith_v_permlane64_b32_w32` is a no-op that only validates its controls
  (`permlane64Wave32`); it has no EXEC and accesses no operand.
- PERMLANE_BCAST/UP/DOWN/XOR (`groupPermutation`): routing within power-of-two lane groups with
  upstream's uint32 selector arithmetic (`groupSource`); sources ignore EXEC.
- PERMLANE_IDX_GEN (`indexGeneration`): byte offsets within a group from `A[5:0]`.

All are bit moves; guest FP flags have no effect. D may alias A (and B): every source is read
before any write, which the functional model gives directly.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:60-69,134-181,304-313,331-362 @ e74d2436
-/
namespace RjArith.Lane

/-- `RJ_ARITH_PERMLANE_FI`: inactive source lanes may be read.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:137 @ e74d2436 -/
def permlaneFi : BitVec 64 := 0x1

/-- `RJ_ARITH_PERMLANE_BOUND_CTRL`: an unreadable source supplies zero instead of the old
destination word.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:138 @ e74d2436 -/
def permlaneBoundCtrl : BitVec 64 := 0x2

/-- The selector of `lane` in the non-VAR forms: `lo` for lanes 0..7 of each row, `hi` for lanes
8..15, shifted right by four bits per lane of the group of eight (only bits 3..0 are used).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:46 @ e74d2436 -/
def permlaneSelector (lo hi : BitVec 32) (lane : BitVec 5) : BitVec 32 :=
  (if lane &&& 8 != 0 then hi else lo) >>> ((lane &&& 7).setWidth 32 * 4)

/-- The source lane of `lane` within a 32-lane half: its own row (`cross` false) or the other
row (`cross` true), at the row index `sel[3:0]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:47 @ e74d2436 -/
def permlaneLane (cross : Bool) (sel : BitVec 32) (lane : BitVec 5) : BitVec 5 :=
  ((lane &&& 16) ^^^ (if cross then 16 else 0)) ||| (sel.setWidth 5 &&& 15)

/-- `run<Cross, Var>` on one Wave32: validate (`mode` without FI and BOUND_CTRL; FP16_OVFL and
the input/output denormal flush flags are accepted), keep `d` for an empty EXEC, then every
active lane takes A at `permlaneLane` of its selector (`b` for VAR, else `permlaneSelector`) when
that source is active or FI is set; otherwise zero with BOUND_CTRL, else its old word. `b` is
read only by the VAR forms.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:18-57 @ e74d2436 -/
def permlane (cross var : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (lo hi : BitVec 32) : Except RjError (Vgpr 32) := do
  validate flags (mode &&& ~~~(permlaneFi ||| permlaneBoundCtrl))
    (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if exec == 0 then return d
  let fi := mode &&& permlaneFi != 0
  let boundCtrl := mode &&& permlaneBoundCtrl != 0
  return Vgpr.mapExec exec d fun i =>
    let lane := BitVec.ofNat 5 i.val
    let sel := if var then b[i] else permlaneSelector lo hi lane
    let src := (permlaneLane cross sel lane).toNat
    if exec.getLsbD src || fi then a.lane src else if boundCtrl then 0 else d[i]

/-- The Wave32 PERMLANE16/X16 entries after their prologue: controls above bit 31 are
`INVALID_FLAGS`, then `permlane` with the low 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:187-245 @ e74d2436 -/
def permlaneWave32 (cross var : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (lo hi : BitVec 32) : Except RjError (Vgpr 32) :=
  if mode >>> 32 != 0 then .error .invalidFlags else permlane cross var flags mode exec d a b lo hi

/-- `run_wave64<Cross, Var>`: controls above bit 31 are `INVALID_FLAGS`; validate with an empty
EXEC; keep `d` for an empty EXEC; then `permlane` on each 32-lane half with its own EXEC, A, B
and D (rows never cross a 32-lane half). `Dpp.wave64Halves` leaves the controls unchanged here
(no DPP16 bit).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:59-84 @ e74d2436 -/
def permlaneWave64 (cross var : Bool) (flags mode exec : BitVec 64) (d a b : Vgpr 64)
    (lo hi : BitVec 32) : Except RjError (Vgpr 64) :=
  if mode >>> 32 != 0 then .error .invalidFlags
  else Dpp.wave64Halves exec mode d
    (fun h mode exec => permlane cross var flags mode exec (d.half h) (a.half h) (b.half h) lo hi)
    Vgpr.ofHalves

/-- `rj_arith_v_permlane64_b32_w32` after its prologue: a Wave32 no-op that only validates its
controls (no EXEC, no operand access).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:295-307 @ e74d2436 -/
def permlane64Wave32 (flags mode : BitVec 64) : Except RjError Unit :=
  noDppValidate flags mode

/-- `rj_arith_v_permlane64_b32_w64` after its prologue: validate, keep `d` for an empty EXEC,
then every active lane `l` takes A's lane `l xor 32` (inactive sources are read too).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:309-343 @ e74d2436 -/
def permlane64 (flags mode exec : BitVec 64) (d a : Vgpr 64) : Except RjError (Vgpr 64) := do
  noDppValidate flags mode
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => a.lane (i.val ^^^ 32)

/-- The group permutations of `group_permutation`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.h:12 @ e74d2436 -/
inductive GroupPermutation where
  | bcast
  | up
  | down
  | xor
  deriving DecidableEq, Repr

/-- Upstream's group-width normalization: zero, non-power-of-two and oversized widths use the
wave size `lanes`.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:101-103 @ e74d2436 -/
def groupWidth (lanes width : BitVec 32) : BitVec 32 :=
  if width == 0 || width &&& (width - 1) != 0 || width > lanes then lanes else width

/-- The source lane of `lane` in `uint32_t` arithmetic, for a normalized `width`: BCAST reads
lane `selector mod width` of the group; UP reads `selector` lanes below and DOWN `selector` lanes
above when that stays in the group, else the lane itself; XOR reads `lane xor selector` when
`selector < lanes` and the result is below the group's upper boundary (it may be an earlier
group), else the lane itself.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:117-137 @ e74d2436 -/
def groupSource (op : GroupPermutation) (lanes width selector lane : BitVec 32) : BitVec 32 :=
  let offset := lane &&& (width - 1)
  let base := lane - offset
  match op with
  | .bcast => base + (selector &&& (width - 1))
  | .up => if selector ≤ offset then lane - selector else lane
  | .down => if selector < width - offset then lane + selector else lane
  | .xor => if selector < lanes && (lane ^^^ selector) < base + width then lane ^^^ selector else lane

/-- `group_permutation<Lanes>`: controls above bit 31 are `INVALID_FLAGS`, every low control is
unsupported, an empty EXEC keeps `d`; otherwise the width is normalized (`groupWidth`) and every
active lane takes A at `groupSource` (inactive sources are read too).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:86-146 @ e74d2436 -/
def groupPermutation {n : Nat} (op : GroupPermutation) (flags mode : BitVec 64) (exec : BitVec n)
    (d a : Vgpr n) (selector width : BitVec 32) : Except RjError (Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 then return d
  let lanes : BitVec 32 := BitVec.ofNat 32 n
  let w := groupWidth lanes width
  return Vgpr.mapExec exec d fun i =>
    a.lane (groupSource op lanes w selector (BitVec.ofNat 32 i.val)).toNat

/-- One lane of `index_generation`: `((lane & ~(group_width - 1)) | (a & 63 & (group_width -
1))) << 2` in `uint32_t` arithmetic (`group_width` is not normalized).
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:173-176 @ e74d2436 -/
def indexWord (groupWidth lane a : BitVec 32) : BitVec 32 :=
  ((lane &&& ~~~(groupWidth - 1)) ||| (a &&& 63 &&& (groupWidth - 1))) <<< 2

/-- `index_generation<Lanes>`: resolve Compatibility to strict, validate `flags` and all of
`controls` (reserved, zero), keep `d` for an empty EXEC, then `indexWord` in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/permlane.cpp:148-183 @ e74d2436 -/
def indexGeneration {n : Nat} (flags controls : BitVec 64) (exec : BitVec n) (d a : Vgpr n)
    (groupWidth : BitVec 32) : Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semStrict
  validate flags controls
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => indexWord groupWidth (BitVec.ofNat 32 i.val) a[i]

/-! ## Routing facts -/

/-- PERMLANE16 reads within the lane's own 16-lane row, for every selector. -/
theorem permlaneLane_row (sel : BitVec 32) (lane : BitVec 5) :
    permlaneLane false sel lane >>> 4 = lane >>> 4 := by
  unfold permlaneLane
  bv_decide

/-- PERMLANEX16 reads from the other row of the lane's 32-lane half, for every selector. -/
theorem permlaneLane_cross (sel : BitVec 32) (lane : BitVec 5) :
    permlaneLane true sel lane >>> 4 = (lane >>> 4) ^^^ 1 := by
  unfold permlaneLane
  bv_decide

/-- Both forms read the row index `sel[3:0]`. -/
theorem permlaneLane_index (cross : Bool) (sel : BitVec 32) (lane : BitVec 5) :
    permlaneLane cross sel lane &&& 15 = sel.setWidth 5 &&& 15 := by
  cases cross <;> unfold permlaneLane <;> bv_decide

/-- The identity selectors `lo = 0x76543210`, `hi = 0xfedcba98` make PERMLANE16 read every lane
from itself. -/
theorem permlaneLane_identity (lane : BitVec 5) :
    permlaneLane false (permlaneSelector 0x76543210 0xfedcba98 lane) lane = lane := by
  unfold permlaneLane permlaneSelector
  bv_decide

/-- BCAST, UP and DOWN read within the lane's group, for both wave sizes, every power-of-two
width up to the wave size and every selector (in `uint32_t` arithmetic). -/
theorem groupSource_group (lanes selector lane width : BitVec 32) (hn : lanes = 32 ∨ lanes = 64)
    (hl : lane < lanes) (hw0 : width ≠ 0) (hwp : width &&& (width - 1) = 0) (hw : width ≤ lanes) :
    groupSource .bcast lanes width selector lane &&& ~~~(width - 1) = lane &&& ~~~(width - 1) ∧
    groupSource .up lanes width selector lane &&& ~~~(width - 1) = lane &&& ~~~(width - 1) ∧
    groupSource .down lanes width selector lane &&& ~~~(width - 1) = lane &&& ~~~(width - 1) := by
  simp only [groupSource]
  bv_decide

/-- XOR may read an earlier group, but never above the lane's own group (its upper boundary
`(lane & ~(width - 1)) + width`) and never past the wave, for both wave sizes. -/
theorem groupSource_xor_bound (lanes selector lane width : BitVec 32) (hn : lanes = 32 ∨ lanes = 64)
    (hl : lane < lanes) (hw0 : width ≠ 0) (hwp : width &&& (width - 1) = 0) (hw : width ≤ lanes) :
    groupSource .xor lanes width selector lane < (lane &&& ~~~(width - 1)) + width ∧
      groupSource .xor lanes width selector lane < lanes := by
  simp only [groupSource]
  bv_decide

/-- Normalized widths are nonzero powers of two no larger than the wave. -/
theorem groupWidth_pow2 (lanes width : BitVec 32) (hl0 : lanes ≠ 0)
    (hlp : lanes &&& (lanes - 1) = 0) :
    groupWidth lanes width ≠ 0 ∧ groupWidth lanes width &&& (groupWidth lanes width - 1) = 0 ∧
      groupWidth lanes width ≤ lanes := by
  unfold groupWidth
  split
  · next h => exact ⟨hl0, hlp, BitVec.le_refl _⟩
  · next h =>
    simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq, decide_eq_true_eq, not_or,
      Decidable.not_not, BitVec.not_lt] at h
    exact ⟨h.1.1, h.1.2, h.2⟩

end RjArith.Lane
