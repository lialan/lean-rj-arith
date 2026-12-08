-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Flags
import RjArith.Core.Wave

/-!
# DPP source routing

rj-arith's DPP8/DPP16 routing of source A, translated from `src/register/dpp.{h,cpp}` at CPU
level 0 (the portable loops; the AVX2/AVX-512 variants compute the same words):

- `Dpp.valid` is `valid_dpp`, `Dpp.dpp8Source` is `dpp8_source`, `Dpp.dpp16Source` is
  `dpp16_source`, `Dpp.route` picks one of them, `Dpp.halfWaveFlags` is
  `dpp_half_wave_instruction_flags`;
- `Dpp.execute` is the `execute_dpp` template: reject missing or invalid DPP controls with
  `INVALID_FLAGS`, run the instruction once with EXEC 0 so it validates its own controls before
  any routing, stop on an empty EXEC or a DPP16 row or bank mask of zero (outputs unchanged), then
  run the instruction on the routed source with the routed EXEC;
- `Dpp.dispatch` is the call-site pattern of every family that routes A
  (`if (mode >> 32) return execute_dpp(..., uint32_t(mode) ...)`);
- `Dpp.wave64Halves` is the Wave64 template (one VGPR destination, carry, masks, status): validate the whole
  controls with EXEC 0, stop on an empty EXEC, then run the low and the high half, each with its
  own two DPP16 rows.

Everything is typed and frame-free: a family's Wave32 function takes `(flags, mode, exec, operands)`
and is written as `Dpp.dispatch exec mode a fun mode exec a => body`, where `body` validates
`mode` (now without DPP bits) and must leave its outputs unchanged for an empty EXEC, as
`execute_dpp`'s contract requires (`dpp.h:64-66`).

Lane indices are `BitVec 5` and every routing formula is a `BitVec` expression, so `bv_decide`
proves routing facts for all controls and lanes (`dpp8Lane_group`, `dpp16Lane_row`).
-/
namespace RjArith.Dpp

/-- The architectural DPP16 control words: `quad_perm`, `row_shl`, `row_shr`, `row_ror`,
`row_mirror`, `row_half_mirror`, `row_share`, `row_xmask`.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:56-59 @ e74d2436 -/
def validCtrl (ctrl : BitVec 9) : Bool :=
  ctrl ≤ 0xff || (0x101 ≤ ctrl && ctrl ≤ 0x10f) || (0x111 ≤ ctrl && ctrl ≤ 0x11f) ||
    (0x121 ≤ ctrl && ctrl ≤ 0x12f) || ctrl == 0x140 || ctrl == 0x141 ||
    (0x150 ≤ ctrl && ctrl ≤ 0x16f)

/-- `valid_dpp`: bits 32..63 encode no DPP, a DPP8 descriptor, or a DPP16 descriptor with an
architectural control word. Bits 0..31 are validated by the instruction.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:42-60 @ e74d2436 -/
def valid (inst : BitVec 64) : Bool :=
  let high := inst &&& ~~~0xffffffff
  if high == 0 then true
  else if inst &&& dpp8 != 0 then high &&& ~~~(dpp8 ||| dppFi ||| dpp8SelectMask) == 0
  else if inst &&& dpp16 == 0 ||
      high &&& ~~~(dpp16 ||| dppFi ||| dppBoundCtrl ||| dppCtrlMask ||| dppRowMask |||
        dppBankMask) != 0 then false
  else validCtrl (dppCtrl inst)

/-- The source lane of `lane` under DPP8: lane `(lane & ~7) | selector[lane & 7]`.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:21,37 @ e74d2436 -/
def dpp8Lane (selectors : BitVec 32) (lane : BitVec 5) : BitVec 5 :=
  (lane &&& ~~~7) ||| ((selectors >>> ((lane &&& 7).setWidth 32 * 3)) &&& 7).setWidth 5

/-- `dpp8_source`: every lane reads its selected lane of the same group of eight; a source lane
outside EXEC supplies positive zero unless FI is set. Destinations are not read.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:18-40 @ e74d2436 -/
def dpp8Source (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) : Vgpr 32 :=
  let selectors : BitVec 32 := (inst >>> dpp8SelectShift).setWidth 32
  let fi := inst &&& dppFi != 0
  Vector.ofFn fun lane =>
    let src := dpp8Lane selectors (BitVec.ofNat 5 lane.val)
    if fi || exec.getLsbD src.toNat then a.lane src.toNat else 0

/-- Source lane of `lane` under a DPP16 control: the same row, at the row index the control
selects (`quad_perm`, `row_shl`, `row_shr`/`row_ror`, `row_mirror`, `row_half_mirror`,
`row_share`, `row_xmask`, in upstream's order of tests).
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:87-103 @ e74d2436 -/
def dpp16Lane (ctrl : BitVec 9) (lane : BitVec 5) : BitVec 5 :=
  let sub : BitVec 4 := lane.setWidth 4
  let k : BitVec 4 := ctrl.setWidth 4
  let index : BitVec 4 :=
    if ctrl ≤ 0xff then
      (sub &&& ~~~3) ||| ((ctrl >>> ((sub &&& 3).setWidth 9 * 2)) &&& 3).setWidth 4
    else if ctrl ≤ 0x10f then sub + k
    else if ctrl ≤ 0x12f then sub - k
    else if ctrl == 0x140 then sub ^^^ 15
    else if ctrl == 0x141 then sub ^^^ 7
    else if ctrl ≤ 0x15f then k
    else sub ^^^ k
  (lane &&& 16) ||| index.setWidth 5

/-- Row lanes with an in-range source: `row_shl n` drops the last `n` lanes of each row,
`row_shr n` the first `n`; every other control reads all lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:66-72 @ e74d2436 -/
def dpp16ValidRow (ctrl : BitVec 9) : BitVec 16 :=
  let k : BitVec 16 := (ctrl &&& 15).setWidth 16
  if 0x101 ≤ ctrl && ctrl ≤ 0x10f then (0xffff : BitVec 16) >>> k
  else if 0x111 ≤ ctrl && ctrl ≤ 0x11f then (0xffff : BitVec 16) <<< k
  else 0xffff

/-- Destination lanes that the DPP16 row and bank masks enable, for one Wave32 (rows 0 and 1).
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:110-115 @ e74d2436 -/
def dpp16Destinations (inst : BitVec 64) : BitVec 32 :=
  let rows : BitVec 32 := (dppRows inst).setWidth 32
  let banks : BitVec 32 := (dppBanks inst).setWidth 32
  let bankLanes : BitVec 32 := (banks &&& 1) * 15 ||| ((banks >>> 1) &&& 1) * 0xf0 |||
    ((banks >>> 2) &&& 1) * 0xf00 ||| ((banks >>> 3) &&& 1) * 0xf000
  (bankLanes * (rows &&& 1)) ||| ((bankLanes * ((rows >>> 1) &&& 1)) <<< 16)

/-- `dpp16_source`: the routed source and the effective destination EXEC. A lane reads its
source when the source is in range (`dpp16ValidRow`) and active or FI is set; otherwise its
routed word is positive zero. The destination EXEC keeps the lanes of `exec` that the row and
bank masks enable and, without BOUND_CTRL, that have a readable source (the others keep their
old destination word); with BOUND_CTRL the unreadable lanes are written with the zero.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:62-118 @ e74d2436 -/
def dpp16Source (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) : Vgpr 32 × BitVec 32 :=
  let ctrl := dppCtrl inst
  let validRow := dpp16ValidRow ctrl
  let fi := inst &&& dppFi != 0
  let src (lane : Fin 32) : BitVec 5 := dpp16Lane ctrl (BitVec.ofNat 5 lane.val)
  let read (lane : Fin 32) : Bool :=
    validRow.getLsbD (lane.val % 16) && (fi || exec.getLsbD (src lane).toNat)
  let out : Vgpr 32 := Vector.ofFn fun lane => if read lane then a.lane (src lane).toNat else 0
  let readable := laneMask read
  (out, exec &&& dpp16Destinations inst &&&
    (if inst &&& dppBoundCtrl != 0 then BitVec.allOnes 32 else readable))

/-- The routed source A and the EXEC the instruction runs with: DPP8 keeps EXEC, DPP16 filters
it (`execute_dpp`'s routing step).
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.h:83-89 @ e74d2436 -/
def route (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) : Vgpr 32 × BitVec 32 :=
  if inst &&& dpp8 != 0 then (dpp8Source exec inst a, exec) else dpp16Source exec inst a

/-- `execute_dpp`: run `run exec source` with DPP routing of source A. `run` is the instruction
on one Wave32; it must validate its own controls first and leave its outputs unchanged for an
empty EXEC (its result for EXEC 0 is the unchanged state).
Order of checks: no DPP8/DPP16 bit or `valid_dpp` fails → `INVALID_FLAGS`; then `run 0 a`
(the instruction's own validation, before any operand access); then an empty EXEC or a DPP16
row or bank mask of zero returns that unchanged state; otherwise `run` on the routed source.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.h:62-91 @ e74d2436 -/
def execute {α : Type} (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (run : BitVec 32 → Vgpr 32 → Except RjError α) : Except RjError α := do
  if inst &&& (dpp8 ||| dpp16) == 0 || !valid inst then throw .invalidFlags
  let unchanged ← run 0 a
  if exec == 0 then return unchanged
  if inst &&& dpp16 != 0 && (inst &&& dppRowMask == 0 || inst &&& dppBankMask == 0) then
    return unchanged
  let (source, exec) := route exec inst a
  run exec source

/-- The call-site pattern of every Wave32 family whose source A accepts DPP: with any of
`instruction_flags` bits 32..63 set, `execute_dpp` runs the instruction with the low 32 bits of
the controls; otherwise the instruction runs directly.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:394-399 @ e74d2436 -/
def dispatch {α : Type} (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (run : BitVec 64 → BitVec 32 → Vgpr 32 → Except RjError α) : Except RjError α :=
  if inst >>> 32 != 0 then execute exec inst a (run (inst &&& 0xffffffff)) else run inst exec a

/-- `dpp_half_wave_instruction_flags`: restrict a Wave64 DPP16 row mask to half-wave `half`
(rows `2 half` and `2 half + 1` become rows 0 and 1); other controls are unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.h:52-60 @ e74d2436 -/
def halfWaveFlags (inst : BitVec 64) (half : Nat) : BitVec 64 :=
  if inst &&& dpp16 == 0 then inst
  else
    let rows := (inst &&& dppRowMask) >>> dppRowShift
    (inst &&& ~~~dppRowMask) ||| (((rows >>> (half * 2)) &&& 3) <<< dppRowShift)

/-- The Wave64 template: validate the full controls on one Wave32 with EXEC 0 (`run 0 mode 0`,
whose result is discarded), return `empty` for an empty EXEC, otherwise run the low and the high
half (`run h (halfWaveFlags mode h) (execHalf exec h)`, `run` taking the half's operands, low half
first) and `combine` the two results. DPP stays within 16-lane rows, so the halves are
independent. Instances:

| Family | `α` | `empty` | `combine lo hi` |
|---|---|---|---|
| one VGPR destination (BITOP3, boolean) | `Vgpr 32` | `d` | `Vgpr.ofHalves lo hi` |
| carry/borrow (`carry.cpp` `run_wave64`) | `Vgpr 32 × BitVec 32` | `(d, 0)`: an empty EXEC writes carry 0 | `(Vgpr.ofHalves lo.1 hi.1, hi.2 ++ lo.2)` |
| compares (lane masks) | `BitVec 32` | the family's empty-EXEC mask | `hi ++ lo` |
| FP status (cause bits, OR-accumulated) | `… × BitVec 32` | no causes | OR of the halves' causes |

Family-specific Wave32 behaviour (carry's own DPP flow without the zero-mask early return,
SUBREV routing B) stays inside `run`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:441-467 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:105-139 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:89-125 @ e74d2436 -/
def wave64Halves {α β : Type} (exec mode : BitVec 64) (empty : β)
    (run : Nat → BitVec 64 → BitVec 32 → Except RjError α) (combine : α → α → β) :
    Except RjError β := do
  let _ ← run 0 mode 0
  if exec == 0 then return empty
  let lo ← run 0 (halfWaveFlags mode 0) (execHalf exec 0)
  let hi ← run 1 (halfWaveFlags mode 1) (execHalf exec 1)
  return combine lo hi

/-- Validation failures of the EXEC-0 run are the template's failures. -/
theorem wave64Halves_invalid {α β : Type} (exec mode : BitVec 64) (empty : β)
    (run : Nat → BitVec 64 → BitVec 32 → Except RjError α) (combine : α → α → β) (e : RjError)
    (h : run 0 mode 0 = .error e) : wave64Halves exec mode empty run combine = .error e := by
  unfold wave64Halves
  rw [h]
  rfl

/-- With valid controls an empty EXEC gives `empty`. -/
theorem wave64Halves_empty {α β : Type} (mode : BitVec 64) (empty : β)
    (run : Nat → BitVec 64 → BitVec 32 → Except RjError α) (combine : α → α → β) (x : α)
    (h : run 0 mode 0 = .ok x) : wave64Halves 0 mode empty run combine = .ok empty := by
  unfold wave64Halves
  rw [h]
  rfl

/-! ## Routing facts -/

/-- DPP8 reads within the lane's group of eight. -/
theorem dpp8Lane_group (selectors : BitVec 32) (lane : BitVec 5) :
    dpp8Lane selectors lane >>> 3 = lane >>> 3 := by
  unfold dpp8Lane
  bv_decide

/-- DPP8 lane `8g + i` reads lane `8g + selector[i]`. -/
theorem dpp8Lane_selector (selectors : BitVec 32) (lane : BitVec 5) :
    dpp8Lane selectors lane &&& 7 =
      ((selectors >>> ((lane &&& 7).setWidth 32 * 3)) &&& 7).setWidth 5 := by
  unfold dpp8Lane
  bv_decide

/-- The identity DPP8 selectors `[0, 1, 2, 3, 4, 5, 6, 7]`. -/
theorem dpp8Lane_identity (lane : BitVec 5) : dpp8Lane 0xfac688 lane = lane := by
  unfold dpp8Lane
  bv_decide

/-- DPP16 reads within the lane's row of sixteen, for every control word. -/
theorem dpp16Lane_row (ctrl : BitVec 9) (lane : BitVec 5) :
    dpp16Lane ctrl lane >>> 4 = lane >>> 4 := by
  unfold dpp16Lane
  bv_decide

/-- `quad_perm [0, 1, 2, 3]` (`0xe4`) is the identity. -/
theorem dpp16Lane_quadPerm_identity (lane : BitVec 5) : dpp16Lane 0xe4 lane = lane := by
  unfold dpp16Lane
  bv_decide

/-- `row_mirror` and `row_xmask 15` route identically. -/
theorem dpp16Lane_mirror_xmask (lane : BitVec 5) : dpp16Lane 0x140 lane = dpp16Lane 0x16f lane := by
  unfold dpp16Lane
  bv_decide

/-- The routed DPP16 EXEC is a subset of EXEC. -/
theorem dpp16Source_exec_le (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) :
    (dpp16Source exec inst a).2 &&& ~~~exec = 0 := by
  simp only [dpp16Source]
  generalize laneMask _ = r
  generalize dpp16Destinations inst = m
  split <;> bv_decide

/-- DPP routing never adds lanes to EXEC: DPP8 keeps it, DPP16 filters it (`dpp16Source`). -/
theorem route_exec_le (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) :
    (route exec inst a).2 &&& ~~~exec = 0 := by
  unfold route
  split
  · simp
  · exact dpp16Source_exec_le exec inst a

/-- Lane `i` of the routed DPP16 EXEC: active, enabled by the row and bank masks, and, without
BOUND_CTRL, with a readable source (in range, and active or FI). -/
theorem dpp16Source_exec_getLsbD (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (i : Fin 32) :
    (dpp16Source exec inst a).2.getLsbD i =
      (exec.getLsbD i && (dpp16Destinations inst).getLsbD i &&
        (inst &&& dppBoundCtrl != 0 ||
          ((dpp16ValidRow (dppCtrl inst)).getLsbD (i.val % 16) &&
            (inst &&& dppFi != 0 ||
              exec.getLsbD (dpp16Lane (dppCtrl inst) (BitVec.ofNat 5 i.val)).toNat)))) := by
  simp only [dpp16Source, BitVec.getLsbD_and]
  split
  · next h =>
    rw [h, BitVec.getLsbD_allOnes]
    simp [i.isLt]
  · next h =>
    simp only [bne_iff_ne, ne_eq, Decidable.not_not] at h
    simp [h, getElem_laneMask]

/-- Without DPP8 or DPP16 bits `execute_dpp` fails. -/
theorem execute_noDpp {α : Type} (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (run : BitVec 32 → Vgpr 32 → Except RjError α) (h : inst &&& (dpp8 ||| dpp16) = 0) :
    execute exec inst a run = .error .invalidFlags := by
  simp only [execute, h, beq_self_eq_true, Bool.true_or, ↓reduceIte]
  rfl

/-- Without DPP controls (`instruction_flags` bits 32..63 zero) `dispatch` runs the instruction
directly. -/
theorem dispatch_noDpp {α : Type} (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (run : BitVec 64 → BitVec 32 → Vgpr 32 → Except RjError α) (h : inst >>> 32 = 0) :
    dispatch exec inst a run = run inst exec a := by
  simp [dispatch, h]

/-- An invalid DPP descriptor fails before the instruction runs. -/
theorem dispatch_invalid {α : Type} (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
    (run : BitVec 64 → BitVec 32 → Vgpr 32 → Except RjError α) (h : inst >>> 32 ≠ 0)
    (hv : valid inst = false) : dispatch exec inst a run = .error .invalidFlags := by
  unfold dispatch
  rw [ite_eq_left (by simpa using h)]
  simp only [execute, hv, Bool.not_false, Bool.or_true, ↓reduceIte]
  rfl

/-- `Dpp16Ctrl.decode?` accepts exactly the architectural control words (all 512 checked). -/
theorem validCtrl_eq_isSome :
    ∀ ctrl : BitVec 9, validCtrl ctrl = (Dpp16Ctrl.decode? ctrl).isSome := by
  decide

/-- `DppControls.decode?` succeeds exactly when `valid_dpp` accepts. -/
theorem decode?_isSome (inst : BitVec 64) : (DppControls.decode? inst).isSome = valid inst := by
  unfold DppControls.decode? valid
  dsimp only
  split
  · rfl
  · split
    · split <;> simp_all
    · split
      · rfl
      · simp [validCtrl_eq_isSome]

end RjArith.Dpp
