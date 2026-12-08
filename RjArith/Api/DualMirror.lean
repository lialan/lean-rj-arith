-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Lane.Common
import RjArith.Amdgpu.Dual

/-!
# Mirror builders of the dual-issue (VOPD) entry points

Each entry point of `src/dual/` evaluates one decoded VOPD slot by calling an ordinary Wave32
entry point (`rj_arith_v_add_f32_w32`, `rj_arith_v_fma_f32_w32_gfx1150`, ...). The mirrors in
`RjArith.Api.Dual` therefore call the ordinary entry's mirror on the frame of that C call
(`forward`): the same operands by name, except where the C call passes another pointer (`Arg`:
FMAC and DOT2ACC pass `d` as the accumulator, the gfx1150 literal forms a filled array, BITOP2 a
zero array, the gfx1150 MUL_DX9_ZERO slot its `trapsts` as the gfx12 entry's `excp_flag_user`),
and the controls as the ordinary entry takes them (`Controls`). The three upstream
prologues are the builders:

- `rdna` (`dual.cpp`, RDNA3/RDNA4 VOPDXY): Compatibility resolves to strict, reserved modes are
  rejected, and nonzero `instruction_flags` (VOPDXY encodes no modifiers or DPP) give the
  ordinary entry's own error from an empty-EXEC call with zero controls, else `INVALID_FLAGS`;
  otherwise the ordinary entry runs with zero controls;
- `gfx1150` (`dual_gfx1150.cpp`): nonzero `instruction_flags` are `INVALID_FLAGS` before anything
  else; otherwise the ordinary entry runs on the unchanged flags;
- `gfx1250` (`dual_gfx1250.cpp`, CDNA5 VOPD3, `execute`): controls outside the slot's encoded
  modifiers give the ordinary entry's error from an empty-EXEC call with zero controls, else
  `INVALID_FLAGS`; otherwise the ordinary entry runs with the controls.

Two bodies compute more: the gfx12 MUL in Compatibility (`mulGfx12`) and the gfx1150 MUL_DX9_ZERO
with output flushing (`mulDx9ZeroGfx1150`); their lane functions are in `RjArith.Amdgpu.Dual`.
The `_eq` theorems below state each builder's success path as the ordinary entry's mirror;
`forward_complete` states a forwarded call on a complete frame as the ordinary entry's mirror on
the complete frame of the forwarded operands, which the entry theorems of `RjArith.Api.Dual`
instantiate with each slot's operand list.
-/
namespace RjArith.Amdgpu.Dual
open RjArith

/-- How the ordinary entry point takes its controls: the `instruction_flags` argument, or the
value parameter `mode` (`rj_arith_v_min_i32_w32`, `rj_arith_v_max_i32_w32`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:466 @ e74d2436 -/
inductive Controls where
  | inst
  | mode
  deriving DecidableEq, Repr

/-- What the forwarded C call passes for one operand of the ordinary entry point, when it is not
the dual call's operand of the same name.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:62-95 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1250.cpp:210-213 @ e74d2436 -/
inductive Arg where
  /-- The dual call's operand `src` as an input of the ordinary entry, the same storage (`d` as
  the FMAC/DOT2ACC accumulator). -/
  | alias (src : String)
  /-- The dual call's operand `src` as an output of the ordinary entry, the same storage: that
  output comes back under `src` (the gfx1150 MUL_DX9_ZERO slot passes its `trapsts` as the gfx12
  entry's `excp_flag_user`). -/
  | output (src : String)
  /-- A Wave32 array whose words all hold the dual call's scalar `src` (`uint32_t literals[32]`
  filled with `literal`). -/
  | broadcast (src : String)
  /-- A zero-initialised Wave32 array (`const uint32_t zero[32] = {}`). -/
  | zeros
  deriving DecidableEq, Repr

/-- One operand of the forwarded frame: its name, its value (`none`: absent from the record), the
operand whose storage outside the record it reads, and whether the ordinary entry's output of
that name is the dual call's operand `storage` (`Arg.output`).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:479-483 @ e74d2436 -/
structure Bound where
  name : String
  op : Option Operand
  storage : String
  back : Bool

/-- The operands `args` binds, read from the dual call's frame `f` (a broadcast reads its scalar).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:74-79 @ e74d2436 -/
def bindArgs (f : Frame) (args : List (String × Arg)) : Except RjError (List Bound) :=
  args.mapM fun (p, arg) => match arg with
    | .alias src => pure ⟨p, f.find? src, src, false⟩
    | .output src => pure ⟨p, f.find? src, src, true⟩
    | .broadcast src => do
      let x ← f.word src 32
      pure ⟨p, some (.ofVgpr (Vector.replicate 32 x)), p, false⟩
    | .zeros => pure ⟨p, some (.ofVgpr (Vector.replicate 32 (0 : BitVec 32))), p, false⟩

/-- The operands of the forwarded call: the bound ones, then every other operand of `ops` by name.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:479-487 @ e74d2436 -/
def forwardedOps (bound : List Bound) (ops : List (String × Operand)) :
    List (String × Operand) :=
  bound.filterMap (fun b => b.op.map (b.name, ·)) ++
    ops.filter fun (k, _) => !(bound.any (·.name == k))

/-- The frame of the forwarded call: `flags`, EXEC and the controls (`instruction_flags`, or the
operand `mode`) as given, and the forwarded operands. Storage outside the record of an alias is
its source's.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:479-487 @ e74d2436 -/
def retargetEntry (f : Frame) (ctl : Controls) (bound : List Bound) (flags : BitVec 64)
    (exec : Option Nat) (inst : BitVec 64) : Frame :=
  let ops := forwardedOps bound f.operands
  { flags, exec? := exec
    instructionFlags? := if ctl = .inst then some inst else none
    operands := if ctl = .inst then ops else ("mode", .ofWord inst) :: ops
    fill := f.fill.map fun g k i => match bound.find? (·.name == k) with
      | some b => g b.storage i
      | none => g k i }

/-- An output under another name.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:113 @ e74d2436 -/
def renameOutput {n : Nat} (name : String) : Output n → Output n
  | .vgprs o => .vgprs { o with name }
  | .word o => .word { o with name }
  | .elems o => .elems { o with name }
  | .status _ r => .status name r
  | .struct _ fs => .struct name fs

/-- The renaming of the ordinary entry's outputs back to the dual call's operands: the pairs
(ordinary name, dual name) of the outputs bound by `Arg.output`.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:113 @ e74d2436 -/
def backs (bound : List Bound) : List (String × String) :=
  bound.filterMap fun b => if b.back then some (b.name, b.storage) else none

/-- A result with the outputs named by `pairs` (ordinary name, dual name) renamed.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:113 @ e74d2436 -/
def renameOut (pairs : List (String × String)) (m : MirrorOut) : MirrorOut :=
  ⟨m.lanes, m.outs.map fun o => match pairs.lookup o.name with
    | some name => renameOutput name o
    | none => o⟩

/-- Call the ordinary entry point's mirror `target` as the dual body does: `flags`, EXEC `exec`
and controls `inst`, the operands of `f` with `args` bound; outputs bound by `Arg.output` come
back under the dual call's name.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:479-487 @ e74d2436 -/
def forward (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (flags : BitVec 64)
    (exec : Option Nat) (inst : BitVec 64) (f : Frame) : Except RjError MirrorOut := do
  let bound ← bindArgs f args
  let m ← target (retargetEntry f ctl bound flags exec inst)
  return renameOut (backs bound) m

/-- RDNA3/RDNA4 VOPDXY (`dual.cpp`): resolve Compatibility to strict and reject reserved modes;
nonzero `instruction_flags` return the ordinary entry's error from an empty-EXEC call with zero
controls, else `INVALID_FLAGS`; otherwise the ordinary entry runs with zero controls.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:20-31 @ e74d2436 -/
def rdna (target : Mirror) (ctl : Controls) (args : List (String × Arg)) : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst != 0 then
    let _ ← forward target ctl args flags (some 0) 0 f
    throw .invalidFlags
  forward target ctl args flags f.exec? 0 f

/-- gfx1150 (`dual_gfx1150.cpp`): nonzero `instruction_flags` are `INVALID_FLAGS` before anything
else; otherwise the ordinary entry runs on the unchanged flags with zero controls.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:11-19 @ e74d2436 -/
def gfx1150 (target : Mirror) (ctl : Controls) (args : List (String × Arg)) : Mirror := fun f => do
  if (← f.instructionFlags) != 0 then throw .invalidFlags
  forward target ctl args f.flags f.exec? 0 f

/-- gfx1250 CDNA5 VOPD3 (`execute`): controls outside `allowed` (the modifiers the slot encodes)
return the ordinary entry's error from an empty-EXEC call with zero controls, else
`INVALID_FLAGS`; otherwise the ordinary entry runs with the controls, on the unchanged flags.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1250.cpp:17-27 @ e74d2436 -/
def gfx1250 (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (allowed : BitVec 64) :
    Mirror := fun f => do
  let inst ← f.instructionFlags
  if inst &&& ~~~allowed != 0 then
    let _ ← forward target ctl args f.flags (some 0) 0 f
    throw .invalidFlags
  forward target ctl args f.flags f.exec? inst f

/-! ## Result plumbing of the two computing bodies -/

/-- The words of the one-VGPR output `name` of a Wave32 result (`none` when the result has no such
output or another wave size).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:159-162 @ e74d2436 -/
def vgpr32? (m : MirrorOut) (name : String) : Option (Vgpr 32) :=
  m.outs.findSome? fun o => match o with
    | .vgprs o =>
      if o.name == name then
        if h : m.lanes = 32 then (o.rep.toArray[0]?).map (Vector.cast h) else none
      else none
    | _ => none

/-- The result with status output `name` set to `x` (`none` when it has no such output).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:177 @ e74d2436 -/
def withStatus? (m : MirrorOut) (name : String) (x : BitVec 32) : Option MirrorOut :=
  if m.outs.any (fun o => match o with | .status n _ => n == name | _ => false) then
    some ⟨m.lanes, m.outs.map fun o => match o with
      | .status n r => if n == name then .status n x else .status n r
      | o => o⟩
  else none

/-- The result with every word `w` of lane `i` of VGPR output `name` replaced by `g i w`, the
freedom map unchanged (`none` when it has no such output).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:126-131 @ e74d2436 -/
def mapVgpr? (m : MirrorOut) (name : String) (g : Nat → BitVec 32 → BitVec 32) :
    Option MirrorOut :=
  if m.outs.any (fun o => match o with | .vgprs o => o.name == name | _ => false) then
    some ⟨m.lanes, m.outs.map fun o => match o with
      | .vgprs o =>
        if o.name == name then
          .vgprs { o with rep := o.rep.map fun v => Vector.ofFn fun i => g i.val v[i] }
        else .vgprs o
      | o => o⟩
  else none

/-- An internal inconsistency of a forwarded result (unreachable for the registered targets). -/
private def missing (what : String) : RjError :=
  .notTranslated s!"dual: the forwarded result has no {what}"

/-- gfx12 `V_DUAL_MUL_F32`: the `rdna` prologue; outside Compatibility, or with an empty EXEC,
the ordinary gfx12 MUL `target` on the resolved flags. In Compatibility the ordinary MUL runs on
the resolved (strict) flags into a staging buffer without status storage, so aliased operands
cannot destroy the classifier's inputs; the staged active lanes become `d`, and the inherited
FMA causes of `a × b + ±0` against them (`mulCompatCauses`) are ORed into `excp_flag_user`.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:142-180 @ e74d2436 -/
def mulGfx12 (target : Mirror) : Mirror := fun f => do
  let compatibility := f.flags &&& semanticsMask == semCompatibility
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst != 0 then
    let _ ← forward target .inst [] flags (some 0) 0 f
    throw .invalidFlags
  let exec ← f.exec 32
  if !compatibility || exec == 0 then forward target .inst [] flags f.exec? 0 f
  else
    let staged ← forward target .inst [] flags f.exec? 0 f
    let some results := vgpr32? staged "d" | throw (missing "VGPR output d")
    let a ← f.vgpr "a" 32
    let b ← f.vgpr "b" 32
    let old ← f.word "excp_flag_user" 32
    let causes := mulCompatCauses (GuestFp.ofFlags flags) exec a b results
    let some m := withStatus? staged "excp_flag_user" (old ||| causes)
      | throw (missing "status output excp_flag_user")
    return m

/-- gfx1150 `V_DUAL_MUL_DX9_ZERO_F32`: nonzero `instruction_flags` are `INVALID_FLAGS`; strict and
strict-with-status semantics are `UNSUPPORTED_SEMANTICS`; Loose, or no output flushing, is the
gfx12 dual entry `target` (its `excp_flag_user` is this call's `trapsts`, `args`). Otherwise
`target` runs without output flushing (the inherited native
multiply rounds first) and every active lane of its result is flushed (`flushDx9`); an empty EXEC
returns the unflushed result, which is the unchanged destination.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:99-133 @ e74d2436 -/
def mulDx9ZeroGfx1150 (target : Mirror) (args : List (String × Arg)) : Mirror := fun f => do
  if (← f.instructionFlags) != 0 then throw .invalidFlags
  let semantics := f.flags &&& semanticsMask
  if semantics == semStrict || semantics == semStrictWithFpStatus then
    throw .unsupportedSemantics
  if semantics == semLoose || f.flags &&& fpFlushOutputDenormals == 0 then
    forward target .inst args f.flags f.exec? 0 f
  else
    let m ← forward target .inst args (f.flags &&& ~~~fpFlushOutputDenormals) f.exec? 0 f
    let exec ← f.exec 32
    if exec == 0 then return m
    let some m := mapVgpr? m "d" (fun i w => if exec.getLsbD i then flushDx9 w else w)
      | throw (missing "VGPR output d")
    return m

/-! ## Lemmas: the success paths are the ordinary entry points -/

theorem throw_eq {ε α : Type} (e : ε) : (throw e : Except ε α) = .error e := rfl

theorem bind_ne_ok {ε α β : Type} (x : Except ε α) (g : α → Except ε β) (m : β)
    (hg : ∀ a, g a ≠ .ok m) : (x >>= g) ≠ .ok m := by
  cases x with
  | error e => intro h; cases h
  | ok a => exact hg a

theorem renameOut_nil (m : MirrorOut) : renameOut [] m = m := by
  obtain ⟨n, outs⟩ := m
  simp [renameOut]

theorem renameOut_nil_fun : renameOut [] = id := funext renameOut_nil

/-- Without bound operands and with `instruction_flags` controls, the forwarded frame is `f` with
the given flags, EXEC and controls. -/
theorem forward_nil (target : Mirror) (flags : BitVec 64) (exec : Option Nat) (inst : BitVec 64)
    (f : Frame) :
    forward target .inst [] flags exec inst f =
      target { f with flags, exec? := exec, instructionFlags? := some inst } := by
  obtain ⟨_, _, _, ops, fill⟩ := f
  have hf : ops.filter (fun _ => true) = ops := List.filter_eq_self.mpr (by simp)
  cases fill <;> simp [forward, bindArgs, retargetEntry, forwardedOps, backs, hf,
    renameOut_nil_fun]

theorem frame_inst_eq (f : Frame) (inst : BitVec 64) (h : f.instructionFlags? = some inst) :
    { f with flags := f.flags, exec? := f.exec?, instructionFlags? := some inst } = f := by
  obtain ⟨_, _, _, _, _⟩ := f
  simp_all

/-- Forwarding `f`'s own EXEC and controls without bound operands calls the ordinary entry on `f`
with the given flags. -/
theorem forward_nil_self (target : Mirror) (flags : BitVec 64) (f : Frame) (inst : BitVec 64)
    (h : f.instructionFlags? = some inst) :
    forward target .inst [] flags f.exec? inst f = target { f with flags } := by
  rw [forward_nil]
  obtain ⟨_, _, _, _, _⟩ := f
  simp_all

/-- A forwarded call on a complete frame (`Frame.complete`: no storage outside the record), given
its bindings `bound`: the ordinary entry's mirror on the complete frame of the forwarded operands
(`forwardedOps`), with the controls as it takes them, and its `Arg.output` results renamed back
(`backs`). -/
theorem forward_complete (target : Mirror) (ctl : Controls) (args : List (String × Arg))
    (flags : BitVec 64) (exec : Option Nat) (inst : BitVec 64) (fl : BitVec 64)
    (fi : Option (BitVec 64)) (fe : Option Nat) (ops : List (String × Operand))
    (bound : List Bound) (hb : bindArgs (.complete fl fi fe ops) args = .ok bound) :
    forward target ctl args flags exec inst (.complete fl fi fe ops) =
      renameOut (backs bound) <$> target (match ctl with
        | .inst => .complete flags (some inst) exec (forwardedOps bound ops)
        | .mode =>
          .complete flags none exec (("mode", .ofWord inst) :: forwardedOps bound ops)) := by
  simp only [forward, hb, Frame.ok_bind]
  cases ctl <;> simp [retargetEntry, Frame.complete]

/-- `rdna` with zero controls and valid resolved semantics is the forwarded call on the resolved
flags with zero controls. -/
theorem rdna_eq (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (f : Frame)
    (h : f.instructionFlags? = some 0)
    (hv : validateSemantics (resolveCompatibility f.flags semStrict) = .ok ()) :
    rdna target ctl args f =
      forward target ctl args (resolveCompatibility f.flags semStrict) f.exec? 0 f := by
  simp [rdna, resolveAndValidate, hv, Frame.instructionFlags, h, Frame.ok_bind]

/-- `rdna` never succeeds with nonzero `instruction_flags`. -/
theorem rdna_ne_ok (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (f : Frame)
    (inst : BitVec 64) (h : f.instructionFlags? = some inst) (hi : inst ≠ 0) (m : MirrorOut) :
    rdna target ctl args f ≠ .ok m := by
  simp only [rdna, resolveAndValidate, Frame.instructionFlags, h]
  cases validateSemantics (resolveCompatibility f.flags semStrict) with
  | error e => simp [Lane.error_bind]
  | ok u =>
    simp only [Frame.ok_bind, pure_bind]
    split
    · exact bind_ne_ok _ _ _ fun _ h => by cases h
    · simp_all

/-- `gfx1150` with zero controls is the forwarded call on the unchanged flags. -/
theorem gfx1150_eq (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (f : Frame)
    (h : f.instructionFlags? = some 0) :
    gfx1150 target ctl args f = forward target ctl args f.flags f.exec? 0 f := by
  simp [gfx1150, Frame.instructionFlags, h, Frame.ok_bind]

/-- `gfx1150` never succeeds with nonzero `instruction_flags`. -/
theorem gfx1150_ne_ok (target : Mirror) (ctl : Controls) (args : List (String × Arg)) (f : Frame)
    (inst : BitVec 64) (h : f.instructionFlags? = some inst) (hi : inst ≠ 0) (m : MirrorOut) :
    gfx1150 target ctl args f ≠ .ok m := by
  simp only [gfx1150, Frame.instructionFlags, h, Frame.ok_bind]
  split
  · intro h; cases h
  · simp_all

/-- `gfx1250` with controls inside `allowed` is the forwarded call with those controls. -/
theorem gfx1250_eq (target : Mirror) (ctl : Controls) (args : List (String × Arg))
    (allowed : BitVec 64) (f : Frame) (inst : BitVec 64) (h : f.instructionFlags? = some inst)
    (ha : inst &&& ~~~allowed = 0) :
    gfx1250 target ctl args allowed f = forward target ctl args f.flags f.exec? inst f := by
  simp [gfx1250, Frame.instructionFlags, h, ha, Frame.ok_bind]

/-- `gfx1250` never succeeds with controls outside `allowed`. -/
theorem gfx1250_ne_ok (target : Mirror) (ctl : Controls) (args : List (String × Arg))
    (allowed : BitVec 64) (f : Frame) (inst : BitVec 64) (h : f.instructionFlags? = some inst)
    (ha : inst &&& ~~~allowed ≠ 0) (m : MirrorOut) :
    gfx1250 target ctl args allowed f ≠ .ok m := by
  simp only [gfx1250, Frame.instructionFlags, h]
  simp only [Frame.ok_bind]
  split
  · exact bind_ne_ok _ _ _ fun _ h => by cases h
  · simp_all

/-- Outside Compatibility, `mulGfx12` with zero controls is the ordinary gfx12 MUL on the resolved
flags (after reading EXEC). This covers the forwarding paths only: in Compatibility (with a
nonempty EXEC) the result is the staged MUL with the inherited classifier's causes ORed into
`excp_flag_user`, which `mulCompatLane_examples` and the vectors check, not this theorem. -/
theorem mulGfx12_eq (target : Mirror) (f : Frame) (h : f.instructionFlags? = some 0)
    (hc : f.flags &&& semanticsMask ≠ semCompatibility)
    (hv : validateSemantics (resolveCompatibility f.flags semStrict) = .ok ()) :
    mulGfx12 target f =
      (f.exec 32 >>= fun _ =>
        target { f with flags := resolveCompatibility f.flags semStrict }) := by
  simp [mulGfx12, resolveAndValidate, hv, Frame.instructionFlags, h, hc, Frame.ok_bind, forward_nil]

/-- Strict modes of the gfx1150 MUL_DX9_ZERO slot are unsupported (with zero controls). -/
theorem mulDx9ZeroGfx1150_strict (target : Mirror) (args : List (String × Arg)) (f : Frame)
    (h : f.instructionFlags? = some 0)
    (hs : f.flags &&& semanticsMask = semStrict ∨
      f.flags &&& semanticsMask = semStrictWithFpStatus) :
    mulDx9ZeroGfx1150 target args f = .error .unsupportedSemantics := by
  rcases hs with hs | hs <;>
    simp [mulDx9ZeroGfx1150, Frame.instructionFlags, h, hs, Frame.ok_bind, throw_eq,
      Lane.error_bind]

/-- Without output flushing (and outside the strict modes) the gfx1150 MUL_DX9_ZERO slot is the
forwarded call of the gfx12 dual entry on the unchanged flags. This covers the forwarding path
only (and `mulDx9ZeroGfx1150_strict` the strict modes): with output flushing outside Loose the
result is the forwarded call without flushing, then `flushDx9` on every active lane, which
`flushDx9_eq`, `flushDx9_examples` and the vectors check, not this theorem. -/
theorem mulDx9ZeroGfx1150_eq (target : Mirror) (args : List (String × Arg)) (f : Frame)
    (h : f.instructionFlags? = some 0)
    (hs : f.flags &&& semanticsMask ≠ semStrict ∧
      f.flags &&& semanticsMask ≠ semStrictWithFpStatus)
    (hf : f.flags &&& fpFlushOutputDenormals = 0) :
    mulDx9ZeroGfx1150 target args f = forward target .inst args f.flags f.exec? 0 f := by
  simp [mulDx9ZeroGfx1150, Frame.instructionFlags, h, hs.1, hs.2, hf, Frame.ok_bind]

end RjArith.Amdgpu.Dual
