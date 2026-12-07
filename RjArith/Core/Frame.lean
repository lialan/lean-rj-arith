-- SPDX-License-Identifier: MIT
import RjArith.Core.Output

/-!
# Call frames and the mirror calling convention

A `Frame` is one call of an rj-arith entry point as vector format v1 records it
(`docs/vector-format.md`): `flags`, `instruction_flags`, the EXEC argument and every operand by
its C parameter name (inputs, and the pre-call contents of outputs). A `Mirror` maps a frame to
the entry point's result:

```
Mirror := Frame → Except RjError MirrorOut
```

Mirrors read operands with the accessors below. Each accessor states the shape the entry point
declares (`f.vgprs "a" 32 2`: two VGPRs of 32 lanes) and fails with `RjError.badFrame` when the
frame holds something else, so a malformed record or a mirror that misreads its entry can never
pass as a result.

## Storage outside the record

Vector records hold exact extents: an operand holds the prefix of VGPRs or elements that the
reference execution accessed, `[]` when it accessed none (EXEC 0, early errors) and `null` for a
null pointer. Mirrors are written against the full declared shape and may decode every operand
before validating, as their kernels take whole operands. `Frame.fill` says what an accessor
returns for storage outside the record:

- `fill = none` (strict): reading it is `badFrame`;
- `fill = some g`: word `i` of operand `name` (flat index: `reg * lanes + lane` for VGPRs, the
  element index for arrays, 0 for a single word) reads as `g name i`.

A test runner first calls a mirror strictly; only if that fails with `badFrame` does it call it
again with stand-in storage, twice with different `g`, and require the two results to agree on
everything the record observes (the reference did not read that storage, so its result does not
depend on it) and outputs outside the record to equal their stand-in (the reference did not write
them). Operands missing from the record entirely (status storage in modes 0..2) read the same way.
Proofs use frames whose operands are complete, where `fill` is never consulted.
-/
namespace RjArith

/-- One operand of a call record (vector format v1, "Values").
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:92-101 @ e74d2436 -/
inductive Operand where
  /-- A VGPR operand (`uint32_t *const *`, `const uint32_t *const *`): VGPR-major lane words. -/
  | vgprs (regs : Array (Array (BitVec 32)))
  /-- A value parameter (`uint16_t`/`uint32_t`/`uint64_t`, e.g. `controls`, `mode`, `literal`)
  or the pointee of a scalar pointer (carry, masks, SCC, status). -/
  | word (value : Nat)
  /-- An element array behind a `uint32_t *` (per-lane arrays, SGPR files, scales). -/
  | elems (values : Array Nat)
  /-- A struct (`rj_arith_bvh_controls`, ...): named fields, each an operand. -/
  | struct (fields : List (String × Operand))
  /-- A struct array (`rj_arith_bvh_ray` per lane, ...). -/
  | structs (items : Array (List (String × Operand)))
  /-- A string that is not a number. No v1 entry-point parameter has one; test-only entries
  (`__test_nan_freedom`'s `format`) do. -/
  | text (s : String)
  /-- `[]`: a multi-element operand the reference did not access. -/
  | empty
  /-- A null pointer. -/
  | null
  deriving Inhabited

/-- One call of an entry point: `flags`, the `instruction_flags` and EXEC arguments when the
entry point has them, and named operands. `fill` gives storage outside the record (module
docstring). Mirrors read the optional control words with `Frame.instructionFlags` and
`Frame.exec`, which fail with `badFrame` when the record lacks them. -/
structure Frame where
  flags : BitVec 64 := 0
  /-- The `instruction_flags` argument, `none` for entry points without one. -/
  instructionFlags? : Option (BitVec 64) := none
  /-- The EXEC argument as recorded, `none` for entry points without one; `Frame.exec n` reads it
  at the entry's wave width. -/
  exec? : Option Nat := none
  operands : List (String × Operand) := []
  fill : Option (String → Nat → Nat) := none

/-- An entry-point mirror: the C-ABI-shaped Lean counterpart of one `rj_arith_*` function. -/
abbrev Mirror := Frame → Except RjError MirrorOut

namespace Frame

private def bad {α : Type} (msg : String) : Except RjError α := .error (.badFrame msg)

private def countWords (k : Nat) (what : String) : String :=
  if k == 1 then s!"1 {what}" else s!"{k} {what}s"

/-- The operand called `name`, if the record has one. -/
def find? (f : Frame) (name : String) : Option Operand := f.operands.lookup name

/-- Word `i` of operand `name` outside the record. -/
def standIn (f : Frame) (name : String) (i : Nat) : Except RjError Nat :=
  match f.fill with
  | some g => .ok (g name i)
  | none => bad s!"operand {name}: word {i} is outside the record"

/-- Whether operand `name` is a null pointer (also `false` when the record lacks it). -/
def isNull (f : Frame) (name : String) : Bool :=
  match f.find? name with
  | some .null => true
  | _ => false

/-- Whether the record has operand `name` (status storage is absent in modes 0..2). -/
def has (f : Frame) (name : String) : Bool := (f.find? name).isSome

/-- The EXEC argument as an `n`-bit mask (`exec_mask` of a Wave32 or Wave64 entry point). -/
def exec (f : Frame) (n : Nat) : Except RjError (BitVec n) :=
  match f.exec? with
  | some x => if x < 2 ^ n then .ok (BitVec.ofNat n x) else bad s!"exec: '{hexNat x}' exceeds {n} bits"
  | none => bad "exec: the record has no EXEC argument"

/-- The `instruction_flags` argument. -/
def instructionFlags (f : Frame) : Except RjError (BitVec 64) :=
  match f.instructionFlags? with
  | some x => .ok x
  | none => bad "instruction_flags: the record has no instruction_flags argument"

/-- VGPR operand `name` as `regs` VGPRs of `n` lanes. The record may hold fewer VGPRs (exact
extents); the rest is storage outside the record. -/
def vgprs (f : Frame) (name : String) (n regs : Nat) : Except RjError (Vector (Vgpr n) regs) := do
  let recorded : Array (Array (BitVec 32)) ← match f.find? name with
    | some (.vgprs v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not a VGPR operand"
  if recorded.size > regs then
    bad s!"operand {name}: expected at most {countWords regs "VGPR"}, got {recorded.size}"
  let regsOut ← (List.range regs).mapM fun r => do
    if h : r < recorded.size then
      let v := recorded[r]
      if hv : v.size = n then pure (⟨v, hv⟩ : Vgpr n)
      else bad s!"operand {name}: expected {n} lanes, got {v.size}"
    else
      match f.fill with
      | some g => pure (Vector.ofFn fun i : Fin n => BitVec.ofNat 32 (g name (r * n + i.val)))
      | none => bad s!"operand {name}: VGPR {r} is outside the record"
  if h : regsOut.length = regs then pure ⟨regsOut.toArray, by simpa using h⟩
  else bad s!"operand {name}: internal VGPR count"

/-- One-VGPR operand `name` of `n` lanes. -/
def vgpr (f : Frame) (name : String) (n : Nat) : Except RjError (Vgpr n) := do
  return (← f.vgprs name n 1)[0]

/-- Scalar word `name` of `w` bits: a value parameter or the pointee of a scalar pointer. A null
or missing pointer is storage outside the record (its stand-in is cut to `w` bits). -/
def word (f : Frame) (name : String) (w : Nat) : Except RjError (BitVec w) := do
  match f.find? name with
  | some (.word x) =>
    if x < 2 ^ w then pure (BitVec.ofNat w x)
    else bad s!"operand {name}: '{hexNat x}' exceeds {w} bits"
  | some .null | none => return BitVec.ofNat w (← f.standIn name 0)
  | some _ => bad s!"operand {name}: not a scalar word"

/-- Element array `name` as `count` elements of `w` bits; the record may hold a prefix. -/
def elems (f : Frame) (name : String) (w count : Nat) : Except RjError (Vector (BitVec w) count) := do
  let recorded : Array Nat ← match f.find? name with
    | some (.elems v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not an element array"
  if recorded.size > count then
    bad s!"operand {name}: expected at most {countWords count "element"}, got {recorded.size}"
  let xs ← (List.range count).mapM fun i => do
    if h : i < recorded.size then
      let x := recorded[i]
      if x < 2 ^ w then pure (BitVec.ofNat w x)
      else bad s!"operand {name}: element {i} '{hexNat x}' exceeds {w} bits"
    else return BitVec.ofNat w (← f.standIn name i)
  if h : xs.length = count then pure ⟨xs.toArray, by simpa using h⟩
  else bad s!"operand {name}: internal element count"

/-- Struct operand `name` as a frame of its fields (field `x` of `name` is operand `x`; storage
outside the record is that of `name.x`). -/
def struct (f : Frame) (name : String) : Except RjError Frame :=
  let sub (fields : List (String × Operand)) : Frame :=
    { operands := fields, fill := f.fill.map fun g k i => g s!"{name}.{k}" i }
  match f.find? name with
  | some (.struct fields) => .ok (sub fields)
  | some .null | none => .ok (sub [])
  | some _ => bad s!"operand {name}: not a struct"

/-- Struct-array operand `name` as `count` frames; the record may hold a prefix. -/
def structs (f : Frame) (name : String) (count : Nat) : Except RjError (Vector Frame count) := do
  let recorded : Array (List (String × Operand)) ← match f.find? name with
    | some (.structs v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not a struct array"
  if recorded.size > count then
    bad s!"operand {name}: expected at most {countWords count "struct"}, got {recorded.size}"
  let item (j : Nat) : Frame :=
    { operands := recorded.getD j [], fill := f.fill.map fun g k i => g s!"{name}[{j}].{k}" i }
  return Vector.ofFn fun j : Fin count => item j.val

/-- Text operand `name` (test-only entries). -/
def text (f : Frame) (name : String) : Except RjError String :=
  match f.find? name with
  | some (.text s) => .ok s
  | _ => bad s!"operand {name}: not text"

/-! ### Complete frames, for proofs -/

/-- A frame whose operands are complete one-VGPR operands: what a proof about a VALU mirror
starts from (`fill` is never consulted). -/
def ofVgprs {n : Nat} (flags inst : BitVec 64) (exec : BitVec n) (ops : List (String × Vgpr n)) :
    Frame :=
  { flags, instructionFlags? := some inst, exec? := some exec.toNat,
    operands := ops.map fun (k, v) => (k, .vgprs #[v.toArray]) }

@[simp] theorem ofVgprs_flags {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (ops : List (String × Vgpr n)) : (ofVgprs flags inst exec ops).flags = flags := rfl

theorem instructionFlags_ofVgprs {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (ops : List (String × Vgpr n)) : (ofVgprs flags inst exec ops).instructionFlags = .ok inst :=
  rfl

/-- A complete one-VGPR operand reads as itself. -/
theorem vgpr_of_find {f : Frame} {name : String} {n : Nat} {v : Vgpr n}
    (h : f.find? name = some (.vgprs #[v.toArray])) : f.vgpr name n = .ok v := by
  simp [vgpr, vgprs, h, List.range_succ, bind, Except.bind, pure, Except.pure]

theorem exec_ofVgprs {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (ops : List (String × Vgpr n)) : (ofVgprs flags inst exec ops).exec n = .ok exec := by
  simp [ofVgprs, Frame.exec, exec.isLt]

theorem vgpr_ofVgprs {n : Nat} (flags inst : BitVec 64) (exec : BitVec n)
    (ops : List (String × Vgpr n)) (name : String) (v : Vgpr n) (h : ops.lookup name = some v) :
    (ofVgprs flags inst exec ops).vgpr name n = .ok v := by
  apply vgpr_of_find
  simp only [ofVgprs, find?]
  induction ops with
  | nil => simp at h
  | cons p ps ih =>
    obtain ⟨k, w⟩ := p
    simp only [List.map, List.lookup] at h ⊢
    cases hnk : name == k
    · simp only [hnk] at h ⊢; exact ih h
    · simp only [hnk, Option.some.injEq] at h ⊢; rw [h]

end Frame

/-! ## Registries -/

/-- `mirrors% [f, g]` is the registry list `[("f", f), ("g", g)]`: each mirror under its own
declaration name, so a registered name cannot disagree with the mirror it names. -/
syntax "mirrors% " "[" ident,* "]" : term

macro_rules
  | `(mirrors% [$fs:ident,*]) => do
    let items ← fs.getElems.mapM fun (f : Lean.Ident) => do
      let name := match f.getId.eraseMacroScopes with
        | .str _ s => s
        | n => n.toString
      `(term| ($(Lean.Syntax.mkStrLit name), $f))
    `(term| [$items,*])

end RjArith
