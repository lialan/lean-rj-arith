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

/-- A complete VGPR operand (`regs` VGPRs of `n` lanes), for proofs and tests. -/
def Operand.ofVgprs {n r : Nat} (v : Vector (Vgpr n) r) : Operand :=
  .vgprs (v.toArray.map Vector.toArray)

/-- A complete one-VGPR operand. -/
def Operand.ofVgpr {n : Nat} (v : Vgpr n) : Operand := .ofVgprs #v[v]

/-- A complete scalar word. -/
def Operand.ofWord {w : Nat} (x : BitVec w) : Operand := .word x.toNat

/-- A complete element array. -/
def Operand.ofElems {w c : Nat} (v : Vector (BitVec w) c) : Operand :=
  .elems (v.toArray.map BitVec.toNat)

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
def standIn (fill : Option (String → Nat → Nat)) (name : String) (i : Nat) : Except RjError Nat :=
  match fill with
  | some g => .ok (g name i)
  | none => bad s!"operand {name}: word {i} is outside the record"

/-- Whether operand `name` is a null pointer (also `false` when the record lacks it). -/
def isNull (f : Frame) (name : String) : Bool :=
  match f.find? name with
  | some .null => true
  | _ => false

/-- Whether the record has operand `name` (status storage is absent in modes 0..2). -/
def has (f : Frame) (name : String) : Bool := (f.find? name).isSome

/-- An EXEC argument as an `n`-bit mask. -/
def readExec (exec? : Option Nat) (n : Nat) : Except RjError (BitVec n) :=
  match exec? with
  | some x => if x < 2 ^ n then .ok (BitVec.ofNat n x) else bad s!"exec: '{hexNat x}' exceeds {n} bits"
  | none => bad "exec: the record has no EXEC argument"

/-- The EXEC argument as an `n`-bit mask (`exec_mask` of a Wave32 or Wave64 entry point). -/
def exec (f : Frame) (n : Nat) : Except RjError (BitVec n) := readExec f.exec? n

theorem readExec_toNat {n : Nat} (x : BitVec n) : readExec (some x.toNat) n = .ok x := by
  simp [readExec, x.isLt]

/-- The `instruction_flags` argument. -/
def instructionFlags (f : Frame) : Except RjError (BitVec 64) :=
  match f.instructionFlags? with
  | some x => .ok x
  | none => bad "instruction_flags: the record has no instruction_flags argument"

/-! The accessors read an operand through these functions of the operand (`f.find? name`), so
that proofs rewrite a complete operand directly (`readVgprs_ofVgprs`, ...). -/

/-- `regs` VGPRs of `n` lanes from an operand. A complete operand is used as it is; otherwise the
record may hold a prefix (exact extents) and the rest is storage outside the record. -/
def readVgprs (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand)
    (n regs : Nat) : Except RjError (Vector (Vgpr n) regs) := do
  let recorded : Array (Array (BitVec 32)) ← match op with
    | some (.vgprs v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not a VGPR operand"
  if h : recorded.size = regs ∧ ∀ i (hi : i < recorded.size), recorded[i].size = n then
    return Vector.ofFn fun i => ⟨recorded[i.val]'(h.1 ▸ i.isLt), h.2 i.val (h.1 ▸ i.isLt)⟩
  if recorded.size > regs then
    bad s!"operand {name}: expected at most {countWords regs "VGPR"}, got {recorded.size}"
  let regsOut ← (List.range regs).mapM fun r => do
    if h : r < recorded.size then
      let v := recorded[r]
      if hv : v.size = n then pure (⟨v, hv⟩ : Vgpr n)
      else bad s!"operand {name}: expected {n} lanes, got {v.size}"
    else
      match fill with
      | some g => pure (Vector.ofFn fun i : Fin n => BitVec.ofNat 32 (g name (r * n + i.val)))
      | none => bad s!"operand {name}: VGPR {r} is outside the record"
  if h : regsOut.length = regs then pure ⟨regsOut.toArray, by simpa using h⟩
  else bad s!"operand {name}: internal VGPR count"

/-- A `w`-bit word from an operand; a null or missing pointer is storage outside the record (its
stand-in cut to `w` bits). -/
def readWord (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand)
    (w : Nat) : Except RjError (BitVec w) := do
  match op with
  | some (.word x) =>
    if x < 2 ^ w then pure (BitVec.ofNat w x)
    else bad s!"operand {name}: '{hexNat x}' exceeds {w} bits"
  | some .null | none => return BitVec.ofNat w (← standIn fill name 0)
  | some _ => bad s!"operand {name}: not a scalar word"

/-- `count` elements of `w` bits from an operand; the record may hold a prefix. -/
def readElems (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand)
    (w count : Nat) : Except RjError (Vector (BitVec w) count) := do
  let recorded : Array Nat ← match op with
    | some (.elems v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not an element array"
  if h : recorded.size = count ∧ ∀ i (hi : i < recorded.size), recorded[i] < 2 ^ w then
    return Vector.ofFn fun i => BitVec.ofNat w (recorded[i.val]'(h.1 ▸ i.isLt))
  if recorded.size > count then
    bad s!"operand {name}: expected at most {countWords count "element"}, got {recorded.size}"
  let xs ← (List.range count).mapM fun i => do
    if h : i < recorded.size then
      let x := recorded[i]
      if x < 2 ^ w then pure (BitVec.ofNat w x)
      else bad s!"operand {name}: element {i} '{hexNat x}' exceeds {w} bits"
    else return BitVec.ofNat w (← standIn fill name i)
  if h : xs.length = count then pure ⟨xs.toArray, by simpa using h⟩
  else bad s!"operand {name}: internal element count"

/-- Element `i` of `w` bits from an operand: a data-dependent read (BVH `nodes`) of an array the
record holds a prefix of. -/
def readElem (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand)
    (w i : Nat) : Except RjError (BitVec w) := do
  let recorded : Array Nat ← match op with
    | some (.elems v) => pure v
    | some .empty | some .null | none => pure #[]
    | some _ => bad s!"operand {name}: not an element array"
  if h : i < recorded.size then
    let x := recorded[i]
    if x < 2 ^ w then pure (BitVec.ofNat w x)
    else bad s!"operand {name}: element {i} '{hexNat x}' exceeds {w} bits"
  else return BitVec.ofNat w (← standIn fill name i)

/-- The fields of a struct operand as a frame (field `x` of `name` is operand `x`; storage outside
the record is that of `name.x`). -/
def readStruct (fill : Option (String → Nat → Nat)) (name : String) (op : Option Operand) :
    Except RjError Frame :=
  let sub (fields : List (String × Operand)) : Frame :=
    { operands := fields, fill := fill.map fun g k i => g s!"{name}.{k}" i }
  match op with
  | some (.struct fields) => .ok (sub fields)
  | some .null | none => .ok (sub [])
  | some _ => bad s!"operand {name}: not a struct"

/-- VGPR operand `name` as `regs` VGPRs of `n` lanes (`readVgprs`). -/
def vgprs (f : Frame) (name : String) (n regs : Nat) : Except RjError (Vector (Vgpr n) regs) :=
  readVgprs f.fill name (f.find? name) n regs

/-- One-VGPR operand `name` of `n` lanes. -/
def vgpr (f : Frame) (name : String) (n : Nat) : Except RjError (Vgpr n) := do
  return (← f.vgprs name n 1)[0]

/-- Scalar word `name` of `w` bits: a value parameter or the pointee of a scalar pointer
(`readWord`). -/
def word (f : Frame) (name : String) (w : Nat) : Except RjError (BitVec w) :=
  readWord f.fill name (f.find? name) w

/-- Element array `name` as `count` elements of `w` bits (`readElems`). -/
def elems (f : Frame) (name : String) (w count : Nat) : Except RjError (Vector (BitVec w) count) :=
  readElems f.fill name (f.find? name) w count

/-- Element `i` of element array `name`, for data-dependent reads (`readElem`). -/
def elem (f : Frame) (name : String) (w i : Nat) : Except RjError (BitVec w) :=
  readElem f.fill name (f.find? name) w i

/-- Struct operand `name` as a frame of its fields (`readStruct`). -/
def struct (f : Frame) (name : String) : Except RjError Frame :=
  readStruct f.fill name (f.find? name)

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

/-! ### Complete frames, for proofs

A proof about a mirror starts from a complete frame: `Frame.complete flags inst exec ops`, whose
operands are built with `Operand.ofVgprs` (any number of VGPRs), `Operand.ofVgpr`,
`Operand.ofWord`, `Operand.ofElems` and `Operand.struct` (fields built the same way). The
tactic `frame_simp [mirror, ...]` rewrites every accessor on such a frame to its operand, so a
mirror's `_eq` theorem is usually `by frame_simp [mirror]`. -/

/-- A frame of complete operands. -/
def complete (flags : BitVec 64) (inst : Option (BitVec 64)) (exec : Option Nat)
    (ops : List (String × Operand)) : Frame :=
  { flags, instructionFlags? := inst, exec? := exec, operands := ops }

/-- A complete frame of one-VGPR operands (most VALU entry points). -/
def ofVgprs {n : Nat} (flags inst : BitVec 64) (exec : BitVec n) (ops : List (String × Vgpr n)) :
    Frame :=
  complete flags (some inst) (some exec.toNat) (ops.map fun (k, v) => (k, .ofVgpr v))

theorem flags_complete (flags : BitVec 64) (inst : Option (BitVec 64)) (exec : Option Nat)
    (ops : List (String × Operand)) : (complete flags inst exec ops).flags = flags := rfl

theorem find?_complete (flags : BitVec 64) (inst : Option (BitVec 64)) (exec : Option Nat)
    (ops : List (String × Operand)) (name : String) :
    (complete flags inst exec ops).find? name = ops.lookup name := rfl

theorem fill_complete (flags : BitVec 64) (inst : Option (BitVec 64)) (exec : Option Nat)
    (ops : List (String × Operand)) : (complete flags inst exec ops).fill = none := rfl

theorem instructionFlags_complete (flags inst : BitVec 64) (exec : Option Nat)
    (ops : List (String × Operand)) :
    (complete flags (some inst) exec ops).instructionFlags = .ok inst := rfl

theorem exec_complete {n : Nat} (flags : BitVec 64) (inst : Option (BitVec 64)) (exec : BitVec n)
    (ops : List (String × Operand)) :
    (complete flags inst (some exec.toNat) ops).exec n = .ok exec := by
  simp [complete, Frame.exec, readExec_toNat]

theorem readVgprs_ofVgprs {n r : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (v : Vector (Vgpr n) r) : readVgprs fill name (some (.ofVgprs v)) n r = .ok v := by
  have h : (v.toArray.map Vector.toArray).size = r ∧
      ∀ i (hi : i < (v.toArray.map Vector.toArray).size),
        (v.toArray.map Vector.toArray)[i].size = n := by simp
  simp only [readVgprs, Operand.ofVgprs, bind, Except.bind, pure, Except.pure, dite_eq_left h]
  congr 1
  apply Vector.ext
  intro i hi
  apply Vector.ext
  intro j hj
  simp

theorem readWord_ofWord {w : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (x : BitVec w) : readWord fill name (some (.ofWord x)) w = .ok x := by
  simp [readWord, Operand.ofWord, x.isLt, pure, Except.pure]

theorem readElems_ofElems {w c : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (v : Vector (BitVec w) c) : readElems fill name (some (.ofElems v)) w c = .ok v := by
  have h : (v.toArray.map BitVec.toNat).size = c ∧
      ∀ i (hi : i < (v.toArray.map BitVec.toNat).size),
        (v.toArray.map BitVec.toNat)[i] < 2 ^ w := by simp [BitVec.isLt]
  simp only [readElems, Operand.ofElems, bind, Except.bind, pure, Except.pure, dite_eq_left h]
  congr 1
  apply Vector.ext
  intro i hi
  simp

theorem readElem_ofElems {w c : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (v : Vector (BitVec w) c) (i : Nat) (hi : i < c) :
    readElem fill name (some (.ofElems v)) w i = .ok v[i] := by
  simp only [readElem, Operand.ofElems, bind, Except.bind, pure, Except.pure]
  have hl := (v[i]'hi).isLt
  simp [hi, hl]

theorem readStruct_struct (fill : Option (String → Nat → Nat)) (name : String)
    (fields : List (String × Operand)) :
    readStruct fill name (some (.struct fields)) =
      .ok { operands := fields, fill := fill.map fun g k i => g s!"{name}.{k}" i } := rfl

/-- A struct array the record holds completely reads back as frames of its items' fields, on a
frame without storage outside the record (`fill` is `none`, as for `Frame.complete`). -/
theorem structs_structs {count : Nat} (f : Frame) (name : String)
    (items : Vector (List (String × Operand)) count)
    (h : f.find? name = some (.structs items.toArray)) (hf : f.fill = none) :
    f.structs name count = .ok (items.map fun fields => ({ operands := fields } : Frame)) := by
  simp only [structs, h, hf, bind, Except.bind, pure, Except.pure]
  simp
  apply Vector.ext
  intro j hj
  simp

theorem ok_map {ε α β : Type} (x : α) (f : α → β) :
    (f <$> Except.ok x : Except ε β) = Except.ok (f x) := rfl

theorem ok_bind {ε α β : Type} (x : α) (f : α → Except ε β) :
    (Except.ok x >>= f : Except ε β) = f x := rfl

theorem singleton_zero {α : Type} (x : α) : (#v[x])[0] = x := rfl

theorem vgpr_eq (f : Frame) (name : String) (n : Nat) :
    f.vgpr name n = (fun v => v[0]) <$> f.vgprs name n 1 := by
  simp only [vgpr]
  cases f.vgprs name n 1 <;> rfl

end Frame

/-! ## Simp set for complete frames -/

/-- `frame_simp [t, ...]`: `simp` with the accessor lemmas of complete frames
(`Frame.complete`, `Frame.ofVgprs`), plus the given terms (usually the mirror). -/
syntax (name := frameSimp) "frame_simp" (" [" term,* "]")? : tactic

macro_rules
  | `(tactic| frame_simp) => `(tactic| frame_simp [])
  | `(tactic| frame_simp [$ts,*]) => do
    let fixed ← #[``RjArith.Frame.vgpr_eq, ``RjArith.Frame.vgprs, ``RjArith.Frame.word,
        ``RjArith.Frame.elems, ``RjArith.Frame.elem, ``RjArith.Frame.struct,
        ``RjArith.Frame.ofVgprs, ``RjArith.Operand.ofVgpr, ``RjArith.Frame.complete,
        ``RjArith.Frame.find?, ``RjArith.Frame.exec, ``RjArith.Frame.instructionFlags,
        ``RjArith.Frame.readExec_toNat, ``RjArith.Frame.readVgprs_ofVgprs, ``RjArith.Frame.readWord_ofWord,
        ``RjArith.Frame.readElems_ofElems, ``RjArith.Frame.readElem_ofElems,
        ``RjArith.Frame.readStruct_struct, ``RjArith.Frame.ok_bind, ``RjArith.Frame.ok_map,
        ``RjArith.Frame.singleton_zero, ``List.lookup, ``List.map].mapM fun n => `(Lean.Parser.Tactic.simpLemma| $(Lean.mkIdent n):ident)
    let extra ← ts.getElems.mapM fun t => `(Lean.Parser.Tactic.simpLemma| $t:term)
    `(tactic| simp [$(fixed ++ extra),*])

/-! Every operand kind of a complete frame reads back as itself. -/

example (x : BitVec 32) (v : Vector (Vgpr 32) 4) (e : Vector (BitVec 32) 3) (m : BitVec 64)
    (exec : BitVec 32) (inst : BitVec 64) :
    (do
      let f := Frame.complete 0x20000 (some inst) (some exec.toNat)
        [("literal", .ofWord x), ("a", .ofVgprs v), ("scale", .ofElems e),
         ("controls", .struct [("mode", .ofWord m)])]
      let ctl ← f.struct "controls"
      return (← f.instructionFlags, ← f.exec 32, ← f.word "literal" 32, ← f.vgprs "a" 32 4,
        ← f.elems "scale" 32 3, ← f.elem "scale" 32 2, ← ctl.word "mode" 64) :
      Except RjError _) =
      .ok (inst, exec, x, v, e, e[2], m) := by
  frame_simp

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
