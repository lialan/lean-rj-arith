-- SPDX-License-Identifier: MIT
import Std.Data.HashMap
import RjArith
import RjArithTest.Json

/-!
Generic replay of vector format v1 records (`docs/vector-format.md`) against the mirror registry
(`docs/lean_library_design.md`, "Mirror calling convention").

Per record: format checks (canonical hex no wider than its parameter, CPU level 0, known keys,
`src` present, outputs in `out` only when `rc` is 0); the entry's mirror from the registry (none:
`notTranslated`); checks against the entry's declaration in `inventory/db/entry_points.jsonl`
(`in` holds exactly its operands, status storage optional; `out` only its outputs; `exec` and
`instruction_flags` present iff declared, `exec` no wider than declared; VGPRs have the entry's
wave size); then a `Frame` of the record and the mirror's result:

1. The mirror runs on the frame with strict extents. Unless that fails with `badFrame`, its result
   is compared with the record.
2. For successful active calls, require recorded extents or a separate check of the read set
   before relying on stand-ins. Agreement of two samples alone cannot justify an omission.
3. Otherwise the record lacks storage the mirror reads (exact extents: `[]` for unaccessed
   operands, `null` pointers, prefixes). The mirror runs twice with stand-in storage, zeros and a
   pattern. Both results must agree on everything the record observes, since the reference did
   not read that storage; otherwise the operand whose stand-in changes the result is named
   ("absent although lanes are active"). Each result is then compared with the record.

Comparison: `rc` exactly; on success the outputs by name, each in the allowed set of the mirror's
representative (`Output.allowed`, NaN freedom). Parts of an output the record does not hold
(shorter extent) must be unchanged: equal to the pre-call value the mirror read.

With `Ctx.exactNan` (`rjtest --exact-nan`) every output is compared without NaN freedom
(`ExactNan.mirrorOut`: bit for bit, `ExactNan.allowed_iff`). A record that fails only that way,
and passes the loose comparison, is a `nanFree` outcome: its outputs differ from the mirror's
only in the NaN bits of free elements.
-/
namespace RjArithTest
open RjArith

/-! ## Hex values -/

/-- A canonical hex string (`0x`, lowercase digits, no leading zeros) of at most `bits` bits. -/
def parseHex (bits : Nat) (what s : String) : Except String Nat := do
  unless s.startsWith "0x" do throw s!"{what}: '{s}' lacks the 0x prefix"
  let t := s.drop 2
  if t.isEmpty then throw s!"{what}: '{s}' has no digits"
  if s.length > 3 && s.startsWith "0x0" then throw s!"{what}: '{s}' has leading zeros"
  let n ← t.foldl (init := .ok 0) fun acc ch => do
    let n ← acc
    let v ← if '0' ≤ ch ∧ ch ≤ '9' then pure (ch.toNat - '0'.toNat)
      else if 'a' ≤ ch ∧ ch ≤ 'f' then pure (ch.toNat - 'a'.toNat + 10)
      else throw s!"{what}: '{s}' is not lowercase hexadecimal"
    pure (n * 16 + v)
  if n ≥ 2 ^ bits then throw s!"{what}: '{s}' exceeds {bits} bits"
  return n

def limit32 : Nat := 2 ^ 32
def limit64 : Nat := 2 ^ 64

/-- A 32-bit hex lane word, built without reducing modulo `2 ^ 32` (it is checked smaller). -/
def word32 (what : String) (j : JV) : Except String (BitVec 32) :=
  match j with
  | .hex n => if h : n < limit32 then .ok (BitVec.ofNatLT n h)
      else .error s!"{what}: '{hexNat n}' exceeds 32 bits"
  | .str s => (BitVec.ofNat 32 ·) <$> parseHex 32 what s
  | _ => .error s!"{what}: expected a hex string"

/-- A hex value of at most `bits` bits. -/
def hexOf (bits : Nat) (what : String) : JV → Except String Nat
  | .hex n => if n < (if bits == 32 then limit32 else if bits == 64 then limit64 else 2 ^ bits)
      then .ok n else .error s!"{what}: '{hexNat n}' exceeds {bits} bits"
  | .str s => parseHex bits what s
  | _ => .error s!"{what}: expected a hex string"

def getVal (j : JV) (k : String) : Except String JV :=
  match j.get? k with
  | some v => .ok v
  | none => .error s!"property not found: {k}"

def natVal (j : JV) (k : String) : Except String Nat := do
  match ← getVal j k with
  | .num raw => match raw.toNat? with
    | some n => pure n
    | none => throw s!"{k}: '{raw}' is not a natural number"
  | _ => throw s!"{k}: expected a number"

def strVal (j : JV) (k : String) : Except String String := do
  match ← getVal j k with
  | .str s => pure s
  | .hex n => pure (hexNat n)
  | _ => throw s!"{k}: expected a string"

def objOf (what : String) (j : JV) : Except String JV :=
  match j with
  | .obj _ => .ok j
  | _ => .error s!"{what}: expected an object"

def countWords (k : Nat) (what : String) : String :=
  if k == 1 then s!"1 {what}" else s!"{k} {what}s"

def hexBits {w : Nat} (x : BitVec w) : String := hexNat x.toNat

/-! ## Entry declarations -/

/-- An operand parameter of an entry point: C type, name and inventory role (`vgpr_in`,
`vgpr_out`, `scalar_in`, `scalar_out`, `status_out`). -/
structure Param where
  ctype : String
  name : String
  role : String

/-- What `inventory/db/entry_points.jsonl` declares about an entry point. -/
structure Sig where
  wave : Option Nat
  exec : Option Nat
  hasInst : Bool
  params : Array Param

def outputRoles : List String := ["vgpr_out", "scalar_out", "status_out"]

/-- Status storage, present in a record only when the call accessed it (modes 3 and 7): role
`status_out`, and the CDNA status words `fp_status`/`state` (role `scalar_out` in the inventory),
as the recorder classifies them (`tools/gen_probe.py`, `STATUS_LIKE`). -/
def Param.isStatus (p : Param) : Bool :=
  p.role == "status_out" || p.name == "fp_status" || p.name == "state"

/-- The declaration on one line of `entry_points.jsonl` (bytes `[s, e)`): the entry name and its
`Sig`. -/
def parseSigLine (buf : ByteArray) (s e : Nat) : Except String (String × Sig) := do
  let j ← parseJV buf s e
  let entry ← strVal j "entry"
  let wave := match j.get? "wave" with
    | some (.num raw) => raw.toNat?
    | _ => none
  let ps ← match ← getVal j "params" with
    | .arr ps => pure ps
    | _ => throw "params: expected a list"
  let mut exec := none
  let mut hasInst := false
  let mut params := #[]
  for p in ps do
    let .arr #[.str ctype, .str name, .str role] := p
      | throw s!"{entry}: malformed parameter"
    if role == "exec" then exec := some (if ctype.endsWith "uint64_t" then 64 else 32)
    else if role == "instruction_flags" then hasInst := true
    else if role != "flags" then params := params.push { ctype, name, role }
  pure (entry, { wave, exec, hasInst, params })

/-- Whether bytes `[i, i + lit.size)` of `b` (below `stop`) are `lit`. -/
def bytesAt (b : ByteArray) (stop i : Nat) (lit : ByteArray) : Bool :=
  i + lit.size ≤ stop && (List.range lit.size).all fun k => b.get! (i + k) == lit.get! k

/-- The entry name of an inventory line of the usual shape `{"entry": "NAME",` (any whitespace,
`,` or `}` after the name; no escapes in the name), read without parsing the line; `none` for
any other shape. A line that parses has that name as its `entry` (a second `entry` key is a
duplicate-key error). -/
def quickEntry? (b : ByteArray) (s e : Nat) : Option String := do
  let i := Parse.skipWs b e s
  guard (i < e && b.get! i == 123)
  let i := Parse.skipWs b e (i + 1)
  guard (bytesAt b e i "\"entry\"".toUTF8)
  let i := Parse.skipWs b e (i + 7)
  guard (i < e && b.get! i == 58)
  let i := Parse.skipWs b e (i + 1)
  guard (i < e && b.get! i == 34)
  let n := findByte b 34 e (i + 1)
  guard (n < e && findByte b 92 n (i + 1) == n)
  let k := Parse.skipWs b e (n + 1)
  guard (k < e && (b.get! k == 44 || b.get! k == 125))
  if let some m := Parse.canonicalHex b (i + 1) n then return hexNat m
  String.fromUTF8? (b.extract (i + 1) n)

/-- An inventory line: its bytes, or its declaration when it was parsed while indexing. -/
inductive SigLine where
  | raw (s e : Nat)
  | parsed (sig : Sig)

/-- `entry_points.jsonl`, indexed by entry name; declarations are parsed on first use
(`Inventory.require`). -/
structure Inventory where
  path : System.FilePath
  buf : ByteArray
  index : Std.HashMap String SigLine

/-- Read and index `entry_points.jsonl`: each non-empty line by its entry name (`quickEntry?`), the
last line of a name winning; a line of another shape is parsed now, and an error on such a line
is reported now (the last one), as `path: error`. -/
def Inventory.load (path : System.FilePath) : IO Inventory := do
  let buf ← IO.FS.readBinFile path
  let mut index : Std.HashMap String SigLine := {}
  let mut bad : Option String := none
  let mut s := 0
  while s < buf.size do
    let e := findByte buf 10 buf.size s
    if s != e then
      match quickEntry? buf s e with
      | some name => index := index.insert name (.raw s e)
      | none =>
        match parseSigLine buf s e with
        | .ok (entry, sig) => index := index.insert entry (.parsed sig)
        | .error err => bad := some err
    s := e + 1
  if let some err := bad then throw (IO.userError s!"{path}: {err}")
  return { path, buf, index }

/-- Add the declaration of the entry that record `j` names (`entry`, as `runRecord` reads it) to
`sigs` unless it is there or undeclared; a malformed declaration line is an error
`path: error`. -/
def Inventory.require (inv : Inventory) (sigs : IO.Ref (Std.HashMap String Sig)) (j : JV) :
    IO Unit := do
  let name? : Option String := match j.get? "entry" with
    | some (.str n) => some n
    | some (.hex n) => some (hexNat n)
    | _ => none
  let some name := name? | return
  if (← sigs.get).contains name then return
  match inv.index[name]? with
  | none => return
  | some (.parsed sig) => sigs.modify (·.insert name sig)
  | some (.raw s e) =>
    match parseSigLine inv.buf s e with
    | .ok (entry, sig) => sigs.modify (·.insert entry sig)
    | .error err => throw (IO.userError s!"{inv.path}: {err}")

/-! ## Frames -/

/-- The lane words of one VGPR. -/
def vgprWords (k : String) (x : JV) : Except String (Array (BitVec 32)) :=
  let what := s!"operand {k} lane word"
  match x with
  | .hexArr ws => ws.mapM (word32 what <| .hex ·)
  | .arr ws => ws.mapM (word32 what)
  | _ => .error s!"operand {k}: expected a list of VGPRs"

/-- Lane words of a VGPR operand: a list of VGPRs, each a list of 32-bit hex lane words. -/
def vgprsOf (lanes? : Option Nat) (k : String) (xs : Array JV) :
    Except String (Array (Array (BitVec 32))) := do
  let regs ← xs.mapM (vgprWords k)
  let lanes := lanes?.getD ((regs[0]?.map (·.size)).getD 0)
  for r in regs do
    unless r.size == lanes do throw s!"operand {k}: expected {lanes} lanes, got {r.size}"
  return regs

mutual
/-- An operand from its JSON value. Strings that are not canonical hex are rejected when the
entry has a declaration, and are `text` otherwise (test-only entries). -/
partial def operandOf (lanes? : Option Nat) (declared : Bool) (k : String) (j : JV) :
    Except String Operand := do
  match j with
  | .null => return .null
  | .hex n => return .word n
  | .str s => if declared then return .word (← parseHex 64 s!"operand {k}" s) else return .text s
  | .hexArr xs =>
    return .elems (← xs.mapM fun n =>
      if n < limit64 then pure n else throw s!"operand {k} element: '{hexNat n}' exceeds 64 bits")
  | .arr xs =>
    match xs[0]? with
    | none => return .empty
    | some (.arr _) | some (.hexArr _) => return .vgprs (← vgprsOf lanes? k xs)
    | some (.obj _) =>
      return .structs (← xs.mapM fun x => match x with
        | .obj kvs => fieldsOf lanes? declared k kvs
        | _ => throw s!"operand {k}: mixed struct array")
    | some _ => return .elems (← xs.mapM (hexOf 64 s!"operand {k} element"))
  | .obj kvs => return .struct (← fieldsOf lanes? declared k kvs)
  | _ => throw s!"operand {k}: not a vector format v1 value"

partial def fieldsOf (lanes? : Option Nat) (declared : Bool) (k : String)
    (kvs : Array (String × JV)) : Except String (List (String × Operand)) :=
  kvs.toList.mapM fun (f, v) => return (f, ← operandOf lanes? declared s!"{k}.{f}" v)
end

/-! ## Comparison -/

/-- Element format names, as in `docs/SPEC.md` §3. -/
def formatNames : List (String × ElemFormat) :=
  [("f16", .f16), ("bf16", .bf16), ("f32", .f32), ("f64", .f64), ("fp8_e4m3", .fp8E4M3),
   ("bf8_e5m2", .bf8E5M2), ("fp8_e4m3_fnuz", .fp8E4M3Fnuz), ("bf8_e5m2_fnuz", .bf8E5M2Fnuz),
   ("fp6", .fp6), ("fp4", .fp4), ("int", .int)]

def formatName (f : ElemFormat) : String :=
  ((formatNames.find? (·.2 == f)).map (·.1)).getD "?"

/-- Why `out` is outside the allowed set of `o`: the first lane and element that fail. -/
def explainOperand {n : Nat} (o : OutOperand n) (out : Vector (Vgpr n) o.layout.regs) :
    String := Id.run do
  let f := o.layout.fmt
  for i in List.finRange n do
    for e in List.range o.layout.count do
      let r := o.layout.elem o.rep i e
      let x := o.layout.elem out i e
      let free := o.free i e
      unless elemAllowed f free r x do
        let why := if !free then ""
          else if !f.isNaN r then "; Lean's element is not NaN"
          else "; the oracle's element is not NaN"
        return s!"operand {o.name} lane {i} element {e} ({formatName f}, " ++
          s!"{if free then "free" else "exact"}): Lean {hexBits r}, oracle {hexBits x}{why}"
    unless o.layout.rest out i == o.layout.rest o.rep i do
      return s!"operand {o.name} lane {i}: bits above the last whole element differ"
  return s!"operand {o.name}: not allowed"

/-- Why word `x` is outside the allowed set of `rep` (`wordAllowed`). -/
def explainWord (name : String) (fmt : ElemFormat) {w : Nat} (free : Nat → Bool)
    (rep x : BitVec w) : String := Id.run do
  for e in List.range (wordCount fmt w) do
    let r := wordElem fmt rep e
    let y := wordElem fmt x e
    unless elemAllowed fmt (free e) r y do
      let why := if !free e then ""
        else if !fmt.isNaN r then "; Lean's element is not NaN"
        else "; the oracle's element is not NaN"
      return s!"{name} element {e} ({formatName fmt}, " ++
        s!"{if free e then "free" else "exact"}): Lean {hexBits r}, oracle {hexBits y}{why}"
  return s!"{name}: Lean {hexBits rep}, oracle {hexBits x}"

/-- The first `k ≤ regs` VGPRs of a VGPR output, with the same format and freedom. -/
def _root_.RjArith.OutOperand.take {n : Nat} (o : OutOperand n) (k : Nat) (hk : k ≤ o.layout.regs) :
    OutOperand n :=
  { name := o.name, layout := ⟨o.layout.fmt, k⟩, free := o.free,
    rep := Vector.ofFn fun i : Fin k => o.rep[i.val]'(by omega) }

/-- The VGPRs of an observed output (`null` and `[]` hold none). -/
def observedVgprs (n : Nat) (k : String) (j : JV) : Except String (Array (Vgpr n)) := do
  match j with
  | .null => return #[]
  | .arr xs =>
    let regs ← vgprsOf (some n) k xs
    return regs.filterMap fun r => if h : r.size = n then some ⟨r, h⟩ else none
  | .hexArr _ => throw s!"out.{k}: expected a list of VGPRs"
  | _ => throw s!"out.{k}: expected a VGPR list"

/-- The words of an observed element array (`null` and `[]` hold none). -/
def observedElems (k : String) (j : JV) : Except String (Array (BitVec 32)) := do
  match j with
  | .null => return #[]
  | .arr xs => xs.mapM fun x => word32 s!"out.{k} element" x
  | .hexArr xs => xs.mapM fun x => word32 s!"out.{k} element" (.hex x)
  | _ => throw s!"out.{k}: expected an element list"

/-- Compare one output with its observed value `x`; `none` when allowed. The record holds a
prefix of a multi-element output; the rest must equal the pre-call value the frame gives. -/
def compareOne (frame : Frame) (n : Nat) (o : Output n) (x : JV) : Except String (Option String) := do
  match o with
  | .vgprs op =>
    let regs ← observedVgprs n op.name x
    let r := op.layout.regs
    let lean := countWords r "VGPR"
    if h : regs.size ≤ r then
      if regs.size < r then
        match frame.vgprs op.name n r with
        | .error _ => return some s!"operand {op.name}: Lean has {lean}, the oracle {countWords regs.size "VGPR"}"
        | .ok pre =>
          for v in [regs.size:r] do
            if hv : v < r then
              for i in List.finRange n do
                unless op.rep[v][i] == pre[v][i] do
                  return some (s!"operand {op.name} VGPR {v} lane {i}: not accessed by the " ++
                    s!"reference, but Lean changes {hexBits pre[v][i]} to {hexBits op.rep[v][i]}")
      let part := op.take regs.size h
      if hp : regs.size = part.layout.regs then
        let obs : Vector (Vgpr n) part.layout.regs := ⟨regs, hp⟩
        if part.rep == obs then return none
        if part.allowed obs then return none
        return some (explainOperand part obs)
      return some s!"operand {op.name}: internal size"
    else
      return some s!"operand {op.name}: Lean has {lean}, the oracle {countWords regs.size "VGPR"}"
  | .word ow =>
    match x with
    | .null =>
      match frame.word ow.name ow.width with
      | .ok pre => return if pre == ow.rep then none
          else some s!"operand {ow.name}: null pointer, but Lean writes {hexBits ow.rep}"
      | .error _ => return some s!"operand {ow.name}: null pointer, but Lean writes it"
    | _ =>
      let v ← hexOf 64 s!"out.{ow.name}" x
      if (Output.word (n := n) ow).allowed (.word v) then return none
      if v < 2 ^ ow.width then
        return some (explainWord s!"operand {ow.name}" ow.fmt ow.free ow.rep
          (BitVec.ofNat ow.width v))
      return some s!"operand {ow.name}: Lean {hexBits ow.rep}, oracle {hexNat v}"
  | .status name rep =>
    match x with
    | .null =>
      -- A null status pointer (upstream tests pass one where the call must not report): the
      -- reference did not access it, so the mirror must leave its storage unchanged.
      match frame.word name 32 with
      | .ok pre => return if pre == rep then none
          else some s!"status {name}: null pointer, but Lean changes {hexBits pre} to {hexBits rep}"
      | .error _ => return some s!"status {name}: null pointer, but Lean writes it"
    | _ =>
      let v ← hexOf 32 s!"out.{name}" x
      return if v == rep.toNat then none
        else some s!"status {name}: Lean {hexBits rep}, oracle {hexNat v}"
  | .struct name fs =>
    match x with
    | .null =>
      -- Not accessed: every field keeps its pre-call value.
      let unchanged : Except RjError Bool := do
        let sub ← frame.struct name
        fs.allM fun
          | .word ow => return (← sub.word ow.name ow.width) == ow.rep
          | .elems oe => return (← sub.elems oe.name 32 oe.rep.size).toArray == oe.rep
      return match unchanged with
        | .ok true => none
        | _ => some s!"operand {name}: null pointer, but Lean writes it"
    | .obj kvs =>
      for (k, _) in kvs do
        unless fs.any (·.name == k) do throw s!"out.{name}: unexpected field '{k}'"
      for f in fs do
        let some y := x.get? f.name | throw s!"out.{name}: missing field '{f.name}'"
        match f with
        | .word ow =>
          let v ← hexOf 64 s!"out.{name}.{ow.name}" y
          unless f.allowed (.word v) do
            if v < 2 ^ ow.width then
              return some (explainWord s!"operand {name}.{ow.name}" ow.fmt ow.free ow.rep
                (BitVec.ofNat ow.width v))
            return some s!"operand {name}.{ow.name}: Lean {hexBits ow.rep}, oracle {hexNat v}"
        | .elems oe =>
          let ws ← observedElems s!"{name}.{oe.name}" y
          unless f.allowed (.elems ws) do
            if ws.size != oe.rep.size then
              return some (s!"operand {name}.{oe.name}: Lean has {countWords oe.rep.size "element"}, " ++
                s!"the oracle {ws.size}")
            for i in List.range ws.size do
              let r := oe.rep.getD i 0
              let w := ws.getD i 0
              unless wordAllowed oe.fmt (oe.free i) r w do
                return some (explainWord s!"operand {name}.{oe.name} index {i}" oe.fmt (oe.free i) r w)
      return none
    | _ => throw s!"out.{name}: expected a struct"
  | .elems oe =>
    let ws ← observedElems oe.name x
    let c := oe.rep.size
    if ws.size > c then
      return some s!"operand {oe.name}: Lean has {countWords c "element"}, the oracle {ws.size}"
    if ws.size < c then
      match frame.elems oe.name 32 c with
      | .error _ =>
        return some s!"operand {oe.name}: Lean has {countWords c "element"}, the oracle {ws.size}"
      | .ok pre =>
        for i in List.range c do
          if ws.size ≤ i && oe.rep.getD i 0 != pre.toArray.getD i 0 then
            return some (s!"operand {oe.name} element {i}: not accessed by the reference, but " ++
              s!"Lean changes {hexBits (pre.toArray.getD i 0)} to {hexBits (oe.rep.getD i 0)}")
    let part : OutElems := { oe with rep := oe.rep.extract 0 ws.size }
    if part.allowed ws then return none
    for i in List.range ws.size do
      let r := part.rep.getD i 0
      let y := ws.getD i 0
      unless wordAllowed oe.fmt (oe.free i) r y do
        return some (explainWord s!"operand {oe.name} index {i}" oe.fmt (oe.free i) r y)
    return some s!"operand {oe.name}: not allowed"

/-- `none` when the outputs in `out` (every key but `rc`) are in the allowed set of `m`, matched
by name; every output of `m` must appear in `out`, and any other name only as a null pointer (an
optional output that the mirror does not return because upstream does not write through a null
pointer, such as `exec` of the scalar EXEC updates). -/
def compareOut (frame : Frame) (m : MirrorOut) (out : JV) : Except String (Option String) := do
  for k in out.keys do
    let nullPtr := match out.get? k with
      | some .null => true
      | _ => false
    unless k == "rc" || m.outs.any (·.name == k) || nullPtr do
      throw s!"out: unexpected operand '{k}'"
  for o in m.outs do
    match out.get? o.name, o with
    | some x, _ => if let some why ← compareOne frame m.lanes o x then return some why
    | none, .status name rep =>
      -- Status storage outside the record (modes 0..2 never access it): the mirror must leave
      -- it unchanged.
      match frame.word name 32 with
      | .ok pre => unless pre == rep do
          return some s!"status {name}: absent from the record, but Lean changes {hexBits pre} to {hexBits rep}"
      | .error _ => return some s!"status {name}: absent from the record, but Lean writes it"
    | none, _ => throw s!"out: missing operand '{o.name}'"
  return none

/-! ## Exact NaN comparison (`rjtest --exact-nan`) -/

namespace ExactNan

/-- A word or word-array field without free elements. -/
def field : OutField → OutField
  | .word o => .word { o with free := fun _ => false }
  | .elems o => .elems { o with free := fun _ _ => false }

/-- An output without NaN freedom: the same representative, every element exact. -/
def output {n : Nat} : Output n → Output n
  | .vgprs o => .vgprs { o with free := Freedom.exact }
  | .word o => .word { o with free := fun _ => false }
  | .elems o => .elems { o with free := fun _ _ => false }
  | .status name rep => .status name rep
  | .struct name fs => .struct name (fs.map field)

/-- A mirror result without NaN freedom. -/
def mirrorOut (m : MirrorOut) : MirrorOut := ⟨m.lanes, m.outs.map output⟩

theorem field_exact (f : OutField) : (field f).Exact := by
  cases f with
  | word o => intro _; rfl
  | elems o => intro _ _; rfl

theorem output_exact {n : Nat} (o : Output n) : (output o).Exact := by
  cases o with
  | vgprs o => intro _ _; rfl
  | word o => intro _; rfl
  | elems o => intro _ _; rfl
  | status => trivial
  | struct _ fs =>
    intro f hf
    obtain ⟨g, -, rfl⟩ := List.mem_map.1 hf
    exact field_exact g

theorem output_observed {n : Nat} (o : Output n) : (output o).observed = o.observed := by
  cases o with
  | struct _ fs =>
    simp only [output, Output.observed, List.map_map]
    congr 1
    apply List.map_congr_left
    intro f _
    cases f <;> rfl
  | _ => rfl

/-- Without NaN freedom a result allows exactly its representatives: every element, NaN or not,
compares bit for bit. -/
theorem allowed_iff (m : MirrorOut) (obs : List (Observed m.lanes)) :
    (mirrorOut m).Allowed obs ↔ obs = m.outs.map Output.observed := by
  rw [MirrorOut.allowed_exact (mirrorOut m) (fun o ho => ?_) obs]
  · simp [mirrorOut, List.map_map, Function.comp_def, output_observed]
  · obtain ⟨p, -, rfl⟩ := List.mem_map.1 ho
    exact output_exact p

end ExactNan

/-- Outcome of one record. `nanFree`: only under `--exact-nan`, a record that fails the exact
comparison but passes the loose one (its outputs differ from the mirror's only in the NaN bits of
free elements); `why` is the exact comparison's first difference. -/
inductive Outcome where
  | pass
  | fail (why : String)
  | notTranslated (why : String)
  | nanFree (why : String)

/-- Compare a mirror result with the record's `rc` and `out`; with `exact`, without NaN freedom
(`ExactNan.mirrorOut`). -/
def judge (frame : Frame) (r : Except RjError MirrorOut) (rc : Nat) (out : JV)
    (exact : Bool := false) : Except String Outcome := do
  match r with
  | .error (.notTranslated why) => return .notTranslated why
  | .error (.badFrame msg) => throw msg
  | .error e => return if e.code? == some rc then .pass else .fail s!"rc {repr e} vs {rc}"
  | .ok m =>
    if rc != 0 then return .fail s!"expected rc {rc}, Lean succeeded"
    match ← compareOut frame (if exact then ExactNan.mirrorOut m else m) out with
    | none => return .pass
    | some why => return .fail why

/-! ## Storage outside the record -/

/-- Number of VGPRs, elements or structs the record holds for an operand. -/
def extentOf : Option Operand → Nat
  | some (.vgprs r) => r.size
  | some (.elems e) => e.size
  | some (.structs s) => s.size
  | some (.word _) | some (.struct _) | some (.text _) => 1
  | _ => 0

/-- The part of a result the record observes: `rc`, or every output cut to the extent `out`
holds, as words. Two results the record cannot tell apart have equal views. -/
def recordedView (r : Except RjError MirrorOut) (out : JV) : List (String × Array Nat) :=
  match r with
  | .error e => [(s!"error {repr e}", #[])]
  | .ok m => m.outs.map fun o =>
    let held := match out.get? o.name with
      | some (.null) | none => 0
      | some j => j.size?.getD 1
    let words : Array Nat := match o with
      | .vgprs op => ((op.rep.toArray.extract 0 held).map fun v => v.toArray.map (·.toNat)).flatten
      | .word ow => if held == 0 then #[] else #[ow.rep.toNat]
      | .elems oe => (oe.rep.extract 0 held).map (·.toNat)
      | .status _ rep => if held == 0 then #[] else #[rep.toNat]
      | .struct _ fs => if held == 0 then #[] else (fs.map fun
          | .word ow => #[ow.rep.toNat]
          | .elems oe => oe.rep.map (·.toNat)).toArray.flatten
    (o.name, words)

/-- Stand-in storage: a 64-bit pattern that depends on the operand name and word index
(`(hash name * 0x100000001b3 + (i + 1) * 0x9e3779b97f4a7c15) mod 2^64`, `pattern_eq`), computed
with wrapping `UInt64` arithmetic. -/
def pattern (name : String) (i : Nat) : Nat :=
  (name.hash * 0x100000001b3 + (i + 1).toUInt64 * 0x9e3779b97f4a7c15).toNat

theorem pattern_eq (name : String) (i : Nat) :
    pattern name i = (name.hash.toNat * 0x100000001b3 + (i + 1) * 0x9e3779b97f4a7c15) % limit64 := by
  simp only [pattern, limit64, UInt64.toNat_add, UInt64.toNat_mul]
  simp [Nat.add_mod, Nat.mul_mod]

/-- `pattern` for operand `k` (and its fields), zeros elsewhere. -/
def patternOnly (k : String) (name : String) (i : Nat) : Nat :=
  if name == k || name.startsWith (k ++ ".") || name.startsWith (k ++ "[") then pattern name i
  else 0

/-- Run a mirror on a frame; see the module docstring for the strict and stand-in runs. `exact`
compares without NaN freedom (`judge`). -/
def runMirror (mirror : Mirror) (frame : Frame) (strict? : Option Sig) (rc : Nat) (out : JV) (exact : Bool := false) :
    Except String Outcome := do
  match mirror frame with
  | .error (.badFrame _) =>
    let f0 := { frame with fill := some fun _ _ => 0 }
    let fp := { frame with fill := some pattern }
    let r0 := mirror f0
    if let .error (.badFrame msg) := r0 then throw msg
    let rp := mirror fp
    let v0 := recordedView r0 out
    if recordedView rp out != v0 then
      for (k, op) in frame.operands do
        let rk := mirror { frame with fill := some (patternOnly k) }
        if recordedView rk out != v0 then
          let ext := extentOf (some op)
          let why := "the Lean result depends on it"
          if ext == 0 then
            if frame.exec?.getD 0 != 0 then
              return .fail s!"operand {k}: absent although lanes are active ({why})"
            return .fail s!"operand {k}: absent although {why}"
          return .fail s!"operand {k}: only {ext} recorded although the Lean result depends on more"
      return .fail ("the Lean result depends on storage outside the record " ++
        "(an operand missing from `in`?)")
    if let some sig := strict? then
      -- Retry with only the optional status words supplied. Any remaining missing
      -- storage needs independent evidence of the reference access extent.
      let status := sig.params.toList.filterMap fun p =>
        if p.isStatus && extentOf (frame.find? p.name) == 0 then some (p.name, Operand.word 0) else none
      if let .error (.badFrame msg) := mirror { frame with operands := status ++ frame.operands } then
        throw s!"{msg} (unverified extent)"
    match ← judge f0 r0 rc out exact with
    | .pass => judge fp rp rc out exact
    | o => return o
  | r => judge frame r rc out exact

/-! ## Records -/

/-- Mirrors and declarations a run uses. `testOnly` entries (with their required `src.test`) have
no declaration. `exactNan`: compare without NaN freedom (`rjtest --exact-nan`). -/
structure Ctx where
  registry : Std.HashMap String Mirror
  sigs : Std.HashMap String Sig
  testOnly : List (String × String)
  exactNan : Bool := false
  recordedExtents : Bool := false

def topKeys : List String :=
  ["v", "entry", "flags", "instruction_flags", "exec", "in", "out", "src"]

/-- Integer pointer arrays in the v1 recorder (`gen_wrappers.describe`). Other mutable
integer pointers hold one scalar, including status storage. -/
def arrayParam (entry : String) (p : Param) : Bool :=
  p.ctype == "const uint32_t *" || p.ctype == "const void *" ||
    (p.name == "d" && (entry.startsWith "rj_arith_s_movreld" ||
      entry.startsWith "rj_arith_s_movrelsd" ||
      entry.startsWith "rj_arith_v_perm_b32_uniform_" ||
      entry == "rj_arith_v_add_lshl_u32_s_v_2_w32" ||
      entry == "rj_arith_v_cndmask_b32_inplace_ones_w32"))

/-- Fields of the graphics structs in vector format v1. Count zero denotes a scalar. -/
def structFields : String → List (String × Nat × Nat)
  | "const rj_arith_image_gradients *" =>
    [("dx",64,3), ("dy",64,3), ("rounding",32,4), ("unbounded",32,0)]
  | "const rj_arith_image_lod_controls *" =>
    [("extents",32,3), ("dimensions",32,0), ("max_anisotropy",32,0), ("bias",64,0),
     ("min_lod",64,0), ("max_lod",64,0), ("resident_min_lod",64,0), ("first_level",32,0),
     ("last_level",32,0), ("mip_filter",32,0), ("perf_mip",32,0), ("perf_mod",32,0)]
  | "const rj_arith_bvh_ray *" =>
    [("origin",32,3), ("direction",32,3), ("inverse",32,3), ("extent",32,0),
     ("flags",32,0), ("node_type",32,0)]
  | "const rj_arith_bvh_controls *" =>
    [("grow",32,0), ("sort",32,0), ("sort_enabled",32,0), ("barycentrics",32,0),
     ("pointer_flags",32,0)]
  | "rj_arith_image_footprint *" => [("fixed",32,6), ("norms",32,2), ("lods",32,2)]
  | _ => []

def checkStruct (p : Param) (x : JV) : Except String Unit := do
  let fields := structFields p.ctype
  let xs ← if p.name == "quad_inputs" || p.name == "rays" then
      match x with
      | .arr xs => pure xs
      | _ => throw s!"operand {p.name}: expected a struct array"
    else pure #[x]
  for item in xs do
    let .obj kvs := item | throw s!"operand {p.name}: expected a struct"
    for (name, bits, count) in fields do
      let what := s!"operand {p.name}.{name}"
      let some v := item.get? name | throw s!"{what}: missing field"
      if count == 0 then discard <| hexOf bits what v
      else
        let some vs := v.elems? | throw s!"{what}: expected an array"
        unless vs.size == count do throw s!"{what}: expected {count} words"
        for w in vs do discard <| hexOf bits what w
    unless kvs.size == fields.length do throw s!"operand {p.name}: unexpected field"

/-- Validate the declared width before mirror selection, even for untouched storage and
calls returning an error. A value parameter cannot be a null pointer. -/
def checkScalar (entry : String) (p : Param) (x : JV) : Except String Unit := do
  unless p.role == "scalar_in" || outputRoles.contains p.role && p.role != "vgpr_out" do return
  if x.isNull && p.role != "scalar_in" then return
  let what := s!"operand {p.name}"
  if arrayParam entry p then
    match x with
    | .hexArr xs =>
      for n in xs do discard <| hexOf 32 what (.hex n)
    | .arr xs =>
      for v in xs do discard <| hexOf 32 what v
    | _ => throw s!"{what}: expected a word array"
  else if p.ctype.contains "rj_arith_" then checkStruct p x
  else
    let bits := if p.ctype == "uint16_t" then 16
                else if p.ctype.startsWith "uint64_t" then 64 else 32
    discard <| hexOf bits what x

/-- Check `in`, `out` and the top-level control keys against the entry's declaration. -/
def checkSig (entry : String) (sig : Sig) (j inp out : JV) (flags rc : Nat) : Except String Unit := do
  match sig.exec, (j.get? "exec").isSome with
  | some _, false => throw "vector: missing key 'exec'"
  | none, true => throw "vector: unexpected key 'exec'"
  | _, _ => pure ()
  match sig.hasInst, (j.get? "instruction_flags").isSome with
  | true, false => throw "vector: missing key 'instruction_flags'"
  | false, true => throw "vector: unexpected key 'instruction_flags'"
  | _, _ => pure ()
  for k in inp.keys do
    unless sig.params.any (·.name == k) do throw s!"in: unexpected key '{k}'"
  for p in sig.params do
    let output := outputRoles.contains p.role && !p.ctype.startsWith "const "
    if rc == 0 && p.isStatus then
      let mode := flags >>> 16 &&& 7
      if (mode == 3 || mode == 7 || (out.get? p.name).isSome) && (inp.get? p.name).isNone then
        throw s!"in: missing key '{p.name}'"
    if let some x := out.get? p.name then
      unless output do throw s!"out: unexpected key '{p.name}'"
      if p.role == "vgpr_out" && !x.isNull then
        let .arr xs := x | throw s!"out.{p.name}: expected a VGPR list"
        discard <| vgprsOf sig.wave p.name xs
      else checkScalar entry p x
    else if rc == 0 && output && (!p.isStatus || (inp.get? p.name).isSome) then
      throw s!"out: missing key '{p.name}'"
    if let some x := inp.get? p.name then
      if p.role == "vgpr_in" || p.role == "vgpr_out" then
        match x with
        | .null | .arr #[] => pure ()
        | .arr xs => match xs[0]? with
          | some (.hexArr _) | some (.arr _) => pure ()
          | _ => throw s!"operand {p.name}: expected a VGPR list"
        | _ => throw s!"operand {p.name}: expected a VGPR list"
      else checkScalar entry p x
    else unless p.isStatus do
      throw s!"in: missing key '{p.name}'"
  if rc == 0 then
    for k in out.keys do
      unless k == "rc" || sig.params.any (fun p => p.name == k && outputRoles.contains p.role) do
        throw s!"out: unexpected key '{k}'"

/-- An output has the same extent in `in` and `out` (vector format v1, "Extents"). -/
def checkExtents (inp out : JV) : Except String Unit := do
  for k in out.keys do
    if k == "rc" then continue
    let (some a, some b) := (inp.get? k, out.get? k) | continue
    let state (j : JV) : String := if j.isNull then "null" else "present"
    unless a.isNull == b.isNull do throw s!"out.{k}: {state b} although in.{k} is {state a}"
    if let (some x, some y) := (a.size?, b.size?) then
      unless x == y do throw s!"out.{k}: extent {y} differs from in.{k} extent {x}"

/-- `src.extents` agrees with `in`: an operand with a recorded extent `e` holds exactly `e`
VGPRs, elements or structs (one for a scalar pointee or struct), so an operand the reference
accessed is present and not null. BVH `nodes` count `node_stride`-byte records, so they hold
`e * node_stride / 4` words. Records without `src.extents` (generated vectors) are not checked. -/
def checkSrcExtents (src inp : JV) (exec : Nat) : Except String Unit := do
  let some (.obj exts) := src.get? "extents" | return
  for (k, ej) in exts do
    let e ← match ej with
      | .num raw => match raw.toNat? with
        | some n => pure n
        | none => throw s!"src.extents.{k}: '{raw}' is not a natural number"
      | .null => pure 0
      | _ => throw s!"src.extents.{k}: expected a number"
    let held : Nat := match inp.get? k with
      | none | some .null => 0
      | some j => j.size?.getD 1
    let want := if k == "nodes" then
        match inp.get? "node_stride" with
        | some (.hex stride) => (e * stride + 3) / 4
        | _ => e
      else e
    unless held == want do
      if held == 0 then
        if exec != 0 then
          throw s!"operand {k}: absent although lanes are active (src.extents records {e})"
        throw s!"operand {k}: absent although src.extents records {e}"
      throw s!"operand {k}: extent {held} differs from src.extents {e}"

/-- Route a marker through DPP to distinguish reads of A from a constant zero.
Two sampled fills cannot establish this, e.g. AND can mask all differing bits. -/
def checkRoutedStorage (entry : String) (frame : Frame) : Except String Bool := do
  let some exec := frame.exec? | return false
  if exec == 0 then return true
  let relative := entry.startsWith "rj_arith_v_movrel"
  -- The RDNA unary F32 kernels dispatch DPP on A and write one register.
  let unary := ["trunc", "ceil", "rndne", "floor", "sqrt", "rcp", "rsq", "exp", "log", "fract"].any
    fun op => ["w32", "w64", "w32_gfx12", "w64_gfx12"].any
      fun wave => entry == s!"rj_arith_v_{op}_f32_{wave}"
  unless relative || unary || ["and", "or", "xor", "xnor", "not", "prng"].any
      (fun op => entry.startsWith s!"rj_arith_v_{op}_b") do return false
  let inst := frame.instructionFlags?.getD 0
  let mut writes := false
  for h in [0, 1] do
    let mask := BitVec.ofNat 32 (exec >>> (32 * h))
    if mask == 0 then continue
    let .ok (src, active) := Dpp.dispatch mask (Dpp.halfWaveFlags inst h)
      (Vector.replicate 32 1) (fun _ lanes a => .ok (a, lanes)) | return false
    if active == 0 then continue
    writes := true
    let readsA := (List.finRange 32).any fun i => active.getLsbD i.val && src[i] != 0
    if relative then
      -- The strict mirror already checks the selected source and destination indices.
      if readsA then return false
    else
      for (name, op) in frame.operands do
        if unary && name != "a" && name != "d" then continue
        if name == "a" && !readsA then continue
        if extentOf (some op) == 0 then throw s!"operand {name}: absent although lanes are active"
  if relative && writes then
    -- A is unused in both halves. The destination prefix is still required.
    let .ok count := frame.word "d_count" 32 | return false
    let .ok base := frame.word "d_base" 32 | return false
    let .ok m0 := frame.word "m0" 32 | return false
    let form : Lane.RelMoveForm :=
      if entry.contains "movrelsd_2" then .relsd2
      else if entry.contains "movrels_" then .rels else .reld
    if let some dst := Lane.relMoveDst count base (form.offsets m0).1 then
      if extentOf (frame.find? "d") ≤ dst then throw s!"operand d: missing VGPR {dst}"
  return true

/-- Outcome of one record; malformed records throw. -/
def runRecord (ctx : Ctx) (j : JV) : Except String Outcome := do
  let .obj top := j | throw "vector: not a JSON object"
  let version ← natVal j "v"
  if version != 1 then throw s!"unsupported vector format {version}"
  for (k, _) in top do
    unless topKeys.contains k do throw s!"vector: unexpected key '{k}'"
  let entry ← strVal j "entry"
  let flags ← hexOf 64 "flags" (← getVal j "flags")
  if flags % 16 != 0 then throw s!"flags: CPU level {flags % 16}, reference vectors are level 0"
  let src ← objOf "src" (← getVal j "src")
  let inp ← objOf "in" (← getVal j "in")
  let out ← objOf "out" (← getVal j "out")
  let rc ← natVal out "rc"
  if rc > 3 then throw s!"rc {rc} is not an rj-arith return code"
  if rc != 0 then
    for k in out.keys do
      unless k == "rc" do throw s!"out: unexpected key '{k}'"
  let testTag := ctx.testOnly.lookup entry
  if let some tag := testTag then
    match src.get? "test" with
    | some (.str t) => unless t == tag do
        throw s!"{entry} is test-only: src.test must be \"{tag}\""
    | _ => throw s!"{entry} is test-only: src.test must be \"{tag}\""
  -- Format checks against the declaration, for every record, translated or not.
  let sig? := ctx.sigs[entry]?
  if let some sig := sig? then checkSig entry sig j inp out flags rc
  else if testTag.isNone then throw s!"{entry}: not declared in inventory/db/entry_points.jsonl"
  let execBits := (sig?.bind (·.exec)).getD 64
  let exec ← (j.get? "exec").mapM (hexOf execBits "exec")
  let inst ← (j.get? "instruction_flags").mapM (hexOf 64 "instruction_flags")
  checkSrcExtents src inp (exec.getD 0)
  let lanes? := sig?.bind (·.wave)
  let operands ← inp.keys.toList.mapM fun k => do
    return (k, ← operandOf lanes? sig?.isSome k ((inp.get? k).getD .null))
  checkExtents inp out
  let some mirror := ctx.registry[entry]? | return .notTranslated s!"no mirror for {entry}"
  let frame : Frame := { flags := BitVec.ofNat 64 flags,
                         instructionFlags? := inst.map (BitVec.ofNat 64), exec? := exec, operands }
  let checked ← if rc == 0 then checkRoutedStorage entry frame else pure true
  let strict? := if checked || ctx.recordedExtents then none else sig?
  let outcome ← runMirror mirror frame strict? rc out ctx.exactNan
  -- Under `--exact-nan`, a failure that the loose comparison accepts differs only in NaN bits.
  let outcome ← match outcome with
    | .fail why =>
      if ctx.exactNan then
        match ← runMirror mirror frame strict? rc out with
        | .pass => pure (.nanFree why)
        | _ => pure outcome
      else pure outcome
    | o => pure o
  return outcome

end RjArithTest
