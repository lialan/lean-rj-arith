-- SPDX-License-Identifier: MIT
import Lean.Data.Json
import RjArith

/-!
JSONL test-vector runner for vector format v1 (`docs/vector-format.md`). One vector per line:
`{"v": 1, "entry", "flags", "instruction_flags", "exec", "in": {name: value}, "out": {"rc": n,
name: value}, "src": {...}}`. The runner rejects (as a failure) anything outside the format:
non-canonical hex (`0x`, lowercase, no leading zeros), values wider than their parameter, a
nonzero CPU level in `flags` (reference vectors are CPU level 0), unknown or missing keys, a
missing `src`, and outputs in `out` when `rc` is not 0.

A VGPR operand is a list of VGPRs, each a list of hex lane words. Extents are exact: an operand
the reference execution did not access is `[]`, and `null` is a null pointer from an upstream
test (validation errors and EXEC = 0 return before any operand access). Such an absent operand
reads as zeros; an absent destination passes only if Lean leaves it unchanged and `out` has
the same absent value.

Outputs are compared with the NaN-freedom relation (`docs/SPEC.md` §3, `RjArith/Core/NaN.lean`):
a vector passes when the oracle's output operands, matched by name, are in the allowed set of
the mirror's `MirrorOut` (`MirrorOut.allowed`). A mismatch names the operand, lane and element
and says whether the element was free. The test-only entry `__test_nan_freedom` exercises the
relation.
-/
namespace RjArithTest
open Lean RjArith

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

def field (bits : Nat) (j : Json) (k : String) : Except String Nat := do
  parseHex bits k (← j.getObjValAs? String k)

/-- Fail unless the object `j` has exactly the keys `want`. -/
def expectKeys (what : String) (j : Json) (want : List String) : Except String Unit := do
  let present := (← j.getObj?).keys
  for k in present do
    unless want.contains k do throw s!"{what}: unexpected key '{k}'"
  for k in want do
    unless present.contains k do throw s!"{what}: missing key '{k}'"

/-- One VGPR of `n` lanes from a list of hex lane words. -/
def vgprOf (n : Nat) (k : String) (words : Array String) : Except String (Vgpr n) := do
  let words ← words.mapM (parseHex 32 s!"operand {k} lane word")
  if h : words.size = n then
    return Vector.ofFn fun i => BitVec.ofNat 32 (words[i.val]'(by have := i.isLt; omega))
  else throw s!"operand {k}: expected {n} lanes, got {words.size}"

/-- A VGPR operand of at most one VGPR: `none` when absent (`null` or `[]`). -/
def vgprOpt (n : Nat) (j : Json) (k : String) : Except String (Option (Vgpr n)) := do
  let v ← j.getObjVal? k
  if v.isNull then return none
  let regs ← (← fromJson? (α := Array (Array String)) v).mapM (vgprOf n k)
  match regs.toList with
  | [] => return none
  | [r] => return some r
  | _ => throw s!"operand {k}: expected at most 1 VGPR, got {regs.size}"

/-- A VGPR operand of any number of VGPRs. -/
def vgprList (n : Nat) (j : Json) (k : String) : Except String (Array (Vgpr n)) := do
  (← fromJson? (α := Array (Array String)) (← j.getObjVal? k)).mapM (vgprOf n k)

def hexBits {w : Nat} (x : BitVec w) : String :=
  "0x" ++ String.ofList (Nat.toDigits 16 x.toNat)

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

def countVgprs (k : Nat) : String := if k == 1 then "1 VGPR" else s!"{k} VGPRs"

/-- `none` when the oracle's output operands are in the allowed set of the mirror result `m`
(`MirrorOut.allowed`); otherwise the first operand, lane and element outside it. `outs` holds
the oracle values by operand name: every operand of `m` must have one, and no other name may
appear. -/
def compareOut {n : Nat} (m : MirrorOut n) (outs : List (String × Array (Vgpr n))) :
    Except String (Option String) := do
  for (k, _) in outs do
    unless m.vgprs.any (·.name == k) do throw s!"out: unexpected operand '{k}'"
  let vals ← m.vgprs.mapM fun o => match outs.lookup o.name with
    | some a => pure a
    | none => throw s!"out: missing operand '{o.name}'"
  if m.allowed vals then return none
  for (o, a) in m.vgprs.zip vals do
    unless o.allowedArray a do
      if h : a.size = o.layout.regs then return some (explainOperand o ⟨a, h⟩)
      return some (s!"operand {o.name}: Lean has {countVgprs o.layout.regs}, " ++
        s!"the oracle {countVgprs a.size}")
  return some "outputs not allowed"

/-- `compareOut` on the operands of the JSON object `out`: every key except `rc`. -/
def compareOutJson {n : Nat} (m : MirrorOut n) (out : Json) : Except String (Option String) := do
  let keys := (← out.getObj?).keys.filter (· != "rc")
  compareOut m (← keys.mapM fun k => return (k, ← vgprList n out k))

/-- Test-only entry `__test_nan_freedom` (`tools/tests/test_rjtest_nan.py`), a stand-in mirror
for the comparison: its result is one operand `d` with representative `in.rep` (any number of
VGPRs of 1 to 64 lanes) in format `in.format`, and freedom `Freedom.written exec written`, where
bit `e` of `in.written` marks element `e` as written. `out.d` plays the oracle (matched by name,
like every output operand). Rejected unless
`src.test` is `"nan_freedom"`, so it cannot pass for an entry point. -/
def runNanFreedomTest (j : Json) : Except String (Option String) := do
  match (← j.getObjVal? "src").getObjValAs? String "test" with
  | .ok "nan_freedom" => pure ()
  | _ => throw "__test_nan_freedom is test-only: src.test must be \"nan_freedom\""
  expectKeys "vector" j ["v", "entry", "flags", "exec", "in", "out", "src"]
  let inp ← j.getObjVal? "in"
  let out ← j.getObjVal? "out"
  expectKeys "in" inp ["format", "written", "rep"]
  if (← field 64 j "flags") != 0 || (← out.getObjValAs? Nat "rc") != 0 then
    throw "__test_nan_freedom: flags and rc must be 0"
  let name ← inp.getObjValAs? String "format"
  let some fmt := formatNames.lookup name
    | throw s!"__test_nan_freedom: unknown format '{name}'"
  let repJ ← fromJson? (α := Array (Array String)) (← inp.getObjVal? "rep")
  let n := (repJ[0]?.map (·.size)).getD 0
  unless 0 < n && n ≤ 64 do throw "__test_nan_freedom: rep needs 1 to 64 lanes"
  let rep ← repJ.mapM (vgprOf n "rep")
  let exec ← field n j "exec"
  let written ← field 64 inp "written"
  let o : OutOperand n := { name := "d", layout := ⟨fmt, rep.size⟩, rep := ⟨rep, rfl⟩,
                            free := Freedom.written (BitVec.ofNat n exec) written.testBit }
  compareOutJson ⟨[o]⟩ out

/-- Outcome of one vector: `none` when it matches, otherwise a description. Malformed vectors
throw; `notTranslated` is thrown for entries and controls without a Lean mirror. -/
def runVector (j : Json) : Except String (Option String) := do
  let version ← j.getObjValAs? Nat "v"
  if version != 1 then throw s!"unsupported vector format {version}"
  for k in (← j.getObj?).keys do
    unless ["v", "entry", "flags", "instruction_flags", "exec", "in", "out", "src"].contains k do
      throw s!"vector: unexpected key '{k}'"
  let entry ← j.getObjValAs? String "entry"
  let flagsNat ← field 64 j "flags"
  if flagsNat % 16 != 0 then throw s!"flags: CPU level {flagsNat % 16}, reference vectors are level 0"
  let flags := BitVec.ofNat 64 flagsNat
  let _ ← (← j.getObjVal? "src").getObj?
  let inp ← j.getObjVal? "in"
  let out ← j.getObjVal? "out"
  let rc ← out.getObjValAs? Nat "rc"
  if rc > 3 then throw s!"rc {rc} is not an rj-arith return code"
  match entry with
  | "rj_arith_v_bitop3_b32_w32" =>
    expectKeys "vector" j ["v", "entry", "flags", "instruction_flags", "exec", "in", "out", "src"]
    expectKeys "in" inp ["d", "a", "b", "c"]
    expectKeys "out" out (if rc == 0 then ["rc", "d"] else ["rc"])
    let instNat ← field 64 j "instruction_flags"
    let inst := BitVec.ofNat 64 instNat
    let exec ← field 32 j "exec"
    let d? ← vgprOpt 32 inp "d"
    let a? ← vgprOpt 32 inp "a"
    let b? ← vgprOpt 32 inp "b"
    let c? ← vgprOpt 32 inp "c"
    -- Without DPP, a successful call with active lanes reads A, B and C and writes D.
    if rc == 0 && exec != 0 && instNat >>> 32 == 0 then
      for (k, o) in [("d", d?.isSome), ("a", a?.isSome), ("b", b?.isSome), ("c", c?.isSome)] do
        unless o do throw s!"operand {k}: absent although lanes are active"
    let zero : Vgpr 32 := Vector.replicate 32 0
    let d := d?.getD zero
    let got := Api.rj_arith_v_bitop3_b32_w32 flags inst (BitVec.ofNat 32 exec) d
      (a?.getD zero) (b?.getD zero) (c?.getD zero)
    match got with
    | .ok m =>
      if rc != 0 then return some s!"expected rc {rc}, Lean succeeded"
      match d?, ← vgprOpt 32 out "d" with
      | none, none =>
        if (← out.getObjVal? "d") != (← inp.getObjVal? "d") then
          throw "out.d: absent destination must keep its in value"
        return (← compareOut m [("d", #[d])]).map ("absent destination changed: " ++ ·)
      | none, some _ => throw "out.d: present although in.d is absent"
      | some _, none => throw "out.d: absent although in.d is present"
      | some _, some want => compareOut m [("d", #[want])]
    | .error (.notTranslated why) => throw s!"notTranslated: {why}"
    | .error e => return if e.code? == some rc then none else some s!"rc {repr e} vs {rc}"
  | "__test_nan_freedom" => runNanFreedomTest j
  | other => throw s!"notTranslated: no mirror for {other}"

end RjArithTest
