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

def hex32 {n : Nat} (v : Vgpr n) : Array String :=
  v.toArray.map fun w => "0x" ++ String.ofList (Nat.toDigits 16 w.toNat)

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
    | .ok d' =>
      if rc != 0 then return some s!"expected rc {rc}, Lean succeeded"
      match d?, ← vgprOpt 32 out "d" with
      | none, none =>
        if (← out.getObjVal? "d") != (← inp.getObjVal? "d") then
          throw "out.d: absent destination must keep its in value"
        return if d' == d then none else some "absent destination changed"
      | none, some _ => throw "out.d: present although in.d is absent"
      | some _, none => throw "out.d: absent although in.d is present"
      | some _, some want =>
        return if d' == want then none else some s!"d mismatch: {hex32 d'} vs {hex32 want}"
    | .error (.notTranslated why) => throw s!"notTranslated: {why}"
    | .error e => return if e.code? == some rc then none else some s!"rc {repr e} vs {rc}"
  | other => throw s!"notTranslated: no mirror for {other}"

end RjArithTest
