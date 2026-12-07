-- SPDX-License-Identifier: MIT
import Lean.Data.Json
import RjArith

/-!
JSONL test-vector runner. One vector per line:
`{"entry", "flags", "instruction_flags", "exec", "in": {name: [hex words]}, "out": {"rc": n, name: [hex words]}}`.
-/
namespace RjArithTest
open Lean RjArith

def parseHex (s : String) : Except String Nat := do
  let t := if s.startsWith "0x" then s.drop 2 else s
  if t.isEmpty then throw s!"bad hex '{s}'"
  t.foldl (init := .ok 0) fun acc ch => do
    let n ← acc
    let v ← if '0' ≤ ch ∧ ch ≤ '9' then pure (ch.toNat - '0'.toNat)
      else if 'a' ≤ ch ∧ ch ≤ 'f' then pure (ch.toNat - 'a'.toNat + 10)
      else if 'A' ≤ ch ∧ ch ≤ 'F' then pure (ch.toNat - 'A'.toNat + 10)
      else throw s!"bad hex '{s}'"
    pure (n * 16 + v)

def field (j : Json) (k : String) : Except String Nat := do
  parseHex (← j.getObjValAs? String k)

def vgpr32 (j : Json) (k : String) : Except String (Vgpr 32) := do
  let words ← (← j.getObjValAs? (Array String) k).mapM parseHex
  if h : words.size = 32 then
    return Vector.ofFn fun i => BitVec.ofNat 32 (words[i.val]'(by have := i.isLt; omega))
  else throw s!"operand {k}: expected 32 words, got {words.size}"

def hex32 (v : Vgpr 32) : Array String :=
  v.toArray.map fun w => "0x" ++ String.ofList (Nat.toDigits 16 w.toNat)

/-- Outcome of one vector: `none` when it matches, otherwise a description. -/
def runVector (j : Json) : Except String (Option String) := do
  let entry ← j.getObjValAs? String "entry"
  let flags := BitVec.ofNat 64 (← field j "flags")
  let inst := BitVec.ofNat 64 (← field j "instruction_flags")
  let exec ← field j "exec"
  let inp ← j.getObjVal? "in"
  let out ← j.getObjVal? "out"
  let rc ← out.getObjValAs? Nat "rc"
  match entry with
  | "rj_arith_v_bitop3_b32_w32" =>
    let got := Api.rj_arith_v_bitop3_b32_w32 flags inst (BitVec.ofNat 32 exec)
      (← vgpr32 inp "d") (← vgpr32 inp "a") (← vgpr32 inp "b") (← vgpr32 inp "c")
    match got with
    | .ok d =>
      if rc != 0 then return some s!"expected rc {rc}, Lean succeeded"
      let want ← vgpr32 out "d"
      return if d == want then none else some s!"d mismatch: {hex32 d} vs {hex32 want}"
    | .error (.notTranslated why) => throw s!"notTranslated: {why}"
    | .error e => return if e.code? == some rc then none else some s!"rc {repr e} vs {rc}"
  | other => throw s!"notTranslated: no mirror for {other}"

end RjArithTest
