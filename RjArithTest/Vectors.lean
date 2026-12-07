-- SPDX-License-Identifier: MIT
import Lean.Data.Json
import RjArith

/-!
JSONL test-vector runner for vector format v1 (`docs/vector-format.md`). One vector per line:
`{"v": 1, "entry", "flags", "instruction_flags", "exec", "in": {name: value}, "out": {"rc": n,
name: value}, "src": {...}}`. A VGPR operand is a list of VGPRs, each a list of hex lane words;
`out` carries the outputs only when `rc` is 0. A `null` operand is a null pointer from an upstream
test (validation errors and EXEC = 0 return before any operand access); it reads as zeros. A null
destination passes only if Lean leaves it unchanged and `out` has it `null` too; a successful
upstream call never read a null source, so the zeros cannot affect a matching result.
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

/-- One VGPR of `n` lanes from a list of hex lane words. -/
def vgprOf (n : Nat) (k : String) (words : Array String) : Except String (Vgpr n) := do
  let words ← words.mapM parseHex
  if h : words.size = n then
    return Vector.ofFn fun i => BitVec.ofNat 32 (words[i.val]'(by have := i.isLt; omega))
  else throw s!"operand {k}: expected {n} lanes, got {words.size}"

/-- A VGPR operand: the list of its VGPRs. -/
def vgprs (n : Nat) (j : Json) (k : String) : Except String (Array (Vgpr n)) := do
  (← j.getObjValAs? (Array (Array String)) k).mapM (vgprOf n k)

/-- A VGPR operand that must have exactly one VGPR. -/
def vgpr1 (n : Nat) (j : Json) (k : String) : Except String (Vgpr n) := do
  let regs ← vgprs n j k
  if h : regs.size = 1 then return regs[0] else throw s!"operand {k}: expected 1 VGPR, got {regs.size}"

/-- A one-VGPR operand; `null` (a null pointer) reads as zeros and is reported. -/
def vgpr1In (n : Nat) (j : Json) (k : String) : Except String (Vgpr n × Bool) := do
  if (← j.getObjVal? k).isNull then return (Vector.replicate n 0, true)
  return (← vgpr1 n j k, false)

def hex32 {n : Nat} (v : Vgpr n) : Array String :=
  v.toArray.map fun w => "0x" ++ String.ofList (Nat.toDigits 16 w.toNat)

/-- Outcome of one vector: `none` when it matches, otherwise a description. -/
def runVector (j : Json) : Except String (Option String) := do
  let version ← j.getObjValAs? Nat "v"
  if version != 1 then throw s!"unsupported vector format {version}"
  let entry ← j.getObjValAs? String "entry"
  let flags := BitVec.ofNat 64 (← field j "flags")
  let inp ← j.getObjVal? "in"
  let out ← j.getObjVal? "out"
  let rc ← out.getObjValAs? Nat "rc"
  match entry with
  | "rj_arith_v_bitop3_b32_w32" =>
    let inst := BitVec.ofNat 64 (← field j "instruction_flags")
    let exec ← field j "exec"
    let (d, nd) ← vgpr1In 32 inp "d"
    let (a, _) ← vgpr1In 32 inp "a"
    let (b, _) ← vgpr1In 32 inp "b"
    let (c, _) ← vgpr1In 32 inp "c"
    let got := Api.rj_arith_v_bitop3_b32_w32 flags inst (BitVec.ofNat 32 exec) d a b c
    match got with
    | .ok d' =>
      if rc != 0 then return some s!"expected rc {rc}, Lean succeeded"
      if nd then
        return if (← out.getObjVal? "d").isNull && d' == d then none
          else some "null destination: expected no access"
      let want ← vgpr1 32 out "d"
      return if d' == want then none else some s!"d mismatch: {hex32 d'} vs {hex32 want}"
    | .error (.notTranslated why) => throw s!"notTranslated: {why}"
    | .error e => return if e.code? == some rc then none else some s!"rc {repr e} vs {rc}"
  | other => throw s!"notTranslated: no mirror for {other}"

end RjArithTest
