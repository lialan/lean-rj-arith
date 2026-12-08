-- SPDX-License-Identifier: MIT
import Lean.Data.Json
import RjArith.Lane.Swap

/-!
Checks `RjArith.Lane.swapHalfAliased` (the aliased `V_SWAP_B16` model, D and A the same VGPR)
against upstream calls recorded by `oracle/gen_register_sweeps.c swap_b16_alias`. Whole-register
aliasing is outside vector format v1 (the reference uses separate storage), so the runner cannot
replay it; this script evaluates the Lean definition directly. Every line holds one call: wave
size, controls (`mode`, HIGH_A/HIGH_D only), EXEC, `rc` and the shared word of every lane before
and after. Active lanes must equal `swapHalfAliased mode before`, inactive lanes `before`.

Usage: lake env lean --run tools/tests/check_swap_alias.lean FILE
-/
open Lean RjArith

def parseHex (j : Json) : Except String Nat := do
  let s ← j.getStr?
  unless s.startsWith "0x" do throw s!"not hex: {s}"
  (s.drop 2).foldl (init := .ok 0) fun acc c => do
    let n ← acc
    let v ← if '0' ≤ c ∧ c ≤ '9' then pure (c.toNat - '0'.toNat)
      else if 'a' ≤ c ∧ c ≤ 'f' then pure (c.toNat - 'a'.toNat + 10)
      else throw s!"not hex: {s}"
    pure (n * 16 + v)

/-- Mismatching lanes of one recorded call (`[]` when it agrees). -/
def checkLine (line : String) : Except String (Nat × List String) := do
  let j ← Json.parse line
  let lanes ← j.getObjValAs? Nat "lanes"
  let mode ← parseHex (← j.getObjVal? "mode")
  let exec ← parseHex (← j.getObjVal? "exec")
  let rc ← j.getObjValAs? Nat "rc"
  let before ← (← j.getObjValAs? (Array Json) "before").mapM parseHex
  let after ← (← j.getObjValAs? (Array Json) "after").mapM parseHex
  if rc != 0 then return (0, [s!"rc {rc} for valid controls {hexNat' mode}"])
  let mut bad := []
  for l in [0:lanes] do
    let x : BitVec 32 := BitVec.ofNat 32 (before.getD l 0)
    let want := if exec.testBit l then Lane.swapHalfAliased (BitVec.ofNat 64 mode) x else x
    if want.toNat != after.getD l 0 then
      bad := s!"mode {hexNat' mode} lane {l}: before {hexNat' x.toNat}, upstream {hexNat' (after.getD l 0)}, Lean {hexNat' want.toNat}" :: bad
  return (lanes, bad)
where
  hexNat' (n : Nat) : String := RjArith.hexNat n

def main (args : List String) : IO UInt32 := do
  let [path] := args | IO.eprintln "usage: check_swap_alias FILE"; return 2
  let mut lanes := 0
  let mut bad : Array String := #[]
  for line in ← IO.FS.lines path do
    if line.isEmpty then continue
    match checkLine line with
    | .error e => IO.eprintln s!"check_swap_alias: {e}"; return 2
    | .ok (n, b) =>
      lanes := lanes + n
      bad := bad ++ b.toArray
  for b in bad.extract 0 5 do IO.eprintln s!"FAIL {b}"
  IO.println s!"check_swap_alias: {lanes} lanes checked, {bad.size} mismatches"
  return if bad.isEmpty && lanes > 0 then 0 else 1
