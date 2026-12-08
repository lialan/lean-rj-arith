-- SPDX-License-Identifier: MIT
import Lean.Data.Json
import RjArith.Api.Register

/-!
Checks the aliased-call mirrors `RjArith.Api.SwapAlias.*_aliased` (D and A the same VGPR)
against upstream's aliased calls, which whole-register aliasing keeps outside vector format v1.
`oracle/alias/alias_check.py` runs them: for every configuration that
`oracle/alias/classification.json` lists under `modelled`, the harness records each aliased
call (`#record` lines of `oracle/alias/alias_check.cpp`): entry, configuration, plan call index,
flags (with the CPU level the call ran at), instruction flags, EXEC, upstream's rc, and the shared
VGPR before and after.

For each record the mirror must give upstream's rc (`.ok` for 0, `RjError.code?` otherwise), and
on success the recorded final VGPR; on an error the recorded VGPR must be unchanged.

Usage: lake exe check_alias_rules RECORDS OUT
  RECORDS  JSON lines as above
  OUT      written: one JSON line per (entry, configuration): records, matching records, and
           the first mismatch
Exit status 0 when every record matches, 1 on a mismatch, 2 on unreadable input or an entry
without an aliased mirror.
-/
namespace RjArithTest.AliasRules
open Lean RjArith

/-- An aliased-call mirror on a wave of `lanes` lanes, on raw numbers: flags, instruction
flags, EXEC and the shared VGPR's lane words in; the rc and the final lane words out. -/
structure Model where
  lanes : Nat
  run : Nat → Nat → Nat → Array Nat → Except String (Nat × Array Nat)

/-- Lift a typed aliased mirror on `n` lanes. -/
def Model.of (n : Nat)
    (f : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Except RjError (Vgpr n)) : Model where
  lanes := n
  run flags inst exec before :=
    let r : Vgpr n := Vector.ofFn fun i => BitVec.ofNat 32 (before.getD i.val 0)
    match f (BitVec.ofNat 64 flags) (BitVec.ofNat 64 inst) (BitVec.ofNat n exec) r with
    | .ok r' => .ok (0, r'.toArray.map (·.toNat))
    | .error e =>
      match e.code? with
      | some c => .ok (c, before)
      | none => .error s!"Lean-only error {repr e}"

/-- Every aliased-call mirror, by entry. -/
def models : List (String × Model) :=
  [("rj_arith_v_swap_b16_w32", .of 32 Api.SwapAlias.rj_arith_v_swap_b16_w32_aliased),
   ("rj_arith_v_swap_b16_w64", .of 64 Api.SwapAlias.rj_arith_v_swap_b16_w64_aliased),
   ("rj_arith_v_permlane16_swap_b32_w32",
     .of 32 Api.SwapAlias.rj_arith_v_permlane16_swap_b32_w32_aliased),
   ("rj_arith_v_permlane16_swap_b32_w64",
     .of 64 Api.SwapAlias.rj_arith_v_permlane16_swap_b32_w64_aliased),
   ("rj_arith_v_permlane32_swap_b32_w64",
     .of 64 Api.SwapAlias.rj_arith_v_permlane32_swap_b32_w64_aliased)]

def parseHex (what : String) (j : Json) : Except String Nat := do
  let s ← j.getStr?
  unless s.startsWith "0x" && s.length > 2 do throw s!"{what}: not hex: {s}"
  (s.drop 2).foldl (init := .ok 0) fun acc c => do
    let n ← acc
    let v ← if '0' ≤ c ∧ c ≤ '9' then pure (c.toNat - '0'.toNat)
      else if 'a' ≤ c ∧ c ≤ 'f' then pure (c.toNat - 'a'.toNat + 10)
      else throw s!"{what}: not hex: {s}"
    pure (n * 16 + v)

def words (j : Json) (k : String) (lanes : Nat) : Except String (Array Nat) := do
  let xs ← (← j.getObjValAs? (Array Json) k).mapM (parseHex k)
  unless xs.size == lanes do throw s!"{k}: {xs.size} words, expected {lanes}"
  return xs

/-- Per (entry, configuration): records, matches, and the first mismatch. -/
structure Tally where
  records : Nat := 0
  good : Nat := 0
  first : Option Json := none

/-- Check one record: its (entry, configuration) key and the mismatch, if any. -/
def checkLine (line : String) : Except String ((String × String) × Option Json) := do
  let j ← Json.parse line
  let entry ← j.getObjValAs? String "entry"
  let config ← j.getObjValAs? String "config"
  let some m := models.lookup entry | throw s!"no aliased mirror for {entry}"
  let flags ← parseHex "flags" (← j.getObjVal? "flags")
  let inst ← parseHex "control" (← j.getObjVal? "control")
  let exec ← parseHex "exec" (← j.getObjVal? "exec")
  let rc ← j.getObjValAs? Nat "rc"
  let before ← words j "before" m.lanes
  let after ← words j "after" m.lanes
  let (rc', after') ← m.run flags inst exec before
  if rc' == rc && after' == after then return ((entry, config), none)
  let lane := (List.range m.lanes).find? fun l => after'.getD l 0 != after.getD l 0
  let detail := match lane with
    | some l => Json.mkObj [("lane", toJson l), ("upstream", toJson (hexNat (after.getD l 0))),
        ("lean", toJson (hexNat (after'.getD l 0))), ("before", toJson (hexNat (before.getD l 0)))]
    | none => Json.null
  return ((entry, config), some (Json.mkObj [("index", ← j.getObjVal? "index"),
    ("flags", toJson (hexNat flags)), ("control", toJson (hexNat inst)),
    ("exec", toJson (hexNat exec)), ("rc", toJson rc), ("rc_lean", toJson rc'), ("lane", detail)]))

def main (args : List String) : IO UInt32 := do
  let [records, out] := args
    | IO.eprintln "usage: check_alias_rules RECORDS OUT"; return 2
  let mut tallies : Array ((String × String) × Tally) := #[]
  for line in ← IO.FS.lines records do
    if line.isEmpty then continue
    match checkLine line with
    | .error e => IO.eprintln s!"check_alias_rules: {e}"; return 2
    | .ok (key, bad) =>
      let k := (tallies.findIdx? (·.1 == key)).getD tallies.size
      let t := if h : k < tallies.size then tallies[k].2 else {}
      let t := { t with records := t.records + 1,
                        good := t.good + (if bad.isNone then 1 else 0),
                        first := t.first <|> bad }
      tallies := if k < tallies.size then tallies.set! k (key, t) else tallies.push (key, t)
  let lines := tallies.map fun ((entry, config), t) =>
    (Json.mkObj [("entry", toJson entry), ("config", toJson config), ("records", toJson t.records),
      ("match", toJson t.good), ("first", t.first.getD Json.null)]).compress
  IO.FS.writeFile out (String.intercalate "\n" lines.toList ++ (if lines.isEmpty then "" else "\n"))
  let total := tallies.foldl (· + ·.2.records) 0
  let good := tallies.foldl (· + ·.2.good) 0
  IO.println
    s!"check_alias_rules: {tallies.size} configurations, {total} records, {total - good} mismatches"
  return if good == total then 0 else 1

end RjArithTest.AliasRules

def main (args : List String) : IO UInt32 := RjArithTest.AliasRules.main args
