-- SPDX-License-Identifier: MIT
import RjArith.Scalar.HalfExpLog

/-!
Checks `RjArith.Scalar.HalfExpLog` (gap G2: correctly rounded FP16 `exp2`/`log2`) against the
library's exact-mode results tabulated by `oracle/gen_half_exp_log.c`: every finite FP16 input of
`exp2Half` and every positive finite nonzero input of `log2Half`, FP16_OVFL clear and set. Each
line is `<exp|log> <saturate 0|1> 0x<input> 0x<upstream result>`; a mismatch or an error result
(`notTranslated`: no rounding decision within the precision fuel) is a failure.

Usage: lake env lean --run tools/tests/check_half_exp_log.lean FILE
-/
open RjArith RjArith.Scalar

def parseHex (s : String) : Option Nat := do
  guard (s.startsWith "0x")
  (s.drop 2).foldl (init := some 0) fun acc c => do
    let n ← acc
    let v ← if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
      else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10) else none
    some (n * 16 + v)

def main (args : List String) : IO UInt32 := do
  let [path] := args | IO.eprintln "usage: check_half_exp_log FILE"; return 2
  let start ← IO.monoMsNow
  let mut checked := 0
  let mut bad : Array String := #[]
  for line in ← IO.FS.lines path do
    if line.isEmpty then continue
    let some (op, sat, x, want) := (match line.splitOn " " with
      | [op, s, x, w] => do
        let x ← parseHex x
        let w ← parseHex w
        pure (op, s == "1", x, w)
      | _ => none) | IO.eprintln s!"check_half_exp_log: malformed line '{line}'"; return 2
    let f := if op == "exp" then HalfExpLog.exp2Half else HalfExpLog.log2Half
    unless op == "exp" || op == "log" do
      IO.eprintln s!"check_half_exp_log: unknown function in '{line}'"; return 2
    checked := checked + 1
    match f (BitVec.ofNat 16 x) sat with
    | .ok r =>
      if r.toNat != want then
        bad := bad.push s!"{op} saturate={sat} {hexNat x}: upstream {hexNat want}, Lean {hexNat r.toNat}"
    | .error e => bad := bad.push s!"{op} saturate={sat} {hexNat x}: {repr e}"
  for b in bad do IO.eprintln s!"FAIL {b}"
  let ms := (← IO.monoMsNow) - start
  IO.println s!"check_half_exp_log: {checked} calls checked, {bad.size} mismatches ({ms} ms)"
  return if bad.isEmpty && checked > 0 then 0 else 1
