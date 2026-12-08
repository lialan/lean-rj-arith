-- SPDX-License-Identifier: MIT
import RjArith.Float.Round
/-!
Replays the rounding cases of `oracle/round_ref/gen.py` (exact Python reference
`oracle/round_ref/fpref.py`) through `RjArith.Float.round`, and checks that rounding the
round-to-odd intermediate `Exact.roundOdd (manBits + 3)` of every case gives the same encoding and
flags (the round-to-odd theorem, `p + 2` bits suffice). The `Rounded.missingNaN` outcome is
compared as the pseudo-cause `0x100`; the test-only formats are those of `fpref.py`. Exit 1 on any
mismatch. Usage, from the repository root after `lake build`:
`lake env lean --run oracle/round_ref/check.lean FILE`.
-/
open RjArith RjArith.Float

def hex (s : String) : Nat :=
  s.foldl (fun n c =>
    n * 16 + (if c.isDigit then c.toNat - '0'.toNat else c.toLower.toNat - 'a'.toNat + 10)) 0
def int (s : String) : Int := if s.startsWith "-" then -((s.drop 1).toNat! : Int) else s.toNat!

def fmtOf : String → Option Format
  | "f16" => some .f16 | "bf16" => some .bf16 | "f32" => some .f32 | "f64" => some .f64
  | "tf32" => some .tf32 | "fp8E4M3" => some .fp8E4M3 | "bf8E5M2" => some .bf8E5M2
  | "fp8E4M3Fnuz" => some .fp8E4M3Fnuz | "bf8E5M2Fnuz" => some .bf8E5M2Fnuz
  | "fp6E2M3" => some .fp6E2M3 | "fp6E3M2" => some .fp6E3M2 | "fp4E2M1" => some .fp4E2M1
  | "e8m0" => some .e8m0
  | "uFnuz" => some { signed := false, expBits := 4, manBits := 3, bias := 8, specials := .fnuz }
  | "uE2M1" => some { signed := false, expBits := 2, manBits := 1, bias := 1, specials := .none }
  | "nsE2M1" =>
    some { expBits := 2, manBits := 1, bias := 1, specials := .none, subnormals := false }
  | "uE5M3" => some { signed := false, expBits := 5, manBits := 3, bias := 15, specials := .nanAllOnes }
  | "ieeeE5M0" => some { expBits := 5, manBits := 0, bias := 15 }
  | _ => none
def modeOf : String → RoundingMode
  | "RNE" => .nearestEven | "RU" => .towardPos | "RD" => .towardNeg | "RZ" => .towardZero
  | _ => .nearestUp
def tinOf : String → Tininess
  | "before" => .beforeRounding | "unbounded" => .unboundedExponent | _ => .deliveredResult
def negOf : String → NegativeRule
  | "magnitude" => .magnitude | "smallest" => .smallest | _ => .nan
def tinyOf : String → TinyRule
  | "smallest" => .smallest | _ => .nan

def main (args : List String) : IO UInt32 := do
  let text ← IO.FS.readFile args[0]!
  let mut n := 0
  let mut bad := 0
  let mut badOdd := 0
  for line in text.splitOn "\n" do
    if line.isEmpty then continue
    match line.splitOn " " with
    | [fn, neg, sig, ex, mode, tin, flush, sat, ni, nr, tr, bits, causes] =>
      n := n + 1
      let some f := fmtOf fn | do bad := bad + 1; IO.println s!"bad format: {line}"
      let o : RoundOpts :=
        { mode := modeOf mode, tininess := tinOf tin, flushOutput := flush == "1",
          overflow := if sat == "1" then .saturate else .ieee, underflowNeedsInexact := ni == "1",
          unsignedNegative := negOf nr, noSubnormalTiny := tinyOf tr }
      let x : Exact := ⟨neg == "1", hex sig, int ex⟩
      let r := round f o x
      let causesOf (r : Rounded f) : Nat :=
        r.status.causes.toNat ||| (if r.missingNaN then 0x100 else 0)
      if r.bits.toNat != hex bits || causesOf r != hex causes then
        bad := bad + 1
        if bad ≤ 30 then
          IO.println s!"{line} | lean {hexNat r.bits.toNat} {hexNat (causesOf r)}"
      let r2 := round f o (Exact.roundOdd (f.manBits + 3) x)
      if r2.bits != r.bits || r2.status != r.status then
        badOdd := badOdd + 1
        if badOdd ≤ 30 then
          IO.println s!"roundOdd: {line} | lean {hexNat r2.bits.toNat} {hexNat r2.status.causes.toNat}"
    | _ => do bad := bad + 1; IO.println s!"unparsed: {line}"
  IO.println s!"round_ref: {n} cases, {bad} mismatches with the reference, {badOdd} round-to-odd mismatches"
  return if bad == 0 && badOdd == 0 then 0 else 1
