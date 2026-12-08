-- SPDX-License-Identifier: MIT
import RjArith.Float.Host
/-!
Replays the host IEEE reference cases of `oracle/host_ieee/gen.c` through `RjArith.Float.Host`
and counts mismatches (exit 1 when any). Usage, from the repository root after `lake build`:
`lake env lean --run oracle/host_ieee/check.lean FILE`.
-/
open RjArith.Float

def hex (s : String) : Nat :=
  s.foldl (fun n c => n * 16 + (if c.isDigit then c.toNat - '0'.toNat else c.toLower.toNat - 'a'.toNat + 10)) 0

def check (line : String) : Option String :=
  match line.splitOn " " with
  | [op, a, b, c, r] =>
    let a := hex a; let b := hex b; let c := hex c; let r := hex r
    let a32 := BitVec.ofNat 32 a; let b32 := BitVec.ofNat 32 b; let c32 := BitVec.ofNat 32 c
    let a64 := BitVec.ofNat 64 a; let b64 := BitVec.ofNat 64 b
    let got : Nat := match op with
      | "add32" => (Host.add .f32 a32 b32).toNat
      | "sub32" => (Host.sub .f32 a32 b32).toNat
      | "mul32" => (Host.mul .f32 a32 b32).toNat
      | "div32" => (Host.div .f32 a32 b32).toNat
      | "sqrt32" => (Host.sqrt .f32 a32).toNat
      | "fma32" => (Host.fma .f32 a32 b32 c32).toNat
      | "cvt32" => (Host.convert .f32 .f64 a32).toNat
      | "cmp32" => (if Host.lt .f32 a32 b32 then 1 else 0) + (if Host.eq .f32 a32 b32 then 2 else 0) +
          (if Host.le .f32 a32 b32 then 4 else 0) + (if Host.gt .f32 a32 b32 then 8 else 0) +
          (if Host.ne .f32 a32 b32 then 16 else 0)
      | "add64" => (Host.add .f64 a64 b64).toNat
      | "sub64" => (Host.sub .f64 a64 b64).toNat
      | "mul64" => (Host.mul .f64 a64 b64).toNat
      | "div64" => (Host.div .f64 a64 b64).toNat
      | "sqrt64" => (Host.sqrt .f64 a64).toNat
      | "cvt64" => (Host.convert .f64 .f32 a64).toNat
      | "fma64" => (Host.fma .f64 a64 b64 (BitVec.ofNat 64 c)).toNat
      | "ldexp32" => (Host.ldexp .f32 a32 b32.toInt).toNat
      | "ldexp64" => (Host.ldexp .f64 a64 b32.toInt).toNat
      | _ => 0xdeadbeef
    if got == r then none else some s!"{line} lean {got}"
  | _ => some s!"bad line {line}"

def main (args : List String) : IO UInt32 := do
  let text ← IO.FS.readFile args[0]!
  let mut n := 0
  let mut bad := 0
  for line in text.splitOn "\n" do
    if line.isEmpty then continue
    n := n + 1
    if let some why := check line then
      bad := bad + 1
      if bad ≤ 20 then IO.println why
  IO.println s!"hostcheck: {n} cases, {bad} mismatches"
  return if bad == 0 then 0 else 1
