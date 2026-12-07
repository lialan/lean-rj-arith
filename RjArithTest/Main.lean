-- SPDX-License-Identifier: MIT
import RjArithTest.Vectors

open Lean RjArithTest

def main (args : List String) : IO UInt32 := do
  let mut pass := 0
  let mut fail := 0
  let mut notTranslated := 0
  for path in args do
    for line in ← IO.FS.lines path do
      if line.trimAscii.isEmpty then continue
      match Json.parse line >>= runVector with
      | .ok none => pass := pass + 1
      | .ok (some why) =>
        fail := fail + 1
        if fail ≤ 5 then IO.eprintln s!"FAIL {why}\n  {line.take 300}"
      | .error e =>
        if e.startsWith "notTranslated" then notTranslated := notTranslated + 1
        else
          fail := fail + 1
          if fail ≤ 5 then IO.eprintln s!"ERROR {e}"
  IO.println s!"pass {pass}, fail {fail}, notTranslated {notTranslated}"
  return if fail == 0 && notTranslated == 0 then 0 else 1
