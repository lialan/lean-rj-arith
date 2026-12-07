-- SPDX-License-Identifier: MIT
import RjArith
import RjArithTest.Vectors

/-!
Test-only entries, registered only in the test package. The test-only entry `__test_nan_freedom` (`tools/tests/test_rjtest_nan.py`), registered only in
the test package: a stand-in mirror for the NaN-freedom comparison. Its result is one operand `d`
with representative `in.rep` (any number of VGPRs of 1 to 64 lanes) in format `in.format`, and
freedom `Freedom.written exec written`, where bit `e` of `in.written` marks element `e` as written.
`out.d` plays the oracle. The runner accepts the entry only with `src.test` `"nan_freedom"`, so it
cannot pass for an entry point.
-/
namespace RjArithTest
open RjArith

def nanFreedomMirror : Mirror := fun f => do
  let bad {α : Type} (msg : String) : Except RjError α := .error (.badFrame msg)
  for (k, _) in f.operands do
    unless ["format", "written", "rep"].contains k do bad s!"in: unexpected key '{k}'"
  for k in ["format", "written", "rep"] do
    unless f.has k do bad s!"in: missing key '{k}'"
  if f.flags != 0 || f.instructionFlags?.isSome then
    bad "__test_nan_freedom: flags must be 0 and instruction_flags absent"
  let name ← f.text "format"
  let some fmt := formatNames.lookup name | bad s!"__test_nan_freedom: unknown format '{name}'"
  let regs := match f.find? "rep" with
    | some (.vgprs r) => r
    | _ => #[]
  let n := (regs[0]?.map (·.size)).getD 0
  unless 0 < n && n ≤ 64 do bad "__test_nan_freedom: rep needs 1 to 64 lanes"
  let rep ← f.vgprs "rep" n regs.size
  let exec ← f.exec n
  let written ← f.word "written" 64
  return ⟨n, [.vgprs { name := "d", layout := ⟨fmt, regs.size⟩, rep,
                       free := Freedom.written exec written.toNat.testBit }]⟩

/-- The test-only entry `__test_outputs` (`tools/tests/test_rjtest_outputs.py`): status and struct
outputs. `in.causes` is ORed into the status storage `trapsts` (absent from the record in modes
0..2, so its stand-in must come back unchanged); the struct `in.fields` (word `x`, two-word array
`v`) comes back as the struct output `s` with `x` incremented. -/
def outputsMirror : Mirror := fun f => do
  let causes ← f.word "causes" 32
  let old ← f.word "trapsts" 32
  let fields ← f.struct "fields"
  let x ← fields.word "x" 32
  let v ← fields.elems "v" 32 2
  return ⟨0, [.status "trapsts" (old ||| causes),
    .struct "s" [.word { name := "x", width := 32, fmt := .int, rep := x + 1, free := fun _ => false },
                 .elems { name := "v", fmt := .int, rep := v.toArray, free := fun _ _ => false }]]⟩

/-- Test-only entries and the `src.test` tag each requires. -/
def testOnly : List (String × String) :=
  [("__test_nan_freedom", "nan_freedom"), ("__test_outputs", "outputs")]

/-- The registry `rjtest` replays: every translated entry point plus the test-only entries. -/
def testRegistry : List (String × Mirror) :=
  RjArith.Api.registry ++
    [("__test_nan_freedom", nanFreedomMirror), ("__test_outputs", outputsMirror)]

end RjArithTest
