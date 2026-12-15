-- SPDX-License-Identifier: MIT
import RjArithTest.NameResolution
import RjArithTest.NanFreedom

/-!
`rjtest [--list] [--per-entry | --verdicts] [--max-failures N] [--exact-nan] [--recorded-extents] [FILE|-]...`

Replays vector format v1 records (`docs/vector-format.md`) from each FILE, or from standard input
for `-`, against the mirror registry (`RjArithTest/Vectors.lean`) and prints
`pass N, fail N, notTranslated N`; the exit code is 0 only when there were records and none
failed or was untranslated. The first `N` failures (default 5) are printed with their record. `--list` prints the registered entry names (`RjArith.Api.registry`, without the
test-only entries), one per line, and exits 0. `--per-entry` first prints one JSON line per entry,
`{"entry":"...","pass":n,"fail":n,"notTranslated":n}`, sorted by name.
`--verdicts` adds a `verdicts` string to each per-entry line (P/F/N in input order).

`--exact-nan` compares every output bit for bit, without NaN freedom (docs/SPEC.md §3), for
re-pin checks and diagnostics. A record that fails only because of it (the loose comparison
accepts it: its outputs differ from the mirror's only in the NaN bits of free elements) is a
"nan-free mismatch": it counts as a failure, is printed as `FAIL (nan-free mismatch) ...`, and is
also counted on its own, in a line `nan-free mismatch N` before the summary and, with
`--per-entry`, as `"nanFreeMismatch":n` in each entry's line. The summary line is unchanged.

`--recorded-extents` trusts the reference recorder's measurements for short operands.
Use only with vectors checked against the repository manifests by scripts/run_vectors.sh.

Entry declarations come from `inventory/db/entry_points.jsonl`: `$RJTEST_INVENTORY` if set,
else relative to the working directory, else relative to the executable
(`.lake/build/bin/rjtest`). The file is read and indexed by entry name at start; a declaration is
parsed when a record first names its entry (`Inventory`), so a malformed line is reported then.
-/
open RjArithTest

structure Counts where
  pass : Nat := 0
  fail : Nat := 0
  notTranslated : Nat := 0
  /-- Failures under `--exact-nan` that the loose comparison accepts (also in `fail`). -/
  nanFree : Nat := 0
  verdicts : List Char := []

def findInventory : IO System.FilePath := do
  if let some p ← IO.getEnv "RJTEST_INVENTORY" then return p
  let rel : System.FilePath := "inventory" / "db" / "entry_points.jsonl"
  if ← rel.pathExists then return rel
  let app ← IO.appPath
  if let some root := app.parent >>= (·.parent) >>= (·.parent) >>= (·.parent) then
    if ← (root / rel).pathExists then return root / rel
  throw (IO.userError
    "rjtest: cannot find inventory/db/entry_points.jsonl (run from the repository root or set RJTEST_INVENTORY)")

/-- A JSON string literal. -/
def jsonString (s : String) : String :=
  "\"" ++ (s.toList.map fun c => if c == '"' || c == '\\' then s!"\\{c}" else c.toString).foldl (· ++ ·) "" ++ "\""

def lineText (buf : ByteArray) (s e : Nat) : String :=
  toString (((String.fromUTF8? (buf.extract s (min e (s + 600)))).getD "<binary>").take 300)

/-- Command-line options. -/
structure Options where
  list : Bool := false
  perEntry : Bool := false
  verdicts : Bool := false
  maxFailures : Nat := 5
  exactNan : Bool := false
  recordedExtents : Bool := false
  files : Array String := #[]

def parseArgs : List String → Options → Except String Options
  | [], o => .ok o
  | "--list" :: rest, o => parseArgs rest { o with list := true }
  | "--per-entry" :: rest, o => parseArgs rest { o with perEntry := true }
  | "--verdicts" :: rest, o => parseArgs rest { o with perEntry := true, verdicts := true }
  | "--recorded-extents" :: rest, o => parseArgs rest { o with recordedExtents := true }
  | "--exact-nan" :: rest, o => parseArgs rest { o with exactNan := true }
  | "--max-failures" :: n :: rest, o => match n.toNat? with
    | some k => parseArgs rest { o with maxFailures := k }
    | none => .error s!"--max-failures: '{n}' is not a number"
  | ["--max-failures"], _ => .error "--max-failures needs a number"
  | a :: rest, o =>
    if a.startsWith "--" then .error s!"unknown option {a}"
    else parseArgs rest { o with files := o.files.push a }

def main (args : List String) : IO UInt32 := do
  let opts ← match parseArgs args {} with
    | .ok o => pure o
    | .error e =>
      IO.eprintln s!"rjtest: {e}"
      return 2
  if opts.list then
    for (name, _) in RjArith.Api.registry do IO.println name
    return 0
  let perEntry := opts.perEntry
  let files := opts.files.toList
  let inv ← if files.isEmpty then pure none else some <$> Inventory.load (← findInventory)
  let sigs ← IO.mkRef ({} : Std.HashMap String Sig)
  let base : Ctx := { registry := Std.HashMap.ofList testRegistry, sigs := {}, testOnly,
                      exactNan := opts.exactNan, recordedExtents := opts.recordedExtents }
  let total ← IO.mkRef ({} : Counts)
  let byEntry ← IO.mkRef ({} : Std.HashMap String Counts)
  let shown ← IO.mkRef 0
  let record (entry : String) (code : Char) (k : Counts → Counts) : IO Unit := do
    total.modify k
    if perEntry then
      byEntry.modify fun m =>
        let c := k (m.getD entry {})
        m.insert entry (if opts.verdicts then { c with verdicts := code :: c.verdicts } else c)
  for path in files do
    let stream ← if path == "-" then IO.getStdin
      else IO.FS.Stream.ofHandle <$> IO.FS.Handle.mk path .read
    forEachLine stream fun buf s e => do
      if Parse.skipWs buf e s == e then return
      let j? := parseJV buf s e
      let entry := match j? with
        | .ok j => match j.get? "entry" with
          | some (.str n) => n
          | _ => "<unknown>"
        | .error _ => "<unknown>"
      if let some inv := inv then
        if let .ok j := j? then inv.require sigs j
      let ctx := { base with sigs := ← sigs.get }
      match j? >>= runRecord ctx with
      | .ok .pass => record entry 'P' fun c => { c with pass := c.pass + 1 }
      | .ok (.notTranslated _) => record entry 'N' fun c => { c with notTranslated := c.notTranslated + 1 }
      | .ok (.fail why) =>
        record entry 'F' fun c => { c with fail := c.fail + 1 }
        shown.modify (· + 1)
        if (← shown.get) ≤ opts.maxFailures then IO.eprintln s!"FAIL {why}\n  {lineText buf s e}"
      | .ok (.nanFree why) =>
        record entry 'F' fun c => { c with fail := c.fail + 1, nanFree := c.nanFree + 1 }
        shown.modify (· + 1)
        if (← shown.get) ≤ opts.maxFailures then
          IO.eprintln s!"FAIL (nan-free mismatch) {why}\n  {lineText buf s e}"
      | .error err =>
        record entry 'F' fun c => { c with fail := c.fail + 1 }
        shown.modify (· + 1)
        if (← shown.get) ≤ opts.maxFailures then IO.eprintln s!"ERROR {err}\n  {lineText buf s e}"
  if perEntry then
    let rows := (← byEntry.get).toArray.qsort (fun a b => a.1 < b.1)
    for (entry, c) in rows do
      let trace := if opts.verdicts then s!",\"verdicts\":\"{String.ofList c.verdicts.reverse}\"" else ""
      let nanFree := if opts.exactNan then s!",\"nanFreeMismatch\":{c.nanFree}" else ""
      IO.println s!"\{\"entry\":{jsonString entry},\"pass\":{c.pass},\"fail\":{c.fail},\"notTranslated\":{c.notTranslated}{trace}{nanFree}}"
  let c ← total.get
  if opts.exactNan then IO.println s!"nan-free mismatch {c.nanFree}"
  IO.println s!"pass {c.pass}, fail {c.fail}, notTranslated {c.notTranslated}"
  if c.pass + c.fail + c.notTranslated == 0 then
    IO.eprintln "rjtest: no records"
    return 1
  return if c.fail == 0 && c.notTranslated == 0 then 0 else 1
