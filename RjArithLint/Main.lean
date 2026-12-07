-- SPDX-License-Identifier: MIT
import Lean
import RjArith

/-!
`rjlint`: mechanical enforcement of the "no opaque / no fallback" rules for
every constant declared in an `RjArith` module.
-/

open Lean

namespace RjArithLint

/-- Constants that must never be reachable from a core definition. -/
def forbidden : List Name := [``Float, ``Float32, ``sorryAx]

/-- Axioms any Lean development may use. -/
def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Transitive closure of the constants referenced by the type and value of `root`. -/
partial def closure (env : Environment) (root : Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := #[root]
  repeat
    match todo.back? with
    | none => break
    | some c =>
      todo := todo.pop
      unless seen.contains c do
        seen := seen.insert c
        if let some ci := env.find? c then
          for d in ci.getUsedConstantsAsSet do
            unless seen.contains d do todo := todo.push d
  return seen

def isCoreModule (m : Name) : Bool := m == `RjArith || (`RjArith).isPrefixOf m

def moduleOf? (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  env.header.moduleNames[idx.toNat]?

end RjArithLint

open RjArithLint in
def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `RjArith }] {} (trustLevel := 0)
  let mut errors : Array String := #[]
  let mut trust : Array String := #[]
  let mut nDefs := 0
  let mut nThms := 0
  for (n, ci) in env.constants.toList do
    let some m := moduleOf? env n | continue
    unless isCoreModule m do continue
    -- Compiler-generated helpers (`ctorIdx._impl`, `bv_decide` native
    -- certificates `_native.*`) are internal names; they are judged through
    -- the user-facing constants that reference them.
    let internal := n.isInternal
    match ci with
    | .axiomInfo _ => unless internal do errors := errors.push s!"axiom declared: {n}"
    | .opaqueInfo _ => errors := errors.push s!"opaque or partial definition: {n}"
    | .thmInfo _ => nThms := nThms + 1
    | .defnInfo _ => unless internal do nDefs := nDefs + 1
    | _ => pure ()
    if ci.isUnsafe && !internal then errors := errors.push s!"unsafe: {n}"
    if isExtern env n then errors := errors.push s!"@[extern]: {n}"
    if let some impl := Compiler.implementedByAttr.getParam? env n then
      unless impl.isInternal do errors := errors.push s!"@[implemented_by {impl}]: {n}"
    let cl := closure env n
    for f in forbidden do
      if cl.contains f then errors := errors.push s!"{n} reaches forbidden {f}"
    unless internal do
      for a in cl.toList do
        if let some (.axiomInfo _) := env.find? a then
          unless standardAxioms.contains a do
            if ci matches .thmInfo _ then trust := trust.push s!"{n} trusts {a}"
            else errors := errors.push s!"definition {n} depends on axiom {a}"
    -- Compiler- and elaborator-generated auxiliaries (`match_1`, `_proof_1`, `eq_1`, ...) of a
    -- mirror are covered by the mirror's own provenance.
    let aux := internal || isAuxRecursor env n || isNoConfusion env n ||
      Meta.isMatcherCore env n || n.isInternalDetail
    if (`RjArith.Api).isPrefixOf n && ci matches .defnInfo _ && !aux then
      let doc := (← findDocString? env n).getD ""
      unless (doc.splitOn "Upstream:").length > 1 do
        errors := errors.push s!"{n}: missing Upstream: provenance line"
      -- Entry-point mirrors follow the calling convention (`docs/lean_library_design.md`).
      if let .str _ s := n then
        if s.startsWith "rj_arith_" && ci.type != mkConst ``RjArith.Mirror then
          errors := errors.push s!"{n}: an entry-point mirror must have type RjArith.Mirror"
  IO.println s!"rjlint: {nDefs} definitions, {nThms} theorems checked"
  for t in trust do IO.println s!"trust: {t}"
  for e in errors do IO.eprintln s!"error: {e}"
  return if errors.isEmpty then 0 else 1
