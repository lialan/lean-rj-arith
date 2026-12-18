<!-- Template for translation-unit implementer briefs (Batches 1-7). Placeholders in CAPS are filled per unit. -->

You are translating one unit of the rj-arith library into Lean for the `lean-rj-arith` project: UNIT_NAME.

## Project context
`lean-rj-arith` is a pure Lean 4 (v4.37.0) re-implementation of AMD rocjitsu's `rj-arith` (rocm-systems `e74d2436`; upstream sources at `$RJ/lib/arith`). The reference model is the pinned C library at CPU level 0, per (entry point, semantics mode), bit-exact except where NaN freedom applies. Before writing code read: `docs/SPEC.md` §3 (reference model, NaN freedom), §5 (hard requirements), §6; `docs/lean_library_design.md` (especially "Mirror calling convention"); `docs/vector-format.md`; the existing Core modules (`RjArith/Core/*.lean`: Frame, Output, Flags, Dpp, NaN, Wave, Basic) and one finished family as a pattern (`RjArith/Api/Integer.lean` + `RjArith/Int/Bitop3*.lean`). Hard rules: core `RjArith` is Init/Std-only, total, no `Float`, no `partial`/`opaque`/`axiom`/`extern`/`implemented_by`/`unsafe` (`lake exe rjlint` enforces); every mirror and kernel has a docstring line `Upstream: <path>:<lines> @ e74d2436`, and every cited range has an entry in `inventory/upstream_citations.manifest.json` (after adding or moving citations, check the translation against the cited text and run `python3 tools/check_lean_citations.py "$RJ" --update`; the integrator reruns it when merging); failures are explicit `RjError`s; never fall back to a different semantics than upstream; decided gaps (SPEC §10/§11: G1 `tanhf` and G3 `exp2f`/`log2f` in loose/compat-loose) return `RjError.notTranslated "G1 ..."`/`"G3 ..."` for exactly the affected (entry, mode) pairs.

## Scope
SCOPE_TEXT
The exact entry list: every arithmetic entry in `inventory/db/semantic_mapping.jsonl` whose `defined_at` file is one of the files above (UNIT_COUNT entries). The inventory gives per entry: parameters and roles, M8 operand extents, `reads_output`, `nan_layout` and per-mode `nan_freedom`, compatibility resolution (static `compat_resolution`, probe `mode7_matches`), accepted controls, write order, gaps. Use it; read the upstream source for the semantics.

## What to build
- Typed, frame-free kernels (per lane or per wave as upstream structures it) in UNIT_KERNEL_MODULES, faithful to the upstream code path at CPU level 0 for every mode: validation order and error codes, compatibility resolution, best-effort fallback, loose model (host IEEE operations through the shared `RjArith/Float/` layer (formats, rounding, host-IEEE models); if a needed primitive is missing, add it in your unit's own module and flag it in the report), FP status outputs in modes 3/7, EXEC, DPP, modifiers, write order, Wave64 handling.
- Mirrors `RjArith.Api.<entry>` registered in the family registry (`RjArith/Api/<Family>.lean` or a unit-specific module that the family registry includes), returning outputs with NaN-freedom maps exactly as SPEC §3 and the inventory's `nan_freedom`/`nan_layout` say (free only on NaN-free calls; mode 1 per call when strict would reject it).
- Lemmas where cheap and useful for the prover (e.g. `bv_decide` facts for integer kernels); none required for FP kernels in this unit.
- Keep shared Core files untouched except small additive helpers you cannot place elsewhere; list any such change in the report.

## Verification (required)
`scripts/run_vectors.sh --entries 'REGEX' --strict` with `UPSTREAM_VECTORS=/home/nod/lean-rj-arith/vectors/upstream ORACLE_VECTORS=/home/nod/lean-rj-arith/vectors/oracle` must report 0 fail and no notTranslated outside the decided gaps, for every entry in scope (upstream and oracle vectors). Where `verification.exhaustive_candidate` is true, also run an exhaustive check (generate the full per-lane input space with `tools/gen_vectors.py` options or a small harness) and report it; a harness under `oracle/exhaustive/` that prints its entries for `list` and one entry's v1 records for `ENTRY` replays with `scripts/run_exhaustive.sh [--jobs N] HARNESS [ENTRY...]`. `lake build`, `lake exe rjlint`, and the runner tests in `scripts/ci.sh` stay green.

## Process
- Remote only: `ssh nod@10.0.0.177` (user `nod`); never build on localhost. Worktree `WORKTREE`, branch `BRANCH` (from main). Environment (separate statements; a single `export A=x B=$A` expands `$A` before it is set): `export UP=$HOME/rj-arith-upstream; export RS=$UP/rocm-systems; export RJ=$RS/emulation/rocjitsu; export BUILD=$UP/build-e74d2436; export PATH=$HOME/.elan/bin:$HOME/.local/bin:$PATH`.
- Commit after every working milestone (a kernel that builds, a group of entries passing); do not squash or rewrite; do not push (the controller pushes backups).
- Do not edit files owned by other units (other families' Api/kernel modules, inventory tools, reports). Registry and root import additions are fine.
- If an upstream behavior cannot be determined, or a needed shared primitive belongs to another unit, stop and report NEEDS_CONTEXT with specifics rather than guessing.

## Report
Status; entries translated and passing (upstream/oracle counts) vs in scope; notTranslated entries and why; kernels and modules added; any Core changes; lemmas; commit SHAs; concerns.
