# Implementation roadmap (after Phase 0)

Hand-written plan built on the generated Phase 0 data at rocm-systems
`e74d2436`. Entry lists and counts come from `reports/batch_candidates.md`,
`reports/gfx1250_coverage_report.md` and `inventory/db/semantic_mapping.jsonl`;
when they change, regenerate them and update this file.

Each batch is done when, for its in-scope (entry, mode) pairs: the Lean mirror
exists and passes `rjlint`; all upstream V1 vectors for the entry pass `rjtest`;
generated oracle vectors (random high-bit values, per-format special values,
every accepted control bit, EXEC patterns, aliasing) pass; exhaustive vectors
pass where `exhaustive_candidate` is true; and `semantic_mapping.jsonl` shows
the entry as translated with no `notTranslated` outcome except the decided gaps.

## Batch 0: infrastructure (first)

1. `RjArith/Core/Dpp.lean`: DPP8/DPP16 source routing, row and bank masks,
   `BOUND_CTRL`, `FI`, and the upstream validation of DPP controls (reserved
   bits 33 and 35+ return `INVALID_FLAGS`). Acceptance: the 821 recorded BITOP3
   vectors pass with no `notTranslated` (153 use DPP today).
2. `RjArith/Core/Flags.lean`: total decoding of `flags` and `instruction_flags`
   (ALU, packed, SDWA, DPP fields) with the upstream validation order.
3. Generated per-entry vector adapters (plan Task 14) from
   `semantic_mapping.jsonl` roles and M8 extents, reading format v1 (multi-VGPR
   operands, scalars, structs, nulls).
4. A generic oracle vector generator derived from the M8 probe harness
   (`oracle/probe/`), emitting format v1 for any entry, mode and control set.
5. CI: `scripts/ci.sh` runs `lake build`, `rjlint`, `scripts/check_inventory.sh`
   and `rjtest` over the generated and upstream vector files.

## Batch 1: 409 integer, bit and lane entries

All 409 are gfx1250-reachable wave32 entries with no host FP or libm call in any
successful mode; all support strict mode and resolve compatibility to strict.
Order inside the batch follows the primitive dependencies:

| Step | Templates (from `batch_candidates.md`) | Entries | New primitives |
|---|---|---|---|
| 1a | `boolean`, `bitop3`, `shift`, 64-bit shifts (inline) | 18 | none beyond Batch 0 |
| 1b | `arithmetic`, `ternary`, `minmax`, `mad`, `multiply`, `pack`, `bitfield`, `bit_count`, `sad`, packed U64 `evaluate` | 88 | saturation, 24-bit multiply, mul-hi, SAD |
| 1c | integer `run` (carry `add_co`/`sub_co`/`add_co_ci`, 64-bit add, shift-add, min/max) and the remaining inline integer ops (64-bit MAD and similar) | 14 + 30 | carry masks; scalar output written after VGPR D |
| 1d | `compare_wave32` integer compares | 72 | lane-mask outputs |
| 1e | register and lane ops (`move`, `permute`, `group_permutation`, `swap*`, `swizzle`, `cndmask`, `index_generation`, inline permlanes) | 30 | lane permutation shared with DS permutes |
| 1f | scalar SALU integer ops (126 inline, `move`, `set_mode`) | 134 | SCC outputs, mode-register setters |
| 1g | dual-issue integer (`execute`, inline) | 10 | VOPD pairing |
| 1h | integer DOT and integer WMMA/SWMMAC | 6 | matrix layouts (shared with Batch 4) |

Batch 1 has 7 exhaustive candidates. Recommended first implementation batch:
Batch 0 items 1-3 together with steps 1a-1c. They exercise every
infrastructure piece (validation order, DPP, EXEC, carry masks, write order) on
the simplest arithmetic, and BITOP3 already has a translated kernel and
`bv_decide` lemmas.

## Batch 1b: 175 FP-typed entries without host FP

FP compares and class tests (90), integer-coded conversions (32), scalar (28),
math (11), fp (10), graphics (4). This batch introduces `RjArith/Float/Format`
and `Float/Unpacked` (decode, classify, flush, NaN predicates). 59 of the 175
do not support strict mode; their compatibility resolves to loose (57) or
dedicated code (2), which must be translated as well.

## Batch 2: FP core and host-IEEE models

- `Float/Round`, `Float/Ops`, `Amdgpu/Policy`, `Amdgpu/Modifiers`.
- `Float/Host`: correctly rounded binary32/binary64 operations for loose and
  compatibility paths, with NaN-selection rules observed from the pinned binary
  per call site (gap G4; 1,334 candidate entries, 107 observed). Vectors with NaN
  inputs are mandatory for every host-IEEE entry.
- Entries: the 46 FP selection candidates, gfx1250/gfx12 FP32/FP16/BF16
  add/sub/mul/fma, scalar SALU FP.

## Batch 3: conversions

FP8/BF8 (OCP and FNUZ), FP6/FP4, E8M0, scaled and stochastic-rounding
conversions, packing.

## Batch 4: DOT and WMMA/SWMMAC

gfx1250 matrix layouts and the baseline accumulation order; compatibility runs
the loose sequential host-float accumulation for gfx1250 WMMA, which is
permitted by NaN freedom for most entries; `V_WMMA_F32_16X16X32_F16` and
`V_WMMA_F16_16X16X32_F16` stay host-dependent because upstream promises NaN
priority in Compatibility (upstream finding U4).

## Batch 5: transcendentals and division helpers

Integer fixed-point models (`math/*_model.h`) for exact modes; gap decisions:
G1 and G3 loose/compatibility behaviour stays `notTranslated`; G2 (FP16 EXP/LOG
through double `exp2`/`log2`) is defined as correctly rounded exp2/log2 and
validated exhaustively against all 65,536 inputs and the upstream FNV hashes.

## Batch 6 and 7

gfx950 (383 entries with hardware-captured evidence in mode 7) then gfx942
reuse the kernels with additional policies; the remaining RDNA/CDNA targets,
dual issue and graphics follow.
