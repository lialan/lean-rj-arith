# Lean library design (after Phase 0)

How the Phase 0 findings shape `RjArith`. The rules in `docs/SPEC.md` §5-§6 stay
in force; this note records what the data added.

## Modules from the primitive groups

`inventory/db/primitives.jsonl` groups the 9,480 C++ functions into 27 semantic
primitives (no function unattached). Their Lean homes:

| Primitive groups | Lean module | Notes |
|---|---|---|
| validation-dispatch, source-modifiers, output-modifiers | `Core/Validation`, `Core/Flags`, `Amdgpu/Modifiers` | validation reaches 4,066 entries; modifiers are shared by most FP entries |
| lane-permutation-exec | `Core/Wave`, `Core/Dpp`, `Lane/*` | reaches 2,539 entries through EXEC handling and DPP |
| bit-layer, integer-ops, dual-issue | `Int/*`, `Amdgpu/Dual` | no host FP; Batch 1 |
| compare-predicates, selection, nan-policy | `Amdgpu/Compare`, `Amdgpu/Select` | compare predicates are the largest group by entries |
| decode, parametric-rounding, stochastic-narrowing, integral-rounding, round-to-odd, fp64-rounding, status-classification | `Float/Format`, `Float/Unpacked`, `Float/Round`, `Amdgpu/Status` | generic, parameterised by format and policy |
| exact-fma, fp-arithmetic, aligned-dot-accumulation, ordered-fma-chain, matrix-layouts | `Float/Ops`, `Float/Host`, `Amdgpu/Dot`, `Amdgpu/Matrix` | `Float/Host` models the host IEEE operations of loose and compatibility paths |
| fixed-point-transcendental, two-over-pi-table, division-helpers | `Amdgpu/Math` | integer models; the 2/pi table is computed, not copied |
| graphics-fixed-point | `Amdgpu/Graphics` | last |
| host-libm-math | none | the G1/G3 behaviour is `notTranslated`; G2 is defined mathematically |

## Naming

- Entry mirror: `RjArith.Api.<entry>` in module `RjArith.Api.<Family>` (the
  BITOP3 seed follows it).
- Kernel: by primitive group and forwarding template, e.g. `RjArith.Int.bitop3`;
  `semantic_mapping.jsonl` records the proposed module and kernel per entry.

## Operands and aliasing

- M8 measured exact read and write extents for every operand; Lean adapters
  use them, and kernels take whole operand vectors.
- 719 output operands are also read (tied accumulators, partial 16-bit writes,
  swaps). Their old values are explicit kernel inputs, beside the inactive-lane
  old values that `Vgpr.mapExec` already takes.
- 87 entries document a write order between outputs (e.g. the carry of
  `v_add_co_u32` after VGPR D); it matters only when outputs alias, and V1
  confirmed every recorded aliasing case against a re-execution.

## Semantics modes

- Mirrors take the raw `flags` and reproduce the upstream validation order;
  reserved modes return `INVALID_FLAGS`.
- Mode 1 (best-effort) falls back to loose where strict rejects, as upstream
  does; 707 entries are loose in mode 1.
- Mode 7 is translated per entry from the probe: it equals an explicit mode for
  3,886 entries; the 178 with dedicated behaviour (78 numerically) get their own
  definitions.
- Data-dependent rejection (8 gfx1250 packed FP16 min/max entries reject NaN
  inputs in strict mode) is part of the mirror, not an error of the port.

## NaN freedom

`Core/NaN` implements SPEC decision 6. `ElemFormat.isNaN` classifies f16, bf16, f32, f64, OCP
and FNUZ FP8 encodings with masks that `bv_decide` bit-blasts. `laneBits` concatenates a
lane's VGPR words with `++` (VGPR 0 lowest) and `ElemLayout.elem` slices it with
`extractLsb'`; `elem_one`/`elem_two` rewrite elements of one- and two-VGPR operands into
slices of the words, so with `ElemFormat.width` in the simp set `bv_decide` proves element
facts (`isNaN_f64_two`). Mirrors return a `MirrorOut`: per VGPR output operand
the representative value and a per-(lane, element) `Freedom` map, `Freedom.exact` or
`Freedom.written exec written` for floating-point outputs of loose-model calls. Proofs quantify
over `OutOperand.Allowed`/`MirrorOut.Allowed` (Bool forms `allowed`, agreement lemmas), never
over the representative alone, and use `allowed_refl`, `allowed_exact`, `allowed_nonNaN`,
`allowed_NaN`, `allowed_lane_exact` and `allowed_inactive`. Bits above the last whole element
(whenever 32 times the VGPR count is not a multiple of the width, e.g. `fp6` in 4 VGPRs or
`f64` in an odd number of VGPRs) compare exactly, a stricter reading than the SPEC text.
Non-VGPR outputs (masks, SCC, status) are always exact; they become plain `MirrorOut` fields
when the first mirror needs them.

## Host floating point

- No `Float` anywhere in `RjArith`. Loose and compatibility paths that use host
  IEEE operations are modelled by `Float/Host` (correctly rounded binary32 and
  binary64 with the default environment).
- NaN payloads from host operations depend on the compiled code (G4, observed
  for 107 entries; the baseline WMMA reduction alternates operand order with
  k mod 4). Each such site gets a named NaN rule observed from the pinned
  binary and re-checked on every re-pin.

## Proofs

- Integer, bit and lane kernels are written over `BitVec` operations that
  `bv_decide` supports (the BITOP3 seed proves selector, XOR3 and operand-swap
  lemmas for all inputs). `rjlint` reports the compiler trust these proofs add.
- FP kernels get exact-value specifications beside the implementations; small
  IEEE formats are cross-checked against `fp-lean` in the test package.
