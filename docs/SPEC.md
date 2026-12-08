# Lean-RJ-Arith: Project Specification (refined)

Status: draft 2, 2026-12-07, updated with the Phase 0 results (generated reports in
`reports/`, database in `inventory/db/`). Supersedes the original project prompt. Every
factual claim about upstream is pinned to rocm-systems `e74d2436` and is backed
by [the upstream survey](findings/2026-12-07-upstream-survey.md).
The executable plan for the first phase is
[plans/2026-12-07-phase0-batch0.md](plans/2026-12-07-phase0-batch0.md).

## 0. What changed relative to the original prompt, and why

The original prompt is sound in spirit (pure Lean, no fallback, provenance,
inventory first). Surveying the pinned source showed several premises that are
wrong or underspecified, which this specification corrects:

1. **"The portable scalar implementation" is not one function per entry point.**
   Every rj-arith entry point takes a *semantics mode* (`flags` bits 16..18:
   loose, best-effort, strict, strict+FP-status, compatibility) and a *CPU level*
   (`flags` bits 0..3). Exact modes are bit-identical across CPU levels (upstream
   tests enforce this), but loose results legitimately differ between the
   portable path and the AVX2/AVX-512 paths (different libm use, different
   accumulation order). The reference is therefore defined per
   **(entry point, mode)**, evaluated at **CPU level 0 (baseline)**; see §3.
2. **gfx1250 is mostly *not* bit-exact upstream.** At the pin, gfx1250 FP32
   ADD/SUB/MUL, FP16 arithmetic, the shared conversion/PACK/FP64 kernels, all
   WMMA/SWMMAC, scaled conversions, TANH, and the pseudo-scalar transcendentals
   reject strict modes. Compatibility mode (rocjitsu's default) still runs them,
   entry by entry, either through the exact-capable integer model (e.g. FP32
   ADD/SUB) or through the loose path (WMMA, TANH, scaled conversions, scalar
   `S_ADD_F32`). "Bit-exact in Lean" for gfx1250 therefore mostly means
   "bit-exact with respect to rocjitsu's compatibility or loose software model",
   which is not a hardware-qualified model. This specification makes that
   explicit with a separate *qualification* axis (§4) that the downstream prover
   must surface in every proof. Phase 0 measured it: of the 886 gfx1250
   instructions computed through rj-arith, 584 have a strict-capable path that
   the VM does not refuse, 293 are compatibility-only, and 9 are
   host-dependent (`reports/gfx1250_coverage_report.md`).
3. **Some default-mode gfx1250 paths call host libm** (`tanhf`, `exp2f`,
   `log2f`) or rely on host `float` NaN selection. These are semantic gaps by
   the original prompt's own rule ("if the source does not uniquely define a
   portable result, it is a gap"). They are listed in §10 with resolution
   options; nothing is silently invented.
4. **The unit of translation is the template + policy, not the entry point.**
   4,067 public entry points collapse to 2,442 names without the wave suffix and
   1,192 mnemonics without wave and architecture suffixes; 1,955 entry points
   are one-line forwards into 217 templates and 1,407 call another public entry
   point. The Lean library is organized around shared kernels, policy records,
   and a generic wave lifting; per-entry-point definitions are thin adapters.
5. **Dependency closure is computed mechanically, not by reading.** Phase 0
   derives the per-entry transitive closure and the host-FP-operation audit from
   an LLVM IR call graph of the portable translation units, compiled with the
   upstream flags, then reconciles it with source-level tracing. This is what
   makes "complete inventory" achievable for 83k lines of portable code.
6. **Mode and control support is measured, not transcribed.** The oracle
   harness calls every entry point in every mode and with each documented
   control bit, so the support matrix (and data-dependent rejections) comes
   from the pinned binary, cross-checked against COVERAGE.md and header prose.
7. **"No fallback / no opaque" is enforced by tools**: a Lean lint executable
   (`rjlint`) walks the compiled environment and rejects `axiom`, `opaque`,
   `partial`, `unsafe`, `@[extern]`, `@[implemented_by]`, and any reachability of
   `Float`/`Float32`/`sorryAx` from a core definition; it reports, per theorem,
   any trust beyond the standard axioms (e.g. `bv_decide` native certificates).
   A prototype is verified to build and run on Lean v4.36.0.
8. **The Lean API has two layers**, because the downstream consumer is an ISA
   equivalence prover, not a C caller: typed per-lane *kernels* (what proofs
   use; bit-blastable where practical) and C-ABI-shaped *entry-point mirrors*
   (what differential tests use), connected by proved lifting lemmas.
9. **Phase 0 deliverables are slimmed to one machine-readable database** (JSONL)
   with generated views and reports, instead of hand-maintained parallel
   JSON/CSV/report files that can drift apart.
10. **Arithmetic outside rj-arith is called out.** For gfx1250, 872 of 885
    ALU instructions do reach rj-arith, so the library covers almost all ALU
    arithmetic. The rest (PC arithmetic, hwreg, timer, no-ops), all 196 atomic
    memory operations, operand decoding, part of DPP routing, and VOPD/WMMA
    register plumbing live in VM code. They are inventoried because the ISA
    prover will need them from another source; the MR-ISA XML carries no
    pseudocode, so that source is not the XML.

## 1. Objective

Build `RjArith`, a Lean 4 library that reproduces the observable behavior of
rocjitsu's `rj-arith` entry points, per entry point and semantics mode, with
transparent, kernel-reducible definitions and no external execution engine.

- Priority order of architectures: everything reachable from **gfx1250**
  (CDNA5) instruction handlers first, then **gfx950**, then **gfx942**, then
  the remaining RDNA/CDNA targets and graphics.
- Primary consumer: a separate Lean AMDGPU ISA semantics and program-equivalence
  prover (LLVM AMDGPU combine/ISel verification, ISA-to-ISA equivalence,
  synthesis, superoptimization). Every design decision below favors that
  consumer: pure total functions over `BitVec`, explicit controls, explicit
  variant selection, proofs that lift kernels to waves.
- End state: for every in-scope (entry point, mode) pair, a Lean definition that
  is closure-checked, reproduces the upstream unit tests, agrees with the oracle
  on differential and (where tractable) exhaustive vectors, and carries
  provenance and qualification metadata.

### Non-goals

- Claiming equivalence to physical GPUs. Hardware qualification is metadata
  imported from upstream evidence, never produced or upgraded by this project.
- Reproducing AVX2/AVX-512 loose results. Only the baseline path is the
  reference for loose modes.
- GETREG/SETREG, memory, image sampling, decoding, scheduling: they are outside
  rj-arith by its own design contract.

## 2. Ground truth at the pin (summary)

| Item | Value |
|---|---|
| Upstream | `ROCm/rocm-systems` `develop` @ `e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3` (2026-12-07) |
| rj-arith | `emulation/rocjitsu/lib/arith/`, MIT, 1,073 files |
| Portable code | 149 `.cpp` + 192 `.h`, about 83.2k lines; x86-64 SIMD adds about 45.8k lines |
| Public API | 4,067 hand-written C declarations in 13 family headers (no macro generation); 4,064 take `uint64_t flags` first |
| Collapsed | 2,442 names without wave suffix; 1,192 mnemonics without wave and arch suffix |
| Structure | 1,955 entries forward to 217 targets; 1,407 call another public entry; 187 distinct internal callees; 9,480 C++ functions in the portable IR (1,724 SIMD alternatives, 27 LLVM intrinsics, 11 libm symbols external; none unexplained) |
| Arch suffixes | gfx950 589, gfx12 445, gfx1250 290, gfx10 272, gfx1150 242, gfx942 236, gfx908 190, gfx9 54, gfx90a 29, gfx1010 16, gfx1030 12, unsuffixed 1,693 |
| Errors | `SUCCESS`=0, `UNSUPPORTED_SEMANTICS`=1, `INVALID_FLAGS`=2, `UNSUPPORTED_FP_STATUS`=3; reserved modes 4..6 give `INVALID_FLAGS` |
| Mode support (M8 probe, default controls, CPU level 0) | modes 0, 1, 7 succeed for all 4,064 arithmetic entries; strict (2) for 3,294 plus 8 data-dependent (gfx1250 packed FP16 min/max reject NaN inputs); strict+status (3) for 1,684; reserved 4..6 always `INVALID_FLAGS` |
| Mode 7 resolution (M8) | compatibility equals an explicit mode for 3,886 entries and has dedicated behaviour for 178 (78 numerically, the rest only add compatibility FP-status causes); the static M4 scan (strict 2,454, loose 232, strict+status 55, best-effort 31, 1,295 resolved inside helpers) agrees where it is decidable |
| Build semantics | C++20, `-ffp-contract=off`, baseline `-march=x86-64`, `-fno-math-errno` on `pseudo_scalar.cpp` only; links `rj_cpu` and libm (imports `fmaf`, `fma`, `exp2f`, `log2f`, `exp2`, `log2`, `tanhf`, `sqrt`, `nextafter`, `ldexp`, `ldexpf`, `frexp`, `fmod`) |
| Hidden state | none: no mutable globals, `thread_local`, RNG, `fenv`, `long double`, `__int128`, allocation; tables are `constexpr` |
| ISA spec | `shared/machine-readable-isa/isa/amdgpu_isa_cdna5.xml` (GPUOpen `AMD_GPU_MR_ISA_XML_2026_08_06`), plus gfx1251 delta |
| Test corpus | `ROCm/rocjitsu-test-corpus` @ `bd34554d56fcc708ab291fcaa5e8a8b0a7f22dfa` |
| gfx1250 ISA | 1,325 instructions in `amdgpu_isa_cdna5.xml` (VALU 673, SALU 212, VMEM 362, SMEM 28, wave control 21, branch 16, message 11, trap 2); gfx1251 delta adds 9 VOP3P (packed F64/U64, F64 WMMA) |
| gfx1250 wave | wave32 only (`isa/arch/amdgpu/cdna5/isa.h:74`); the 59 `_w64_gfx1250` entry points are unreachable from gfx1250 |
| gfx1250 to rj-arith | 872 of 885 base SALU+VALU instructions call rj-arith (even moves and bit ops); base instructions reach 848 wave32 entry points at call sites and 863 including shared helpers (586 unsuffixed, 231 `_gfx1250`, 44 `_gfx12`, 2 `_gfx942`); 873 over all records including the gfx1251 delta |
| gfx1250 classes (Phase 0) | 1,335 records: rj-arith/exact 584, rj-arith/compat-only 293, rj-arith/host-dependent 9, vm-arith 203 (incl. 195 atomics), non-arith 246; arithmetic coverage 886 / 1,089, total ISA coverage 886 / 1,335 |
| Upstream test vectors (V1) | 14,703,284 upstream test calls recorded through `ld --wrap`, re-executed at CPU level 0: 1,231,686 deduplicated reference vectors for 4,032 of 4,064 entries; no strict-mode SIMD/baseline disagreement; no V1 rows: the only exact-mode differences (two BF8 WMMA entries in compatibility mode) are NaN-only on loose-model calls and permitted by NaN freedom (§3) |
| ISA XML semantics | none: the MR-ISA XML has descriptions, encodings and operand formats but no pseudocode; it cannot serve as an independent semantics source |
| Upstream tests | 3,897 `TEST` cases in 224 executables (3,902 ctest entries); on nod 3,901 pass, 1 fails (`rj_arith.baseline_linkage`: binutils 2.38 `nm -C` cannot demangle a GCC 13 symbol; passes with `llvm-nm`) |
| Golden forms | inline hex tables (7 capture struct types in 11 files), FNV-1a digests over complete input domains (`tests/common/capture_hash.h`), and mostly computed references; no data files in the tree |
| Hardware captures | not in rocm-systems or the corpus (COVERAGE.md names `.bin` files that are not published); **no gfx1250 captures exist** |
| gfx1250 in tests | 214 test cases call `_gfx1250` entries; 33 entries succeed in strict mode (FP8/BF8 conversion, integer DOT4, dual ops, FP32 min/max family); 237 return `UNSUPPORTED_SEMANTICS` in strict; all 41 unsuffixed gfx1250 WMMA/SWMMAC entries reject strict |
| Oracle build | ~1.5 min on nod (configure 21 s, `lib/arith/all lib/cpu/all` 64 s); `librj_arith.a` 14.1 MB, all symbols `GLOBAL HIDDEN` but statically linkable from C (`-std=c2x`, headers use `constexpr`) |
| Call recording | `ld --wrap` trampolines for all 4,064 entries relink all 224 test binaries; 14.7M recorded top-level calls, 4,032 of 4,064 entries exercised |

## 3. The reference model

For entry point `e` and semantics mode `m`, the reference `R(e, m)` is:

- the function `rj_arith_e` from rocm-systems at the pinned commit,
- built with the recorded configuration (`inventory/upstream.lock.json`:
  compiler, flags including `-ffp-contract=off`, CMake options),
- called with `flags` whose CPU-level field is `RJ_CPU_BASELINE` (0) and whose
  semantics field is `m`, all other `flags` and `instruction_flags` bits being
  inputs,
- on an x86-64 host in the default FP environment (round-to-nearest-even,
  denormals enabled, exceptions masked), which the library contract requires,
  whose glibc runs its fma3 `fmaf`/`fma` (`__fmaf_fma3`/`__fma_fma3`: FMA
  usable, which default tunables give on the oracle host).

**Host libm dispatch**: glibc 2.35 selects its `fmaf`/`fma` implementation at
run time (`__fmaf_ifunc`/`__fma_ifunc`): the fma3 path (one FMA instruction)
when FMA is usable, which glibc decides from the CPU `fma` bit alone (no AVX2
check: `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2` keeps it), else FMA4, else the
SSE2 software path (also chosen by `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`).
Every implementation is correctly rounded, but the NaN results differ: the fma3
path returns the first NaN of y, x, z, quieted, while the software path can
return another NaN operand and, for double `fma`, the default NaN for
0 × ∞ + NaN. The reference is defined on the fma3 path;
`inventory/upstream.lock.json` (`host.libm_dispatch`) records the glibc
version, the CPU `fma`/`fma4` bits, the tunables and the implementation a
behavioural NaN probe selected, `oracle/host_ieee` runs the same probe and
refuses to run on another path, and `RjArith.Float.Host.fma` models the fma3
path.

**Observable result**: the return code; on success, every destination word
(including inactive lanes, which must be unchanged), every scalar output (carry
and comparison masks, SCC-like outputs), and every FP-status register
(`trapsts`, `excp_flag_user`), which accumulate by bitwise OR. On error, all
outputs are unchanged by contract, so the observable result is just the code.

**Aliasing**: the C contract allows whole-VGPR aliasing, forbids partial
overlap, and specifies that sources are conceptually read before destinations
are written. The Lean model is therefore purely functional: outputs are
computed from immutable inputs. Two places still need explicit modeling and are
recorded per entry point in the inventory: (a) destinations that are also
inputs (old destination for inactive lanes, DPP bound-control preservation,
accumulating forms such as SWMMAC that read `d`, DOT2C) and (b) the documented
write order when two outputs alias (e.g. `v_add_co_u32` writes the scalar carry
after VGPR D). The oracle harness tests aliasing configurations to confirm the
functional model rather than assuming it (`oracle/alias/alias_check.py`, `status.md`);
where it does not hold (D = A in `V_SWAP_B16`, `V_PERMLANE16/32_SWAP`), aliased-call
mirrors and alias rules model the shared VGPR (`RjArith.{Api,Lane}.SwapAlias`).

**Best-effort (mode 1)** is rj-arith's own documented semantics ("exact where
supported for these controls, loose otherwise"). Modeling it faithfully is
required and is not a "fallback" in the sense of §5: the fallback ban is about
execution engines, not about rj-arith's specification.

**Compatibility (mode 7)** is rocjitsu's runtime default and is what rocjitsu
simulations of real kernels observe. It is modeled per entry point by its
upstream resolution (usually to strict, sometimes to loose, sometimes to
dedicated code).

### NaN freedom (decision 6)

Upstream constrains NaN sign and payload only for bit-exact semantics: its loose
tests accept any NaN for an expected NaN (`docs/arith-design.md`, testing), and
differing NaN selection is permitted only in Loose
(`include/rj_arith/detail/rj_arith_wmma.h:493-494`). The reference model follows
that contract.

- **Where it applies.** A call is *NaN-free* when it executes the loose model:
  mode 0; mode 1 when strict semantics would reject that call (best-effort
  fallback); mode 7 when the code that runs in mode 7 is the loose model's (its
  probe match set contains mode 0, or its static resolution is LOOSE through
  `resolve_compatibility(..., LOOSE)` or `loose_only` and nothing on the path
  reads the semantics before that resolution). The resolution that counts is the
  one the code executes, not the resolver call: the unqualified gfx10
  `V_INTERP_P1_F32`/`V_INTERP_P2_F32` entries compute `loose` from the
  unresolved flags before `loose_only` resolves Compatibility to LOOSE
  (`interp_gfx10.cpp:92-93`), so mode 7 never takes their loose path (the native
  mixed FMA, `:165`, `:242-254`) and runs the deterministic
  `graphics_rounding::fma_f32` path (`:297-301`): their mode 7 is bit-exact.
  Bit-exact paths (modes 2 and 3, mode 1 when strict accepts the call, mode 7
  resolving to or executing an exact path) are not NaN-free.
- **What it frees.** Only written elements of floating-point outputs of a
  NaN-free call. Inactive lanes, preserved halves, integer outputs, lane masks,
  SCC and status registers stay exact. Infinities keep their sign, and non-NaN
  values stay bit-exact with respect to the baseline path.
- **Element formats.** `f16`, `bf16`, `f32`, `f64`; OCP `fp8_e4m3` (NaN is
  S.1111.111), OCP `bf8_e5m2` (exponent all ones, mantissa nonzero); FNUZ
  `fp8_e4m3_fnuz` and `bf8_e5m2_fnuz` (single NaN encoding `0x80`); unsigned
  `fp8_e5m3` (single NaN encoding `0xff`), which CLAMP selects per call for the
  gfx1250 FP8 narrowings (the output's `clamp` format); `fp6`/`fp4`
  and `int` (no NaN). An operand's lane bits (its VGPR words for that lane
  concatenated, VGPR 0 lowest) split into elements of the format's width.
- **Semantics.** A mirror returns a representative result and a freedom map.
  The allowed outputs are
  `{out | for every element e: out[e] = rep[e] or (free[e] and isNaN(rep[e]) and isNaN(out[e]))}`.
  Whether a result is NaN is deterministic; only the NaN bits vary.
- **Tests.** `rjtest` accepts an oracle vector when the oracle output is in the
  allowed set of the Lean result.
- **Prover.** Equivalence and refinement are stated over the allowed set, for
  every NaN choice, never over the representative alone: NaN bits can flow into
  later integer, class or sign operations, so a single canonical NaN would make
  unsound equivalence proofs possible.
- **Effect on gaps.** G4 rows on NaN-free calls are covered by this rule. G4
  stays open for host-IEEE arithmetic on bit-exact paths, which needs
  NaN-input verification against the oracle. In the bit-exact modes 2 and 3,
  `tools/g4_verification.py` does that verification for the pinned build. It
  writes `inventory/g4_verification.json` and `oracle_verified` in
  `gaps.jsonl`. A candidate row is verified when every oracle record of its
  entry replays through the Lean mirror, and its records of that mode feed
  NaNs into its floating-point inputs: two distinct NaNs in one element
  position (the generator category `nan_pair`), one NaN when the entry has a
  single floating-point input, and no written NaN when it has none. A
  verified row is still a G4 row, and a re-pin verifies it again. Upstream
  finding U1 runs the loose model in mode 7 and is therefore permitted.
- **Refinements applied by the inventory (each frees fewer calls).** A loose
  resolution counts only if the executed functions (M5b) equal mode 0's, so a
  compatibility-specific policy handed to a loose kernel stays exact. A mode-7
  closure whose `resolve_compatibility` sites resolve only to exact modes is not
  NaN-free (`helper-strict`). Where the upstream header or source promises
  deterministic NaN priority in Compatibility (e.g. `rj_arith_wmma.h:43,61`,
  `src/fp/fp64.cpp:79`), mode 7 is not NaN-free for that entry
  (`upstream-nan-priority`, 103 entries); contradicting data is upstream
  finding U4. A mode-7 resolution chosen by a control word (gfx942
  `V_CVT_F16_F32` resolves loose only under SDWA, `conversion16.cpp:721`) is
  not NaN-free (`compat-conditional`). When the format width does not divide
  the lane bits, the bits above the last whole element compare exactly.
- **Measured at the pin** (`reports/semantic_gap_report.md`): NaN-free calls are
  loose for all 4,064 entries in mode 0; in mode 1 669 loose and 167 per-call;
  in mode 7 512 loose; modes 2 and 3 none. G4: every observed row except two in
  mode 7 is covered. The uncovered candidate rows of mode 2 (674) and mode 3
  (248) are all verified against the oracle for the pinned build. Candidate
  rows remain open in mode 1 (724) and mode 7 (873).

## 4. Semantic variants and qualification

Each Lean entry-point mirror takes the mode as input, exactly like the C API.
Separately, each (entry point, mode) record in the inventory carries a
**qualification tier**, copied from upstream evidence (headers, COVERAGE.md,
tests, capture files), never inferred:

| Tier | Meaning |
|---|---|
| `hw-captured` | upstream reports agreement with hardware captures (device and capture id recorded) |
| `inherited-model` | an older rocjitsu software model, not newly qualified |
| `isa-identity` | assumed equal to another target by ISA identity (e.g. gfx1150 to gfx1100) |
| `loose` | approximate by contract; reproducible only at the baseline CPU level |
| `rejected` | the mode returns an error for these controls |

Phase 0 result (`reports/qualification_report.md`): in mode 2, 478 entries are
`hw-captured` (70 audited sentences), 117 `inherited-model`, 762 `rejected`,
2,707 `unknown`. `isa-identity` is never assigned per entry, because the
identity statements concern gfx1150 reusing unsuffixed entries; such sentences
are recorded as `isa_identity_at`. Capture statements about a modifier or
feature (OMOD, CLAMP, NaN priority) are recorded as `feature_scope_at` and do
not set an entry's tier.

The downstream prover must be able to state which tiers a proof depends on.
For that reason the Lean kernels are parameterized by an explicit `Variant`
rather than baking one choice in, and the inventory generates a "default variant
per instruction" table (exact qualified > exact inherited > compatibility >
loose) that the ISA layer may use, with the choice recorded.

## 5. Hard requirements (kept from the original prompt, now enforced)

1. **Pure Lean core.** `RjArith` depends only on the Lean toolchain (`Init`,
   `Std`; `Lean` only in tooling libraries). No Mathlib, no FFI, no Rocjitsu,
   no C/C++, no Python at build or run time.
2. **No host floating point.** `Float`/`Float32` must not be reachable from any
   core definition. Where the *reference* computes with host `float`/`double`
   (loose and some compatibility paths), Lean models those operations
   explicitly as IEEE 754 binary32/64 round-to-nearest-even operations plus the
   x86 NaN-selection rule, as named, documented definitions. That is a model of
   the reference, not a substitute for it.
3. **No opaque semantics.** Forbidden in core: `sorry`, `axiom`, `opaque`,
   `partial def` (it compiles to an opaque constant the kernel cannot unfold),
   `unsafe`, `@[extern]`, `@[implemented_by]`, uninterpreted functions, dummy or
   placeholder results. Lookup tables are allowed only when copied verbatim
   from upstream with provenance and a check that regenerates or hashes them
   from the pinned source (e.g. the TRIG_PREOP table, transcendental
   coefficient tables).
4. **Explicit failure.** Upstream errors are reproduced exactly. Anything not
   yet translated returns `RjError.notTranslated detail`, which never equals an
   oracle result and is counted as a failure by the test runner. Unsupported
   exact semantics never degrade to loose unless the mode is best-effort and
   upstream does the same.
5. **Closure.** A definition is complete only when every constant reachable from
   it is either a core Lean primitive on an allowlist or another `RjArith`
   definition with provenance. `rjlint` computes this from the compiled
   environment.
6. **Oracle isolation.** The oracle harness (C++, links the pinned upstream
   static library) lives in `oracle/`, is built by CMake, and is not a Lake
   dependency. Lean consumes only generated test-vector files.
7. **Provenance.** Every `RjArith.Api.*` definition and every kernel carries an
   `Upstream: <path>:<lines> @ <short-sha>` line in its docstring; `rjlint`
   requires it for entry-point mirrors. The inventory stores a hash of each
   upstream function body so that a re-pin flags stale translations.
8. **Licensing.** rj-arith and rocjitsu are MIT (Copyright (c) 2025-2026 AMD).
   Translated code is a derivative work: keep the MIT license and AMD notice in
   `LICENSE`/`NOTICE`, SPDX headers in every file. The MR-ISA XML is referenced
   by URL and hash, not vendored, until its license is reviewed.

## 6. Lean architecture

```
lean-rj-arith/
  lean-toolchain                leanprover/lean4:v4.36.0
  lakefile.toml
  RjArith/                      core library (Init/Std only)
    Core/Basic.lean             RjError (Lean-only notTranslated, badFrame), Semantics; BitVecRuntime.lean
    Core/Flags.lean             total decoding of flags/instruction_flags, upstream validation order
    Core/Wave.lean              Vgpr n = Vector (BitVec 32) n, EXEC lifting, multi-VGPR operands
    Core/Dpp.lean               DPP8/DPP16 source routing, bound control, FI
    Core/Frame.lean, Output.lean call frames, Mirror, MirrorOut (Validation.lean re-exports Flags)
    Int/*.lean                  integer kernels: BITOP3, carry/borrow, saturation, bit counts, bitfield, funnel, mul-hi
    Float/Format.lean           binary16/32/64, bf16, tf32, OCP/FNUZ fp8 e4m3/e5m2, fp6, fp4, e8m0
    Float/Exact.lean            exact values (sign, Nat significand, Int exponent): add/mul/fma, div/sqrt proxies
    Float/Unpacked.lean         classify, decode/encode, special encodings, NaN rules
    Float/Round.lean            rounding with mode, tininess rule, flush, overflow, round to odd
    Float/Status.lean           exception flags and their cause bits, OR accumulation
    Float/Host.lean             IEEE models of the C++ float/double operations (x86 SSE NaN rule)
    Float/Narrow.lean           bit-level FP8/BF8/FP6/FP4 narrowing, nearest-even and stochastic
    Amdgpu/Policy.lean          guest FP controls (GuestFp), targets, NaN policies
    Amdgpu/Modifiers.lean       NEG/ABS/OMOD/CLAMP, output processing, SDWA where accepted
    Amdgpu/<Family>/*.lean      FP-family kernels: Compare, Fp, Scalar, Conversion, Math, Dot, Wmma, Mfma, Dual, Graphics, Register
    Api/<Family>.lean           one Mirror per rj_arith_* entry point, Api.<Family>.registry; Registry.lean
  RjArithTest/                  rjtest: generic runner over frames and the registry, test-only entries
  RjArithLint/                  rjlint (exe; imports Lean)
  oracle/                       C++ harness + CMake against the pinned upstream build
  inventory/                    tools + JSONL database + generated views
  reports/                      generated and hand-written reports
```

Design rules:

- **Kernels are per-lane, pure, total**, typed over `BitVec`, parameterized by
  `(policy, variant, decoded controls)`. Wave behavior (EXEC, inactive lanes,
  DPP routing, wave32/wave64) is one generic lifting with proved lemmas
  (`Vgpr.mapExec_inactive` and friends), not re-implemented per entry point.
- **Entry-point mirrors** are `Mirror := Frame → Except RjError MirrorOut`: a `Frame` holds
  `flags`, `instruction_flags`, EXEC and the named operands of one call (vector format v1),
  and each family registers its mirrors (`RjArith.Api.<Family>.registry`). Mirrors decode the
  frame, reproduce the upstream validation order and call typed kernels; `_eq` theorems state
  it (`docs/lean_library_design.md`, "Mirror calling convention").
- **Bit-blastable by construction where practical.** Integer, bitwise, lane,
  compare, and small-format FP kernels are written over `BitVec` operations
  that `bv_decide` supports (no `Nat.testBit` on literals, no list folds in
  the hot path). Wide FP and matrix kernels may use `Nat`/`Int` internally for
  readability; when the prover needs them in SAT form, a bit-level variant is
  added with an equality proof.
- **Proof-facing spec layer.** FP kernels compute in specification form where
  upstream's integer model allows it: one `round` of an exact value
  (`Float/Exact`, `Float/Round`), e.g. the FP32 FMA is `round` of the exact
  `a * b + c` where upstream narrows a round-to-odd FP64 intermediate. The
  agreement with upstream is established by differential tests against the
  pinned binary and its headers (`oracle/`, `docs/lean_library_design.md`
  "Float layer"), and by closed `decide` examples; general theorems relating
  kernels to `round` (§8 4(b)) are still to be written. Generic IEEE behavior
  can additionally be cross-checked against `fp-lean` (opencompl/bitwuzla) for
  small formats in a separate test package, never as a core dependency.
- **Data representation**: lane words `BitVec 32`; VGPR `Vector (BitVec 32) n`;
  multi-VGPR operands `Vector (Vgpr n) k`; EXEC `BitVec n`; status deltas
  `BitVec 32` that callers OR into the old register.

## 7. Phase 0: inventory (methodology and deliverables)

Phase 0 builds one JSONL database from the pinned source and the pinned binary.
Reports and CSV views are generated from it; summary numbers are never typed by
hand.

### 7.1 Discovery methods and reconciliation

| Method | Source | Produces |
|---|---|---|
| M1 header parse | `include/rj_arith/detail/*.h` | declarations, parameter lists, contract comments |
| M2 compiler AST | `clang -Xclang -ast-dump=json` of the umbrella header, C++17 and C23 | authoritative signatures |
| M3 symbols | `nm` of the built `librj_arith.a` | defined `rj_arith_*` symbols |
| M4 definitions | regex + brace matching over `src/**/*.cpp` | definition site, forward target, template and template arguments |
| M5 IR call graph | clang 22 `-O0 -emit-llvm -gline-tables-only` of the 149 portable TUs with upstream flags (9,480 function records, all 4,067 entries; externals = 1,724 SIMD alternatives + 27 LLVM intrinsics + 11 libm symbols, none unexplained; `libm_shipped` maps intrinsics to the GCC build's libm imports) | static per-entry closure (union over modes), external calls, host FP instructions |
| M5b dynamic closure | a `-finstrument-functions` GCC build of the library linked with the M8 harness; libm calls counted on the reference build via `--wrap` | executed functions and libm calls per (entry, mode) in `dynamic_closure.jsonl` (a lower bound: default controls, eight input sets); every executed function lies in the static closure |
| V1 recorded tests | typed `ld --wrap` wrappers around every entry in the relinked upstream test binaries; each call re-executed at CPU level 0 on guard-paged copies | reference vectors (`docs/vector-format.md`), SIMD-vs-baseline consistency of upstream test inputs |
| M6 tests | `lib/arith/tests/**` | entry points with named tests, golden provenance |
| M7 VM bindings | `lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/{generated,cdna5,shared}` | instruction to entry-point edges per architecture |
| M8 oracle probes | generated harness calling every entry point | mode/control support matrix, data-dependent rejections |

Set differences between methods must be empty or explained in
`discrepancies.jsonl`. Phase 0 is not complete while an unexplained difference
remains.

### 7.2 Database

```
inventory/
  upstream.lock.json             pins: repos, SHAs, MR-ISA URL + sha256, compilers, flag sets, glibc, host
  upstream_vectors.manifest.json V1 vector files, counts, sha256, records_by_entry
  db/entry_points.jsonl          M1: one record per public declaration
  db/impl.jsonl                  M4: definition site, body hash, compatibility resolution, forwarding
  db/functions.jsonl             M5: one record per C++ function (callees, FP ops, definition site)
  db/closure.jsonl               M5: per-entry static closure, externals by class, libm
  db/dynamic_closure.jsonl       M5b: per (entry, mode) executed functions and libm calls
  db/m5b_nan_only.jsonl          M5b: (entry, mode, input) triples whose outputs differ only in NaN words between builds
  db/entry_modes.jsonl           M8: per (entry, mode) rc, output hashes, extents
  db/entry_probe.jsonl           M8: per entry mode support, mode-7 matches, accepted controls, in/out operands
  db/control_combinations.jsonl  M8: per entry two- and three-bit control combinations where strict disagrees with the single-bit rule
  db/gfx1250_instructions.jsonl  M7: per gfx1250 instruction handler join
  db/gfx1250_coverage.jsonl      per gfx1250 instruction final class and flags
  db/semantic_mapping.jsonl      the joined per-entry record below
  db/primitives.jsonl            27 semantic primitive groups -> functions -> entries
  db/gaps.jsonl                  G1-G6 plus generated (entry, mode) gap rows
  db/discrepancies/<M>.jsonl     per-method disagreements, explanations in <M>.explanations.json
  views/                         generated CSVs, semantic_callgraph.dot, primitive_graph.dot
reports/                         generated by tools/report.py (do not edit) + stats.json
```

Per-entry record (superset of the original prompt's schema; unknowns are the
literal string `"unknown"`, never omitted):

```json
{
  "upstream_commit": "e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3",
  "entry": "rj_arith_v_add_co_u32_w32",
  "category": "arithmetic | utility",
  "family": "integer",
  "signature": {"ret": "int", "params": [["uint64_t", "flags"], ["uint32_t", "exec_mask"], "..."]},
  "declared_at": "lib/arith/include/rj_arith/detail/rj_arith_integer.h:108",
  "defined_at": "lib/arith/src/integer/carry.cpp:131",
  "body_sha256": "...",
  "forwards_to": {"kind": "template", "name": "...", "args": ["..."]},
  "wave": 32,
  "arch_suffix": null,
  "architectures": ["gfx1250", "gfx950", "..."],
  "isa_mnemonics": [{"arch": "gfx1250", "mnemonic": "V_ADD_CO_U32", "encodings": ["VOP3SD"]}],
  "operands": {"dst": [["d", "vgpr", 1]], "src": [["a", "vgpr", 1], ["b", "vgpr", 1]],
               "scalar_out": [["carry", "mask"]], "status_out": [], "old_dst_read": ["d (inactive lanes)"]},
  "write_order": ["d", "carry"],
  "exec": "masked; carry = result & exec; empty exec -> carry 0",
  "controls": {"flags": ["semantics", "cpu"], "instruction_flags": ["DPP8", "DPP16", "..."]},
  "modes": {"0": "ok", "1": "ok", "2": "ok", "3": "ok", "7": "strict"},
  "closure": {"functions": ["..."], "host_ops": [], "external_calls": [], "status": "closed"},
  "lean": {"mirror": "RjArith.Api.rj_arith_v_add_co_u32_w32", "mirror_module": "RjArith.Api.IntegerWide",
           "strategy": "explicit-template run", "status": "passing"},
  "verification": {"upstream_tests": "unknown", "differential": "unknown", "exhaustive": "n/a", "proofs": []}
}
```

A utility entry has no `int f(uint64_t flags, ...)` contract, so it has no
`rjtest` mirror and no vectors. Its record carries `lean.status` `utility` and
no mirror. Where a Lean kernel exists, `lean.kernel` and `lean.kernel_module`
name it. `rj_arith_limit_cpu_flags` has none, because this specification pins
CPU level 0.

### 7.3 Required summary statistics (all generated, each with its denominator)

Total public entry points; arithmetic vs utility; unique templates; registered
Lean mirrors per mirror module; gfx1250-reachable entries; entries with a baseline path (expected:
all); per mode: supported / rejected / data-dependent; closed vs unresolved
closures; entries whose closure contains host FP (split: IEEE-modelable vs
libm vs NaN-choice); gfx1250 instructions by classification (below), with
arithmetic coverage and total ISA coverage reported separately.

### 7.4 gfx1250 instruction classification

Each gfx1250 instruction (from `amdgpu_isa_cdna5.xml` plus the gfx1251 delta
and the parser-injected `V_PERMLANE64_B32`) gets one `class_final`
(`inventory/db/gfx1250_coverage.jsonl`):

1. `rj-arith/host-dependent` – a reachable entry has a mode-7 gap row of G1, G2, G3, or G4-observed that NaN freedom does not cover
2. `rj-arith/exact` – otherwise, a reachable entry supports strict mode for default controls and the VM does not refuse strict
3. `rj-arith/compat-only` – the remaining instructions computed through rj-arith
4. `vm-arith` – arithmetic executed by VM code (PC arithmetic, hwreg, timer, memory atomics)
5. `non-arith` – memory without arithmetic, control flow, messages, provably state-free stubs
6. `unclassified` – static extraction could not decide (none at the pin)

Orthogonal flags: `shared` (reaches an entry without the `_gfx1250` suffix),
`vm_partial` (a VM aspect other than operand decoding), `host_ieee_mode7` (a
reachable entry performs host FP arithmetic in mode 7: IEEE-modelable value,
binary-dependent NaN payload).

Measured: exact 584, compat-only 293, host-dependent 9, vm-arith 203, non-arith
246, unclassified 0.

Static join at the pin (prototype `tools/prototypes/gfx1250_rjarith_map.py`;
Phase 0 replaces the static join with the reconciled one):

| Bucket | Instructions | Notes |
|---|---:|---|
| ALU reaching rj-arith | 872 / 885 | 860 at call sites, 12 only through shared helpers (`V_FMAC/FMAAK/FMAMK_F64`, `V_MOV_B64`, lane read/write/swap/permlane helpers) |
| ALU outside rj-arith | 13 / 885 | PC arithmetic inline in generated code (`S_ADD_PC_I64`, `S_SET_PC_I64`, `S_SWAP_PC_I64`, `S_CALL_I64`), hwreg (`S_GETREG_B32`, `S_SETREG_B32`, `S_SETREG_IMM32_B32`), timer (`S_GET_SHADER_CYCLES_U64`), empty bodies (`V_NOP`, `V_PIPEFLUSH`, `S_CODE_END`, `S_SLEEP_VAR`, `S_ALLOC_VGPR`) |
| VM refuses strict before rj-arith | 52 VALU float ops | e.g. `V_ADD/SUB/MUL_F32`, `V_FMA_F32`, F16/BF16 transcendentals, `V_PK_FMA_F16` (`generated/cdna5/vop2_exec.cpp:120`) |
| Non-arithmetic | 440 | 4 of them (`DS_PERMUTE_B32`, `DS_BPERMUTE_B32`, `DS_BPERMUTE_FI_B32`, `DS_SWIZZLE_B32`) use rj-arith lane routing |
| Atomic arithmetic outside rj-arith | 196 VMEM atomics | integer ops in `vm/amdgpu/atomic_op.h`, FP ops on host floats in `isa/arch/amdgpu/shared/fp_mode.h:35`; needed by the ISA prover, not by this library |

Semantics the ISA prover will need from outside rj-arith even for ALU
instructions: operand decoding (inline constants, literals, VGPR MSB), part of
the DPP16/DPP8 routing and DPP abs/neg (`isa/arch/amdgpu/shared/dpp_sdwa_ops.h`),
write masking, SCC/VCC writes, VOPD commit order, and WMMA register gathering.
They are inventoried with class `vm-partial`.

## 8. Verification

1. **Upstream test reproduction.** Upstream goldens are mostly computed in C++ loops or stored as
   FNV-1a digests, so they are not statically extractable. Instead, the upstream
   test binaries are relinked with generated `ld --wrap` trampolines that
   snapshot inputs before each call and record outputs and return codes
   (prototype verified: all 4,064 entry points wrapped, all non-benchmark tests
   still pass, 14.7M calls recorded). Recorded calls at CPU level 0 in strict,
   strict+status, and compatibility modes become exact vectors; recorded loose
   calls are exact only for the baseline path. FNV digest tests are reproduced
   in Lean directly (the hash and domain enumeration are small). The 32 entry
   points with no upstream test get generated vectors only, and are listed.
2. **Differential testing** against `R(e, m)` through the oracle harness:
   deterministic generators (upstream's default-seeded `std::minstd_rand` high
   bits, so sequences are reproducible), per-format special values (signed
   zeros, smallest/largest subnormal and normal, infinities, quiet and
   signaling NaNs with payloads), EXEC patterns (full, empty, alternating,
   single lane, wave64 halves), each accepted control bit, and aliasing
   configurations. Vectors use format v1 (`docs/vector-format.md`): one call per
   JSONL line with all inputs and the pre-call contents of every output in `in`,
   rc and outputs in `out`, provenance in `src`; `rjtest` rejects malformed records.
3. **Exhaustive testing** of per-lane kernels whose per-lane input space is at
   most 2^24 bits of state (FP8 and FP8xFP8, FP16/BF16 unary, conversions from
   formats of 16 bits or less, packed 8-bit integer ops), in every supported
   mode, through the same vector format.
4. **Proofs.** (a) Structural: every mirror equals the generic lifting of its
   kernel; inactive lanes are preserved; errors produce no outputs.
   (b) Kernel against spec: e.g. strict FP16 add equals rounding of the exact
   sum under the policy. (c) Library cross-checks: small-format IEEE kernels
   against `fp-lean` by `bv_decide`. (d) Algebraic lemmas the ISA prover needs
   (commutativity under policy, identities, integer combine identities).

Differential and exhaustive testing are evidence about the pinned binary,
never universal proofs. There is no formal link between Lean and the C++
source; an optional research track (translation validation of individual
baseline helpers, compiling them to LLVM IR and checking against an SMT export
of the Lean definition) is noted but is not on the critical path. Trust in
`bv_decide` (native certificate axioms) is reported per theorem by `rjlint`.

## 9. Roadmap

Each batch is done when its in-scope (entry, mode) pairs are translated, pass
`rjlint`, reproduce upstream tests, pass differential vectors (at least 10^5
random per pair plus all special-value combinations) and exhaustive vectors
where tractable, and the generated coverage report shows no `notTranslated`
for them.

| Batch | Scope | Why this order |
|---|---|---|
| 0 | Infrastructure: core types, flag decoding, EXEC/DPP lifting, status, registry, vector runner, oracle harness, `rjlint`, CI | everything else depends on it |
| 1 | 409 gfx1250-reachable entries with integer/bit/lane mnemonics and no host FP or libm in any successful mode: integer 150, scalar 134, integer compares 72, register/lane 30, dual 10, integer conversions 7, integer DOT 4, integer WMMA 2 (`reports/batch_candidates.md`) | all 409 support strict mode and resolve compatibility to strict; exercises the whole pipeline (EXEC, DPP, carry masks, write order); directly useful for LLVM combine verification |
| 1b | 175 FP-typed entries with no host FP: FP compares and class tests 90, integer-coded conversions 32, scalar 28, math 11, fp 10, graphics 4; 116 support strict | needs FP decode/classify primitives but no host-FP model |
| 2 | FP primitives + gfx1250/gfx12 FP32/FP16/BF16 add/sub/mul/fma, the 46 selection candidates (min/max/med3/minimum/maximum), scalar SALU FP, modifiers and policies, host-IEEE models with observed NaN rules | shared by every later FP family |
| 3 | Conversions: FP8/BF8/FP6/FP4/E8M0, scaled, stochastic rounding, packing | needed by WMMA and by the conversion-heavy gfx1250 kernels |
| 4 | gfx1250 DOT and WMMA/SWMMAC (layouts, baseline accumulation order, NaN repair, FP16_OVFL) | largest gfx1250-specific compute surface |
| 5 | Transcendentals and division helpers (integer models first; libm-dependent entries per the decision in §10) | depends on Batch 2 primitives and the gap decision |
| 6 | gfx950, then gfx942 (MFMA/SMFMAC exact models, scaled conversions, selection policies) | reuse kernels, add policies |
| 7 | Remaining targets, dual-issue, graphics (interp, BVH, image LOD) | lowest priority for the prover |

Phase 0 confirmed the batch order; `reports/implementation_roadmap.md` gives the
dependency order inside each batch.

## 10. Known semantic gaps (to be completed by Phase 0)

Found by the host-dependency audit at the pin (portable code only; citations
relative to `emulation/rocjitsu/lib/arith/`). Phase 0 completes this list from
the IR audit; nothing here is resolved by invention.

| Id | Gap | Where | Affects | Resolution path |
|---|---|---|---|---|
| G1 | glibc `tanhf` is the semantics | `src/math/tanh_gfx1250.cpp:25,33,49,55`; `src/math/bf16_gfx1250.cpp:44,122` | gfx1250 `V_TANH_{F32,F16,BF16}` in loose **and compatibility** (rocjitsu default); strict is rejected, no hardware model exists | F16/BF16: test whether correctly-rounded tanh matches all 65,536 oracle outputs; if so define it mathematically. F32: `notTranslated` (decision 3 in §11) |
| G2 | double `exp2`/`log2` narrowed to FP16 | `src/math/half_unary_exact.h:66,72`; `src/math/half_unary.cpp:345-350`; `src/scalar/pseudo_scalar.cpp:170,202` | FP16 `EXP`/`LOG` and `V_S_EXP/LOG_F16` in exact **and** compatibility modes | upstream pins hardware results by FNV hashes over all 65,536 inputs (`tests/math/log_exp_test.cpp:188`). Define correctly-rounded exp2/log2 to FP16 in Lean with exact rational interval arithmetic; validate exhaustively against the oracle and the upstream hash; any mismatching inputs become explicit, provenance-backed exceptions |
| G3 | glibc `exp2f`/`log2f` | `src/math/unary_impl.h:71-87`; `src/scalar/pseudo_scalar.cpp:99-113` | loose `V_EXP/LOG_F32` and pseudo-scalar `S_EXP/S_LOG` (modes 0 and 1 only; Phase 0 found no compatibility-mode call: gfx1250 compatibility uses `unary_exact_value`) | `notTranslated` (decision 3 in §11; glibc 2.35 is not correctly rounded for these) |
| G4 | host NaN selection without repair | e.g. `src/fp/separately_rounded_mad.cpp:44-51,86-98`; gfx1250 `s_add_f32` compatibility (`src/scalar/scalar_fp.cpp:182`); matrix compatibility FMA chains (`src/mfma/mfma_mixed.cpp:26-34`, partial repair in `src/mfma/nan_fma.h:11-25`) | NaN payload/sign when two NaNs meet in host `float`/`double` ops | the payload depends on SSE rules and the compiler's operand order in the pinned binary. Oracle probes determine the observed rule per site; Lean encodes it as a named rule marked "binary-observed"; re-probed on every re-pin |
| G5 | oracle depends on runtime glibc | `src/CMakeLists.txt:168-170` links libm dynamically | G1, G3 results | `upstream.lock.json` records the glibc version (nod: 2.35); vectors are tagged with it |
| G6 | latent UB guarded by callers | `src/math/trig_model.h:30` (`round_even(shift)` is UB at shift 0; reachable shifts are 17 to 24: small sine at least 21, the zero-origin quadratic 17, 21 or 23, the others 17, 21 or 22) | none if the invariant holds | the Lean definition is total; add lemmas bounding the data-dependent shifts away from 0 |

Phase 0 measurements (`reports/semantic_gap_report.md`, lower bounds from the
dynamic closures): G1 9 (entry, mode) rows over 3 entries (modes 0, 1, 7); G2 64
rows over 26 entries, including strict mode 2 for 14 rows; G3 56 rows over 52
entries; G4 241 observed rows over 107 entries (outputs that differ only in NaN
words between two builds of the same source) and 4,566 candidate rows over 1,334
entries (host FP arithmetic in a mode's dynamic closure). V1 adds direct
evidence for G4: the baseline WMMA FP8 reduction sums with `addss` in an operand
order that alternates with k mod 4 in the compiled code.

Upstream findings (reported, not gaps of this library):

| Id | Finding | Evidence |
|---|---|---|
| U1 | `rj_arith_v_wmma_f16_16x16x{64,128}_bf8_bf8_w32` in compatibility mode return different NaN signs at CPU level 0 (SSE `addss` keeps the first operand's NaN) and at levels 1-3 (`vfmadd231ps` prefers the multiplicand's NaN). Compatibility runs the loose model for these entries, so this is permitted under NaN freedom (§3); it remains a wording question for the header, which mentions only Loose | V1 `nan_freedom` calls in `inventory/upstream_vectors.manifest.json` (formerly `V1.jsonl` rows); `src/wmma/wmma_gfx1250_fp8.cpp:23,35-38` |
| U4 | the headers promise deterministic NaN priority in Compatibility for `V_WMMA_F32_16X16X32_F16` (`rj_arith_wmma.h:43`) and packed `V_WMMA_F16_16X16X32_F16` (`rj_arith_wmma.h:61`), but in 3 of 8 M5b input sets their mode-7 outputs differ only in NaN bits between two builds of the same source | `reports/semantic_gap_report.md` (U4 list); `inventory/db/m5b_nan_only.jsonl` |
| U2 | `V_CVT_PK_F16_F32` has DPP16/DPP8 encodings in the MR-ISA XML but its rocjitsu handler has no DPP path | `inventory/db/discrepancies/M7.jsonl`; `generated/cdna5/vop3_exec_cvt.cpp:4132` |
| U3 | upstream tests intentionally alias output operands (202,428 recorded calls); the recorded results match a CPU-level-0 re-execution with the same aliasing layout | `inventory/upstream_vectors.manifest.json` |

Not gaps (modelable exactly): correctly-rounded host `+ - * /`, `fmaf`/`fma`
(glibc, correctly rounded), `sqrt`, `nextafter`, `frexp`/`ldexp`, `fmod`,
`trunc`/`ceil`/`floor`, TwoSum constructions, C++20 arithmetic right shift of
negative values. The TRIG_PREOP 2/pi chunks equal floor(2/pi * 2^1224) exactly
(checked with integer Machin arithmetic), so Lean computes the table instead of
copying it. The empirical correction tables in `src/math/{rcp,rsq,sqrt}_model.h`
(about 2.8K and 2.5K entries) are part of the reference model and are copied
verbatim with hashes.

One TwoSum construction is taken as a named premise rather than proved: the
Compatibility BF16 mixed FMA (`src/fp/mixed_bf16.cpp:143-152`) builds its
round-to-odd FP64 intermediate from the host-double sum, TwoSum and a one-step
nudge. `MixedBf16CompatRoundOdd` (`RjArith/Amdgpu/Fp/MixedBf16Compat.lean`, P37)
states that this is the exact `a * b + c` rounded to odd at 53 bits; given it,
`mixedBf16Value_compat` proves the mirror (one `round .bf16` of the exact sum,
CLAMP on the exact value) equal to a transliteration of `mixed_bf16_value` for
finite sources. The exact product, the host round-to-nearest sum, the zero
sign, CLAMP and the BF16 narrowing are proved.

## 11. Decisions (made 2026-12-07)

1. Hosting: GitHub `lialan/lean-rj-arith` (private for now), pushed from nod
   with the `lialan` account.
2. License: MIT (`LICENSE`), with AMD's upstream MIT notice in `NOTICE` and
   SPDX headers in every source file.
3. Host-libm-dependent loose/compatibility behavior (G1, G3): the affected
   (entry, mode) pairs return `RjError.notTranslated`; exact-mode semantics are
   provided where upstream has an integer model. Translating glibc algorithms
   is not planned.
4. The ISA prover's default variant table may select loose variants for
   instructions without an exact mode; the selection is recorded per proof.
5. Test and proof packages may depend on `fp-lean`; the core `RjArith` library
   stays `Init`/`Std`-only.
6. NaN sign and payload are constrained only on bit-exact paths; loose-model
   calls have NaN freedom as specified in §3.

## 12. Working environment

All builds, tests, and commits happen on `nod@10.0.0.177`.

| What | Where |
|---|---|
| Upstream checkout (sparse, pinned) | `~/rj-arith-upstream/rocm-systems` |
| Test corpus | `~/rj-arith-upstream/rocjitsu-test-corpus` |
| Upstream build (oracle) | `~/rj-arith-upstream/build-e74d2436` (sparse checkout also needs `runtimes/api-headers`) |
| Instrumented build (M5b) | `~/rj-arith-upstream/build-e74d2436-instr` |
| Upstream reference vectors | `vectors/upstream/*.jsonl.gz` (168 MB, gitignored; regenerate with `tools/record_tests/relink.sh && tools/record_tests/run.sh`) |
| Lean toolchain | `~/.elan` (Lean 4.36.0) |
| This repository | `~/lean-rj-arith` |
