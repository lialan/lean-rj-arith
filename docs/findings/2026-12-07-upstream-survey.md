# Upstream survey of rj-arith at e74d2436 (2026-12-07)

Evidence behind [../SPEC.md](../SPEC.md). All paths are relative to
`emulation/rocjitsu/lib/arith/` in rocm-systems
`e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3` unless stated otherwise. Counts come
from scripts kept under `tools/` and `tools/prototypes/`; numbers marked
"static" come from source scans and are superseded by the Phase 0 database.

## 1. Environment

- Sparse checkout on nod: `emulation/rocjitsu`, `shared/machine-readable-isa`,
  `runtimes/api-headers` (the last is required by the rocjitsu CMake project).
- Build: `~/.local/bin/cmake -S $RJ -B $UP/build-e74d2436 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_C_COMPILER=gcc-13`,
  then `ninja lib/arith/all lib/cpu/all`. Configure 21 s (fetches googletest
  v1.15.2, flatbuffers v24.3.25), build 64 s, ctest 23 s.
- ctest `-R '^rj_arith\.'`: 3,902 tests, 3,901 pass. `rj_arith.baseline_linkage`
  fails only because binutils 2.38 `nm -C` cannot demangle a GCC 13 template
  lambda symbol; it passes with `llvm-nm-22`.
- Baseline flags (from `compile_commands.json`): `-O3 -march=x86-64
  -ffp-contract=off -fno-exceptions -std=gnu++20 -fvisibility=hidden
  -DRJ_ARITH_IMPL_NAMESPACE=baseline`, plus `-fno-math-errno` on
  `src/scalar/pseudo_scalar.cpp` only. SIMD TUs use namespaces `x86_64_v3`,
  `x86_64_v4`, and so on.
- Toolchain: GCC 13.4.0, CMake 3.31.10, Ninja 1.13.0, glibc 2.35, clang 22.1.8
  (IR analysis), Lean 4.36.0.

## 2. Public API

- 4,067 declarations in 13 family headers under `include/rj_arith/detail/`,
  hand-written (no macro generation); 4,064 are `int f(uint64_t flags, ...)`
  arithmetic entry points; 3 are utilities (`rj_arith_limit_cpu_flags`,
  `rj_arith_detail_image_footprint`, `rj_arith_detail_image_mip_fraction`). The
  clang AST also shows the `static inline` helper `rj_arith_mfma_a_source_lane`.
- Per header: compare 1,248, fp 681, conversion 667, scalar 352, integer 306,
  math 292, mfma 158, wmma 100, register 74, dot 64, graphics 64, dual 58.
- Without the wave suffix 2,442 names; without wave and architecture suffix
  1,192 mnemonics.
- Parameter order: `flags`, `exec_mask` (when EXEC applies), `instruction_flags`,
  destinations, sources, trailing status pointers (`trapsts`, `excp_flag_user`).
- Contract (`include/rj_arith/detail/rj_arith_common.h:93-116`): whole-VGPR
  aliasing allowed, partial overlap forbidden, sources conceptually read before
  writes, inactive lanes and all outputs on error unchanged, status accumulates
  by OR, modes 0-2 never touch status pointers.

## 3. Dispatch and modes

- No function-pointer tables. Each baseline `.cpp` tests
  `#if defined(RJ_ARITH_HAVE_X86_64_V4/V3)` and then
  `cpu_level_at_least(flags, level)` (`src/common/validation.h:53`) from the
  highest level down and falls through to a scalar loop (e.g.
  `src/math/unary.cpp:84-190`, `src/dot/dot.cpp:42-131`).
- Every entry point and accepted mode has a portable baseline path; no
  exact-only-in-SIMD path was found. Exact SIMD backends are copies of scalar
  models (e.g. `wmma/wmma.cpp:57-79`, `dot/dot.cpp:106-112`,
  `math/x86_64/exp_exact_x86_64.h:4-8`).
- CPU level 0 (`flags[3:0]`) forces the baseline; `rj_arith_limit_cpu_flags(x, 0)`
  returns 0 (`src/common/cpu_limit.cpp:9-27`).
- Exact modes are compared bit-for-bit across CPU levels by the tests
  (`tests/common/cpu.h:23-33`, `tests/common/floating_point.h:111-112`). Loose
  results legitimately differ: e.g. loose `exp` uses `__builtin_exp2f` at
  baseline (`src/math/unary_impl.h:80`) but a polynomial in V3
  (`src/math/x86_64/unary_x86_64_v3.h:19-50`); loose `dot2` is a sequential
  `fmaf` at baseline (`src/dot/dot.cpp:115-121`).
- Validation helpers (`src/common/validation.h`): `resolve_compatibility` (46),
  `validate_semantics` (77: modes above 3 give `INVALID_FLAGS`), `is_exact`
  (58), `reports_fp_status` (65), `loose_only` (88), `validate` (104).
- 1,955 entries are single-return forwards to 217 templates (top:
  `compare_with_signaling_clamp` 288, `compare_gfx1150` 192,
  `compare_relational_gfx950` 168, `evaluate` 147, `convert` 143); 1,407 call
  another public entry (92 of the 290 `_gfx1250` entries forward this way); 188
  distinct internal callees.
- Mode 7 static resolution: two scans disagree (strict 1,778/1,777, strict+status
  2/58, best-effort 30/30, loose 86/82, `loose_only` 187/186). Settled by the
  probe in Phase 0.

Traces of representative gfx1250 paths:

| Entry | Mode 7 | Strict | Baseline arithmetic |
|---|---|---|---|
| `v_add_f32_w32_gfx1250` (`src/fp/binary.cpp:1078`) | strict (`:338`) | mode 2 gives UNSUPPORTED_SEMANTICS (`:329`), mode 3 UNSUPPORTED_FP_STATUS (`:332`) | exact path: public `v_fma_f32_w32_gfx12(A, 1.0, B)` (integer FMA in `src/fp/fma_integer.h`); loose: host `x + y` |
| `v_wmma_f32_16x16x32_f16_w32` (`src/wmma/wmma_gfx1250_half.cpp:107`) | loose (`:26`) | unsupported (`:33-35`) | per element `acc = C; acc += x*y` for k = 0..31, unfused (`-ffp-contract=off`); NaN repair and FP16_OVFL saturation in compatibility |
| `v_cvt_pk_fp8_f32_w32_gfx1250` (`src/conversion/fp8_narrow.cpp:458`) | strict | supported | integer `narrow_fp8` (`src/conversion/fp8_narrow_impl.h:19-86`) |
| `v_cvt_scale_pk8_f32_fp8_w32_gfx1250` (`src/conversion/wide_scaled_widen.cpp:310`) | loose | unsupported (`:50-52`) | host float `decode(code) * scale` (`:98`) |
| `v_exp_f32_w32_gfx1250` (`src/math/cdna_unary.cpp:182`) | passes to gfx12 entry, strict | unsupported | integer fixed-point `exp_f32_bits` (`src/math/exp_model.h`) |
| `v_tanh_f32_w32_gfx1250` (`src/math/tanh_gfx1250.cpp`) | loose, SIMD skipped | unsupported | glibc `tanhf` |
| `v_add_co_u32_w32` (`src/integer/carry.cpp:131`) | strict | supported | staged results; carry = result & exec; empty EXEC gives carry 0 |
| `v_bitop3_b32_w32` (`src/integer/boolean.cpp:471`) | strict | supported | truth table per lane (`:381-441`) |
| `v_cmp_lt_f32_w32_gfx12` (`src/compare/float_compare.cpp:568`) | strict | supported | `*d = result & exec`; mode 7 with CLAMP ORs INVALID causes |
| `s_add_f32_gfx1250` (`src/scalar/scalar_fp.cpp:337`) | loose (`:182`), clears FP16_OVFL and flush flags | unsupported | host `x + y`, host NaN choice, no status |

## 4. Host dependencies

- No third-party libraries; links `rj_cpu` and libm. No `long double`,
  `__int128`, `fenv`, `thread_local`, RNG, mutable globals or allocation;
  tables are `constexpr`. Stochastic-rounding seeds are operands.
- libm symbols imported by the built archive: `fmaf`, `fma`, `log2f`, `exp2f`,
  `ldexp`, `frexp`, `tanhf`, `nextafter`, `log2`, `exp2`, `ldexpf`, `fmod`,
  `sqrt`. The IR closure analysis finds exactly 11 libm externals reachable
  from entry points (`exp2`, `exp2f`, `fmod`, `ldexp`, `ldexpf`, `log2`,
  `log2f`, `nextafter`, `sqrt`, `sqrtf`, `tanhf`) plus 27 LLVM intrinsics, and
  1,722 SIMD-alternative symbols; no unexplained externals.
- 2,732 of 4,067 static closures (union over modes) contain no host FP
  operation or libm call; 1,335 touch host FP or libm in some mode.
- Exact FP32/FP64 transcendental models are integer fixed-point fitted to
  RDNA3/4 captures (`src/math/{exp,log,rcp,rsq,sqrt,trig,trans_f64}_model.h`,
  correction tables of about 2.8K and 2.5K entries in rcp/rsq).
- TRIG_PREOP: 51 chunks of 24 bits equal floor(2/pi * 2^1224) (checked by
  `tools/prototypes/twopi_check.py`); RDNA truncates at 1,184 bits, CDNA at
  1,201 bits.
- Semantic gaps G1-G6 are listed in SPEC §10.

## 5. gfx1250 join

- CDNA5 MR-ISA XML: 1,325 instructions (VALU 673, SALU 212, VMEM 362, SMEM 28,
  wave control 21, branch 16, message 11, trap 2); gfx1251 delta adds 9.
  Encoding families: SOP1/2/C/K/P 90/74/46/9/43, SMEM 28, VOP1/2/3-only/3_SDST
  109/55/220/7, VOP3P 90, VOP3PX 4, VOPC 162, VOPD 26, VDS 128, VBUFFER 58,
  VFLAT 62, VGLOBAL 88, VSCRATCH 24, VIMAGE 2. No pseudocode in any MR-ISA XML.
- gfx1250 is wave32-only (`lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/cdna5/isa.h:74`).
- 872 of 885 SALU+VALU instructions reach rj-arith; 863 wave32 entry points at
  call sites (586 unsuffixed, 231 `_gfx1250`, 44 `_gfx12`, 2 `_gfx942`).
  `V_DIV_SCALE_F32/F64` use `_gfx942` entries.
- 13 ALU instructions outside rj-arith, 196 VMEM atomics computed in VM code
  (`vm/amdgpu/atomic_op.h`, `isa/arch/amdgpu/shared/fp_mode.h:35`), and 52
  VALU float ops refused in strict mode by the VM before calling rj-arith.
- Reachable entries by family (wave32, including helper over-approximation,
  873 total; second number = closures with host FP): scalar 206/22, compare
  162/0, integer 150/0, conversion 107/68, fp 101/54, wmma 44/42, math 38/27,
  register 30/0, dual 26/14, graphics 5/1, dot 4/0.

## 6. Tests and oracle

- 3,897 `TEST` cases in 224 executables. Goldens: inline hex tables (7 capture
  struct types in 11 files), FNV-1a digests over full input domains
  (`tests/common/capture_hash.h:12-26`), and mostly computed references.
  Hardware-capture files named in COVERAGE.md are not published.
- gfx1250: no hardware captures; 214 test cases call `_gfx1250` entries; 33
  entries succeed in strict mode; 237 return `UNSUPPORTED_SEMANTICS` in strict;
  all 41 unsuffixed gfx1250 WMMA/SWMMAC entries reject strict.
- `librj_arith.a` (14.1 MB): all `rj_arith_*` symbols `GLOBAL HIDDEN`, yet a
  standalone C program links statically (`-std=c2x`; headers use `constexpr`).
  A shared object built from the archive exports no `rj_` symbols.
- `ld --wrap` trampolines for all 4,064 entries relink all 224 test binaries;
  all non-benchmark tests pass; 14.7M top-level calls recorded; 4,032 of 4,064
  entries exercised.
- rocjitsu-test-corpus: no committed per-instruction hardware results;
  `corpus/semantics/gfx1250` (36 HIP programs with independent oracles) and
  `corpus/cts/int_isa` input tables are reusable inputs.

## 7. Lean prototype results (nod, Lean 4.36.0)

- Seed library (`RjArith`): core types, validation mirror, EXEC lifting with a
  proved inactive-lane lemma, BITOP3 kernel with three `bv_decide` theorems
  (selector tables, XOR3, b/c swap for every table), and the
  `rj_arith_v_bitop3_b32_w32` mirror.
- `rjlint` passes on the seed and rejects `partial def`, `sorry`, and `Float`
  in a negative test. `bv_decide` proofs introduce per-theorem `_native`
  axioms (compiler trust); `rjlint` reports them as trust for theorems and
  would reject them for definitions.
- Lessons: `bv_decide` cannot see through `Nat.testBit` on literals or
  `BitVec.ofBoolListLE`; write kernels with explicit `BitVec` operations.
- Differential pilot: 20,000 baseline oracle vectors for
  `rj_arith_v_bitop3_b32_w32` (all eight mode values, random tables, CLAMP,
  junk control bits, empty/partial/full EXEC) match the Lean mirror, including
  every `INVALID_FLAGS` case, in about 2 s. DPP vectors are reported as
  `notTranslated` and fail the run.

## 8. Prototypes

Kept in `tools/prototypes/` as written during the survey (they contain scratch
paths on nod):

| File | Purpose |
|---|---|
| `entry_scan.py` | brace-matching definition scanner: forwarding and template statistics |
| `gfx1250_rjarith_map.py` | MR-ISA + generated handler join (needs `~/venv-amdisa-gen`) |
| `trace/` | `ld --wrap` call recorder (`gen.py`, `trace.cpp`, `relink.sh`, `runall.sh`, `agg.py`, `tol.py`, `wm.py`) |
| `charness/harness.c` | minimal C program linking the archive |
| `twopi_check.py` | integer Machin check of the TRIG_PREOP table |
