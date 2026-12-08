// SPDX-License-Identifier: MIT
// Host operand-order probe of the pinned library at CPU level 0 (gap G4): the loose and baseline
// paths call host fmaf/fma and host float `*`/`+`, whose NaN choice depends on the argument order
// the compiler emitted. Run under fmashim.so (LD_PRELOAD), one active lane per call: every path
// prints `== <label>`, the shim logs each fmaf/fma call with its argument bits, and the
// separately rounded MAD paths print the NaN that survives two NaN operands (`nan <bits>`, SSE
// keeps the first operand's NaN). Sources are A = 1.5, B = 2.5, C = 0.25 (FP32 or FP64) and the
// literal K = 0.75; NaN probes use A = 0x7fc00001, B = 0x7fc00002, C = 0x7fc00003.
// oracle/fma_argorder/check.sh names the values and compares with expected.txt.
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

enum { A32 = 0x3fc00000, B32 = 0x40200000, C32 = 0x3e800000, K32 = 0x3f400000 };
static const uint64_t A64 = 0x3ff8000000000000ull, B64 = 0x4004000000000000ull,
                      C64 = 0x3fd0000000000000ull;
static const uint64_t M0 = RJ_ARITH_SEMANTICS_LOOSE, M1 = RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT,
                      M7 = RJ_ARITH_SEMANTICS_COMPATIBILITY;

static uint32_t D[2][64], A[2][64], B[2][64], C[2][64];
static uint32_t *const d[2] = {D[0], D[1]};
static const uint32_t *const a[2] = {A[0], A[1]}, *const b[2] = {B[0], B[1]},
                             *const c[2] = {C[0], C[1]};
static uint32_t status;

static void fill(uint32_t x, uint32_t y, uint32_t z) {
  for (int i = 0; i < 64; ++i) {
    A[0][i] = x, B[0][i] = y, C[0][i] = z, D[0][i] = 0;
  }
}

static void fill64(uint64_t x, uint64_t y, uint64_t z) {
  for (int i = 0; i < 64; ++i) {
    A[0][i] = (uint32_t)x, A[1][i] = (uint32_t)(x >> 32), B[0][i] = (uint32_t)y;
    B[1][i] = (uint32_t)(y >> 32), C[0][i] = (uint32_t)z, C[1][i] = (uint32_t)(z >> 32);
    D[0][i] = D[1][i] = 0;
  }
}

static void label(const char *s) {
  fprintf(stderr, "== %s\n", s);
  fflush(stderr);
}

static void done(int rc) {
  if (rc) fprintf(stderr, "rc %d\n", rc);
}

static void nan_out(int rc) {
  done(rc);
  fprintf(stderr, "nan %08" PRIx32 "\n", D[0][0]);
}

int main(void) {
  // Mixed MAD (mixed_mad.cpp): FP32 destination copy and the FP16 destination copy.
  label("mad_mix_f32_w32 m7");
  fill(A32, B32, C32), done(rj_arith_v_mad_mix_f32_w32(M7, 1, 0, d, a, b, c, &status));
  label("mad_mix_f32_w64 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mix_f32_w64(M0, 1, 0, d, a, b, c, &status));
  label("mad_mixlo_f16_w32 m7");
  fill(A32, B32, C32), done(rj_arith_v_mad_mixlo_f16_w32(M7, 1, 0, d, a, b, c, &status));
  label("mad_mixhi_f16_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mixhi_f16_w32(M0, 1, 0, d, a, b, c, &status));
  label("mad_mixlo_f16_w64 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mixlo_f16_w64(M0, 1, 0, d, a, b, c, &status));
  label("mad_mix_f32_w32_gfx950 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mix_f32_w32_gfx950(M0, 1, 0, d, a, b, c, &status));
  label("mad_mixhi_f16_w32_gfx950 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mixhi_f16_w32_gfx950(M0, 1, 0, d, a, b, c, &status));
  // BF16 mixed FMA (mixed_bf16.cpp): the copy for an FP32 C and the copy for a BF16 C.
  label("fma_mix_f32_bf16_w32 m7");
  fill(A32, B32, C32), done(rj_arith_v_fma_mix_f32_bf16_w32(M7, 1, 0, d, a, b, c, &status));
  label("fma_mix_f32_bf16_w32 m7 MIX_BF16_C");
  fill(A32, B32, C32 >> 16),
      done(rj_arith_v_fma_mix_f32_bf16_w32(M7, 1, RJ_ARITH_MIX_BF16_C, d, a, b, c, &status));
  label("fma_mix_f32_bf16_w32 m0 MIX_BF16_A");
  fill(A32 >> 16, B32, C32),
      done(rj_arith_v_fma_mix_f32_bf16_w32(M0, 1, RJ_ARITH_MIX_BF16_A, d, a, b, c, &status));
  label("fma_mixlo_bf16_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_fma_mixlo_bf16_w32(M0, 1, 0, d, a, b, c, &status));
  label("fma_mixhi_bf16_w32 m0 MIX_BF16_C");
  fill(A32, B32, C32 >> 16),
      done(rj_arith_v_fma_mixhi_bf16_w32(M0, 1, RJ_ARITH_MIX_BF16_C, d, a, b, c, &status));
  // Mixed FMA (mixed_fma.cpp) and gfx908 MAD_MIX (its FP32 step is the gfx11 mixed FMA).
  label("fma_mix_f32_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_fma_mix_f32_w32(M0, 1, 0, d, a, b, c, &status));
  label("fma_mix_f32_w64 m0");
  fill(A32, B32, C32), done(rj_arith_v_fma_mix_f32_w64(M0, 1, 0, d, a, b, c, &status));
  label("fma_mix_f32_w32_gfx12 m0");
  fill(A32, B32, C32), done(rj_arith_v_fma_mix_f32_w32_gfx12(M0, 1, 0, d, a, b, c, &status));
  label("mad_mix_f32_w32_gfx908 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mix_f32_w32_gfx908(M0, 1, 0, d, a, b, c, &status));
  label("mad_mixlo_f16_w32_gfx908 m0");
  fill(A32, B32, C32), done(rj_arith_v_mad_mixlo_f16_w32_gfx908(M0, 1, 0, d, a, b, c, &status));
  // FP32 FMA (fma.cpp): the shared loose model and the literal forms.
  label("fma_f32_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_fma_f32_w32(M0, 1, 0, d, a, b, c, &status));
  label("fmamk_f32_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_fmamk_f32_w32(M0, 1, 0, d, a, K32, b, &status));
  label("fmamk_f32_w32_gfx12 m0");
  fill(A32, B32, C32), done(rj_arith_v_fmamk_f32_w32_gfx12(M0, 1, 0, d, a, K32, b, &status));
  label("fmamk_f32_w64 m0");
  fill(A32, B32, C32), done(rj_arith_v_fmamk_f32_w64(M0, 1, 0, d, a, K32, b, &status));
  label("fmaak_f32_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_fmaak_f32_w32(M0, 1, 0, d, a, b, K32, &status));
  label("fmaak_f32_w64_gfx12 m0");
  fill(A32, B32, C32), done(rj_arith_v_fmaak_f32_w64_gfx12(M0, 1, 0, d, a, b, K32, &status));
  // Separately rounded MAD at the baseline: host `x * y`, then `p + z`.
  label("mad_f32_w32 m0 NaN A, NaN B");
  fill(0x7fc00001, 0x7fc00002, 0x3f800000),
      nan_out(rj_arith_v_mad_f32_w32(M0, 1, 0, d, a, b, c, &status));
  label("mad_f32_w32 m0 NaN A, NaN C");
  fill(0x7fc00001, 0x3f800000, 0x7fc00003),
      nan_out(rj_arith_v_mad_f32_w32(M0, 1, 0, d, a, b, c, &status));
  label("mad_legacy_f32_w64 m2 NaN A, NaN B");
  fill(0x7fc00001, 0x7fc00002, 0x3f800000),
      nan_out(rj_arith_v_mad_legacy_f32_w64(RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, 0, d, a, b, c,
                                            &status));
  label("mad_legacy_f32_w64 m2 NaN A, NaN C");
  fill(0x7fc00001, 0x3f800000, 0x7fc00003),
      nan_out(rj_arith_v_mad_legacy_f32_w64(RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT, 1, 0, d, a, b, c,
                                            &status));
  // DIV_FMAS Loose path (div_fmas.cpp native): the FP32 and FP64 FMA entries.
  label("div_fmas_f32_w32 m0");
  fill(A32, B32, C32), done(rj_arith_v_div_fmas_f32_w32(M0, 1, 0, d, a, b, c, 0, &status));
  label("div_fmas_f64_w32 m0");
  fill64(A64, B64, C64), done(rj_arith_v_div_fmas_f64_w32(M0, 1, 0, d, a, b, c, 0, &status));
  label("div_fmas_f64_w32_gfx12 m0");
  fill64(A64, B64, C64), done(rj_arith_v_div_fmas_f64_w32_gfx12(M0, 1, 0, d, a, b, c, 0, &status));
  label("div_fmas_f64_w64 m0");
  fill64(A64, B64, C64), done(rj_arith_v_div_fmas_f64_w64(M0, 1, 0, d, a, b, c, 0, &status));
  label("div_fmas_f64_w32_gfx942 m0");
  fill64(A64, B64, C64), done(rj_arith_v_div_fmas_f64_w32_gfx942(M0, 1, 0, d, a, b, c, 0, &status));
  label("div_fmas_f64_w32_gfx950 m1 OMOD FLUSH_OUT");
  fill64(A64, B64, C64),
      done(rj_arith_v_div_fmas_f64_w32_gfx950(M1 | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS, 1, 3 << 6, d,
                                              a, b, c, 0, &status));
  return 0;
}
