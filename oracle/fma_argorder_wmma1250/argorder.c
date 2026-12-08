// SPDX-License-Identifier: MIT
// Host operand-order probe of the gfx1250 FP WMMA/SWMMAC baseline paths of the pinned library
// (CPU level 0, gap G4): the paths that reduce with host fmaf/fma pass the A and B factors in the
// order the compiler emitted, which decides the NaN of two NaN factors. Run under fmashim.so
// (LD_PRELOAD): every path prints `== <label>` and the shim logs each fmaf/fma call with its
// argument bits. A factors are 1.5 and B factors 2.5 (FP4: 3.0) in every format, C is 0.25, the
// scales are 1.0 (E8M0 127). The paths that do not call fmaf (the FP16-input, FP8/BF8 and unscaled
// mixed forms: rounded products and sums) are listed too, so that a re-pin that moves them onto
// fmaf shows up. oracle/fma_argorder_wmma1250/check.sh names the values and compares with
// expected.txt.
#include "rj_arith/rj_arith.h"

#include <stdint.h>
#include <stdio.h>

static const uint64_t M0 = RJ_ARITH_SEMANTICS_LOOSE, M7 = RJ_ARITH_SEMANTICS_COMPATIBILITY;

static uint32_t D[16][32], A[16][32], B[16][32], C[16][32], I[2][32], SA[2][32], SB[2][32];
static uint32_t *dp[16];
static const uint32_t *ap[16], *bp[16], *cp[16], *ip[2], *sap[2], *sbp[2];

static void fill(uint32_t (*v)[32], int regs, uint32_t w) {
  for (int r = 0; r < regs; ++r) {
    for (int l = 0; l < 32; ++l) {
      v[r][l] = w;
    }
  }
}

// FP64 register pairs: low word in VGPR 2i, high word in VGPR 2i + 1.
static void fill64(uint32_t (*v)[32], int regs, uint64_t w) {
  for (int r = 0; r < regs; r += 2) {
    for (int l = 0; l < 32; ++l) {
      v[r][l] = (uint32_t)w, v[r + 1][l] = (uint32_t)(w >> 32);
    }
  }
}

static void label(const char *s, uint64_t mode) {
  fprintf(stderr, "== %s m%d\n", s, mode == M7 ? 7 : 0);
  fflush(stderr);
}

static void done(int rc) {
  if (rc) {
    fprintf(stderr, "rc %d\n", rc);
  }
}

int main(void) {
  for (int i = 0; i < 16; ++i) {
    dp[i] = D[i], ap[i] = A[i], bp[i] = B[i], cp[i] = C[i];
  }
  for (int i = 0; i < 2; ++i) {
    ip[i] = I[i], sap[i] = SA[i], sbp[i] = SB[i];
  }
  const uint64_t modes[2] = {M0, M7};
  for (int mi = 0; mi < 2; ++mi) {
    const uint64_t m = modes[mi];
    // FP32 16x16x4 (`wmmaF32FmaOrder`).
    fill(A, 16, 0x3fc00000), fill(B, 16, 0x40200000), fill(C, 16, 0x3e800000);
    label("wmma_f32_16x16x4_f32", m);
    done(rj_arith_v_wmma_f32_16x16x4_f32_w32(m, 0, dp, ap, bp, cp));
    // FP64 16x16x4 (`wmmaF64FmaOrder`).
    fill64(A, 16, 0x3ff8000000000000ull), fill64(B, 16, 0x4004000000000000ull);
    fill64(C, 16, 0x3fd0000000000000ull);
    label("wmma_f64_16x16x4_f64", m);
    done(rj_arith_v_wmma_f64_16x16x4_f64_w32(m, 0, dp, ap, bp, cp));
    // FP16 inputs: FP32 and packed FP16 results (no host fmaf).
    fill(A, 16, 0x3e003e00), fill(B, 16, 0x41004100), fill(C, 16, 0x3e800000);
    label("wmma_f32_16x16x32_f16", m);
    done(rj_arith_v_wmma_f32_16x16x32_f16_w32(m, 0, dp, ap, bp, cp));
    fill(C, 16, 0x34003400);
    label("wmma_f16_16x16x32_f16", m);
    done(rj_arith_v_wmma_f16_16x16x32_f16_w32(m, 0, dp, ap, bp, cp));
    // BF16 inputs (`wmmaBf16FmaOrder`).
    fill(A, 16, 0x3fc03fc0), fill(B, 16, 0x40204020), fill(C, 16, 0x3e800000);
    label("wmma_f32_16x16x32_bf16", m);
    done(rj_arith_v_wmma_f32_16x16x32_bf16_w32(m, 0, dp, ap, bp, cp));
    label("wmma_bf16f32_16x16x32_bf16", m);
    done(rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32(m, 0, dp, ap, bp, cp));
    fill(C, 16, 0x3e803e80);
    label("wmma_bf16_16x16x32_bf16", m);
    done(rj_arith_v_wmma_bf16_16x16x32_bf16_w32(m, 0, dp, ap, bp, cp));
    // OCP FP8 E4M3 inputs, A 0x3c, B 0x42 (no host fmaf: `gfx1250AddOrderP`/`Q`).
    fill(A, 16, 0x3c3c3c3c), fill(B, 16, 0x42424242), fill(C, 16, 0x3e800000);
    label("wmma_f32_16x16x64_fp8_fp8", m);
    done(rj_arith_v_wmma_f32_16x16x64_fp8_fp8_w32(m, 0, dp, ap, bp, cp));
    label("wmma_f32_16x16x128_fp8_fp8", m);
    done(rj_arith_v_wmma_f32_16x16x128_fp8_fp8_w32(m, 0, dp, ap, bp, cp));
    fill(C, 16, 0x34003400);
    label("wmma_f16_16x16x64_fp8_fp8", m);
    done(rj_arith_v_wmma_f16_16x16x64_fp8_fp8_w32(m, 0, dp, ap, bp, cp));
    // Mixed formats, FP8 A and B (controls 0), unscaled (no host fmaf: `gfx1250MixedAddOrder`)
    // and block-scaled (`gfx1250ScaledFmaOrder`).
    fill(C, 16, 0x3e800000), fill(SA, 2, 0x7f7f7f7f), fill(SB, 2, 0x7f7f7f7f);
    label("wmma_f32_16x16x128_f8f6f4", m);
    done(rj_arith_v_wmma_f32_16x16x128_f8f6f4_w32(m, 0, dp, ap, bp, cp));
    label("wmma_scale_f32_16x16x128_f8f6f4", m);
    done(rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32(m, 0, dp, ap, bp, cp, sap, sbp));
    label("wmma_scale16_f32_16x16x128_f8f6f4", m);
    done(rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32(m, 0, dp, ap, bp, cp, sap, sbp));
    // FP4 E2M1 A 0x3 (1.5), B 0x5 (3.0).
    fill(A, 16, 0x33333333), fill(B, 16, 0x55555555);
    label("wmma_f32_32x16x128_f4", m);
    done(rj_arith_v_wmma_f32_32x16x128_f4_w32(m, 0, dp, ap, bp, cp));
    label("wmma_scale_f32_32x16x128_f4", m);
    done(rj_arith_v_wmma_scale_f32_32x16x128_f4_w32(m, 0, dp, ap, bp, cp, sap, sbp));
    label("wmma_scale16_f32_32x16x128_f4", m);
    done(rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32(m, 0, dp, ap, bp, cp, sap, sbp));
    // SWMMAC (`swmmacFmaOrder`; raw Compatibility runs `matrix_nan_fma`, whose NaN results are
    // repaired, so its order is recorded but not modelled). Metadata 0x44: positions 0 and 1.
    fill(I, 2, 0x44444444);
    fill(A, 16, 0x3e003e00), fill(B, 16, 0x41004100), fill(D, 16, 0x3e800000);
    label("swmmac_f32_16x16x64_f16", m);
    done(rj_arith_v_swmmac_f32_16x16x64_f16_w32(m, 0, dp, ap, bp, ip));
    fill(D, 16, 0x34003400);
    label("swmmac_f16_16x16x64_f16", m);
    done(rj_arith_v_swmmac_f16_16x16x64_f16_w32(m, 0, dp, ap, bp, ip));
    fill(A, 16, 0x3fc03fc0), fill(B, 16, 0x40204020), fill(D, 16, 0x3e800000);
    label("swmmac_f32_16x16x64_bf16", m);
    done(rj_arith_v_swmmac_f32_16x16x64_bf16_w32(m, 0, dp, ap, bp, ip));
    label("swmmac_bf16f32_16x16x64_bf16", m);
    done(rj_arith_v_swmmac_bf16f32_16x16x64_bf16_w32(m, 0, dp, ap, bp, ip));
    fill(D, 16, 0x3e803e80);
    label("swmmac_bf16_16x16x64_bf16", m);
    done(rj_arith_v_swmmac_bf16_16x16x64_bf16_w32(m, 0, dp, ap, bp, ip));
    fill(A, 16, 0x3c3c3c3c), fill(B, 16, 0x42424242), fill(D, 16, 0x3e800000);
    label("swmmac_f32_16x16x128_fp8_fp8", m);
    done(rj_arith_v_swmmac_f32_16x16x128_fp8_fp8_w32(m, 0, dp, ap, bp, ip));
    fill(D, 16, 0x34003400);
    label("swmmac_f16_16x16x128_fp8_fp8", m);
    done(rj_arith_v_swmmac_f16_16x16x128_fp8_fp8_w32(m, 0, dp, ap, bp, ip));
  }
  return 0;
}
