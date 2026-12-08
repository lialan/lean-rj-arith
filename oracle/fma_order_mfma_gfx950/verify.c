// SPDX-License-Identifier: MIT
// Re-pin probe of the binary-observed host fmaf/fma NaN orders of the gfx950 FP32 and FP64 MFMA
// mode-7 (Compatibility) reductions of the pinned library at CPU level 0 (gap G4), which the Lean
// kernels hard-code as `RjArith.Amdgpu.Matrix.Mfma.gfx950F32FmaOrder` and `mfmaF64FmaOrder`.
//
// FP32: for every CBSZ, ABID, BLGP and step k, the A and B factors that step k reads are NaNs that
// name their lane (A `0x7fc00000 | lane << 8 | 1`, B `... | 2`), all other factors are 1.0 and C is
// +0. An output's step-k choice reaches D unless a later step of that output reads a NaN factor
// (glibc fmaf returns a NaN factor before a NaN accumulator, so earlier NaN steps do not hide it);
// for every other (output, step) pair D must be the quieted NaN of the factor `a_wins` names (A
// when the compiled call passes B first). FP64: step k of every output reads NaN factors
// (A low word `lane << 8 | 1`, B `... | 2`), for all 64 NEG/ABS controls; D must be A's NaN.
//
// Prints per shape the checked, skipped, A-won and B-won pairs and the mismatches;
// oracle/fma_order_mfma_gfx950/check.sh compares the output with expected.txt.
#include "rj_arith/rj_arith.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

typedef int (*Fn)(uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                  const uint32_t *const *, const uint32_t *const *);

typedef struct {
  const char *name;
  Fn fn;
  int m, k, batch;
} Shape;

// `mfma_b_lane`: the B lane permutation of BLGP.
static int b_lane(int lane, int blgp) {
  if (blgp == 0) return lane;
  if (blgp <= 2) return lane % 32 + (blgp - 1) * 32;
  if (blgp == 3) return (lane + 16) % 64;
  return lane % 16 + (blgp - 4) * 16;
}

// `gfx950F32ALane`: the A lane broadcast of CBSZ 1..4 and ABID.
static int a_lane(int lane, int m, int cbsz, int abid) {
  if (cbsz <= 0 || cbsz > 4) return lane;
  int g = 1 << cbsz;
  if (g > 64 / m) return lane % 16;
  return (lane / m / g * g + abid % g) * m + lane % m;
}

// The rule of `gfx950F32FmaOrder` (keep the two in sync): true when A's NaN wins.
static bool a_wins(int m, int k_size, int blgp, int row, int col, int k) {
  if (k_size == 1) {
    if (m == 32) return true;
    if (m == 16) return blgp <= 2 && (col == 15 || (blgp >= 1 && col >= 1 && col <= 4));
    return blgp <= 2 && (row == 1 || row == 2);
  }
  if (m == 32) return !(blgp == 0 && k == 1);
  return !(blgp == 3 && k == 0);
}

static bool is_marked(uint32_t x, uint32_t tag) { return (x & 0x7fc00000u) == 0x7fc00000u && (x & 0xff) == tag; }

static uint32_t A[64], Bv[64], C[32][64], D[32][64];
static uint32_t A64[2][64], B64[2][64], C64[8][64], D64[8][64];

int main(void) {
  const Shape f32[] = {
      {"32x32x1_2b", rj_arith_v_mfma_f32_32x32x1_2b_f32_w64_gfx950, 32, 1, 2},
      {"16x16x1_4b", rj_arith_v_mfma_f32_16x16x1_4b_f32_w64_gfx950, 16, 1, 4},
      {"4x4x1_16b", rj_arith_v_mfma_f32_4x4x1_16b_f32_w64_gfx950, 4, 1, 16},
      {"32x32x2", rj_arith_v_mfma_f32_32x32x2_f32_w64_gfx950, 32, 2, 1},
      {"16x16x4", rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950, 16, 4, 1},
  };
  const uint32_t *pa[1] = {A}, *pb[1] = {Bv}, *pc[32];
  uint32_t *pd[32];
  for (int r = 0; r < 32; ++r) pc[r] = C[r], pd[r] = D[r];
  int failures = 0;
  for (int s = 0; s < 5; ++s) {
    const Shape *e = &f32[s];
    const int m = e->m, ks = e->k, bt = e->batch, multirows = 64 / m;
    const int bpr = (64 + m * m / 4 - 1) / (m * m / 4);
    long checked = 0, skipped = 0, a_won = 0, b_won = 0, bad = 0;
    for (int cbsz = 0; cbsz < 8; ++cbsz)
      for (int abid = 0; abid < 16; abid += cbsz ? 1 : 16)
        for (int blgp = 0; blgp < 8; ++blgp)
          for (int k = 0; k < ks; ++k) {
            for (int l = 0; l < 64; ++l) A[l] = Bv[l] = 0x3f800000u;
            for (int r = 0; r < 32; ++r)
              for (int l = 0; l < 64; ++l) C[r][l] = D[r][l] = 0;
            for (int b = 0; b < bt; ++b)
              for (int i = 0; i < m; ++i) {
                int lane = b * m + k * m * bt + i;
                int al = a_lane(lane, m, cbsz, abid), bl = b_lane(lane, blgp);
                A[al] = 0x7fc00000u | (uint32_t)al << 8 | 1;
                Bv[bl] = 0x7fc00000u | (uint32_t)bl << 8 | 2;
              }
            uint64_t controls = (uint64_t)cbsz | (uint64_t)abid << 3 | (uint64_t)blgp << 7;
            int rc = e->fn(RJ_ARITH_SEMANTICS_COMPATIBILITY, controls, pd, pa, pb, pc);
            if (rc) {
              printf("%s: rc %d\n", e->name, rc);
              return 1;
            }
            for (int b = 0; b < bt; ++b)
              for (int row = 0; row < m; ++row)
                for (int col = 0; col < m; ++col) {
                  bool later = false;
                  for (int j = k + 1; j < ks; ++j) {
                    int ja = a_lane(b * m + j * m * bt + row, m, cbsz, abid);
                    int jb = b_lane(b * m + j * m * bt + col, blgp);
                    later |= is_marked(A[ja], 1) || is_marked(Bv[jb], 2);
                  }
                  if (later) {
                    ++skipped;
                    continue;
                  }
                  int la = a_lane(b * m + k * m * bt + row, m, cbsz, abid);
                  int lb = b_lane(b * m + k * m * bt + col, blgp);
                  int reg = b * (m * m / 64) + row / (4 * multirows) * 4 + row % 4;
                  int lane = b % bpr * m + row / 4 % multirows * bpr * m + col;
                  uint32_t v = D[reg][lane];
                  bool rule_a = a_wins(m, ks, blgp, row, col, k);
                  ++checked;
                  if (v == (A[la] | 0x00400000u)) ++a_won;
                  else if (v == (Bv[lb] | 0x00400000u)) ++b_won;
                  if (v != ((rule_a ? A[la] : Bv[lb]) | 0x00400000u)) {
                    if (bad < 10)
                      printf("MISMATCH f32 %s cbsz=%d abid=%d blgp=%d k=%d batch=%d row=%d col=%d "
                             "got %08x A %08x B %08x\n",
                             e->name, cbsz, abid, blgp, k, b, row, col, v, A[la] | 0x00400000u,
                             Bv[lb] | 0x00400000u);
                    ++bad;
                  }
                }
          }
    printf("f32 %s: checked %ld skipped %ld A %ld B %ld mismatches %ld\n", e->name, checked,
           skipped, a_won, b_won, bad);
    failures += bad != 0;
  }
  const Shape f64[] = {
      {"16x16x4", rj_arith_v_mfma_f64_16x16x4_f64_w64_gfx950, 16, 4, 1},
      {"4x4x4_4b", rj_arith_v_mfma_f64_4x4x4_4b_f64_w64_gfx950, 4, 4, 4},
  };
  const uint32_t *qa[2] = {A64[0], A64[1]}, *qb[2] = {B64[0], B64[1]}, *qc[8];
  uint32_t *qd[8];
  for (int r = 0; r < 8; ++r) qc[r] = C64[r], qd[r] = D64[r];
  for (int s = 0; s < 2; ++s) {
    const Shape *e = &f64[s];
    const int m = e->m, bt = e->batch, groups = 64 / m, bg = (64 + m * m - 1) / (m * m);
    long checked = 0, bad = 0;
    for (uint64_t controls = 0; controls < 64; ++controls)
      for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < 64; ++l) A64[0][l] = B64[0][l] = 0, A64[1][l] = B64[1][l] = 0x3ff00000u;
        for (int r = 0; r < 8; ++r)
          for (int l = 0; l < 64; ++l) C64[r][l] = D64[r][l] = 0;
        for (int b = 0; b < bt; ++b)
          for (int i = 0; i < m; ++i) {
            int lane = b * m + k * m * bt + i;
            A64[0][lane] = (uint32_t)lane << 8 | 1, A64[1][lane] = 0x7ff00000u;
            B64[0][lane] = (uint32_t)lane << 8 | 2, B64[1][lane] = 0x7ff00000u;
          }
        int rc = e->fn(RJ_ARITH_SEMANTICS_COMPATIBILITY, controls, qd, qa, qb, qc);
        if (rc) {
          printf("f64 %s: controls %#llx rc %d\n", e->name, (unsigned long long)controls, rc);
          return 1;
        }
        for (int b = 0; b < bt; ++b)
          for (int row = 0; row < m; ++row)
            for (int col = 0; col < m; ++col) {
              int reg = 2 * (b * (m * m / 64) + row / groups);
              int lane = b % bg * m + row % groups * bg * m + col;
              uint32_t want = (uint32_t)(b * m + k * m * bt + row) << 8 | 1;
              ++checked;
              if (D64[reg][lane] != want) {
                if (bad < 10)
                  printf("MISMATCH f64 %s controls=%#llx k=%d batch=%d row=%d col=%d got %08x\n",
                         e->name, (unsigned long long)controls, k, b, row, col, D64[reg][lane]);
                ++bad;
              }
            }
      }
    printf("f64 %s: checked %ld mismatches %ld\n", e->name, checked, bad);
    failures += bad != 0;
  }
  return failures != 0;
}
