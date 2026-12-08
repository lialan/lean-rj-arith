// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for rj_arith_v_frexp_exp_i16_f16_{w32,w64}{,_gfx12} (the FP
// selection/exponent unit's exhaustive candidates: per-lane input a:16, d preserved) at CPU
// level 0, as JSONL in vector format v1 (docs/vector-format.md). For each entry, each semantics
// mode 0, 1, 2, 7, FLUSH_INPUT_DENORMALS clear and set, and each HIGH_A x HIGH_D selection, the
// selected 16-bit half of A runs through all 65,536 values (lane-major across consecutive calls,
// full EXEC); mode 3 runs one such sweep. The other half of A, the pre-call D and status word, the
// accepted modifiers (ABS_A, NEG_A, OMOD_HALF, CLAMP) and FP controls (IEEE_MODE,
// FLUSH_OUTPUT_DENORMALS; DX10_CLAMP_OFF on the RDNA3 entries) are pseudo-random
// (std::minstd_rand high bits). Replay with `build/oracle/frexp_exp_i16_f16 | lake exe rjtest -`,
// or entry by entry with scripts/run_exhaustive.sh: `frexp_exp_i16_f16 ENTRY` prints the records
// the full run prints for ENTRY (`w32` and `w64` instead run one wave size, both targets, from a
// fresh generator).
// Usage: frexp_exp_i16_f16 list | ENTRY | all | w32 | w64
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static uint32_t state = 1;
static uint32_t next32(void) {
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static void words(const char *name, const uint32_t *w, int lanes, int last) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]%s", last ? "" : ",");
}

static long index_ = 0;
static const char *only;  // the one entry printed, or NULL

static const char *const names[] = {
    "rj_arith_v_frexp_exp_i16_f16_w32", "rj_arith_v_frexp_exp_i16_f16_w64",
    "rj_arith_v_frexp_exp_i16_f16_w32_gfx12", "rj_arith_v_frexp_exp_i16_f16_w64_gfx12"};

static int call(int lanes, int gfx12, uint64_t flags, uint64_t exec, uint64_t inst, uint32_t *d,
                const uint32_t *a, uint32_t *status) {
  uint32_t *dp[1] = {d};
  const uint32_t *ap[1] = {a};
  if (lanes == 32) {
    return gfx12 ? rj_arith_v_frexp_exp_i16_f16_w32_gfx12(flags, (uint32_t)exec, inst, dp, ap, status)
                 : rj_arith_v_frexp_exp_i16_f16_w32(flags, (uint32_t)exec, inst, dp, ap, status);
  }
  return gfx12 ? rj_arith_v_frexp_exp_i16_f16_w64_gfx12(flags, exec, inst, dp, ap, status)
               : rj_arith_v_frexp_exp_i16_f16_w64(flags, exec, inst, dp, ap, status);
}

static void sweep(int lanes, int gfx12, uint64_t mode, int flush_in, int sel) {
  char entry[64];
  snprintf(entry, sizeof entry, "rj_arith_v_frexp_exp_i16_f16_w%d%s", lanes, gfx12 ? "_gfx12" : "");
  const char *status_name = gfx12 ? "excp_flag_user" : "trapsts";
  const uint64_t exec = lanes == 32 ? UINT32_MAX : UINT64_MAX;
  const int high_a = sel & 1, high_d = sel >> 1;
  const int show = !only || strcmp(only, entry) == 0;
  for (uint32_t base = 0; base < 65536; base += (uint32_t)lanes) {
    uint32_t a[64], d0[64], d[64];
    for (int i = 0; i < lanes; ++i) {
      uint32_t v = base + (uint32_t)i, other = next32() & 0xffff;
      a[i] = high_a ? (v << 16) | other : (other << 16) | v;
      d0[i] = d[i] = next32();
    }
    uint32_t status0 = next32(), status = status0;
    uint64_t flags = mode << 16;
    if (flush_in) flags |= RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
    if (next32() % 2) flags |= RJ_ARITH_FP_IEEE_MODE;
    if (next32() % 2) flags |= RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
    if (!gfx12 && next32() % 2) flags |= RJ_ARITH_FP_DX10_CLAMP_OFF;
    uint64_t inst = (high_a ? RJ_ARITH_ALU_HIGH_A : 0) | (high_d ? RJ_ARITH_ALU_HIGH_D : 0);
    const uint32_t r = next32();
    if (r & 1) inst |= RJ_ARITH_ALU_ABS_A;
    if (r & 2) inst |= RJ_ARITH_ALU_NEG_A;
    if (r & 4) inst |= RJ_ARITH_ALU_CLAMP;
    if ((r & 0x18) == 0x18) inst |= RJ_ARITH_ALU_OMOD_HALF;
    if (!show) {
      ++index_;
      continue;
    }
    int rc = call(lanes, gfx12, flags, exec, inst, d, a, &status);
    printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
           "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
           entry, flags, inst, exec);
    words("d", d0, lanes, 0);
    words("a", a, lanes, 0);
    printf("\"%s\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d", status_name, status0, rc);
    if (rc == 0) {
      printf(",");
      words("d", d, lanes, 0);
      printf("\"%s\":\"0x%" PRIx32 "\"", status_name, status);
    }
    printf("},\"src\":{\"generator\":\"oracle/exhaustive/frexp_exp_i16_f16.c\",\"seed\":1,"
           "\"index\":%ld}}\n",
           index_++);
  }
}

static void run(int lanes, int gfx12) {
  static const uint64_t modes[] = {0, 1, 2, 7};
  for (int m = 0; m < 4; ++m) {
    for (int flush_in = 0; flush_in < 2; ++flush_in) {
      for (int sel = 0; sel < 4; ++sel) sweep(lanes, gfx12, modes[m], flush_in, sel);
    }
  }
  sweep(lanes, gfx12, 3, 0, 0);
}

int main(int argc, char **argv) {
  const char *which = argc > 1 ? argv[1] : "all";
  if (strcmp(which, "list") == 0) {
    for (int i = 0; i < 4; ++i) puts(names[i]);
    return 0;
  }
  for (int i = 0; i < 4; ++i)
    if (strcmp(which, names[i]) == 0) only = which;
  if (!only && strcmp(which, "all") != 0 && strcmp(which, "w32") != 0 &&
      strcmp(which, "w64") != 0) {
    fprintf(stderr, "frexp_exp_i16_f16: unknown entry '%s'\n", which);
    return 2;
  }
  for (int gfx12 = 0; gfx12 < 2; ++gfx12) {
    if (strcmp(which, "w64") != 0) run(32, gfx12);
    if (strcmp(which, "w32") != 0) run(64, gfx12);
  }
  return 0;
}
