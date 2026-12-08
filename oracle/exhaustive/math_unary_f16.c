// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for the FP16 unary math entries (upstream
// emulation/rocjitsu/lib/arith/src/math/half_unary.cpp, the math-unary unit's exhaustive
// candidates: per-lane input a:16 in the selected half, d:16 written in the selected half, the
// other half preserved) at CPU level 0, as JSONL in vector format v1 (docs/vector-format.md).
// Every call runs a full EXEC wave; the selected 16-bit half of A runs through all 65,536 values
// lane-major across consecutive calls, the other half of A, the pre-call D and the status word
// (present in modes 3 and 7 only) are pseudo-random (std::minstd_rand high bits, reseeded per
// entry and pass). Passes:
//   default  modes 0, 1, 2, 3, 7 with default controls (instruction_flags 0, no FP flags)
//   random   modes 0, 1, 2, 3, 7 with per-call random accepted controls (NEG/ABS/OMOD/CLAMP,
//            HIGH_A/HIGH_D, SDWA where accepted) and FP flags (FP16_OVFL, input/output flushing,
//            IEEE, DX10_CLAMP_OFF where accepted, rounding)
//   g2       EXP and LOG only (gap G2): modes 1, 2 and 7, every combination of input flushing,
//            output flushing, FP16_OVFL and IEEE, default instruction_flags
// The per-entry accepted control masks are entry_probe accepted_controls["0"] (DPP excluded).
// Usage: math_unary_f16 list            entry names, one per line
//        math_unary_f16 ENTRY [PASS]    records of one entry and pass (default: every pass in turn)
// Replay with `build/oracle/math_unary_f16 ENTRY [PASS] | lake exe rjtest -`, or every entry with
// scripts/run_exhaustive.sh (without --strict: EXP and LOG in mode 0, gap G3, are notTranslated).
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*Call32)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                      uint32_t *);
typedef int (*Call64)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                      uint32_t *);

typedef struct {
  const char *name;
  int lanes;
  const char *status;
  uint64_t iflags; // accepted instruction_flags bits below 32
  uint64_t fp;     // accepted FP flag bits
  Call32 call32;
  Call64 call64;
} Entry;

#define E32(n, st, im, fm) {#n, 32, st, im, fm, n, 0}
#define E64(n, st, im, fm) {#n, 64, st, im, fm, 0, n}

static const Entry entries[] = {
    E32(rj_arith_v_trunc_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_trunc_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_ceil_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_ceil_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_rndne_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_rndne_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_floor_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_floor_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_sqrt_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_sqrt_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_rcp_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_rcp_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_rsq_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_rsq_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_exp_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_exp_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_log_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_log_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_fract_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_fract_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_frexp_mant_f16_w32, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_frexp_mant_f16_w32_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_trunc_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_trunc_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_ceil_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_ceil_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_rndne_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_rndne_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_floor_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_floor_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_sqrt_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_sqrt_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_rcp_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_rcp_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_rsq_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_rsq_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_exp_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_exp_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_log_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_log_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_fract_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_fract_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E64(rj_arith_v_frexp_mant_f16_w64, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_frexp_mant_f16_w64_gfx12, "excp_flag_user", 0x13c9, 0x3780000),
    E32(rj_arith_v_trunc_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_trunc_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_ceil_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_ceil_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_floor_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_floor_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_rndne_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_rndne_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_frexp_mant_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_frexp_mant_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_fract_f16_w32_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_fract_f16_w64_gfx942, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_trunc_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_trunc_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_ceil_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_ceil_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_floor_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_floor_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_rndne_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_rndne_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_frexp_mant_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_frexp_mant_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_fract_f16_w32_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_fract_f16_w64_gfx950, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_trunc_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_ceil_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_rndne_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_floor_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_trunc_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_ceil_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_rndne_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_floor_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_frexp_mant_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_frexp_mant_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E32(rj_arith_v_rcp_f16_w32_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_rcp_f16_w64_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_rsq_f16_w32_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_rsq_f16_w64_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_sqrt_f16_w32_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_sqrt_f16_w64_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_exp_f16_w32_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_exp_f16_w64_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_log_f16_w32_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E64(rj_arith_v_log_f16_w64_gfx908, "trapsts", 0x113c9, 0x3f80000),
    E32(rj_arith_v_fract_f16_w32_gfx908, "trapsts", 0x13c9, 0x3f80000),
    E64(rj_arith_v_fract_f16_w64_gfx908, "trapsts", 0x13c9, 0x3f80000),
};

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
static uint32_t seed_ = 1;

// One call per 32 or 64 consecutive values of the selected half, over all 65,536 values.
static void sweep(const Entry *e, uint64_t flags, int random_controls) {
  const int lanes = e->lanes;
  const uint64_t exec = lanes == 32 ? UINT32_MAX : UINT64_MAX;
  const uint64_t mode = flags & RJ_ARITH_SEMANTICS_MASK;
  const int status = mode == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||
                     mode == RJ_ARITH_SEMANTICS_COMPATIBILITY;
  for (uint32_t base = 0; base < 65536; base += (uint32_t)lanes) {
    uint64_t f = flags, inst = 0;
    if (random_controls) {
      inst = next32() & e->iflags;
      f |= next32() & e->fp;
    }
    const int high_a = (inst & RJ_ARITH_ALU_HIGH_A) != 0;
    uint32_t a[64], d0[64], d[64];
    for (int i = 0; i < lanes; ++i) {
      uint32_t v = base + (uint32_t)i, other = next32() & 0xffff;
      a[i] = high_a ? (v << 16) | other : (other << 16) | v;
      d0[i] = d[i] = next32();
    }
    uint32_t st0 = next32(), st = st0;
    uint32_t *dp[1] = {d};
    const uint32_t *ap[1] = {a};
    int rc = lanes == 32 ? e->call32(f, (uint32_t)exec, inst, dp, ap, &st)
                         : e->call64(f, exec, inst, dp, ap, &st);
    printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64
           "\",\"instruction_flags\":\"0x%" PRIx64 "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
           e->name, f, inst, exec);
    words("d", d0, lanes, 0);
    words("a", a, lanes, !status);
    if (status) printf("\"%s\":\"0x%" PRIx32 "\"", e->status, st0);
    printf("},\"out\":{\"rc\":%d", rc);
    if (rc == 0) {
      printf(",");
      words("d", d, lanes, !status);
      if (status) printf("\"%s\":\"0x%" PRIx32 "\"", e->status, st);
    }
    printf("},\"src\":{\"generator\":\"oracle/exhaustive/math_unary_f16.c\",\"seed\":%" PRIu32
           ",\"index\":%ld}}\n",
           seed_, index_++);
  }
}

// One pass of one entry: the generator reseeded, record indices from 0.
static void run(const Entry *e, size_t index, int pass) {
  index_ = 0;
  state = seed_ = (uint32_t)(1 + 3 * index + (size_t)pass);
  static const uint64_t modes[] = {0, 1, 2, 3, 7};
  if (pass < 2) {
    for (int m = 0; m < 5; ++m) sweep(e, modes[m] << 16, pass);
    return;
  }
  if (!strstr(e->name, "_exp_") && !strstr(e->name, "_log_")) return;
  static const uint64_t exact[] = {1, 2, 7};
  for (int m = 0; m < 3; ++m)
    for (int c = 0; c < 16; ++c) {
      uint64_t f = (c & 1 ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                   (c & 2 ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                   (c & 4 ? RJ_ARITH_FP16_OVFL : 0) | (c & 8 ? RJ_ARITH_FP_IEEE_MODE : 0);
      sweep(e, (exact[m] << 16) | (f & e->fp), 0);
    }
}

int main(int argc, char **argv) {
  const size_t count = sizeof entries / sizeof entries[0];
  if (argc == 2 && strcmp(argv[1], "list") == 0) {
    for (size_t i = 0; i < count; ++i) printf("%s\n", entries[i].name);
    return 0;
  }
  if (argc != 2 && argc != 3) {
    fprintf(stderr, "usage: math_unary_f16 list | math_unary_f16 ENTRY [default|random|g2]\n");
    return 2;
  }
  const Entry *e = 0;
  size_t index = 0;
  for (size_t i = 0; i < count; ++i)
    if (strcmp(entries[i].name, argv[1]) == 0) e = &entries[index = i];
  const int pass = argc == 2                         ? 3
                   : strcmp(argv[2], "default") == 0 ? 0
                   : strcmp(argv[2], "random") == 0  ? 1
                   : strcmp(argv[2], "g2") == 0      ? 2
                                                     : -1;
  if (!e || pass < 0) {
    fprintf(stderr, "math_unary_f16: unknown entry or pass\n");
    return 2;
  }
  for (int p = 0; p < 3; ++p)
    if (pass == 3 || pass == p) run(e, index, p);
  return 0;
}
