// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for rj_arith_v_not_b16_w32 and rj_arith_v_not_b16_w64 (the integer-bits
// unit's exhaustive candidates: per-lane input a:16, d preserved) at CPU level 0, as JSONL in
// vector format v1 (docs/vector-format.md). For each wave size, each semantics mode 0, 1, 2, 3, 7
// and each HIGH_A x HIGH_D selection, the selected 16-bit half of A runs through all 65,536
// values (lane-major across consecutive calls, full EXEC); the other half of A, the pre-call D and
// CLAMP are pseudo-random (std::minstd_rand high bits). Every record is followed by nothing else;
// replay with `build/oracle/not_b16 | lake exe rjtest -`, or entry by entry with
// scripts/run_exhaustive.sh: `not_b16 ENTRY` prints the records the full run prints for ENTRY
// (`w32` and `w64` instead run one wave size from a fresh generator).
// Usage: not_b16 list | ENTRY | all | w32 | w64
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

static void run(int lanes) {
  static const uint64_t modes[] = {0, 1, 2, 3, 7};
  const char *entry = lanes == 32 ? "rj_arith_v_not_b16_w32" : "rj_arith_v_not_b16_w64";
  const uint64_t exec = lanes == 32 ? UINT32_MAX : UINT64_MAX;
  const int show = !only || strcmp(only, entry) == 0;
  for (int m = 0; m < 5; ++m) {
    for (int sel = 0; sel < 4; ++sel) {
      const int high_a = sel & 1, high_d = sel >> 1;
      for (uint32_t base = 0; base < 65536; base += (uint32_t)lanes) {
        uint32_t a[64], d0[64], d[64];
        for (int i = 0; i < lanes; ++i) {
          uint32_t v = base + (uint32_t)i, other = next32() & 0xffff;
          a[i] = high_a ? (v << 16) | other : (other << 16) | v;
          d0[i] = d[i] = next32();
        }
        uint64_t flags = modes[m] << 16;
        uint64_t inst = (high_a ? RJ_ARITH_ALU_HIGH_A : 0) | (high_d ? RJ_ARITH_ALU_HIGH_D : 0);
        if (next32() % 4 == 0) inst |= RJ_ARITH_ALU_CLAMP;
        if (!show) {
          ++index_;
          continue;
        }
        uint32_t *dp[1] = {d};
        const uint32_t *ap[1] = {a};
        int rc = lanes == 32 ? rj_arith_v_not_b16_w32(flags, (uint32_t)exec, inst, dp, ap)
                             : rj_arith_v_not_b16_w64(flags, exec, inst, dp, ap);
        printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
               "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
               entry, flags, inst, exec);
        words("d", d0, lanes, 0);
        words("a", a, lanes, 1);
        printf("},\"out\":{\"rc\":%d", rc);
        if (rc == 0) {
          printf(",");
          words("d", d, lanes, 1);
        }
        printf("},\"src\":{\"generator\":\"oracle/exhaustive/not_b16.c\",\"seed\":1,\"index\":%ld}}\n",
               index_++);
      }
    }
  }
}

int main(int argc, char **argv) {
  static const char *const names[] = {"rj_arith_v_not_b16_w32", "rj_arith_v_not_b16_w64"};
  const char *which = argc > 1 ? argv[1] : "all";
  if (strcmp(which, "list") == 0) {
    for (int i = 0; i < 2; ++i) puts(names[i]);
    return 0;
  }
  if (strcmp(which, names[0]) == 0 || strcmp(which, names[1]) == 0) {
    only = which;
  } else if (strcmp(which, "all") != 0 && strcmp(which, "w32") != 0 && strcmp(which, "w64") != 0) {
    fprintf(stderr, "not_b16: unknown entry '%s'\n", which);
    return 2;
  }
  if (strcmp(which, "w64") != 0) run(32);
  if (strcmp(which, "w32") != 0) run(64);
  return 0;
}
