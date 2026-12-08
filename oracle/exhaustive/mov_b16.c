// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for rj_arith_v_mov_b16_w32 and rj_arith_v_mov_b16_w64 (the register
// family's exhaustive candidates: per-lane input a:16, d:16 written in the selected half, the
// other half preserved) at CPU level 0, as JSONL in vector format v1 (docs/vector-format.md). For
// each entry, each semantics mode 0, 1, 2, 3, 7 and each combination of HIGH_A, HIGH_D, ABS_A and
// NEG_A, the selected 16-bit half of A runs through all 65,536 values (lane-major across
// consecutive calls, full EXEC). The other half of A, the pre-call D, OMOD and CLAMP (accepted
// and ignored; each set with probability 1/4) and the FP16_OVFL flag (probability 1/2) are
// pseudo-random (std::minstd_rand high bits, reseeded per entry, so `all` prints the records of
// each ENTRY in turn). Every eighth call is repeated with a pseudo-random partial EXEC (EXEC 0
// one time in 16) and fresh pre-call D. The accepted controls are entry_probe
// accepted_controls["0"] below bit 32 (DPP excluded). oracle/gen_register_sweeps.c `mov_b16`
// sweeps the same entries in strict mode only.
// Replay: `mov_b16 ENTRY | rjtest -`, or scripts/run_exhaustive.sh.
// Build (from the repository root, RJ and BUILD as for scripts/ci.sh):
//   gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include"
//     oracle/exhaustive/mov_b16.c "$BUILD/lib/arith/src/librj_arith.a"
//     "$BUILD/lib/cpu/librj_cpu.a" -lm -o build/oracle/mov_b16
// Usage: mov_b16 list | ENTRY | all
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static const char *const names[] = {"rj_arith_v_mov_b16_w32", "rj_arith_v_mov_b16_w64"};

static uint32_t state = 1;
static uint32_t next32(void) {
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static void words(const char *name, const uint32_t *w, int lanes) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]");
}

static long index_ = 0;

// One call with a pseudo-random pre-call D, printed as a v1 record.
static void call(int k, uint64_t flags, uint64_t inst, uint64_t exec, const uint32_t *a) {
  const int lanes = k ? 64 : 32;
  uint32_t d0[64], d[64];
  for (int i = 0; i < lanes; ++i) d0[i] = d[i] = next32();
  uint32_t *dp[1] = {d};
  const uint32_t *ap[1] = {a};
  int rc = k ? rj_arith_v_mov_b16_w64(flags, exec, inst, dp, ap)
             : rj_arith_v_mov_b16_w32(flags, (uint32_t)exec, inst, dp, ap);
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
         "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
         names[k], flags, inst, exec);
  words("d", d0, lanes);
  printf(",");
  words("a", a, lanes);
  printf("},\"out\":{\"rc\":%d", rc);
  if (rc == 0) {
    printf(",");
    words("d", d, lanes);
  }
  printf("},\"src\":{\"generator\":\"oracle/exhaustive/mov_b16.c\",\"seed\":%d,\"index\":%ld}}\n",
         k + 1, index_++);
}

static void run(int k) {
  static const uint64_t modes[] = {0, 1, 2, 3, 7};
  const int lanes = k ? 64 : 32;
  const uint64_t full = k ? UINT64_MAX : UINT32_MAX;
  state = (uint32_t)(k + 1);
  index_ = 0;
  long calls = 0;
  for (int m = 0; m < 5; ++m) {
    for (int sel = 0; sel < 16; ++sel) {
      const uint64_t base_inst = (sel & 1 ? RJ_ARITH_ALU_HIGH_A : 0) |
                                 (sel & 2 ? RJ_ARITH_ALU_HIGH_D : 0) |
                                 (sel & 4 ? RJ_ARITH_ALU_ABS_A : 0) |
                                 (sel & 8 ? RJ_ARITH_ALU_NEG_A : 0);
      const unsigned shift = sel & 1 ? 16 : 0;
      for (uint32_t base = 0; base < 65536; base += (uint32_t)lanes) {
        uint32_t a[64];
        for (int i = 0; i < lanes; ++i) {
          uint32_t v = base + (uint32_t)i, other = next32() & 0xffff;
          a[i] = v << shift | other << (16 - shift);
        }
        uint64_t inst = base_inst;
        const uint32_t r = next32();
        if (r % 4 == 0) inst |= RJ_ARITH_ALU_CLAMP;
        if (r / 4 % 4 == 0) inst |= (uint64_t)(r / 16 % 3 + 1) << RJ_ARITH_ALU_OMOD_SHIFT;
        const uint64_t flags = modes[m] << 16 | (r / 64 % 2 ? RJ_ARITH_FP16_OVFL : 0);
        call(k, flags, inst, full, a);
        if (++calls % 8 == 0) {
          uint64_t exec = (uint64_t)next32() << 32 | next32();
          call(k, flags, inst, next32() % 16 == 0 ? 0 : exec & full, a);
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  const char *which = argc > 1 ? argv[1] : "all";
  int found = 0;
  for (int k = 0; k < 2; ++k) {
    if (!strcmp(which, "list")) {
      puts(names[k]);
      found = 1;
    } else if (!strcmp(which, "all") || !strcmp(which, names[k])) {
      run(k);
      found = 1;
    }
  }
  if (!found) {
    fprintf(stderr, "mov_b16: unknown entry '%s'\n", which);
    return 2;
  }
  return 0;
}
