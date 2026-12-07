// SPDX-License-Identifier: MIT
// Oracle vectors for rj_arith_v_bitop3_b32_w32 at CPU level 0 (baseline), as JSONL in vector
// format v1 (docs/vector-format.md): every operand is a list of one VGPR.
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 1;
static uint32_t next32(void) {  // std::minstd_rand, two draws for 32 bits of high bits
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static void words(const char *name, const uint32_t *w, int last) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < 32; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == 31 ? "" : ",");
  printf("]]%s", last ? "" : ",");
}

int main(int argc, char **argv) {
  const int count = argc > 1 ? atoi(argv[1]) : 1000;
  const int with_dpp = argc > 2 && strcmp(argv[2], "dpp") == 0;
  static const uint64_t modes[] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int n = 0; n < count; ++n) {
    uint32_t a[32], b[32], c[32], d0[32], d[32];
    for (int i = 0; i < 32; ++i) {
      a[i] = next32(); b[i] = next32(); c[i] = next32(); d0[i] = d[i] = next32();
    }
    uint64_t flags = modes[next32() % 8] << 16;          // CPU level 0 = baseline
    if (next32() % 16 == 0) flags |= 1ULL << (20 + next32() % 8);   // unsupported FP control
    if (next32() % 16 == 0) flags |= 1ULL << 19;                    // FP16_OVFL is accepted
    uint64_t inst = next32() & 0xff;
    if (next32() % 4 == 0) inst |= RJ_ARITH_ALU_CLAMP;
    if (next32() % 16 == 0) inst |= 1ULL << (9 + next32() % 23);    // unsupported modifier
    if (with_dpp) inst |= RJ_ARITH_DPP8 | ((uint64_t)(next32() & 0xffffff) << 40);
    uint32_t exec = next32() % 8 == 0 ? 0 : next32() % 4 == 0 ? 0xffffffffu : next32();
    uint32_t *dp[1] = {d};
    const uint32_t *ap[1] = {a}, *bp[1] = {b}, *cp[1] = {c};
    int rc = rj_arith_v_bitop3_b32_w32(flags, exec, inst, dp, ap, bp, cp);
    printf("{\"v\":1,\"entry\":\"rj_arith_v_bitop3_b32_w32\",\"flags\":\"0x%" PRIx64
           "\",\"instruction_flags\":\"0x%" PRIx64 "\",\"exec\":\"0x%" PRIx32 "\",\"in\":{",
           flags, inst, exec);
    words("d", d0, 0); words("a", a, 0); words("b", b, 0); words("c", c, 1);
    printf("},\"out\":{\"rc\":%d", rc);
    if (rc == 0) {
      printf(",");
      words("d", d, 1);
    }
    printf("},\"src\":{\"generator\":\"oracle/gen_bitop3.c\",\"seed\":1,\"index\":%d}}\n", n);
  }
  return 0;
}
