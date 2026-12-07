// SPDX-License-Identifier: MIT
// Exhaustive and sweep oracle vectors for the register family at CPU level 0 (baseline), as JSONL
// in vector format v1 (docs/vector-format.md). Usage: gen_register_sweeps MODE
//   mov_b16  rj_arith_v_mov_b16_{w32,w64}: every 16-bit value of the selected source half, for
//            every combination of HIGH_A, HIGH_D, ABS_A and NEG_A (and once more with OMOD and
//            CLAMP, which are accepted and ignored), in strict mode with a full EXEC; the other
//            source half and D are pseudo-random (D's unselected half must be preserved).
//   swizzle  rj_arith_ds_swizzle_b32_{w32,w64}: every 16-bit offset with A holding the lane
//            index tagged per record, under a full EXEC and under one pseudo-random EXEC.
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

static void words(const char *name, const uint32_t *w, int lanes, int last) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]%s", last ? "" : ",");
}

static int index_no;

static void header(const char *entry, uint64_t flags, uint64_t inst, uint64_t exec) {
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
         "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
         entry, flags, inst, exec);
}

static void footer(int rc, const char *name, const uint32_t *d, int lanes) {
  printf("},\"out\":{\"rc\":%d", rc);
  if (rc == 0) {
    printf(",");
    words(name, d, lanes, 1);
  }
  printf("},\"src\":{\"generator\":\"oracle/gen_register_sweeps.c\",\"seed\":1,\"index\":%d}}\n",
         index_no++);
}

static void mov_b16(void) {
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int wave64 = 0; wave64 < 2; ++wave64) {
    const int lanes = wave64 ? 64 : 32;
    const char *entry = wave64 ? "rj_arith_v_mov_b16_w64" : "rj_arith_v_mov_b16_w32";
    const uint64_t exec = wave64 ? UINT64_MAX : UINT32_MAX;
    for (int combo = 0; combo < 17; ++combo) {
      uint64_t inst = (combo & 1 ? RJ_ARITH_ALU_HIGH_A : 0) | (combo & 2 ? RJ_ARITH_ALU_HIGH_D : 0) |
                      (combo & 4 ? RJ_ARITH_ALU_ABS_A : 0) | (combo & 8 ? RJ_ARITH_ALU_NEG_A : 0);
      if (combo == 16) inst = RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP;
      const unsigned sa = inst & RJ_ARITH_ALU_HIGH_A ? 16 : 0;
      for (uint32_t base = 0; base < 65536; base += lanes) {
        uint32_t a[64], d0[64], d[64];
        for (int i = 0; i < lanes; ++i) {
          uint32_t other = next32() & 0xffff, value = base + i;
          a[i] = (value << sa) | (other << (16 - sa));
          d0[i] = d[i] = next32();
        }
        uint32_t *dp[1] = {d};
        const uint32_t *ap[1] = {a};
        int rc = wave64 ? rj_arith_v_mov_b16_w64(flags, exec, inst, dp, ap)
                        : rj_arith_v_mov_b16_w32(flags, (uint32_t)exec, inst, dp, ap);
        header(entry, flags, inst, exec);
        words("d", d0, lanes, 0);
        words("a", a, lanes, 1);
        footer(rc, "d", d, lanes);
      }
    }
  }
}

static void swizzle(void) {
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int wave64 = 0; wave64 < 2; ++wave64) {
    const int lanes = wave64 ? 64 : 32;
    const char *entry = wave64 ? "rj_arith_ds_swizzle_b32_w64" : "rj_arith_ds_swizzle_b32_w32";
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t offset = 0; offset < 65536; ++offset) {
        uint64_t full = wave64 ? UINT64_MAX : UINT32_MAX;
        uint64_t exec = pass == 0 ? full : (((uint64_t)next32() << 32) | next32()) & full;
        uint32_t a[64], d0[64], d[64];
        for (int i = 0; i < lanes; ++i) {
          a[i] = (offset << 16) | 0x100 | (uint32_t)i;
          d0[i] = d[i] = 0xdead0000u | (uint32_t)i;
        }
        uint32_t *dp[1] = {d};
        const uint32_t *ap[1] = {a};
        int rc = wave64 ? rj_arith_ds_swizzle_b32_w64(flags, exec, 0, dp, ap, (uint16_t)offset)
                        : rj_arith_ds_swizzle_b32_w32(flags, (uint32_t)exec, 0, dp, ap,
                                                      (uint16_t)offset);
        header(entry, flags, 0, exec);
        words("d", d0, lanes, 0);
        words("a", a, lanes, 0);
        printf("\"offset\":\"0x%" PRIx32 "\"", offset);
        footer(rc, "d", d, lanes);
      }
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: gen_register_sweeps mov_b16|swizzle\n");
    return 2;
  }
  if (strcmp(argv[1], "mov_b16") == 0) {
    mov_b16();
  } else if (strcmp(argv[1], "swizzle") == 0) {
    swizzle();
  } else {
    fprintf(stderr, "gen_register_sweeps: unknown mode '%s'\n", argv[1]);
    return 2;
  }
  return 0;
}
