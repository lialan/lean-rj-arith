// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for the scalar entry points whose inputs are a 16-bit immediate
// (inventory exhaustive_candidate: rj_arith_s_movk_i32), at CPU level 0 (baseline), as JSONL in
// vector format v1 (docs/vector-format.md). Every immediate 0..0xffff runs:
// - rj_arith_s_movk_i32 in each semantics mode 0, 1, 2, 3, 7 (and, for every 257th immediate, in
//   reserved mode 4 and with a nonzero instruction_flags bit: INVALID_FLAGS);
// - rj_arith_s_cmovk_i32 in mode 2 with input_scc bit 0 clear and set (other bits random);
// - rj_arith_s_round_mode and rj_arith_s_denorm_mode in each mode 0, 1, 2, 3, 7 with a random
//   MODE, and once with a null MODE pointer (modes in turn).
// The old d of the conditional move is random.
// Usage: gen_scalar_exhaustive > FILE
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>

static uint32_t state = 1;
static uint32_t next32(void) {  // std::minstd_rand, two draws for 32 bits of high bits
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static long index_ = 0;

static void head(const char *entry, uint64_t flags, uint64_t inst) {
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
         "\",\"in\":{",
         entry, flags, inst);
}

static void tail(void) {
  printf("},\"src\":{\"generator\":\"oracle/gen_scalar_exhaustive.c\",\"seed\":1,\"index\":%ld}}\n",
         index_++);
}

static void movk(uint64_t flags, uint64_t inst, uint16_t imm) {
  uint32_t d0 = next32(), d = d0;
  int rc = rj_arith_s_movk_i32(flags, inst, &d, imm);
  head("rj_arith_s_movk_i32", flags, inst);
  printf("\"d\":\"0x%" PRIx32 "\",\"immediate\":\"0x%x\"},\"out\":{\"rc\":%d", d0, imm, rc);
  if (rc == 0) printf(",\"d\":\"0x%" PRIx32 "\"", d);
  tail();
}

static const uint64_t modes[] = {0, 1, 2, 3, 7};

int main(void) {
  for (unsigned m = 0; m < 5; ++m)
    for (uint32_t imm = 0; imm <= 0xffff; ++imm) movk(modes[m] << 16, 0, (uint16_t)imm);
  for (uint32_t imm = 0; imm <= 0xffff; imm += 257) {
    movk(4ULL << 16, 0, (uint16_t)imm);
    movk(2ULL << 16, 1ULL << (imm % 64), (uint16_t)imm);
  }
  for (uint32_t imm = 0; imm <= 0xffff; ++imm) {
    for (uint32_t bit = 0; bit < 2; ++bit) {
      const uint64_t flags = 2ULL << 16;
      uint32_t d0 = next32(), d = d0, scc = (next32() & ~1u) | bit;
      int rc = rj_arith_s_cmovk_i32(flags, 0, &d, (uint16_t)imm, scc);
      head("rj_arith_s_cmovk_i32", flags, 0);
      printf("\"d\":\"0x%" PRIx32 "\",\"immediate\":\"0x%x\",\"input_scc\":\"0x%" PRIx32
             "\"},\"out\":{\"rc\":%d,\"d\":\"0x%" PRIx32 "\"",
             d0, imm, scc, rc, d);
      tail();
    }
    for (int which = 0; which < 2; ++which) {
      const char *entry = which ? "rj_arith_s_denorm_mode" : "rj_arith_s_round_mode";
      for (unsigned m = 0; m <= 5; ++m) {
        const int null = m == 5;  // a null MODE pointer, in the modes in turn
        const uint64_t flags = modes[null ? imm % 5 : m] << 16;
        uint32_t mode0 = next32(), mode = mode0;
        uint32_t *p = null ? NULL : &mode;
        int rc = which ? rj_arith_s_denorm_mode(flags, 0, (uint16_t)imm, p)
                       : rj_arith_s_round_mode(flags, 0, (uint16_t)imm, p);
        head(entry, flags, 0);
        if (null) {
          printf("\"immediate\":\"0x%x\",\"mode\":null},\"out\":{\"rc\":%d,\"mode\":null", imm, rc);
        } else {
          printf("\"immediate\":\"0x%x\",\"mode\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,\"mode\":\"0x%"
                 PRIx32 "\"",
                 imm, mode0, rc, mode);
        }
        tail();
      }
    }
  }
  return 0;
}
