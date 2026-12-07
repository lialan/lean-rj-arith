// SPDX-License-Identifier: MIT
// Oracle vectors for the BITOP3 entry points (rj_arith_v_bitop3_{b32,b16}_{w32,w64}) at CPU
// level 0 (baseline), as JSONL in vector format v1 (docs/vector-format.md): every operand is a
// list of one VGPR. Usage: gen_bitop3 N [dpp]. Record n calls entry n % 4. Without `dpp` the
// controls are the table, CLAMP, the B16 half selectors and rejected modifiers; `dpp` adds a DPP8
// or DPP16 descriptor to A (every DPP16 control range, random row and bank masks including zero,
// BOUND_CTRL, FI) and, rarely, an invalid descriptor.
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

// A DPP16 control word: every encoding range of rj_arith_common.h:128-133, and rarely an
// unassigned one (INVALID_FLAGS).
static uint64_t dpp16_ctrl(void) {
  static const uint32_t invalid[] = {0x100, 0x110, 0x120, 0x130, 0x13f, 0x142, 0x14f, 0x170, 0x1ff};
  switch (next32() % 9) {
  case 0: return next32() & 0xff;                      // quad_perm
  case 1: return 0x101 + next32() % 15;                // row_shl
  case 2: return 0x111 + next32() % 15;                // row_shr
  case 3: return 0x121 + next32() % 15;                // row_ror
  case 4: return 0x140;                                // row_mirror
  case 5: return 0x141;                                // row_half_mirror
  case 6: return 0x150 + next32() % 16;                // row_share
  case 7: return 0x160 + next32() % 16;                // row_xmask
  default: return next32() % 4 ? 0x160 + next32() % 16 : invalid[next32() % 9];
  }
}

static uint64_t dpp_controls(void) {
  uint64_t inst;
  if (next32() % 2) {
    inst = RJ_ARITH_DPP8 | ((uint64_t)(next32() & 0xffffff) << RJ_ARITH_DPP8_SELECT_SHIFT);
  } else {
    uint64_t rows = next32() % 8 == 0 ? 0 : next32() % 2 ? 0xf : next32() & 0xf;
    uint64_t banks = next32() % 8 == 0 ? 0 : next32() % 2 ? 0xf : next32() & 0xf;
    inst = RJ_ARITH_DPP16 | (dpp16_ctrl() << RJ_ARITH_DPP_CTRL_SHIFT) |
           (rows << RJ_ARITH_DPP_ROW_SHIFT) | (banks << RJ_ARITH_DPP_BANK_SHIFT);
    if (next32() % 2) inst |= RJ_ARITH_DPP_BOUND_CTRL;
  }
  if (next32() % 4 == 0) inst |= RJ_ARITH_DPP_FI;
  switch (next32() % 32) {  // invalid descriptors
  case 0: inst |= RJ_ARITH_DPP8 | RJ_ARITH_DPP16; break;
  case 1: inst |= 1ULL << (36 + next32() % 4); break;                // reserved bits 36..39
  case 2: inst |= 1ULL << (57 + next32() % 7); break;                // above the bank mask
  case 3: inst = (inst & ~(RJ_ARITH_DPP8 | RJ_ARITH_DPP16)) | RJ_ARITH_DPP_FI; break;
  }
  return inst;
}

static const char *const names[] = {"rj_arith_v_bitop3_b32_w32", "rj_arith_v_bitop3_b32_w64",
                                    "rj_arith_v_bitop3_b16_w32", "rj_arith_v_bitop3_b16_w64"};

int main(int argc, char **argv) {
  const int count = argc > 1 ? atoi(argv[1]) : 1000;
  const int with_dpp = argc > 2 && strcmp(argv[2], "dpp") == 0;
  static const uint64_t modes[] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int n = 0; n < count; ++n) {
    const int which = n % 4, wave64 = which & 1, half = which >= 2, lanes = wave64 ? 64 : 32;
    uint32_t a[64], b[64], c[64], d0[64], d[64];
    for (int i = 0; i < lanes; ++i) {
      a[i] = next32(); b[i] = next32(); c[i] = next32(); d0[i] = d[i] = next32();
    }
    uint64_t flags = modes[next32() % 8] << 16;          // CPU level 0 = baseline
    if (next32() % 16 == 0) flags |= 1ULL << (20 + next32() % 8);   // unsupported FP control
    if (next32() % 16 == 0) flags |= 1ULL << 19;                    // FP16_OVFL is accepted
    uint64_t inst = next32() & 0xff;
    if (next32() % 4 == 0) inst |= RJ_ARITH_ALU_CLAMP;
    if (half) inst |= (uint64_t)(next32() & 0xf) << 9;              // HIGH_A..HIGH_D
    if (next32() % 16 == 0) inst |= 1ULL << (9 + next32() % 23);    // modifier (B32: rejected)
    if (with_dpp) inst |= dpp_controls();
    uint64_t full = wave64 ? UINT64_MAX : UINT32_MAX;
    uint64_t exec = next32() % 8 == 0 ? 0
                    : next32() % 4 == 0 ? full
                                        : ((uint64_t)next32() << 32 | next32()) & full;
    uint32_t *dp[1] = {d};
    const uint32_t *ap[1] = {a}, *bp[1] = {b}, *cp[1] = {c};
    int rc;
    switch (which) {
    case 0: rc = rj_arith_v_bitop3_b32_w32(flags, (uint32_t)exec, inst, dp, ap, bp, cp); break;
    case 1: rc = rj_arith_v_bitop3_b32_w64(flags, exec, inst, dp, ap, bp, cp); break;
    case 2: rc = rj_arith_v_bitop3_b16_w32(flags, (uint32_t)exec, inst, dp, ap, bp, cp); break;
    default: rc = rj_arith_v_bitop3_b16_w64(flags, exec, inst, dp, ap, bp, cp); break;
    }
    printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
           "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
           names[which], flags, inst, exec);
    words("d", d0, lanes, 0); words("a", a, lanes, 0); words("b", b, lanes, 0);
    words("c", c, lanes, 1);
    printf("},\"out\":{\"rc\":%d", rc);
    if (rc == 0) {
      printf(",");
      words("d", d, lanes, 1);
    }
    printf("},\"src\":{\"generator\":\"oracle/gen_bitop3.c\",\"seed\":1,\"index\":%d}}\n", n);
  }
  return 0;
}
