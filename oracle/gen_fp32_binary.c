// SPDX-License-Identifier: MIT
// Boundary-focused oracle vectors for the FP32 binary entry points of src/fp/binary.cpp (ADD,
// SUB, SUBREV, MUL, MUL_DX9_ZERO and the MIN/MAX selections, all targets, Wave32 and Wave64) at
// CPU level 0, as JSONL in vector format v1 (docs/vector-format.md). Unlike the generic oracle
// generator, operands concentrate on the rounding boundaries of the FP32 model: exponents near
// the subnormal and overflow thresholds of sums and products, cancellation, ties, special
// encodings, with every guest rounding mode, input/output flushing, IEEE mode, OMOD, CLAMP,
// NEG/ABS, SDWA and DPP, in modes 0, 1, 2, 3 and 7.
// Usage: gen_fp32_binary N [seed]. Record n calls entry n % 52 (inventory order of the table).
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t state = 1;
static uint32_t next32(void) {  // std::minstd_rand, two draws for 32 bits of high bits
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}
static uint32_t below(uint32_t n) { return next32() % n; }

typedef int (*fn32)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                    const uint32_t *const *, uint32_t *);
typedef int (*fn64)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                    const uint32_t *const *, uint32_t *);

struct entry {
  const char *name;
  fn32 w32;
  fn64 w64;
  const char *status;
  int op;     // 0 add/sub, 1 mul, 2 selection
  int rdna3;  // accepts DX10_CLAMP_OFF
  int sdwa;   // accepts ALU_SDWA
};

#define E32(n, s, op, r, sd) {#n, n, 0, s, op, r, sd}
#define E64(n, s, op, r, sd) {#n, 0, n, s, op, r, sd}
static const struct entry entries[] = {
    E32(rj_arith_v_add_f32_w32, "trapsts", 0, 1, 1),
    E32(rj_arith_v_add_f32_w32_gfx12, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_sub_f32_w32, "trapsts", 0, 1, 1),
    E32(rj_arith_v_sub_f32_w32_gfx12, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_subrev_f32_w32, "trapsts", 0, 1, 1),
    E32(rj_arith_v_subrev_f32_w32_gfx12, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_mul_f32_w32, "trapsts", 1, 1, 1),
    E32(rj_arith_v_mul_f32_w32_gfx12, "excp_flag_user", 1, 0, 0),
    E32(rj_arith_v_mul_dx9_zero_f32_w32, "trapsts", 1, 1, 0),
    E32(rj_arith_v_mul_dx9_zero_f32_w32_gfx12, "excp_flag_user", 1, 0, 0),
    E64(rj_arith_v_add_f32_w64, "trapsts", 0, 1, 1),
    E64(rj_arith_v_add_f32_w64_gfx12, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_sub_f32_w64, "trapsts", 0, 1, 1),
    E64(rj_arith_v_sub_f32_w64_gfx12, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_subrev_f32_w64, "trapsts", 0, 1, 1),
    E64(rj_arith_v_subrev_f32_w64_gfx12, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_mul_f32_w64, "trapsts", 1, 1, 1),
    E64(rj_arith_v_mul_f32_w64_gfx12, "excp_flag_user", 1, 0, 0),
    E64(rj_arith_v_mul_dx9_zero_f32_w64, "trapsts", 1, 1, 0),
    E64(rj_arith_v_mul_dx9_zero_f32_w64_gfx12, "excp_flag_user", 1, 0, 0),
    E32(rj_arith_v_min_num_f32_w32, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_max_num_f32_w32, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_minimum_f32_w32, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_maximum_f32_w32, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_min_f32_w32, "trapsts", 2, 1, 1),
    E32(rj_arith_v_max_f32_w32, "trapsts", 2, 1, 1),
    E64(rj_arith_v_min_num_f32_w64, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_max_num_f32_w64, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_minimum_f32_w64, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_maximum_f32_w64, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_min_f32_w64, "trapsts", 2, 1, 1),
    E64(rj_arith_v_max_f32_w64, "trapsts", 2, 1, 1),
    E32(rj_arith_v_min_f32_w32_gfx942, "trapsts", 2, 1, 1),
    E64(rj_arith_v_min_f32_w64_gfx942, "trapsts", 2, 1, 1),
    E32(rj_arith_v_max_f32_w32_gfx942, "trapsts", 2, 1, 1),
    E64(rj_arith_v_max_f32_w64_gfx942, "trapsts", 2, 1, 1),
    E32(rj_arith_v_add_f32_w32_gfx1250, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_add_f32_w64_gfx1250, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_sub_f32_w32_gfx1250, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_sub_f32_w64_gfx1250, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_subrev_f32_w32_gfx1250, "excp_flag_user", 0, 0, 0),
    E64(rj_arith_v_subrev_f32_w64_gfx1250, "excp_flag_user", 0, 0, 0),
    E32(rj_arith_v_mul_f32_w32_gfx1250, "excp_flag_user", 1, 0, 0),
    E64(rj_arith_v_mul_f32_w64_gfx1250, "excp_flag_user", 1, 0, 0),
    E32(rj_arith_v_min_num_f32_w32_gfx1250, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_min_num_f32_w64_gfx1250, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_max_num_f32_w32_gfx1250, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_max_num_f32_w64_gfx1250, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_minimum_f32_w32_gfx1250, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_minimum_f32_w64_gfx1250, "excp_flag_user", 2, 0, 0),
    E32(rj_arith_v_maximum_f32_w32_gfx1250, "excp_flag_user", 2, 0, 0),
    E64(rj_arith_v_maximum_f32_w64_gfx1250, "excp_flag_user", 2, 0, 0),
};
#define ENTRIES ((int)(sizeof entries / sizeof entries[0]))

// A fraction: boundary patterns or random bits.
static uint32_t fraction(void) {
  static const uint32_t special[] = {0, 1, 2, 3, 0x7fffff, 0x7ffffe, 0x7ffffd, 0x400000,
                                     0x3fffff, 0x400001, 0x200000, 0x000100, 0x7fff00};
  return below(3) ? next32() & 0x7fffff : special[below(13)];
}

// A value whose biased exponent is `e` (clamped to 0..255).
static uint32_t with_exponent(int e) {
  if (e < 0) e = 0;
  if (e > 255) e = 255;
  return (next32() & 0x80000000u) | ((uint32_t)e << 23) | fraction();
}

// An operand A: exponents near the subnormal, product and overflow boundaries, or specials.
static uint32_t operand_a(void) {
  static const int exps[] = {0, 0, 1, 1, 2, 3, 24, 25, 26, 60, 62, 63, 64, 65, 66, 126, 127,
                             128, 189, 190, 191, 192, 252, 253, 254, 254, 255};
  if (below(16) == 0) return next32();
  return with_exponent(exps[below(27)]);
}

// Operand B related to A for the operation: close exponents (cancellation, ties, overflow of
// sums), product exponents near the subnormal or overflow threshold, or independent.
static uint32_t operand_b(int op, uint32_t a) {
  int ea = (int)((a >> 23) & 255);
  switch (below(6)) {
  case 0: return next32();
  case 1: return operand_a();
  case 2: {  // the same magnitude, perturbed in the last bits, either sign (cancellation)
    uint32_t b = (a & 0x7fffffffu) + (uint32_t)(int32_t)(below(9) - 4);
    return b | (next32() & 0x80000000u);
  }
  default:
    if (op == 1) {
      // Products: target the subnormal range (sum of exponents near 127 - 126 + 127) or the
      // overflow threshold.
      int target = below(2) ? 1 + (int)below(30) - 25 : 254 + (int)below(6) - 2;
      return with_exponent(target + 127 - ea);
    }
    return with_exponent(ea - (int)below(30));  // sums with exponent gaps up to 29
  }
}

static uint64_t dpp_controls(void) {
  uint64_t inst;
  if (below(2)) {
    inst = RJ_ARITH_DPP8 | ((uint64_t)(next32() & 0xffffff) << RJ_ARITH_DPP8_SELECT_SHIFT);
  } else {
    static const uint32_t ctrls[] = {0xe4, 0x1b, 0x101, 0x10f, 0x111, 0x121, 0x140, 0x141,
                                     0x150, 0x16f};
    uint64_t rows = below(8) == 0 ? (uint64_t)(next32() & 0xf) : 0xf;
    uint64_t banks = below(8) == 0 ? (uint64_t)(next32() & 0xf) : 0xf;
    inst = RJ_ARITH_DPP16 | ((uint64_t)ctrls[below(10)] << RJ_ARITH_DPP_CTRL_SHIFT) |
           (rows << RJ_ARITH_DPP_ROW_SHIFT) | (banks << RJ_ARITH_DPP_BANK_SHIFT);
    if (below(2)) inst |= RJ_ARITH_DPP_BOUND_CTRL;
  }
  if (below(4) == 0) inst |= RJ_ARITH_DPP_FI;
  return inst;
}

static void words(const char *name, const uint32_t *w, int lanes, int last) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]%s", last ? "" : ",");
}

int main(int argc, char **argv) {
  const int count = argc > 1 ? atoi(argv[1]) : 1000;
  const uint32_t seed = argc > 2 ? (uint32_t)strtoul(argv[2], 0, 0) : 1;
  state = seed % 2147483647u ? seed % 2147483647u : 1;
  static const uint64_t modes[] = {0, 1, 2, 3, 7, 7, 1, 2};
  for (int n = 0; n < count; ++n) {
    const struct entry *e = &entries[n % ENTRIES];
    const int lanes = e->w64 ? 64 : 32;
    uint32_t a[64], b[64], d0[64], d[64];
    for (int i = 0; i < lanes; ++i) {
      a[i] = operand_a();
      b[i] = operand_b(e->op, a[i]);
      if (below(2)) {  // swap the roles
        uint32_t t = a[i]; a[i] = b[i]; b[i] = t;
      }
      d0[i] = d[i] = next32();
    }
    const uint64_t mode = modes[below(8)];
    uint64_t flags = mode << 16;
    flags |= (uint64_t)below(4) << 24;                                  // guest rounding
    if (below(3) == 0) flags |= RJ_ARITH_FP_FLUSH_INPUT_DENORMALS;
    if (below(3) == 0) flags |= RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
    if (below(3) == 0) flags |= RJ_ARITH_FP_IEEE_MODE;
    if (e->rdna3 && below(4) == 0) flags |= RJ_ARITH_FP_DX10_CLAMP_OFF;
    if (below(8) == 0) flags |= RJ_ARITH_FP16_OVFL;
    if (mode == 3 && below(2)) flags &= ~(uint64_t)(RJ_ARITH_FP_ROUND_MASK | 0x300000);
    uint64_t inst = 0;
    if (below(2)) inst |= next32() & (RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_NEG_B |
                                      RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_ABS_B);
    if (!(mode == 3 && below(2))) {
      if (below(2)) inst |= (uint64_t)below(4) << 6;                    // OMOD
      if (below(4) == 0) inst |= RJ_ARITH_ALU_CLAMP;
    }
    if (e->sdwa && below(6) == 0) inst |= RJ_ARITH_ALU_SDWA;
    else if (below(8) == 0) inst |= dpp_controls();
    const uint64_t full = e->w64 ? UINT64_MAX : UINT32_MAX;
    const uint64_t exec = below(16) == 0 ? ((uint64_t)next32() << 32 | next32()) & full : full;
    uint32_t status0 = below(2) ? 0 : next32() & 0x3f, status = status0;
    uint32_t *dp[1] = {d};
    const uint32_t *ap[1] = {a}, *bp[1] = {b};
    const int rc = e->w64 ? e->w64(flags, exec, inst, dp, ap, bp, &status)
                          : e->w32(flags, (uint32_t)exec, inst, dp, ap, bp, &status);
    const int with_status = mode == 3 || mode == 7;
    if (!with_status && status != status0) {
      fprintf(stderr, "gen_fp32_binary: %s wrote status in mode %d\n", e->name, (int)mode);
      return 1;
    }
    printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
           "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
           e->name, flags, inst, exec);
    words("d", d0, lanes, 0); words("a", a, lanes, 0); words("b", b, lanes, !with_status);
    if (with_status) printf("\"%s\":\"0x%" PRIx32 "\"", e->status, status0);
    printf("},\"out\":{\"rc\":%d", rc);
    if (rc == 0) {
      printf(",");
      words("d", d, lanes, !with_status);
      if (with_status) printf("\"%s\":\"0x%" PRIx32 "\"", e->status, status);
    }
    printf("},\"src\":{\"generator\":\"oracle/gen_fp32_binary.c\",\"seed\":%" PRIu32
           ",\"index\":%d}}\n", seed, n);
  }
  return 0;
}
