// SPDX-License-Identifier: MIT
// Oracle vectors for the scalar transcendentals of src/scalar/pseudo_scalar.cpp
// (rj_arith_v_s_{exp,log,rcp,rsq,sqrt}_f{16,32}, unsuffixed and _gfx1250) at CPU level 0, as
// JSONL in vector format v1 (docs/vector-format.md). Per entry:
// - FP16: every input 0..0xffff (random upper word) in each mode below and each flag combination
//   of `combos`;
// - FP32: a structured input list (both signs of every exponent field with five mantissas, the
//   specials and the EXP/LOG interval boundaries) in each mode and combination, and 2^22 random
//   inputs (uniform words, an operation-specific exponent window, or extreme exponents) with a
//   random mode and combination; the unsuffixed FP32 forms also sweep their model densely in
//   mode 2 without modifiers: every RCP mantissa, every RSQ/SQRT (parity, mantissa) index, every
//   LOG input in [0x3f7c0000, 0x3f840000) plus 512 mantissa prefixes of every exponent field, and
//   4096 EXP mantissa prefixes of the exponent fields 100..135;
// - 4096 records with a random mode 0..7 and either nothing else, an unsupported
//   instruction_flags bit, a flipped flags bit above the CPU level, or an upper instruction_flags
//   bit.
// Modes: unsuffixed 1, 2, 7 (and Loose 0 for RCP/RSQ/SQRT); gfx1250 7 (and Loose 0, 1 for
// RCP/RSQ/SQRT). Loose EXP/LOG (FP32 libm, gap G3) are not generated.
// Every record draws its random values from its own index, so the shards of a part split are
// the same records as one run. CLASS "g2" keeps only the FP16 EXP/LOG exact-model (entry, mode)
// pairs (gap G2: unsuffixed modes 1, 2, 7; gfx1250 mode 7), "g3" the Loose EXP/LOG pairs (gap G3:
// unsuffixed mode 0, gfx1250 modes 0, 1; only the random-mode records reach them), "main" the rest.
// CLASS "ci" is the deterministic subset scripts/ci.sh runs: for the FP16 entries, every input
// 0..0xffff once in each exact mode (unsuffixed 1, 2, 7; gfx1250 7) under one flag combination,
// combos[(x * 40503) >> 12 & 15], so each combination covers 4096 inputs per mode; nothing for
// the FP32 entries.
// Usage: gen_scalar_pseudo ENTRY PART NPARTS CLASS > FILE   (gen_scalar_pseudo list: the entries)
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*fn_t)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t *);
enum { EXP, LOG, RCP, RSQ, SQRT };
static const struct entry {
  const char *name;
  fn_t fn;
  int op, half, gfx;
} entries[] = {
    {"rj_arith_v_s_exp_f32", rj_arith_v_s_exp_f32, EXP, 0, 0},
    {"rj_arith_v_s_exp_f16", rj_arith_v_s_exp_f16, EXP, 1, 0},
    {"rj_arith_v_s_log_f32", rj_arith_v_s_log_f32, LOG, 0, 0},
    {"rj_arith_v_s_log_f16", rj_arith_v_s_log_f16, LOG, 1, 0},
    {"rj_arith_v_s_rcp_f32", rj_arith_v_s_rcp_f32, RCP, 0, 0},
    {"rj_arith_v_s_rcp_f16", rj_arith_v_s_rcp_f16, RCP, 1, 0},
    {"rj_arith_v_s_rsq_f32", rj_arith_v_s_rsq_f32, RSQ, 0, 0},
    {"rj_arith_v_s_rsq_f16", rj_arith_v_s_rsq_f16, RSQ, 1, 0},
    {"rj_arith_v_s_sqrt_f32", rj_arith_v_s_sqrt_f32, SQRT, 0, 0},
    {"rj_arith_v_s_sqrt_f16", rj_arith_v_s_sqrt_f16, SQRT, 1, 0},
    {"rj_arith_v_s_exp_f32_gfx1250", rj_arith_v_s_exp_f32_gfx1250, EXP, 0, 1},
    {"rj_arith_v_s_exp_f16_gfx1250", rj_arith_v_s_exp_f16_gfx1250, EXP, 1, 1},
    {"rj_arith_v_s_log_f32_gfx1250", rj_arith_v_s_log_f32_gfx1250, LOG, 0, 1},
    {"rj_arith_v_s_log_f16_gfx1250", rj_arith_v_s_log_f16_gfx1250, LOG, 1, 1},
    {"rj_arith_v_s_rcp_f32_gfx1250", rj_arith_v_s_rcp_f32_gfx1250, RCP, 0, 1},
    {"rj_arith_v_s_rcp_f16_gfx1250", rj_arith_v_s_rcp_f16_gfx1250, RCP, 1, 1},
    {"rj_arith_v_s_rsq_f32_gfx1250", rj_arith_v_s_rsq_f32_gfx1250, RSQ, 0, 1},
    {"rj_arith_v_s_rsq_f16_gfx1250", rj_arith_v_s_rsq_f16_gfx1250, RSQ, 1, 1},
    {"rj_arith_v_s_sqrt_f32_gfx1250", rj_arith_v_s_sqrt_f32_gfx1250, SQRT, 0, 1},
    {"rj_arith_v_s_sqrt_f16_gfx1250", rj_arith_v_s_sqrt_f16_gfx1250, SQRT, 1, 1},
};
#define NENTRY (sizeof entries / sizeof entries[0])

// FLUSH_IN 0x100000, FLUSH_OUT 0x200000, FP16_OVFL 0x80000, ROUND_DOWN 0x2000000;
// NEG_A 0x1, ABS_A 0x8, OMOD 0x40/0x80/0xc0, CLAMP 0x100.
static const uint64_t combos[][2] = {
    {0, 0},          {0x100000, 0},      {0x200000, 0},      {0x80000, 0},
    {0x2000000, 0},  {0, 0x40},          {0, 0x80},          {0, 0xc0},
    {0, 0x100},      {0, 0x8},           {0, 0x1},           {0x380000, 0x40},
    {0x80000, 0x81}, {0x200000, 0xc8},   {0x100000, 0x141},  {0x300000, 0x1c0},
};
#define NCOMBO (sizeof combos / sizeof combos[0])

static const struct entry *E;
static uint64_t ekey;
static long counter, part, nparts;
static int want_class;

static uint64_t mix(uint64_t z) {  // splitmix64
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Random value k of the record about to be emitted.
static uint64_t rnd(uint64_t k) { return mix(ekey ^ ((uint64_t)counter << 4) ^ k); }

// Whether mode field m runs the exact models (unsuffixed 1, 2, 7; gfx1250 7).
static int exact_mode(unsigned m) { return E->gfx ? m == 7 : m == 1 || m == 2 || m == 7; }

// 1: a G2 pair (FP16 EXP/LOG exact model), 2: a G3 pair (Loose EXP/LOG), 0: otherwise.
static int classify(uint64_t flags) {
  unsigned m = (flags >> 16) & 7;
  if (E->op > LOG) return 0;
  if (E->gfx ? m == 0 || m == 1 : m == 0) return 2;
  return E->half && (E->gfx ? m == 7 : m == 1 || m == 2 || m == 7);
}

static void emit(uint64_t flags, uint64_t inst, uint32_t a) {
  long index = counter;
  uint32_t d0 = (uint32_t)rnd(15), d = d0;
  ++counter;
  if (index % nparts != part) return;
  if (want_class == 3 ? !exact_mode((flags >> 16) & 7) : classify(flags) != want_class) return;
  int rc = E->fn(flags, inst, &d, a, NULL);
  // In status-reporting modes record the null pointer explicitly on both sides.
  const char *status = ((flags >> 16) & 3) == 3 ? ",\"excp_flag_user\":null" : "";
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
         "\",\"in\":{\"d\":\"0x%" PRIx32 "\",\"a\":\"0x%" PRIx32 "\"%s},\"out\":{\"rc\":%d",
         E->name, flags, inst, d0, a, status, rc);
  if (rc == 0) printf(",\"d\":\"0x%" PRIx32 "\"%s", d, status);
  printf("},\"src\":{\"generator\":\"oracle/gen_scalar_pseudo.c\",\"seed\":1,\"index\":%ld}}\n",
         index);
}

static int modes_for(uint64_t *out) {
  int n = 0, loose = E->op >= RCP;
  if (!E->gfx) {
    if (loose) out[n++] = 0;
    out[n++] = 1;
    out[n++] = 2;
  } else if (loose) {
    out[n++] = 0;
    out[n++] = 1;
  }
  out[n++] = 7;
  return n;
}

static uint32_t list32[4096];
static int nlist32;
static void add32(uint32_t v) {
  list32[nlist32++] = v;
  list32[nlist32++] = v ^ 0x80000000u;
}
static void build_list32(void) {
  static const uint32_t mantissas[] = {0, 1, 0x400000, 0x7fffff, 0x2aaaab};
  for (uint32_t e = 0; e < 256; ++e)
    for (unsigned i = 0; i < 5; ++i) add32(e << 23 | mantissas[i]);
  static const uint32_t extra[] = {
      0x7fbfffff, 0x7fc00001, 0x7fd55555, 0x3f7fffff, 0x3f800001, 0x3f7c0000, 0x3f7bffff,
      0x3f7c0001, 0x3f83ffff, 0x3f840000, 0x3f840001, 0x3f7e0000, 0x3f7dffff, 0x3f810000,
      0x3f80ffff, 0x3f820000, 0x3f81ffff, 0x337fffff, 0x33800000, 0x33800001, 0x42ffffff,
      0x43000000, 0x43000001, 0x42fbffff, 0x42fc0000, 0x42fc0001, 0x42fe0000, 0x00800001,
      0x00000002, 0x007ffffe, 0x3e800000, 0x3dffffff, 0x41000000, 0x40400000, 0x3fc00000};
  for (unsigned i = 0; i < sizeof extra / sizeof extra[0]; ++i) add32(extra[i]);
}

// A random FP32 input for operation `op`.
static uint32_t random32(uint64_t r, uint64_t s) {
  uint32_t sign = (uint32_t)(s >> 63) << 31, man = (uint32_t)s & 0x7fffff;
  switch (r & 3) {
  case 0:
  case 1: return (uint32_t)(s >> 16);
  case 2: {
    uint32_t e;
    switch (E->op) {
    case EXP: e = 100 + (uint32_t)((s >> 32) % 36); break;
    case LOG:
      if ((s >> 40) & 1) return 0x3f780000u + (uint32_t)((s >> 23) % 0x100000);
      e = 110 + (uint32_t)((s >> 32) % 30);
      sign = 0;
      break;
    default: e = 1 + (uint32_t)((s >> 32) % 254);
    }
    return sign | e << 23 | man;
  }
  default: {
    static const uint32_t ext[] = {0, 255, 1, 254, 2, 253};
    return sign | ext[(s >> 32) % 6] << 23 | man;
  }
  }
}

static void misc(void) {
  for (int k = 0; k < 4096; ++k) {
    uint64_t r = rnd(2), s = rnd(3);
    uint32_t a = E->half ? (uint32_t)s : random32(s >> 40, s);
    unsigned c = (unsigned)((r >> 3) % NCOMBO);
    uint64_t flags = (r & 7) << 16 | combos[c][0], inst = combos[c][1];
    switch ((r >> 8) & 3) {
    case 0: break;
    case 1: {  // a bit outside NEG_A, ABS_A, OMOD and CLAMP
      static const unsigned allowed = 1u << 0 | 1u << 3 | 1u << 6 | 1u << 7 | 1u << 8;
      unsigned bit = (unsigned)((r >> 16) % 64);
      while (bit < 9 && (allowed >> bit & 1)) bit = (bit + 1) % 64;
      inst |= 1ULL << bit;
      break;
    }
    case 2: flags ^= 1ULL << (4 + (r >> 16) % 60); break;  // CPU level stays 0
    default: inst |= 1ULL << (32 + (r >> 16) % 32);
    }
    emit(flags, inst, a);
  }
}

static void run_half(void) {
  uint64_t modes[4];
  int n = modes_for(modes);
  for (int m = 0; m < n; ++m)
    for (unsigned c = 0; c < NCOMBO; ++c)
      for (uint32_t x = 0; x <= 0xffff; ++x) {
        if (want_class == 3 && c != ((x * 40503u) >> 12 & 15)) {
          ++counter;  // the record of the full set, not emitted
          continue;
        }
        emit(modes[m] << 16 | combos[c][0], combos[c][1], (uint32_t)rnd(1) << 16 | x);
      }
  if (want_class == 3) return;
  misc();
}

static void run_single(void) {
  uint64_t modes[4];
  int n = modes_for(modes);
  build_list32();
  for (int m = 0; m < n; ++m)
    for (unsigned c = 0; c < NCOMBO; ++c)
      for (int i = 0; i < nlist32; ++i) emit(modes[m] << 16 | combos[c][0], combos[c][1], list32[i]);
  for (long k = 0; k < (1L << 22); ++k) {
    uint64_t r = rnd(4);
    unsigned c = (unsigned)((r >> 8) % NCOMBO);
    emit(modes[(r >> 4) % n] << 16 | combos[c][0], combos[c][1], random32(r, rnd(5)));
  }
  misc();
  if (E->gfx) return;
  const uint64_t strict = 2ULL << 16;
  switch (E->op) {
  case RCP:
    for (uint32_t m = 0; m < (1u << 23); ++m) {
      uint64_t s = rnd(6);
      emit(strict, 0, (uint32_t)(s >> 63) << 31 | (1 + (uint32_t)(s % 254)) << 23 | m);
    }
    break;
  case RSQ:
  case SQRT:
    for (uint32_t i = 0; i < (1u << 24); ++i) {
      uint32_t parity = i >> 23, k = (uint32_t)(rnd(6) % 127);  // field 127 + parity + 2(k - 63)
      emit(strict, 0, (1 + parity + 2 * k) << 23 | (i & 0x7fffff));
    }
    break;
  case LOG:
    for (uint32_t b = 0x3f7c0000u; b < 0x3f840000u; ++b) emit(strict, 0, b);
    for (uint32_t e = 1; e < 255; ++e)
      for (uint32_t p = 0; p < 512; ++p) emit(strict, 0, e << 23 | p << 14 | ((uint32_t)rnd(6) & 0x3fff));
    break;
  default:
    for (uint32_t e = 100; e < 136; ++e)
      for (uint32_t p = 0; p < 4096; ++p)
        for (uint32_t sign = 0; sign < 2; ++sign)
          for (uint32_t low = 0; low < 2; ++low)
            emit(strict, 0, sign << 31 | e << 23 | p << 11 | (low ? (uint32_t)rnd(6) & 0x7ff : 0));
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "list")) {
    for (unsigned i = 0; i < NENTRY; ++i) puts(entries[i].name);
    return 0;
  }
  if (argc != 5) {
    fprintf(stderr, "usage: gen_scalar_pseudo ENTRY PART NPARTS main|g2|g3|ci\n");
    return 2;
  }
  for (unsigned i = 0; i < NENTRY; ++i)
    if (!strcmp(argv[1], entries[i].name)) E = &entries[i], ekey = mix(i + 1) << 8;
  part = atol(argv[2]);
  nparts = atol(argv[3]);
  want_class = !strcmp(argv[4], "main") ? 0
               : !strcmp(argv[4], "g2") ? 1
               : !strcmp(argv[4], "g3") ? 2
               : !strcmp(argv[4], "ci") ? 3
                                        : -1;
  if (!E || nparts < 1 || part < 0 || part >= nparts || want_class < 0) {
    fprintf(stderr, "gen_scalar_pseudo: bad arguments\n");
    return 2;
  }
  if (E->half)
    run_half();
  else if (want_class != 3)
    run_single();
  return 0;
}
