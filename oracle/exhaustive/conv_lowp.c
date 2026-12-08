// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for the low-precision conversions (the conversion-lowp unit) at CPU
// level 0, as JSONL in vector format v1 (docs/vector-format.md), per entry for
// scripts/run_exhaustive.sh or per group. Every call has full EXEC; the pre-call D and the
// unselected source bits are pseudo-random (std::minstd_rand high bits, seed 1 per run). Groups:
//   fp8      V_CVT_{F32,F16}_{FP8,BF8} (all policies): every code at every CVT_BYTE, with every
//            CLAMP (gfx1250 E5M3), HIGH_D and FP16_OVFL setting, modes 0, 1, 2, 3, 7
//   fp8pk    V_CVT_PK_{F32,F16}_{FP8,BF8}: every pair of codes, both HIGH_A halves, every
//            FP16_OVFL setting, modes 0, 1, 2, 3, 7
//   scaled   V_CVT_SCALEF32_{F32,F16}_{FP8,BF8}: every code x every scale exponent, both
//            FLUSH_OUTPUT settings, CVT_BYTE and HIGH_D cycling, modes 0, 1, 2, 3, 7
//   scaledpk V_CVT_SCALEF32_PK_{F32,F16,BF16}_{FP8,BF8,FP4}: every code in each element (every
//            FP4 pair) x every scale exponent, both FLUSH_OUTPUT settings and selectors; modes 0
//            and 2 complete, modes 1, 3, 7 on every 8th scale
//   wide     V_CVT_SCALEF32_PK32_* (gfx950) and V_CVT_SCALE_PK8/PK16_* (gfx1250) widening: every
//            code in each field x every scale exponent (byte), both FLUSH_OUTPUT/FP16_OVFL
//            settings; mode 0 complete, modes 1, 2, 3, 7 on every 8th scale
//   sr       stochastic packed narrowing (SCALEF32_SR_PK_FP4, SR_PK32 FP6/BF6, gfx1250
//            SR_PK8/PK16):
//            random seeds and sources near rounding boundaries, every scale exponent, random
//            FP16_OVFL and FLUSH_INPUT, modes 0, 1, 2, 3, 7 (the per-element seed advance)
//   narrow16 16-bit sources (beyond the 8-bit candidates): V_CVT_PK_{FP8,BF8}_F16 every value in
//            each half with every CLAMP/ABS/NEG/HIGH_D setting, modes 0, 1, 2, 3, 7;
//            V_CVT_SR_{FP8,BF8}_F16 every value with random seeds, HIGH_A, CVT_BYTE and CLAMP;
//            V_CVT_SCALEF32_PK_{FP8,BF8,FP4}_{F16,BF16} and _SR_{FP8,BF8}_{F16,BF16} every value
//            (in each element) x every scale exponent with both FLUSH_INPUT settings in mode 0,
//            random seeds, and modes 1, 2, 3, 7 on every 16th exponent (Wave32)
// Usage: conv_lowp list                 the covered entries, one per line
//        conv_lowp ENTRY                the records of one entry (as in its group)
//        conv_lowp GROUP [w32|w64|all] [SUBSTRING]   a group (entries whose name contains it)
// Build (one command, from the repository root, RJ and BUILD as for scripts/ci.sh):
//   gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include"
//     oracle/exhaustive/conv_lowp.c "$BUILD/lib/arith/src/librj_arith.a"
//     "$BUILD/lib/cpu/librj_cpu.a" -lm -o build/oracle/conv_lowp
// Replay every entry (none is expected to fail or be notTranslated):
//   scripts/run_exhaustive.sh --strict build/oracle/conv_lowp
// or a group: build/oracle/conv_lowp GROUP | lake exe rjtest -
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 1;
static uint32_t next32(void) {
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

typedef int (*Fn)(uint64_t flags, uint64_t exec, uint64_t inst, uint32_t **d, const uint32_t **a,
                  const uint32_t **b, const uint32_t **c);

#define W_DA(n, et)                                                                          \
  static int w_##n(uint64_t f, uint64_t e, uint64_t i, uint32_t **d, const uint32_t **a,     \
                   const uint32_t **b, const uint32_t **c) {                                 \
    (void)b, (void)c;                                                                        \
    return rj_arith_##n(f, (et)e, i, d, a);                                                  \
  }
#define W_DAB(n, et)                                                                         \
  static int w_##n(uint64_t f, uint64_t e, uint64_t i, uint32_t **d, const uint32_t **a,     \
                   const uint32_t **b, const uint32_t **c) {                                 \
    (void)c;                                                                                 \
    return rj_arith_##n(f, (et)e, i, d, a, b);                                               \
  }
#define W_DABC(n, et)                                                                        \
  static int w_##n(uint64_t f, uint64_t e, uint64_t i, uint32_t **d, const uint32_t **a,     \
                   const uint32_t **b, const uint32_t **c) {                                 \
    return rj_arith_##n(f, (et)e, i, d, a, b, c);                                            \
  }

// FP8/BF8 widening.
#define FP8_ALL(X, s)                                                                        \
  X(v_cvt_f32_fp8_w32##s, uint32_t) X(v_cvt_f32_fp8_w64##s, uint64_t)                        \
  X(v_cvt_f32_bf8_w32##s, uint32_t) X(v_cvt_f32_bf8_w64##s, uint64_t)                        \
  X(v_cvt_pk_f32_fp8_w32##s, uint32_t) X(v_cvt_pk_f32_fp8_w64##s, uint64_t)                  \
  X(v_cvt_pk_f32_bf8_w32##s, uint32_t) X(v_cvt_pk_f32_bf8_w64##s, uint64_t)
FP8_ALL(W_DA, )
FP8_ALL(W_DA, _gfx942)
FP8_ALL(W_DA, _gfx950)
FP8_ALL(W_DA, _gfx1250)
W_DA(v_cvt_f16_fp8_w32, uint32_t) W_DA(v_cvt_f16_fp8_w64, uint64_t)
W_DA(v_cvt_f16_bf8_w32, uint32_t) W_DA(v_cvt_f16_bf8_w64, uint64_t)
W_DA(v_cvt_pk_f16_fp8_w32, uint32_t) W_DA(v_cvt_pk_f16_fp8_w64, uint64_t)
W_DA(v_cvt_pk_f16_bf8_w32, uint32_t) W_DA(v_cvt_pk_f16_bf8_w64, uint64_t)

// Scaled widening (single and pair).
#define SW(X, n)                                                                                   \
  X(v_cvt_scalef32_##n##_w32_gfx950, uint32_t) X(v_cvt_scalef32_##n##_w64_gfx950, uint64_t)
SW(W_DAB, f32_fp8) SW(W_DAB, f32_bf8) SW(W_DAB, f16_fp8) SW(W_DAB, f16_bf8)
SW(W_DAB, pk_f32_fp8) SW(W_DAB, pk_f32_bf8) SW(W_DAB, pk_f32_fp4)
SW(W_DAB, pk_f16_fp8) SW(W_DAB, pk_f16_bf8) SW(W_DAB, pk_f16_fp4)
SW(W_DAB, pk_bf16_fp8) SW(W_DAB, pk_bf16_bf8) SW(W_DAB, pk_bf16_fp4)

// Wide widening.
SW(W_DAB, pk32_f32_fp6) SW(W_DAB, pk32_f16_fp6) SW(W_DAB, pk32_bf16_fp6)
SW(W_DAB, pk32_f32_bf6) SW(W_DAB, pk32_f16_bf6) SW(W_DAB, pk32_bf16_bf6)
#define G1250(X, n) X(v_cvt_scale_##n##_w32_gfx1250, uint32_t)
G1250(W_DAB, pk16_f32_fp6) G1250(W_DAB, pk16_f16_fp6) G1250(W_DAB, pk16_bf16_fp6)
G1250(W_DAB, pk16_f32_bf6) G1250(W_DAB, pk16_f16_bf6) G1250(W_DAB, pk16_bf16_bf6)
G1250(W_DAB, pk8_f32_fp4) G1250(W_DAB, pk8_f16_fp4) G1250(W_DAB, pk8_bf16_fp4)
G1250(W_DAB, pk8_f32_fp8) G1250(W_DAB, pk8_f16_fp8) G1250(W_DAB, pk8_bf16_fp8)
G1250(W_DAB, pk8_f32_bf8) G1250(W_DAB, pk8_f16_bf8) G1250(W_DAB, pk8_bf16_bf8)

// Stochastic packed narrowing.
SW(W_DABC, sr_pk_fp4_f32) SW(W_DABC, sr_pk_fp4_f16) SW(W_DABC, sr_pk_fp4_bf16)
SW(W_DABC, sr_pk32_fp6_f32) SW(W_DABC, sr_pk32_fp6_f16) SW(W_DABC, sr_pk32_fp6_bf16)
SW(W_DABC, sr_pk32_bf6_f32) SW(W_DABC, sr_pk32_bf6_f16) SW(W_DABC, sr_pk32_bf6_bf16)
#define S1250(X, n) X(v_cvt_scalef32_##n##_w32_gfx1250, uint32_t)
S1250(W_DABC, sr_pk16_fp6_f32) S1250(W_DABC, sr_pk16_fp6_f16) S1250(W_DABC, sr_pk16_fp6_bf16)
S1250(W_DABC, sr_pk16_bf6_f32) S1250(W_DABC, sr_pk16_bf6_f16) S1250(W_DABC, sr_pk16_bf6_bf16)
S1250(W_DABC, sr_pk8_fp4_f32) S1250(W_DABC, sr_pk8_fp4_f16) S1250(W_DABC, sr_pk8_fp4_bf16)
S1250(W_DABC, sr_pk8_fp8_f32) S1250(W_DABC, sr_pk8_fp8_f16) S1250(W_DABC, sr_pk8_fp8_bf16)
S1250(W_DABC, sr_pk8_bf8_f32) S1250(W_DABC, sr_pk8_bf8_f16) S1250(W_DABC, sr_pk8_bf8_bf16)

// Narrowing from 16-bit sources.
W_DA(v_cvt_pk_fp8_f16_w32, uint32_t) W_DA(v_cvt_pk_bf8_f16_w32, uint32_t)
W_DAB(v_cvt_sr_fp8_f16_w32, uint32_t) W_DAB(v_cvt_sr_bf8_f16_w32, uint32_t)
#define S950(X, n) X(v_cvt_scalef32_##n##_w32_gfx950, uint32_t)
S950(W_DAB, pk_fp8_f16) S950(W_DAB, pk_bf8_f16) S950(W_DAB, pk_fp4_f16)
S950(W_DAB, pk_fp8_bf16) S950(W_DAB, pk_bf8_bf16) S950(W_DAB, pk_fp4_bf16)
S950(W_DABC, sr_fp8_f16) S950(W_DABC, sr_bf8_f16)
S950(W_DABC, sr_fp8_bf16) S950(W_DABC, sr_bf8_bf16)

// One call: operand shapes, inputs and controls.
typedef struct {
  const char *entry;
  Fn fn;
  int lanes, rd, ra, rb, rc, mode_param;
  uint64_t flags, inst;
  uint32_t d[32][64], a[32][64], b[16][64], c[1][64];
} Call;

static long index_ = 0;
static const char *group_ = "", *filter_ = "", *entry_ = NULL;
static int list_ = 0, found_ = 0;

static void regs(const char *name, uint32_t (*v)[64], int r, int lanes, int last) {
  printf("\"%s\":[", name);
  for (int k = 0; k < r; ++k) {
    printf("[");
    for (int i = 0; i < lanes; ++i)
      printf("\"0x%" PRIx32 "\"%s", v[k][i], i == lanes - 1 ? "" : ",");
    printf("]%s", k == r - 1 ? "" : ",");
  }
  printf("]%s", last ? "" : ",");
}

// Run the call and print its record. D is randomized first.
static void call(Call *x) {
  static uint32_t d0[32][64];
  uint32_t *dp[32];
  const uint32_t *ap[32], *bp[16], *cp[1];
  for (int k = 0; k < x->rd; ++k) {
    for (int i = 0; i < x->lanes; ++i) d0[k][i] = x->d[k][i] = next32();
    dp[k] = x->d[k];
  }
  for (int k = 0; k < x->ra; ++k) ap[k] = x->a[k];
  for (int k = 0; k < x->rb; ++k) bp[k] = x->b[k];
  cp[0] = x->c[0];
  uint64_t exec = x->lanes == 32 ? UINT32_MAX : UINT64_MAX;
  int rc = x->fn(x->flags, exec, x->inst, dp, ap, bp, cp);
  printf("{\"v\":1,\"entry\":\"rj_arith_%s\",\"flags\":\"0x%" PRIx64 "\"", x->entry, x->flags);
  if (!x->mode_param) printf(",\"instruction_flags\":\"0x%" PRIx64 "\"", x->inst);
  printf(",\"exec\":\"0x%" PRIx64 "\",\"in\":{", exec);
  if (x->mode_param) printf("\"mode\":\"0x%" PRIx64 "\",", x->inst);
  regs("d", d0, x->rd, x->lanes, 0);
  regs("a", x->a, x->ra, x->lanes, x->rb == 0);
  if (x->rb) regs("b", x->b, x->rb, x->lanes, x->rc == 0);
  if (x->rc) regs("c", x->c, 1, x->lanes, 1);
  printf("},\"out\":{\"rc\":%d", rc);
  if (rc == 0) {
    printf(",");
    regs("d", x->d, x->rd, x->lanes, 1);
  }
  printf("},\"src\":{\"generator\":\"oracle/exhaustive/conv_lowp.c\",\"group\":\"%s\",\"seed\":1,"
         "\"index\":%ld}}\n",
         group_, index_++);
}

static const uint64_t kModes[] = {0, 1, 2, 3, 7};
static Call X;

// Select an entry; false when listing or when the entry or filter excludes it.
static int setup(const char *entry, Fn fn, int lanes, int rd, int ra, int rb, int rc) {
  if (list_) {
    printf("rj_arith_%s\n", entry);
    return 0;
  }
  if (entry_ ? strcmp(entry_ + strlen("rj_arith_"), entry) != 0 : !strstr(entry, filter_)) return 0;
  found_ = 1;
  X.mode_param = 0;
  X.entry = entry;
  X.fn = fn;
  X.lanes = lanes;
  X.rd = rd;
  X.ra = ra;
  X.rb = rb;
  X.rc = rc;
  return 1;
}

// Every 8-bit code at byte `sel` of A, `per` codes per call.
static void fp8(const char *entry, Fn fn, int lanes, int half, int clamp_policy) {
  if (!setup(entry, fn, lanes, 1, 1, 0, 0)) return;
  for (int m = 0; m < 5; ++m)
    for (int sel = 0; sel < 4; ++sel)
      for (int ctl = 0; ctl < 8; ++ctl) {
        int clamp = ctl & 1, high_d = (ctl >> 1) & 1, ovfl = ctl >> 2;
        if (clamp && !clamp_policy) continue;
        if ((high_d || ovfl) && !half) continue;
        for (int base = 0; base < 256; base += lanes) {
          for (int i = 0; i < lanes; ++i) {
            uint32_t v = (uint32_t)((base + i) & 255), r = next32();
            X.a[0][i] = (r & ~(0xffu << (8 * sel))) | (v << (8 * sel));
          }
          X.flags = (kModes[m] << 16) | (ovfl ? RJ_ARITH_FP16_OVFL : 0);
          X.inst = ((uint64_t)sel << 16) | (clamp ? RJ_ARITH_ALU_CLAMP : 0) |
                   (high_d ? RJ_ARITH_ALU_HIGH_D : 0);
          if (half)
            X.inst |= next32() & (RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A | RJ_ARITH_ALU_OMOD_MASK);
          call(&X);
        }
      }
}

// Every code in each byte of the selected half (low byte v, high byte 167v + 13).
static void fp8pk(const char *entry, Fn fn, int lanes, int rd, int half) {
  if (!setup(entry, fn, lanes, rd, 1, 0, 0)) return;
  for (int m = 0; m < 5; ++m)
    for (int high_a = 0; high_a < 2; ++high_a)
      for (int ovfl = 0; ovfl < (half ? 2 : 1); ++ovfl)
        for (int base = 0; base < 65536; base += lanes) {
          for (int i = 0; i < lanes; ++i) {
            uint32_t pair = (uint32_t)(base + i), r = next32();
            X.a[0][i] = high_a ? (pair << 16) | (r & 0xffff) : (r & 0xffff0000) | pair;
          }
          X.flags = (kModes[m] << 16) | (ovfl ? RJ_ARITH_FP16_OVFL : 0);
          X.inst = high_a ? RJ_ARITH_ALU_HIGH_A : 0;
          call(&X);
        }
}

// Every code x every scale exponent; CVT_BYTE and HIGH_D cycle per call.
static void scaled(const char *entry, Fn fn, int lanes, int half) {
  if (!setup(entry, fn, lanes, 1, 1, 1, 0)) return;
  int n = 0;
  for (int m = 0; m < 5; ++m)
    for (int flush = 0; flush < 2; ++flush)
      for (int base = 0; base < 65536; base += lanes, ++n) {
        int sel = n & 3, high_d = half && ((n >> 2) & 1);
        for (int i = 0; i < lanes; ++i) {
          uint32_t v = (uint32_t)(base + i) & 255, e = (uint32_t)(base + i) >> 8, r = next32();
          X.a[0][i] = (r & ~(0xffu << (8 * sel))) | (v << (8 * sel));
          X.b[0][i] = (next32() & 0x807fffffu) | (e << 23);
        }
        X.flags = (kModes[m] << 16) | (flush ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0) |
                  (next32() & 1 ? RJ_ARITH_FP16_OVFL : 0);
        X.inst = ((uint64_t)sel << 16) | (high_d ? RJ_ARITH_ALU_HIGH_D : 0);
        call(&X);
      }
}

// Pairs: every code in each element (every FP4 pair) x every scale exponent.
static void scaledpk(const char *entry, Fn fn, int lanes, int rd, int fp4) {
  if (!setup(entry, fn, lanes, rd, 1, 1, 0)) return;
  int n = 0;
  for (int m = 0; m < 5; ++m)
    for (int flush = 0; flush < 2; ++flush)
      for (int base = 0; base < 65536; base += lanes, ++n) {
        uint32_t e0 = (uint32_t)base >> 8;
        if (kModes[m] != 0 && kModes[m] != 2 && (e0 & 7) != 0) continue;
        int sel = fp4 ? n & 3 : 0, high_a = !fp4 && (n & 1);
        for (int i = 0; i < lanes; ++i) {
          uint32_t v = (uint32_t)(base + i) & 255, e = (uint32_t)(base + i) >> 8, r = next32();
          uint32_t field = fp4 ? v : v | (((v * 167 + 13) & 255) << 8);
          int shift = fp4 ? 8 * sel : 16 * high_a, width = fp4 ? 8 : 16;
          uint32_t mask = (uint32_t)((1ull << width) - 1) << shift;
          X.a[0][i] = (r & ~mask) | (field << shift);
          X.b[0][i] = (next32() & 0x807fffffu) | (e << 23);
        }
        X.flags = (kModes[m] << 16) | (flush ? RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS : 0);
        X.inst = fp4 ? (uint64_t)sel << 16 : (high_a ? RJ_ARITH_ALU_HIGH_A : 0);
        call(&X);
      }
}

// Wide widening: field i of lane k is (k + step * i) mod 2^bits, every scale exponent (gfx950:
// FP32 exponent; gfx1250: the CVT_BYTE-selected byte, cycling).
static void wide(const char *entry, Fn fn, int lanes, int rd, int ra, int bits, int byte_scale) {
  if (!setup(entry, fn, lanes, rd, ra, 1, 0)) return;
  int codes = 1 << bits, n = 0, fields = 32 * ra / bits;
  int step = bits == 8 ? 37 : bits == 6 ? 7 : 3;
  for (int m = 0; m < 5; ++m)
    for (int ctl = 0; ctl < 2; ++ctl)
      for (int base = 0; base < codes * 256; base += lanes, ++n) {
        uint32_t e0 = (uint32_t)(base / codes);
        if (kModes[m] != 0 && (e0 & 7) != 0) continue;
        int sel = byte_scale ? n & 3 : 0;
        for (int i = 0; i < lanes; ++i) {
          uint32_t k = (uint32_t)(base + i) % (uint32_t)codes;
          uint32_t e = (uint32_t)(base + i) / (uint32_t)codes;
          for (int w = 0; w < ra; ++w) X.a[w][i] = 0;
          for (int f = 0; f < fields; ++f) {
            uint64_t code = (k + (uint32_t)(step * f)) & (uint32_t)(codes - 1);
            int bit = f * bits;
            X.a[bit / 32][i] |= (uint32_t)(code << (bit % 32));
            if (bit % 32 + bits > 32) X.a[bit / 32 + 1][i] |= (uint32_t)(code >> (32 - bit % 32));
          }
          uint32_t r = next32();
          X.b[0][i] = byte_scale ? (r & ~(0xffu << (8 * sel))) | (e << (8 * sel))
                                 : (r & 0x807fffffu) | (e << 23);
        }
        uint64_t ctl_flag = byte_scale ? RJ_ARITH_FP16_OVFL : RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS;
        X.flags = (kModes[m] << 16) | (ctl ? ctl_flag : 0);
        X.inst = (uint64_t)sel << 16;
        call(&X);
      }
}

// A source value near a rounding boundary of a destination with `frac` fraction bits: a random
// exponent in [118, 136), the fraction's top `frac + 1` bits random and the rest random or
// all-ones/all-zeros; FP16/BF16 sources take the high half of that FP32 value (rounded down).
static uint32_t near_boundary(int src) {
  uint32_t r = next32(), exp = 118 + (r % 18), sign = (r >> 8) & 1;
  uint32_t frac = next32() & 0x7fffff;
  switch ((r >> 9) & 3) {
    case 0: frac |= 0x3fff; break;
    case 1: frac &= ~0x3fffu; break;
    default: break;
  }
  if ((r >> 11) % 64 == 0) exp = (r >> 17) % 4 == 0 ? 255 : 0;
  uint32_t f32 = (sign << 31) | (exp << 23) | frac;
  if (src == 0) return f32;
  if (src == 2) return f32 >> 16;  // BF16
  // FP16: rebias the exponent into FP16 range.
  uint32_t e16 = exp == 255 ? 31 : exp == 0 ? 0 : (exp - 112) & 31;
  return (sign << 15) | (e16 << 10) | (frac >> 13);
}

// Stochastic packed narrowing with random seeds; `src` 0 FP32, 1 FP16, 2 BF16.
static void sr(const char *entry, Fn fn, int lanes, int rd, int ra, int src, int calls) {
  if (!setup(entry, fn, lanes, rd, ra, 1, 1)) return;
  for (int m = 0; m < 5; ++m)
    for (int n = 0; n < calls; ++n) {
      for (int i = 0; i < lanes; ++i) {
        for (int w = 0; w < ra; ++w)
          X.a[w][i] = src == 0 ? near_boundary(0) : near_boundary(src) | (near_boundary(src) << 16);
        X.b[0][i] = next32();
        uint32_t e = (uint32_t)(n * 16 + (i % 16)) & 255;
        X.c[0][i] = (next32() & 0x807fffffu) | (e << 23);
      }
      X.flags = (kModes[m] << 16) | (next32() & 1 ? RJ_ARITH_FP16_OVFL : 0) |
                (next32() & 1 ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
      X.inst = strstr(entry, "sr_pk_fp4") ? (uint64_t)(next32() & 3) << 16 : 0;
      call(&X);
    }
}

// FP16 narrowing (mode parameter): every value in each half (packed: high half 40503v + 1).
static void narrow16(const char *entry, Fn fn, int stochastic, int clamp_policy) {
  if (!setup(entry, fn, 32, 1, 1, stochastic, 0)) return;
  X.mode_param = 1;
  for (int m = 0; m < 5; ++m)
    for (int ctl = 0; ctl < 16; ++ctl) {
      int clamp = ctl & 1, abs_a = (ctl >> 1) & 1, neg_a = (ctl >> 2) & 1, sel = ctl >> 3;
      if (clamp && !clamp_policy) continue;
      for (int base = 0; base < 65536; base += 32) {
        int byte = (base >> 5) & 3;
        for (int i = 0; i < 32; ++i) {
          uint32_t v = (uint32_t)(base + i), r = next32();
          if (stochastic)
            X.a[0][i] = sel ? (v << 16) | (r & 0xffff) : (r & 0xffff0000) | v;
          else
            X.a[0][i] = v | (((v * 40503u + 1) & 0xffff) << 16);
          X.b[0][i] = next32();
        }
        X.flags = (kModes[m] << 16) | (next32() & 1 ? RJ_ARITH_FP16_OVFL : 0);
        X.inst = (clamp ? RJ_ARITH_ALU_CLAMP : 0) | (abs_a ? RJ_ARITH_ALU_ABS_A : 0) |
                 (neg_a ? RJ_ARITH_ALU_NEG_A : 0);
        X.inst |= stochastic ? (sel ? RJ_ARITH_ALU_HIGH_A : 0) | ((uint64_t)byte << 16)
                             : (sel ? RJ_ARITH_ALU_HIGH_D : 0);
        call(&X);
      }
    }
}

// Scaled narrowing from FP16/BF16: every value (in each element) x every scale exponent.
static void scaled16(const char *entry, Fn fn, int stochastic, int fp4) {
  if (!setup(entry, fn, 32, 1, 1, 1, stochastic)) return;
  int n = 0;
  for (int m = 0; m < 5; ++m)
    for (int flush = 0; flush < 2; ++flush)
      for (uint32_t base = 0; base < 65536u * 256u; base += 32, ++n) {
        uint32_t e0 = base >> 16;
        if (kModes[m] != 0 && (e0 & 15) != 0) continue;
        int sel = n & 3, high_d = (n >> 2) & 1;
        for (int i = 0; i < 32; ++i) {
          uint32_t v = (base + (uint32_t)i) & 0xffff, e = (base + (uint32_t)i) >> 16;
          uint32_t scale = (next32() & 0x807fffffu) | (e << 23);
          X.a[0][i] = stochastic ? (next32() & 0xffff0000) | v
                                 : v | (((v * 40503u + 1) & 0xffff) << 16);
          if (stochastic) {
            X.b[0][i] = next32();
            X.c[0][i] = scale;
          } else {
            X.b[0][i] = scale;
          }
        }
        X.flags = (kModes[m] << 16) | (flush ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0) |
                  (next32() & 1 ? RJ_ARITH_FP16_OVFL : 0);
        X.inst = stochastic || fp4 ? (uint64_t)sel << 16 : (high_d ? RJ_ARITH_ALU_HIGH_D : 0);
        call(&X);
      }
}

#define FN(n) #n, w_##n

// Run (or list) the entries of group `g` with the selected wave sizes; false for an unknown group.
static int run_group(const char *g, int w32, int w64) {
  group_ = g;
#define L(n32, n64, ...)                    \
  do {                                      \
    if (w32) n32;                           \
    if (w64) n64;                           \
  } while (0)
  if (!strcmp(g, "fp8")) {
#define F8(s, cp)                                                                              \
  L(fp8(FN(v_cvt_f32_fp8_w32##s), 32, 0, cp), fp8(FN(v_cvt_f32_fp8_w64##s), 64, 0, cp));        \
  L(fp8(FN(v_cvt_f32_bf8_w32##s), 32, 0, 0), fp8(FN(v_cvt_f32_bf8_w64##s), 64, 0, 0))
    F8(, 0);
    F8(_gfx942, 0);
    F8(_gfx950, 0);
    F8(_gfx1250, 1);
    L(fp8(FN(v_cvt_f16_fp8_w32), 32, 1, 1), fp8(FN(v_cvt_f16_fp8_w64), 64, 1, 1));
    L(fp8(FN(v_cvt_f16_bf8_w32), 32, 1, 0), fp8(FN(v_cvt_f16_bf8_w64), 64, 1, 0));
  } else if (!strcmp(g, "fp8pk")) {
#define P8(s)                                                                                      \
  L(fp8pk(FN(v_cvt_pk_f32_fp8_w32##s), 32, 2, 0), fp8pk(FN(v_cvt_pk_f32_fp8_w64##s), 64, 2, 0)); \
  L(fp8pk(FN(v_cvt_pk_f32_bf8_w32##s), 32, 2, 0), fp8pk(FN(v_cvt_pk_f32_bf8_w64##s), 64, 2, 0))
    P8();
    P8(_gfx942);
    P8(_gfx950);
    P8(_gfx1250);
    L(fp8pk(FN(v_cvt_pk_f16_fp8_w32), 32, 1, 1), fp8pk(FN(v_cvt_pk_f16_fp8_w64), 64, 1, 1));
    L(fp8pk(FN(v_cvt_pk_f16_bf8_w32), 32, 1, 1), fp8pk(FN(v_cvt_pk_f16_bf8_w64), 64, 1, 1));
  } else if (!strcmp(g, "scaled")) {
#define SC(n, h) \
  L(scaled(FN(v_cvt_scalef32_##n##_w32_gfx950), 32, h),                                            \
    scaled(FN(v_cvt_scalef32_##n##_w64_gfx950), 64, h))
    SC(f32_fp8, 0);
    SC(f32_bf8, 0);
    SC(f16_fp8, 1);
    SC(f16_bf8, 1);
  } else if (!strcmp(g, "scaledpk")) {
#define SP(n, rd, f4)                                                  \
  L(scaledpk(FN(v_cvt_scalef32_##n##_w32_gfx950), 32, rd, f4),         \
    scaledpk(FN(v_cvt_scalef32_##n##_w64_gfx950), 64, rd, f4))
    SP(pk_f32_fp8, 2, 0);
    SP(pk_f32_bf8, 2, 0);
    SP(pk_f32_fp4, 2, 1);
    SP(pk_f16_fp8, 1, 0);
    SP(pk_f16_bf8, 1, 0);
    SP(pk_f16_fp4, 1, 1);
    SP(pk_bf16_fp8, 1, 0);
    SP(pk_bf16_bf8, 1, 0);
    SP(pk_bf16_fp4, 1, 1);
  } else if (!strcmp(g, "wide")) {
#define WD(n, rd)                                                         \
  L(wide(FN(v_cvt_scalef32_##n##_w32_gfx950), 32, rd, 6, 6, 0),          \
    wide(FN(v_cvt_scalef32_##n##_w64_gfx950), 64, rd, 6, 6, 0))
    WD(pk32_f32_fp6, 32);
    WD(pk32_f16_fp6, 16);
    WD(pk32_bf16_fp6, 16);
    WD(pk32_f32_bf6, 32);
    WD(pk32_f16_bf6, 16);
    WD(pk32_bf16_bf6, 16);
    if (w32) {
      wide(FN(v_cvt_scale_pk16_f32_fp6_w32_gfx1250), 32, 16, 3, 6, 1);
      wide(FN(v_cvt_scale_pk16_f16_fp6_w32_gfx1250), 32, 8, 3, 6, 1);
      wide(FN(v_cvt_scale_pk16_bf16_fp6_w32_gfx1250), 32, 8, 3, 6, 1);
      wide(FN(v_cvt_scale_pk16_f32_bf6_w32_gfx1250), 32, 16, 3, 6, 1);
      wide(FN(v_cvt_scale_pk16_f16_bf6_w32_gfx1250), 32, 8, 3, 6, 1);
      wide(FN(v_cvt_scale_pk16_bf16_bf6_w32_gfx1250), 32, 8, 3, 6, 1);
      wide(FN(v_cvt_scale_pk8_f32_fp4_w32_gfx1250), 32, 8, 1, 4, 1);
      wide(FN(v_cvt_scale_pk8_f16_fp4_w32_gfx1250), 32, 4, 1, 4, 1);
      wide(FN(v_cvt_scale_pk8_bf16_fp4_w32_gfx1250), 32, 4, 1, 4, 1);
      wide(FN(v_cvt_scale_pk8_f32_fp8_w32_gfx1250), 32, 8, 2, 8, 1);
      wide(FN(v_cvt_scale_pk8_f16_fp8_w32_gfx1250), 32, 4, 2, 8, 1);
      wide(FN(v_cvt_scale_pk8_bf16_fp8_w32_gfx1250), 32, 4, 2, 8, 1);
      wide(FN(v_cvt_scale_pk8_f32_bf8_w32_gfx1250), 32, 8, 2, 8, 1);
      wide(FN(v_cvt_scale_pk8_f16_bf8_w32_gfx1250), 32, 4, 2, 8, 1);
      wide(FN(v_cvt_scale_pk8_bf16_bf8_w32_gfx1250), 32, 4, 2, 8, 1);
    }
  } else if (!strcmp(g, "sr")) {
#define SR2(n, rd, ra, src)                                                   \
  L(sr(FN(v_cvt_scalef32_##n##_w32_gfx950), 32, rd, ra, src, 32),            \
    sr(FN(v_cvt_scalef32_##n##_w64_gfx950), 64, rd, ra, src, 16))
    SR2(sr_pk_fp4_f32, 1, 2, 0);
    SR2(sr_pk_fp4_f16, 1, 1, 1);
    SR2(sr_pk_fp4_bf16, 1, 1, 2);
    SR2(sr_pk32_fp6_f32, 6, 32, 0);
    SR2(sr_pk32_fp6_f16, 6, 16, 1);
    SR2(sr_pk32_fp6_bf16, 6, 16, 2);
    SR2(sr_pk32_bf6_f32, 6, 32, 0);
    SR2(sr_pk32_bf6_f16, 6, 16, 1);
    SR2(sr_pk32_bf6_bf16, 6, 16, 2);
    if (w32) {
#define SR1(n, rd, ra, src) sr(FN(v_cvt_scalef32_##n##_w32_gfx1250), 32, rd, ra, src, 32)
      SR1(sr_pk16_fp6_f32, 3, 16, 0);
      SR1(sr_pk16_fp6_f16, 3, 8, 1);
      SR1(sr_pk16_fp6_bf16, 3, 8, 2);
      SR1(sr_pk16_bf6_f32, 3, 16, 0);
      SR1(sr_pk16_bf6_f16, 3, 8, 1);
      SR1(sr_pk16_bf6_bf16, 3, 8, 2);
      SR1(sr_pk8_fp4_f32, 1, 8, 0);
      SR1(sr_pk8_fp4_f16, 1, 4, 1);
      SR1(sr_pk8_fp4_bf16, 1, 4, 2);
      SR1(sr_pk8_fp8_f32, 2, 8, 0);
      SR1(sr_pk8_fp8_f16, 2, 4, 1);
      SR1(sr_pk8_fp8_bf16, 2, 4, 2);
      SR1(sr_pk8_bf8_f32, 2, 8, 0);
      SR1(sr_pk8_bf8_f16, 2, 4, 1);
      SR1(sr_pk8_bf8_bf16, 2, 4, 2);
    }
  } else if (!strcmp(g, "narrow16")) {
    narrow16(FN(v_cvt_pk_fp8_f16_w32), 0, 1);
    narrow16(FN(v_cvt_pk_bf8_f16_w32), 0, 0);
    narrow16(FN(v_cvt_sr_fp8_f16_w32), 1, 1);
    narrow16(FN(v_cvt_sr_bf8_f16_w32), 1, 0);
    scaled16(FN(v_cvt_scalef32_pk_fp8_f16_w32_gfx950), 0, 0);
    scaled16(FN(v_cvt_scalef32_pk_bf8_f16_w32_gfx950), 0, 0);
    scaled16(FN(v_cvt_scalef32_pk_fp4_f16_w32_gfx950), 0, 1);
    scaled16(FN(v_cvt_scalef32_pk_fp8_bf16_w32_gfx950), 0, 0);
    scaled16(FN(v_cvt_scalef32_pk_bf8_bf16_w32_gfx950), 0, 0);
    scaled16(FN(v_cvt_scalef32_pk_fp4_bf16_w32_gfx950), 0, 1);
    scaled16(FN(v_cvt_scalef32_sr_fp8_f16_w32_gfx950), 1, 0);
    scaled16(FN(v_cvt_scalef32_sr_bf8_f16_w32_gfx950), 1, 0);
    scaled16(FN(v_cvt_scalef32_sr_fp8_bf16_w32_gfx950), 1, 0);
    scaled16(FN(v_cvt_scalef32_sr_bf8_bf16_w32_gfx950), 1, 0);
  } else {
    return 0;
  }
  return 1;
}

static const char *const kGroups[] = {"fp8", "fp8pk", "scaled", "scaledpk", "wide", "sr",
                                      "narrow16"};

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: conv_lowp list | ENTRY | fp8|fp8pk|scaled|scaledpk|wide|sr|narrow16 "
                    "[w32|w64|all] [SUBSTRING]\n");
    return 2;
  }
  const char *g = argv[1];
  if (!strcmp(g, "list") || !strncmp(g, "rj_arith_", strlen("rj_arith_"))) {
    list_ = !strcmp(g, "list");
    entry_ = list_ ? NULL : g;
    for (size_t k = 0; k < sizeof kGroups / sizeof kGroups[0]; ++k) run_group(kGroups[k], 1, 1);
    if (!list_ && !found_) {
      fprintf(stderr, "conv_lowp: unknown entry '%s'\n", g);
      return 2;
    }
    return 0;
  }
  const char *which = argc > 2 ? argv[2] : "all";
  if (argc > 3) filter_ = argv[3];
  if (!run_group(g, strcmp(which, "w64") != 0, strcmp(which, "w32") != 0)) {
    fprintf(stderr, "conv_lowp: unknown group '%s'\n", g);
    return 2;
  }
  return 0;
}
