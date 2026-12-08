// SPDX-License-Identifier: MIT
// Corner vectors for scalar FP entries of src/scalar/{scalar_convert,scalar_round,scalar_fp,
// scalar_fma}.cpp, at CPU level 0, as JSONL in vector format v1 (docs/vector-format.md):
// - the gfx1150 conversions (rj_arith_s_cvt_*_gfx1150): integer -> FP32 rounding ties and their
//   neighbours at every exponent from 2^24 to 2^31, FP32 -> integer range edges, FP32 -> FP16
//   overflow, subnormal and smallest-normal boundaries, FP16 -> FP32 specials (the other half
//   random), the packed form on pairs of the FP32 -> FP16 inputs;
// - the gfx1150 integral rounding (rj_arith_s_{ceil,floor,trunc,rndne}_f{16,32}_gfx1150): six
//   mantissas (zero, one ULP, the half, the half plus and minus one ULP, all ones) of the
//   exponents around one, around the last fractional binade, the subnormals and the specials;
// - MUL and FMA near the output-flush threshold (rj_arith_s_mul_f{16,32}, rj_arith_s_fmac_f{16,32},
//   rj_arith_s_fmaak_f32, rj_arith_s_fmamk_f32; unsuffixed, _gfx1150 and _gfx1250): exact products
//   (and sums with a zero, subnormal or normal addend) of every value from 4 units below the
//   smallest normal 2^-126 (2^-14) to 3 above, a unit being a quarter subnormal ULP (the
//   threshold is one unit below), and from 6 below to 2 above in sixteenths of a subnormal ULP,
//   split into two representable factors (both orders for MUL); and for random multiplicands
//   the three operands around the threshold crossing; each also with the operands negated;
// each under semantics modes 0, 1, 2, 3, 7 and every combination of the controls that entry
// accepts among the rounding mode, FLUSH_INPUT/OUTPUT_DENORMALS, IEEE mode and FP16_OVFL. Records
// are complete (every operand holds the storage the call was given); FP16 words carry a random
// upper half. Generation is deterministic.
// Usage: gen_scalar_fp_corners > FILE
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef int (*f1_t)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t *);
typedef int (*f2_t)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t *);
typedef int (*f3_t)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t *);

struct entry {
  const char *name;
  f1_t f1;
  f2_t f2;
  f3_t f3;
  const char *names[3];
  const char *status;
  uint64_t controls; // the guest controls swept (all subsets)
  int accumulate;    // d is the FMA addend
};

#define ROUND RJ_ARITH_FP_ROUND_MASK
#define FI RJ_ARITH_FP_FLUSH_INPUT_DENORMALS
#define FO RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS
#define IEEE RJ_ARITH_FP_IEEE_MODE
#define OVFL RJ_ARITH_FP16_OVFL

#define E1(n, c)                                                                                   \
  {"rj_arith_" #n, .f1 = rj_arith_##n, .names = {"a"}, .status = "fp_status", .controls = (c)}
#define E2(n, st, c)                                                                               \
  {"rj_arith_" #n, .f2 = rj_arith_##n, .names = {"a", "b"}, .status = st, .controls = (c)}
#define EF(n, st, c)                                                                               \
  {"rj_arith_" #n, .f2 = rj_arith_##n, .names = {"a", "b"}, .status = st, .controls = (c),         \
   .accumulate = 1}
#define E3(n, y, z, st, c)                                                                         \
  {"rj_arith_" #n, .f3 = rj_arith_##n, .names = {"a", y, z}, .status = st, .controls = (c)}

static long index_;
static uint64_t mix(uint64_t z) { // splitmix64
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
static uint64_t seq;
static uint64_t rnd(void) { return mix(++seq); }

static void call(const struct entry *e, uint64_t flags, uint32_t d0, const uint32_t *op) {
  uint32_t st0 = index_ % 4 == 3 ? 0x80000000u : 0, st = st0, d = d0;
  int rc = e->f1   ? e->f1(flags, 0, &d, op[0], &st)
           : e->f2 ? e->f2(flags, 0, &d, op[0], op[1], &st)
                   : e->f3(flags, 0, &d, op[0], op[1], op[2], &st);
  int n = e->f1 ? 1 : e->f2 ? 2 : 3;
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x0\","
         "\"in\":{\"d\":\"0x%" PRIx32 "\"",
         e->name, flags, d0);
  for (int i = 0; i < n; ++i)
    printf(",\"%s\":\"0x%" PRIx32 "\"", e->names[i], op[i]);
  printf(",\"%s\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d", e->status, st0, rc);
  if (rc == 0)
    printf(",\"d\":\"0x%" PRIx32 "\",\"%s\":\"0x%" PRIx32 "\"", d, e->status, st);
  printf("},\"src\":{\"generator\":\"oracle/gen_scalar_fp_corners.c\",\"seed\":1,\"index\":%ld}}\n",
         index_++);
}

// Every semantics mode 0, 1, 2, 3, 7 and every subset of the entry's controls.
static void sweep(const struct entry *e, uint32_t d0, const uint32_t *op) {
  static const uint64_t modes[] = {0, 1, 2, 3, 7};
  for (unsigned m = 0; m < 5; ++m)
    for (uint64_t sub = e->controls;; sub = (sub - 1) & e->controls) {
      call(e, modes[m] << 16 | sub, d0, op);
      if (!sub)
        break;
    }
}

static uint32_t hi16(void) { return (uint32_t)rnd() & 0xffff0000u; }

// ---- Conversions and integral rounding (gfx1150) ----

static uint32_t list[1024];
static int nlist;
static void add(uint32_t v) { list[nlist++] = v; }
static void add_pm(uint32_t v, uint32_t sign) { add(v), add(v ^ sign); }

static void conversions(void) {
  static const struct entry to_float[] = {E1(s_cvt_f32_i32_gfx1150, ROUND | FO),
                                          E1(s_cvt_f32_u32_gfx1150, ROUND | FO)};
  nlist = 0;
  static const uint32_t ints[] = {0,          1,          2,          3,          0x7fffffff,
                                  0x80000000, 0x80000001, 0xfffffffe, 0xffffffff, 0x00ffffff,
                                  0x01000000, 0x01000001, 0x01000003};
  for (unsigned i = 0; i < sizeof ints / 4; ++i)
    add(ints[i]);
  for (int k = 24; k < 32; ++k) {
    uint32_t p = 1u << k, h = 1u << (k - 24); // half an FP32 ULP at 2^k
    static const int js[] = {-2, -1, 1, 2, 3};
    for (unsigned j = 0; j < 5; ++j)
      add(p + (uint32_t)js[j] * h);
    add(p - 1);
    if (h > 1)
      add(p + h - 1), add(p + h + 1), add(p + 3 * h - 1), add(p + 3 * h + 1);
  }
  for (int i = 0, n = nlist; i < n; ++i)
    add(0u - list[i]);
  for (unsigned e = 0; e < 2; ++e)
    for (int i = 0; i < nlist; ++i)
      sweep(&to_float[e], (uint32_t)rnd(), &list[i]);

  static const struct entry to_int[] = {E1(s_cvt_i32_f32_gfx1150, FI | IEEE),
                                        E1(s_cvt_u32_f32_gfx1150, FI | IEEE)};
  static const uint32_t f2i[] = {0,          0x00000001, 0x007fffff, 0x3effffff, 0x3f000000,
                                 0x3f000001, 0x3f7fffff, 0x3f800000, 0x3fc00000, 0x40200000,
                                 0x4b000000, 0x4b7fffff, 0x4effffff, 0x4f000000, 0x4f000001,
                                 0x4f7fffff, 0x4f800000, 0x4f800001, 0x7f7fffff, 0x7f800000,
                                 0x7f800001, 0x7fbfffff, 0x7fc00000, 0x7fffffff};
  nlist = 0;
  for (unsigned i = 0; i < sizeof f2i / 4; ++i)
    add_pm(f2i[i], 0x80000000u);
  for (unsigned e = 0; e < 2; ++e)
    for (int i = 0; i < nlist; ++i)
      sweep(&to_int[e], (uint32_t)rnd(), &list[i]);

  static const struct entry to_half = E1(s_cvt_f16_f32_gfx1150, ROUND | FI | FO | OVFL);
  static const struct entry packed =
      E2(s_cvt_pk_rtz_f16_f32_gfx1150, "fp_status", FI | FO | OVFL | IEEE);
  static const uint32_t f2h[] = {
      0,          1,          0x007fffff, 0x00800000, 0x33000000, 0x33000001, 0x337fffff,
      0x33800000, 0x33800001, 0x33a00000, 0x33c00000, 0x33e00000, 0x38000000, 0x387fc000,
      0x387fdfff, 0x387fe000, 0x387fe001, 0x387fefff, 0x387ff000, 0x387ff001, 0x387fffff,
      0x38800000, 0x38801000, 0x38803000, 0x3f800000, 0x3f801000, 0x3f801001, 0x3f802fff,
      0x3f803000, 0x477fe000, 0x477fefff, 0x477ff000, 0x477ff001, 0x477fffff, 0x47800000,
      0x7f7fffff, 0x7f800000, 0x7f800001, 0x7f802000, 0x7fa00000, 0x7fc00000, 0x7fc01000,
      0x7fffffff};
  nlist = 0;
  for (unsigned i = 0; i < sizeof f2h / 4; ++i)
    add_pm(f2h[i], 0x80000000u);
  for (int i = 0; i < nlist; ++i)
    sweep(&to_half, (uint32_t)rnd(), &list[i]);
  for (int i = 0; i < nlist; ++i) {
    uint32_t op[2] = {list[i], list[(i * 7 + 3) % nlist]};
    sweep(&packed, (uint32_t)rnd(), op);
  }

  static const struct entry from_half[] = {E1(s_cvt_f32_f16_gfx1150, FI | FO | IEEE),
                                           E1(s_cvt_hi_f32_f16_gfx1150, FI | FO | IEEE)};
  static const uint16_t h2f[] = {0,      1,      0x0200, 0x03ff, 0x0400, 0x0401, 0x3c00,
                                 0x7bff, 0x7c00, 0x7c01, 0x7d00, 0x7dff, 0x7e00, 0x7fff};
  for (unsigned e = 0; e < 2; ++e)
    for (unsigned i = 0; i < sizeof h2f / 2; ++i)
      for (uint32_t sign = 0; sign < 2; ++sign) {
        uint32_t w = h2f[i] | sign << 15;
        uint32_t a = e ? w << 16 | (hi16() >> 16) : w | hi16();
        sweep(&from_half[e], (uint32_t)rnd(), &a);
      }
}

static void rounding(void) {
  static const struct entry f32[] = {
      E1(s_ceil_f32_gfx1150, FI | FO | IEEE), E1(s_floor_f32_gfx1150, FI | FO | IEEE),
      E1(s_trunc_f32_gfx1150, FI | FO | IEEE), E1(s_rndne_f32_gfx1150, FI | FO | IEEE)};
  static const struct entry f16[] = {
      E1(s_ceil_f16_gfx1150, FI | FO | IEEE), E1(s_floor_f16_gfx1150, FI | FO | IEEE),
      E1(s_trunc_f16_gfx1150, FI | FO | IEEE), E1(s_rndne_f16_gfx1150, FI | FO | IEEE)};
  static const uint32_t e32[] = {0, 1, 125, 126, 127, 128, 129, 140, 148, 149, 150, 151, 254, 255};
  static const uint32_t m32[] = {0, 1, 0x3fffff, 0x400000, 0x400001, 0x7fffff};
  static const uint32_t e16[] = {0, 1, 13, 14, 15, 16, 17, 20, 23, 24, 25, 26, 30, 31};
  static const uint32_t m16[] = {0, 1, 0x1ff, 0x200, 0x201, 0x3ff};
  for (unsigned half = 0; half < 2; ++half)
    for (unsigned e = 0; e < 14; ++e)
      for (unsigned m = 0; m < 6; ++m)
        for (uint32_t sign = 0; sign < 2; ++sign) {
          uint32_t a =
              half ? (sign << 15 | e16[e] << 10 | m16[m]) : (sign << 31 | e32[e] << 23 | m32[m]);
          for (unsigned op = 0; op < 4; ++op) {
            uint32_t w = half ? a | hi16() : a;
            sweep(half ? &f16[op] : &f32[op], (uint32_t)rnd(), &w);
          }
        }
}

// ---- MUL and FMA near the flush threshold ----

// The encoding of p * 2^e (p > 0) in FP32 (half = 0) or FP16, or 0xffffffff when not exact.
static uint32_t encode(int half, uint64_t p, int e) {
  int man = half ? 10 : 23, bias = half ? 15 : 127, emin = 1 - bias;
  while (p && !(p & 1))
    p >>= 1, ++e;
  if (!p)
    return 0;
  int len = 64 - __builtin_clzll(p), top = e + len - 1; // p * 2^e = 1.f * 2^top
  if (len > man + 1 || top > bias)
    return 0xffffffffu;
  if (top >= emin)
    return (uint32_t)(top + bias) << man | (uint32_t)((p << (man + 1 - len)) & ((1u << man) - 1));
  int shift = e - (emin - man); // subnormal: p * 2^(e - (emin - man)) units
  return shift < 0 ? 0xffffffffu : (uint32_t)(p << shift);
}

// The value of a finite encoding as a double (exact).
static double value(int half, uint32_t bits) {
  if (!half) {
    float f;
    memcpy(&f, &bits, 4);
    return f;
  }
  int ex = (bits >> 10) & 31;
  double m = bits & 0x3ff;
  double v = ex ? ldexp(m + 1024, ex - 25) : ldexp(m, -24);
  return bits & 0x8000 ? -v : v;
}

static const struct entry muls[] = {
    E2(s_mul_f32, "excp_flag_user", ROUND | FI | FO),
    E2(s_mul_f32_gfx1150, "fp_status", ROUND | FI | FO | IEEE),
    E2(s_mul_f32_gfx1250, "excp_flag_user", FI | FO),
    E2(s_mul_f16, "excp_flag_user", ROUND | FI | FO),
    E2(s_mul_f16_gfx1150, "fp_status", ROUND | FI | FO | IEEE),
    E2(s_mul_f16_gfx1250, "excp_flag_user", FI | FO),
};
static const struct entry fmas[] = {
    EF(s_fmac_f32, "excp_flag_user", ROUND | FI | FO),
    EF(s_fmac_f32_gfx1150, "fp_status", ROUND | FI | FO | IEEE),
    EF(s_fmac_f32_gfx1250, "excp_flag_user", ROUND | FI | FO),
    E3(s_fmaak_f32, "b", "literal", "excp_flag_user", ROUND | FI | FO),
    E3(s_fmaak_f32_gfx1150, "b", "c", "fp_status", ROUND | FI | FO | IEEE),
    E3(s_fmaak_f32_gfx1250, "b", "c", "excp_flag_user", ROUND | FI | FO),
    E3(s_fmamk_f32, "literal", "c", "excp_flag_user", ROUND | FI | FO),
    E3(s_fmamk_f32_gfx1150, "b", "c", "fp_status", ROUND | FI | FO | IEEE),
    E3(s_fmamk_f32_gfx1250, "b", "c", "excp_flag_user", ROUND | FI | FO),
    EF(s_fmac_f16, "excp_flag_user", ROUND | FI | FO),
    EF(s_fmac_f16_gfx1150, "fp_status", ROUND | FI | FO | IEEE),
    EF(s_fmac_f16_gfx1250, "excp_flag_user", FI | FO),
};

// x * y + z for every FMA entry of the format (x * y alone for MUL when z is none).
static void emit3(int half, uint32_t x, uint32_t y, uint32_t z, int mul) {
  uint32_t sign = half ? 0x8000u : 0x80000000u;
  for (uint32_t neg = 0; neg < 2; ++neg) { // the operands and the result negated
    uint32_t a = x ^ (neg ? sign : 0), c = z ^ (neg ? sign : 0);
    if (mul) {
      for (unsigned i = half * 3; i < half * 3 + 3; ++i) {
        uint32_t op[2] = {a | (half ? hi16() : 0), y | (half ? hi16() : 0)};
        sweep(&muls[i], (uint32_t)rnd(), op);
      }
      continue;
    }
    for (unsigned i = half ? 9 : 0; i < (half ? 12u : 9u); ++i) {
      const struct entry *e = &fmas[i];
      uint32_t h = half ? hi16() : 0;
      if (e->accumulate) {
        uint32_t op[2] = {a | h, y | h};
        sweep(e, c | h, op);
      } else {
        uint32_t op[3] = {a, y, c};
        sweep(e, (uint32_t)rnd(), op);
      }
    }
  }
}

// Factor n = p * q with p, q < 2^bits, p as close to sqrt(n) as possible; 0 when impossible.
static int split(uint64_t n, int bits, uint64_t *p, uint64_t *q) {
  for (uint64_t d = (uint64_t)sqrt((double)n); d >= 1; --d)
    if (n % d == 0 && d < (1ull << bits) && n / d < (1ull << bits)) {
      *p = d, *q = n / d;
      return 1;
    }
  return 0;
}

static void threshold(int half) {
  // In units of 2^s (s = -151 for FP32, -26 for FP16) the smallest normal is 2^top and the
  // threshold 2^top - 1; the fine pass counts units of 2^(s - 2).
  int s = half ? -26 : -151, top = half ? 12 : 25, bits = half ? 11 : 24;
  uint32_t sign = half ? 0x8000u : 0x80000000u;
  static const int lead_f32[] = {-60, -1, 6}, lead_f16[] = {-3, 0, 4}; // exponents of x
  const int *lead = half ? lead_f16 : lead_f32;
  for (int fine = 0; fine < 2; ++fine) {
    int sc = s - 2 * fine;
    int64_t base = (int64_t)1 << (top + 2 * fine), ulp = 4 << (2 * fine); // subnormal ULP
    for (int64_t k = -4 - 2 * fine; k <= 3 - fine; ++k) {
      int64_t target = base + k; // the exact product or sum
      // Addend -2: none (MUL); -1: -0; 0: +0; 1..4: subnormal; 5: -1.5 times the smallest normal.
      static const int cs[] = {1, -1, 2, -3};
      for (int ai = -2; ai < 6; ++ai) {
        int mul = ai == -2;
        int64_t c = ai <= 0 ? 0 : ai < 5 ? cs[ai - 1] * ulp : -3 * base / 2;
        uint32_t z = ai == -1 ? sign : c == 0 ? 0 : encode(half, (uint64_t)(c < 0 ? -c : c), sc);
        if (z == 0xffffffffu)
          continue;
        if (c < 0)
          z |= sign;
        uint64_t p, q;
        if (!split((uint64_t)(target - c), bits, &p, &q))
          continue;
        for (unsigned l = 0; l < (mul ? 3u : 1u); ++l) {
          int ex = lead[l] - (63 - __builtin_clzll(p));
          uint32_t x = encode(half, p, ex), y = encode(half, q, sc - ex);
          if (x == 0xffffffffu || y == 0xffffffffu)
            continue;
          emit3(half, x, y, z, mul);
          if (mul)
            emit3(half, y, x, z, mul);
        }
      }
    }
  }
  // Random multiplicands: the three y around the crossing of x * y + z over the threshold.
  double t = ldexp((double)((1ull << top) - 1), s);
  uint32_t max = half ? 0x7bffu : 0x7f7fffffu;
  for (int r = 0; r < 4; ++r) {
    uint64_t w = rnd();
    uint32_t x = half ? (uint32_t)((12 + w % 6) << 10 | (w >> 8 & 0x3ff))
                      : (uint32_t)((90 + w % 40) << 23 | (w >> 8 & 0x7fffff));
    double xv = value(half, x);
    for (int zi = 0; zi < 3; ++zi) {
      uint32_t z = zi == 0 ? 0 : zi == 1 ? (sign | 2) : 1;
      double zv = value(half, z);
      uint32_t lo = 0, hi = max; // the smallest y with x * y + z >= t (exact in double)
      while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (fma(xv, value(half, mid), zv) >= t)
          hi = mid;
        else
          lo = mid + 1;
      }
      for (uint32_t y = lo ? lo - 1 : 0; y <= lo + 1 && y <= max; ++y) {
        if (zi == 0)
          emit3(half, x, y, 0, 1);
        emit3(half, x, y, z, 0);
      }
    }
  }
}

int main(void) {
  conversions();
  rounding();
  threshold(0);
  threshold(1);
  return 0;
}
