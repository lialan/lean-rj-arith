// SPDX-License-Identifier: MIT
// Host IEEE reference cases for RjArith.Float.Host: random and boundary float/double operations
// (+ - * / sqrt fma ldexp, float<->double conversion, comparisons; NaN operands included)
// computed by the C compiler on the x86-64 oracle host (SSE, -ffp-contract=off, glibc libm), one
// line per case: "<op> <a> <b> <c> <result>" in hex (the ldexp exponent `b` as 32-bit two's
// complement). oracle/host_ieee/check.lean replays them.
// Build and run on the oracle host:
//   gcc-13 -O2 -ffp-contract=off -march=x86-64 oracle/host_ieee/gen.c -lm -o build/host_ieee_gen
//   build/host_ieee_gen 2000000 > build/host_ieee.txt
//   lake env lean --run oracle/host_ieee/check.lean build/host_ieee.txt
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t s = 88172645463325252ull;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static uint32_t f32(void) {
  static const uint32_t sp[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x3f800000,
    0xbf800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00001,
    0x7f800001, 0xff812345, 0x7fbfffff, 0x40000000, 0x3f000000, 0x33800000, 0x34000000};
  switch (rnd() % 6) {
  case 0: return sp[rnd() % 21];
  case 1: return (uint32_t)rnd();
  case 2: return ((uint32_t)rnd() & 0x807fffff) | ((uint32_t)(rnd() % 6) << 23);
  case 3: return ((uint32_t)rnd() & 0x807fffff) | ((uint32_t)(250 + rnd() % 6) << 23);
  default: return ((uint32_t)rnd() & 0x807fffff) | ((uint32_t)(110 + rnd() % 36) << 23);
  }
}
static uint64_t f64(void) {
  static const uint64_t sp[] = {0, 0x8000000000000000ull, 1, 0x000fffffffffffffull,
    0x0010000000000000ull, 0x3ff0000000000000ull, 0x7fefffffffffffffull, 0x7ff0000000000000ull,
    0xfff0000000000000ull, 0x7ff8000000000000ull, 0x7ff0000000000001ull, 0xfff4000000000123ull};
  switch (rnd() % 6) {
  case 0: return sp[rnd() % 12];
  case 1: return rnd();
  case 2: return (rnd() & 0x800fffffffffffffull) | ((rnd() % 4) << 52);
  case 3: return (rnd() & 0x800fffffffffffffull) | ((2044 + rnd() % 4) << 52);
  case 4: return (rnd() & 0x800fffffffffffffull) | ((uint64_t)(894 + rnd() % 260) << 52);
  default: return (rnd() & 0x800fffffffffffffull) | ((uint64_t)(1000 + rnd() % 47) << 52);
  }
}
// An ldexp exponent: small, around the format ranges, or at the int limits (printed as 32-bit
// two's complement).
static int32_t ex(void) {
  static const int32_t sp[] = {0, 1, -1, 2147483647, -2147483647 - 1, 1000000, -1000000};
  switch (rnd() % 4) {
  case 0: return sp[rnd() % 7];
  case 1: return (int32_t)(rnd() % 61) - 30;
  case 2: return (int32_t)(rnd() % 4401) - 2200;
  default: return (int32_t)(rnd() % 601) - 300;
  }
}
static float F(uint32_t x) { float f; memcpy(&f, &x, 4); return f; }
static uint32_t U(float f) { uint32_t x; memcpy(&x, &f, 4); return x; }
static double D(uint64_t x) { double f; memcpy(&f, &x, 8); return f; }
static uint64_t V(double f) { uint64_t x; memcpy(&x, &f, 8); return x; }
// The reference host runs glibc's fma3 fmaf/fma (__fmaf_fma3/__fma_fma3, FMA usable: glibc 2.35
// tests the CPU fma bit alone, no AVX2; docs/SPEC.md section 3): refuse to produce cases on any
// other libm path, whose NaN results differ (RjArith.Float.Host.fma). The NaN probe below decides
// (tools/pin_upstream.py records the same probe in inventory/upstream.lock.json).
// libm fmaf/fma are called through volatile function pointers so the compiler can neither
// inline them nor commute the multiplicands: the NaN result depends on argument position.
static float (*volatile fmaf_p)(float, float, float) = fmaf;
static double (*volatile fma_p)(double, double, double) = fma;
static void require_fma_path(void) {
  const char *tunables = getenv("GLIBC_TUNABLES");
  volatile float one = F(0x3f800000), qnan = F(0x7fc00009), snan = F(0x7f800005);
  volatile double zero = D(0), inf = D(0x7ff0000000000000ull), dqnan = D(0x7ff8000000000009ull);
  uint32_t f = U(fmaf_p(one, qnan, snan));
  uint64_t d = V(fma_p(zero, inf, dqnan));
  int cpu = __builtin_cpu_supports("fma") != 0;
  if (!cpu || f != 0x7fc00009u || d != 0x7ff8000000000009ull) {
    fprintf(stderr,
            "host_ieee: glibc is not on its fma3 fmaf/fma path (cpu fma %d, "
            "GLIBC_TUNABLES=%s, fmaf(1, qNaN9, sNaN5) = %08x, fma(0, inf, qNaN9) = %016llx); "
            "the reference host needs it (docs/SPEC.md section 3)\n",
            cpu, tunables ? tunables : "(unset)", f, (unsigned long long)d);
    exit(2);
  }
}

int main(int argc, char **argv) {
  require_fma_path();
  int n = atoi(argv[1]);
  for (int i = 0; i < n; ++i) {
    int op = rnd() % 17;
    if (op == 15) {
      uint32_t a = f32();
      int32_t e = ex();
      volatile float x = F(a);
      printf("ldexp32 %x %x 0 %x\n", a, (uint32_t)e, U(ldexpf(x, e)));
    } else if (op == 16) {
      uint64_t a = f64();
      int32_t e = ex();
      volatile double x = D(a);
      printf("ldexp64 %" PRIx64 " %x 0 %" PRIx64 "\n", a, (uint32_t)e, V(ldexp(x, e)));
    } else if (op < 8) {
      uint32_t a = f32(), b = f32(), c = f32(), r = 0;
      if (rnd() % 3 == 0) b = (a & 0x7fffffff) ^ (uint32_t)(rnd() & 0x80000003);
      volatile float x = F(a), y = F(b), z = F(c);
      switch (op) {
      case 0: r = U(x + y); break;
      case 1: r = U(x - y); break;
      case 2: r = U(x * y); break;
      case 3: r = U(x / y); break;
      case 4: r = U(sqrtf(x)); break;
      case 5: r = U(fmaf_p(x, y, z)); break;
      case 6: { volatile double w = x; uint64_t q = V(w); printf("cvt32 %x 0 0 %" PRIx64 "\n", a, q); continue; }
      case 7: r = (x < y) | (x == y) << 1 | (x <= y) << 2 | (x > y) << 3 | (x != y) << 4; break;
      }
      static const char *nm[] = {"add32", "sub32", "mul32", "div32", "sqrt32", "fma32", "", "cmp32"};
      printf("%s %x %x %x %x\n", nm[op], a, b, c, r);
    } else {
      uint64_t a = f64(), b = f64(), r = 0;
      if (rnd() % 3 == 0) b = (a & 0x7fffffffffffffffull) ^ (rnd() & 0x8000000000000003ull);
      volatile double x = D(a), y = D(b);
      switch (op) {
      case 8: r = V(x + y); break;
      case 9: r = V(x - y); break;
      case 10: r = V(x * y); break;
      case 11: r = V(x / y); break;
      case 12: r = V(sqrt(x)); break;
      case 13: { volatile float w = (float)x; printf("cvt64 %" PRIx64 " 0 0 %x\n", a, U(w)); continue; }
      case 14: { uint64_t c = f64(); volatile double z = D(c); r = V(fma_p(x, y, z));
                 printf("fma64 %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64 "\n", a, b, c, r); continue; }
      }
      static const char *nm[] = {"add64", "sub64", "mul64", "div64", "sqrt64"};
      printf("%s %" PRIx64 " %" PRIx64 " 0 %" PRIx64 "\n", nm[op - 8], a, b, r);
    }
  }
  return 0;
}
