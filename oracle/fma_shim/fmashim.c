// SPDX-License-Identifier: MIT
// LD_PRELOAD shim of the host operand-order probes (oracle/fma_argorder/check.sh,
// oracle/fma_argorder_wmma1250/check.sh): log every host fmaf/fma call of the pinned library
// (argument bits in call order) to stderr, then forward to libm. A new probe that logs host
// fmaf/fma calls builds this file instead of a copy.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

float fmaf(float x, float y, float z) {
  static float (*real)(float, float, float);
  if (!real) real = (float (*)(float, float, float))dlsym(RTLD_NEXT, "fmaf");
  uint32_t a, b, c;
  memcpy(&a, &x, 4);
  memcpy(&b, &y, 4);
  memcpy(&c, &z, 4);
  fprintf(stderr, "fmaf %08x %08x %08x\n", a, b, c);
  return real(x, y, z);
}

double fma(double x, double y, double z) {
  static double (*real)(double, double, double);
  if (!real) real = (double (*)(double, double, double))dlsym(RTLD_NEXT, "fma");
  uint64_t a, b, c;
  memcpy(&a, &x, 8);
  memcpy(&b, &y, 8);
  memcpy(&c, &z, 8);
  fprintf(stderr, "fma %016llx %016llx %016llx\n", (unsigned long long)a, (unsigned long long)b,
          (unsigned long long)c);
  return real(x, y, z);
}
