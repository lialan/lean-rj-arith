// SPDX-License-Identifier: MIT
// Exhaustive reference table of the FP16 EXP/LOG numerics of the exact pseudo-scalar and VALU
// models (gap G2, docs/SPEC.md): upstream narrows a host FP64 exp2/log2 of the widened FP16
// input to FP16 (src/math/half_unary_exact.h:59-74 @ e74d2436). This harness reproduces that
// formula with upstream's f16_to_float and half_fma_narrow copied verbatim and glibc's exp2/log2
// (the functions the pinned build calls: pseudo_scalar.cpp.o relocates to exp2/log2), for
// - exp: every finite FP16 input, x clamped to [-32, 32] as upstream does;
// - log: every positive finite nonzero FP16 input;
// each with saturate (FP16_OVFL) clear and set. One line per call:
//   <exp|log> <saturate 0|1> 0x<input> 0x<result>
// tools/tests/check_half_exp_log.lean compares RjArith.Scalar.HalfExpLog against it.
// Usage: gen_half_exp_log > FILE   (build: gcc-13 -std=c2x -O2 -Wall -Werror ... -lm)
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static float as_float(uint32_t bits) {
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

// Verbatim: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436
static float f16_to_float(uint16_t bits) {
  uint32_t sign = (uint32_t)(bits & 0x8000) << 16;
  int exponent = (bits >> 10) & 31;
  uint32_t fraction = bits & 1023;
  if (exponent == 31) {
    return as_float(sign | 0x7f800000 | (fraction << 13));
  }
  if (exponent == 0) {
    if (!fraction) {
      return as_float(sign);
    }
    exponent = 1;
    while (!(fraction & 1024)) {
      fraction <<= 1;
      --exponent;
    }
    fraction &= 1023;
  }
  return as_float(sign | ((uint32_t)(exponent + 112) << 23) | (fraction << 13));
}

// Verbatim: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436
static uint16_t half_fma_narrow(uint64_t bits, int saturate, unsigned rounding) {
  int exponent = (bits >> 52) & 2047;
  uint16_t sign = (uint16_t)((bits >> 48) & 0x8000);
  const int away = rounding == (sign ? 2u : 1u);
  if (exponent < 998) {
    return sign | (away && (bits & 0x7fffffffffffffffULL) ? 1 : 0);
  }
  if (exponent > 1038) {
    return sign | ((saturate || (rounding && !away)) ? 0x7bff : 0x7c00);
  }
  int shift = exponent < 1009 ? 1051 - exponent : 42;
  uint64_t significand = (bits & 0x000fffffffffffffULL) | (1ULL << 52);
  uint64_t rounded = significand >> shift;
  if (exponent >= 1009) {
    rounded += (uint64_t)(exponent - 1009) << 10;
  }
  uint64_t remainder = significand & ((1ULL << shift) - 1);
  uint64_t halfway = 1ULL << (shift - 1);
  rounded += rounding ? (away && remainder != 0)
                      : remainder > halfway || (remainder == halfway && (rounded & 1));
  if (rounded >= 0x7c00) {
    rounded = (saturate || (rounding && !away)) ? 0x7bff : 0x7c00;
  }
  return sign | (uint16_t)rounded;
}

static uint64_t double_bits(double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof b);
  return b;
}

// emulation/rocjitsu/lib/arith/src/common/bits.h:37-40 @ e74d2436
static double clamp(double value, double low, double high) {
  return value < low ? low : high < value ? high : value;
}

int main(void) {
  for (int saturate = 0; saturate < 2; ++saturate) {
    for (uint32_t x = 0; x < 0x10000; ++x) {
      if ((x & 0x7fff) >= 0x7c00) {
        continue;
      }
      // emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:70-73 @ e74d2436
      double v = (double)f16_to_float((uint16_t)x);
      uint16_t r = half_fma_narrow(double_bits(exp2(clamp(v, -32.0, 32.0))), saturate, 0);
      printf("exp %d 0x%x 0x%x\n", saturate, x, r);
    }
    for (uint32_t x = 1; x < 0x7c00; ++x) {
      // emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:64-67 @ e74d2436
      uint16_t r = half_fma_narrow(double_bits(log2((double)f16_to_float((uint16_t)x))), saturate, 0);
      printf("log %d 0x%x 0x%x\n", saturate, x, r);
    }
  }
  return 0;
}
