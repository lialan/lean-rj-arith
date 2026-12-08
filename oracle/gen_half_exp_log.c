// SPDX-License-Identifier: MIT
// Exhaustive reference table of the FP16 EXP/LOG numerics of the exact pseudo-scalar and VALU
// models (gap G2, docs/SPEC.md): upstream narrows a host FP64 exp2/log2 of the widened FP16
// input to FP16 (src/math/half_unary_exact.h:59-74 @ e74d2436). This harness reads the results
// from the library: rj_arith_v_s_exp_f16 and rj_arith_v_s_log_f16 in strict mode without
// modifiers or flush controls run half_unary_exact_value, which for these inputs returns that
// narrowing unchanged (no special case, no output flush, no OMOD or CLAMP):
// - exp: every finite FP16 input (upstream clamps x to [-32, 32]);
// - log: every positive finite nonzero FP16 input;
// each with saturate (FP16_OVFL) clear and set. One line per call:
//   <exp|log> <saturate 0|1> 0x<input> 0x<result>
// tools/tests/check_half_exp_log.lean compares RjArith.Scalar.HalfExpLog against it.
// Usage: gen_half_exp_log > FILE   (links librj_arith.a and librj_cpu.a; see scripts/ci.sh)
#include "rj_arith/rj_arith.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef int (*fn_t)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t *);

static uint32_t call(fn_t fn, int saturate, uint32_t x) {
  uint32_t d = 0, status = 0;
  int rc = fn(RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | (saturate ? RJ_ARITH_FP16_OVFL : 0), 0, &d, x,
              &status);
  if (rc != RJ_ARITH_SUCCESS || d > 0xffff) {
    fprintf(stderr, "gen_half_exp_log: rc %d, d 0x%x for input 0x%x\n", rc, d, x);
    exit(1);
  }
  return d;
}

int main(void) {
  for (int saturate = 0; saturate < 2; ++saturate) {
    for (uint32_t x = 0; x < 0x10000; ++x) {
      if ((x & 0x7fff) >= 0x7c00) {
        continue;
      }
      printf("exp %d 0x%x 0x%x\n", saturate, x, call(rj_arith_v_s_exp_f16, saturate, x));
    }
    for (uint32_t x = 1; x < 0x7c00; ++x) {
      printf("log %d 0x%x 0x%x\n", saturate, x, call(rj_arith_v_s_log_f16, saturate, x));
    }
  }
  return 0;
}
