// SPDX-License-Identifier: MIT
#include "rj_arith/rj_arith.h"
#include <stdio.h>
#include <string.h>

int main(void) {
  uint32_t a0[32], b0[32], d0[32];
  for (int i = 0; i < 32; ++i) {
    float x = (float)i + 0.5f, y = 1.0f / 3.0f;
    memcpy(&a0[i], &x, 4);
    memcpy(&b0[i], &y, 4);
    d0[i] = 0xdeadbeefU;
  }
  const uint32_t *a[] = {a0}, *b[] = {b0};
  uint32_t *d[] = {d0};
  uint32_t status = 0;
  uint64_t host = rj_cpu_init_flags();
  printf("cpu=%s limited=%llu\n", rj_cpu_name(host),
         (unsigned long long)rj_arith_limit_cpu_flags(host, RJ_CPU_BASELINE));
  /* Low nibble 0 = RJ_CPU_BASELINE: portable path. */
  int rc = rj_arith_v_add_f32_w32_gfx1250(RJ_CPU_BASELINE | RJ_ARITH_SEMANTICS_COMPATIBILITY,
                                          0x0000ffffU, 0, d, a, b, &status);
  printf("compat rc=%d d[0]=%08x d[1]=%08x d[31]=%08x status=%x\n", rc, d0[0], d0[1], d0[31], status);
  rc = rj_arith_v_add_f32_w32_gfx1250(RJ_CPU_BASELINE | RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT,
                                      0xffffffffU, 0, d, a, b, &status);
  printf("strict rc=%d\n", rc);
  return 0;
}
