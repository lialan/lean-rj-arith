// SPDX-License-Identifier: MIT
// Oracle vectors for scalar-entry edge cases, at CPU level 0 (baseline), as JSONL in vector
// format v1 (docs/vector-format.md): every EXEC update (rj_arith_s_*_saveexec_*,
// rj_arith_s_*_wrexec_*) and both MODE setters with their optional output pointer null and
// non-null, and the M0-relative moves on whole register files longer than the 124 registers they
// can reach (count 128 and 200, every word present). Records are complete: every operand holds
// the storage the call was given. tools/tests/rjtest_scalar_int/edges.jsonl is this program's
// output. Usage: gen_scalar_edges > FILE
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>

static uint32_t state = 1;
static uint32_t next32(void) {  // std::minstd_rand, two draws for 32 bits of high bits
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}
static uint64_t next64(void) { return (uint64_t)next32() << 32 | next32(); }

static long index_ = 0;
static const uint64_t modes[] = {0, 2, 7};

static void head(const char *entry, uint64_t flags) {
  printf("{\"v\":1,\"entry\":\"rj_arith_%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x0\"",
         entry, flags);
}
static void tail(void) {
  printf("},\"src\":{\"generator\":\"oracle/gen_scalar_edges.c\",\"seed\":1,\"index\":%ld}}\n",
         index_++);
}
static void words(const char *name, const uint32_t *w, int n) {
  printf("\"%s\":[", name);
  for (int i = 0; i < n; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == n - 1 ? "" : ",");
  printf("]");
}

typedef int (*exec32_fn)(uint64_t, uint64_t, uint32_t *, uint32_t, uint32_t, uint32_t *,
                         uint32_t *);
typedef int (*exec64_fn)(uint64_t, uint64_t, uint64_t *, uint64_t, uint64_t, uint64_t *,
                         uint32_t *);
#define E32(op) {#op "_b32", rj_arith_##op##_b32}
#define E64(op) {#op "_b64", rj_arith_##op##_b64}
static const struct { const char *name; exec32_fn fn; } exec32[] = {
    E32(s_and_saveexec), E32(s_or_saveexec), E32(s_xor_saveexec), E32(s_nand_saveexec),
    E32(s_nor_saveexec), E32(s_xnor_saveexec), E32(s_and_not0_saveexec),
    E32(s_or_not0_saveexec), E32(s_and_not1_saveexec), E32(s_or_not1_saveexec),
    E32(s_and_not0_wrexec), E32(s_and_not1_wrexec)};
static const struct { const char *name; exec64_fn fn; } exec64[] = {
    E64(s_and_saveexec), E64(s_or_saveexec), E64(s_xor_saveexec), E64(s_nand_saveexec),
    E64(s_nor_saveexec), E64(s_xnor_saveexec), E64(s_and_not0_saveexec),
    E64(s_or_not0_saveexec), E64(s_and_not1_saveexec), E64(s_or_not1_saveexec),
    E64(s_and_not0_wrexec), E64(s_and_not1_wrexec), E64(s_andn1_saveexec),
    E64(s_andn2_saveexec), E64(s_orn1_saveexec), E64(s_orn2_saveexec), E64(s_andn1_wrexec),
    E64(s_andn2_wrexec)};

static void exec_calls(void) {
  for (unsigned e = 0; e < sizeof exec32 / sizeof exec32[0]; ++e)
    for (int null = 0; null < 2; ++null)
      for (unsigned m = 0; m < 3; ++m) {
        uint64_t flags = modes[m] << 16;
        uint32_t a = next32(), mask = m == 1 ? 0 : next32(), d0 = next32(), x0 = next32(),
                 s0 = next32(), d = d0, x = x0, s = s0;
        int rc = exec32[e].fn(flags, 0, &d, a, mask, null ? NULL : &x, &s);
        head(exec32[e].name, flags);
        printf(",\"exec\":\"0x%" PRIx32 "\",\"in\":{\"d\":\"0x%" PRIx32 "\",\"a\":\"0x%" PRIx32 "\",",
               mask, d0, a);
        if (null) printf("\"exec\":null"); else printf("\"exec\":\"0x%" PRIx32 "\"", x0);
        printf(",\"scc\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,\"d\":\"0x%" PRIx32 "\",", s0, rc, d);
        if (null) printf("\"exec\":null"); else printf("\"exec\":\"0x%" PRIx32 "\"", x);
        printf(",\"scc\":\"0x%" PRIx32 "\"}", s);
        printf(",\"src\":{\"generator\":\"oracle/gen_scalar_edges.c\",\"seed\":1,\"index\":%ld}}\n",
               index_++);
      }
  for (unsigned e = 0; e < sizeof exec64 / sizeof exec64[0]; ++e)
    for (int null = 0; null < 2; ++null)
      for (unsigned m = 0; m < 3; ++m) {
        uint64_t flags = modes[m] << 16;
        uint64_t a = next64(), mask = m == 1 ? 0 : next64(), d0 = next64(), x0 = next64(),
                 d = d0, x = x0;
        uint32_t s0 = next32(), s = s0;
        int rc = exec64[e].fn(flags, 0, &d, a, mask, null ? NULL : &x, &s);
        head(exec64[e].name, flags);
        printf(",\"exec\":\"0x%" PRIx64 "\",\"in\":{\"d\":\"0x%" PRIx64 "\",\"a\":\"0x%" PRIx64 "\",",
               mask, d0, a);
        if (null) printf("\"exec\":null"); else printf("\"exec\":\"0x%" PRIx64 "\"", x0);
        printf(",\"scc\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,\"d\":\"0x%" PRIx64 "\",", s0, rc, d);
        if (null) printf("\"exec\":null"); else printf("\"exec\":\"0x%" PRIx64 "\"", x);
        printf(",\"scc\":\"0x%" PRIx32 "\"}", s);
        printf(",\"src\":{\"generator\":\"oracle/gen_scalar_edges.c\",\"seed\":1,\"index\":%ld}}\n",
               index_++);
      }
}

static void mode_calls(void) {
  for (int which = 0; which < 2; ++which)
    for (int null = 0; null < 2; ++null)
      for (unsigned m = 0; m < 3; ++m) {
        uint64_t flags = modes[m] << 16;
        uint16_t imm = (uint16_t)next32();
        uint32_t mode0 = next32(), mode = mode0;
        int rc = which ? rj_arith_s_denorm_mode(flags, 0, imm, null ? NULL : &mode)
                       : rj_arith_s_round_mode(flags, 0, imm, null ? NULL : &mode);
        head(which ? "s_denorm_mode" : "s_round_mode", flags);
        printf(",\"in\":{\"immediate\":\"0x%x\",", imm);
        if (null) printf("\"mode\":null"); else printf("\"mode\":\"0x%" PRIx32 "\"", mode0);
        printf("},\"out\":{\"rc\":%d,", rc);
        if (null) printf("\"mode\":null"); else printf("\"mode\":\"0x%" PRIx32 "\"", mode);
        tail();
      }
}

// A base and M0 that are in range, out of the base's region, or out of the file, in turn.
static void place(int k, uint32_t *base, uint32_t *m0) {
  switch (k % 4) {
  case 0: *base = next32() % 100; *m0 = next32() % 6; break;          // SGPR region, in range
  case 1: *base = 108 + next32() % 8; *m0 = next32() % 6; break;      // TTMP region, in range
  case 2: *base = 100 + next32() % 6; *m0 = 6 + next32() % 10; break; // crosses 108
  default: *base = 110 + next32() % 10; *m0 = 10 + next32() % 20; break; // past 124
  }
}

static void movrel_calls(void) {
  static const uint32_t counts[] = {128, 200};
  uint32_t file[200], d[200];
  for (unsigned c = 0; c < 2; ++c)
    for (int k = 0; k < 4; ++k) {
      const uint32_t count = counts[c];
      for (uint32_t i = 0; i < count; ++i) file[i] = next32();
      uint32_t base, m0;
      // S_MOVRELS_B32, S_MOVRELS_B64
      place(k, &base, &m0);
      uint32_t d32 = next32(), d32_0 = d32;
      int rc = rj_arith_s_movrels_b32(0x20000, 0, &d32, file, count, base, m0);
      head("s_movrels_b32", 0x20000);
      printf(",\"in\":{\"d\":\"0x%" PRIx32 "\",", d32_0);
      words("a", file, (int)count);
      printf(",\"a_count\":\"0x%" PRIx32 "\",\"a_base\":\"0x%" PRIx32 "\",\"m0\":\"0x%" PRIx32
             "\"},\"out\":{\"rc\":%d,\"d\":\"0x%" PRIx32 "\"",
             count, base, m0, rc, d32);
      tail();
      uint64_t d64 = next64(), d64_0 = d64;
      rc = rj_arith_s_movrels_b64(0x20000, 0, &d64, file, count, base & ~1u, m0);
      head("s_movrels_b64", 0x20000);
      printf(",\"in\":{\"d\":\"0x%" PRIx64 "\",", d64_0);
      words("a", file, (int)count);
      printf(",\"a_count\":\"0x%" PRIx32 "\",\"a_base\":\"0x%" PRIx32 "\",\"m0\":\"0x%" PRIx32
             "\"},\"out\":{\"rc\":%d,\"d\":\"0x%" PRIx64 "\"",
             count, base & ~1u, m0, rc, d64);
      tail();
      // S_MOVRELD_B32, S_MOVRELD_B64
      place(k, &base, &m0);
      for (uint32_t i = 0; i < count; ++i) d[i] = file[i];
      uint32_t v32 = next32();
      rc = rj_arith_s_movreld_b32(0x20000, 0, d, v32, count, base, m0);
      head("s_movreld_b32", 0x20000);
      printf(",\"in\":{");
      words("d", file, (int)count);
      printf(",\"a\":\"0x%" PRIx32 "\",\"d_count\":\"0x%" PRIx32 "\",\"d_base\":\"0x%" PRIx32
             "\",\"m0\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,",
             v32, count, base, m0, rc);
      words("d", d, (int)count);
      tail();
      for (uint32_t i = 0; i < count; ++i) d[i] = file[i];
      uint64_t v64 = next64();
      rc = rj_arith_s_movreld_b64(0x20000, 0, d, v64, count, base & ~1u, m0);
      head("s_movreld_b64", 0x20000);
      printf(",\"in\":{");
      words("d", file, (int)count);
      printf(",\"a\":\"0x%" PRIx64 "\",\"d_count\":\"0x%" PRIx32 "\",\"d_base\":\"0x%" PRIx32
             "\",\"m0\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,",
             v64, count, base & ~1u, m0, rc);
      words("d", d, (int)count);
      tail();
      // S_MOVRELSD_2_B32: source and destination places differ.
      uint32_t abase, am0, dbase, dm0;
      place(k, &abase, &am0);
      place(k + 1, &dbase, &dm0);
      uint32_t src[200];
      for (uint32_t i = 0; i < count; ++i) { src[i] = next32(); d[i] = file[i]; }
      uint32_t m0sd = (dm0 << 16) | am0;
      rc = rj_arith_s_movrelsd_2_b32(0x20000, 0, d, src, count, count, dbase, abase, m0sd);
      head("s_movrelsd_2_b32", 0x20000);
      printf(",\"in\":{");
      words("d", file, (int)count);
      printf(",");
      words("a", src, (int)count);
      printf(",\"d_count\":\"0x%" PRIx32 "\",\"a_count\":\"0x%" PRIx32 "\",\"d_base\":\"0x%" PRIx32
             "\",\"a_base\":\"0x%" PRIx32 "\",\"m0\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d,",
             count, count, dbase, abase, m0sd, rc);
      words("d", d, (int)count);
      tail();
    }
}

int main(void) {
  exec_calls();
  mode_calls();
  movrel_calls();
  return 0;
}
