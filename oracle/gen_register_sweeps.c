// SPDX-License-Identifier: MIT
// Exhaustive and sweep oracle vectors for the register family at CPU level 0 (baseline), as JSONL
// in vector format v1 (docs/vector-format.md). Usage: gen_register_sweeps MODE
//   mov_b16  rj_arith_v_mov_b16_{w32,w64}: every 16-bit value of the selected source half, for
//            every combination of HIGH_A, HIGH_D, ABS_A and NEG_A (and once more with OMOD and
//            CLAMP, which are accepted and ignored), in strict mode with a full EXEC; the other
//            source half and D are pseudo-random (D's unselected half must be preserved).
//   swizzle  rj_arith_ds_swizzle_b32_{w32,w64}: every 16-bit offset with A holding the lane
//            index tagged per record, under a full EXEC and under one pseudo-random EXEC.
//   relative rj_arith_v_movrel{s,d,sd,sd_2}_b32_{w32,w64} and rj_arith_v_swaprel_b32_{w32,w64}:
//            a grid of register-file sizes (0, 1, 7; zero counts pass null arrays), bases (small,
//            at and above 2^31, and near 2^32 so that 32-bit sums would wrap into the file) and
//            M0 values (offsets 0..7, 255, above 255, both fields, all bits set), with EXEC, the
//            MOV modifiers, DPP8 and invalid controls cycling per record; then files of 300 VGPRs
//            with offsets up to 255. Covers empty source files (zero source), sources that fall
//            back to VGPR 0 and discarded destinations. Every VGPR lies on its own page that is
//            inaccessible until the call touches it, so operand extents are exact
//            (docs/vector-format.md, "Extents").
//   swap_b16_alias  rj_arith_v_swap_b16_{w32,w64} with D and A the same VGPR (whole-register
//            aliasing, outside vector format v1): one JSON line per call with the controls, EXEC,
//            the word before and after; tools/tests/check_swap_alias.lean checks every line
//            against RjArith.Lane.swapHalfAliased.
#define _GNU_SOURCE
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static uint32_t state = 1;
static uint32_t next32(void) {  // std::minstd_rand, two draws for 32 bits of high bits
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static void words(const char *name, const uint32_t *w, int lanes, int last) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]%s", last ? "" : ",");
}

static int index_no;

static void header(const char *entry, uint64_t flags, uint64_t inst, uint64_t exec) {
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",\"instruction_flags\":\"0x%" PRIx64
         "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
         entry, flags, inst, exec);
}

static void footer(int rc, const char *name, const uint32_t *d, int lanes) {
  printf("},\"out\":{\"rc\":%d", rc);
  if (rc == 0) {
    printf(",");
    words(name, d, lanes, 1);
  }
  printf("},\"src\":{\"generator\":\"oracle/gen_register_sweeps.c\",\"seed\":1,\"index\":%d}}\n",
         index_no++);
}

static void mov_b16(void) {
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int wave64 = 0; wave64 < 2; ++wave64) {
    const int lanes = wave64 ? 64 : 32;
    const char *entry = wave64 ? "rj_arith_v_mov_b16_w64" : "rj_arith_v_mov_b16_w32";
    const uint64_t exec = wave64 ? UINT64_MAX : UINT32_MAX;
    for (int combo = 0; combo < 17; ++combo) {
      uint64_t inst = (combo & 1 ? RJ_ARITH_ALU_HIGH_A : 0) | (combo & 2 ? RJ_ARITH_ALU_HIGH_D : 0) |
                      (combo & 4 ? RJ_ARITH_ALU_ABS_A : 0) | (combo & 8 ? RJ_ARITH_ALU_NEG_A : 0);
      if (combo == 16) inst = RJ_ARITH_ALU_HIGH_A | RJ_ARITH_ALU_OMOD_MASK | RJ_ARITH_ALU_CLAMP;
      const unsigned sa = inst & RJ_ARITH_ALU_HIGH_A ? 16 : 0;
      for (uint32_t base = 0; base < 65536; base += lanes) {
        uint32_t a[64], d0[64], d[64];
        for (int i = 0; i < lanes; ++i) {
          uint32_t other = next32() & 0xffff, value = base + i;
          a[i] = (value << sa) | (other << (16 - sa));
          d0[i] = d[i] = next32();
        }
        uint32_t *dp[1] = {d};
        const uint32_t *ap[1] = {a};
        int rc = wave64 ? rj_arith_v_mov_b16_w64(flags, exec, inst, dp, ap)
                        : rj_arith_v_mov_b16_w32(flags, (uint32_t)exec, inst, dp, ap);
        header(entry, flags, inst, exec);
        words("d", d0, lanes, 0);
        words("a", a, lanes, 1);
        footer(rc, "d", d, lanes);
      }
    }
  }
}

static void swizzle(void) {
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int wave64 = 0; wave64 < 2; ++wave64) {
    const int lanes = wave64 ? 64 : 32;
    const char *entry = wave64 ? "rj_arith_ds_swizzle_b32_w64" : "rj_arith_ds_swizzle_b32_w32";
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t offset = 0; offset < 65536; ++offset) {
        uint64_t full = wave64 ? UINT64_MAX : UINT32_MAX;
        uint64_t exec = pass == 0 ? full : (((uint64_t)next32() << 32) | next32()) & full;
        uint32_t a[64], d0[64], d[64];
        for (int i = 0; i < lanes; ++i) {
          a[i] = (offset << 16) | 0x100 | (uint32_t)i;
          d0[i] = d[i] = 0xdead0000u | (uint32_t)i;
        }
        uint32_t *dp[1] = {d};
        const uint32_t *ap[1] = {a};
        int rc = wave64 ? rj_arith_ds_swizzle_b32_w64(flags, exec, 0, dp, ap, (uint16_t)offset)
                        : rj_arith_ds_swizzle_b32_w32(flags, (uint32_t)exec, 0, dp, ap,
                                                      (uint16_t)offset);
        header(entry, flags, 0, exec);
        words("d", d0, lanes, 0);
        words("a", a, lanes, 0);
        printf("\"offset\":\"0x%" PRIx32 "\"", offset);
        footer(rc, "d", d, lanes);
      }
    }
  }
}

// Register files for `relative`: VGPR i of file f (0: d, 1: a) is page f * FILE_PAGES + i of
// `pool`. A page is PROT_NONE until the call touches it; the fault handler opens it and records the
// access.
enum { PAGE = 4096, FILE_PAGES = 512, MAX_REGS = 300 };
static unsigned char *pool;
static unsigned char touched[2 * FILE_PAGES];
static uint32_t initial[2][MAX_REGS][64];

static void on_fault(int sig, siginfo_t *si, void *ctx) {
  (void)sig;
  (void)ctx;
  uintptr_t p = (uintptr_t)si->si_addr, base = (uintptr_t)pool;
  if (p < base || p >= base + 2u * FILE_PAGES * PAGE) {
    signal(SIGSEGV, SIG_DFL);
    return;
  }
  size_t page = (p - base) / PAGE;
  mprotect(pool + page * PAGE, PAGE, PROT_READ | PROT_WRITE);
  touched[page] = 1;
}

static uint32_t *vgpr(int file, int i) { return (uint32_t *)(pool + ((size_t)file * FILE_PAGES + i) * PAGE); }

static void protect(int file, int count, int prot) {
  for (int i = 0; i < count; ++i) mprotect(vgpr(file, i), PAGE, prot);
}

// Fill a file with pseudo-random words and close its pages.
static void fill(int file, int count) {
  protect(file, count, PROT_READ | PROT_WRITE);
  for (int i = 0; i < count; ++i)
    for (int l = 0; l < 64; ++l) vgpr(file, i)[l] = initial[file][i][l] = next32();
  memset(touched + file * FILE_PAGES, 0, FILE_PAGES);
  protect(file, count, PROT_NONE);
}

static int file_extent(int file, int count) {
  int e = 0;
  for (int i = 0; i < count; ++i)
    if (touched[file * FILE_PAGES + i]) e = i + 1;
  return e;
}

// A register-file operand: null for a zero count, else the accessed prefix (before or after).
static void file_words(const char *name, int file, int count, int extent, int lanes, int after) {
  if (!count) {
    printf("\"%s\":null", name);
    return;
  }
  printf("\"%s\":[", name);
  for (int i = 0; i < extent; ++i) {
    printf("%s[", i ? "," : "");
    for (int l = 0; l < lanes; ++l)
      printf("%s\"0x%" PRIx32 "\"", l ? "," : "", after ? vgpr(file, i)[l] : initial[file][i][l]);
    printf("]");
  }
  printf("]");
}

typedef int (*rel32_fn)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
typedef int (*rel64_fn)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

static const char *const rel_names[5] = {"movrels", "movreld", "movrelsd", "movrelsd_2", "swaprel"};

static void relative_call(int form, int wave64, uint32_t dc, uint32_t ac, uint32_t db, uint32_t ab,
                          uint32_t m0, uint64_t exec, uint64_t inst) {
  static const rel32_fn mov32[4] = {rj_arith_v_movrels_b32_w32, rj_arith_v_movreld_b32_w32,
                                    rj_arith_v_movrelsd_b32_w32, rj_arith_v_movrelsd_2_b32_w32};
  static const rel64_fn mov64[4] = {rj_arith_v_movrels_b32_w64, rj_arith_v_movreld_b32_w64,
                                    rj_arith_v_movrelsd_b32_w64, rj_arith_v_movrelsd_2_b32_w64};
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  const int lanes = wave64 ? 64 : 32;
  static uint32_t *dptr[MAX_REGS], *aptr[MAX_REGS];
  for (uint32_t i = 0; i < dc; ++i) dptr[i] = vgpr(0, (int)i);
  for (uint32_t i = 0; i < ac; ++i) aptr[i] = vgpr(1, (int)i);
  fill(0, (int)dc);
  fill(1, (int)ac);
  uint32_t *const *d = dc ? dptr : NULL;
  uint32_t *const *a = ac ? aptr : NULL;
  int rc;
  if (form == 4) {
    rc = wave64 ? rj_arith_v_swaprel_b32_w64(flags, exec, inst, d, a, dc, ac, db, ab, m0)
                : rj_arith_v_swaprel_b32_w32(flags, (uint32_t)exec, inst, d, a, dc, ac, db, ab, m0);
  } else {
    const uint32_t *const *ca = (const uint32_t *const *)a;
    rc = wave64 ? mov64[form](flags, exec, inst, d, ca, dc, ac, db, ab, m0)
                : mov32[form](flags, (uint32_t)exec, inst, d, ca, dc, ac, db, ab, m0);
  }
  protect(0, (int)dc, PROT_READ | PROT_WRITE);
  protect(1, (int)ac, PROT_READ | PROT_WRITE);
  const int de = file_extent(0, (int)dc), ae = file_extent(1, (int)ac);
  printf("{\"v\":1,\"entry\":\"rj_arith_v_%s_b32_w%d\",\"flags\":\"0x%" PRIx64
         "\",\"instruction_flags\":\"0x%" PRIx64 "\",\"exec\":\"0x%" PRIx64 "\",\"in\":{",
         rel_names[form], lanes, flags, inst, exec);
  file_words("d", 0, (int)dc, de, lanes, 0);
  printf(",");
  file_words("a", 1, (int)ac, ae, lanes, 0);
  printf(",\"d_count\":\"0x%" PRIx32 "\",\"a_count\":\"0x%" PRIx32 "\",\"d_base\":\"0x%" PRIx32
         "\",\"a_base\":\"0x%" PRIx32 "\",\"m0\":\"0x%" PRIx32 "\"},\"out\":{\"rc\":%d",
         dc, ac, db, ab, m0, rc);
  if (rc == 0) {
    printf(",");
    file_words("d", 0, (int)dc, de, lanes, 1);
    if (form == 4) {
      printf(",");
      file_words("a", 1, (int)ac, ae, lanes, 1);
    }
  }
  printf("},\"src\":{\"generator\":\"oracle/gen_register_sweeps.c\",\"seed\":1,\"index\":%d}}\n",
         index_no++);
}

static void relative(void) {
  pool = mmap(NULL, 2u * FILE_PAGES * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1,
              0);
  if (pool == MAP_FAILED) {
    perror("mmap");
    exit(1);
  }
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_fault;
  sa.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigaction(SIGSEGV, &sa, NULL);
  static const uint32_t counts[] = {0, 1, 7};
  static const uint32_t bases[] = {0, 3, 6, 7, 0x7fffffffu, 0x80000000u, 0xfffffff9u, 0xffffffffu};
  static const uint32_t m0s[] = {0,          1,          3,          7,          255,
                                 256,        1023,       1024,       0x00030001, 0x00070007,
                                 0x00ff00ff, 0x01000100, 0x03ff0000, 0x000003ff, 0x00010000,
                                 0xffffffffu};
  static const uint64_t mods[4] = {0, RJ_ARITH_ALU_ABS_A, RJ_ARITH_ALU_NEG_A,
                                   RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_A};
  for (int form = 0; form < 5; ++form)
    for (int wave64 = 0; wave64 < 2; ++wave64) {
      const uint64_t full = wave64 ? UINT64_MAX : UINT32_MAX;
      int k = 0;
      for (int dci = 0; dci < 3; ++dci)
        for (int aci = 0; aci < 3; ++aci)
          for (int dbi = 0; dbi < 8; ++dbi)
            for (int abi = 0; abi < 8; ++abi)
              for (int mi = 0; mi < 16; ++mi, ++k) {
                uint64_t exec;
                switch (k % 5) {
                case 0: exec = full; break;
                case 1: exec = 0; break;
                case 2: exec = 1ull << (next32() % (wave64 ? 64 : 32)); break;
                default: exec = (((uint64_t)next32() << 32) | next32()) & full; break;
                }
                uint64_t inst = form == 4 ? 0 : mods[(k / 5) % 4];
                if (form < 4 && k % 13 == 0)  // DPP8 routes the selected source
                  inst |= RJ_ARITH_DPP8 | ((uint64_t)(next32() & 0xffffff) << RJ_ARITH_DPP8_SELECT_SHIFT);
                if (k % 37 == 0) inst |= RJ_ARITH_ALU_CLAMP;  // unsupported: INVALID_FLAGS
                relative_call(form, wave64, counts[dci], counts[aci], bases[dbi], bases[abi], m0s[mi],
                              exec, inst);
              }
      // Files of 300 VGPRs: in-range offsets up to 255 and the bound at the last VGPR.
      static const uint32_t big_bases[] = {0, 44};
      static const uint32_t big_m0s[] = {255, 256, 0x00ff00ff, 0x00ff0000, 0x000000ff, 0x002c002c};
      for (int dbi = 0; dbi < 2; ++dbi)
        for (int abi = 0; abi < 2; ++abi)
          for (int mi = 0; mi < 6; ++mi)
            relative_call(form, wave64, MAX_REGS, MAX_REGS, big_bases[dbi], big_bases[abi],
                          big_m0s[mi], full, 0);
    }
}

static void swap_b16_alias(void) {
  const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT;
  for (int wave64 = 0; wave64 < 2; ++wave64) {
    const int lanes = wave64 ? 64 : 32;
    for (int n = 0; n < 2000; ++n) {
      uint64_t mode = (n & 1 ? RJ_ARITH_ALU_HIGH_A : 0) | (n & 2 ? RJ_ARITH_ALU_HIGH_D : 0);
      uint64_t exec = ((uint64_t)next32() << 32) | next32();
      if (!wave64) exec &= UINT32_MAX;
      if (n % 7 == 0) exec = wave64 ? UINT64_MAX : UINT32_MAX;
      uint32_t x0[64], x[64];
      for (int l = 0; l < lanes; ++l) x0[l] = x[l] = next32();
      uint32_t *p[1] = {x};
      int rc = wave64 ? rj_arith_v_swap_b16_w64(flags, exec, mode, p, p)
                      : rj_arith_v_swap_b16_w32(flags, (uint32_t)exec, mode, p, p);
      printf("{\"lanes\":%d,\"mode\":\"0x%" PRIx64 "\",\"exec\":\"0x%" PRIx64 "\",\"rc\":%d,",
             lanes, mode, exec, rc);
      printf("\"before\":[");
      for (int l = 0; l < lanes; ++l) printf("%s\"0x%" PRIx32 "\"", l ? "," : "", x0[l]);
      printf("],\"after\":[");
      for (int l = 0; l < lanes; ++l) printf("%s\"0x%" PRIx32 "\"", l ? "," : "", x[l]);
      printf("]}\n");
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: gen_register_sweeps mov_b16|swizzle|relative|swap_b16_alias\n");
    return 2;
  }
  if (strcmp(argv[1], "mov_b16") == 0) {
    mov_b16();
  } else if (strcmp(argv[1], "swizzle") == 0) {
    swizzle();
  } else if (strcmp(argv[1], "relative") == 0) {
    relative();
  } else if (strcmp(argv[1], "swap_b16_alias") == 0) {
    swap_b16_alias();
  } else {
    fprintf(stderr, "gen_register_sweeps: unknown mode '%s'\n", argv[1]);
    return 2;
  }
  return 0;
}
