// SPDX-License-Identifier: MIT
// M8 probe runtime: operand storage, input sets, fault capture, extent measurement and raw
// JSONL output. Included once by the generated oracle/probe/probe.c, which defines ENTRIES
// (one call adapter per arithmetic entry point, CPU level 0 = baseline).
//
// Usage: probe START END   probe ENTRIES[START, END), one JSON line per entry
//        probe --count     print the number of entries
//
// Storage. Every VGPR operand is an array of NPTR pointers: slots 0..31 address separate
// 64-word buffers, slots 32.. address a PROT_NONE guard page (so reading past the 32 contract
// slots faults instead of reading garbage). Pointer outputs (scalar and status) are NELEM
// elements of the pointee type ending at a guard page; some "scalar" pointers are per-lane
// arrays (V_PERM_B32 uniform, V_CNDMASK inplace, V_ADD_LSHL s_v), so a single variable would
// overflow. Const pointer inputs are copied to the end of a page followed by a guard page.
//
// Per entry, in a forked child:
//   - modes 0..7 x NSET input sets: rc, a hash of all outputs, a hash without status outputs,
//     and the written extent. Outputs are initialized to CANARY1 (the hashed run), then to
//     CANARY2 (complementary bits, so status bits ORed into CANARY1 still show) and to a
//     distinct value per output word (so swaps and copies between outputs still show);
//   - read extents of every input operand in modes 0 and 7: the smallest k such that pointing
//     VGPR slots >= k (or pointer-input elements >= k) at the guard page does not fault;
//   - rc with each control bit set alone: instruction-flag-like parameter bits 0..63 and
//     flags bits 19..29, in modes 0 and 2.
// A fault inside a call is caught with sigsetjmp/siglongjmp and reported as rc = -signal.
#ifndef PROBE_RUNTIME_H_
#define PROBE_RUNTIME_H_

#include <inttypes.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum {
  NSLOT = 32,  // VGPR pointers per operand covered by the contract
  NPTR = 40,   // pointer-array length; slots NSLOT.. address the guard page
  NWORD = 64,  // uint32_t lane words per VGPR buffer
  NELEM = 256, // elements per pointer-output buffer
  MAXV = 8,    // VGPR operands per entry
  MAXS = 8,    // pointer outputs per entry
  MAXP = 4,    // const pointer inputs per entry
  MAXI = 8,    // value inputs per entry
  MAXOP = 12,  // operands per entry (excluding flags, exec and the control parameter)
  NSET = 8,
  NMODE = 8,
  NFLAG = 11,  // flags bits 19..29
  PCAP = 8192, // bytes per pointer-input buffer
  TIMEOUT_S = 900,
};

static const uint32_t CANARY1 = 0xA5A5A5A5u, CANARY2 = 0x5A5A5A5Au, DISTINCT = 0;

// The initial value of word `index` of output operand `op` under a canary pattern.
// DISTINCT gives every word of every operand a different value (murmur3 finalizer), in both
// 16-bit halves, so that swapped halves are seen too.
static uint32_t canary_at(uint32_t canary, int op, int index) {
  if (canary != DISTINCT) {
    return canary;
  }
  uint32_t h = (uint32_t)op << 20 ^ (uint32_t)index ^ 0x5bd1e995u;
  h = (h ^ h >> 16) * 0x85ebca6bu;
  h = (h ^ h >> 13) * 0xc2b2ae35u;
  return h ^ h >> 16;
}

enum kind { K_VIN, K_VOUT, K_SOUT, K_STATUS, K_PIN, K_SIN };
static const char *const KIND_NAME[] = {"vin", "vout", "sout", "status", "pin", "sin"};

// Value shapes keep inputs inside documented domains; pointer shapes describe the pointee.
enum shape {
  RAW,       // value from the stream, truncated to the parameter width
  VCOUNT,    // VGPR file size for V_MOVREL*: NSLOT
  SDCOUNT,   // SGPR destination count for S_MOVREL*: 108 (excludes TTMPs)
  SACOUNT,   // SGPR source count for S_MOVREL*: 124 (SGPRs, VCC, TTMP0..15)
  BASE,      // register base index: v & 15
  BASE_EVEN, // B64 scalar base index: v & 14
  M0,        // relative offset: v & 15
  M0_2,      // RELSD_2 packed offsets M0[9:0] / M0[25:16]: v & 0x000f000f
  STRIDE,    // BVH node stride: 128 bytes (Box32 records)
  U32ARR,    // const uint32_t *: 256 words
  NODES,     // const void * BVH nodes: 64 records of 128 bytes
  RAYS,      // const rj_arith_bvh_ray *: 64 rays
  BVHCTL,    // const rj_arith_bvh_controls *: one record in range
  GRAD,      // const rj_arith_image_gradients *: 16 quads
  LODCTL,    // const rj_arith_image_lod_controls *: one record in range
};

typedef struct {
  const char *name;
  uint8_t kind, shape, size, slot; // size: pointee bytes (SOUT/STATUS) or value bytes (SIN)
} operand;

typedef struct {
  const char *name;
  int (*call)(uint64_t flags, uint64_t ctrl);
  const char *ctrl; // instruction-flag-like parameter receiving ctrl, or NULL
  int nop;
  operand op[MAXOP];
} entry;

extern const entry ENTRIES[];
extern const int NENTRY;

#define EXEC32 ((uint32_t)0xffffffffu)
#define EXEC64 (~(uint64_t)0)

static uint32_t *VBUF[MAXV];
static uint32_t *VP[MAXV][NPTR];
static unsigned char *SEND[MAXS], *SP[MAXS];
static unsigned char *PEND[MAXP], *PP[MAXP];
static uint64_t PDATA[MAXP][PCAP / 8];
static size_t PSIZE[MAXP], PELEM[MAXP];
static uint64_t VAL[MAXI];
static uint32_t *GUARD;

// ---- input sets -------------------------------------------------------------------------

static const struct {
  const char *name;
  int fill;
  uint32_t value; // minstd_rand seed, or the constant every input word takes
} SETS[NSET] = {
    {"rand1", 0, 1},          {"rand2", 0, 2},     {"rand3", 0, 3},    {"qnan", 1, 0x7fc00000u},
    {"snan", 1, 0x7f800001u}, {"denorm", 1, 1u},   {"zero", 1, 0u},    {"ones", 1, 0xffffffffu},
};

static uint32_t STATE, FILLVAL;
static int FILLING;

static void select_set(int set) {
  FILLING = SETS[set].fill;
  FILLVAL = SETS[set].value;
  STATE = SETS[set].value;
}

static uint32_t next32(void) { // std::minstd_rand, two draws for 32 bits (as gen_bitop3.c)
  if (FILLING) {
    return FILLVAL;
  }
  uint32_t hi = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static uint64_t next64(void) {
  uint64_t hi = next32();
  return hi << 32 | next32();
}

static float next_float(void) {
  uint32_t v = next32();
  float f;
  memcpy(&f, &v, sizeof f);
  return f;
}

static uint64_t shape_value(const operand *o) {
  uint64_t v = o->size == 8 ? next64() : next32();
  switch (o->shape) {
  case VCOUNT: return NSLOT;
  case SDCOUNT: return 108;
  case SACOUNT: return 124;
  case BASE: return v & 15;
  case BASE_EVEN: return v & 14;
  case M0: return v & 15;
  case M0_2: return v & 0x000f000fu;
  case STRIDE: return 128;
  default: return o->size == 2 ? (v & 0xffff) : o->size == 4 ? (v & 0xffffffffu) : v;
  }
}

static void fill_pin(const operand *o) {
  unsigned char *p = (unsigned char *)PDATA[o->slot];
  size_t size = 0, elem = 0;
  switch (o->shape) {
  case U32ARR:
  case NODES:
    elem = o->shape == U32ARR ? 4 : 128;
    size = o->shape == U32ARR ? 256 * 4 : 64 * 128;
    for (size_t i = 0; i < size; i += 4) {
      uint32_t v = next32();
      memcpy(p + i, &v, 4);
    }
    break;
  case RAYS:
    elem = sizeof(rj_arith_bvh_ray);
    size = 64 * elem;
    for (int lane = 0; lane < 64; ++lane) {
      rj_arith_bvh_ray r;
      memset(&r, 0, sizeof r);
      for (int i = 0; i < 3; ++i) r.origin[i] = next_float();
      for (int i = 0; i < 3; ++i) r.direction[i] = next_float();
      for (int i = 0; i < 3; ++i) r.inverse[i] = next_float();
      r.extent = next_float();
      r.flags = next32();
      r.node_type = next32() % 8; // tags 0..7 (graphics.h)
      memcpy(p + lane * elem, &r, sizeof r);
    }
    break;
  case BVHCTL: {
    rj_arith_bvh_controls c; // grow 0..255, sort 0..3, other fields 0/1 (graphics.h)
    c.grow = next32() % 256;
    c.sort = next32() % 4;
    c.sort_enabled = next32() & 1;
    c.barycentrics = next32() & 1;
    c.pointer_flags = next32() & 1;
    elem = size = sizeof c;
    memcpy(p, &c, sizeof c);
    break;
  }
  case GRAD:
    elem = sizeof(rj_arith_image_gradients);
    size = 16 * elem;
    for (int q = 0; q < 16; ++q) {
      rj_arith_image_gradients g;
      memset(&g, 0, sizeof g);
      for (int i = 0; i < 3; ++i) g.dx[i] = (double)(int32_t)next32() / 256.0;
      for (int i = 0; i < 3; ++i) g.dy[i] = (double)(int32_t)next32() / 256.0;
      g.unbounded = next32() & 1; // rounding stays zero: no cube unfolding ties
      memcpy(p + q * elem, &g, sizeof g);
    }
    break;
  case LODCTL: {
    // Extents positive, dimensions 1..3, anisotropy 0 or a power of two <= 16,
    // first_level <= last_level, mip_filter 0..2, perf_mip 0..15, perf_mod 0..7.
    static const uint32_t aniso[] = {0, 1, 2, 4, 8, 16};
    rj_arith_image_lod_controls c;
    memset(&c, 0, sizeof c);
    for (int i = 0; i < 3; ++i) c.extents[i] = 1 + next32() % 16384;
    c.dimensions = 1 + next32() % 3;
    c.max_anisotropy = aniso[next32() % 6];
    c.bias = (double)(int32_t)next32() / 67108864.0;
    c.min_lod = (next32() % 4096) / 256.0;
    c.max_lod = c.min_lod + (next32() % 4096) / 256.0;
    c.resident_min_lod = (next32() % 4096) / 256.0;
    c.first_level = next32() % 16;
    c.last_level = c.first_level + next32() % 16;
    c.mip_filter = next32() % 3;
    c.perf_mip = next32() % 16;
    c.perf_mod = next32() % 8;
    elem = size = sizeof c;
    memcpy(p, &c, sizeof c);
    break;
  }
  default: abort();
  }
  PSIZE[o->slot] = size;
  PELEM[o->slot] = elem;
}

// Copy the first k elements of a pointer input so that element k starts at the guard page.
static void place_pin(int slot, size_t k) {
  PP[slot] = PEND[slot] - k * PELEM[slot];
  memcpy(PP[slot], PDATA[slot], k * PELEM[slot]);
}

// Inputs are drawn in parameter order: VGPR inputs slot-major (NSLOT x NWORD words), values,
// then pointer inputs element by element.
static void fill_inputs(const entry *e, int set) {
  select_set(set);
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind == K_VIN) {
      for (int w = 0; w < NSLOT * NWORD; ++w) VBUF[o->slot][w] = next32();
    } else if (o->kind == K_SIN) {
      VAL[o->slot] = shape_value(o);
    } else if (o->kind == K_PIN) {
      fill_pin(o);
      place_pin(o->slot, PSIZE[o->slot] / PELEM[o->slot]);
    }
  }
}

static void init_outputs(const entry *e, uint32_t canary) {
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind == K_VOUT) {
      for (int w = 0; w < NSLOT * NWORD; ++w) VBUF[o->slot][w] = canary_at(canary, i, w);
    } else if (o->kind == K_SOUT || o->kind == K_STATUS) {
      for (int j = 0; j < NELEM * o->size; j += 4) {
        const uint32_t v = canary_at(canary, i, j / 4);
        memcpy(SP[o->slot] + j, &v, 4);
      }
    }
  }
}

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
  const unsigned char *b = p;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

// Hash every output operand in full; with_status = 0 skips status outputs.
static uint64_t hash_outputs(const entry *e, int with_status) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind == K_VOUT) {
      h = fnv(h, VBUF[o->slot], NSLOT * NWORD * 4);
    } else if (o->kind == K_SOUT || (o->kind == K_STATUS && with_status)) {
      h = fnv(h, SP[o->slot], (size_t)NELEM * o->size);
    }
  }
  return h;
}

typedef struct {
  int rc[NSET];
  uint64_t h[NSET], n[NSET];
  int w[MAXOP], wl[MAXOP]; // per operand: VGPRs (or elements) written, lanes written
  int em;                  // an error return changed an output
  int nd;                  // the canary runs returned different rc
} mode_result;

// Record which output words differ from the canary; return whether anything changed.
static int note_writes(const entry *e, uint32_t canary, mode_result *m) {
  int changed = 0;
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind == K_VOUT) {
      const uint32_t *b = VBUF[o->slot];
      for (int s = 0; s < NSLOT; ++s) {
        for (int l = 0; l < NWORD; ++l) {
          if (b[s * NWORD + l] != canary_at(canary, i, s * NWORD + l)) {
            changed = 1;
            if (s + 1 > m->w[i]) m->w[i] = s + 1;
            if (l + 1 > m->wl[i]) m->wl[i] = l + 1;
          }
        }
      }
    } else if (o->kind == K_SOUT || o->kind == K_STATUS) {
      for (int j = 0; j < NELEM; ++j) {
        for (int k = 0; k < o->size; k += 4) {
          uint32_t v;
          memcpy(&v, SP[o->slot] + j * o->size + k, 4);
          if (v != canary_at(canary, i, (j * o->size + k) / 4)) {
            changed = 1;
            if (j + 1 > m->w[i]) m->w[i] = j + 1;
          }
        }
      }
    }
  }
  return changed;
}

// ---- fault capture ----------------------------------------------------------------------

static sigjmp_buf JB;
static volatile sig_atomic_t ARMED;

static void on_signal(int sig) {
  if (ARMED) {
    ARMED = 0;
    siglongjmp(JB, sig);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

static int invoke(const entry *e, uint64_t flags, uint64_t ctrl) {
  int sig = sigsetjmp(JB, 1);
  if (sig) {
    return -sig;
  }
  ARMED = 1;
  int rc = e->call(flags, ctrl);
  ARMED = 0;
  return rc;
}

// ---- extents ----------------------------------------------------------------------------

// Smallest k such that guarding VGPR slots >= k of operand o does not fault; -1 if the
// unguarded call faults. Inputs must already be filled.
static int vin_extent(const entry *e, const operand *o, uint64_t flags) {
  init_outputs(e, CANARY1);
  if (invoke(e, flags, 0) < 0) {
    return -1;
  }
  int lo = 0, hi = NSLOT;
  while (lo < hi) {
    int k = (lo + hi) / 2;
    for (int s = k; s < NSLOT; ++s) VP[o->slot][s] = GUARD;
    init_outputs(e, CANARY1);
    int rc = invoke(e, flags, 0);
    for (int s = k; s < NSLOT; ++s) VP[o->slot][s] = VBUF[o->slot] + s * NWORD;
    if (rc < 0) {
      lo = k + 1;
    } else {
      hi = k;
    }
  }
  return lo;
}

// The same in pointee elements for a const pointer input.
static int pin_extent(const entry *e, const operand *o, uint64_t flags) {
  const size_t cap = PSIZE[o->slot] / PELEM[o->slot];
  init_outputs(e, CANARY1);
  if (invoke(e, flags, 0) < 0) {
    return -1;
  }
  size_t lo = 0, hi = cap;
  while (lo < hi) {
    size_t k = (lo + hi) / 2;
    place_pin(o->slot, k);
    init_outputs(e, CANARY1);
    int rc = invoke(e, flags, 0);
    if (rc < 0) {
      lo = k + 1;
    } else {
      hi = k;
    }
  }
  place_pin(o->slot, cap);
  return (int)lo;
}

// ---- per-entry probe --------------------------------------------------------------------

static void put_hash(FILE *f, uint64_t h) { fprintf(f, "\"%012" PRIx64 "\"", h >> 16); }

static void put_ints(FILE *f, const int *v, int n) {
  fputc('[', f);
  for (int i = 0; i < n; ++i) fprintf(f, "%s%d", i ? "," : "", v[i]);
  fputc(']', f);
}

static void probe_entry(int idx, FILE *f) {
  const entry *e = &ENTRIES[idx];
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind == K_SOUT || o->kind == K_STATUS) SP[o->slot] = SEND[o->slot] - (size_t)NELEM * o->size;
  }
  static mode_result M[NMODE];
  memset(M, 0, sizeof M);
  init_outputs(e, CANARY1);
  const uint64_t h0 = hash_outputs(e, 1), n0 = hash_outputs(e, 0);
  for (int mode = 0; mode < NMODE; ++mode) {
    mode_result *m = &M[mode];
    const uint64_t flags = (uint64_t)mode << 16;
    for (int set = 0; set < NSET; ++set) {
      fill_inputs(e, set);
      init_outputs(e, CANARY1);
      int rc = invoke(e, flags, 0);
      m->rc[set] = rc;
      m->h[set] = hash_outputs(e, 1);
      m->n[set] = hash_outputs(e, 0);
      if (note_writes(e, CANARY1, m) && rc != 0) m->em = 1;
      for (int run = 0; run < 2; ++run) {
        const uint32_t canary = run ? DISTINCT : CANARY2;
        fill_inputs(e, set);
        init_outputs(e, canary);
        int rc2 = invoke(e, flags, 0);
        if (note_writes(e, canary, m) && rc2 != 0) m->em = 1;
        if (rc2 != rc) m->nd = 1;
      }
    }
  }

  fprintf(f, "{\"i\":%d,\"entry\":\"%s\",\"ctrl\":", idx, e->name);
  if (e->ctrl) {
    fprintf(f, "\"%s\"", e->ctrl);
  } else {
    fputs("null", f);
  }
  fputs(",\"ops\":[", f);
  for (int i = 0; i < e->nop; ++i) {
    fprintf(f, "%s[\"%s\",\"%s\",%d]", i ? "," : "", e->op[i].name, KIND_NAME[e->op[i].kind],
            e->op[i].size);
  }
  fputs("],\"h0\":", f);
  put_hash(f, h0);
  fputs(",\"n0\":", f);
  put_hash(f, n0);
  fputs(",\"modes\":[", f);
  for (int mode = 0; mode < NMODE; ++mode) {
    const mode_result *m = &M[mode];
    fprintf(f, "%s{\"rc\":", mode ? "," : "");
    put_ints(f, m->rc, NSET);
    fputs(",\"h\":[", f);
    for (int s = 0; s < NSET; ++s) {
      if (s) fputc(',', f);
      put_hash(f, m->h[s]);
    }
    fputs("],\"n\":[", f);
    for (int s = 0; s < NSET; ++s) {
      if (s) fputc(',', f);
      put_hash(f, m->n[s]);
    }
    fputs("],\"w\":{", f);
    int first = 1;
    for (int i = 0; i < e->nop; ++i) {
      const operand *o = &e->op[i];
      if (o->kind == K_VOUT || o->kind == K_SOUT || o->kind == K_STATUS) {
        fprintf(f, "%s\"%s\":%d", first ? "" : ",", o->name, m->w[i]);
        first = 0;
      }
    }
    fputs("},\"wl\":{", f);
    first = 1;
    for (int i = 0; i < e->nop; ++i) {
      if (e->op[i].kind == K_VOUT) {
        fprintf(f, "%s\"%s\":%d", first ? "" : ",", e->op[i].name, m->wl[i]);
        first = 0;
      }
    }
    fprintf(f, "},\"em\":%d,\"nd\":%d}", m->em, m->nd);
  }

  // Read extents per input operand and input set, in mode 0 and mode 7, default controls.
  static const int extent_modes[] = {0, 7};
  fputs("],\"rx\":{", f);
  for (int mi = 0; mi < 2; ++mi) {
    const uint64_t flags = (uint64_t)extent_modes[mi] << 16;
    fprintf(f, "%s\"%d\":{", mi ? "," : "", extent_modes[mi]);
    int first = 1;
    for (int i = 0; i < e->nop; ++i) {
      const operand *o = &e->op[i];
      if (o->kind != K_VIN && o->kind != K_PIN) continue;
      int ext[NSET];
      for (int set = 0; set < NSET; ++set) {
        fill_inputs(e, set);
        ext[set] = o->kind == K_VIN ? vin_extent(e, o, flags) : pin_extent(e, o, flags);
      }
      fprintf(f, "%s\"%s\":", first ? "" : ",", o->name);
      put_ints(f, ext, NSET);
      first = 0;
    }
    fputc('}', f);
  }

  // Control bits set alone, on input set rand1, in modes 0 and 2.
  static const int control_modes[] = {0, 2};
  fputs("},\"cc\":{", f);
  for (int mi = 0; mi < 2; ++mi) {
    const uint64_t flags = (uint64_t)control_modes[mi] << 16;
    int ci[64], cf[NFLAG];
    if (e->ctrl) {
      for (int bit = 0; bit < 64; ++bit) {
        fill_inputs(e, 0);
        init_outputs(e, CANARY1);
        ci[bit] = invoke(e, flags, 1ull << bit);
      }
    }
    for (int bit = 0; bit < NFLAG; ++bit) {
      fill_inputs(e, 0);
      init_outputs(e, CANARY1);
      cf[bit] = invoke(e, flags | 1ull << (19 + bit), 0);
    }
    fprintf(f, "%s\"%d\":{\"i\":", mi ? "," : "", control_modes[mi]);
    if (e->ctrl) {
      put_ints(f, ci, 64);
    } else {
      fputs("null", f);
    }
    fputs(",\"f\":", f);
    put_ints(f, cf, NFLAG);
    fputc('}', f);
  }
  fputs("}}\n", f);
}

// ---- process structure ------------------------------------------------------------------

// Map RW pages for `bytes` followed by one PROT_NONE page; return the guard page address.
static unsigned char *guarded(size_t bytes) {
  const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  const size_t rw = (bytes + page - 1) / page * page;
  unsigned char *p = mmap(NULL, rw + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED || mprotect(p + rw, page, PROT_NONE) != 0) {
    perror("mmap");
    exit(2);
  }
  return p + rw;
}

static void setup_storage(void) {
  GUARD = (uint32_t *)guarded(0);
  for (int v = 0; v < MAXV; ++v) {
    VBUF[v] = (uint32_t *)(guarded(NSLOT * NWORD * 4) - NSLOT * NWORD * 4);
    for (int s = 0; s < NPTR; ++s) VP[v][s] = s < NSLOT ? VBUF[v] + s * NWORD : GUARD;
  }
  for (int s = 0; s < MAXS; ++s) SEND[s] = guarded(NELEM * 8);
  for (int p = 0; p < MAXP; ++p) PEND[p] = guarded(PCAP);
  static char altstack[1 << 16];
  stack_t ss = {.ss_sp = altstack, .ss_size = sizeof altstack, .ss_flags = 0};
  sigaltstack(&ss, NULL);
  static const int sigs[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT, SIGTRAP};
  for (size_t i = 0; i < sizeof sigs / sizeof sigs[0]; ++i) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sa.sa_flags = SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(sigs[i], &sa, NULL);
  }
}

static void write_all(const char *buf, size_t len) {
  while (len) {
    ssize_t n = write(1, buf, len);
    if (n <= 0) exit(3);
    buf += n;
    len -= (size_t)n;
  }
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--count") == 0) {
    printf("%d\n", NENTRY);
    return 0;
  }
  if (argc != 3) {
    fprintf(stderr, "usage: %s START END | --count\n", argv[0]);
    return 2;
  }
  int start = atoi(argv[1]), end = atoi(argv[2]);
  if (end > NENTRY) end = NENTRY;
  setup_storage();
  for (int idx = start; idx < end; ++idx) {
    pid_t pid = fork();
    if (pid == 0) {
      alarm(TIMEOUT_S);
      char *buf = NULL;
      size_t len = 0;
      FILE *f = open_memstream(&buf, &len);
      probe_entry(idx, f);
      fclose(f);
      write_all(buf, len);
      _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      char line[512];
      int n = snprintf(line, sizeof line, "{\"i\":%d,\"entry\":\"%s\",\"crash\":\"%s %d\"}\n", idx,
                       ENTRIES[idx].name, WIFSIGNALED(status) ? "signal" : "exit",
                       WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
      write_all(line, (size_t)n);
    }
  }
  return 0;
}

#endif // PROBE_RUNTIME_H_
