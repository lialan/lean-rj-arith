// SPDX-License-Identifier: MIT
// M8 probe runtime: operand storage, input sets, fault capture, extent measurement and raw
// JSONL output. Included once by the generated oracle/probe/probe.c, which defines ENTRIES
// (one call adapter per arithmetic entry point, CPU level 0 = baseline).
//
// Usage: probe START END   probe ENTRIES[START, END), one JSON line per entry
//        probe --count     print the number of entries
//
// Storage. Every VGPR operand is an array of NPTR pointers ending at a guard page: slots
// 0..31 address separate 64-word buffers, slots 32..NPTR-1 address a PROT_NONE page, and
// slot NPTR itself faults. Pointer outputs (scalar and status) are NELEM elements of the
// pointee type ending at a guard page; some "scalar" pointers are per-lane arrays
// (V_PERM_B32 uniform, V_CNDMASK inplace, V_ADD_LSHL s_v), so a single variable would
// overflow. Const pointer inputs are copied to the end of a page followed by a guard page.
// In modes 0..2 every status pointer is a PROT_NONE page (the contract says those modes never
// access status storage); an access is recorded and the call repeated with real storage.
//
// Per entry, in a forked child (output passed back through a pipe, so a dying child never
// leaves a partial line):
//   - modes 0..7 x NSET input sets: rc, a hash of all outputs, a hash without status outputs,
//     and the written extent. Outputs are initialized to CANARY1 (the hashed run), then to
//     CANARY2 (complementary bits, so status bits ORed into CANARY1 still show) and to a
//     distinct value per output word (so swaps and copies between outputs still show);
//   - in/out detection, modes 0..7 x NSET: outputs seeded from the input-set stream (run A,
//     also hashed), then each output operand alone complemented (run B); the operand is read
//     if rc or any word written in either run differs between A and B;
//   - read extents of every input operand in modes 0 and 7: the smallest k such that pointing
//     VGPR slots >= k (or pointer-input elements >= k) at the guard page does not fault; for
//     read output operands the same guard-page extent (which also catches writes, so it is
//     the access extent) and a value extent (smallest k such that complementing the initial
//     contents of slots/elements >= k changes nothing);
//   - rc with each control bit set alone: instruction-flag-like parameter bits 0..63 and
//     flags bits 19..29, in modes 0 and 2, checking that errors leave outputs unchanged.
// A fault inside a call is caught with sigsetjmp/siglongjmp and reported as rc = -signal.
#ifndef PROBE_RUNTIME_H_
#define PROBE_RUNTIME_H_

#include <errno.h>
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
  OUTW = NSLOT * NWORD, // snapshot words per output operand (>= NELEM * 8 / 4)
  MAXV = 8,    // VGPR operands per entry
  MAXS = 8,    // pointer outputs per entry
  MAXP = 4,    // const pointer inputs per entry
  MAXI = 8,    // value inputs per entry
  MAXOP = 12,  // operands per entry (excluding flags, exec and the control parameter)
  NSET = 8,
  NMODE = 8,
  NFLAG = 11,  // flags bits 19..29
  PCAP = 8192, // bytes per pointer-input buffer
  TIMEOUT_S = 60,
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

static size_t PAGE;
static uint32_t *VBUF[MAXV];
static uint32_t **VP[MAXV]; // NPTR pointers each, ending at a guard page
static unsigned char *SEND[MAXS], *SP[MAXS];
static unsigned char *PEND[MAXP], *PP[MAXP];
static uint64_t PDATA[MAXP][PCAP / 8];
static size_t PSIZE[MAXP], PELEM[MAXP];
static uint64_t VAL[MAXI];
static uint32_t *GUARD;       // VGPR slots past the contract and extent probes
static unsigned char *SGUARD; // status pointers in modes 0..2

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

static uint32_t next32(void) { // std::minstd_rand, two draws for 32 bits (as gen_bitop3.c)
  if (FILLING) {
    return FILLVAL;
  }
  uint32_t hi = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

// Seeds 1..3 make minstd's first state < 2^18, so the first word would be tiny (a denormal
// as FP32); discard four words before use.
static void select_set(int set) {
  FILLING = SETS[set].fill;
  FILLVAL = SETS[set].value;
  STATE = SETS[set].value;
  for (int i = 0; i < 4; ++i) next32();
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
    // graphics.h: extents positive, dimensions 1..3, anisotropy 0 or a power of two <= 16,
    // first_level <= last_level, mip_filter 0..2; other fields in their decoded descriptor
    // ranges (rocjitsu image_resource.h / image_sampler.h): extents 14-bit + 1, levels 4-bit,
    // LOD bias signed 14-bit fixed8, min/max/resident LOD unsigned 12-bit fixed8 with
    // max >= min, perf_mip 0..15, perf_mod 0..7.
    static const uint32_t aniso[] = {0, 1, 2, 4, 8, 16};
    rj_arith_image_lod_controls c;
    memset(&c, 0, sizeof c);
    for (int i = 0; i < 3; ++i) c.extents[i] = 1 + next32() % 16384;
    c.dimensions = 1 + next32() % 3;
    c.max_anisotropy = aniso[next32() % 6];
    c.bias = (double)((int32_t)(next32() << 18) >> 18) / 256.0;
    const uint32_t min_lod = next32() % 4096;
    c.min_lod = min_lod / 256.0;
    c.max_lod = (min_lod + next32() % (4096 - min_lod)) / 256.0;
    c.resident_min_lod = (next32() % 4096) / 256.0;
    c.first_level = next32() % 16;
    c.last_level = c.first_level + next32() % (16 - c.first_level);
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

// ---- outputs ----------------------------------------------------------------------------

static int is_output(const operand *o) {
  return o->kind == K_VOUT || o->kind == K_SOUT || o->kind == K_STATUS;
}

// Output storage of an operand at its normal position (pointer outputs end at a guard page).
static unsigned char *out_base(const operand *o) {
  return o->kind == K_VOUT ? (unsigned char *)VBUF[o->slot]
                           : SEND[o->slot] - (size_t)NELEM * o->size;
}

static int out_words(const operand *o) { return o->kind == K_VOUT ? OUTW : NELEM * o->size / 4; }

static uint32_t SAVE[MAXOP][OUTW], INIT_A[MAXOP][OUTW], FINAL_A[MAXOP][OUTW],
    INIT_B[MAXOP][OUTW], FINAL_B[MAXOP][OUTW];

static void save_outputs(const entry *e, uint32_t dst[][OUTW]) {
  for (int i = 0; i < e->nop; ++i) {
    if (is_output(&e->op[i])) memcpy(dst[i], out_base(&e->op[i]), 4 * (size_t)out_words(&e->op[i]));
  }
}

static void load_outputs(const entry *e, uint32_t src[][OUTW]) {
  for (int i = 0; i < e->nop; ++i) {
    if (is_output(&e->op[i])) memcpy(out_base(&e->op[i]), src[i], 4 * (size_t)out_words(&e->op[i]));
  }
}

static void init_outputs(const entry *e, uint32_t canary) {
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (!is_output(o)) continue;
    for (int w = 0; w < out_words(o); ++w) {
      const uint32_t v = canary_at(canary, i, w);
      memcpy(out_base(o) + 4 * w, &v, 4);
    }
  }
}

// Seed VGPR and scalar outputs from the input-set stream (continuing after the inputs);
// status outputs keep CANARY1.
static void seed_outputs(const entry *e) {
  init_outputs(e, CANARY1);
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (o->kind != K_VOUT && o->kind != K_SOUT) continue;
    for (int w = 0; w < out_words(o); ++w) {
      const uint32_t v = next32();
      memcpy(out_base(o) + 4 * w, &v, 4);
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
    if (o->kind == K_VOUT || o->kind == K_SOUT || (o->kind == K_STATUS && with_status)) {
      h = fnv(h, out_base(o), 4 * (size_t)out_words(o));
    }
  }
  return h;
}

// Output words changed by any canary run of the current (mode, input set).
static uint8_t WM[MAXOP][OUTW];

typedef struct {
  int rc[NSET], rs[NSET];        // rc with canary outputs, with stream-seeded outputs
  uint64_t h[NSET], n[NSET];     // canary-run hashes: all outputs, without status
  uint64_t hs[NSET], ns[NSET];   // seeded-run hashes
  int w[MAXOP], wl[MAXOP];       // per operand: VGPRs (or elements) written, lanes written
  int ro[MAXOP];                 // per output operand: its initial contents are read
  int em;                        // an error return changed an output
  int nd;                        // the canary runs returned different rc
} mode_result;

// Record which output words differ from the canary; return whether anything changed.
static int note_writes(const entry *e, uint32_t canary, mode_result *m) {
  int changed = 0;
  for (int i = 0; i < e->nop; ++i) {
    const operand *o = &e->op[i];
    if (!is_output(o)) continue;
    const unsigned char *b = out_base(o);
    for (int w = 0; w < out_words(o); ++w) {
      uint32_t v;
      memcpy(&v, b + 4 * w, 4);
      if (v == canary_at(canary, i, w)) continue;
      changed = 1;
      WM[i][w] = 1;
      const int unit = o->kind == K_VOUT ? w / NWORD : w * 4 / o->size;
      if (unit + 1 > m->w[i]) m->w[i] = unit + 1;
      if (o->kind == K_VOUT && w % NWORD + 1 > m->wl[i]) m->wl[i] = w % NWORD + 1;
    }
  }
  return changed;
}

// Whether two runs (initial a/b, final fa/fb) differ in any written word: one changed by
// either run or by a canary run (WM), so that an accumulator whose result equals its initial
// value (A*B underflowing next to D) still counts.
static int written_differs(const entry *e, uint32_t a[][OUTW], uint32_t fa[][OUTW],
                           uint32_t b[][OUTW], uint32_t fb[][OUTW]) {
  for (int i = 0; i < e->nop; ++i) {
    if (!is_output(&e->op[i])) continue;
    for (int w = 0; w < out_words(&e->op[i]); ++w) {
      if ((WM[i][w] || fa[i][w] != a[i][w] || fb[i][w] != b[i][w]) && fa[i][w] != fb[i][w]) {
        return 1;
      }
    }
  }
  return 0;
}

// ---- fault capture ----------------------------------------------------------------------

static sigjmp_buf JB;
static volatile sig_atomic_t ARMED;
static volatile uintptr_t FAULT_ADDR;
static unsigned STATUS_ACCESS; // bitmask of modes in which a status pointer was accessed

static void on_signal(int sig, siginfo_t *si, void *uc) {
  (void)uc;
  if (ARMED) {
    ARMED = 0;
    FAULT_ADDR = (uintptr_t)si->si_addr;
    siglongjmp(JB, sig);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

static int call_once(const entry *e, uint64_t flags, uint64_t ctrl) {
  int sig = sigsetjmp(JB, 1);
  if (sig) {
    return -sig;
  }
  ARMED = 1;
  int rc = e->call(flags, ctrl);
  ARMED = 0;
  return rc;
}

// Call an entry. In modes 0..2 status pointers address SGUARD; an access is recorded in
// STATUS_ACCESS and the call is repeated from the same outputs with real status storage.
static int invoke(const entry *e, uint64_t flags, uint64_t ctrl) {
  const unsigned mode = (unsigned)(flags >> 16) & 7;
  int status = 0;
  for (int i = 0; i < e->nop; ++i) status |= e->op[i].kind == K_STATUS;
  if (!status || mode > 2) {
    return call_once(e, flags, ctrl);
  }
  save_outputs(e, SAVE);
  unsigned char *kept[MAXS];
  for (int i = 0; i < e->nop; ++i) {
    if (e->op[i].kind == K_STATUS) {
      kept[e->op[i].slot] = SP[e->op[i].slot];
      SP[e->op[i].slot] = SGUARD;
    }
  }
  FAULT_ADDR = 0;
  int rc = call_once(e, flags, ctrl);
  for (int i = 0; i < e->nop; ++i) {
    if (e->op[i].kind == K_STATUS) SP[e->op[i].slot] = kept[e->op[i].slot];
  }
  if (rc < 0 && FAULT_ADDR - (uintptr_t)SGUARD < PAGE) {
    STATUS_ACCESS |= 1u << mode;
    load_outputs(e, SAVE);
    rc = call_once(e, flags, ctrl);
  }
  return rc;
}

// Canary runs of one (mode, input set): fill WM and accumulate write extents into m.
static void canary_runs(const entry *e, int set, uint64_t flags, mode_result *m) {
  memset(WM, 0, sizeof WM);
  static const uint32_t canaries[] = {CANARY1, CANARY2, DISTINCT};
  for (int run = 0; run < 3; ++run) {
    fill_inputs(e, set);
    init_outputs(e, canaries[run]);
    const int rc = invoke(e, flags, 0);
    if (run == 0) {
      m->rc[set] = rc;
      m->h[set] = hash_outputs(e, 1);
      m->n[set] = hash_outputs(e, 0);
    } else if (rc != m->rc[set]) {
      m->nd = 1;
    }
    if (note_writes(e, canaries[run], m) && rc != 0) m->em = 1;
  }
}

// ---- extents ----------------------------------------------------------------------------

// Smallest k such that guarding VGPR slots >= k of operand o does not fault; -1 if the
// unguarded call faults. Inputs (and outputs, via init) must already be set up.
static int vgpr_guard_extent(const entry *e, const operand *o, uint64_t flags,
                             void (*init)(const entry *)) {
  init(e);
  if (invoke(e, flags, 0) < 0) {
    return -1;
  }
  int lo = 0, hi = NSLOT;
  while (lo < hi) {
    int k = (lo + hi) / 2;
    init(e);
    for (int s = k; s < NSLOT; ++s) VP[o->slot][s] = GUARD;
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

static void init_canary(const entry *e) { init_outputs(e, CANARY1); }
static void init_seeded(const entry *e) { load_outputs(e, INIT_A); }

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

// Guard extent of a pointer output in elements, from the seeded initial contents INIT_A.
static int sout_guard_extent(const entry *e, int i, uint64_t flags) {
  const operand *o = &e->op[i];
  load_outputs(e, INIT_A);
  if (invoke(e, flags, 0) < 0) {
    return -1;
  }
  int lo = 0, hi = NELEM;
  while (lo < hi) {
    int k = (lo + hi) / 2;
    load_outputs(e, INIT_A);
    SP[o->slot] = SEND[o->slot] - (size_t)k * o->size;
    memcpy(SP[o->slot], INIT_A[i], (size_t)k * o->size);
    int rc = invoke(e, flags, 0);
    SP[o->slot] = out_base(o);
    if (rc < 0) {
      lo = k + 1;
    } else {
      hi = k;
    }
  }
  return lo;
}

// Smallest k such that complementing the initial contents of units >= k (VGPRs or elements)
// of output operand i changes no rc and no written word, relative to run A (INIT_A/FINAL_A).
static int value_extent(const entry *e, int i, uint64_t flags, int set, int rc_a) {
  const operand *o = &e->op[i];
  const int units = o->kind == K_VOUT ? NSLOT : NELEM, per = out_words(o) / units;
  int lo = 0, hi = units;
  while (lo < hi) {
    int k = (lo + hi) / 2;
    fill_inputs(e, set);
    memcpy(INIT_B, INIT_A, sizeof INIT_B);
    for (int w = k * per; w < out_words(o); ++w) INIT_B[i][w] = ~INIT_B[i][w];
    load_outputs(e, INIT_B);
    int rc = invoke(e, flags, 0);
    save_outputs(e, FINAL_B);
    if (rc != rc_a || written_differs(e, INIT_A, FINAL_A, INIT_B, FINAL_B)) {
      lo = k + 1;
    } else {
      hi = k;
    }
  }
  return lo;
}

// Run A: outputs seeded from the stream; returns its rc and leaves INIT_A/FINAL_A.
static int seeded_run(const entry *e, int set, uint64_t flags) {
  fill_inputs(e, set);
  seed_outputs(e);
  save_outputs(e, INIT_A);
  int rc = invoke(e, flags, 0);
  save_outputs(e, FINAL_A);
  return rc;
}

// ---- per-entry probe --------------------------------------------------------------------

static void put_hash(FILE *f, uint64_t h) { fprintf(f, "\"%012" PRIx64 "\"", h >> 16); }

static void put_ints(FILE *f, const int *v, int n) {
  fputc('[', f);
  for (int i = 0; i < n; ++i) fprintf(f, "%s%d", i ? "," : "", v[i]);
  fputc(']', f);
}

static void put_hashes(FILE *f, const char *key, const uint64_t *h) {
  fprintf(f, ",\"%s\":[", key);
  for (int s = 0; s < NSET; ++s) {
    if (s) fputc(',', f);
    put_hash(f, h[s]);
  }
  fputc(']', f);
}

// Per-operand map {"name": value} over operands selected by want.
static void put_op_map(FILE *f, const entry *e, const char *key, const int *v,
                       int (*want)(const operand *, int), int arg) {
  fprintf(f, ",\"%s\":{", key);
  int first = 1;
  for (int i = 0; i < e->nop; ++i) {
    if (!want(&e->op[i], arg)) continue;
    fprintf(f, "%s\"%s\":%d", first ? "" : ",", e->op[i].name, v[i]);
    first = 0;
  }
  fputc('}', f);
}

static int want_output(const operand *o, int arg) { (void)arg; return is_output(o); }
static int want_vout(const operand *o, int arg) { (void)arg; return o->kind == K_VOUT; }
static int want_inout(const operand *o, int arg) {
  (void)arg;
  return o->kind == K_VOUT || o->kind == K_SOUT;
}

static void probe_entry(int idx, FILE *f) {
  const entry *e = &ENTRIES[idx];
  for (int i = 0; i < e->nop; ++i) {
    if (e->op[i].kind == K_SOUT || e->op[i].kind == K_STATUS) SP[e->op[i].slot] = out_base(&e->op[i]);
  }
  static mode_result M[NMODE];
  memset(M, 0, sizeof M);
  init_outputs(e, CANARY1);
  const uint64_t h0 = hash_outputs(e, 1), n0 = hash_outputs(e, 0);
  for (int mode = 0; mode < NMODE; ++mode) {
    mode_result *m = &M[mode];
    const uint64_t flags = (uint64_t)mode << 16;
    for (int set = 0; set < NSET; ++set) {
      canary_runs(e, set, flags, m);
      // In/out detection: seeded run A, then each VGPR/scalar output complemented alone.
      const int rc_a = seeded_run(e, set, flags);
      m->rs[set] = rc_a;
      m->hs[set] = hash_outputs(e, 1);
      m->ns[set] = hash_outputs(e, 0);
      for (int i = 0; i < e->nop; ++i) {
        if (!want_inout(&e->op[i], 0)) continue;
        fill_inputs(e, set);
        memcpy(INIT_B, INIT_A, sizeof INIT_B);
        for (int w = 0; w < out_words(&e->op[i]); ++w) INIT_B[i][w] = ~INIT_B[i][w];
        load_outputs(e, INIT_B);
        int rc_b = invoke(e, flags, 0);
        save_outputs(e, FINAL_B);
        if (rc_b != rc_a || written_differs(e, INIT_A, FINAL_A, INIT_B, FINAL_B)) m->ro[i] = 1;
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
    put_hashes(f, "h", m->h);
    put_hashes(f, "n", m->n);
    fputs(",\"rs\":", f);
    put_ints(f, m->rs, NSET);
    put_hashes(f, "hs", m->hs);
    put_hashes(f, "ns", m->ns);
    put_op_map(f, e, "w", m->w, want_output, 0);
    put_op_map(f, e, "wl", m->wl, want_vout, 0);
    put_op_map(f, e, "ro", m->ro, want_inout, 0);
    fprintf(f, ",\"em\":%d,\"nd\":%d}", m->em, m->nd);
  }

  // Read extents per input operand and input set, in mode 0 and mode 7, default controls;
  // for read output operands, guard ("ox") and value ("ov") extents from seeded contents.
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
        ext[set] = o->kind == K_VIN ? vgpr_guard_extent(e, o, flags, init_canary)
                                    : pin_extent(e, o, flags);
      }
      fprintf(f, "%s\"%s\":", first ? "" : ",", o->name);
      put_ints(f, ext, NSET);
      first = 0;
    }
    fputc('}', f);
  }
  for (int kind = 0; kind < 2; ++kind) {
    fprintf(f, "},\"%s\":{", kind ? "ov" : "ox");
    for (int mi = 0; mi < 2; ++mi) {
      const int mode = extent_modes[mi];
      const uint64_t flags = (uint64_t)mode << 16;
      fprintf(f, "%s\"%d\":{", mi ? "," : "", mode);
      int first = 1;
      for (int i = 0; i < e->nop; ++i) {
        if (!want_inout(&e->op[i], 0) || !M[mode].ro[i]) continue;
        int ext[NSET];
        for (int set = 0; set < NSET; ++set) {
          mode_result scratch;
          memset(&scratch, 0, sizeof scratch);
          canary_runs(e, set, flags, &scratch);
          const int rc_a = seeded_run(e, set, flags);
          if (kind) {
            ext[set] = value_extent(e, i, flags, set, rc_a);
          } else {
            fill_inputs(e, set);
            ext[set] = e->op[i].kind == K_VOUT ? vgpr_guard_extent(e, &e->op[i], flags, init_seeded)
                                               : sout_guard_extent(e, i, flags);
          }
        }
        fprintf(f, "%s\"%s\":", first ? "" : ",", e->op[i].name);
        put_ints(f, ext, NSET);
        first = 0;
      }
      fputc('}', f);
    }
  }

  // Control bits set alone, on input set rand1, in modes 0 and 2. "b" is the rc with default
  // controls; "ce" lists bits (instruction bit n as n, flags bit n as 100 + n) whose error
  // return changed an output.
  static const int control_modes[] = {0, 2};
  fputs("},\"cc\":{", f);
  for (int mi = 0; mi < 2; ++mi) {
    const uint64_t flags = (uint64_t)control_modes[mi] << 16;
    int ci[64], cf[NFLAG], ce[64 + NFLAG], nce = 0;
    mode_result scratch;
    fill_inputs(e, 0);
    init_outputs(e, CANARY1);
    const int base = invoke(e, flags, 0);
    for (int bit = 0; bit < 64 + NFLAG; ++bit) {
      if (bit < 64 && !e->ctrl) continue;
      fill_inputs(e, 0);
      init_outputs(e, CANARY1);
      const int rc = bit < 64 ? invoke(e, flags, 1ull << bit)
                              : invoke(e, flags | 1ull << (19 + bit - 64), 0);
      if (bit < 64) {
        ci[bit] = rc;
      } else {
        cf[bit - 64] = rc;
      }
      memset(&scratch, 0, sizeof scratch);
      if (rc != 0 && note_writes(e, CANARY1, &scratch)) {
        ce[nce++] = bit < 64 ? bit : 100 + 19 + bit - 64;
      }
    }
    fprintf(f, "%s\"%d\":{\"b\":%d,\"i\":", mi ? "," : "", control_modes[mi], base);
    if (e->ctrl) {
      put_ints(f, ci, 64);
    } else {
      fputs("null", f);
    }
    fputs(",\"f\":", f);
    put_ints(f, cf, NFLAG);
    fputs(",\"ce\":", f);
    put_ints(f, ce, nce);
    fputc('}', f);
  }
  fprintf(f, "},\"sa\":%u}\n", STATUS_ACCESS);
}

// ---- process structure ------------------------------------------------------------------

// Map RW pages for `bytes` followed by one PROT_NONE page; return the guard page address.
static unsigned char *guarded(size_t bytes) {
  const size_t rw = (bytes + PAGE - 1) / PAGE * PAGE;
  unsigned char *p = mmap(NULL, rw + PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED || mprotect(p + rw, PAGE, PROT_NONE) != 0) {
    perror("mmap");
    exit(2);
  }
  return p + rw;
}

static void setup_storage(void) {
  PAGE = (size_t)sysconf(_SC_PAGESIZE);
  GUARD = (uint32_t *)guarded(0);
  SGUARD = guarded(0);
  for (int v = 0; v < MAXV; ++v) {
    VBUF[v] = (uint32_t *)(guarded(NSLOT * NWORD * 4) - NSLOT * NWORD * 4);
    VP[v] = (uint32_t **)(guarded(NPTR * sizeof(uint32_t *)) - NPTR * sizeof(uint32_t *));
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
    sa.sa_sigaction = on_signal;
    sa.sa_flags = SA_ONSTACK | SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(sigs[i], &sa, NULL);
  }
}

static void write_all(int fd, const char *buf, size_t len) {
  while (len) {
    ssize_t n = write(fd, buf, len);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) exit(3);
    buf += n;
    len -= (size_t)n;
  }
}

// Probe one entry in a child; its line reaches stdout only if the child exits normally.
static void run_entry(int idx) {
  int fds[2];
  if (pipe(fds) != 0) {
    perror("pipe");
    exit(2);
  }
  pid_t pid = fork();
  if (pid < 0) {
    perror("fork");
    exit(2);
  }
  if (pid == 0) {
    close(fds[0]);
    alarm(TIMEOUT_S);
    char *buf = NULL;
    size_t len = 0;
    FILE *f = open_memstream(&buf, &len);
    probe_entry(idx, f);
    fclose(f);
    write_all(fds[1], buf, len);
    _exit(0);
  }
  close(fds[1]);
  char *line = NULL;
  size_t len = 0, cap = 0;
  for (;;) {
    if (len + 65536 > cap) {
      cap = 2 * cap + 65536;
      line = realloc(line, cap);
      if (!line) exit(2);
    }
    ssize_t n = read(fds[0], line + len, cap - len);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    len += (size_t)n;
  }
  close(fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    write_all(1, line, len);
  } else {
    char crash[64], row[512];
    if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
      snprintf(crash, sizeof crash, "timeout");
    } else {
      snprintf(crash, sizeof crash, "%s %d", WIFSIGNALED(status) ? "signal" : "exit",
               WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
    }
    int n = snprintf(row, sizeof row, "{\"i\":%d,\"entry\":\"%s\",\"crash\":\"%s\"}\n", idx,
                     ENTRIES[idx].name, crash);
    write_all(1, row, (size_t)n);
  }
  free(line);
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
  for (int idx = start; idx < end; ++idx) run_entry(idx);
  return 0;
}

#endif // PROBE_RUNTIME_H_
