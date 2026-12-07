// SPDX-License-Identifier: MIT
// Reference execution of one rj_arith call and its format v1 serialization
// (docs/vector-format.md), shared by the V1 recorder (recorder.cpp: upstream test calls) and the
// oracle vector generator (oracle/gen/gen_vectors.cpp: generated calls). Include it once per
// program; the generated descriptor table (recorder.h ENTRIES) describes the operands.
//
// The caller passes an Args whose pointer operands address its own memory ("caller memory": a
// test's buffers, or the generator's). reference() then
//   1. snapshots every input operand and the pre-call contents of every output operand from
//      caller memory, starting from the M8 extents of the entry (a hint), reading through
//      process_vm_readv on self so that a short or invalid buffer only shortens the snapshot
//      (never a fault);
//   2. re-executes the call with the given flags (CPU level 0) on private copies: VGPR slots
//      beyond the snapshot point at distinct PROT_NONE windows, element arrays end at a large
//      PROT_NONE region, status pointers are PROT_NONE outside status modes. A fault on a guard
//      extends that operand's snapshot (from the still unmodified caller memory) and restarts;
//      a fault elsewhere, or an extension the caller memory cannot satisfy, fails the call;
//   3. shrinks every multi-element operand (VGPR list, element array, struct array, BVH nodes)
//      to the smallest extent that still runs without a guard fault, by binary search, so the
//      record holds exactly the accessed prefix; single-pointee operands (scalars, status,
//      single structs) keep their one element. The run at the exact extents is the reference.
// identity() hashes what a record holds (entry, flags, values, snapshots) for deduplication, and
// put_call() writes the record's members "v" through "out"; the caller adds "src".
#ifndef REFERENCE_H_
#define REFERENCE_H_

#include "recorder.h"

#include "rj_arith/rj_arith.h"

#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <string>
#include <vector>

namespace rec {
namespace {

constexpr int NPTRMAX = 1024;     // private VGPR pointer slots per operand
constexpr size_t SLOTWIN = 256;   // guard window per VGPR slot (64 lanes x 4 bytes)
constexpr size_t ECAP = 1 << 16;  // bytes per private element buffer
constexpr size_t EGUARD = 1 << 20; // PROT_NONE bytes after every element buffer (16 x ECAP)
constexpr size_t PGUARD = 1 << 16; // PROT_NONE bytes after every VGPR pointer array
constexpr size_t ACAP = 1 << 22;  // bytes for the aliased-layout re-execution
constexpr int MAX_RESTART = 1100; // enough to grow one VGPR operand slot by slot to NPTRMAX
constexpr uint64_t CPU_MASK = 0xf;

size_t PAGE;
pid_t PID;

// ---- thread-local call state --------------------------------------------------------------

thread_local int t_depth; // > 0 inside a reference execution (the recorder passes nested calls through)
thread_local sigjmp_buf t_jb;
thread_local volatile sig_atomic_t t_armed;
thread_local volatile uintptr_t t_fault;

struct sigaction OLD_SEGV, OLD_BUS;

void on_fault(int sig, siginfo_t *si, void *) {
  if (t_armed) {
    t_armed = 0;
    t_fault = (uintptr_t)si->si_addr;
    siglongjmp(t_jb, sig);
  }
  // Not ours: restore the previous disposition; the faulting instruction re-executes.
  const int saved = errno;
  sigaction(sig, sig == SIGSEGV ? &OLD_SEGV : &OLD_BUS, nullptr);
  errno = saved;
}

// Catch faults of armed calls (on_fault); other faults keep their previous disposition.
void install_fault_handler() {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_sigaction = on_fault;
  sa.sa_flags = SA_SIGINFO | SA_NODEFER;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGSEGV, &sa, &OLD_SEGV);
  sigaction(SIGBUS, &sa, &OLD_BUS);
}

// Set PAGE and PID; whether process_vm_readv works on this process (snapshots need it).
bool init_reference() {
  PAGE = (size_t)sysconf(_SC_PAGESIZE);
  PID = getpid();
  uint64_t probe = 0x1234, copy = 0;
  iovec l = {&copy, 8}, r = {&probe, 8};
  return process_vm_readv(PID, &l, 1, &r, 1, 0) == 8 && copy == probe;
}

unsigned char *map_region(size_t bytes, int prot) {
  void *p = mmap(nullptr, bytes, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) {
    perror("rj_record: mmap");
    abort();
  }
  return (unsigned char *)p;
}

// RW pages for `bytes` (rounded up) followed by `guard` PROT_NONE bytes; returns the guard start.
unsigned char *guarded(size_t bytes, size_t guard) {
  const size_t rw = (bytes + PAGE - 1) / PAGE * PAGE;
  unsigned char *p = map_region(rw + guard, PROT_READ | PROT_WRITE);
  if (mprotect(p + rw, guard, PROT_NONE) != 0) {
    perror("rj_record: mprotect");
    abort();
  }
  return p + rw;
}

// Private storage of one thread, one set of buffers per operand index.
struct Arena {
  uint32_t **ptrs[MAXOP];      // NPTRMAX slot pointers followed by PGUARD bytes of guard
  uint32_t **aptrs[MAXOP];     // the same for the aliased layout
  uint32_t *data[MAXOP];       // NPTRMAX x 64 lane words
  unsigned char *gwin[MAXOP];  // NPTRMAX x SLOTWIN bytes, PROT_NONE
  unsigned char *eend[MAXOP];  // end of an ECAP-byte element buffer (EGUARD bytes of guard)
  unsigned char *alias;        // ACAP bytes for the aliased layout, then EGUARD bytes of guard
};
thread_local Arena *t_arena;

Arena *arena() {
  if (!t_arena) {
    Arena *a = new Arena;
    const size_t pbytes = NPTRMAX * sizeof(uint32_t *);
    for (int i = 0; i < MAXOP; ++i) {
      a->ptrs[i] = (uint32_t **)(guarded(pbytes, PGUARD) - pbytes);
      a->aptrs[i] = (uint32_t **)(guarded(pbytes, PGUARD) - pbytes);
      a->data[i] = (uint32_t *)map_region(NPTRMAX * 64 * 4, PROT_READ | PROT_WRITE);
      a->gwin[i] = map_region(NPTRMAX * SLOTWIN, PROT_NONE);
      a->eend[i] = guarded(ECAP, EGUARD);
      for (int s = 0; s < NPTRMAX; ++s) {
        a->ptrs[i][s] = a->aptrs[i][s] = (uint32_t *)(a->gwin[i] + s * SLOTWIN);
      }
    }
    a->alias = guarded(ACAP, EGUARD) - ACAP;
    t_arena = a;
  }
  return t_arena;
}

// ---- safe reads of test memory ------------------------------------------------------------

// Copy segments in order; return how many leading segments were copied completely. The kernel
// stops at the first unreadable page and may have copied part of that segment.
size_t read_prefix(const iovec *local, const iovec *remote, size_t n) {
  size_t done = 0;
  while (done < n) {
    const size_t k = std::min<size_t>(n - done, 1024);
    size_t want = 0;
    for (size_t i = 0; i < k; ++i) want += local[done + i].iov_len;
    ssize_t got = process_vm_readv(PID, local + done, k, remote + done, k, 0);
    if (got < 0) got = 0;
    if ((size_t)got == want) {
      done += k;
      continue;
    }
    for (size_t left = (size_t)got; left >= local[done].iov_len; ++done) left -= local[done].iov_len;
    return done;
  }
  return done;
}

// ---- per-call operand state ----------------------------------------------------------------

bool is_vgpr(uint8_t k) { return k == K_VIN || k == K_VOUT; }
bool is_ptr(uint8_t k) { return k >= K_VIN; }
bool is_output(uint8_t k) { return k == K_VOUT || k == K_SOUT || k == K_STATUS; }

size_t struct_size(uint8_t shape) {
  switch (shape) {
  case S_RAYS: return sizeof(rj_arith_bvh_ray);
  case S_BVHCTL: return sizeof(rj_arith_bvh_controls);
  case S_GRAD: return sizeof(rj_arith_image_gradients);
  case S_LODCTL: return sizeof(rj_arith_image_lod_controls);
  default: return 0;
  }
}

bool single(uint8_t shape) { return shape == S_SCALAR || shape == S_BVHCTL || shape == S_LODCTL; }

struct Op {
  bool null = false, recorded = false, clipped = false, extended = false, shrunk = false;
  uint32_t ext = 0, esize = 0, bound = 0; // extent in VGPRs or elements; element bytes
  std::vector<const uint32_t *> slots;    // VGPR: test lane-word pointers
  std::vector<uint32_t> words;            // VGPR snapshot (ext x lanes)
  std::vector<unsigned char> bytes;       // element snapshot (ext x esize)
  void reset() {
    null = recorded = clipped = extended = shrunk = false;
    ext = esize = bound = 0;
    slots.clear();
    words.clear();
    bytes.clear();
  }
};
thread_local Op t_op[MAXOP];
thread_local std::vector<iovec> t_iov_l, t_iov_r;

// Zero the padding of struct elements so that snapshots compare by fields.
void normalize(uint8_t shape, unsigned char *p, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) {
    if (shape == S_GRAD) {
      rj_arith_image_gradients raw, g;
      memcpy(&raw, p + i * sizeof raw, sizeof raw);
      memset(&g, 0, sizeof g);
      memcpy(g.dx, raw.dx, sizeof g.dx);
      memcpy(g.dy, raw.dy, sizeof g.dy);
      memcpy(g.rounding, raw.rounding, sizeof g.rounding);
      g.unbounded = raw.unbounded;
      memcpy(p + i * sizeof g, &g, sizeof g);
    } else if (shape == S_LODCTL) {
      rj_arith_image_lod_controls raw, c;
      memcpy(&raw, p + i * sizeof raw, sizeof raw);
      memset(&c, 0, sizeof c);
      memcpy(c.extents, raw.extents, sizeof c.extents);
      c.dimensions = raw.dimensions;
      c.max_anisotropy = raw.max_anisotropy;
      c.bias = raw.bias;
      c.min_lod = raw.min_lod;
      c.max_lod = raw.max_lod;
      c.resident_min_lod = raw.resident_min_lod;
      c.first_level = raw.first_level;
      c.last_level = raw.last_level;
      c.mip_filter = raw.mip_filter;
      c.perf_mip = raw.perf_mip;
      c.perf_mod = raw.perf_mod;
      memcpy(p + i * sizeof c, &c, sizeof c);
    }
  }
}

// Read units [from, to) of operand i from test memory into its snapshot; return the end of
// the readable prefix (from..to).
uint32_t read_units(const Entry &e, const Args &a, int i, uint32_t from, uint32_t to) {
  Op &o = t_op[i];
  const Operand &d = e.op[i];
  if (to <= from) return from;
  if (is_vgpr(d.kind)) {
    o.slots.resize(to);
    std::vector<iovec> &l = t_iov_l, &r = t_iov_r;
    l.clear();
    r.clear();
    for (uint32_t s = from; s < to; ++s) {
      l.push_back({&o.slots[s], sizeof(void *)});
      r.push_back({(void *)((const uint32_t *const *)a.ptr[i] + s), sizeof(void *)});
    }
    uint32_t ok = from + (uint32_t)read_prefix(l.data(), r.data(), l.size());
    o.words.resize((size_t)to * e.lanes);
    l.clear();
    r.clear();
    for (uint32_t s = from; s < ok; ++s) {
      l.push_back({&o.words[(size_t)s * e.lanes], (size_t)e.lanes * 4});
      r.push_back({(void *)o.slots[s], (size_t)e.lanes * 4});
    }
    ok = from + (uint32_t)read_prefix(l.data(), r.data(), l.size());
    o.slots.resize(ok);
    o.words.resize((size_t)ok * e.lanes);
    return ok;
  }
  o.bytes.resize((size_t)to * o.esize);
  const unsigned char *src = (const unsigned char *)a.ptr[i];
  iovec l = {&o.bytes[(size_t)from * o.esize], (size_t)(to - from) * o.esize};
  iovec r = {(void *)(src + (size_t)from * o.esize), l.iov_len};
  uint32_t ok = to;
  if (read_prefix(&l, &r, 1) != 1) {
    // Find the readable prefix element by element.
    std::vector<iovec> &ls = t_iov_l, &rs = t_iov_r;
    ls.clear();
    rs.clear();
    for (uint32_t u = from; u < to; ++u) {
      ls.push_back({&o.bytes[(size_t)u * o.esize], o.esize});
      rs.push_back({(void *)(src + (size_t)u * o.esize), o.esize});
    }
    ok = from + (uint32_t)read_prefix(ls.data(), rs.data(), ls.size());
  }
  o.bytes.resize((size_t)ok * o.esize);
  normalize(d.shape, &o.bytes[(size_t)from * o.esize], ok - from);
  return ok;
}

struct Key {
  uint64_t a, b;
  bool operator==(const Key &o) const { return a == o.a && b == o.b; }
};
struct KeyHash {
  size_t operator()(const Key &k) const { return (size_t)(k.a ^ k.b * 0x9e3779b97f4a7c15ull); }
};

void hex(std::string &s, uint64_t v) {
  char buf[16];
  int n = 0;
  do {
    buf[n++] = "0123456789abcdef"[v & 15];
    v >>= 4;
  } while (v);
  s += "\"0x";
  while (n) s += buf[--n];
  s += '"';
}

void quote(std::string &s, const char *t) {
  s += '"';
  for (; *t; ++t) {
    if (*t == '"' || *t == '\\') s += '\\';
    if ((unsigned char)*t < 0x20) continue;
    s += *t;
  }
  s += '"';
}

// ---- hashing ------------------------------------------------------------------------------

struct Hasher {
  uint64_t a = 0x243f6a8885a308d3ull, b = 0x13198a2e03707344ull;
  void word(uint64_t w) {
    a = (a ^ w) * 0x100000001b3ull;
    a ^= a >> 31;
    b = (b + w) * 0x9fb21c651e98df25ull;
    b ^= b >> 29;
  }
  void bytes(const void *p, size_t n) {
    const unsigned char *c = (const unsigned char *)p;
    word(n);
    for (; n >= 8; n -= 8, c += 8) {
      uint64_t w;
      memcpy(&w, c, 8);
      word(w);
    }
    uint64_t w = 0;
    memcpy(&w, c, n);
    word(w);
  }
};

// ---- JSON ---------------------------------------------------------------------------------

void put_vgprs(std::string &s, const uint32_t *w, uint32_t n, int lanes) {
  s += '[';
  for (uint32_t v = 0; v < n; ++v) {
    s += v ? ",[" : "[";
    for (int l = 0; l < lanes; ++l) {
      if (l) s += ',';
      hex(s, w[(size_t)v * lanes + l]);
    }
    s += ']';
  }
  s += ']';
}

uint64_t load(const unsigned char *p, size_t size) {
  uint64_t v = 0;
  memcpy(&v, p, size);
  return v;
}

void put_words32(std::string &s, const unsigned char *p, size_t n) {
  s += '[';
  for (size_t i = 0; i < n; ++i) {
    if (i) s += ',';
    hex(s, load(p + 4 * i, 4));
  }
  s += ']';
}

template <typename T> uint64_t bits(T v) {
  uint64_t r = 0;
  memcpy(&r, &v, sizeof v);
  return r;
}

template <typename T, size_t N> void put_field(std::string &s, const char *k, const T (&v)[N]) {
  s += '"';
  s += k;
  s += "\":[";
  for (size_t i = 0; i < N; ++i) {
    if (i) s += ',';
    hex(s, bits(v[i]));
  }
  s += "],";
}
template <typename T> void put_field(std::string &s, const char *k, const T &v) {
  s += '"';
  s += k;
  s += "\":";
  hex(s, bits(v));
  s += ',';
}

void put_struct(std::string &s, uint8_t shape, const unsigned char *p) {
  s += '{';
  if (shape == S_RAYS) {
    rj_arith_bvh_ray r;
    memcpy(&r, p, sizeof r);
    put_field(s, "origin", r.origin);
    put_field(s, "direction", r.direction);
    put_field(s, "inverse", r.inverse);
    put_field(s, "extent", r.extent);
    put_field(s, "flags", r.flags);
    put_field(s, "node_type", r.node_type);
  } else if (shape == S_BVHCTL) {
    rj_arith_bvh_controls c;
    memcpy(&c, p, sizeof c);
    put_field(s, "grow", c.grow);
    put_field(s, "sort", c.sort);
    put_field(s, "sort_enabled", c.sort_enabled);
    put_field(s, "barycentrics", c.barycentrics);
    put_field(s, "pointer_flags", c.pointer_flags);
  } else if (shape == S_GRAD) {
    rj_arith_image_gradients g;
    memcpy(&g, p, sizeof g);
    put_field(s, "dx", g.dx);
    put_field(s, "dy", g.dy);
    uint32_t rounding[4];
    for (int i = 0; i < 4; ++i) rounding[i] = (uint32_t)g.rounding[i];
    put_field(s, "rounding", rounding);
    put_field(s, "unbounded", g.unbounded);
  } else if (shape == S_LODCTL) {
    rj_arith_image_lod_controls c;
    memcpy(&c, p, sizeof c);
    put_field(s, "extents", c.extents);
    put_field(s, "dimensions", c.dimensions);
    put_field(s, "max_anisotropy", c.max_anisotropy);
    put_field(s, "bias", c.bias);
    put_field(s, "min_lod", c.min_lod);
    put_field(s, "max_lod", c.max_lod);
    put_field(s, "resident_min_lod", c.resident_min_lod);
    put_field(s, "first_level", c.first_level);
    put_field(s, "last_level", c.last_level);
    put_field(s, "mip_filter", c.mip_filter);
    put_field(s, "perf_mip", c.perf_mip);
    put_field(s, "perf_mod", c.perf_mod);
  }
  s.back() = '}';
}

// One pointer operand's value: VGPR words or element bytes.
void put_value(std::string &s, const Entry &e, int i, const uint32_t *w, const unsigned char *b) {
  const Operand &d = e.op[i];
  const Op &o = t_op[i];
  if (o.null) {
    s += "null";
    return;
  }
  if (is_vgpr(d.kind)) {
    put_vgprs(s, w, o.ext, e.lanes);
  } else if (d.shape == S_SCALAR) {
    if (o.ext == 0) {
      s += "null";
    } else {
      hex(s, load(b, d.size));
    }
  } else if (d.shape == S_ARRAY || d.shape == S_U32ARR) {
    const size_t size = d.shape == S_U32ARR ? 4 : d.size;
    s += '[';
    for (uint32_t u = 0; u < o.ext; ++u) {
      if (u) s += ',';
      hex(s, load(b + u * size, size));
    }
    s += ']';
  } else if (d.shape == S_NODES) {
    put_words32(s, b, (size_t)o.ext * o.esize / 4);
  } else if (d.shape == S_RAYS || d.shape == S_GRAD) {
    s += '[';
    for (uint32_t u = 0; u < o.ext; ++u) {
      if (u) s += ',';
      put_struct(s, d.shape, b + (size_t)u * o.esize);
    }
    s += ']';
  } else {
    if (o.ext == 0) {
      s += "null";
    } else {
      put_struct(s, d.shape, b);
    }
  }
}

void put_key(std::string &s, const char *k) {
  quote(s, k);
  s += ':';
}

// ---- the recording ------------------------------------------------------------------------

const char *const REASONS[] = {"",           "baseline_fault", "extent_limit",
                               "unreadable", "restarts",       "unreadable_scalar",
                               "nondeterministic_rerun"};
enum Fail { OK, BASELINE_FAULT, EXTENT_LIMIT, UNREADABLE, RESTARTS, UNREADABLE_SCALAR, NONDET };

__attribute__((noinline)) int guarded_call(const Entry &e, const Args &b, bool *faulted) {
  *faulted = false;
  if (sigsetjmp(t_jb, 0)) {
    *faulted = true;
    return -1;
  }
  t_armed = 1;
  const int rc = e.call(b);
  t_armed = 0;
  return rc;
}

// Private pointers for every pointer operand; outputs start from their pre-call snapshot.
void place(const Entry &e, Args &b, const Args &a, uint64_t flags) {
  Arena *ar = arena();
  b = a;
  b.flags = flags;
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    Op &o = t_op[i];
    if (!is_ptr(d.kind)) continue;
    if (o.null) {
      b.ptr[i] = nullptr;
    } else if (is_vgpr(d.kind)) {
      memcpy(ar->data[i], o.words.data(), (size_t)o.ext * e.lanes * 4);
      for (uint32_t s = 0; s < o.ext; ++s) ar->ptrs[i][s] = ar->data[i] + (size_t)s * e.lanes;
      b.ptr[i] = ar->ptrs[i];
    } else {
      unsigned char *base = ar->eend[i] - (size_t)o.ext * o.esize;
      memcpy(base, o.bytes.data(), (size_t)o.ext * o.esize);
      b.ptr[i] = base;
    }
  }
}

void unplace(const Entry &e) {
  Arena *ar = arena();
  for (int i = 0; i < e.nop; ++i) {
    if (!is_vgpr(e.op[i].kind)) continue;
    for (uint32_t s = 0; s < t_op[i].ext; ++s)
      ar->ptrs[i][s] = (uint32_t *)(ar->gwin[i] + s * SLOTWIN);
  }
}

constexpr int FAULTED = -1000, NOFIT = -1001, NOT_RUN = -1002;

int call_private(const Entry &e, const Args &b) {
  bool faulted;
  t_depth = 1;
  const int rc = guarded_call(e, b, &faulted);
  t_depth = 0;
  return faulted ? FAULTED : rc;
}

// Run the entry with `flags` on separate private copies of the snapshot; FAULTED on a fault
// (address in t_fault). The outputs stay in private storage until the next run.
int run_private(const Entry &e, const Args &a, uint64_t flags) {
  Args b;
  place(e, b, a, flags);
  const int rc = call_private(e, b);
  unplace(e);
  return rc;
}

// Map a fault address to (operand, extent needed); -1 if it is not a guard of this call.
int classify(const Entry &e, uintptr_t addr, uint32_t *need) {
  Arena *ar = arena();
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (!is_ptr(d.kind) || o.null) continue;
    if (is_vgpr(d.kind)) {
      const uintptr_t g = (uintptr_t)ar->gwin[i];
      if (addr - g < NPTRMAX * SLOTWIN) {
        *need = (uint32_t)((addr - g) / SLOTWIN) + 1;
        return i;
      }
      const uintptr_t p = (uintptr_t)(ar->ptrs[i] + NPTRMAX);
      if (addr - p < PGUARD) {
        *need = NPTRMAX + 1;
        return i;
      }
    } else {
      const uintptr_t g = (uintptr_t)ar->eend[i];
      if (addr - g < EGUARD) {
        *need = o.ext + (uint32_t)((addr - g) / o.esize) + 1;
        return i;
      }
    }
  }
  return -1;
}

bool in_record(const Operand &d, const Op &o) { return is_output(d.kind) && o.recorded && !o.null; }

// rc and recorded outputs (bytes per operand) of one execution.
struct Outs {
  int rc = 0;
  std::vector<unsigned char> op[MAXOP];
};

// Outputs of the last separate-layout run.
void outs_private(const Entry &e, int rc, Outs &out) {
  Arena *ar = arena();
  out.rc = rc;
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    out.op[i].clear();
    if (!in_record(e.op[i], o)) continue;
    const unsigned char *p = is_vgpr(e.op[i].kind) ? (const unsigned char *)ar->data[i]
                                                   : ar->eend[i] - (size_t)o.ext * o.esize;
    out.op[i].assign(p, p + (size_t)o.ext * o.esize);
  }
}

// ---- the reference execution ----------------------------------------------------------------

// Steps 1 to 3 for one call made with arguments `a`: on OK, `base` holds the reference result
// (rc and every recorded output) and t_op the exact extents. Status operands are recorded from
// the start only when status_mode (modes 3 and 7); otherwise only if the execution accesses
// them.
Fail reference(const Entry &e, const Args &a, uint64_t base_flags, bool status_mode, Outs &base) {
  // 1. Initial extents (M8 hint) and snapshot.
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    Op &o = t_op[i];
    o.reset();
    if (!is_ptr(d.kind)) continue;
    o.null = a.ptr[i] == nullptr;
    o.recorded = d.kind != K_STATUS || status_mode;
    if (is_vgpr(d.kind)) {
      o.esize = (uint32_t)e.lanes * 4;
      o.bound = NPTRMAX;
    } else {
      o.esize = d.shape == S_NODES || d.shape == S_U32ARR ? 4
                : d.size                                 ? d.size
                                                         : (uint32_t)struct_size(d.shape);
      if (d.shape == S_NODES && e.stride >= 0) {
        const uint32_t stride = (uint32_t)a.val[e.stride];
        if (stride >= 4 && stride % 4 == 0 && stride <= ECAP) o.esize = stride;
      }
      o.bound = (uint32_t)(ECAP / o.esize);
    }
    if (d.bound >= 0) o.bound = std::min<uint32_t>(o.bound, (uint32_t)a.val[d.bound]);
    if (single(d.shape)) o.bound = std::min<uint32_t>(o.bound, 1); // one pointee by contract
    const uint32_t e0 = std::min<uint32_t>(o.recorded ? d.e0 : 0, o.bound);
    if (!o.null) {
      o.ext = read_units(e, a, i, 0, e0);
      o.clipped = o.ext < e0;
    }
  }

  // 2. Baseline re-execution at CPU level 0 on private copies; grow on guard faults.
  Fail fail = OK;
  int rc_b = 0;
  for (int attempt = 0;; ++attempt) {
    if (attempt > MAX_RESTART) {
      fail = RESTARTS;
      break;
    }
    rc_b = run_private(e, a, base_flags);
    if (rc_b != FAULTED) break;
    uint32_t need = 0;
    const int i = classify(e, t_fault, &need);
    if (i < 0) {
      fail = BASELINE_FAULT;
      break;
    }
    Op &o = t_op[i];
    if (need > o.bound) {
      fail = EXTENT_LIMIT;
      break;
    }
    if (read_units(e, a, i, o.ext, need) < need) {
      fail = UNREADABLE;
      break;
    }
    o.ext = need;
    o.extended = true;
    o.recorded = true;
  }

  // 3. Exact extents: shrink every multi-element operand to the accessed prefix. A non-null
  // single pointee that could not be read was not accessed either; it cannot be recorded.
  for (int i = 0; i < e.nop && fail == OK; ++i) {
    const Operand &d = e.op[i];
    Op &o = t_op[i];
    if (!is_ptr(d.kind) || o.null || !o.recorded) continue;
    if (single(d.shape)) {
      if (o.ext == 0) fail = UNREADABLE_SCALAR;
      continue;
    }
    if (o.ext == 0) continue;
    const uint32_t full = o.ext;
    uint32_t lo = 0, hi = full;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      o.ext = mid;
      if (run_private(e, a, base_flags) == FAULTED) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    o.ext = lo;
    if (lo < full) {
      o.shrunk = true;
      if (is_vgpr(d.kind)) {
        o.slots.resize(lo);
        o.words.resize((size_t)lo * e.lanes);
      } else {
        o.bytes.resize((size_t)lo * o.esize);
      }
    }
  }
  if (fail == OK) {
    const int rc = run_private(e, a, base_flags); // the reference, at the exact extents
    if (rc != rc_b) fail = NONDET;
    outs_private(e, rc, base);
  }
  return fail;
}

// What identifies a record: (entry, flags, instruction_flags, exec, in) after reference().
Key identity(int id, const Entry &e, const Args &a, uint64_t base_flags) {
  Hasher h;
  h.word((uint64_t)id);
  h.word(base_flags);
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (!is_ptr(d.kind)) {
      h.word(a.val[i]);
      continue;
    }
    if (!o.recorded) continue; // status in modes 0..2: not part of the record
    h.word(o.null ? 1 : 2);
    if (o.null) continue;
    h.word(o.ext);
    if (is_vgpr(d.kind)) {
      h.bytes(o.words.data(), o.words.size() * 4);
    } else {
      h.word(o.esize);
      h.bytes(o.bytes.data(), o.bytes.size());
    }
  }
  return Key{h.a, h.b};
}

// Append '{' and the record members "v" through "out"; the caller appends "src" and '}'.
void put_call(std::string &s, const Entry &e, const Args &a, uint64_t base_flags, const Outs &base) {
  s += "{\"v\":1,\"entry\":";
  quote(s, e.name);
  s += ",\"flags\":";
  hex(s, base_flags);
  for (int pass = 0; pass < 2; ++pass) {
    for (int i = 0; i < e.nop; ++i) {
      if (e.op[i].kind != (pass ? K_EXEC : K_IFLAGS)) continue;
      s += pass ? ",\"exec\":" : ",\"instruction_flags\":";
      hex(s, a.val[i]);
    }
  }
  s += ",\"in\":{";
  bool first_key = true;
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (d.kind == K_EXEC || d.kind == K_IFLAGS || (is_ptr(d.kind) && !o.recorded)) continue;
    if (!first_key) s += ',';
    first_key = false;
    put_key(s, d.name);
    if (!is_ptr(d.kind)) {
      hex(s, a.val[i]);
    } else {
      put_value(s, e, i, o.words.data(), o.bytes.data());
    }
  }
  s += "},\"out\":{\"rc\":" + std::to_string(base.rc);
  if (base.rc == 0) {
    for (int i = 0; i < e.nop; ++i) {
      const Operand &d = e.op[i];
      const Op &o = t_op[i];
      if (!is_output(d.kind) || !o.recorded) continue;
      s += ',';
      put_key(s, d.name);
      const unsigned char *p = base.op[i].data();
      put_value(s, e, i, (const uint32_t *)p, p);
    }
  }
  s += '}';
}

} // namespace
} // namespace rec

#endif // REFERENCE_H_
