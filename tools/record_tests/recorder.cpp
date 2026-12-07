// SPDX-License-Identifier: MIT
// V1 recorder runtime: linked with the generated wrappers into every upstream test binary.
//
// For each outermost rj_arith call of a test (thread-local depth counter; calls that the
// library makes to other public entries, and calls made while recording, pass through):
//   1. snapshot every input operand and the pre-call contents of every output operand from
//      test memory, starting from the M8 extents of the entry (a hint), reading test memory
//      through process_vm_readv on self so that a short or invalid test buffer only shortens
//      the snapshot (the recorder never faults on test memory);
//   2. re-execute the call at CPU level 0 (flags bits 3..0 cleared) on private copies: VGPR
//      slots beyond the snapshot point at distinct PROT_NONE windows, element arrays end at a
//      large PROT_NONE region, status pointers are PROT_NONE in modes 0..2. A fault on a guard
//      extends that operand's snapshot (from the still unmodified test memory) and restarts; a
//      fault elsewhere, or an extension the test memory cannot satisfy, drops the record;
//   3. shrink every multi-element operand (VGPR list, element array, struct array, BVH nodes)
//      to the smallest extent that still runs without a guard fault, by binary search, so the
//      record holds exactly the accessed prefix; single-pointee operands (scalars, status,
//      single structs) keep their one element. The run at the exact extents is the reference;
//   4. call the real entry with the test's own arguments, errno and host FP environment, and
//      return its rc unchanged, restoring the errno and FP environment it left. The
//      recorder's own executions run in the default FP environment (SPEC section 3) and may
//      leave the library through a guard fault, so they never touch the test's environment;
//   5. compare the test's rc and outputs with the reference (baseline_matches_test). When
//      test operands overlap (two outputs, or an input partially overlapping an output), the
//      call is also re-run at CPU level 0 with the test's overlap layout reproduced in private
//      memory: equal to the test's result means the separate-operand reference differs only by
//      construction (aliased_outputs / aliased_partial); otherwise the mismatch is classified
//      by CPU level (level0, simd, invalid_cpu_level) against that aliased re-run. A simd
//      mismatch in Best-effort or Compatibility mode is a per-call Loose fallback
//      (simd_loose_fallback) when the level-0 result equals Loose at level 0 and the test's
//      result equals Loose at the test's level, and, for Best-effort, strict rejects the call
//      (Best-effort is exact wherever strict supports the controls). Before that, a level0 or
//      simd mismatch of a NaN-free call (SPEC section 3: the entry's nan_loose mode mask, or
//      nan_percall with strict rejecting the call at CPU level 0 in the same layout) whose rc and
//      status agree and whose outputs differ only in elements that are NaN in both results under
//      the operand's NanFormat, in active lanes, is nan_freedom. Every level0 or simd mismatch
//      with such a NaN-only difference is also counted per (entry, mode) as nan_only, free or not.
//      The comparison cannot tell written elements from preserved ones inside EXEC (the other
//      half or bytes under HIGH_D, SDWA or CVT_BYTE, lanes DPP suppresses): both runs start from
//      the same pre-call contents, so only an upstream write bug could hide there. The nature of a
//      difference (rc, status, NaN sign or payload per format, value) is recorded with the first
//      differing word;
//   6. deduplicate on what is recorded (entry, flags, instruction_flags, exec, in) and keep at
//      most CAP_KEY records per (entry, mode, control word) and CAP_ENTRY per entry.
// The baseline runs before the test's call, so extensions read pre-call memory even when the
// test aliases operands.
//
// Output (only when RJ_RECORD_DIR is set; otherwise every call passes through):
//   <dir>/<binary>.<pid>.rec         "<key>\t<entry>\t<mode>\t<control>\t<format v1 JSON>"
//   <dir>/<binary>.<pid>.mis         mismatch samples (test outputs next to the record)
//   <dir>/<binary>.<pid>.stats.json  per-entry counters
#include "recorder.h"

#include "rj_arith/rj_arith.h"

#include <gtest/gtest.h>

#include <errno.h>
#include <fcntl.h>
#include <fenv.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rec {
namespace {

constexpr int NPTRMAX = 1024;     // private VGPR pointer slots per operand
constexpr size_t SLOTWIN = 256;   // guard window per VGPR slot (64 lanes x 4 bytes)
constexpr size_t ECAP = 1 << 16;  // bytes per private element buffer
constexpr size_t EGUARD = 1 << 20; // PROT_NONE bytes after every element buffer (16 x ECAP)
constexpr size_t PGUARD = 1 << 16; // PROT_NONE bytes after every VGPR pointer array
constexpr size_t ACAP = 1 << 22;  // bytes for the aliased-layout re-execution
constexpr uint32_t CAP_KEY = 64, CAP_ENTRY = 2000;
constexpr int MAX_RESTART = 1100; // enough to grow one VGPR operand slot by slot to NPTRMAX
constexpr int SAMPLES = 4;        // mismatch samples per (entry, mode, category, nature)
constexpr uint64_t CPU_MASK = 0xf;
constexpr int CPU_MAX = 3; // RJ_CPU_ZEN4

size_t PAGE;
pid_t PID;
bool ENABLED;

// ---- thread-local call state --------------------------------------------------------------

thread_local int t_depth;
thread_local bool t_real;      // inside the test's own call
thread_local uint64_t t_nested; // public-entry calls nested in the test's own calls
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

// ---- process-wide state -------------------------------------------------------------------

struct Key {
  uint64_t a, b;
  bool operator==(const Key &o) const { return a == o.a && b == o.b; }
};
struct KeyHash {
  size_t operator()(const Key &k) const { return (size_t)(k.a ^ k.b * 0x9e3779b97f4a7c15ull); }
};
struct CapKey {
  int id, mode;
  uint64_t ctrl;
  bool operator==(const CapKey &o) const { return id == o.id && mode == o.mode && ctrl == o.ctrl; }
};
struct CapHash {
  size_t operator()(const CapKey &k) const {
    return (size_t)((k.ctrl * 0x9e3779b97f4a7c15ull) ^ ((uint64_t)k.id << 3) ^ (uint64_t)k.mode);
  }
};

struct State {
  std::mutex mu;
  std::string dir, binary, rec_buf, mis_buf;
  int rec_fd = -1, mis_fd = -1;
  std::unordered_set<Key, KeyHash> kept;
  std::unordered_map<CapKey, uint32_t, CapHash> per_key;
  std::vector<uint32_t> per_entry;
  std::vector<std::array<uint64_t, 8>> calls, calls_simd, nan_only;
  std::vector<uint64_t> n_kept, n_dup, n_cap, n_status_low;
  uint64_t nested = 0, levels[16] = {};
  std::map<std::pair<int, std::string>, uint64_t> fail, extended, clipped, shrunk, alias;
  std::map<std::tuple<int, int, std::string>, uint64_t> mismatch;
  std::map<std::tuple<int, int, std::string>, int> samples;
  std::map<std::pair<int, int>, uint32_t> max_ext;
};
State *G;

void write_all(int fd, const std::string &s) {
  const char *p = s.data();
  size_t n = s.size();
  while (n) {
    ssize_t w = write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) {
      perror("rj_record: write");
      abort();
    }
    p += w;
    n -= (size_t)w;
  }
}

void flush(bool force) {
  if (G->rec_buf.size() > (8u << 20) || (force && !G->rec_buf.empty())) {
    write_all(G->rec_fd, G->rec_buf);
    G->rec_buf.clear();
  }
  if (G->mis_buf.size() > (1u << 20) || (force && !G->mis_buf.empty())) {
    write_all(G->mis_fd, G->mis_buf);
    G->mis_buf.clear();
  }
}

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

void write_stats() {
  std::string s = "{\"binary\":";
  quote(s, G->binary.c_str());
  s += ",\"pid\":" + std::to_string(getpid()) + ",\"nested\":" + std::to_string(G->nested);
  s += ",\"levels\":{";
  bool first = true;
  for (int l = 0; l < 16; ++l) {
    if (!G->levels[l]) continue;
    s += (first ? "\"" : ",\"") + std::to_string(l) + "\":" + std::to_string(G->levels[l]);
    first = false;
  }
  s += "},\"entries\":{";
  first = true;
  for (int id = 0; id < NENTRY; ++id) {
    uint64_t total = 0;
    for (uint64_t c : G->calls[id]) total += c;
    if (!total) continue;
    s += first ? "" : ",";
    first = false;
    quote(s, ENTRIES[id].name);
    s += ":{\"calls\":[";
    for (int m = 0; m < 8; ++m) s += (m ? "," : "") + std::to_string(G->calls[id][m]);
    s += "],\"calls_simd\":[";
    for (int m = 0; m < 8; ++m) s += (m ? "," : "") + std::to_string(G->calls_simd[id][m]);
    s += "],\"nan_only\":[";
    for (int m = 0; m < 8; ++m) s += (m ? "," : "") + std::to_string(G->nan_only[id][m]);
    s += "],\"kept\":" + std::to_string(G->n_kept[id]) + ",\"dup\":" + std::to_string(G->n_dup[id]) +
         ",\"cap\":" + std::to_string(G->n_cap[id]) +
         ",\"status_low_mode\":" + std::to_string(G->n_status_low[id]);
    auto put_map = [&](const char *key, const std::map<std::pair<int, std::string>, uint64_t> &m) {
      s += ",\"";
      s += key;
      s += "\":{";
      bool f = true;
      for (auto it = m.lower_bound({id, ""}); it != m.end() && it->first.first == id; ++it) {
        s += f ? "" : ",";
        f = false;
        quote(s, it->first.second.c_str());
        s += ":" + std::to_string(it->second);
      }
      s += "}";
    };
    put_map("fail", G->fail);
    put_map("extended", G->extended);
    put_map("clipped", G->clipped);
    put_map("shrunk", G->shrunk);
    put_map("alias", G->alias);
    s += ",\"max_ext\":{";
    bool f = true;
    for (int i = 0; i < ENTRIES[id].nop; ++i) {
      auto it = G->max_ext.find({id, i});
      if (it == G->max_ext.end()) continue;
      s += f ? "" : ",";
      f = false;
      quote(s, ENTRIES[id].op[i].name);
      s += ":" + std::to_string(it->second);
    }
    s += "},\"mismatch\":{";
    f = true;
    for (auto &[k, n] : G->mismatch) {
      if (std::get<0>(k) != id) continue;
      s += f ? "\"" : ",\"";
      f = false;
      s += std::to_string(std::get<1>(k)) + "/" + std::get<2>(k) + "\":" + std::to_string(n);
    }
    s += "}}";
  }
  s += "}}\n";
  std::string path = G->dir + "/" + G->binary + "." + std::to_string(getpid()) + ".stats.json";
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    perror("rj_record: stats");
    return;
  }
  write_all(fd, s);
  close(fd);
}

void at_exit() {
  std::lock_guard<std::mutex> lock(G->mu);
  flush(true);
  write_stats();
}

int open_out(const char *suffix) {
  std::string path = G->dir + "/" + G->binary + "." + std::to_string(getpid()) + suffix;
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd < 0) {
    perror(path.c_str());
    abort();
  }
  return fd;
}

struct Init {
  Init() {
    PAGE = (size_t)sysconf(_SC_PAGESIZE);
    PID = getpid();
    const char *dir = getenv("RJ_RECORD_DIR");
    if (!dir || !*dir) return;
    // process_vm_readv on self must work, or test memory cannot be validated.
    uint64_t probe = 0x1234, copy = 0;
    iovec l = {&copy, 8}, r = {&probe, 8};
    if (process_vm_readv(PID, &l, 1, &r, 1, 0) != 8 || copy != probe) {
      perror("rj_record: process_vm_readv on self");
      abort();
    }
    G = new State;
    G->dir = dir;
    G->binary = program_invocation_short_name;
    G->rec_fd = open_out(".rec");
    G->mis_fd = open_out(".mis");
    G->per_entry.assign(NENTRY, 0);
    G->calls.assign(NENTRY, {});
    G->calls_simd.assign(NENTRY, {});
    G->nan_only.assign(NENTRY, {});
    G->n_kept.assign(NENTRY, 0);
    G->n_dup.assign(NENTRY, 0);
    G->n_cap.assign(NENTRY, 0);
    G->n_status_low.assign(NENTRY, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &OLD_SEGV);
    sigaction(SIGBUS, &sa, &OLD_BUS);
    atexit(at_exit);
    ENABLED = true;
  }
} INIT;

std::string test_name() {
  std::string s = G->binary + ":";
  const ::testing::TestInfo *ti = ::testing::UnitTest::GetInstance()->current_test_info();
  if (ti) {
    s += ti->test_suite_name();
    s += ".";
    s += ti->name();
  } else {
    s += "<none>";
  }
  return s;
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

int pass_through(const Entry &e, const Args &a) {
  if (t_real) ++t_nested;
  ++t_depth;
  const int rc = e.call(a);
  --t_depth;
  return rc;
}

bool in_record(const Operand &d, const Op &o) { return is_output(d.kind) && o.recorded && !o.null; }

// rc and recorded outputs (bytes per operand) of one execution.
struct Outs {
  int rc = 0;
  std::vector<unsigned char> op[MAXOP];
};
thread_local Outs t_base, t_test, t_x, t_y, t_z;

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

// Read every recorded output of the test after its call; false if any is unreadable.
bool outs_test(const Entry &e, const Args &a, int rc, Outs &out) {
  bool ok = true;
  out.rc = rc;
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    Op &o = t_op[i];
    out.op[i].clear();
    if (!in_record(d, o)) continue;
    out.op[i].assign((size_t)o.ext * o.esize, 0);
    std::vector<iovec> &l = t_iov_l, &r = t_iov_r;
    l.clear();
    r.clear();
    if (is_vgpr(d.kind)) {
      for (uint32_t s = 0; s < o.ext; ++s) {
        l.push_back({&out.op[i][(size_t)s * o.esize], o.esize});
        r.push_back({(void *)o.slots[s], o.esize});
      }
    } else if (o.ext) {
      l.push_back({out.op[i].data(), out.op[i].size()});
      r.push_back({(void *)a.ptr[i], out.op[i].size()});
    }
    ok &= read_prefix(l.data(), r.data(), l.size()) == l.size();
  }
  return ok;
}

// Same rc and, on success, the same recorded outputs (status optional).
bool same_outs(const Entry &e, const Outs &x, const Outs &y, bool with_status) {
  if (x.rc != y.rc) return false;
  if (x.rc != 0) return true;
  for (int i = 0; i < e.nop; ++i) {
    if (!with_status && e.op[i].kind == K_STATUS) continue;
    if (x.op[i] != y.op[i]) return false;
  }
  return true;
}

// Kind of a 32-bit word difference: a NaN-versus-NaN difference in sign only or in payload,
// per format (f32 word, else f16 or bf16 halves), or a value difference.
void word_nature(uint32_t x, uint32_t y, std::vector<std::string> &kinds) {
  auto add = [&](const char *k) {
    if (std::find(kinds.begin(), kinds.end(), k) == kinds.end()) kinds.push_back(k);
  };
  auto nan32 = [](uint32_t v) { return (v & 0x7f800000u) == 0x7f800000u && (v & 0x7fffffu); };
  if (nan32(x) && nan32(y)) {
    add((x ^ y) == 0x80000000u ? "f32_nan_sign" : "f32_nan_payload");
    return;
  }
  for (int half = 0; half < 2; ++half) {
    const uint32_t hx = x >> (16 * half) & 0xffff, hy = y >> (16 * half) & 0xffff;
    if (hx == hy) continue;
    auto f16 = [](uint32_t v) { return (v & 0x7c00) == 0x7c00 && (v & 0x3ff); };
    auto bf16 = [](uint32_t v) { return (v & 0x7f80) == 0x7f80 && (v & 0x7f); };
    if (f16(hx) && f16(hy)) {
      add((hx ^ hy) == 0x8000 ? "f16_nan_sign" : "f16_nan_payload");
    } else if (bf16(hx) && bf16(hy)) {
      add((hx ^ hy) == 0x8000 ? "bf16_nan_sign" : "bf16_nan_payload");
    } else {
      add("value");
    }
  }
}

int nan_width(uint8_t f) {
  switch (f) {
  case NF_F16:
  case NF_BF16: return 16;
  case NF_F32: return 32;
  case NF_F64: return 64;
  case NF_FP8:
  case NF_BF8:
  case NF_FP8_FNUZ:
  case NF_BF8_FNUZ: return 8;
  default: return 0;
  }
}

bool is_nan(uint8_t f, uint64_t v) {
  switch (f) {
  case NF_F16: return (v & 0x7c00) == 0x7c00 && (v & 0x3ff);
  case NF_BF16: return (v & 0x7f80) == 0x7f80 && (v & 0x7f);
  case NF_F32: return (v & 0x7f800000u) == 0x7f800000u && (v & 0x7fffffu);
  case NF_F64:
    return (v & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (v & 0xfffffffffffffull);
  case NF_FP8: return (v & 0x7f) == 0x7f;
  case NF_BF8: return (v & 0x7c) == 0x7c && (v & 0x3);
  case NF_FP8_FNUZ:
  case NF_BF8_FNUZ: return v == 0x80;
  default: return false;
  }
}

// Whether the w-bit elements of x and y (w = 8, 16, 32 or 64; n bytes) are equal or both NaN.
bool same_or_nan(uint8_t f, int w, const unsigned char *x, const unsigned char *y, size_t n) {
  const size_t eb = (size_t)w / 8;
  for (size_t off = 0; off + eb <= n; off += eb) {
    uint64_t ex = 0, ey = 0;
    memcpy(&ex, x + off, eb);
    memcpy(&ey, y + off, eb);
    if (ex != ey && !(is_nan(f, ex) && is_nan(f, ey))) return false;
  }
  return n % eb == 0 || memcmp(x + n / eb * eb, y + n / eb * eb, n % eb) == 0;
}

// NaN freedom (SPEC section 3): equal rc and status, and every differing output element is a NaN
// in both t and b under the operand's NanFormat. A VGPR operand's lane bits are its VGPR words for
// that lane concatenated (VGPR 0 lowest); lanes outside EXEC must be equal.
bool nan_only(const Entry &e, const Args &a, const Outs &t, const Outs &b) {
  if (t.rc != b.rc) return false;
  uint64_t exec = ~0ull;
  for (int i = 0; i < e.nop; ++i) {
    if (e.op[i].kind == K_EXEC) exec = a.val[i];
  }
  bool differs = false;
  for (int i = 0; i < e.nop; ++i) {
    const std::vector<unsigned char> &x = t.op[i], &y = b.op[i];
    if (x == y) continue;
    differs = true;
    const Operand &d = e.op[i];
    const int w = nan_width(d.nan);
    if (d.kind == K_STATUS || !w || x.size() != y.size()) return false;
    if (!is_vgpr(d.kind)) {
      if (!same_or_nan(d.nan, w, x.data(), y.data(), x.size())) return false;
      continue;
    }
    const size_t lanes = e.lanes, regs = x.size() / (lanes * 4);
    for (size_t l = 0; l < lanes; ++l) {
      unsigned char lx[NPTRMAX * 4], ly[NPTRMAX * 4];
      for (size_t r = 0; r < regs; ++r) {
        memcpy(lx + r * 4, &x[(r * lanes + l) * 4], 4);
        memcpy(ly + r * 4, &y[(r * lanes + l) * 4], 4);
      }
      if (memcmp(lx, ly, regs * 4) == 0) continue;
      if (!(exec >> l & 1) || !same_or_nan(d.nan, w, lx, ly, regs * 4)) return false;
    }
  }
  return differs;
}

// Nature of the difference between the test's result t and a level-0 result b, and the first
// differing word as {"operand", "at", "test", "baseline"} JSON.
std::string nature(const Entry &e, const Outs &t, const Outs &b, std::string *first) {
  first->clear();
  if (t.rc != b.rc) return "rc";
  std::vector<std::string> kinds;
  for (int i = 0; i < e.nop; ++i) {
    const std::vector<unsigned char> &x = t.op[i], &y = b.op[i];
    if (x == y) continue;
    const Op &o = t_op[i];
    for (size_t off = 0; off + 4 <= x.size() && off + 4 <= y.size(); off += 4) {
      uint32_t wx, wy;
      memcpy(&wx, &x[off], 4);
      memcpy(&wy, &y[off], 4);
      if (wx == wy) continue;
      if (e.op[i].kind == K_STATUS) {
        if (std::find(kinds.begin(), kinds.end(), "status") == kinds.end()) kinds.push_back("status");
      } else {
        word_nature(wx, wy, kinds);
      }
      if (first->empty()) {
        std::string at;
        if (is_vgpr(e.op[i].kind)) {
          const size_t w = off / 4;
          at = "[" + std::to_string(w / e.lanes) + "][" + std::to_string(w % e.lanes) + "]";
        } else {
          at = "[" + std::to_string(off / o.esize) + "]+" + std::to_string(off % o.esize);
        }
        *first = "{\"operand\":";
        quote(*first, e.op[i].name);
        *first += ",\"at\":";
        quote(*first, at.c_str());
        *first += ",\"test\":";
        hex(*first, wx);
        *first += ",\"baseline\":";
        hex(*first, wy);
        *first += "}";
      }
    }
  }
  std::sort(kinds.begin(), kinds.end());
  std::string s;
  for (const std::string &k : kinds) s += (s.empty() ? "" : "+") + k;
  return s.empty() ? "none" : s;
}

// Test-memory ranges of the pointer operands (one per VGPR slot, one per element array) and,
// after place_alias, their private addresses in the aliased layout.
struct Range {
  uintptr_t lo, hi;
  int op;
  uint32_t slot;
  unsigned char *priv;
  bool operator<(const Range &r) const {
    return lo != r.lo ? lo < r.lo : hi != r.hi ? hi < r.hi : op != r.op ? op < r.op : slot < r.slot;
  }
};
thread_local std::vector<Range> t_ranges;

void collect_ranges(const Entry &e, const Args &a, std::vector<Range> &v) {
  v.clear();
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind) || o.null || o.ext == 0) continue;
    if (is_vgpr(e.op[i].kind)) {
      for (uint32_t s = 0; s < o.ext; ++s)
        v.push_back({(uintptr_t)o.slots[s], (uintptr_t)o.slots[s] + o.esize, i, s, nullptr});
    } else {
      v.push_back({(uintptr_t)a.ptr[i], (uintptr_t)a.ptr[i] + (size_t)o.ext * o.esize, i, 0,
                   nullptr});
    }
  }
  std::sort(v.begin(), v.end());
}

// Private copies that overlap exactly as the test's operands do (each cluster of overlapping
// ranges keeps its layout and its address modulo 64); false if they do not fit.
bool place_alias(const Entry &e, Args &b, const Args &a, uint64_t flags) {
  Arena *ar = arena();
  std::vector<Range> &v = t_ranges;
  b = a;
  b.flags = flags;
  size_t used = 0;
  for (size_t k = 0; k < v.size();) {
    const uintptr_t lo = v[k].lo;
    uintptr_t hi = v[k].hi;
    size_t end = k + 1;
    while (end < v.size() && v[end].lo < hi) hi = std::max(hi, v[end++].hi);
    used = (used + 63) / 64 * 64 + lo % 64;
    if (used + (hi - lo) > ACAP) return false;
    for (size_t j = k; j < end; ++j) v[j].priv = ar->alias + used + (v[j].lo - lo);
    used += hi - lo;
    k = end;
  }
  for (const Range &r : v) {
    const Op &o = t_op[r.op];
    const unsigned char *src = is_vgpr(e.op[r.op].kind)
                                   ? (const unsigned char *)&o.words[(size_t)r.slot * e.lanes]
                                   : o.bytes.data();
    memcpy(r.priv, src, r.hi - r.lo);
  }
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind)) continue;
    if (o.null) {
      b.ptr[i] = nullptr;
    } else if (is_vgpr(e.op[i].kind)) {
      b.ptr[i] = ar->aptrs[i];
    } else {
      b.ptr[i] = ar->eend[i]; // replaced below when the extent is nonzero
    }
  }
  for (const Range &r : v) {
    if (is_vgpr(e.op[r.op].kind)) {
      ar->aptrs[r.op][r.slot] = (uint32_t *)r.priv;
    } else {
      b.ptr[r.op] = r.priv;
    }
  }
  return true;
}

// Run with the aliased layout; outputs are read back through each operand's own addresses.
int run_alias(const Entry &e, const Args &a, uint64_t flags, Outs &out) {
  Arena *ar = arena();
  Args b;
  int rc = NOFIT;
  if (place_alias(e, b, a, flags)) rc = call_private(e, b);
  out.rc = rc;
  for (int i = 0; i < e.nop; ++i) out.op[i].clear();
  if (rc != NOFIT && rc != FAULTED) {
    for (const Range &r : t_ranges) {
      if (!in_record(e.op[r.op], t_op[r.op])) continue;
      std::vector<unsigned char> &dst = out.op[r.op];
      const size_t at = is_vgpr(e.op[r.op].kind) ? (size_t)r.slot * t_op[r.op].esize : 0;
      if (dst.size() < at + (r.hi - r.lo)) dst.resize(at + (r.hi - r.lo));
      memcpy(&dst[at], r.priv, r.hi - r.lo);
    }
  }
  for (const Range &r : t_ranges) {
    if (is_vgpr(e.op[r.op].kind)) ar->aptrs[r.op][r.slot] = (uint32_t *)(ar->gwin[r.op] + r.slot * SLOTWIN);
  }
  return rc;
}

// Run with the given layout and return the outputs (separate layout: private storage).
int run_layout(const Entry &e, const Args &a, uint64_t flags, bool aliased, Outs &out) {
  if (aliased) return run_alias(e, a, flags, out);
  const int rc = run_private(e, a, flags);
  outs_private(e, rc, out);
  return rc;
}

struct ErrnoKeeper {
  int value;
  ~ErrnoKeeper() { errno = value; }
};

struct FenvKeeper {
  fenv_t env;
  ~FenvKeeper() { fesetenv(&env); }
};

} // namespace

int record(int id, Args &a) {
  const Entry &e = ENTRIES[id];
  if (!ENABLED || t_depth > 0) return pass_through(e, a);
  const int test_errno = errno;
  fenv_t test_env;
  fegetenv(&test_env);
  fesetenv(FE_DFL_ENV);
  const int mode = (int)(a.flags >> 16) & 7;
  const int level = (int)(a.flags & CPU_MASK);
  const bool status_mode = mode == 3 || mode == 7;
  const uint64_t base_flags = a.flags & ~CPU_MASK;

  // 1. Initial extents (M8 hint) and snapshot, before the test's call may overwrite inputs.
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
    outs_private(e, rc, t_base);
  }

  // 4. The test's own call, exactly as made, with its errno and FP environment.
  t_depth = 1;
  t_real = true;
  fesetenv(&test_env);
  errno = test_errno;
  const int rc_t = e.call(a);
  const ErrnoKeeper keep_errno{errno};
  FenvKeeper keep_env;
  fegetenv(&keep_env.env);
  fesetenv(FE_DFL_ENV);
  t_real = false;
  t_depth = 0;

  std::lock_guard<std::mutex> lock(G->mu);
  G->calls[id][mode]++;
  G->nested += t_nested;
  t_nested = 0;
  G->levels[level]++;
  if (level != 0) G->calls_simd[id][mode]++;
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind)) continue;
    if (o.clipped) G->clipped[{id, e.op[i].name}]++;
    if (o.extended) G->extended[{id, e.op[i].name}]++;
    if (o.shrunk) G->shrunk[{id, e.op[i].name}]++;
    if (e.op[i].kind == K_STATUS && !status_mode && o.recorded) G->n_status_low[id]++;
    uint32_t &m = G->max_ext[{id, i}];
    m = std::max(m, o.ext);
  }
  if (fail != OK) {
    G->fail[{id, REASONS[fail]}]++;
    return rc_t;
  }

  // 5. Compare the test's result with the reference.
  const bool readable = outs_test(e, a, rc_t, t_test);
  bool same = readable && same_outs(e, t_test, t_base, true);

  // Overlaps between test operands, and between VGPRs of one operand.
  collect_ranges(e, a, t_ranges);
  std::vector<std::pair<int, int>> aliases;
  bool outputs_overlap = false, partial = false;
  for (size_t k = 0; k < t_ranges.size(); ++k) {
    for (size_t j = k + 1; j < t_ranges.size() && t_ranges[j].lo < t_ranges[k].hi; ++j) {
      const Range &x = t_ranges[k], &y = t_ranges[j];
      const bool ox = is_output(e.op[x.op].kind), oy = is_output(e.op[y.op].kind);
      if (ox && oy) outputs_overlap = true;
      if ((ox || oy) && (x.lo != y.lo || x.hi != y.hi)) partial = true;
      const std::pair<int, int> p(std::min(x.op, y.op), std::max(x.op, y.op));
      if (std::find(aliases.begin(), aliases.end(), p) == aliases.end()) aliases.push_back(p);
    }
  }
  std::sort(aliases.begin(), aliases.end());

  std::string category, kind, first, diagnosis;
  bool aliased_layout = false;
  if (!same) {
    const Outs *ref = &t_base;
    if (outputs_overlap || partial) {
      // Reproduce the test's overlap layout at CPU level 0.
      const int rc = run_alias(e, a, base_flags, t_x);
      if (rc == FAULTED || rc == NOFIT) {
        category = "aliased_unverified";
        G->alias[{id, "unverified"}]++;
      } else if (readable && same_outs(e, t_test, t_x, true)) {
        category = outputs_overlap ? "aliased_outputs" : "aliased_partial";
        G->alias[{id, "reproduced"}]++;
      } else {
        G->alias[{id, "differs"}]++;
        aliased_layout = true;
        ref = &t_x;
      }
    }
    if (category.empty()) {
      category = level > CPU_MAX ? "invalid_cpu_level" : level == 0 ? "level0" : "simd";
    }
    kind = nature(e, t_test, *ref, &first);
    // The call's flags at CPU level 0 with the semantics field cleared (Loose).
    const uint64_t loose_l0 = a.flags & ~(CPU_MASK | 0x70000ull);
    int rc_s = NOT_RUN; // strict at CPU level 0 in the same layout, run on demand
    auto strict_rejects = [&] {
      if (rc_s == NOT_RUN) rc_s = run_layout(e, a, loose_l0 | 2ull << 16, aliased_layout, t_y);
      return rc_s != 0 && rc_s != FAULTED && rc_s != NOFIT;
    };
    // NaN freedom (SPEC section 3): on a NaN-free call the NaN bits of floating-point output
    // elements are free, so a difference only there is permitted.
    const bool nan_diff = (category == "level0" || category == "simd") && readable &&
                          nan_only(e, a, t_test, *ref);
    if (nan_diff) G->nan_only[id][mode]++;
    if (nan_diff &&
        ((e.nan_loose >> mode & 1) || ((e.nan_percall >> mode & 1) && strict_rejects()))) {
      category = "nan_freedom";
      if (rc_s != NOT_RUN) diagnosis = "{\"rc_strict\":" + std::to_string(rc_s) + "}";
    }
    // Best-effort and Compatibility calls resolve per call: the call took the Loose fallback
    // when its level-0 result equals Loose at level 0 and the test's result equals Loose at
    // the test's CPU level (same layout). Best-effort is exact wherever strict supports the
    // controls, so for it strict must also reject the call.
    if (category == "simd" && (mode == 1 || mode == 7)) {
      strict_rejects();
      run_layout(e, a, loose_l0, aliased_layout, t_y);
      const bool base_loose = same_outs(e, t_y, *ref, false);
      run_layout(e, a, loose_l0 | (uint64_t)level, aliased_layout, t_z);
      const bool test_loose = readable && same_outs(e, t_z, t_test, false);
      if (base_loose && test_loose && (mode == 7 || strict_rejects())) {
        category = "simd_loose_fallback";
      }
      diagnosis = "{\"rc_strict\":" + std::to_string(rc_s) +
                  ",\"baseline_equals_loose\":" + (base_loose ? "true" : "false") +
                  ",\"test_equals_loose_at_test_level\":" + (test_loose ? "true" : "false") + "}";
    }
    G->mismatch[{id, mode, category + "/" + kind}]++;
  }

  // 6. Key on what is recorded, dedup and caps.
  const uint64_t ctrl = e.ctrl >= 0 ? a.val[e.ctrl] : 0;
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
  const Key key{h.a, h.b};
  bool keep = false;
  if (G->kept.count(key)) {
    G->n_dup[id]++;
  } else {
    uint32_t &k = G->per_key[{id, mode, ctrl}];
    if (k >= CAP_KEY || G->per_entry[id] >= CAP_ENTRY) {
      G->n_cap[id]++;
    } else {
      ++k;
      G->per_entry[id]++;
      G->n_kept[id]++;
      G->kept.insert(key);
      keep = true;
    }
  }
  bool sample = false;
  if (!same) {
    int &n = G->samples[{id, mode, category + "/" + kind}];
    if (n < SAMPLES) {
      ++n;
      sample = true;
    }
  }
  if (!keep && !sample) return rc_t;

  // 7. Serialize the record.
  std::string s = "{\"v\":1,\"entry\":";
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
  s += "},\"out\":{\"rc\":" + std::to_string(t_base.rc);
  if (t_base.rc == 0) {
    for (int i = 0; i < e.nop; ++i) {
      const Operand &d = e.op[i];
      const Op &o = t_op[i];
      if (!is_output(d.kind) || !o.recorded) continue;
      s += ',';
      put_key(s, d.name);
      const unsigned char *p = t_base.op[i].data();
      put_value(s, e, i, (const uint32_t *)p, p);
    }
  }
  s += "},\"src\":{\"test\":";
  quote(s, test_name().c_str());
  s += ",\"cpu_level_in_test\":" + std::to_string(level);
  s += same ? ",\"baseline_matches_test\":true" : ",\"baseline_matches_test\":false";
  s += ",\"extents\":{";
  first_key = true;
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind) || !o.recorded || o.null) continue;
    if (!first_key) s += ',';
    first_key = false;
    put_key(s, e.op[i].name);
    s += std::to_string(o.ext);
  }
  s += '}';
  if (!aliases.empty()) {
    s += ",\"aliased\":[";
    for (size_t k = 0; k < aliases.size(); ++k) {
      s += k ? ",[" : "[";
      quote(s, e.op[aliases[k].first].name);
      s += ',';
      quote(s, e.op[aliases[k].second].name);
      s += ']';
    }
    s += ']';
  }
  s += "}}";

  if (keep) {
    char head[64];
    snprintf(head, sizeof head, "%016llx%016llx\t", (unsigned long long)key.a,
             (unsigned long long)key.b);
    G->rec_buf += head;
    G->rec_buf += e.name;
    G->rec_buf += '\t' + std::to_string(mode) + '\t';
    snprintf(head, sizeof head, "%llx\t", (unsigned long long)ctrl);
    G->rec_buf += head;
    G->rec_buf += s;
    G->rec_buf += '\n';
  }
  if (sample) {
    std::string m = "{\"category\":";
    quote(m, category.c_str());
    m += ",\"nature\":";
    quote(m, kind.c_str());
    m += ",\"mode\":" + std::to_string(mode) + ",\"cpu_level\":" + std::to_string(level) +
         ",\"rc_test\":" + std::to_string(rc_t) + ",\"rc_baseline\":" + std::to_string(t_base.rc);
    m += ",\"layout\":";
    m += aliased_layout ? "\"aliased\"" : "\"separate\"";
    if (!first.empty()) m += ",\"first_difference\":" + first;
    if (!diagnosis.empty()) m += ",\"diagnosis\":" + diagnosis;
    m += ",\"test_out\":{";
    if (rc_t == 0 && readable) {
      bool f = true;
      for (int i = 0; i < e.nop; ++i) {
        const Operand &d = e.op[i];
        const Op &o = t_op[i];
        if (!in_record(d, o)) continue;
        m += f ? "" : ",";
        f = false;
        put_key(m, d.name);
        const unsigned char *p = t_test.op[i].data();
        put_value(m, e, i, (const uint32_t *)p, p);
      }
    }
    m += "},\"record\":" + s + "}\n";
    G->mis_buf += m;
  }
  flush(false);
  return rc_t;
}

} // namespace rec
