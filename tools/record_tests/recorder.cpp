// SPDX-License-Identifier: MIT
// V1 recorder runtime: linked with the generated wrappers into every upstream test binary.
//
// For each outermost rj_arith call of a test (thread-local depth counter; calls that the
// library makes to other public entries, and calls made while recording, pass through):
//   1. snapshot every input operand and the pre-call contents of every output operand from
//      test memory, with the M8 extents of the entry, reading test memory through
//      process_vm_readv on self so that a short or invalid test buffer only shortens the
//      snapshot (the recorder never faults on test memory);
//   2. re-execute the call at CPU level 0 (flags bits 3..0 cleared) on private copies: VGPR
//      slots beyond the snapshot point at distinct PROT_NONE windows, element arrays end at a
//      PROT_NONE page, status pointers are PROT_NONE in modes 0..2. A fault on a guard extends
//      that operand's snapshot (from the still unmodified test memory) and restarts; a fault
//      elsewhere, or an extension the test memory cannot satisfy, drops the record;
//   3. call the real entry with the test's own arguments and return its rc unchanged;
//   4. compare the test's rc and outputs with the baseline (baseline_matches_test) and
//      classify a mismatch: aliased_outputs (two output ranges of the test call overlap, so
//      the result depends on store order), aliased_partial (an input partially overlaps an
//      output), invalid_cpu_level, level0, or simd. A simd mismatch in Best-effort or
//      Compatibility mode is re-run in strict and loose modes; when strict rejects the call
//      and both paths equal their own Loose result it is simd_loose_fallback;
//   5. deduplicate on (entry, flags, instruction_flags, exec, in) and keep at most CAP_KEY
//      records per (entry, mode, control word) and CAP_ENTRY per entry.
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
constexpr uint32_t CAP_KEY = 64, CAP_ENTRY = 2000;
constexpr int MAX_RESTART = 1100; // enough to grow one VGPR operand slot by slot to NPTRMAX
constexpr int SAMPLES = 4;        // mismatch samples per (entry, mode, category)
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
  sigaction(sig, sig == SIGSEGV ? &OLD_SEGV : &OLD_BUS, nullptr);
}

unsigned char *map_region(size_t bytes, int prot) {
  void *p = mmap(nullptr, bytes, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) {
    perror("rj_record: mmap");
    abort();
  }
  return (unsigned char *)p;
}

// RW pages for `bytes` (rounded up) followed by one PROT_NONE page; returns the guard page.
unsigned char *guarded(size_t bytes) {
  const size_t rw = (bytes + PAGE - 1) / PAGE * PAGE;
  unsigned char *p = map_region(rw + PAGE, PROT_READ | PROT_WRITE);
  if (mprotect(p + rw, PAGE, PROT_NONE) != 0) {
    perror("rj_record: mprotect");
    abort();
  }
  return p + rw;
}

// Private storage of one thread, one set of buffers per operand index.
struct Arena {
  uint32_t **ptrs[MAXOP];      // NPTRMAX slot pointers ending at a guard page
  uint32_t *data[MAXOP];       // NPTRMAX x 64 lane words
  unsigned char *gwin[MAXOP];  // NPTRMAX x SLOTWIN bytes, PROT_NONE
  unsigned char *eend[MAXOP];  // end of an ECAP-byte element buffer (guard page)
};
thread_local Arena *t_arena;

Arena *arena() {
  if (!t_arena) {
    Arena *a = new Arena;
    for (int i = 0; i < MAXOP; ++i) {
      a->ptrs[i] = (uint32_t **)(guarded(NPTRMAX * sizeof(uint32_t *)) -
                                 NPTRMAX * sizeof(uint32_t *));
      a->data[i] = (uint32_t *)map_region(NPTRMAX * 64 * 4, PROT_READ | PROT_WRITE);
      a->gwin[i] = map_region(NPTRMAX * SLOTWIN, PROT_NONE);
      a->eend[i] = guarded(ECAP);
      for (int s = 0; s < NPTRMAX; ++s) a->ptrs[i][s] = (uint32_t *)(a->gwin[i] + s * SLOTWIN);
    }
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

struct Op {
  bool null = false, recorded = false, clipped = false, extended = false;
  uint32_t ext = 0, esize = 0, bound = 0; // extent in VGPRs or elements; element bytes
  std::vector<const uint32_t *> slots;    // VGPR: test lane-word pointers
  std::vector<uint32_t> words;            // VGPR snapshot (ext x lanes)
  std::vector<unsigned char> bytes;       // element snapshot (ext x esize)
  std::vector<uint32_t> after;            // test outputs after the call (comparison)
  std::vector<unsigned char> after_bytes;
  void reset() {
    null = recorded = clipped = extended = false;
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
  std::vector<std::array<uint64_t, 8>> calls, calls_simd;
  std::vector<uint64_t> n_kept, n_dup, n_cap, n_status_low;
  uint64_t nested = 0, levels[16] = {};
  std::map<std::pair<int, std::string>, uint64_t> fail, extended, clipped;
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

const char *const REASONS[] = {"", "baseline_fault", "extent_limit", "unreadable", "restarts"};
enum Fail { OK, BASELINE_FAULT, EXTENT_LIMIT, UNREADABLE, RESTARTS };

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

constexpr int FAULTED = -1000;

// Run the entry with `flags` on private copies of the snapshot; FAULTED on a fault (address in
// t_fault). The outputs stay in private storage until the next run.
int run_private(const Entry &e, const Args &a, uint64_t flags) {
  Args b;
  place(e, b, a, flags);
  bool faulted;
  t_depth = 1;
  const int rc = guarded_call(e, b, &faulted);
  t_depth = 0;
  unplace(e);
  return faulted ? FAULTED : rc;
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
      if (addr - p < PAGE) {
        *need = NPTRMAX + 1;
        return i;
      }
    } else {
      const uintptr_t g = (uintptr_t)ar->eend[i];
      if (addr - g < PAGE) {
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

// Recorded outputs, concatenated in operand order, from private storage or from the test's
// memory read after its call (o.after / o.after_bytes).
void flat_private(const Entry &e, bool with_status, std::vector<unsigned char> &v) {
  Arena *ar = arena();
  v.clear();
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (!in_record(d, o) || (d.kind == K_STATUS && !with_status)) continue;
    const unsigned char *p = is_vgpr(d.kind) ? (const unsigned char *)ar->data[i]
                                             : ar->eend[i] - (size_t)o.ext * o.esize;
    v.insert(v.end(), p, p + (size_t)o.ext * o.esize);
  }
}

void flat_after(const Entry &e, bool with_status, std::vector<unsigned char> &v) {
  v.clear();
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (!in_record(d, o) || (d.kind == K_STATUS && !with_status)) continue;
    const unsigned char *p = is_vgpr(d.kind) ? (const unsigned char *)o.after.data()
                                             : o.after_bytes.data();
    v.insert(v.end(), p, p + (size_t)o.ext * o.esize);
  }
}

// Read every recorded output of the test after its call; false if any is unreadable.
bool read_after(const Entry &e, const Args &a) {
  bool ok = true;
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    Op &o = t_op[i];
    if (!in_record(d, o)) continue;
    if (is_vgpr(d.kind)) {
      o.after.assign((size_t)o.ext * e.lanes, 0);
      std::vector<iovec> &l = t_iov_l, &r = t_iov_r;
      l.clear();
      r.clear();
      for (uint32_t s = 0; s < o.ext; ++s) {
        l.push_back({&o.after[(size_t)s * e.lanes], (size_t)e.lanes * 4});
        r.push_back({(void *)o.slots[s], (size_t)e.lanes * 4});
      }
      ok &= read_prefix(l.data(), r.data(), l.size()) == l.size();
    } else {
      o.after_bytes.assign((size_t)o.ext * o.esize, 0);
      iovec l = {o.after_bytes.data(), o.after_bytes.size()};
      iovec r = {(void *)a.ptr[i], o.after_bytes.size()};
      ok &= o.after_bytes.empty() || read_prefix(&l, &r, 1) == 1;
    }
  }
  return ok;
}

thread_local std::vector<unsigned char> t_flat_a, t_flat_b, t_flat_c, t_flat_d;

} // namespace

int record(int id, Args &a) {
  const Entry &e = ENTRIES[id];
  if (!ENABLED || t_depth > 0) return pass_through(e, a);
  const int mode = (int)(a.flags >> 16) & 7;
  const int level = (int)(a.flags & CPU_MASK);
  const bool status_mode = mode == 3 || mode == 7;
  const uint64_t base_flags = a.flags & ~CPU_MASK;

  // 1. Initial extents and snapshot (before the test's call, which may overwrite inputs).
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
    if (d.shape == S_SCALAR || d.shape == S_BVHCTL || d.shape == S_LODCTL) {
      o.bound = std::min<uint32_t>(o.bound, 1); // one pointee by contract
    }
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

  // 3. The test's own call, exactly as made.
  t_depth = 1;
  t_real = true;
  const int rc_t = e.call(a);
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
    if (e.op[i].kind == K_STATUS && !status_mode && o.recorded) G->n_status_low[id]++;
    uint32_t &m = G->max_ext[{id, i}];
    m = std::max(m, o.ext);
  }
  if (fail != OK) {
    G->fail[{id, REASONS[fail]}]++;
    return rc_t;
  }

  // 4. Compare the test's result with the baseline.
  const bool readable = read_after(e, a);
  bool same = rc_t == rc_b;
  if (same && rc_b == 0) {
    flat_private(e, true, t_flat_a);
    flat_after(e, true, t_flat_b);
    same = readable && t_flat_a == t_flat_b;
  }

  // Aliasing between test operands, and between VGPRs of one operand (overlapping lane words
  // or element ranges). Two overlapping output ranges make the result depend on store order;
  // an input overlapping an output partially violates the whole-VGPR aliasing contract.
  // Whole-VGPR input/output aliasing is allowed and must not change the result.
  std::vector<std::pair<std::pair<uintptr_t, uintptr_t>, int>> ranges;
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind) || o.null) continue;
    if (is_vgpr(e.op[i].kind)) {
      for (uint32_t s = 0; s < o.ext; ++s)
        ranges.push_back({{(uintptr_t)o.slots[s], (uintptr_t)o.slots[s] + e.lanes * 4u}, i});
    } else if (o.ext) {
      ranges.push_back({{(uintptr_t)a.ptr[i], (uintptr_t)a.ptr[i] + (size_t)o.ext * o.esize}, i});
    }
  }
  std::sort(ranges.begin(), ranges.end());
  std::vector<std::pair<int, int>> aliases;
  bool outputs_overlap = false, partial = false;
  std::vector<std::pair<std::pair<uintptr_t, uintptr_t>, int>> active; // ranges still open
  for (auto &rg : ranges) {
    const int i = rg.second;
    size_t k = 0;
    for (size_t j = 0; j < active.size(); ++j) {
      if (active[j].first.second <= rg.first.first) continue;
      active[k++] = active[j];
      const int o = active[j].second;
      const bool out_i = is_output(e.op[i].kind), out_o = is_output(e.op[o].kind);
      if (out_i && out_o) outputs_overlap = true;
      if ((out_i || out_o) && active[j].first != rg.first) partial = true;
      const std::pair<int, int> p(std::min(o, i), std::max(o, i));
      if (std::find(aliases.begin(), aliases.end(), p) == aliases.end()) aliases.push_back(p);
    }
    active.resize(k);
    active.push_back(rg);
  }
  std::sort(aliases.begin(), aliases.end());

  std::string category, diagnosis;
  if (!same) {
    category = outputs_overlap   ? "aliased_outputs"
               : partial         ? "aliased_partial"
               : level > CPU_MAX ? "invalid_cpu_level"
               : level == 0      ? "level0"
                                 : "simd";
    // Best-effort and Compatibility calls resolve per call: when strict rejects the same call
    // and both paths reproduce their own Loose result, the call took the Loose fallback.
    if (category == "simd" && (mode == 1 || mode == 7)) {
      const uint64_t loose = a.flags & ~(CPU_MASK | 0x70000ull);
      flat_private(e, false, t_flat_a); // this mode at the baseline
      flat_after(e, false, t_flat_b);   // this mode at the test's level
      const int rc_s = run_private(e, a, loose | 2ull << 16);
      const int rc_l0 = run_private(e, a, loose);
      flat_private(e, false, t_flat_c);
      const int rc_ln = run_private(e, a, loose | (uint64_t)level);
      flat_private(e, false, t_flat_d);
      const bool base_loose = rc_l0 == rc_b && t_flat_c == t_flat_a;
      const bool test_loose = rc_ln == rc_t && t_flat_d == t_flat_b;
      if (rc_s != 0 && rc_s != FAULTED && base_loose && test_loose) category = "simd_loose_fallback";
      diagnosis = "{\"rc_strict\":" + std::to_string(rc_s) +
                  ",\"baseline_equals_loose\":" + (base_loose ? "true" : "false") +
                  ",\"test_equals_loose_at_test_level\":" + (test_loose ? "true" : "false") + "}";
      if (run_private(e, a, base_flags) != rc_b) {
        G->fail[{id, "nondeterministic_rerun"}]++;
        return rc_t;
      }
    }
    G->mismatch[{id, mode, category}]++;
  }

  // 5. Key, dedup and caps.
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
    h.word((uint64_t)o.recorded << 1 | o.null);
    if (!o.recorded || o.null) continue;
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
    int &n = G->samples[{id, mode, category}];
    if (n < SAMPLES) {
      ++n;
      sample = true;
    }
  }
  if (!keep && !sample) return rc_t;

  // 6. Serialize the record.
  Arena *ar = arena();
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
  bool first = true;
  for (int i = 0; i < e.nop; ++i) {
    const Operand &d = e.op[i];
    const Op &o = t_op[i];
    if (d.kind == K_EXEC || d.kind == K_IFLAGS || (is_ptr(d.kind) && !o.recorded)) continue;
    if (!first) s += ',';
    first = false;
    put_key(s, d.name);
    if (!is_ptr(d.kind)) {
      hex(s, a.val[i]);
    } else {
      put_value(s, e, i, o.words.data(), o.bytes.data());
    }
  }
  s += "},\"out\":{\"rc\":" + std::to_string(rc_b);
  if (rc_b == 0) {
    for (int i = 0; i < e.nop; ++i) {
      const Operand &d = e.op[i];
      const Op &o = t_op[i];
      if (!is_output(d.kind) || !o.recorded) continue;
      s += ',';
      put_key(s, d.name);
      put_value(s, e, i, ar->data[i], ar->eend[i] - (size_t)o.ext * o.esize);
    }
  }
  s += "},\"src\":{\"test\":";
  quote(s, test_name().c_str());
  s += ",\"cpu_level_in_test\":" + std::to_string(level);
  s += same ? ",\"baseline_matches_test\":true" : ",\"baseline_matches_test\":false";
  s += ",\"extents\":{";
  first = true;
  for (int i = 0; i < e.nop; ++i) {
    const Op &o = t_op[i];
    if (!is_ptr(e.op[i].kind) || !o.recorded || o.null) continue;
    if (!first) s += ',';
    first = false;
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
    m += ",\"mode\":" + std::to_string(mode) + ",\"cpu_level\":" + std::to_string(level) +
         ",\"rc_test\":" + std::to_string(rc_t) + ",\"rc_baseline\":" + std::to_string(rc_b);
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
        put_value(m, e, i, o.after.data(), o.after_bytes.data());
      }
    }
    m += "},\"record\":" + s + "}\n";
    G->mis_buf += m;
  }
  flush(false);
  return rc_t;
}

} // namespace rec

