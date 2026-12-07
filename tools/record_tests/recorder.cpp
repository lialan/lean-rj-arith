// SPDX-License-Identifier: MIT
// V1 recorder runtime: linked with the generated wrappers into every upstream test binary.
//
// For each outermost rj_arith call of a test (thread-local depth counter; calls that the
// library makes to other public entries, and calls made while recording, pass through), steps 1
// to 3 being reference() of reference.h (shared with the oracle vector generator):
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
#include "reference.h"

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

constexpr uint32_t CAP_KEY = 64, CAP_ENTRY = 2000;
constexpr int SAMPLES = 4;        // mismatch samples per (entry, mode, category, nature)
constexpr int CPU_MAX = 3; // RJ_CPU_ZEN4

bool ENABLED;

// ---- thread-local call state --------------------------------------------------------------

thread_local bool t_real;      // inside the test's own call
thread_local uint64_t t_nested; // public-entry calls nested in the test's own calls

// ---- process-wide state -------------------------------------------------------------------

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
    const bool readable = init_reference();
    const char *dir = getenv("RJ_RECORD_DIR");
    if (!dir || !*dir) return;
    // process_vm_readv on self must work, or test memory cannot be validated.
    if (!readable) {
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
    install_fault_handler();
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

int pass_through(const Entry &e, const Args &a) {
  if (t_real) ++t_nested;
  ++t_depth;
  const int rc = e.call(a);
  --t_depth;
  return rc;
}

thread_local Outs t_base, t_test, t_x, t_y, t_z;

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

  // 1.-3. Snapshot, baseline re-execution at CPU level 0 and exact extents (reference.h).
  const Fail fail = reference(e, a, base_flags, status_mode, t_base);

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
  const Key key = identity(id, e, a, base_flags);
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
  std::string s;
  put_call(s, e, a, base_flags, t_base);
  s += ",\"src\":{\"test\":";
  quote(s, test_name().c_str());
  s += ",\"cpu_level_in_test\":" + std::to_string(level);
  s += same ? ",\"baseline_matches_test\":true" : ",\"baseline_matches_test\":false";
  s += ",\"extents\":{";
  bool first_key = true;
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
