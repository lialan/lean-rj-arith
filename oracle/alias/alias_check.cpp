// SPDX-License-Identifier: MIT
// Aliasing check harness (driver: oracle/alias/alias_check.py). Runs planned calls of the oracle
// vector generator with operands sharing storage and compares the outcome with the functional
// prediction built from the separate-storage reference of the same inputs (docs/SPEC.md section
// 3, Aliasing).
//
// This file includes oracle/gen/gen_vectors.cpp (its main renamed) for the operand fills, the
// caller memory and the per-call seeding, and is linked with the call adapters and descriptor
// table that tools/gen_vectors.py generates (entries.o) and the pinned archives.
//
// Plan (stdin), one entry block after another:
//   E <entry index> <entry name> <seed> <fill>...   as gen_vectors
//   A <config> <kind> <x> <y> <sx> <sy> <last>      an alias configuration (x, y: operand indexes)
//   R <config>                                      record that configuration's aliased calls
//   C <index> <flags> <control> <exec> <inputs>     as gen_vectors (same seed, index, input set)
// Kinds:
//   W  operands x and y share storage: VGPR slot sx + k of x is slot sy + k of y for every k
//      (both offsets 0: whole operands; the shorter operand covers part of the longer one when
//      their counts differ), or the pointee of two element operands (scalars or element arrays
//      of one element size; offsets 0)
//   I  VGPR slots sx and sy of operand x share storage
//   S  scalar output x occupies lane words of VGPR 0 of operand y, starting at lane
//      (7 * index + 3) mod lanes rounded down to a multiple of the scalar's words
// last: x or y (the documented write order: that operand is stored last; for I, y means slot sy
// is stored last), - (one of them is an input), ? (undocumented: both orders are predicted and
// either is accepted; the result counts which one held).
//
// Per call and configuration:
//   1. fill the operands as gen_vectors does;
//   2. give the shared storage one pre-call content: y's caller memory is copied over x's (W,
//      from the offsets on),
//      slot sx over slot sy (I), the overlaid lane words over the scalar (S);
//   3. reference() (tools/record_tests/reference.h): separate storage at exact extents, the
//      reference rc and outputs P;
//   4. copy the caller memory into a private layout with the configuration's sharing and call
//      the entry on it (observed);
//   5. predict the final contents of the same layout: the pre-call copy with every recorded
//      output's P stored through its own pointers, the other outputs first and the aliased ones
//      last in the documented order; compare every pointer operand over its exact extent (inputs
//      not shared with an output must be unchanged) and the rc.
//
// Recorded configurations (plan line `R <config>` after the configuration's A line; W
// configurations of two VGPR operands, offsets 0): every checked call also runs its aliased call
// at every CPU level from 0 (baseline) up to the host's (rj_cpu_init_flags), the level in flags,
// each on a fresh copy of the step-4 layout, and prints it as "#record {entry, config, index,
// flags, control, exec, rc, before, after}" (before and after: the lane words of the shared
// VGPR). The plan's flags carry no CPU level, so the check itself runs the baseline code; the
// records cover the x86-64-v3/v4 kernels too. `lake exe check_alias_rules` checks them against
// the Lean aliased-call mirrors (alias_check.py).
//
// Output (stdout): one line per (entry, configuration):
//   {"entry", "config", "calls", "checked", "rc0", "skipped": {reason: n}, "mismatch",
//    "composed", "orders": {"xy": n, "yx": n}, "first": {...}}
// (xy: y stored last held; yx: x last held). For a mismatch of two aliased outputs the harness
// also tries the composition of their byte-level writes: each output's write mask is the set of
// bytes whose separate-storage result stays the same when that output's pre-call contents are
// complemented, and the shared storage keeps the pre-call bytes neither writes; "composed" counts
// the mismatching calls that the composition (in either order) explains. "first" describes the
// first mismatching call (call parameters, rc, first differing word, number of differing words,
// whether the reversed order or the composition would hold) and, with ALIAS_DUMP=1 in
// the environment, its separate-storage record in format v1 ("record") and the observed words of
// every output ("observed_outputs"). Each entry runs in a forked child; a crash or timeout prints
// "#crash {json}".
//
// Usage: alias_check < PLAN
#define main gen_vectors_main
#include "gen_vectors.cpp"
#undef main

#include "rj_cpu/rj_cpu.h"

namespace alias {

using rec::Entry;

constexpr int TIMEOUT_S = 1800; // per entry

struct Config {
  std::string id;
  char kind = 'W', last = '-';
  int x = -1, y = -1, sx = 0, sy = 0;
  bool record = false; // R line: print every aliased call
};

struct Plan {
  Block block;
  std::vector<Config> configs;
};

// A private copy of the caller memory, laid out with a configuration's sharing.
struct Layout {
  uint32_t **slots[rec::MAXOP];
  uint32_t *vgpr[rec::MAXOP];
  unsigned char *eend[rec::MAXOP];
  const void *ptr[rec::MAXOP];
};
Layout RUN, PRED[2], REC;
uint64_t MAX_LEVEL = 0; // the host's CPU level (rj_cpu_init_flags)

void setup_layout(Layout &L) {
  for (int i = 0; i < rec::MAXOP; ++i) {
    L.slots[i] = (uint32_t **)(guarded_end(CAPV * sizeof(uint32_t *)) - CAPV * sizeof(uint32_t *));
    L.vgpr[i] = (uint32_t *)(guarded_end(CAPV * 64 * 4) - CAPV * 64 * 4);
    L.eend[i] = guarded_end(PINCAP);
  }
}

bool is_vgpr(uint8_t k) { return k == rec::K_VIN || k == rec::K_VOUT; }
bool is_ptr(uint8_t k) { return k >= rec::K_VIN; }
bool is_out(uint8_t k) { return k == rec::K_VOUT || k == rec::K_SOUT || k == rec::K_STATUS; }

// Bytes of caller memory behind element operand i (its fill ends at MEM.eend[i]).
size_t elem_len(const rec::Args &a, int i) {
  return (size_t)(MEM.eend[i] - (const unsigned char *)a.ptr[i]);
}

// First lane word of the S kind for call `index`.
int s_lane(const Entry &e, int x, uint64_t index) {
  const int lanes = e.lanes ? e.lanes : 1;
  const int words = e.op[x].size / 4 ? e.op[x].size / 4 : 1;
  return (int)((7 * index + 3) % (uint64_t)lanes) / words * words;
}

// 2. One pre-call content for the shared storage, in caller memory.
void equalize(const Entry &e, const Config &c, const rec::Args &a, uint64_t index) {
  const int lanes = e.lanes ? e.lanes : 1;
  if (c.kind == 'W') {
    if (is_vgpr(e.op[c.x].kind)) {
      memcpy(MEM.vgpr[c.x] + (size_t)c.sx * lanes, MEM.vgpr[c.y] + (size_t)c.sy * lanes,
             (size_t)(CAPV - std::max(c.sx, c.sy)) * lanes * 4);
    } else {
      memcpy((void *)a.ptr[c.x], a.ptr[c.y], std::min(elem_len(a, c.x), elem_len(a, c.y)));
    }
  } else if (c.kind == 'I') {
    memcpy(MEM.vgpr[c.x] + (size_t)c.sy * lanes, MEM.vgpr[c.x] + (size_t)c.sx * lanes,
           (size_t)lanes * 4);
  } else {
    memcpy((void *)a.ptr[c.x], MEM.vgpr[c.y] + s_lane(e, c.x, index), e.op[c.x].size);
  }
}

// 4. Copy the caller memory into L and apply the configuration's sharing.
void lay_out(const Entry &e, const Config &c, const rec::Args &a, uint64_t index, Layout &L) {
  const int lanes = e.lanes ? e.lanes : 1;
  for (int i = 0; i < e.nop; ++i) {
    const uint8_t k = e.op[i].kind;
    L.ptr[i] = nullptr;
    if (!is_ptr(k)) continue;
    if (is_vgpr(k)) {
      memcpy(L.vgpr[i], MEM.vgpr[i], (size_t)CAPV * lanes * 4);
      for (int s = 0; s < CAPV; ++s) L.slots[i][s] = L.vgpr[i] + (size_t)s * lanes;
      L.ptr[i] = L.slots[i];
    } else {
      const size_t n = elem_len(a, i);
      memcpy(L.eend[i] - n, a.ptr[i], n);
      L.ptr[i] = L.eend[i] - n;
    }
  }
  if (c.kind == 'W') {
    if (is_vgpr(e.op[c.x].kind)) {
      for (int k = 0; c.sx + k < CAPV && c.sy + k < CAPV; ++k) {
        L.slots[c.x][c.sx + k] = L.slots[c.y][c.sy + k];
      }
    } else {
      L.ptr[c.x] = L.ptr[c.y];
    }
  } else if (c.kind == 'I') {
    L.slots[c.x][c.sy] = L.slots[c.x][c.sx];
  } else {
    L.ptr[c.x] = L.slots[c.y][0] + s_lane(e, c.x, index);
  }
}

// Store output i's reference result through L's pointers (VGPR slots ascending or descending).
void store(const Entry &e, Layout &L, int i, const rec::Outs &P, bool descending) {
  const rec::Op &o = rec::t_op[i];
  if (!rec::in_record(e.op[i], o) || o.ext == 0) return;
  if (is_vgpr(e.op[i].kind)) {
    const size_t w = (size_t)e.lanes * 4;
    for (uint32_t k = 0; k < o.ext; ++k) {
      const uint32_t s = descending ? o.ext - 1 - k : k;
      memcpy(L.slots[i][s], &P.op[i][s * w], w);
    }
  } else {
    memcpy((void *)L.ptr[i], P.op[i].data(), (size_t)o.ext * o.esize);
  }
}

// Store the bytes of output i's reference result that `mask` marks (its write mask).
void store_masked(const Entry &e, Layout &L, int i, const rec::Outs &P,
                  const std::vector<unsigned char> &mask, bool descending) {
  const rec::Op &o = rec::t_op[i];
  if (!rec::in_record(e.op[i], o) || o.ext == 0) return;
  const bool vg = is_vgpr(e.op[i].kind);
  const size_t w = vg ? (size_t)e.lanes * 4 : (size_t)o.ext * o.esize;
  const uint32_t n = vg ? o.ext : 1;
  for (uint32_t k = 0; k < n; ++k) {
    const uint32_t s = descending ? n - 1 - k : k;
    unsigned char *p = vg ? (unsigned char *)L.slots[i][s] : (unsigned char *)L.ptr[i];
    for (size_t b = 0; b < w; ++b) {
      if (mask[s * w + b]) p[b] = P.op[i][s * w + b];
    }
  }
}

// Write mask of output i in the separate-storage call: the bytes whose result does not change
// when the output's pre-call contents are complemented. False when that run's rc differs.
bool write_mask(const Entry &e, const rec::Args &a, uint64_t flags, int i, const rec::Outs &P,
                std::vector<unsigned char> &mask) {
  rec::Op &o = rec::t_op[i];
  auto flip = [&] {
    for (uint32_t &w : o.words) w = ~w;
    for (unsigned char &b : o.bytes) b = (unsigned char)~b;
  };
  flip();
  const int rc = rec::run_private(e, a, flags);
  static rec::Outs Q;
  rec::outs_private(e, rc, Q);
  flip();
  if (rc != P.rc || Q.op[i].size() != P.op[i].size()) return false;
  mask.resize(P.op[i].size());
  for (size_t b = 0; b < mask.size(); ++b) mask[b] = Q.op[i][b] == P.op[i][b];
  return true;
}

// 5. Predicted layout: the outputs outside the configuration first, then the aliased ones in
// the documented order; `swap` reverses it (x last for W/S, slot sx last for I).
// With `masks` (write masks of x and y), the aliased outputs store only the bytes they write
// (the composition of the two stores) instead of their whole extent.
void predict(const Entry &e, const Config &c, const rec::Args &a, uint64_t index,
             const rec::Outs &P, bool swap, Layout &L,
             const std::vector<unsigned char> *masks = nullptr) {
  lay_out(e, c, a, index, L);
  for (int i = 0; i < e.nop; ++i) {
    if (is_out(e.op[i].kind) && i != c.x && i != c.y) store(e, L, i, P, false);
  }
  auto put = [&](int i, bool descending) {
    if (masks) {
      store_masked(e, L, i, P, masks[i == c.x ? 0 : 1], descending);
    } else {
      store(e, L, i, P, descending);
    }
  };
  if (c.kind == 'I') {
    const bool sy_last = (c.last != 'x') != swap;
    put(c.x, sy_last != (c.sy > c.sx));
    return;
  }
  const bool ox = is_out(e.op[c.x].kind), oy = is_out(e.op[c.y].kind);
  const bool y_last = (c.last != 'x') != swap;
  if (ox && oy) {
    put(y_last ? c.x : c.y, false);
    put(y_last ? c.y : c.x, false);
  } else {
    if (ox) store(e, L, c.x, P, false);
    if (oy) store(e, L, c.y, P, false);
  }
}

// Bytes of operand i over its exact extent through L's pointers.
void read_op(const Entry &e, const Layout &L, int i, std::vector<unsigned char> &out) {
  const rec::Op &o = rec::t_op[i];
  out.clear();
  if (o.null || !o.recorded || o.ext == 0) return;
  if (is_vgpr(e.op[i].kind)) {
    const size_t w = (size_t)e.lanes * 4;
    for (uint32_t s = 0; s < o.ext; ++s) {
      const unsigned char *p = (const unsigned char *)L.slots[i][s];
      out.insert(out.end(), p, p + w);
    }
  } else {
    const unsigned char *p = (const unsigned char *)L.ptr[i];
    out.insert(out.end(), p, p + (size_t)o.ext * o.esize);
  }
}

struct Diff {
  int op = -1;     // first differing operand, -1 when the layouts agree
  size_t word = 0; // its first differing 32-bit word (VGPR: slot * lanes + lane)
  uint32_t seen = 0, want = 0;
  size_t words = 0; // differing words over all operands
};

uint32_t word_at(const std::vector<unsigned char> &v, size_t w) {
  uint32_t x = 0;
  memcpy(&x, v.data() + 4 * w, std::min<size_t>(4, v.size() - 4 * w));
  return x;
}

Diff compare(const Entry &e, const Layout &A, const Layout &B) {
  Diff d;
  std::vector<unsigned char> x, y;
  for (int i = 0; i < e.nop; ++i) {
    if (!is_ptr(e.op[i].kind)) continue;
    read_op(e, A, i, x);
    read_op(e, B, i, y);
    for (size_t w = 0; 4 * w < x.size(); ++w) {
      const uint32_t p = word_at(x, w), q = word_at(y, w);
      if (p == q) continue;
      if (d.op < 0) {
        d.op = i;
        d.word = w;
        d.seen = p;
        d.want = q;
      }
      ++d.words;
    }
  }
  return d;
}

std::string json_str(const char *t) {
  std::string s;
  rec::quote(s, t);
  return s;
}

struct Stats {
  uint64_t calls = 0, checked = 0, rc0 = 0, mismatch = 0, xy = 0, yx = 0, composed = 0;
  std::map<std::string, uint64_t> skipped;
  std::string first, records;
};

// Observed words of every recorded output of layout L (ALIAS_DUMP).
std::string observed(const Entry &e, const Layout &L) {
  std::string s = "{";
  std::vector<unsigned char> v;
  bool first = true;
  for (int i = 0; i < e.nop; ++i) {
    if (!is_out(e.op[i].kind) || !rec::t_op[i].recorded) continue;
    read_op(e, L, i, v);
    if (!first) s += ',';
    first = false;
    s += json_str(e.op[i].name) + ":[";
    for (size_t w = 0; 4 * w < v.size(); ++w) {
      if (w) s += ',';
      rec::hex(s, word_at(v, w));
    }
    s += ']';
  }
  return s + "}";
}

// Lane words of the shared VGPR of a recorded configuration in layout L (slot sx of x).
std::string shared_words(const Entry &e, const Config &c, const Layout &L) {
  std::string s = "[";
  for (int l = 0; l < e.lanes; ++l) {
    if (l) s += ',';
    rec::hex(s, L.slots[c.x][c.sx][l]);
  }
  return s + "]";
}

// The EXEC value the adapter passes (the operand's width).
uint64_t exec_value(const Entry &e, const rec::Args &a) {
  for (int i = 0; i < e.nop; ++i) {
    if (e.op[i].kind == rec::K_EXEC) return e.op[i].size >= 8 ? a.val[i] : a.val[i] & 0xffffffffu;
  }
  return 0;
}

// Call the entry on layout L, laid out afresh from the caller memory, with flags; print the
// call as a #record line.
void record_call(const Entry &e, const Config &c, const Call &call, const rec::Args &a,
                 uint64_t flags, Layout &L, std::string &out) {
  lay_out(e, c, a, call.index, L);
  rec::Args r = a;
  r.flags = flags;
  for (int i = 0; i < e.nop; ++i) {
    if (is_ptr(e.op[i].kind)) r.ptr[i] = L.ptr[i];
  }
  const std::string before = shared_words(e, c, L);
  const int rc = rec::call_private(e, r);
  out += "#record {\"entry\":" + json_str(e.name) + ",\"config\":" + json_str(c.id.c_str()) +
         ",\"index\":" + std::to_string(call.index) + ",\"flags\":";
  rec::hex(out, flags);
  out += ",\"control\":";
  rec::hex(out, call.ctrl);
  out += ",\"exec\":";
  rec::hex(out, exec_value(e, r));
  out += ",\"rc\":" + std::to_string(rc) + ",\"before\":" + before +
         ",\"after\":" + shared_words(e, c, L) + "}\n";
}

void run_config_call(const Entry &e, const Block &b, const Config &c, const Call &call,
                     Stats &st, bool dump) {
  ++st.calls;
  seed_call(b.seed, call.index);
  int density = call.density;
  GE.set = 0;
  if (graphics_edge_set(density)) {
    graphics_edge_begin(density);
    density = 0;
  }
  if (density >= 4) {
    FILLING = 1;
    FILLVAL = CONSTANT_SETS[density - 4];
    density = 0;
  }
  rec::Args a{};
  a.flags = call.flags;
  for (int i = 0; i < e.nop; ++i) {
    const uint8_t k = e.op[i].kind;
    if (k == rec::K_EXEC) a.val[i] = call.exec;
    if (k == rec::K_IFLAGS || k == rec::K_CTRL) a.val[i] = call.ctrl;
    fill_operand(e, i, b.fills[i], density, a);
  }
  equalize(e, c, a, call.index);
  const int mode = (int)(call.flags >> 16) & 7;
  rec::Outs P;
  const rec::Fail fail = rec::reference(e, a, call.flags, mode == 3 || mode == 7, P);
  if (fail != rec::OK) {
    st.skipped[rec::REASONS[fail]]++;
    return;
  }
  ++st.checked;
  if (P.rc == 0) ++st.rc0;

  lay_out(e, c, a, call.index, RUN);
  rec::Args r = a;
  for (int i = 0; i < e.nop; ++i) {
    if (is_ptr(e.op[i].kind)) r.ptr[i] = RUN.ptr[i];
  }
  const int rc = rec::call_private(e, r);
  if (c.record) {
    for (uint64_t level = 0; level <= MAX_LEVEL; ++level) {
      record_call(e, c, call, a, call.flags | level, REC, st.records);
    }
  }

  const bool both = c.last == '?';
  const bool two = c.kind == 'I' || (is_out(e.op[c.x].kind) && is_out(e.op[c.y].kind));
  predict(e, c, a, call.index, P, false, PRED[0]);
  const Diff d0 = compare(e, RUN, PRED[0]);
  const bool ok0 = rc == P.rc && d0.op < 0;
  bool ok1 = false;
  if (two) {
    predict(e, c, a, call.index, P, true, PRED[1]);
    ok1 = rc == P.rc && compare(e, RUN, PRED[1]).op < 0;
  }
  if (both) {
    if (ok0) ++st.xy;
    if (ok1) ++st.yx;
  }
  if (ok0 || (both && ok1)) return;
  ++st.mismatch;
  // Two outputs: does the composition of their byte-level writes hold (in either order)?
  const char *composed = nullptr;
  if (two) {
    std::vector<unsigned char> m[2];
    if (write_mask(e, a, call.flags, c.x, P, m[0]) &&
        (c.kind == 'I' || write_mask(e, a, call.flags, c.y, P, m[1]))) {
      if (c.kind == 'I') m[1] = m[0];
      predict(e, c, a, call.index, P, false, PRED[0], m);
      const bool c0 = rc == P.rc && compare(e, RUN, PRED[0]).op < 0;
      predict(e, c, a, call.index, P, true, PRED[1], m);
      const bool c1 = rc == P.rc && compare(e, RUN, PRED[1]).op < 0;
      composed = c0 && c1 ? "both" : c0 ? "xy" : c1 ? "yx" : nullptr;
    }
    if (composed) ++st.composed;
  }
  if (!st.first.empty()) return;
  const int lanes = e.lanes ? e.lanes : 1;
  std::string s = "{\"index\":" + std::to_string(call.index) + ",\"flags\":";
  rec::hex(s, call.flags);
  s += ",\"control\":";
  rec::hex(s, call.ctrl);
  s += ",\"exec\":";
  rec::hex(s, call.exec);
  s += ",\"inputs\":" + std::to_string(call.density) + ",\"rc\":" + std::to_string(P.rc) +
       ",\"rc_alias\":" + std::to_string(rc);
  if (c.kind == 'S') s += ",\"lane\":" + std::to_string(s_lane(e, c.x, call.index));
  if (d0.op >= 0) {
    s += ",\"operand\":" + json_str(e.op[d0.op].name);
    if (is_vgpr(e.op[d0.op].kind)) {
      s += ",\"slot\":" + std::to_string(d0.word / lanes) +
           ",\"lane_word\":" + std::to_string(d0.word % lanes);
    } else {
      s += ",\"word\":" + std::to_string(d0.word);
    }
    s += ",\"observed\":";
    rec::hex(s, d0.seen);
    s += ",\"predicted\":";
    rec::hex(s, d0.want);
    s += ",\"words\":" + std::to_string(d0.words);
  }
  if (two && !both) s += std::string(",\"reversed_order_holds\":") + (ok1 ? "true" : "false");
  if (two) s += std::string(",\"composition_holds\":") + (composed ? "\"" : "") +
                (composed ? composed : "false") + (composed ? "\"" : "");
  if (dump) {
    std::string recd;
    rec::put_call(recd, e, a, call.flags, P);
    s += ",\"record\":" + recd + "}";
    s += ",\"observed_outputs\":" + observed(e, RUN);
  }
  st.first = s + "}";
}

std::string run_plan(const Plan &p) {
  const Entry &e = rec::ENTRIES[p.block.id];
  const char *env = getenv("ALIAS_DUMP");
  const bool dump = env && strcmp(env, "1") == 0;
  std::string out;
  for (const Config &c : p.configs) {
    Stats st;
    for (const Call &call : p.block.calls) run_config_call(e, p.block, c, call, st, dump);
    out += st.records;
    out += "{\"entry\":" + json_str(e.name) + ",\"config\":" + json_str(c.id.c_str()) +
           ",\"calls\":" + std::to_string(st.calls) + ",\"checked\":" + std::to_string(st.checked) +
           ",\"rc0\":" + std::to_string(st.rc0) + ",\"skipped\":{";
    bool first = true;
    for (const auto &[k, n] : st.skipped) {
      out += (first ? "" : ",") + json_str(k.c_str()) + ":" + std::to_string(n);
      first = false;
    }
    out += "},\"mismatch\":" + std::to_string(st.mismatch) + ",\"composed\":" +
           std::to_string(st.composed) + ",\"orders\":{\"xy\":" + std::to_string(st.xy) +
           ",\"yx\":" + std::to_string(st.yx) + "}";
    if (!st.first.empty()) out += ",\"first\":" + st.first;
    out += "}\n";
  }
  return out;
}

void run_isolated_plan(const Plan &p) {
  int fds[2];
  if (pipe(fds) != 0) die("pipe", strerror(errno));
  const pid_t pid = fork();
  if (pid < 0) die("fork", strerror(errno));
  if (pid == 0) {
    close(fds[0]);
    rec::PID = getpid(); // snapshots read this process (process_vm_readv)
    alarm(TIMEOUT_S);
    const std::string s = run_plan(p);
    write_all(fds[1], s.data(), s.size());
    _exit(0);
  }
  close(fds[1]);
  std::string buf;
  static char tmp[1 << 16];
  for (;;) {
    const ssize_t n = read(fds[0], tmp, sizeof tmp);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    buf.append(tmp, (size_t)n);
  }
  close(fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    write_all(1, buf.data(), buf.size());
    return;
  }
  char why[64];
  if (WIFSIGNALED(status) && WTERMSIG(status) == SIGALRM) {
    snprintf(why, sizeof why, "timeout");
  } else if (WIFSIGNALED(status)) {
    snprintf(why, sizeof why, "signal %d", WTERMSIG(status));
  } else {
    snprintf(why, sizeof why, "exit %d", WEXITSTATUS(status));
  }
  const std::string s = "#crash {\"entry\":" + json_str(rec::ENTRIES[p.block.id].name) +
                        ",\"why\":\"" + why + "\"}\n";
  write_all(1, s.data(), s.size());
}

int operand_index(const Entry &e, const char *tok, const char *line) {
  char *end = nullptr;
  const long v = strtol(tok, &end, 10);
  if (!*tok || *end || v < 0 || v >= e.nop) die("bad operand index", line);
  return (int)v;
}

// Parse and validate one A line of entry e.
Config parse_config(const Entry &e, char *line) {
  const std::string copy = line;
  char *save = nullptr;
  strtok_r(line, " ", &save);
  const char *t[7];
  for (int k = 0; k < 7; ++k) t[k] = strtok_r(nullptr, " ", &save);
  if (!t[6] || strtok_r(nullptr, " ", &save)) die("bad configuration line", copy.c_str());
  Config c;
  c.id = t[0];
  c.kind = t[1][0];
  c.x = operand_index(e, t[2], copy.c_str());
  c.y = operand_index(e, t[3], copy.c_str());
  c.sx = atoi(t[4]);
  c.sy = atoi(t[5]);
  c.last = t[6][0];
  const uint8_t kx = e.op[c.x].kind, ky = e.op[c.y].kind;
  const bool whole = c.kind == 'W' && c.x != c.y && is_ptr(kx) && is_ptr(ky) &&
                     is_vgpr(kx) == is_vgpr(ky) && (is_out(kx) || is_out(ky)) && c.sx >= 0 &&
                     c.sy >= 0 && c.sx < CAPV && c.sy < CAPV &&
                     (is_vgpr(kx) || (c.sx == 0 && c.sy == 0));
  const bool intra = c.kind == 'I' && c.x == c.y && kx == rec::K_VOUT && c.sx != c.sy &&
                     c.sx >= 0 && c.sy >= 0 && c.sx < CAPV && c.sy < CAPV;
  const bool scalar = c.kind == 'S' && (kx == rec::K_SOUT || kx == rec::K_STATUS) && is_vgpr(ky) &&
                      e.op[c.x].shape == rec::S_SCALAR && e.op[c.x].size >= 4 &&
                      e.op[c.x].size % 4 == 0 && e.op[c.x].size / 4 <= e.lanes;
  if (strlen(t[1]) != 1 || strlen(t[6]) != 1 || !strchr("xy-?", c.last) ||
      !(whole || intra || scalar)) {
    die("invalid configuration", copy.c_str());
  }
  return c;
}

// Parse and apply one R line of plan p: record the calls of an existing W configuration of two
// VGPR operands with offsets 0.
void parse_record(Plan &p, char *line) {
  const Entry &e = rec::ENTRIES[p.block.id];
  const std::string copy = line;
  char *save = nullptr;
  strtok_r(line, " ", &save);
  const char *id = strtok_r(nullptr, " ", &save);
  if (!id || strtok_r(nullptr, " ", &save)) die("bad record line", copy.c_str());
  for (Config &c : p.configs) {
    if (c.id != id) continue;
    if (c.kind != 'W' || !is_vgpr(e.op[c.x].kind) || !is_vgpr(e.op[c.y].kind) || c.sx || c.sy ||
        e.lanes == 0 || c.record) {
      die("configuration cannot be recorded", copy.c_str());
    }
    c.record = true;
    return;
  }
  die("record line names no configuration of the entry", copy.c_str());
}

} // namespace alias

int main(int argc, char **) {
  using namespace alias;
  if (argc != 1) {
    fprintf(stderr, "usage: alias_check < PLAN\n");
    return 2;
  }
  PAGESZ = (size_t)sysconf(_SC_PAGESIZE);
  if (!rec::init_reference()) die("process_vm_readv on self", strerror(errno));
  rec::install_fault_handler();
  setup_memory();
  setup_layout(RUN);
  setup_layout(PRED[0]);
  setup_layout(PRED[1]);
  setup_layout(REC);
  MAX_LEVEL = rj_cpu_init_flags() & RJ_CPU_LEVEL_MASK;
  Plan p;
  char *line = nullptr;
  size_t cap = 0;
  ssize_t len;
  while ((len = getline(&line, &cap, stdin)) > 0) {
    if (line[len - 1] == '\n') line[--len] = 0;
    if (line[0] == 'E') {
      if (p.block.id >= 0) run_isolated_plan(p);
      p = Plan();
      char *save = nullptr;
      strtok_r(line, " ", &save);
      const char *id = strtok_r(nullptr, " ", &save), *name = strtok_r(nullptr, " ", &save);
      const char *seed = strtok_r(nullptr, " ", &save);
      p.block.id = id ? atoi(id) : -1;
      if (!seed || p.block.id < 0 || p.block.id >= rec::NENTRY ||
          strcmp(name, rec::ENTRIES[p.block.id].name) != 0) {
        die("plan entry does not match the table", name ? name : "(none)");
      }
      p.block.seed = strtoull(seed, nullptr, 10);
      for (const char *t; (t = strtok_r(nullptr, " ", &save));) {
        p.block.fills.push_back(parse_fill(t));
      }
      if ((int)p.block.fills.size() != rec::ENTRIES[p.block.id].nop) die("fill count", name);
    } else if (line[0] == 'A') {
      if (p.block.id < 0) die("configuration before an entry", line);
      p.configs.push_back(parse_config(rec::ENTRIES[p.block.id], line));
    } else if (line[0] == 'R') {
      if (p.block.id < 0) die("record line before an entry", line);
      parse_record(p, line);
    } else if (line[0] == 'C') {
      Call c;
      if (p.block.id < 0 ||
          sscanf(line, "C %" SCNu64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %d", &c.index, &c.flags,
                 &c.ctrl, &c.exec, &c.density) != 5 ||
          c.density < 0 || (c.density > 8 && !graphics_edge_set(c.density))) {
        die("bad call line", line);
      }
      if (c.flags & rec::CPU_MASK) die("plan flags carry a CPU level", line);
      p.block.calls.push_back(c);
    } else if (len) {
      die("bad plan line", line);
    }
  }
  if (p.block.id >= 0) run_isolated_plan(p);
  free(line);
  return 0;
}
