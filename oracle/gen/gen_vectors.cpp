// SPDX-License-Identifier: MIT
// Oracle vector generator harness: executes a call plan from tools/gen_vectors.py with the
// pinned library at CPU level 0 and prints format v1 records (docs/vector-format.md).
//
// Linked with the generated call adapters and descriptor table (tools/gen_vectors.py writes
// build/oracle/gen/entries.cpp through tools/record_tests/gen_wrappers.py, the recorder's operand
// classification, with adapters that call each entry directly). The reference execution, exact
// extents, deduplication key and serialization are the V1 recorder's (reference.h); scalar value
// shapes and struct-typed pointer inputs are filled as the M8 probe fills them (probe_inputs.h).
//
// Plan (stdin), one entry block after another:
//   E <entry index> <entry name> <seed> <fill>...   one fill token per operand (below)
//   C <index> <flags> <control> <exec> <inputs>     one call; hex numbers, inputs 0..8
//   N <index> <flags> <control> <exec> <pattern> <nan>...
//                                                   a nan_pair call (below): input set 0, then
//                                                   per operand "-" or <format>.<slot>
// Per call the word stream (std::minstd_rand high bits, probe_inputs.h next32) is seeded from
// (seed, index) and warmed up; inputs 4..8 are the M8 probe's constant input sets (every word
// 0x7fc00000, 0x7f800001, 1, 0 or 0xffffffff, specials off). Then every operand gets fresh caller
// memory in operand order:
//   rand                 random words (outputs whose pre-call contents are not read)
//   f16 bf16 f32 f64 fp8 bf8 fp8n bf8n e8m0 i8 i16 i32 i64
//                        random words, then each element of that width replaced by a special
//                        value of the format with probability 0, 1/4, 3/4 or 1 (inputs 0..3);
//                        64-bit elements of a VGPR operand span two VGPRs (VGPR 2k low)
//   status               FP status: 0, random exception bits 6..0, or a random word
//   shape:<NAME>         a value shaped as the probe shapes it (VCOUNT, BASE, M0, STRIDE, ...)
//   pin:<NAME>           a pointer input filled as the probe fills it (NODES, RAYS, BVHCTL, ...)
//   -                    exec, instruction_flags, controls/mode: from the C line
// nan_pair calls (tools/gen_vectors.py, nan_pair): after the fill, an operand <format>.<slot>
// (format f16 bf16 f32 f64 fp8 bf8 fp8n bf8n) holds a NaN in every element: element k (the
// fill's element order: VGPR word r * lanes + l, then the elements of the word, lowest first;
// 64-bit elements (r / 2) * lanes + l) gets NAN_<format>[(k + base + slot * step) mod n] with
// (base, step) = NAN_PATTERN[pattern]. Scalar values, pointer outputs and pointer inputs number
// their elements from 0 in the same way.
// Caller memory: CAPV VGPRs per VGPR operand (pointer array ending at a guard page), element
// arrays of NELEM elements ending at a guard page, single pointees of one element. A reference
// execution that needs more than the caller memory holds fails the call (counted, not recorded).
//
// Output (stdout): per entry, its records in plan order (duplicates of an earlier record of the
// entry dropped), then "#stats {json}" with planned, kept, duplicate and failed counts and the
// kept records by mode and rc. Each entry runs in a forked child; a crash or timeout prints
// "#crash {json}" instead of the entry's records.
//
// Usage: gen_vectors < PLAN
#include "probe_inputs.h"
#include "reference.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <iterator>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using rec::Entry;
using rec::Operand;

constexpr int CAPV = 40;         // VGPRs of caller memory per VGPR operand (M8 maximum: 32)
constexpr int NELEM = 256;       // elements of an element-array output (the probe's NELEM)
constexpr size_t PINCAP = 16384; // bytes of a pointer input (probe fills: at most 8,192)
constexpr int TIMEOUT_S = 600;   // per entry

enum Fill {
  F_NONE, F_RAND, F_STATUS, F_SHAPE, F_PIN,
  F_F16, F_BF16, F_F32, F_F64, F_FP8, F_BF8, F_FP8N, F_BF8N, F_E8M0, F_I8, F_I16, F_I32, F_I64,
};

struct FillSpec {
  int fill = F_NONE;
  int shape = RAW; // probe shape of F_SHAPE / F_PIN
};

const struct {
  const char *name;
  int fill;
} FORMATS[] = {{"rand", F_RAND}, {"status", F_STATUS}, {"-", F_NONE},    {"f16", F_F16},
               {"bf16", F_BF16}, {"f32", F_F32},       {"f64", F_F64},   {"fp8", F_FP8},
               {"bf8", F_BF8},   {"fp8n", F_FP8N},     {"bf8n", F_BF8N}, {"e8m0", F_E8M0},
               {"i8", F_I8},     {"i16", F_I16},       {"i32", F_I32},   {"i64", F_I64}};

const struct {
  const char *name;
  int shape;
} SHAPES[] = {{"VCOUNT", VCOUNT}, {"SDCOUNT", SDCOUNT},     {"SACOUNT", SACOUNT},
              {"BASE", BASE},     {"BASE_EVEN", BASE_EVEN}, {"M0", M0},
              {"M0_2", M0_2},     {"STRIDE", STRIDE},       {"U32ARR", U32ARR},
              {"NODES", NODES},   {"RAYS", RAYS},           {"BVHCTL", BVHCTL},
              {"GRAD", GRAD},     {"LODCTL", LODCTL}};

[[noreturn]] void die(const char *what, const char *detail) {
  fprintf(stderr, "gen_vectors: %s: %s\n", what, detail);
  exit(2);
}

FillSpec parse_fill(const char *tok) {
  FillSpec f;
  if (strncmp(tok, "shape:", 6) == 0 || strncmp(tok, "pin:", 4) == 0) {
    const char *name = strchr(tok, ':') + 1;
    f.fill = tok[0] == 's' ? F_SHAPE : F_PIN;
    for (const auto &s : SHAPES) {
      if (strcmp(s.name, name) == 0) {
        f.shape = s.shape;
        return f;
      }
    }
    die("unknown shape", tok);
  }
  for (const auto &x : FORMATS) {
    if (strcmp(x.name, tok) == 0) {
      f.fill = x.fill;
      return f;
    }
  }
  die("unknown fill", tok);
}

// ---- special values ----------------------------------------------------------------------
// Per format: signed zeros, smallest/largest subnormal and normal, infinities, quiet and
// signaling NaNs with payloads, and values next to rounding boundaries (ties and overflow
// thresholds of narrowing conversions, halves for integer rounding, 1 and its neighbours).

const uint64_t SP_F16[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x7c00,
    0xfc00, 0x7e00, 0xfe00, 0x7e01, 0x7fff, 0x7c01, 0x7d00, 0xfc01, 0xfdff, 0x3c00, 0x3c01,
    0x3bff, 0xbc00, 0x3800, 0xb800, 0x3e00, 0x4100, 0x3c40, 0x3cc0, 0x3c80, 0x5f00, 0x5f40,
    0x5f80, 0x7b00, 0x7b80, 0x0200, 0x3555};
const uint64_t SP_BF16[] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x7f7f, 0xff7f, 0x7f80,
    0xff80, 0x7fc0, 0xffc0, 0x7fc1, 0x7fff, 0x7f81, 0x7fa0, 0xff81, 0x3f80, 0x3f81, 0x3f7f,
    0xbf80, 0x3f00, 0xbf00, 0x3fc0, 0x4020, 0x43e0, 0x43e8, 0x477f, 0x4780, 0x3f88};
const uint64_t SP_F32[] = {
    0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000,
    0x80800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
    0x7fc00001, 0x7fffffff, 0xffd5a5a5, 0x7f800001, 0x7fbfffff, 0xff800001, 0x7fa5a5a5,
    0x3f800000, 0x3f800001, 0x3f7fffff, 0xbf800000, 0x3f000000, 0xbf000000, 0x3fc00000,
    0x40200000, 0x3f801000, 0x3f803000, 0x3f808000, 0x3f818000, 0x477fe000, 0x477ff000,
    0x33800000, 0x33000000, 0x33400000, 0x4f000000, 0xcf000000, 0x4f800000, 0x4effffff,
    0x4f7fffff, 0x43e00000, 0x43e80000, 0x47600000, 0x47700000, 0x3eaaaaab};
const uint64_t SP_F64[] = {
    0x0000000000000000, 0x8000000000000000, 0x0000000000000001, 0x8000000000000001,
    0x000fffffffffffff, 0x800fffffffffffff, 0x0010000000000000, 0x8010000000000000,
    0x7fefffffffffffff, 0xffefffffffffffff, 0x7ff0000000000000, 0xfff0000000000000,
    0x7ff8000000000000, 0xfff8000000000000, 0x7ff8000000000001, 0x7fffffffffffffff,
    0x7ff0000000000001, 0x7ff4000000000000, 0xfff0000000000001, 0x3ff0000000000000,
    0x3ff0000000000001, 0x3fefffffffffffff, 0xbff0000000000000, 0x3fe0000000000000,
    0xbfe0000000000000, 0x3ff8000000000000, 0x4004000000000000, 0x3ff0000010000000,
    0x3ff0000030000000, 0x47efffffe0000000, 0x47effffff0000000, 0x36a0000000000000,
    0x3690000000000000, 0x41e0000000000000, 0xc1e0000000000000, 0x41f0000000000000,
    0x41dfffffffc00000, 0x3810000000000000, 0x380fffffffffffff, 0x3fd5555555555555};
const uint64_t SP_FP8[] = {0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x08, 0x88, 0x7e, 0xfe,
                           0x7f, 0xff, 0x38, 0x39, 0x37, 0xb8, 0x30, 0x3c};
const uint64_t SP_BF8[] = {0x00, 0x80, 0x01, 0x81, 0x03, 0x83, 0x04, 0x84, 0x7b, 0xfb, 0x7c,
                           0xfc, 0x7d, 0x7e, 0x7f, 0xfd, 0xff, 0x3c, 0x3d, 0x3b, 0xbc, 0x38};
const uint64_t SP_FP8N[] = {0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x08, 0x88, 0x7f, 0xff,
                            0x40, 0x41, 0x3f, 0xc0, 0x38};
const uint64_t SP_BF8N[] = {0x00, 0x80, 0x01, 0x81, 0x03, 0x83, 0x04, 0x84, 0x7f, 0xff,
                            0x40, 0x41, 0x3f, 0xc0, 0x3c};
const uint64_t SP_E8M0[] = {0x00, 0x01, 0x7e, 0x7f, 0x80, 0x81, 0xfe, 0xff};

template <size_t N> uint64_t pick(const uint64_t (&t)[N]) { return t[next32() % N]; }

// ---- nan_pair NaNs -----------------------------------------------------------------------
// Quiet and signalling NaNs alternate (q, s, q, s, ...) with varied signs and payloads, so step
// 1 pairs a quiet with a signalling NaN and step 2 two of a kind. The FP32 NaNs' 16-bit halves
// are FP16 NaNs (the low halves alternate in kind as well). OCP E4M3 has two NaNs (S.1111.111),
// FNUZ one (0x80).
const uint64_t NAN_F16[] = {0x7e01, 0xfc01, 0xfe55, 0x7d5a, 0x7fff, 0xfdff, 0xfe00, 0x7c01};
const uint64_t NAN_BF16[] = {0x7fc1, 0xff81, 0xffd5, 0x7fa5, 0x7fff, 0xffbf, 0xffc0, 0x7f81};
const uint64_t NAN_F32[] = {0x7fc07e01, 0xff80fc01, 0xffd5fd55, 0x7fa57e5a,
                            0x7fffffff, 0xff81fe00, 0xffc07c01, 0x7f807fff};
const uint64_t NAN_F64[] = {0x7ff8000000000001, 0xfff0000000000001, 0xfffaaaaa55555555,
                            0x7ff4000000000000, 0x7fffffffffffffff, 0xfff7ffffffffffff,
                            0xfff8000000000000, 0x7ff0deadbeef0001};
const uint64_t NAN_FP8[] = {0x7f, 0xff};
const uint64_t NAN_BF8[] = {0x7e, 0xfd, 0xff, 0x7d, 0xfe, 0x7f};
const uint64_t NAN_FNUZ[] = {0x80};
const int NAN_PATTERN[][2] = {{0, 1}, {1, 1}, {2, 2}, {3, 2}}; // (base, step)

struct NanSpec {
  int fill = F_NONE; // F_NONE: the operand keeps its fill
  int slot = 0;
};

struct NanTable {
  const uint64_t *v;
  size_t n;
};

NanTable nan_table(int fill) {
  switch (fill) {
  case F_F16: return {NAN_F16, std::size(NAN_F16)};
  case F_BF16: return {NAN_BF16, std::size(NAN_BF16)};
  case F_F32: return {NAN_F32, std::size(NAN_F32)};
  case F_F64: return {NAN_F64, std::size(NAN_F64)};
  case F_FP8: return {NAN_FP8, std::size(NAN_FP8)};
  case F_BF8: return {NAN_BF8, std::size(NAN_BF8)};
  case F_FP8N:
  case F_BF8N: return {NAN_FNUZ, std::size(NAN_FNUZ)};
  default: return {nullptr, 0};
  }
}

int width(int fill) {
  switch (fill) {
  case F_F16:
  case F_BF16:
  case F_I16: return 16;
  case F_F32:
  case F_I32: return 32;
  case F_F64:
  case F_I64: return 64;
  case F_FP8:
  case F_BF8:
  case F_FP8N:
  case F_BF8N:
  case F_E8M0:
  case F_I8: return 8;
  default: return 0;
  }
}

// Integer specials of width w: 0, 1, -1, signed min/max, 2^k, 2^k - 1, small magnitudes.
uint64_t int_special(int w) {
  const uint64_t mask = w == 64 ? ~0ull : (1ull << w) - 1;
  const uint64_t top = 1ull << (w - 1);
  const int k = (int)(next32() % (uint32_t)w);
  switch (next32() % 9) {
  case 0: return 0;
  case 1: return 1;
  case 2: return mask;
  case 3: return top;
  case 4: return top - 1;
  case 5: return 1ull << k;
  case 6: return ((1ull << k) - 1) & mask;
  case 7: return next32() % 65;
  default: return (0 - (uint64_t)(next32() % 65)) & mask;
  }
}

uint64_t special(int fill) {
  switch (fill) {
  case F_F16: return pick(SP_F16);
  case F_BF16: return pick(SP_BF16);
  case F_F32: return pick(SP_F32);
  case F_F64: return pick(SP_F64);
  case F_FP8: return pick(SP_FP8);
  case F_BF8: return pick(SP_BF8);
  case F_FP8N: return pick(SP_FP8N);
  case F_BF8N: return pick(SP_BF8N);
  case F_E8M0: return pick(SP_E8M0);
  default: return int_special(width(fill));
  }
}

// Whether the next element takes a special value: probability 0, 1/4, 3/4, 1 by density.
bool take_special(int density) {
  if (density <= 0) return false;
  if (density >= 3) return true;
  const uint32_t r = next32() & 3;
  return density == 1 ? r == 0 : r != 0;
}

// Fill `rows` x `lanes` words (row-major: one row per VGPR) with random words, then specials
// per element of the fill's width. A 64-bit element takes one lane of rows 2k (low word) and
// 2k + 1; narrower elements are packed into each word, lowest bits first.
void fill_words(uint32_t *w, int rows, int lanes, int fill, int density) {
  for (int i = 0; i < rows * lanes; ++i) w[i] = next32();
  const int bits = width(fill);
  if (!bits || !density) return;
  if (bits == 64) {
    for (int r = 0; r + 1 < rows; r += 2) {
      for (int l = 0; l < lanes; ++l) {
        if (!take_special(density)) continue;
        const uint64_t v = special(fill);
        w[r * lanes + l] = (uint32_t)v;
        w[(r + 1) * lanes + l] = (uint32_t)(v >> 32);
      }
    }
    return;
  }
  const uint32_t emask = bits == 32 ? ~0u : (1u << bits) - 1;
  for (int i = 0; i < rows * lanes; ++i) {
    for (int b = 0; b < 32; b += bits) {
      if (!take_special(density)) continue;
      w[i] = (w[i] & ~(emask << b)) | ((uint32_t)special(fill) & emask) << b;
    }
  }
}

// ---- caller memory -----------------------------------------------------------------------

size_t PAGESZ;

// RW pages for `bytes` (rounded up) followed by a PROT_NONE page; returns the guard address.
unsigned char *guarded_end(size_t bytes) {
  const size_t rw = (bytes + PAGESZ - 1) / PAGESZ * PAGESZ;
  void *p = mmap(nullptr, rw + PAGESZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED || mprotect((unsigned char *)p + rw, PAGESZ, PROT_NONE) != 0) {
    perror("gen_vectors: mmap");
    exit(2);
  }
  return (unsigned char *)p + rw;
}

struct Memory {
  uint32_t **slots[rec::MAXOP];    // CAPV VGPR pointers ending at a guard page
  uint32_t *vgpr[rec::MAXOP];      // CAPV x 64 lane words
  unsigned char *eend[rec::MAXOP]; // end of an element buffer (a guard page follows)
};
Memory MEM;

void setup_memory() {
  for (int i = 0; i < rec::MAXOP; ++i) {
    MEM.slots[i] = (uint32_t **)(guarded_end(CAPV * sizeof(uint32_t *)) - CAPV * sizeof(uint32_t *));
    MEM.vgpr[i] = (uint32_t *)(guarded_end(CAPV * 64 * 4) - CAPV * 64 * 4);
    MEM.eend[i] = guarded_end(PINCAP);
  }
}

// Fill operand i of e into caller memory; set a.ptr[i] or a.val[i].
void fill_operand(const Entry &e, int i, const FillSpec &f, int density, rec::Args &a) {
  const Operand &d = e.op[i];
  const int lanes = e.lanes ? e.lanes : 1;
  switch (d.kind) {
  case rec::K_EXEC:
  case rec::K_IFLAGS:
  case rec::K_CTRL: return; // from the plan
  case rec::K_SIN: {
    uint64_t v;
    if (f.fill == F_SHAPE) {
      v = probe_shape_value(f.shape, d.size);
    } else {
      uint32_t w[2] = {0, 0};
      if (d.size == 8 && width(f.fill) == 64) {
        fill_words(w, 2, 1, f.fill, density);
      } else {
        fill_words(w, 1, d.size == 8 ? 2 : 1, f.fill, density);
      }
      v = d.size == 8 ? (uint64_t)w[1] << 32 | w[0] : d.size == 2 ? w[0] & 0xffff : w[0];
    }
    a.val[i] = v;
    return;
  }
  case rec::K_VIN:
  case rec::K_VOUT:
    fill_words(MEM.vgpr[i], CAPV, lanes, f.fill, density);
    for (int s = 0; s < CAPV; ++s) MEM.slots[i][s] = MEM.vgpr[i] + (size_t)s * lanes;
    a.ptr[i] = MEM.slots[i];
    return;
  case rec::K_STATUS: {
    const uint32_t r = next32() & 3;
    const uint64_t v = r < 2 ? 0 : r == 2 ? next32() & 0x7f : next32();
    unsigned char *p = MEM.eend[i] - d.size;
    memcpy(p, &v, d.size);
    a.ptr[i] = p;
    return;
  }
  case rec::K_SOUT: {
    const int n = d.shape == rec::S_SCALAR ? 1 : NELEM;
    const size_t bytes = (size_t)n * d.size;
    std::vector<uint32_t> w(bytes / 4);
    if (d.size == 8 && width(f.fill) == 64) {
      std::vector<uint32_t> t(bytes / 4); // row 0: low words, row 1: high words
      fill_words(t.data(), 2, n, f.fill, density);
      for (int k = 0; k < n; ++k) {
        w[2 * k] = t[k];
        w[2 * k + 1] = t[n + k];
      }
    } else {
      fill_words(w.data(), 1, (int)w.size(), f.fill, density);
    }
    unsigned char *p = MEM.eend[i] - bytes;
    memcpy(p, w.data(), bytes);
    a.ptr[i] = p;
    return;
  }
  case rec::K_PIN: {
    static uint32_t buf[PINCAP / 4];
    size_t bytes, elem = 0;
    if (f.fill == F_PIN) {
      bytes = probe_fill_pin(f.shape, (unsigned char *)buf, &elem);
    } else {
      bytes = 256 * 4; // const uint32_t * arrays, 256 words (the probe's U32ARR)
      fill_words(buf, 1, 256, f.fill, density);
    }
    if (bytes > PINCAP) die("pointer input too large", d.name);
    unsigned char *p = MEM.eend[i] - bytes;
    memcpy(p, buf, bytes);
    a.ptr[i] = p;
    return;
  }
  default: die("unknown operand kind", d.name);
  }
}

// The nan_pair NaN of element k (comment at the top).
uint64_t nan_value(const NanSpec &s, int pattern, uint64_t k) {
  const NanTable t = nan_table(s.fill);
  const uint64_t i = k + (uint64_t)NAN_PATTERN[pattern][0] + (uint64_t)s.slot * NAN_PATTERN[pattern][1];
  return t.v[i % t.n];
}

// Overwrite `count` 32-bit words (row-major, `lanes` per row) with NaNs of s's format; 64-bit
// elements take rows 2r (low) and 2r + 1 of a lane.
void nan_words(uint32_t *w, int rows, int lanes, const NanSpec &s, int pattern) {
  const int bits = width(s.fill);
  if (bits == 64) {
    for (int r = 0; r + 1 < rows; r += 2) {
      for (int l = 0; l < lanes; ++l) {
        const uint64_t v = nan_value(s, pattern, (uint64_t)(r / 2) * lanes + l);
        w[r * lanes + l] = (uint32_t)v;
        w[(r + 1) * lanes + l] = (uint32_t)(v >> 32);
      }
    }
    return;
  }
  const uint32_t emask = bits == 32 ? ~0u : (1u << bits) - 1;
  const int per = 32 / bits;
  for (int i = 0; i < rows * lanes; ++i) {
    for (int b = 0; b < per; ++b) {
      const uint32_t v = (uint32_t)nan_value(s, pattern, (uint64_t)i * per + b) & emask;
      w[i] = (w[i] & ~(emask << (b * bits))) | v << (b * bits);
    }
  }
}

// The nan_pair overwrite of operand i after fill_operand: every element of the operand a NaN.
void nan_operand(const Entry &e, int i, const NanSpec &s, int pattern, rec::Args &a) {
  const Operand &d = e.op[i];
  const int lanes = e.lanes ? e.lanes : 1;
  const int bits = width(s.fill);
  switch (d.kind) {
  case rec::K_VIN:
  case rec::K_VOUT: nan_words(MEM.vgpr[i], CAPV, lanes, s, pattern); return;
  case rec::K_SIN: {
    uint32_t w[2] = {(uint32_t)a.val[i], (uint32_t)(a.val[i] >> 32)};
    if (d.size == 8 && bits == 64) {
      nan_words(w, 2, 1, s, pattern);
    } else {
      nan_words(w, 1, d.size == 8 ? 2 : 1, s, pattern);
    }
    a.val[i] = d.size == 8 ? (uint64_t)w[1] << 32 | w[0] : d.size == 2 ? w[0] & 0xffff : w[0];
    return;
  }
  case rec::K_SOUT:
  case rec::K_PIN: {
    if (d.size % 4 != 0 && !(d.size == 2 && bits <= 16)) die("nan_pair operand size", d.name);
    unsigned char *p = (unsigned char *)a.ptr[i];
    const size_t bytes = (size_t)(MEM.eend[i] - p);
    if (d.size == 2) {
      for (size_t k = 0; k < bytes / 2; ++k) {
        uint32_t w = 0;
        memcpy(&w, p + 2 * k, 2);
        const uint32_t emask = (1u << bits) - 1;
        for (int b = 0; b < 16; b += bits) {
          const uint32_t v = (uint32_t)nan_value(s, pattern, k * (16 / bits) + b / bits) & emask;
          w = (w & ~(emask << b)) | v << b;
        }
        memcpy(p + 2 * k, &w, 2);
      }
      return;
    }
    std::vector<uint32_t> w(bytes / 4);
    memcpy(w.data(), p, w.size() * 4);
    if (bits == 64) {
      for (size_t k = 0; k + 1 < w.size(); k += 2) {
        const uint64_t v = nan_value(s, pattern, k / 2);
        w[k] = (uint32_t)v;
        w[k + 1] = (uint32_t)(v >> 32);
      }
    } else {
      nan_words(w.data(), 1, (int)w.size(), s, pattern);
    }
    memcpy(p, w.data(), w.size() * 4);
    return;
  }
  default: die("nan_pair operand kind", d.name);
  }
}

// ---- one entry ---------------------------------------------------------------------------

struct Call {
  uint64_t index, flags, ctrl, exec;
  int density;
  int pattern = -1;           // nan_pair calls: NAN_PATTERN index
  std::vector<NanSpec> nan;   // nan_pair calls: one per operand
};

struct Block {
  int id = -1;
  uint64_t seed = 0;
  std::vector<FillSpec> fills;
  std::vector<Call> calls;
};

// Seed the word stream for call `index` of an entry: a splitmix64 mix of (seed, index) mapped
// into minstd's state range [1, 2^31 - 2], then four words discarded (as the probe does).
void seed_call(uint64_t seed, uint64_t index) {
  uint64_t z = seed * 0x9e3779b97f4a7c15ull + index + 1;
  z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ z >> 27) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  FILLING = 0;
  STATE = (uint32_t)(z % 2147483646u) + 1;
  for (int i = 0; i < 4; ++i) next32();
}

// The probe's constant input sets (probe_runtime.h SETS qnan, snan, denorm, zero, ones).
const uint32_t CONSTANT_SETS[] = {0x7fc00000u, 0x7f800001u, 1u, 0u, 0xffffffffu};

std::string run_block(const Block &b) {
  const Entry &e = rec::ENTRIES[b.id];
  std::string out;
  std::unordered_set<rec::Key, rec::KeyHash> seen;
  uint64_t kept = 0, dup = 0;
  std::map<std::string, uint64_t> failed, by_mode, by_rc;
  rec::Outs base;
  for (const Call &c : b.calls) {
    if (c.flags & rec::CPU_MASK) die("plan flags carry a CPU level", e.name);
    seed_call(b.seed, c.index);
    int density = c.density;
    if (density >= 4) {
      FILLING = 1;
      FILLVAL = CONSTANT_SETS[density - 4];
      density = 0;
    }
    rec::Args a{};
    a.flags = c.flags;
    for (int i = 0; i < e.nop; ++i) {
      const uint8_t k = e.op[i].kind;
      if (k == rec::K_EXEC) a.val[i] = c.exec;
      if (k == rec::K_IFLAGS || k == rec::K_CTRL) a.val[i] = c.ctrl;
      fill_operand(e, i, b.fills[i], density, a);
      if (c.pattern >= 0 && c.nan[i].fill != F_NONE) nan_operand(e, i, c.nan[i], c.pattern, a);
    }
    const int mode = (int)(c.flags >> 16) & 7;
    const rec::Fail fail = rec::reference(e, a, c.flags, mode == 3 || mode == 7, base);
    if (fail != rec::OK) {
      failed[rec::REASONS[fail]]++;
      continue;
    }
    if (!seen.insert(rec::identity(b.id, e, a, c.flags)).second) {
      ++dup;
      continue;
    }
    ++kept;
    by_mode[std::to_string(mode)]++;
    by_rc[std::to_string(base.rc)]++;
    rec::put_call(out, e, a, c.flags, base);
    out += ",\"src\":{\"generator\":\"tools/gen_vectors.py\",\"seed\":" + std::to_string(b.seed) +
           ",\"index\":" + std::to_string(c.index) + "}}\n";
  }
  auto put_map = [&](const char *key, const std::map<std::string, uint64_t> &m) {
    out += ",\"";
    out += key;
    out += "\":{";
    bool first = true;
    for (const auto &[k, n] : m) {
      out += first ? "\"" : ",\"";
      first = false;
      out += k + "\":" + std::to_string(n);
    }
    out += '}';
  };
  out += "#stats {\"entry\":\"";
  out += e.name;
  out += "\",\"planned\":" + std::to_string(b.calls.size()) + ",\"kept\":" + std::to_string(kept) +
         ",\"duplicate\":" + std::to_string(dup);
  put_map("failed", failed);
  put_map("by_mode", by_mode);
  put_map("by_rc", by_rc);
  out += "}\n";
  return out;
}

void write_all(int fd, const char *p, size_t n) {
  while (n) {
    const ssize_t w = write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) exit(3);
    p += w;
    n -= (size_t)w;
  }
}

// Run one block in a child; its output reaches stdout only if the child exits normally.
void run_isolated(const Block &b) {
  int fds[2];
  if (pipe(fds) != 0) die("pipe", strerror(errno));
  const pid_t pid = fork();
  if (pid < 0) die("fork", strerror(errno));
  if (pid == 0) {
    close(fds[0]);
    rec::PID = getpid(); // snapshots read this process (process_vm_readv)
    alarm(TIMEOUT_S);
    const std::string s = run_block(b);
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
  const std::string s = std::string("#crash {\"entry\":\"") + rec::ENTRIES[b.id].name +
                        "\",\"why\":\"" + why + "\"}\n";
  write_all(1, s.data(), s.size());
}

// N <index> <flags> <control> <exec> <pattern> <nan>... (comment at the top).
Call parse_nan_call(const Block &b, char *line) {
  Call c;
  int used = 0;
  if (b.id < 0 || sscanf(line, "N %" SCNu64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %d%n", &c.index,
                         &c.flags, &c.ctrl, &c.exec, &c.pattern, &used) != 5 ||
      c.pattern < 0 || c.pattern >= (int)std::size(NAN_PATTERN)) {
    die("bad nan_pair line", line);
  }
  c.density = 0;
  char *save = nullptr;
  for (char *t = strtok_r(line + used, " ", &save); t; t = strtok_r(nullptr, " ", &save)) {
    NanSpec s;
    if (strcmp(t, "-") != 0) {
      char *dot = strchr(t, '.');
      if (!dot) die("bad nan_pair operand", t);
      *dot = 0;
      s.fill = parse_fill(t).fill;
      s.slot = atoi(dot + 1);
      if (!nan_table(s.fill).n || s.slot < 0) die("bad nan_pair operand", t);
    }
    c.nan.push_back(s);
  }
  if ((int)c.nan.size() != rec::ENTRIES[b.id].nop) die("nan_pair operand count", line);
  return c;
}

} // namespace

int main(int argc, char **) {
  if (argc != 1) {
    fprintf(stderr, "usage: gen_vectors < PLAN\n");
    return 2;
  }
  PAGESZ = (size_t)sysconf(_SC_PAGESIZE);
  if (!rec::init_reference()) die("process_vm_readv on self", strerror(errno));
  rec::install_fault_handler();
  setup_memory();
  Block b;
  char *line = nullptr;
  size_t cap = 0;
  ssize_t len;
  while ((len = getline(&line, &cap, stdin)) > 0) {
    if (line[len - 1] == '\n') line[--len] = 0;
    if (line[0] == 'E') {
      if (b.id >= 0) run_isolated(b);
      b = Block();
      char *save = nullptr;
      strtok_r(line, " ", &save);
      const char *id = strtok_r(nullptr, " ", &save), *name = strtok_r(nullptr, " ", &save);
      const char *seed = strtok_r(nullptr, " ", &save);
      b.id = id ? atoi(id) : -1;
      if (!seed || b.id < 0 || b.id >= rec::NENTRY || strcmp(name, rec::ENTRIES[b.id].name) != 0) {
        die("plan entry does not match the table", name ? name : "(none)");
      }
      b.seed = strtoull(seed, nullptr, 10);
      for (const char *t; (t = strtok_r(nullptr, " ", &save));) b.fills.push_back(parse_fill(t));
      if ((int)b.fills.size() != rec::ENTRIES[b.id].nop) die("fill count", name);
    } else if (line[0] == 'C') {
      Call c;
      if (b.id < 0 || sscanf(line, "C %" SCNu64 " %" SCNx64 " %" SCNx64 " %" SCNx64 " %d", &c.index,
                             &c.flags, &c.ctrl, &c.exec, &c.density) != 5 ||
                 c.density < 0 || c.density > 8) {
        die("bad call line", line);
      }
      b.calls.push_back(c);
    } else if (line[0] == 'N') {
      b.calls.push_back(parse_nan_call(b, line));
    } else if (len) {
      die("bad plan line", line);
    }
  }
  if (b.id >= 0) run_isolated(b);
  free(line);
  return 0;
}
