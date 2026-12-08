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
//   C <index> <flags> <control> <exec> <inputs>     one call; hex numbers, inputs 0..8, 16..24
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
// Inputs 16..24 are the graphics edge sets of the graphics entries (section "graphics edge input
// sets"): the call's struct inputs, node stride, fetch mask and cube sources come from one
// correlated draw made before the operands are filled; the other operands are filled as above
// with density 0.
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
#include <math.h>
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
// which differ in sign only, so step 2 gives two FP8 operands the same NaN; FNUZ has one (0x80).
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

// ---- graphics edge input sets ------------------------------------------------------------
// Input sets of the graphics entries only (tools/gen_vectors.py GRAPHICS_EDGE). A call draws its
// struct inputs, node stride, fetch mask and cube sources together, before its operands are
// filled (graphics_edge_begin), so that the inputs of one call can be correlated: the three cube
// sources of a lane tie, node records sit at the call's stride, rays aim at the boxes and
// triangles of their nodes. Every value stays inside the contract of rj_arith_graphics.h and
// image_footprint.h: control fields in their decoded ranges with max_lod >= min_lod and
// first_level <= last_level (clamp bounds an ordered interval, image_lod_scalar.h), tie
// directions -1/0/+1 (rocjitsu image_cube.h produces no others) and only on two-dimensional
// footprints (cube unfolding, "otherwise zero"), node records of at least 64 bytes and of 128
// bytes for Box32 lanes, every fetched record inside the node buffer.
//   GE_LOD_SPECIAL    gradients per component from special doubles (signed zeros, NaNs with
//                     payloads, infinities, FP64 and FP32 subnormals and extremes, 2^128), the
//                     probe's fixed8 values, random bit patterns, wide-exponent values and FP32
//                     coordinate differences; random tie directions and unbounded flags; the
//                     probe's controls
//   GE_LOD_TIES       per coordinate a largest gradient and a second one on the 11-bit
//                     quantization grid of its exponent: half-unit ties, the 2047 saturation,
//                     equal and zero magnitudes, neighbouring exponents across coordinates;
//                     extents whose 10-bit multipliers make the signed extent products tie;
//                     random tie directions; two-dimensional in three calls of four
//   GE_LOD_CONTROLS   every control at or next to its range ends (extents, bias -32 and
//                     8191/256, min/max/resident LOD 0 and 4095/256, min_lod = max_lod, levels 0
//                     and 15, anisotropy, mip filter, perf_mip/perf_mod), with zero, tiny, huge
//                     and one-axis footprints that drive the LOD past both clamps
//   GE_LOD_MIP        the clamped LOD on mip boundaries k + f/256 (f = 0, 1, 127, 128, 129, 255):
//                     min_lod = max_lod, a huge footprint clamped to max_lod, or unbounded; the
//                     level range and resident LOD around k
//   GE_BVH_STRIDE     node strides 64..1020, unaligned ones included (Box32 lanes from 128; over
//                     256 bytes only the lanes whose whole records fit the caller memory are
//                     fetched);
//                     half the lanes structured as below, half random rays and records
//   GE_BVH_RAYS       structured nodes and rays, then each ray origin, direction, inverse and
//                     extent component replaced by a special FP32 value with probability 1/3
//   GE_BVH_BOXES      Box16/Box32 children around the ray origin: containing, ahead, behind,
//                     degenerate, inverted, origin on a face, NaN and infinite slabs, equal
//                     children (sorting ties), invalid and typed child pointers, metadata culling
//                     bits; rays parallel to slabs (zero direction, infinite inverse), extents
//                     equal to slab distances; grow, sort and sorting at their ends
//   GE_BVH_TRIANGLES  triangles on a small integer grid (exact arithmetic): coincident and
//                     collinear vertices, rays through a vertex or an edge midpoint (zero edge
//                     functions, the top-left rule), dominant-axis ties and zero directions, NaN,
//                     infinite and huge vertices; stride 64 or 128
//   GE_CUBE_TIES      per lane (x, y, z) with two or three equal magnitudes in every sign
//                     combination (signed zeros), subnormal-versus-zero ties (comparisons flush),
//                     one-ulp near ties, NaN and infinity ties, major axes at the MA and OMOD
//                     overflow thresholds
enum GraphicsEdge {
  GE_FIRST = 16,
  GE_LOD_SPECIAL = GE_FIRST,
  GE_LOD_TIES,
  GE_LOD_CONTROLS,
  GE_LOD_MIP,
  GE_BVH_STRIDE,
  GE_BVH_RAYS,
  GE_BVH_BOXES,
  GE_BVH_TRIANGLES,
  GE_CUBE_TIES,
  GE_END
};

bool graphics_edge_set(int inputs) { return inputs >= GE_FIRST && inputs < GE_END; }

constexpr int GE_QUADS = 16, GE_LANES = 64;

struct GraphicsEdgeInputs {
  int set = 0; // the call's graphics edge set; 0 for the other input sets
  rj_arith_image_gradients grad[GE_QUADS];
  rj_arith_image_lod_controls lod;
  unsigned char nodes[PINCAP];
  uint32_t stride;
  uint64_t fetch;
  rj_arith_bvh_ray rays[GE_LANES];
  rj_arith_bvh_controls bvh;
  uint32_t cube[3][GE_LANES];
};
GraphicsEdgeInputs GE;

uint32_t ge_below(uint32_t n) { return next32() % n; }
bool ge_chance(uint32_t num, uint32_t den) { return next32() % den < num; }
template <typename T, size_t N> T ge_pick(const T (&t)[N]) { return t[next32() % N]; }

double ge_f64(uint64_t b) {
  double d;
  memcpy(&d, &b, sizeof d);
  return d;
}

float ge_f32(uint32_t b) {
  float f;
  memcpy(&f, &b, sizeof f);
  return f;
}

uint32_t ge_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof b);
  return b;
}

// -- IMAGE_GET_LOD

const uint64_t GE_GRADIENTS[] = {
    0x0000000000000000, 0x8000000000000000, 0x7ff8000000000000, 0xfff8000000000000,
    0x7ff8000000000001, 0x7ff0000000000001, 0x7ff4000000000000, 0xfff0000000000001,
    0x7ff0000000000000, 0xfff0000000000000, 0x0000000000000001, 0x8000000000000001,
    0x000fffffffffffff, 0x800fffffffffffff, 0x0010000000000000, 0x8010000000000000,
    0x7fefffffffffffff, 0xffefffffffffffff, 0x47efffffe0000000, 0xc7efffffe0000000,
    0x47f0000000000000, 0x3810000000000000, 0xb810000000000000, 0x36a0000000000000,
    0x380fffffc0000000, 0x3ff0000000000000, 0xbff0000000000000, 0x3fe0000000000000,
    0x3fefffffffffffff, 0x3ff0000000000001, 0x3f70000000000000, 0x40a0000000000000};
const int32_t GE_DIRECTIONS[] = {-1, 0, 1};

// Cube tie directions of dx.u, dx.v, dy.u, dy.v and the unbounded flag (probability 1/den).
void ge_directions(rj_arith_image_gradients &g, uint32_t den) {
  for (int i = 0; i < 4; ++i) g.rounding[i] = ge_pick(GE_DIRECTIONS);
  g.unbounded = ge_chance(1, den);
}

double ge_special_gradient() {
  switch (ge_below(8)) {
  case 0:
  case 1:
  case 2: return ge_f64(ge_pick(GE_GRADIENTS));
  case 3: return (double)(int32_t)next32() / 256.0; // the probe's fixed8 gradients
  case 4: return ge_f64(next64());
  case 5: {
    const double v = (double)(int32_t)next32();
    return ldexp(v, (int)ge_below(2200) - 1100);
  }
  case 6: { // a difference of FP32 coordinates
    const double x = next_float();
    return next_float() - x;
  }
  default: return 0;
  }
}

// Gradients on the 11-bit quantization grid of their coordinate's largest gradient.
void ge_tie_quad(rj_arith_image_gradients &g) {
  static const double TOP[] = {1024,   1024.5,  1025,    1535.5, 2046.5,
                               2047,   2047.25, 2047.5,  2047.75, 2048 - 0x1p-10};
  const int base = ge_chance(1, 8) ? (int)ge_below(2080) - 1040 : (int)ge_below(61) - 30;
  for (int c = 0; c < 3; ++c) {
    const int exponent = base + (int)ge_below(3) - 1;
    const double unit = ldexp(1.0, exponent - 11);
    double big;
    if (ge_chance(1, 2)) {
      big = ge_pick(TOP);
    } else {
      big = 1024 + ge_below(1024);
      big += 0.5 * ge_below(2);
    }
    double small;
    switch (ge_below(5)) {
    case 0: small = big; break;
    case 1: small = 0; break;
    case 2: small = ge_below((uint32_t)big) + 0.5; break;
    case 3: small = ge_below((uint32_t)big); break;
    default: small = (ge_below(8) + 1) * 0.125; break;
    }
    const bool swap = ge_chance(1, 2);
    const double x = (swap ? small : big) * unit, y = (swap ? big : small) * unit;
    g.dx[c] = ge_chance(1, 2) ? -x : x;
    g.dy[c] = ge_chance(1, 2) ? -y : y;
  }
  ge_directions(g, 8);
}

// Zero, fixed8, tiny, huge or one-axis footprints.
void ge_scaled_quad(rj_arith_image_gradients &g) {
  const uint32_t kind = ge_below(5);
  int shift = 0;
  if (kind == 2) shift = -20 - (int)ge_below(40);
  if (kind == 3) shift = 10 + (int)ge_below(40);
  for (int i = 0; i < 3; ++i) {
    g.dx[i] = kind == 0 ? 0 : ldexp((double)(int32_t)next32() / 256.0, shift);
    g.dy[i] = kind == 0 ? 0 : ldexp((double)(int32_t)next32() / 256.0, shift);
  }
  if (kind == 4) {
    const uint32_t keep = ge_below(6);
    for (uint32_t i = 0; i < 3; ++i) {
      if (i != keep) g.dx[i] = 0;
      if (i + 3 != keep) g.dy[i] = 0;
    }
  }
  ge_directions(g, 8);
}

// Controls at or next to the ends of their ranges.
void ge_edge_controls(rj_arith_image_lod_controls &c) {
  static const uint32_t EXTENTS[] = {1,    2,    3,    4,    5,    7,     8,     255,  256,
                                     257,  1023, 1024, 4095, 8191, 8192, 16383, 16384};
  static const uint32_t ANISO[] = {0, 1, 2, 4, 8, 16};
  static const int32_t BIAS[] = {-8192, -8191, -4096, -256, -128, -1,  0,
                                 1,     128,   256,   4096, 8190, 8191};
  static const uint32_t LODS[] = {0, 1, 127, 128, 255, 256, 2048, 3840, 4094, 4095};
  static const uint32_t LEVELS[][2] = {{0, 0}, {15, 15}, {0, 15}, {0, 1}, {14, 15}, {7, 7}, {3, 12}};
  memset(&c, 0, sizeof c);
  for (int i = 0; i < 3; ++i) c.extents[i] = ge_chance(3, 4) ? ge_pick(EXTENTS) : 1 + ge_below(16384);
  c.dimensions = 1 + ge_below(3);
  c.max_anisotropy = ge_pick(ANISO);
  c.bias = (ge_chance(3, 4) ? ge_pick(BIAS) : (int32_t)(next32() << 18) >> 18) / 256.0;
  const uint32_t lo = ge_chance(3, 4) ? ge_pick(LODS) : ge_below(4096);
  uint32_t hi;
  switch (ge_below(4)) {
  case 0: hi = lo; break;
  case 1: hi = lo < 4095 ? lo + 1 : lo; break;
  case 2: hi = 4095; break;
  default: hi = lo + ge_below(4096 - lo); break;
  }
  c.min_lod = lo / 256.0;
  c.max_lod = hi / 256.0;
  c.resident_min_lod = (ge_chance(3, 4) ? ge_pick(LODS) : ge_below(4096)) / 256.0;
  if (ge_chance(3, 4)) {
    const uint32_t k = ge_below(7);
    c.first_level = LEVELS[k][0];
    c.last_level = LEVELS[k][1];
  } else {
    c.first_level = ge_below(16);
    c.last_level = c.first_level + ge_below(16 - c.first_level);
  }
  c.mip_filter = ge_below(3);
  c.perf_mip = ge_chance(1, 2) ? 15 * ge_below(2) : ge_below(16);
  c.perf_mod = ge_chance(1, 2) ? 7 * ge_below(2) : ge_below(8);
}

// The probe's controls with the clamped LOD on a mip boundary; *how: 0 min_lod = max_lod,
// 1 a huge footprint clamped to max_lod, 2 unbounded.
void ge_mip_controls(rj_arith_image_lod_controls &c, uint32_t *how) {
  static const uint32_t FRACTIONS[] = {0, 1, 127, 128, 129, 255};
  size_t elem;
  probe_fill_pin(LODCTL, (unsigned char *)&c, &elem);
  const uint32_t k = ge_below(16);
  const uint32_t t = 256 * k + ge_pick(FRACTIONS);
  *how = ge_below(3);
  c.min_lod = (*how == 0 ? t : ge_below(t + 1)) / 256.0;
  c.max_lod = t / 256.0;
  switch (ge_below(5)) {
  case 0: c.first_level = 0; break;
  case 1: c.first_level = k; break;
  case 2: c.first_level = k ? k - 1 : 0; break;
  case 3: c.first_level = k < 15 ? k + 1 : 15; break;
  default: c.first_level = ge_below(16); break;
  }
  switch (ge_below(4)) {
  case 0: c.last_level = c.first_level; break;
  case 1: c.last_level = k > c.first_level ? k : c.first_level; break;
  case 2: c.last_level = 15; break;
  default: c.last_level = c.first_level + ge_below(16 - c.first_level); break;
  }
  uint32_t resident;
  switch (ge_below(5)) {
  case 0: resident = 0; break;
  case 1: resident = t; break;
  case 2: resident = t < 4095 ? t + 1 : t; break;
  case 3: resident = t ? t - 1 : 0; break;
  default: resident = ge_below(4096); break;
  }
  c.resident_min_lod = resident / 256.0;
  if (ge_chance(1, 2)) c.bias = 0;
  c.mip_filter = ge_below(3);
}

void ge_lod(int set) {
  static const uint32_t TIE_EXTENTS[] = {1,  2,   3,    5,    6,    7,     11,   13,   24,
                                         96, 100, 1000, 1536, 3072, 12288, 16383, 16384};
  size_t elem;
  memset(GE.grad, 0, sizeof GE.grad);
  switch (set) {
  case GE_LOD_SPECIAL:
    for (auto &g : GE.grad) {
      for (double &v : g.dx) v = ge_special_gradient();
      for (double &v : g.dy) v = ge_special_gradient();
      ge_directions(g, 4);
    }
    probe_fill_pin(LODCTL, (unsigned char *)&GE.lod, &elem);
    break;
  case GE_LOD_TIES:
    for (auto &g : GE.grad) ge_tie_quad(g);
    probe_fill_pin(LODCTL, (unsigned char *)&GE.lod, &elem);
    for (uint32_t &x : GE.lod.extents) {
      if (ge_chance(3, 4)) x = ge_pick(TIE_EXTENTS);
    }
    if (ge_chance(3, 4)) GE.lod.dimensions = 2; // the cube footprints, which take directions
    break;
  case GE_LOD_CONTROLS:
    ge_edge_controls(GE.lod);
    for (auto &g : GE.grad) ge_scaled_quad(g);
    break;
  default: { // GE_LOD_MIP
    uint32_t how;
    ge_mip_controls(GE.lod, &how);
    for (auto &g : GE.grad) {
      const bool zero = ge_chance(1, 8);
      const int shift = how == 1 ? 30 + (int)ge_below(20) : 0;
      for (double &v : g.dx) v = zero ? 0 : ldexp((double)(int32_t)next32() / 256.0, shift);
      for (double &v : g.dy) v = zero ? 0 : ldexp((double)(int32_t)next32() / 256.0, shift);
      ge_directions(g, 8);
      if (how == 2) g.unbounded = 1;
    }
    break;
  }
  }
  // Tie directions are cube unfolding directions, zero otherwise (image_footprint.h); a cube
  // footprint is two-dimensional.
  if (GE.lod.dimensions != 2) {
    for (auto &g : GE.grad) memset(g.rounding, 0, sizeof g.rounding);
  }
}

// -- IMAGE_BVH_INTERSECT_RAY

const uint32_t GE_F32_SPECIAL[] = {
    0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x00800000, 0x80800000, 0x3f800000,
    0xbf800000, 0x3f000000, 0x40000000, 0xc0000000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
    0x7fc00000, 0xffc00000, 0x7fa00000, 0x7f800001, 0x4b800000, 0x33800000, 0x5f800000};
const float GE_DIR[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 0.25f, 3.0f};
const float GE_EXTENT[] = {INFINITY, 0.0f, -0.0f, 0.5f,   1.0f,          1.5f, 2.0f,
                           3.0f,     4.0f, 8.0f,  100.0f, 0x1.fffffep127f, -1.0f};
// RRA TriangleNode::GetTriangle: the three of the five vertices that each tag uses (bvh_kernel.h).
const int GE_TRIANGLE[4][3] = {{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}};
const float GE_TRIANGLE_DIR[][3] = {{0, 0, 1},  {0, 0, -1}, {1, 0, 0},  {0, -1, 0},  {1, 1, 0},
                                    {1, -1, 0}, {1, 1, 1},  {-1, 1, -1}, {2, -2, 1}, {0, 0, 0},
                                    {1, 2, 3},  {-0.0f, 0, 1}, {0.5f, 0.5f, -0.5f}};

float ge_special_f32() { return ge_f32(ge_pick(GE_F32_SPECIAL)); }

// A multiple of 1/2 in [-4, 4], exact in FP16 and FP32.
float ge_half_grid() { return (float)((int)ge_below(17) - 8) * 0.5f; }

// FP16 bits of an FP32 bound: exact for the grid values, NaNs keep sign and quiet bit,
// infinities stay infinite, other values outside the FP16 normal range go to the smallest
// subnormal or the largest finite FP16 value.
uint16_t ge_f16(float f) {
  const uint32_t b = ge_bits(f);
  const uint16_t sign = (uint16_t)(b >> 16 & 0x8000);
  if ((b & 0x7fffffff) > 0x7f800000) return sign | ((b & 0x00400000) ? 0x7e00 : 0x7d00);
  if ((b & 0x7fffffff) == 0x7f800000) return sign | 0x7c00;
  const float m = fabsf(f);
  if (m == 0) return sign;
  if (m < 0x1p-14f) return sign | 0x0001;
  if (m >= 65504.0f) return sign | 0x7bff;
  int e;
  const float fraction = frexpf(m, &e);
  return sign | (uint16_t)((e + 14) << 10) | (uint16_t)((fraction * 2 - 1) * 1024);
}

// Each of the ten ray flags with probability 1/6; sometimes a random word.
uint32_t ge_ray_flags() {
  if (ge_chance(1, 8)) return next32();
  uint32_t flags = 0;
  for (int b = 0; b < 10; ++b) {
    if (ge_chance(1, 6)) flags |= 1u << b;
  }
  return flags;
}

void ge_inverse_extent(rj_arith_bvh_ray &r) {
  for (int i = 0; i < 3; ++i) r.inverse[i] = ge_chance(1, 8) ? ge_special_f32() : 1.0f / r.direction[i];
  r.extent = ge_chance(1, 8) ? ge_special_f32() : ge_pick(GE_EXTENT);
  r.flags = ge_ray_flags();
}

// One slab [lo, hi] of a box child on an axis whose ray origin is o.
void ge_slab(float o, float &lo, float &hi) {
  static const float WIDTH[] = {0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f};
  const float a = ge_pick(WIDTH);
  const float b = ge_pick(WIDTH);
  switch (ge_below(10)) {
  case 0: lo = o - a, hi = o + b; break;     // contains the origin
  case 1: lo = o + a, hi = o + a + b; break; // ahead
  case 2: lo = o - a - b, hi = o - a; break; // behind
  case 3: lo = hi = o; break;                // degenerate through the origin
  case 4: lo = hi = o + a; break;            // degenerate elsewhere
  case 5: lo = o, hi = o + b; break;         // origin on the low face
  case 6: lo = o - a, hi = o; break;         // origin on the high face
  case 7: lo = o + a, hi = o - b; break;     // inverted
  case 8: lo = -INFINITY, hi = INFINITY; break;
  default:
    lo = o - a, hi = o + b;
    if (ge_chance(1, 2)) {
      lo = ge_special_f32();
    } else {
      hi = ge_special_f32();
    }
    break;
  }
}

// A ray from a grid origin for box nodes.
void ge_box_ray(rj_arith_bvh_ray &r) {
  for (float &x : r.origin) x = ge_half_grid();
  for (float &x : r.direction) x = ge_chance(1, 16) ? ge_special_f32() : ge_pick(GE_DIR);
  ge_inverse_extent(r);
}

// A Box16 (64 bytes) or Box32 (128 bytes) node around ray r; node holds random words.
void ge_box_node(uint32_t *node, const rj_arith_bvh_ray &r, bool half) {
  float bounds[4][6];
  for (int c = 0; c < 4; ++c) {
    if (c && ge_chance(1, 3)) {
      memcpy(bounds[c], bounds[c - 1], sizeof bounds[c]); // equal children: sorting ties
    } else {
      for (int axis = 0; axis < 3; ++axis) ge_slab(r.origin[axis], bounds[c][axis], bounds[c][axis + 3]);
    }
    node[c] = ge_chance(1, 5) ? 0xffffffffu : (next32() & ~7u) | ge_below(8);
  }
  for (int k = 0; k < 24; ++k) {
    const float v = bounds[k / 6][k % 6];
    if (!half) {
      node[4 + k] = ge_bits(v);
      continue;
    }
    uint32_t &w = node[4 + k / 2];
    w = (k & 1) ? (w & 0xffffu) | (uint32_t)ge_f16(v) << 16 : (w & 0xffff0000u) | ge_f16(v);
  }
  if (!half && ge_chance(1, 2)) node[28] &= 0x0f0f0f0fu; // metadata bits 0..3 of each child
}

// A triangle node (64 bytes) and a ray aimed at its triangle r.node_type.
void ge_triangle(uint32_t *node, rj_arith_bvh_ray &r) {
  float v[5][3];
  for (auto &p : v) {
    for (float &x : p) x = (float)((int)ge_below(7) - 3);
  }
  const int *t = GE_TRIANGLE[r.node_type];
  switch (ge_below(8)) {
  case 0: memcpy(v[t[1]], v[t[0]], sizeof v[0]); break; // coincident vertices
  case 1:                                               // all three at one point
    memcpy(v[t[1]], v[t[0]], sizeof v[0]);
    memcpy(v[t[2]], v[t[0]], sizeof v[0]);
    break;
  case 2: // collinear
    for (int i = 0; i < 3; ++i) v[t[2]][i] = 2 * v[t[1]][i] - v[t[0]][i];
    break;
  case 3: { // a non-finite or extreme coordinate
    const uint32_t k = ge_below(3), i = ge_below(3);
    v[t[k]][i] = ge_special_f32();
    break;
  }
  case 4: // huge vertices: products overflow under round-toward-zero
    for (auto &p : v) {
      for (float &x : p) x *= 0x1p100f;
    }
    break;
  default: break;
  }
  if (ge_chance(3, 4)) {
    const uint32_t d = ge_below(sizeof GE_TRIANGLE_DIR / sizeof GE_TRIANGLE_DIR[0]);
    for (int i = 0; i < 3; ++i) r.direction[i] = GE_TRIANGLE_DIR[d][i];
  } else {
    for (float &x : r.direction) x = (float)((int)ge_below(5) - 2);
  }
  if (ge_chance(1, 16)) {
    const uint32_t i = ge_below(3);
    r.direction[i] = ge_special_f32();
  }
  // Aim at a vertex, an edge midpoint, the centroid or a grid point; the origin lies s = -1..3
  // directions before it (on the triangle's plane for s = 0, behind it for s = -1).
  const uint32_t aim = ge_below(4), j = ge_below(3);
  const float s = (float)((int)ge_below(5) - 1);
  for (int i = 0; i < 3; ++i) {
    const float a = v[t[j]][i], b = v[t[(j + 1) % 3]][i], c = v[t[(j + 2) % 3]][i];
    const float p = aim == 0 ? a : aim == 1 ? (a + b) * 0.5f : aim == 2 ? (a + b + c) / 3 : ge_half_grid();
    r.origin[i] = p - s * r.direction[i];
  }
  ge_inverse_extent(r);
  for (int k = 0; k < 5; ++k) {
    for (int i = 0; i < 3; ++i) node[3 * k + i] = ge_bits(v[k][i]);
  }
}

void ge_bvh(int set) {
  static const uint32_t SMALL[] = {64, 65, 66, 67, 68, 72, 80, 96, 100, 127};
  static const uint32_t LARGE[] = {128, 129, 130, 131, 132, 136, 144, 160, 192, 200, 252, 255, 256};
  static const uint32_t WIDE[] = {260, 384, 500, 512, 1000, 1020};
  static const uint32_t GROW[] = {0, 1, 2, 127, 128, 254, 255};
  for (size_t k = 0; k < PINCAP; k += 4) {
    const uint32_t w = next32();
    memcpy(GE.nodes + k, &w, 4);
  }
  // Lanes whose whole records fit the node buffer (the recorder's extent of a stride that is a
  // multiple of 4 counts whole records, reference.h).
  uint32_t stride = 128, lanes = GE_LANES;
  if (set == GE_BVH_STRIDE) {
    const uint32_t which = ge_below(3);
    stride = which == 0 ? ge_pick(SMALL) : which == 1 ? ge_pick(LARGE) : ge_pick(WIDE);
    if (stride > 256) lanes = (uint32_t)(PINCAP / stride);
  } else if (set == GE_BVH_TRIANGLES && ge_chance(1, 2)) {
    stride = 64;
  }
  GE.stride = stride;
  const uint64_t fit = lanes >= 64 ? ~0ull : (1ull << lanes) - 1;
  GE.fetch = (ge_chance(1, 2) ? ~0ull : next64()) & fit;
  GE.bvh.grow = ge_chance(3, 4) ? ge_pick(GROW) : ge_below(256);
  GE.bvh.sort = ge_below(4);
  GE.bvh.sort_enabled = ge_below(2);
  GE.bvh.barycentrics = ge_below(2);
  GE.bvh.pointer_flags = ge_below(2);
  for (uint32_t lane = 0; lane < GE_LANES; ++lane) {
    rj_arith_bvh_ray &r = GE.rays[lane];
    memset(&r, 0, sizeof r);
    uint32_t type;
    if (set == GE_BVH_BOXES) {
      type = ge_chance(7, 8) ? 4 + ge_below(2) : ge_below(8);
    } else if (set == GE_BVH_TRIANGLES) {
      type = ge_below(4);
    } else {
      type = ge_below(8);
    }
    if (type == 5 && stride < 128) type = 4; // Box32 records need 128 bytes
    r.node_type = type;
    uint32_t node[32];
    for (uint32_t &w : node) w = next32();
    if (set == GE_BVH_STRIDE && ge_chance(1, 2)) { // the probe's random ray, a random record
      for (float &x : r.origin) x = next_float();
      for (float &x : r.direction) x = next_float();
      for (float &x : r.inverse) x = next_float();
      r.extent = next_float();
      r.flags = next32();
    } else if (type <= 3) {
      ge_triangle(node, r);
    } else {
      ge_box_ray(r);
      if (type <= 5) ge_box_node(node, r, type == 4);
    }
    if (set == GE_BVH_RAYS) {
      float *fields[] = {&r.origin[0],  &r.origin[1],  &r.origin[2],    &r.direction[0],
                         &r.direction[1], &r.direction[2], &r.inverse[0], &r.inverse[1],
                         &r.inverse[2],  &r.extent};
      for (float *x : fields) {
        if (ge_chance(1, 3)) *x = ge_special_f32();
      }
    }
    const size_t bytes = type == 5 ? 128 : 64;
    if (lane < lanes) memcpy(GE.nodes + (size_t)lane * stride, node, bytes);
  }
}

// -- V_CUBE*

const uint32_t GE_CUBE_MAGNITUDES[] = {
    0,          1,          0x007fffff, 0x00800000, 0x00800001, 0x3f000000, 0x3f800000,
    0x3f800001, 0x40000000, 0x7e7fffff, 0x7e800000, 0x7effffff, 0x7f000000, 0x7f000001,
    0x7f7fffff, 0x7f800000, 0x7fc00000, 0x7f800001, 0x7fa5a5a5, 0x7fffffff};
const uint32_t GE_CUBE_FLUSHED[] = {0, 1, 0x00400000, 0x007fffff};
const uint32_t GE_CUBE_NONFINITE[] = {0x7f800000, 0x7fc00000, 0x7f800001};

uint32_t ge_cube_magnitude() {
  return ge_chance(1, 4) ? 0x00800000 + ge_below(0x7f000000) : ge_pick(GE_CUBE_MAGNITUDES);
}

void ge_cube() {
  for (int lane = 0; lane < GE_LANES; ++lane) {
    uint32_t v[3];
    const uint32_t m = ge_cube_magnitude(), pattern = ge_below(8);
    switch (pattern) {
    case 0: v[0] = v[1] = v[2] = m; break;
    case 1:
    case 2:
    case 3: // two equal magnitudes; the third (x, y or z) another one
      for (uint32_t k = 0; k < 3; ++k) v[k] = k == pattern - 1 ? ge_cube_magnitude() : m;
      break;
    case 4:
      for (uint32_t &x : v) x = ge_pick(GE_CUBE_FLUSHED);
      break;
    case 5: { // one-ulp near ties
      const uint32_t r = ge_below(3);
      v[r] = m;
      v[(r + 1) % 3] = (m + 1) & 0x7fffffff;
      v[(r + 2) % 3] = m ? m - 1 : 0;
      break;
    }
    case 6:
      for (uint32_t &x : v) x = ge_chance(3, 4) ? ge_pick(GE_CUBE_NONFINITE) : m;
      break;
    default:
      for (uint32_t &x : v) x = ge_cube_magnitude();
      break;
    }
    const uint32_t signs = next32();
    for (int k = 0; k < 3; ++k) GE.cube[k][lane] = v[k] | (signs >> k & 1) << 31;
  }
}

// Draw the inputs of a call of graphics edge set `set`.
void graphics_edge_begin(int set) {
  GE.set = set;
  if (set <= GE_LOD_MIP) {
    ge_lod(set);
  } else if (set <= GE_BVH_TRIANGLES) {
    ge_bvh(set);
  } else {
    ge_cube();
  }
}

// Fill operand i from the call's graphics edge inputs; false for operands they do not cover.
bool graphics_edge_fill(const Entry &e, int i, const FillSpec &f, rec::Args &a) {
  const Operand &d = e.op[i];
  if (d.kind == rec::K_PIN && f.fill == F_PIN) {
    const void *src;
    size_t bytes;
    switch (f.shape) {
    case GRAD: src = GE.grad, bytes = sizeof GE.grad; break;
    case LODCTL: src = &GE.lod, bytes = sizeof GE.lod; break;
    case NODES: src = GE.nodes, bytes = sizeof GE.nodes; break;
    case RAYS: src = GE.rays, bytes = sizeof GE.rays; break;
    case BVHCTL: src = &GE.bvh, bytes = sizeof GE.bvh; break;
    default: return false;
    }
    unsigned char *p = MEM.eend[i] - bytes;
    memcpy(p, src, bytes);
    a.ptr[i] = p;
    return true;
  }
  if (d.kind == rec::K_SIN && f.fill == F_SHAPE && f.shape == STRIDE) {
    a.val[i] = GE.stride;
    return true;
  }
  if (d.kind == rec::K_SIN && strcmp(d.name, "fetch_mask") == 0) {
    a.val[i] = d.size == 8 ? GE.fetch : (uint32_t)GE.fetch;
    return true;
  }
  if (d.kind == rec::K_VIN && GE.set == GE_CUBE_TIES && d.name[0] >= 'a' && d.name[0] <= 'c' &&
      !d.name[1]) {
    const int lanes = e.lanes ? e.lanes : 1;
    fill_words(MEM.vgpr[i], CAPV, lanes, F_RAND, 0);
    for (int l = 0; l < lanes; ++l) MEM.vgpr[i][l] = GE.cube[d.name[0] - 'a'][l];
    for (int s = 0; s < CAPV; ++s) MEM.slots[i][s] = MEM.vgpr[i] + (size_t)s * lanes;
    a.ptr[i] = MEM.slots[i];
    return true;
  }
  return false;
}

// Fill operand i of e into caller memory; set a.ptr[i] or a.val[i].
void fill_operand(const Entry &e, int i, const FillSpec &f, int density, rec::Args &a) {
  if (GE.set && graphics_edge_fill(e, i, f, a)) return;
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
                 c.density < 0 || (c.density > 8 && !graphics_edge_set(c.density))) {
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
