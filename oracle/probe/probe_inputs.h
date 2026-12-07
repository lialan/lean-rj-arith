// SPDX-License-Identifier: MIT
// M8 probe inputs, shared with the oracle vector generator (oracle/gen/gen_vectors.cpp): the
// std::minstd_rand word stream, value shapes that keep scalar parameters inside their documented
// domains, and the fills of const pointer inputs (uint32 arrays, BVH nodes, rays and controls,
// image gradients and LOD controls) inside the ranges graphics.h documents. C and C++.
#ifndef PROBE_INPUTS_H_
#define PROBE_INPUTS_H_

#include "rj_arith/rj_arith.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { PROBE_VGPR_FILE = 32 }; // VGPR file size given to V_MOVREL* (the probe's NSLOT)

// Value shapes keep inputs inside documented domains; pointer shapes describe the pointee.
enum shape {
  RAW,       // value from the stream, truncated to the parameter width
  VCOUNT,    // VGPR file size for V_MOVREL*: PROBE_VGPR_FILE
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

// The word stream: FILLING makes every word FILLVAL (constant input sets of the probe).
static uint32_t STATE, FILLVAL;
static int FILLING;

static inline uint32_t next32(void) { // std::minstd_rand, two draws for 32 bits (as gen_bitop3.c)
  if (FILLING) {
    return FILLVAL;
  }
  uint32_t hi = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (STATE = (uint32_t)((uint64_t)STATE * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static inline uint64_t next64(void) {
  uint64_t hi = next32();
  return hi << 32 | next32();
}

static inline float next_float(void) {
  uint32_t v = next32();
  float f;
  memcpy(&f, &v, sizeof f);
  return f;
}

// A value drawn from the stream for a parameter of `size` bytes, shaped into its domain.
static inline uint64_t probe_shape_value(int shape, int size) {
  uint64_t v = size == 8 ? next64() : next32();
  switch (shape) {
  case VCOUNT: return PROBE_VGPR_FILE;
  case SDCOUNT: return 108;
  case SACOUNT: return 124;
  case BASE: return v & 15;
  case BASE_EVEN: return v & 14;
  case M0: return v & 15;
  case M0_2: return v & 0x000f000fu;
  case STRIDE: return 128;
  default: return size == 2 ? (v & 0xffff) : size == 4 ? (v & 0xffffffffu) : v;
  }
}

// Fill a pointer input of the given shape at p; returns its bytes and sets *elem_out to
// the bytes per pointee element.
static inline size_t probe_fill_pin(int shape, unsigned char *p, size_t *elem_out) {
  size_t size = 0, elem = 0;
  switch (shape) {
  case U32ARR:
  case NODES:
    elem = shape == U32ARR ? 4 : 128;
    size = shape == U32ARR ? 256 * 4 : 64 * 128;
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
  *elem_out = elem;
  return size;
}

#endif // PROBE_INPUTS_H_
