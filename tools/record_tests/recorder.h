// SPDX-License-Identifier: MIT
// V1 recorder interface shared by the generated wrappers (gen_wrappers.py) and recorder.cpp.
#ifndef RECORDER_H_
#define RECORDER_H_

#include <stdint.h>

namespace rec {

enum Kind : uint8_t {
  K_EXEC,   // EXEC value -> top-level "exec"
  K_IFLAGS, // instruction_flags -> top-level "instruction_flags"
  K_CTRL,   // uint64 controls/mode word -> in[name]; the cap key like instruction_flags
  K_SIN,    // other value parameter -> in[name]
  K_VIN,    // VGPR input: pointer array of lane-word pointers
  K_VOUT,   // VGPR output
  K_SOUT,   // pointer output (scalar or per-lane/register-file array)
  K_STATUS, // status pointer (trapsts, excp_flag_user, CDNA fp_status/state)
  K_PIN,    // const pointer input
};

enum Shape : uint8_t {
  S_RAW,    // values and VGPR operands
  S_SCALAR, // one element, written as a hex string
  S_ARRAY,  // elements, written as a list of hex strings
  S_U32ARR, // const uint32_t elements
  S_NODES,  // BVH node bytes in node_stride records, written as uint32 words
  S_RAYS,   // rj_arith_bvh_ray elements
  S_BVHCTL, // one rj_arith_bvh_controls
  S_GRAD,   // rj_arith_image_gradients elements
  S_LODCTL, // one rj_arith_image_lod_controls
};

// Element format of an output's lane bits (SPEC section 3 NaN freedom; semantic_mapping
// nan_layout). NF_EXACT: no element may differ (int, fp6, fp4, unknown, and every non-output).
enum NanFormat : uint8_t {
  NF_EXACT,
  NF_F16,
  NF_BF16,
  NF_F32,
  NF_F64,
  NF_FP8,      // OCP E4M3FN: NaN is S.1111.111
  NF_BF8,      // OCP E5M2: exponent all ones, mantissa nonzero
  NF_FP8_FNUZ, // FNUZ: the single NaN 0x80
  NF_BF8_FNUZ,
};

constexpr int MAXOP = 16;

struct Operand {
  const char *name;
  uint8_t kind, shape, size; // size: value bytes, or element bytes of SOUT/STATUS/U32ARR
  int8_t bound;              // operand index of the d_count/a_count value bounding it, or -1
  uint16_t e0;               // initial extent from M8 (VGPRs, elements, or node records)
  uint8_t nan;               // NanFormat of an output
};

struct Args {
  uint64_t flags;
  uint64_t val[MAXOP];
  const void *ptr[MAXOP];
};

struct Entry {
  const char *name, *family;
  int (*call)(const Args &);
  uint8_t lanes, nop;
  int8_t ctrl, stride; // operand index of the control word / node_stride, or -1
  // Bit m: mode-m calls are NaN-free (nan_loose), or NaN-free when strict rejects them
  // (nan_percall; every mode-1 call that can be free is checked this way).
  uint8_t nan_loose, nan_percall;
  Operand op[MAXOP];
};

extern const Entry ENTRIES[];
extern const int NENTRY;

// Record one call made by a test and return the rc of the test's own call.
int record(int id, Args &args);

} // namespace rec

#endif // RECORDER_H_
