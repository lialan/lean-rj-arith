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

// Compatibility (mode 7) resolution measured by M8 (entry_probe mode7_matches).
enum Resolve7 : uint8_t { R7_EXACT, R7_BEST_EFFORT, R7_LOOSE, R7_DEDICATED };

constexpr int MAXOP = 16;

struct Operand {
  const char *name;
  uint8_t kind, shape, size; // size: value bytes, or element bytes of SOUT/STATUS/U32ARR
  int8_t bound;              // operand index of the d_count/a_count value bounding it, or -1
  uint16_t e0;               // initial extent from M8 (VGPRs, elements, or node records)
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
  uint8_t resolve7;
  Operand op[MAXOP];
};

extern const Entry ENTRIES[];
extern const int NENTRY;

// Record one call made by a test and return the rc of the test's own call.
int record(int id, Args &args);

} // namespace rec

#endif // RECORDER_H_
