// SPDX-License-Identifier: MIT
// Exhaustive oracle vectors for the exhaustive candidates of the basic conversion unit and of the
// older-CDNA `_gfx9` wrappers of its gfx942 entries (inventory/db/semantic_mapping.jsonl
// `verification.exhaustive_candidate`: per-lane inputs of 16, 8 or 4 bits, the 110 entries of the
// table below) at CPU level 0, as JSONL in vector format v1
// (docs/vector-format.md). For each entry, each semantics mode 0, 1, 2, 3, 7 and each guest FP
// combination of rounding (0..3), input flushing and output flushing, the per-lane input runs
// through its whole space (lane-major across consecutive calls, full EXEC):
//   a:16  the half of A that ALU_HIGH_A selects (the other half pseudo-random), swept once with
//         ALU_HIGH_A clear and, when the entry accepts it, once with it set;
//   a:8   every byte of A (byte k of lane value v is (v + 64 k) & 255);
//   a:4   the low nibble of A (the other bits pseudo-random).
// A combination with FP controls the entry rejects alone in mode 0 runs with CVT_SDWA when the
// entry accepts SDWA (which widens the accepted FP controls) and is skipped otherwise. Per call
// every other accepted instruction bit below bit 32 (inventory/db/entry_probe.jsonl
// `accepted_controls["0"]`) is set with probability 1/4 and every other accepted flags bit
// (FP16_OVFL, IEEE, DX10_CLAMP_OFF) with probability 1/2; the pre-call D and status words are
// pseudo-random (std::minstd_rand high bits). Every eighth call is repeated with a pseudo-random
// partial EXEC (EXEC 0 one time in 16) and fresh pre-call words.
// Replay: `conversion_basic ENTRY | rjtest -`, or scripts/run_exhaustive.sh.
// Usage: conversion_basic list | ENTRY | all
#include "rj_arith/rj_arith.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>

typedef void (*entry_fn)(void);
typedef int (*w32_fn)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *);
typedef int (*w32s_fn)(uint64_t, uint32_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                       uint32_t *);
typedef int (*w64_fn)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *);
typedef int (*w64s_fn)(uint64_t, uint64_t, uint64_t, uint32_t *const *, const uint32_t *const *,
                       uint32_t *);

struct entry {
  const char *name;
  entry_fn fn;
  int wave;
  const char *status;  // status operand, or NULL
  int mode_param;      // the control word is the `mode` value parameter, not instruction_flags
  int bits;            // per-lane input bits
  uint32_t inst;       // instruction bits below 32 accepted alone in mode 0
  uint32_t flags;      // flags bits accepted alone in mode 0
};

// Generated from inventory/db/semantic_mapping.jsonl and inventory/db/entry_probe.jsonl.
static const struct entry entries[] = {
    {"rj_arith_v_cvt_off_f32_i4_w32", (entry_fn)rj_arith_v_cvt_off_f32_i4_w32, 32, NULL, 0, 4, 0x1c0u, 0x3780000u},
    {"rj_arith_v_cvt_off_f32_i4_w32_gfx12", (entry_fn)rj_arith_v_cvt_off_f32_i4_w32_gfx12, 32, NULL, 0, 4, 0x1c0u, 0x3780000u},
    {"rj_arith_v_cvt_i32_i16_w32", (entry_fn)rj_arith_v_cvt_i32_i16_w32, 32, NULL, 0, 16, 0x200u, 0x80000u},
    {"rj_arith_v_cvt_u32_u16_w32", (entry_fn)rj_arith_v_cvt_u32_u16_w32, 32, NULL, 0, 16, 0x200u, 0x80000u},
    {"rj_arith_v_cvt_i32_i16_w64", (entry_fn)rj_arith_v_cvt_i32_i16_w64, 64, NULL, 0, 16, 0x200u, 0x80000u},
    {"rj_arith_v_cvt_u32_u16_w64", (entry_fn)rj_arith_v_cvt_u32_u16_w64, 64, NULL, 0, 16, 0x200u, 0x80000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32_gfx1250, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32_gfx1250, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64_gfx1250, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64_gfx1250, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_off_f32_i4_w64", (entry_fn)rj_arith_v_cvt_off_f32_i4_w64, 64, NULL, 0, 4, 0x1c0u, 0x3780000u},
    {"rj_arith_v_cvt_off_f32_i4_w64_gfx12", (entry_fn)rj_arith_v_cvt_off_f32_i4_w64_gfx12, 64, NULL, 0, 4, 0x1c0u, 0x3780000u},
    {"rj_arith_v_cvt_f16_i16_w32", (entry_fn)rj_arith_v_cvt_f16_i16_w32, 32, "trapsts", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx12", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx12, 32, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx1250, 32, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32", (entry_fn)rj_arith_v_cvt_f16_u16_w32, 32, "trapsts", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx12", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx12, 32, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx1250, 32, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32", (entry_fn)rj_arith_v_cvt_i16_f16_w32, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx12", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx12, 32, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx1250, 32, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32", (entry_fn)rj_arith_v_cvt_u16_f16_w32, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx12", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx12, 32, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx1250, 32, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32", (entry_fn)rj_arith_v_cvt_f32_f16_w32, 32, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx942", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx942, 32, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx950", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx950, 32, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx12", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx12, 32, "excp_flag_user", 0, 16, 0x3c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx1250", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx1250, 32, "excp_flag_user", 0, 16, 0x3c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64", (entry_fn)rj_arith_v_cvt_f16_i16_w64, 64, "trapsts", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx12", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx12, 64, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx1250, 64, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64", (entry_fn)rj_arith_v_cvt_f16_u16_w64, 64, "trapsts", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx12", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx12, 64, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx1250, 64, "excp_flag_user", 0, 16, 0x13c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64", (entry_fn)rj_arith_v_cvt_i16_f16_w64, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx12", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx12, 64, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx1250, 64, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64", (entry_fn)rj_arith_v_cvt_u16_f16_w64, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx12", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx12, 64, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx1250, 64, "excp_flag_user", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64", (entry_fn)rj_arith_v_cvt_f32_f16_w64, 64, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx942", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx942, 64, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx950", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx950, 64, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx12", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx12, 64, "excp_flag_user", 0, 16, 0x3c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx1250", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx1250, 64, "excp_flag_user", 0, 16, 0x3c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_bf16_w32", (entry_fn)rj_arith_v_cvt_f32_bf16_w32, 32, NULL, 1, 16, 0x103ffu, 0x80000u},
    {"rj_arith_v_cvt_f32_bf16_w64", (entry_fn)rj_arith_v_cvt_f32_bf16_w64, 64, NULL, 1, 16, 0x103ffu, 0x80000u},
    {"rj_arith_v_cvt_f32_bf16_w32_gfx950", (entry_fn)rj_arith_v_cvt_f32_bf16_w32_gfx950, 32, NULL, 1, 16, 0x103ffu, 0x3f80000u},
    {"rj_arith_v_cvt_f32_bf16_w64_gfx950", (entry_fn)rj_arith_v_cvt_f32_bf16_w64_gfx950, 64, NULL, 1, 16, 0x103ffu, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx942", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx942, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx942", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx942, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx942", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx942, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx942", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx942, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx942", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx942, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx942", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx942, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx942", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx942, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx942", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx942, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx950", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx950, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx950", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx950, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx950", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx950, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx950", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx950, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx950", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx950, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx950", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx950, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx950", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx950, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx950", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx950, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx10", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx10, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx10", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx10, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx10", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx10, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx10", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx10, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx10", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx10, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx10", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx10, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx10", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx10, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx10", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx10, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx10", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx10, 32, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx10", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx10, 64, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32_gfx942", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32_gfx942, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64_gfx942", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64_gfx942, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32_gfx942", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32_gfx942, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64_gfx942", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64_gfx942, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32_gfx950", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32_gfx950, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64_gfx950", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64_gfx950, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32_gfx950", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32_gfx950, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64_gfx950", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64_gfx950, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32_gfx10", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32_gfx10, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64_gfx10", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64_gfx10, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32_gfx10", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32_gfx10, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64_gfx10", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64_gfx10, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_sat_pk4_i4_i8_w32", (entry_fn)rj_arith_v_sat_pk4_i4_i8_w32, 32, NULL, 1, 8, 0x1100u, 0x80000u},
    {"rj_arith_v_sat_pk4_u4_u8_w32", (entry_fn)rj_arith_v_sat_pk4_u4_u8_w32, 32, NULL, 1, 8, 0x1100u, 0x80000u},
    {"rj_arith_v_sat_pk4_i4_i8_w64", (entry_fn)rj_arith_v_sat_pk4_i4_i8_w64, 64, NULL, 1, 8, 0x1100u, 0x80000u},
    {"rj_arith_v_sat_pk4_u4_u8_w64", (entry_fn)rj_arith_v_sat_pk4_u4_u8_w64, 64, NULL, 1, 8, 0x1100u, 0x80000u},
    {"rj_arith_v_cvt_f16_i16_w32_gfx9", (entry_fn)rj_arith_v_cvt_f16_i16_w32_gfx9, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_i16_w64_gfx9", (entry_fn)rj_arith_v_cvt_f16_i16_w64_gfx9, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w32_gfx9", (entry_fn)rj_arith_v_cvt_f16_u16_w32_gfx9, 32, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_f16_u16_w64_gfx9", (entry_fn)rj_arith_v_cvt_f16_u16_w64_gfx9, 64, "trapsts", 0, 16, 0x113c0u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w32_gfx9", (entry_fn)rj_arith_v_cvt_i16_f16_w32_gfx9, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_i16_f16_w64_gfx9", (entry_fn)rj_arith_v_cvt_i16_f16_w64_gfx9, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w32_gfx9", (entry_fn)rj_arith_v_cvt_u16_f16_w32_gfx9, 32, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_u16_f16_w64_gfx9", (entry_fn)rj_arith_v_cvt_u16_f16_w64_gfx9, 64, "trapsts", 0, 16, 0x13c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w32_gfx9", (entry_fn)rj_arith_v_cvt_f32_f16_w32_gfx9, 32, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_f32_f16_w64_gfx9", (entry_fn)rj_arith_v_cvt_f32_f16_w64_gfx9, 64, "trapsts", 0, 16, 0x103c9u, 0x3f80000u},
    {"rj_arith_v_cvt_norm_i16_f16_w32_gfx9", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w32_gfx9, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_i16_f16_w64_gfx9", (entry_fn)rj_arith_v_cvt_norm_i16_f16_w64_gfx9, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w32_gfx9", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w32_gfx9, 32, NULL, 0, 16, 0x13c9u, 0x780000u},
    {"rj_arith_v_cvt_norm_u16_f16_w64_gfx9", (entry_fn)rj_arith_v_cvt_norm_u16_f16_w64_gfx9, 64, NULL, 0, 16, 0x13c9u, 0x780000u},
};

static uint32_t state = 1;
static uint32_t next32(void) {
  uint32_t hi = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  uint32_t lo = (state = (uint32_t)((uint64_t)state * 48271u % 2147483647u)) >> 15;
  return (hi << 16) ^ lo;
}

static void words(const char *name, const uint32_t *w, int lanes) {
  printf("\"%s\":[[", name);
  for (int i = 0; i < lanes; ++i) printf("\"0x%" PRIx32 "\"%s", w[i], i == lanes - 1 ? "" : ",");
  printf("]]");
}

enum { HIGH_A = 1u << 9, SDWA = 1u << 16 };
static const uint64_t ROUND_SHIFT = 24, FLUSH_IN = 1u << 20, FLUSH_OUT = 1u << 21;

static long index_ = 0;

// One call with pseudo-random pre-call D and status words, printed as a v1 record.
static void call(const struct entry *e, uint64_t flags, uint64_t inst, uint64_t exec,
                 const uint32_t *a) {
  const int lanes = e->wave;
  uint32_t d0[64], d[64];
  for (int i = 0; i < lanes; ++i) d0[i] = d[i] = next32();
  uint32_t status0 = next32(), status = status0;
  uint32_t *dp[1] = {d};
  const uint32_t *ap[1] = {a};
  int rc;
  if (lanes == 32)
    rc = e->status ? ((w32s_fn)e->fn)(flags, (uint32_t)exec, inst, dp, ap, &status)
                   : ((w32_fn)e->fn)(flags, (uint32_t)exec, inst, dp, ap);
  else
    rc = e->status ? ((w64s_fn)e->fn)(flags, exec, inst, dp, ap, &status)
                   : ((w64_fn)e->fn)(flags, exec, inst, dp, ap);
  printf("{\"v\":1,\"entry\":\"%s\",\"flags\":\"0x%" PRIx64 "\",", e->name, flags);
  if (!e->mode_param) printf("\"instruction_flags\":\"0x%" PRIx64 "\",", inst);
  printf("\"exec\":\"0x%" PRIx64 "\",\"in\":{", exec);
  if (e->mode_param) printf("\"mode\":\"0x%" PRIx64 "\",", inst);
  words("d", d0, lanes);
  printf(",");
  words("a", a, lanes);
  if (e->status) printf(",\"%s\":\"0x%" PRIx32 "\"", e->status, status0);
  printf("},\"out\":{\"rc\":%d", rc);
  if (rc == 0) {
    printf(",");
    words("d", d, lanes);
    if (e->status) printf(",\"%s\":\"0x%" PRIx32 "\"", e->status, status);
  }
  printf("},\"src\":{\"generator\":\"oracle/exhaustive/conversion_basic.c\",\"seed\":1,"
         "\"index\":%ld}}\n",
         index_++);
}

static void run(const struct entry *e) {
  static const uint64_t modes[] = {0, 1, 2, 3, 7};
  const int lanes = e->wave;
  const uint64_t full = lanes == 32 ? UINT32_MAX : UINT64_MAX;
  const uint32_t space = 1u << e->bits;
  const uint64_t fp_fields = (3ull << ROUND_SHIFT) | FLUSH_IN | FLUSH_OUT;
  // A 16-bit source sweeps the low half, then (when ALU_HIGH_A is accepted) the high half.
  const int halves = e->bits == 16 && (e->inst & HIGH_A) ? 2 : 1;
  const uint32_t random_inst = halves == 2 ? e->inst & ~(uint32_t)HIGH_A : e->inst;
  long calls = 0;
  for (int m = 0; m < 5; ++m) {
    for (int c = 0; c < 16; ++c) {
      const uint64_t fp = ((uint64_t)(c & 3) << ROUND_SHIFT) | (c & 4 ? FLUSH_IN : 0) |
                          (c & 8 ? FLUSH_OUT : 0);
      uint32_t forced = 0;
      if (fp & ~(uint64_t)e->flags) {
        if (!(e->inst & SDWA)) continue;
        forced = SDWA;
      }
      for (int h = 0; h < halves; ++h) {
        for (uint32_t base = 0; base < space; base += (uint32_t)lanes) {
          uint64_t inst = forced | (h ? HIGH_A : 0);
          for (int b = 0; b < 32; ++b)
            if ((random_inst >> b & 1) && next32() % 4 == 0) inst |= 1ull << b;
          uint64_t flags = modes[m] << 16 | fp;
          const uint64_t other = e->flags & ~fp_fields;
          for (int b = 0; b < 32; ++b)
            if ((other >> b & 1) && next32() % 2 == 0) flags |= 1ull << b;
          uint32_t a[64];
          for (int i = 0; i < lanes; ++i) {
            uint32_t v = (base + (uint32_t)i) % space, r = next32();
            if (e->bits == 16)
              a[i] = inst & HIGH_A ? (v << 16) | (r & 0xffff) : (r & 0xffff0000u) | v;
            else if (e->bits == 8)
              a[i] = v | ((v + 64) & 255) << 8 | ((v + 128) & 255) << 16 | ((v + 192) & 255) << 24;
            else
              a[i] = (r & ~15u) | v;
          }
          call(e, flags, inst, full, a);
          if (++calls % 8 == 0) {
            uint64_t exec = (uint64_t)next32() << 32 | next32();
            call(e, flags, inst, next32() % 16 == 0 ? 0 : exec & full, a);
          }
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  const char *which = argc > 1 ? argv[1] : "all";
  const int n = (int)(sizeof entries / sizeof entries[0]);
  int found = 0;
  for (int i = 0; i < n; ++i) {
    if (!strcmp(which, "list")) {
      puts(entries[i].name);
      found = 1;
    } else if (!strcmp(which, "all") || !strcmp(which, entries[i].name)) {
      run(&entries[i]);
      found = 1;
    }
  }
  if (!found) {
    fprintf(stderr, "conversion_basic: unknown entry '%s'\n", which);
    return 2;
  }
  return 0;
}
