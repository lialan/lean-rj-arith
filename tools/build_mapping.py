#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase 0 join: semantic mapping, primitives, gaps, qualification and gfx1250 coverage.

Reads the per-method tables in inventory/db (M1 entry_points, M4 impl, M5 functions/closure,
M5b dynamic_closure, M7 gfx1250_instructions, M8 entry_modes/entry_probe, discrepancies/*),
the optional V1 manifest (inventory/upstream_vectors.manifest.json) and upstream text (header
contracts and COVERAGE.md under $RJ/lib/arith), and writes
  inventory/db/semantic_mapping.jsonl  one record per M1 declaration (SPEC 7.2 schema)
  inventory/db/primitives.jsonl        semantic primitive groups -> M5 functions -> entries
  inventory/db/gaps.jsonl              SPEC 10 gaps G1-G6, generated (entry, mode) gap rows and
                                       modelable libm notes
  inventory/db/gfx1250_coverage.jsonl  final gfx1250 classification per M7 instruction
  inventory/views/{public_api,semantic_mapping,gfx1250_instruction_mapping,discrepancies}.csv
  inventory/views/primitive_graph.dot
Derived values come from the tables or cited upstream text; anything else is "unknown".

Per-entry record (semantic_mapping.jsonl), beyond the M1/M4 fields copied verbatim (signature
params are [type, name]; roles are in operands). Fields with no content (per-mode host_fp_ops,
libm, gaps, primitives, data_dependent_rc) are omitted, so absence means none:
  architectures   the arch suffix, plus "gfx1250" when M7 lists the entry in some instruction's
                  rj_wave32_reachable. Only the gfx1250 VM bindings were joined, so the list is a
                  lower bound; an unsuffixed entry no gfx1250 instruction reaches is ["unknown"].
  gfx1250_instructions  M7 instructions whose rj_wave32_reachable contains the entry.
  modes[m]        the semantic modes 0, 1, 2, 3, 7: support (entry_probe.mode_support), any_success
                  (some M8 input set returns rc 0), data_dependent_rc, qualification (below);
                  for modes with any_success the M5b host FP ops (from the M5 fp_ops of the
                  executed functions), primitives when they differ from primitives.dynamic; libm
                  calls (reference build; each name classified "gap:<id>" or "modelable") and gap
                  ids. Mode 7 adds compat: probe (label of entry_probe.mode7_matches: [] ->
                  dedicated; contains 2 -> strict; else contains 3 -> strict+status; [1] ->
                  best-effort; else contains 0 -> loose), matches (numeric_matches only where they
                  differ), static (M4 compat_resolution as a label) and consistent (the static mode
                  is in the match set; "unknown" without an M4 value). The reserved modes 4..6
                  are summarized in reserved_modes (support, tier, evidence line).
  operands        inputs/outputs by M1 role with M8 extents: read_extent(_elems) of mode 0 (plus
                  the mode-7 value where it differs), write_extent (or write_extent_by_mode where
                  successful modes differ), output_read/value_extent, reads_output(_by_mode).
  closure         static (M5): size, host_fp, fp_ops, libm, libm_shipped, external class counts,
                  status "closed" unless an external is unresolved, unattached_functions;
                  dynamic_size (M5b) per semantic mode.
  primitives      static: primitive ids of the static closure's functions; dynamic: union over
                  the modes with any_success of the executed functions' primitives.
  gaps            gap ids over all modes (per-mode ids are in modes[m].gaps).
  qualification_text  the entry-level text tier (rule 3 below) with its evidence clauses
                  ({at file:line, quote sentence, match kind}) or the ambiguous candidates.
  lean            mirror RjArith.Api.<Family>.<entry> (Family = M1 header family in CamelCase).
                  The kernel follows public forwards (forwards_to.kind "public") to the final
                  entry (kernel_source when it differs); its identifier is that entry's forwarding
                  target (explicit-template or internal name, last :: component) or, for inline
                  bodies, the entry name without rj_arith_ and the wave suffix. Namespace:
                  RjArith.Int when the final entry is defined in a file of primitive integer-ops,
                  RjArith.Lane for lane-permutation-exec, else RjArith.Amdgpu.<Family>. kernel =
                  <ns>.<lowerCamel(id)>, module = <ns>.<UpperCamel(id)> (BITOP3:
                  RjArith.Int.bitop3 in RjArith.Int.Bitop3); when the same identifier comes from
                  several defining files in one namespace (e.g. many files define `run`), the file
                  stem is inserted: <ns>.<FileStem>.<id> in module <ns>.<FileStem>. strategy names
                  the forwarding shape. status: "translated" when RjArith/Api/*.lean defines a def
                  of that entry name (mirror_existing is then its declared name, which may differ
                  from the planned mirror), with " (<first word of a notTranslated detail>
                  pending)" when its body throws notTranslated; else "not-started".
  verification    upstream_vectors: per-entry record count from the V1 manifest (a
                  records_by_entry map at top level or under "entries"; entries missing from the
                  map count 0); without such a map, 0 for entries the manifest lists as not
                  exercised and "pending" otherwise (also when the manifest is absent).
                  differential "planned"; proofs [].
                  exhaustive_candidate: 0 < per-lane input bits <= 24, where bits = sum over input
                  operands of the element width of the mnemonic's source type (the last type token
                  of the mnemonic; f16/bf16/i16/u16/b16 16, fp8/bf8/i8/u8/e8m0 8, fp6/bf6 6, fp4 4,
                  f32/b32/xf32 32, f64/b64 64), doubled for v_pk_* packed operands. Input operands:
                  vgpr_in params and value scalars (a, b, c, literal, lo, hi); 1 bit for the
                  per-lane booleans condition/input_scc/input_carry; the C width for any other
                  scalar_in except the control words (controls, mode); a const pointer input or a
                  mnemonic without a type token makes the bit count "unknown" (not a candidate).
                  instruction_flags/control words are excluded (they are enumerated separately).
                  exhaustive_bits and exhaustive_rule record the computation.

Qualification tier per (entry, mode), first rule that applies. Evidence is a list of
{at, quote}; for text tiers it is the string "qualification_text", pointing at the entry-level
evidence.
  1. rejected       no M8 input set returns rc 0 in that mode (modes 4..6 always); a
                    data-dependent rc (some sets rejected) is noted, not rejected.
  2. loose          mode 0 (rj_arith_common.h: "Mode 0 is loose."); mode 1 when modes 2 and 3
                    both have no successful input set (best-effort "permits loose fallback";
                    an interpretation added here, recorded in the rule field); mode 7 when its
                    probe match set is non-empty and contains only 0 and (if mode 1 is loose by
                    this rule) 1.
  3. text tier      the entry's header contract and COVERAGE.md are split into sentences
                    (contract blocks are found by matching M1's contract text in the header;
                    COVERAGE.md headings and tables are skipped) and the sentences into clauses at
                    ";" and at ", while"/", plus"/", whereas". A clause's tier:
                    isa-identity ("ISA identity", "share(s) RDNA 3's", "equivalence (is) assumed",
                    "assume(s/d) X match/equal", "assumed (to be) equal", "assume(s) gfx...");
                    inherited-model ("inherit*" followed within five words by model, arithmetic,
                    behavior, software, emulator, numerics or rules; "unqualified";
                    "without/no/not (a) (new) (empirical) (hardware) qualification";
                    "software-model reuse"; "not (x) qualified"; "not/n't inherit" does not count);
                    hw-captured ("captur*" not followed by "before", "calibrat*", MI300X, MI350X,
                    "RX 5700", "RX 6800", "hardware" followed by captur/calibrat/probe/sweep/
                    witness/qualif/rules/results/table/bit, "match(es) (the) hardware", "against
                    (physical) hardware"; ignored when the clause contains a negation or an
                    inheritance word: not, no, without, pending, until, never, nor, uncaptured,
                    uncalibrated, unqualified, inherit*, n't).
                    Within a clause isa-identity or inherited-model take precedence over
                    hw-captured (they qualify the capture claim); isa-identity together with
                    inherited-model makes the clause ambiguous.
                    A contract clause applies when it names the entry's architecture as a subject
                    or names no architecture at all. A COVERAGE.md clause applies when it names the
                    entry (an rj_arith_ name, or a suffixed v_/s_ entry stem, with {a,b}
                    alternatives; wave suffix ignored), or names the entry's architecture as a
                    subject together with its mnemonic (V_/S_ names with "/"-alternatives, braces
                    and `_*` prefixes; "FP16/FP32/FP64/F16/F32/F64/BF16 OP/OP" spellings) or,
                    only in clauses that name no mnemonic at all, a word of its M1 family.
                    Architecture mentions: suffix aliases (gfx950: MI350X, CDNA4, CDNA3/4;
                    gfx942: MI300X, CDNA3; gfx1250: CDNA5; gfx12: RDNA4, gfx1200, gfx1201; gfx1150:
                    gfx1151, RDNA3.5; gfx1010: RDNA1, RX 5700; gfx1030: RDNA2, RX 6800; gfx10:
                    RDNA1/2; gfx908: CDNA1; gfx90a: CDNA2; gfx9: CDNA1/2; unsuffixed: "unsuffixed",
                    "without _gfx12", RDNA3, gfx1100, gfx11). A mention is a reference, not a
                    subject, when followed by "'s", when it sits in "the ... <arch> ... model", or
                    when one of with/against/than/from/to/of/as/like/match*/follow*/inherit*/
                    share*/reus*/retain* precedes it within two words (after an optional "the").
                    All applicable clauses must agree; otherwise (or with an ambiguous clause)
                    the tier is "unknown" and the candidates are listed in
                    qualification_text.ambiguous. The text tier is not mode-specific: it is
                    applied to every mode that rules 1-2 leave open. No applicable clause:
                    "unknown". Contract blocks cover groups of declarations, so a clause naming
                    the architecture may describe a sibling form; the match kind
                    (contract:arch, contract:block, coverage:entry, coverage:mnemonic+arch,
                    coverage:family+arch) records how each clause was attached.

Primitives: each M5 function is attached to the first group whose path pattern matches its
defined_file (PRIMITIVES below: the 23 survey groups plus validation-dispatch, fp-arithmetic,
host-libm-math and dual-issue, which the file layout needs); unmatched functions are
unattached. primitive_graph.dot has an edge P -> Q weighted by the number of call/reference
edges from functions of P to functions of Q.

Gaps: G1-G6 are parsed from docs/SPEC.md section 10 (with the section 11 decision 3 applied to
G1/G3). Generated rows: every (entry, mode) whose M5b libm_called (reference build) contains
tanhf (G1), exp2/log2 (G2) or exp2f/log2f (G3), and every (entry, mode) with NaN-only output
differences between the instrumented and reference builds (G4; the M5b m8_outputs:nan_only
evidence). The NaN triples are recomputed from the M5b raw traces (--dyn-raw, default
build/oracle/dyn_raw) with dynamic_closure.m8_mismatches and must reproduce the counts in the
M5b row; without the traces the G4 rows of the existing gaps.jsonl are reused under the same
check. Correctly rounded libm calls (fma, fmaf, sqrt, frexp, ldexp, ldexpf, nextafter, fmod) give
one "modelable" note row per function, not gaps.

gfx1250 classification (gfx1250_coverage.jsonl): class_final carries non-arith, vm-arith and
unclassified from M7 class_static. For rj-arith instructions, entries = rj_wave32_reachable:
rj-arith/host-dependent if one of them has a G1-G4 row in mode 7, else rj-arith/exact if one
of them has mode_support[2] == "ok" and the VM does not refuse strict
(refuses_bit_exact_strict false), else rj-arith/compat-only. Flags: shared (an entry without
the _gfx1250 suffix), vm_partial (a vm_partial_aspect other than operand-decoding).

Usage: build_mapping.py [--db DIR] [--dyn-raw DIR] [--manifest PATH]
Environment: RJ (emulation/rocjitsu of the pinned checkout).
"""
import argparse
import collections
import csv
import fnmatch
import itertools
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARITH_REL = 'emulation/rocjitsu/lib/arith'
MODES = range(8)
SEM_MODES = (0, 1, 2, 3, 7)
RESERVED = (4, 5, 6)
EXPLICIT = (0, 1, 2, 3)
NONCR_GAP = {'tanhf': 'G1', 'exp2': 'G2', 'log2': 'G2', 'exp2f': 'G3', 'log2f': 'G3'}
MODELABLE = ('fma', 'fmaf', 'sqrt', 'frexp', 'ldexp', 'ldexpf', 'nextafter', 'fmod')
M4_MODE = {'RJ_ARITH_SEMANTICS_LOOSE': 0, 'RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT': 1,
           'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT': 2,
           'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS': 3}
MODE_LABEL = {0: 'loose', 1: 'best-effort', 2: 'strict', 3: 'strict+status'}
TIERS = ('hw-captured', 'inherited-model', 'isa-identity', 'loose', 'rejected', 'unknown')

# (id, name, description, defined_file patterns relative to lib/arith/). First match wins.
PRIMITIVES = [
    ('validation-dispatch', 'Validation and dispatch',
     'Semantics and control validation (resolve_compatibility, validate_semantics, validate), '
     'CPU-level dispatch and guest MODE decoding.',
     ['src/common/validation.h', 'src/common/cpu_limit.cpp', 'src/common/wave_alignment.h',
      'src/common/internal.h', 'src/common/isa.h', 'src/common/simd.h', 'src/common/compiler.h',
      'src/scalar/guest_mode.cpp', 'src/scalar/gfx1150_policy.h']),
    ('bit-layer', 'Bit layer', 'Raw-word helpers: bit casts, bit scans, 128-bit integers.',
     ['src/common/bits.h', 'src/common/uint128.h']),
    ('decode', 'Format decode and widening',
     'IEEE, BF16, FP8/BF8, FP6/BF6, FP4 and E8M0 decode, classification, format traits and '
     '(scaled) widening conversions.',
     ['src/common/float_encoding.h', 'src/common/float_formats.h', 'src/common/half_conversion.h',
      'src/conversion/model/fp_format.h', 'src/conversion/model/denormal.h',
      'src/conversion/model/input_denormal.h', 'src/mfma/fp8_formats.h', 'src/mfma/mixed_formats.h',
      'src/conversion/fp8_conversion.cpp', 'src/conversion/scaled_widen*',
      'src/conversion/wide_scaled_widen.cpp']),
    ('parametric-rounding', 'Parametric rounding',
     'Rounding of exact values to a destination format under guest rounding, tininess and flush '
     'parameters: the conversion model, FP16/32/64/integer/normalized/packed conversions.',
     ['src/conversion/model/conversion.h', 'src/conversion/model/round_increment.h',
      'src/conversion/float_conversion.h', 'src/conversion/float16_conversion*',
      'src/conversion/conversion16.cpp', 'src/conversion/conversion32.cpp',
      'src/conversion/conversion64.cpp', 'src/conversion/byte_conversion.cpp',
      'src/conversion/normalized.cpp', 'src/conversion/integer_conversion.cpp',
      'src/conversion/older_cdna.cpp', 'src/conversion/pack.cpp',
      'src/conversion/packed_conversion.cpp', 'src/conversion/nibble_pack.cpp',
      'src/common/packed16.h', 'src/scalar/scalar_convert.cpp', 'src/scalar/scalar_pack.cpp']),
    ('stochastic-narrowing', 'Stochastic and low-precision narrowing',
     'Narrowing to FP8/BF8/FP6/BF6/FP4 with nearest or stochastic rounding, including scaled forms.',
     ['src/conversion/fp8_narrow*', 'src/conversion/finite_narrow.h',
      'src/conversion/scaled_narrow*', 'src/conversion/wide_scaled_narrow.cpp']),
    ('exact-fma', 'Exact FMA',
     'Integer fused multiply-add cores (FP32/FP16/mixed) with round-to-odd FP64 intermediates.',
     ['src/fp/fma_integer.h', 'src/fp/fma_scalar.h', 'src/fp/fma.cpp', 'src/fp/half_fma_scalar.h',
      'src/fp/half_fma.cpp', 'src/fp/mixed_fma*', 'src/fp/packed_fma.cpp',
      'src/fp/scalar_repair.cpp', 'src/scalar/scalar_fma.cpp']),
    ('fp-arithmetic', 'Ordinary FP arithmetic',
     'FP16/FP32/BF16 ADD/SUB/MUL/MAD/LDEXP/FREXP adapters over the exact cores and host loose '
     'paths (added: the entry translation units of these operations).',
     ['src/fp/binary.cpp', 'src/fp/binary_impl.h', 'src/fp/half_binary.cpp', 'src/fp/half_mad.cpp',
      'src/fp/separately_rounded_mad.cpp', 'src/fp/mixed_mad.cpp', 'src/fp/legacy_mul.cpp',
      'src/fp/ldexp.cpp', 'src/fp/frexp_exp.cpp', 'src/fp/half_exponent.cpp',
      'src/fp/packed_f32.cpp', 'src/fp/packed_bf16.cpp', 'src/fp/mixed_bf16.cpp',
      'src/fp/gfx1150_fp32.cpp', 'src/fp/gfx908_fp32.cpp', 'src/scalar/scalar_fp.cpp']),
    ('fp64-rounding', 'FP64 rounding', 'FP64 arithmetic and rounding helpers.',
     ['src/fp/fp64*', 'src/fp/packed_f64_gfx1251.cpp']),
    ('integral-rounding', 'Integral rounding',
     'TRUNC/CEIL/FLOOR/RNDNE, FRACT and mantissa extraction helpers.',
     ['src/common/round_integral.h', 'src/scalar/scalar_round.cpp', 'src/math/fract.h',
      'src/math/frexp_mant.h']),
    ('round-to-odd', 'Round to odd', 'Round-to-odd FP64 intermediates and their narrowing.',
     ['src/graphics/rounding.h']),
    ('status-classification', 'Status classification',
     'FP exception cause classification for TRAPSTS/EXCP_FLAG_USER.',
     ['src/fp/compatibility_*_status.h', 'src/fp/gfx10_half_status.h',
      'src/fp/gfx942_half_status.h', 'src/fp/mul_exceptions.h', 'src/fp/rounding_status.h',
      'src/scalar/fp_status.h', 'src/math/trig_exceptions.h', 'src/compare/signaling_clamp.h']),
    ('source-modifiers', 'Source modifiers',
     'ABS/NEG, half and packed selectors, lane/byte selection of sources.',
     ['src/conversion/model/source_modifier.h', 'src/conversion/model/lane_select.h',
      'src/common/packed_alu.h', 'src/dot/operand_halves.h', 'src/wmma/flags.h']),
    ('output-modifiers', 'Output modifiers',
     'OMOD/CLAMP, guest denormal output rules, SDWA output passes.',
     ['src/common/alu.h', 'src/conversion/model/output_modifier.h', 'src/fp/float_output.h',
      'src/common/sdwa_output.h', 'src/common/sdwa_dispatch.*']),
    ('nan-policy', 'NaN policy', 'NaN priority and repair rules of matrix and dot paths.',
     ['src/mfma/nan_fma.h', 'src/dot/scalar_repair.cpp']),
    ('selection', 'Selection', 'MIN/MAX/MIN3/MAX3/MED3/MINIMUM/MAXIMUM selection rules.',
     ['src/fp/minmax*', 'src/fp/half_minmax.cpp', 'src/fp/selection_bits.h']),
    ('compare-predicates', 'Compare predicates',
     'Integer and FP compare/class predicates and CMPX masks.',
     ['src/compare/*', 'src/scalar/scalar_compare.cpp']),
    ('fixed-point-transcendental', 'Fixed-point transcendental models',
     'Integer models of RCP/RSQ/SQRT/EXP/LOG/SIN/COS (capture-fitted tables) and the unary math '
     'translation units.',
     ['src/math/*_model.h', 'src/math/unary_exact.h', 'src/math/unary_f64_exact.h',
      'src/math/half_unary_exact.h', 'src/math/trig_coefficients.h', 'src/math/unary.cpp',
      'src/math/half_unary.cpp', 'src/math/half_trig.cpp', 'src/math/trig.cpp',
      'src/math/rcp_iflag.cpp', 'src/math/cdna_unary.cpp', 'src/math/cdna_half.cpp',
      'src/scalar/pseudo_scalar.cpp']),
    ('two-over-pi-table', '2/pi table', 'TRIG_PREOP 2/pi chunk table.',
     ['src/math/trig_preop.cpp', 'src/math/cdna_trig_preop.cpp']),
    ('division-helpers', 'Division helpers', 'DIV_SCALE, DIV_FMAS and DIV_FIXUP.',
     ['src/fp/div_*']),
    ('aligned-dot-accumulation', 'Aligned dot accumulation',
     'Fixed-point aligned dot products (gfx11/gfx12 DOT and WMMA models, exact gfx950 mixed MFMA).',
     ['src/dot/dot.h', 'src/dot/gfx11_dot2.h', 'src/dot/half_dot.cpp', 'src/dot/fp8_dot.cpp',
      'src/dot/dot.cpp', 'src/dot/cdna_dot.cpp', 'src/mfma/mixed_exact.h',
      'src/wmma/swmmac_exact*']),
    ('integer-ops', 'Integer operations',
     'Integer/bitwise ALU kernels: carry, shifts, bitfields, counts, BITOP3, SAD, MAD, integer '
     'DOT/MFMA/WMMA.',
     ['src/integer/*', 'src/scalar/scalar_integer.cpp', 'src/scalar/scalar_boolean.cpp',
      'src/scalar/scalar_count.cpp', 'src/scalar/scalar_field.cpp', 'src/scalar/scalar_shift.cpp',
      'src/mfma/integer.h', 'src/mfma/matrix_i8.cpp', 'src/mfma/sparse_matrix_i8.cpp',
      'src/mfma/sparse_integer.h', 'src/mfma/gfx1250_integer_dispatch.h',
      'src/dot/integer_dot.cpp', 'src/wmma/swmmac_integer*']),
    ('ordered-fma-chain', 'Ordered FMA chain',
     'Sequential FP accumulation of matrix products (MFMA/SMFMAC/WMMA/SWMMAC reductions).',
     ['src/mfma/reduction.h', 'src/mfma/mixed.h', 'src/mfma/f32_model.h', 'src/mfma/backends.h',
      'src/mfma/mfma_*.cpp', 'src/mfma/smfmac_float.cpp', 'src/mfma/sparse_float.h',
      'src/mfma/gfx942_exact.*', 'src/common/dense_f64*', 'src/wmma/gfx1250_*.h',
      'src/wmma/wmma*.cpp', 'src/wmma/swmmac*.cpp', 'src/wmma/swmmac_float*']),
    ('matrix-layouts', 'Matrix layouts', 'MFMA/WMMA operand and sparse-index lane layouts.',
     ['src/mfma/layout.h', 'src/mfma/sparse_layout.h', 'src/wmma/layout.h',
      'src/wmma/sparse_layout.h', 'include/rj_arith/detail/rj_arith_mfma.h']),
    ('lane-permutation-exec', 'Lane permutation and EXEC',
     'DPP8/DPP16 routing, permlane, swizzle, DS permute, moves, CNDMASK, EXEC masks.',
     ['src/register/*', 'src/common/exec_mask.h', 'src/scalar/scalar_exec.cpp',
      'src/scalar/scalar_move.cpp', 'src/scalar/scalar_relative_move.cpp']),
    ('graphics-fixed-point', 'Graphics fixed point',
     'Interpolation, cube map, image LOD, BVH and MULLIT arithmetic.', ['src/graphics/*']),
    ('host-libm-math', 'Host C-math calls',
     'libm-backed semantics: typed C-math wrappers, loose FP32 unary math (exp2f/log2f), gfx1250 '
     'TANH (tanhf) (added: these files are where host libm is the semantics).',
     ['src/common/math.h', 'src/math/unary_impl.h', 'src/math/tanh_gfx1250.cpp',
      'src/math/bf16_gfx1250.cpp']),
    ('dual-issue', 'Dual issue (VOPD)',
     'VOPD slot adapters over ordinary entry points (added: the dual/ translation units).',
     ['src/dual/*']),
]

ARCH_ALIASES = {
    'gfx1250': [r'gfx1250', r'CDNA5'],
    'gfx950': [r'gfx950', r'MI350X', r'CDNA4', r'CDNA3/4'],
    'gfx942': [r'gfx942', r'MI300X', r'CDNA3(?!/4)'],
    'gfx12': [r'gfx12(?![0-9])', r'RDNA ?4', r'gfx120[01]'],
    'gfx1150': [r'gfx115[01]', r'RDNA ?3\.5'],
    'gfx1010': [r'gfx1010', r'RDNA ?1(?!/)', r'RX 5700'],
    'gfx1030': [r'gfx1030', r'RDNA ?2', r'RX 6800'],
    'gfx10': [r'gfx10(?![0-9])', r'RDNA ?1/2'],
    'gfx908': [r'gfx908', r'CDNA1(?!/)'],
    'gfx90a': [r'gfx90a', r'CDNA2'],
    'gfx9': [r'gfx9(?![0-9a-z])', r'CDNA1/2'],
    None: [r'[Uu]nsuffixed', r'without _gfx12', r'RDNA ?3(?![.0-9])', r'gfx1100', r'gfx11(?![0-9])'],
}
ARCH_RE = {k: re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(v) + r')', re.I if k is None else 0)
           for k, v in ARCH_ALIASES.items()}
ANY_ARCH = re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(p for v in ARCH_ALIASES.values() for p in v)
                      + r')')
REF_BEFORE = re.compile(
    r"\b(?:with|against|than|from|to|of|as|like|match\w*|follow\w*|inherit\w*|share\w*|reus\w*|"
    r"retain\w*)\s+(?:the\s+)?(?:[\w/.`'-]+\s+){0,2}$", re.I)
MODEL_AFTER = re.compile(r'^[\w/.`)(-]*(?:\s+[\w/.`-]+){0,3}\s+models?\b')
HW = re.compile(r'\b(?:captur\w*(?!\s+before)|calibrat\w*|MI300X|MI350X|RX 5700|RX 6800)|'
                r'\bhardware(?=[- ](?:captur|calibrat|probe|sweep|witness|qualif|rules|results|'
                r'table|bit))|\b(?:match\w*|against)\s+(?:the\s+)?(?:physical\s+)?hardware\b', re.I)
NEG = re.compile(r"\b(?:not|no|without|pending|until|never|nor|uncaptured|uncalibrated|"
                 r"unqualified|inherit\w*)\b|n't\b", re.I)
INH = re.compile(r"\binherit\w*\s+(?:[\w/'.-]+\s+){0,4}?(?:models?|arithmetic|behaviou?r|software|"
                 r"emulator|numerics?|rules)\b(?!-)|"
                 r'\bunqualified\b|\b(?:without|no|not)\s+(?:a\s+)?(?:new\s+)?'
                 r'(?:empirical\s+)?(?:hardware\s+)?qualification\b|\bsoftware-model reuse\b|'
                 r'\bnot\s+(?:\w+\s+)?qualified\b', re.I)
INH_NEG = re.compile(r"(?:\bnot|n't)\s+$", re.I)
ISA = re.compile(r"\bISA identity\b|\bshares?\s+RDNA ?3's|\bequivalence (?:is )?assum\w*|"
                 r"\bassum(?:e|es|ed|ing)\s+(?:that\s+)?\S+\s+(?:match\w*|equal\w*)|"
                 r"\bassumed\s+(?:to\s+be\s+)?equal\b|\bassum\w*\s+gfx\w+", re.I)
FAMILY_WORDS = {
    'compare': r'\b(?:comparisons?|CMPX?|predicates?)\b',
    'conversion': r'\b(?:conversions?|narrowing|widening|CVT\w*|PACK\w*|packing)\b',
    'math': r'\b(?:math|transcendentals?|SFU|TRANS)\b',
    'fp': r'\b(?:FP(?:16|32|64)?|half|floating(?:[- ]point)?|packed|binary)\s+(?:[\w/]+\s+){0,3}'
          r'arithmetic\b|\bselection\b|\bdivision\b|\bMIN/MAX\b|\bFMA\b|\bMAD\b',
    'mfma': r'\b(?:MFMA|SMFMAC|matrix)\b',
    'wmma': r'\b(?:WMMA|SWMMAC|matrix)\b',
    'dot': r'\b(?:DOT\w*|dots|dot products?)\b',
    'integer': r'\binteger (?:arithmetic|operations?|dot|forms?|matrix|instructions?)\b',
    'scalar': r'\b(?:SALU|scalar (?:floating point|FP|arithmetic|comparisons?|operations?|forms?|'
              r'math))\b',
    'dual': r'\b(?:VOPD|dual)\b',
    'graphics': r'\b(?:interpolation|VINTERP|VINTRP|INTERP\w*)\b',
    'register': r'\b(?:register-routing|permlane\w*|swizzle|permutations?)\b',
}
FAMILY_RE = {k: re.compile(v, re.I if k not in ('fp',) else 0) for k, v in FAMILY_WORDS.items()}
ENTRY_TOKEN = re.compile(r'`((?:rj_arith_)?[vs]_[a-z0-9_{},]+)`')
UPPER_MNEMONIC = re.compile(r'(?<![A-Za-z0-9_])((?:[VS]_)?[A-Z][A-Z0-9{},]*(?:_[A-Z0-9{},]+)+'
                            r'(?:/[A-Z0-9_{},]+)*)')
SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z`(_\-])')
NO_SPLIT_BEFORE = re.compile(r'(?:\be\.g|\bi\.e|\bvs|\bcf)\.$')
CLAUSE_SPLIT = re.compile(r';\s*|,\s+(?=(?:while|plus|whereas)\b)')
TYPE_WIDTH = {'bf16': 16, 'fp8': 8, 'bf8': 8, 'fp6': 6, 'bf6': 6, 'fp4': 4, 'e8m0': 8,
              'xf32': 32, 'tf32': 32, 'i4': 4, 'u4': 4, 'iu8': 8, 'iu4': 4}
TYPE_TOKEN = re.compile(r'^(?:[fiub](?:8|16|32|64)|bf16|fp8|bf8|fp6|bf6|fp4|e8m0|xf32|tf32|iu8|'
                        r'iu4|i4|u4)$')
VALUE_SCALARS = {'a', 'b', 'c', 'literal', 'lo', 'hi'}
BOOL_SCALARS = {'condition', 'input_scc', 'input_carry'}
CONTROL_SCALARS = {'controls', 'mode'}
C_WIDTH = {'uint8_t': 8, 'uint16_t': 16, 'uint32_t': 32, 'uint64_t': 64, 'int32_t': 32}
FAMILY_CAMEL = {'fp': 'Fp', 'mfma': 'Mfma', 'wmma': 'Wmma', 'image_footprint': 'ImageFootprint'}


def path(*parts):
    return os.path.join(ROOT, *parts)


def jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def dump_jsonl(p, rows):
    with open(p, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')


def camel(s, upper):
    parts = [p for p in re.split(r'[^A-Za-z0-9]+', s) if p]
    out = ''.join(p[:1].upper() + p[1:] for p in parts)
    return out if upper else out[:1].lower() + out[1:]


def family_camel(f):
    return FAMILY_CAMEL.get(f, camel(f, True))


# ---------------------------------------------------------------- loading
class Db:
    def __init__(self, db, manifest_path):
        self.dir = db
        self.lock = json.load(open(os.path.join(os.path.dirname(db), 'upstream.lock.json')))
        self.commit = self.lock['rocm_systems']['commit']
        self.entries = jsonl(os.path.join(db, 'entry_points.jsonl'))
        self.order = [r['entry'] for r in self.entries]
        self.ep = {r['entry']: r for r in self.entries}
        self.impl = {r['entry']: r for r in jsonl(os.path.join(db, 'impl.jsonl'))}
        self.functions = jsonl(os.path.join(db, 'functions.jsonl'))
        self.closure = {r['entry']: r for r in jsonl(os.path.join(db, 'closure.jsonl'))}
        self.modes, self.modes_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'entry_modes.jsonl')), 1):
            self.modes[(r['entry'], r['mode'])] = r
            self.modes_line[(r['entry'], r['mode'])] = i
        self.probe, self.probe_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'entry_probe.jsonl')), 1):
            self.probe[r['entry']] = r
            self.probe_line[r['entry']] = i
        self.dyn, self.dyn_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'dynamic_closure.jsonl')), 1):
            self.dyn[(r['entry'], r['mode'])] = r
            self.dyn_line[(r['entry'], r['mode'])] = i
        self.gfx = jsonl(os.path.join(db, 'gfx1250_instructions.jsonl'))
        self.disc = {}
        ddir = os.path.join(db, 'discrepancies')
        for name in sorted(os.listdir(ddir)):
            if name.endswith('.jsonl'):
                self.disc[name[:-len('.jsonl')]] = jsonl(os.path.join(ddir, name))
        self.manifest = None
        if manifest_path and os.path.exists(manifest_path):
            self.manifest = json.load(open(manifest_path))


# ---------------------------------------------------------------- primitives
def attach_primitives(functions):
    """M5 function id -> primitive id (or None)."""
    out = []
    for f in functions:
        rel = (f['defined_file'] or '').replace('lib/arith/', '', 1)
        pid = None
        for p, _, _, pats in PRIMITIVES:
            if any(fnmatch.fnmatchcase(rel, pat) for pat in pats):
                pid = p
                break
        out.append(pid)
    return out


# ---------------------------------------------------------------- upstream text
def split_sentences(text):
    """[(start, sentence)] with offsets into text."""
    out, start = [], 0
    for m in SENTENCE_END.finditer(text):
        if NO_SPLIT_BEFORE.search(text[:m.start()]):
            continue
        out.append((start, text[start:m.start()]))
        start = m.end()
    if text[start:].strip():
        out.append((start, text[start:]))
    return out


def split_clauses(sentence):
    return [c for c in CLAUSE_SPLIT.split(sentence) if c.strip()]


class Passage:
    """A run of source lines joined with single spaces; offset -> line number."""

    def __init__(self, at_file, first_line, pieces):
        self.at_file = at_file
        self.text, self.starts = '', []
        for i, p in enumerate(pieces):
            if self.text:
                self.text += ' '
            self.starts.append((len(self.text), first_line + i))
            self.text += p

    def line_of(self, offset):
        line = self.starts[0][1]
        for off, ln in self.starts:
            if off <= offset:
                line = ln
        return line

    def sentences(self):
        for off, s in split_sentences(self.text):
            # skip leading whitespace so the cited line is the sentence's first word
            lead = len(s) - len(s.lstrip())
            yield f'{self.at_file}:{self.line_of(off + lead)}', s.strip()


def header_blocks(rj):
    """header name -> [(first line, last line, joined text (M1 style))]."""
    out = {}
    hdir = os.path.join(rj, 'lib/arith/include/rj_arith/detail')
    for name in sorted(os.listdir(hdir)):
        if not name.endswith('.h'):
            continue
        lines = open(os.path.join(hdir, name)).read().splitlines()
        blocks, i = [], 0
        while i < len(lines):
            if lines[i].strip().startswith('//'):
                j = i
                while j < len(lines) and lines[j].strip().startswith('//'):
                    j += 1
                pieces = [ln.strip()[2:].strip() for ln in lines[i:j]]
                blocks.append((i + 1, j, pieces))
                i = j
            else:
                i += 1
        out[name] = blocks
    return out


def coverage_passages(rj):
    lines = open(os.path.join(rj, 'lib/arith/COVERAGE.md')).read().splitlines()
    at = f'{ARITH_REL}/COVERAGE.md'
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith(('#', '|')):
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(('#', '|')):
            j += 1
        out.append(Passage(at, i + 1, [ln.strip() for ln in lines[i:j]]))
        i = j
    return out


def expand_braces(token):
    parts = re.split(r'(\{[^{}]*\})', token)
    choices = [p[1:-1].split(',') if p.startswith('{') else [p] for p in parts]
    return [''.join(c) for c in itertools.product(*choices)]


def arch_mentions(text, suffix):
    """(the entry's architecture is named as a subject, some architecture is named at all)."""
    any_arch = bool(ANY_ARCH.search(text)) or bool(ARCH_RE[None].search(text))
    for m in ARCH_RE[suffix].finditer(text):
        before, after = text[:m.start()], text[m.end():]
        if after.startswith("'s") or REF_BEFORE.search(before):
            continue
        if re.search(r'\bthe\s+(?:[\w/.`-]+\s+){0,2}$', before) and MODEL_AFTER.match(after):
            continue
        return True, True
    return False, any_arch


def clause_tier(text):
    tiers = set()
    if ISA.search(text):
        tiers.add('isa-identity')
    if any(not INH_NEG.search(text[:m.start()]) for m in INH.finditer(text)):
        tiers.add('inherited-model')
    if HW.search(text) and not NEG.search(text):
        tiers.add('hw-captured')
    if {'isa-identity', 'inherited-model'} <= tiers:
        return 'ambiguous'
    for t in ('isa-identity', 'inherited-model', 'hw-captured'):
        if t in tiers:
            return t
    return None


TYPED_OPS = re.compile(r'\b(BF16|FP16|FP32|FP64|F16|F32|F64)\s+([A-Z][A-Z0-9_]*(?:/[A-Z][A-Z0-9_]*)*)'
                       r'(?![A-Za-z0-9_])')
TYPE_SUFFIX = {'BF16': 'bf16', 'FP16': 'f16', 'F16': 'f16', 'FP32': 'f32', 'F32': 'f32',
               'FP64': 'f64', 'F64': 'f64'}


def mnemonic_names(clause):
    """Lower-case mnemonics and entry stems (no rj_arith_, no wave suffix) named in a clause;
    a trailing '*' marks a prefix (`V_CMP_*`)."""
    names = set()
    for m in TYPED_OPS.finditer(clause):
        for op in m.group(2).split('/'):
            if op not in TYPE_SUFFIX:
                names.add(f'v_{op.lower()}_{TYPE_SUFFIX[m.group(1)]}')
    for m in ENTRY_TOKEN.finditer(clause):
        for x in expand_braces(m.group(1)):
            full = x.startswith('rj_arith_')
            x = re.sub(r'_w(?:32|64)(?=_|$)', '', re.sub(r'^rj_arith_', '', x))
            names.add(('=' if full else '') + x)
    for m in re.finditer(r'(?<![A-Za-z0-9_])([VS]_[A-Z0-9_]*?)_\*', clause):
        names.add(m.group(1).lower() + '_*')
    for m in UPPER_MNEMONIC.finditer(re.sub(r'(?<![A-Za-z0-9_])[VS]_[A-Z0-9_]*?_\*', ' ', clause)):
        alts = m.group(1).split('/')
        head = alts[0]
        tokens = [head]
        for alt in alts[1:]:
            # "DIV_FIXUP_F32/F64": a short alternative replaces the trailing component(s)
            k = alt.count('_') + 1
            base = head.split('_')
            tokens.append('_'.join(base[:-k] + alt.split('_')) if len(base) > k else alt)
        for tok in tokens:
            for x in expand_braces(tok):
                x = x.lower()
                if x.startswith(('v_', 's_')):
                    names.add(x)
                else:
                    names.update({'v_' + x, 's_' + x})
    return names


class TextIndex:
    def __init__(self, rj):
        self.blocks = header_blocks(rj)
        self.coverage = []
        for p in coverage_passages(rj):
            for at, sentence in p.sentences():
                for clause in split_clauses(sentence):
                    tier = clause_tier(clause)
                    if tier:
                        self.coverage.append((at, sentence, clause, tier, mnemonic_names(clause)))
        self.common_lines = {}
        common = os.path.join(rj, 'lib/arith/include/rj_arith/detail/rj_arith_common.h')
        for i, line in enumerate(open(common), 1):
            for key in ('Mode 0 is loose.', 'Mode 1 prefers exact results but permits loose fallback.'):
                if key in line:
                    self.common_lines[key] = f'{ARITH_REL}/include/rj_arith/detail/rj_arith_common.h:{i}'

    def contract_passage(self, rec):
        if not rec['contract']:
            return None
        decl = int(rec['declared_at'].rsplit(':', 1)[1])
        best = None
        for first, last, pieces in self.blocks.get(rec['header'], []):
            if last < decl and ' '.join(pieces) == rec['contract']:
                best = (first, pieces)
        if best is None:
            return 'mismatch'
        return Passage(f'{ARITH_REL}/include/rj_arith/detail/{rec["header"]}', best[0], best[1])

    def qualify(self, rec):
        """Entry-level text tier: {'tier', 'evidence', 'ambiguous'?, 'contract'?}."""
        suffix, hits = rec['arch_suffix'], []
        passage = self.contract_passage(rec)
        if passage == 'mismatch':
            return {'tier': 'unknown', 'evidence': [], 'contract': 'not located in header'}
        if passage:
            for at, sentence in passage.sentences():
                for clause in split_clauses(sentence):
                    tier = clause_tier(clause)
                    if not tier:
                        continue
                    subject, named = arch_mentions(clause, suffix)
                    if subject or not named:
                        hits.append((tier, at, sentence, 'contract:' + ('arch' if subject else 'block')))
        stem = re.sub(r'_w(?:32|64)(?=_|$)', '', rec['entry'][len('rj_arith_'):])

        def named(x):
            return any(n == x or (n.endswith('*') and x.startswith(n[:-1])) for n in names)
        for at, sentence, clause, tier, names in self.coverage:
            if '=' + stem in names or (suffix and stem in names):
                kind = 'coverage:entry'
            else:
                subject, _ = arch_mentions(clause, suffix)
                if not subject:
                    continue
                if named(rec['mnemonic']):
                    kind = 'coverage:mnemonic+arch'
                elif not names and FAMILY_RE.get(rec['family']) and \
                        FAMILY_RE[rec['family']].search(clause):
                    kind = 'coverage:family+arch'
                else:
                    continue
            hits.append((tier, at, sentence, kind))
        seen, evidence = set(), []
        for tier, at, sentence, kind in hits:
            if (tier, at, sentence) not in seen:
                seen.add((tier, at, sentence))
                evidence.append({'tier': tier, 'at': at, 'quote': sentence, 'match': kind})
        tiers = {h['tier'] for h in evidence}
        if not evidence:
            return {'tier': 'unknown', 'evidence': []}
        if len(tiers) == 1 and 'ambiguous' not in tiers:
            return {'tier': tiers.pop(),
                    'evidence': [{k: v for k, v in x.items() if k != 'tier'} for x in evidence]}
        return {'tier': 'unknown', 'evidence': [],
                'ambiguous': [{k: v for k, v in x.items() if k != 'quote'} for x in evidence]}


# ---------------------------------------------------------------- per-mode facts
def success(db, e, m):
    return 0 in db.modes[(e, m)]['rc_by_input'].values()


def mode_qualification(db, text, tq, e, m, mode1_loose):
    rec = db.modes[(e, m)]
    rcs = rec['rc_by_input']
    at_modes = f'inventory/db/entry_modes.jsonl:{db.modes_line[(e, m)]}'
    if 0 not in rcs.values():
        codes = sorted(set(rcs.values()))
        return {'tier': 'rejected',
                'evidence': [{'at': at_modes, 'quote': f'rc {codes} on all {len(rcs)} input sets'}]}
    note = None
    if rec['data_dependent_rc']:
        bad = sorted(s for s, rc in rcs.items() if rc != 0)
        note = f'data-dependent rc: input sets {bad} return {sorted({rcs[s] for s in bad})}'
    if m == 0:
        key = 'Mode 0 is loose.'
        q = {'tier': 'loose',
             'evidence': [{'at': text.common_lines[key], 'quote': key}]}
    elif m == 1 and mode1_loose:
        key = 'Mode 1 prefers exact results but permits loose fallback.'
        q = {'tier': 'loose', 'rule': 'interpretation: best-effort without an exact mode', 'evidence': [
            {'at': text.common_lines[key], 'quote': key},
            {'at': f'inventory/db/entry_modes.jsonl:{db.modes_line[(e, 2)]}',
             'quote': 'modes 2 and 3 return no rc 0'}]}
    else:
        q = None
        if m == 7:
            matches = db.probe[e]['mode7_matches']
            loose_set = {0} | ({1} if mode1_loose else set())
            if matches and set(matches) <= loose_set:
                q = {'tier': 'loose', 'evidence': [
                    {'at': f'inventory/db/entry_probe.jsonl:{db.probe_line[e]}',
                     'quote': f'mode7_matches {matches}'}]}
        if q is None:
            q = {'tier': tq['tier'], 'evidence': 'qualification_text'}
            if tq.get('ambiguous'):
                q['ambiguous'] = True
    if note:
        q['note'] = note
    return q


def compat_record(db, e):
    p, impl = db.probe[e], db.impl[e]
    matches, numeric = p['mode7_matches'], p['mode7_numeric_matches']
    s = set(matches)
    if not s:
        probe = 'dedicated'
    elif 2 in s:
        probe = 'strict'
    elif 3 in s:
        probe = 'strict+status'
    elif s == {1}:
        probe = 'best-effort'
    else:
        probe = 'loose'
    static = impl['compat_resolution']
    smode = M4_MODE.get(static)
    out = {'probe': probe, 'matches': matches,
           'static': MODE_LABEL[smode] if smode is not None else 'unknown',
           'consistent': (smode in s) if smode is not None else 'unknown'}
    if numeric != matches:
        out['numeric_matches'] = numeric
    return out


# ---------------------------------------------------------------- NaN-only evidence
NAN_ISSUE = re.compile(r'in (\d+) \(entry, mode, input set\) triples over (\d+) entries '
                       r'\(by mode (\{[^}]*\})\)')


def nan_expected(db):
    rows = db.disc.get('M5b', [])
    for i, r in enumerate(rows, 1):
        if r['subject'] == 'm8_outputs:nan_only':
            n, k, by = NAN_ISSUE.search(r['issue']).groups()
            by = {int(a): int(b) for a, b in re.findall(r'(\d+): (\d+)', by)}
            return i, int(n), int(k), by
    return None, 0, 0, {}


def nan_triples(db, raw_dir, gaps_path):
    """{(entry, mode): [input sets]} of NaN-only differences, checked against M5b's counts."""
    line, n, k, by = nan_expected(db)
    if any(r['subject'].startswith('m8_outputs:') and r['subject'] != 'm8_outputs:nan_only'
           for r in db.disc.get('M5b', [])):
        sys.exit('M5b has non-NaN output differences; review them before deriving G4 rows')
    triples = collections.defaultdict(list)
    source = None
    if raw_dir and os.path.isdir(raw_dir):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import dynamic_closure
        rows = {}
        for name in sorted(os.listdir(raw_dir)):
            for raw in open(os.path.join(raw_dir, name)):
                r = json.loads(raw)
                rows[r['i']] = r
        rows = [rows[i] for i in range(len(rows))]
        for _, e, m, s, rc_differs in dynamic_closure.m8_mismatches(rows, db.modes):
            assert not rc_differs, (e, m, s)
            triples[(e, m)].append(s)
        source = f'recomputed from {os.path.relpath(raw_dir, ROOT)}'
    elif os.path.exists(gaps_path):
        for r in jsonl(gaps_path):
            if r.get('kind') == 'nan-payload':
                triples[(r['entry'], r['mode'])] = r['input_sets']
        source = 'reused from the previous gaps.jsonl'
    got = sum(map(len, triples.values()))
    got_by = collections.Counter()
    for (e, m), sets in triples.items():
        got_by[m] += len(sets)
    if (got, len({e for e, _ in triples}), dict(got_by)) != (n, k, by):
        sys.exit(f'NaN-only triples ({source}): {got} over {len({e for e, _ in triples})} entries '
                 f'{dict(got_by)}; M5b row says {n} over {k} {by}')
    return triples, line, source


# ---------------------------------------------------------------- gaps
def spec_gaps(spec_path):
    rows, decision = [], None
    lines = open(spec_path).read().splitlines()
    for i, line in enumerate(lines, 1):
        m = re.match(r'^\| (G\d) \| (.*) \|$', line)
        if m:
            cells = [c.strip() for c in m.group(2).split(' | ')]
            rows.append({'id': m.group(1), 'title': cells[0], 'where': cells[1],
                         'affects': cells[2], 'resolution_path': cells[3],
                         'source': f'docs/SPEC.md:{i}'})
        if re.match(r'^3\. Host-libm-dependent', line.strip()):
            text = [line.strip()]
            for nxt in lines[i:]:
                if not nxt.strip() or re.match(r'^\d+\. ', nxt.strip()):
                    break
                text.append(nxt.strip())
            decision = (i, ' '.join(text))
    return rows, decision


def build_gaps(db, nan, nan_line, nan_source, spec_path):
    static, decision = spec_gaps(spec_path)
    rank = {e: i for i, e in enumerate(db.order)}
    generated, notes = [], []
    pairs = collections.defaultdict(list)        # libm name -> [(entry, mode, calls)]
    for (e, m), r in db.dyn.items():
        for name, calls in (r['libm_called'] or {}).items():
            pairs[name].append((e, m, calls))
    for name in sorted(n for n in pairs if n in NONCR_GAP):
        for e, m, calls in sorted(pairs[name], key=lambda x: (rank[x[0]], x[1])):
            generated.append({
                'id': f'{NONCR_GAP[name]}:{e}:{m}:{name}', 'gap': NONCR_GAP[name],
                'kind': 'libm-noncr', 'entry': e, 'mode': m, 'function': name,
                'max_calls_per_entry_call': calls,
                'resolution': ('notTranslated (SPEC 11 decision 3)'
                               if NONCR_GAP[name] in ('G1', 'G3') else 'open (SPEC 10 G2)'),
                'evidence': f'inventory/db/dynamic_closure.jsonl:{db.dyn_line[(e, m)]}'})
    for (e, m), sets in sorted(nan.items(), key=lambda kv: (rank[kv[0][0]], kv[0][1])):
        generated.append({
            'id': f'G4:{e}:{m}', 'gap': 'G4', 'kind': 'nan-payload', 'entry': e, 'mode': m,
            'input_sets': sets,
            'resolution': 'binary-observed NaN rule (SPEC 10 G4)',
            'evidence': f'inventory/db/discrepancies/M5b.jsonl:{nan_line} (m8_outputs:nan_only, '
                        f'{nan_source})'})
    for name in MODELABLE:
        dyn = collections.Counter(m for _, m, _ in pairs.get(name, []))
        stat = sum(1 for c in db.closure.values() if name in c['libm_shipped'])
        notes.append({'id': f'N:{name}', 'gap': None, 'kind': 'modelable', 'function': name,
                      'dynamic_pairs_by_mode': {str(k): v for k, v in sorted(dyn.items())},
                      'dynamic_entries': len({e for e, _, _ in pairs.get(name, [])}),
                      'static_entries': stat,
                      'note': 'correctly rounded libm function: modelable exactly '
                              '(SPEC 10 "Not gaps")'})
    counts = collections.Counter(g['gap'] for g in generated)
    entries = collections.defaultdict(set)
    for g in generated:
        entries[g['gap']].add(g['entry'])
    out = []
    for s in static:
        s = dict(s, gap=s['id'], kind='gap', upstream_commit=db.commit,
                 generated_rows=counts.get(s['id'], 0),
                 generated_entries=len(entries.get(s['id'], ())))
        if s['id'] in ('G1', 'G3') and decision:
            s['decision'] = {'text': decision[1], 'source': f'docs/SPEC.md:{decision[0]}'}
        if s['id'] == 'G5':
            s['glibc'] = db.lock['toolchain']['glibc']
        out.append(s)
    for g in generated + notes:
        g['upstream_commit'] = db.commit
    return out + generated + notes


# ---------------------------------------------------------------- lean naming
def lean_existing():
    """entry -> (declared name, partial detail or None) for mirrors in RjArith/Api/*.lean."""
    out, api = {}, path('RjArith', 'Api')
    if not os.path.isdir(api):
        return out
    for name in sorted(os.listdir(api)):
        if not name.endswith('.lean'):
            continue
        text = open(os.path.join(api, name)).read()
        ns = re.search(r'^namespace\s+(\S+)', text, re.M)
        defs = list(re.finditer(r'^def\s+(rj_arith_\w+)', text, re.M))
        for i, d in enumerate(defs):
            body = text[d.end():defs[i + 1].start() if i + 1 < len(defs) else len(text)]
            pending = re.search(r'notTranslated\s+"([^"]*)"', body)
            out[d.group(1)] = ((ns.group(1) + '.' if ns else '') + d.group(1),
                               pending.group(1).split()[0] if pending else None)
    return out


def kernel_source(db, e):
    """(final entry after public forwards, kernel identifier, defining file, namespace)."""
    seen, cur = set(), e
    while db.impl[cur]['forwards_to']['kind'] == 'public' and cur not in seen:
        seen.add(cur)
        target = db.impl[cur]['forwards_to']['name']
        if target not in db.impl:
            break
        cur = target
    fwd = db.impl[cur]['forwards_to']
    if fwd['kind'] in ('explicit-template', 'internal') and fwd['name']:
        ident = fwd['name'].split('::')[-1]
    else:
        ident = re.sub(r'_w(?:32|64)(?=_|$)', '', cur[len('rj_arith_'):])
    rel = db.impl[cur]['defined_at'].rsplit(':', 1)[0].replace(f'{ARITH_REL}/', '', 1)
    return cur, ident, rel


def lean_plan(db, prim_of_file, existing):
    """entry -> lean record; see the module docstring for the naming rule."""
    raw = {}
    for e in db.order:
        cur, ident, rel = kernel_source(db, e)
        fam = family_camel(db.ep[cur]['family'])
        ns = {'integer-ops': 'RjArith.Int', 'lane-permutation-exec': 'RjArith.Lane'}.get(
            prim_of_file(rel), f'RjArith.Amdgpu.{fam}')
        raw[e] = (cur, ident, rel, ns)
    files = collections.defaultdict(set)
    for cur, ident, rel, ns in raw.values():
        files[(ns, ident)].add(rel)
    out = {}
    for e, (cur, ident, rel, ns) in raw.items():
        if len(files[(ns, ident)]) > 1:
            stem = camel(os.path.splitext(os.path.basename(rel))[0], True)
            module, kernel = f'{ns}.{stem}', f'{ns}.{stem}.{camel(ident, False)}'
        else:
            module, kernel = f'{ns}.{camel(ident, True)}', f'{ns}.{camel(ident, False)}'
        own = db.impl[e]['forwards_to']
        if own['kind'] == 'public':
            strategy = f'public-forward {own["name"]}'
        elif own['kind'] in ('explicit-template', 'internal'):
            args = f'<{", ".join(own["template_args"])}>' if own['template_args'] else ''
            strategy = f'{own["kind"]} {own["name"]}{args}'
        else:
            strategy = 'inline'
        rec = {'module': module, 'kernel': kernel,
               'mirror': f'RjArith.Api.{family_camel(db.ep[e]["family"])}.{e}',
               'strategy': strategy, 'status': 'not-started'}
        if cur != e:
            rec['kernel_source'] = cur
        if e in existing:
            name, pending = existing[e]
            rec['status'] = 'translated' + (f' ({pending} pending)' if pending else '')
            rec['mirror_existing'] = name
        out[e] = rec
    return out


# ---------------------------------------------------------------- exhaustive candidates
def exhaustive(rec):
    types = [t for t in rec['mnemonic'].split('_') if TYPE_TOKEN.match(t)]
    if not types:
        return {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown',
                'exhaustive_rule': 'no type token in the mnemonic'}
    src = types[-1]
    width = TYPE_WIDTH.get(src) or int(src[1:])
    per = width * (2 if rec['mnemonic'].startswith('v_pk_') else 1)
    bits, parts = 0, []
    for ctype, name, role in rec['params']:
        if role == 'vgpr_in' or (role == 'scalar_in' and name in VALUE_SCALARS):
            bits += per
            parts.append(f'{name}:{per}')
        elif role == 'scalar_in' and name in BOOL_SCALARS:
            bits += 1
            parts.append(f'{name}:1')
        elif role == 'scalar_in' and name not in CONTROL_SCALARS:
            w = C_WIDTH.get(ctype.strip())
            if w is None:
                return {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown',
                        'exhaustive_rule': f'scalar input {name} of type {ctype}'}
            bits += w
            parts.append(f'{name}:{w}')
        elif role == 'scalar_out' and ctype.strip().startswith('const'):
            return {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown',
                    'exhaustive_rule': f'pointer input {name}'}
    return {'exhaustive_candidate': 0 < bits <= 24, 'exhaustive_bits': bits,
            'exhaustive_rule': f'{src}: ' + (' + '.join(parts) or 'no input operand')}


# ---------------------------------------------------------------- operands
def operands(db, e, ok_modes):
    rec = db.ep[e]
    m0 = db.modes.get((e, 0), {})
    m7 = db.modes.get((e, 7), {})
    ins, outs = [], []
    for ctype, name, role in rec['params']:
        if role in ('flags', 'instruction_flags', 'exec'):
            continue
        item = {'name': name, 'role': role}
        is_input = role in ('vgpr_in', 'scalar_in') or (role == 'scalar_out' and
                                                         ctype.strip().startswith('const'))
        if is_input:
            for key in ('read_extent', 'read_extent_elems'):
                if name in m0.get(key, {}):
                    item[key] = m0[key][name]
                    if (m7.get(key) or {}).get(name, m0[key][name]) != m0[key][name]:
                        item[key + '_mode7'] = m7[key][name]
            if name in m0.get('read_extent_varies', []):
                item['read_extent_varies'] = True
            ins.append(item)
        else:
            values = {m: db.modes[(e, m)]['write_extent'].get(name) for m in ok_modes
                      if db.modes[(e, m)]['write_extent']}
            distinct = {json.dumps(v) for v in values.values()}
            if len(distinct) == 1:
                item['write_extent'] = next(iter(values.values()))
            elif distinct:
                item['write_extent_by_mode'] = {str(m): v for m, v in values.items()}
            for key in ('output_read_extent', 'output_value_extent'):
                if name in m0.get(key, {}):
                    item[key] = m0[key][name]
            outs.append(item)
    p = db.probe.get(e, {})
    return {'inputs': ins, 'outputs': outs, 'reads_output': p.get('reads_output', []),
            'reads_output_by_mode': p.get('reads_output_by_mode', {})}


# ---------------------------------------------------------------- main join
def build(db, text, nan, gaps_rows, prim_ids):
    fn_prim = prim_ids
    file_prim = {}

    def prim_of_file(rel):
        if rel not in file_prim:
            file_prim[rel] = None
            for p, _, _, pats in PRIMITIVES:
                if any(fnmatch.fnmatchcase(rel, pat) for pat in pats):
                    file_prim[rel] = p
                    break
        return file_prim[rel]

    reach = collections.defaultdict(list)
    for g in db.gfx:
        for e in g['rj_wave32_reachable']:
            reach[e].append(g['instruction'])
    gap_by_pair = collections.defaultdict(list)
    for g in gaps_rows:
        if g.get('entry') is not None:
            gap_by_pair[(g['entry'], g['mode'])].append(g['gap'])
    lean = lean_plan(db, prim_of_file, lean_existing())
    man = db.manifest or {}
    counts = man.get('records_by_entry') or (man.get('entries') or {}).get('records_by_entry')
    not_exercised = set((man.get('entries') or {}).get('not_exercised', []))
    out = []
    for rec in db.entries:
        e = rec['entry']
        impl, clo = db.impl[e], db.closure[e]
        utility = rec['category'] != 'arithmetic'
        archs = sorted({x for x in [rec['arch_suffix']] if x} | ({'gfx1250'} if e in reach else set()))
        r = {'upstream_commit': db.commit, 'entry': e, 'category': rec['category'],
             'utility': utility, 'family': rec['family'], 'header': rec['header'],
             'signature': {'ret': rec['ret'], 'params': [[t, n] for t, n, _ in rec['params']]},
             'declared_at': rec['declared_at'], 'defined_at': impl['defined_at'],
             'body_sha256': impl['body_sha256'], 'forwards_to': impl['forwards_to'],
             'public_callees': impl['public_callees'], 'wave': rec['wave'],
             'arch_suffix': rec['arch_suffix'], 'mnemonic': rec['mnemonic'],
             'architectures': archs or ['unknown'],
             'gfx1250_instructions': sorted(reach.get(e, []))}
        static_prims = sorted({fn_prim[i] for i in clo['functions'] if fn_prim[i]})
        r['closure'] = {
            'static_size': clo['closure_size'], 'host_fp': clo['host_fp'],
            'fp_ops': sorted(clo['fp_ops']),
            'libm': clo['libm'], 'libm_shipped': clo['libm_shipped'],
            'external': {k: len(v) for k, v in clo['external'].items()},
            'status': 'unresolved' if clo['external'].get('unresolved') else 'closed',
            'unattached_functions': sum(1 for i in clo['functions'] if not fn_prim[i])}
        r['primitives'] = {'static': static_prims, 'dynamic': []}
        tq = text.qualify(rec) if not utility else {'tier': 'n/a', 'evidence': []}
        r['qualification_text'] = tq
        if utility:
            r['modes'] = {str(m): {'support': 'n/a'} for m in SEM_MODES}
            r['operands'] = operands(db, e, [])
        else:
            ok = [m for m in MODES if success(db, e, m)]
            mode1_loose = not success(db, e, 2) and not success(db, e, 3)
            modes, dyn_sizes, prims_by_mode = {}, {}, {}
            reserved = {str(m): (db.probe[e]['mode_support'][str(m)],
                                 mode_qualification(db, text, tq, e, m, mode1_loose)['tier'])
                        for m in RESERVED}
            if len(set(reserved.values())) == 1:
                support, tier = next(iter(reserved.values()))
                r['reserved_modes'] = {'modes': list(RESERVED), 'support': support, 'tier': tier,
                                       'evidence_at': f'inventory/db/entry_modes.jsonl:'
                                                      f'{db.modes_line[(e, RESERVED[0])]}'}
            else:
                r['reserved_modes'] = {m: {'support': a, 'tier': b} for m, (a, b) in reserved.items()}
            for m in SEM_MODES:
                d, mr = db.dyn[(e, m)], db.modes[(e, m)]
                mm = {'support': db.probe[e]['mode_support'][str(m)],
                      'any_success': d['any_success'],
                      'qualification': mode_qualification(db, text, tq, e, m, mode1_loose)}
                if mr['data_dependent_rc']:
                    mm['data_dependent_rc'] = True
                if d['any_success']:
                    fp_ops = collections.Counter()
                    for i in d['functions']:
                        fp_ops.update(db.functions[i]['fp_ops'])
                    prims_by_mode[m] = sorted({fn_prim[i] for i in d['functions'] if fn_prim[i]})
                    if fp_ops:
                        mm['host_fp_ops'] = dict(sorted(fp_ops.items()))
                libm = d['libm_called'] or {}
                if libm:
                    mm['libm'] = {n: (f'gap:{NONCR_GAP[n]}' if n in NONCR_GAP else
                                      'modelable' if n in MODELABLE else 'unknown') for n in libm}
                if gap_by_pair.get((e, m)):
                    mm['gaps'] = sorted(set(gap_by_pair[(e, m)]))
                if m == 7:
                    mm['compat'] = compat_record(db, e)
                modes[str(m)] = mm
                dyn_sizes[str(m)] = d['size']
            union = sorted({p for ps in prims_by_mode.values() for p in ps})
            r['primitives']['dynamic'] = union
            for m, ps in prims_by_mode.items():
                if ps != union:
                    modes[str(m)]['primitives'] = ps
            r['_prims_by_mode'] = prims_by_mode
            r['modes'] = modes
            r['closure']['dynamic_size'] = dyn_sizes
            r['operands'] = operands(db, e, ok)
        r['gaps'] = sorted({gid for m in MODES for gid in gap_by_pair.get((e, m), [])})
        r['lean'] = lean[e]
        if counts is not None:
            vectors = counts.get(e, 0)
        elif e in not_exercised:
            vectors = 0
        else:
            vectors = 'pending'
        r['verification'] = dict({'upstream_vectors': vectors, 'differential': 'planned'},
                                 **(exhaustive(rec) if not utility else
                                    {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown',
                                     'exhaustive_rule': 'utility'}),
                                 proofs=[])
        out.append(r)
    return out


def build_primitives(db, mapping, fn_prim):
    by_prim = collections.defaultdict(list)
    for i, p in enumerate(fn_prim):
        by_prim[p].append(i)
    gfx_entries = {r['entry'] for r in mapping if r['gfx1250_instructions']}
    rows = []
    for pid, name, desc, pats in PRIMITIVES:
        ids = by_prim.get(pid, [])
        static = [r['entry'] for r in mapping if pid in r['primitives']['static']]
        dyn = {str(m): [r['entry'] for r in mapping if pid in r.get('_prims_by_mode', {}).get(m, [])]
               for m in SEM_MODES}
        fp_ops = collections.Counter()
        libm = set()
        for i in ids:
            fp_ops.update(db.functions[i]['fp_ops'])
            libm.update(db.functions[i]['libm_shipped'])
        files = sorted({db.functions[i]['defined_file'] for i in ids})
        rows.append({'id': pid, 'name': name, 'description': desc, 'upstream_commit': db.commit,
                     'file_patterns': [f'{ARITH_REL}/{p}' for p in pats],
                     'files': files, 'functions': ids, 'function_count': len(ids),
                     'entries_static': static, 'entries_static_count': len(static),
                     'entries_dynamic': dyn,
                     'entries_dynamic_count': {m: len(v) for m, v in dyn.items()},
                     'gfx1250_entries': sum(1 for e in static if e in gfx_entries),
                     'host_fp': bool(fp_ops or libm), 'fp_ops': dict(sorted(fp_ops.items())),
                     'libm_shipped': sorted(libm)})
    return rows


def primitive_graph(db, fn_prim, out_path):
    edges = collections.Counter()
    for f in db.functions:
        p = fn_prim[f['id']]
        for j in f['calls'] + f['refs']:
            q = fn_prim[j]
            if p != q:
                edges[(p or 'unattached', q or 'unattached')] += 1
    with open(out_path, 'w') as f:
        f.write('// Generated by tools/build_mapping.py; edge weight = call/reference edges '
                'between M5 functions of the two groups.\ndigraph primitives {\n  rankdir=LR;\n')
        for pid, name, _, _ in PRIMITIVES:
            f.write(f'  "{pid}" [label="{name}"];\n')
        f.write('  "unattached" [label="(unattached)", style=dashed];\n')
        for (p, q), n in sorted(edges.items()):
            f.write(f'  "{p}" -> "{q}" [label="{n}"];\n')
        f.write('}\n')
    return edges


def gfx1250_coverage(db, mapping, gaps_rows):
    by_entry = {r['entry']: r for r in mapping}
    gap7 = collections.defaultdict(list)
    for g in gaps_rows:
        if g.get('entry') is not None and g['mode'] == 7:
            gap7[g['entry']].append(g['gap'])
    out = []
    for g in db.gfx:
        entries = g['rj_wave32_reachable']
        direct = {e for e in g['rj_direct'] if e in entries}
        rec = {'instruction': g['instruction'], 'upstream_commit': db.commit,
               'functional_group': g['functional_group'], 'family': g['family'],
               'class_static': g['class_static'], 'entries': entries,
               'entries_via_helpers_only': sorted(set(entries) - direct)}
        if g['class_static'] != 'rj-arith':
            rec['class_final'] = g['class_static']
            rec['reason'] = f'class_static {g["class_static"]} ({g["class_reason"]})'
        else:
            hd = sorted({(e, gid) for e in entries for gid in gap7.get(e, [])})
            strict = [e for e in entries if by_entry[e]['modes']['2']['support'] == 'ok']
            if hd:
                rec['class_final'] = 'rj-arith/host-dependent'
                rec['reason'] = 'mode 7 gap rows: ' + ', '.join(f'{e} {gid}' for e, gid in hd)
            elif strict and not g['refuses_bit_exact_strict']:
                rec['class_final'] = 'rj-arith/exact'
                rec['reason'] = 'mode 2 ok for default controls: ' + ', '.join(strict)
            else:
                rec['class_final'] = 'rj-arith/compat-only'
                rec['reason'] = ('VM refuses bit_exact_strict' if strict else
                                 'no reachable entry accepts mode 2 for default controls')
        rec['flags'] = {
            'shared': any(not e.endswith('_gfx1250') for e in entries),
            'vm_partial': any(a != 'operand-decoding' for a in g['vm_partial_aspects'])}
        rec['shared_entries'] = sorted(e for e in entries if not e.endswith('_gfx1250'))
        rec['vm_partial_aspects'] = g['vm_partial_aspects']
        rec['refuses_bit_exact_strict'] = g['refuses_bit_exact_strict']
        out.append(rec)
    return out


# ---------------------------------------------------------------- views
def write_csv(p, header, rows):
    with open(p, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def views(db, mapping, coverage, views_dir):
    write_csv(os.path.join(views_dir, 'public_api.csv'),
              ['entry', 'category', 'family', 'header', 'wave', 'arch_suffix', 'mnemonic', 'ret',
               'params', 'declared_at', 'defined_at', 'forward_kind', 'forward_target'],
              [[r['entry'], r['category'], r['family'], r['header'], r['wave'] or '',
                r['arch_suffix'] or '', r['mnemonic'], r['signature']['ret'],
                '; '.join(f'{t} {n} [{role}]' for t, n, role in db.ep[r['entry']]['params']),
                r['declared_at'], r['defined_at'], r['forwards_to']['kind'] or '',
                r['forwards_to']['name'] or ''] for r in mapping])
    header = (['entry', 'category', 'family', 'arch_suffix', 'wave', 'architectures',
               'gfx1250_instructions']
              + [f'support_{m}' for m in SEM_MODES] + [f'tier_{m}' for m in SEM_MODES]
              + ['compat_probe', 'compat_static', 'compat_consistent', 'static_closure',
                 'host_fp', 'libm_shipped', 'primitives', 'gaps', 'lean_kernel', 'lean_module',
                 'lean_mirror', 'lean_status', 'exhaustive_candidate', 'exhaustive_bits',
                 'upstream_vectors'])
    rows = []
    for r in mapping:
        modes = r['modes']
        compat = modes['7'].get('compat', {})
        rows.append([r['entry'], r['category'], r['family'], r['arch_suffix'] or '', r['wave'] or '',
                     ' '.join(r['architectures']), ' '.join(r['gfx1250_instructions'])]
                    + [modes[str(m)]['support'] for m in SEM_MODES]
                    + [modes[str(m)].get('qualification', {}).get('tier', 'n/a') for m in SEM_MODES]
                    + [compat.get('probe', ''), compat.get('static', ''),
                       compat.get('consistent', ''), r['closure']['static_size'],
                       r['closure']['host_fp'], ' '.join(r['closure']['libm_shipped']),
                       ' '.join(r['primitives']['static']), ' '.join(r['gaps']),
                       r['lean']['kernel'], r['lean']['module'], r['lean']['mirror'],
                       r['lean']['status'], r['verification']['exhaustive_candidate'],
                       r['verification']['exhaustive_bits'], r['verification']['upstream_vectors']])
    write_csv(os.path.join(views_dir, 'semantic_mapping.csv'), header, rows)
    write_csv(os.path.join(views_dir, 'gfx1250_instruction_mapping.csv'),
              ['instruction', 'functional_group', 'family', 'class_static', 'class_final',
               'shared', 'vm_partial', 'vm_partial_aspects', 'entries', 'reason'],
              [[c['instruction'], c['functional_group'] or '', c['family'] or '',
                c['class_static'], c['class_final'], c['flags']['shared'], c['flags']['vm_partial'],
                ' '.join(c['vm_partial_aspects']), ' '.join(c['entries']), c['reason']]
               for c in coverage])
    rows = []
    for method, items in sorted(db.disc.items()):
        for d in items:
            rows.append([d.get('method', method), d.get('subject', d.get('entry')), d['issue'],
                         d.get('explanation') or ''])
    write_csv(os.path.join(views_dir, 'discrepancies.csv'),
              ['method', 'subject', 'issue', 'explanation'], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=path('inventory', 'db'))
    ap.add_argument('--dyn-raw', default=path('build', 'oracle', 'dyn_raw'))
    ap.add_argument('--manifest', default=path('inventory', 'upstream_vectors.manifest.json'))
    args = ap.parse_args()
    rj = os.environ['RJ']
    db = Db(args.db, args.manifest)
    text = TextIndex(rj)
    fn_prim = attach_primitives(db.functions)
    gaps_path = os.path.join(args.db, 'gaps.jsonl')
    nan, nan_line, nan_source = nan_triples(db, args.dyn_raw, gaps_path)
    gaps_rows = build_gaps(db, nan, nan_line, nan_source, path('docs', 'SPEC.md'))
    mapping = build(db, text, nan, gaps_rows, fn_prim)
    prims = build_primitives(db, mapping, fn_prim)
    coverage = gfx1250_coverage(db, mapping, gaps_rows)
    views_dir = os.path.join(os.path.dirname(args.db), 'views')
    os.makedirs(views_dir, exist_ok=True)
    edges = primitive_graph(db, fn_prim, os.path.join(views_dir, 'primitive_graph.dot'))
    for r in mapping:
        r.pop('_prims_by_mode', None)
    dump_jsonl(os.path.join(args.db, 'semantic_mapping.jsonl'), mapping)
    dump_jsonl(os.path.join(args.db, 'primitives.jsonl'), prims)
    dump_jsonl(gaps_path, gaps_rows)
    dump_jsonl(os.path.join(args.db, 'gfx1250_coverage.jsonl'), coverage)
    views(db, mapping, coverage, views_dir)
    tiers = collections.Counter((m, r['modes'][str(m)]['qualification']['tier'])
                                for r in mapping if not r['utility'] for m in SEM_MODES)
    print(f'semantic_mapping: {len(mapping)} entries; NaN-only triples {nan_source}')
    for m in SEM_MODES:
        print(f'  mode {m} tiers: ' + ', '.join(f'{t} {tiers[(m, t)]}' for t in TIERS if tiers[(m, t)]))
    print('primitives: ' + ', '.join(f'{p["id"]} {p["function_count"]}' for p in prims)
          + f'; unattached {sum(1 for p in fn_prim if p is None)}; graph edges {len(edges)}')
    print('gaps: ' + ', '.join(f'{k} {v}' for k, v in sorted(collections.Counter(
        (g['gap'] or g['kind'], g['kind']) for g in gaps_rows).items(), key=lambda kv: str(kv[0]))))
    print('gfx1250 class_final: ' + ', '.join(
        f'{k} {v}' for k, v in collections.Counter(c['class_final'] for c in coverage).most_common()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
