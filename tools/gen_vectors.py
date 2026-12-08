#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Oracle vectors: format v1 records of the arithmetic entry points from the pinned library.

The reference R(e, m) (docs/SPEC.md section 3) is the pinned upstream library called at CPU
level 0 (flags bits 3..0 = 0) in the default host FP environment, every operand in its own
storage. This tool plans calls per entry, executes them with the harness
oracle/gen/gen_vectors.cpp (linked with the pinned archives and generated call adapters), and
writes
  vectors/oracle/<family>.jsonl.gz         format v1 records (docs/vector-format.md): gzip with
                                           mtime 0, entries in inventory order, calls in plan
                                           order, src {"generator", "seed", "index"}
  inventory/oracle_vectors.manifest.json   generator version, parameters and input fingerprints
                                           (inputs_sha256, below), per file records,
                                           content_sha256 (sha256 of the uncompressed records,
                                           `zcat F | sha256sum`) and gz_bytes, per entry records
                                           by mode and rc, planned calls by category, failed
                                           calls, crashes
Each record's operands have exact extents, computed per call exactly as the V1 recorder computes
them (tools/record_tests/reference.h): extents that depend on controls (HIGH_D, DPP, register
counts) are found per call. Identical records of an entry (same flags, instruction_flags, exec
and in) are kept once.

Plan of an entry (deterministic: std::minstd_rand high bits seeded from the entry name and
--seed). Modes are the semantic modes 0, 1, 2, 3, 7 and the reserved mode 4; "supported" modes
are those with an rc-0 M8 input set (semantic_mapping modes[m].any_success). Accepted control
bits are the M8 bits accepted alone in mode 0 (entry_probe accepted_controls["0"]); the control
word is instruction_flags, or the controls/mode parameter of matrix and CDNA FP8 forms.
  default        every semantic mode with default controls and every input set (the four
                 densities below and the M8 probe's constant sets qnan, snan, denorm, zero,
                 ones): 14 calls per supported mode, 9 per other mode, cycling the EXEC patterns
  control_bit    each accepted control bit alone, 3 calls in rotating supported modes
  fp_field       each value of each accepted guest FP field alone (FP16_OVFL, input and output
                 flushing, IEEE, DX10_CLAMP_OFF, rounding 1..3, F16 input-denormal override 1..2,
                 FP32 intermediate rounding 1..3), 3 calls
  invalid        three rejected control bits alone, a rejected flags bit, DPP8 with DPP16, the
                 F16 input-denormal override 3, two invalid DPP16 controls (whichever apply)
  reserved       6 calls in reserved mode 4 (default, random controls and FP flags)
  dpp8           16 calls: random lane selects, FI and modifiers at random
  dpp16          4 calls per DPP16 control range (quad_perm, row_shl, row_shr, row_ror,
                 row_mirror, row_half_mirror, row_share, row_xmask), random row and bank masks
                 (full half of the time), BOUND_CTRL, FI and modifiers at random
  fp_combo       12 calls with random values of every accepted FP field
  control_combo  16 calls with random subsets of the accepted modifier bits, a quarter with DPP
  dpp_control_bit  entries that accept DPP: every low control bit (31..0) the entry accepts or
                 rejects alone in mode 0, each under a valid descriptor (no modifiers; DPP16
                 row and bank masks nonzero): 4 calls per bit, DPP8 in mode 0 with all-ones EXEC
                 and in mode 2 with partial EXEC (random, neither zero nor all ones), DPP16 in
                 mode 0 with partial and in mode 2 with all-ones EXEC (every pair of descriptor,
                 mode and EXEC kind once). This covers the instruction's validation of its low
                 controls, which execute_dpp runs on a zero-EXEC pass before routing
  graphics_edge  graphics entries of GRAPHICS_EDGE only: the harness's graphics edge input sets
                 16..24, whose struct inputs, node stride, fetch mask and cube sources one call
                 draws together (oracle/gen/gen_vectors.cpp, "graphics edge input sets"):
                 IMAGE_GET_LOD special and tie gradients, control range ends and mip boundaries
                 (32 calls per set), IMAGE_BVH_INTERSECT_RAY strides, special rays, box and
                 triangle edge geometry (32 per set), V_CUBE* magnitude ties (48); supported modes
                 in rotation, EXEC all ones in two calls of three, else a random pattern; entries
                 with modifiers add a random modifier subset to every third call and random FP
                 fields to every other call
  random         the rest of the budget: random mode (supported 3:1), controls and FP flags
  nan_pair       entries with a bit-exact G4 row (below), after the budget: calls whose FP
                 inputs hold distinct NaNs in the same element positions
The fixed categories come first (round-robin across them when they exceed the budget), then
random calls up to --budget; nan_pair calls follow the budgeted plan, so the other categories
keep their draws and plan positions. EXEC (entries with exec_mask): all ones, random, zero,
alternating, single lane; Wave64 adds low half, high half, random low half, random high half.
Inputs: per call a fresh seed; every input word random, then each element of the operand's
format replaced by a special value with probability 0, 1/4, 3/4 or 1 (density); or, for the
constant sets, every word of every operand that constant. The format of an operand comes from
the mnemonic's type tokens (a: first source type, b: second, c: the destination type of
multi-type mnemonics such as MAD/DOT/MFMA accumulators; FP8/BF8 are FNUZ on gfx942), outputs
read before written (reads_output) use their nan_layout, other outputs get random pre-call
contents, scalar value parameters keep the probe's domain shapes and struct inputs the probe's
fills (oracle/probe/probe_inputs.h); graphics_edge calls use the harness's graphics edge sets
instead.

nan_pair (G4 NaN-input verification, docs/SPEC.md section 3 "Effect on gaps"). The rows are
the (entry, mode) pairs of modes 2 and 3 whose semantic_mapping modes[m].g4 holds "candidate"
(host FP arithmetic on a bit-exact path). An entry's FP inputs (nan_inputs: the operands whose
fill is f16, bf16, f32, f64, fp8, bf8, fp8n or bf8n, plus the read destination of an
accumulating mnemonic (fmac, dot2acc, smfmac), with the formats the upstream headers state
where the mnemonic tokens are not the operand types: gfx950 SCALEF32 conversions (the last of
a/b/c is the FP32 scale, SR's b a seed, data in the source type), FMA_MIX/MAD_MIX sources (FP32
words; MIX_F16 reads their halves), mixed FP16 interpolation (A FP16, B FP32, C FP32 for P2 and
FP16 otherwise), V_CVT_F32_UBYTE* A and V_LDEXP B (integers), and FNUZ FP8/BF8 for the
unsuffixed MFMA/SMFMAC forms) are paired: every pair, and all of them when there are three or
more; an entry with one FP input gets the same calls with that input alone. Per row mode, subset,
control variant and NaN pattern one call with all-ones EXEC: the subset's operands hold a NaN in
every element, the other operands their usual fill with input set 0. Control variants: default
controls; FP_IEEE_MODE; FP_ROUND_ZERO; FP_FLUSH_INPUT_DENORMALS with FP_FLUSH_OUTPUT_DENORMALS;
NEG_A/B/C (instruction_flags bits 0..2); MIX_F16_A/B/C (bits 13..15, MIX mnemonics); each only
when strict (mode 2) accepts all its bits alone in the M8 probe (semantic_mapping
controls.accepted["2"]; NEG and MIX need the instruction_flags word). Patterns
(oracle/gen/gen_vectors.cpp NAN_* tables alternate quiet and signalling NaNs with varied signs
and payloads): element k of the subset's s-th operand holds NaN[(k + base + s * step) mod n],
(base, step) = (0, 1), (1, 1), (2, 2), (3, 2); scalar entries use all four, entries with lanes
(0, 1) and (2, 2), whose lanes alternate the quiet/signalling combinations. The FP32 NaNs'
16-bit halves are FP16 NaNs, so MIX_F16 sources hold distinct NaNs too. OCP E4M3 has two NaNs,
so step 2 gives two FP8 operands the same NaN (step 1 gives them distinct ones), and FNUZ FP8/BF8
has a single NaN for every operand.

--entries (a Python regular expression searched in each entry name, re.search, as
scripts/run_vectors.sh --entries; anchor with ^...$ for exact names) and --family select
entries; the selection's family files are written to --out (replacing files of the same names)
and the manifest describes exactly them. Family files that the previous manifest (the
--manifest file before it is rewritten; the committed one under --check) lists and this run does
not write are deleted; no other file is touched. --out must not be the upstream vector directory (vectors/upstream, $UPSTREAM_VECTORS).
An entry's records do not depend on the selection. vectors/oracle and
inventory/oracle_vectors.manifest.json hold the full set (selection null): a selection needs
another --out and --manifest, and --check rejects the default manifest when it is partial.
Each family file and the manifest is written to a temporary file in its directory and then
renamed over the old one (os.replace): a concurrent reader (a replay of vectors/oracle during a
regeneration) reads the old file or the new one, never a partial one.

Input fingerprints (generator.inputs_sha256 of the manifest): "code", the sha256 of every
repository file the generator imports, compiles or includes (CODE_INPUTS); "data", per inventory
file of DATA_INPUTS the sha256 of a canonical projection: the fields the plan, the fills and the
call adapters read (DATA_INPUTS paths), of the selected entries only, keyed as the generator keys
the records (a later duplicate replaces an earlier one). Other fields, other entries and other
inventory files do not count. tools/tests/test_gen_vectors.py checks both lists against what the
generator imports, runs, includes and reads.

--check verifies DIR against the manifest instead: it hashes the uncompressed records of every
file the manifest lists and the current inputs. When every file matches and so does every input
fingerprint it exits 0 without regenerating. Otherwise (a file is missing or differs, an input
changed since the manifest was written, or the manifest records no fingerprints) it names the
reasons, regenerates the files with the manifest's seed, budget and selection (the new manifest
goes to the work directory, check.manifest.json) and compares the content of the two manifests:
everything except the input fingerprints and the gzip sizes, i.e. the parameters, per-file
records and content hashes, totals and records_by_entry. Exit 0 when the records agree and the
inputs had not changed; exit 1 when the committed manifest does not match the inputs: the records
differ, or they agree but the manifest records other fingerprints (install the regenerated
manifest, which differs from it only there and in the gzip sizes); exit 2 on errors (an
unreadable manifest, a harness that fails to build or run, crashed entries). The compressed
bytes are informational: another zlib may compress the same records differently.

Usage: gen_vectors.py [--entries REGEX] [--family NAME] [--budget N] [--seed N] [--jobs N]
                      [--out DIR] [--manifest FILE] [--work DIR]
       gen_vectors.py --check [--out DIR] [--manifest FILE] [--jobs N] [--work DIR]
Environment: RJ (emulation/rocjitsu of the pinned checkout), BUILD (pinned build directory).
"""
import argparse
import concurrent.futures
import contextlib
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'record_tests'))
import gen_probe  # noqa: E402  (M8 value shapes)
import gen_wrappers  # noqa: E402  (operand classification and the descriptor table)

VERSION = 1
MANIFEST_FORMAT = 2
SEM_MODES = (0, 1, 2, 3, 7)
RESERVED_MODE = 4
# Input sets of a call: densities 0..3 of special values in random words, then the M8 probe's
# constant sets 4..8 (oracle/gen/gen_vectors.cpp CONSTANT_SETS: qnan, snan, denorm, zero, ones).
INPUT_SETS = [0, 1, 2, 3, 4, 5, 6, 7, 8]
JOB_ENTRIES = 8
NAN_PAIR_MODES = (2, 3)
# Input fingerprints (module docstring). Code: this module, the modules it imports and the
# harness sources with their #include closure in the repository.
CODE_INPUTS = ['tools/gen_vectors.py', 'tools/gen_probe.py', 'tools/record_tests/gen_wrappers.py',
               'oracle/gen/gen_vectors.cpp', 'oracle/probe/probe_inputs.h',
               'tools/record_tests/reference.h', 'tools/record_tests/recorder.h']
# Data: inventory file -> the paths read of its records (dotted keys, '*' every key or element).
# entry_points: the selection and gen_wrappers.describe/entry_table; semantic_mapping: fills,
# supported modes, nan_pair rows and controls, entry_table NaN formats and masks; entry_modes:
# extents (gen_wrappers.describe); entry_probe: accepted controls of mode 0 and read outputs.
ENTRY_POINTS = 'inventory/db/entry_points.jsonl'
SEMANTIC_MAPPING = 'inventory/db/semantic_mapping.jsonl'
ENTRY_MODES = 'inventory/db/entry_modes.jsonl'
ENTRY_PROBE = 'inventory/db/entry_probe.jsonl'
UPSTREAM_LOCK = 'inventory/upstream.lock.json'
DATA_INPUTS = {
    ENTRY_POINTS: ['entry', 'category', 'family', 'wave', 'params'],
    SEMANTIC_MAPPING: (['entry', 'mnemonic', 'arch_suffix', 'operands.outputs.*.name',
                        'operands.outputs.*.nan_layout.format',
                        'operands.outputs.*.nan_layout.width', 'modes.*.nan_freedom',
                        'controls.accepted.2'] +
                       [f'modes.{m}.any_success' for m in SEM_MODES] +
                       [f'modes.{m}.g4' for m in NAN_PAIR_MODES]),
    ENTRY_MODES: ['entry', 'mode', 'read_extent', 'write_extent', 'output_read_extent',
                  'read_extent_elems'],
    ENTRY_PROBE: ['entry', 'accepted_controls.0.instruction_flags.accepted',
                  'accepted_controls.0.instruction_flags.rejected',
                  'accepted_controls.0.flags.accepted', 'accepted_controls.0.flags.rejected',
                  'reads_output', 'reads_output_by_mode'],
    UPSTREAM_LOCK: ['rocm_systems.commit'],
}

DPP8, DPP_FI, DPP16, DPP_BOUND_CTRL = 1 << 32, 1 << 33, 1 << 34, 1 << 35
DPP16_RANGES = [('quad_perm', 0x000, 0x0ff), ('row_shl', 0x101, 0x10f), ('row_shr', 0x111, 0x11f),
                ('row_ror', 0x121, 0x12f), ('row_mirror', 0x140, 0x140),
                ('row_half_mirror', 0x141, 0x141), ('row_share', 0x150, 0x15f),
                ('row_xmask', 0x160, 0x16f)]
DPP16_INVALID = [0x100, 0x110, 0x120, 0x130, 0x13f, 0x142, 0x14f, 0x170, 0x1ff]
# dpp_control_bit calls per low control bit: (descriptor 0 DPP8 / 1 DPP16, mode, partial EXEC).
# Every pair of descriptor, mode and EXEC kind appears once.
DPP_CONTROL_CALLS = [(0, 0, False), (0, 2, True), (1, 0, True), (1, 2, False)]
# Guest FP fields of flags (rj_arith_common.h): (name, low bit, bits, valid nonzero values).
FP_FIELDS = [('FP16_OVFL', 19, 1, [1]), ('FLUSH_INPUT_DENORMALS', 20, 1, [1]),
             ('FLUSH_OUTPUT_DENORMALS', 21, 1, [1]), ('IEEE_MODE', 22, 1, [1]),
             ('DX10_CLAMP_OFF', 23, 1, [1]), ('ROUND', 24, 2, [1, 2, 3]),
             ('INPUT_DENORMALS_F16', 26, 2, [1, 2]), ('ROUND_INTERMEDIATE_F32', 28, 2, [1, 2, 3])]

# Mnemonic type token -> fill token of oracle/gen/gen_vectors.cpp.
TYPE_FILL = {'f16': 'f16', 'bf16': 'bf16', 'f32': 'f32', 'xf32': 'f32', 'tf32': 'f32',
             'f64': 'f64', 'fp8': 'fp8', 'bf8': 'bf8', 'e8m0': 'e8m0', 'fp6': 'rand',
             'bf6': 'rand', 'fp4': 'rand', 'f4': 'rand', 'f8f6f4': 'rand', 'i4': 'rand',
             'u4': 'rand', 'iu4': 'rand', 'b4': 'rand', 'b6': 'rand', 'i8': 'i8', 'u8': 'i8',
             'iu8': 'i8', 'b8': 'i8', 'i16': 'i16', 'u16': 'i16', 'b16': 'i16', 'i24': 'i32',
             'u24': 'i32', 'i32': 'i32', 'u32': 'i32', 'b32': 'i32', 'i64': 'i64', 'u64': 'i64',
             'b64': 'i64'}
FILL_WIDTH = {'f16': 16, 'bf16': 16, 'i16': 16, 'f32': 32, 'i32': 32, 'f64': 64, 'i64': 64,
              'fp8': 8, 'bf8': 8, 'fp8n': 8, 'bf8n': 8, 'e8m0': 8, 'i8': 8, 'rand': 0}
LAYOUT_FILL = {'f16': 'f16', 'bf16': 'bf16', 'f32': 'f32', 'f64': 'f64', 'fp8_e4m3': 'fp8',
               'bf8_e5m2': 'bf8', 'fp8_e4m3_fnuz': 'fp8n', 'bf8_e5m2_fnuz': 'bf8n'}
PIN_FILL = {'S_NODES': 'pin:NODES', 'S_RAYS': 'pin:RAYS', 'S_BVHCTL': 'pin:BVHCTL',
            'S_GRAD': 'pin:GRAD', 'S_LODCTL': 'pin:LODCTL'}


UMASK = os.umask(0)
os.umask(UMASK)


@contextlib.contextmanager
def atomic_write(dest, mode='wb'):
    """Open a temporary file in dest's directory for writing and, when the block completes,
    os.replace dest with it: a concurrent reader sees the old file or the new one, never a
    partial one. The temporary file is removed on error."""
    fd, tmp = tempfile.mkstemp(prefix=f'.{os.path.basename(dest)}.', suffix='.tmp',
                               dir=os.path.dirname(os.path.abspath(dest)))
    try:
        os.fchmod(fd, 0o666 & ~UMASK)
        with os.fdopen(fd, mode) as f:
            yield f
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def same_path(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


def path(*parts):
    return os.path.join(ROOT, *parts)


DEFAULT_OUT = path('vectors', 'oracle')
FAMILY_FILE = re.compile(r'[a-z0-9_]+\.jsonl\.gz')
DEFAULT_MANIFEST = path('inventory', 'oracle_vectors.manifest.json')


class Minstd:
    """std::minstd_rand high bits, two draws per 32-bit word (probe_inputs.h next32)."""

    def __init__(self, seed):
        self.state = seed % 2147483646 + 1
        for _ in range(4):
            self.next32()

    def next32(self):
        self.state = self.state * 48271 % 2147483647
        hi = self.state >> 15
        self.state = self.state * 48271 % 2147483647
        return (hi << 16 ^ self.state >> 15) & 0xffffffff

    def below(self, n):
        return self.next32() % n

    def chance(self, num, den):
        return self.below(den) < num

    def choice(self, seq):
        return seq[self.below(len(seq))]

    def weighted(self, pairs):
        total = sum(w for _, w in pairs)
        r = self.below(total)
        for x, w in pairs:
            if r < w:
                return x
            r -= w
        raise AssertionError


def entry_seed(name, seed):
    """Per-entry seed in [1, 2^31 - 2]: FNV-1a of the name mixed with the global seed."""
    h = 0x811c9dc5
    for b in name.encode():
        h = (h ^ b) * 0x01000193 & 0xffffffff
    return (h ^ seed * 0x9e3779b1 & 0xffffffff) % 2147483646 + 1


# ---------------------------------------------------------------- per-entry facts
class Info:
    """What the plan and the fills need to know about one entry."""

    def __init__(self, index, ep, sm, probe, modes):
        self.index, self.name, self.family = index, ep['entry'], ep['family']
        self.wave = ep['wave'] or 0
        self.ops, _proto, _ctrl, _stride = gen_wrappers.describe(ep, modes)
        kinds = [k for _, k, *_ in self.ops]
        self.has_exec = 'K_EXEC' in kinds
        # EXEC width: the exec_mask parameter (scalar SAVEEXEC/WREXEC forms have no wave).
        self.exec_bits = next((8 * size for _, k, _, size, *_ in self.ops if k == 'K_EXEC'), 0)
        self.has_ctrl = 'K_IFLAGS' in kinds or 'K_CTRL' in kinds
        acc = probe['accepted_controls'].get('0') or {}
        iflags = acc.get('instruction_flags') or {}
        flags = acc.get('flags') or {}
        self.accepted = sorted(iflags.get('accepted', [])) if self.has_ctrl else []
        self.rejected = sorted(iflags.get('rejected', [])) if self.has_ctrl else []
        self.fp_accepted = set(flags.get('accepted', []))
        self.fp_rejected = sorted(flags.get('rejected', []))
        self.supported = [m for m in SEM_MODES if sm['modes'][str(m)]['any_success']] or [0]
        self.fields = [(n, lo, w, vals) for n, lo, w, vals in FP_FIELDS
                       if all(b in self.fp_accepted for b in range(lo, lo + w))]
        self.fills = [operand_fill(ep, sm, probe, op) for op in self.ops]
        self.nan_pair = nan_pair_facts(self, sm)


def mnemonic_fills(sm):
    """(destination fill, source fills) from the mnemonic's type tokens."""
    fnuz = sm.get('arch_suffix') == 'gfx942' or any(
        o['nan_layout']['format'].endswith('_fnuz') for o in sm['operands']['outputs'])
    fills = [TYPE_FILL[t] for t in sm['mnemonic'].split('_')[1:] if t in TYPE_FILL]
    if fnuz:
        fills = [{'fp8': 'fp8n', 'bf8': 'bf8n'}.get(f, f) for f in fills]
    if not fills:
        return 'rand', ['rand']
    return fills[0], fills[1:] or fills[:1]


def layout_fill(sm, name, bits):
    for o in sm['operands']['outputs']:
        if o['name'] == name:
            lay = o['nan_layout']
            if lay['format'] == 'int':
                return {8: 'i8', 16: 'i16', 64: 'i64'}.get(lay.get('width'), 'i32')
            return LAYOUT_FILL.get(lay['format'], 'rand')
    return f'i{bits}' if bits in (8, 16, 32, 64) else 'rand'


def fit(fill, bits):
    """A fill for a value of `bits` bits: formats wider than the value become integers."""
    return fill if FILL_WIDTH.get(fill, 0) <= bits else f'i{bits}'


def operand_fill(ep, sm, probe, op):
    """Fill token of one operand (oracle/gen/gen_vectors.cpp)."""
    name, kind, shape, size, _bound, _e0 = op
    if kind in ('K_EXEC', 'K_IFLAGS', 'K_CTRL'):
        return '-'
    if kind == 'K_STATUS':
        return 'status'
    reads = set(probe['reads_output'])
    for names in (probe.get('reads_output_by_mode') or {}).values():
        reads |= set(names)
    if kind in ('K_VOUT', 'K_SOUT'):
        return layout_fill(sm, name, 8 * size if size else 32) if name in reads else 'rand'
    if kind == 'K_PIN' and shape in PIN_FILL:
        return PIN_FILL[shape]
    if kind == 'K_SIN':
        vshape = gen_probe.value_shape(ep['entry'], name)
        if vshape != 'RAW':
            return f'shape:{vshape}'
        if name not in ('a', 'b', 'c', 'literal'):
            return f'i{8 * size}'
    dst, srcs = mnemonic_fills(sm)
    if name.startswith('scale'):
        fill = 'f32' if 'scalef32' in sm['mnemonic'].split('_') else 'e8m0'
    elif name == 'a':
        fill = srcs[0]
    elif name == 'b':
        fill = srcs[1] if len(srcs) > 1 else srcs[0]
    elif name == 'c':
        fill = dst if len(srcs) > 1 or dst != srcs[0] else srcs[0]
    elif name == 'literal':
        fill = dst
    elif name in ('index', 'addr', 'data'):
        fill = 'i32'
    else:
        fill = srcs[0]
    if kind == 'K_SIN':
        return fit(fill, 8 * size)
    if kind == 'K_PIN':
        return fit(fill, 32)
    return fill


# ---------------------------------------------------------------- graphics edge category
# Graphics entries by name prefix: (prefix, harness input sets, calls per set). The input sets are
# oracle/gen/gen_vectors.cpp GraphicsEdge: 16..19 lod_special, lod_ties, lod_controls, lod_mip;
# 20..23 bvh_stride, bvh_rays, bvh_boxes, bvh_triangles; 24 cube_ties.
GRAPHICS_EDGE = [('rj_arith_image_get_lod_', [16, 17, 18, 19], 32),
                 ('rj_arith_image_bvh_intersect_ray_', [20, 21, 22, 23], 32),
                 ('rj_arith_v_cube', [24], 48)]


def graphics_edge_calls(info, r, call, subset, fp_combo):
    """The graphics_edge category of one entry (module docstring); [] for entries outside
    GRAPHICS_EDGE, which draw nothing from r."""
    sets, per_set = next(((s, n) for p, s, n in GRAPHICS_EDGE
                          if info.family == 'graphics' and info.name.startswith(p)), ([], 0))
    S = info.supported
    full = (1 << info.exec_bits) - 1
    mods = [b for b in info.accepted if b < 32]
    out = []
    for k in range(per_set * len(sets)):
        ctrl = subset(mods) if mods and k % 3 == 2 else 0
        fp = fp_combo() if mods and info.fields and k % 2 else 0
        out.append(call('graphics_edge', S[k // len(sets) % len(S)], ctrl, fp,
                        exec_=full if k % 3 else None, density=sets[k % len(sets)]))
    return out


# ---------------------------------------------------------------- plan
def exec_patterns(wave):
    full = (1 << wave) - 1
    pats = [('ones', 3, lambda r: full), ('random', 3, lambda r: rand_bits(r, wave)),
            ('zero', 1, lambda r: 0), ('alternating', 1, lambda r: full // 3 << r.below(2)),
            ('single', 1, lambda r: 1 << r.below(wave))]
    if wave == 64:
        pats += [('low_half', 1, lambda r: 0xffffffff), ('high_half', 1, lambda r: 0xffffffff << 32),
                 ('random_low', 1, lambda r: r.next32()), ('random_high', 1, lambda r: r.next32() << 32)]
    return pats


def rand_bits(r, bits):
    v = 0
    for k in range(0, bits, 32):
        v |= r.next32() << k
    return v & ((1 << bits) - 1)


def plan_entry(info, budget, seed):
    """[(category, flags, control, exec, input set)] for one entry."""
    r = Minstd(seed)
    pats = exec_patterns(info.exec_bits) if info.has_exec else []
    S = info.supported
    mods = [b for b in info.accepted if b not in (32, 33, 34, 35)]
    dpp8, dpp16 = 32 in info.accepted, 34 in info.accepted

    def ex(k=None):
        if not pats:
            return 0
        if k is None:
            return r.weighted([(p[2], p[1]) for p in pats])(r)
        return pats[k % len(pats)][2](r)

    def dens():
        return r.weighted([(0, 2), (1, 3), (2, 2), (3, 1)])

    def subset(bits, num=1, den=2):
        return sum(1 << b for b in bits if r.chance(num, den))

    def fp_combo():
        return sum(r.choice([0] + vals) << lo for _, lo, _, vals in info.fields)

    def dpp8_word():
        w = DPP8 | (r.next32() & 0xffffff) << 40
        if r.chance(1, 2):
            w |= DPP_FI
        if r.chance(1, 2):
            w |= subset(mods, 1, 4)
        return w

    def dpp16_word(lo=None, hi=None):
        if lo is None:
            _, lo, hi = r.choice(DPP16_RANGES)
        w = DPP16 | (lo + r.below(hi - lo + 1)) << 40
        w |= (0xf if r.chance(1, 2) else r.below(16)) << 49
        w |= (0xf if r.chance(1, 2) else r.below(16)) << 53
        if r.chance(1, 2):
            w |= DPP_BOUND_CTRL
        if r.chance(1, 4):
            w |= DPP_FI
        if r.chance(1, 2):
            w |= subset(mods, 1, 4)
        return w

    def dpp_descriptor(kind):
        """A valid DPP8 or DPP16 descriptor without modifiers; DPP16 row and bank masks
        nonzero, so accepted controls reach the routing."""
        if kind == DPP8:
            return DPP8 | (r.next32() & 0xffffff) << 40 | (DPP_FI if r.chance(1, 2) else 0)
        _, lo, hi = r.choice(DPP16_RANGES)
        w = DPP16 | (lo + r.below(hi - lo + 1)) << 40
        w |= (0xf if r.chance(1, 2) else 1 + r.below(15)) << 49
        w |= (0xf if r.chance(1, 2) else 1 + r.below(15)) << 53
        if r.chance(1, 2):
            w |= DPP_BOUND_CTRL
        if r.chance(1, 4):
            w |= DPP_FI
        return w

    def call(cat, mode, ctrl=0, fp=0, exec_=None, density=None):
        return (cat, mode << 16 | fp, ctrl, ex() if exec_ is None else exec_,
                dens() if density is None else density)

    cats = []
    c = []
    for m in SEM_MODES:
        for k in range(14 if m in S else 9):
            c.append(call('default', m, exec_=ex(k), density=INPUT_SETS[k % len(INPUT_SETS)]))
    cats.append(c)
    cats.append([call('control_bit', S[(k + b) % len(S)], 1 << b)
                 for b in info.accepted for k in range(3)])
    cats.append([call('fp_field', S[(k + v + lo) % len(S)], fp=v << lo)
                 for _, lo, _, vals in info.fields for v in vals for k in range(3)])
    c = []
    if info.rejected:
        for _ in range(3):
            c.append(call('invalid', r.choice(S), 1 << r.choice(info.rejected)))
    if info.fp_rejected:
        c.append(call('invalid', r.choice(S), fp=1 << r.choice(info.fp_rejected)))
    if dpp8 and dpp16:
        c.append(call('invalid', r.choice(S), dpp8_word() | DPP16))
    if any(n == 'INPUT_DENORMALS_F16' for n, *_ in info.fields):
        c.append(call('invalid', r.choice(S), fp=3 << 26))
    if dpp16:
        for _ in range(2):
            w = dpp16_word() & ~(0x1ff << 40) | r.choice(DPP16_INVALID) << 40
            c.append(call('invalid', r.choice(S), w))
    cats.append(c)
    cats.append([call('reserved', RESERVED_MODE, subset(mods) if k % 2 else 0,
                      fp_combo() if k % 3 == 2 else 0) for k in range(6)])
    cats.append([call('dpp8', r.choice(S), dpp8_word()) for _ in range(16)] if dpp8 else [])
    cats.append([call('dpp16', r.choice(S), dpp16_word(lo, hi))
                 for _, lo, hi in DPP16_RANGES for _ in range(4)] if dpp16 else [])
    cats.append([call('fp_combo', r.choice(S), subset(mods, 1, 4) if r.chance(1, 2) else 0,
                      fp_combo()) for _ in range(12)] if info.fields else [])
    c = []
    if mods:
        for _ in range(16):
            w = subset(mods)
            if (dpp8 or dpp16) and r.chance(1, 4):
                w |= dpp16_word() if dpp16 and (not dpp8 or r.chance(1, 2)) else dpp8_word()
            c.append(call('control_combo', r.choice(S), w))
    cats.append(c)
    # Last, so the earlier categories keep their draws and plan positions.
    c = []
    if (dpp8 or dpp16) and info.has_exec:
        full = (1 << info.exec_bits) - 1

        def partial():
            while True:
                e = rand_bits(r, info.exec_bits)
                if e and e != full:
                    return e

        kinds = [k for k, ok in ((DPP8, dpp8), (DPP16, dpp16)) if ok]
        for b in sorted(b for b in info.accepted + info.rejected if b < 32):
            for kind, mode, part in DPP_CONTROL_CALLS:
                kind = kinds[kind % len(kinds)]
                c.append(call('dpp_control_bit', mode, dpp_descriptor(kind) | 1 << b,
                              exec_=partial() if part else full))
    cats.append(c)
    cats.append(graphics_edge_calls(info, r, call, subset, fp_combo))

    plan = []
    if sum(len(c) for c in cats) <= budget:
        plan = [x for c in cats for x in c]
    else:
        k = 0
        while len(plan) < budget:
            for c in cats:
                if k < len(c) and len(plan) < budget:
                    plan.append(c[k])
            k += 1
    while len(plan) < budget:
        mode = r.choice(S) if r.chance(3, 4) else r.choice(SEM_MODES)
        kind = r.below(4)
        if kind == 0 or not info.accepted:
            ctrl = 0
        elif kind == 1:
            ctrl = 1 << r.choice(info.accepted)
        elif kind == 2 and (dpp8 or dpp16):
            ctrl = dpp16_word() if dpp16 and (not dpp8 or r.chance(1, 2)) else dpp8_word()
        else:
            ctrl = subset(mods)
        plan.append(call('random', mode, ctrl, fp_combo() if r.chance(1, 3) else 0))
    return plan


def plan_text(info, budget, seed):
    """(plan lines of one entry, planned calls by category)."""
    s = entry_seed(info.name, seed)
    plan = plan_entry(info, budget, s) + plan_nan_pair(info)
    lines = [f'E {info.index} {info.name} {s} ' + ' '.join(info.fills)]
    cats = {}
    for k, (cat, flags, ctrl, exec_, density) in enumerate(plan):
        assert flags & 0xf == 0 and ctrl >> 64 == 0
        if isinstance(density, tuple):
            lines.append(nan_pair_line(k, flags, ctrl, exec_, density))
        else:
            lines.append(f'C {k} {flags:x} {ctrl:x} {exec_:x} {density}')
        cats[cat] = cats.get(cat, 0) + 1
    return '\n'.join(lines) + '\n', cats


# ---------------------------------------------------------------- nan_pair
NAN_FORMATS = ('f16', 'bf16', 'f32', 'f64', 'fp8', 'bf8', 'fp8n', 'bf8n')
NAN_ACCUMULATOR = re.compile(r'(?:^|_)(?:fmac|dot2acc|smfmac)(?:_|$)')
NAN_MIX = re.compile(r'^v_(?:fma|mad)_mix')
NAN_MATRIX_FNUZ = re.compile(r'^v_(?:mfma|smfmac)_')
NAN_UBYTE = re.compile(r'^v_cvt_f32_ubyte[0-3]$')
# Control variants: (control-word bits, flags bits), each kept when strict accepts all its bits.
NAN_VARIANTS = [((), ()), ((), (22,)), ((), (24, 25)), ((), (20, 21)), ((0, 1, 2), ()),
                ((13, 14, 15), ())]


def nan_inputs(ops, fills, sm):
    """[(operand index, NaN format)] of an entry's floating-point inputs (module docstring,
    nan_pair); the format is one of NAN_FORMATS."""
    mn = sm['mnemonic']
    toks = mn.split('_')
    acc = bool(NAN_ACCUMULATOR.search(mn))
    fmt = {}
    for (name, kind, *_), fill in zip(ops, fills):
        if kind in ('K_VIN', 'K_SIN', 'K_PIN') or (acc and kind in ('K_VOUT', 'K_SOUT')):
            fmt[name] = fill
    abc = [n for n in ('a', 'b', 'c') if n in fmt]
    if 'scalef32' in toks and abc:
        # rj_arith_conversion.h: data in the source type (the last type token), the last of
        # A/B/C the FP32 scale, SR's B a seed.
        for n in abc:
            fmt[n] = TYPE_FILL.get(toks[-1])
        fmt[abc[-1]] = 'f32'
        if 'sr' in toks:
            fmt['b'] = None
    elif NAN_MIX.match(mn):
        for n in abc:
            fmt[n] = 'f32'
    elif mn.startswith('v_interp_') and 'f16' in toks:
        # rj_arith_graphics.h: A FP16, B FP32; P2 reads FP32 C, P10/P1LL/P1LV FP16 C.
        fmt.update({'a': 'f16', 'b': 'f32', 'c': 'f32' if 'p2' in toks else 'f16'})
    elif NAN_UBYTE.match(mn):
        fmt['a'] = None
    elif mn.startswith('v_ldexp_'):
        fmt['b'] = None
    if NAN_MATRIX_FNUZ.match(mn) and sm.get('arch_suffix') != 'gfx950':
        # rj_arith_mfma.h: unsuffixed FP8/BF8 MFMA/SMFMAC forms use gfx942 FNUZ.
        fmt = {n: {'fp8': 'fp8n', 'bf8': 'bf8n'}.get(f, f) for n, f in fmt.items()}
    return [(i, fmt[op[0]]) for i, op in enumerate(ops) if fmt.get(op[0]) in NAN_FORMATS]


def nan_pair_facts(info, sm):
    """The nan_pair plan inputs of an entry, or None without a bit-exact G4 row."""
    modes = [m for m in NAN_PAIR_MODES if 'candidate' in sm['modes'][str(m)].get('g4', [])]
    inputs = nan_inputs(info.ops, info.fills, sm)
    if not modes or not inputs:
        return None
    acc = (sm.get('controls') or {}).get('accepted') or {}
    strict = acc.get('2') if isinstance(acc.get('2'), list) else None
    ctrl_ok = int(strict[0], 16) if strict else 0
    fp_ok = int(strict[1], 16) if strict else 0
    iflags = any(k == 'K_IFLAGS' for _, k, *_ in info.ops)
    variants = []
    for cbits, fbits in NAN_VARIANTS:
        ctrl, fp = sum(1 << b for b in cbits), sum(1 << b for b in fbits)
        if ctrl & ~ctrl_ok or fp & ~fp_ok or (ctrl and not iflags):
            continue
        if 13 in cbits and not NAN_MIX.match(sm['mnemonic']):
            continue
        variants.append((ctrl, fp))
    if len(inputs) == 1:
        subsets = [inputs]
    else:
        subsets = [[x, y] for k, x in enumerate(inputs) for y in inputs[k + 1:]]
        if len(inputs) > 2:
            subsets.append(inputs)
    patterns = [0, 2] if info.wave else [0, 1, 2, 3]
    return {'modes': modes, 'subsets': subsets, 'variants': variants, 'patterns': patterns}


def plan_nan_pair(info):
    """The nan_pair calls of an entry (module docstring): (category, flags, control, exec,
    (pattern, subset, operand count)); deterministic, no draws."""
    f = info.nan_pair
    if not f:
        return []
    full = (1 << info.exec_bits) - 1 if info.has_exec else 0
    return [('nan_pair', m << 16 | fp, ctrl, full, (p, tuple(sub), len(info.ops)))
            for m in f['modes'] for sub in f['subsets'] for ctrl, fp in f['variants']
            for p in f['patterns']]


def nan_pair_line(k, flags, ctrl, exec_, nan):
    """The harness plan line of a nan_pair call: N <index> <flags> <control> <exec> <pattern>
    then per operand "-" or <format>.<slot> (oracle/gen/gen_vectors.cpp)."""
    pattern, subset, nop = nan
    slot = {i: (fmt, s) for s, (i, fmt) in enumerate(subset)}
    toks = [f'{slot[i][0]}.{slot[i][1]}' if i in slot else '-' for i in range(nop)]
    return f'N {k} {flags:x} {ctrl:x} {exec_:x} {pattern} ' + ' '.join(toks)


# ---------------------------------------------------------------- build and run
def newer(target, sources):
    return not os.path.exists(target) or any(os.path.getmtime(s) > os.path.getmtime(target)
                                             for s in sources)


def build(work):
    """Generate the call adapters and build the harness; return its path."""
    rj, lib = os.environ['RJ'], os.environ['BUILD']
    os.makedirs(work, exist_ok=True)
    recs, mapping, modes = load_db()
    text = '\n'.join(['// SPDX-License-Identifier: MIT',
                      '// Generated by tools/gen_vectors.py (gen_wrappers.entry_table, direct calls);'
                      ' do not edit.',
                      '#include "rj_arith/rj_arith.h"', '#include "recorder.h"', '']
                     + gen_wrappers.entry_table(recs, mapping, modes, direct=True)) + '\n'
    entries = os.path.join(work, 'entries.cpp')
    if not os.path.exists(entries) or open(entries).read() != text:
        with open(entries, 'w') as f:
            f.write(text)
    flags = ['g++-13', '-std=gnu++20', '-O2', '-Wall', '-Wextra', '-Werror',
             f'-I{rj}/lib/arith/include', f'-I{rj}/lib/cpu/include',
             f'-I{path("tools", "record_tests")}', f'-I{path("oracle", "probe")}']
    objs = {os.path.join(work, 'entries.o'): [entries, path('tools', 'record_tests', 'recorder.h')],
            os.path.join(work, 'gen_vectors.o'): [path('oracle', 'gen', 'gen_vectors.cpp'),
                                                  path('tools', 'record_tests', 'reference.h'),
                                                  path('tools', 'record_tests', 'recorder.h'),
                                                  path('oracle', 'probe', 'probe_inputs.h')]}
    procs = [subprocess.Popen(flags + ['-c', srcs[0], '-o', obj]) for obj, srcs in objs.items()
             if newer(obj, srcs)]
    if any(p.wait() for p in procs):
        raise SystemExit('gen_vectors: harness compilation failed')
    exe = os.path.join(work, 'gen_vectors')
    archives = [f'{lib}/lib/arith/src/librj_arith.a', f'{lib}/lib/cpu/librj_cpu.a']
    if newer(exe, list(objs) + archives):
        subprocess.run(['g++-13'] + list(objs) + archives + ['-lm', '-o', exe], check=True)
    return exe


def run_job(exe, plan, out):
    with open(out, 'w') as f:
        p = subprocess.run([exe], input=plan, stdout=f, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise SystemExit(f'gen_vectors: harness failed on {out}: {p.stderr[-2000:]}')


def write_family(args):
    """Concatenate the raw parts of one family into its .jsonl.gz; return its summary."""
    family, parts, out = args
    stats, crashes, records = [], [], 0
    h = hashlib.sha256()  # uncompressed records
    with atomic_write(out) as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=6) as gz:
            for part in parts:
                with open(part, 'rb') as f:
                    for line in f:
                        if line.startswith(b'#stats '):
                            stats.append(json.loads(line[7:]))
                        elif line.startswith(b'#crash '):
                            crashes.append(json.loads(line[7:]))
                        else:
                            gz.write(line)
                            h.update(line)
                            records += 1
        gz_bytes = raw.tell()
    return family, {'records': records, 'content_sha256': h.hexdigest(),
                    'gz_bytes': gz_bytes}, stats, crashes


def content_sha256(p):
    """sha256 of the uncompressed contents of a .gz file, None when it does not decompress."""
    h = hashlib.sha256()
    try:
        with gzip.open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
    except (OSError, EOFError, zlib.error):
        return None
    return h.hexdigest()


def content_view(manifest):
    """The manifest without the fields that may change while the records do not."""
    m = json.loads(json.dumps(manifest))
    m['generator'].pop('inputs_sha256', None)
    m['generator'].pop('sources_sha256', None)  # manifests before inputs_sha256
    for f in m['files'].values():
        f.pop('gz_bytes', None)
    m['totals'].pop('bytes_gz', None)
    return m


def content_diff(a, b):
    """Human-readable differences between two content views."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k in ('files', 'records_by_entry') or a.get(k) == b.get(k):
            continue
        out.append(f'{k}: {json.dumps(a.get(k))[:200]} -> {json.dumps(b.get(k))[:200]}')
    for k in ('files', 'records_by_entry'):
        x, y = a.get(k, {}), b.get(k, {})
        diff = sorted(n for n in set(x) | set(y) if x.get(n) != y.get(n))
        for n in diff[:10]:
            out.append(f'{k}[{n}]: {json.dumps(x.get(n))} -> {json.dumps(y.get(n))}')
        if len(diff) > 10:
            out.append(f'{k}: {len(diff) - 10} more')
    return out


# ---------------------------------------------------------------- inventory and input fingerprints
def read_inventory(p):
    """The records of a JSON-lines inventory file, or the document of a JSON one. Every inventory
    read of the plan, the fills and the adapters goes through here."""
    with open(p) as f:
        if p.endswith('.jsonl'):
            return [json.loads(line) for line in f]
        return json.load(f)


def load_db():
    """gen_wrappers.load_db of inventory/db through read_inventory."""
    return gen_wrappers.load_db(path('inventory', 'db'), read=read_inventory)


def load_probe():
    """entry_probe records by entry."""
    return {r['entry']: r for r in read_inventory(path(ENTRY_PROBE))}


def upstream_commit():
    return read_inventory(path(UPSTREAM_LOCK))['rocm_systems']['commit']


def selected(ep, entries_re, family):
    """Whether an arithmetic entry_points record is in the selection (--entries, --family)."""
    return ((not entries_re or re.search(entries_re, ep['entry'])) and
            (not family or ep['family'] == family))


def load_infos(entries_re, family):
    recs, mapping, modes = load_db()
    probe = load_probe()
    return [Info(i, ep, mapping[ep['entry']], probe[ep['entry']], modes[ep['entry']])
            for i, ep in enumerate(recs) if selected(ep, entries_re, family)]


def path_tree(paths):
    """{key: subtree} of dotted paths; a subtree None is the whole value."""
    tree = {}
    for p in paths:
        *inner, last = p.split('.')
        node = tree
        for k in inner:
            if k in node and node[k] is None:
                break
            node = node.setdefault(k, {})
        else:
            node[last] = None
    return tree


def merge_trees(a, b):
    if a is None or b is None:
        return None
    out = dict(a)
    for k, t in b.items():
        out[k] = merge_trees(out[k], t) if k in out else t
    return out


def project(v, tree):
    """v restricted to a path_tree: the keys of a dict the tree names ('*' every key, a missing
    key stays missing), every element of a list under '*'; a value where the tree expects
    another container is kept whole."""
    if tree is None:
        return v
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            subs = [tree[s] for s in (k, '*') if s in tree]
            if subs:
                out[k] = project(x, subs[0] if len(subs) == 1 else merge_trees(*subs))
        return out
    if isinstance(v, list) and set(tree) == {'*'}:
        return [project(x, tree['*']) for x in v]
    return v


def sha256_json(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inputs_sha256(entries_re, family):
    """{"code": {file: sha256}, "data": {inventory file: sha256 of its projection}} of a
    selection (module docstring)."""
    code = {}
    for rel in CODE_INPUTS:
        with open(path(rel), 'rb') as f:
            code[rel] = hashlib.sha256(f.read()).hexdigest()
    trees = {rel: path_tree(paths) for rel, paths in DATA_INPUTS.items()}
    recs, mapping, modes = load_db()
    probe = load_probe()
    sel = [r for r in recs if selected(r, entries_re, family)]
    names = [r['entry'] for r in sel]
    proj = {
        ENTRY_POINTS: [project(r, trees[ENTRY_POINTS]) for r in sel],
        SEMANTIC_MAPPING: [[e, project(mapping.get(e), trees[SEMANTIC_MAPPING])] for e in names],
        ENTRY_MODES: [[e, [[m, project(r, trees[ENTRY_MODES])] for m, r in
                           sorted(modes.get(e, {}).items(), key=lambda x: json.dumps(x[0]))]]
                      for e in names],
        ENTRY_PROBE: [[e, project(probe.get(e), trees[ENTRY_PROBE])] for e in names],
        UPSTREAM_LOCK: project(read_inventory(path(UPSTREAM_LOCK)), trees[UPSTREAM_LOCK]),
    }
    return {'code': code, 'data': {rel: sha256_json(proj[rel]) for rel in DATA_INPUTS}}


def changed_inputs(recorded, current):
    """Names of the inputs whose fingerprints differ ("code F", "data F")."""
    if not (isinstance(recorded, dict) and all(isinstance(recorded.get(k), dict) for k in current)):
        return ['every input (the manifest records no input fingerprints)']
    return [f'{kind} {name}' for kind in current
            for name in sorted(set(recorded[kind]) | set(current[kind]))
            if recorded[kind].get(name) != current[kind].get(name)]


def generate(args, entries, family, seed, budget, manifest_path, previous):
    """Generate the selection into args.out and write its manifest; return (manifest, status).
    previous: the manifest whose files this run replaces, or None."""
    start = time.time()
    inputs = inputs_sha256(entries, family)
    exe = build(args.work)
    infos = load_infos(entries, family)
    if not infos:
        print('gen_vectors: no entry selected', file=sys.stderr)
        sys.exit(2)
    by_family, planned = {}, {}
    for info in infos:
        by_family.setdefault(info.family, []).append(info)
    raw_dir = tempfile.TemporaryDirectory(prefix='raw.', dir=args.work)
    raw = raw_dir.name
    jobs, parts = [], {}
    for fam, fis in sorted(by_family.items()):
        for k in range(0, len(fis), JOB_ENTRIES):
            text = []
            for info in fis[k:k + JOB_ENTRIES]:
                t, cats = plan_text(info, budget, seed)
                text.append(t)
                for c, n in cats.items():
                    planned[c] = planned.get(c, 0) + n
            out = os.path.join(raw, f'{fam}.{k // JOB_ENTRIES:05d}.jsonl')
            parts.setdefault(fam, []).append(out)
            jobs.append((''.join(text), out))
    plan_time = time.time() - start
    # Largest plans first (WMMA/MFMA operands make their jobs the slowest).
    jobs.sort(key=lambda j: -len(j[0]) * (2 if '_w64' in j[0] else 1))
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda j: run_job(exe, *j), jobs))
    run_time = time.time() - start - plan_time
    os.makedirs(args.out, exist_ok=True)
    written = {f'{fam}.jsonl.gz' for fam in parts}
    for name in (previous or {}).get('files', {}):
        p = os.path.join(args.out, name)
        if name not in written and FAMILY_FILE.fullmatch(name) and os.path.isfile(p):
            os.remove(p)
    work = [(fam, parts[fam], os.path.join(args.out, f'{fam}.jsonl.gz')) for fam in sorted(parts)]
    with multiprocessing.Pool(min(len(work), args.jobs)) as pool:
        results = pool.map(write_family, work)
    raw_dir.cleanup()
    files, by_entry, crashes, failed, totals = {}, {}, [], {}, {
        'records': 0, 'duplicate': 0, 'failed': 0, 'planned': 0, 'by_rc': {}, 'by_mode': {}}
    for fam, summary, stats, crash in results:
        files[f'{fam}.jsonl.gz'] = summary
        crashes += crash
        for s in stats:
            rec = {'total': s['kept'], 'by_mode': s['by_mode'], 'by_rc': s['by_rc'],
                   'planned': s['planned'], 'duplicate': s['duplicate']}
            if s['failed']:
                rec['failed'] = s['failed']
                for k, n in s['failed'].items():
                    failed[k] = failed.get(k, 0) + n
            by_entry[s['entry']] = rec
            totals['records'] += s['kept']
            totals['duplicate'] += s['duplicate']
            totals['failed'] += sum(s['failed'].values())
            totals['planned'] += s['planned']
            for key in ('by_rc', 'by_mode'):
                for k, n in s[key].items():
                    totals[key][k] = totals[key].get(k, 0) + n
        assert summary['records'] == sum(by_entry[s['entry']]['total'] for s in stats), fam
    totals['by_rc'] = dict(sorted(totals['by_rc'].items()))
    totals['by_mode'] = dict(sorted(totals['by_mode'].items()))
    totals['failed_by_reason'] = dict(sorted(failed.items()))
    totals['bytes_gz'] = sum(f['gz_bytes'] for f in files.values())
    totals['entries'] = len(infos)
    totals['entries_with_records'] = sum(1 for r in by_entry.values() if r['total'])
    manifest = {
        'format': MANIFEST_FORMAT,
        'upstream_commit': upstream_commit(),
        'reference': 'R(e, m): the pinned library at CPU level 0 (flags bits 3..0 = 0), default host '
                     'FP environment, separate operand storage, exact extents (reference.h)',
        'generator': {'name': 'tools/gen_vectors.py', 'version': VERSION,
                      'inputs_sha256': inputs, 'seed': seed, 'budget': budget,
                      'modes': list(SEM_MODES) + [RESERVED_MODE],
                      'selection': ({'entries': entries, 'family': family}
                                    if entries or family else None)},
        'files': dict(sorted(files.items())),
        'totals': totals,
        'planned_by_category': dict(sorted(planned.items())),
        'crashed': sorted(crashes, key=lambda c: c['entry']),
        'records_by_entry': dict(sorted(by_entry.items())),
    }
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with atomic_write(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=1, sort_keys=False)
        f.write('\n')
    total = time.time() - start
    print(f'gen_vectors: {len(infos)} entries, {totals["records"]:,} records '
          f'({totals["duplicate"]:,} duplicates, {totals["failed"]:,} failed calls, '
          f'{len(crashes)} crashed entries), {totals["bytes_gz"] / 1e6:.1f} MB gz in '
          f'{len(files)} files; plan {plan_time:.0f} s, run {run_time:.0f} s, total {total:.0f} s')
    return manifest, 1 if crashes else 0


def file_matches(item):
    p, want = item
    return content_sha256(p) == want


def check(args):
    """--check (module docstring); returns the exit status: 0 the manifest matches, 1 it does not,
    2 errors (main turns exceptions into 2)."""
    try:
        committed = json.load(open(args.manifest))
    except (OSError, ValueError) as e:
        print(f'gen_vectors: cannot read {args.manifest}: {e}', file=sys.stderr)
        return 2
    if not isinstance(committed, dict) or committed.get('format') != MANIFEST_FORMAT:
        fmt = committed.get('format') if isinstance(committed, dict) else None
        print(f'gen_vectors: {args.manifest} has format {fmt}, want {MANIFEST_FORMAT}: '
              f'regenerate it', file=sys.stderr)
        return 1
    g = committed['generator']
    if same_path(args.manifest, DEFAULT_MANIFEST) and g['selection'] is not None:
        print(f'gen_vectors: {args.manifest} describes a partial set ({g["selection"]}); it must '
              f'describe every entry', file=sys.stderr)
        return 1
    names = sorted(committed['files'])
    items = [(os.path.join(args.out, n), committed['files'][n]['content_sha256']) for n in names]
    with multiprocessing.Pool(max(1, min(len(items), args.jobs))) as pool:
        ok = pool.map(file_matches, items)
    stale = [n for n, k in zip(names, ok) if not k]
    if os.path.isdir(args.out):
        extra = sorted(n for n in os.listdir(args.out)
                       if n.endswith('.jsonl.gz') and n not in committed['files'])
        if extra:
            print(f'gen_vectors: warning: {args.out} holds files the manifest does not list: {extra}',
                  file=sys.stderr)
    sel = g['selection'] or {}
    changed = changed_inputs(g.get('inputs_sha256'),
                             inputs_sha256(sel.get('entries'), sel.get('family')))
    if not stale and not changed:
        print(f'gen_vectors: {len(names)} files in {args.out} and the inputs match {args.manifest}')
        return 0
    why = ([f'{len(stale)} missing or differing files ({", ".join(stale[:4])})'] if stale else []) + \
        ([f'inputs changed since the manifest was written: {", ".join(changed)}']
         if changed else [])
    print(f'gen_vectors: regenerating: {"; ".join(why)}')
    regenerated = os.path.join(args.work, 'check.manifest.json')
    new, status = generate(args, sel.get('entries'), sel.get('family'), g['seed'], g['budget'],
                           regenerated, committed)
    diff = content_diff(content_view(committed), content_view(new))
    if diff:
        print(f'gen_vectors: the regenerated records differ from {args.manifest} (new manifest: '
              f'{regenerated}' + (f'; changed inputs: {", ".join(changed)}' if changed else '') +
              '):', file=sys.stderr)
        for d in diff:
            print(f'  {d}', file=sys.stderr)
        return 1
    if status:
        print(f'gen_vectors: {len(new["crashed"])} entries crashed in the harness', file=sys.stderr)
        return 2
    if changed:
        print(f'gen_vectors: the regenerated records are identical to {args.manifest}, but it '
              f'records other input fingerprints ({", ".join(changed)}): install {regenerated} '
              f'over it (it differs only in the fingerprints and gzip sizes)', file=sys.stderr)
        return 1
    print(f'gen_vectors: regenerated records identical to {args.manifest}')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--entries', help='Python regular expression searched in entry names (re.search)')
    ap.add_argument('--family', help='only entries of this family')
    ap.add_argument('--budget', type=int, default=400, help='planned calls per entry')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--manifest', default=DEFAULT_MANIFEST)
    ap.add_argument('--work', default=path('build', 'oracle', 'gen'),
                    help='harness build directory (raw outputs go to a temporary directory in it)')
    ap.add_argument('--check', action='store_true',
                    help='verify --out against --manifest, regenerating when needed')
    args = ap.parse_args()
    if args.entries is not None:
        try:
            re.compile(args.entries)
        except re.error as e:
            ap.error(f'--entries {args.entries!r}: {e}')
    if args.family is not None:
        fams = {json.loads(line)['family'] for line in open(path('inventory', 'db', 'entry_points.jsonl'))}
        if args.family not in fams:
            ap.error(f'--family {args.family!r} is not one of {", ".join(sorted(fams))}')
    if args.budget < 1 or args.jobs < 1:
        ap.error('--budget and --jobs must be positive')
    upstream = [path('vectors', 'upstream')] + [p for p in [os.environ.get('UPSTREAM_VECTORS')] if p]
    if any(same_path(args.out, u) for u in upstream):
        ap.error(f'--out {args.out} is the upstream (V1) vector directory')
    if args.check:
        if args.entries or args.family:
            ap.error('--check takes the selection from the manifest')
        try:
            return check(args)
        except SystemExit as e:
            if e.code is None or isinstance(e.code, int):
                raise
            print(e.code, file=sys.stderr)
        except Exception:  # noqa: BLE001  (fail closed: any error is exit 2, not a match)
            traceback.print_exc()
        return 2
    if (args.entries or args.family) and (same_path(args.out, DEFAULT_OUT) or
                                          same_path(args.manifest, DEFAULT_MANIFEST)):
        ap.error('--entries/--family generate a partial set: pass --out and --manifest outside '
                 'vectors/oracle and inventory/oracle_vectors.manifest.json (the full set)')
    try:
        previous = json.load(open(args.manifest))
    except (OSError, ValueError):
        previous = None
    return generate(args, args.entries, args.family, args.seed, args.budget, args.manifest,
                    previous)[1]


if __name__ == '__main__':
    sys.exit(main())
