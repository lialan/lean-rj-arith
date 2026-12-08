#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/Graphics.lean: the mirrors of the graphics unit (src/graphics: cube.cpp,
mullit.cpp, interp32.cpp, interp16.cpp, interp_gfx10.cpp, image_lod.cpp, bvh.cpp).

The entries are every entry of inventory/db/semantic_mapping.jsonl defined in one of those files,
except the two sampler utilities of image_lod.cpp (UTILITIES), which are not
`int f(uint64_t flags, ...)` entry points and have no mirror. Every `rj_arith_*` definition of
the files must have an inventory row, the unit's directory must have no other source file, and
each row must have the fields the generator reads (REQUIRED). Per entry the generator takes from
the inventory the NaN freedom of each mode (`modes[m].nan_freedom`), the element format and
register count of `d` (`operands.outputs[d].nan_layout`, `write_extent`), the status output (MULLIT
only), the mnemonic and the wave width; from the pinned upstream source the definition's line
range (from `defined_at` to the closing brace) and its body, which must have one of the shapes of
its file (SHAPES; whitespace-normalised, `re.fullmatch`): the shape gives the kernel and its
template arguments, which are cross-checked against the entry name and the inventory row. It
emits one mirror per entry, its complete-frame theorem and the unit registry.

NaN freedom (docs/SPEC.md §3): mode 0 must be `loose`; modes 1 and 7 `loose`, `none`, `unknown` or
absent; modes 2 and 3 `none` or absent; exactly these modes, each a record (a missing or extra mode
is an error). `unknown` and absent are bit-exact. Any other value is an error. MODE1_OVERRIDES
replaces the inventory's mode-1 value (and rule) for the entries listed there (each cited; an
override whose inventory row changed is an error). The resulting loose modes must be the ones
the body shape implies (LOOSE_MODES): [0] for the strict-resolving entries, [0, 1] for the
loose-only VOP3 entries (their mode 1 runs a loose model or is NaN-free because strict rejects
every call), [0, 1, 7] for GET_LOD and BVH (every accepted mode runs the loose model).

Usage: graphics_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/Graphics.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository): the output file and the inventory
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory, upstream
or parse errors (any other failure too: exit status 1 only means a difference).
"""
import difflib
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'Graphics.lean')
PREFIX = 'emulation/rocjitsu/'
SRC = 'emulation/rocjitsu/lib/arith/src/graphics/'
FILES = ['cube.cpp', 'mullit.cpp', 'interp32.cpp', 'interp16.cpp', 'interp_gfx10.cpp',
         'image_lod.cpp', 'bvh.cpp']
TITLES = {'cube.cpp': 'Cube-map operations',
          'mullit.cpp': 'Lit multiply',
          'interp32.cpp': 'RDNA3/RDNA4 FP32 interpolation',
          'interp16.cpp': 'RDNA3/RDNA4 mixed FP16/FP32 interpolation',
          'interp_gfx10.cpp': 'gfx10 interpolation',
          'image_lod.cpp': 'Level of detail',
          'bvh.cpp': 'Ray intersection'}
# The sampler utilities: inventory rows without a mirror (their kernels are
# `RjArith.Amdgpu.Graphics.imageFootprint` and `mipFraction`).
UTILITIES = {'rj_arith_detail_image_footprint': 'image_lod.cpp',
             'rj_arith_detail_image_mip_fraction': 'image_lod.cpp'}
MIRRORS = 64

# Accepted inventory `nan_freedom` values per mode (None: absent).
ACCEPTED = {'0': {'loose'},
            '1': {'loose', 'none', 'unknown', None},
            '2': {'none', None},
            '3': {'none', None},
            '7': {'loose', 'none', 'unknown', None}}

# Mode-1 overrides of the inventory: entry -> ((inventory value, inventory rule) it replaces,
# new value, reason, upstream citations (file, lines)).
_INTERP_UNQUALIFIED = (
    '`loose_only` rejects strict for every call, so mode 1 is NaN-free (docs/SPEC.md §3); the '
    'inventory\'s `unknown` (`closure-differs`) is CPU level 0 running the bit-exact mixed FMA '
    'in mode 1 while the x86-64-v3/v4 paths run loose kernels',
    [('interp_gfx10.cpp', '90-95'), ('interp_gfx10.cpp', '242-251'),
     ('interp_gfx10.cpp', '165-172')])
MODE1_OVERRIDES = {}
for _op in ('p1', 'p2'):
    for _w in ('32', '64'):
        MODE1_OVERRIDES[f'rj_arith_v_interp_{_op}_f32_w{_w}_gfx10'] = (
            ('unknown', 'closure-differs'), 'loose') + _INTERP_UNQUALIFIED

# The loose modes each kind of entry must have (after MODE1_OVERRIDES).
LOOSE_MODES = {'strict': [0], 'lenient': [0, 1], 'every': [0, 1, 7]}


class GenError(Exception):
    pass


def freedom(entry, modes):
    """The loose modes of an entry (sorted), after MODE1_OVERRIDES."""
    if not isinstance(modes, dict) or not all(isinstance(v, dict) for v in modes.values()):
        raise GenError(f'{entry}: malformed modes {modes!r}')
    for m in modes:
        if m not in ACCEPTED:
            raise GenError(f'{entry}: unexpected mode {m}')
    missing = sorted(set(ACCEPTED) - set(modes))
    if missing:
        raise GenError(f'{entry}: inventory modes lack mode {", ".join(missing)}')
    nf = {m: modes[m].get('nan_freedom') for m in ACCEPTED}
    if entry in MODE1_OVERRIDES:
        (old, rule), new = MODE1_OVERRIDES[entry][:2]
        found = (nf['1'], modes['1'].get('nan_freedom_rule'))
        if found != (old, rule):
            raise GenError(f'{entry}: mode-1 override expects inventory value {(old, rule)!r}, '
                           f'found {found!r}')
        nf['1'] = new
    for m, v in nf.items():
        if not (v is None or isinstance(v, str)) or v not in ACCEPTED[m]:
            raise GenError(f'{entry}: unexpected mode {m} NaN freedom {v!r}')
    return sorted(int(m) for m, v in nf.items() if v == 'loose')


def normalise(text):
    """Whitespace-normalised C++: runs of whitespace become one space, none inside parentheses."""
    text = re.sub(r'\s+', ' ', text).strip()
    return text.replace('( ', '(').replace(' )', ')')


STRICT = ('flags = rocjitsu::arith::resolve_compatibility(flags, '
          'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT); if (int error = '
          'rocjitsu::arith::validate_semantics(flags)) { return error; } ')
LOOSE_ONLY = ('const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK) == '
              'RJ_ARITH_SEMANTICS_COMPATIBILITY; if (int error = '
              'rocjitsu::arith::loose_only(flags, /*status_operand=*/true)) { return error; } ')
MODE_WORD = 'if (instruction_flags >> 32) { return RJ_ARITH_ERROR_INVALID_FLAGS; } '
VOP3 = re.escape('(flags, exec_mask, instruction_flags, d, a, b, c)')
B = '(true|false)'

# The body shapes of each file (normalised bodies, `re.fullmatch`).
SHAPES = {
    'cube.cpp': [('cube', re.compile(
        r'\{ ' + re.escape(STRICT) + r'return (execute|execute_wave64)'
        r'<rocjitsu::arith::Cube::(Id|Sc|Tc|Ma)(, true)?>' + VOP3 + r'; \}'))],
    'mullit.cpp': [
        ('mullitStrict', re.compile(
            r'\{ ' + re.escape(STRICT) + rf'return (run|run_wave64)<{B}>' +
            re.escape('(flags, exec_mask, instruction_flags, d, a, b, c, ') +
            r'(\w+), rocjitsu::arith::is_exact\(flags\)\); \}')),
        ('mullitLenient', re.compile(
            r'\{ ' + re.escape(LOOSE_ONLY) + rf'return (run|run_wave64)<{B}>' +
            re.escape('(flags, exec_mask, instruction_flags, d, a, b, c, ') +
            r'(\w+), compatibility\); \}'))],
    'interp32.cpp': [('interp32', re.compile(
        r'\{ ' + re.escape(STRICT + MODE_WORD) + rf'return (run|run_wave64)<{B}>' + VOP3 +
        r'; \}'))],
    'interp16.cpp': [('interp16', re.compile(
        r'\{ ' + re.escape(STRICT + MODE_WORD) + rf'return (run|run_wave64)<{B}, {B}>' + VOP3 +
        r'; \}'))],
    'interp_gfx10.cpp': [('interpGfx10', re.compile(
        r'\{ return interpolate<Stage::(Mov|P1|P2|P1LL|P1LV|P2Half), (32|64), ' + B +
        rf'(?:, {B})?>' + VOP3 + r'; \}'))],
    'image_lod.cpp': [('lod', re.compile(
        rf'\{{ return get_lod<(32|64), {B}>' +
        re.escape('(flags, exec_mask, instruction_flags, d, quad_inputs, controls)') + r'; \}'))],
    'bvh.cpp': [('bvh', re.compile(
        r'\{ return execute<(32|64)>' +
        re.escape('(flags, exec_mask, instruction_flags, d, nodes, node_stride, fetch_mask, '
                  'rays, controls)') + r'; \}'))],
}

STAGES = {'Mov': 'mov', 'P1': 'p1', 'P2': 'p2', 'P1LL': 'p1ll', 'P1LV': 'p1lv',
          'P2Half': 'p2Half'}
# gfx10 interpolation: target suffix and stage -> (qualified, unfused).
GFX10 = {('gfx10', 'P1'): (False, False), ('gfx10', 'P2'): (False, False),
         ('gfx1010', 'P1'): (True, True), ('gfx1010', 'P2'): (True, True),
         ('gfx1030', 'P1'): (True, False), ('gfx1030', 'P2'): (True, False),
         ('gfx10', 'Mov'): (True, False), ('gfx10', 'P1LL'): (True, False),
         ('gfx10', 'P1LV'): (True, False), ('gfx10', 'P2Half'): (True, False)}


def lean_bool(b):
    return 'true' if b else 'false'


def name_parts(name):
    m = re.fullmatch(r'rj_arith_(v|image)_(\w+?)_w(32|64)(?:_(gfx\w+))?', name)
    if not m:
        raise GenError('unparsable entry name ' + name)
    return m[2], int(m[3]), m[4]


def parse_body(fn, name, body):
    """The kernel of an entry from its normalised body: a dict with `kind`, `wave`, `kernel`
    (fully qualified Lean application), `lenient` (loose mode policy key), `halfOut`, `status`,
    `regs` and `gfx10` (GET_LOD)."""
    for kind, shape in SHAPES[fn]:
        m = shape.fullmatch(body)
        if m:
            break
    else:
        raise GenError(f'{name}: {SRC}{fn} body has no known shape: {body}')
    op, wave, target = name_parts(name)
    info = {'kind': kind, 'halfOut': False, 'status': None, 'regs': 1, 'policy': 'strict'}
    k = 'Amdgpu.Graphics.'
    if kind == 'cube':
        info['wave'] = 64 if m[1] == 'execute_wave64' else 32
        cop, rdna3 = m[2].lower(), m[3] is not None
        if op != f'cube{cop}_f32' or rdna3 != (target is None) or target not in (None, 'gfx12'):
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        info['kernel'] = (f'{k}{"cubeEntry" if info["wave"] == 32 else "cubeEntryWave64"} '
                          f'.{cop} {lean_bool(rdna3)}')
    elif kind in ('mullitStrict', 'mullitLenient'):
        info['wave'] = 64 if m[1] == 'run_wave64' else 32
        rdna3 = m[2] == 'true'
        lenient = kind == 'mullitLenient'
        if op != 'mullit_f32' or (rdna3, lenient) != {
                None: (True, False), 'gfx12': (False, False), 'gfx1250': (False, True),
                'gfx10': (True, True), 'gfx1150': (True, True)}.get(target):
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        info['status'] = m[3]
        info['policy'] = 'lenient' if lenient else 'strict'
        info['kernel'] = (f'{k}{"mullitEntry" if info["wave"] == 32 else "mullitEntryWave64"} '
                          f'{lean_bool(rdna3)} {lean_bool(lenient)}')
    elif kind == 'interp32':
        info['wave'] = 64 if m[1] == 'run_wave64' else 32
        p2 = m[2] == 'true'
        if op != ('interp_p2_f32' if p2 else 'interp_p10_f32') or target is not None:
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        entry = 'interp32Entry' if info['wave'] == 32 else 'interp32EntryWave64'
        info['kernel'] = f'{k}{entry} {lean_bool(p2)}'
    elif kind == 'interp16':
        info['wave'] = 64 if m[1] == 'run_wave64' else 32
        p2, rtz = m[2] == 'true', m[3] == 'true'
        want = f'interp_{"p2" if p2 else "p10"}{"_rtz" if rtz else ""}_f16_f32'
        if op != want or target is not None:
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        info['halfOut'] = p2
        entry = 'interp16Entry' if info['wave'] == 32 else 'interp16EntryWave64'
        info['kernel'] = f'{k}{entry} {lean_bool(p2)} {lean_bool(rtz)}'
    elif kind == 'interpGfx10':
        stage, info['wave'] = m[1], int(m[2])
        qualified, unfused = m[3] == 'true', m[4] == 'true'
        want = {'Mov': 'interp_mov_f32', 'P1': 'interp_p1_f32', 'P2': 'interp_p2_f32',
                'P1LL': 'interp_p1ll_f16', 'P1LV': 'interp_p1lv_f16',
                'P2Half': 'interp_p2_f16'}[stage]
        if op != want or GFX10.get((target, stage)) != (qualified, unfused):
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        if stage == 'Mov':
            info['kind'] = 'interpMov'
        info['halfOut'] = stage == 'P2Half'
        info['policy'] = 'strict' if qualified else 'lenient'
        entry = 'interpGfx10Entry' if info['wave'] == 32 else 'interpGfx10EntryWave64'
        info['kernel'] = (f'{k}{entry} .{STAGES[stage]} {lean_bool(qualified)} '
                          f'{lean_bool(unfused)}')
    elif kind == 'lod':
        info['wave'], gfx10 = int(m[1]), m[2] == 'true'
        if op != 'get_lod' or (target == 'gfx10') != gfx10 or target not in (None, 'gfx10'):
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        info['gfx10'], info['regs'], info['policy'] = gfx10, 2, 'every'
        info['kernel'] = f'{k}getLod {lean_bool(gfx10)}'
    else:
        info['wave'] = int(m[1])
        if op != 'bvh_intersect_ray' or target is not None:
            raise GenError(f'{name}: body {m[0]!r} does not match the entry name')
        info['regs'], info['policy'] = 4, 'every'
        info['kernel'] = f'{k}bvhIntersect'
    if info['wave'] != wave:
        raise GenError(f'{name}: body wave {info["wave"]} differs from the name')
    info['target'] = target
    return info


def check_outputs(name, r, info):
    """Cross-check the inventory row's outputs with the body shape."""
    outs = r['operands']['outputs']
    d = [o for o in outs if o['name'] == 'd']
    if len(d) != 1 or d[0]['role'] != 'vgpr_out':
        raise GenError(f'{name}: expected one VGPR output d')
    fmt = d[0]['nan_layout']['format']
    want = {'cube': 'f32', 'mullitStrict': 'f32', 'mullitLenient': 'f32', 'interp32': 'f32',
            'interp16': 'f32', 'interpGfx10': 'f32', 'interpMov': 'f32', 'lod': 'unknown',
            'bvh': 'unknown'}[info['kind']]
    if info['halfOut']:
        want = 'f16'
    if fmt != want:
        raise GenError(f'{name}: d format {fmt!r}, expected {want!r}')
    if d[0]['write_extent'] != [info['regs'], info['wave']]:
        raise GenError(f'{name}: d write extent {d[0]["write_extent"]!r}, expected '
                       f'{[info["regs"], info["wave"]]!r}')
    if r['wave'] != info['wave']:
        raise GenError(f'{name}: inventory wave {r["wave"]!r} differs from the body')
    others = [(o['name'], o['role']) for o in outs if o['name'] != 'd']
    want = [(info['status'], 'status_out')] if info['status'] else []
    if others != want:
        raise GenError(f'{name}: unexpected outputs {others!r}')


REQUIRED = ('modes', 'operands', 'mnemonic', 'wave', 'utility')  # and entry, defined_at


def definitions(rj):
    """file -> its lines and the names of its `rj_arith_*` definitions (any line at column 0
    that names one); the unit's directory has no other source file."""
    sources = {}
    src_dir = os.path.join(rj, SRC[len(PREFIX):])
    extra = sorted(f for f in os.listdir(src_dir) if f.endswith('.cpp') and f not in FILES)
    if extra:
        raise GenError(f'{SRC}: source files outside the unit: {", ".join(extra)}')
    for fn in FILES:
        with open(os.path.join(src_dir, fn)) as src:
            lines = src.read().split('\n')
        names = [m[1] for m in (re.match(r'[A-Za-z].*\b(rj_arith_\w+)\(', line)
                                for line in lines) if m]
        sources[fn] = (lines, names)
    return sources


def load_entries(rj, root):
    """The mirrored entries: file, definition span, parsed body, loose modes, mnemonic."""
    sources = definitions(rj)
    rows = {}
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if not isinstance(r, dict) or not all(isinstance(r.get(k), str)
                                                  for k in ('entry', 'defined_at')):
                raise GenError(f'inventory row without entry or defined_at: {line.strip()[:80]!r}')
            if r['defined_at'].startswith(SRC):
                name = r['entry']
                if name in rows:
                    raise GenError(f'{name}: duplicate inventory row')
                rows[name] = r
    for fn, (_, names) in sources.items():
        for name in names:
            if name not in rows:
                raise GenError(f'{name}: {SRC}{fn} defines it, the inventory has no row')
    out = {}
    utilities = set()
    for name, r in rows.items():
        lack = [k for k in REQUIRED if k not in r]
        if lack:
            raise GenError(f'{name}: inventory row lacks {", ".join(lack)}')
        path, _, at = r['defined_at'].rpartition(':')
        fn = path[len(SRC):]
        if r['utility'] is not (name in UTILITIES):
            raise GenError(f'{name}: inventory utility {r["utility"]!r} contradicts UTILITIES')
        if name in UTILITIES:
            if UTILITIES[name] != fn:
                raise GenError(f'{name}: utility defined in {fn}, expected {UTILITIES[name]}')
            utilities.add(name)
            continue
        if fn not in FILES:
            raise GenError(f'{name}: defined in {path}, outside the unit')
        lines = sources[fn][0]
        s = int(at)
        if not 1 <= s <= len(lines) or not re.match(rf'\w+ {re.escape(name)}\(', lines[s - 1]):
            raise GenError(f'{name}: {path}:{s} does not define it')
        k = s - 1
        while k < len(lines) and lines[k] != '}':
            k += 1
        if k == len(lines):
            raise GenError(f'{name}: no closing brace after {path}:{s}')
        text = normalise('\n'.join(lines[s - 1:k + 1]))
        if '{' not in text:
            raise GenError(f'{name}: no body at {path}:{s}')
        info = parse_body(fn, name, text[text.index('{'):])
        check_outputs(name, r, info)
        loose = freedom(name, r['modes'])
        if loose != LOOSE_MODES[info['policy']]:
            raise GenError(f'{name}: loose modes {loose} (after overrides), expected '
                           f'{LOOSE_MODES[info["policy"]]} for its body')
        if name in MODE1_OVERRIDES and info['policy'] != 'lenient':
            raise GenError(f'{name}: mode-1 override on a strict-resolving entry')
        info.update({'file': fn, 'span': [s, k + 1], 'loose': loose, 'mnemonic': r['mnemonic']})
        out[name] = info
    if utilities != set(UTILITIES):
        raise GenError(f'missing utilities {sorted(set(UTILITIES) - utilities)}')
    if len(out) != MIRRORS:
        raise GenError(f'{len(out)} mirrored entries, expected {MIRRORS}')
    for name in MODE1_OVERRIDES:
        if name not in out:
            raise GenError(f'override of {name}, which is not an entry')
    return out


HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/graphics_mirrors.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Amdgpu.Graphics.Cube
import RjArith.Amdgpu.Graphics.Mullit
import RjArith.Amdgpu.Graphics.Interp
import RjArith.Amdgpu.Graphics.ImageLod
import RjArith.Amdgpu.Graphics.Bvh

/-!
# Graphics mirrors

Entry-point mirrors of `src/graphics` (declared in `rj_arith_graphics.h`): the cube-map
operations (`cube.cpp`), lit multiply (`mullit.cpp`), parameter interpolation
(`interp32.cpp`, `interp16.cpp`, `interp_gfx10.cpp`), `IMAGE_GET_LOD` (`image_lod.cpp`) and
`IMAGE_BVH_INTERSECT_RAY` (`bvh.cpp`). The kernels are in `RjArith.Amdgpu.Graphics`. The two
sampler utilities of `image_lod.cpp` (`rj_arith_detail_image_footprint`,
`rj_arith_detail_image_mip_fraction`) are not `int f(uint64_t flags, ...)` entry points and have
no mirror; their kernels are `imageFootprint` and `mipFraction`.

NaN freedom (docs/SPEC.md §3, `inventory/db/semantic_mapping.jsonl` `nan_freedom`): the written
lanes of a binary32 destination are free on calls that run a loose model (`looseCall`): mode 0,
and mode 1 of the loose-only entries (their strict mode is rejected, so every mode-1 call
qualifies). Every other call is bit-exact: the exact modes and Compatibility run integer or
exact models (Compatibility of the loose-only MULLIT entries runs the exact model, not the
loose one). The unqualified gfx10 `P1`/`P2` interpolation entries are loose-only as well: their
strict mode is rejected for every call (`loose_only`, `interp_gfx10.cpp:90-95`), so mode 1 is
NaN-free although the inventory records it as `unknown` (`closure-differs`: CPU level 0 forwards
it to the bit-exact mixed FMA model, `interp_gfx10.cpp:242-251`, while the x86-64-v3/v4 paths run
loose kernels, `:165-172`); their Compatibility stays bit-exact. A binary16
destination half (`V_INTERP_P2_F16_F32`, gfx10 `V_INTERP_P2_F16`) frees only the half HIGH_D
selects; the other half is preserved and exact. GET_LOD and BVH are loose-only and every mode
they accept (0, 1 and 7) runs the loose model, so every successful call is NaN-free: both GET_LOD
words are binary32; of a BVH lane only the binary32 words are free (the distance pair of an
intersected triangle, all four words with barycentrics), never child pointers, primitive IDs or
hit flags.

Generated by `tools/gen/graphics_mirrors.py` from the inventory (per-mode `nan_freedom`, the `d`
layout, status outputs) and the pinned upstream sources (entry spans; each body's shape gives the
kernel and its template arguments). The loose modes of every entry must match its body (strict
resolving: mode 0; loose-only VOP3: modes 0 and 1; GET_LOD and BVH: 0, 1 and 7); the unqualified
gfx10 `P1`/`P2` mode-1 value is the generator's cited `MODE1_OVERRIDES`.

Each mirror has a frame equation on complete frames: the VOP3 mirrors through `frame_simp`, the
GET_LOD and BVH mirrors through `lodMirror_eq` and `bvhMirror_eq` on the complete frames
`lodFrame` and `bvhFrame` (the BVH equation needs a node array holding every node a lane reads).
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace Graphics

/-- Whether a call runs a loose model: mode 0, or mode 1 of a `lenient` (loose-only) entry.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-23 @ e74d2436 -/
def looseCall (flags : BitVec 64) (lenient : Bool := false) : Bool :=
  let s := flags &&& semanticsMask
  s == semLoose || (lenient && s == semBestEffort)

/-- A binary32 destination of `n` lanes, its written lanes free when `free`.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:93-98 @ e74d2436 -/
def f32Out {n : Nat} (name : String) (free : Bool) (exec : BitVec n) (d : Vgpr n) : Output n :=
  .vgprs { name, layout := ⟨.f32, 1⟩, rep := #v[d],
           free := if free then Freedom.written exec fun _ => true else Freedom.exact }

/-- The result of a three-source entry with one binary32 destination `d`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:93-98 @ e74d2436 -/
def vop3Out {n : Nat} (flags : BitVec 64) (exec : BitVec n) (d : Vgpr n) : MirrorOut :=
  ⟨n, [f32Out "d" (looseCall flags) exec d]⟩

/-- A three-source graphics kernel of `n` lanes: flags, instruction flags, EXEC, D, A, B, C.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:343-346 @ e74d2436 -/
abbrev Kernel3 (n : Nat) :=
  BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Vgpr n → Vgpr n → Except RjError (Vgpr n)

/-- The mirror of a cube entry of `n` lanes.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:187-197 @ e74d2436 -/
def cubeMirror (n : Nat) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n)
    (← f.vgpr "c" n)
  return vop3Out f.flags exec d

/-- The result of a MULLIT entry: `d` (free on loose calls) and the unchanged status word.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:147-151 @ e74d2436 -/
def mullitOut {n : Nat} (statusName : String) (lenient : Bool) (flags : BitVec 64)
    (old : BitVec 32) (exec : BitVec n) (d : Vgpr n) : MirrorOut :=
  ⟨n, [f32Out "d" (looseCall flags lenient) exec d, .status statusName old]⟩

/-- The mirror of a MULLIT entry of `n` lanes with status word `statusName`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:234-244 @ e74d2436 -/
def mullitMirror (n : Nat) (statusName : String) (lenient : Bool) (k : Kernel3 n) : Mirror :=
  fun f => do
    let status ← f.word statusName 32
    let exec ← f.exec n
    let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n)
      (← f.vgpr "b" n) (← f.vgpr "c" n)
    return mullitOut statusName lenient f.flags status exec d

/-- A binary16 destination of `n` lanes whose half `high` (element 1) or low (element 0) is
written; that element of active lanes is free when `free`.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:223-226 @ e74d2436 -/
def f16HalfOut {n : Nat} (name : String) (free high : Bool) (exec : BitVec n) (d : Vgpr n) :
    Output n :=
  .vgprs { name, layout := ⟨.f16, 1⟩, rep := #v[d],
           free := if free then Freedom.written exec fun e => e == if high then 1 else 0
             else Freedom.exact }

/-- The result of an interpolation entry: binary32 `d`, or (`halfOut`) the binary16 half of `d`
that HIGH_D of the instruction flags selects; free on loose calls (`looseCall flags lenient`:
`lenient` for the loose-only unqualified gfx10 `P1`/`P2` entries, whose mode 1 is NaN-free).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:88-90 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:223-226 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:90-95 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:165-172 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:242-251 @ e74d2436 -/
def interpOut {n : Nat} (halfOut lenient : Bool) (flags inst : BitVec 64) (exec : BitVec n)
    (d : Vgpr n) : MirrorOut :=
  if halfOut then ⟨n, [f16HalfOut "d" (looseCall flags lenient) (inst &&& aluHighD != 0) exec d]⟩
  else ⟨n, [f32Out "d" (looseCall flags lenient) exec d]⟩

/-- The mirror of an interpolation entry of `n` lanes (`halfOut`: a binary16 destination half;
`lenient`: mode 1 is NaN-free, `interpOut`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:108-120 @ e74d2436 -/
def interpMirror (n : Nat) (halfOut lenient : Bool) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let d ← k f.flags inst exec (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n) (← f.vgpr "c" n)
  return interpOut halfOut lenient f.flags inst exec d

/-- The mirror of a gfx10 `V_INTERP_MOV_F32` entry of `n` lanes: B and C (absent from the frame)
are never read, so the kernel gets zero registers for them.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:331-337 @ e74d2436 -/
def interpMovMirror (n : Nat) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n)
    (Vector.replicate n 0) (Vector.replicate n 0)
  return vop3Out f.flags exec d

/-- Decode an `rj_arith_image_gradients` record.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/image_footprint.h:13-18 @ e74d2436 -/
def readGradients (g : Frame) : Except RjError Amdgpu.Graphics.Gradients := do
  return ⟨← g.elems "dx" 64 3, ← g.elems "dy" 64 3, ← g.elems "rounding" 32 4,
    ← g.word "unbounded" 32⟩

/-- Decode an `rj_arith_image_lod_controls` record.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:21-25 @ e74d2436 -/
def readLodControls (c : Frame) : Except RjError Amdgpu.Graphics.LodControls := do
  return { extents := ← c.elems "extents" 32 3, dimensions := ← c.word "dimensions" 32,
           maxAnisotropy := ← c.word "max_anisotropy" 32, bias := ← c.word "bias" 64,
           minLod := ← c.word "min_lod" 64, maxLod := ← c.word "max_lod" 64,
           residentMinLod := ← c.word "resident_min_lod" 64,
           firstLevel := ← c.word "first_level" 32, lastLevel := ← c.word "last_level" 32,
           mipFilter := ← c.word "mip_filter" 32, perfMip := ← c.word "perf_mip" 32,
           perfMod := ← c.word "perf_mod" 32 }

/-- The operands of a GET_LOD entry of `n` lanes: D (two VGPRs), the derivative records of the
quads with an active lane (upstream reads no others; they are zero records here) and the
controls.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:46-53 @ e74d2436 -/
def lodOperands (n : Nat) (f : Frame) (exec : BitVec n) :
    Except RjError (Vector (Vgpr n) 2 × Array Amdgpu.Graphics.Gradients ×
      Amdgpu.Graphics.LodControls) := do
  let d ← f.vgprs "d" n 2
  let items ← f.structs "quad_inputs" (n / 4)
  let quads ← (List.finRange (n / 4)).mapM fun q =>
    if Amdgpu.Graphics.quadActive exec q.val then readGradients items[q] else pure .zero
  return (d, quads.toArray, ← readLodControls (← f.struct "controls"))

/-- The result of a GET_LOD entry: D as two binary32 words per lane, the active lanes free (every
successful call runs the loose model).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:74-79 @ e74d2436 -/
def lodOut {n : Nat} (exec : BitVec n) (d : Vector (Vgpr n) 2) : MirrorOut :=
  ⟨n, [.vgprs { name := "d", layout := ⟨.f32, 2⟩, rep := d,
                free := Freedom.written exec fun _ => true }]⟩

/-- The mirror of a GET_LOD entry of `n` lanes (`gfx10`: the gfx10 mip policy): decode
(`lodOperands`), then `getLod`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:33-81 @ e74d2436 -/
def lodMirror (n : Nat) (gfx10 : Bool) : Mirror := fun f => do
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let (d, quads, control) ← lodOperands n f exec
  lodOut exec <$>
    Amdgpu.Graphics.getLod gfx10 f.flags inst exec d (fun q => quads.getD q .zero) control

/-- `l.mapM f` of an `Except` function that succeeds with `g x` on every element.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:46-53 @ e74d2436 -/
theorem mapM_ok {α β : Type} {f : α → Except RjError β} (g : α → β) :
    ∀ (l : List α), (∀ x ∈ l, f x = .ok (g x)) → l.mapM f = .ok (l.map g)
  | [], _ => rfl
  | x :: xs, h => by
    simp only [List.mapM_cons, h x (by simp), mapM_ok g xs (fun y hy => h y (by simp [hy]))]
    rfl

/-- The fields of a complete `rj_arith_image_gradients` record (`readGradients_fields`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/image_footprint.h:13-18 @ e74d2436 -/
def gradientsFields (g : Amdgpu.Graphics.Gradients) : List (String × Operand) :=
  [("dx", .ofElems g.dx), ("dy", .ofElems g.dy), ("rounding", .ofElems g.rounding),
   ("unbounded", .ofWord g.unbounded)]

theorem readGradients_fields (g : Amdgpu.Graphics.Gradients) :
    readGradients { operands := gradientsFields g } = .ok g := by
  cases g
  frame_simp [readGradients, gradientsFields]

/-- The fields of a complete `rj_arith_image_lod_controls` record (`readLodControls_fields`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:21-25 @ e74d2436 -/
def lodControlsFields (c : Amdgpu.Graphics.LodControls) : List (String × Operand) :=
  [("extents", .ofElems c.extents), ("dimensions", .ofWord c.dimensions),
   ("max_anisotropy", .ofWord c.maxAnisotropy), ("bias", .ofWord c.bias),
   ("min_lod", .ofWord c.minLod), ("max_lod", .ofWord c.maxLod),
   ("resident_min_lod", .ofWord c.residentMinLod), ("first_level", .ofWord c.firstLevel),
   ("last_level", .ofWord c.lastLevel), ("mip_filter", .ofWord c.mipFilter),
   ("perf_mip", .ofWord c.perfMip), ("perf_mod", .ofWord c.perfMod)]

theorem readLodControls_fields (c : Amdgpu.Graphics.LodControls) :
    readLodControls { operands := lodControlsFields c } = .ok c := by
  cases c
  frame_simp [readLodControls, lodControlsFields]

/-- The derivative records `getLod` sees for the records `quads`: those of the quads with an active
lane, zero records for the others (`lodOperands`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:46-53 @ e74d2436 -/
def lodQuads {n : Nat} (exec : BitVec n) (quads : Vector Amdgpu.Graphics.Gradients (n / 4))
    (q : Nat) : Amdgpu.Graphics.Gradients :=
  if h : q < n / 4 then (if Amdgpu.Graphics.quadActive exec q then quads[q] else .zero) else .zero

/-- A complete GET_LOD frame of `n` lanes: D, one derivative record per quad, the controls.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:37-50 @ e74d2436 -/
def lodFrame {n : Nat} (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) 2)
    (quads : Vector Amdgpu.Graphics.Gradients (n / 4)) (control : Amdgpu.Graphics.LodControls) :
    Frame :=
  .complete flags (some inst) (some exec.toNat)
    [("d", .ofVgprs d), ("quad_inputs", .structs (quads.map gradientsFields).toArray),
     ("controls", .struct (lodControlsFields control))]

/-- On a complete frame, a GET_LOD mirror is `getLod` on the frame's operands (inactive quads'
records read as zero, `lodQuads`). -/
theorem lodMirror_eq (n : Nat) (gfx10 : Bool) (flags inst : BitVec 64) (exec : BitVec n)
    (d : Vector (Vgpr n) 2) (quads : Vector Amdgpu.Graphics.Gradients (n / 4))
    (control : Amdgpu.Graphics.LodControls) :
    lodMirror n gfx10 (lodFrame flags inst exec d quads control) =
      lodOut exec <$> Amdgpu.Graphics.getLod gfx10 flags inst exec d (lodQuads exec quads)
        control := by
  have hs := Frame.structs_structs (lodFrame flags inst exec d quads control) "quad_inputs"
    (quads.map gradientsFields) (by simp [lodFrame, Frame.complete, Frame.find?, List.lookup]) rfl
  have he : (lodFrame flags inst exec d quads control).exec n = .ok exec :=
    Frame.exec_complete _ _ _ _
  have hi : (lodFrame flags inst exec d quads control).instructionFlags = .ok inst := rfl
  have hd : (lodFrame flags inst exec d quads control).vgprs "d" n 2 = .ok d := by
    simp [lodFrame, Frame.vgprs, Frame.complete, Frame.find?, Frame.readVgprs_ofVgprs]
  have hc : (lodFrame flags inst exec d quads control).struct "controls" =
      .ok { operands := lodControlsFields control } := by
    simp [lodFrame, Frame.struct, Frame.complete, Frame.find?, List.lookup,
      Frame.readStruct_struct]
  have hq : (List.finRange (n / 4)).mapM (fun q =>
      if Amdgpu.Graphics.quadActive exec q.val then
        readGradients ((quads.map gradientsFields).map
          fun fields => ({ operands := fields } : Frame))[q]
      else pure .zero) =
      .ok ((List.finRange (n / 4)).map fun q =>
        if Amdgpu.Graphics.quadActive exec q.val then quads[q] else .zero) := by
    apply mapM_ok
    intro q _
    split
    · simp only [Fin.getElem_fin, Vector.getElem_map]; exact readGradients_fields _
    · rfl
  have hf : (lodFrame flags inst exec d quads control).flags = flags := rfl
  simp only [lodMirror, lodOperands, he, hi, hd, hs, hc, Frame.ok_bind, hq,
    readLodControls_fields, pure_bind, hf]
  congr 2
  funext q
  by_cases hq : q < n / 4
  · simp [lodQuads, Array.getD, hq]
  · simp [lodQuads, Array.getD, hq]

/-- Decode an `rj_arith_bvh_ray` record.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:55-59 @ e74d2436 -/
def readBvhRay (r : Frame) : Except RjError Amdgpu.Graphics.BvhRay := do
  return ⟨← r.elems "origin" 32 3, ← r.elems "direction" 32 3, ← r.elems "inverse" 32 3,
    ← r.word "extent" 32, ← r.word "flags" 32, ← r.word "node_type" 32⟩

/-- Decode an `rj_arith_bvh_controls` record.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:61-63 @ e74d2436 -/
def readBvhControls (c : Frame) : Except RjError Amdgpu.Graphics.BvhControls := do
  return ⟨← c.word "grow" 32, ← c.word "sort" 32, ← c.word "sort_enabled" 32,
    ← c.word "barycentrics" 32, ← c.word "pointer_flags" 32⟩

/-- The 32-bit word at byte `offset` of the node array (`nodes` is recorded as 32-bit words,
`node_stride / 4` per record; an unaligned word is assembled little endian from its bytes).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:316-319 @ e74d2436 -/
def readNodeWord (f : Frame) (offset : Nat) : Except RjError (BitVec 32) := do
  if offset % 4 == 0 then f.elem "nodes" 32 (offset / 4)
  else
    let byte (b : Nat) : Except RjError (BitVec 32) := do
      return ((← f.elem "nodes" 32 (b / 4)) >>> (8 * (b % 4))) &&& 0xff
    return (← byte offset) ||| ((← byte (offset + 1)) <<< 8) ||| ((← byte (offset + 2)) <<< 16) |||
      ((← byte (offset + 3)) <<< 24)

/-- The per-lane operands of a BVH entry: for each lane with `fetch_mask & exec`, its ray and
the node bytes it reads (`bvhNodeBytes`, at byte `lane * node_stride`); other lanes read
nothing (zero ray, empty node).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:303-321 @ e74d2436 -/
def bvhLanes (n : Nat) (f : Frame) (live : BitVec n) (stride : BitVec 32) :
    Except RjError (Array (Amdgpu.Graphics.BvhRay × Array (BitVec 32))) := do
  let items ← f.structs "rays" n
  let lanes ← (List.finRange n).mapM fun i => do
    if live[i.val] then
      let ray ← readBvhRay items[i]
      let bytes := Amdgpu.Graphics.bvhNodeBytes ray
      let words ← (List.range (bytes / 4)).mapM fun k =>
        readNodeWord f (i.val * stride.toNat + 4 * k)
      pure (ray, words.toArray)
    else pure (.zero, #[])
  return lanes.toArray

/-- The result of a BVH entry: D as four words per lane; of an active lane only the binary32
words (`bvhFloatWord`) are free (every successful call runs the loose model).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh.cpp:43-55 @ e74d2436 -/
def bvhOut {n : Nat} (exec live : BitVec n) (lanes : Array (Amdgpu.Graphics.BvhRay × Array (BitVec 32)))
    (controls : Amdgpu.Graphics.BvhControls) (d : Vector (Vgpr n) 4) : MirrorOut :=
  ⟨n, [.vgprs { name := "d", layout := ⟨.f32, 4⟩, rep := d,
                free := fun i e => exec[i.val] && Amdgpu.Graphics.bvhFloatWord live[i.val]
                  (lanes.getD i.val (.zero, #[])).1 controls e }]⟩

/-- A BVH call on decoded operands: `bvhIntersect` on the lanes' rays and nodes (`lanes`, from
`bvhLanes`; live lanes are `fetch &&& exec`), then `bvhOut`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh.cpp:13-57 @ e74d2436 -/
def bvhResult {n : Nat} (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) 4)
    (fetch : BitVec n) (controls : Amdgpu.Graphics.BvhControls)
    (lanes : Array (Amdgpu.Graphics.BvhRay × Array (BitVec 32))) : Except RjError MirrorOut :=
  bvhOut exec (fetch &&& exec) lanes controls <$>
    Amdgpu.Graphics.bvhIntersect flags inst exec d fetch (fun i => (lanes.getD i (.zero, #[])).1)
      (fun i => let words := (lanes.getD i (.zero, #[])).2; Vector.ofFn fun k => words.getD k.val 0)
      controls

/-- The mirror of a BVH entry of `n` lanes: decode D, the node stride, the fetch mask, the
controls and the live lanes' rays and nodes (`bvhLanes`), then `bvhResult`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh.cpp:13-57 @ e74d2436 -/
def bvhMirror (n : Nat) : Mirror := fun f => do
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" n 4
  let stride ← f.word "node_stride" 32
  let fetch ← f.word "fetch_mask" n
  let controls ← readBvhControls (← f.struct "controls")
  let lanes ← bvhLanes n f (fetch &&& exec) stride
  bvhResult f.flags inst exec d fetch controls lanes

/-- The fields of a complete `rj_arith_bvh_ray` record (`readBvhRay_fields`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:55-59 @ e74d2436 -/
def bvhRayFields (r : Amdgpu.Graphics.BvhRay) : List (String × Operand) :=
  [("origin", .ofElems r.origin), ("direction", .ofElems r.direction),
   ("inverse", .ofElems r.inverse), ("extent", .ofWord r.extent), ("flags", .ofWord r.flags),
   ("node_type", .ofWord r.nodeType)]

theorem readBvhRay_fields (r : Amdgpu.Graphics.BvhRay) :
    readBvhRay { operands := bvhRayFields r } = .ok r := by
  cases r
  frame_simp [readBvhRay, bvhRayFields]

/-- The fields of a complete `rj_arith_bvh_controls` record (`readBvhControls_fields`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:61-63 @ e74d2436 -/
def bvhControlsFields (c : Amdgpu.Graphics.BvhControls) : List (String × Operand) :=
  [("grow", .ofWord c.grow), ("sort", .ofWord c.sort), ("sort_enabled", .ofWord c.sortEnabled),
   ("barycentrics", .ofWord c.barycentrics), ("pointer_flags", .ofWord c.pointerFlags)]

theorem readBvhControls_fields (c : Amdgpu.Graphics.BvhControls) :
    readBvhControls { operands := bvhControlsFields c } = .ok c := by
  cases c
  frame_simp [readBvhControls, bvhControlsFields]

/-- `readNodeWord` on a complete node array `nodes` (`readNodeWord_eq`; words past its end read as
zero here, where `readNodeWord` fails).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:316-319 @ e74d2436 -/
def nodeWord {m : Nat} (nodes : Vector (BitVec 32) m) (offset : Nat) : BitVec 32 :=
  let elem (i : Nat) : BitVec 32 := nodes.toArray.getD i 0
  if offset % 4 == 0 then elem (offset / 4)
  else
    let byte (b : Nat) : BitVec 32 := (elem (b / 4) >>> (8 * (b % 4))) &&& 0xff
    byte offset ||| (byte (offset + 1) <<< 8) ||| (byte (offset + 2) <<< 16) |||
      (byte (offset + 3) <<< 24)

theorem readNodeWord_eq {m : Nat} (f : Frame) (nodes : Vector (BitVec 32) m) (offset : Nat)
    (h : f.find? "nodes" = some (.ofElems nodes)) (ho : offset + 3 < 4 * m) :
    readNodeWord f offset = .ok (nodeWord nodes offset) := by
  have hr : ∀ i, i < m → f.elem "nodes" 32 i = .ok (nodes.toArray.getD i 0) := by
    intro i hi
    simp [Frame.elem, h, Frame.readElem_ofElems _ _ _ _ hi, Array.getD, hi]
  by_cases hc : offset % 4 == 0
  · simp (disch := omega) only [readNodeWord, nodeWord, hc, ite_true, hr]
  · simp (disch := omega) only [readNodeWord, nodeWord, hc, Bool.false_eq_true, ite_false, hr,
      Frame.ok_bind, pure_bind]
    rfl

theorem bvhNodeBytes_le (ray : Amdgpu.Graphics.BvhRay) :
    Amdgpu.Graphics.bvhNodeBytes ray ≤ 128 := by
  unfold Amdgpu.Graphics.bvhNodeBytes
  dsimp only
  split <;> (try split) <;> omega

/-- The lanes `bvhLanes` decodes, from the rays `ray` and the node words `word` (by byte offset):
each live lane's ray and its `bvhNodeBytes / 4` node words at byte `lane * stride`; a zero ray
and no node for the other lanes.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:303-321 @ e74d2436 -/
def bvhLaneTable (n : Nat) (live : BitVec n) (stride : BitVec 32)
    (ray : Fin n → Amdgpu.Graphics.BvhRay) (word : Nat → BitVec 32) :
    Array (Amdgpu.Graphics.BvhRay × Array (BitVec 32)) :=
  ((List.finRange n).map fun i =>
    if live[i.val] then
      (ray i, ((List.range (Amdgpu.Graphics.bvhNodeBytes (ray i) / 4)).map fun k =>
        word (i.val * stride.toNat + 4 * k)).toArray)
    else (.zero, #[])).toArray

/-- On a frame with complete rays and nodes, `bvhLanes` is `bvhLaneTable`, when every node a lane
can read lies in `nodes` (`hm`: a lane reads at most 128 bytes at `lane * stride`). -/
theorem bvhLanes_eq {m : Nat} (n : Nat) (f : Frame) (live : BitVec n) (stride : BitVec 32)
    (rays : Vector Amdgpu.Graphics.BvhRay n) (nodes : Vector (BitVec 32) m)
    (hr : f.find? "rays" = some (.structs (rays.map bvhRayFields).toArray)) (hf : f.fill = none)
    (hn : f.find? "nodes" = some (.ofElems nodes)) (hm : n * stride.toNat + 128 ≤ 4 * m) :
    bvhLanes n f live stride =
      .ok (bvhLaneTable n live stride (fun i => rays[i]) (nodeWord nodes)) := by
  have hs := Frame.structs_structs f "rays" (rays.map bvhRayFields) hr hf
  unfold bvhLanes bvhLaneTable
  rw [hs]
  simp only [Frame.ok_bind]
  rw [mapM_ok _ _ ?_]
  · rfl
  intro i _
  split
  · simp only [Fin.getElem_fin, Vector.getElem_map, readBvhRay_fields, Frame.ok_bind]
    rw [mapM_ok (fun k => nodeWord nodes (i.val * stride.toNat + 4 * k)) _ ?_]
    · rfl
    intro k hk
    apply readNodeWord_eq f nodes _ hn
    have hb := bvhNodeBytes_le rays[i.val]
    have hk' := List.mem_range.mp hk
    have hi := Nat.mul_le_mul_right stride.toNat (Nat.succ_le_of_lt i.isLt)
    rw [Nat.succ_mul] at hi
    omega
  · rfl

/-- A complete BVH frame of `n` lanes: D, the node array, the node stride, the fetch mask, one
ray per lane and the controls.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:74-82 @ e74d2436 -/
def bvhFrame {n m : Nat} (flags inst : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) 4)
    (nodes : Vector (BitVec 32) m) (stride : BitVec 32) (fetch : BitVec n)
    (rays : Vector Amdgpu.Graphics.BvhRay n) (controls : Amdgpu.Graphics.BvhControls) : Frame :=
  .complete flags (some inst) (some exec.toNat)
    [("d", .ofVgprs d), ("nodes", .ofElems nodes), ("node_stride", .ofWord stride),
     ("fetch_mask", .ofWord fetch), ("rays", .structs (rays.map bvhRayFields).toArray),
     ("controls", .struct (bvhControlsFields controls))]

/-- On a complete frame whose node array holds every node a lane can read (`hm`), a BVH mirror is
`bvhResult` on the frame's operands (`bvhLaneTable` of the rays and `nodeWord nodes`). -/
theorem bvhMirror_eq {m : Nat} (n : Nat) (flags inst : BitVec 64) (exec : BitVec n)
    (d : Vector (Vgpr n) 4) (nodes : Vector (BitVec 32) m) (stride : BitVec 32)
    (fetch : BitVec n) (rays : Vector Amdgpu.Graphics.BvhRay n)
    (controls : Amdgpu.Graphics.BvhControls) (hm : n * stride.toNat + 128 ≤ 4 * m) :
    bvhMirror n (bvhFrame flags inst exec d nodes stride fetch rays controls) =
      bvhResult flags inst exec d fetch controls
        (bvhLaneTable n (fetch &&& exec) stride (fun i => rays[i]) (nodeWord nodes)) := by
  have hl := bvhLanes_eq n (bvhFrame flags inst exec d nodes stride fetch rays controls)
    (fetch &&& exec) stride rays nodes
    (by simp [bvhFrame, Frame.complete, Frame.find?, List.lookup]) rfl
    (by simp [bvhFrame, Frame.complete, Frame.find?, List.lookup]) hm
  have he : (bvhFrame flags inst exec d nodes stride fetch rays controls).exec n = .ok exec :=
    Frame.exec_complete _ _ _ _
  have hi : (bvhFrame flags inst exec d nodes stride fetch rays controls).instructionFlags =
      .ok inst := rfl
  have hd : (bvhFrame flags inst exec d nodes stride fetch rays controls).vgprs "d" n 4 =
      .ok d := by
    simp [bvhFrame, Frame.vgprs, Frame.complete, Frame.find?, Frame.readVgprs_ofVgprs]
  have hst : (bvhFrame flags inst exec d nodes stride fetch rays controls).word "node_stride" 32 =
      .ok stride := by
    simp [bvhFrame, Frame.word, Frame.complete, Frame.find?, List.lookup, Frame.readWord_ofWord]
  have hfe : (bvhFrame flags inst exec d nodes stride fetch rays controls).word "fetch_mask" n =
      .ok fetch := by
    simp [bvhFrame, Frame.word, Frame.complete, Frame.find?, List.lookup, Frame.readWord_ofWord]
  have hc : (bvhFrame flags inst exec d nodes stride fetch rays controls).struct "controls" =
      .ok { operands := bvhControlsFields controls } := by
    simp [bvhFrame, Frame.struct, Frame.complete, Frame.find?, List.lookup,
      Frame.readStruct_struct]
  simp only [bvhMirror, he, hi, hd, hst, hfe, hc, readBvhControls_fields, hl, Frame.ok_bind]
  rfl
'''


def pack(indent, cont, segments, width=100):
    """Join `segments` with spaces into lines of at most `width` columns (when possible): the
    first line indented by `indent`, the others by `cont`."""
    lines, cur = [], ' ' * indent + segments[0]
    for seg in segments[1:]:
        if len(cur) + 1 + len(seg) <= width:
            cur += ' ' + seg
        else:
            lines.append(cur)
            cur = ' ' * cont + seg
    lines.append(cur)
    return '\n'.join(lines)


def mirror_term(name, info):
    w, k = info['wave'], info['kernel']
    lenient = lean_bool(info['policy'] == 'lenient')
    kind = info['kind']
    if kind == 'cube':
        return [f'cubeMirror {w}', f'({k})']
    if kind in ('mullitStrict', 'mullitLenient'):
        return [f'mullitMirror {w} "{info["status"]}" {lenient}', f'({k})']
    if kind == 'interpMov':
        return [f'interpMovMirror {w}', f'({k})']
    if kind in ('interp32', 'interp16', 'interpGfx10'):
        return [f'interpMirror {w} {lean_bool(info["halfOut"])} {lenient}', f'({k})']
    if kind == 'lod':
        return [f'lodMirror {w} {lean_bool(info["gfx10"])}']
    return [f'bvhMirror {w}']


def result_text(info):
    kind = info['kind']
    if kind in ('mullitStrict', 'mullitLenient'):
        return f'binary32 `d`; `{info["status"]}` is never written'
    if kind == 'interpMov':
        return 'binary32 `d`; B and C are not read'
    if kind == 'lod':
        return 'D[0] (the selected mip) and D[1] (the raw LOD), binary32'
    if kind == 'bvh':
        return 'four words of `d` per lane, the binary32 ones free'
    if info['halfOut']:
        return 'the binary16 half of `d` that HIGH_D selects'
    return 'binary32 `d`'


def target_text(info):
    if info['target']:
        return info['target']
    return 'RDNA3/RDNA4' if info['file'] in ('interp32.cpp', 'interp16.cpp') else 'gfx11'


def emit(name, info):
    loose = info['loose']
    modes = ('mode 0' if loose == [0] else 'modes ' + ', '.join(map(str, loose[:-1])) +
             f' and {loose[-1]}')
    extra = ''
    if name in MODE1_OVERRIDES:
        extra = f' Mode 1 by the generator\'s `MODE1_OVERRIDES`: {MODE1_OVERRIDES[name][2]}.'
    kernel = info['kernel'].removeprefix('Amdgpu.Graphics.')
    text = textwrap.fill(f'/-- `{info["mnemonic"].upper()}`, {target_text(info)}, '
                         f'Wave{info["wave"]} (`{kernel}`): {result_text(info)}; NaN-free in '
                         f'{modes}.{extra}', 100, break_on_hyphens=False,
                         break_long_words=False)
    s, e = info['span']
    cites = [f'Upstream: {SRC}{info["file"]}:{s}-{e} @ e74d2436']
    if name in MODE1_OVERRIDES:
        cites += [f'Upstream: {SRC}{fn}:{lines} @ e74d2436'
                  for fn, lines in MODE1_OVERRIDES[name][3]]
    doc = text + '\n' + '\n'.join(cites) + ' -/'
    return doc + f'\ndef {name} : Mirror :=\n' + pack(2, 4, mirror_term(name, info)) + '\n'


def theorem(name, info):
    w, k, kind = info['wave'], info['kernel'], info['kind']
    if kind == 'lod':
        gfx10 = lean_bool(info['gfx10'])
        head = pack(0, 4, [f'theorem {name}_eq', '(flags inst : BitVec 64)', f'(exec : BitVec {w})',
                           f'(d : Vector (Vgpr {w}) 2)',
                           f'(quads : Vector Amdgpu.Graphics.Gradients ({w} / 4))',
                           '(control : Amdgpu.Graphics.LodControls) :'])
        return (f'{head}\n    {name} (lodFrame flags inst exec d quads control) =\n' +
                pack(6, 8, ['lodOut exec <$>', f'{k} flags inst exec d (lodQuads exec quads)',
                            'control :=']) +
                f'\n  lodMirror_eq {w} {gfx10} flags inst exec d quads control\n')
    if kind == 'bvh':
        head = pack(0, 4, [f'theorem {name}_eq', '{m : Nat}', '(flags inst : BitVec 64)',
                           f'(exec : BitVec {w})', f'(d : Vector (Vgpr {w}) 4)',
                           '(nodes : Vector (BitVec 32) m)', '(stride : BitVec 32)',
                           f'(fetch : BitVec {w})',
                           f'(rays : Vector Amdgpu.Graphics.BvhRay {w})',
                           '(controls : Amdgpu.Graphics.BvhControls)',
                           f'(hm : {w} * stride.toNat + 128 ≤ 4 * m) :'])
        return (f'{head}\n    {name}\n' +
                '        (bvhFrame flags inst exec d nodes stride fetch rays controls) =\n' +
                '      bvhResult flags inst exec d fetch controls\n' +
                f'        (bvhLaneTable {w} (fetch &&& exec) stride (fun i => rays[i]) '
                '(nodeWord nodes)) :=\n' +
                f'  bvhMirror_eq {w} flags inst exec d nodes stride fetch rays controls hm\n')
    binders = ['(flags inst : BitVec 64)', f'(exec : BitVec {w})']
    ops = [('d', 'd'), ('a', 'a')]
    if kind == 'interpMov':
        binders.append(f'(d a : Vgpr {w})')
    else:
        binders.append(f'(d a b c : Vgpr {w})')
        ops += [('b', 'b'), ('c', 'c')]
    operands = [f'("{o}", .ofVgpr {v})' for o, v in ops]
    if info['status']:
        binders.append('(status : BitVec 32)')
        operands.append(f'("{info["status"]}", .ofWord status)')
    head = pack(0, 4, [f'theorem {name}_eq'] + binders + [':'])
    frame = pack(4, 6, [f'{name} (.complete flags (some inst) (some exec.toNat)'])
    frame += '\n' + pack(6, 8, ['[' + operands[0] + ','] +
                         [o + ',' for o in operands[1:-1]] + [operands[-1] + ']) ='])
    args = 'flags inst exec d a b c'
    if kind == 'interpMov':
        args = f'flags inst exec d a (Vector.replicate {w} 0) (Vector.replicate {w} 0)'
    lenient = lean_bool(info['policy'] == 'lenient')
    if kind == 'cube' or kind == 'interpMov':
        out, mirror = 'vop3Out flags exec', 'cubeMirror' if kind == 'cube' else 'interpMovMirror'
    elif kind in ('mullitStrict', 'mullitLenient'):
        out = f'mullitOut "{info["status"]}" {lenient} flags status exec'
        mirror = 'mullitMirror'
    else:
        out = f'interpOut {lean_bool(info["halfOut"])} {lenient} flags inst exec'
        mirror = 'interpMirror'
    rhs = pack(6, 8, [out + ' <$>', k, args, ':= by'])
    return f'{head}\n{frame}\n{rhs}\n  frame_simp [{name}, {mirror}]\n'


def generate(rj, root):
    entries = load_entries(rj, root)
    order = sorted(entries, key=lambda n: (FILES.index(entries[n]['file']), entries[n]['span'][0]))
    parts = [HEADER]
    for fn in FILES:
        names = [n for n in order if entries[n]['file'] == fn]
        parts.append(f'\n/-! ## {TITLES[fn]} (`{fn}`) -/\n\n')
        parts.append('\n'.join(emit(n, entries[n]) for n in names))
    parts.append('\n/-! ## Frame equations -/\n\n')
    parts.append('\n'.join(theorem(n, entries[n]) for n in order))
    spans = []
    for fn in FILES:
        ss = [entries[n]['span'] for n in order if entries[n]['file'] == fn]
        spans.append(f'Upstream: {SRC}{fn}:{min(s for s, _ in ss)}-{max(e for _, e in ss)} '
                     '@ e74d2436')
    parts.append('\n/-- Every graphics mirror, by upstream name.\n' + '\n'.join(spans) + ' -/\n'
                 'def registry : List (String × Mirror) := mirrors% [\n')
    parts.append(',\n'.join('    ' + n for n in order) +
                 ']\n\nend Graphics\n\nend RjArith.Api\n')
    return ''.join(parts), len(order)


def usage(msg):
    print(f'graphics_mirrors: {msg}', file=sys.stderr)
    print(__doc__.split('Usage: ', 1)[1].split('Exit status')[0], file=sys.stderr)
    sys.exit(2)


def main(argv):
    check, root, pos = False, ROOT, []
    i = 0
    while i < len(argv):
        if argv[i] == '--check':
            check = True
        elif argv[i] == '--root':
            if i + 1 >= len(argv):
                usage('--root needs a directory')
            root = argv[i + 1]
            i += 1
        elif argv[i].startswith('-'):
            usage(f'unknown option {argv[i]}')
        else:
            pos.append(argv[i])
        i += 1
    if len(pos) != 1:
        usage('expected RJ_DIR')
    rj = pos[0]
    if not os.path.isdir(os.path.join(rj, 'lib', 'arith')):
        usage(f'{rj} is not emulation/rocjitsu of a rocm-systems checkout')
    try:
        text, count = generate(rj, root)
    except (OSError, KeyError, AttributeError, IndexError, TypeError, ValueError, GenError) as e:
        print(f'graphics_mirrors: {e!r}', file=sys.stderr)
        sys.exit(2)
    target_path = os.path.join(root, OUT)
    if check:
        if not os.path.exists(target_path):
            print(f'graphics_mirrors: {OUT} is missing', file=sys.stderr)
            sys.exit(1)
        with open(target_path) as f:
            old = f.read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), f'a/{OUT}', f'b/{OUT}'))
            print(f'graphics_mirrors: {OUT} differs from the generator output', file=sys.stderr)
            sys.exit(1)
        print(f'graphics_mirrors: {OUT} is up to date ({count} mirrors)')
        return
    with open(target_path, 'w') as f:
        f.write(text)
    print(f'graphics_mirrors: wrote {count} mirrors to {OUT}')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'graphics_mirrors: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
