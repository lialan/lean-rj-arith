#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/MathUnary.lean, the 170 mirrors of the FP32 and FP16 unary math entry points
of the pinned upstream emulation/rocjitsu/lib/arith/src/math/{unary,half_unary}.cpp.

The entry set is the inventory's: every arithmetic entry of inventory/db/semantic_mapping.jsonl
whose `defined_at` is in one of the two files; it must equal the set of `int rj_arith_*(`
definitions upstream, each at the inventory's line. Per entry, in source order (unary.cpp, then
half_unary.cpp):
- the operation, format, wave and architecture come from the name
  (rj_arith_v_<op>_<f32|f16>_w<32|64>[_<arch>]), which selects the Lean entry kind (KINDS;
  `.gfx908Trans` for the gfx908 FP16 RCP/RSQ/SQRT/EXP/LOG forms, which go through
  `prepare_older_half_trans_flags`); the upstream body (comments removed, white space
  normalised) must equal the body `expected_body` derives from the kind, format, wave and
  operation word for word: its prologue, the template it calls, `Unary::<Op>` and the remaining
  template arguments, and the call arguments; and `exec_mask` must have the wave's width;
- the status operand is the entry's last parameter (the inventory's and upstream's must agree);
- the NaN rule comes from the inventory's `nan_freedom` of modes 1 and 7 (MODE1, MODE7), mode 0
  must be `loose` and modes 2 and 3 bit-exact, and the row must have exactly the modes 0, 1, 2, 3
  and 7; any other value or a missing or extra mode is an error, except the mode-1 `unknown` rows
  of MODE1_EXACT (an explicit, cited override; an override whose row is no longer `unknown` is an
  error too);
- the `Upstream:` citation is the definition's line range through its closing brace.
The module header (helpers, module doc) is HEADER below; the pinned short commit comes from
inventory/upstream.lock.json.

Usage: math_unary_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/MathUnary.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository); the inventory is read from it
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys
import textwrap

DIR = 'emulation/rocjitsu/lib/arith/src/math'
SRCS = [f'{DIR}/unary.cpp', f'{DIR}/half_unary.cpp']
OUT = os.path.join('RjArith', 'Api', 'MathUnary.lean')
COUNT = 170

NAME = re.compile(r'rj_arith_v_(trunc|ceil|rndne|floor|sqrt|rcp|rsq|exp|log|fract|frexp_mant)_'
                  r'(f32|f16)_w(32|64)(?:_(gfx12|gfx942|gfx908|gfx950))?$')
# Name operation -> (upstream `Unary` enumerator, Lean `UnaryOp` constructor).
OPS = {'trunc': ('Trunc', 'trunc'), 'ceil': ('Ceil', 'ceil'), 'rndne': ('Rndne', 'rndne'),
       'floor': ('Floor', 'floor'), 'sqrt': ('Sqrt', 'sqrt'), 'rcp': ('Rcp', 'rcp'),
       'rsq': ('Rsq', 'rsq'), 'exp': ('Exp', 'exp'), 'log': ('Log', 'log'),
       'fract': ('Fract', 'fract'), 'frexp_mant': ('FrexpMant', 'frexpMant')}
# Kind (from the name: suffix, and gfx908 FP16 transcendentals) -> (Lean entry kind, architecture
# in the docstring). `classify` must find the same kind in the upstream body.
KINDS = {'rdna3': ('(.rdna true)', 'gfx11'), 'gfx12': ('(.rdna false)', 'gfx12'),
         'gfx942': ('.gfx942', 'gfx942'), 'gfx908': ('.gfx908', 'gfx908'),
         'gfx908-trans': ('.gfx908Trans', 'gfx908'), 'gfx950': ('.gfx950', 'gfx950')}
TRANS = ('rcp', 'rsq', 'sqrt', 'exp', 'log')
# Inventory `nan_freedom` -> `ModeFreedom` (absent: bit-exact).
MODE1 = {None: '.exact', 'none': '.exact', 'loose': '.loose', 'per-call': '.perCall'}
MODE7 = {None: '.exact', 'none': '.exact', 'loose': '.loose'}
# Mode-1 overrides of the inventory's `unknown`: the gfx908 FP16 RCP/RSQ/SQRT/EXP/LOG forms are
# bit-exact in mode 1. prepare_older_half_trans_flags rejects both strict modes
# (half_unary.cpp:407-412) and resolves only mode 7, so mode 1 reaches `run` as BEST_EFFORT, where
# is_exact holds (common/validation.h:58-62) and the call takes unary_exact
# (half_unary.cpp:345), despite the comment "modes 0/1 retain Loose SIMD" (half_unary.cpp:413).
# Mode 1 runs the mode-7 closure (freedom `none`); a probe of all 65,536 inputs under 8 control
# sets per entry found modes 1 and 7 equal bit for bit. The module doc repeats this.
MODE1_EXACT = sorted(f'rj_arith_v_{op}_f16_w{w}_gfx908' for op in TRANS for w in (32, 64))

HEADER = """-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Math.HalfUnary

/-!
# FP32 and FP16 unary math mirrors

Entry-point mirrors of `src/math/unary.cpp` and `src/math/half_unary.cpp` (declared in
`rj_arith_math.h`): TRUNC, CEIL, RNDNE, FLOOR, SQRT, RCP, RSQ, EXP, LOG, FRACT and FREXP_MANT on
FP32 and FP16, for gfx11 (unsuffixed `trapsts` forms), gfx12, gfx942, gfx908 and gfx950, Wave32
and Wave64. The kernels are `RjArith.Amdgpu.Math.unaryEntry` and `halfUnaryEntry` (and their
Wave64 forms).

Every mirror returns `d` (binary32, or the binary16 half `ALU_HIGH_D` selects) and its status word,
ORed with the call's causes (only FP32 SQRT reports, in FP-status semantics). NaN freedom follows
docs/SPEC.md §3 and the inventory's `nan_freedom` per entry and mode (`unaryMirror`): mode 0 is
loose for every entry; mode 1 and mode 7 are NaN-free where the inventory says so, gfx950 mode 1
per call (when the same call in strict semantics is rejected); every other mode is bit-exact
(`UnaryFreedom.nanFreeCall`). For 16-bit formats only the written half is free.

The gfx908 FP16 RCP, RSQ, SQRT, EXP and LOG entries (Wave32 and Wave64) are bit-exact in mode 1,
overriding the inventory's `unknown` (`MODE1_EXACT` in `tools/gen/math_unary_mirrors.py`):
`prepare_older_half_trans_flags` rejects both strict modes before any output access
(half_unary.cpp:407-412) and resolves only mode 7 (to strict), so mode 1 reaches `run` as
BEST_EFFORT, where `is_exact` holds (common/validation.h:58-62) and the call takes `unary_exact`
(half_unary.cpp:345) rather than the loose SIMD path the comment at half_unary.cpp:413 mentions.
Mode 1 thus runs the closure of mode 7, whose freedom is already `none`; a probe of all 65,536
inputs under 8 control sets per entry (FP flags, OMOD/CLAMP, NEG/ABS/HIGH_D) found mode 1 and
mode 7 equal bit for bit.

Gaps: loose FP32 and FP16 EXP/LOG (mode 0 of the gfx11, gfx12 and gfx908 forms) call glibc
`exp2f`/`log2f` and give `notTranslated` (G3); the exact FP16 EXP/LOG use correctly rounded
`exp2`/`log2` (G2, `RjArith.Amdgpu.Math.CorrectExp2Log2`).
-/
namespace RjArith.Amdgpu.Math
open RjArith

/-- NaN freedom of a semantics mode (docs/SPEC.md §3): bit-exact, NaN-free, or NaN-free when the
same call in strict semantics is rejected (`per-call`). -/
inductive ModeFreedom where
  | exact
  | loose
  | perCall
  deriving DecidableEq, Repr

/-- The inventory's NaN freedom of modes 1 and 7 of an entry (mode 0 is always loose).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
structure UnaryFreedom where
  mode1 : ModeFreedom
  mode7 : ModeFreedom
  deriving DecidableEq, Repr

/-- The flags of the same call in strict semantics.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ @SHA@ -/
def unaryStrictFlags (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- Whether a call with `flags` is NaN-free under `rule`: loose semantics always; best effort per
`rule.mode1` (`perCall`: when `strictRejects ()`, that is, the same call in strict semantics is
rejected); Compatibility per `rule.mode7`; every other mode is bit-exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def UnaryFreedom.nanFreeCall (rule : UnaryFreedom) (flags : BitVec 64)
    (strictRejects : Unit → Bool) : Bool :=
  let semantics := flags &&& semanticsMask
  if semantics == semLoose then true
  else if semantics == semBestEffort then
    match rule.mode1 with
    | .loose => true
    | .perCall => strictRejects ()
    | .exact => false
  else if semantics == semCompatibility then rule.mode7 == .loose
  else false

/-- A unary math mirror: read the status word, the controls, EXEC, `d` and `a`, run the kernel
`run flags inst exec d a`, and return `d` (elements of `fmt`; for 16-bit formats only the half
`ALU_HIGH_D` selects is written) with the written lanes (16-bit: the written half) free on
NaN-free calls (`UnaryFreedom.nanFreeCall`: mode 0; modes 1 and 7 per `rule`), and the status
word ORed with the call's causes.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:140-191 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def unaryMirror {n : Nat} (fmt : ElemFormat) (status : String) (rule : UnaryFreedom)
    (run : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n →
      Except RjError (MathResult n)) : Mirror := fun f => do
  let old ← f.word status 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let r ← run f.flags inst exec d a
  let nanFree := rule.nanFreeCall f.flags fun _ =>
    match run (unaryStrictFlags f.flags) inst exec d a with
    | .error _ => true
    | .ok _ => false
  let half := fmt.width == 16
  let element : Nat := if half && inst &&& aluHighD != 0 then 1 else 0
  let free : Freedom n :=
    if nanFree then Freedom.written r.written fun e => !half || e == element
    else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d], free }
  return ⟨n, [.vgprs out, .status status (old ||| r.causes)]⟩

end RjArith.Amdgpu.Math

namespace RjArith.Api
open RjArith RjArith.Amdgpu
open RjArith.Amdgpu.Math (unaryMirror)

"""


def fail(msg):
    print(f'math_unary_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def definitions(rj, src):
    """(name, first line, last line, signature, body) per `int rj_arith_*(` definition."""
    path = os.path.join(rj, src[len('emulation/rocjitsu/'):])
    try:
        with open(path) as f:
            lines = f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')
    out = []
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: no closing brace after {src}:{i + 1}')
        text = normalise('\n'.join(lines[i:j + 1]))
        sig, sep, body = text.partition(') { ')
        if not sep:
            fail(f'{m.group(1)}: unexpected signature at {src}:{i + 1}')
        out.append((m.group(1), i + 1, j + 1, sig + ')', body))
    return out


def resolve(semantics):
    return ('flags = rocjitsu::arith::resolve_compatibility(flags, '
            f'RJ_ARITH_SEMANTICS_{semantics}); '
            'if (int error = rocjitsu::arith::validate_semantics(flags)) { return error; } ')


NO_STATUS = ('if (rocjitsu::arith::reports_fp_status(flags)) { return '
             'RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; } ')
MASK = '(flags & RJ_ARITH_SEMANTICS_MASK)'
UNSUPPORTED = '{ return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS; } '
REJECT_STRICT = f'if ({MASK} == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {UNSUPPORTED}'
REJECT_AT_LEAST_STRICT = f'if ({MASK} >= RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {UNSUPPORTED}'
REJECT_BOTH_STRICT = (f'if ({MASK} == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT || {MASK} == '
                      f'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {UNSUPPORTED}')


def normalise(text):
    """Remove `//` comments, collapse white space, and drop spaces inside parentheses."""
    text = re.sub(r'//[^\n]*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.replace('( ', '(').replace(' )', ')')


def expected_body(kind, fmt, wave, op):
    """The normalised body (after the parameter list's brace) of the entry of this kind, format,
    wave and operation."""
    half = fmt == 'f16'
    fn = 'unary_wave64' if wave == 64 else ('run' if half else 'unary')
    unary = f'rocjitsu::arith::Unary::{OPS[op][0]}'

    def call(targs, args):
        return f'return {fn}<{unary}{targs}>({args});'

    def sdwa(output, inner):
        return (f'return rocjitsu::arith::with_sdwa_output<rocjitsu::arith::SdwaOutput::{output}>'
                '(flags, exec_mask, instruction_flags, d, [&](uint64_t core_mode) { '
                f'{inner} }}); }}')

    if kind == 'gfx950':
        return (f'return gfx950_{"half_unary" if half else "unary_f32"}<{unary}>(flags, exec_mask, '
                'instruction_flags, d, a, trapsts); }')
    if kind in ('rdna3', 'gfx12'):
        status = 'trapsts' if kind == 'rdna3' else 'excp_flag_user'
        targs = {'rdna3': ', true', 'gfx12': ''}[kind]
        if op == 'fract':
            targs = {'rdna3': ', true, false, true', 'gfx12': ', false, false, true'}[kind]
        if half:
            return resolve('BIT_EXACT_STRICT') + call(targs, 'flags, exec_mask, instruction_flags, '
                                                      f'd, a, {status}') + ' }'
        if op == 'sqrt':
            return resolve('BIT_EXACT_STRICT_WITH_FP_STATUS') + call(
                targs, f'flags, exec_mask, instruction_flags, d, a, {status}') + ' }'
        ctl = 'mode' if op == 'frexp_mant' else 'instruction_flags'
        tail = '' if kind == 'rdna3' else f', {status}'
        return (resolve('BIT_EXACT_STRICT') + NO_STATUS +
                call(targs, f'flags, exec_mask, {ctl}, d, a{tail}') + ' }')
    if kind == 'gfx908':
        if half:
            return resolve('BIT_EXACT_BEST_EFFORT') + call(
                ', false, false, false, true',
                'flags, exec_mask, instruction_flags, d, a, trapsts') + ' }'
        if op in ('frexp_mant', 'fract'):
            return (resolve('LOOSE') + REJECT_BOTH_STRICT +
                    call(', true, true, false, true', 'flags, exec_mask, mode, d, a') + ' }')
        return (resolve('BIT_EXACT_BEST_EFFORT') + REJECT_AT_LEAST_STRICT +
                call(', true, true', 'flags, exec_mask, instruction_flags, d, a, state') + ' }')
    if kind == 'gfx908-trans':
        return ('if (int error = prepare_older_half_trans_flags(flags)) { return error; } '
                'return rocjitsu::arith::with_sdwa_half_finalization(flags, exec_mask, '
                'instruction_flags, d, [&](uint64_t core_mode) { ' +
                call(', true', 'flags, exec_mask, core_mode, d, a, trapsts') + ' }); }')
    # gfx942
    output = 'F16' if half else 'F32Mode'
    if op == 'fract':
        return (resolve('BIT_EXACT_BEST_EFFORT' if half else 'LOOSE') + sdwa(
            output, call(', true, true', 'flags, exec_mask, core_mode, d, a, trapsts')))
    return REJECT_STRICT + resolve('BIT_EXACT_STRICT') + sdwa(output, call(
        ', true, true', 'rocjitsu::arith::sdwa_fixed_round_flags(flags, instruction_flags), '
        'exec_mask, core_mode, d, a, trapsts'))


def inventory(repo):
    path = os.path.join(repo, 'inventory', 'db', 'semantic_mapping.jsonl')
    try:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError) as e:
        fail(f'cannot read {path}: {e}')
    out = {}
    for r in rows:
        src, _, line = r.get('defined_at', '').rpartition(':')
        if src in SRCS:
            out[r['entry']] = (src, int(line), r)
    return out


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def freedom(name, row):
    modes = row.get('modes')
    if not isinstance(modes, dict) or sorted(modes) != ['0', '1', '2', '3', '7'] or not all(
            isinstance(v, dict) for v in modes.values()):
        fail(f'{name}: inventory modes {sorted(modes) if isinstance(modes, dict) else modes!r}, '
             'expected 0, 1, 2, 3 and 7')
    nf = {m: modes[m].get('nan_freedom') for m in ('0', '1', '2', '3', '7')}
    if nf['0'] != 'loose':
        fail(f'{name}: mode 0 nan_freedom {nf["0"]!r}, expected loose')
    for m in ('2', '3'):
        if nf[m] not in (None, 'none'):
            fail(f'{name}: mode {m} nan_freedom {nf[m]!r}, expected bit-exact')
    if name in MODE1_EXACT:
        if nf['1'] != 'unknown':
            fail(f'{name}: MODE1_EXACT overrides mode 1 nan_freedom {nf["1"]!r}, not unknown')
        m1 = '.exact'
    elif nf['1'] in MODE1:
        m1 = MODE1[nf['1']]
    else:
        fail(f'{name}: unknown mode 1 nan_freedom {nf["1"]!r}')
    if nf['7'] not in MODE7:
        fail(f'{name}: unknown mode 7 nan_freedom {nf["7"]!r}')
    return m1, MODE7[nf['7']]


def gaps(row, mode):
    return row['modes'].get(mode, {}).get('gaps') or []


def entries(rj, repo):
    inv = inventory(repo)
    defs = [(src, d) for src in SRCS for d in definitions(rj, src)]
    names = {d[0] for _, d in defs}
    if len(defs) != len(names):
        fail('duplicate upstream definitions')
    if names != set(inv):
        extra, missing = sorted(names - set(inv)), sorted(set(inv) - names)
        fail(f'entry sets differ: upstream only {extra[:5]}, inventory only {missing[:5]}')
    if len(names) != COUNT:
        fail(f'expected {COUNT} entry points, found {len(names)}')
    out = []
    for src, (name, first, last, sig, body) in defs:
        isrc, iline, row = inv[name]
        if (isrc, iline) != (src, first):
            fail(f'{name}: defined at {src}:{first}, inventory says {isrc}:{iline}')
        m = NAME.match(name)
        if not m:
            fail(f'{name}: unexpected name')
        op, fmt, wave, arch = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        if (fmt == 'f16') != src.endswith('half_unary.cpp'):
            fail(f'{name}: format {fmt} in {src}')
        kind = arch or 'rdna3'
        if arch == 'gfx908' and fmt == 'f16' and op in TRANS:
            kind = 'gfx908-trans'
        want = expected_body(kind, fmt, wave, op)
        if body != want:
            fail(f'{name}: unexpected definition at {src}:{first} (the {kind} {fmt} shape):\n'
                 f'  found:    {body}\n  expected: {want}')
        exec_type = re.search(r'\b(uint32_t|uint64_t) exec_mask\b', sig)
        if not exec_type or exec_type.group(1) != ('uint32_t' if wave == 32 else 'uint64_t'):
            fail(f'{name}: exec_mask type disagrees with the wave ({src}:{first})')
        status = re.search(r'uint32_t \*(\w+)\)$', sig)
        params = row.get('signature', {}).get('params') or [[None, None]]
        if not status or status.group(1) != params[-1][1]:
            fail(f'{name}: status operand {status and status.group(1)!r} disagrees with the '
                 f'inventory {params[-1][1]!r}')
        m1, m7 = freedom(name, row)
        out.append(dict(name=name, src=src, first=first, last=last, op=op, fmt=fmt, wave=wave,
                        kind=kind, status=status.group(1), m1=m1, m7=m7,
                        g3='G3' in gaps(row, '0'),
                        g2=any('G2' in gaps(row, md) for md in ('1', '2', '7')),
                        override=name in MODE1_EXACT))
    return out


def wrap_doc(text):
    """`text` wrapped at 100 columns after `/-- `, never inside a backtick span."""
    parts = re.split(r'(`[^`]*`)', text)
    text = ''.join(p.replace(' ', '\0') if p.startswith('`') else p for p in parts)
    lines = textwrap.wrap(text, width=100, initial_indent='/-- ', break_long_words=False,
                          break_on_hyphens=False)
    return [line.replace('\0', ' ') for line in lines]


def mirror(e, sha):
    half = e['fmt'] == 'f16'
    kern = ('halfUnaryEntry' if half else 'unaryEntry') + ('Wave64' if e['wave'] == 64 else '')
    ent, arch = KINDS[e['kind']]
    lean_op = OPS[e['op']][1]
    notes = []
    if e['override']:
        notes.append('mode 1 is bit-exact (override of the inventory\'s `unknown`, see the module '
                     'doc)')
    elif e['m1'] == '.perCall':
        notes.append('mode 1 is NaN-free when strict rejects the call')
    elif e['m1'] == '.loose':
        notes.append('mode 1 is NaN-free')
    if e['m7'] == '.loose':
        notes.append('mode 7 is NaN-free')
    if e['g3']:
        g2 = ', exact modes use G2' if e['g2'] else ''
        notes.append(f'loose {e["op"].upper()} is gap G3{g2}')
    note = ('; ' + ', '.join(notes)) if notes else ''
    mnem = f'V_{e["op"].upper()}_{e["fmt"].upper()}'
    doc = wrap_doc(f'`{mnem}`, {arch}, Wave{e["wave"]}: `{kern} {ent} .{lean_op}`{note}.')
    return '\n'.join(doc + [
        f'Upstream: {e["src"]}:{e["first"]}-{e["last"]} @ {sha} -/',
        f'def {e["name"]} : Mirror :=',
        f'  unaryMirror .{e["fmt"]} "{e["status"]}" ⟨{e["m1"]}, {e["m7"]}⟩ '
        'fun flags inst exec d a =>',
        f'    Math.{kern} {ent} .{lean_op} flags inst exec d a',
        ''])


def generate(es, sha):
    out = [HEADER.replace('@SHA@', sha)]
    out += [mirror(e, sha) for e in es]
    spans = []
    for src in SRCS:
        lines = [(e['first'], e['last']) for e in es if e['src'] == src]
        first, last = min(a for a, _ in lines), max(b for _, b in lines)
        spans.append(f'Upstream: {src}:{first}-{last} @ {sha}')
    names = ',\n    '.join(e['name'] for e in es)
    out.append(f"""namespace MathUnary

/-- The FP32 and FP16 unary math registry: every `src/math/unary.cpp` and
`src/math/half_unary.cpp` entry point, in source order.
{spans[0]}
{spans[1]} -/
def registry : List (String × Mirror) :=
  mirrors% [{names}]

end MathUnary

end RjArith.Api
""")
    return '\n'.join(out)


def main(argv):
    args = argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check = '--check' in args
    if check:
        args.remove('--check')
    if '--root' in args:
        i = args.index('--root')
        if i + 1 >= len(args):
            fail('--root needs a directory')
        repo = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or args[0].startswith('-'):
        print(__doc__, file=sys.stderr)
        return 2
    text = generate(entries(args[0], repo), pinned(repo))
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'math_unary_mirrors: {COUNT} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'math_unary_mirrors: {OUT} is up to date ({COUNT} entries)')
        return 0
    if old is None:
        print(f'math_unary_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'math_unary_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
