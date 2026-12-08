#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/ConversionBasic.lean: the mirrors of the basic conversion entry points.

The 390 entry points of src/conversion/{conversion16,conversion32,conversion64,normalized,
byte_conversion,integer_conversion,pack,nibble_pack,packed_conversion,float16_conversion}.cpp
are each one kernel of RjArith/Amdgpu/Conversion/*.lean (`cvt16W32`, `cvtNormW64`, ...) at the
entry's target, operation and wave size, so their mirrors and registry are generated:

- the kernel, operation and source operands come from the entry name (tables below);
- `instruction_flags` or the `mode` value parameter, the status operand, the output format and
  VGPR count of `d`, and the NaN freedom of each mode come from the entry's record in
  inventory/db/semantic_mapping.jsonl (`operands`, `nan_layout`, `write_extent`,
  `modes[m].nan_freedom`, see NAN_FREEDOM: exactly the modes 0, 1, 2, 3 and 7, with mode 0
  `loose`; mode 1 `loose`, `per-call`, `none` or absent; modes 2 and 3 `none` or absent; mode 7
  `loose`, `none`, `unknown` or absent, `unknown` being exact (Compatibility resolves LOOSE only
  for some controls, e.g. under SDWA, conversion16.cpp:721; the conservative reading); any other
  value or mode set is an input error);
- each `Upstream:` citation is the line range of the entry's definition in the pinned upstream
  source (RJ_DIR/lib/arith/src/conversion/<file>), found by name; a forwarding entry also cites
  the definition it forwards to;
- the entry set must equal the inventory's: every entry of semantic_mapping.jsonl defined in one
  of those files, at the line found upstream.

The entry bodies are not parsed (the kernel comes from the entry name); each mirror cites its
definition, whose text tools/check_lean_citations.py pins.

Usage: conversion_basic_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate in memory and compare with the committed file instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository)
Exit status: 0 written or identical, 1 different (--check), 2 usage or input errors (any
unreadable or malformed input).
"""
import difflib
import json
import os
import re
import sys
import textwrap

OUT = os.path.join('RjArith', 'Api', 'ConversionBasic.lean')
SRC = 'emulation/rocjitsu/lib/arith/src/conversion/'
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h'
COMMON = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h'
FILES = ['conversion16.cpp', 'conversion32.cpp', 'conversion64.cpp', 'normalized.cpp',
         'byte_conversion.cpp', 'integer_conversion.cpp', 'pack.cpp', 'nibble_pack.cpp',
         'packed_conversion.cpp', 'float16_conversion.cpp']
ENTRIES = 390


class Error(Exception):
    pass


# Entry-name suffix -> (Lean `Conversion.Target`, docstring label).
TARGETS = {'': ('rdna3', 'unsuffixed'), 'gfx12': ('gfx12', 'gfx12'),
           'gfx942': ('gfx942', 'gfx942'), 'gfx950': ('gfx950', 'gfx950'),
           'gfx1250': ('gfx1250', 'gfx1250'), 'gfx10': ('gfx10', 'gfx10')}

# Mnemonic (entry name without rj_arith_v_, wave and target) -> (upstream file, kernel call
# after the wave suffix and before the operands, source operands with VGPR counts, whether a
# floating result is one half selected by ALU_HIGH_D). `{t}` is the target constructor.
OPS = {}


def op(mnemonic, file, call, sources, single_half=False):
    OPS[mnemonic] = (file, call, sources, single_half)


A, AB, ABC = [('a', 1)], [('a', 1), ('b', 1)], [('a', 1), ('b', 1), ('c', 1)]
for m, o in [('cvt_f16_i16', 'signedToHalf'), ('cvt_f16_u16', 'unsignedToHalf'),
             ('cvt_i16_f16', 'halfToSigned'), ('cvt_u16_f16', 'halfToUnsigned'),
             ('cvt_f16_f32', 'floatToHalf'), ('cvt_f32_f16', 'halfToFloat')]:
    op(m, 'conversion16.cpp', f'cvt16 .{{t}} .{o}', A, m.startswith('cvt_f16_'))
for m, o in [('cvt_f32_i32', 'signedToFloat'), ('cvt_f32_u32', 'unsignedToFloat'),
             ('cvt_i32_f32', 'floatToSigned'), ('cvt_u32_f32', 'floatToUnsigned'),
             ('cvt_nearest_i32_f32', 'nearest'), ('cvt_floor_i32_f32', 'floor')]:
    op(m, 'conversion32.cpp', f'cvt32 .{{t}} .{o}', A)
for m, o, regs in [('cvt_f64_i32', 'signedToDouble', 1), ('cvt_f64_u32', 'unsignedToDouble', 1),
                   ('cvt_f64_f32', 'floatToDouble', 1), ('cvt_f32_f64', 'doubleToFloat', 2),
                   ('cvt_i32_f64', 'doubleToSigned', 2), ('cvt_u32_f64', 'doubleToUnsigned', 2)]:
    op(m, 'conversion64.cpp', f'cvt64 .{{t}} .{o}', [('a', regs)])
for m, u, form, src in [('cvt_pk_norm_i16_f32', 'false', 'packedFloat', AB),
                        ('cvt_pk_norm_u16_f32', 'true', 'packedFloat', AB),
                        ('cvt_pk_norm_i16_f16', 'false', 'packedHalf', AB),
                        ('cvt_pk_norm_u16_f16', 'true', 'packedHalf', AB),
                        ('cvt_norm_i16_f16', 'false', 'half', A),
                        ('cvt_norm_u16_f16', 'true', 'half', A)]:
    op(m, 'normalized.cpp', f'cvtNorm .{{t}} {u} .{form}', src + [('b', 0)] * (src == A))
for k in range(4):
    op(f'cvt_f32_ubyte{k}', 'byte_conversion.cpp', f'cvtByte .{{t}} (.ubyte {k})', A)
op('cvt_off_f32_i4', 'byte_conversion.cpp', 'cvtByte .{t} .offI4', A)
op('cvt_pk_u8_f32', 'byte_conversion.cpp', 'cvtPkU8 .{t} false', ABC)
op('cvt_pkaccum_u8_f32', 'byte_conversion.cpp', 'cvtPkU8 .{t} true', ABC)
for m, u, p in [('cvt_i32_i16', 'false', 'false'), ('cvt_u32_u16', 'true', 'false'),
                ('cvt_pk_i16_i32', 'false', 'true'), ('cvt_pk_u16_u32', 'true', 'true')]:
    op(m, 'integer_conversion.cpp', f'cvtInt {u} {p}', AB if p == 'true' else A + [('b', 0)])
op('sat_pk_u8_i16', 'pack.cpp', 'cvtPack .{t} true', A + [('b', 0)])
op('pack_b32_f16', 'pack.cpp', 'cvtPack .{t} false', AB)
op('sat_pk4_i4_i8', 'nibble_pack.cpp', 'nibble true', A)
op('sat_pk4_u4_u8', 'nibble_pack.cpp', 'nibble false', A)
for m, o in [('cvt_pk_rtz_f16_f32', 'halfRtz'), ('cvt_pk_i16_f32', 'signed'),
             ('cvt_pk_u16_f32', 'unsigned')]:
    op(m, 'packed_conversion.cpp', f'cvtPacked .{{t}} .{o}', AB)
for m, f, o, src in [('cvt_f32_bf16', 'bf16', 'widen', A),
                     ('cvt_pk_bf16_f32', 'bf16', 'pack', AB),
                     ('cvt_sr_bf16_f32', 'bf16', 'stochastic', AB),
                     ('cvt_sr_pk_bf16_f32', 'bf16', 'stochasticPack', ABC),
                     ('cvt_pk_f16_f32', 'f16', 'pack', AB),
                     ('cvt_sr_f16_f32', 'f16', 'stochastic', AB),
                     ('cvt_sr_pk_f16_f32', 'f16', 'stochasticPack', ABC)]:
    pad = [(x, 0) for x in 'abc'[len(src):]]
    op(m, 'float16_conversion.cpp', f'cvtF16 .{f} .{o} {{gfx950}}', src + pad,
       o == 'stochastic')

# Kernels whose wave suffix goes after the family name (`cvt16W32`) and that take no target.
NO_TARGET = ('cvtInt', 'nibble', 'cvtF16')

FMT = {'f16': ('.f16', 'FP16'), 'bf16': ('.bf16', 'BF16'), 'f32': ('.f32', 'FP32'),
       'f64': ('.f64', 'FP64'), 'int': ('.int', 'integer')}

HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Conversion.Basic
import RjArith.Amdgpu.Conversion.Normalized
import RjArith.Amdgpu.Conversion.Byte
import RjArith.Amdgpu.Conversion.Pack
import RjArith.Amdgpu.Conversion.F16

/-!
# Basic conversion mirrors

Entry-point mirrors of `src/conversion/{conversion16,conversion32,conversion64,normalized,
byte_conversion,integer_conversion,pack,nibble_pack,packed_conversion,float16_conversion}.cpp`
(declared in `rj_arith_conversion.h`): @COUNT@ entry points, unsuffixed (RDNA3), gfx12, gfx942,
gfx950, gfx1250 and gfx10, Wave32 and Wave64. Each mirror is one kernel of
`RjArith.Amdgpu.Conversion` at the entry's target and operation, packaged by
`ConversionBasic.out`.

`d` has the element format of the entry's `nan_layout`; its written elements on written lanes
are NaN-free in the modes the inventory marks `loose`, and in mode 1 for the entries marked
`per-call` exactly when the same call with strict semantics fails (docs/SPEC.md §3). The status
operand (`trapsts` or `excp_flag_user`) is never written: every entry rejects FP status
reporting, so a recorded status word is returned unchanged.

Generated by `tools/gen/conversion_basic_mirrors.py`; regenerate instead of editing (`--check`
compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace ConversionBasic

/-- The semantics mode of `flags` (bits 18..16): 0 loose, 1 best effort, 2 strict, 3 strict
with FP status, 7 Compatibility.
Upstream: @COMMON@:25-30 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def semMode (flags : BitVec 64) : Nat := ((flags &&& semanticsMask) >>> 16).toNat

/-- `flags` with strict semantics, for the per-call NaN-freedom test.
Upstream: @COMMON@:25-30 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def asStrict (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- The written element of a single FP16/BF16 result: the half `ALU_HIGH_D` selects.
Upstream: @SRC@conversion16.cpp:85-99 @ @SHA@ -/
def highHalf (inst : BitVec 64) (e : Nat) : Bool := e == (if inst &&& aluHighD != 0 then 1 else 0)

/-- A source operand the entry point does not have: the shared kernel's unused source, which
upstream passes as a null pointer and never reads.
Upstream: @SRC@float16_conversion.cpp:161-164 @ @SHA@
Upstream: @SRC@integer_conversion.cpp:118 @ @SHA@
Spec: docs/SPEC.md §3 "Observable result" -/
def zero (n : Nat) : Vgpr n := Vector.replicate n 0

/-- The result of a conversion entry: `d` (`regs` VGPRs of format `fmt`) from `run` at the
call's flags and `exec`, free on the `written` elements of written lanes when the call is NaN-free
(its mode in `loose`, or mode 1 with `perCall` and `run` failing at strict semantics; that test
runs with EXEC 0, since every check of these kernels precedes their EXEC tests and reads no
operand, so it fails exactly when the call with `exec` does), and the status word
`status` unchanged when the record has it (inactive lanes and every output on error are
unchanged; modes 0 to 2 do not access status storage, and no entry here reports FP status).
Upstream: @COMMON@:97-99 @ @SHA@
Upstream: @COMMON@:103-116 @ @SHA@
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def out {n r : Nat} (f : Frame) (exec : BitVec n) (fmt : ElemFormat) (loose : List Nat)
    (perCall : Bool) (written : Nat → Bool) (status : Option String)
    (run : BitVec 64 → BitVec n → Except RjError (Conversion.Result n r)) :
    Except RjError MirrorOut := do
  let res ← run f.flags exec
  let m := semMode f.flags
  let free := loose.contains m ||
    (perCall && m == 1 && match run (asStrict f.flags) 0 with | .ok _ => false | .error _ => true)
  let d : OutOperand n := { name := "d", layout := ⟨fmt, r⟩, rep := res.d,
                            free := if free then Freedom.written res.written written else .exact }
  let st ← match status with
    | some s =>
      if f.has s && !f.isNull s then (fun v => [Output.status s v]) <$> f.word s 32 else pure []
    | none => pure []
  return ⟨n, .vgprs d :: st⟩

end ConversionBasic
'''


# The `nan_freedom` values each mode may have (None: absent).
NAN_FREEDOM = {'0': ('loose',), '1': ('loose', 'per-call', 'none', None), '2': ('none', None),
               '3': ('none', None), '7': ('loose', 'none', 'unknown', None)}


def fail(msg):
    raise Error(msg)


def definitions(rj):
    """name -> (file, first line, last line) of every entry definition in FILES."""
    defs = {}
    for fn in FILES:
        path = os.path.join(rj, 'lib', 'arith', 'src', 'conversion', fn)
        try:
            with open(path) as f:
                lines = f.read().split('\n')
        except OSError as e:
            fail(f'cannot read {path}: {e}')
        for i, line in enumerate(lines):
            m = re.match(r'int (rj_arith_\w+)\(', line)
            if not m:
                continue
            j = i
            while j < len(lines) and lines[j] != '}':
                j += 1
            if j == len(lines):
                fail(f'{m.group(1)}: no closing brace after {SRC}{fn}:{i + 1}')
            if m.group(1) in defs:
                fail(f'{m.group(1)}: defined twice')
            defs[m.group(1)] = (fn, i + 1, j + 1)
    return defs


def declarations(rj, names):
    """The line range of the declarations of `names` in the public conversion header."""
    path = os.path.join(rj, 'lib', 'arith', 'include', 'rj_arith', 'detail', 'rj_arith_conversion.h')
    try:
        with open(path) as f:
            lines = f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')
    want = set(names)
    found = [i + 1 for i, line in enumerate(lines)
             if (m := re.match(r'int (rj_arith_\w+)\(', line)) and m.group(1) in want]
    if len(found) != len(want):
        fail(f'{HEADER_SRC} declares {len(found)} of the {len(want)} entry points')
    last = found[-1]
    while last <= len(lines) and not lines[last - 1].rstrip().endswith(';'):
        last += 1
    return f'{found[0]}-{last}'


def inventory(root):
    path = os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')
    pat = re.compile(r'/conversion/(%s):(\d+)$' % '|'.join(re.escape(f) for f in FILES))
    entries = {}
    try:
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                m = pat.search(e.get('defined_at') or '')
                if m:
                    entries[e['entry']] = (m.group(1), int(m.group(2)), e)
    except (OSError, ValueError) as e:
        fail(f'cannot read {path}: {e}')
    return entries


def pinned(root):
    lock = os.path.join(root, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def mirror(name, inv, defs, sha):
    m = re.match(r'rj_arith_v_(\w+?)_w(32|64)(?:_(gfx\w+))?$', name)
    if not m or m.group(1) not in OPS or (m.group(3) or '') not in TARGETS:
        fail(f'{name}: no table row for this entry name')
    mnemonic, wave, suffix = m.group(1), m.group(2), m.group(3) or ''
    fn, call, sources, single = OPS[mnemonic]
    fdef, start, end = defs[name]
    if fdef != fn:
        fail(f'{name}: defined in {fdef}, the table expects {fn}')
    target, label = TARGETS[suffix]
    e = inv[2]
    ins = [o['name'] for o in e['operands']['inputs']]
    outs = e['operands']['outputs']
    vout = [o for o in outs if o['name'] == 'd']
    status = [o['name'] for o in outs if o['role'] == 'status_out']
    if len(vout) != 1 or len(outs) != 1 + len(status) or len(status) > 1:
        fail(f'{name}: unexpected outputs {[o["name"] for o in outs]}')
    fmt = vout[0]['nan_layout']['format']
    regs = vout[0]['write_extent'][0]
    if fmt not in FMT or vout[0]['write_extent'][1] != int(wave):
        fail(f'{name}: unexpected d layout {vout[0]["nan_layout"]} {vout[0]["write_extent"]}')
    expected = [s for s, r in sources if r]
    if [x for x in ins if x != 'mode'] != expected:
        fail(f'{name}: inventory inputs {ins}, the table expects {expected}')
    family = call.split()[0]
    if family in NO_TARGET and suffix not in ('', 'gfx950'):
        fail(f'{name}: target suffix on a target-free kernel')
    if family == 'cvt64':
        want = 2 if mnemonic.startswith('cvt_f64_') else 1
        if regs != want:
            fail(f'{name}: d has {regs} VGPRs, expected {want}')
    elif regs != 1:
        fail(f'{name}: d has {regs} VGPRs')
    modes = e['modes']
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        fail(f'{name}: inventory modes {sorted(modes) if isinstance(modes, dict) else modes!r}, '
             f'expected {", ".join(sorted(NAN_FREEDOM))}')
    for k, allowed in NAN_FREEDOM.items():
        nf = modes[k].get('nan_freedom') if isinstance(modes[k], dict) else modes[k]
        if not isinstance(modes[k], dict) or nf not in allowed:
            fail(f'{name}: mode {k}: nan_freedom {nf!r}, expected one of '
                 f'{", ".join(str(a) for a in allowed)}')
    loose = sorted(int(k) for k, v in modes.items() if v.get('nan_freedom') == 'loose')
    per_call = [k for k, v in modes.items() if v.get('nan_freedom') == 'per-call']
    head, _, rest = call.partition(' ')
    rest = rest.replace('{t}', target).replace('{gfx950}', 'true' if suffix == 'gfx950' else 'false')
    kernel = f'Conversion.{head}W{wave}' + (f' {rest}' if rest else '')
    ctrl = 'mode' if 'mode' in ins else 'inst'
    lines = []
    mn = 'V_' + mnemonic.upper()
    fdesc, fname = FMT[fmt]
    if fmt == 'int':
        free = '`d` integer (exact)'
    else:
        part = ('the half `ALU_HIGH_D` selects' if single else
                'both halves' if fmt in ('f16', 'bf16') else 'one element')
        modes = ', '.join(str(x) for x in loose)
        free = f'`d` {fname} ({part}), NaN-free in mode{"s" if len(loose) > 1 else ""} {modes}'
        if per_call:
            free += ', in mode 1 when strict rejects the call'
    st = f'; `{status[0]}` unchanged' if status else ''
    lines.extend(textwrap.wrap(f'/-- `{mn}`, {label}, Wave{wave}: `{kernel}`; {free}{st}.',
                               width=100, break_long_words=False, break_on_hyphens=False))
    lines.append(f'Upstream: {SRC}{fn}:{start}-{end} @ {sha}')
    fwd = e.get('forwards_to') or {}
    if fwd.get('kind') == 'public' and fwd.get('name') in defs:
        ffn, fs, fe = defs[fwd['name']]
        lines.append(f'Upstream: {SRC}{ffn}:{fs}-{fe} @ {sha}')
    lines[-1] += ' -/'
    lines.append(f'def {name} : Mirror := fun f => do')
    if ctrl == 'mode':
        lines.append('  let inst ← f.word "mode" 64')
    else:
        lines.append('  let inst ← f.instructionFlags')
    lines.append(f'  let exec ← f.exec {wave}')
    vector = family == 'cvt64'
    if regs == 1 and not vector:
        lines.append(f'  let d ← f.vgpr "d" {wave}')
    else:
        lines.append(f'  let d ← f.vgprs "d" {wave} {regs}')
    args = []
    for s, r in sources:
        if r == 0:
            args.append(f'(ConversionBasic.zero {wave})')
            continue
        args.append(s)
        if r == 1 and not vector:
            lines.append(f'  let {s} ← f.vgpr "{s}" {wave}')
        else:
            lines.append(f'  let {s} ← f.vgprs "{s}" {wave} {r}')
    if fmt == 'int':
        lead = f'  ConversionBasic.out f exec .int [] false (fun _ => false)'
    else:
        written = '(ConversionBasic.highHalf inst)' if single else '(fun _ => true)'
        lead = (f'  ConversionBasic.out f exec {fdesc} [{", ".join(str(x) for x in loose)}] '
                f'{"true" if per_call else "false"} {written}')
    lead += f' {"(some " + chr(34) + status[0] + chr(34) + ")" if status else "none"}'
    lines.append(lead)
    lines.append(f'    fun flags exec => {kernel} flags inst exec d {" ".join(args)}')
    return '\n'.join(lines)


def generate(root, rj):
    defs = definitions(rj)
    inv = inventory(root)
    sha = pinned(root)
    names = sorted(inv, key=lambda n: (FILES.index(inv[n][0]), inv[n][1]))
    if len(names) != ENTRIES:
        fail(f'expected {ENTRIES} inventory entries in the conversion files, found {len(names)}')
    for n in names:
        if n not in defs:
            fail(f'{n}: no definition upstream')
        fn, line, _ = inv[n]
        if (defs[n][0], defs[n][1]) != (fn, line):
            fail(f'{n}: inventory says {fn}:{line}, upstream defines it at '
                 f'{defs[n][0]}:{defs[n][1]}')
    decl = declarations(rj, names)
    out = [HEADER.rstrip('\n').replace('@COUNT@', str(ENTRIES)).replace('@SRC@', SRC).replace('@SHA@', sha)
           .replace('@COMMON@', COMMON).replace('@HEADER_SRC@', HEADER_SRC).replace('@DECL@', decl)]
    for n in names:
        out.append('')
        out.append(mirror(n, inv[n], defs, sha))
    out.append('')
    out.append('namespace ConversionBasic')
    out.append('')
    out.append(f'/-- The basic conversion registry: the {ENTRIES} entry points of the conversion')
    out.append('sources above, in source order.')
    out.append(f'Upstream: {HEADER_SRC}:{decl} @ {sha} -/')
    out.append('def registry : List (String × Mirror) :=')
    out.append('  mirrors% [' + ',\n    '.join(', '.join(names[i:i + 2])
                                             for i in range(0, len(names), 2)) + ']')
    out.append('')
    out.append('end ConversionBasic')
    out.append('')
    out.append('end RjArith.Api')
    return '\n'.join(out) + '\n'


def main(argv):
    args = argv[1:]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check = '--check' in args
    if check:
        args.remove('--check')
    if '--root' in args:
        i = args.index('--root')
        if i + 1 >= len(args):
            print('conversion_basic_mirrors: --root needs a directory', file=sys.stderr)
            return 2
        root = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or args[0].startswith('-'):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        text = generate(root, args[0])
    except Error as e:
        print(f'conversion_basic_mirrors: {e}', file=sys.stderr)
        return 2
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        print(f'conversion_basic_mirrors: malformed input: {type(e).__name__}: {e}',
              file=sys.stderr)
        return 2
    out = os.path.join(root, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'conversion_basic_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'conversion_basic_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'conversion_basic_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'conversion_basic_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'conversion_basic_mirrors: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
