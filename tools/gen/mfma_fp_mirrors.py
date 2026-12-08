#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/MfmaFp.lean: the mirrors of the CDNA floating-point MFMA and SMFMAC entry
points (Batch 6 unit "FP MFMA/SMFMAC").

The entries are every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in
src/mfma/mfma_f32.cpp, mfma_f64.cpp, mfma_half.cpp, mfma_mixed.cpp, mfma_fp8.cpp or
smfmac_float.cpp. Per entry the generator requires the upstream body (white space normalised, `//`
comments dropped) to be exactly the inventory's forward (`forwards_to`: `return <name><<template
arguments>>(<the entry's parameters>);`), binds its template arguments to the dispatcher's template
parameters and defaults, parsed from the pinned upstream source; reads the control parameter name
from the signature, the operand extents from the inventory (checked against the shape formulas of
the kernels), the `nan_freedom` of every mode (exactly the modes 0, 1, 2, 3 and 7; checked against
the kernels, see `freedom`), and the definition's line range (from `defined_at` to the closing
brace); and emits one mirror, its `_eq` theorem and the family registry.

Usage: mfma_fp_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/MfmaFp.lean instead of writing it; print a
           unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root: the inventory is REPO/inventory/db/semantic_mapping.jsonl and the
           output REPO/RjArith/Api/MfmaFp.lean (default: this repository)
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'MfmaFp.lean')
SHA = 'e74d2436'
PREFIX = 'emulation/rocjitsu/'
SRC = 'lib/arith/src/mfma/'
FILES = ['mfma_f32.cpp', 'mfma_f64.cpp', 'mfma_half.cpp', 'mfma_mixed.cpp', 'mfma_fp8.cpp',
         'smfmac_float.cpp']
MODELS = {'rocjitsu::arith::MfmaF32Model::Default': '.default',
          'rocjitsu::arith::MfmaF32Model::Gfx908': '.gfx908',
          'rocjitsu::arith::MfmaF32Model::Gfx90a': '.gfx90a'}


class GenError(Exception):
    """An upstream definition or inventory record the generator does not recognise."""


def read_lines(rj, path):
    with open(os.path.join(rj, path[len(PREFIX):])) as f:
        return f.read().split('\n')


def def_range(rj, defined_at):
    path, line = defined_at.rsplit(':', 1)
    start = int(line)
    src = read_lines(rj, path)
    for i in range(start - 1, len(src)):
        if src[i] == '}':
            return path, start, i + 1
    raise GenError(f'no closing brace after {defined_at}')


def body(rj, path, lo, hi):
    """(parameter names, body) of the definition at lines lo..hi of `path`: `//` comments
    dropped, white space collapsed, no spaces inside parentheses."""
    text = ' '.join(re.sub(r'//.*', '', x) for x in read_lines(rj, path)[lo - 1:hi])
    text = re.sub(r'\s+', ' ', text).strip().replace('( ', '(').replace(' )', ')')
    sig, _, rest = text.partition('{')
    params = [re.findall(r'\w+', p)[-1] for p in sig[sig.index('(') + 1:sig.rindex(')')].split(',')]
    return params, rest.strip()


def template_params(rj, file, name):
    """The template parameters `(type, name, default)` of dispatcher `name` in `file`."""
    text = '\n'.join(read_lines(rj, PREFIX + SRC + file))
    m = re.search(r'template <([^<>]*)>\s*int ' + re.escape(name) + r'\(', text)
    if not m:
        raise GenError(f'no template dispatcher {name} in {file}')
    params = []
    for p in m.group(1).split(','):
        p = ' '.join(p.split())
        pm = re.fullmatch(r'(int|bool|rocjitsu::arith::MfmaF32Model) (\w+)(?: = (\S+))?', p)
        if not pm:
            raise GenError(f'{file}: unrecognised template parameter {p!r} of {name}')
        params.append(pm.groups())
    return params


def bind(params, args, entry):
    if len(args) > len(params):
        raise GenError(f'{entry}: {len(args)} template arguments for {len(params)} parameters')
    out = {}
    for i, (ty, name, default) in enumerate(params):
        v = args[i] if i < len(args) else default
        if v is None:
            raise GenError(f'{entry}: no value for template parameter {name}')
        if ty == 'int':
            out[name] = int(v)
        elif ty == 'bool':
            out[name] = {'true': True, 'false': False}[v]
        else:
            if v not in MODELS:
                raise GenError(f'{entry}: unknown model {v}')
            out[name] = v
    return out


def lb(b):
    return 'true' if b else 'false'


def model_doc(v):
    return '`' + v.rsplit('::', 1)[1] + '`'


MODES = ('0', '1', '2', '3', '7')


def entries(rj, root=ROOT):
    rows = []
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            d = r['defined_at']  # every row has one
            if r['category'] == 'arithmetic' and any(d.startswith(PREFIX + SRC + x + ':')
                                                     for x in FILES):
                rows.append(r)
    order = {x: i for i, x in enumerate(FILES)}
    rows.sort(key=lambda r: (order[r['defined_at'].rsplit('/', 1)[1].split(':')[0]],
                             int(r['defined_at'].rsplit(':', 1)[1])))
    cache = {}
    out = []
    for r in rows:
        e = r['entry']
        file = r['defined_at'].rsplit('/', 1)[1].split(':')[0]
        fw = r.get('forwards_to') or {}
        if fw.get('kind') != 'explicit-template':
            raise GenError(f'{e}: not an explicit-template forwarder')
        fn = fw['name']
        key = (file, fn)
        if key not in cache:
            cache[key] = template_params(rj, file, fn)
        t = bind(cache[key], fw['template_args'], e)
        sig = [p[1] for p in r['signature']['params']]
        ins = {o['name']: o for o in r['operands']['inputs']}
        outs = r['operands']['outputs']
        if len(outs) != 1 or outs[0]['name'] != 'd':
            raise GenError(f'{e}: expected the one output d')
        dregs = outs[0]['write_extent'][0]
        fmt = outs[0]['nan_layout']['format']
        if not isinstance(r['modes'], dict) or sorted(r['modes']) != sorted(MODES):
            got = sorted(r['modes']) if isinstance(r['modes'], dict) else r['modes']
            raise GenError(f"{e}: inventory modes {got!r}, expected {', '.join(MODES)}")
        modes = {m: r['modes'][m] for m in MODES}
        nf = {m: modes[m].get('nan_freedom') for m in MODES}
        path, lo, hi = def_range(rj, r['defined_at'])
        params, text = body(rj, path, lo, hi)
        want = f"return {fn}<{', '.join(fw['template_args'])}>({', '.join(params)}); }}"
        if text != want:
            raise GenError(f'{e}: the upstream body is not the inventory forward {want!r}: {text}')
        out.append(dict(entry=e, file=file, fn=fn, t=t, targs=fw['template_args'], ctl=sig[1],
                        sig=sig, ins=ins, dregs=dregs, fmt=fmt, nf=nf,
                        rule1=modes['1'].get('nan_freedom_rule'), path=path, lo=lo, hi=hi,
                        mnemonic=r['mnemonic'], declared_at=r['declared_at']))
    return out


def extent(x, name):
    o = x['ins'].get(name)
    if o is None or 'read_extent' not in o:
        raise GenError(f"{x['entry']}: no read extent of {name}")
    return o['read_extent']


def expect(x, name, got, want):
    if got != want:
        raise GenError(f"{x['entry']}: {name} extent {got}, the kernel shape gives {want}")


def plan(x):
    """The kernel call, operands, scale operands, mode-1 and mode-7 NaN freedom, and description of
    one entry. Mode 1 is `loose` where the kernel's best effort never runs an exact model,
    `per-call` where it runs one for some calls (strict rejects the others), and absent (None)
    where it always runs one; mode 7 is a key of MODE7."""
    t, e, file, fn = x['t'], x['entry'], x['file'], x['fn']
    ops = [('a', extent(x, 'a')), ('b', extent(x, 'b'))]
    if file == 'smfmac_float.cpp':
        m, k, bits = t['M'], t['K'], t['Bits']
        per = 32 // bits
        expect(x, 'a', ops[0][1], m * k // 2 // 64 // per)
        expect(x, 'b', ops[1][1], m * k // 64 // per)
        expect(x, 'index', extent(x, 'index'), 1)
        expect(x, 'd', x['dregs'], m * m // 64)
        ops = [('d', x['dregs'])] + ops + [('index', 1)]
        call = (f"Mfma.Smfmac.smfmacFloat {m} {k} {bits} {lb(t['BfA'])} {lb(t['BfB'])} "
                f"{lb(t['Fnuz'])} {lb(t['Gfx942'])}")
        kind = ('BF16' if t['BfA'] else 'FP16') if bits == 16 else \
            ('BF8' if t['BfA'] else 'FP8') + '/' + ('BF8' if t['BfB'] else 'FP8')
        desc = f"{kind} sparse inputs{', gfx942 exact modes' if t['Gfx942'] else ''}"
        return call, ops, None, None if t['Gfx942'] else 'loose', 'none', desc
    c = extent(x, 'c')
    if file == 'mfma_f64.cpp':
        m, batch = t['M'], t['Batch']
        expect(x, 'a', ops[0][1], 2)
        expect(x, 'b', ops[1][1], 2)
        expect(x, 'c', c, 2 * m * m * batch // 64)
        expect(x, 'd', x['dregs'], c)
        gfx950 = fn == 'evaluate_gfx950'
        call = f"Mfma.{'f64Gfx950' if gfx950 else 'f64'} ⟨{m}, 4, {batch}⟩"
        desc = 'FP64, NEG/ABS controls, gfx950 exact per-step model' if gfx950 else \
            'FP64, NEG controls'
        return (call, ops + [('c', c)], None, 'per-call' if gfx950 else 'loose',
                'f64' if gfx950 else 'loose', desc)
    m, k = t['M'], t['K']
    batch = t.get('Batch', 1)
    expect(x, 'c', c, m * m * batch // 64)
    expect(x, 'd', x['dregs'], c)
    ops = ops + [('c', c)]
    if file == 'mfma_mixed.cpp':
        expect(x, 'a', ops[0][1], 8)
        expect(x, 'b', ops[1][1], 8)
        scaled = t['Scaled']
        call = f"Mfma.Mixed.mfmaMixed ⟨{m}, {k}, 1⟩ {lb(scaled)}"
        desc = ('block-scaled ' if scaled else '') + 'FP8/BF8/FP6/BF6/FP4 inputs'
        return (call, ops, 'scaled' if scaled else 'unscaled', 'per-call' if scaled else None,
                'loose', desc)
    lanes = m * k * batch // 64
    if file == 'mfma_f32.cpp':
        if fn == 'evaluate_gfx950':
            expect(x, 'a', ops[0][1], lanes)
            expect(x, 'b', ops[1][1], lanes)
            return (f"Mfma.f32Gfx950 ⟨{m}, {k}, {batch}⟩", ops, None, 'per-call', 'f32',
                    'FP32 inputs, gfx950 exact per-step model')
        expect(x, 'a', ops[0][1], lanes)
        expect(x, 'b', ops[1][1], lanes)
        call = (f"Mfma.f32 ⟨{m}, {k}, {batch}⟩ {lb(t['Xf32'])} {lb(t['Gfx942'])} "
                f"{MODELS[t['Model']]}")
        desc = (f"{'XF32' if t['Xf32'] else 'FP32'} inputs, {model_doc(t['Model'])} model"
                f"{', gfx942 exact modes' if t['Gfx942'] else ''}")
        return call, ops, None, 'per-call' if t['Gfx942'] else 'loose', 'loose', desc
    if file == 'mfma_half.cpp':
        expect(x, 'a', ops[0][1], lanes // 2)
        expect(x, 'b', ops[1][1], lanes // 2)
        call = (f"Mfma.half ⟨{m}, {k}, {batch}⟩ {lb(t['Bf16'])} {lb(t['Gfx942'])} "
                f"{MODELS[t['Model']]}")
        desc = (f"{'BF16' if t['Bf16'] else 'FP16'} inputs, {model_doc(t['Model'])} model"
                f"{', gfx942 exact modes' if t['Gfx942'] else ''}")
        return call, ops, None, 'per-call' if t['Gfx942'] else 'loose', 'loose', desc
    if file == 'mfma_fp8.cpp':
        expect(x, 'a', ops[0][1], lanes // 4)
        expect(x, 'b', ops[1][1], lanes // 4)
        call = f"Mfma.fp8 ⟨{m}, {k}, 1⟩ {lb(t['Bf8A'])} {lb(t['Bf8B'])} {lb(t['Fnuz'])}"
        kind = ('BF8' if t['Bf8A'] else 'FP8') + '/' + ('BF8' if t['Bf8B'] else 'FP8')
        desc = f"{kind} inputs, " + ('FNUZ, gfx942 exact modes' if t['Fnuz'] else 'OCP')
        return call, ops, None, 'per-call' if t['Fnuz'] else 'loose', 'loose', desc
    raise GenError(f'{e}: unknown file {file}')


# Mode-1 `nan_freedom` (None: absent) -> (`Amdgpu.Math.ModeFreedom`, description).
MODE1 = {
    'loose': ('.loose', 'mode 1 loose (NaN-free)'),
    'per-call': ('.perCall', 'mode 1 NaN-free when strict rejects the call'),
    None: ('.exact', 'mode 1 bit-exact'),
}

# Kernel mode-7 kind -> (inventory `nan_freedom`, `Amdgpu.Math.ModeFreedom`, description).
MODE7 = {
    'loose': ('loose', '.loose', 'mode 7 loose (NaN-free)'),
    'f32': ('unknown', '.exact',
            'mode 7 bit-exact (binary-observed `Mfma.gfx950F32FmaOrder`)'),
    'f64': ('unknown', '.exact', 'mode 7 bit-exact (binary-observed `Mfma.mfmaF64FmaOrder`)'),
    'none': ('none', '.exact', 'mode 7 bit-exact (`matrixNanFma`)'),
}


def shown(v):
    return 'absent' if v is None else v


def freedom(x, m1, m7):
    """The `Amdgpu.Math.UnaryFreedom` rule of one entry and its description, from the inventory's
    `nan_freedom` of every mode. Accepted: mode 0 `loose`; mode 1 `loose`, `per-call` (rule
    `strict-controls`) or absent, and the value `plan` gives for the kernel; modes 2 and 3 absent;
    mode 7 the value MODE7 gives for the kernel. Anything else is a GenError. The mirror decides a
    `per-call` call by the kernel's own path (`Mfma.Out.loose`), not by the inventory's
    `nan_freedom_controls` summary: the kernels reject strict semantics exactly where best effort
    runs the loose model."""
    e, nf = x['entry'], x['nf']
    if nf['0'] != 'loose':
        raise GenError(f"{e}: mode 0 nan_freedom {shown(nf['0'])}, expected loose")
    for m in ('2', '3'):
        if nf[m] is not None:
            raise GenError(f'{e}: mode {m} nan_freedom {nf[m]}, expected absent')
    if nf['1'] not in MODE1:
        raise GenError(f"{e}: mode 1 nan_freedom {nf['1']}, expected loose, per-call or absent")
    if nf['1'] != m1:
        raise GenError(f"{e}: mode 1 nan_freedom {shown(nf['1'])}, the kernel gives {shown(m1)}")
    if m1 == 'per-call' and x['rule1'] != 'strict-controls':
        raise GenError(f"{e}: mode 1 per-call rule {shown(x['rule1'])}, expected strict-controls")
    nf7, lean7, doc7 = MODE7[m7]
    if nf['7'] != nf7:
        raise GenError(f"{e}: mode 7 nan_freedom {shown(nf['7'])}, the kernel gives {nf7}")
    lean1, doc1 = MODE1[m1]
    return f'⟨{lean1}, {lean7}⟩', f'{doc1}; {doc7}'

HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/mfma_fp_mirrors.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Api.MathUnary
import RjArith.Amdgpu.Matrix.Mfma
import RjArith.Amdgpu.Matrix.MfmaMixed
import RjArith.Amdgpu.Matrix.Smfmac

/-!
# CDNA floating-point MFMA and SMFMAC mirrors

Entry-point mirrors of Batch 6 unit "FP MFMA/SMFMAC": the dense MFMA with FP32 results and FP32,
XF32, FP16, BF16 or FP8/BF8 inputs (`mfma_f32.cpp`, `mfma_half.cpp`, `mfma_fp8.cpp`), the FP64
MFMA (`mfma_f64.cpp`), the gfx950 mixed-format and block-scaled MFMA (`mfma_mixed.cpp`) and the
floating-point SMFMAC (`smfmac_float.cpp`) of gfx908, gfx90a, gfx942 and gfx950. The kernels are
in `RjArith.Amdgpu.Matrix.Mfma` (`MfmaGfx942`, `Mfma`, `MfmaMixed`, `Smfmac`).

Every mirror returns `d`: FP32 elements, or FP64 register pairs. Its NaN freedom (docs/SPEC.md
§3) is the inventory's `nan_freedom` of each mode (checked against the kernel by the generator),
as an `Amdgpu.Math.UnaryFreedom` rule: mode 0 is NaN-free; mode 1 is NaN-free (`loose`) where best
effort never runs an exact model, NaN-free when strict semantics rejects the call (`per-call`:
gfx942 exact modes, gfx950 FP32 and FP64, block-scaled mixed-format) where it runs one for some
calls, and bit-exact (absent) where it always runs one (unscaled mixed-format, gfx942 SMFMAC);
mode 7 is NaN-free where the entry's Compatibility is loose (`loose`), and bit-exact for the
gfx950 FP32 and FP64 forms (`unknown`, hardware-captured evidence; the binary-observed NaN orders
`Mfma.gfx950F32FmaOrder` and `Mfma.mfmaF64FmaOrder`) and for every SMFMAC (`none`; the inherited
`matrixNanFma` priority); modes 2 and 3 are bit-exact. Operands are read with their inventory
extents (checked against the kernel shapes by the generator). Each mirror has an `_eq` theorem: on
a complete frame it is its kernel.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu.Matrix

namespace MfmaFp

/-- The result `d` of `r` VGPRs of `fmt` elements: every element is free in every lane (matrix
forms ignore EXEC) when the call is NaN-free under the entry's `rule`
(`Amdgpu.Math.UnaryFreedom.nanFreeCall`), otherwise all are exact. A `perCall` best-effort call is
NaN-free when the same call in strict semantics is rejected, that is, when the kernel ran its
loose model (`Mfma.Out.loose`): every kernel rejects strict semantics exactly where best effort
falls back to the loose model.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:370-385 @ e74d2436 -/
def out {r : Nat} (fmt : ElemFormat) (flags : BitVec 64) (rule : Amdgpu.Math.UnaryFreedom)
    (o : Mfma.Out r) : MirrorOut :=
  let free : Freedom 64 :=
    if rule.nanFreeCall flags (fun _ => o.loose) then (fun _ _ => true) else Freedom.exact
  let x : OutOperand 64 := { name := "d", layout := ⟨fmt, r⟩, rep := o.d, free := free }
  ⟨64, [.vgprs x]⟩

/-- The scale operands of the unscaled mixed-format forms (unread; upstream passes `nullptr`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_mixed.cpp:22-26 @ e74d2436 -/
def noScale : Vector (BitVec 32) 64 := Vector.replicate 64 0

end MfmaFp
'''


def mirror(x):
    call, ops, scale, m1, m7, desc = plan(x)
    rule, fdoc = freedom(x, m1, m7)
    e = x['entry']
    fmt = {'f32': '.f32', 'f64': '.f64'}[x['fmt']]
    arch = re.search(r'_w64(?:_(gfx\w+))?$', e)
    if not arch:
        raise GenError(f'{e}: not a Wave64 entry')
    where = f", {arch.group(1)}" if arch.group(1) else ''
    targs = ', '.join(a.rsplit('::', 1)[-1] for a in x['targs'])
    inst = x['ctl'] == 'instruction_flags'
    if not inst and x['ctl'] != 'controls':
        raise GenError(f"{e}: control parameter {x['ctl']}")
    if [p for p in x['sig'][2:] if p != 'd'] != [o for o, _ in ops if o != 'd'] + \
            (['scale_a', 'scale_b'] if scale == 'scaled' else []):
        raise GenError(f"{e}: parameters {x['sig']}")
    reads = ' '.join(f'(← f.vgprs "{o}" 64 {n})' for o, n in ops)
    args = ' '.join(o for o, _ in ops)
    binders = ' '.join(f'({o} : Vector (Vgpr 64) {n})' for o, n in ops)
    frame_ops = [f'("{o}", .ofVgprs {o})' for o, _ in ops]
    if scale == 'scaled':
        reads += ' (← f.elems "scale_a" 32 64) (← f.elems "scale_b" 32 64)'
        args += ' scaleA scaleB'
        binders += ' (scaleA scaleB : Vector (BitVec 32) 64)'
        frame_ops += ['("scale_a", .ofElems scaleA)', '("scale_b", .ofElems scaleB)']
    elif scale == 'unscaled':
        reads += ' MfmaFp.noScale MfmaFp.noScale'
        args += ' MfmaFp.noScale MfmaFp.noScale'
    if inst:
        read_ctl = 'f.instructionFlags'
        frame = f'(.complete flags (some ctl) none\n      [{", ".join(frame_ops)}])'
    else:
        read_ctl = 'f.word "controls" 64'
        frame = (f'(.complete flags none none\n      [("controls", .ofWord ctl), '
                 f'{", ".join(frame_ops)}])')
    up = f"Upstream: {x['path']}:{x['lo']}-{x['hi']} @ {SHA}"
    return f'''/-- `{x['mnemonic'].upper()}`, Wave64{where}: `{x['fn']}<{targs}>`: {desc}; {fdoc}.
{up} -/
def {e} : Mirror := fun f => do
  let ctl ← {read_ctl}
  MfmaFp.out {fmt} f.flags {rule} <$>
    {call} f.flags ctl {reads}

theorem {e}_eq (flags ctl : BitVec 64) {binders} :
    {e} {frame} =
      MfmaFp.out {fmt} flags {rule} <$> {call} flags ctl {args} := by
  frame_simp [{e}]
'''


def declarations(rj, xs):
    """The header and line ranges of the entries' declarations (each from its `declared_at` line
    to the line ending in `;`), merged across blank and comment lines."""
    paths = {x['declared_at'].rsplit(':', 1)[0] for x in xs}
    if len(paths) != 1:
        raise GenError(f'declarations in {sorted(paths)}')
    path = paths.pop()
    src = read_lines(rj, path)
    spans = []
    for x in xs:
        start = end = int(x['declared_at'].rsplit(':', 1)[1])
        while end <= len(src) and not src[end - 1].rstrip().endswith(';'):
            end += 1
        if end > len(src):
            raise GenError(f"no end of the declaration at {x['declared_at']}")
        spans.append((start, end))
    merged = []
    for start, end in sorted(spans):
        if merged and all(not src[i - 1].strip() or src[i - 1].lstrip().startswith('//')
                          for i in range(merged[-1][1] + 1, start)):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return path, ','.join(f'{a}-{b}' for a, b in merged)


def wrap_registry(names):
    lines, cur = [], '  mirrors% ['
    for i, n in enumerate(names):
        piece = n + (', ' if i + 1 < len(names) else ']')
        if len(cur) + len(piece.rstrip()) > 100:
            lines.append(cur.rstrip())
            cur = '    '
        cur += piece
    lines.append(cur)
    return '\n'.join(lines)


def render(rj, root=ROOT):
    xs = entries(rj, root)
    body = [HEADER]
    for x in xs:
        body.append(mirror(x))
    names = [x['entry'] for x in xs]
    path, ranges = declarations(rj, xs)
    body.append(f'''namespace MfmaFp

/-- The registry of the CDNA floating-point MFMA/SMFMAC entry points ({len(names)} mirrors).
Upstream: {path}:{ranges} @ {SHA} -/
def registry : List (String × Mirror) :=
{wrap_registry(names)}

end MfmaFp

end RjArith.Api
''')
    return '\n'.join(body), len(names)


def usage(msg):
    print(f'mfma_fp_mirrors.py: {msg}', file=sys.stderr)
    print('usage: mfma_fp_mirrors.py RJ_DIR [--check] [--root REPO]', file=sys.stderr)
    return 2


def main(argv):
    check, root, rest = False, ROOT, []
    i = 0
    while i < len(argv):
        if argv[i] == '--check':
            check = True
        elif argv[i] == '--root':
            if i + 1 >= len(argv):
                return usage('--root needs a directory')
            root = argv[i + 1]
            i += 1
        else:
            rest.append(argv[i])
        i += 1
    if len(rest) != 1:
        return usage('expected RJ_DIR')
    rj = rest[0]
    try:
        text, n = render(rj, root)
    except GenError as err:
        print(f'mfma_fp_mirrors.py: {err}', file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError, IndexError, TypeError, AttributeError) as err:
        # Unreadable files and malformed inventory records (JSON, `defined_at`, template
        # arguments, signatures, record shapes).
        print(f'mfma_fp_mirrors.py: {type(err).__name__}: {err}', file=sys.stderr)
        return 2
    target = os.path.join(root, OUT)
    if check:
        if not os.path.exists(target):
            print(f'{target} is missing')
            return 1
        with open(target) as f:
            old = f.read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), target, 'generated'))
            print(f'{target} differs from the generator output')
            return 1
        print(f'{target}: {n} mirrors, up to date')
        return 0
    with open(target, 'w') as f:
        f.write(text)
    print(f'wrote {target}: {n} mirrors')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as err:  # fail closed: exit 1 only means that --check found a difference
        print(f'mfma_fp_mirrors.py: {type(err).__name__}: {err}', file=sys.stderr)
        sys.exit(2)
