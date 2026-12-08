#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/Wmma1250.lean: the mirrors of Batch 4 unit "gfx1250 FP WMMA/SWMMAC".

The entries are every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in
src/wmma/{wmma_gfx1250_f32,wmma_gfx1251_f64,wmma_gfx1250_half,wmma_gfx1250_fp8,wmma_gfx1250_mixed,
swmmac_gfx1250_float}.cpp. The FP32 16x16x4 and FP64 entries are kernels of their own (a fixed
mirror each); every other entry forwards to its file's `evaluate<...>` template. Per entry the
generator requires the whole body (white space normalised, `//` comments dropped) to be that one
call, `return evaluate<...>(...)` with the entry's own parameters in order, binds the call's
template arguments to the parameter names and defaults of that file's `evaluate` declaration
(`template <int M, int Block = 0>`), checks them against the entry name, picks the mirror template
of the file, and checks against the inventory: the parameters (a `controls` word or
`instruction_flags`), the operand read extents (M8) against the shape formulas of the upstream
sources, the write extent and format of `d` (`nan_layout`), and the NaN-free modes (`nan_freedom`,
exactly the modes 0, 1, 2, 3 and 7): `loose` in modes 0 and 1, `none` or absent in modes 2 and 3,
and in mode 7 `loose` exactly for the files whose template passes `compatLoose = true` to `nanFree`
(else `none` or absent); any other value is an error. The direct FP32 and FP64 kernels are not
parsed; their cited definitions are pinned by tools/check_lean_citations.py. It emits the module
header with the templates (citing each file's `evaluate` line range), one mirror per entry with its
`_eq` theorem (citing the definition's line range), and the registry (citing the header
declarations).

Usage: wmma1250_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/Wmma1250.lean instead of writing it;
           print a unified diff and exit 1 when it differs (or is missing)
  --root   repository root (default: this repository): the output file, the inventory and the
           upstream lock
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHA = None  # the pinned short commit (inventory/upstream.lock.json), set by generate
PREFIX = 'emulation/rocjitsu/'
WMMA = 'lib/arith/src/wmma/'
# (file, kind, section heading); the FP32 and FP64 files share their section.
FILES = [('wmma_gfx1250_f32.cpp', 'f32', 'FP32 and FP64'),
         ('wmma_gfx1251_f64.cpp', 'f64', 'FP32 and FP64'),
         ('wmma_gfx1250_half.cpp', 'half', 'FP16/BF16 inputs'),
         ('wmma_gfx1250_fp8.cpp', 'fp8', 'OCP FP8/BF8 inputs'),
         ('wmma_gfx1250_mixed.cpp', 'mixed', 'Mixed formats'),
         ('swmmac_gfx1250_float.cpp', 'swmmac', 'Sparse (SWMMAC)')]
OUT = os.path.join('RjArith', 'Api', 'Wmma1250.lean')
# The `compatLoose` argument each file's mirror template passes to `nanFree`: whether mode 7 is
# NaN-free (`nan_freedom` `loose`) or bit-exact (`none`).
COMPAT_LOOSE = {'f32': True, 'f64': True, 'half': False, 'fp8': True, 'mixed': True,
                'swmmac': False}
HALF_FORMS = {'Wmma1250Form::F32F16': ('f32F16', 'f32', 'f16'),
              'Wmma1250Form::F32Bf16': ('f32Bf16', 'f32', 'bf16'),
              'Wmma1250Form::F16': ('f16', 'f16', 'f16'),
              'Wmma1250Form::Bf16': ('bf16', 'bf16', 'bf16'),
              'Wmma1250Form::Bf16F32': ('bf16F32', 'bf16f32', 'bf16')}
SWMMAC_RESULTS = {'0': ('f32', 'f32'), '1': ('f16', 'f16'), '2': ('bf16', 'bf16'),
                  '3': ('bf16F32', 'bf16f32')}


class GenError(Exception):
    """An upstream definition or inventory record the generator does not recognise."""


def check(cond, what):
    """Fail closed (also under `python3 -O`, which drops `assert`): raise GenError naming `what`
    when `cond` does not hold."""
    if not cond:
        raise GenError(f'unexpected upstream or inventory data: {what!r}')


def lean_bool(s):
    if s not in ('true', 'false'):
        raise GenError(f'not a bool template argument: {s!r}')
    return s


def lean_nat(s, allowed):
    if not re.fullmatch(r'\d+', s) or int(s) not in allowed:
        raise GenError(f'template argument {s!r} not in {sorted(allowed)}')
    return int(s)


def source(rj, path):
    return open(os.path.join(rj, path[len(PREFIX):] if path.startswith(PREFIX) else path)).read() \
        .split('\n')


def closing(src, start, what):
    """The 1-based line of the first `}` line at or after 1-based line `start`."""
    for i in range(start - 1, len(src)):
        if src[i] == '}':
            return i + 1
    raise GenError(f'no closing brace after {what}')


def def_range(rj, defined_at):
    path, line = defined_at.rsplit(':', 1)
    start = int(line)
    src = source(rj, path)
    end = closing(src, start, defined_at)
    return path, start, end, src[start - 1:end]


def evaluate_template(src, path):
    """The parameter (name, default) list and the line range of the one `evaluate` template of
    `src` (from its `template <...>` line to its closing brace)."""
    found = []
    for i, line in enumerate(src):
        m = re.match(r'template <(.*)>\s*$', line)
        if not m or i + 1 >= len(src) or not re.match(r'int evaluate\(', src[i + 1]):
            continue
        params = []
        for p in m.group(1).split(','):
            pm = re.fullmatch(r'\s*(bool|int|Wmma1250Form)\s+(\w+)(?:\s*=\s*(\w+))?\s*', p)
            if not pm:
                raise GenError(f'template parameter {p!r} of evaluate in {path}')
            params.append((pm.group(2), pm.group(3)))
        found.append((params, i + 1, closing(src, i + 1, f'{path}:{i + 1}')))
    if len(found) != 1:
        raise GenError(f'{len(found)} declarations of template evaluate in {path}')
    return found[0]


def normalise(lines):
    """The text of `lines` without `//` comments, white space collapsed, no spaces inside
    parentheses."""
    text = re.sub(r'\s+', ' ', ' '.join(re.sub(r'//.*', '', line) for line in lines)).strip()
    return text.replace('( ', '(').replace(' )', ')')


def forward(rj, path, body, name):
    """The forwarding call of an entry definition (`body`: its lines): None (no `evaluate` call:
    the body is the kernel) or {template parameter: argument} of its `evaluate<...>` call, which
    must be the whole body and pass the entry's parameters in order."""
    sig, _, rest = normalise(body).partition('{')
    if not re.search(r'\bevaluate\b', rest):
        return None
    m = re.fullmatch(r'return evaluate<([^<>]*)>\(([^()]*)\); \}', rest.strip())
    if not m:
        raise GenError(f'{name}: unexpected forwarding body in {path}: {rest.strip()}')
    params = [re.findall(r'\w+', p)[-1] for p in sig[sig.index('(') + 1:sig.rindex(')')].split(',')]
    if m.group(2) != ', '.join(params):
        raise GenError(f'{name}: evaluate gets ({m.group(2)}), not the parameters '
                       f'({", ".join(params)})')
    args = [a.strip() for a in m.group(1).split(',')]
    params, _, _ = evaluate_template(source(rj, path), path)
    if len(args) > len(params):
        raise GenError(f'evaluate<{args}>: too many arguments')
    bound = {}
    for i, (pname, default) in enumerate(params):
        value = args[i] if i < len(args) else default
        if value is None:
            raise GenError(f'evaluate: no argument for {pname}')
        bound[pname] = value
    return bound


def decl_ranges(rj, recs):
    """Header citations of the entries' declarations: per header, maximal runs of declarations
    of these entries with no other declaration in between."""
    by_header = {}
    for r in recs:
        path, line = r['declared_at'].rsplit(':', 1)
        by_header.setdefault(path, set()).add(int(line))
    cites = []
    for path in sorted(by_header):
        src = source(rj, path)
        starts = [i + 1 for i, l in enumerate(src) if re.match(r'int rj_arith_\w+\(', l)]
        mine = by_header[path]
        if not mine <= set(starts):
            raise GenError(f'unrecognised declarations in {path}')
        runs = []
        for s in starts:
            e = s
            while not src[e - 1].rstrip().endswith(';'):
                e += 1
                if e > len(src):
                    raise GenError(f'unterminated declaration at {path}:{s}')
            if s in mine:
                if runs and runs[-1][2]:
                    runs[-1][1] = e
                else:
                    runs.append([s, e, True])
            elif runs:
                runs[-1][2] = False
        cites.append(f'{path}:' + ','.join(f'{s}-{e}' for s, e, _ in runs) + f' @ {SHA}')
    return cites


def nan_freedom(rec, compat):
    """Check the inventory NaN freedom of an entry: `nanFree` is free in modes 0 and 1 and, per
    template (`compat`), in mode 7, so each mode allows exactly that (`none` or absent: exact);
    any other value (`per-call`, `unknown`, ...) and any other mode set is an error."""
    allowed = {'0': ('loose',), '1': ('loose',), '2': ('none', None), '3': ('none', None),
               '7': ('loose',) if compat else ('none', None)}
    modes = rec['modes']
    if not isinstance(modes, dict) or sorted(modes) != sorted(allowed):
        raise GenError(f'{rec["entry"]}: inventory modes '
                       f'{sorted(modes) if isinstance(modes, dict) else modes!r}, expected '
                       f'{", ".join(sorted(allowed))}')
    for m, values in allowed.items():
        nf = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or nf not in values:
            raise GenError(f'{rec["entry"]} mode {m}: unsupported nan_freedom {nf!r} (expected '
                           f'{" or ".join(str(v) for v in values)})')


def extents(rec):
    ops = rec['operands']
    ins = {o['name']: o.get('read_extent') for o in ops['inputs']}
    outs = {o['name']: o for o in ops['outputs']}
    return ins, outs


def mixed_regs(m, bits, a):
    """`mixedRegs` at the widest format of a side: 16-row pieces of 128 `bits`-bit elements."""
    return (m // 16 if a else 1) * (128 * bits // 32 // 2)


def plan(rec, rj, kind):
    e = rec['entry']
    path, start, end, body = def_range(rj, rec['defined_at'])
    m = re.fullmatch(r'rj_arith_(v_\w+)_w32', e)
    check(m and rec.get('wave') == 32, e)
    mn = m.group(1).upper()
    params = [p[1] for p in rec['signature']['params']]
    ins, outs = extents(rec)
    t = forward(rj, path, body, e)
    compat = COMPAT_LOOSE[kind]
    nan_freedom(rec, compat)
    check(set(outs) == {'d'}, (e, sorted(outs)))
    d = outs['d']
    p = {'entry': e, 'cite': f'{path}:{start}-{end} @ {SHA}', 'kind': kind, 'compat': compat}
    if kind in ('f32', 'f64'):
        check(t is None, (e, 'direct kernel expected'))
        if kind == 'f32':
            check(e == 'rj_arith_v_wmma_f32_16x16x4_f32_w32', e)
            exp = (['flags', 'controls', 'd', 'a', 'b', 'c'],
                   {'controls': None, 'a': 2, 'b': 2, 'c': 8}, [8, 32], 'f32')
        else:
            check(e == 'rj_arith_v_wmma_f64_16x16x4_f64_w32', e)
            exp = (['flags', 'instruction_flags', 'd', 'a', 'b', 'c'],
                   {'a': 4, 'b': 4, 'c': 16}, [16, 32], 'f64')
    elif kind == 'half':
        check(t is not None and set(t) == {'Form'} and t['Form'] in HALF_FORMS, (e, t))
        form, res, inp = HALF_FORMS[t['Form']]
        check(e == f'rj_arith_v_wmma_{res}_16x16x32_{inp}_w32', (e, t))
        f32 = res == 'f32'
        fmt = 'f32' if f32 else ('f16' if form == 'f16' else 'bf16')
        exp = (['flags', 'instruction_flags', 'd', 'a', 'b', 'c'],
               {'a': 8, 'b': 8, 'c': 8 if f32 or form == 'bf16F32' else 4},
               [8, 32] if f32 else [4, 32], fmt)
        p.update(form=form, f32=f32, fmt=fmt)
    elif kind == 'fp8':
        check(t is not None and set(t) == {'K', 'Bf8A', 'Bf8B', 'Packed'}, (e, t))
        k = lean_nat(t['K'], {64, 128})
        bf8a, bf8b, packed = lean_bool(t['Bf8A']), lean_bool(t['Bf8B']), lean_bool(t['Packed'])
        name = {'true': 'bf8', 'false': 'fp8'}
        res = 'f16' if packed == 'true' else 'f32'
        check(e == f'rj_arith_v_wmma_{res}_16x16x{k}_{name[bf8a]}_{name[bf8b]}_w32', (e, t))
        exp = (['flags', 'instruction_flags', 'd', 'a', 'b', 'c'],
               {'a': k // 8, 'b': k // 8, 'c': 4 if res == 'f16' else 8},
               [4, 32] if res == 'f16' else [8, 32], res)
        p.update(k=k, bf8a=bf8a, bf8b=bf8b, fmt=res)
    elif kind == 'mixed':
        check(t is not None and set(t) == {'M', 'Block'}, (e, t))
        mm, block = lean_nat(t['M'], {16, 32}), lean_nat(t['Block'], {0, 16, 32})
        scale = {0: '', 32: 'scale_', 16: 'scale16_'}[block]
        fmts = 'f8f6f4' if mm == 16 else 'f4'
        check(e == f'rj_arith_v_wmma_{scale}f32_{mm}x16x128_{fmts}_w32', (e, t))
        bits = 8 if mm == 16 else 4
        ea, eb = mixed_regs(mm, bits, True), mixed_regs(mm, bits, False)
        exp_ins = {'controls': None, 'a': ea, 'b': eb, 'c': mm // 2}
        sregs = 128 // block // 4 if block else 0
        if block:
            exp_ins.update(scale_a=sregs, scale_b=sregs)
        exp = (['flags', 'controls', 'd', 'a', 'b', 'c'] + (['scale_a', 'scale_b'] if block else []),
               exp_ins, [mm // 2, 32], 'f32')
        p.update(m=mm, block=block, ea=ea, eb=eb, sregs=sregs)
    else:
        check(t is not None and set(t) == {'Bits', 'BfA', 'BfB', 'Form'}, (e, t))
        bits = lean_nat(t['Bits'], {8, 16})
        bfa, bfb = lean_bool(t['BfA']), lean_bool(t['BfB'])
        check(t['Form'] in SWMMAC_RESULTS, (e, t))
        result, res = SWMMAC_RESULTS[t['Form']]
        k = 64 if bits == 16 else 128
        if bits == 16:
            check(bfa == bfb, (e, t))
            inp = 'bf16' if bfa == 'true' else 'f16'
        else:
            name = {'true': 'bf8', 'false': 'fp8'}
            inp = f'{name[bfa]}_{name[bfb]}'
        check(e == f'rj_arith_v_swmmac_{res}_16x16x{k}_{inp}_w32', (e, t))
        fmt = {'f32': 'f32', 'f16': 'f16'}.get(result, 'bf16')
        exp = (['flags', 'controls', 'd', 'a', 'b', 'index'],
               {'controls': None, 'a': 16 * (k // 2) * bits // 1024, 'b': k * 16 * bits // 1024,
                'index': 1 if bits == 16 else 2},
               [8, 32] if result == 'f32' else [4, 32], fmt)
        p.update(input='half' if bits == 16 else 'fp8', bfa=bfa, bfb=bfb, result=result, fmt=fmt,
                 dregs=8 if result in ('f32', 'bf16F32') else 4, iregs=exp[1]['index'])
    exp_params, exp_ins, exp_write, exp_fmt = exp
    check(params == exp_params, (e, params))
    check(ins == exp_ins, (e, ins))
    check(d.get('write_extent') == exp_write, (e, d.get('write_extent')))
    check(d.get('nan_layout', {}).get('format') == exp_fmt, (e, d.get('nan_layout')))
    p['mn'] = mn
    return p


# The module header and the mirror templates; `@COUNT@` and `@EVAL_<kind>@` are filled in.
HEADER = r'''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/wmma1250_mirrors.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Amdgpu.Matrix.Wmma1250
import RjArith.Amdgpu.Matrix.Swmmac1250

/-!
# gfx1250 floating-point WMMA and SWMMAC mirrors

Entry-point mirrors of Batch 4 unit "gfx1250 FP WMMA/SWMMAC": the gfx1250 dense WMMA with FP32,
FP16 or BF16 results and FP32, FP16, BF16 or OCP FP8/BF8 inputs (`wmma_gfx1250_f32.cpp`,
`wmma_gfx1250_half.cpp`, `wmma_gfx1250_fp8.cpp`), the mixed-format and block-scaled WMMA
(`wmma_gfx1250_mixed.cpp`), the gfx1250 sparse float SWMMAC (`swmmac_gfx1250_float.cpp`) and the
gfx1251 FP64 WMMA (`wmma_gfx1251_f64.cpp`). The kernels are in `RjArith.Amdgpu.Matrix`.

Every mirror returns `d`: FP32, packed FP16/BF16 or FP64 elements. All @COUNT@ entries reject modes 2
and 3, so a successful call runs the loose model in modes 0 and 1 (`nanFree`: the written
elements are free when NaN, docs/SPEC.md §3). The FP32 16×16×4, FP64, FP8/BF8 and mixed-format
forms are NaN-free in mode 7 too (their reductions are the loose ones; the packed FP8/BF8 forms
still read C by the Compatibility rules, ignoring ABS_C/NEG_C and taking the inline C word as
FP32); the FP16/BF16-input WMMA and every SWMMAC keep their deterministic compatibility NaN
priority, so their mode-7 results are bit-exact (`inventory/db/semantic_mapping.jsonl`:
`nan_freedom`, `upstream-nan-priority`).
Operands are read with their exact extents: the one-word inline C of the packed-C forms, the
format-dependent A/B sizes of the mixed forms, one or two scale VGPRs. Each mirror has an `_eq`
theorem: on a complete frame it is its kernel. The entry mirrors are template applications
generated by `tools/gen/wmma1250_mirrors.py` from the pinned `evaluate<...>` calls, checked
against the inventory's extents, result formats and NaN-free modes.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu.Matrix

namespace Wmma1250

/-- Whether a successful call runs the loose model without a NaN-priority guarantee: modes 0 and
1 (strict rejects every call of these entries, so best effort falls back to Loose), and mode 7
when `compatLoose` (the entry's Compatibility resolves to the loose model).
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:493-494 @ e74d2436 -/
def nanFree (flags : BitVec 64) (compatLoose : Bool) : Bool :=
  let s := flags &&& semanticsMask
  s == semLoose || s == semBestEffort || (compatLoose && s == semCompatibility)

/-- The result `d` of `r` VGPRs of `fmt` elements; when `free`, the elements `written` marks are
free in every lane (matrix forms ignore EXEC), otherwise all are exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:617-626 @ e74d2436 -/
def out {r : Nat} (fmt : ElemFormat) (free : Bool) (written : Nat → Bool)
    (d : Vector (Vgpr 32) r) : MirrorOut :=
  let freedom : Freedom 32 := if free then (fun _ e => written e) else Freedom.exact
  let o : OutOperand 32 := { name := "d", layout := ⟨fmt, r⟩, rep := d, free := freedom }
  ⟨32, [.vgprs o]⟩

/-- The packed output format of a half form: FP16 for `f16`, BF16 otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:72-90 @ e74d2436 -/
def packedFmt (form : HalfForm) : ElemFormat := if form == .f16 then .f16 else .bf16

/-- Mirror template of the FP16/BF16-input forms with FP32 results (`evaluate<F32F16>`,
`<F32Bf16>`): A, B, C and D 8 VGPRs; `instruction_flags`; mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:@EVAL_half@ @ e74d2436 -/
def halfF32Mirror (form : HalfForm) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (nanFree f.flags false) (fun _ => true) <$>
    wmmaHalfF32 form f.flags inst (← f.vgprs "a" 32 8) (← f.vgprs "b" 32 8) (← f.vgprs "c" 32 8)

theorem halfF32Mirror_eq (form : HalfForm) (flags inst : BitVec 64)
    (a b c : Vector (Vgpr 32) 8) :
    halfF32Mirror form (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags false) (fun _ => true) <$> wmmaHalfF32 form flags inst a b c := by
  frame_simp [halfF32Mirror]

/-- Mirror template of the FP16/BF16-input forms with packed results (`evaluate<F16>`, `<Bf16>`,
`<Bf16F32>`): A and B 8 VGPRs, D 4; C 4 packed VGPRs (one word with INLINE_C) or 8 FP32 VGPRs
(BF16F32); mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:@EVAL_half@ @ e74d2436 -/
def halfPackedMirror (form : HalfForm) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out (packedFmt form) (nanFree f.flags false) (fun _ => true) <$>
    wmmaHalfPacked form f.flags inst (← f.vgprs "a" 32 8) (← f.vgprs "b" 32 8)
      (← f.vgprs "c" 32 (form.cRegs inst))

theorem halfPackedMirror_eq (form : HalfForm) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 8) (c : Vector (Vgpr 32) (form.cRegs inst)) :
    halfPackedMirror form (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out (packedFmt form) (nanFree flags false) (fun _ => true) <$>
        wmmaHalfPacked form flags inst a b c := by
  frame_simp [halfPackedMirror]

/-- Mirror template of the FP8/BF8 forms with FP32 results (`evaluate<K, Bf8A, Bf8B, false>`): A
and B `K / 8` VGPRs, C and D 8; `instruction_flags`; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:@EVAL_fp8@ @ e74d2436 -/
def fp8F32Mirror (kSize : Nat) (bf8A bf8B : Bool) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaFp8F32 kSize bf8A bf8B f.flags inst (← f.vgprs "a" 32 (kSize / 8))
      (← f.vgprs "b" 32 (kSize / 8)) (← f.vgprs "c" 32 8)

theorem fp8F32Mirror_eq (kSize : Nat) (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) (kSize / 8)) (c : Vector (Vgpr 32) 8) :
    fp8F32Mirror kSize bf8A bf8B (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F32 kSize bf8A bf8B flags inst a b c := by
  frame_simp [fp8F32Mirror]

/-- Mirror template of the FP8/BF8 forms with packed FP16 results (`evaluate<K, Bf8A, Bf8B,
true>`): A and B `K / 8` VGPRs, D 4, C 4 (one word with INLINE_C); NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:@EVAL_fp8@ @ e74d2436 -/
def fp8F16Mirror (kSize : Nat) (bf8A bf8B : Bool) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f16 (nanFree f.flags true) (fun _ => true) <$>
    wmmaFp8F16 kSize bf8A bf8B f.flags inst (← f.vgprs "a" 32 (kSize / 8))
      (← f.vgprs "b" 32 (kSize / 8)) (← f.vgprs "c" 32 (HalfForm.cRegs .f16 inst))

theorem fp8F16Mirror_eq (kSize : Nat) (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) (kSize / 8)) (c : Vector (Vgpr 32) (HalfForm.cRegs .f16 inst)) :
    fp8F16Mirror kSize bf8A bf8B (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f16 (nanFree flags true) (fun _ => true) <$>
        wmmaFp8F16 kSize bf8A bf8B flags inst a b c := by
  frame_simp [fp8F16Mirror]

/-- Mirror template of the unscaled mixed-format forms (`evaluate<M>`): `controls` word; A and B
sizes from their formats (`mixedRegs`), C and D `m / 2` VGPRs; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:@EVAL_mixed@ @ e74d2436 -/
def mixedMirror (m : Nat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaMixed ⟨m, 0⟩ f.flags controls (← f.vgprs "a" 32 (mixedRegs ⟨m, 0⟩ controls true))
      (← f.vgprs "b" 32 (mixedRegs ⟨m, 0⟩ controls false)) (← f.vgprs "c" 32 (m / 2)) #v[] #v[]

theorem mixedMirror_eq (m : Nat) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨m, 0⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨m, 0⟩ controls false)) (c : Vector (Vgpr 32) (m / 2)) :
    mixedMirror m (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨m, 0⟩ flags controls a b c #v[] #v[] := by
  frame_simp [mixedMirror]

/-- Mirror template of the block-scaled mixed-format forms (`evaluate<M, Block>`): as
`mixedMirror` plus `scale_a` and `scale_b`, `128 / Block / 4` VGPRs each; NaN-free in mode 7.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:@EVAL_mixed@ @ e74d2436 -/
def scaledMirror (m block : Nat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaMixed ⟨m, block⟩ f.flags controls (← f.vgprs "a" 32 (mixedRegs ⟨m, block⟩ controls true))
      (← f.vgprs "b" 32 (mixedRegs ⟨m, block⟩ controls false)) (← f.vgprs "c" 32 (m / 2))
      (← f.vgprs "scale_a" 32 (128 / block / 4)) (← f.vgprs "scale_b" 32 (128 / block / 4))

theorem scaledMirror_eq (m block : Nat) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) (mixedRegs ⟨m, block⟩ controls true))
    (b : Vector (Vgpr 32) (mixedRegs ⟨m, block⟩ controls false)) (c : Vector (Vgpr 32) (m / 2))
    (scaleA scaleB : Vector (Vgpr 32) (128 / block / 4)) :
    scaledMirror m block (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c),
        ("scale_a", .ofVgprs scaleA), ("scale_b", .ofVgprs scaleB)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$>
        wmmaMixed ⟨m, block⟩ flags controls a b c scaleA scaleB := by
  frame_simp [scaledMirror]

/-- The result format of a SWMMAC form: FP32, FP16, or BF16 (forms 2 and 3).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:41,78-87 @ e74d2436 -/
def swmmacFmt (s : SwmmacFloat) : ElemFormat :=
  match s.result with | .f32 => .f32 | .f16 => .f16 | _ => .bf16

/-- The written D elements of a SWMMAC form: all, except BF16F32 (8 FP32 VGPRs read, the first 4
written as packed BF16), whose elements 0..7 only.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:78-87 @ e74d2436 -/
def swmmacWritten (s : SwmmacFloat) (e : Nat) : Bool :=
  s.result != .bf16F32 || decide (e < 8)

/-- Mirror template of the gfx1250 float SWMMAC (`evaluate<Bits, BfA, BfB, Form>`): `controls`
word; D `dRegs` VGPRs (BF16F32: 8 read, the first 4 written, so only BF16 elements 0..7 are
written), A 8, B 16, index `indexRegs`; mode 7 exact.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:@EVAL_swmmac@ @ e74d2436 -/
def swmmacMirror (s : SwmmacFloat) : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out (swmmacFmt s) (nanFree f.flags false) (swmmacWritten s) <$>
    swmmacFloat s f.flags controls (← f.vgprs "d" 32 s.dRegs) (← f.vgprs "a" 32 8)
      (← f.vgprs "b" 32 16) (← f.vgprs "index" 32 s.indexRegs)

theorem swmmacMirror_eq (s : SwmmacFloat) (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) s.dRegs) (a : Vector (Vgpr 32) 8) (b : Vector (Vgpr 32) 16)
    (index : Vector (Vgpr 32) s.indexRegs) :
    swmmacMirror s (.complete flags none none
      [("controls", .ofWord controls), ("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b),
        ("index", .ofVgprs index)]) =
      out (swmmacFmt s) (nanFree flags false) (swmmacWritten s) <$>
        swmmacFloat s flags controls d a b index := by
  frame_simp [swmmacMirror]

end Wmma1250

open Wmma1250

'''


# The two entries whose bodies are their kernels; `@CITE@` is the definition's line range.
DIRECT = {
    'f32': '''/-- `V_WMMA_F32_16X16X4_F32`, Wave32: FP32 A/B (2 VGPRs), C/D 8 VGPRs; `controls` accepts the six
WMMA sign bits (only ABS_C/NEG_C act); NaN-free in mode 7.
Upstream: @CITE@ -/
def rj_arith_v_wmma_f32_16x16x4_f32_w32 : Mirror := fun f => do
  let controls ← f.word "controls" 64
  out .f32 (nanFree f.flags true) (fun _ => true) <$>
    wmmaF32 f.flags controls (← f.vgprs "a" 32 2) (← f.vgprs "b" 32 2) (← f.vgprs "c" 32 8)

theorem rj_arith_v_wmma_f32_16x16x4_f32_w32_eq (flags controls : BitVec 64)
    (a b : Vector (Vgpr 32) 2) (c : Vector (Vgpr 32) 8) :
    rj_arith_v_wmma_f32_16x16x4_f32_w32 (.complete flags none none
      [("controls", .ofWord controls), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (nanFree flags true) (fun _ => true) <$> wmmaF32 flags controls a b c := by
  frame_simp [rj_arith_v_wmma_f32_16x16x4_f32_w32]''',
    'f64': '''/-- `V_WMMA_F64_16X16X4_F64` (gfx1251), Wave32: FP64 register pairs, A/B 4 VGPRs, C/D 16;
NEG_LO_A/NEG_LO_B negate A/B, ABS_C then NEG_C; NaN-free in mode 7.
Upstream: @CITE@ -/
def rj_arith_v_wmma_f64_16x16x4_f64_w32 : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f64 (nanFree f.flags true) (fun _ => true) <$>
    wmmaF64 f.flags inst (← f.vgprs "a" 32 4) (← f.vgprs "b" 32 4) (← f.vgprs "c" 32 16)

theorem rj_arith_v_wmma_f64_16x16x4_f64_w32_eq (flags inst : BitVec 64)
    (a b : Vector (Vgpr 32) 4) (c : Vector (Vgpr 32) 16) :
    rj_arith_v_wmma_f64_16x16x4_f64_w32 (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f64 (nanFree flags true) (fun _ => true) <$> wmmaF64 flags inst a b c := by
  frame_simp [rj_arith_v_wmma_f64_16x16x4_f64_w32]''',
}


def pack(first, items, sep, last, indent):
    """`first`, then `items` separated by `sep` and a space, then `last`; a line that would pass
    column 100 breaks before the item (continuation lines indented by `indent`)."""
    lines, cur, fresh = [], first, True
    for i, item in enumerate(items):
        piece = item + (sep if i + 1 < len(items) else last)
        joined = cur + piece if fresh else cur + ' ' + piece
        if len(joined) > 100 and not fresh:
            lines.append(cur)
            cur = ' ' * indent + piece
        else:
            cur = joined
        fresh = False
    lines.append(cur)
    return '\n'.join(lines)


def vectors(named):
    """Binders `(x y : Vector (Vgpr 32) n)` for (name, size) pairs, merging neighbours of one
    size."""
    groups = []
    for name, size in named:
        if groups and groups[-1][1] == size:
            groups[-1][0].append(name)
        else:
            groups.append(([name], size))
    return [f'({" ".join(names)} : Vector (Vgpr 32) {size})' for names, size in groups]


def vgpr_ops(names):
    return [f'("{n}", .ofVgprs {v})' for n, v in names]


def emit(p):
    e, kind = p['entry'], p['kind']
    if kind in DIRECT:
        return DIRECT[kind].replace('@CITE@', p['cite'])
    compat = 'true' if p['compat'] else 'false'
    written = '(fun _ => true)'
    abc = [('a', 'a'), ('b', 'b'), ('c', 'c')]
    if kind == 'half':
        form = p['form']
        tmpl = 'halfF32Mirror' if p['f32'] else 'halfPackedMirror'
        kernel = 'wmmaHalfF32' if p['f32'] else 'wmmaHalfPacked'
        args = f'.{form}'
        c = '8' if p['f32'] or form == 'bf16F32' else f'(HalfForm.cRegs .{form} inst)'
        binders = ['(flags inst : BitVec 64)'] + vectors([('a', '8'), ('b', '8'), ('c', c)])
        inst, ops, operands = True, vgpr_ops(abc), 'a b c'
        doc = f'`{tmpl} {args}`' + (' (FP32 C, 8 VGPRs).' if form == 'bf16F32' else '.')
    elif kind == 'fp8':
        packed = p['fmt'] == 'f16'
        tmpl = 'fp8F16Mirror' if packed else 'fp8F32Mirror'
        kernel = 'wmmaFp8F16' if packed else 'wmmaFp8F32'
        args = f'{p["k"]} {p["bf8a"]} {p["bf8b"]}'
        c = '(HalfForm.cRegs .f16 inst)' if packed else '8'
        ab = str(p['k'] // 8)
        binders = ['(flags inst : BitVec 64)'] + vectors([('a', ab), ('b', ab), ('c', c)])
        inst, ops, operands = True, vgpr_ops(abc), 'a b c'
        doc = f'`{tmpl} {args}`.'
    elif kind == 'mixed':
        m, block = p['m'], p['block']
        shape = f'⟨{m}, {block}⟩'
        named = [('a', f'(mixedRegs {shape} controls true)'),
                 ('b', f'(mixedRegs {shape} controls false)'), ('c', str(m // 2))]
        ops = ['("controls", .ofWord controls)'] + vgpr_ops(abc)
        if m == 16:
            detail = f'A/B formats in `controls[5:0]`, at most {p["ea"]} VGPRs each'
        else:
            detail = f'FP4 A of 32 rows, {p["ea"]} VGPRs; FP4 B, {p["eb"]}'
        if block:
            tmpl, args = 'scaledMirror', f'{m} {block}'
            named += [('scaleA', str(p['sregs'])), ('scaleB', str(p['sregs']))]
            ops += vgpr_ops([('scale_a', 'scaleA'), ('scale_b', 'scaleB')])
            operands = 'a b c scaleA scaleB'
            kernel_ops = operands
            each = {1: 'one scale VGPR', 2: 'two scale VGPRs'}[p['sregs']]
            detail += f'; {each} each'
        else:
            tmpl, args = 'mixedMirror', f'{m}'
            operands, kernel_ops = 'a b c', 'a b c #v[] #v[]'
        binders = ['(flags controls : BitVec 64)'] + vectors(named)
        inst = False
        doc = f'`{tmpl} {args}` ({detail}).'
        out = f'out .f32 (nanFree flags {compat}) {written}'
        kernel_text = f'wmmaMixed {shape} flags controls {kernel_ops}'
        return finish(e, p, doc, f'{tmpl} {args}', binders, inst, ops, out, kernel_text,
                      f'{tmpl}_eq {args} flags controls {operands}')
    else:
        sw = f'⟨.{p["input"]}, {p["bfa"]}, {p["bfb"]}, .{p["result"]}⟩'
        tmpl, args, kernel = 'swmmacMirror', sw, 'swmmacFloat'
        if p['result'] == 'bf16F32':
            written = '(fun e => decide (e < 8))'
        binders = ['(flags controls : BitVec 64)'] + vectors(
            [('d', str(p['dregs'])), ('a', '8'), ('b', '16'), ('index', str(p['iregs']))])
        ops = ['("controls", .ofWord controls)'] + vgpr_ops(
            [('d', 'd'), ('a', 'a'), ('b', 'b'), ('index', 'index')])
        inst, operands = False, 'd a b index'
        doc = f'`{tmpl} {args}`' + {
            'f32': '.', 'f16': ' (packed FP16 D).', 'bf16': ' (packed BF16 D).',
            'bf16F32': ' (FP32 D read from 8 VGPRs, packed BF16 written to the first 4).'}[
            p['result']]
    out = f'out .{p["fmt"]} (nanFree flags {compat}) {written}'
    ctl = 'inst' if inst else 'controls'
    return finish(e, p, doc, f'{tmpl} {args}', binders, inst, ops, out,
                  f'{kernel} {args} flags {ctl} {operands}',
                  f'{tmpl}_eq {args} flags {ctl} {operands}')


def finish(e, p, doc, rhs, binders, inst, ops, out, kernel, proof):
    """The docstring (filled to 100 columns), the mirror and its `_eq` theorem."""
    text = textwrap.fill(f'/-- `{p["mn"]}`, Wave32: {doc}', 100, break_long_words=False,
                         break_on_hyphens=False)
    lines = [text, f'Upstream: {p["cite"]} -/']
    one = f'def {e} : Mirror := {rhs}'
    lines.append(one if len(one) <= 100 else f'def {e} : Mirror :=\n  {rhs}')
    lines += ['', f'theorem {e}_eq {binders[0]}', pack('    ', binders[1:], '', ' :', 4),
              f'    {e} (.complete flags {"(some inst)" if inst else "none"} none',
              pack('      [', ops, ',', ']) =', 8)]
    one = f'      {out} <$> {kernel} :='
    lines.append(one if len(one) <= 100 else f'      {out} <$>\n        {kernel} :=')
    lines.append(f'  {proof}')
    return '\n'.join(lines)


def registry(names, cites):
    ups = '\n'.join(f'Upstream: {c}' for c in cites)
    reg = pack('  mirrors% [', names, ',', ']', 4)
    return (f'namespace Wmma1250\n\n'
            f'/-- The registry of the gfx1250 floating-point WMMA/SWMMAC entry points '
            f'({len(names)} mirrors).\n{ups} -/\n'
            f'def registry : List (String × Mirror) :=\n{reg}\n\n'
            f'theorem registry_length : registry.length = {len(names)} := rfl\n\n'
            f'end Wmma1250\n\nend RjArith.Api\n')


def pinned(root):
    with open(os.path.join(root, 'inventory', 'upstream.lock.json')) as f:
        return json.load(f)['rocm_systems']['commit'][:8]


def records(root):
    recs = []
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['category'] != 'arithmetic':
                continue
            for i, (name, _, _) in enumerate(FILES):
                if r['defined_at'].startswith(PREFIX + WMMA + name + ':'):
                    recs.append((i, int(r['defined_at'].rsplit(':', 1)[1]), r))
    recs.sort(key=lambda x: (x[0], x[1]))
    return recs


def generate(rj, root):
    global SHA
    SHA = pinned(root)
    recs = records(root)
    plans = [plan(r, rj, FILES[i][1]) for i, _, r in recs]
    for name, kind, _ in FILES:
        check(any(p['kind'] == kind for p in plans), (name, 'no entries'))
    text = HEADER.replace('@COUNT@', str(len(plans)))
    for name, kind, _ in FILES:
        if kind in DIRECT:
            continue
        path = WMMA + name
        _, start, end = evaluate_template(source(rj, path), path)
        text = text.replace(f'{name}:@EVAL_{kind}@', f'{name}:{start}-{end}')
    check(not re.search(r'@\w+@', text), 'unreplaced header token')
    section = None
    for p in plans:
        heading = next(h for _, k, h in FILES if k == p['kind'])
        if heading != section:
            text += f'/-! ## {heading} -/\n\n'
            section = heading
        text += emit(p) + '\n\n'
    text += registry([p['entry'] for p in plans], decl_ranges(rj, [r for _, _, r in recs]))
    return text, len(plans)


def usage(msg):
    print(f'wmma1250_mirrors: {msg}', file=sys.stderr)
    print(__doc__.split('Usage: ', 1)[1].split('Exit status')[0], file=sys.stderr)
    sys.exit(2)


def main(argv):
    check_only, root, pos = False, ROOT, []
    i = 0
    while i < len(argv):
        if argv[i] == '--check':
            check_only = True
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
    except (OSError, GenError, KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
        print(f'wmma1250_mirrors: {e!r}', file=sys.stderr)
        sys.exit(2)
    target = os.path.join(root, OUT)
    if check_only:
        if not os.path.exists(target):
            print(f'wmma1250_mirrors: {OUT} is missing', file=sys.stderr)
            sys.exit(1)
        old = open(target).read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), f'a/{OUT}', f'b/{OUT}'))
            print(f'wmma1250_mirrors: {OUT} differs from the generator output', file=sys.stderr)
            sys.exit(1)
        print(f'wmma1250_mirrors: {OUT} is up to date ({count} mirrors)')
    else:
        try:
            with open(target, 'w') as f:
                f.write(text)
        except OSError as e:
            print(f'wmma1250_mirrors: {e!r}', file=sys.stderr)
            sys.exit(2)
        print(f'wmma1250_mirrors: wrote {count} mirrors to {OUT}')
    sys.exit(0)


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'wmma1250_mirrors: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
