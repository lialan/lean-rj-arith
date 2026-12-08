#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/DotFp.lean and RjArith/Api/MatrixOlder.lean: the mirrors of Batch 4 unit
"older WMMA/SWMMAC and FP DOT".

The entries are every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in
src/dot/{dot,half_dot,fp8_dot,cdna_dot}.cpp (DotFp) or
src/wmma/{wmma_replicated,wmma,wmma_fp8_integer,swmmac16,swmmac8}.cpp (MatrixOlder). Per entry the
generator matches the whole pinned upstream body (white space normalised, `//` comments dropped):
the prologue its file and call expect (`expected_body`), then one forwarding call (`dot<false,
true>(...)`, `swmmac<true, 64, false>(...)`, ...) with the expected arguments; it binds the call's
template arguments to the parameter names and defaults of the forwarded template's declaration in
the same file (`template <bool Bf16, int WaveSize = 32, bool Packed = false>`), picks the mirror
template from the file, the function and the bound arguments, and checks against the inventory: the
operand VGPR counts (M8 extents) against the shape formulas of the upstream sources, the status
parameter, the result format (`nan_layout`) and the NaN-free modes (`nan_freedom`, exactly the modes
0, 1, 2, 3 and 7, each `loose` or `none`/absent as the template expects). It emits one mirror per
entry (an application of a template), its `_eq` theorem and the family registry, citing each
definition's line range (from `defined_at` to the closing brace) and the header declarations.

Usage: gen_matrix_dot_fp.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/{DotFp,MatrixOlder}.lean instead of
           writing them; print a unified diff and exit 1 when one differs (or is missing)
  --root   repository root (default: this repository): the output files and the inventory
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
SHA = 'e74d2436'
PREFIX = 'emulation/rocjitsu/'
DOT_FILES = ['src/dot/dot.cpp', 'src/dot/half_dot.cpp', 'src/dot/fp8_dot.cpp',
             'src/dot/cdna_dot.cpp']
MAT_FILES = ['src/wmma/wmma_replicated.cpp', 'src/wmma/wmma.cpp', 'src/wmma/wmma_fp8_integer.cpp',
             'src/wmma/swmmac16.cpp', 'src/wmma/swmmac8.cpp']
OUTS = {'dot': os.path.join('RjArith', 'Api', 'DotFp.lean'),
        'mat': os.path.join('RjArith', 'Api', 'MatrixOlder.lean')}


class GenError(Exception):
    """An upstream definition or inventory record the generator does not recognise."""


def check(cond, what):
    """Fail closed (also under `python3 -O`, which drops `assert`): raise GenError naming `what`
    when `cond` does not hold."""
    if not cond:
        raise GenError(f'unexpected upstream or inventory data: {what!r}')


def lean_bool(s):
    return {'true': 'true', 'false': 'false'}[s]


# The statements an entry body may run before its forwarding call, white space normalised.
RESOLVE = ('flags = rocjitsu::arith::resolve_compatibility(flags, '
           'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);')
STRICT = RESOLVE + ' if (int error = rocjitsu::arith::validate_semantics(flags)) { return error; }'
NO_FP_STATUS = ('if (rocjitsu::arith::reports_fp_status(flags)) { '
                'return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; }')
DOT2ACC_FLAGS = ('if (uint32_t(instruction_flags)) { return '
                 'rocjitsu::arith::reports_fp_status(flags) ? '
                 'RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS : RJ_ARITH_ERROR_INVALID_FLAGS; }')
HIGH_FLAGS = 'if (instruction_flags >> 32) { return RJ_ARITH_ERROR_INVALID_FLAGS; }'


def expected_body(base, fn, gfx11, params):
    """(statements before the forwarding call, the call's arguments) of an entry body in `base`
    forwarding to `fn`; `params` are the definition's parameter names."""
    plain = ', '.join(params)
    if base == 'dot.cpp' and fn.startswith('rj_arith_v_dot2_f32_f16_w'):
        return (f'{STRICT} {DOT2ACC_FLAGS}',
                'flags, exec_mask, instruction_flags, d, a, b, d, trapsts')
    if base in ('dot.cpp', 'half_dot.cpp', 'cdna_dot.cpp'):
        # The dot kernels take no status word; DOT2C passes no C.
        args = [x for x in params if x not in ('trapsts', 'excp_flag_user')]
        args += [] if 'c' in args else ['nullptr']
        if base == 'cdna_dot.cpp':
            pre = ''
        elif base == 'half_dot.cpp' or gfx11:
            pre = f'{STRICT} {NO_FP_STATUS}'
        else:
            pre = STRICT
        return pre, ', '.join(args)
    if base == 'fp8_dot.cpp':
        return STRICT, plain
    if base in ('swmmac16.cpp', 'swmmac8.cpp'):
        return f'{STRICT} {HIGH_FLAGS}', plain
    return RESOLVE, plain


def source(rj, path):
    return open(os.path.join(rj, path[len(PREFIX):] if path.startswith(PREFIX) else path)).read() \
        .split('\n')


def def_range(rj, defined_at):
    path, line = defined_at.rsplit(':', 1)
    start = int(line)
    src = source(rj, path)
    for i in range(start - 1, len(src)):
        if src[i] == '}':
            return path, start, i + 1, src[start - 1:i + 1]
    raise GenError(f'no closing brace after {defined_at}')


def template_params(src, name):
    """Parameter (name, default) lists of the templates `name` declared in `src`."""
    found = []
    for i, line in enumerate(src):
        m = re.match(r'template <(.*)>\s*$', line)
        if not m or i + 1 >= len(src) or not re.match(rf'int {name}\(', src[i + 1]):
            continue
        params = []
        for p in m.group(1).split(','):
            pm = re.fullmatch(r'\s*(bool|int|typename)\s+(\w+)(?:\s*=\s*(\w+))?\s*', p)
            if not pm:
                raise GenError(f'template parameter {p!r} of {name}')
            if pm.group(1) != 'typename':
                params.append((pm.group(2), pm.group(3)))
        found.append(params)
    if len(found) != 1:
        raise GenError(f'{len(found)} declarations of template {name}')
    return found[0]


def forward(rj, path, body, entry, gfx11):
    """The forwarding call of an entry definition (`body`: its lines): (function, {template
    parameter: argument}). The body must be exactly `expected_body`'s statements and call."""
    text = re.sub(r'\s+', ' ', ' '.join(re.sub(r'//.*', '', x) for x in body)).strip()
    sig, _, rest = text.replace('( ', '(').replace(' )', ')').partition('{')
    m = re.fullmatch(r'(?:(.*) )?return (\w+)(?:<([^<>]*)>)?\(([^()]*)\); \}', rest.strip())
    if not m:
        raise GenError(f'{entry}: no forwarding call ending the body in {path}: {rest.strip()}')
    params = [re.findall(r'\w+', x)[-1] for x in sig[sig.index('(') + 1:sig.rindex(')')].split(',')]
    fn, args = m.group(2), m.group(3)
    pre, call = expected_body(os.path.basename(path), fn, gfx11, params)
    if (m.group(1) or '') != pre or m.group(4) != call:
        raise GenError(f'{entry}: unexpected body in {path} (expected {pre!r} before '
                       f'`return {fn}<...>({call})`): {rest.strip()}')
    if args is None:
        return fn, {}
    args = [a.strip() for a in args.split(',')]
    params = template_params(source(rj, path), fn)
    if len(args) > len(params):
        raise GenError(f'{fn}<{args}>: too many arguments')
    bound = {}
    for i, (pname, default) in enumerate(params):
        value = args[i] if i < len(args) else default
        if value is None:
            raise GenError(f'{fn}: no argument for {pname}')
        bound[pname] = value
    return fn, bound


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
            if s in mine:
                if runs and runs[-1][2]:
                    runs[-1][1] = e
                else:
                    runs.append([s, e, True])
            elif runs:
                runs[-1][2] = False
        cites.append(f'{path}:' + ','.join(f'{s}-{e}' for s, e, _ in runs) + f' @ {SHA}')
    return cites


def mnemonic(entry):
    m = re.fullmatch(r'rj_arith_(v_\w+?)_w(32|64)(?:_(gfx\w+))?', entry)
    check(m, entry)
    return m.group(1).upper(), int(m.group(2)), m.group(3)


def extents(rec):
    ops = rec['operands']
    ins = {o['name']: o.get('read_extent') for o in ops['inputs']}
    outs = {o['name']: o for o in ops['outputs']}
    return ins, outs


MODES = ['0', '1', '2', '3', '7']


def loose_modes(rec):
    """The NaN-free modes of an entry. The templates take a fixed mode list, so any `nan_freedom`
    other than `loose` (free) or `none` or absent (exact), e.g. `per-call` or `unknown`, and any
    mode set other than MODES is an error (the caller checks the list against the template)."""
    if not isinstance(rec['modes'], dict) or sorted(rec['modes']) != MODES:
        got = sorted(rec['modes']) if isinstance(rec['modes'], dict) else rec['modes']
        raise GenError(f'{rec["entry"]}: inventory modes {got!r}, expected {", ".join(MODES)}')
    modes = []
    for m in sorted(rec['modes'], key=int):
        nf = rec['modes'][m].get('nan_freedom', 'none')
        if nf not in ('loose', 'none'):
            raise GenError(f'{rec["entry"]} mode {m}: unsupported nan_freedom {nf!r}')
        if nf == 'loose':
            modes.append(int(m))
    return modes


def lean_list(xs):
    return '[' + ', '.join(str(x) for x in xs) + ']'


# Per-template shapes: the Lean parameters, the `_eq` binders and frame, and the right-hand side.
# `{..}` fields are filled from the plan.

DOT_TEMPLATES = {
    'dot2W32': ('dot2F32Entry', 32, True, True),
    'dot2W64': ('dot2F32EntryWave64', 64, True, True),
    'dot2AccW32': ('dot2AccEntry', 32, False, True),
    'dot2AccW64': ('dot2AccEntryWave64', 64, False, True),
    'halfW32': ('halfDotEntry', 32, True, True),
    'halfW64': ('halfDotEntryWave64', 64, True, True),
    'fp8W32': ('fp8DotEntry', 32, True, False),
    'fp8W64': ('fp8DotEntryWave64', 64, True, False),
    'cdna2': ('cdnaDot', None, True, True),
    'cdna2c': ('cdnaDot', None, False, True),
    'gfx950F16': ('dotF16Gfx950', None, True, True),
    'gfx950F16c': ('dotF16Gfx950', None, False, True),
}


def plan_dot(rec, rj):
    e = rec['entry']
    path, start, end, body = def_range(rj, rec['defined_at'])
    mn, wave, arch = mnemonic(e)
    ins, outs = extents(rec)
    fn, t = forward(rj, path, body, e, arch is None)
    params = [p[1] for p in rec['signature']['params']]
    status = params[-1] if params[-1] in ('trapsts', 'excp_flag_user') else None
    has_c = 'c' in params
    modes = loose_modes(rec)
    fmt = outs['d']['nan_layout']['format']
    p = {'entry': e, 'cite': f'{path}:{start}-{end} @ {SHA}', 'wave': wave}
    where = f'`{mn}`' + (f' ({arch})' if arch else '') + f', Wave{wave}'
    base = os.path.basename(path)
    if base == 'dot.cpp' and fn == f'rj_arith_v_dot2_f32_f16_w{wave}':
        check(mn == 'V_DOT2ACC_F32_F16' and arch is None and status == 'trapsts', e)
        tmpl, args = f'dot2AccW{wave}', []
        exp_modes, exp_fmt = [0], 'f32'
        doc = 'D is C; any `instruction_flags` bit 0..31 is INVALID_FLAGS (mode 3: UNSUPPORTED_FP_STATUS)'
    elif base in ('dot.cpp', 'half_dot.cpp') and fn in ('dot', 'dot_wave64'):
        check(fn == ('dot' if wave == 32 else 'dot_wave64') and set(t) == {'Bf16', 'Gfx11'}, e)
        gfx11 = t['Gfx11'] == 'true'
        check(gfx11 == (arch is None) and status == ('trapsts' if gfx11 else 'excp_flag_user'), e)
        bf16_name = mn.endswith('BF16_BF16' if base == 'half_dot.cpp' else 'F32_BF16')
        check(bf16_name == (t['Bf16'] == 'true'), e)
        kind = 'half' if base == 'half_dot.cpp' else 'dot2'
        tmpl, args = f'{kind}W{wave}', [lean_bool(t['Bf16']), lean_bool(t['Gfx11'])]
        exp_modes = [0]
        if kind == 'half':
            exp_fmt = 'bf16' if t['Bf16'] == 'true' else 'f16'
            doc = ('HIGH_D selects the written half of D; mode 3 UNSUPPORTED_FP_STATUS'
                   + ('' if gfx11 else ', the gfx12 dot model'))
        else:
            exp_fmt = 'f32'
            doc = ('mode 3 UNSUPPORTED_FP_STATUS, the gfx11 dot model' if gfx11
                   else 'mode 3 accepted, the gfx12 dot model')
    elif base == 'fp8_dot.cpp' and fn in ('dot', 'dot_wave64'):
        check(fn == ('dot' if wave == 32 else 'dot_wave64') and set(t) == {'Bf8A', 'Bf8B'}, e)
        check(status is None, e)
        tmpl, args = f'fp8W{wave}', [lean_bool(t['Bf8A']), lean_bool(t['Bf8B'])]
        exp_modes, exp_fmt = [0], 'f32'
        doc = 'half selectors, NEG_C and ABS_C accepted; no status word'
    elif base == 'cdna_dot.cpp' and fn == 'dot':
        check(set(t) == {'Bf16', 'Accumulate'} and status == 'trapsts', e)
        acc = t['Accumulate'] == 'true'
        check(has_c != acc and mn.startswith('V_DOT2C' if acc else 'V_DOT2_'), e)
        tmpl, args = ('cdna2c' if acc else 'cdna2'), [str(wave), lean_bool(t['Bf16'])]
        exp_modes, exp_fmt = [0, 1, 7], 'f32'
        doc = ('D is C; every `instruction_flags` bit is rejected' if acc
               else 'NEG/ABS and half selectors accepted') + \
            ', modes 2 and 3 UNSUPPORTED_SEMANTICS, the CDNA host-float model'
    elif base == 'cdna_dot.cpp' and fn == 'dot_f16_gfx950':
        check(set(t) == {'Accumulate'} and status == 'trapsts' and arch == 'gfx950', e)
        acc = t['Accumulate'] == 'true'
        check(has_c != acc, e)
        tmpl, args = ('gfx950F16c' if acc else 'gfx950F16'), [str(wave)]
        exp_modes, exp_fmt = [0, 7], 'f32'
        doc = ('D is C; ' if acc else '') + \
            'modes 1 and 2 exact (`gfx950Exact`), mode 3 UNSUPPORTED_FP_STATUS, else the CDNA host-float model'
    else:
        raise GenError(f'unexpected forwarding {fn} in {path}')
    check(modes == exp_modes, (e, modes))
    check(fmt == exp_fmt, (e, fmt))
    exp_ins = {'a': 1, 'b': 1, 'c': 1} if has_c else {'a': 1, 'b': 1}
    check(ins == exp_ins, (e, ins))
    check(set(outs) == {'d'} | ({status} if status else set()), (e, outs))
    check(outs['d']['write_extent'] == [1, wave], (e, outs['d']))
    p.update(kind=tmpl, args=args + [lean_list(modes)], status=status, has_c=has_c,
             doc=f'{where}: `{tmpl} {" ".join(args + [lean_list(modes)])}`; {doc}.')
    return p


def emit_dot(p):
    e, n, tmpl = p['entry'], p['wave'], p['kind']
    kernel, _, _, _ = DOT_TEMPLATES[tmpl]
    args = ' '.join(p['args'])
    targs = p['args'][1:] if tmpl.startswith(('cdna', 'gfx950')) else p['args']
    status = p['status']
    names = ['d', 'a', 'b'] + (['c'] if p['has_c'] else [])
    ops = [f'("{x}", .ofVgpr {x})' for x in names]
    if status:
        ops.append(f'("{status}", .ofWord st)')
    binders = ['(flags inst : BitVec 64)', f'(exec : BitVec {n})'] + \
        (['(st : BitVec 32)'] if status else []) + [f'({" ".join(names)} : Vgpr {n})']
    modes = p['args'][-1]
    if tmpl.startswith('half'):
        fmt, elem = f'(halfFmt {p["args"][0]})', '(highD inst)'
    else:
        fmt, elem = '.f32', '(fun _ => true)'
    st = f'[.status "{status}" st]' if status else '[]'
    if tmpl.startswith('dot2Acc'):
        kargs = ''
    elif tmpl.startswith('cdna'):
        kargs = f' {p["args"][1]} {"true" if tmpl == "cdna2c" else "false"}'
    elif tmpl.startswith('gfx950'):
        kargs = f' {"true" if tmpl == "gfx950F16c" else "false"}'
    else:
        kargs = ' ' + ' '.join(targs[:-1])
    operands = 'd a b ' + ('c' if p['has_c'] else ('d' if tmpl in ('cdna2c', 'gfx950F16c') else ''))
    rhs = f'out {fmt} (looseIn {modes} flags) {elem} {st} <$>\n        {kernel}{kargs} flags inst exec {operands.strip()}'
    proof_args = 'flags inst exec' + (' st' if status else '') + ' ' + ' '.join(names)
    lines = [f'/-- {p["doc"]}', f'Upstream: {p["cite"]} -/',
             f'def {e} : Mirror := {tmpl} {args}', '',
             pack(f'theorem {e}_eq ', binders, '', ' :', 4),
             f'    {e} (.complete flags (some inst) (some exec.toNat)',
             pack('      [', ops, ',', ']) =', 8),
             f'      {rhs} :=',
             f'  {tmpl}_eq {args} {proof_args}', '']
    return finish(lines)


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


def finish(lines):
    """Join generated lines: the docstring (first line) filled to 100 columns, code lines wrapped."""
    doc = textwrap.fill(lines[0], 100, break_long_words=False, break_on_hyphens=False)
    code = [w for l in lines[1:] for part in l.split('\n') for w in [wrap(part)]]
    return '\n'.join([doc] + code)


def wrap(line, width=100):
    """Wrap an over-long generated line at a ', ' or ' ' boundary, continuing indented by 2."""
    if len(line) <= width:
        return line
    indent = len(line) - len(line.lstrip()) + 2
    out, cur = [], line
    while len(cur) > width:
        cut = cur.rfind(', ', 0, width - 1)
        cut = cut + 1 if cut > indent else cur.rfind(' ', indent, width)
        if cut <= indent:
            break
        out.append(cur[:cut].rstrip())
        cur = ' ' * indent + cur[cut:].lstrip()
    out.append(cur)
    return '\n'.join(out)


def plan_mat(rec, rj):
    e = rec['entry']
    path, start, end, body = def_range(rj, rec['defined_at'])
    mn, wave, arch = mnemonic(e)
    ins, outs = extents(rec)
    fn, t = forward(rj, path, body, e, arch is None)
    params = [p[1] for p in rec['signature']['params']]
    modes = loose_modes(rec)
    d = outs['d']
    fmt = d['nan_layout']['format']
    n = wave
    base = os.path.basename(path)
    where = f'`{mn}`' + (f' ({arch})' if arch else '') + f', Wave{wave}'
    p = {'entry': e, 'cite': f'{path}:{start}-{end} @ {SHA}', 'wave': wave}
    reads_d = False
    if base == 'wmma_replicated.cpp' and fn == 'wmma':
        check(set(t) == {'Bf16', 'Lanes', 'Packed'} and int(t['Lanes']) == n, e)
        packed = t['Packed'] == 'true'
        ab, cr = 8, 256 // n
        counts = {'a': ab, 'b': ab, 'c': cr}
        reads_d = packed
        tmpl = 'gfx11Packed' if packed else 'gfx11F32'
        args = [str(n), str(ab), str(cr), lean_bool(t['Bf16'])]
        exp_fmt = ('bf16' if t['Bf16'] == 'true' else 'f16') if packed else 'f32'
        doc = ('HIGH_C_D selects the accumulator half and the written half of D'
               if packed else 'FP32 C/D')
    elif base == 'wmma_replicated.cpp' and fn == 'integer_wmma':
        check(set(t) == {'Bits', 'Lanes'} and int(t['Lanes']) == n, e)
        bits = int(t['Bits'])
        ab, cr = bits // 2, 256 // n
        counts = {'a': ab, 'b': ab, 'c': cr}
        tmpl, args = 'gfx11Int', [str(n), str(ab), str(cr), str(bits)]
        exp_fmt = 'int'
        doc = f'IU{bits}; SIGNED_A/B and CLAMP, any other control INVALID_FLAGS'
    elif base == 'wmma.cpp' and fn == 'wmma':
        check(set(t) == {'Bf16', 'WaveSize', 'Packed'} and int(t['WaveSize']) == n, e)
        packed = t['Packed'] == 'true'
        ab, cr = 128 // n, (128 if packed else 256) // n
        counts = {'a': ab, 'b': ab, 'c': cr}
        tmpl = 'gfx12Half'
        args = [str(n), str(ab), str(cr), lean_bool(t['Bf16']), lean_bool(t['Packed'])]
        exp_fmt = ('bf16' if t['Bf16'] == 'true' else 'f16') if packed else 'f32'
        doc = 'packed 16-bit C/D' if packed else 'FP32 C/D'
    elif base == 'wmma_fp8_integer.cpp' and fn in ('floating', 'floating_wave64'):
        check(fn == ('floating' if n == 32 else 'floating_wave64')
              and set(t) == {'Bf8A', 'Bf8B'}, e)
        ab, cr = 64 // n, 256 // n
        counts = {'a': ab, 'b': ab, 'c': cr}
        tmpl = 'gfx12Fp8'
        args = [str(n), str(ab), str(cr), lean_bool(t['Bf8A']), lean_bool(t['Bf8B'])]
        exp_fmt = 'f32'
        doc = 'NEG_C/ABS_C accepted and ignored'
    elif base == 'wmma_fp8_integer.cpp' and fn in ('integer', 'integer_wave64'):
        check(fn == ('integer' if n == 32 else 'integer_wave64') and set(t) == {'Bits', 'K'}, e)
        bits, k = int(t['Bits']), int(t['K'])
        ab, cr = max(1, k * bits // (2 * n)), 256 // n
        counts = {'a': ab, 'b': ab, 'c': cr}
        tmpl, args = 'gfx12Int', [str(n), str(ab), str(cr), str(bits), str(k)]
        exp_fmt = 'int'
        doc = f'IU{bits}, K = {k}; SIGNED_A/B, CLAMP saturates after each of the two stages'
    elif base == 'swmmac16.cpp' and fn == 'swmmac':
        check(set(t) == {'Bf16', 'WaveSize', 'Packed'} and int(t['WaveSize']) == n, e)
        packed = t['Packed'] == 'true'
        dr, ar, br = (128 if packed else 256) // n, 128 // n, 256 // n
        counts = {'a': ar, 'b': br, 'index': 1}
        reads_d = True
        tmpl = 'swmmacHalf'
        args = [str(n), str(dr), str(ar), str(br), lean_bool(t['Bf16']), lean_bool(t['Packed'])]
        exp_fmt = ('bf16' if t['Bf16'] == 'true' else 'f16') if packed else 'f32'
        doc = 'sparse A, ' + ('packed 16-bit D' if packed else 'FP32 D') + '; INDEX_KEY selects the metadata'
    elif base == 'swmmac8.cpp' and fn == 'swmmac':
        check(set(t) == {'Bf8A', 'Bf8B', 'WaveSize'} and int(t['WaveSize']) == n, e)
        dr, ar, br = 256 // n, 64 // n, 128 // n
        counts = {'a': ar, 'b': br, 'index': 1}
        reads_d = True
        tmpl = 'swmmacFp8'
        args = [str(n), str(dr), str(ar), str(br), lean_bool(t['Bf8A']), lean_bool(t['Bf8B'])]
        exp_fmt = 'f32'
        doc = 'sparse A, FP32 D; INDEX_KEY selects the metadata, no sign controls'
    else:
        raise GenError(f'unexpected forwarding {fn} in {path}')
    dregs = int(args[2]) if tmpl.startswith(('gfx11', 'gfx12')) else int(args[1])
    check(params == ['flags', 'instruction_flags', 'd', 'a', 'b'] + list(counts)[2:], (e, params))
    check(ins == counts, (e, ins, counts))
    check(set(outs) == {'d'} and d['write_extent'] == [dregs, n], (e, d))
    check(d.get('output_read_extent') == (dregs if reads_d else None), (e, d))
    check(fmt == exp_fmt, (e, fmt))
    check(modes == [0], (e, modes))
    if exp_fmt != 'int':
        args.append(lean_list(modes))
    p.update(kind=tmpl, args=args, counts=counts, reads_d=reads_d, dregs=dregs,
             doc=f'{where}: `{tmpl} {" ".join(args)}`; {doc}.')
    return p


MAT_RHS = {
    'gfx11F32': ('out .f32 (looseIn {modes} flags) (fun _ => true) <$>\n'
                 '        wmmaGfx11Half {bf16} false (strictFlags flags) inst (#v[] : Vector (Vgpr {n}) 0) a b c'),
    'gfx11Packed': ('out (halfFmt {bf16}) (looseIn {modes} flags) (highCD inst) <$>\n'
                    '        wmmaGfx11Half {bf16} true (strictFlags flags) inst d a b c'),
    'gfx11Int': ('out .int false (fun _ => false) <$>\n'
                 '        wmmaGfx11Int {bits} (strictFlags flags) inst a b c'),
    'gfx12Half': ('out (resultFmt {bf16} {packed}) (looseIn {modes} flags) (fun _ => true) <$>\n'
                  '        wmmaGfx12Half {bf16} {packed} (strictFlags flags) inst a b c'),
    'gfx12Fp8': ('out .f32 (looseIn {modes} flags) (fun _ => true) <$>\n'
                 '        wmmaGfx12Fp8 {bf8A} {bf8B} (strictFlags flags) inst a b c'),
    'gfx12Int': ('out .int false (fun _ => false) <$>\n'
                 '        wmmaGfx12Int {bits} {k} (strictFlags flags) inst a b c'),
    'swmmacHalf': ('out (resultFmt {bf16} {packed}) (looseIn {modes} flags) (fun _ => true) <$>\n'
                 '        Rdna.swmmac16 {bf16} {packed} flags inst d a b index'),
    'swmmacFp8': ('out .f32 (looseIn {modes} flags) (fun _ => true) <$>\n'
                '        Rdna.swmmac8 {bf8A} {bf8B} flags inst d a b index'),
}

MAT_ARGS = {
    'gfx11F32': ['n', 'ab', 'cr', 'bf16', 'modes'],
    'gfx11Packed': ['n', 'ab', 'cr', 'bf16', 'modes'],
    'gfx11Int': ['n', 'ab', 'cr', 'bits'],
    'gfx12Half': ['n', 'ab', 'cr', 'bf16', 'packed', 'modes'],
    'gfx12Fp8': ['n', 'ab', 'cr', 'bf8A', 'bf8B', 'modes'],
    'gfx12Int': ['n', 'ab', 'cr', 'bits', 'k'],
    'swmmacHalf': ['n', 'dr', 'ar', 'br', 'bf16', 'packed', 'modes'],
    'swmmacFp8': ['n', 'dr', 'ar', 'br', 'bf8A', 'bf8B', 'modes'],
}


def emit_mat(p):
    e, tmpl = p['entry'], p['kind']
    v = dict(zip(MAT_ARGS[tmpl], p['args']))
    n = v['n']
    args = ' '.join(p['args'])
    if tmpl.startswith('swmmac'):
        names = [('d', v['dr']), ('a', v['ar']), ('b', v['br']), ('index', '1')]
    else:
        names = ([('d', v['cr'])] if p['reads_d'] else []) + [('a', v['ab']), ('b', v['ab']),
                                                               ('c', v['cr'])]
    groups = []
    for x, r in names:
        if groups and groups[-1][1] == r:
            groups[-1][0].append(x)
        else:
            groups.append(([x], r))
    binders = ['(flags inst : BitVec 64)'] + [
        f'({" ".join(xs)} : Vector (Vgpr {n}) {r})' for xs, r in groups]
    ops = [f'("{x}", .ofVgprs {x})' for x, _ in names]
    rhs = MAT_RHS[tmpl].format(**v)
    proof_args = 'flags inst ' + ' '.join(x for x, _ in names)
    lines = [f'/-- {p["doc"]}', f'Upstream: {p["cite"]} -/',
             f'def {e} : Mirror := {tmpl} {args}', '',
             pack(f'theorem {e}_eq ', binders, '', ' :', 4),
             f'    {e} (.complete flags (some inst) none',
             pack('      [', ops, ',', ']) =', 8),
             f'      {rhs} :=',
             f'  {tmpl}_eq {args} {proof_args}', '']
    return finish(lines)


DOT_HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/gen_matrix_dot_fp.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Amdgpu.Dot.Fp

/-!
# Floating-point DOT mirrors

Entry-point mirrors of the DOT part of Batch 4 unit "older WMMA/SWMMAC and FP DOT": the gfx11 and
gfx12 FP16/BF16 DOT2 with FP32 results and the gfx11 DOT2ACC (`src/dot/dot.cpp`), the gfx11 and
gfx12 DOT2 with packed FP16/BF16 results (`src/dot/half_dot.cpp`), the gfx12 FP8/BF8 DOT4
(`src/dot/fp8_dot.cpp`) and the gfx942/gfx950 DOT2 and DOT2C (`src/dot/cdna_dot.cpp`), Wave32 and
Wave64. The kernels are in `RjArith.Amdgpu.Dot`.

Every mirror returns `d` (one VGPR: FP32, or FP16/BF16 for the packed DOT2) and, when the entry
has one, its status word (`trapsts` or `excp_flag_user`) unchanged: no entry writes it. In the
modes the inventory marks NaN-free (`nan_freedom`: mode 0; also modes 1 and 7 for the gfx942 and
gfx950 BF16 forms and mode 7 for the gfx950 FP16 forms, which resolve to the CDNA host-float
model) the written elements of active lanes are free (docs/SPEC.md §3); the packed DOT2 writes
only the HIGH_D half. The mirror templates read every operand with its exact extent; each entry
is one template application, generated by `tools/gen/gen_matrix_dot_fp.py`. Each mirror has an
`_eq` theorem: on a complete frame it is its kernel.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu.Dot

namespace DotFp

/-- Whether the raw semantics mode of `flags` is one of `modes`, the modes in which the entry
runs a NaN-free loose model (inventory `nan_freedom`).
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-24 @ e74d2436 -/
def looseIn (modes : List Nat) (flags : BitVec 64) : Bool :=
  modes.contains ((flags &&& semanticsMask) >>> 16).toNat

/-- The status word of an FP16/BF16 DOT2 entry: `trapsts` (gfx11, unsuffixed) or
`excp_flag_user` (`_gfx12`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:37-75 @ e74d2436 -/
def statusName (gfx11 : Bool) : String := if gfx11 then "trapsts" else "excp_flag_user"

/-- The element format of a packed 16-bit result: BF16 or FP16.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:41-42 @ e74d2436 -/
def halfFmt (bf16 : Bool) : ElemFormat := if bf16 then .bf16 else .f16

/-- The half of D a packed DOT2 writes: element 1 with HIGH_D, else element 0.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:64,93 @ e74d2436 -/
def highD (inst : BitVec 64) (e : Nat) : Bool := e == if inst &&& aluHighD != 0 then 1 else 0

/-- The result of a DOT entry: `d` (one VGPR of `fmt` elements), its elements `elem` of the
written lanes free when `free`, then the outputs `status`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:126-130 @ e74d2436 -/
def out {n : Nat} (fmt : ElemFormat) (free : Bool) (elem : Nat → Bool) (status : List (Output n))
    (r : DotResult n) : MirrorOut :=
  let freedom : Freedom n := if free then Freedom.written r.written elem else Freedom.exact
  ⟨n, .vgprs { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d], free := freedom } :: status⟩

/-- Mirror template of the FP16/BF16 DOT2 with FP32 results, Wave32 (`dot<Bf16, Gfx11>` of
`dot.cpp` behind the entry prologue): EXEC, D, A, B, C and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:180-243 @ e74d2436 -/
def dot2W32 (bf16 gfx11 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word (statusName gfx11) 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status (statusName gfx11) st] <$>
    dot2F32Entry bf16 gfx11 f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

theorem dot2W32_eq (bf16 gfx11 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 32) (st : BitVec 32) (d a b c : Vgpr 32) :
    dot2W32 bf16 gfx11 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        (statusName gfx11, .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status (statusName gfx11) st] <$>
        dot2F32Entry bf16 gfx11 flags inst exec d a b c := by
  cases gfx11 <;> frame_simp [dot2W32, statusName]

/-- Mirror template of the FP16/BF16 DOT2 with FP32 results, Wave64 (`dot_wave64<Bf16, Gfx11>`).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:267-330 @ e74d2436 -/
def dot2W64 (bf16 gfx11 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word (statusName gfx11) 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status (statusName gfx11) st] <$>
    dot2F32EntryWave64 bf16 gfx11 f.flags (← f.instructionFlags) (← f.exec 64)
      (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

theorem dot2W64_eq (bf16 gfx11 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 64) (st : BitVec 32) (d a b c : Vgpr 64) :
    dot2W64 bf16 gfx11 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        (statusName gfx11, .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status (statusName gfx11) st] <$>
        dot2F32EntryWave64 bf16 gfx11 flags inst exec d a b c := by
  cases gfx11 <;> frame_simp [dot2W64, statusName]

/-- Mirror template of `V_DOT2ACC_F32_F16`, Wave32: EXEC, D (also C), A, B and `trapsts`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:248-262 @ e74d2436 -/
def dot2AccW32 (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    dot2AccEntry f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32) (← f.vgpr "b" 32)

theorem dot2AccW32_eq (modes : List Nat) (flags inst : BitVec 64) (exec : BitVec 32)
    (st : BitVec 32) (d a b : Vgpr 32) :
    dot2AccW32 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        dot2AccEntry flags inst exec d a b := by
  frame_simp [dot2AccW32]

/-- Mirror template of `V_DOT2ACC_F32_F16`, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:335-349 @ e74d2436 -/
def dot2AccW64 (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    dot2AccEntryWave64 f.flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64) (← f.vgpr "b" 64)

theorem dot2AccW64_eq (modes : List Nat) (flags inst : BitVec 64) (exec : BitVec 64)
    (st : BitVec 32) (d a b : Vgpr 64) :
    dot2AccW64 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        dot2AccEntryWave64 flags inst exec d a b := by
  frame_simp [dot2AccW64]

/-- Mirror template of the DOT2 with packed FP16/BF16 results, Wave32 (`dot<Bf16, Gfx11>` of
`half_dot.cpp` behind the entry prologue): D is read (the other half is kept); in NaN-free modes
only the HIGH_D half is free.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:206-270 @ e74d2436 -/
def halfW32 (bf16 gfx11 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word (statusName gfx11) 32
  let inst ← f.instructionFlags
  out (halfFmt bf16) (looseIn modes f.flags) (highD inst) [.status (statusName gfx11) st] <$>
    halfDotEntry bf16 gfx11 f.flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
      (← f.vgpr "b" 32) (← f.vgpr "c" 32)

theorem halfW32_eq (bf16 gfx11 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 32) (st : BitVec 32) (d a b c : Vgpr 32) :
    halfW32 bf16 gfx11 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        (statusName gfx11, .ofWord st)]) =
      out (halfFmt bf16) (looseIn modes flags) (highD inst) [.status (statusName gfx11) st] <$>
        halfDotEntry bf16 gfx11 flags inst exec d a b c := by
  cases gfx11 <;> frame_simp [halfW32, statusName]

/-- Mirror template of the DOT2 with packed FP16/BF16 results, Wave64 (`dot_wave64<Bf16, Gfx11>`).
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:276-340 @ e74d2436 -/
def halfW64 (bf16 gfx11 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word (statusName gfx11) 32
  let inst ← f.instructionFlags
  out (halfFmt bf16) (looseIn modes f.flags) (highD inst) [.status (statusName gfx11) st] <$>
    halfDotEntryWave64 bf16 gfx11 f.flags inst (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

theorem halfW64_eq (bf16 gfx11 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 64) (st : BitVec 32) (d a b c : Vgpr 64) :
    halfW64 bf16 gfx11 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        (statusName gfx11, .ofWord st)]) =
      out (halfFmt bf16) (looseIn modes flags) (highD inst) [.status (statusName gfx11) st] <$>
        halfDotEntryWave64 bf16 gfx11 flags inst exec d a b c := by
  cases gfx11 <;> frame_simp [halfW64, statusName]

/-- Mirror template of the FP8/BF8 DOT4, Wave32 (`dot<Bf8A, Bf8B>` of `fp8_dot.cpp` behind the
entry prologue): EXEC, D, A, B and C; no status word.
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:152-196 @ e74d2436 -/
def fp8W32 (bf8A bf8B : Bool) (modes : List Nat) : Mirror := fun f =>
  out .f32 (looseIn modes f.flags) (fun _ => true) [] <$> do
    fp8DotEntry bf8A bf8B f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

theorem fp8W32_eq (bf8A bf8B : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b c : Vgpr 32) :
    fp8W32 bf8A bf8B modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [] <$>
        fp8DotEntry bf8A bf8B flags inst exec d a b c := by
  frame_simp [fp8W32]

/-- Mirror template of the FP8/BF8 DOT4, Wave64 (`dot_wave64<Bf8A, Bf8B>`).
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:200-244 @ e74d2436 -/
def fp8W64 (bf8A bf8B : Bool) (modes : List Nat) : Mirror := fun f =>
  out .f32 (looseIn modes f.flags) (fun _ => true) [] <$> do
    fp8DotEntryWave64 bf8A bf8B f.flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

theorem fp8W64_eq (bf8A bf8B : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec 64) (d a b c : Vgpr 64) :
    fp8W64 bf8A bf8B modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [] <$>
        fp8DotEntryWave64 bf8A bf8B flags inst exec d a b c := by
  frame_simp [fp8W64]

/-- Mirror template of the gfx942 FP16 and gfx950 BF16 DOT2 (`dot<Bf16, false>` of
`cdna_dot.cpp`), `n` lanes: EXEC, D, A, B, C and `trapsts`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:131-195 @ e74d2436 -/
def cdna2 (n : Nat) (bf16 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    cdnaDot bf16 false f.flags (← f.instructionFlags) (← f.exec n) (← f.vgpr "d" n)
      (← f.vgpr "a" n) (← f.vgpr "b" n) (← f.vgpr "c" n)

theorem cdna2_eq (n : Nat) (bf16 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec n) (st : BitVec 32) (d a b c : Vgpr n) :
    cdna2 n bf16 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        cdnaDot bf16 false flags inst exec d a b c := by
  frame_simp [cdna2]

/-- Mirror template of the gfx942 FP16 and gfx950 BF16 DOT2C (`dot<Bf16, true>`): D is also C.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:131-195 @ e74d2436 -/
def cdna2c (n : Nat) (bf16 : Bool) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  let d ← f.vgpr "d" n
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    cdnaDot bf16 true f.flags (← f.instructionFlags) (← f.exec n) d (← f.vgpr "a" n)
      (← f.vgpr "b" n) d

theorem cdna2c_eq (n : Nat) (bf16 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (exec : BitVec n) (st : BitVec 32) (d a b : Vgpr n) :
    cdna2c n bf16 modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        cdnaDot bf16 true flags inst exec d a b d := by
  frame_simp [cdna2c]

/-- Mirror template of the gfx950 FP16 DOT2 (`dot_f16_gfx950<false>`), `n` lanes.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:269-310 @ e74d2436 -/
def gfx950F16 (n : Nat) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    dotF16Gfx950 false f.flags (← f.instructionFlags) (← f.exec n) (← f.vgpr "d" n)
      (← f.vgpr "a" n) (← f.vgpr "b" n) (← f.vgpr "c" n)

theorem gfx950F16_eq (n : Nat) (modes : List Nat) (flags inst : BitVec 64) (exec : BitVec n)
    (st : BitVec 32) (d a b c : Vgpr n) :
    gfx950F16 n modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        dotF16Gfx950 false flags inst exec d a b c := by
  frame_simp [gfx950F16]

/-- Mirror template of the gfx950 FP16 DOT2C (`dot_f16_gfx950<true>`): D is also C.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:269-310 @ e74d2436 -/
def gfx950F16c (n : Nat) (modes : List Nat) : Mirror := fun f => do
  let st ← f.word "trapsts" 32
  let d ← f.vgpr "d" n
  out .f32 (looseIn modes f.flags) (fun _ => true) [.status "trapsts" st] <$>
    dotF16Gfx950 true f.flags (← f.instructionFlags) (← f.exec n) d (← f.vgpr "a" n)
      (← f.vgpr "b" n) d

theorem gfx950F16c_eq (n : Nat) (modes : List Nat) (flags inst : BitVec 64) (exec : BitVec n)
    (st : BitVec 32) (d a b : Vgpr n) :
    gfx950F16c n modes (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord st)]) =
      out .f32 (looseIn modes flags) (fun _ => true) [.status "trapsts" st] <$>
        dotF16Gfx950 true flags inst exec d a b d := by
  frame_simp [gfx950F16c]

end DotFp

open DotFp

'''

MAT_HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/gen_matrix_dot_fp.py; do not edit (check with --check).
import RjArith.Api.DotFp
import RjArith.Amdgpu.Matrix.SwmmacGfx12

/-!
# gfx11/gfx12 WMMA and gfx12 SWMMAC mirrors

Entry-point mirrors of the matrix part of Batch 4 unit "older WMMA/SWMMAC and FP DOT": the gfx11
FP16/BF16 WMMA with FP32 or packed results and IU8/IU4 WMMA (`src/wmma/wmma_replicated.cpp`), the
gfx12 FP16/BF16 WMMA (`src/wmma/wmma.cpp`), the gfx12 FP8/BF8 and IU8/IU4 WMMA
(`src/wmma/wmma_fp8_integer.cpp`) and the gfx12 FP16/BF16 and FP8/BF8 SWMMAC
(`src/wmma/swmmac16.cpp`, `src/wmma/swmmac8.cpp`), Wave32 and Wave64. The kernels are in
`RjArith.Amdgpu.Matrix.Rdna`; every entry resolves Compatibility to strict.

Every mirror returns `d`: FP32, packed FP16/BF16 or int32 elements in all lanes (matrix forms
ignore EXEC). In mode 0 (the only NaN-free mode, inventory `nan_freedom`) the floating-point
elements are free (docs/SPEC.md §3); the gfx11 packed forms write, and free, only the HIGH_C_D
half. Integer results are exact. D is read only where the reference reads it (gfx11 packed forms,
SWMMAC). The templates read every operand with its exact extent; each entry is one template
application, generated by `tools/gen/gen_matrix_dot_fp.py`. Each mirror has an `_eq` theorem: on a
complete frame it is its kernel.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu.Matrix RjArith.Amdgpu.Matrix.Rdna

namespace MatrixOlder
open DotFp (looseIn halfFmt)

/-- The result `d` of `r` VGPRs of `fmt` elements; when `free`, the elements `elem` are free in
every lane (matrix forms read and write all lanes), otherwise all are exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:92-94 @ e74d2436 -/
def out {n r : Nat} (fmt : ElemFormat) (free : Bool) (elem : Nat → Bool) (d : Vector (Vgpr n) r) :
    MirrorOut :=
  let freedom : Freedom n := if free then (fun _ e => elem e) else Freedom.exact
  ⟨n, [.vgprs { name := "d", layout := ⟨fmt, r⟩, rep := d, free := freedom }]⟩

/-- The result format of a gfx12 FP16/BF16-input form: FP32, or packed FP16/BF16.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:115-116 @ e74d2436 -/
def resultFmt (bf16 packed : Bool) : ElemFormat := if packed then halfFmt bf16 else .f32

/-- The half of each D VGPR a gfx11 packed WMMA writes: element `e` is the high half when odd,
written with HIGH_C_D, else the low half.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:28,73 @ e74d2436 -/
def highCD (inst : BitVec 64) (e : Nat) : Bool :=
  e % 2 == if inst &&& wmmaHighCD != 0 then 1 else 0

/-- Mirror template of the gfx11 FP16/BF16 WMMA with FP32 results (`wmma<Bf16, Lanes>` of
`wmma_replicated.cpp`): A and B `ab` VGPRs, C `cr`; D is not read.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:90-140 @ e74d2436 -/
def gfx11F32 (n ab cr : Nat) (bf16 : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (looseIn modes f.flags) (fun _ => true) <$>
    wmmaGfx11Half bf16 false (strictFlags f.flags) inst (#v[] : Vector (Vgpr n) 0)
      (← f.vgprs "a" n ab) (← f.vgprs "b" n ab) (← f.vgprs "c" n cr)

theorem gfx11F32_eq (n ab cr : Nat) (bf16 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (a b : Vector (Vgpr n) ab) (c : Vector (Vgpr n) cr) :
    gfx11F32 n ab cr bf16 modes (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (looseIn modes flags) (fun _ => true) <$>
        wmmaGfx11Half bf16 false (strictFlags flags) inst (#v[] : Vector (Vgpr n) 0) a b c := by
  frame_simp [gfx11F32]

/-- Mirror template of the gfx11 FP16/BF16 WMMA with packed results (`wmma<Bf16, Lanes, true>`):
D `cr` VGPRs read (the other half is kept), A and B `ab`, C `cr`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:90-140 @ e74d2436 -/
def gfx11Packed (n ab cr : Nat) (bf16 : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out (halfFmt bf16) (looseIn modes f.flags) (highCD inst) <$>
    wmmaGfx11Half bf16 true (strictFlags f.flags) inst (← f.vgprs "d" n cr) (← f.vgprs "a" n ab)
      (← f.vgprs "b" n ab) (← f.vgprs "c" n cr)

theorem gfx11Packed_eq (n ab cr : Nat) (bf16 : Bool) (modes : List Nat) (flags inst : BitVec 64)
    (d : Vector (Vgpr n) cr) (a b : Vector (Vgpr n) ab) (c : Vector (Vgpr n) cr) :
    gfx11Packed n ab cr bf16 modes (.complete flags (some inst) none
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out (halfFmt bf16) (looseIn modes flags) (highCD inst) <$>
        wmmaGfx11Half bf16 true (strictFlags flags) inst d a b c := by
  frame_simp [gfx11Packed]

/-- Mirror template of the gfx11 IU8/IU4 WMMA (`integer_wmma<Bits, Lanes>`): A and B `ab` VGPRs,
C `cr`; exact int32 results.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:186-223 @ e74d2436 -/
def gfx11Int (n ab cr bits : Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .int false (fun _ => false) <$>
    wmmaGfx11Int bits (strictFlags f.flags) inst (← f.vgprs "a" n ab) (← f.vgprs "b" n ab)
      (← f.vgprs "c" n cr)

theorem gfx11Int_eq (n ab cr bits : Nat) (flags inst : BitVec 64) (a b : Vector (Vgpr n) ab)
    (c : Vector (Vgpr n) cr) :
    gfx11Int n ab cr bits (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .int false (fun _ => false) <$> wmmaGfx11Int bits (strictFlags flags) inst a b c := by
  frame_simp [gfx11Int]

/-- Mirror template of the gfx12 FP16/BF16 WMMA (`wmma<Bf16, WaveSize, Packed>` of `wmma.cpp`): A
and B `ab` VGPRs, C `cr`; D is not read.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:115-165 @ e74d2436 -/
def gfx12Half (n ab cr : Nat) (bf16 packed : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out (resultFmt bf16 packed) (looseIn modes f.flags) (fun _ => true) <$>
    wmmaGfx12Half bf16 packed (strictFlags f.flags) inst (← f.vgprs "a" n ab)
      (← f.vgprs "b" n ab) (← f.vgprs "c" n cr)

theorem gfx12Half_eq (n ab cr : Nat) (bf16 packed : Bool) (modes : List Nat)
    (flags inst : BitVec 64) (a b : Vector (Vgpr n) ab) (c : Vector (Vgpr n) cr) :
    gfx12Half n ab cr bf16 packed modes (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out (resultFmt bf16 packed) (looseIn modes flags) (fun _ => true) <$>
        wmmaGfx12Half bf16 packed (strictFlags flags) inst a b c := by
  frame_simp [gfx12Half]

/-- Mirror template of the gfx12 FP8/BF8 WMMA (`floating<Bf8A, Bf8B>`, `floating_wave64`): A and
B `ab` VGPRs, C `cr`; D is not read.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:148-172 @ e74d2436 -/
def gfx12Fp8 (n ab cr : Nat) (bf8A bf8B : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (looseIn modes f.flags) (fun _ => true) <$>
    wmmaGfx12Fp8 bf8A bf8B (strictFlags f.flags) inst (← f.vgprs "a" n ab) (← f.vgprs "b" n ab)
      (← f.vgprs "c" n cr)

theorem gfx12Fp8_eq (n ab cr : Nat) (bf8A bf8B : Bool) (modes : List Nat)
    (flags inst : BitVec 64) (a b : Vector (Vgpr n) ab) (c : Vector (Vgpr n) cr) :
    gfx12Fp8 n ab cr bf8A bf8B modes (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .f32 (looseIn modes flags) (fun _ => true) <$>
        wmmaGfx12Fp8 bf8A bf8B (strictFlags flags) inst a b c := by
  frame_simp [gfx12Fp8]

/-- Mirror template of the gfx12 IU8/IU4 WMMA (`integer<Bits, K>`, `integer_wave64`): A and B
`ab` VGPRs, C `cr`; exact int32 results.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:245-268 @ e74d2436 -/
def gfx12Int (n ab cr bits kSize : Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .int false (fun _ => false) <$>
    wmmaGfx12Int bits kSize (strictFlags f.flags) inst (← f.vgprs "a" n ab) (← f.vgprs "b" n ab)
      (← f.vgprs "c" n cr)

theorem gfx12Int_eq (n ab cr bits kSize : Nat) (flags inst : BitVec 64) (a b : Vector (Vgpr n) ab)
    (c : Vector (Vgpr n) cr) :
    gfx12Int n ab cr bits kSize (.complete flags (some inst) none
      [("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      out .int false (fun _ => false) <$>
        wmmaGfx12Int bits kSize (strictFlags flags) inst a b c := by
  frame_simp [gfx12Int]

/-- Mirror template of the gfx12 FP16/BF16 SWMMAC (`swmmac<Bf16, WaveSize, Packed>` of
`swmmac16.cpp`): D `dr` VGPRs (read, the accumulator), A `ar`, B `br`, index 1.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:98-150 @ e74d2436 -/
def swmmacHalf (n dr ar br : Nat) (bf16 packed : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out (resultFmt bf16 packed) (looseIn modes f.flags) (fun _ => true) <$>
    Rdna.swmmac16 bf16 packed f.flags inst (← f.vgprs "d" n dr) (← f.vgprs "a" n ar)
      (← f.vgprs "b" n br) (← f.vgprs "index" n 1)

theorem swmmacHalf_eq (n dr ar br : Nat) (bf16 packed : Bool) (modes : List Nat)
    (flags inst : BitVec 64) (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar)
    (b : Vector (Vgpr n) br) (index : Vector (Vgpr n) 1) :
    swmmacHalf n dr ar br bf16 packed modes (.complete flags (some inst) none
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("index", .ofVgprs index)]) =
      out (resultFmt bf16 packed) (looseIn modes flags) (fun _ => true) <$>
        Rdna.swmmac16 bf16 packed flags inst d a b index := by
  frame_simp [swmmacHalf]

/-- Mirror template of the gfx12 FP8/BF8 SWMMAC (`swmmac<Bf8A, Bf8B, WaveSize>` of
`swmmac8.cpp`): D `dr` VGPRs (read, the accumulator), A `ar`, B `br`, index 1.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac8.cpp:23-124 @ e74d2436 -/
def swmmacFp8 (n dr ar br : Nat) (bf8A bf8B : Bool) (modes : List Nat) : Mirror := fun f => do
  let inst ← f.instructionFlags
  out .f32 (looseIn modes f.flags) (fun _ => true) <$>
    Rdna.swmmac8 bf8A bf8B f.flags inst (← f.vgprs "d" n dr) (← f.vgprs "a" n ar)
      (← f.vgprs "b" n br) (← f.vgprs "index" n 1)

theorem swmmacFp8_eq (n dr ar br : Nat) (bf8A bf8B : Bool) (modes : List Nat)
    (flags inst : BitVec 64) (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar)
    (b : Vector (Vgpr n) br) (index : Vector (Vgpr n) 1) :
    swmmacFp8 n dr ar br bf8A bf8B modes (.complete flags (some inst) none
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("index", .ofVgprs index)]) =
      out .f32 (looseIn modes flags) (fun _ => true) <$>
        Rdna.swmmac8 bf8A bf8B flags inst d a b index := by
  frame_simp [swmmacFp8]

end MatrixOlder

open MatrixOlder
open DotFp (looseIn halfFmt)

'''


def registry(ns, names, cites, what):
    reg = ',\n    '.join(', '.join(names[i:i + 2]) for i in range(0, len(names), 2))
    ups = '\n'.join(f'Upstream: {c}' for c in cites)
    return (f'namespace {ns}\n\n'
            f'/-- The registry of the {what} ({len(names)} mirrors).\n{ups} -/\n'
            f'def registry : List (String × Mirror) :=\n  mirrors% [{reg}]\n\n'
            f'theorem registry_length : registry.length = {len(names)} := rfl\n\n'
            f'end {ns}\n\nend RjArith.Api\n')


def records(files, root):
    recs = []
    with open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r['category'] == 'arithmetic' and any(
                    r['defined_at'].startswith(PREFIX + 'lib/arith/' + x + ':') for x in files):
                recs.append(r)
    order = {x: i for i, x in enumerate(files)}

    def key(r):
        path, line = r['defined_at'].rsplit(':', 1)
        return order[path[len(PREFIX + 'lib/arith/'):]], int(line)
    recs.sort(key=key)
    return recs


def generate(rj, root):
    dot = records(DOT_FILES, root)
    mat = records(MAT_FILES, root)
    dplans = [plan_dot(r, rj) for r in dot]
    mplans = [plan_mat(r, rj) for r in mat]
    dtext = DOT_HEADER + ''.join(emit_dot(p) + '\n' for p in dplans) + registry(
        'DotFp', [p['entry'] for p in dplans], decl_ranges(rj, dot),
        'floating-point DOT entry points')
    mtext = MAT_HEADER + ''.join(emit_mat(p) + '\n' for p in mplans) + registry(
        'MatrixOlder', [p['entry'] for p in mplans], decl_ranges(rj, mat),
        'gfx11/gfx12 WMMA and gfx12 SWMMAC entry points')
    return {'dot': (dtext, len(dplans)), 'mat': (mtext, len(mplans))}


def usage(msg):
    print(f'gen_matrix_dot_fp: {msg}', file=sys.stderr)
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
        texts = generate(rj, root)
    except (OSError, GenError, KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
        print(f'gen_matrix_dot_fp: {e!r}', file=sys.stderr)
        sys.exit(2)
    status = 0
    for key in ('dot', 'mat'):
        text, count = texts[key]
        rel = OUTS[key]
        target = os.path.join(root, rel)
        if check:
            if not os.path.exists(target):
                print(f'gen_matrix_dot_fp: {rel} is missing', file=sys.stderr)
                status = 1
                continue
            old = open(target).read()
            if old != text:
                sys.stdout.writelines(difflib.unified_diff(
                    old.splitlines(True), text.splitlines(True), f'a/{rel}', f'b/{rel}'))
                print(f'gen_matrix_dot_fp: {rel} differs from the generator output', file=sys.stderr)
                status = 1
                continue
            print(f'gen_matrix_dot_fp: {rel} is up to date ({count} mirrors)')
        else:
            with open(target, 'w') as f:
                f.write(text)
            print(f'gen_matrix_dot_fp: wrote {count} mirrors to {rel}')
    sys.exit(status)


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        print(f'gen_matrix_dot_fp: {type(e).__name__}: {e}', file=sys.stderr)
        sys.exit(2)
