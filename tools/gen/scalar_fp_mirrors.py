#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/ScalarFp.lean: the mirrors of the scalar FP entry points.

The entry points of src/scalar/scalar_compare.cpp, scalar_fp.cpp, scalar_fma.cpp,
scalar_round.cpp, scalar_convert.cpp and pseudo_scalar.cpp each dispatch to one templated helper
(`integer<Signed, P>`, `floating<Bits, P>`, `run_policy<Op, Half>`, ...). The generator reads
that dispatch from the pinned upstream definition of every entry and renders the mirror that
calls the matching kernel of RjArith/Scalar/*.lean:

- the whole body (white space normalised, `//` comments dropped) must be one dispatch call of its
  file (`SHAPES`), after exactly the prologue that file and helper expect, with the entry's own
  parameters as arguments (the status word dropped and a `0` for a missing operand where the
  helper takes them so; `S_CMPK_*` forward to the 32-bit compare with the zero- or sign-extended
  immediate), else the generator fails;

- the entry set is every arithmetic entry of inventory/db/semantic_mapping.jsonl defined in one
  of those files, at the line found upstream;
- operand names, widths and order come from the entry's parameters in
  inventory/db/entry_points.jsonl;
- the NaN freedom of the FP result `d` is the inventory's per-mode `nan_freedom` (`loose`
  frees `d` in that mode; `none`, `unknown` and absent keep it exact), in the element format of
  its `nan_layout`; each mode's value must be in NAN_FREEDOM (mode 0 `loose`, modes 2 and 3 exact,
  no `per-call`) and the modes exactly 0, 1, 2, 3 and 7, else the generator fails;
- each `Upstream:` citation is the line range of the entry's definition (and of the entry it
  forwards to, for `S_CMPK_*`).

Usage: scalar_fp_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate in memory and compare with the committed file instead of writing it;
           print a unified diff and exit 1 when they differ
  --root   repository root (default: this repository)
Exit status: 0 written or identical, 1 different (--check), 2 usage or input errors (any
unreadable or malformed input).
"""
import argparse
import difflib
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'ScalarFp.lean')
SRC = 'emulation/rocjitsu/lib/arith/src/scalar/'
HEADER_CITE = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_scalar.h:17-23'
COMMON_CITE = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-24'
FILES = ['scalar_compare.cpp', 'scalar_fp.cpp', 'scalar_fma.cpp', 'scalar_round.cpp',
         'scalar_convert.cpp', 'pseudo_scalar.cpp']
KERNEL_MODULES = ['FpCompare', 'Fp', 'Fma', 'Round', 'Convert', 'Pseudo']

PREDICATES = {1: 'less', 2: 'equal', 3: 'lessEqual', 4: 'greater', 5: 'notEqual',
              6: 'greaterEqual', 7: 'ordered', 8: 'unordered', 9: 'notGreaterEqual',
              10: 'notLessGreater', 11: 'notGreater', 12: 'notLessEqual',
              13: 'notEqualUnordered', 14: 'notLess'}
PRED_TEXT = {1: '`a < b`', 2: '`a == b`', 3: '`a <= b`', 4: '`a > b`', 5: '`a != b` (ordered)',
             6: '`a >= b`', 7: 'ordered', 8: 'unordered', 9: '`!(a >= b)`',
             10: '`!(a <> b)`', 11: '`!(a > b)`', 12: '`!(a <= b)`', 13: '`!(a == b)`',
             14: '`!(a < b)`'}
INT_TEXT = {1: '`a < b`', 2: '`a == b`', 3: '`a <= b`', 4: '`a > b`', 5: '`a != b`', 6: '`a >= b`'}
ELEM = {'f32': '.f32', 'f16': '.f16', 'int': None}

# The `nan_freedom` values each mode may have (None: absent). `ScalarFp.fpOut` frees a fixed mode
# list, so there is no per-call freedom.
NAN_FREEDOM = {'0': ('loose',), '1': ('loose', 'unknown', 'none', None), '2': ('none', None),
               '3': ('none', None), '7': ('loose', 'unknown', 'none', None)}

# The entry bodies, white space normalised: per file and dispatch helper, (the statements before
# the call, whether the call passes the status word, the number of source operands the helper
# takes, `0` standing in for those the entry lacks, or None). The call's other arguments are the
# entry's parameters in order.
RESOLVE = 'flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT'
VALIDATE = 'if (int error = rocjitsu::arith::validate_semantics(flags)) { return error; }'
STRICT = f'{RESOLVE}); {VALIDATE}'
STRICT_STATUS = f'{RESOLVE}_WITH_FP_STATUS); {VALIDATE}'
NO_FP_STATUS = ('if (rocjitsu::arith::reports_fp_status(flags)) { '
                'return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; }')
HIGH = 'if (instruction_flags >> 32) { return RJ_ARITH_ERROR_INVALID_FLAGS; }'
SHAPES = {
    'scalar_compare.cpp': {'integer': (f'{STRICT} {HIGH}', True, None),
                           'bit': (f'{STRICT} {HIGH}', True, None),
                           'floating': (f'{STRICT_STATUS} {HIGH}', True, None),
                           'floating_gfx1250': ('', True, None)},
    'scalar_fp.cpp': {'run_policy': ('', True, None), 'run_gfx1250': ('', False, None)},
    'scalar_fma.cpp': {'run_policy': ('', True, 3), 'run_gfx1250': ('', False, 3)},
    'scalar_round.cpp': {'run': (f'{STRICT_STATUS} {HIGH}', True, None),
                         'run_gfx1150': ('', True, None), 'run_gfx1250': ('', True, None)},
    'scalar_convert.cpp': {'run_policy': ('', True, 2), 'run_gfx1150': ('', True, 2),
                           'run_gfx1250': ('', False, None)},
    'pseudo_scalar.cpp': {'run': (f'{STRICT} {NO_FP_STATUS} {HIGH}', False, None),
                          'run_gfx1250': ('', False, None)},
}
# S_CMPK_*: the 32-bit compare of `a` with the zero- or sign-extended 16-bit immediate.
CMPK_IMMEDIATE = ('uint32_t(immediate)',
                  'uint32_t(immediate) | ((immediate & 0x8000U) ? 0xffff0000U : 0)')
STATUS_NAMES = ('trapsts', 'excp_flag_user', 'fp_status')


def check_body(name, fname, text):
    """Fail unless the definition `text` of entry `name` in `fname` has one of the SHAPES."""
    t = re.sub(r'\s+', ' ', ' '.join(re.sub(r'//.*', '', x) for x in text.split('\n'))).strip()
    sig, _, body = t.replace('( ', '(').replace(' )', ')').partition('{')
    params = [re.findall(r'\w+', x)[-1] for x in sig[sig.index('(') + 1:sig.rindex(')')].split(',')]
    m = re.fullmatch(r'(?:(.*) )?return (\w+)(?:<[^<>]*>)?\((.*)\); \}', body.strip())
    if not m:
        raise Error(f'{name}: no dispatch call ending the body in {fname}: {body.strip()}')
    pre, fn, args = m.group(1) or '', m.group(2), m.group(3)
    if fname == 'scalar_compare.cpp' and re.fullmatch(r'rj_arith_s_cmp_\w+', fn):
        want = (STRICT, [', '.join(params[:-1] + [imm]) for imm in CMPK_IMMEDIATE])
    elif fn in SHAPES[fname]:
        prologue, status, sources = SHAPES[fname][fn]
        core = params[:-1] if params[-1] in STATUS_NAMES else params
        call = core + ['0'] * (sources - (len(core) - 3) if sources else 0)
        call += [params[-1]] if status and params[-1] in STATUS_NAMES else []
        want = (prologue, [', '.join(call)])
    else:
        raise Error(f'{name}: unknown dispatch {fn} in {fname}')
    if pre != want[0] or args not in want[1]:
        raise Error(f'{name}: unexpected body in {fname} (expected {want[0]!r} before '
                    f'`return {fn}<...>({" or ".join(want[1])})`): {body.strip()}')


def nan_freedom(name, modes):
    """Fail unless an entry's `modes` are exactly NAN_FREEDOM's, each value in its set."""
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        raise Error(f'{name}: inventory modes '
                    f'{sorted(modes) if isinstance(modes, dict) else modes!r}, expected '
                    f'{", ".join(sorted(NAN_FREEDOM))}')
    for m, allowed in NAN_FREEDOM.items():
        value = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or value not in allowed:
            raise Error(f'{name}: mode {m} nan_freedom {value!r}, expected one of '
                        f'{", ".join(str(a) for a in allowed)}')


class Error(Exception):
    pass


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------

def definitions(rj, fname):
    """{entry: (first line, last line, text)} of the `int rj_arith_*(` definitions of an upstream
    file: from the line naming the function to its closing brace in column 0."""
    path = os.path.join(rj, 'lib', 'arith', 'src', 'scalar', fname)
    try:
        lines = open(path).read().split('\n')
    except OSError as err:
        raise Error(f'cannot read {path}: {err}')
    out = {}
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and not lines[j].startswith('}'):
            j += 1
        if j == len(lines):
            raise Error(f'{path}:{i + 1}: no closing brace for {m.group(1)}')
        out[m.group(1)] = (i + 1, j + 1, '\n'.join(lines[i:j + 1]))
    return out


def load(root, rj):
    params = {}
    for line in open(os.path.join(root, 'inventory', 'db', 'entry_points.jsonl')):
        r = json.loads(line)
        params[r['entry']] = r['params']
    try:
        lock = json.load(open(os.path.join(root, 'inventory', 'upstream.lock.json')))
        sha = lock['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as err:
        raise Error(f'inventory/upstream.lock.json: {err}')
    defs = {}
    for fname in FILES:
        for entry, d in definitions(rj, fname).items():
            defs[entry] = (fname,) + d
    entries = []
    for line in open(os.path.join(root, 'inventory', 'db', 'semantic_mapping.jsonl')):
        r = json.loads(line)
        at = r['defined_at']  # every row has one
        if r['category'] != 'arithmetic' or not at.startswith(SRC):
            continue
        fname, lno = at[len(SRC):].split(':')
        if fname not in FILES:
            continue
        name = r['entry']
        if name not in defs or defs[name][0] != fname or defs[name][1] != int(lno):
            raise Error(f'{name}: the inventory defines it at {fname}:{lno}, upstream has '
                        f'{defs.get(name, ("?", "?"))[:2]}')
        if name not in params:
            raise Error(f'{name}: not in inventory/db/entry_points.jsonl')
        nan_freedom(name, r['modes'])
        check_body(name, fname, defs[name][3])
        entries.append(r)
    entries.sort(key=lambda r: (FILES.index(defs[r['entry']][0]), defs[r['entry']][1]))
    return entries, params, defs, sha


# ---------------------------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------------------------

def width(ctype):
    t = ctype.replace('const', '').replace('*', '').strip()
    return {'uint16_t': 16, 'uint32_t': 32, 'uint64_t': 64}[t]


def cite(sha, defs, entry):
    fname, a, b, _ = defs[entry]
    return f'Upstream: {SRC}{fname}:{a}-{b} @ {sha}'


def wrap_doc(text):
    """Wrap a docstring at 100 columns without breaking inside backtick spans."""
    protected = re.sub(r'`[^`]*`', lambda m: m.group(0).replace(' ', '\x00'), text)
    return [line.replace('\x00', ' ') for line in
            textwrap.wrap(protected, width=100, break_on_hyphens=False, break_long_words=False)]


def fill(first, items, close):
    rows = []
    cur = first
    for i, item in enumerate(items):
        piece = item + (', ' if i < len(items) - 1 else close)
        if len(cur) + len(piece.rstrip()) > 100:
            rows.append(cur.rstrip())
            cur = '    '
        cur += piece
    rows.append(cur)
    return rows


def wrap_call(prefix, args, indent='    '):
    """`prefix arg1 arg2 ...` wrapped at 100 columns."""
    rows = []
    cur = prefix
    for a in args:
        if len(cur) + 1 + len(a) > 100:
            rows.append(cur)
            cur = indent + a
        else:
            cur += ' ' + a
    rows.append(cur)
    return rows


def mnemonic(name):
    return '`' + name[len('rj_arith_'):].replace('_gfx1250', '').replace('_gfx1150', '').upper() + '`'


def suffix_text(name):
    if name.endswith('_gfx1250'):
        return ', gfx1250'
    if name.endswith('_gfx1150'):
        return ', gfx1150'
    return ''


class Ctx:
    """Per-entry rendering context."""

    def __init__(self, rec, params):
        self.rec = rec
        self.name = rec['entry']
        self.params = params

    def ptype(self, pname):
        for t, n, _ in self.params:
            if n == pname:
                return t
        raise Error(f'{self.name}: no parameter {pname}')

    def rd(self, pname):
        return f'(← f.word "{pname}" {width(self.ptype(pname))})'

    def status_name(self):
        names = [n for _, n, r in self.params
                 if r == 'status_out' or (n == 'fp_status' and r == 'scalar_out')]
        if len(names) != 1:
            raise Error(f'{self.name}: expected one status output, got {names}')
        return names[0]

    def free_modes(self):
        modes = []
        for m, v in sorted(self.rec['modes'].items(), key=lambda kv: int(kv[0])):
            if isinstance(v, dict) and v.get('nan_freedom') == 'loose':
                modes.append(int(m))
        return modes

    def d_format(self):
        for o in self.rec['operands']['outputs']:
            if o['name'] == 'd':
                fmt = o.get('nan_layout', {}).get('format')
                if fmt not in ELEM:
                    raise Error(f'{self.name}: d has nan_layout {o.get("nan_layout")}')
                return ELEM[fmt]
        raise Error(f'{self.name}: no output d')


# ---------------------------------------------------------------------------------------------
# Per-file dispatch
# ---------------------------------------------------------------------------------------------

def render_compare(c, body, defs, sha):
    """(doc text, body lines, extra citations) of a scalar_compare.cpp entry."""
    m = re.search(r'return integer<(true|false), (\d+)>\(', body)
    if m:
        signed, p = m.group(1) == 'true', int(m.group(2))
        w = width(c.ptype('a'))
        kind = ('signed' if signed else 'unsigned') + f' {w}-bit'
        doc = f'{mnemonic(c.name)}: SCC is the {kind} predicate {INT_TEXT[p]}.'
        lines = [f'  let scc ← FpCompare.integerEntry f.flags (← f.instructionFlags)',
                 f'    (FpCompare.integerScc {"true" if signed else "false"} .{PREDICATES[p]} '
                 f'{c.rd("a")} {c.rd("b")})',
                 '  return Scalar.out [.mask "scc" scc]']
        return doc, lines, []
    m = re.search(r'return bit<([01])>\(', body)
    if m:
        v = m.group(1) == '1'
        doc = (f'{mnemonic(c.name)}: SCC is whether bit `b mod {width(c.ptype("a"))}` of `a` is '
               f'{1 if v else 0}.')
        lines = [f'  let scc ← FpCompare.integerEntry f.flags (← f.instructionFlags)',
                 f'    (FpCompare.bitScc {"true" if v else "false"} {c.rd("a")} {c.rd("b")})',
                 '  return Scalar.out [.mask "scc" scc]']
        return doc, lines, []
    m = re.search(r'return (rj_arith_s_cmp_\w+)\(flags, instruction_flags, scc, a,\s*(.*?)\);',
                  body, re.S)
    if m:
        target = m.group(1)
        signext = '0xffff0000' in m.group(2)
        t = re.search(r'return integer<(true|false), (\d+)>\(', defs[target][3])
        if not t:
            raise Error(f'{c.name}: forward target {target} is not an integer compare')
        signed, p = t.group(1) == 'true', int(t.group(2))
        imm = 'Scalar.signedImmediate imm' if signext else 'imm.setWidth 32'
        ext = 'sign-extended' if signext else 'zero-extended'
        doc = (f'{mnemonic(c.name)}: `{target[len("rj_arith_"):]}` with the {ext} 16-bit '
               f'immediate as `b`.')
        lines = [f'  let imm ← f.word "immediate" 16',
                 f'  let scc ← FpCompare.integerEntry f.flags (← f.instructionFlags)',
                 f'    (FpCompare.integerScc {"true" if signed else "false"} .{PREDICATES[p]} '
                 f'{c.rd("a")} ({imm}))',
                 '  return Scalar.out [.mask "scc" scc]']
        return doc, lines, [target]
    m = re.search(r'return (floating|floating_gfx1250)<(16|32), (\d+)>\(', body)
    if m:
        k = 'FpCompare.floatingEntry' if m.group(1) == 'floating' else 'FpCompare.floatingGfx1250'
        half = m.group(2) == '16'
        p = int(m.group(3))
        st = c.status_name()
        fmt = 'FP16' if half else 'FP32'
        if m.group(1) == 'floating':
            doc = (f'{mnemonic(c.name)}: SCC is the {fmt} predicate {PRED_TEXT[p]}; Compatibility '
                   f'resolves to strict-with-FP-status, whose compare causes are ORed into '
                   f'`{st}`.')
        else:
            doc = (f'{mnemonic(c.name)}, gfx1250: SCC is the {fmt} predicate {PRED_TEXT[p]}; '
                   f'Compatibility resolves to loose without input flushing, strict modes are '
                   f'rejected, `{st}` is never written.')
        lines = [f'  let status ← f.word "{st}" 32']
        lines += wrap_call(f'  let r ← {k} {"true" if half else "false"} .{PREDICATES[p]} '
                           f'f.flags (← f.instructionFlags)', [c.rd('a'), c.rd('b'), 'status'])
        lines += [f'  return Scalar.out [.mask "scc" r.1, .status "{st}" r.2]']
        return doc, lines, []
    raise Error(f'{c.name}: unrecognized scalar_compare.cpp dispatch')

def d_output(c, var='d'):
    """The rendered output of the result word `d`: `ScalarFp.fpOut` for FP formats (free in the
    inventory's loose modes), an exact word for integer results."""
    fmt = c.d_format()
    if fmt is None:
        return f'.mask "d" {var}'
    modes = c.free_modes()
    return f'ScalarFp.fpOut f.flags {modes} {fmt} {var}'.replace('[', '[').replace(', ', ', ')


def status_lines(c):
    st = c.status_name()
    return st, [f'  let status ← f.word "{st}" 32']


def call_args(body, helper):
    """The argument list of the `return helper<...>(...)` dispatch call."""
    m = re.search(r'return ' + helper + r'<([^>]*)>\((.*?)\);', body, re.S)
    if not m:
        return None
    tparams = [t.strip().replace('rocjitsu::arith::', '') for t in m.group(1).split(',')]
    return tparams, [a.strip() for a in m.group(2).split(',')]


FP_OPS = {'Binary::Add': ('add', 'ADD'), 'Binary::Sub': ('sub', 'SUB'), 'Binary::Mul': ('mul', 'MUL'),
          'Binary::MinNum': ('minNum', 'MIN_NUM'), 'Binary::MaxNum': ('maxNum', 'MAX_NUM'),
          'Binary::Minimum': ('minimum', 'MINIMUM'), 'Binary::Maximum': ('maximum', 'MAXIMUM')}


def render_fp(c, body, defs, sha):
    t = call_args(body, 'run_policy')
    if t:
        tparams, _ = t
        op, opname = FP_OPS[tparams[0]]
        half = tparams[1] == 'true'
        gfx1150 = len(tparams) > 2 and tparams[2] == 'true'
        st, lines = status_lines(c)
        doc = (f'{mnemonic(c.name)}{suffix_text(c.name)}: `Fp.policyEntry .{op}` '
               f'(`run_policy<{opname}, {"FP16" if half else "FP32"}'
               f'{", Gfx1150" if gfx1150 else ""}>`); Compatibility ORs its causes into `{st}`.')
        lines += wrap_call(f'  let r ← Fp.policyEntry .{op} {b(half)} {b(gfx1150)} f.flags '
                           f'(← f.instructionFlags)', [c.rd('a'), c.rd('b'), 'status'])
        lines += [f'  return Scalar.out [{d_output(c, "r.1")}, .status "{st}" r.2]']
        return doc, lines, []
    t = call_args(body, 'run_gfx1250')
    if t:
        tparams, _ = t
        op, opname = FP_OPS[tparams[0]]
        half = tparams[1] == 'true'
        st, lines = status_lines(c)
        doc = (f'{mnemonic(c.name)}, gfx1250: `Fp.entryGfx1250 .{op}`; strict modes are rejected, '
               f'`{st}` is never written.')
        lines += wrap_call(f'  let d ← Fp.entryGfx1250 .{op} {b(half)} f.flags (← f.instructionFlags)',
                           [c.rd('a'), c.rd('b')])
        lines += [f'  return Scalar.out [{d_output(c)}, .status "{st}" status]']
        return doc, lines, []
    raise Error(f'{c.name}: unrecognized scalar_fp.cpp dispatch')


def fma_operand(c, arg):
    return '0' if arg == '0' else c.rd(arg)


def render_fma(c, body, defs, sha):
    t = call_args(body, 'run_policy') or call_args(body, 'run_gfx1250')
    if not t:
        raise Error(f'{c.name}: unrecognized scalar_fma.cpp dispatch')
    tparams, args = t
    half = tparams[0] == 'true'
    acc = tparams[1] == 'true'
    gfx1150 = len(tparams) > 2 and tparams[2] == 'true'
    gfx1250 = 'return run_gfx1250<' in body
    if args[:3] != ['flags', 'instruction_flags', 'd']:
        raise Error(f'{c.name}: unexpected scalar_fma.cpp arguments {args}')
    x, y, z = args[3:6]
    d = c.rd('d') if acc else '0'
    ops = [fma_operand(c, v) for v in (x, y, z)]
    shape = f'`{x} * {y} + {"d" if acc else z}`'
    if gfx1250:
        st, lines = status_lines(c)
        doc = (f'{mnemonic(c.name)}, gfx1250: `Fma.entryGfx1250` of {shape}; strict modes are '
               f'rejected, `{st}` is never written.')
        lines += wrap_call(f'  let d ← Fma.entryGfx1250 {b(half)} {b(acc)} f.flags (← f.instructionFlags)',
                           [d] + ops)
        lines += [f'  return Scalar.out [{d_output(c)}, .status "{st}" status]']
    else:
        st, lines = status_lines(c)
        doc = (f'{mnemonic(c.name)}{suffix_text(c.name)}: `Fma.policyEntry` of {shape}; '
               f'Compatibility ORs its causes into `{st}`.')
        lines += wrap_call(f'  let r ← Fma.policyEntry {b(half)} {b(acc)} {b(gfx1150)} f.flags '
                           f'(← f.instructionFlags)', [d] + ops + ['status'])
        lines += [f'  return Scalar.out [{d_output(c, "r.1")}, .status "{st}" r.2]']
    return doc, lines, []


ROUND_OPS = {'IntegralRound::Ceil': ('ceil', 'CEIL'), 'IntegralRound::Floor': ('floor', 'FLOOR'),
             'IntegralRound::Trunc': ('trunc', 'TRUNC'), 'IntegralRound::Nearest': ('nearest', 'RNDNE')}


def render_round(c, body, defs, sha):
    for helper, k, what in [('run', 'Round.entry', 'Compatibility resolves to strict-with-FP-status; '
                             'mode 3 ORs its causes into'),
                            ('run_gfx1250', 'Round.entryGfx1250', 'strict modes are rejected; never '
                             'writes'),
                            ('run_gfx1150', 'Round.entryGfx1150', 'Compatibility ORs its causes into')]:
        t = call_args(body, helper)
        if t:
            tparams, _ = t
            op, _ = ROUND_OPS[tparams[0]]
            half = tparams[1] == 'true'
            st, lines = status_lines(c)
            doc = f'{mnemonic(c.name)}{suffix_text(c.name)}: `{k} .{op}`; {what} `{st}`.'
            lines += wrap_call(f'  let r ← {k} .{op} {b(half)} f.flags (← f.instructionFlags)',
                               [c.rd('a'), 'status'])
            lines += [f'  return Scalar.out [{d_output(c, "r.1")}, .status "{st}" r.2]']
            return doc, lines, []
    raise Error(f'{c.name}: unrecognized scalar_round.cpp dispatch')


CONVERT_OPS = {'Convert::SignedToFloat': 'signedToFloat', 'Convert::UnsignedToFloat': 'unsignedToFloat',
               'Convert::FloatToSigned': 'floatToSigned', 'Convert::FloatToUnsigned': 'floatToUnsigned',
               'Convert::FloatToHalf': 'floatToHalf', 'Convert::HalfToFloat': 'halfToFloat',
               'Convert::HighHalfToFloat': 'highHalfToFloat', 'Convert::PackedHalfRtz': 'packedHalfRtz'}


def render_convert(c, body, defs, sha):
    for helper, k in [('run_policy', 'Convert.policyEntry'), ('run_gfx1250', 'Convert.entryGfx1250'),
                      ('run_gfx1150', 'Convert.entryGfx1150')]:
        t = call_args(body, helper)
        if not t:
            continue
        tparams, args = t
        op = CONVERT_OPS[tparams[0]]
        bop = c.rd('b') if 'b' in args else '0'
        st, lines = status_lines(c)
        if helper == 'run_gfx1250':
            doc = (f'{mnemonic(c.name)}, gfx1250: `{k} .{op}`; strict modes are rejected, `{st}` is '
                   f'never written.')
            lines += wrap_call(f'  let d ← {k} .{op} f.flags (← f.instructionFlags)', [c.rd('a'), bop])
            lines += [f'  return Scalar.out [{d_output(c)}, .status "{st}" status]']
        else:
            doc = (f'{mnemonic(c.name)}{suffix_text(c.name)}: `{k} .{op}`; Compatibility ORs its '
                   f'causes into `{st}`.')
            lines += wrap_call(f'  let r ← {k} .{op} f.flags (← f.instructionFlags)',
                               [c.rd('a'), bop, 'status'])
            lines += [f'  return Scalar.out [{d_output(c, "r.1")}, .status "{st}" r.2]']
        return doc, lines, []
    raise Error(f'{c.name}: unrecognized scalar_convert.cpp dispatch')


PSEUDO_OPS = {'Unary::Exp': 'exp', 'Unary::Log': 'log', 'Unary::Rcp': 'rcp', 'Unary::Rsq': 'rsq',
              'Unary::Sqrt': 'sqrt'}


def render_pseudo(c, body, defs, sha):
    for helper, k in [('run', 'Pseudo.entry'), ('run_gfx1250', 'Pseudo.entryGfx1250')]:
        t = call_args(body, helper)
        if not t:
            continue
        tparams, _ = t
        op = PSEUDO_OPS[tparams[0]]
        half = tparams[1] == 'true'
        st, lines = status_lines(c)
        doc = (f'{mnemonic(c.name)}{suffix_text(c.name)}: `{k} .{op}`; `{st}` is never written.')
        lines += wrap_call(f'  let d ← {k} .{op} {b(half)} f.flags (← f.instructionFlags)',
                           [c.rd('a')])
        lines += [f'  return Scalar.out [{d_output(c)}, .status "{st}" status]']
        return doc, lines, []
    raise Error(f'{c.name}: unrecognized pseudo_scalar.cpp dispatch')


def b(x):
    return 'true' if x else 'false'


RENDER = {'scalar_compare.cpp': render_compare, 'scalar_fp.cpp': render_fp,
          'scalar_fma.cpp': render_fma, 'scalar_round.cpp': render_round,
          'scalar_convert.cpp': render_convert, 'pseudo_scalar.cpp': render_pseudo}
MODULE_OF = dict(zip(FILES, KERNEL_MODULES))


def render(entries, params, defs, sha):
    lines = []
    w = lines.append
    w('-- SPDX-License-Identifier: MIT')
    for m in KERNEL_MODULES:
        if m in IMPORTED:
            w(f'import RjArith.Scalar.{m}')
    w('')
    w('/-!')
    w('# Scalar FP entry points (`rj_arith_scalar.h`)')
    w('')
    w('Mirrors of the SALU FP entry points of `src/scalar/scalar_compare.cpp` (with the integer and')
    w('bit-test SCC compares), `scalar_fp.cpp`, `scalar_fma.cpp`, `scalar_round.cpp`,')
    w('`scalar_convert.cpp` and `pseudo_scalar.cpp`, generated by `tools/gen/scalar_fp_mirrors.py`')
    w('from the upstream dispatch of each entry. Each mirror reads its operand words, runs its kernel')
    w('in `RjArith.Scalar` (which validates in upstream order and returns errors before any output),')
    w('and returns its outputs in C parameter order: exact integer words (`scc`), the FP result `d`')
    w('with the NaN freedom the inventory gives for the caller\'s mode (`ScalarFp.fpOut`), and the')
    w('status word (`.status`, the stored word after OR accumulation; unchanged where the entry')
    w('reports nothing).')
    w(f'Upstream contract: {HEADER_CITE} @ {sha}')
    w('-/')
    w('namespace RjArith.Api')
    w('open RjArith RjArith.Scalar')
    w('')
    w('namespace ScalarFp')
    w('')
    w('/-- The FP result word `d` of a scalar FP entry: elements of `fmt` (the low half of the word')
    w('for FP16 results), free (NaN bits only) when the caller\'s semantics mode is one of `free`,')
    w('the modes whose calls run the loose model (`nan_freedom` = `loose` in the inventory).')
    w(f'Upstream: {COMMON_CITE} @ {sha}')
    w('Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/')
    w('def fpOut (flags : BitVec 64) (free : List Nat) (fmt : ElemFormat) (d : BitVec 32) :')
    w('    Output 0 :=')
    w('  let isFree := free.contains (semanticsField flags)')
    w('  .word { name := "d", width := 32, fmt, rep := d, free := fun _ => isFree }')
    w('')
    w('end ScalarFp')
    w('')
    done = []
    for rec in entries:
        name = rec['entry']
        fname, a, b, body = defs[name]
        if MODULE_OF[fname] not in IMPORTED:
            continue
        c = Ctx(rec, params[name])
        doc, blines, extra = RENDER[fname](c, body, defs, sha)
        dl = wrap_doc(f'/-- {doc}') + [cite(sha, defs, name)] + [cite(sha, defs, x) for x in extra]
        dl[-1] += ' -/'
        w('\n'.join(dl))
        w(f'def {name} : Mirror := fun f => do')
        for x in blines:
            w(x)
        w('')
        done.append(name)
    w('namespace ScalarFp')
    w('')
    w('/-- The scalar FP registry: every translated entry point of `src/scalar/scalar_compare.cpp`,')
    w('`scalar_fp.cpp`, `scalar_fma.cpp`, `scalar_round.cpp`, `scalar_convert.cpp` and')
    w('`pseudo_scalar.cpp`.')
    w(f'Upstream: {HEADER_CITE} @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('\n'.join(fill('  mirrors% [', done, ']')))
    w('')
    w('end ScalarFp')
    w('')
    w('end RjArith.Api')
    return '\n'.join(lines) + '\n', done


IMPORTED = set(KERNEL_MODULES)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('rj', metavar='RJ_DIR', help='emulation/rocjitsu of the pinned rocm-systems checkout')
    ap.add_argument('--check', action='store_true', help='compare with the committed file')
    ap.add_argument('--root', default=ROOT, help='repository root')
    args = ap.parse_args(argv[1:])
    try:
        entries, params, defs, sha = load(args.root, args.rj)
        IMPORTED.intersection_update(
            {m for m in KERNEL_MODULES
             if os.path.exists(os.path.join(args.root, 'RjArith', 'Scalar', m + '.lean'))})
        text, done = render(entries, params, defs, sha)
    except Error as err:
        print(f'scalar_fp_mirrors: {err}', file=sys.stderr)
        return 2
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError) as err:
        print(f'scalar_fp_mirrors: malformed input: {type(err).__name__}: {err}', file=sys.stderr)
        return 2
    count = f'{len(done)} of {len(entries)} entries'
    path = os.path.join(args.root, OUT)
    if args.check:
        try:
            old = open(path).read()
        except OSError as err:
            print(f'scalar_fp_mirrors: {err}', file=sys.stderr)
            return 2
        if old == text:
            print(f'scalar_fp_mirrors: {OUT} is up to date ({count})')
            return 0
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                                   f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'scalar_fp_mirrors: {OUT} differs from the generated file', file=sys.stderr)
        return 1
    with open(path, 'w') as f:
        f.write(text)
    print(f'scalar_fp_mirrors: wrote {OUT} ({count})')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as err:  # fail closed: exit 1 only means that --check found a difference
        print(f'scalar_fp_mirrors: {type(err).__name__}: {err}', file=sys.stderr)
        sys.exit(2)
