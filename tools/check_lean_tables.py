#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check that lookup tables copied into the Lean sources equal the pinned upstream tables.

docs/SPEC.md section 5, requirement 3: a lookup table of the core library is allowed only when
copied verbatim from upstream, with a check that regenerates or hashes it from the pinned source.
Each entry of TABLES names a Lean definition (file, `def` name) whose value is one literal list
(`#v[...]` or `[...]`) of integers, and the upstream C array (file relative to RJ_DIR, array name)
it copies; the values of both, in order, must be equal. Comments are dropped first (C `//` and
`/* */`, Lean `--` and nested `/- -/`). Each element is evaluated (`evaluate`): integer literals
(decimal or hex; C `U`/`L` suffixes), unary `-`/`+`, `*`, `+`, `-`, shifts, `&`, `^`, `|` and
parentheses, with each language's precedence (Lean `<<<`/`>>>` bind tighter than `+` and `*`, C
`<<`/`>>` looser) and operators (Lean `|||`, `&&&`, `^^^`, `<<<`, `>>>`); anything else is an
error. So `65462U | (1925U << 16)` must be copied as an expression of the same value
(`65462 ||| (1925 <<< 16)`), and changing an operator or a literal is caught. Multi-dimensional C
arrays and arrays of structures are flattened in source order (the Lean copy is one flat list); a
C name `name[k]` selects row `k` of a multi-dimensional array (its k-th top-level brace group), so
a Lean definition can copy one row. A name with no C array is a scalar initializer
(`NAME = ...;`): its value, or for a conditional `c ? x : y` the values of both arms in order
(`c1 = upper ? 12102221u : 12102203u` is the two-element table `{upper, lower}`).

Usage: check_lean_tables.py RJ_DIR [--root REPO]
  RJ_DIR  emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  REPO    repository root (default: this repository)
Exit status 1 lists every mismatch.
"""
import os
import re
import sys

MATH = 'lib/arith/src/math/'
MATH_TABLES = 'RjArith/Amdgpu/Math/Tables.lean'
TABLES = [
    ('RjArith/Lane/ScreenPartition.lean', 'screenPartitionTable',
     'lib/arith/src/register/screen_partition.cpp', 'screen_partition_table'),
    (MATH_TABLES, 'expCoefficients', MATH + 'exp_model.h', 'coefficients'),
    (MATH_TABLES, 'logCoefficients', MATH + 'log_model.h', 'coefficients'),
    (MATH_TABLES, 'rcpCoefficients', MATH + 'rcp_model.h', 'rcp_coefficients'),
    (MATH_TABLES, 'rcpCorrectionOffsets', MATH + 'rcp_model.h', 'kAmdgpuRcpCorrectionOffsets'),
    (MATH_TABLES, 'rcpCorrections', MATH + 'rcp_model.h', 'kAmdgpuRcpCorrections'),
    (MATH_TABLES, 'rsqCoefficients', MATH + 'rsq_model.h', 'coefficients'),
    (MATH_TABLES, 'rsqCorrectionOffsets', MATH + 'rsq_model.h', 'kAmdgpuRsqCorrectionOffsets'),
    (MATH_TABLES, 'rsqCorrections', MATH + 'rsq_model.h', 'kAmdgpuRsqCorrections'),
    (MATH_TABLES, 'sqrtCoefficients', MATH + 'sqrt_model.h', 'coefficients'),
    (MATH_TABLES, 'sqrtCorrections', MATH + 'sqrt_model.h', 'corrections'),
    (MATH_TABLES, 'logNearOneNegativeC1', MATH + 'log_model.h', 'c1'),
    (MATH_TABLES, 'logNearOneNegativeC2', MATH + 'log_model.h', 'c2'),
    (MATH_TABLES, 'logNearOneNegativeC3', MATH + 'log_model.h', 'c3'),
    (MATH_TABLES, 'logNearOnePositiveConstants', MATH + 'log_model.h', 'constants'),
    (MATH_TABLES, 'logNearOnePositiveLinears', MATH + 'log_model.h', 'linears'),
    (MATH_TABLES, 'logNearOnePositiveQuadratics', MATH + 'log_model.h', 'quadratics'),
    (MATH_TABLES, 'logNearOnePositiveCubics', MATH + 'log_model.h', 'cubics'),
    ('RjArith/Amdgpu/Math/Trig.lean', 'trigCoefficients', MATH + 'trig_coefficients.h',
     'coefficients'),
    ('RjArith/Amdgpu/Math/TrigPreop.lean', 'twoOverPiChunks', MATH + 'trig_preop.cpp', 'chunks'),
    ('RjArith/Amdgpu/Math/TrigPreop.lean', 'twoOverPiChunks', MATH + 'cdna_trig_preop.cpp',
     'chunks'),
] + [
    ('RjArith/Amdgpu/Fp/Fp64Trans.lean', f'{op}C{k}', f'{MATH}{op}_model.h', f'{array}[{k}]')
    for op, array in (('rcp', 'rcp_coefficients'), ('rsq', 'coefficients'),
                      ('sqrt', 'coefficients'))
    for k in range(3)
]

# Binary operators: language token -> (operation, binding power); higher binds tighter.
LEAN_OPS = {'|||': ('|', 55), '^^^': ('^', 58), '&&&': ('&', 60), '+': ('+', 65), '-': ('-', 65),
            '*': ('*', 70), '<<<': ('<<', 75), '>>>': ('>>', 75)}
C_OPS = {'|': ('|', 1), '^': ('^', 2), '&': ('&', 3), '<<': ('<<', 4), '>>': ('>>', 4),
         '+': ('+', 5), '-': ('-', 5), '*': ('*', 6)}
# Prefix `-`: Lean's `prefix:75` takes a level-75 term, so `-a >>> b` is `-(a >>> b)`; C's binds
# tighter than every binary operator.
LEAN_UNARY, C_UNARY = 74, 7
APPLY = {'|': lambda x, y: x | y, '^': lambda x, y: x ^ y, '&': lambda x, y: x & y,
         '<<': lambda x, y: x << y, '>>': lambda x, y: x >> y, '+': lambda x, y: x + y,
         '-': lambda x, y: x - y, '*': lambda x, y: x * y}
TOKEN = re.compile(r'\s*(?:(0[xX][0-9a-fA-F]+|[0-9]+)([uUlL]*)(?![\w])|(\|\|\||&&&|\^\^\^|<<<|>>>|'
                   r'<<|>>|[-+*|&^()]))')


def tokens(expr, lean):
    out, i, expr = [], 0, expr.rstrip()
    while i < len(expr):
        m = TOKEN.match(expr, i)
        if not m or (m.group(2) and lean):
            raise ValueError(f'cannot evaluate {expr.strip()!r} at {expr[i:].strip()[:20]!r}')
        out.append(('int', int(m.group(1), 0)) if m.group(1) else ('op', m.group(3)))
        i = m.end()
    return out


def evaluate(expr, lean):
    """The value of one Lean (`lean`) or C integer expression."""
    toks = tokens(expr, lean)
    ops, unary = (LEAN_OPS, LEAN_UNARY) if lean else (C_OPS, C_UNARY)
    pos = 0

    def parse(min_bp):
        nonlocal pos
        if pos == len(toks):
            raise ValueError(f'cannot evaluate {expr.strip()!r}: incomplete')
        kind, tok = toks[pos]
        pos += 1
        if kind == 'int':
            left = tok
        elif tok in ('-', '+'):
            left = parse(unary)
            left = -left if tok == '-' else left
        elif tok == '(':
            left = parse(0)
            if pos == len(toks) or toks[pos] != ('op', ')'):
                raise ValueError(f'cannot evaluate {expr.strip()!r}: unbalanced parentheses')
            pos += 1
        else:
            raise ValueError(f'cannot evaluate {expr.strip()!r}: unexpected {tok!r}')
        while pos < len(toks) and toks[pos][0] == 'op' and toks[pos][1] in ops:
            op, bp = ops[toks[pos][1]]
            if bp <= min_bp:
                break
            pos += 1
            left = APPLY[op](left, parse(bp))
        return left

    value = parse(0)
    if pos != len(toks):
        raise ValueError(f'cannot evaluate {expr.strip()!r}: unexpected {toks[pos][1]!r}')
    return value


def split_top(text, sep):
    """Pieces of text at `sep` outside parentheses."""
    pieces, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += {'(': 1, ')': -1}.get(ch, 0)
        if ch == sep and depth == 0:
            pieces.append(text[start:i])
            start = i + 1
    return pieces + [text[start:]]


def values(text, lean):
    """The values of a comma-separated list (empty pieces, e.g. a trailing comma, skipped)."""
    return [evaluate(x, lean) for x in split_top(text, ',') if x.strip()]


def strip_c_comments(text):
    return re.sub(r'/\*.*?\*/', ' ', re.sub(r'//[^\n]*', '', text), flags=re.S)


def strip_lean_comments(text):
    out, i, depth = [], 0, 0
    while i < len(text):
        if text.startswith('/-', i):
            depth, i = depth + 1, i + 2
        elif depth and text.startswith('-/', i):
            depth, i = depth - 1, i + 2
        elif depth:
            i += 1
        elif text.startswith('--', i):
            j = text.find('\n', i)
            i = len(text) if j < 0 else j
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def lean_table(path, name):
    text = strip_lean_comments(open(path).read())
    m = re.search(r'^def ' + re.escape(name) + r'\b[^\n]*:=\s*(#v)?\[', text, re.M)
    if not m:
        raise ValueError(f'{path}: no literal list for def {name}')
    end = text.index(']', m.end())
    return values(text[m.end():end], lean=True)


def c_rows(text):
    """The top-level brace groups of an array body."""
    rows, depth, first = [], 0, None
    for i, ch in enumerate(text):
        if ch == '{':
            depth += 1
            if depth == 1:
                first = i + 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                rows.append(text[first:i])
    return rows


def c_scalar(expr):
    """The table of a scalar initializer: its value, or both arms of a conditional in order."""
    cond = split_top(expr, '?')
    if len(cond) == 1:
        return [evaluate(expr, lean=False)]
    arms = split_top('?'.join(cond[1:]), ':')
    if len(arms) < 2:
        raise ValueError(f'cannot evaluate {expr.strip()!r}: conditional without `:`')
    return c_scalar(arms[0]) + c_scalar(':'.join(arms[1:]))


def c_table(path, name):
    text = strip_c_comments(open(path).read())
    row = re.fullmatch(r'(\w+)\[(\d+)\]', name)
    name, k = (row.group(1), int(row.group(2))) if row else (name, None)
    m = re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'\s*(\[[^\]]*\]\s*)+=\s*\{', text)
    if not m:
        m = re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'\s*=(?!=)\s*([^;{]*);', text)
        if not m or k is not None:
            raise ValueError(f'{path}: no array {name}')
        return c_scalar(m.group(1))
    depth, end = 1, m.end()
    while depth:
        if end == len(text):
            raise ValueError(f'{path}: unterminated array {name}')
        depth += {'{': 1, '}': -1}.get(text[end], 0)
        end += 1
    body = text[m.end():end - 1]
    if k is not None:
        rows = c_rows(body)
        if k >= len(rows):
            raise ValueError(f'{path}: {name} has {len(rows)} rows')
        body = rows[k]
    return values(re.sub(r'[{}]', ',', body), lean=False)


def main(argv):
    if len(argv) not in (2, 4) or (len(argv) == 4 and argv[2] != '--root'):
        print(__doc__, file=sys.stderr)
        return 2
    rj = argv[1]
    root = argv[3] if len(argv) == 4 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    failures = []
    for lean_file, lean_name, c_file, c_name in TABLES:
        try:
            lean = lean_table(os.path.join(root, lean_file), lean_name)
            ref = c_table(os.path.join(rj, c_file), c_name)
        except (OSError, ValueError) as e:
            failures.append(str(e))
            continue
        if lean != ref:
            diff = next((i for i, (x, y) in enumerate(zip(lean, ref)) if x != y), min(len(lean), len(ref)))
            failures.append(f'{lean_file}:{lean_name} differs from {c_file}:{c_name} '
                            f'(lengths {len(lean)}/{len(ref)}, first difference at index {diff})')
    for f in failures:
        print(f'check_lean_tables: {f}', file=sys.stderr)
    print(f'check_lean_tables: {len(TABLES)} tables, {len(failures)} failures')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
