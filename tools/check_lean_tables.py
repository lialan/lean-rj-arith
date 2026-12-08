#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check that lookup tables copied into the Lean sources equal the pinned upstream tables.

docs/SPEC.md section 5, requirement 3: a lookup table of the core library is allowed only when
copied verbatim from upstream, with a check that regenerates or hashes it from the pinned source.
Each entry of TABLES names a Lean definition (file, `def` name) whose value is one literal list
(`#v[...]` or `[...]`) of integers, and the upstream C array (file relative to RJ_DIR, array name)
it copies; the integer literals of both, in order, must be equal. Multi-dimensional C arrays and
arrays of structures are flattened in source order (the Lean copy is one flat list), C comments
are ignored, a minus sign directly after `[`, `{`, `(` or `,` belongs to its literal, and an
initializer written as an expression (`65462U | (1925U << 16)`) is copied as the same
expression, so its literals compare in order. A name with no C array is a scalar initializer
(`NAME = ...;`), whose literals are the table in order (`c1 = upper ? 12102221u : 12102203u`
is the two-element table `{upper, lower}`). A C name `name[k]` selects row `k` of a
multi-dimensional array (its k-th top-level brace group), so a Lean definition can copy one row.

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

INT = re.compile(r'(?:(?:\A|[\[{,(])\s*(-)\s*)?(0[xX][0-9a-fA-F]+|[0-9]+)')


def ints(text):
    return [-int(t, 0) if neg else int(t, 0) for neg, t in INT.findall(text)]


def lean_table(path, name):
    text = open(path).read()
    m = re.search(r'^def ' + re.escape(name) + r'\b[^\n]*:=\s*(#v)?\[', text, re.M)
    if not m:
        raise ValueError(f'{path}: no literal list for def {name}')
    end = text.index(']', m.end())
    return ints(text[m.end():end])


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


def c_table(path, name):
    text = open(path).read()
    row = re.fullmatch(r'(\w+)\[(\d+)\]', name)
    name, k = (row.group(1), int(row.group(2))) if row else (name, None)
    m = re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'\s*(\[[^\]]*\]\s*)+=\s*\{', text)
    if not m:
        m = re.search(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'\s*=(?!=)\s*([^;{]*);', text)
        if not m:
            raise ValueError(f'{path}: no array {name}')
        return ints(re.sub(r'(?<=[0-9a-fA-F])[uUlL]+\b', '', m.group(1)))
    depth, end = 1, m.end()
    while depth:
        if end == len(text):
            raise ValueError(f'{path}: unterminated array {name}')
        depth += {'{': 1, '}': -1}.get(text[end], 0)
        end += 1
    body = re.sub(r'/\*.*?\*/', '', re.sub(r'//[^\n]*', '', text[m.end():end - 1]), flags=re.S)
    if k is not None:
        rows = c_rows(body)
        if k >= len(rows):
            raise ValueError(f'{path}: {name} has {len(rows)} rows')
        body = rows[k]
    return ints(re.sub(r'(?<=[0-9a-fA-F])[uUlL]+\b', '', body))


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
