#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/MathB.lean: the mirrors of the math-b entry points.

The 122 entry points of src/math/cdna_unary.cpp, cdna_half.cpp, rcp_iflag.cpp, bf16_gfx1250.cpp,
trig.cpp, half_trig.cpp, trig_preop.cpp, cdna_trig_preop.cpp and tanh_gfx1250.cpp each forward
to one kernel of RjArith/Amdgpu/Math/{Cdna,RcpIflag,Bf16,Trig,TrigPreop,Tanh}.lean behind one of
three mirror shapes (`unaryMirror`, `preopMirror`, and `halfTrigModeMirror` around
`unaryMirror`), so their mirrors and registry are generated from the entry names:

- the kernel and its arguments follow from the upstream file, the operation, the element format,
  the wave size and the architecture suffix of the name (`kernel` below);
- the status operand and the controls operand (`instruction_flags`, or the scalar `mode` of the
  gfx908 FP16 SIN/COS forms) come from the entry's parameters in inventory/db/entry_points.jsonl;
- NaN freedom of modes 1 and 7 is the inventory's `modes[m].nan_freedom`
  (inventory/db/semantic_mapping.jsonl): `loose` and `per-call` as such, `none`, `unknown` or
  absent exact; the values must be in each mode's allowed set (NAN_FREEDOM: mode 0 `loose`,
  modes 2 and 3 exact, mode 7 not `per-call`) and the modes exactly 0, 1, 2, 3 and 7, else the
  generator fails;
- each `Upstream:` citation is the line range of the entry's definition in the pinned upstream
  source, found by name; the legacy EXP/LOG encodings also cite the entry they forward to;
- docstrings name the decided gaps (inventory/db/gaps.jsonl, kind `libm-noncr`) of the entry;
- the entry set must equal the inventory's: every arithmetic entry of
  inventory/db/semantic_mapping.jsonl defined in one of those files, at the line found upstream.

The entry bodies are not parsed (the kernel comes from the entry name); each mirror cites its
definition, whose text tools/check_lean_citations.py pins.

Usage: math_b_mirrors.py RJ_DIR [--check] [--root REPO]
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

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'MathB.lean')
SRC = 'emulation/rocjitsu/lib/arith/src/math/'
FILES = ['cdna_unary.cpp', 'cdna_half.cpp', 'rcp_iflag.cpp', 'bf16_gfx1250.cpp', 'trig.cpp',
         'half_trig.cpp', 'trig_preop.cpp', 'cdna_trig_preop.cpp', 'tanh_gfx1250.cpp']
ARCH = {'': 'gfx11', 'gfx12': 'gfx12', 'gfx908': 'gfx908', 'gfx942': 'gfx942',
        'gfx950': 'gfx950', 'gfx1250': 'gfx1250'}
FREEDOM = {'loose': '.loose', 'per-call': '.perCall'}
# The `nan_freedom` values each mode may have (None: absent).
NAN_FREEDOM = {'0': ('loose',), '1': ('loose', 'per-call', 'none', 'unknown', None),
               '2': ('none', None), '3': ('none', None),
               '7': ('loose', 'none', 'unknown', None)}
NAME = re.compile(r'rj_arith_v_(?P<op>[a-z_]+?)_(?P<fmt>f16|f32|f64|bf16)_w(?P<wave>32|64)'
                  r'(?:_(?P<arch>gfx\w+))?$')


class Error(Exception):
    pass


def definitions(rj, fname):
    """{entry: (first line, last line)} of the `int rj_arith_*(` definitions of an upstream file:
    from the line naming the function to its closing brace in column 0."""
    path = os.path.join(rj, 'lib', 'arith', 'src', 'math', fname)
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
        out[m.group(1)] = (i + 1, j + 1)
    return out


def jsonl(path):
    try:
        return [json.loads(line) for line in open(path) if line.strip()]
    except (OSError, ValueError) as err:
        raise Error(f'cannot read {path}: {err}')


def load(root, rj):
    """The entries in upstream order, each with its file, line range, parameters, NaN freedom and
    decided gaps, and the pinned commit."""
    db = os.path.join(root, 'inventory', 'db')
    try:
        sha = json.load(open(os.path.join(root, 'inventory', 'upstream.lock.json')))
        sha = sha['rocm_systems']['commit'][:8]
    except (OSError, ValueError, KeyError) as err:
        raise Error(f'cannot read the pinned commit: {err}')
    ranges = {}
    for f in FILES:
        for name, r in definitions(rj, f).items():
            ranges[name] = (f, r)
    mapping = {}
    for row in jsonl(os.path.join(db, 'semantic_mapping.jsonl')):
        at = row.get('defined_at') or ''
        if row.get('category') == 'arithmetic' and any(f'src/math/{f}:' in at for f in FILES):
            mapping[row['entry']] = row
    missing = sorted(set(ranges) - set(mapping))
    extra = sorted(set(mapping) - set(ranges))
    if missing or extra:
        raise Error(f'inventory and upstream differ: missing {missing}, extra {extra}')
    for name, row in mapping.items():
        f, (first, _) = ranges[name]
        if row['defined_at'] != f'{SRC}{f}:{first}':
            raise Error(f'{name}: inventory defined_at {row["defined_at"]}, '
                        f'upstream {SRC}{f}:{first}')
    params = {row['entry']: row['params'] for row in jsonl(os.path.join(db, 'entry_points.jsonl'))
              if row['entry'] in mapping}
    gaps = {}
    for row in jsonl(os.path.join(db, 'gaps.jsonl')):
        if row.get('kind') == 'libm-noncr' and row.get('entry') in mapping:
            gaps.setdefault(row['entry'], []).append((row['gap'], row['function'], row['mode']))
    entries = []
    for f in FILES:
        for name in sorted((n for n in mapping if ranges[n][0] == f), key=lambda n: ranges[n][1]):
            if name not in params:
                raise Error(f'{name}: not in entry_points.jsonl')
            modes = nan_freedom(name, mapping[name]['modes'])
            entries.append(dict(name=name, file=f, range=ranges[name][1], params=params[name],
                                mode1=modes['1'], mode7=modes['7'],
                                gaps=sorted(gaps.get(name, []))))
    return entries, ranges, sha


def nan_freedom(name, modes):
    """{mode: nan_freedom} of an entry, each in its allowed set (NAN_FREEDOM)."""
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        raise Error(f'{name}: inventory modes '
                    f'{sorted(modes) if isinstance(modes, dict) else modes!r}, expected '
                    f'{", ".join(sorted(NAN_FREEDOM))}')
    out = {}
    for m, allowed in NAN_FREEDOM.items():
        value = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or value not in allowed:
            raise Error(f'{name}: mode {m} nan_freedom {value!r}, expected one of '
                        f'{", ".join(str(a) for a in allowed)}')
        out[m] = value
    return out


def kernel(e):
    """(shape, element format, Lean kernel call, short description) of an entry."""
    m = NAME.match(e['name'])
    if not m:
        raise Error(f'{e["name"]}: unexpected name')
    op, fmt, wave, arch = m.group('op'), m.group('fmt'), m.group('wave'), m.group('arch') or ''
    w64 = 'Wave64' if wave == '64' else ''
    f = e['file']
    args = 'flags inst exec d a'
    if f in ('cdna_unary.cpp', 'cdna_half.cpp'):
        base = op.replace('_legacy', '')
        cop = {'sin': '(.trig false)', 'cos': '(.trig true)'}.get(base, f'(.unary .{base})')
        k = ('cdnaEntry' if f == 'cdna_unary.cpp' else 'cdnaHalfEntry') + w64
        call = f'{k} .{arch} {cop}'
        return 'unary', fmt, f'{call} {args}', call
    if f == 'rcp_iflag.cpp':
        target = {'': '(.rdna true)', 'gfx12': '(.rdna false)'}.get(arch, f'.{arch}')
        call = f'rcpIflagEntry{w64} {target}'
        return 'unary', fmt, f'{call} {args}', call
    if f in ('trig.cpp', 'half_trig.cpp'):
        cos = 'true' if op == 'cos' else 'false'
        if arch == 'gfx908':
            call = f'halfTrigEntryGfx908{w64} {cos}'
            return 'mode', fmt, f'{call} {args}', call
        k = ('trigEntry' if f == 'trig.cpp' else 'halfTrigEntry') + w64
        call = f'{k} {cos} {"true" if arch == "" else "false"}'
        return 'unary', fmt, f'{call} {args}', call
    if f == 'tanh_gfx1250.cpp':
        call = f'tanhRun {"true" if fmt == "f16" else "false"}'
        return 'unary', fmt, f'{call} flags exec inst d a', call
    if f == 'bf16_gfx1250.cpp':
        call = f'bf16Run .{op}'
        return 'unary', fmt, f'{call} flags exec inst d a', call
    if f == 'trig_preop.cpp':
        rdna3, gfx950 = ('true' if c else 'false' for c in (arch == '', arch == 'gfx950'))
        call = f'rdnaPreopEntry {rdna3} {gfx950}'
        return 'preop', fmt, f'{call} flags inst exec d aHigh b', call
    if f == 'cdna_trig_preop.cpp':
        call = f'cdnaPreop {"true" if arch == "gfx1250" else "false"}'
        return 'preop', fmt, f'{call} flags exec inst d aHigh b', call
    raise Error(f'{e["name"]}: no kernel for {f}')


def status_param(e):
    names = [p[1] for p in e['params'] if p[2] in ('status_out', 'scalar_out')]
    if len(names) != 1:
        raise Error(f'{e["name"]}: expected one status operand, found {names}')
    return names[0]


def controls_param(e):
    roles = {p[1]: p[2] for p in e['params']}
    if roles.get('instruction_flags') == 'instruction_flags':
        return 'instruction_flags'
    if roles.get('mode') == 'scalar_in':
        return 'mode'
    raise Error(f'{e["name"]}: no controls operand')


def gap_note(e):
    by = {}
    for gap, function, mode in e['gaps']:
        by.setdefault((gap, function), []).append(mode)
    notes = []
    for (gap, function), modes in sorted(by.items()):
        ms = sorted(set(modes))
        word = 'mode' if len(ms) == 1 else 'modes'
        notes.append(f'{gap} (`{function}`) in {word} {", ".join(str(x) for x in ms)}')
    return '; ' + '; '.join(notes) if notes else ''


def wrap(text, first, rest, width=100):
    """Wrap words to `width` columns: the first line after `first`, the others after `rest`."""
    lines, cur = [], first
    for word in text.split(' '):
        if cur.strip() and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = rest + word
        else:
            cur = cur + (' ' if cur.strip() and not cur.endswith(' ') else '') + word
    lines.append(cur)
    return lines


def render(entries, ranges, sha):
    out = []
    w = out.append
    w('-- SPDX-License-Identifier: MIT')
    w('-- Generated by tools/gen/math_b_mirrors.py; do not edit.')
    w('import RjArith.Api.MathBMirror')
    w('import RjArith.Amdgpu.Math.Cdna')
    w('import RjArith.Amdgpu.Math.RcpIflag')
    w('')
    w('/-!')
    w('# CDNA math, RCP_IFLAG, BF16 math, SIN/COS, TRIG_PREOP and TANH mirrors')
    w('')
    w('Entry-point mirrors of `src/math/cdna_unary.cpp`, `cdna_half.cpp`, `rcp_iflag.cpp`,')
    w('`bf16_gfx1250.cpp`, `trig.cpp`, `half_trig.cpp`, `trig_preop.cpp`, '
      '`cdna_trig_preop.cpp` and')
    w('`tanh_gfx1250.cpp` (declared in `rj_arith_math.h`). The kernels are in')
    w('`RjArith.Amdgpu.Math` (`Cdna`, `RcpIflag`, `Bf16`, `Trig`, `TrigPreop`, `Tanh`); the mirror')
    w('shapes are `unaryMirror` (FP32, FP16 and BF16), `preopMirror` (FP64 in two VGPRs) and')
    w('`halfTrigModeMirror` (gfx908 FP16 SIN/COS, whose controls are the scalar `mode`).')
    w('')
    w('NaN freedom follows docs/SPEC.md §3 and the inventory: mode 0 is loose; modes 1 and 7 are')
    w('NaN-free where the inventory says `loose`, mode 1 per call where it says `per-call`; every')
    w('other mode is bit-exact. Gaps: G1 (`tanhf`, `RjArith.Amdgpu.Math.tanhBits`) and G3')
    w('(`exp2f`/`log2f` of the inherited loose FP32/FP16 EXP and LOG) give `notTranslated`.')
    w('-/')
    w('namespace RjArith.Api')
    w('open RjArith RjArith.Amdgpu')
    w('open RjArith.Amdgpu.Math (unaryMirror preopMirror halfTrigModeMirror)')
    w('')
    for e in entries:
        shape, fmt, call, short = kernel(e)
        m = NAME.match(e['name'])
        mnem = f'V_{m.group("op").upper()}_{m.group("fmt").upper()}'
        arch = ARCH[m.group('arch') or ''] if m.group('arch') in ARCH or not m.group('arch') else \
            m.group('arch')
        wave = m.group('wave')
        status = status_param(e)
        if (shape == 'mode') != (controls_param(e) == 'mode'):
            raise Error(f'{e["name"]}: controls operand does not match the shape {shape}')
        rule = f'⟨{FREEDOM.get(e["mode1"], ".exact")}, {FREEDOM.get(e["mode7"], ".exact")}⟩'
        doc = f'`{mnem}`, {arch}, Wave{wave}: `{short}`{gap_note(e)}.'
        cites = [(e['file'], e['range'])]
        if '_legacy_' in e['name']:
            fwd = e['name'].replace('_legacy', '')
            cites.append(ranges[fwd])
        lines = wrap(doc, '/-- ', '')
        for f, (a, b) in cites:
            lines.append(f'Upstream: {SRC}{f}:{a}-{b} @ {sha}')
        lines[-1] += ' -/'
        out.extend(lines)
        w(f'def {e["name"]} : Mirror :=')
        if shape == 'unary':
            w(f'  unaryMirror .{fmt} "{status}" {rule} fun flags inst exec d a =>')
        elif shape == 'mode':
            w(f'  halfTrigModeMirror <| unaryMirror .{fmt} "{status}" {rule} '
              'fun flags inst exec d a =>')
        else:
            w(f'  preopMirror (n := {wave}) "{status}" {rule} fun flags inst exec d aHigh b =>')
        w(f'    Math.{call}')
        w('')
    w('namespace MathB')
    w('')
    w('/-- The math-b registry: every entry point of `src/math/cdna_unary.cpp`, `cdna_half.cpp`,')
    w('`rcp_iflag.cpp`, `bf16_gfx1250.cpp`, `trig.cpp`, `half_trig.cpp`, `trig_preop.cpp`,')
    w('`cdna_trig_preop.cpp` and `tanh_gfx1250.cpp`.')
    spans = {}
    for e in entries:
        a, b = e['range']
        lo, hi = spans.get(e['file'], (a, b))
        spans[e['file']] = (min(lo, a), max(hi, b))
    cites = [f'Upstream: {SRC}{f}:{spans[f][0]}-{spans[f][1]} @ {sha}' for f in FILES if f in spans]
    cites[-1] += ' -/'
    out.extend(cites)
    w('def registry : List (String × Mirror) :=')
    names = [e['name'] for e in entries]
    w(f'  mirrors% [{names[0]},')
    for n in names[1:-1]:
        w(f'    {n},')
    w(f'    {names[-1]}]')
    w('')
    w('end MathB')
    w('')
    w('end RjArith.Api')
    return '\n'.join(out) + '\n'


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('rj', metavar='RJ_DIR',
                    help='emulation/rocjitsu of the pinned rocm-systems checkout')
    ap.add_argument('--check', action='store_true', help='compare with the committed file')
    ap.add_argument('--root', default=ROOT, help='repository root')
    args = ap.parse_args(argv[1:])
    try:
        entries, ranges, sha = load(args.root, args.rj)
        text = render(entries, ranges, sha)
    except Error as err:
        print(f'math_b_mirrors: {err}', file=sys.stderr)
        return 2
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as err:
        print(f'math_b_mirrors: malformed input: {type(err).__name__}: {err}', file=sys.stderr)
        return 2
    path = os.path.join(args.root, OUT)
    if args.check:
        try:
            old = open(path).read()
        except OSError as err:
            print(f'math_b_mirrors: {err}', file=sys.stderr)
            return 2
        if old == text:
            print(f'math_b_mirrors: {OUT} is up to date ({len(entries)} entries)')
            return 0
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                                   f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'math_b_mirrors: {OUT} differs from the generated file', file=sys.stderr)
        return 1
    with open(path, 'w') as f:
        f.write(text)
    print(f'math_b_mirrors: wrote {OUT} ({len(entries)} entries)')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as err:  # fail closed: exit 1 only means that --check found a difference
        print(f'math_b_mirrors: {type(err).__name__}: {err}', file=sys.stderr)
        sys.exit(2)
