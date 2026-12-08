#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M1: enumerate rj-arith public declarations from the family headers.

Writes one JSON object per declaration (JSONL) with its signature, location,
naming decomposition, operand roles and the contract comment above it.

Usage: discover_api.py ARITH_DIR OUT_JSONL
  ARITH_DIR is emulation/rocjitsu/lib/arith.
"""
import json
import pathlib
import re
import sys

DECL = re.compile(r'^(int|uint64_t|uint32_t|void|bool)\s+(rj_arith_\w+)\s*\(([^;{]*?)\)\s*;',
                  re.S | re.M)
WAVE = re.compile(r'_w(32|64)(?=_|$)')
ARCH = re.compile(r'_(gfx[0-9a-z]+)$')
STATUS_NAMES = {'trapsts', 'excp_flag_user'}


def strip_comments_keep_lines(text):
    return re.sub(r'//[^\n]*', lambda m: ' ' * len(m.group(0)), text)


def contract_comment(lines, decl_line):
    """The comment block governing a declaration: walk up past blank lines, sibling
    declarations (grouped w32/w64 forms, however many) and constants to the nearest // block.
    A preprocessor line, a closing brace, namespace or extern ends the walk (no contract)."""
    i = decl_line - 2
    while i >= 0:
        s = lines[i].strip()
        if s.startswith('//'):
            break
        if s.startswith(('#', '}', 'namespace', 'extern')):
            return ''
        i -= 1
    out = []
    while i >= 0 and lines[i].strip().startswith('//'):
        out.append(lines[i].strip()[2:].strip())
        i -= 1
    return ' '.join(reversed(out))


def role(ctype, name):
    t = ' '.join(ctype.split())
    if name in STATUS_NAMES:
        return 'status_out'
    if t.startswith('const uint32_t *const *'):
        return 'vgpr_in'
    if t.startswith('uint32_t *const *'):
        return 'vgpr_out'
    if t.endswith('*'):
        return 'scalar_out'
    if name in ('flags', 'cpu_flags', 'detected_flags'):
        return 'flags'
    if name == 'instruction_flags':
        return 'instruction_flags'
    if name == 'exec_mask':
        return 'exec'
    return 'scalar_in'


def split_param(p):
    p = ' '.join(p.split())
    m = re.match(r'(.*?)([A-Za-z_]\w*)$', p)
    return (m.group(1).strip(), m.group(2)) if m else (p, '')


def main():
    arith, out = pathlib.Path(sys.argv[1]), sys.argv[2]
    rows = []
    for header in sorted((arith / 'include/rj_arith/detail').glob('*.h')):
        text = header.read_text()
        lines = text.splitlines()
        for m in DECL.finditer(strip_comments_keep_lines(text)):
            line = text.count('\n', 0, m.start()) + 1
            params = [split_param(p) for p in m.group(3).split(',') if p.strip()]
            name = m.group(2)
            wave = WAVE.search(name)
            arch = ARCH.search(name)
            mnemonic = ARCH.sub('', WAVE.sub('', name[len('rj_arith_'):]))
            flags_first = bool(params) and params[0] == ('uint64_t', 'flags')
            rows.append({
                'entry': name,
                'header': header.name,
                'declared_at': f'emulation/rocjitsu/lib/arith/include/rj_arith/detail/{header.name}:{line}',
                'family': header.stem.replace('rj_arith_', ''),
                'ret': m.group(1),
                'params': [[t, n, role(t, n)] for t, n in params],
                'category': 'arithmetic' if flags_first and m.group(1) == 'int' else 'utility',
                'wave': int(wave.group(1)) if wave else None,
                'arch_suffix': arch.group(1) if arch else None,
                'mnemonic': mnemonic,
                'has_exec': any(n == 'exec_mask' for _, n in params),
                'status_outputs': [n for _, n in params if n in STATUS_NAMES],
                'contract': contract_comment(lines, line),
            })
    lock = json.load(open(pathlib.Path(out).parent.parent / 'upstream.lock.json'))
    commit = lock['rocm_systems']['commit']
    for r in rows:
        r['upstream_commit'] = commit
    with open(out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    cats = {}
    for r in rows:
        cats[r['category']] = cats.get(r['category'], 0) + 1
    print(f'{len(rows)} declarations, {len({r["entry"] for r in rows})} unique; {cats}')


if __name__ == '__main__':
    main()
