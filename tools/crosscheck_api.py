#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M2 (clang AST) and M3 (archive symbols) against M1.

Writes inventory/db/discrepancies/M2M3.jsonl. Explanations for known
differences live in inventory/db/discrepancies/M2M3.explanations.json, keyed
"<method>:<entry>", so that regeneration keeps them.

Usage: crosscheck_api.py RJ_DIR BUILD_DIR CLANG ENTRY_POINTS_JSONL DISCREPANCY_DIR
"""
import json
import os
import subprocess
import sys


def ast_functions(rj, clang):
    cmd = [clang, '-x', 'c++', '-std=c++17', '-fsyntax-only', '-Xclang', '-ast-dump=json',
           '-Xclang', '-ast-dump-filter=rj_arith_', f'-I{rj}/lib/arith/include',
           f'-I{rj}/lib/cpu/include', f'{rj}/lib/arith/include/rj_arith/rj_arith.h']
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    names, decoder, i = {}, json.JSONDecoder(), 0
    while i < len(out):
        while i < len(out) and out[i] != '{':
            i += 1
        if i >= len(out):
            break
        node, i = decoder.raw_decode(out, i)
        if node.get('kind') == 'FunctionDecl':
            names[node['name']] = node['type']['qualType']
    return names


def archive_symbols(build):
    out = subprocess.run(['nm', '-g', '--defined-only', f'{build}/lib/arith/src/librj_arith.a'],
                         capture_output=True, text=True, check=True).stdout
    return {l.split()[-1] for l in out.splitlines()
            if l.split() and l.split()[-1].startswith('rj_arith_')}


def main():
    rj, build, clang, entries_path, disc_dir = sys.argv[1:6]
    m1 = {json.loads(l)['entry'] for l in open(entries_path)}
    m2 = ast_functions(rj, clang)
    m3 = archive_symbols(build)
    rows = []
    for name in sorted(m1 - set(m2)):
        rows.append({'method': 'M2', 'entry': name, 'issue': 'declared in header text but not in clang AST'})
    for name in sorted(set(m2) - m1):
        rows.append({'method': 'M2', 'entry': name, 'issue': 'in clang AST but missed by header parse'})
    for name in sorted(m1 - m3):
        rows.append({'method': 'M3', 'entry': name, 'issue': 'declared but not defined in librj_arith.a'})
    for name in sorted(m3 - m1):
        rows.append({'method': 'M3', 'entry': name, 'issue': 'defined in archive but not declared publicly'})
    os.makedirs(disc_dir, exist_ok=True)
    exp_path = os.path.join(disc_dir, "M2M3.explanations.json")
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    with open(os.path.join(disc_dir, 'M2M3.jsonl'), 'w') as f:
        for r in rows:
            r['explanation'] = explanations.get(f"{r['method']}:{r['entry']}")
            f.write(json.dumps(r) + '\n')
    unexplained = sum(1 for r in rows if not r['explanation'])
    print(f'M1 {len(m1)}, M2 {len(m2)}, M3 {len(m3)}; discrepancies {len(rows)}, unexplained {unexplained}')


if __name__ == '__main__':
    main()
