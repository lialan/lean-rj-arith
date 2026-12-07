#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M5: per-entry-point dependency closure and host-FP audit from LLVM IR.

Compiles every portable rj-arith translation unit (lib/arith/src, excluding
x86_64/) to LLVM IR with clang, using the flags recorded in the upstream
compile_commands.json, then builds a whole-library call graph and, for each
public rj_arith_* function, the transitive closure of defined functions plus
the external symbols and floating-point IR operations reachable from it.

Usage: ir_callgraph.py BUILD_DIR CLANGXX OUT_DIR
"""
import collections
import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

DEFINE = re.compile(r'^define\s[^@]*@("?[^"(\s]+"?)\(')
DECLARE = re.compile(r'^declare\s[^@]*@("?[^"(\s]+"?)\(')
CALLEE = re.compile(r'\b(?:call|invoke|tail call|musttail call)\b[^@]*?@("?[^"(\s]+"?)\(')
FNREF = re.compile(r'@("?[A-Za-z_.$][^"(\s,)]*"?)')
FP_OPS = re.compile(r'=\s+(?:fast\s+|nnan\s+|ninf\s+|nsz\s+|arcp\s+|contract\s+|afn\s+|reassoc\s+)*'
                    r'(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fptrunc|fpext|fptoui|fptosi|uitofp|sitofp)\b')
FP_INTRIN = re.compile(r'@llvm\.(fma|fmuladd|sqrt|floor|ceil|trunc|rint|nearbyint|round|roundeven|'
                       r'copysign|minnum|maxnum|minimum|maximum|exp2?|log2?|log10|pow|sin|cos|fabs|ldexp|frexp)\.')


def portable_tus(build_dir):
    cc = json.load(open(os.path.join(build_dir, 'compile_commands.json')))
    for e in cc:
        f = e['file']
        if '/lib/arith/src/' in f and '/x86_64/' not in f and f.endswith('.cpp'):
            yield e


def to_ir(entry, clangxx, out_dir):
    args = shlex.split(entry['command']) if 'command' in entry else list(entry['arguments'])
    args[0] = clangxx
    out = os.path.join(out_dir, 'ir', entry['file'].split('/lib/arith/src/')[1].replace('/', '__') + '.ll')
    new, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == '-o':
            skip = True
            continue
        if a in ('-c',) or a.startswith('-fdiagnostics-color'):
            continue
        new.append(a)
    new += ['-S', '-emit-llvm', '-O0', '-fno-discard-value-names', '-Wno-unknown-warning-option',
            '-Wno-unused-command-line-argument', '-o', out]
    r = subprocess.run(new, cwd=entry['directory'], capture_output=True, text=True)
    return entry['file'], out, r.returncode, r.stderr[-2000:]


def parse_ir(path):
    defs, decls = {}, set()
    cur = None
    for line in open(path, errors='replace'):
        m = DEFINE.match(line)
        if m:
            cur = m.group(1).strip('"')
            defs[cur] = {'calls': set(), 'refs': set(), 'fp': collections.Counter()}
            continue
        m = DECLARE.match(line)
        if m:
            decls.add(m.group(1).strip('"'))
            continue
        if cur is None:
            continue
        if line.startswith('}'):
            cur = None
            continue
        d = defs[cur]
        for c in CALLEE.findall(line):
            d['calls'].add(c.strip('"'))
        for r in FNREF.findall(line):
            d['refs'].add(r.strip('"'))
        m = FP_OPS.search(line)
        if m:
            d['fp'][m.group(1)] += 1
        for i in FP_INTRIN.findall(line):
            d['fp']['llvm.' + i] += 1
    return defs, decls


def main():
    build_dir, clangxx, out_dir = sys.argv[1:4]
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, 'ir'), exist_ok=True)
    tus = list(portable_tus(build_dir))
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        results = list(ex.map(lambda e: to_ir(e, clangxx, out_dir), tus))
    failed = [r for r in results if r[2] != 0]
    defs, owner, decls = {}, {}, set()
    for src, ll, rc, _ in results:
        if rc != 0:
            continue
        d, dc = parse_ir(ll)
        for name, info in d.items():
            if name in defs:  # linkonce_odr template/inline copies: merge
                defs[name]['calls'] |= info['calls']
                defs[name]['refs'] |= info['refs']
                continue
            defs[name] = info
            owner[name] = src.split('/emulation/rocjitsu/')[1]
        decls |= dc
    external = decls - set(defs)

    def closure(root):
        seen, todo, ext = set(), [root], set()
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            for c in defs[f]['calls'] | (defs[f]['refs'] & set(defs)):
                if c in defs:
                    todo.append(c)
                elif c in external:
                    ext.add(c)
        return seen, ext

    entries = sorted(n for n in defs if n.startswith('rj_arith_'))
    with open(os.path.join(out_dir, 'closure.jsonl'), 'w') as fo:
        for e in entries:
            fns, ext = closure(e)
            fp = collections.Counter()
            for f in fns:
                fp.update(defs[f]['fp'])
            fo.write(json.dumps({'entry': e, 'defined_in': owner[e], 'closure_size': len(fns),
                                 'external': sorted(ext), 'fp_ops': dict(fp)}) + '\n')
    with open(os.path.join(out_dir, 'functions.jsonl'), 'w') as fo:
        for n in sorted(defs):
            fo.write(json.dumps({'name': n, 'tu': owner[n], 'calls': sorted(defs[n]['calls']),
                                 'fp_ops': dict(defs[n]['fp'])}) + '\n')
    print(f'TUs: {len(tus)} compiled, {len(failed)} failed')
    for f in failed[:5]:
        print('FAILED', f[0], f[3][-600:])
    print(f'defined functions: {len(defs)}; public entries defined: {len(entries)}; external symbols: {len(external)}')


if __name__ == '__main__':
    main()
