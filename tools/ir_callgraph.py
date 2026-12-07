#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M5: per-entry-point dependency closure and host-FP audit from LLVM IR.

Compiles every portable rj-arith translation unit (lib/arith/src, excluding
x86_64/) to LLVM IR with clang, using the flags recorded in the upstream
compile_commands.json, then builds a whole-library call graph and, for each
public rj_arith_* function, the transitive closure of defined functions plus
the external symbols and floating-point IR operations reachable from it.

A function is identified by its mangled name, except that internal-linkage
functions are identified per TU (two TUs can define different bodies under
one anonymous-namespace name). A function whose address is taken (stored or
passed, then called indirectly) is reachable like a direct callee.

Writes into the db directory next to the lock file (inventory/db/):
  functions.jsonl          one record per defined function; id is the index in
                           (name, tu) order; calls/refs are ids of defined
                           functions called directly / only address-taken,
                           external_calls/external_refs the same for externals
  closure.jsonl            one record per public rj_arith_* function
  discrepancies/M5.jsonl   unresolved externals, failed TUs, and IR libm calls
                           that differ from the GCC objects' libm imports
Explanations live in discrepancies/M5.explanations.json, keyed "M5:<subject>",
so that regeneration keeps them.

Usage: ir_callgraph.py BUILD_DIR CLANGXX OUT_DIR [--dot PATH] [--lock PATH]
  OUT_DIR receives the IR (*.ll); --dot writes the call graph in Graphviz
  form; --lock defaults to inventory/upstream.lock.json.
"""
import argparse
import collections
import json
import os
import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFINE = re.compile(r'^define\s([^@]*)@("?[^"(\s]+"?)\(')
DECLARE = re.compile(r'^declare\s[^@]*@("?[^"(\s]+"?)\(')
GLOBAL = re.compile(r'^@("?[^"\s]+"?)\s*=\s*(\w+)?(.*)$')
CALLEE = re.compile(r'\b(?:call|invoke)\b[^@]*?@("?[^"(\s]+"?)\(')
FNREF = re.compile(r'@("?[A-Za-z_.$][^"(\s,)]*"?)')
FP_OPS = re.compile(r'=\s+(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|fptrunc|fpext|fptoui|fptosi|uitofp|sitofp)\b')
INTRINSIC = re.compile(r'@(llvm\.[\w.]+)\(')
TYPE_SUFFIX = re.compile(r'^(?:v\d+|nxv\d+)?(?:[ifp]\d+|bf16|ppcf128)$')
FP_SUFFIX = re.compile(r'^(?:v\d+|nxv\d+)?(?:f16|bf16|f32|f64|f80|f128|ppcf128)$')
FP_TYPE = re.compile(r'\b(?:half|bfloat|float|double|x86_fp80|fp128|ppc_fp128)\b')
LINKAGES = {'private', 'internal', 'available_externally', 'linkonce', 'weak', 'common', 'appending',
            'extern_weak', 'linkonce_odr', 'weak_odr', 'external'}
LOCAL = {'private', 'internal'}
CLASSES = ('simd-alternative', 'llvm-intrinsic', 'libm', 'libc', 'rj_cpu', 'unresolved')
SYMBOLS = {'simd': {}, 'libm': set(), 'libc': set(), 'rj_cpu': set()}


def rel(path):
    return path.split('/emulation/rocjitsu/')[1]


def arith_tus(build_dir):
    cc = json.load(open(os.path.join(build_dir, 'compile_commands.json')))
    return [e for e in cc if '/lib/arith/src/' in e['file'] and e['file'].endswith('.cpp')]


def argv(entry):
    return shlex.split(entry['command']) if 'command' in entry else list(entry['arguments'])


def impl_namespace(entry):
    return next((a.split('=', 1)[1] for a in argv(entry) if a.startswith('-DRJ_ARITH_IMPL_NAMESPACE=')), None)


def object_path(entry):
    args = argv(entry)
    out = entry.get('output') or args[args.index('-o') + 1]
    return os.path.join(entry['directory'], out)


def nm(*args):
    out = subprocess.run(['nm', *args], capture_output=True, text=True, check=True).stdout
    return {l.split()[-1].split('@')[0] for l in out.splitlines()
            if len(l.split()) > 1 and not l.endswith(':')}


def load_symbols(build_dir, tus):
    """Fill SYMBOLS: SIMD-alternative definitions (symbol -> implementation
    namespace of the defining TU), libm, libc and rj_cpu definitions."""
    portable_ns = {impl_namespace(e) for e in tus if '/x86_64/' not in e['file']}
    for e in tus:
        ns = impl_namespace(e)
        if ns not in portable_ns:
            for s in nm('-g', '--defined-only', object_path(e)):
                SYMBOLS['simd'][s] = ns
    cxx = argv(tus[0])[0]
    for lib in ('libm', 'libc'):
        so = subprocess.run([cxx, f'-print-file-name={lib}.so.6'], capture_output=True, text=True,
                            check=True).stdout.strip()
        SYMBOLS[lib] = nm('-D', '--defined-only', so)
    cpu = os.path.join(build_dir, 'lib/cpu/librj_cpu.a')
    if os.path.exists(cpu):
        SYMBOLS['rj_cpu'] = nm('-g', '--defined-only', cpu)


def classify_external(name, demangled):
    """Class of a symbol the portable IR declares but does not define (CLASSES)."""
    if name.startswith('llvm.'):
        return 'llvm-intrinsic'
    if name in SYMBOLS['simd']:
        return 'simd-alternative'
    if name in SYMBOLS['rj_cpu'] or demangled.startswith(('rj_cpu_', 'rocjitsu::cpu::')):
        return 'rj_cpu'
    if name in SYMBOLS['libm']:
        return 'libm'
    if name in SYMBOLS['libc']:
        return 'libc'
    return 'unresolved'


def to_ir(entry, clangxx, out_dir):
    args = argv(entry)
    args[0] = clangxx
    out = os.path.join(out_dir, entry['file'].split('/lib/arith/src/')[1].replace('/', '__') + '.ll')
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
    return entry, out, r.returncode, r.stderr


def intrinsic_key(name, line):
    """'llvm.<base>' for an FP intrinsic call, else None. Overloaded intrinsics
    are FP when an overload type is FP; others when the call has an FP type."""
    parts = name.split('.')[1:]
    types = []
    while len(parts) > 1 and TYPE_SUFFIX.match(parts[-1]):
        types.append(parts.pop())
    fp = any(FP_SUFFIX.match(t) for t in types) if types else bool(FP_TYPE.search(line))
    return 'llvm.' + '.'.join(parts) if fp else None


def parse_ir(path):
    """Functions (name -> linkage, calls, refs, fp), declarations, and global
    variables (name -> linkage, referenced symbols) of one .ll file."""
    defs, decls, gvars = {}, set(), {}
    cur = None
    for line in open(path, errors='replace'):
        m = DEFINE.match(line)
        if m:
            words = m.group(1).split()
            linkage = words[0] if words and words[0] in LINKAGES else 'external'
            cur = {'linkage': linkage, 'calls': set(), 'refs': set(), 'fp': collections.Counter()}
            defs[m.group(2).strip('"')] = cur
            continue
        m = DECLARE.match(line)
        if m:
            decls.add(m.group(1).strip('"'))
            continue
        if cur is None:
            m = GLOBAL.match(line)
            if m:
                linkage = m.group(2) if m.group(2) in LINKAGES else 'external'
                gvars[m.group(1).strip('"')] = (linkage, {r.strip('"') for r in FNREF.findall(m.group(3))})
            continue
        if line.startswith('}'):
            cur = None
            continue
        cur['calls'].update(c.strip('"') for c in CALLEE.findall(line))
        cur['refs'].update(r.strip('"') for r in FNREF.findall(line))
        m = FP_OPS.search(line)
        if m:
            cur['fp'][m.group(1)] += 1
        for i in INTRINSIC.findall(line):
            key = intrinsic_key(i, line)
            if key:
                cur['fp'][key] += 1
    return defs, decls, gvars


def demangle(names):
    out = subprocess.run(['c++filt'], input=''.join(n + '\n' for n in names), capture_output=True,
                         text=True, check=True).stdout.splitlines()
    assert len(out) == len(names)
    return dict(zip(names, out))


def build_graph(units):
    """units: [(tu, defs, decls, gvars)] -> functions sorted by (name, tu), externals."""
    gdefs = collections.defaultdict(list)   # global name -> [tu]
    for tu, defs, _, _ in units:
        for name, d in defs.items():
            if d['linkage'] not in LOCAL:
                gdefs[name].append(tu)
    keys = set()
    for tu, defs, _, _ in units:
        for name, d in defs.items():
            keys.add((name, tu if d['linkage'] in LOCAL else min(gdefs[name])))
    order = sorted(keys)
    ids = {k: i for i, k in enumerate(order)}
    gid = {name: ids[(name, min(tus))] for name, tus in gdefs.items()}
    declared = set().union(*(u[2] for u in units))
    external = declared - set(gdefs)
    funcs = [{'name': n, 'tu': t, 'linkage': None, 'calls': set(), 'refs': set(), 'ext_calls': set(),
              'ext_refs': set(), 'fp': collections.Counter()} for n, t in order]
    gvar_targets = 0
    for tu, defs, _, gvars in units:
        def resolve(sym, seen):
            if sym in defs and defs[sym]['linkage'] in LOCAL:
                return {ids[(sym, tu)]}
            if sym in gid:
                return {gid[sym]}
            if sym in external:
                return {sym}
            if sym in gvars and sym not in seen:
                seen.add(sym)
                return set().union(*(resolve(r, seen) for r in gvars[sym][1])) if gvars[sym][1] else set()
            return set()
        for name, d in defs.items():
            f = funcs[ids[(name, tu)] if d['linkage'] in LOCAL else gid[name]]
            canonical = d['linkage'] in LOCAL or tu == f['tu']
            if canonical:
                f['linkage'], f['fp'] = d['linkage'], d['fp']
            called = set().union(*(resolve(c, set()) for c in d['calls'])) if d['calls'] else set()
            taken = set()
            for r in d['refs'] - d['calls']:
                hit = resolve(r, set())
                gvar_targets += bool(hit) and r in gvars
                taken |= hit
            taken -= called
            f['calls'] |= {c for c in called if isinstance(c, int)}
            f['ext_calls'] |= {c for c in called if isinstance(c, str)}
            f['refs'] |= {c for c in taken if isinstance(c, int)}
            f['ext_refs'] |= {c for c in taken if isinstance(c, str)}
    for f in funcs:
        f['refs'] -= f['calls']
        f['ext_refs'] -= f['ext_calls']
    return funcs, sorted(external), gvar_targets


def closure(funcs, root):
    seen, todo, ext = {root}, [root], set()
    while todo:
        f = funcs[todo.pop()]
        ext |= f['ext_calls'] | f['ext_refs']
        for c in f['calls'] | f['refs']:
            if c not in seen:
                seen.add(c)
                todo.append(c)
    return sorted(seen), ext


def short(text, limit=72):
    return text if len(text) <= limit else text[:limit - 3] + '...'


def dot_escape(text):
    return text.replace('\\', '\\\\').replace('"', '\\"')


def dot_quote(text):
    return '"' + dot_escape(text) + '"'


def write_dot(path, funcs, classes):
    lines = ['digraph semantic_callgraph {', '  rankdir=LR;', '  node [shape=box, fontsize=8];']
    for i, f in enumerate(funcs):
        label = dot_escape(short(f['demangled'])) + '\\n' + dot_escape(f['tu'].replace('lib/arith/src/', ''))
        lines.append(f'  f{i} [label="{label}"];')
    used = sorted({e for f in funcs for e in f['ext_calls'] | f['ext_refs']})
    namespaces = sorted({SYMBOLS['simd'][e] for e in used if classes[e] == 'simd-alternative'})
    for ns in namespaces:
        lines.append(f'  {dot_quote("simd:" + ns)} [shape=ellipse, style=dashed, label={dot_quote("SIMD " + ns)}];')
    for e in used:
        if classes[e] not in ('simd-alternative', 'llvm-intrinsic'):
            lines.append(f'  {dot_quote("ext:" + e)} [shape=ellipse, label={dot_quote(e + " (" + classes[e] + ")")}];')
    for i, f in enumerate(funcs):
        lines += [f'  f{i} -> f{c};' for c in sorted(f['calls'])]
        lines += [f'  f{i} -> f{c} [style=dotted];' for c in sorted(f['refs'])]
        exts = f['ext_calls'] | f['ext_refs']
        for ns in sorted({SYMBOLS['simd'][e] for e in exts if classes[e] == 'simd-alternative'}):
            lines.append(f'  f{i} -> {dot_quote("simd:" + ns)} [style=dashed];')
        for e in sorted(exts):
            if classes[e] not in ('simd-alternative', 'llvm-intrinsic'):
                lines.append(f'  f{i} -> {dot_quote("ext:" + e)};')
    lines.append('}')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as fo:
        fo.write('\n'.join(lines) + '\n')


def libm_rows(build_dir, tus, units, classes):
    """IR libm calls per portable TU against the GCC objects' undefined libm symbols."""
    ir = {tu: {d for d in decls if classes.get(d) == 'libm'} for tu, _, decls, _ in units}
    gcc, simd = {}, collections.defaultdict(list)
    for e in tus:
        imports = nm('-u', object_path(e)) & SYMBOLS['libm']
        if '/x86_64/' in e['file']:
            for s in imports:
                simd[s].append(rel(e['file']))
        else:
            gcc[rel(e['file'])] = imports
    archive = nm('-u', os.path.join(build_dir, 'lib/arith/src/librj_arith.a')) & SYMBOLS['libm']
    ir_set = set().union(*ir.values())
    rows = []
    for s in sorted(ir_set | archive | set(simd)):
        only_gcc = sorted(t for t in gcc if s in gcc[t] and s not in ir.get(t, ()))
        only_ir = sorted(t for t in ir if s in ir[t] and s not in gcc.get(t, ()))
        if not only_gcc and not only_ir and (s in ir_set) == (s in archive):
            continue
        issue = [f"IR libm set {'has' if s in ir_set else 'lacks'} {s}; "
                 f"GCC archive {'imports' if s in archive else 'does not import'} it"]
        if only_gcc:
            issue.append(f"GCC object imports it, IR does not call it: {', '.join(only_gcc)}")
        if only_ir:
            issue.append(f"IR calls it, GCC object does not import it: {', '.join(only_ir)}")
        if simd[s]:
            issue.append(f"also imported by SIMD objects outside the IR: {', '.join(sorted(simd[s]))}")
        rows.append({'method': 'M5', 'subject': f'libm:{s}', 'issue': '; '.join(issue)})
    return rows, ir_set, archive


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('build_dir')
    ap.add_argument('clangxx')
    ap.add_argument('out_dir')
    ap.add_argument('--dot')
    ap.add_argument('--lock', default=os.path.join(ROOT, 'inventory/upstream.lock.json'))
    a = ap.parse_args()
    out_dir = os.path.abspath(a.out_dir)
    db = os.path.join(os.path.dirname(os.path.abspath(a.lock)), 'db')
    disc = os.path.join(db, 'discrepancies')
    commit = json.load(open(a.lock))['rocm_systems']['commit']
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(disc, exist_ok=True)

    tus = arith_tus(a.build_dir)
    portable = [e for e in tus if '/x86_64/' not in e['file']]
    load_symbols(a.build_dir, tus)
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        results = list(ex.map(lambda e: to_ir(e, a.clangxx, out_dir), portable))
    failed = [r for r in results if r[2] != 0]
    units = sorted((rel(e['file']), *parse_ir(ll)) for e, ll, rc, _ in results if rc == 0)
    funcs, external, gvar_targets = build_graph(units)
    names = sorted({f['name'] for f in funcs} | set(external))
    dm = demangle(names)
    classes = {e: classify_external(e, dm[e]) for e in external}
    for f in funcs:
        f['demangled'] = dm[f['name']]

    with open(os.path.join(db, 'functions.jsonl'), 'w') as fo:
        for i, f in enumerate(funcs):
            fo.write(json.dumps({'id': i, 'name': f['name'], 'demangled': f['demangled'], 'tu': f['tu'],
                                 'linkage': f['linkage'], 'calls': sorted(f['calls']),
                                 'refs': sorted(f['refs']), 'external_calls': sorted(f['ext_calls']),
                                 'external_refs': sorted(f['ext_refs']), 'fp_ops': dict(sorted(f['fp'].items()))},
                                separators=(',', ':')) + '\n')

    entries = [i for i, f in enumerate(funcs) if f['name'].startswith('rj_arith_') and f['linkage'] not in LOCAL]
    host_fp, libm_entries = 0, collections.Counter()
    with open(os.path.join(db, 'closure.jsonl'), 'w') as fo:
        for e in entries:
            fns, ext = closure(funcs, e)
            fp = collections.Counter()
            for i in fns:
                fp.update(funcs[i]['fp'])
            grouped = collections.defaultdict(list)
            for x in sorted(ext):
                grouped[classes[x]].append(x)
            libm = grouped.get('libm', [])
            hfp = any(k != 'fcmp' for k in fp) or bool(libm)
            host_fp += hfp
            libm_entries.update(libm)
            fo.write(json.dumps({'entry': funcs[e]['name'], 'upstream_commit': commit, 'defined_in': funcs[e]['tu'],
                                 'closure_size': len(fns), 'functions': fns,
                                 'external': {c: grouped[c] for c in CLASSES if c in grouped}, 'libm': libm,
                                 'fp_ops': dict(sorted(fp.items())), 'host_fp': hfp},
                                separators=(',', ':')) + '\n')

    rows = [{'method': 'M5', 'subject': rel(e['file']),
             'issue': f'clang failed to emit IR (exit {rc}): {err.strip().splitlines()[-1] if err.strip() else ""}'}
            for e, _, rc, err in failed]
    rows += [{'method': 'M5', 'subject': x, 'issue': f'unresolved external symbol: {dm[x]}'}
             for x in external if classes[x] == 'unresolved']
    m1_path = os.path.join(db, 'entry_points.jsonl')
    if os.path.exists(m1_path):
        m1 = {json.loads(l)['entry'] for l in open(m1_path)}
        m5 = {funcs[e]['name'] for e in entries}
        rows += [{'method': 'M5', 'subject': n, 'issue': 'M1 entry point not defined in the portable IR'}
                 for n in sorted(m1 - m5)]
        rows += [{'method': 'M5', 'subject': n, 'issue': 'rj_arith_ function defined in the IR but not in M1'}
                 for n in sorted(m5 - m1)]
    lrows, ir_libm, gcc_libm = libm_rows(a.build_dir, tus, units, classes)
    rows += lrows
    exp_path = os.path.join(disc, 'M5.explanations.json')
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    with open(os.path.join(disc, 'M5.jsonl'), 'w') as fo:
        for r in rows:
            r['explanation'] = explanations.get(f"M5:{r['subject']}")
            fo.write(json.dumps(r) + '\n')
    if a.dot:
        write_dot(a.dot, funcs, classes)

    counts = collections.Counter(classes.values())
    print(f'TUs: {len(portable)} compiled, {len(failed)} failed')
    for e, _, _, err in failed[:5]:
        print('FAILED', e['file'], err[-600:])
    print(f'defined functions: {len(funcs)} ({len({f["name"] for f in funcs})} distinct names); '
          f'public entries defined: {len(entries)}; external symbols: {len(external)}; '
          f'function references through globals: {gvar_targets}')
    print('external classes: ' + ', '.join(f'{c} {counts[c]}' for c in CLASSES))
    print(f'host-FP entries: {host_fp} of {len(entries)}')
    print('libm entries per symbol: ' + ', '.join(f'{s} {libm_entries[s]}' for s in sorted(ir_libm)))
    print(f'libm: IR {len(ir_libm)} {sorted(ir_libm)}; GCC archive {len(gcc_libm)} {sorted(gcc_libm)}')
    print(f'M5 discrepancies: {len(rows)}, unexplained {sum(1 for r in rows if not r["explanation"])}')


if __name__ == '__main__':
    main()
