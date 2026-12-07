#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M5b: per-(entry, mode) dynamic closures from an instrumented build of the pinned rj-arith.

Build: a second build of the pinned checkout, BUILD_INSTR (default BUILD + '-instr'),
configured like BUILD plus
  -DCMAKE_CXX_FLAGS='-finstrument-functions -finstrument-functions-exclude-file-list=/usr/include'
(targets lib/arith/all lib/cpu/all). GCC also instruments inlined calls, reporting the
address of an out-of-line copy it keeps for that purpose, so inlined helpers are observed;
functions defined under /usr/include (libstdc++) are not instrumented.

Link: oracle/dyn/hooks.c, which includes the M8 probe (oracle/probe/probe.c, unchanged),
non-PIE (-no-pie: trace addresses are nm addresses of the binary), with a linker map (object
of every input section) and -Wl,--wrap=<name> for every libm function hooks.c counts (a
superset of the libm symbols the instrumented archive imports). build/oracle/dyn/dyn links
the instrumented archives, build/oracle/dyn/dyn-ref the reference ones (BUILD); the latter
only checks the harness (its rc and output hashes must equal M8's) and supplies reference
outputs where the instrumented build's differ from M8's.

Run: every arithmetic entry, modes 0..7, the eight M8 input sets, CPU level 0, default
controls; per (entry, mode) the union of entered functions over these calls (hooks.c lists
the runs) and libm call counts.

Fold: addresses are resolved to their symbols; GCC clone suffixes (.constprop.N, .isra.N,
.part.N, .cold, .localalias) are stripped; names map to M5 function ids
(inventory/db/functions.jsonl) by mangled name, with the TU of the object holding the address
(linker map) choosing among internal-linkage definitions in several TUs. Three GCC 13 /
clang 22 mangling differences are bridged: a static function in an extern "C" block is
unmangled in GCC but _ZL<len><name><params> in clang; clang marks an `auto` non-type template
argument with TnDa, GCC 13 does not; a lambda in a function with internal linkage or C
language linkage is X::{lambda(SIG)#n} in GCC (Itanium: n-th lambda with that signature in
X, source order) but X::$_k in clang (matched through M5's lambda call operators, ordered by
definition line). Writes
  inventory/db/dynamic_closure.jsonl   one record per (entry, mode):
      functions     M5 ids executed, sorted
      unmapped      executed functions without an M5 function (mangled names, sorted)
      ambiguous     (only if non-empty) candidate M5 id lists for addresses carrying several
                    functions (identical-code folding) or several same-name definitions
      libm_called   {libm name: most calls made by one entry call}, for the libm symbols the
                    reference archive imports
      size          distinct functions executed (functions + unmapped + ambiguous)
  inventory/db/discrepancies/M5b.jsonl  rows: mapped functions outside the entry's static
      closure, libm calls outside its libm_shipped, unmapped names (one row per source
      function, per TU for internal ones), ambiguous addresses, rc or output-hash
      disagreements with M8 (one row if every differing output word is a NaN in both
      builds), crashes.
      Explanations come from M5b.explanations.json ({"M5b:<subject>": {"issue",
      "explanation"}}) and are attached only when the recorded issue text matches exactly.
libm functions only the instrumented archive imports (floor: the reference build expands
every __builtin_floor inline) are counted but left out of libm_called.

Usage: dynamic_closure.py [--jobs N] [--chunk N] [--fold-only] [--no-build]
Environment: RJ (emulation/rocjitsu of the pinned checkout), BUILD (pinned build directory),
BUILD_INSTR (optional); cmake and ninja on PATH. Exit status 1 if a row is unexplained.
"""
import argparse
import bisect
import collections
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTR_FLAGS = '-finstrument-functions -finstrument-functions-exclude-file-list=/usr/include'
TARGETS = ['lib/arith/all', 'lib/cpu/all']
SETS = ['rand1', 'rand2', 'rand3', 'qnan', 'snan', 'denorm', 'zero', 'ones']
CANARY1 = 0xA5A5A5A5
LOCAL = {'internal', 'private'}
CLONE = re.compile(r'(?:\.(?:constprop|isra|part|cold|localalias)(?:\.\d+)?)+$')
KEY_LIBM = ('tanhf', 'exp2f', 'log2f', 'exp2', 'log2')
LIBM_WRAPPED = re.compile(r'^\s+X\((\w+),', re.M)
MAP_SECTION = re.compile(r'^ (\.text\S*)(?:\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S.*))?$')
MAP_CONT = re.compile(r'^\s+0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S.*)$')
MEMBER = re.compile(r'^(.*)\((.*)\)$')
LAMBDA_OP = re.compile(r'^(.*)::\$_(\d+)::operator\(\)\((.*)\)(?: const)?$')
C_STATIC = re.compile(r'^_ZL(\d+)')
AUTO_NTTP = re.compile(r'(?<=[IE])TnDa')


def path(*parts):
    return os.path.join(ROOT, *parts)


def tool(name):
    found = shutil.which(name)
    assert found, f'{name} not on PATH'
    return found


def nm(*args):
    return subprocess.run(['nm', *args], capture_output=True, text=True, check=True).stdout


def demangle(names):
    out = subprocess.run(['c++filt'], input=''.join(n + '\n' for n in names), capture_output=True,
                         text=True, check=True).stdout.splitlines()
    assert len(out) == len(names)
    return dict(zip(names, out))


def libm_symbols():
    so = subprocess.run(['gcc-13', '-print-file-name=libm.so.6'], capture_output=True, text=True,
                        check=True).stdout.strip()
    return {l.split()[-1].split('@')[0] for l in nm('-D', '--defined-only', so).splitlines()
            if len(l.split()) > 1}


def imported_libm(archive, libm):
    return sorted({l.split()[-1] for l in nm('-u', archive).splitlines() if len(l.split()) > 1}
                  & libm)


# ---------------------------------------------------------------- build, link, run
def build_instr(rj, instr):
    cache = os.path.join(instr, 'CMakeCache.txt')
    if not os.path.exists(cache):
        subprocess.run([tool('cmake'), '-S', rj, '-B', instr, '-G', 'Ninja',
                        f'-DCMAKE_MAKE_PROGRAM={tool("ninja")}', '-DCMAKE_BUILD_TYPE=Release',
                        '-DCMAKE_CXX_COMPILER=g++-13', '-DCMAKE_C_COMPILER=gcc-13',
                        f'-DCMAKE_CXX_FLAGS={INSTR_FLAGS}'], check=True, stdout=subprocess.DEVNULL)
    flags = next(l.split('=', 1)[1].strip() for l in open(cache)
                 if l.startswith('CMAKE_CXX_FLAGS:'))
    assert flags == INSTR_FLAGS, f'{instr}: CMAKE_CXX_FLAGS is {flags!r}, expected {INSTR_FLAGS!r}'
    subprocess.run([tool('ninja'), '-C', instr, *TARGETS], check=True, stdout=subprocess.DEVNULL)


def link(rj, instr, build):
    hooks = path('oracle', 'dyn', 'hooks.c')
    wrapped = LIBM_WRAPPED.findall(open(hooks).read())
    missing = set(imported_libm(f'{instr}/lib/arith/src/librj_arith.a', libm_symbols())) - set(wrapped)
    assert not missing, f'hooks.c does not count libm functions {sorted(missing)}'
    out = path('build', 'oracle', 'dyn', 'dyn')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for lib, binary in ((instr, out), (build, out + '-ref')):
        subprocess.run(['gcc-13', '-std=c2x', '-O1', '-Wall', '-Wextra', '-Werror',
                        f'-I{rj}/lib/arith/include', f'-I{rj}/lib/cpu/include',
                        f'-I{path("oracle", "probe")}', hooks, f'{lib}/lib/arith/src/librj_arith.a',
                        f'{lib}/lib/cpu/librj_cpu.a', '-lm', '-no-pie', f'-Wl,-Map={binary}.map',
                        *(f'-Wl,--wrap={n}' for n in wrapped), '-o', binary], check=True)
    return out


def run(binary, jobs, chunk):
    """Run dyn into build/oracle/dyn_raw and dyn-ref into build/oracle/dyn_ref_raw."""
    count = int(subprocess.run([binary, '--count'], capture_output=True, text=True,
                               check=True).stdout)
    jobs_list = []
    for exe, raw in ((binary, 'dyn_raw'), (binary + '-ref', 'dyn_ref_raw')):
        raw = path('build', 'oracle', raw)
        os.makedirs(raw, exist_ok=True)
        for name in os.listdir(raw):
            os.remove(os.path.join(raw, name))
        jobs_list += [(exe, raw, start) for start in range(0, count, chunk)]

    def one(job):
        exe, raw, start = job
        with open(os.path.join(raw, f'{start:05d}.jsonl'), 'w') as f:
            subprocess.run([exe, str(start), str(min(start + chunk, count))], stdout=f, check=True)

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, jobs_list))


def load_raw(name='dyn_raw'):
    raw = path('build', 'oracle', name)
    rows = {}
    for name in sorted(os.listdir(raw)):
        for line in open(os.path.join(raw, name)):
            r = json.loads(line)
            assert r['i'] not in rows, r['i']
            rows[r['i']] = r
    return [rows[i] for i in range(len(rows))]


# ---------------------------------------------------------------- address resolution
def rel(file):
    return file.split('/emulation/rocjitsu/', 1)[1] if '/emulation/rocjitsu/' in file else file


def map_sections(map_path):
    """(start, end, file) of every non-empty .text input section in a GNU ld map."""
    out, pending, live = [], False, False
    for line in open(map_path):
        if line.startswith('Linker script and memory map'):
            live = True
            continue
        if not live:
            continue
        m = MAP_CONT.match(line) if pending else MAP_SECTION.match(line)
        if pending:
            pending = False
            if m:
                start, size, file = int(m.group(1), 16), int(m.group(2), 16), m.group(3).strip()
                if size and start:
                    out.append((start, start + size, file))
        elif m and m.group(2) is None:
            pending = True
        elif m:
            start, size = int(m.group(2), 16), int(m.group(3), 16)
            if size and start:
                out.append((start, start + size, m.group(4).strip()))
    out.sort()
    return out


def lambda_canon(functions):
    """M5 ids by (GCC-style demangled name, TU) for internal functions whose demangled names
    contain clang lambda tokens X::$_k."""
    groups = collections.defaultdict(list)   # (tu, X, SIG) -> [(definition line, k)]
    for f in functions:
        m = LAMBDA_OP.match(f['demangled'])
        if m and f['linkage'] in LOCAL:
            groups[(f['tu'], m.group(1), m.group(3))].append((f['defined_line'] or 1 << 30,
                                                                int(m.group(2))))
    tokens = collections.defaultdict(dict)   # tu -> {'X::$_k': 'X::{lambda(SIG)#n}'}
    for (tu, x, sig), members in groups.items():
        for n, (_, k) in enumerate(sorted(members), 1):
            tokens[tu][f'{x}::$_{k}'] = f'{x}::{{lambda({sig})#{n}}}'
    patterns = {tu: re.compile('|'.join(r'(?<![\w:])' + re.escape(k) + r'(?!\d)'
                                        for k in sorted(t, key=len, reverse=True)))
                for tu, t in tokens.items()}
    index = collections.defaultdict(list)
    for f in functions:
        name, tu = f['demangled'], f['tu']
        if '$_' not in name or tu not in patterns:
            continue
        for _ in range(4):   # nested lambdas: the outer token is inside the inner one's X
            new = patterns[tu].sub(lambda m: tokens[tu][m.group(0)], name)
            if new == name:
                break
            name = new
        if '$_' not in name:
            index[(name, tu)].append(f)
    return index


def source_function(demangled):
    """'int ns::f<T>(args)' -> 'ns::f': template arguments, parameters, return type dropped."""
    out, depth = [], 0
    for ch in demangled:
        if ch == '<':
            depth += 1
        elif ch == '>':
            depth -= 1
        elif depth == 0:
            out.append(ch)
    s = ''.join(out).removesuffix(' const')
    if s.endswith(')'):
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += {')': 1, '(': -1}.get(s[i], 0)
            if depth == 0:
                s = s[:i]
                break
    depth, cut = 0, 0
    for i, ch in enumerate(s):
        depth += {'(': 1, ')': -1}.get(ch, 0)
        if ch == ' ' and depth == 0:
            cut = i + 1
    return s[cut:]


class Resolver:
    """Trace address -> ('id', id) | ('unmapped', name) | ('ambiguous', ids)."""

    def __init__(self, binary, instr, functions, addresses):
        self.names = collections.defaultdict(set)
        for line in nm('--defined-only', binary).splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1] in 'tTWwi':
                self.names[int(parts[0], 16)].add(parts[2])
        self.sections = map_sections(binary + '.map')
        self.starts = [s for s, _, _ in self.sections]
        cc = json.load(open(os.path.join(instr, 'compile_commands.json')))
        self.objects = collections.defaultdict(list)   # object basename -> [(object, tu)]
        for e in cc:
            args = shlex.split(e['command']) if 'command' in e else e['arguments']
            obj = os.path.join(e['directory'], e.get('output') or args[args.index('-o') + 1])
            self.objects[os.path.basename(obj)].append((obj, rel(e['file'])))
        self.by_name = collections.defaultdict(list)
        self.c_static = collections.defaultdict(list)
        self.auto_nttp = collections.defaultdict(list)
        for f in functions:
            self.by_name[f['name']].append(f)
            if AUTO_NTTP.search(f['name']):
                self.auto_nttp[AUTO_NTTP.sub('', f['name'])].append(f)
            m = C_STATIC.match(f['name'])
            if m:
                self.c_static[f['name'][m.end():m.end() + int(m.group(1))]].append(f)
        self.lambdas = lambda_canon(functions)
        self.demangled = demangle(sorted({CLONE.sub('', n) for a in addresses
                                          for n in self.names.get(a, ())}))
        self.obj_syms, self.cache, self.tu_of = {}, {}, {}
        self.stats = collections.Counter()

    def symbols_of(self, obj):
        """{defined symbol: nm type letter} of one object file."""
        if obj not in self.obj_syms:
            self.obj_syms[obj] = {l.split()[2]: l.split()[1] for l in
                                  nm('--defined-only', obj).splitlines() if len(l.split()) == 3}
        return self.obj_syms[obj]

    def objects_at(self, addr, raw_names):
        """[(object, tu)] of the object whose input section holds addr (several only for
        duplicate object basenames whose objects all define the symbol)."""
        i = bisect.bisect_right(self.starts, addr) - 1
        if i < 0 or addr >= self.sections[i][1]:
            return []
        m = MEMBER.match(self.sections[i][2])
        cands = self.objects.get(m.group(2), []) if m else []
        if len(cands) > 1:
            cands = [c for c in cands if raw_names & set(self.symbols_of(c[0]))]
        return cands

    def resolve(self, addr):
        if addr in self.cache:
            return self.cache[addr]
        raw = self.names.get(addr, set())
        bases = sorted({CLONE.sub('', n) for n in raw})
        objs = self.objects_at(addr, raw)
        tus = [tu for _, tu in objs]
        self.stats['addresses'] += 1
        self.stats['clone-suffixed'] += any(CLONE.search(n) for n in raw)
        self.stats['aliased'] += len(bases) > 1
        hits = []
        for b in bases:
            recs, how = self.by_name.get(b, []), 'name'
            if not recs and not b.startswith('_Z'):
                recs, how = self.c_static.get(b, []), 'extern-C static'
            if not recs:
                recs, how = self.auto_nttp.get(b, []), 'auto NTTP'
            if not recs and '{lambda(' in self.demangled[b]:
                recs, how = [f for tu in tus for f in self.lambdas.get((self.demangled[b], tu), [])], 'lambda'
            if not recs:
                continue
            glob = [f for f in recs if f['linkage'] not in LOCAL]
            same = [f['id'] for f in recs if f['tu'] in tus]
            hits.append([glob[0]['id']] if glob else same if len(same) == 1 else [f['id'] for f in recs])
            self.stats[f'via {how}'] += 1
        if not hits:
            name = '|'.join(bases) if bases else f'<no symbol at {addr:#x}>'
            res = ('unmapped', name)
            # TU for internal (local in its object) symbols; a vague-linkage copy is shared.
            local = objs and all(self.symbols_of(objs[0][0]).get(n) == 't' for n in raw)
            self.tu_of[name] = tus[0] if local else None
        elif len(hits) == 1 and len(hits[0]) == 1:
            res = ('id', hits[0][0])
        else:
            res = ('ambiguous', tuple(sorted({i for h in hits for i in h})))
        self.stats[res[0]] += 1
        self.cache[addr] = res
        return res


# ---------------------------------------------------------------- M8 comparison
def f32_nan(v):
    return (v & 0x7f800000) == 0x7f800000 and v & 0x7fffff != 0


def half_nan(h):
    return ((h & 0x7c00) == 0x7c00 and h & 0x3ff) or ((h & 0x7f80) == 0x7f80 and h & 0x7f)


def nan_only(a, b):
    """Two output words that differ only as NaNs: both FP32 NaNs, or every differing 16-bit
    half is an FP16 or BF16 NaN in both. (An FP64 NaN's low payload word is not recognized and
    would count as a non-NaN difference.)"""
    if f32_nan(a) and f32_nan(b):
        return True
    halves = [((a >> s) & 0xffff, (b >> s) & 0xffff) for s in (0, 16)]
    return all(x == y or (half_nan(x) and half_nan(y)) for x, y in halves)


def dump(binary, idx, mode, s):
    out = subprocess.run([binary, '--dump', str(idx), str(mode), str(s)], capture_output=True,
                         text=True, check=True).stdout.split('\n')
    words = {}
    for line in out[1:]:
        if line:
            op, w, v = map(int, line.split())
            words[(op, w)] = v
    return int(out[0]), words


def m8_mismatches(rows, m8):
    """[(entry index, entry, mode, set name, rc differs)] where a raw row disagrees with M8's
    rc, or with its output hash where M8 records one."""
    out = []
    for idx, r in enumerate(rows):
        for mode, x in enumerate(r.get('modes', [])):
            ref = m8[(r['entry'], mode)]
            hashes = ref['outputs_hash_by_input'] or {}
            for k, s in enumerate(SETS):
                rc_differs = x['rc'][k] != ref['rc_by_input'][s]
                if rc_differs or (hashes.get(s) and x['h'][k][:10] != hashes[s]):
                    out.append((idx, r['entry'], mode, s, rc_differs))
    return out


def classify_m8(mismatches, binary):
    """[(entry index, entry, mode, set name, rc differs)] -> (NaN-only triples, other triples)."""
    nan, other = [], []
    for idx, e, mode, s, rc_differs in mismatches:
        rc_a, a = dump(binary, idx, mode, SETS.index(s))
        rc_b, b = dump(binary + '-ref', idx, mode, SETS.index(s))
        keys = set(a) | set(b)
        same = not rc_differs and rc_a == rc_b and all(
            nan_only(a.get(k, CANARY1), b.get(k, CANARY1)) for k in keys)
        (nan if same else other).append((e, mode, s))
    return nan, other


# ---------------------------------------------------------------- fold
def fold(binary, instr, build):
    db = path('inventory', 'db')
    commit = json.load(open(path('inventory', 'upstream.lock.json')))['rocm_systems']['commit']
    names = [json.loads(l)['entry'] for l in open(os.path.join(db, 'entry_points.jsonl'))
             if json.loads(l)['category'] == 'arithmetic']
    rows = load_raw()
    assert [r['entry'] for r in rows] == names, 'probe table out of step with entry_points.jsonl'
    functions = [json.loads(l) for l in open(os.path.join(db, 'functions.jsonl'))]
    closures = {}
    for line in open(os.path.join(db, 'closure.jsonl')):
        r = json.loads(line)
        closures[r['entry']] = r
    m8 = {}
    for line in open(os.path.join(db, 'entry_modes.jsonl')):
        r = json.loads(line)
        m8[(r['entry'], r['mode'])] = r
    reference_libm = set(imported_libm(f'{build}/lib/arith/src/librj_arith.a', libm_symbols()))
    addresses = {a for r in rows for x in r.get('modes', []) for a in x['f']}
    resolver = Resolver(binary, instr, functions, addresses)

    records, problems, dropped = [], collections.defaultdict(list), collections.Counter()
    for r in rows:
        e = r['entry']
        if 'crash' in r:
            problems[('crash', e)].append(r['crash'])
            continue
        static = set(closures[e]['functions'])
        shipped = set(closures[e]['libm_shipped'])
        for mode, x in enumerate(r['modes']):
            ids, unmapped, ambiguous = set(), set(), set()
            for addr in x['f']:
                kind, value = resolver.resolve(addr)
                {'id': ids, 'unmapped': unmapped, 'ambiguous': ambiguous}[kind].add(value)
            libm_called = {n: v[0] for n, v in sorted(x['l'].items()) if n in reference_libm}
            dropped.update(n for n in x['l'] if n not in reference_libm)
            rec = {'entry': e, 'mode': mode, 'upstream_commit': commit, 'functions': sorted(ids),
                   'unmapped': sorted(unmapped), 'libm_called': libm_called,
                   'size': len(ids) + len(unmapped) + len(ambiguous)}
            if ambiguous:
                rec['ambiguous'] = [list(a) for a in sorted(ambiguous)]
            records.append(rec)
            for i in sorted(ids - static):
                problems[('outside_static', i)].append((e, mode))
            for n in sorted(set(libm_called) - shipped):
                problems[('libm_outside_static', n)].append((e, mode))
            for n in sorted(unmapped):
                problems[('unmapped', n)].append((e, mode))
            for a in sorted(ambiguous):
                problems[('ambiguous', a)].append((e, mode))

    reference = m8_mismatches(load_raw('dyn_ref_raw'), m8)
    for _, e, mode, s, _ in reference:
        problems[('m8_reference', e)].append(f'({mode}, {s})')
    nan, other = classify_m8(m8_mismatches(rows, m8), binary)
    disc = discrepancy_rows(problems, functions, resolver, nan, other)
    exp_path = os.path.join(db, 'discrepancies', 'M5b.explanations.json')
    stale, unused = explain(disc, exp_path)
    dump_rec = lambda rec: json.dumps(rec, separators=(',', ':')) + '\n'
    with open(os.path.join(db, 'dynamic_closure.jsonl'), 'w') as f:
        f.writelines(map(dump_rec, records))
    with open(os.path.join(db, 'discrepancies', 'M5b.jsonl'), 'w') as f:
        f.writelines(json.dumps(d) + '\n' for d in disc)
    summary(records, closures, m8, disc, resolver.stats, dropped, stale, unused, nan, other,
            reference)
    return 1 if any(not d['explanation'] for d in disc) else 0


def pairs_text(pairs, limit=3):
    """'N (entry, mode) pairs in K entries: e1 [modes], ...' naming at most `limit` entries."""
    by_entry = collections.defaultdict(list)
    for e, m in pairs:
        by_entry[e].append(m)
    shown = ', '.join(f'{e} {sorted(ms)}' for e, ms in sorted(by_entry.items())[:limit])
    more = f', and {len(by_entry) - limit} more' if len(by_entry) > limit else ''
    return f'{len(pairs)} (entry, mode) pairs in {len(by_entry)} entries: {shown}{more}'


def discrepancy_rows(problems, functions, resolver, nan, other):
    rows = []
    unmapped = collections.defaultdict(lambda: [set(), []])   # (source function, tu) -> names, pairs
    for (kind, key), items in sorted(problems.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if kind == 'unmapped':
            d = resolver.demangled.get(key.split('|')[0], key)
            group = unmapped[(source_function(d), resolver.tu_of.get(key))]
            group[0].add(key)
            group[1].extend(items)
            continue
        if kind == 'outside_static':
            f = functions[key]
            subject = f'outside_static:{f["name"]}@{f["tu"]}'
            issue = f'M5 id {key} executed outside the static closure in {pairs_text(items)}'
        elif kind == 'libm_outside_static':
            subject = f'libm_outside_static:{key}'
            issue = f'{key} called outside the static libm_shipped in {pairs_text(items)}'
        elif kind == 'ambiguous':
            subject = f'ambiguous:{functions[key[0]]["name"]}'
            issue = f'one address carries M5 ids {list(key)}, in {pairs_text(items)}'
        elif kind == 'm8_reference':
            subject = f'm8_outputs:reference:{key}'
            issue = ('the reference-linked harness differs from entry_modes.jsonl in (mode, input set) '
                     + ', '.join(items))
        else:
            subject, issue = f'crash:{key}', f'probe child died: {items[0]}'
        rows.append({'method': 'M5b', 'subject': subject, 'issue': issue})
    for (func, tu), (names, items) in sorted(unmapped.items(), key=lambda kv: (kv[0][0], kv[0][1] or '')):
        rows.append({'method': 'M5b', 'subject': f'unmapped:{func}' + (f'@{tu}' if tu else ''),
                     'issue': f'{len(names)} executed symbol(s) without an M5 function, in '
                              f'{pairs_text(sorted(set(items)))}'})
    if nan:
        modes = collections.Counter(m for _, m, _ in nan)
        rows.append({'method': 'M5b', 'subject': 'm8_outputs:nan_only',
                     'issue': f'output hash differs from entry_modes.jsonl in {len(nan)} '
                              f'(entry, mode, input set) triples over {len({e for e, _, _ in nan})} '
                              f'entries (by mode {dict(sorted(modes.items()))}); rc equal and every '
                              f'differing output word a NaN in both builds'})
    by_entry = collections.defaultdict(list)
    for e, m, s in other:
        by_entry[e].append(f'({m}, {s})')
    for e, triples in sorted(by_entry.items()):
        rows.append({'method': 'M5b', 'subject': f'm8_outputs:{e}',
                     'issue': 'rc or non-NaN output words differ from the reference build in '
                              '(mode, input set) ' + ', '.join(triples)})
    return rows


def explain(rows, exp_path):
    """Attach explanations whose recorded issue text matches the row exactly."""
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    stale = []
    for r in rows:
        e = explanations.get(f"M5b:{r['subject']}")
        matches = isinstance(e, dict) and e.get('issue') == r['issue']
        r['explanation'] = e['explanation'] if matches else None
        if e is not None and not matches:
            stale.append(r['subject'])
    unused = sorted(set(explanations) - {f"M5b:{r['subject']}" for r in rows})
    return stale, unused


def summary(records, closures, m8, disc, stats, dropped, stale, unused, nan, other, reference):
    print(f'(entry, mode) records: {len(records)}; trace addresses: '
          + ', '.join(f'{k} {v}' for k, v in sorted(stats.items())))
    print('per mode: dynamic size median/max; median mapped fraction of the static closure '
          '(all entries | entries with an rc-0 input set in that mode)')
    for mode in range(8):
        recs = [r for r in records if r['mode'] == mode]
        ok = [r for r in recs if 0 in m8[(r['entry'], mode)]['rc_by_input'].values()]

        def frac(rs):
            v = [len(r['functions']) / closures[r['entry']]['closure_size'] for r in rs]
            return f'{statistics.median(v):.2f}' if v else '-'
        sizes = [r['size'] for r in recs]
        print(f'  mode {mode}: size {statistics.median(sizes):g}/{max(sizes)}; '
              f'fraction {frac(recs)} | {frac(ok)} ({len(ok)} entries)')
    print('entries calling libm per mode (libm name: entries):')
    for mode in range(8):
        hist = collections.Counter(n for r in records if r['mode'] == mode for n in r['libm_called'])
        total = sum(1 for r in records if r['mode'] == mode and r['libm_called'])
        print(f'  mode {mode}: {total}; ' + ', '.join(f'{n} {c}' for n, c in sorted(hist.items())))
    for name in KEY_LIBM:
        by_entry = collections.defaultdict(list)
        for r in records:
            if name in r['libm_called']:
                by_entry[r['entry']].append(r['mode'])
        groups = collections.defaultdict(list)
        for e, ms in by_entry.items():
            groups[tuple(ms)].append(e)
        print(f'  {name}: {len(by_entry)} entries')
        for ms, es in sorted(groups.items()):
            print(f'    modes {list(ms)}: {", ".join(sorted(es))}')
    if dropped:
        print('instrumented-build-only libm calls, (entry, mode) pairs: '
              + ', '.join(f'{n} {c}' for n, c in sorted(dropped.items())))
    print(f'M8 comparison: reference-linked harness {len(reference)} differences; instrumented '
          f'{len(nan)} NaN-only output differences, {len(other)} other')
    classes = collections.Counter(d['subject'].split(':', 1)[0] for d in disc)
    unexplained = [d['subject'] for d in disc if not d['explanation']]
    print(f'M5b rows: {len(disc)} {dict(classes)}; unexplained {len(unexplained)}')
    for s in unexplained[:40]:
        print(f'  unexplained: {s}')
    if stale:
        print(f'stale explanations (issue text changed): {stale}')
    if unused:
        print(f'unused explanations: {unused}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--fold-only', action='store_true')
    ap.add_argument('--no-build', action='store_true', help='skip the instrumented cmake/ninja step')
    args = ap.parse_args()
    rj, build = os.environ['RJ'], os.environ['BUILD']
    instr = os.environ.get('BUILD_INSTR', build.rstrip('/') + '-instr')
    binary = path('build', 'oracle', 'dyn', 'dyn')
    t0 = time.time()
    if not args.fold_only:
        if not args.no_build:
            build_instr(rj, instr)
            print(f'instrumented build: {time.time() - t0:.0f} s')
        binary = link(rj, instr, build)
        t1 = time.time()
        run(binary, args.jobs, args.chunk)
        print(f'probe run: {time.time() - t1:.0f} s')
    rc = fold(binary, instr, build)
    print(f'total: {time.time() - t0:.0f} s')
    return rc


if __name__ == '__main__':
    sys.exit(main())
