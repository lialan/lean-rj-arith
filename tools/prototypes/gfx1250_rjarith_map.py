#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Map gfx1250 (CDNA5 MR-ISA) instructions to the rj_arith_* functions their
rocjitsu execute handlers reference, directly or through shared helpers.

Read-only over the rocm-systems checkout. Usage:
  ~/venv-amdisa-gen/bin/python -I gfx1250_rjarith_map.py <rocm-systems> <out.json>

Method (static, regex based; see "limitations" in the JSON):
  * Instruction inventory: raw MR-ISA XML (<Instructions>/<Instruction>,
    <InstructionName>, <InstructionEncodings>/<InstructionEncoding>/<EncodingName>,
    <FunctionalGroup>/<Name>, <FunctionalSubgroups>/<Subgroup>), base and
    base+gfx1251 delta.
  * Instruction -> generated C++ class: amdisa.Parser (Cdna5Profile) gives
    Instruction.fmt_name per generated encoding.  V_DUAL_* map to the single
    hand-templated `Vopd` class (per-op `case kVopd...` blocks in vopd_exec.cpp);
    V_WMMA_SCALE* map to `VWmmaScaleF32Vop3px2`.
  * C++ function bodies are extracted by a scope-tracking scanner over
    comment/string-stripped sources; only namespace/class-scope definitions
    are indexed.
  * Per class: union of rj_arith_* tokens in all `Class::method` bodies
    (direct), then transitive closure over calls to helper functions defined
    in headers reachable through the TU's #include graph (by simple name;
    overloads/templates merged).
"""

import collections
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
RJ = os.path.join(ROOT, 'emulation/rocjitsu')
LIB = os.path.join(RJ, 'lib')
MR = os.path.join(ROOT, 'shared/machine-readable-isa/isa')
ARCH = os.path.join(LIB, 'rocjitsu/src/rocjitsu/isa/arch/amdgpu')
GEN = os.path.join(ARCH, 'generated/cdna5')
INCLUDE_ROOTS = [os.path.join(LIB, p) for p in (
    'rocjitsu/src', 'rocjitsu/include', 'arith/include', 'util/include', 'cpu/include',
    'simdojo/include')]
sys.path.insert(0, os.path.join(LIB, 'python'))

from amdisa import Parser, Cdna5Profile, load_isa_variants, derive_all_semantics  # noqa: E402


def rel(p):
    return os.path.relpath(p, ROOT)


# ---------------------------------------------------------------- XML inventory
def xml_inventory(path):
    root = ET.parse(path).getroot()
    out = {}
    for i in root.find('ISA').find('Instructions').findall('Instruction'):
        name = i.findtext('InstructionName')
        encs = [e.findtext('EncodingName')
                for e in i.find('InstructionEncodings').findall('InstructionEncoding')]
        g = i.find('FunctionalGroup')
        subs = [s.text for s in g.find('FunctionalSubgroups').findall('Subgroup')]
        flags = {f.tag: f.text for f in i.find('InstructionFlags')}
        out[name] = dict(encodings=encs, group=g.findtext('Name'), subgroups=subs,
                         is_branch=flags.get('IsBranch') == 'TRUE',
                         description=i.findtext('Description'))
    return out


def delta_inventory(path):
    root = ET.parse(path).getroot()
    out = {}
    for i in root.iter('Instruction'):
        name = i.findtext('InstructionName')
        encs = [e.findtext('EncodingName') for e in i.iter('InstructionEncoding')]
        g = i.find('FunctionalGroup')
        subs = [s.text for s in g.iter('Subgroup')] if g is not None else []
        out[name] = dict(encodings=encs, group=g.findtext('Name') if g is not None else None,
                         subgroups=subs, is_branch=False,
                         description=i.findtext('Description'))
    return out


def norm_enc(e):
    e = re.sub(r'_INST_LITERAL(64|_X|_Y)?$', '', e)
    e = re.sub(r'_VOP_DPP(16|8)$', '', e)
    e = re.sub(r'^ENC_', '', e)
    if e.startswith('VOPD'):
        return 'VOPD'
    if e in ('VOP3PX2', 'VOP3PX3'):
        return 'VOP3PX'
    if e in ('VOP3_SDST_ENC',):
        return 'VOP3_SDST'
    return e


# Partition priority: an instruction is reported under its most specific
# "native" encoding family; VOP3 forms of VOP1/VOP2/VOPC are promotions.
FAMILY_PRIORITY = ['VOPD', 'VOP3PX', 'VOPC', 'VOP1', 'VOP2', 'VOP3_SDST', 'VOP3P', 'VOP3',
                   'SOP1', 'SOP2', 'SOPC', 'SOPK', 'SOPP', 'SMEM', 'VDS', 'VBUFFER', 'VFLAT',
                   'VGLOBAL', 'VSCRATCH', 'VIMAGE', 'VSAMPLE', 'VEXPORT', 'VINTERP']


def family(encs):
    fams = {norm_enc(e) for e in encs}
    for f in FAMILY_PRIORITY:
        if f in fams:
            return f
    return sorted(fams)[0]


# ---------------------------------------------------------------- C++ scanning
def strip_cpp(src):
    """Blank comments, string/char literals and preprocessor lines; keep newlines."""
    out = []
    i, n = 0, len(src)
    at_line_start = True
    while i < n:
        c = src[i]
        if at_line_start:
            j = i
            while j < n and src[j] in ' \t':
                j += 1
            if j < n and src[j] == '#':
                # preprocessor directive incl. continuations
                k = j
                while k < n:
                    if src[k] == '\n' and src[k - 1] != '\\':
                        break
                    k += 1
                out.append(re.sub(r'[^\n]', ' ', src[i:k]))
                i = k
                continue
        at_line_start = False
        if c == '\n':
            out.append(c); i += 1; at_line_start = True; continue
        if src.startswith('//', i):
            k = src.find('\n', i)
            k = n if k < 0 else k
            out.append(' ' * (k - i)); i = k; continue
        if src.startswith('/*', i):
            k = src.find('*/', i + 2)
            k = n if k < 0 else k + 2
            out.append(re.sub(r'[^\n]', ' ', src[i:k])); i = k; continue
        m = re.match(r'R"([^(\s]*)\(', src[i:i + 20])
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == '_')):
            end = src.find(')' + m.group(1) + '"', i)
            end = n if end < 0 else end + len(m.group(1)) + 2
            out.append('""' + re.sub(r'[^\n]', ' ', src[i + 2:end])); i = end; continue
        if c == '"' or (c == "'" and not (i > 0 and (src[i - 1].isalnum()))):
            k = i + 1
            while k < n and src[k] != c:
                k += 2 if src[k] == '\\' else 1
            out.append(c + re.sub(r'[^\n]', ' ', src[i + 1:k]) + c); i = k + 1; continue
        out.append(c); i += 1
    return ''.join(out)


def match_brace(s, i, open_c='{', close_c='}'):
    depth = 0
    for k in range(i, len(s)):
        if s[k] == open_c:
            depth += 1
        elif s[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    return len(s) - 1


SKIP_NAMES = {'decltype', 'alignas', '__attribute__', '__declspec', 'noexcept', 'requires',
              'static_assert', 'sizeof', 'alignof', 'if', 'for', 'while', 'switch', 'catch',
              'return', 'operator'}
CLASS_RE = re.compile(r'\b(class|struct|union|enum)\b')
IDENT_BEFORE = re.compile(r'([A-Za-z_~][\w]*(?:\s*::\s*~?[A-Za-z_][\w]*)*)\s*(?:<[^;{}()]*>)?\s*$')


def function_name_of_head(head):
    """Return qualified name if the statement head looks like a function definition."""
    depth = 0
    for k, ch in enumerate(head):
        if ch == '(':
            if depth == 0:
                m = IDENT_BEFORE.search(head[:k])
                if m:
                    qn = re.sub(r'\s+', '', m.group(1))
                    simple = qn.split('::')[-1]
                    if simple in SKIP_NAMES or re.search(r'\boperator\s*\S*$', head[:k]):
                        close = match_brace(head, k, '(', ')')
                        depth = 0
                        # continue scanning after this paren group
                        return function_name_of_head(head[close + 1:]) if simple != 'operator' else None
                    # reject assignments/initializers before the name
                    pre = head[:m.start()]
                    if re.search(r'(?<![=!<>])=(?!=)', pre):
                        return None
                    return qn
                return None
            depth += 1
        elif ch == ')':
            depth -= 1
    return None


class Def:
    __slots__ = ('file', 'qname', 'simple', 'line', 'body', 'body_line')

    def __init__(self, file, qname, line, body, body_line):
        self.file, self.qname, self.line, self.body, self.body_line = file, qname, line, body, body_line
        self.simple = qname.split('::')[-1]


def scan_defs(path, text):
    """Index namespace/class-scope function definitions; also return rj_arith
    tokens found outside any function body (tables / file-scope indirection)."""
    defs = []
    outside = []
    i, n = 0, len(text)
    last = 0
    line_of = lambda pos: text.count('\n', 0, pos) + 1
    while i < n:
        c = text[i]
        if c in ';}':
            # tokens in the statement just finished (outside function bodies)
            for m in re.finditer(r'\brj_arith_[a-z0-9_]+', text[last:i]):
                outside.append((m.group(0), line_of(last + m.start())))
            last = i + 1; i += 1; continue
        if c == '{':
            head = text[last:i]
            stripped = head.strip()
            if re.search(r'\bnamespace\b[\w:\s]*$', stripped) or re.search(r'\bextern\s*""\s*$', stripped):
                last = i + 1; i += 1; continue
            qn = function_name_of_head(stripped)
            if qn is None and CLASS_RE.search(stripped) and '=' not in stripped:
                last = i + 1; i += 1; continue  # descend into class scope
            end = match_brace(text, i)
            if qn is not None:
                defs.append(Def(path, qn, line_of(last + len(head) - len(head.lstrip())),
                                text[i:end + 1], line_of(i)))
            else:
                for m in re.finditer(r'\brj_arith_[a-z0-9_]+', text[last:end + 1]):
                    outside.append((m.group(0), line_of(last + m.start())))
            i = end + 1; last = i; continue
        i += 1
    return defs, outside


INC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
_file_cache = {}


def load(path):
    if path not in _file_cache:
        with open(path, encoding='utf-8', errors='replace') as f:
            raw = f.read()
        _file_cache[path] = (raw, strip_cpp(raw))
    return _file_cache[path]


def resolve_include(inc, from_dir):
    for r in [from_dir] + INCLUDE_ROOTS:
        p = os.path.normpath(os.path.join(r, inc))
        if os.path.isfile(p):
            return p
    return None


def include_closure(path):
    seen, stack, missing = set(), [path], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        raw, _ = load(p)
        for inc in INC_RE.findall(raw):
            q = resolve_include(inc, os.path.dirname(p))
            if q is None:
                missing.add(inc)
            elif q not in seen:
                stack.append(q)
    return seen, missing


CALL_RE = re.compile(r'\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*?>)?\s*\(')
RJ_RE = re.compile(r'\brj_arith_[a-z0-9_]+')
INTERNAL_BRIDGE = {'mul_f32_compatibility_staged'}


def public_api():
    names = set()
    d = os.path.join(LIB, 'arith/include/rj_arith/detail')
    for f in sorted(os.listdir(d)):
        _, s = load(os.path.join(d, f))
        names.update(m.group(1) for m in re.finditer(r'\b(rj_arith_[a-z0-9_]+)\s*\(', s))
    return names


def suffix_of(name):
    m = re.search(r'_(gfx[0-9a-z]+)$', name)
    return m.group(1) if m else ''


# ---------------------------------------------------------------- main
def main():
    base_xml = os.path.join(MR, 'amdgpu_isa_cdna5.xml')
    delta_xml = os.path.join(MR, 'amdgpu_isa_cdna5_gfx1251_delta.xml')
    variants = os.path.join(MR, 'amdgpu_isa_cdna5_variants.json')
    inv = xml_inventory(base_xml)
    dinv = delta_inventory(delta_xml)
    with open(variants) as f:
        var = json.load(f)

    spec = Parser(base_xml, Cdna5Profile(), (delta_xml,)).parse()
    load_isa_variants(spec, variants)
    sem = derive_all_semantics(spec)
    classes = collections.defaultdict(list)  # name -> [(enc, class)]
    for enc in spec.inst_encodings:
        for ins in enc.insts:
            classes[ins.name].append((enc.enc_name, ins.fmt_name))

    pub = public_api()

    # ---- index generated exec TUs and everything they include
    exec_files = sorted(os.path.join(GEN, f) for f in os.listdir(GEN)
                        if re.match(r'.*_exec.*\.cpp$', f))
    defs_by_file = {}
    outside_refs = {}
    tu_visible = {}
    missing_includes = set()
    all_files = set()
    for tu in exec_files:
        inc, miss = include_closure(tu)
        missing_includes |= miss
        tu_visible[tu] = inc
        all_files |= inc
    for p in sorted(all_files):
        _, s = load(p)
        defs_by_file[p], outside_refs[p] = scan_defs(p, s)

    class_defs = collections.defaultdict(list)  # class -> [Def]
    for tu in exec_files:
        for d in defs_by_file[tu]:
            if '::' in d.qname:
                class_defs[d.qname.split('::')[-2]].append(d)

    # helper index (simple name -> defs) per visible set; free/member functions
    def helper_index(files):
        idx = collections.defaultdict(list)
        for p in files:
            for d in defs_by_file.get(p, []):
                if p.startswith(GEN) and '::' in d.qname:
                    continue  # generated-class methods: merged per class, never a helper
                idx[d.simple].append(d)
        return idx

    # Per-def local facts (independent of TU).
    local_rj = {}
    local_calls = {}
    local_bridge = {}
    for p, ds in defs_by_file.items():
        for d in ds:
            local_rj[id(d)] = frozenset(RJ_RE.findall(d.body)) & pub
            local_calls[id(d)] = frozenset(CALL_RE.findall(d.body))
            local_bridge[id(d)] = frozenset(b for b in INTERNAL_BRIDGE
                                            if re.search(r'\b' + b + r'\b', d.body))

    # Per visible-file-set: call graph + SCC-propagated reachable rj sets.
    graph_cache = {}

    def build_graph(tu):
        key = frozenset(tu_visible[tu])
        if key in graph_cache:
            return graph_cache[key]
        idx = helper_index(tu_visible[tu])
        nodes = [d for p in tu_visible[tu] for d in defs_by_file.get(p, [])]
        succ = {id(d): [h for c in local_calls[id(d)] for h in idx.get(c, []) if h is not d]
                for d in nodes}
        byid = {id(d): d for d in nodes}
        # iterative Tarjan
        index, low, onstack, stack, comp = {}, {}, set(), [], {}
        counter = [0]
        comps = []
        for root in nodes:
            r = id(root)
            if r in index:
                continue
            work = [(r, 0)]
            while work:
                v, pi = work.pop()
                if pi == 0:
                    index[v] = low[v] = counter[0]; counter[0] += 1
                    stack.append(v); onstack.add(v)
                recurse = False
                ss = succ[v]
                for k in range(pi, len(ss)):
                    w = id(ss[k])
                    if w not in index:
                        work.append((v, k + 1)); work.append((w, 0)); recurse = True; break
                    elif w in onstack:
                        low[v] = min(low[v], index[w])
                if recurse:
                    continue
                if low[v] == index[v]:
                    members = []
                    while True:
                        w = stack.pop(); onstack.discard(w); members.append(w)
                        if w == v:
                            break
                    for w in members:
                        comp[w] = len(comps)
                    comps.append(members)
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
        # comps are produced in reverse topological order (callees first)
        reach_rj, reach_br = [None] * len(comps), [None] * len(comps)
        for ci, members in enumerate(comps):
            rj, br = set(), set()
            for v in members:
                rj |= local_rj[v]; br |= local_bridge[v]
                for h in succ[v]:
                    cj = comp[id(h)]
                    if cj != ci:
                        rj |= reach_rj[cj]; br |= reach_br[cj]
            reach_rj[ci], reach_br[ci] = frozenset(rj), frozenset(br)
        res = (idx, comp, reach_rj, reach_br, byid)
        graph_cache[key] = res
        return res

    def closure(start_defs, tu):
        idx, comp, reach_rj, reach_br, byid = build_graph(tu)
        own = {id(d) for d in start_defs}
        direct, bridge = set(), set()
        via = collections.defaultdict(set)
        helpers_called = set()
        for d in start_defs:
            direct |= local_rj[id(d)]
            bridge |= local_bridge[id(d)]
            for c in local_calls[id(d)]:
                for h in idx.get(c, []):
                    if id(h) in own:
                        continue
                    ci = comp[id(h)]
                    if reach_rj[ci] or reach_br[ci]:
                        helpers_called.add((h.qname, rel(h.file), h.line))
                    for t in reach_rj[ci]:
                        via[t].add(f'{h.qname} ({rel(h.file)}:{h.line})')
                    bridge |= reach_br[ci]
        via = {k: sorted(v) for k, v in via.items() if k not in direct}
        return direct, via, bridge, helpers_called

    tu_of_class = {}
    for tu in exec_files:
        for d in defs_by_file[tu]:
            if '::' in d.qname:
                tu_of_class.setdefault(d.qname.split('::')[-2], tu)

    # ---- VOPD per-op extraction
    vopd_tu = os.path.join(GEN, 'vopd_exec.cpp')
    _, vs = load(vopd_tu)
    vopd_ops = {}
    for m in re.finditer(r'case\s+kVopd(\w+)\s*:\s*\{', vs):
        end = match_brace(vs, m.end() - 1)
        camel = m.group(1)
        snake = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', camel).upper()
        body = vs[m.end() - 1:end + 1]
        vopd_ops['V_DUAL_' + snake] = dict(
            rj=sorted(set(RJ_RE.findall(body)) & pub),
            line=vs.count('\n', 0, m.start()) + 1)

    # ---- WMMA scale: one class, runtime-selected entry
    wmma_scale_map = {
        'V_WMMA_SCALE_F32_16X16X128_F8F6F4': 'rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32',
        'V_WMMA_SCALE16_F32_16X16X128_F8F6F4': 'rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32',
        'V_WMMA_SCALE_F32_32X16X128_F4': 'rj_arith_v_wmma_scale_f32_32x16x128_f4_w32',
        'V_WMMA_SCALE16_F32_32X16X128_F4': 'rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32',
    }

    gfx1251_only = set(dinv)
    all_names = sorted(set(inv) | set(dinv) | set(classes))
    if set(vopd_ops) - set(inv):
        print('WARNING: VOPD cases without XML name:', sorted(set(vopd_ops) - set(inv)), file=sys.stderr)
    records = {}
    for name in all_names:
        x = inv.get(name) or dinv.get(name)
        rec = dict(
            in_base_xml=name in inv,
            gfx1251_delta_only=name in gfx1251_only,
            parser_injected=name not in inv and name not in dinv,
            functional_group=x['group'] if x else None,
            subgroups=x['subgroups'] if x else [],
            xml_encodings=sorted(set(x['encodings'])) if x else [],
            family=family(x['encodings']) if x else family([e for e, _ in classes[name]]),
            semantic_class=getattr(sem[name], 'semantic_class', None) if name in sem else None,
            handlers=[], rj_direct=[], rj_via_helpers={}, rj_internal_bridge=[],
            helpers=[], notes=[])
        if name.startswith('V_DUAL_'):
            op = vopd_ops.get(name)
            rec['handlers'] = [dict(encoding='VOPD', cpp_class='Vopd',
                                    file=rel(vopd_tu), line=op['line'] if op else None)]
            if op:
                rec['rj_direct'] = op['rj']
            else:
                rec['notes'].append('no case kVopd block found')
            rec['notes'].append('VOPD slot op dispatched in Vopd::execute_impl switch; '
                                'zero-move fast path execute_dual_zero_moves for MOV+MOV')
        elif name in wmma_scale_map:
            cls = 'VWmmaScaleF32Vop3px2'
            ds = class_defs.get(cls, [])
            d, v, b, hc = closure(ds, tu_of_class[cls])
            rec['handlers'] = [dict(encoding='VOP3PX2/VOP3PX3', cpp_class=cls,
                                    file=rel(ds[0].file), line=ds[0].line)]
            rec['rj_direct'] = [wmma_scale_map[name]]
            rec['notes'].append('one class for all 4 WMMA_SCALE forms; entry chosen by '
                                'wide/scale16 ternary; class references: ' + ', '.join(sorted(d)))
            rec['rj_via_helpers'] = v
            rec['helpers'] = sorted({h[0] for h in hc})
        else:
            alld, allv, allb, allh = set(), {}, set(), set()
            for enc, cls in classes.get(name, []):
                ds = class_defs.get(cls, [])
                if not ds:
                    rec['handlers'].append(dict(encoding=enc, cpp_class=cls, file=None, line=None))
                    rec['notes'].append(f'no execute body found for {cls}')
                    continue
                d, v, b, hc = closure(ds, tu_of_class[cls])
                rec['handlers'].append(dict(encoding=enc, cpp_class=cls, file=rel(ds[0].file),
                                            line=ds[0].line,
                                            methods=sorted(x.qname.split('::')[-1] for x in ds)))
                alld |= d
                for k, s in v.items():
                    allv.setdefault(k, set()).update(s)
                allb |= b
                allh |= {h[0] for h in hc}
            if not classes.get(name):
                rec['notes'].append('no generated class (parser emitted none)')
            rec['rj_direct'] = sorted(alld)
            rec['rj_via_helpers'] = {k: sorted(s) for k, s in sorted(allv.items()) if k not in alld}
            rec['rj_internal_bridge'] = sorted(allb)
            rec['helpers'] = sorted(allh)
        records[name] = rec

    # ---- per-instruction post-processing
    OTHER_ARCH = re.compile(r'_gfx(9\d*|90a|10\d*|11\d*)$')
    for name, rec in records.items():
        # gfx942/gfx950-suffixed refs reached only through shared helpers come from
        # if-constexpr / runtime-arch branches (e.g. execute_fmac64<OldCdna>).
        sus = {k: v for k, v in rec['rj_via_helpers'].items() if OTHER_ARCH.search(k)}
        rec['rj_via_helpers_other_arch_suspect'] = sus
        rec['rj_via_helpers'] = {k: v for k, v in rec['rj_via_helpers'].items() if k not in sus}
        allrj = set(rec['rj_direct']) | set(rec['rj_via_helpers'])
        # gfx1250 is wave32-only (cdna5/isa.h WF_SIZE_MAX = 32): drop w64 entries.
        rec['rj_wave32_reachable'] = sorted(x for x in allrj if not re.search(r'_w64(_|$)', x))
        refused, unimpl = False, False
        for h in rec['handlers']:
            for d in class_defs.get(h['cpp_class'], []):
                if 'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT' in d.body and 'report_instruction_execution_error' in d.body:
                    refused = True
                if 'UnimplementedInstruction' in d.body:
                    unimpl = True
        rec['refuses_bit_exact_strict'] = refused
        rec['reports_unimplemented_somewhere'] = unimpl
        if rec['rj_direct'] or rec['rj_via_helpers']:
            rec['status'] = 'rj_direct' if rec['rj_direct'] else 'rj_via_helpers_only'
        else:
            rec['status'] = 'no_rj'
        shapes = set()
        if rec['status'] == 'no_rj':
            for h in rec['handlers']:
                for d in class_defs.get(h['cpp_class'], []):
                    b = d.body
                    if re.search(r'\{\s*\}$', b.strip()) or re.fullmatch(r'\{\s*(\(void\)\s*wf;)?\s*\}', b.strip()):
                        shapes.add('empty_body')
                    if re.search(r'\b(acquire_data|set_data)\b', b):
                        shapes.add('memory_request_to_vm')
                    if re.search(r'\bwf\.pc\b|\bset_pc\b', b):
                        shapes.add('writes_pc')
        rec['no_rj_body_shapes'] = sorted(shapes)

    # ---- summary
    def counts(names):
        return dict(collections.Counter(records[n]['status'] for n in names))

    gfx1250_names = [n for n in records if records[n]['in_base_xml']]
    used_direct, used_via, used_w32 = set(), set(), set()
    for n in gfx1250_names:
        used_direct |= set(records[n]['rj_direct'])
        used_via |= set(records[n]['rj_via_helpers'])
        used_w32 |= set(records[n]['rj_wave32_reachable'])
    used_via -= used_direct
    used_any = used_direct | used_via
    delta_used = set()
    for n in records:
        if records[n]['gfx1251_delta_only']:
            delta_used |= set(records[n]['rj_direct']) | set(records[n]['rj_via_helpers'])

    def suffix_hist(names):
        return dict(collections.Counter(suffix_of(x) or '(none)' for x in names).most_common())

    def base_op(x):
        return re.sub(r'_w(32|64)(?=_|$)', '', x)

    pub_1250 = {x for x in pub if x.endswith('_gfx1250')}
    by_family = collections.defaultdict(list)
    by_group = collections.defaultdict(list)
    for n in gfx1250_names:
        by_family[records[n]['family']].append(n)
        by_group[records[n]['functional_group']].append(n)

    arith_inc = os.path.join(LIB, 'arith/include')
    file_scope_refs = {rel(p): sorted({f'{t}@{ln}' for t, ln in v if t in pub})
                       for p, v in outside_refs.items()
                       if not p.startswith(arith_inc) and {t for t, _ in v} & pub}
    alu = [n for n in gfx1250_names if records[n]['functional_group'] in ('SALU', 'VALU')]

    summary = dict(
        checkout=ROOT,
        xml=dict(base_instruction_elements=len(inv),
                 gfx1251_delta_instruction_elements=len(dinv),
                 gfx1251_delta_names=sorted(dinv),
                 parser_injected=[n for n in records if records[n]['parser_injected']],
                 parser_generated_classes=sum(len(v) for v in classes.values()),
                 functional_groups_base=dict(collections.Counter(v['group'] for v in inv.values())),
                 functional_subgroups_base=dict(collections.Counter(
                     f"{v['group']}/{'+'.join(v['subgroups'])}" for v in inv.values())),
                 families_base=dict(collections.Counter(family(v['encodings']) for v in inv.values())),
                 families_delta=dict(collections.Counter(family(v['encodings']) for v in dinv.values())),
                 variants=var.get('variants')),
        gfx1250=dict(
            instructions=len(gfx1250_names),
            by_group={g: dict(total=len(v), **counts(v)) for g, v in sorted(by_group.items(), key=lambda kv: str(kv[0]))},
            by_family={f: dict(total=len(v), **counts(v)) for f, v in sorted(by_family.items())},
            alu_total=len(alu), alu_status=counts(alu),
            alu_no_rj=sorted(n for n in alu if records[n]['status'] == 'no_rj'),
            alu_via_helpers_only=sorted(n for n in alu if records[n]['status'] == 'rj_via_helpers_only'),
            non_alu_with_rj=sorted(n for n in gfx1250_names if records[n]['functional_group'] not in ('SALU', 'VALU')
                                   and records[n]['status'] != 'no_rj'),
            refuses_bit_exact_strict=sorted(n for n in gfx1250_names if records[n]['refuses_bit_exact_strict']),
            distinct_rj_symbols_any=len(used_any),
            distinct_rj_symbols_direct=len(used_direct),
            distinct_rj_symbols_via_helpers_only=sorted(used_via),
            distinct_rj_symbols_wave32_reachable=len(used_w32),
            distinct_rj_base_ops_any=len({base_op(x) for x in used_any}),
            any_suffix_hist=suffix_hist(used_any),
            wave32_suffix_hist=suffix_hist(used_w32),
            other_arch_symbols_referenced=sorted(x for x in used_any if OTHER_ARCH.search(x)),
            public_api_total=len(pub),
            public_gfx1250_total=len(pub_1250),
            public_gfx1250_used_direct=len(pub_1250 & used_direct),
            public_gfx1250_used_any=len(pub_1250 & used_any),
            public_gfx1250_unused=sorted(pub_1250 - used_any),
            gfx1251_delta_rj=sorted(delta_used),
        ),
        rj_refs_outside_function_bodies=file_scope_refs,
        missing_includes=sorted(missing_includes),
        limitations=[
            'Regex/scope scanner, not a C++ front end: overloads and templates are merged by simple name, '
            'so rj_via_helpers over-approximates (bool/if-constexpr parameters select one entry at run time, '
            'e.g. execute_read_lane, execute_swap, execute_literal_fma64<Multiply>).',
            'Other-arch (gfx9xx/10xx/11xx) symbols reached only via helpers are split into '
            'rj_via_helpers_other_arch_suspect and excluded from the counts.',
            'Only headers reachable via #include from the generated *_exec*.cpp TUs are indexed; out-of-line '
            'VM code (.cpp under vm/) is not followed (rj_arith refs there: vm/amdgpu/arithmetic_policy.cpp, '
            'vm/graphics/bvh_intersection.cpp).',
            'Virtual dispatch, function-pointer tables and callbacks stored in objects are not followed.',
            'rj_direct lists every rj_arith token in the class bodies, including w32/w64 pairs and '
            'alternatives picked at run time (wave size, operand form, semantics mode).',
            'Mapping is per mnemonic: all generated encodings (VOP1+VOP3, VOPC+VOP3, ...) are unioned.',
        ],
    )
    with open(OUT, 'w') as f:
        json.dump(dict(summary=summary, instructions=records, vopd_ops=vopd_ops), f, indent=1, sort_keys=False)
    json.dump(summary, sys.stdout, indent=1)


if __name__ == '__main__':
    main()
