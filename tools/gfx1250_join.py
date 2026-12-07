#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M7: join the gfx1250 (CDNA5) instruction set with rj-arith.

Writes one JSON object per instruction (JSONL): every instruction of the CDNA5
MR-ISA XML, of the gfx1251 delta, and every instruction the amdisa parser
injects, each flagged. A record lists the rocjitsu handler classes, the
rj_arith_* entry points they reach directly or through shared helpers, a static
class, and the parts of the semantics the VM performs itself.

Usage: gfx1250_join.py [--lock PATH] [--discrepancy-dir DIR]
                       RS_DIR ENTRY_POINTS_JSONL OUT_JSONL
  RS_DIR is the pinned rocm-systems checkout. Needs the amdisa generator
  environment: ~/venv-amdisa-gen/bin/python -I tools/gfx1250_join.py ...
  --lock defaults to inventory/upstream.lock.json and --discrepancy-dir to
  inventory/db/discrepancies of this repository. Writes M7.jsonl there; an
  explanation in M7.explanations.json ({"M7:<subject>": {"issue", "explanation"}})
  is attached only while its issue text matches the row exactly.

Method (static, regex based; promoted from tools/prototypes/gfx1250_rjarith_map.py):
  * Inventory: <Instructions> of amdgpu_isa_cdna5.xml and the gfx1251 delta.
    amdisa.Parser(Cdna5Profile) maps each instruction to its generated C++
    classes (Instruction.fmt_name per encoding). V_DUAL_* map to the per-op
    `case kVopd...` blocks of the hand-templated Vopd class; the four
    V_WMMA_SCALE* forms share VWmmaScaleF32Vop3px2.
  * Function bodies come from a scope-tracking scanner over comment- and
    string-stripped sources; only namespace- and class-scope definitions are
    indexed.
  * rj_direct: rj_arith_* tokens (header-declared functions) in the class
    bodies. rj_via_helpers: closure over calls to helpers defined in headers
    reachable through the TU's #include graph, by simple name, so overloads and
    template/if-constexpr branches are merged (an over-approximation). Other-
    architecture entries reached only through helpers go to
    rj_via_helpers_other_arch_suspect. gfx1250 is wave32-only, so
    rj_wave32_reachable drops _w64 entries.
  * class_static: rj-arith if anything is reached. Otherwise vm-arith for
    SALU/VALU handlers that write the PC, access hwreg or read a timer, and for
    VMEM handlers that set an AtomicOp. A SALU/VALU handler is non-arith only if
    every method body (or the execute_shared.h helper it solely delegates to)
    has a proven no-result shape (NO_RESULT_SHAPES: empty, report-only,
    scheduling-only), cited in class_reason; otherwise it is unclassified.
    Every other memory, wave-control, branch, message and trap handler is
    non-arith.
  * vm_partial_aspects: code patterns in the class bodies and in the
    execute_shared.h helpers they delegate to, cited in notes. operand-decoding
    comes from the MR-ISA operand types that admit inline constants or literals
    (VGPR MSB indexing applies to every VGPR operand and is not recorded).
"""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ALU_GROUPS = ('SALU', 'VALU')
NON_ARITH_GROUPS = ('VMEM', 'SMEM', 'WAVE_CONTROL', 'BRANCH', 'MESSAGE', 'TRAP')
ASPECTS = ('operand-decoding', 'dpp-routing', 'dpp-abs-neg', 'write-masking', 'scc-vcc-write',
           'exec-write', 'vopd-commit', 'wmma-gather', 'hwreg', 'pc', 'atomic-arith', 'timer')
ATOMIC_OP = re.compile(r'\bAtomicOp::(?!NONE\b)([A-Z0-9_]+)')
BODY_ASPECTS = [
    ('dpp-routing', re.compile(r'\bamdgpu::dpp::(?:make_dpp_plan|apply_dpp8?)\s*\(')),
    ('dpp-abs-neg', re.compile(r'\bamdgpu::dpp::apply_source_modifiers\s*\(')),
    ('write-masking', re.compile(r'\b(?:ScopedVgprWriteMask|dpp_compare_result)\b')),
    ('scc-vcc-write', re.compile(r'\b(?:write_scc|set_vcc_mask|write_wave_mask_scalar)\s*\(')),
    ('exec-write', re.compile(r'\b(?:set_exec|write_exec\w*)\s*\(')),
    ('vopd-commit', re.compile(r'\bamdgpu::arith::execute_dual_(?:pair|zero_moves)\b')),
    ('wmma-gather', re.compile(r'\bamdgpu::arith::exec_(?:dense_fp|sparse)_matrix\b')),
    ('hwreg', re.compile(r'\b(?:read|write)_hwreg_field\s*\(')),
    ('pc', re.compile(r'\bwf\.pc\s*[+-]?=(?!=)')),
    ('timer', re.compile(r'\bglobal_time\s*\(')),
    ('atomic-arith', ATOMIC_OP),
]
# Shared code the aspects rely on, located by regex (paths relative to rocjitsu/src/rocjitsu).
SITES = {
    'dpp-routing': ('isa/arch/amdgpu/shared/dpp_sdwa_ops.h', r'DppPlan make_dpp_plan\('),
    'dpp-abs-neg': ('isa/arch/amdgpu/shared/dpp_sdwa_ops.h',
                    r'inline void apply_source_modifiers\(const Operand'),
    'write-masking': ('isa/arch/amdgpu/shared/dpp_sdwa_ops.h', r'class ScopedVgprWriteMask\b'),
    'vopd-commit': ('isa/arch/amdgpu/shared/rj_arith_vopd_exec.h', r'void execute_dual_pair\('),
    'wmma-gather': ('isa/arch/amdgpu/shared/rj_arith_dense_matrix_exec.h',
                    r'void exec_dense_fp_matrix\('),
    'wmma-gather:sparse': ('isa/arch/amdgpu/shared/rj_arith_dense_matrix_exec.h',
                           r'void exec_sparse_matrix\('),
    'hwreg': ('vm/amdgpu/hwreg.h', r'HwregAccessResult read_hwreg_field\('),
    'atomic:int': ('vm/amdgpu/atomic_op.h', r'apply_int_atomic\(AtomicOp op'),
    'atomic:fp': ('isa/arch/amdgpu/shared/fp_mode.h', r'^Bits atomic_scalar\('),
    'atomic:packed': ('isa/arch/amdgpu/shared/fp_mode.h', r'atomic_add_packed_16\(uint32_t'),
    'atomic:counter': ('vm/amdgpu/memory_pipeline.cpp',
                       r'AtomicOp::APPEND \? old_val \+ active_count'),
    'atomic:barrier': ('vm/amdgpu/lds_barrier_cell.h',
                       r'uint64_t lds_barrier_cell_update_arrive\('),
    'operand:scalar': ('isa/arch/amdgpu/shared/scalar_operand_resolve.h',
                       r'inline uint32_t resolve_src_scalar\(const Wavefront'),
    'operand:inline-float': ('isa/arch/amdgpu/shared/scalar_operand_resolve.h',
                             r'^resolve_lane_inline_float_statically\('),
    'operand:literal': ('isa/arch/amdgpu/generated/cdna5/operand_exec.cpp',
                        r'if \(has_literal64_\)'),
}
ATOMIC_SITE = {'FADD': 'atomic:fp', 'FMIN': 'atomic:fp', 'FMAX': 'atomic:fp',
               'FCMPSWAP': 'atomic:fp', 'PK_ADD_F16': 'atomic:packed',
               'PK_ADD_BF16': 'atomic:packed', 'APPEND': 'atomic:counter',
               'CONSUME': 'atomic:counter', 'BARRIER_ARRIVE': 'atomic:barrier'}
# Statement shapes that prove a handler without rj-arith has no architectural result. A
# body (or the execute_shared.h helper it solely delegates to) matches a shape when every
# top-level statement fully matches one of its patterns and none calls write_*/set_*.
NO_RESULT_SHAPES = {
    'empty_body': ('empty body', []),
    'report_only': ('only reports an instruction execution error',
                    [r'wf\.report_instruction_execution_error\(.*\)']),
    'scheduling_only': ('scheduling only (sleep request and yield), no architectural register '
                        'or memory result',
                        [r'constexpr \w+ \w+ = \w+', r'wf\.issue_sleep_with_credit\(.*\)',
                         r'wf\.cu\(\)\.request_functional_yield\(\)']),
}
WRITES = re.compile(r'\b(?:write_\w+|set_\w+)\s*\(|\bwf\.pc\s*[+-]?=(?!=)')
DELEGATE = re.compile(r'\bamdgpu::(execute_\w+)\s*\(')
SOLE_DELEGATION = re.compile(r'amdgpu::execute_\w+\(\*this, wf\)')
INTERNAL_BRIDGE = {'mul_f32_compatibility_staged': 'rocjitsu::arith::mul_f32_compatibility_staged'}
OTHER_ARCH = re.compile(r'_gfx(9\d*|90a|10\d*|11\d*)$')
WMMA_SCALE_CLASS = 'VWmmaScaleF32Vop3px2'
WMMA_SCALE = {
    'V_WMMA_SCALE_F32_16X16X128_F8F6F4': 'rj_arith_v_wmma_scale_f32_16x16x128_f8f6f4_w32',
    'V_WMMA_SCALE16_F32_16X16X128_F8F6F4': 'rj_arith_v_wmma_scale16_f32_16x16x128_f8f6f4_w32',
    'V_WMMA_SCALE_F32_32X16X128_F4': 'rj_arith_v_wmma_scale_f32_32x16x128_f4_w32',
    'V_WMMA_SCALE16_F32_32X16X128_F4': 'rj_arith_v_wmma_scale16_f32_32x16x128_f4_w32',
}
# Counts established by the 2026-12-07 survey (SPEC 7.4, plan Task 7).
EXPECTED = {
    'base_instructions': 1325, 'gfx1251_delta': 9, 'parser_injected': ['V_PERMLANE64_B32'],
    'groups': {'VALU': 673, 'SALU': 212, 'VMEM': 362, 'SMEM': 28, 'WAVE_CONTROL': 21,
               'BRANCH': 16, 'MESSAGE': 11, 'TRAP': 2},
    'alu': 885, 'alu_rj_arith': 872, 'alu_rj_call_sites': 860, 'alu_rj_helpers_only': 12,
    'alu_pc': ['S_ADD_PC_I64', 'S_CALL_I64', 'S_SET_PC_I64', 'S_SWAP_PC_I64'],
    'alu_hwreg': ['S_GETREG_B32', 'S_SETREG_B32', 'S_SETREG_IMM32_B32'],
    'alu_timer': ['S_GET_SHADER_CYCLES_U64'],
    'alu_empty_bodies': ['S_ALLOC_VGPR', 'S_CODE_END', 'S_SLEEP_VAR', 'V_NOP', 'V_PIPEFLUSH'],
    'non_alu': 440,
    'non_alu_rj_arith': ['DS_BPERMUTE_B32', 'DS_BPERMUTE_FI_B32', 'DS_PERMUTE_B32',
                         'DS_SWIZZLE_B32'],
    'vmem_atomics_vm_arith': 196, 'refuses_strict': 52,
    # Survey wording: "863 at call sites (586/231/44/2), 873 including helper over-approximation".
    'wave32_base_call_sites': [863, {'(none)': 586, 'gfx1250': 231, 'gfx12': 44, 'gfx942': 2}],
    'wave32_base_with_helpers': 873,
}


# ---------------------------------------------------------------- upstream tree
class Upstream:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.lib = os.path.join(self.root, 'emulation/rocjitsu/lib')
        self.mr = os.path.join(self.root, 'shared/machine-readable-isa/isa')
        self.src = os.path.join(self.lib, 'rocjitsu/src/rocjitsu')
        self.gen = os.path.join(self.src, 'isa/arch/amdgpu/generated/cdna5')
        self.shared_exec = os.path.join(self.src,
                                        'isa/arch/amdgpu/generated/shared/execute_shared.h')
        self.include_roots = [os.path.join(self.lib, p) for p in (
            'rocjitsu/src', 'rocjitsu/include', 'arith/include', 'util/include', 'cpu/include',
            'simdojo/include')]
        self._files = {}

    def rel(self, path):
        return os.path.relpath(path, self.root)

    def load(self, path):
        """(raw text, comment/string/preprocessor-stripped text)."""
        if path not in self._files:
            with open(path, encoding='utf-8', errors='replace') as f:
                raw = f.read()
            self._files[path] = (raw, strip_cpp(raw))
        return self._files[path]

    def locate(self, relpath, pattern):
        path = os.path.join(self.src, relpath)
        if not os.path.isfile(path):
            return None
        raw, _ = self.load(path)
        m = re.search(pattern, raw, re.M)
        return f'{self.rel(path)}:{raw.count(chr(10), 0, m.start()) + 1}' if m else None

    def include_closure(self, path):
        seen, stack, missing = set(), [path], set()
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            raw, _ = self.load(p)
            for inc in INC_RE.findall(raw):
                q = self.resolve_include(inc, os.path.dirname(p))
                if q is None:
                    missing.add(inc)
                elif q not in seen:
                    stack.append(q)
        return seen, missing

    def resolve_include(self, inc, from_dir):
        for r in [from_dir] + self.include_roots:
            p = os.path.normpath(os.path.join(r, inc))
            if os.path.isfile(p):
                return p
        return None

    def public_api(self):
        names = set()
        d = os.path.join(self.lib, 'arith/include/rj_arith/detail')
        for f in sorted(os.listdir(d)):
            _, s = self.load(os.path.join(d, f))
            names.update(m.group(1) for m in re.finditer(r'\b(rj_arith_[a-z0-9_]+)\s*\(', s))
        return names

    def head_commit(self):
        try:
            return subprocess.run(['git', '-C', self.root, 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None


# ---------------------------------------------------------------- MR-ISA XML
def xml_inventory(path, delta=False):
    root = ET.parse(path).getroot()
    insts = root.iter('Instruction') if delta else \
        root.find('ISA').find('Instructions').findall('Instruction')
    out = {}
    for i in insts:
        name = i.findtext('InstructionName')
        encs = [e.findtext('EncodingName') for e in i.iter('InstructionEncoding')]
        g = i.find('FunctionalGroup')
        operands = set()
        for o in i.iter('Operand'):
            otype = o.findtext('OperandType')
            if o.get('Input') == 'true' and o.get('IsImplicit') != 'true' and otype:
                operands.add((o.findtext('FieldName') or '?').lower() + ':' + otype)
        out[name] = dict(encodings=encs, group=g.findtext('Name') if g is not None else None,
                         subgroups=[s.text for s in g.iter('Subgroup')] if g is not None else [],
                         operands=sorted(operands))
    return out


def decoded_operand_types(path):
    """Operand types whose predefined values (through subtypes) admit inline constants or
    literals."""
    root = ET.parse(path).getroot()
    types = {}
    for t in root.find('ISA').find('OperandTypes'):
        names = [v.findtext('Name') or '' for v in t.iter('PredefinedValue')]
        types[t.findtext('OperandTypeName')] = (names, [s.text for s in t.iter('Subtype')])

    def constant(n):
        return n.startswith('SRC_LITERAL') or re.fullmatch(r'-?\d+(\.\d+)?', n) is not None

    def admits(name, seen):
        if name in seen or name not in types:
            return False
        seen.add(name)
        names, subs = types[name]
        return any(constant(n) for n in names) or any(admits(s, seen) for s in subs)

    return {t for t in types if admits(t, set())}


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


# An instruction is reported under its most specific native encoding family;
# VOP3 forms of VOP1/VOP2/VOPC are promotions.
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
            out.append(c)
            i += 1
            at_line_start = True
            continue
        if src.startswith('//', i):
            k = src.find('\n', i)
            k = n if k < 0 else k
            out.append(' ' * (k - i))
            i = k
            continue
        if src.startswith('/*', i):
            k = src.find('*/', i + 2)
            k = n if k < 0 else k + 2
            out.append(re.sub(r'[^\n]', ' ', src[i:k]))
            i = k
            continue
        m = re.match(r'R"([^(\s]*)\(', src[i:i + 20])
        if m and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == '_')):
            end = src.find(')' + m.group(1) + '"', i)
            end = n if end < 0 else end + len(m.group(1)) + 2
            out.append('""' + re.sub(r'[^\n]', ' ', src[i + 2:end]))
            i = end
            continue
        if c == '"' or (c == "'" and not (i > 0 and src[i - 1].isalnum())):
            k = i + 1
            while k < n and src[k] != c:
                k += 2 if src[k] == '\\' else 1
            out.append(c + re.sub(r'[^\n]', ' ', src[i + 1:k]) + c)
            i = k + 1
            continue
        out.append(c)
        i += 1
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
INC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
CALL_RE = re.compile(r'\b([A-Za-z_]\w*)\s*(?:<[^;{}()]*?>)?\s*\(')
RJ_RE = re.compile(r'\brj_arith_[a-z0-9_]+')


def function_name_of_head(head):
    """Qualified name if the statement head looks like a function definition."""
    depth = 0
    for k, ch in enumerate(head):
        if ch == '(':
            if depth == 0:
                m = IDENT_BEFORE.search(head[:k])
                if not m:
                    return None
                qn = re.sub(r'\s+', '', m.group(1))
                simple = qn.split('::')[-1]
                if simple in SKIP_NAMES or re.search(r'\boperator\s*\S*$', head[:k]):
                    close = match_brace(head, k, '(', ')')
                    return function_name_of_head(head[close + 1:]) if simple != 'operator' else None
                if re.search(r'(?<![=!<>])=(?!=)', head[:m.start()]):
                    return None  # initializer, not a definition
                return qn
            depth += 1
        elif ch == ')':
            depth -= 1
    return None


class Def:
    __slots__ = ('file', 'qname', 'simple', 'line', 'body', 'body_line')

    def __init__(self, file, qname, line, body, body_line):
        self.file, self.qname, self.line = file, qname, line
        self.body, self.body_line = body, body_line
        self.simple = qname.split('::')[-1]

    def line_of(self, pos):
        return self.body_line + self.body.count('\n', 0, pos)


def scan_defs(path, text):
    """Index namespace/class-scope function definitions; also return rj_arith
    tokens found outside any function body (tables, file-scope indirection)."""
    defs, outside = [], []
    i, n, last = 0, len(text), 0

    def line_of(pos):
        return text.count('\n', 0, pos) + 1

    while i < n:
        c = text[i]
        if c in ';}':
            for m in RJ_RE.finditer(text[last:i]):
                outside.append((m.group(0), line_of(last + m.start())))
            last = i + 1
            i += 1
            continue
        if c == '{':
            head = text[last:i]
            stripped = head.strip()
            if (re.search(r'\bnamespace\b[\w:\s]*$', stripped) or
                    re.search(r'\bextern\s*""\s*$', stripped)):
                last = i + 1
                i += 1
                continue
            qn = function_name_of_head(stripped)
            if qn is None and CLASS_RE.search(stripped) and '=' not in stripped:
                last = i + 1
                i += 1
                continue  # descend into class scope
            end = match_brace(text, i)
            if qn is not None:
                defs.append(Def(path, qn, line_of(last + len(head) - len(head.lstrip())),
                                text[i:end + 1], line_of(i)))
            else:
                for m in RJ_RE.finditer(text[last:end + 1]):
                    outside.append((m.group(0), line_of(last + m.start())))
            i = end + 1
            last = i
            continue
        i += 1
    return defs, outside


# ---------------------------------------------------------------- handler index
class Index:
    """Definitions visible from the generated CDNA5 exec TUs and their call graph."""

    def __init__(self, up):
        self.up = up
        self.pub = up.public_api()
        self.exec_files = sorted(os.path.join(up.gen, f) for f in os.listdir(up.gen)
                                 if re.match(r'.*_exec.*\.cpp$', f))
        self.defs_by_file, self.outside_refs, self.tu_visible = {}, {}, {}
        self.missing_includes = set()
        files = set()
        for tu in self.exec_files:
            inc, miss = up.include_closure(tu)
            self.missing_includes |= miss
            self.tu_visible[tu] = inc
            files |= inc
        for p in sorted(files):
            self.defs_by_file[p], self.outside_refs[p] = scan_defs(p, up.load(p)[1])
        self.class_defs = collections.defaultdict(list)
        self.tu_of_class = {}
        for tu in self.exec_files:
            for d in self.defs_by_file[tu]:
                if '::' in d.qname:
                    cls = d.qname.split('::')[-2]
                    self.class_defs[cls].append(d)
                    self.tu_of_class.setdefault(cls, tu)
        self.local_rj, self.local_calls, self.local_bridge = {}, {}, {}
        for ds in self.defs_by_file.values():
            for d in ds:
                self.local_rj[id(d)] = frozenset(RJ_RE.findall(d.body)) & self.pub
                self.local_calls[id(d)] = frozenset(CALL_RE.findall(d.body))
                self.local_bridge[id(d)] = frozenset(
                    q for b, q in INTERNAL_BRIDGE.items() if re.search(r'\b' + b + r'\b', d.body))
        self.graphs = {}

    def helper_index(self, files):
        idx = collections.defaultdict(list)
        for p in files:
            for d in self.defs_by_file.get(p, []):
                if p.startswith(self.up.gen) and '::' in d.qname:
                    continue  # generated-class methods are merged per class, never helpers
                idx[d.simple].append(d)
        return idx

    def graph(self, tu):
        """Helper index, SCC map and per-SCC reachable rj/bridge sets for a TU's visible files."""
        key = frozenset(self.tu_visible[tu])
        if key in self.graphs:
            return self.graphs[key]
        idx = self.helper_index(self.tu_visible[tu])
        nodes = [d for p in self.tu_visible[tu] for d in self.defs_by_file.get(p, [])]
        succ = {id(d): [h for c in self.local_calls[id(d)] for h in idx.get(c, []) if h is not d]
                for d in nodes}
        index, low, onstack, stack, comp, comps = {}, {}, set(), [], {}, []
        counter = 0
        for root in nodes:  # iterative Tarjan; SCCs come out callees first
            if id(root) in index:
                continue
            work = [(id(root), 0)]
            while work:
                v, pi = work.pop()
                if pi == 0:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    onstack.add(v)
                recurse = False
                for k in range(pi, len(succ[v])):
                    w = id(succ[v][k])
                    if w not in index:
                        work.append((v, k + 1))
                        work.append((w, 0))
                        recurse = True
                        break
                    if w in onstack:
                        low[v] = min(low[v], index[w])
                if recurse:
                    continue
                if low[v] == index[v]:
                    members = []
                    while True:
                        w = stack.pop()
                        onstack.discard(w)
                        members.append(w)
                        if w == v:
                            break
                    for w in members:
                        comp[w] = len(comps)
                    comps.append(members)
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
        reach_rj, reach_br = [None] * len(comps), [None] * len(comps)
        for ci, members in enumerate(comps):
            rj, br = set(), set()
            for v in members:
                rj |= self.local_rj[v]
                br |= self.local_bridge[v]
                for h in succ[v]:
                    cj = comp[id(h)]
                    if cj != ci:
                        rj |= reach_rj[cj]
                        br |= reach_br[cj]
            reach_rj[ci], reach_br[ci] = frozenset(rj), frozenset(br)
        self.graphs[key] = (idx, comp, reach_rj, reach_br)
        return self.graphs[key]

    def closure(self, start_defs, tu):
        idx, comp, reach_rj, reach_br = self.graph(tu)
        own = {id(d) for d in start_defs}
        direct, bridge, via, helpers = set(), set(), collections.defaultdict(set), set()
        for d in start_defs:
            direct |= self.local_rj[id(d)]
            bridge |= self.local_bridge[id(d)]
            for c in self.local_calls[id(d)]:
                for h in idx.get(c, []):
                    if id(h) in own:
                        continue
                    ci = comp[id(h)]
                    if reach_rj[ci] or reach_br[ci]:
                        helpers.add(h.qname)
                    for t in reach_rj[ci]:
                        via[t].add(f'{h.qname} ({self.up.rel(h.file)}:{h.line})')
                    bridge |= reach_br[ci]
        via = {k: v for k, v in via.items() if k not in direct}
        return direct, via, bridge, helpers

    def delegates(self, d):
        """execute_shared.h helpers a class body calls as amdgpu::execute_*(...)."""
        idx = self.graph(self.tu_of_class[d.qname.split('::')[-2]])[0]
        return [h for name in DELEGATE.findall(d.body) for h in idx.get(name, [])
                if h.file == self.up.shared_exec]


# ---------------------------------------------------------------- join
def join(up, ix):
    sys.path.insert(0, os.path.join(up.lib, 'python'))
    from amdisa import Parser, Cdna5Profile, load_isa_variants, derive_all_semantics

    base_xml = os.path.join(up.mr, 'amdgpu_isa_cdna5.xml')
    delta_xml = os.path.join(up.mr, 'amdgpu_isa_cdna5_gfx1251_delta.xml')
    inv, dinv = xml_inventory(base_xml), xml_inventory(delta_xml, delta=True)
    spec = Parser(base_xml, Cdna5Profile(), (delta_xml,)).parse()
    with open(os.path.join(up.mr, 'amdgpu_isa_cdna5_variants.json')) as f:
        variants = json.load(f)
    load_isa_variants(spec, os.path.join(up.mr, 'amdgpu_isa_cdna5_variants.json'))
    sem = derive_all_semantics(spec)
    classes = collections.defaultdict(list)  # name -> [(encoding, class)]
    parser_operands = collections.defaultdict(set)
    for enc in spec.inst_encodings:
        for ins in enc.insts:
            classes[ins.name].append((enc.enc_name, ins.fmt_name))
            parser_operands[ins.name] |= {f'{o.name}:{o.operand_type}' for o in ins.operands
                                          if o.is_input and not o.is_implicit}

    vopd_tu = os.path.join(up.gen, 'vopd_exec.cpp')
    vs = up.load(vopd_tu)[1]
    vopd_ops, problems = {}, []
    for m in re.finditer(r'case\s+kVopd(\w+)\s*:\s*\{', vs):
        snake = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', m.group(1)).upper()
        body = vs[m.end() - 1:match_brace(vs, m.end() - 1) + 1]
        vopd_ops['V_DUAL_' + snake] = dict(rj=sorted(set(RJ_RE.findall(body)) & ix.pub),
                                          line=vs.count('\n', 0, m.start()) + 1)

    for name in sorted(set(vopd_ops) - set(inv) - set(dinv)):
        problems.append((f'vopd-case:{name}', f'case kVopd block at {up.rel(vopd_tu)}:'
                         f'{vopd_ops[name]["line"]} has no MR-ISA instruction named {name}'))
    for name in sorted(set(WMMA_SCALE) - set(inv) - set(dinv)):
        problems.append((f'wmma-scale-name:{name}',
                         'hard-coded WMMA_SCALE instruction is not in the MR-ISA XML'))

    records = {}
    for name in sorted(set(inv) | set(dinv) | set(classes)):
        x = inv.get(name) or dinv.get(name)
        rec = dict(
            instruction=name, upstream_commit=None,
            in_base_xml=name in inv, gfx1251_delta_only=name in dinv,
            parser_injected=name not in inv and name not in dinv,
            functional_group=x['group'] if x else None,
            subgroups=x['subgroups'] if x else [],
            xml_encodings=sorted(set(x['encodings'])) if x else [],
            family=family(x['encodings']) if x else family([e for e, _ in classes[name]]),
            semantic_class=getattr(sem[name], 'semantic_class', None) if name in sem else None,
            handlers=[], rj_direct=[], rj_via_helpers={}, rj_internal_bridge=[], helpers=[],
            notes=[])
        rec['_operands'] = x['operands'] if x else sorted(parser_operands[name])
        if name.startswith('V_DUAL_'):
            op = vopd_ops.get(name)
            rec['handlers'] = [dict(encoding='VOPD', cpp_class='Vopd', file=up.rel(vopd_tu),
                                    line=op['line'] if op else None)]
            if op:
                rec['rj_direct'] = op['rj']
            else:
                rec['notes'].append('no case kVopd block found')
            rec['notes'].append('VOPD slot op dispatched in Vopd::execute_impl switch; '
                                'zero-move fast path execute_dual_zero_moves for MOV+MOV')
        elif name in WMMA_SCALE:
            cls = WMMA_SCALE_CLASS
            ds = ix.class_defs.get(cls, [])
            if not ds:
                rec['handlers'] = [dict(encoding='VOP3PX2/VOP3PX3', cpp_class=cls, file=None,
                                        line=None)]
                problems.append((f'wmma-scale-class:{name}', f'class {cls} has no execute body'))
            else:
                d, v, _, hc = ix.closure(ds, ix.tu_of_class[cls])
                rec['handlers'] = [dict(encoding='VOP3PX2/VOP3PX3', cpp_class=cls,
                                        file=up.rel(ds[0].file), line=ds[0].line)]
                if WMMA_SCALE[name] in d:
                    rec['rj_direct'] = [WMMA_SCALE[name]]
                else:
                    problems.append((f'wmma-scale-entry:{name}', f'class {cls} does not reference '
                                     f'{WMMA_SCALE[name]}; it references {sorted(d)}'))
                rec['notes'].append('one class for all 4 WMMA_SCALE forms; entry chosen by '
                                    'wide/scale16 ternary; class references: ' +
                                    ', '.join(sorted(d)))
                rec['rj_via_helpers'] = {k: sorted(s) for k, s in sorted(v.items())}
                rec['helpers'] = sorted(hc)
        else:
            alld, allv, allb, allh = set(), {}, set(), set()
            for enc, cls in classes.get(name, []):
                ds = ix.class_defs.get(cls, [])
                if not ds:
                    rec['handlers'].append(dict(encoding=enc, cpp_class=cls, file=None, line=None))
                    rec['notes'].append(f'no execute body found for {cls}')
                    continue
                d, v, b, hc = ix.closure(ds, ix.tu_of_class[cls])
                rec['handlers'].append(dict(encoding=enc, cpp_class=cls, file=up.rel(ds[0].file),
                                            line=ds[0].line,
                                            methods=sorted(x.qname.split('::')[-1] for x in ds)))
                alld |= d
                for k, s in v.items():
                    allv.setdefault(k, set()).update(s)
                allb |= b
                allh |= hc
            if not classes.get(name):
                rec['notes'].append('no generated class (parser emitted none)')
            rec['rj_direct'] = sorted(alld)
            rec['rj_via_helpers'] = {k: sorted(s) for k, s in sorted(allv.items()) if k not in alld}
            rec['rj_internal_bridge'] = sorted(allb)
            rec['helpers'] = sorted(allh)
        records[name] = rec

    for rec in records.values():
        # Other-arch entries reached only through shared helpers come from
        # if-constexpr / runtime-arch branches (e.g. execute_fmac64<OldCdna>).
        sus = {k: v for k, v in rec['rj_via_helpers'].items() if OTHER_ARCH.search(k)}
        rec['rj_via_helpers_other_arch_suspect'] = sus
        rec['rj_via_helpers'] = {k: v for k, v in rec['rj_via_helpers'].items() if k not in sus}
        allrj = set(rec['rj_direct']) | set(rec['rj_via_helpers'])
        # gfx1250 is wave32-only (cdna5/isa.h WF_SIZE_MAX = 32): drop w64 entries.
        rec['rj_wave32_reachable'] = sorted(x for x in allrj if not re.search(r'_w64(_|$)', x))
        ds = handler_defs(ix, rec)
        rec['refuses_bit_exact_strict'] = any(
            'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT' in d.body and
            'report_instruction_execution_error' in d.body for d in ds)
        rec['reports_unimplemented_somewhere'] = any('UnimplementedInstruction' in d.body
                                                     for d in ds)
        if rec['rj_direct'] or rec['rj_via_helpers']:
            rec['status'] = 'rj_direct' if rec['rj_direct'] else 'rj_via_helpers_only'
        else:
            rec['status'] = 'no_rj'
        shapes, proof = set(), []
        if rec['status'] == 'no_rj':
            for d in ds:
                shape, helpers = body_shape(ix, d)
                proof.append((d, shape, helpers))
                if shape:
                    shapes.add(shape)
                if re.search(r'\b(acquire_data|set_data)\b', d.body):
                    shapes.add('memory_request_to_vm')
                if re.search(r'\bwf\.pc\b|\bset_pc\b', d.body):
                    shapes.add('writes_pc')
        rec['no_rj_body_shapes'] = sorted(shapes)
        rec['_proof'] = proof if proof and all(shape for _, shape, _ in proof) else None
    return records, vopd_ops, variants, problems


def handler_defs(ix, rec):
    return [d for h in rec['handlers'] for d in ix.class_defs.get(h['cpp_class'], [])]


def statements(body):
    """Top-level statements of a function body, whitespace-normalized; None unless the body is
    a straight-line list of `;`-terminated statements."""
    inner = body.strip()[1:-1]
    out, depth, start = [], 0, 0
    for k, ch in enumerate(inner):
        if ch in '({[':
            depth += 1
        elif ch in ')}]':
            depth -= 1
        elif ch == ';' and depth == 0:
            out.append(' '.join(inner[start:k].split()))
            start = k + 1
    if inner[start:].strip():
        return None
    return [st for st in out if st and st != '(void)wf']


def body_shape(ix, d):
    """(NO_RESULT_SHAPES key or None, execute_shared.h helpers followed) for a handler method."""
    stmts, helpers = statements(d.body), []
    if stmts is not None and len(stmts) == 1 and SOLE_DELEGATION.fullmatch(stmts[0]):
        helpers = ix.delegates(d)
        hs = [statements(h.body) for h in helpers]
        stmts = None if not helpers or None in hs else [st for h in hs for st in h]
    if stmts is None or any(WRITES.search(st) for st in stmts):
        return None, helpers
    for shape, (_, patterns) in NO_RESULT_SHAPES.items():
        if (not stmts) == (not patterns) and all(
                any(re.fullmatch(p, st) for p in patterns) for st in stmts):
            return shape, helpers
    return None, helpers


# ---------------------------------------------------------------- aspects and class
def attribute(up, ix, records, decoded_types, sites):
    for rec in records.values():
        ds = handler_defs(ix, rec)
        bodies = [(d, None) for d in ds] + [(h, d) for d in ds for h in ix.delegates(d)]
        cites = collections.defaultdict(list)
        site_keys = collections.defaultdict(set)
        for d, via in bodies:
            for aspect, pat in BODY_ASPECTS:
                m = pat.search(d.body)
                if not m:
                    continue
                where = f'{d.qname} {up.rel(d.file)}:{d.line_of(m.start())}'
                if via is not None:
                    where += f' (called from {via.qname})'
                if where not in cites[aspect]:
                    cites[aspect].append(where)
                for hit in pat.finditer(d.body):
                    site_keys[aspect].add(site_key(aspect, hit))
        decoded = collections.defaultdict(set)
        for o in rec.pop('_operands'):
            field, otype = o.split(':', 1)
            if otype in decoded_types:
                decoded[field].add(otype)
        aspects, notes = [], []
        resolvers = [sites[k] for k in ('operand:scalar', 'operand:inline-float', 'operand:literal')
                     if sites[k]]
        if decoded and rec['handlers'] and resolvers:
            aspects.append('operand-decoding')
            fields = ', '.join(f'{k}:{"|".join(sorted(v))}' for k, v in sorted(decoded.items()))
            notes.append(f'operand-decoding: {fields} admit inline constants or literals '
                         f'(MR-ISA OperandTypes), resolved by the VM: {", ".join(resolvers)}')
        for aspect in ASPECTS:
            if aspect not in cites:
                continue
            aspects.append(aspect)
            note = f'{aspect}: ' + '; '.join(cites[aspect])
            shared = ', '.join(sorted({sites[k] for k in site_keys[aspect] if sites.get(k)}))
            if aspect == 'atomic-arith':
                ops = sorted({op for d, _ in bodies for op in ATOMIC_OP.findall(d.body)})
                note += f'; AtomicOp::{"/".join(ops)} computed at {shared}'
            elif shared:
                note += f'; shared code {shared}'
            notes.append(note)
        rec['vm_partial_aspects'] = aspects
        rec['notes'] += notes
        rec['class_static'], rec['class_reason'] = classify(up, rec, set(aspects), bodies,
                                                            rec.pop('_proof'))


def site_key(aspect, hit):
    if aspect == 'atomic-arith':
        return ATOMIC_SITE.get(hit.group(1), 'atomic:int')
    if aspect == 'wmma-gather' and 'sparse' in hit.group(0):
        return 'wmma-gather:sparse'
    return aspect


def classify(up, rec, aspects, bodies, proof):
    if rec['status'] != 'no_rj':
        return 'rj-arith', rec['status']
    if not bodies:
        return 'unclassified', 'no handler body found'
    group = rec['functional_group']
    if group in ALU_GROUPS:
        vm = sorted(aspects & {'pc', 'hwreg', 'timer'})
        if vm:
            return 'vm-arith', f'ALU handler computes {"/".join(vm)} in VM code'
        if proof:
            labels = sorted({NO_RESULT_SHAPES[shape][0] for _, shape, _ in proof})
            cites = [f'{d.qname} {up.rel(d.file)}:{d.line}' +
                     ''.join(f' -> {h.qname} {up.rel(h.file)}:{h.line}' for h in helpers)
                     for d, _, helpers in proof]
            return 'non-arith', '; '.join(labels) + ': ' + '; '.join(cites)
        return 'unclassified', 'ALU handler without rj-arith and without a proven no-result shape'
    if group == 'VMEM' and 'atomic-arith' in aspects:
        return 'vm-arith', 'memory atomic computed in VM code'
    if group in NON_ARITH_GROUPS:
        return 'non-arith', f'{group} handler without rj-arith' + (
            ' or AtomicOp' if group == 'VMEM' else '')
    return 'unclassified', f'functional group {group} without rj-arith'


# ---------------------------------------------------------------- checks
def suffix_of(name):
    m = re.search(r'_(gfx[0-9a-z]+)$', name)
    return m.group(1) if m else '(none)'


def suffix_hist(names):
    return dict(collections.Counter(suffix_of(x) for x in names).most_common())


def is_w32(entry):
    return not re.search(r'_w64(_|$)', entry)


def measure(records):
    base = [r for r in records.values() if r['in_base_xml']]
    alu = [r for r in base if r['functional_group'] in ALU_GROUPS]
    non_alu = [r for r in base if r['functional_group'] not in ALU_GROUPS]
    call_sites, with_helpers, all_records = set(), set(), set()
    for r in records.values():
        all_records |= set(r['rj_wave32_reachable'])
        if r['in_base_xml']:
            with_helpers |= set(r['rj_wave32_reachable'])
            call_sites |= {x for x in r['rj_direct'] if is_w32(x)}

    def names(rs, pred):
        return sorted(r['instruction'] for r in rs if pred(r))

    def outside(aspect):
        return names(alu, lambda r: (r['class_static'] == 'vm-arith' and
                                     aspect in r['vm_partial_aspects']))

    return {
        'base_instructions': len(base),
        'gfx1251_delta': sum(r['gfx1251_delta_only'] for r in records.values()),
        'parser_injected': names(records.values(), lambda r: r['parser_injected']),
        'groups': dict(collections.Counter(r['functional_group'] for r in base)),
        'alu': len(alu),
        'alu_rj_arith': sum(r['class_static'] == 'rj-arith' for r in alu),
        'alu_rj_call_sites': sum(r['status'] == 'rj_direct' for r in alu),
        'alu_rj_helpers_only': sum(r['status'] == 'rj_via_helpers_only' for r in alu),
        'alu_pc': outside('pc'), 'alu_hwreg': outside('hwreg'), 'alu_timer': outside('timer'),
        'alu_empty_bodies': names(alu, lambda r: 'empty_body' in r['no_rj_body_shapes']),
        'non_alu': len(non_alu),
        'non_alu_rj_arith': names(non_alu, lambda r: r['class_static'] == 'rj-arith'),
        'vmem_atomics_vm_arith': sum(r['functional_group'] == 'VMEM' and
                                     r['class_static'] == 'vm-arith' for r in base),
        'refuses_strict': sum(r['refuses_bit_exact_strict'] for r in base),
        'wave32_base_call_sites': [len(call_sites), suffix_hist(call_sites)],
        'wave32_base_with_helpers': len(with_helpers),
        'wave32_all_records': len(all_records),
        '_wave32': dict(base_call_sites=(len(call_sites), suffix_hist(call_sites)),
                        base_with_helpers=(len(with_helpers), suffix_hist(with_helpers)),
                        all_records=(len(all_records), suffix_hist(all_records))),
        '_alu_no_result': names(alu, lambda r: r['class_static'] == 'non-arith'),
    }


def discrepancies(up, ix, records, vopd_ops, problems, m1, measured, sites, commit):
    rows = []
    produced = set()
    for r in records.values():
        produced |= set(r['rj_direct']) | set(r['rj_via_helpers']) | set(r['rj_wave32_reachable'])
        produced |= set(r['rj_via_helpers_other_arch_suspect'])
    for op in vopd_ops.values():
        produced |= set(op['rj'])
    for name in sorted(produced - m1):
        rows.append((name, 'rj name produced by the join is not in entry_points.jsonl'))
    undeclared = {t for ds in ix.class_defs.values() for d in ds for t in RJ_RE.findall(d.body)}
    for name in sorted(undeclared - ix.pub - m1):
        rows.append((name, 'rj_arith token in a handler body is neither declared in the rj-arith '
                           'headers nor in entry_points.jsonl'))
    for key, want in EXPECTED.items():
        got = measured[key]
        if got != want:
            rows.append((f'count:{key}',
                         f'expected {json.dumps(want)}, reproduced {json.dumps(got)}'))
    for r in records.values():
        if r['class_static'] == 'unclassified':
            rows.append((r['instruction'], f'unclassified: {r["class_reason"]}'))
    for r in records.values():
        dpp = [e for e in r['xml_encodings'] if 'DPP' in e]
        if dpp and 'dpp-routing' not in r['vm_partial_aspects']:
            where = ', '.join(f'{h["cpp_class"]} {h["file"]}:{h["line"]}' for h in r['handlers'])
            rows.append((f'dpp-routing-missing:{r["instruction"]}',
                         f'MR-ISA encodings {", ".join(dpp)} but no handler applies DPP routing: '
                         f'{where}'))
    rows += problems
    for key, site in sorted(sites.items()):
        if site is None:
            rows.append((f'site:{key}',
                         f'evidence site not found: {SITES[key][0]} /{SITES[key][1]}/'))
    for inc in sorted(ix.missing_includes):
        rows.append((f'include:{inc}',
                     'include not resolved from the exec TUs; its definitions are not indexed'))
    arith_inc = os.path.join(up.lib, 'arith/include')
    for p, refs in sorted(ix.outside_refs.items()):
        hits = sorted({f'{t}@{ln}' for t, ln in refs if t in ix.pub})
        if hits and not p.startswith(arith_inc):
            rows.append((f'outside:{up.rel(p)}', 'rj_arith references outside function bodies: ' +
                         ', '.join(hits)))
    head = up.head_commit()
    if head != commit:
        rows.append(('upstream_commit',
                     f'RS_DIR HEAD {head} differs from the lock file commit {commit}'))
    return [{'method': 'M7', 'subject': s, 'issue': i} for s, i in rows]


def explain(rows, exp_path):
    """Attach explanations whose recorded issue text matches the row exactly."""
    explanations = {}
    if os.path.exists(exp_path):
        with open(exp_path) as f:
            explanations = json.load(f)
    stale = []
    for r in rows:
        e = explanations.get(f"M7:{r['subject']}")
        matches = isinstance(e, dict) and e.get('issue') == r['issue']
        r['explanation'] = e['explanation'] if matches else None
        if e is not None and not matches:
            stale.append(r['subject'])
    unused = sorted(set(explanations) - {f"M7:{r['subject']}" for r in rows})
    return stale, unused


# ---------------------------------------------------------------- main
def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rs_dir')
    ap.add_argument('entry_points_jsonl')
    ap.add_argument('out_jsonl')
    ap.add_argument('--lock', default=os.path.join(repo, 'inventory/upstream.lock.json'))
    ap.add_argument('--discrepancy-dir', default=os.path.join(repo, 'inventory/db/discrepancies'))
    args = ap.parse_args()
    up = Upstream(args.rs_dir)
    with open(args.lock) as f:
        commit = json.load(f)['rocm_systems']['commit']
    with open(args.entry_points_jsonl) as f:
        m1 = {json.loads(line)['entry'] for line in f}

    ix = Index(up)
    records, vopd_ops, variants, problems = join(up, ix)
    sites = {k: up.locate(*v) for k, v in SITES.items()}
    decoded_types = decoded_operand_types(os.path.join(up.mr, 'amdgpu_isa_cdna5.xml'))
    attribute(up, ix, records, decoded_types, sites)
    for r in records.values():
        r['upstream_commit'] = commit
    with open(args.out_jsonl, 'w') as f:
        for name in sorted(records):
            f.write(json.dumps(records[name]) + '\n')

    measured = measure(records)
    rows = discrepancies(up, ix, records, vopd_ops, problems, m1, measured, sites, commit)
    os.makedirs(args.discrepancy_dir, exist_ok=True)
    stale, unused = explain(rows, os.path.join(args.discrepancy_dir, 'M7.explanations.json'))
    with open(os.path.join(args.discrepancy_dir, 'M7.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')

    rs = list(records.values())
    base = [r for r in rs if r['in_base_xml']]

    def hist(items):
        return ', '.join(f'{k} {v}' for k, v in collections.Counter(items).most_common())

    w = measured['_wave32']
    print(f'M7 gfx1250 join at {commit[:12]}')
    injected = measured['parser_injected']
    print(f'instructions {len(rs)}: base XML {len(base)}, gfx1251 delta '
          f'{measured["gfx1251_delta"]}, parser-injected {len(injected)} ({", ".join(injected)})')
    print(f'by group (base): {hist(r["functional_group"] for r in base)}')
    print(f'by group (delta, injected): '
          f'{hist(str(r["functional_group"]) for r in rs if not r["in_base_xml"])}')
    print(f'class_static (all): {hist(r["class_static"] for r in rs)}')
    print(f'class_static (base): {hist(r["class_static"] for r in base)}')
    print('class_static by group (all):')
    for g in sorted({str(r['functional_group']) for r in rs}):
        print(f'  {g}: {hist(r["class_static"] for r in rs if str(r["functional_group"]) == g)}')
    print(f'base ALU {measured["alu"]}: rj-arith {measured["alu_rj_arith"]} (call sites '
          f'{measured["alu_rj_call_sites"]}, helpers only {measured["alu_rj_helpers_only"]}); '
          f'vm-arith pc {" ".join(measured["alu_pc"])}, hwreg {" ".join(measured["alu_hwreg"])}, '
          f'timer {" ".join(measured["alu_timer"])}; '
          f'non-arith {" ".join(measured["_alu_no_result"])}')
    print(f'base non-ALU {measured["non_alu"]}: rj-arith {" ".join(measured["non_alu_rj_arith"])}; '
          f'vm-arith atomics {measured["vmem_atomics_vm_arith"]}')
    print('wave32-reachable entries: ' + '; '.join(f'{k.replace("_", " ")} {n} {h}'
                                                     for k, (n, h) in w.items()))
    print(f'refuses bit-exact strict: base {measured["refuses_strict"]}, '
          f'all {sum(r["refuses_bit_exact_strict"] for r in rs)}')
    print(f'vm_partial_aspects (records): {hist(a for r in rs for a in r["vm_partial_aspects"])}')
    print(f'variants: {variants.get("variants")}')
    unexplained = [r['subject'] for r in rows if not r['explanation']]
    print(f'discrepancies {len(rows)}, unexplained {len(unexplained)}'
          + (f': {", ".join(unexplained)}' if unexplained else ''))
    if stale:
        print(f'stale explanations (issue text changed): {", ".join(stale)}')
    if unused:
        print(f'unused explanations: {", ".join(unused)}')


if __name__ == '__main__':
    main()
