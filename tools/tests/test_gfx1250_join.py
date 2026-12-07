# SPDX-License-Identifier: MIT
"""Checks gfx1250_join.py output against facts verified by hand at e74d2436.

Usage: test_gfx1250_join.py INSTRUCTIONS_JSONL M7_DISCREPANCIES_JSONL
"""
import collections
import json
import re
import sys

PIN = 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3'
CLASSES = {'rj-arith', 'vm-arith', 'non-arith', 'unclassified'}
ASPECTS = {'operand-decoding', 'dpp-routing', 'dpp-abs-neg', 'write-masking', 'scc-vcc-write',
           'exec-write', 'vopd-commit', 'wmma-gather', 'hwreg', 'pc', 'atomic-arith', 'timer'}
PC = {'S_ADD_PC_I64', 'S_SET_PC_I64', 'S_SWAP_PC_I64', 'S_CALL_I64'}
HWREG = {'S_GETREG_B32', 'S_SETREG_B32', 'S_SETREG_IMM32_B32'}
TIMER = {'S_GET_SHADER_CYCLES_U64'}
NO_RESULT = {'V_NOP': 'empty body', 'V_PIPEFLUSH': 'empty body', 'S_ALLOC_VGPR': 'empty body',
             'S_CODE_END': 'only reports an instruction execution error',
             'S_SLEEP_VAR': 'scheduling only'}
DS_RJ = {'DS_PERMUTE_B32', 'DS_BPERMUTE_B32', 'DS_BPERMUTE_FI_B32', 'DS_SWIZZLE_B32'}


def suffixes(entries):
    return collections.Counter((re.search(r'_(gfx[0-9a-z]+)$', x) or [None, '(none)'])[1]
                               for x in entries)


rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    assert r['instruction'] not in rows, r['instruction']
    rows[r['instruction']] = r
disc = [json.loads(line) for line in open(sys.argv[2])]

# Inventory: CDNA5 XML, gfx1251 delta, parser-injected.
base = {n: r for n, r in rows.items() if r['in_base_xml']}
assert len(rows) == 1335 and len(base) == 1325, (len(rows), len(base))
assert sum(r['gfx1251_delta_only'] for r in rows.values()) == 9
assert [n for n, r in rows.items() if r['parser_injected']] == ['V_PERMLANE64_B32']
assert all(r['upstream_commit'] == PIN for r in rows.values())
groups = collections.Counter(r['functional_group'] for r in base.values())
assert groups == {'VALU': 673, 'SALU': 212, 'VMEM': 362, 'SMEM': 28, 'WAVE_CONTROL': 21,
                  'BRANCH': 16, 'MESSAGE': 11, 'TRAP': 2}, groups

# Every record is classified once, with a reason; every aspect cites code.
for n, r in rows.items():
    assert r['class_static'] in CLASSES and r['class_reason'], n
    assert set(r['vm_partial_aspects']) <= ASPECTS, (n, r['vm_partial_aspects'])
    for a in r['vm_partial_aspects']:
        assert any(note.startswith(a + ':') and re.search(r'\.(h|cpp):\d+', note)
                   for note in r['notes']), (n, a)
    assert (r['class_static'] == 'rj-arith') == (r['status'] != 'no_rj'), n
classes = collections.Counter(r['class_static'] for r in rows.values())
assert classes == {'rj-arith': 886, 'non-arith': 246, 'vm-arith': 203}, classes
classes = collections.Counter(r['class_static'] for r in base.values())
assert classes == {'rj-arith': 876, 'non-arith': 246, 'vm-arith': 203}, classes
aspects = collections.Counter(a for r in rows.values() for a in r['vm_partial_aspects'])
assert aspects == {'operand-decoding': 856, 'dpp-routing': 408, 'write-masking': 408,
                   'scc-vcc-write': 216, 'atomic-arith': 195, 'dpp-abs-neg': 143,
                   'exec-write': 105, 'wmma-gather': 44, 'vopd-commit': 26, 'pc': 12, 'hwreg': 3,
                   'timer': 1}, aspects

# ALU: 872 of 885 reach rj-arith (860 at call sites, 12 only via helpers).
alu = {n: r for n, r in base.items() if r['functional_group'] in ('SALU', 'VALU')}
assert len(alu) == 885
status = collections.Counter(r['status'] for r in alu.values())
assert status == {'rj_direct': 860, 'rj_via_helpers_only': 12, 'no_rj': 13}, status
outside = {n: r['class_static'] for n, r in alu.items() if r['class_static'] != 'rj-arith'}
assert outside == {**dict.fromkeys(PC | HWREG | TIMER, 'vm-arith'),
                   **dict.fromkeys(NO_RESULT, 'non-arith')}, outside
for names, aspect in ((PC, 'pc'), (HWREG, 'hwreg'), (TIMER, 'timer')):
    for n in names:
        assert aspect in rows[n]['vm_partial_aspects'], (n, aspect)
for n, shape in NO_RESULT.items():  # execute_shared.h:58,306,724,812-821
    assert rows[n]['class_reason'].startswith(shape) and 'execute_shared.h:' in \
        rows[n]['class_reason'], (n, rows[n]['class_reason'])

# Non-ALU: 440; 4 DS lane ops use rj-arith; XML atomics other than DS_SWIZZLE_B32
# set an AtomicOp computed in VM code (195 class bodies at the pin).
non_alu = {n: r for n, r in base.items() if n not in alu}
assert len(non_alu) == 440
assert {n for n, r in non_alu.items() if r['class_static'] == 'rj-arith'} == DS_RJ
atomics = {n for n, r in non_alu.items() if 'ATOMIC' in r['subgroups']}
assert len(atomics) == 196 and 'DS_SWIZZLE_B32' in atomics
vm = {n for n, r in non_alu.items() if r['class_static'] == 'vm-arith'}
assert vm == atomics - DS_RJ, sorted(vm ^ (atomics - DS_RJ))
assert all('atomic-arith' in rows[n]['vm_partial_aspects'] for n in vm)
assert all(r['class_static'] == 'non-arith' for n, r in non_alu.items() if n not in vm | DS_RJ)

assert sum(r['refuses_bit_exact_strict'] for r in base.values()) == 52

# gfx1250 is wave32-only. Base instructions reach 863 entries with helpers, 848 at call
# sites; all 1,335 records reach 873 (delta and V_PERMLANE64_B32 add one unsuffixed each).
w32 = set().union(*(r['rj_wave32_reachable'] for r in base.values()))
assert not any(re.search(r'_w64(_|$)', x) for x in w32)
assert len(w32) == 863, len(w32)
assert suffixes(w32) == {'(none)': 586, 'gfx1250': 231, 'gfx12': 44, 'gfx942': 2}, suffixes(w32)
calls = {x for r in base.values() for x in r['rj_direct'] if not re.search(r'_w64(_|$)', x)}
assert len(calls) == 848, len(calls)
union = set().union(*(r['rj_wave32_reachable'] for r in rows.values()))
assert len(union) == 873, len(union)
assert suffixes(union) == {'(none)': 596, 'gfx1250': 231, 'gfx12': 44, 'gfx942': 2}
assert all(len(set(r['rj_wave32_reachable']) - w32) == 1
           for r in rows.values() if not r['in_base_xml'])

# Every instruction with DPP encodings applies DPP routing, except V_CVT_PK_F16_F32
# (VCvtPkF16F32Vop3::execute_impl, vop3_exec_cvt.cpp:4132, has no DPP path).
no_dpp = {n for n, r in rows.items() if any('DPP' in e for e in r['xml_encodings'])
          and 'dpp-routing' not in r['vm_partial_aspects']}
assert no_dpp == {'V_CVT_PK_F16_F32'}, no_dpp

# Spot checks (generated/cdna5 at the pin).
add = rows['V_ADD_F32']  # vop2_exec.cpp:111-161
assert add['class_static'] == 'rj-arith' and add['refuses_bit_exact_strict']
assert 'rj_arith_v_add_f32_w32_gfx1250' in add['rj_wave32_reachable']
assert 'rj_arith_v_add_f32_w64_gfx1250' not in add['rj_wave32_reachable']
assert {'dpp-routing', 'dpp-abs-neg', 'write-masking', 'operand-decoding'} <= \
    set(add['vm_partial_aspects'])
assert rows['S_GETREG_B32']['class_static'] == 'vm-arith'  # sopk_exec.cpp:102 read_hwreg_field
div = rows['V_DIV_SCALE_F32']  # vop3_exec_alu.cpp:6531-6544
assert 'rj_arith_v_div_scale_f32_w32_gfx942' in div['rj_wave32_reachable']
assert 'scc-vcc-write' in div['vm_partial_aspects']
assert rows['GLOBAL_LOAD_B32']['class_static'] == 'non-arith'  # vglobal_exec.cpp:95 memory request
perm = rows['DS_PERMUTE_B32']  # vds_exec.cpp:3447
assert perm['class_static'] == 'rj-arith'
assert 'rj_arith_ds_permute_b32_w32' in perm['rj_wave32_reachable']
# vop3_exec_alu.cpp:4628
assert 'rj_arith_v_bitop3_b32_w32' in rows['V_BITOP3_B32']['rj_wave32_reachable']
assert 'scc-vcc-write' in rows['S_ADD_CO_U32']['vm_partial_aspects']  # sop2_exec.cpp:43 write_scc
# vopd_exec.cpp:61 execute_dual_zero_moves, :64 execute_dual_pair
assert 'vopd-commit' in rows['V_DUAL_ADD_F32']['vm_partial_aspects']
assert 'wmma-gather' in rows['V_WMMA_F32_16X16X4_F32']['vm_partial_aspects']  # vop3p_exec.cpp:1199
assert 'exec-write' in rows['V_CMPX_EQ_F32']['vm_partial_aspects']  # vopc_exec_cmpx.cpp:874
assert 'exec-write' in rows['S_AND_SAVEEXEC_B32']['vm_partial_aspects']
fadd = rows['GLOBAL_ATOMIC_ADD_F32']
assert fadd['class_static'] == 'vm-arith'
assert any(n.startswith('atomic-arith:') and 'fp_mode.h:' in n for n in fadd['notes'])
branch = rows['S_BRANCH']  # sopp_exec.cpp:101
assert branch['class_static'] == 'non-arith' and 'pc' in branch['vm_partial_aspects']

# Discrepancies: M7 rows only, every one explained.
assert disc and all(d['method'] == 'M7' and d['explanation'] for d in disc), \
    [d['subject'] for d in disc if not d['explanation']]
subjects = {d['subject'] for d in disc}
assert len(subjects) == len(disc)
assert subjects == {'count:alu_empty_bodies', 'count:vmem_atomics_vm_arith',
                    'count:wave32_base_call_sites', 'count:wave32_base_with_helpers',
                    'dpp-routing-missing:V_CVT_PK_F16_F32'}, subjects
print('test_gfx1250_join: ok')
