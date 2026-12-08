# SPDX-License-Identifier: MIT
"""Checks discover_api.py output against facts verified by hand at e74d2436."""
import json
import os
import re
import sys

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows[r['entry']] = r

assert len(rows) == 4067, len(rows)
assert sum(r['category'] == 'arithmetic' for r in rows.values()) == 4064
carry = rows['rj_arith_v_add_co_u32_w32']
assert carry['declared_at'].endswith('rj_arith_integer.h:108'), carry['declared_at']
assert [p[2] for p in carry['params']] == ['flags', 'exec', 'instruction_flags', 'vgpr_out',
                                           'scalar_out', 'vgpr_in', 'vgpr_in'], carry['params']
add = rows['rj_arith_v_add_f32_w32_gfx1250']
assert add['arch_suffix'] == 'gfx1250' and add['wave'] == 32 and add['mnemonic'] == 'v_add_f32'
assert add['status_outputs'] == ['excp_flag_user']
assert rows['rj_arith_s_add_f32_gfx1250']['wave'] is None
assert 'truth table' in rows['rj_arith_v_bitop3_b32_w32']['contract']
# A contract block governs every declaration below it up to the next comment block, however long
# the run: all 192 gfx1150 FP compares share one block (the walk used to stop after 60 lines, so
# only the first 17 inherited it), and the last _gfx9 conversion sits ~150 lines below its block.
cmp1150 = [r for r in rows.values() if r['header'] == 'rj_arith_compare.h'
           and r['arch_suffix'] == 'gfx1150' and re.search(r'_(?:f16|f32|f64)$', r['mnemonic'])]
assert len(cmp1150) == 192 and len({r['contract'] for r in cmp1150}) == 1, len(cmp1150)
assert cmp1150[0]['contract'], cmp1150[0]['entry']
assert rows['rj_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9']['contract'].startswith(
    'CDNA1/2 (gfx908/gfx90a) callers use these _gfx9 conversion'), \
    rows['rj_arith_v_cvt_pk_rtz_f16_f32_w64_gfx9']['contract']
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in rows.values())
print('test_discover_api: ok')
