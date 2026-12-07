# SPDX-License-Identifier: MIT
"""Checks discover_api.py output against facts verified by hand at e74d2436."""
import json
import os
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
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in rows.values())
print('test_discover_api: ok')
