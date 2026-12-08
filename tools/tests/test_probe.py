# SPDX-License-Identifier: MIT
"""Checks the M8 probe database against facts read from the upstream source at e74d2436.

Usage: test_probe.py [DB_DIR]   (default inventory/db)
"""
import json
import sys

db = sys.argv[1] if len(sys.argv) > 1 else 'inventory/db'
modes = {}
for line in open(f'{db}/entry_modes.jsonl'):
    r = json.loads(line)
    modes[(r['entry'], r['mode'])] = r
probe = {}
for line in open(f'{db}/entry_probe.jsonl'):
    r = json.loads(line)
    probe[r['entry']] = r

assert len(modes) == 4064 * 8, len(modes)
assert len(probe) == 4064, len(probe)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in modes.values())


def rcs(entry, mode):
    return set(modes[(entry, mode)]['rc_by_input'].values())


# validation.h validate_semantics: reserved values 4..6 are INVALID_FLAGS before operand access.
bad = [(e, m) for (e, m), r in modes.items() if m in (4, 5, 6) and set(r['rc_by_input'].values()) != {2}]
assert not bad, bad[:10]

# boolean.cpp:471: Compatibility resolves to strict; truth table in bits 0..7, CLAMP (bit 8)
# accepted, HIGH_A (bit 9) rejected for the B32 form; one VGPR per operand.
bitop3 = 'rj_arith_v_bitop3_b32_w32'
for m in (0, 1, 2, 3, 7):
    assert rcs(bitop3, m) == {0}, (m, rcs(bitop3, m))
assert 2 in probe[bitop3]['mode7_matches'], probe[bitop3]['mode7_matches']
assert modes[(bitop3, 0)]['write_extent']['d'] == [1, 32]  # [VGPRs, lanes]
assert modes[(bitop3, 0)]['read_extent'] == {'a': 1, 'b': 1, 'c': 1}, modes[(bitop3, 0)]['read_extent']
for m in ('0', '2'):
    controls = probe[bitop3]['accepted_controls'][m]['instruction_flags']
    assert set(range(9)) <= set(controls['accepted']) and 9 in controls['rejected'], (m, controls)
assert probe[bitop3]['reads_output'] == []  # B32 writes D whole
assert probe[bitop3]['mode_support']['4'] == 'invalid'

# fp/binary.cpp:328-333: gfx1250 ADD rejects strict (1) and strict+status (3).
add = 'rj_arith_v_add_f32_w32_gfx1250'
assert rcs(add, 2) == {1} and rcs(add, 3) == {3}, (rcs(add, 2), rcs(add, 3))
assert probe[add]['mode_support']['2'] == 'unsupported_semantics'
assert probe[add]['mode_support']['3'] == 'unsupported_fp_status'
assert probe[add]['accepted_controls']['2'] is None  # mode 2 rejects before validating flags

# wmma/wmma_gfx1250_half.cpp:26-35: Compatibility resolves to Loose; modes >= 2 return 1.
# rj_arith_wmma.h:40: eight VGPRs per operand.
wmma = 'rj_arith_v_wmma_f32_16x16x32_f16_w32'
assert rcs(wmma, 2) == {1} and rcs(wmma, 3) == {1}, (rcs(wmma, 2), rcs(wmma, 3))
assert 0 in probe[wmma]['mode7_matches'], probe[wmma]['mode7_matches']
assert modes[(wmma, 0)]['write_extent']['d'] == [8, 32]
assert modes[(wmma, 0)]['read_extent'] == {'a': 8, 'b': 8, 'c': 8}, modes[(wmma, 0)]['read_extent']

# In/out operands. rj_arith_fp.h:601 FMAC accumulates into D; boolean.cpp bitop3<true> keeps
# D's other half; rj_arith_scalar.h:75 S_ROUND_MODE preserves every other MODE bit.
assert probe['rj_arith_v_fmac_f32_w32']['reads_output'] == ['d']
assert probe['rj_arith_v_bitop3_b16_w32']['reads_output'] == ['d']
assert probe['rj_arith_s_round_mode']['reads_output'] == ['mode']
assert probe['rj_arith_s_fmac_f32']['reads_output'] == ['d']  # scalar_fma.cpp: c = *d
assert modes[('rj_arith_v_fmac_f32_w32', 0)]['output_read_extent'] == {'d': 1}

# rj_arith_compare.h: comparisons write a scalar condition mask to d.
cmp = 'rj_arith_v_cmp_lt_f32_w32_gfx12'
assert modes[(cmp, 0)]['write_extent']['d'] == 1 and modes[(cmp, 0)]['scalar_written']
assert not modes[(cmp, 0)]['status_written']

# Control combinations (run_probe.py --combinations). mfma_f32.cpp:412: gfx950 MFMA F32 is exact
# only for CBSZ <= 4 and flush_in == flush_out, so strict rejects CBSZ 5 and 6 (bits 0+2, 1+2)
# and accepts both flush flags (bits 20+21) although it rejects each alone.
combos = {}
for line in open(f'{db}/control_combinations.jsonl'):
    r = json.loads(line)
    combos[r['entry']] = r
assert len(combos) == 4064 and not any(r['crash'] for r in combos.values())
exc = {tuple(x['controls']): x['rc'] for x in
       combos['rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950']['exceptions']}
assert exc == {('0x5', '0x0'): {'1': 0, '2': 1}, ('0x6', '0x0'): {'1': 0, '2': 1},
               ('0x0', '0x300000'): {'1': 0, '2': 0}}, exc
# conversion16.cpp:806: gfx950 V_CVT_F16_F32 keeps SDWA (bit 16), which strict rejects
# (conversion16.cpp:50), only when an output modifier is in effect (OMOD bit 6 or 7 with
# FLUSH_OUTPUT, flags bit 21): three-bit combinations only.
exc = combos['rj_arith_v_cvt_f16_f32_w32_gfx950']['exceptions']
assert [x['controls'] for x in exc] == [['0x10040', '0x200000'], ['0x10080', '0x200000']], exc
assert combos['rj_arith_v_bitop3_b32_w32']['exceptions'] == []
assert combos[add]['exceptions'] is None  # mode 2 rejects with default controls

print('test_probe: ok')
