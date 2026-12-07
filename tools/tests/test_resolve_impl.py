# SPDX-License-Identifier: MIT
"""Checks resolve_impl.py output against facts verified by hand at e74d2436.

Usage: test_resolve_impl.py IMPL_JSONL
  Also reads discrepancies/M4.jsonl next to IMPL_JSONL.
"""
import json
import os
import sys

SRC = 'emulation/rocjitsu/lib/arith/src/'
STRICT = 'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT'
KEYS = {'entry', 'upstream_commit', 'defined_at', 'body_sha256', 'compat_resolution',
        'compat_source', 'compat_chain', 'forwards_to', 'public_callees', 'callees'}

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    assert set(r) == KEYS, sorted(r)
    assert r['entry'] not in rows, r['entry']
    rows[r['entry']] = r
assert len(rows) == 4067, len(rows)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in rows.values())
assert all(r['forwards_to']['kind'] in ('template', 'public', 'internal', 'inline')
           for r in rows.values())
assert all(len(r['body_sha256']) == 64 for r in rows.values() if r['defined_at'])

# boolean.cpp:471: resolve_compatibility(flags, STRICT); validate_semantics; return bitop3<false>(...).
r = rows['rj_arith_v_bitop3_b32_w32']
assert r['defined_at'] == SRC + 'integer/boolean.cpp:471', r['defined_at']
assert (r['compat_resolution'], r['compat_source'], r['compat_chain']) == (
    STRICT, 'resolve_compatibility', []), r
assert r['forwards_to'] == {'kind': 'template', 'name': 'bitop3', 'template_args': ['false']}, r
assert r['public_callees'] == [] and 'validate_semantics' in r['callees'], r
# sed -n 474,478p boolean.cpp | tr -s ' \n\t' ' ' (trimmed) | sha256sum
assert r['body_sha256'] == '939cc765c265d25e7864d33cf4b6da173e1c6a1f80c27ccaf39f2506ab097a6e', r
# The w64 sibling forwards to the row-splitting template instead.
assert rows['rj_arith_v_bitop3_b32_w64']['forwards_to'] == {
    'kind': 'template', 'name': 'bitop3_wave64', 'template_args': ['false']}

# carry.cpp:131: same preamble, then run<rocjitsu::arith::CarryOp::Add, false>(...).
r = rows['rj_arith_v_add_co_u32_w32']
assert r['defined_at'] == SRC + 'integer/carry.cpp:131', r['defined_at']
assert r['compat_resolution'] == STRICT, r
assert r['forwards_to'] == {'kind': 'template', 'name': 'run',
                            'template_args': ['rocjitsu::arith::CarryOp::Add', 'false']}, r

# wmma_gfx1250_half.cpp:107: the body is only `return evaluate<Wmma1250Form::F32F16>(...)`;
# the LOOSE resolution sits inside the file-local `evaluate` (line 26), outside M4's scan.
r = rows['rj_arith_v_wmma_f32_16x16x32_f16_w32']
assert r['defined_at'] == SRC + 'wmma/wmma_gfx1250_half.cpp:107', r['defined_at']
assert r['forwards_to'] == {'kind': 'template', 'name': 'evaluate',
                            'template_args': ['Wmma1250Form::F32F16']}, r
assert (r['compat_resolution'], r['compat_source']) == (None, 'none'), r

# cdna_unary.cpp:182: `return inherited_math(rj_arith_v_exp_f32_w32_gfx12, ...)`; the gfx12
# entry (unary.cpp:673) resolves Compatibility to STRICT and then rejects FP status itself.
r = rows['rj_arith_v_exp_f32_w32_gfx1250']
assert r['defined_at'] == SRC + 'math/cdna_unary.cpp:182', r['defined_at']
assert r['forwards_to'] == {'kind': 'internal', 'name': 'inherited_math', 'template_args': []}, r
assert r['public_callees'] == ['rj_arith_v_exp_f32_w32_gfx12'], r
assert (r['compat_source'], r['compat_chain'], r['compat_resolution']) == (
    'forwarded', ['rj_arith_v_exp_f32_w32_gfx12'], STRICT), r
r = rows['rj_arith_v_exp_f32_w32_gfx12']
assert r['defined_at'] == SRC + 'math/unary.cpp:673', r['defined_at']
assert (r['compat_resolution'], r['compat_source']) == (STRICT, 'resolve_compatibility'), r
assert r['forwards_to']['kind'] == 'inline', r  # reports_fp_status guard is its own logic

# unary.cpp:578: the mode argument is on the next line.
assert rows['rj_arith_v_sqrt_f32_w32']['compat_resolution'] == STRICT + '_WITH_FP_STATUS'
# mullit.cpp:293: loose_only(flags, /*status_operand=*/true) at line 298.
r = rows['rj_arith_v_mullit_f32_w32_gfx1250']
assert r['defined_at'] == SRC + 'graphics/mullit.cpp:293', r['defined_at']
assert (r['compat_resolution'], r['compat_source']) == ('RJ_ARITH_SEMANTICS_LOOSE', 'loose_only'), r

disc = os.path.join(os.path.dirname(sys.argv[1]), 'discrepancies', 'M4.jsonl')
for line in open(disc):
    d = json.loads(line)
    assert d['method'] == 'M4' and d['explanation'], d
print('test_resolve_impl: ok')
