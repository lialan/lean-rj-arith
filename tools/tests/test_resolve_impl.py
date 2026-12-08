# SPDX-License-Identifier: MIT
"""Checks resolve_impl.py output against facts verified by hand at e74d2436.

Usage: test_resolve_impl.py IMPL_JSONL
  Also reads discrepancies/M4.jsonl next to IMPL_JSONL.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import resolve_impl  # noqa: E402

# Unit checks: digit separators are not literals; literals stop at end of line.
code, masked = resolve_impl.mask("{ x = 0xFFFF'FFFF; c = '{'; s = \"ab\n}")
assert masked == "{ x = 0xFFFF'FFFF; c = ' '; s = \"  \n}", repr(masked)
assert resolve_impl.pair(masked)[1] == [], resolve_impl.pair(masked)
assert resolve_impl.Body('return f((1);').error
body = resolve_impl.Body('return run<rocjitsu::arith::Op(1);')
assert body.forwarding(set()) is None and body.error

SRC = 'emulation/rocjitsu/lib/arith/src/'
STRICT = 'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT'
KEYS = {'entry', 'upstream_commit', 'defined_at', 'body_sha256', 'compat_resolution',
        'compat_source', 'compat_chain', 'compat_via_helper', 'forwards_to', 'public_callees',
        'callees'}


def fwd(kind, name, args, is_template):
    return {'kind': kind, 'name': name, 'template_args': args,
            'target_is_function_template': is_template}


rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    assert set(r) == KEYS, sorted(r)
    assert r['entry'] not in rows, r['entry']
    rows[r['entry']] = r
disc = [json.loads(l) for l in open(os.path.join(os.path.dirname(sys.argv[1]), 'discrepancies',
                                                 'M4.jsonl'))]
parse_failed = {d['entry'] for d in disc if d['issue'].startswith('parse-failure')}
assert len(rows) == 4067, len(rows)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in rows.values())
assert all(r['forwards_to']['kind'] in ('explicit-template', 'public', 'internal', 'inline') or
           r['entry'] in parse_failed for r in rows.values())
assert all(len(r['body_sha256']) == 64 for r in rows.values() if r['defined_at'])

# boolean.cpp:471: resolve_compatibility(flags, STRICT); validate_semantics; return bitop3<false>(...),
# with `template <bool Half>` above bitop3 (line 391).
r = rows['rj_arith_v_bitop3_b32_w32']
assert r['defined_at'] == SRC + 'integer/boolean.cpp:471', r['defined_at']
assert (r['compat_resolution'], r['compat_source'], r['compat_chain'], r['compat_via_helper']) == (
    STRICT, 'resolve_compatibility', [], False), r
assert r['forwards_to'] == fwd('explicit-template', 'bitop3', ['false'], True), r
assert r['public_callees'] == [] and 'validate_semantics' in r['callees'], r
# sed -n 474,478p boolean.cpp | tr -s ' \n\t' ' ' (trimmed) | sha256sum
assert r['body_sha256'] == '939cc765c265d25e7864d33cf4b6da173e1c6a1f80c27ccaf39f2506ab097a6e', r
# The w64 sibling forwards to the row-splitting template instead.
assert rows['rj_arith_v_bitop3_b32_w64']['forwards_to'] == fwd(
    'explicit-template', 'bitop3_wave64', ['false'], True)

# carry.cpp:131: same preamble, then run<rocjitsu::arith::CarryOp::Add, false>(...) (template, line 19).
r = rows['rj_arith_v_add_co_u32_w32']
assert r['defined_at'] == SRC + 'integer/carry.cpp:131', r['defined_at']
assert r['compat_resolution'] == STRICT, r
assert r['forwards_to'] == fwd('explicit-template', 'run',
                               ['rocjitsu::arith::CarryOp::Add', 'false'], True), r

# Leading resolution of a forward target: a top-level resolver statement before any control
# statement (declarations and validate checks may precede it), with a literal mode.
LOOSE = 'RJ_ARITH_SEMANTICS_LOOSE'
for code, want in (
        ('const bool c = (flags & M) == C; flags = resolve_compatibility(flags, '
         'RJ_ARITH_SEMANTICS_LOOSE); return run(flags);', LOOSE),
        ('if (int error = validate_semantics(flags)) { return error; } '
         'if (int error = loose_only(flags)) { return error; } return 0;', LOOSE),
        ('auto f = [&](int x) { if (x) { return 1; } return 0; }; '
         'flags = rocjitsu::arith::resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);',
         STRICT),
        ('if (omod) { flags = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE); } return 0;',
         None),
        ('if constexpr (A) { return 1; } flags = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE);',
         None),
        ('const uint64_t f = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_LOOSE); return 0;', None),
        ('flags = resolve_compatibility(flags, sdwa ? RJ_ARITH_SEMANTICS_LOOSE : '
         'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT);', None)):
    got = resolve_impl.Body(code).leading_resolution()
    assert got == want, (code, got)

# wmma_gfx1250_half.cpp:107: the body is only `return evaluate<Wmma1250Form::F32F16>(...)`;
# the file-local template `evaluate` (line 26) resolves LOOSE before anything else.
r = rows['rj_arith_v_wmma_f32_16x16x32_f16_w32']
assert r['defined_at'] == SRC + 'wmma/wmma_gfx1250_half.cpp:107', r['defined_at']
assert r['forwards_to'] == fwd('explicit-template', 'evaluate', ['Wmma1250Form::F32F16'], True), r
assert (r['compat_resolution'], r['compat_source'], r['compat_via_helper']) == (
    LOOSE, 'forward-target', True), r
# Every MFMA/SMFMAC evaluate starts with resolve_compatibility(flags, LOOSE) (mfma_f32.cpp:42 and
# :402 for gfx950, mfma_half.cpp:48, mfma_fp8.cpp:36, mfma_f64.cpp:17 and :206, mfma_mixed.cpp:34,
# smfmac_float.cpp:19); the integer forms resolve STRICT_WITH_FP_STATUS (matrix_i8.cpp).
mfma = [r for e, r in rows.items() if e.startswith(('rj_arith_v_mfma_', 'rj_arith_v_smfmac_'))]
fp = [r for r in mfma if not r['entry'].startswith(('rj_arith_v_mfma_i32_', 'rj_arith_v_smfmac_i32_'))]
assert len(mfma) == 158 and len(fp) == 133, (len(mfma), len(fp))
assert all((r['compat_resolution'], r['compat_source']) == (LOOSE, 'forward-target') for r in fp)
assert all(r['compat_resolution'] == STRICT + '_WITH_FP_STATUS' for r in mfma if r not in fp)
assert rows['rj_arith_v_mfma_f64_16x16x4_f64_w64_gfx950']['compat_resolution'] == LOOSE
# fp64.cpp:1596: gfx950_trans_f64 decides on the unresolved semantics before calling the public
# entry, so the value comes from that entry's chain (STRICT), not from a leading statement.
r = rows['rj_arith_v_rcp_f64_w32_gfx950']
assert (r['compat_resolution'], r['compat_source']) == (STRICT, 'forwarded'), r

# cdna_unary.cpp:182: `return inherited_math(rj_arith_v_exp_f32_w32_gfx12, ...)`. inherited_math
# (template, line 19) passes Compatibility through; the gfx12 entry (unary.cpp:673) resolves STRICT.
r = rows['rj_arith_v_exp_f32_w32_gfx1250']
assert r['defined_at'] == SRC + 'math/cdna_unary.cpp:182', r['defined_at']
assert r['forwards_to'] == fwd('internal', 'inherited_math', [], True), r
assert r['public_callees'] == ['rj_arith_v_exp_f32_w32_gfx12'], r
assert (r['compat_source'], r['compat_chain'], r['compat_resolution'], r['compat_via_helper']) == (
    'forwarded', ['rj_arith_v_exp_f32_w32_gfx12'], STRICT, True), r
r = rows['rj_arith_v_exp_f32_w32_gfx12']
assert r['defined_at'] == SRC + 'math/unary.cpp:673', r['defined_at']
assert (r['compat_resolution'], r['compat_source']) == (STRICT, 'resolve_compatibility'), r
assert r['forwards_to']['kind'] == 'inline', r  # reports_fp_status guard is its own logic

# float_compare_gfx950.cpp:126 forwards to compare_constant_gfx950, which calls
# resolve_gfx950_flags (STRICT_WITH_FP_STATUS, minus status unless DX10_CLAMP_OFF) before
# rj_arith_v_cmp_f_f16_w32 (constant_compare.cpp:245, STRICT): the chain value must not stand.
r = rows['rj_arith_v_cmp_f_f16_w32_gfx950']
assert r['defined_at'] == SRC + 'compare/float_compare_gfx950.cpp:126', r['defined_at']
assert (r['compat_resolution'], r['compat_source'], r['compat_chain'], r['compat_via_helper']) == (
    None, 'forwarded', ['rj_arith_v_cmp_f_f16_w32'], True), r
assert r['forwards_to'] == fwd('explicit-template', 'compare_constant_gfx950', ['16', '32'], True)
assert sum(1 for d in disc if 'compare_constant_gfx950;' in (d['explanation_key'] or '')) == 24
# float_compare_gfx1150.cpp:116: compare_gfx1150 has no resolve_compatibility; the chain gives STRICT.
r = rows['rj_arith_v_cmp_f_f16_w32_gfx1150']
assert (r['compat_resolution'], r['compat_via_helper']) == (STRICT, True), r

# unary.cpp:578: the mode argument is on the next line.
assert rows['rj_arith_v_sqrt_f32_w32']['compat_resolution'] == STRICT + '_WITH_FP_STATUS'
# mullit.cpp:293: loose_only(flags, /*status_operand=*/true) at line 298.
r = rows['rj_arith_v_mullit_f32_w32_gfx1250']
assert r['defined_at'] == SRC + 'graphics/mullit.cpp:293', r['defined_at']
assert (r['compat_resolution'], r['compat_source']) == ('RJ_ARITH_SEMANTICS_LOOSE', 'loose_only'), r

for d in disc:
    assert d['method'] == 'M4' and d['explanation'] and d['explanation_key'], d
print('test_resolve_impl: ok')
