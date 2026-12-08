# SPDX-License-Identifier: MIT
"""Checks build_mapping.py / report.py output against facts read from the upstream source at
e74d2436 and the Lean sources of this repository.

Usage: test_inventory_mapping.py [DB_DIR]   (default inventory/db)
  Runs tools/validate_inventory.py on the inventory (needs RJ for its citation checks).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
import build_mapping  # noqa: E402

PIN = 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3'
db = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'inventory', 'db')


def jsonl(name):
    with open(os.path.join(db, name)) as f:
        return [json.loads(line) for line in f]


mapping = {r['entry']: r for r in jsonl('semantic_mapping.jsonl')}
cov = {r['instruction']: r for r in jsonl('gfx1250_coverage.jsonl')}
gaps = jsonl('gaps.jsonl')
prims = {r['id']: r for r in jsonl('primitives.jsonl')}
assert len(mapping) == 4067 and all(r['upstream_commit'] == PIN for r in mapping.values())
assert sum(r['utility'] for r in mapping.values()) == 3


def tier(e, m):
    return mapping[e]['modes'][str(m)]['qualification']['tier']


# integer/boolean.cpp:471: rj_arith_v_bitop3_b32_w32 returns bitop3<false>(...) after
# resolve_compatibility(flags, BIT_EXACT_STRICT); RjArith/Api/Integer.lean declares its registered
# flat-namespace mirror. The MathUnary mirrors follow a `namespace RjArith.Amdgpu.Math` block that
# ends before `namespace RjArith.Api`. lean.status is the entry's status in
# inventory/lean_status.json (tools/lean_status.py), not-started without it; mirror_module is
# present exactly for the registered entries.
b = mapping['rj_arith_v_bitop3_b32_w32']
assert b['defined_at'].endswith('src/integer/boolean.cpp:471'), b['defined_at']
assert b['forwards_to']['kind'] == 'explicit-template' and b['forwards_to']['name'] == 'bitop3'
assert b['lean']['mirror'] == 'RjArith.Api.rj_arith_v_bitop3_b32_w32', b['lean']
assert b['lean']['mirror_module'] == 'RjArith.Api.Integer', b['lean']
assert b['lean']['strategy'] == 'explicit-template bitop3' and 'kernel' not in b['lean'], b['lean']
r = mapping['rj_arith_v_exp_f32_w32']['lean']
assert r['mirror'] == 'RjArith.Api.rj_arith_v_exp_f32_w32', r
assert r['mirror_module'] == 'RjArith.Api.MathUnary', r
status_path = os.path.join(os.path.dirname(os.path.abspath(db)), 'lean_status.json')
lean_status = json.load(open(status_path))['entries'] if os.path.exists(status_path) else {}
for e, r in mapping.items():
    want = ('utility' if r['utility'] else
            lean_status[e]['status'] if e in lean_status else 'not-started')
    assert r['lean']['status'] == want, (e, r['lean']['status'], want)
    registered = e in lean_status and lean_status[e]['registered']
    assert ('mirror_module' in r['lean']) == registered, (e, r['lean'])
    assert ('mirror' in r['lean']) != r['utility'], (e, r['lean'])
assert all(r['lean']['status'] in ('not-started', 'failing', 'partial', 'passing')
           for r in mapping.values() if not r['utility'])
# Utility entries (no int f(uint64_t flags, ...) contract, so no rjtest mirror): the sampler
# utilities of image_lod.cpp name the kernels whose doc comments name them
# (RjArith/Amdgpu/Graphics/ImageLod.lean); rj_arith_limit_cpu_flags has none (CPU level 0 pinned).
u = mapping['rj_arith_detail_image_footprint']['lean']
assert (u['kernel'], u['kernel_module']) == ('RjArith.Amdgpu.Graphics.imageFootprint',
                                             'RjArith.Amdgpu.Graphics.ImageLod'), u
u = mapping['rj_arith_detail_image_mip_fraction']['lean']
assert (u['kernel'], u['kernel_module']) == ('RjArith.Amdgpu.Graphics.mipFraction',
                                             'RjArith.Amdgpu.Graphics.ImageLod'), u
u = mapping['rj_arith_limit_cpu_flags']['lean']
assert u['status'] == 'utility' and 'kernel' not in u and 'mirror' not in u, u
assert b['gaps'] == [] and not b['closure']['host_fp'] and b['closure']['libm_shipped'] == []
assert b['modes']['2']['support'] == 'ok' and tier('rj_arith_v_bitop3_b32_w32', 2) != 'rejected'
assert tier('rj_arith_v_bitop3_b32_w32', 0) == 'loose'
assert b['modes']['7']['compat'] == {'probe': 'strict', 'matches': [0, 1, 2, 3], 'static': 'strict',
                                    'consistent': True}, b['modes']['7']['compat']
assert b['gfx1250_instructions'] == ['V_BITOP3_B32'] and b['architectures'] == ['gfx1250']
assert b['isa_mnemonics'][0]['mnemonic'] == 'V_BITOP3_B32' and 'ENC_VOP3' in b['isa_mnemonics'][0]['encodings']
assert b['isa_mnemonics'][-1] == {'arch': 'other', 'mnemonic': 'unknown'}
# M8: table bits 0..7, CLAMP (8) and the DPP16/DPP8 enable bits 32 and 34 are accepted alone.
assert b['controls']['accepted']['0'] == [hex(0x1ff | 1 << 32 | 1 << 34), hex(1 << 19)], b['controls']
assert b['exec']['semantics'] == 'masked' and b['exec']['at'].endswith('rj_arith_common.h:92')
assert b['write_order'] == 'unknown'
assert 'integer-ops' in b['primitives']['static']
assert b['verification']['exhaustive_bits'] == 96 and not b['verification']['exhaustive_candidate']

# rj_arith_integer.h: "The scalar output must always be writable and is written after VGPR D".
assert any('written after VGPR D' in x['quote'] for x in mapping['rj_arith_v_add_co_u32_w32']['write_order'])


def order_at(e):
    wo = mapping[e]['write_order']
    return 'unknown' if wo == 'unknown' else [x['at'].rsplit('/', 1)[1] for x in wo]


# Section blocks: SCC after d (rj_arith_scalar.h:21, :670, :771, :913), for entries with d and SCC;
# a one-output entry under the same block takes none.
assert order_at('rj_arith_s_add_u32') == ['rj_arith_scalar.h:913'], order_at('rj_arith_s_add_u32')
assert order_at('rj_arith_s_and_b64') == ['rj_arith_scalar.h:771']
assert order_at('rj_arith_s_bcnt1_i32_b64') == ['rj_arith_scalar.h:670']
assert order_at('rj_arith_s_wqm_b32') == ['rj_arith_scalar.h:21']
assert order_at('rj_arith_s_mul_i32') == 'unknown'
# A spelling note takes the order of the declaration above it (rj_arith_scalar.h:174 -> :100).
assert order_at('rj_arith_s_andn2_wrexec_b64') == ['rj_arith_scalar.h:100']
# `Same ... contract as rj_arith_v_mad_co_u64_u32_w32` (rj_arith_integer.h:85-86 -> :72).
assert order_at('rj_arith_v_mad_u64_u32_w32') == ['rj_arith_integer.h:72']
assert order_at('rj_arith_v_mad_i64_i32_w32') == ['rj_arith_integer.h:72']
# A carry sentence (rj_arith_integer.h:585) skips the Wave64 MAD forms without a carry output.
assert order_at('rj_arith_v_mad_u32_u16_w64') == 'unknown'
assert order_at('rj_arith_v_mad_co_u64_u32_w64') == ['rj_arith_integer.h:585']
# rj_arith_common.h:93: WMMA/SWMMAC/scalar entries ignore EXEC and omit exec_mask.
assert mapping['rj_arith_v_wmma_f32_16x16x32_f16_w32']['exec']['semantics'] == 'ignores EXEC'

# math/tanh_gfx1250.cpp: Compatibility resolves to LOOSE and every non-NaN lane is evaluated with
# __builtin_tanhf; strict modes return UNSUPPORTED_SEMANTICS (SPEC 10 G1, decision 3).
t = mapping['rj_arith_v_tanh_f32_w32_gfx1250']
assert 'G1' in t['modes']['7']['gaps'] and t['modes']['7']['libm'] == {'tanhf': 'gap:G1'}
assert tier('rj_arith_v_tanh_f32_w32_gfx1250', 2) == 'rejected'
assert tier('rj_arith_v_tanh_f32_w32_gfx1250', 7) == 'loose'
assert 'host-libm-math' in t['primitives']['static']
g1 = [g for g in gaps if g.get('id') == 'G1'][0]
assert g1['decision']['text'].startswith('3. Host-libm-dependent') and 'notTranslated' in g1['decision']['text']

# Mode 1 is loose only when it equals mode 0 on every input set: gfx1250 RCP's mode 1 differs.
r = mapping['rj_arith_v_rcp_f32_w32_gfx1250']
assert r['modes']['2']['support'] != 'ok' and tier('rj_arith_v_rcp_f32_w32_gfx1250', 1) != 'loose'
assert tier('rj_arith_v_rcp_f32_w32_gfx1250', 7) != 'loose'

# fp/binary.cpp:329/332 (survey): gfx1250 FP32 ADD rejects mode 2 (UNSUPPORTED_SEMANTICS) and mode 3
# (UNSUPPORTED_FP_STATUS); the VM also refuses strict for V_ADD_F32.
a = mapping['rj_arith_v_add_f32_w32_gfx1250']
assert a['modes']['2']['support'] == 'unsupported_semantics'
assert a['modes']['3']['support'] == 'unsupported_fp_status'
assert cov['V_ADD_F32']['class_final'] == 'rj-arith/compat-only'
assert cov['V_FMA_F32']['reason'].startswith('VM refuses bit_exact_strict'), cov['V_FMA_F32']['reason']
assert 'VM refuses' in cov['V_ADD_F32']['reason'] and 'mode 2 rejected' in cov['V_ADD_F32']['reason']
assert 'data-dependent' in cov['V_PK_MINIMUM_F16']['reason']

# wmma/wmma_gfx1250_half.cpp:26-35: Compatibility resolves to Loose, strict unsupported; the loose
# host-float accumulation shows binary-dependent NaN payloads (M5b nan_only). rj_arith_wmma.h:43
# promises "Compatibility retains the legacy FMA and NaN priority where different", so mode 7 is not
# NaN-free (decision I1), its G4 observed rows stay open and the instruction is host-dependent.
w = mapping['rj_arith_v_wmma_f32_16x16x32_f16_w32']
assert tier('rj_arith_v_wmma_f32_16x16x32_f16_w32', 2) == 'rejected'
assert w['modes']['7']['compat']['probe'] == 'loose' and 'observed' in w['modes']['7']['g4']
assert w['modes']['7']['nan_freedom'] == 'none'
assert w['modes']['7']['nan_freedom_rule'] == 'upstream-nan-priority'
assert [x['at'].rsplit('/', 1)[1] for x in w['modes']['7']['nan_freedom_evidence']] == \
    ['rj_arith_wmma.h:43']
assert cov['V_WMMA_F32_16X16X32_F16']['class_final'] == 'rj-arith/host-dependent'

# Header contract rj_arith_conversion.h:200: "gfx1250 inherits the gfx12 numeric model; strict
# exact is unsupported pending gfx1250 captures."
c = mapping['rj_arith_v_cvt_pk_u8_f32_w32_gfx1250']
assert c['qualification_text']['tier'] == 'inherited-model'
assert c['qualification_text']['evidence'][0]['at'].endswith('rj_arith_conversion.h:200')
# rj_arith_conversion.h:1771 "Single BF8 and packed FP8/BF8 _gfx1250 wrappers ..." names other
# forms of its block, not single FP8 widening.
f = mapping['rj_arith_v_cvt_f32_fp8_w32_gfx1250']
assert f['qualification_text']['tier'] == 'unknown', f['qualification_text']
assert mapping['rj_arith_v_cvt_f32_bf8_w32_gfx1250']['qualification_text']['tier'] == 'inherited-model'

# COVERAGE.md:226: gfx950 FP16/FP32/FP64 comparisons are empirically calibrated, also for TRAPSTS
# reporting, so mode 3 gets the tier too.
assert tier('rj_arith_v_cmp_eq_f16_w32_gfx950', 2) == 'hw-captured'
assert tier('rj_arith_v_cmp_eq_f16_w32_gfx950', 3) == 'hw-captured'
assert any(x['at'].endswith('COVERAGE.md:226')
           for x in mapping['rj_arith_v_cmp_eq_f16_w32_gfx950']['qualification_text']['evidence'])
# Not capture statements: "matching hardware" (register.h:31), "captured raw encodings"
# (wmma.h:409), "the captured 1184-bit table" (math.h:150), "captured before writes" (graphics.h:69).
for e in ('rj_arith_v_mov_b16_w32', 'rj_arith_v_mov_b16_w64', 'rj_arith_v_trig_preop_f64_w32',
          'rj_arith_v_trig_preop_f64_w32_gfx12', 'rj_arith_image_bvh_intersect_ray_w32',
          'rj_arith_v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12'):
    assert mapping[e]['qualification_text']['tier'] != 'hw-captured', e
# COVERAGE.md:567 shape lists name the gfx950 FP32/FP64 MFMA forms.
assert any(x['at'].endswith('COVERAGE.md:567') for x in
           mapping['rj_arith_v_mfma_f64_16x16x4_f64_w64_gfx950']['qualification_text']['evidence'])
# rj_arith_fp.h:169 "Both accept strict exact with active OMOD (W7900 captures)": W7900 is RDNA3,
# so not a capture of the _gfx12 forms, and the statement is about OMOD (feature-scoped).
for e in ('rj_arith_v_div_fmas_f32_w32_gfx12', 'rj_arith_v_div_fmas_f64_w64_gfx12',
          'rj_arith_v_div_fmas_f32_w32'):
    assert all(tier(e, m) != 'hw-captured' for m in (1, 2, 3, 7)), e
# rj_arith_fp.h:247 "Active RDNA3 OMOD follows ... (W7900 captures)" qualifies OMOD, not DIV_SCALE.
d = mapping['rj_arith_v_div_scale_f32_w32']
assert all(tier('rj_arith_v_div_scale_f32_w32', m) != 'hw-captured' for m in (1, 2, 3, 7))
assert any(a.endswith('rj_arith_fp.h:247') for a in d['qualification_text']['feature_scope_at'])
# COVERAGE.md:98 "... while keeping bit_exact_strict_with_fp_status ... rejected": no mode-3 claim.
assert tier('rj_arith_v_cvt_f32_fp8_w32_gfx950', 2) == 'hw-captured'
assert tier('rj_arith_v_cvt_f32_fp8_w32_gfx950', 3) != 'hw-captured'
assert tier('rj_arith_v_cvt_pk_fp8_f32_w32_gfx950', 3) != 'hw-captured'
# COVERAGE.md:645 names RX 5700 XT (gfx1010) and RX 6800 XT (gfx1030) captures.
assert tier('rj_arith_v_interp_p1_f32_w32_gfx1010', 2) == 'hw-captured'
assert build_mapping.hw_devices('Both accept strict exact with active OMOD (W7900 captures).') == {None}
assert build_mapping.hw_devices('the gfx1100 and gfx1201 captures match it') == {None, 'gfx12'}
# isa-identity is never a per-entry tier; gfx1150 statements are recorded only.
assert not any(m['qualification']['tier'] == 'isa-identity'
               for r in mapping.values() if not r['utility'] for m in r['modes'].values())
assert 'emulation/rocjitsu/lib/arith/COVERAGE.md:506' in \
    mapping['rj_arith_v_add_f32_w32_gfx1150']['qualification_text']['isa_identity_at']

# Exhaustive rule (M8 extents): one FP8 byte or one FP16 source with a preserved destination half
# are small; packed, dot, SAD/LERP/QSAD, matrix and accumulating scalar forms are not.
assert mapping['rj_arith_v_cvt_f32_fp8_w32_gfx1250']['verification']['exhaustive_bits'] == 8
assert mapping['rj_arith_v_exp_f16_w32']['verification']['exhaustive_bits'] == 16
for e in ('rj_arith_v_wmma_i32_16x16x64_iu8_w32', 'rj_arith_v_dot4_i32_iu8_w32', 'rj_arith_v_sad_u8_w32',
          'rj_arith_v_lerp_u8_w32', 'rj_arith_v_mqsad_u32_u8_w32', 'rj_arith_s_addk_co_i32',
          'rj_arith_v_sat_pk_u8_i16_w32'):
    assert not mapping[e]['verification']['exhaustive_candidate'], e

# gfx1250 classification.
assert cov['V_TANH_F32']['class_final'] == 'rj-arith/host-dependent'
assert cov['V_BITOP3_B32']['class_final'] == 'rj-arith/exact' and cov['V_BITOP3_B32']['flags']['shared']
assert not cov['V_BITOP3_B32']['flags']['host_ieee_mode7']
assert cov['S_GETREG_B32']['class_final'] == 'vm-arith'
assert cov['V_EXP_F16']['class_final'] == 'rj-arith/host-dependent'   # G2: double exp2 in mode 7
assert cov['V_NOP']['class_final'] == 'non-arith'
# G4 candidates (host FP arithmetic) only flag; V_CVT_F32_FP8 stays exact.
assert cov['V_CVT_F32_FP8']['class_final'] == 'rj-arith/exact' and cov['V_CVT_F32_FP8']['flags']['host_ieee_mode7']

# Gaps: G1-G6 plus generated rows; G4 observed reproduces M5b's 650 triples over 107 entries.
assert sorted(g['id'] for g in gaps if g['kind'] == 'gap') == ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']
nan = [g for g in gaps if g['kind'] == 'nan-observed']
assert (sum(len(g['input_sets']) for g in nan), len({g['entry'] for g in nan})) == (650, 107)
assert all(g['evidence'].startswith('inventory/db/m5b_nan_only.jsonl:') for g in nan)
cand = {(g['entry'], g['mode']) for g in gaps if g['kind'] == 'nan-candidate'}
assert ('rj_arith_v_sub_f16_w32', 0) in cand and ('rj_arith_v_bitop3_b32_w32', 0) not in cand
assert sorted(g['function'] for g in gaps if g['kind'] == 'modelable') == sorted(build_mapping.MODELABLE)
# gfx950 V_EXP/V_LOG F32/F16 mode 1 is per-call: an active OMOD (outside IEEE mode) runs the loose
# model, whose exp2f/log2f the default-control mode-1 closure does not show (cdna_unary.cpp:81-90,
# cdna_half.cpp:48-59). The G3 rows are mode 0's, cited there.
fallback = {g['id']: g for g in gaps if g.get('evidence_mode') is not None}
assert sorted(fallback) == sorted(
    f'G3:rj_arith_v_{op}_{t}_w{w}_gfx950:1:{op}2f' for op in ('exp', 'log') for t in ('f32', 'f16')
    for w in (32, 64)), sorted(fallback)
g = fallback['G3:rj_arith_v_exp_f32_w32_gfx950:1:exp2f']
assert g['evidence_mode'] == 0 and g['evidence'] == next(
    x['evidence'] for x in gaps if x['id'] == 'G3:rj_arith_v_exp_f32_w32_gfx950:0:exp2f')

# NaN freedom (SPEC 3) and output element layouts.
def free(e, m):
    return mapping[e]['modes'][str(m)].get('nan_freedom', 'none')


def layout(e, name):
    return next(o['nan_layout'] for o in mapping[e]['operands']['outputs'] if o['name'] == name)


# BITOP3: integer output, so freedom (mode 0 loose by rule) frees nothing; strict in mode 7.
assert layout('rj_arith_v_bitop3_b32_w32', 'd') == {'format': 'int', 'width': 32}
assert [free('rj_arith_v_bitop3_b32_w32', m) for m in (0, 1, 2, 3, 7)] == ['loose'] + ['none'] * 4
# gfx1250 FP32 ADD: f32 result, int status; mode 2 rejected (none). Best-effort runs the integer
# model (binary_exact/fma_exact in the M5b closure; SPEC section 0 item 2), not mode 0's host-float
# path: the mode-1 closure and outputs are mode 7's, and Compatibility resolves to strict inside
# the helper (fp/binary.cpp:338 resolve_compatibility(flags, BIT_EXACT_STRICT)), so mode 1 is
# bit-exact (exact-closure).
a = 'rj_arith_v_add_f32_w32_gfx1250'
assert layout(a, 'd') == {'format': 'f32', 'width': 32}
assert layout(a, 'excp_flag_user') == {'format': 'int', 'width': 32}
assert free(a, 0) == 'loose' and free(a, 2) == 'none' and free(a, 3) == 'none'
m1 = mapping[a]['modes']['1']
assert free(a, 1) == 'none' and m1['nan_freedom_rule'] == 'exact-closure'
assert [x['at'].split('arith/')[1] for x in m1['nan_freedom_evidence']] == \
    ['src/fp/binary.cpp:338', 'src/fp/fma.cpp:316']
# gfx1250 FP32 MUL: best effort gives mode 0's outputs through other functions than mode 0 and
# differs from mode 7, so it stays undecided; its dual-issue slot inherits that.
for e in ('rj_arith_v_mul_f32_w32_gfx1250', 'rj_arith_v_dual_mul_f32_w32_gfx1250'):
    assert free(e, 1) == 'unknown' and mapping[e]['modes']['1']['nan_freedom_rule'] == \
        'closure-differs', e
# half_unary.cpp:409-414: gfx908 FP16 TRANS rejects strict and resolves Compatibility to strict;
# best effort runs the same exact model (P31). The gfx1150 DX9 MUL slot runs the gfx12 exact path.
for e, site in (('rj_arith_v_rcp_f16_w32_gfx908', 'src/math/half_unary.cpp:414'),
                ('rj_arith_v_log_f16_w64_gfx908', 'src/math/half_unary.cpp:414'),
                ('rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150', 'src/dual/dual.cpp:311')):
    m1 = mapping[e]['modes']['1']
    assert (free(e, 1), m1['nan_freedom_rule']) == ('none', 'exact-closure'), e
    assert m1['nan_freedom_evidence'][0]['at'].split('arith/')[1] == site, e
m7 = mapping[a]['modes']['7']
assert free(a, 7) == 'none' and m7['nan_freedom_rule'] == 'helper-strict'
assert any(x['at'].endswith('src/fp/binary.cpp:338') for x in m7['nan_freedom_evidence'])
# Helper-level strict resolution hidden from M4 (probe matched only modes 0 and 1):
# math/half_trig.cpp:184.
for e, site in (('rj_arith_v_sin_f16_w32_gfx908', 'src/math/half_trig.cpp:184'),):
    m7 = mapping[e]['modes']['7']
    assert m7['compat']['matches'] == [0, 1] and m7['nan_freedom_rule'] == 'helper-strict', e
    assert [x['at'].split('arith/')[1] for x in m7['nan_freedom_evidence']] == [site], e
# half_minmax.cpp:152: V_PK_MINIMUM3_F16 forwards to packed_selection, whose leading statement
# resolves STRICT, so M4 has the value (strict wins over the probe's [0, 1]).
m7 = mapping['rj_arith_v_pk_minimum3_f16_w32']['modes']['7']
assert m7['compat'] == {'probe': 'loose', 'matches': [0, 1], 'static': 'strict',
                        'consistent': False}, m7['compat']
assert free('rj_arith_v_pk_minimum3_f16_w32', 7) == 'none' and 'nan_freedom_rule' not in m7
# MFMA/SMFMAC evaluate resolves LOOSE first (mfma_f32.cpp:402): the gfx950 FP32/FP64 forms, whose
# default-input probe matched every mode, are loose in mode 7 (static-loose).
for e in ('rj_arith_v_mfma_f32_32x32x2_f32_w64_gfx950', 'rj_arith_v_mfma_f64_16x16x4_f64_w64_gfx950'):
    m7 = mapping[e]['modes']['7']
    assert m7['compat']['static'] == 'loose' and m7['compat']['consistent'] is True, e
    assert (free(e, 7), m7['nan_freedom_rule']) == ('loose', 'static-loose'), e
# fp64.cpp:1596-1615: gfx950 V_RCP_F64 rejects an active OMOD (OMOD with output flushing outside
# IEEE mode) in strict mode and reruns best effort as Loose. The default-control probe never
# activates OMOD (no strict-only control), so the fallback is read from the source.
for e in ('rj_arith_v_rcp_f64_w32_gfx950', 'rj_arith_v_sqrt_f64_w64_gfx950'):
    m1 = mapping[e]['modes']['1']
    assert free(e, 1) == 'per-call' and m1['nan_freedom_rule'] == 'strict-fallback', e
    assert [x['at'].split('arith/')[1] for x in m1['nan_freedom_evidence']] == \
        ['src/fp/fp64.cpp:1608', 'src/fp/fp64.cpp:1611'], e
# The unsuffixed (gfx11) entry it calls has no fallback: mode 1 stays bit-exact.
assert free('rj_arith_v_rcp_f64_w32', 1) == 'none'
# mixed_mad.cpp:179-190: gfx950 V_MAD_MIX_F32 rejects strict outside IEEE mode (every probed call)
# and runs the MAD entry loose in best effort; in IEEE mode best effort runs the exact FMA entry.
m1 = mapping['rj_arith_v_mad_mix_f32_w32_gfx950']['modes']['1']
assert (m1['nan_freedom'], m1['nan_freedom_rule']) == ('per-call', 'strict-fallback'), m1
assert [x['at'].split('arith/')[1] for x in m1['nan_freedom_evidence']] == \
    ['src/fp/mixed_mad.cpp:186', 'src/fp/mixed_mad.cpp:189']
# Control combinations (M8 control_combinations.jsonl). mfma_f32.cpp:412: gfx950 MFMA F32 strict
# rejects CBSZ > 4 and flush_in != flush_out, so the single-bit mask (both flush flags) misses
# CBSZ 5 and 6 and wrongly covers both flush flags set; mfma_f64.cpp:23: F64 strict rejects ABS
# 5..7, which no single ABS bit reaches.
def rejects(*masks):
    return [{'controls': [hex(i), hex(f)], 'strict': 'rejects'} for i, f in masks]


x = mapping['rj_arith_v_mfma_f32_16x16x4_f32_w64_gfx950']['modes']['1']
assert x['nan_freedom_rule'] == 'strict-controls', x
assert x['nan_freedom_controls'] == ['0x0', '0x300000'], x
assert x['nan_freedom_control_exceptions'] == rejects((5, 0), (6, 0)) + [
    {'controls': ['0x0', '0x300000'], 'strict': 'accepts'}], x
x = mapping['rj_arith_v_mfma_f64_16x16x4_f64_w64_gfx950']['modes']['1']
assert x['nan_freedom_controls'] == ['0x7', '0x0'], x
assert x['nan_freedom_control_exceptions'] == rejects((0x28, 0), (0x30, 0)), x
# conversion16.cpp:806, minmax.cpp:786: gfx950 V_CVT_F16_F32 and V_MAXIMUM3_F32 reject strict
# only under an active OMOD (OMOD with FLUSH_OUTPUT; the conversion also needs SDWA), which no
# single control bit gives: per-call by combination, without a mask.
for e, inst in (('rj_arith_v_cvt_f16_f32_w32_gfx950', 0x10000),
                ('rj_arith_v_maximum3_f32_w64_gfx950', 0)):
    x = mapping[e]['modes']['1']
    assert (free(e, 1), x['nan_freedom_rule']) == ('per-call', 'strict-combinations'), e
    assert 'nan_freedom_controls' not in x, x
    assert x['nan_freedom_control_exceptions'] == rejects((inst | 0x40, 1 << 21),
                                                          (inst | 0x80, 1 << 21)), x
# conversion16.cpp:721: gfx942 V_CVT_F16_F32 resolves Compatibility to LOOSE only under SDWA, so
# mode 7 is not exact for every call; packed_conversion.cpp:441: gfx942 V_CVT_PK_RTZ_F16_F32
# rejects SDWA before reaching its conditional resolution (packed_conversion.cpp:266).
x = mapping['rj_arith_v_cvt_f16_f32_w32_gfx942']['modes']['7']
assert (x['nan_freedom'], x['nan_freedom_rule']) == ('unknown', 'compat-conditional'), x
assert [y['at'].split('arith/')[1] for y in x['nan_freedom_evidence']] == \
    ['src/conversion/conversion16.cpp:721'], x
assert free('rj_arith_v_cvt_pk_rtz_f16_f32_w32_gfx942', 7) == 'none'
assert free('rj_arith_v_cvt_pk_rtz_f16_f32_w32', 7) == 'unknown'
# div_fixup.cpp:246: the Wave64 CDNA FP16 DIV_FIXUP resolves Compatibility only to decide status
# reporting, so it is as loose in mode 7 as its Wave32 half.
for e in ('rj_arith_v_div_fixup_legacy_f16_w32', 'rj_arith_v_div_fixup_legacy_f16_w64',
          'rj_arith_v_div_fixup_f16_w32_gfx942', 'rj_arith_v_div_fixup_f16_w64_gfx942'):
    assert (free(e, 7), mapping[e]['modes']['7']['nan_freedom_rule']) == ('loose', 'probe-loose'), e
# div_fixup.cpp:641-663: gfx950 FP16 DIV_FIXUP hands an active-OMOD call without DPP to the gfx942
# entry (loose in mode 7) with Compatibility unresolved, so its helper-level strict sites do not
# make mode 7 bit-exact.
for e, site in (('rj_arith_v_div_fixup_f16_w32_gfx950', 'src/fp/div_fixup.cpp:741'),
                ('rj_arith_v_div_fixup_legacy_f16_w64_gfx950', 'src/fp/div_fixup.cpp:749')):
    m7 = mapping[e]['modes']['7']
    assert (free(e, 7), m7['nan_freedom_rule']) == ('unknown', 'reaches-loose'), e
    assert [x['at'].split('arith/')[1] for x in m7['nan_freedom_evidence']] == [site], e
assert free('rj_arith_v_div_fixup_f32_w32_gfx950', 7) == 'none'
# scalar_fp.cpp:182: gfx1250 S_ADD_F32 Compatibility resolves to Loose (probe and closure agree).
assert free('rj_arith_s_add_f32_gfx1250', 7) == 'loose'
assert layout('rj_arith_s_add_f32_gfx1250', 'd') == {'format': 'f32', 'width': 32}
# gfx1250 packed FP16 WMMA (wmma_gfx1250_half.cpp:26) resolves Compatibility to Loose, but
# rj_arith_wmma.h:61 promises "deterministic NaN priority applies only to Compatibility": not free.
h = 'rj_arith_v_wmma_f16_16x16x32_f16_w32'
assert free(h, 7) == 'none' and mapping[h]['modes']['7']['nan_freedom_rule'] == 'upstream-nan-priority'
assert layout(h, 'd') == {'format': 'f16', 'width': 16}
assert cov['V_WMMA_F16_16X16X32_F16']['class_final'] == 'rj-arith/host-dependent'
assert free('rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32', 7) == 'none'
assert layout('rj_arith_v_wmma_bf16f32_16x16x32_bf16_w32', 'd') == {'format': 'bf16', 'width': 16}
# fp/fp64.cpp:79 "gfx1250 Compatibility uses mode 1 to retain NaN priority": gfx1250 FP64 FMA is
# not free in mode 7; the source comment names gfx1250 only, so gfx908 FP64 stays loose.
assert free('rj_arith_v_fma_f64_w32_gfx1250', 7) == 'none'
assert any(x['at'].endswith('src/fp/fp64.cpp:79') for x in
           mapping['rj_arith_v_fma_f64_w32_gfx1250']['modes']['7']['nan_freedom_evidence'])
assert free('rj_arith_v_ceil_f64_w32_gfx908', 7) == 'loose'
# gfx1250 V_RCP/RSQ/SQRT_F64 start by resolving Compatibility to Loose (fp64.cpp:1493), so the
# fp64 template comment cannot apply; FMAAK keeps it (literal_fma64 runs the FMA entry, which
# keeps Compatibility for its best-effort path).
for e in ('rj_arith_v_rcp_f64_w32_gfx1250', 'rj_arith_v_sqrt_f64_w32_gfx1250'):
    assert (free(e, 7), mapping[e]['modes']['7']['nan_freedom_rule']) == ('loose', 'static-loose'), e
assert free('rj_arith_v_fmaak_f64_w32_gfx1250', 7) == 'none'
# rj_arith_fp.h:136 (gfx950 legacy multiply) is the last block above the gfx1250 V_MUL_DX9_ZERO_F32
# declarations, which have none of their own: it is not their contract.
for e in ('rj_arith_v_mul_dx9_zero_f32_w32_gfx1250', 'rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx1250'):
    assert (free(e, 7), mapping[e]['modes']['7']['nan_freedom_rule']) == ('loose', 'probe-loose'), e
assert free('rj_arith_v_mul_legacy_f32_w32_gfx950', 7) == 'none'
# RDNA2 FP64 FMA saves the unresolved flags before loose_only (fp64.cpp:2106) and runs the gfx11
# entry with them: that entry's header promise (rj_arith_fp.h:1115) still applies.
assert free('rj_arith_v_fma_f64_w32_gfx10', 7) == 'none'
# rj_arith_graphics.h:224/:89: mixed and gfx10 FP16 interpolation P10/P1LL/P1LV write FP32 D; P2
# writes FP16.
for e in ('rj_arith_v_interp_p10_f16_f32_w32', 'rj_arith_v_interp_p10_rtz_f16_f32_w64',
          'rj_arith_v_interp_p1ll_f16_w32_gfx10', 'rj_arith_v_interp_p1lv_f16_w64_gfx10'):
    assert {k: layout(e, 'd')[k] for k in ('format', 'width')} == {'format': 'f32', 'width': 32}, e
    assert layout(e, 'd')['at'].rsplit('/', 1)[1] in ('rj_arith_graphics.h:224',
                                                      'rj_arith_graphics.h:89'), e
assert layout('rj_arith_v_interp_p2_f16_f32_w32', 'd') == {'format': 'f16', 'width': 16}
assert layout('rj_arith_v_interp_p2_f16_w32_gfx10', 'd') == {'format': 'f16', 'width': 16}
# U1 (SPEC 10): the BF8xBF8 F16 WMMA runs Loose in Compatibility; its G4 rows are covered.
u = 'rj_arith_v_wmma_f16_16x16x64_bf8_bf8_w32'
assert free(u, 7) == 'loose' and cov['V_WMMA_F16_16X16X64_BF8_BF8']['class_final'] == 'rj-arith/compat-only'
assert all(g['covered_by_nan_freedom'] for g in gaps if g.get('gap') == 'G4' and g.get('entry') == u
           and g['mode'] in (0, 1, 7))
# rj_arith_conversion.h:1608: gfx942 FP8/BF8 narrowing is FNUZ, gfx950 OCP; gfx1250 FP8 is OCP, or
# unsigned E5M3 (sole NaN 0xff) when CLAMP is set; BF8 stays OCP.
assert layout('rj_arith_v_cvt_pk_fp8_f32_w32_gfx942', 'd') == {'format': 'fp8_e4m3_fnuz', 'width': 8}
assert layout('rj_arith_v_cvt_sr_bf8_f32_w64_gfx942', 'd') == {'format': 'bf8_e5m2_fnuz', 'width': 8}
assert layout('rj_arith_v_cvt_pk_fp8_f32_w32_gfx950', 'd') == {'format': 'fp8_e4m3', 'width': 8}
lay = layout('rj_arith_v_cvt_pk_fp8_f32_w32_gfx1250', 'd')
assert {k: lay[k] for k in ('format', 'width', 'clamp')} == \
    {'format': 'fp8_e4m3', 'width': 8, 'clamp': 'fp8_e5m3'}, lay
assert lay['at'].endswith('rj_arith_conversion.h:1608') and 'E5M3 via CLAMP' in lay['quote'], lay
assert layout('rj_arith_v_cvt_sr_fp8_f16_w64', 'd')['at'].endswith('rj_arith_conversion.h:1694')
assert layout('rj_arith_v_cvt_pk_bf8_f32_w32_gfx1250', 'd') == {'format': 'bf8_e5m2', 'width': 8}
# rj_arith_conversion.h:109: the unsuffixed FP32 narrowing is OCP.
assert layout('rj_arith_v_cvt_pk_fp8_f32_w32', 'd') == {'format': 'fp8_e4m3', 'width': 8}
# Comparisons write masks; FP64 results are 64-bit elements.
assert layout('rj_arith_v_cmp_eq_f16_w64', 'd') == {'format': 'int', 'width': 64}
assert layout('rj_arith_v_add_f64_w32', 'd') == {'format': 'f64', 'width': 64}
# unary.cpp:1133: gfx942 V_CEIL_F32 rejects mode 2 but resolves Compatibility to strict: mode 7 is
# bit-exact although its probe matches only modes 0 and 1.
assert mapping['rj_arith_v_ceil_f32_w32_gfx942']['modes']['7']['compat']['matches'] == [0, 1]
assert free('rj_arith_v_ceil_f32_w32_gfx942', 7) == 'none'
# half_binary.cpp:1610: V_PK_ADD_F16 resolves to Loose but hands the Compatibility flag to its
# kernel (mode 7 matches strict, not loose), and rj_arith_fp.h:857 promises that Compatibility
# preserves selected gfx11 input NaN bits: not free.
p = mapping['rj_arith_v_pk_add_f16_w32']['modes']['7']
assert free('rj_arith_v_pk_add_f16_w32', 7) == 'none' and p['nan_freedom_rule'] == 'upstream-nan-priority'
assert [x['at'].rsplit('/', 1)[1] for x in p['nan_freedom_evidence']] == ['rj_arith_fp.h:857']
# gfx1250 packed FP16 MINIMUM rejects NaN inputs in strict only: mode 1 is per call.
assert free('rj_arith_v_pk_minimum_f16_w32_gfx1250', 1) == 'per-call'
# Every G4 row of mode 0 is covered; G4 rows of modes 2 and 3 stay open (NaN-input verification).
g4 = [g for g in gaps if g.get('gap') == 'G4' and g.get('entry')]
assert all(g['covered_by_nan_freedom'] for g in g4 if g['mode'] == 0)
assert sum(1 for g in g4 if g['mode'] == 2 and not g['covered_by_nan_freedom']) == 674
assert sum(1 for g in g4 if g['mode'] == 3 and not g['covered_by_nan_freedom']) == 248
# inventory/g4_verification.json (tools/g4_verification.py) lists exactly those nan-candidate rows;
# their oracle_verified is its verified.
ver_path = os.path.join(os.path.dirname(os.path.abspath(db)), 'g4_verification.json')
if os.path.exists(ver_path):
    ver = json.load(open(ver_path))['rows']
    for g in g4:
        v = ver.get(g['entry'], {}).get(str(g['mode']))
        if g['kind'] == 'nan-candidate' and g['mode'] in (2, 3):
            assert v and g['oracle_verified'] is v['verified'], (g['id'], v)
            assert g['oracle_basis'] == v['basis'], g['id']
        else:
            assert v is None and 'oracle_verified' not in g, g['id']

# Primitives: the 23 survey groups are present.
survey = ['bit-layer', 'decode', 'parametric-rounding', 'stochastic-narrowing', 'exact-fma',
          'fp64-rounding', 'integral-rounding', 'round-to-odd', 'status-classification',
          'source-modifiers', 'output-modifiers', 'nan-policy', 'selection', 'compare-predicates',
          'fixed-point-transcendental', 'two-over-pi-table', 'division-helpers',
          'aligned-dot-accumulation', 'ordered-fma-chain', 'matrix-layouts', 'integer-ops',
          'lane-permutation-exec', 'graphics-fixed-point']
assert set(survey) <= set(prims), set(survey) - set(prims)

# Clause classifier units.
assert build_mapping.clause_tier('gfx1250 inherits the gfx12 numeric model') == 'inherited-model'
assert build_mapping.clause_tier('strict exact is unsupported pending gfx1250 captures') is None
assert build_mapping.clause_tier('calibrated against MI350X captures in Compatibility') == 'hw-captured'
assert build_mapping.clause_tier('OMOD and CLAMP are accepted but ignored, matching hardware.') is None
assert build_mapping.clause_tier('replay against gfx1100 captures does not constitute native '
                                 'RDNA3.5 hardware qualification') is None
assert build_mapping.clause_tier('calibrated against MI350X hardware captures and accept strict, '
                                 'which has no architectural FP-status output') == 'hw-captured'
assert build_mapping.clause_tier('Assumes default host FP controls') is None
assert build_mapping.arch_mentions('gfx1250 inherits the gfx12 numeric model', 'gfx12') == (False, True)
assert build_mapping.arch_mentions('gfx1250 inherits the gfx12 numeric model', 'gfx1250') == (True, True)

# The whole database, the citations and the reports validate.
rc = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'validate_inventory.py'),
                     os.path.dirname(db), '--no-regenerate'], capture_output=True, text=True)
assert rc.returncode == 0, rc.stdout[-2000:]
print('test_inventory_mapping: ok')
