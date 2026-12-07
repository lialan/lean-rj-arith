# SPDX-License-Identifier: MIT
"""Checks build_mapping.py / report.py output against facts read from the upstream source at
e74d2436 and the Lean sources of this repository.

Usage: test_inventory_mapping.py [DB_DIR]   (default inventory/db)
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

# integer/boolean.cpp:471: rj_arith_v_bitop3_b32_w32 returns bitop3<false>(...) after
# resolve_compatibility(flags, BIT_EXACT_STRICT); RjArith/Int/Bitop3.lean defines
# RjArith.Int.bitop3 and RjArith/Api/Integer.lean the mirror, whose DPP branch throws notTranslated.
b = mapping['rj_arith_v_bitop3_b32_w32']
assert b['defined_at'].endswith('src/integer/boolean.cpp:471'), b['defined_at']
assert b['forwards_to']['kind'] == 'explicit-template' and b['forwards_to']['name'] == 'bitop3'
assert b['lean']['kernel'] == 'RjArith.Int.bitop3' and b['lean']['module'] == 'RjArith.Int.Bitop3', b['lean']
assert b['lean']['status'] == 'translated (DPP pending)', b['lean']
assert b['lean']['mirror_existing'] == 'RjArith.Api.rj_arith_v_bitop3_b32_w32'
assert b['gaps'] == [] and not b['closure']['host_fp'] and b['closure']['libm_shipped'] == []
assert b['modes']['2']['support'] == 'ok'
assert b['modes']['2']['qualification']['tier'] != 'rejected'
assert b['modes']['0']['qualification']['tier'] == 'loose'
assert b['modes']['7']['compat'] == {'probe': 'strict', 'matches': [0, 1, 2, 3], 'static': 'strict',
                                    'consistent': True}, b['modes']['7']['compat']
assert b['gfx1250_instructions'] == ['V_BITOP3_B32'] and b['architectures'] == ['gfx1250']
assert 'integer-ops' in b['primitives']['static']
assert b['verification']['exhaustive_bits'] == 96 and not b['verification']['exhaustive_candidate']

# math/tanh_gfx1250.cpp: Compatibility resolves to LOOSE and every non-NaN lane is evaluated with
# __builtin_tanhf; strict modes return UNSUPPORTED_SEMANTICS (SPEC 10 G1, decision 3).
t = mapping['rj_arith_v_tanh_f32_w32_gfx1250']
assert 'G1' in t['modes']['7']['gaps'] and t['modes']['7']['libm'] == {'tanhf': 'gap:G1'}
assert t['modes']['2']['qualification']['tier'] == 'rejected'
assert t['modes']['7']['qualification']['tier'] == 'loose'
assert 'host-libm-math' in t['primitives']['static']
g1 = [g for g in gaps if g.get('id') == 'G1'][0]
assert g1['decision']['text'].startswith('3. Host-libm-dependent') and 'notTranslated' in g1['decision']['text']
assert any(g.get('id') == 'G1:rj_arith_v_tanh_f32_w32_gfx1250:7:tanhf' for g in gaps)

# fp/binary.cpp:329/332 (survey): gfx1250 FP32 ADD rejects mode 2 (UNSUPPORTED_SEMANTICS) and mode 3
# (UNSUPPORTED_FP_STATUS); the VM also refuses strict for V_ADD_F32 (generated/cdna5/vop2_exec.cpp).
a = mapping['rj_arith_v_add_f32_w32_gfx1250']
assert a['modes']['2']['support'] == 'unsupported_semantics'
assert a['modes']['3']['support'] == 'unsupported_fp_status'
assert cov['V_ADD_F32']['class_final'] == 'rj-arith/compat-only'

# wmma/wmma_gfx1250_half.cpp:26-35: Compatibility is loose, strict unsupported; the loose host-float
# accumulation shows binary-dependent NaN payloads (M5b nan_only).
w = mapping['rj_arith_v_wmma_f32_16x16x32_f16_w32']
assert w['modes']['2']['qualification']['tier'] == 'rejected'
assert w['modes']['7']['compat']['probe'] == 'loose' and 'G4' in w['modes']['7']['gaps']
assert cov['V_WMMA_F32_16X16X32_F16']['class_final'] == 'rj-arith/host-dependent'

# Header contract rj_arith_conversion.h:200: "gfx1250 inherits the gfx12 numeric model; strict
# exact is unsupported pending gfx1250 captures."
c = mapping['rj_arith_v_cvt_pk_u8_f32_w32_gfx1250']
assert c['qualification_text']['tier'] == 'inherited-model'
assert c['qualification_text']['evidence'][0]['at'].endswith('rj_arith_conversion.h:200')
assert c['modes']['2']['qualification']['tier'] == 'rejected'

# COVERAGE.md:226: gfx950 FP16/FP32/FP64 comparisons are empirically calibrated (MI350X).
h = mapping['rj_arith_v_cmp_eq_f16_w32_gfx950']
assert h['modes']['2']['qualification']['tier'] == 'hw-captured'
assert any(x['at'].endswith('COVERAGE.md:226') for x in h['qualification_text']['evidence'])

# Exhaustive rule: v_cvt_f32_fp8 reads one FP8 element per lane.
f = mapping['rj_arith_v_cvt_f32_fp8_w32_gfx1250']
assert f['verification']['exhaustive_candidate'] and f['verification']['exhaustive_bits'] == 8

# gfx1250 classification.
assert cov['V_TANH_F32']['class_final'] == 'rj-arith/host-dependent'
assert cov['V_BITOP3_B32']['class_final'] == 'rj-arith/exact' and cov['V_BITOP3_B32']['flags']['shared']
assert cov['S_GETREG_B32']['class_final'] == 'vm-arith'
assert cov['V_EXP_F16']['class_final'] == 'rj-arith/host-dependent'   # G2: double exp2 in mode 7
assert cov['V_NOP']['class_final'] == 'non-arith'

# Gaps: G1-G6 plus generated rows; G4 reproduces M5b's 650 NaN-only triples over 107 entries.
assert sorted(g['id'] for g in gaps if g['kind'] == 'gap') == ['G1', 'G2', 'G3', 'G4', 'G5', 'G6']
nan = [g for g in gaps if g['kind'] == 'nan-payload']
assert (sum(len(g['input_sets']) for g in nan), len({g['entry'] for g in nan})) == (650, 107)
assert sorted(g['function'] for g in gaps if g['kind'] == 'modelable') == sorted(build_mapping.MODELABLE)

# Primitives: the 23 survey groups are present; every M5 function is attached once.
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
assert build_mapping.clause_tier('on the basis of ISA identity with gfx1100 captures') == 'isa-identity'
assert build_mapping.clause_tier('Assumes default host FP controls') is None
assert build_mapping.arch_mentions('gfx1250 inherits the gfx12 numeric model', 'gfx12') == (False, True)
assert build_mapping.arch_mentions('gfx1250 inherits the gfx12 numeric model', 'gfx1250') == (True, True)

# The whole database and the reports validate.
rc = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'validate_inventory.py'),
                     os.path.dirname(db)], capture_output=True, text=True)
assert rc.returncode == 0, rc.stdout[-2000:]
print('test_inventory_mapping: ok')
