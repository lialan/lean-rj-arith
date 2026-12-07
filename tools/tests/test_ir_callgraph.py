# SPDX-License-Identifier: MIT
"""Checks ir_callgraph.py output against facts verified by hand at e74d2436.

Usage: test_ir_callgraph.py FUNCTIONS_JSONL CLOSURE_JSONL
  The M5 discrepancy rows are read from discrepancies/M5.jsonl next to CLOSURE_JSONL.
"""
import json
import os
import sys

functions = [json.loads(l) for l in open(sys.argv[1])]
closures = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    closures[r['entry']] = r
by_name = {}
for f in functions:
    by_name.setdefault(f['name'], []).append(f)


def reached(entry):
    return [functions[i] for i in closures[entry]['functions']]


assert [f['id'] for f in functions] == list(range(len(functions)))
keys = [(f['name'], f['tu']) for f in functions]
assert keys == sorted(keys), 'ids must follow mangled-name order'
# 9,383 distinct mangled names. Internal-linkage functions get one record per
# TU: 50 anonymous-namespace templates share a name across TUs but differ.
assert len(by_name) == 9383
assert len(functions) == 9480, len(functions)
convert = by_name['_ZN12_GLOBAL__N_17convertILi32ELN8rocjitsu5arith'
                  '12ScaledSourceE2ELNS2_17ScaledDestinationE2ELb1EEEimmmPKPjPKPKjSB_']
assert sorted(f['tu'] for f in convert) == ['lib/arith/src/conversion/scaled_widen.cpp',
                                            'lib/arith/src/conversion/wide_scaled_widen.cpp'], convert
# An internal call resolves within its own TU: half_dot.cpp's dot<> adds
# separately; dot.cpp's and fp8_dot.cpp's dot<> of the same name use fmaf.
dots = [f for f in reached('rj_arith_v_dot2_bf16_bf16_w32') if f['name'].startswith('_ZN12_GLOBAL__N_13dotI')]
assert dots and all(f['tu'] == 'lib/arith/src/dot/half_dot.cpp' for f in dots), dots
assert 'llvm.fma' not in closures['rj_arith_v_dot2_bf16_bf16_w32']['fp_ops']
assert all(functions[c]['tu'] == f['tu'] for f in functions if f['linkage'] == 'internal'
           for c in f['calls'] if functions[c]['linkage'] == 'internal')

# Definition sites come from the DISubprogram, not from the first includer.
assert by_name['rj_arith_v_bitop3_b32_w32'][0]['defined_file'] == 'lib/arith/src/integer/boolean.cpp'
resolve = by_name['_ZN8rocjitsu5arith8baseline21resolve_compatibilityEmm'][0]
assert resolve['tu'].endswith('.cpp') and resolve['linkage'] == 'linkonce_odr'
assert (resolve['defined_file'], resolve['defined_line']) == ('lib/arith/src/common/validation.h', 46), resolve

assert len(closures) == 4067, len(closures)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in closures.values())
assert all(not r['external'].get('unresolved') for r in closures.values())
classes = {}
for r in closures.values():
    for cls, names in r['external'].items():
        classes.setdefault(cls, set()).update(names)
counts = {cls: len(names) for cls, names in classes.items()}
assert counts == {'simd-alternative': 1724, 'llvm-intrinsic': 27, 'libm': 11}, counts

bitop3 = closures['rj_arith_v_bitop3_b32_w32']
assert bitop3['host_fp'] is False and bitop3['libm'] == [] and bitop3['libm_shipped'] == [], bitop3
assert bitop3['defined_in'].startswith('lib/arith/src/')
assert any('truth_table' in f['demangled'] for f in reached('rj_arith_v_bitop3_b32_w32'))
tanh = closures['rj_arith_v_tanh_f32_w32_gfx1250']
assert 'tanhf' in tanh['libm'] and 'tanhf' in tanh['libm_shipped']
add = closures['rj_arith_v_add_f32_w32_gfx1250']
assert add['host_fp'] is True and add['fp_ops'].get('fadd', 0) > 0, add['fp_ops']
assert 'rj_arith_v_fma_f32_w32_gfx12' in {f['name'] for f in reached('rj_arith_v_add_f32_w32_gfx1250')}
cmp = closures['rj_arith_s_cmp_eq_f32']
assert set(cmp['fp_ops']) == {'fcmp'} and cmp['host_fp'] is False, cmp['fp_ops']
assert all(0 <= i < len(functions) for r in closures.values() for i in r['functions'])
assert all(r['closure_size'] == len(r['functions']) for r in closures.values())
# The BVH kernels are reached through a stored function pointer, not a direct call.
bvh = closures['rj_arith_image_bvh_intersect_ray_w32']['external']['simd-alternative']
assert any('bvh_x86_64_v3' in n for n in bvh) and any('bvh_x86_64_v4' in n for n in bvh), bvh

# libm_shipped: pseudo_scalar.cpp's llvm.exp2.f32 is an exp2f call in the GCC
# build; GCC inlines sqrtf as sqrtss, so sqrtf is never shipped.
s_exp = closures['rj_arith_v_s_exp_f32']
assert s_exp['libm'] == [] and 'exp2f' in s_exp['libm_shipped'], s_exp
assert not any('sqrtf' in r['libm_shipped'] for r in closures.values())

rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(sys.argv[2]), 'discrepancies', 'M5.jsonl'))]
assert rows and all(r['explanation'] for r in rows), [r['subject'] for r in rows if not r['explanation']]
print('test_ir_callgraph: ok')
