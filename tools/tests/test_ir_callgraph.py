# SPDX-License-Identifier: MIT
"""Checks ir_callgraph.py output against facts verified by hand at e74d2436.

Usage: test_ir_callgraph.py FUNCTIONS_JSONL CLOSURE_JSONL
"""
import json
import sys

functions = [json.loads(l) for l in open(sys.argv[1])]
closures = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    closures[r['entry']] = r

assert [f['id'] for f in functions] == list(range(len(functions)))
keys = [(f['name'], f['tu']) for f in functions]
assert keys == sorted(keys), 'ids must follow mangled-name order'
# 9,383 distinct mangled names. Internal-linkage functions get one record per
# TU: 50 anonymous-namespace templates share a name across TUs but differ.
assert len({f['name'] for f in functions}) == 9383
assert len(functions) == 9480, len(functions)
convert = [f for f in functions if f['name'] == '_ZN12_GLOBAL__N_17convertILi32ELN8rocjitsu5arith'
           '12ScaledSourceE2ELNS2_17ScaledDestinationE2ELb1EEEimmmPKPjPKPKjSB_']
assert sorted(f['tu'] for f in convert) == ['lib/arith/src/conversion/scaled_widen.cpp',
                                            'lib/arith/src/conversion/wide_scaled_widen.cpp'], convert

assert len(closures) == 4067, len(closures)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in closures.values())
assert all(not r['external'].get('unresolved') for r in closures.values())
reached = {}
for r in closures.values():
    for cls, names in r['external'].items():
        reached.setdefault(cls, set()).update(names)
counts = {cls: len(names) for cls, names in reached.items()}
assert counts == {'simd-alternative': 1724, 'llvm-intrinsic': 27, 'libm': 11}, counts

bitop3 = closures['rj_arith_v_bitop3_b32_w32']
assert bitop3['host_fp'] is False and bitop3['libm'] == [], bitop3
assert bitop3['defined_in'].startswith('lib/arith/src/')
assert 'tanhf' in closures['rj_arith_v_tanh_f32_w32_gfx1250']['libm']
add = closures['rj_arith_v_add_f32_w32_gfx1250']
assert add['host_fp'] is True and add['fp_ops'].get('fadd', 0) > 0, add['fp_ops']
assert all(0 <= i < len(functions) for r in closures.values() for i in r['functions'])
assert all(r['closure_size'] == len(r['functions']) for r in closures.values())
# The BVH kernels are reached through a stored function pointer, not a direct call.
bvh = closures['rj_arith_image_bvh_intersect_ray_w32']['external']['simd-alternative']
assert any('bvh_x86_64_v3' in n for n in bvh) and any('bvh_x86_64_v4' in n for n in bvh), bvh
print('test_ir_callgraph: ok')
