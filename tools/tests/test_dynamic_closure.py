# SPDX-License-Identifier: MIT
"""Checks dynamic_closure.py output against facts read from the upstream source at e74d2436.

Usage: test_dynamic_closure.py [DB_DIR]   (default inventory/db)
"""
import json
import sys

db = sys.argv[1] if len(sys.argv) > 1 else 'inventory/db'
functions = [json.loads(l) for l in open(f'{db}/functions.jsonl')]
closures = {}
for line in open(f'{db}/closure.jsonl'):
    r = json.loads(line)
    closures[r['entry']] = r
dyn = {}
for line in open(f'{db}/dynamic_closure.jsonl'):
    r = json.loads(line)
    dyn[(r['entry'], r['mode'])] = r

assert len(dyn) == 4064 * 8, len(dyn)
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in dyn.values())
assert all(r['size'] == len(r['functions']) + len(r['unmapped']) + len(r.get('ambiguous', []))
           for r in dyn.values())
assert all(isinstance(r['libm_called'], dict) for r in dyn.values())

# Every mapped function lies in the entry's static (M5) closure, and every libm call in its
# libm_shipped.
for (e, m), r in dyn.items():
    static = set(closures[e]['functions'])
    assert set(r['functions']) <= static, (e, m, sorted(set(r['functions']) - static))
    assert set(r['libm_called']) <= set(closures[e]['libm_shipped']), (e, m, r['libm_called'])


def names(entry, mode):
    return {functions[i]['demangled'] for i in dyn[(entry, mode)]['functions']}


# math/tanh_gfx1250.cpp: run<> resolves COMPATIBILITY (mode 7) to LOOSE and evaluates every
# non-NaN lane with __builtin_tanhf (tanh_bits); mode 2 (BIT_EXACT_STRICT) returns
# UNSUPPORTED_SEMANTICS right after validate(), before any lane is touched.
tanh = 'rj_arith_v_tanh_f32_w32_gfx1250'
assert dyn[(tanh, 7)]['libm_called'].get('tanhf') == 32, dyn[(tanh, 7)]['libm_called']
assert dyn[(tanh, 2)]['libm_called'] == {}, dyn[(tanh, 2)]['libm_called']
assert dyn[(tanh, 7)]['any_success'] and not dyn[(tanh, 2)]['any_success']
assert '(anonymous namespace)::tanh_bits(unsigned int)' in names(tanh, 7)
assert '(anonymous namespace)::tanh_bits(unsigned int)' not in names(tanh, 2)

# integer/boolean.cpp: bitop3<false> applies truth_table (:381) to every active lane in
# every accepted mode, through its two lambdas `choose` and `bit` (clang names them $_0, $_1;
# GCC {lambda(unsigned int, unsigned int, unsigned int)#1}, {lambda(int)#1}). No host FP.
bitop3 = 'rj_arith_v_bitop3_b32_w32'
truth = ('(anonymous namespace)::truth_table(unsigned int, unsigned int, unsigned int, '
         'unsigned char)')
assert dyn[(bitop3, 2)]['libm_called'] == {} and dyn[(bitop3, 2)]['any_success']
assert truth in names(bitop3, 2), names(bitop3, 2)
assert {truth + '::$_0::operator()(unsigned int, unsigned int, unsigned int) const',
        truth + '::$_1::operator()(int) const'} <= names(bitop3, 2)
assert dyn[(bitop3, 2)]['unmapped'] == []

# common/validation.h: reserved modes 4..6 fail validate_semantics before any arithmetic.
assert all(not r['libm_called'] and not r['any_success'] for (e, m), r in dyn.items() if m in (4, 5, 6))

# The mfma headers' static inline rj_arith_mfma_a_source_lane (extern "C" block) is unmangled in
# GCC; it maps to clang's per-TU _ZL27rj_arith_mfma_a_source_lanejjjj of the entry's own TU.
i8 = dyn[('rj_arith_v_mfma_i32_16x16x16_i8_w64_gfx908', 0)]
lane = [functions[i] for i in i8['functions'] if 'rj_arith_mfma_a_source_lane' in functions[i]['name']]
assert [f['tu'] for f in lane] == ['lib/arith/src/mfma/matrix_i8.cpp'], lane

rows = [json.loads(l) for l in open(f'{db}/discrepancies/M5b.jsonl')]
assert all(r['explanation'] for r in rows), [r['subject'] for r in rows if not r['explanation']]
assert not any(r['subject'].startswith(('outside_static:', 'libm_outside_static:', 'crash:'))
               for r in rows)
# m5b_nan_only.jsonl carries the (entry, mode, input set) triples behind the nan_only row.
nan = [json.loads(l) for l in open(f'{db}/m5b_nan_only.jsonl')]
row = [r for r in rows if r['subject'] == 'm8_outputs:nan_only'][0]
by_mode = {}
for r in nan:
    by_mode[r['mode']] = by_mode.get(r['mode'], 0) + len(r['input_sets'])
assert (f"in {sum(by_mode.values())} (entry, mode, input set) triples over "
        f"{len({r['entry'] for r in nan})} entries (by mode {dict(sorted(by_mode.items()))})") in row['issue']
assert all(r['upstream_commit'] == 'e74d2436033fa1b00b26d3fbff0d9a7fbd70b9d3' for r in nan)
# fp/half_binary.cpp:152-161: v_sub_f16 evaluates x + (-y) on the host; with the all-ones set x and
# -y are NaNs of opposite sign, so the result depends on the compiled operand order.
assert {'entry': 'rj_arith_v_sub_f16_w32', 'mode': 0} in [{k: r[k] for k in ('entry', 'mode')} for r in nan]
print('test_dynamic_closure: ok')
