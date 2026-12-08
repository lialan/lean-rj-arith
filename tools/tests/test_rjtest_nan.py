# SPDX-License-Identifier: MIT
"""Runner test of the NaN-freedom comparison (docs/SPEC.md §3, docs/vector-format.md).

tools/tests/rjtest_nan/ holds one vector per file. Most use the test-only entry
`__test_nan_freedom` (RjArithTest/Vectors.lean): its `in.rep` is the representative result in
`in.format`, elements in the `in.written` mask of lanes active in `exec` are free, and `out.d`
plays the oracle. `pass_*` vectors differ from the representative only in free NaN elements and
must pass; `fail_*` vectors must fail with the expected operand/lane/element message;
`reject_*` vectors are refused: the synthetic entry outside its test, and an `out` whose operand
names do not match the mirror's. `*_bitop3_select_a*` replay a real integer mirror in loose
mode (table 0xf0 copies A, whose lane 0 is a NaN pattern): exact output passes, and a NaN-to-NaN
change fails as an exact element. `*_two_vgprs`, `*_three_vgprs*` and `*_fp6_*` cover elements
in later VGPRs, elements that cross a VGPR boundary and lane bits above the last whole element
(the word-level comparison of `RjArith/Core/NaN.lean`, "Executable fast path").

Usage: test_rjtest_nan.py   (from the repository root, after `lake build rjtest`)
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_nan')
EXPECT = {
    'pass_f16x2': None,
    'pass_bf16x2': None,
    'pass_f32': None,
    'pass_f64_two_vgprs': None,
    'pass_fp8_e4m3x4': None,
    'pass_bf8_e5m2x4': None,
    'fail_not_written': 'operand d lane 0 element 1 (f16, exact): Lean 0x7e00, oracle 0x7e01\n',
    'fail_rep_not_nan': 'operand d lane 0 element 0 (f32, free): Lean 0x3f800000,'
                        " oracle 0x7fc00000; Lean's element is not NaN",
    'fail_inactive_lane': 'operand d lane 1 element 0 (f32, exact): Lean 0x7fc00000,'
                          ' oracle 0x7fc00001\n',
    'fail_inf_sign': "operand d lane 0 element 0 (f16, free): Lean 0x7c00, oracle 0xfc00;"
                     " Lean's element is not NaN",
    'fail_nan_to_non_nan': 'operand d lane 0 element 0 (f32, free): Lean 0x7fc00000,'
                           " oracle 0x7f800000; the oracle's element is not NaN",
    'fail_fnuz_e4m3': 'operand d lane 0 element 0 (fp8_e4m3_fnuz, free): Lean 0x80, oracle 0xff;'
                      " the oracle's element is not NaN",
    'fail_fnuz_e5m2': 'operand d lane 0 element 0 (bf8_e5m2_fnuz, free): Lean 0xff, oracle 0xfe;'
                      " Lean's element is not NaN",
    'fail_int_no_nan': 'operand d lane 0 element 0 (int, free): Lean 0x7fc00000,'
                       " oracle 0x7fc00001; Lean's element is not NaN",
    'fail_f64_low_word': 'operand d lane 0 element 0 (f64, free): Lean 0x3ff0000000000000,'
                         " oracle 0x3ff0000000000001; Lean's element is not NaN",
    'fail_vgpr_count': 'operand d: Lean has 2 VGPRs, the oracle 1 VGPR\n',
    'reject_no_test_src': '__test_nan_freedom is test-only: src.test must be "nan_freedom"',
    'reject_missing_operand': "out: missing operand 'd'",
    'reject_unexpected_operand': "out: unexpected operand 'e'",
    'pass_bitop3_select_a': None,
    'pass_f16_two_vgprs': None,
    'fail_f16_two_vgprs_not_written': 'operand d lane 0 element 3 (f16, exact): Lean 0x7e01,'
                                      ' oracle 0xfe05\n',
    'pass_f64_three_vgprs': None,
    'fail_f64_three_vgprs_rest': 'operand d lane 1: bits above the last whole element differ\n',
    'fail_fp6_straddle': 'operand d lane 0 element 5 (fp6, free): Lean 0x17, oracle 0x13;'
                         " Lean's element is not NaN",
    'fail_fp6_rest': 'operand d lane 0: bits above the last whole element differ\n',
    'fail_bitop3_select_a_nan': 'operand d lane 0 element 0 (int, exact): Lean 0x7fc00000,'
                                ' oracle 0x7fc00001\n',
}

names = sorted(f[:-len('.jsonl')] for f in os.listdir(PROBES) if f.endswith('.jsonl'))
assert names == sorted(EXPECT), (names, sorted(EXPECT))
for name in names:
    p = subprocess.run(['lake', 'exe', 'rjtest', os.path.join(PROBES, name + '.jsonl')],
                       cwd=ROOT, capture_output=True, text=True)
    text = p.stdout + p.stderr
    if EXPECT[name] is None:
        assert p.returncode == 0 and 'pass 1, fail 0, notTranslated 0' in text, (name, text)
    else:
        assert p.returncode == 1 and 'pass 0, fail 1, notTranslated 0' in text, (name, text)
        assert EXPECT[name] in text, (name, text)
print(f'test_rjtest_nan: ok ({len(names)} vectors)')
