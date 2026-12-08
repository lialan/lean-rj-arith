# SPDX-License-Identifier: MIT
"""Runner test of status and struct outputs (docs/lean_library_design.md, "Results").

tools/tests/rjtest_outputs/ holds one vector per file for the test-only entry `__test_outputs`
(RjArithTest/NanFreedom.lean): `in.causes` is ORed into the status storage `trapsts`, and the
struct `in.fields` comes back as the struct output `s` with `x` incremented. A status output that
the record does not hold, or holds as a null pointer, passes only when the mirror leaves its
storage unchanged; struct fields are matched by name.

Usage: test_rjtest_outputs.py   (from the repository root, after `lake build rjtest`)
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_outputs')
EXPECT = {
    'pass_status_present': None,
    'pass_status_absent_unchanged': None,
    'fail_status_absent_written':
        'status trapsts: absent from the record, but Lean changes 0x0 to 0x8',
    'fail_status_present_wrong': 'status trapsts: Lean 0x5, oracle 0x1',
    'pass_status_null_unchanged': None,
    'fail_status_null_written': 'status trapsts: null pointer, but Lean changes 0x0 to 0x8',
    'fail_struct_word': 'operand s.x element 0 (int, exact): Lean 0x6, oracle 0x7',
    'fail_struct_array': 'operand s.v index 1 element 0 (int, exact): Lean 0x2, oracle 0x3',
    'reject_struct_field': "out.s: unexpected field 'y'",
    'reject_struct_missing': "out.s: missing field 'v'",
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
print(f'test_rjtest_outputs: ok ({len(names)} vectors)')
