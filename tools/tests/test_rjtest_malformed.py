# SPDX-License-Identifier: MIT
"""Negative test of the vector runner: `lake exe rjtest` must reject malformed format v1 vectors.

tools/tests/rjtest_malformed/ holds the review probes: one valid BITOP3 vector (mal_ok) and
one mutation of it per rule of docs/vector-format.md. Each mutation must count as a failure
with the expected message; mal_ok must pass. (The review's original mal_uppercase_hex
uppercased the all-digit exec word and so equalled mal_ok; this copy uppercases a lane word.
mal_null_* and mal_two_vgprs_d disagree with their src.extents; mal_two_vgprs_d_extents2 agrees
with them and reaches the mirror's operand check.)

Usage: test_rjtest_malformed.py   (from the repository root, after `lake build rjtest`)
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_malformed')
EXPECT = {
    'mal_ok': None,
    'scalar_valid': None,
    'scalar_rejected': None,
    'mal_scalar_read': 'exceeds 32 bits',
    'mal_scalar_pre': 'exceeds 32 bits',
    'mal_scalar_rejected': 'exceeds 32 bits',
    'mal_scalar_object': 'expected a hex string',
    'mal_31_lanes': 'operand a: expected 32 lanes, got 31',
    'mal_exec_33bit': "exec: '0x155555555' exceeds 32 bits",
    'mal_extra_in_key': "in: unexpected key 'zzz'",
    'mal_extra_out_key': "out: unexpected key 'zzz'",
    'mal_duplicate_key': "JSON: duplicate key 'flags'",
    'mal_flags_65bit': 'exceeds 64 bits',
    'mal_flags_cpu_level': 'flags: CPU level 1',
    'mal_lane_word_33bit': "'0x1ffffffff' exceeds 32 bits",
    'mal_leading_zero': 'has leading zeros',
    'mal_no_0x_prefix': 'lacks the 0x prefix',
    'mal_no_src': 'property not found: src',
    'mal_null_d_nonnull_out': 'operand d: absent although lanes are active',
    'mal_null_src_rc0': 'operand a: absent although lanes are active',
    'mal_rc2': "out: unexpected key 'd'",
    'mal_rc_err_with_out_d': "out: unexpected key 'd'",
    'mal_two_vgprs_d': 'operand d: extent 2 differs from src.extents 1',
    'mal_two_vgprs_d_extents2': 'operand d: expected at most 1 VGPR, got 2',
    'mal_uppercase_hex': 'is not lowercase hexadecimal',
    'mal_v2': 'unsupported vector format 2',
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
print(f'test_rjtest_malformed: ok ({sum(v is not None for v in EXPECT.values())} malformed vectors rejected)')
