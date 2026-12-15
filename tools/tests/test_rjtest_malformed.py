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
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_malformed')
EXPECT = {
    'mal_ok': None,
    'mal_lod_dimensions': 'operand controls.dimensions: missing field',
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


def replay(record, verdict, message):
    p = subprocess.run(['.lake/build/bin/rjtest', '-'], cwd=ROOT, capture_output=True,
                       text=True, input=json.dumps(record) + '\n')
    text = p.stdout + p.stderr
    assert p.returncode == (0 if verdict == 'pass' else 1), text
    assert message in text and f'{verdict} 1' in text, text


# Both original fills have bit zero clear. No mask can justify omitting an active source.
zero = ['0x0'] * 32
r = dict(v=1, entry='rj_arith_v_and_b32_w32', flags='0x0', instruction_flags='0x0',
         exec='0x1', out=dict(rc=0, d=[zero]), src=dict(generator='test', seed=0, index=0))
r['in'] = dict(d=[zero], a=[], b=[zero.copy()])
for bit in range(32):
    r['in']['b'][0][0] = hex(1 << bit)
    replay(r, 'fail', 'operand a: absent')
# DPP8 routes every lane to lane zero. With FI clear, lane one reads zero.
r['exec'] = '0x2'
r['instruction_flags'] = '0x100000000'
replay(r, 'pass', 'fail 0')
r['instruction_flags'] = '0x300000000'
replay(r, 'fail', 'operand a: absent')
r['instruction_flags'] = '0x0'
r['exec'] = '0x0'
replay(r, 'pass', 'fail 0')
r['exec'] = '0x1'
r['in']['a'] = [zero]
replay(r, 'pass', 'fail 0')

# Relative moves may select a VGPR that no lane actually reads. Even then the
# destination prefix through d_base + M0 is required.
rel = dict(r, entry='rj_arith_v_movreld_b32_w32', instruction_flags='0x100000000', exec='0x2',
           out=dict(rc=0, d=[zero, zero]))
rel['in'] = dict(d=[zero, zero], a=[], d_count='0x2', a_count='0x1',
                 d_base='0x0', a_base='0x0', m0='0x1')
replay(rel, 'pass', 'fail 0')
rel['instruction_flags'] = '0x300000000'
replay(rel, 'fail', 'operand a:')
rel['instruction_flags'] = '0x100000000'
rel['in']['d'] = rel['out']['d'] = [zero]
replay(rel, 'fail', 'missing VGPR 1')
# With every DPP16 row masked, no destination lane is written either.
rel['instruction_flags'] = '0x400000000'
rel['in']['d'] = rel['out']['d'] = []
replay(rel, 'pass', 'fail 0')

# Multiplying by zero also hides a missing active source from both samples.
r['entry'] = 'rj_arith_v_mul_lo_u32_w32'
r['in'].update(a=[], b=[zero])
r['src']['extents'] = {'a': 0}
replay(r, 'fail', 'unverified extent')
del r['src']['extents']

# A successful status-mode call must record the pointer (even when null) on both sides.
st = dict(r, entry='rj_arith_v_sqrt_f32_w32', flags='0x70000',
          out=dict(rc=0, d=[zero], trapsts='0x1'))
st['in'] = dict(a=[zero], d=[zero], trapsts='0x1')
for mode in (3, 7):
    st['flags'] = hex(mode << 16)
    for status in ('0x1', None):
        st['in']['trapsts'] = st['out']['trapsts'] = status
        replay(st, 'pass', 'fail 0')
        del st['out']['trapsts']
        replay(st, 'fail', "out: missing key 'trapsts'")
        del st['in']['trapsts']
        replay(st, 'fail', "in: missing key 'trapsts'")
        st['out']['trapsts'] = status
        replay(st, 'fail', "in: missing key 'trapsts'")
        del st['out']['trapsts']
for mode in (0, 1, 2):
    st['flags'] = hex(mode << 16)
    replay(st, 'pass', 'fail 0')

# A null status word must not make a standalone MUL_LEGACY require recorded extents.
mul = dict(st, entry='rj_arith_v_mul_legacy_f32_w32', flags='0x70000',
           out=dict(rc=0, d=[zero], trapsts=None))
mul['in'] = dict(a=[zero], b=[zero], d=[zero], trapsts=None)
replay(mul, 'pass', 'fail 0')
del mul['out']['trapsts']
replay(mul, 'fail', "out: missing key 'trapsts'")

# A valid mode-0 LOG is a gap. Malformed output must never count towards that gap.
r['entry'] = 'rj_arith_v_log_f32_w32'
del r['in']['b']
r['in']['a'] = [['0x40000000'] * 32]
replay(r, 'notTranslated', 'fail 0')
records = [json.dumps(r)]
r['instruction_flags'] = '0x400000000'
r['in']['a'] = r['in']['d'] = r['out']['d'] = []
replay(r, 'pass', 'fail 0')
records.append(json.dumps(r))
r['instruction_flags'] = '0x0'
r['in']['d'] = r['out']['d'] = [zero]
replay(r, 'fail', 'operand a: absent')
records.append(json.dumps(r))
p = subprocess.run(['.lake/build/bin/rjtest', '--verdicts', '-'], cwd=ROOT, capture_output=True,
                   text=True, input='\n'.join(records) + '\n')
assert p.returncode == 1 and json.loads(p.stdout.splitlines()[0])['verdicts'] == 'NPF', p
r['in']['a'] = [['0x40000000'] * 32]
for value, error in ((None, 'null although'), ([], 'extent 0'), ({}, 'VGPR list'),
                     ([['0x0']], 'expected 32 lanes'), ([['0x100000000'] * 32], 'exceeds 32 bits')):
    r['out']['d'] = value
    replay(r, 'fail', error)
del r['out']['d']
replay(r, 'fail', "out: missing key 'd'")
print(f'test_rjtest_malformed: ok ({sum(v is not None for v in EXPECT.values())} malformed vectors rejected)')
