# SPDX-License-Identifier: MIT
"""Runner test of scalar-entry edge cases: tools/tests/rjtest_scalar_int/edges.jsonl holds oracle
records (oracle/gen_scalar_edges.c) of every EXEC update and both MODE setters with their optional
output pointer null and non-null, and of the M0-relative moves on whole register files of 128 and
200 words (longer than the 124 registers they can reach). Every record must pass; a null pointer
record whose `d` is changed must fail (null-pointer records are compared, not skipped). With RJ
and BUILD set, the file must equal the generator's output.

Usage: test_rjtest_scalar_int.py   (from anywhere, after `lake build rjtest`)
"""
import json
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EDGES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_scalar_int', 'edges.jsonl')


def rjtest(path):
    p = subprocess.run(['lake', 'exe', 'rjtest', '--per-entry', path], cwd=ROOT,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


records = [json.loads(line) for line in open(EDGES)]
null_exec = {r['entry'] for r in records if 'exec' in r['in'] and r['in']['exec'] is None}
null_mode = {r['entry'] for r in records if 'mode' in r['in'] and r['in']['mode'] is None}
whole = {(r['entry'], int(r['in'].get('a_count', r['in'].get('d_count', '0x0')), 16))
         for r in records if r['entry'].startswith('rj_arith_s_movrel')}
assert len(null_exec) == 30, sorted(null_exec)
assert null_mode == {'rj_arith_s_round_mode', 'rj_arith_s_denorm_mode'}, null_mode
assert {c for _, c in whole} == {128, 200} and len({e for e, _ in whole}) == 5, whole
for r in records:
    for k in ('a', 'd'):
        if r['entry'].startswith('rj_arith_s_movrel') and isinstance(r['in'].get(k), list):
            assert len(r['in'][k]) == int(r['in'][k + '_count'], 16), (r['entry'], k)

rc, out = rjtest(EDGES)
assert rc == 0 and f'pass {len(records)}, fail 0, notTranslated 0' in out, out

with tempfile.TemporaryDirectory() as tmp:
    bad = next(r for r in records if r['entry'] == 'rj_arith_s_and_saveexec_b64'
               and r['in']['exec'] is None)
    bad['out']['d'] = hex(int(bad['out']['d'], 16) ^ 1)
    path = os.path.join(tmp, 'bad.jsonl')
    with open(path, 'w') as f:
        f.write(json.dumps(bad) + '\n')
    rc, out = rjtest(path)
    assert rc == 1 and 'pass 0, fail 1, notTranslated 0' in out and 'operand d' in out, out

    if os.environ.get('RJ') and os.environ.get('BUILD'):
        rj, build = os.environ['RJ'], os.environ['BUILD']
        exe = os.path.join(tmp, 'gen_scalar_edges')
        subprocess.run(['gcc-13', '-std=c2x', '-O2', '-Wall', '-Werror',
                        f'-I{rj}/lib/arith/include', f'-I{rj}/lib/cpu/include',
                        os.path.join(ROOT, 'oracle', 'gen_scalar_edges.c'),
                        f'{build}/lib/arith/src/librj_arith.a', f'{build}/lib/cpu/librj_cpu.a',
                        '-lm', '-o', exe], check=True)
        generated = subprocess.run([exe], capture_output=True, text=True, check=True).stdout
        assert generated == open(EDGES).read(), 'edges.jsonl differs from oracle/gen_scalar_edges.c'

print(f'test_rjtest_scalar_int: ok ({len(records)} vectors)')
