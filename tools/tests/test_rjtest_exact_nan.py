# SPDX-License-Identifier: MIT
"""Runner test of `rjtest --exact-nan` (docs/vector-format.md, "Exact NaN comparison").

tools/tests/rjtest_exact_nan/ holds oracle records of `rj_arith_v_add_f32_w32`
(`tools/gen_vectors.py`, family `fp`) whose `out.d` has a written NaN in an active lane:
`loose_unchanged` (mode 0) as generated; `loose_nan_payload` (mode 0, NaN-free) and
`exact_nan_payload` (mode 2, bit-exact) with one payload bit of that NaN flipped. By default the
mode-0 flip passes (NaN freedom, docs/SPEC.md §3) and the mode-2 flip fails; with `--exact-nan`
both fail, the mode-0 one as a nan-free mismatch (counted in `fail` and on its own line). An
unchanged record passes either way. All three in one run check the counts and the per-entry
`nanFreeMismatch` key (absent without the flag).

Usage: test_rjtest_exact_nan.py   (from the repository root, after `lake build rjtest`)
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROBES = os.path.join(ROOT, 'tools', 'tests', 'rjtest_exact_nan')
LOOSE = 'operand d lane 7 element 0 (f32, exact): Lean 0xffda655c, oracle 0xffda655d\n'
EXACT = 'operand d lane 1 element 0 (f32, exact): Lean 0x7fc00000, oracle 0x7fc00001\n'
# name: (default: None = pass, else the failure line), (--exact-nan: same, nan-free mismatch?)
EXPECT = {
    'loose_unchanged': (None, (None, False)),
    'loose_nan_payload': (None, ('FAIL (nan-free mismatch) ' + LOOSE, True)),
    'exact_nan_payload': ('FAIL ' + EXACT, ('FAIL ' + EXACT, False)),
}


def rjtest(*args):
    p = subprocess.run(['lake', 'exe', 'rjtest', *args], cwd=ROOT, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def path(name):
    return os.path.join(PROBES, name + '.jsonl')


names = sorted(f[:-len('.jsonl')] for f in os.listdir(PROBES) if f.endswith('.jsonl'))
assert names == sorted(EXPECT), (names, sorted(EXPECT))
for name in names:
    default, (exact, nan_free) = EXPECT[name]
    for args, want, free in (([], default, False), (['--exact-nan'], exact, nan_free)):
        rc, out, err = rjtest(*args, path(name))
        text = out + err
        if want is None:
            assert rc == 0 and 'pass 1, fail 0, notTranslated 0' in out, (name, args, text)
            assert 'FAIL' not in err, (name, args, text)
        else:
            assert rc == 1 and 'pass 0, fail 1, notTranslated 0' in out, (name, args, text)
            assert want in err, (name, args, text)
        if args:
            assert f'nan-free mismatch {int(free)}\n' in out, (name, args, text)
        else:
            assert 'nan-free mismatch' not in text, (name, args, text)

# One run over all three: the summary line keeps its form (scripts/run_vectors.sh parses it),
# the nan-free mismatch is counted in `fail` and on its own.
files = [path(n) for n in names]
for args, mismatch in (([], None), (['--exact-nan'], 1)):
    rc, out, err = rjtest('--per-entry', *args, *files)
    lines = out.splitlines()
    row = json.loads(lines[0])
    want_pass, want_fail = (2, 1) if mismatch is None else (1, 2)
    assert rc == 1 and lines[-1] == f'pass {want_pass}, fail {want_fail}, notTranslated 0', (args, out)
    assert (row['entry'], row['pass'], row['fail']) == \
        ('rj_arith_v_add_f32_w32', want_pass, want_fail), (args, row)
    assert row.get('nanFreeMismatch') == mismatch, (args, row)
    assert (f'nan-free mismatch {mismatch}' in lines) == (mismatch is not None), (args, out)
print(f'test_rjtest_exact_nan: ok ({len(names)} vectors)')
