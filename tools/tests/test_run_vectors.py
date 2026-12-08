# SPDX-License-Identifier: MIT
"""Runner test of scripts/run_vectors.sh and tools/lean_status.py against the rjtest contract.

A stub runner stands in for `lake exe rjtest` (the contract: `--list` prints the registered
entries; `--per-entry -` reads format v1 records from stdin and prints one
{"entry", "pass", "fail", "notTranslated"} line per entry, then "pass N, fail N, notTranslated
N", exiting nonzero on any fail or notTranslated). Its verdicts follow fixed rules per entry, and
synthetic upstream and oracle files hold records of eight entries whose flags cover every
semantic mode, FP bits around the mode field (FP16_OVFL bit 19, rounding bits 24..25) and the
reserved mode, with out.rc 0 or 2. The test checks the per-entry counts in the results file
against the rules, the decided-gap counts (G1/G3 (entry, mode) pairs of
inventory/db/gaps.jsonl, records with out.rc 0), --registered,
--entries, --family, --oracle-only, the exit status, and lean_status.py's statuses:
passing, failing (a failure; a notTranslated outside decided gaps, including a decided-gap record
the reference rejected; no replayed record; no oracle record while the oracle source was
replayed), partial (only decided-gap notTranslated records with out.rc 0) and
not-started (not registered). A truncated vector file, or a selected family without its file in a
replayed source, must make run_vectors.sh exit 2 without results; so must a usage error, with
a message and no traceback (lean_status.py likewise on a malformed results file).

Shards and the result cache: every --shards N gives byte-identical results, each record replayed
once; a second run replays nothing (and so does a run that finds the same file contents under
another path), while a changed runner script, entry_points.jsonl or vector file replays exactly
the affected shards; --no-cache neither reads nor writes the cache; one failing shard (runner
crash, a malformed per-entry line, or a summary that disagrees with its per-entry lines) exits 2
without results and is not cached, while the other shards are; VECTOR_CACHE_MAX_MB bounds the
cache; a runner run through lake turns the cache off.

Usage: test_run_vectors.py   (from the repository root)
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PASS = 'rj_arith_v_bitop3_b16_w32'        # integer: every record passes
FAIL = 'rj_arith_v_bitop3_b32_w32'        # integer: CLAMP (bit 8) records fail
NT = 'rj_arith_v_and_b32_w32'             # integer: DPP records notTranslated (no gap)
GAP = 'rj_arith_v_tanh_f32_w32_gfx1250'   # math: G1 in modes 0, 1, 7; notTranslated there
                                          # when the reference succeeded (out.rc 0)
GAP_EARLY = 'rj_arith_v_exp_f16_w32'      # math: G3 in mode 0; notTranslated in mode 0 even
                                          # when the reference rejected the call
GAP_PART = 'rj_arith_v_exp_f32_w32'       # math: G3 in mode 0 only; notTranslated in 0 and 1
UNREG = 'rj_arith_v_or_b32_w32'           # integer: not registered
NONE = 'rj_arith_v_xor_b32_w32'           # registered, no records
UP_ONLY = 'rj_arith_v_not_b32_w32'        # integer: passes, upstream records only
REGISTERED = [PASS, FAIL, NT, GAP, GAP_PART, NONE, UP_ONLY, GAP_EARLY]
DECIDED = {GAP: {0, 1, 7}, GAP_PART: {0}, GAP_EARLY: {0}}
FLAGS = [0x0, 0x80000, 0x1000000, 0x3080000, 0x10000, 0x1090000, 0x20000, 0x30000, 0x40000,
         0x70000, 0xf0000, 0x3f70000]
IFLAGS = [0x0, 0x100, 1 << 32 | 0xff, 0x1ff]
FAMILY = {PASS: 'integer', FAIL: 'integer', NT: 'integer', UNREG: 'integer', GAP: 'math',
          GAP_PART: 'math', UP_ONLY: 'integer', GAP_EARLY: 'math'}

STUB = r'''
import json, sys
REGISTERED = %r
def verdict(r):
    e, mode = r['entry'], int(r['flags'], 16) >> 16 & 7
    inst = int(r.get('instruction_flags', '0x0'), 16)
    if e not in REGISTERED:
        return 'notTranslated'
    if e == %r and inst >> 8 & 1:
        return 'fail'
    if e == %r and inst >> 32:
        return 'notTranslated'
    if e == %r and mode in (0, 1, 7) and r['out']['rc'] == 0:
        return 'notTranslated'
    if e == %r and mode in (0, 1):
        return 'notTranslated'
    if e == %r and mode == 0:
        return 'notTranslated'
    return 'pass'
if sys.argv[1:] == ['--list']:
    print('\n'.join(REGISTERED))
    sys.exit(0)
import os
assert sys.argv[1:] == ['--per-entry', '-'], sys.argv
counts, seen = {}, set()
for line in sys.stdin:
    if line.strip():
        r = json.loads(line)
        seen.add(f"{r['entry']}:{r['src']['index']}")
        if os.environ.get('STUB_CRASH') in seen:
            print('stub: crash', file=sys.stderr)
            sys.exit(3)
        c = counts.setdefault(r['entry'], {'pass': 0, 'fail': 0, 'notTranslated': 0})
        c[verdict(r)] += 1
for e, c in counts.items():
    print(json.dumps({'entry': e, **c}))
if os.environ.get('STUB_BAD_LINE') in seen:
    print('{"entry": "' + e)
t = [sum(c[k] for c in counts.values()) for k in ('pass', 'fail', 'notTranslated')]
if os.environ.get('STUB_BAD_SUMMARY') in seen:
    t[0] += 1
if os.environ.get('STUB_LOG'):  # one line per replay: the number of records
    with open(os.environ['STUB_LOG'], 'a') as f:
        f.write(f'{sum(t)}\n')
print(f'pass {t[0]}, fail {t[1]}, notTranslated {t[2]}')
sys.exit(1 if t[1] or t[2] else 0)
''' % (REGISTERED, FAIL, NT, GAP, GAP_PART, GAP_EARLY)


def record(entry, flags, iflags, src, rc):
    return {'v': 1, 'entry': entry, 'flags': hex(flags), 'instruction_flags': hex(iflags),
            'exec': '0xffffffff', 'in': {}, 'out': {'rc': rc}, 'src': src}


def write_sources(tmp):
    """Write upstream/ and oracle/ family files; return {(source, entry): [records]}."""
    recs = {}
    for src in ('upstream', 'oracle'):
        os.makedirs(os.path.join(tmp, src))
        for fam in ('integer', 'math'):
            with gzip.open(os.path.join(tmp, src, f'{fam}.jsonl.gz'), 'wt') as f:
                for e in [e for e, x in FAMILY.items() if x == fam]:
                    for k, (fl, ins) in enumerate((fl, ins) for fl in FLAGS for ins in IFLAGS):
                        if src == 'upstream' and k % 3 == 0:
                            continue  # the sources differ in content
                        if src == 'oracle' and e == UP_ONLY:
                            continue
                        r = record(e, fl, ins, {'generator': 'test', 'seed': 0, 'index': k},
                                   2 if k % 5 == 4 else 0)
                        recs.setdefault((src, e), []).append(r)
                        f.write(json.dumps(r, separators=(',', ':')) + '\n')
    return recs


def expected(recs, src, e):
    c = {'pass': 0, 'fail': 0, 'notTranslated': 0, 'notTranslatedDecided': 0}
    ns = {}
    exec(STUB.split('if sys.argv')[0].replace('import json, sys', ''), ns)
    for r in recs.get((src, e), []):
        v = ns['verdict'](r)
        c[v] += 1
        if v == 'notTranslated' and int(r['flags'], 16) >> 16 & 7 in DECIDED.get(e, ()) \
                and r['out']['rc'] == 0:
            c['notTranslatedDecided'] += 1
    return c


def run(tmp, *args, oracle='oracle', **extra_env):
    """Run run_vectors.sh; p.results is the results file's text (None when absent)."""
    env = dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py',
               UPSTREAM_VECTORS=f'{tmp}/upstream', ORACLE_VECTORS=f'{tmp}/{oracle}',
               RESULTS=f'{tmp}/results.jsonl', VECTOR_CACHE=f'{tmp}/cache')
    env.update(extra_env)
    p = subprocess.run([os.path.join(ROOT, 'scripts', 'run_vectors.sh'), *args], cwd=ROOT,
                       env=env, capture_output=True, text=True)
    res, p.results = {}, None
    if os.path.exists(f'{tmp}/results.jsonl'):
        p.results = open(f'{tmp}/results.jsonl').read()
        res = {json.loads(l)['entry']: json.loads(l) for l in p.results.splitlines()}
        os.remove(f'{tmp}/results.jsonl')
    return p, res


def replays(log):
    """(runner --per-entry calls, records they read) since the last call; resets the log."""
    lines = open(log).read().split() if os.path.exists(log) else []
    if os.path.exists(log):
        os.remove(log)
    return len(lines), sum(map(int, lines))


def cache_state(tmp):
    d = f'{tmp}/cache'
    return {n: os.stat(f'{d}/{n}').st_mtime_ns for n in os.listdir(d)} if os.path.isdir(d) else {}


def test_shards_and_cache(tmp):
    log = f'{tmp}/stub.log'
    shutil.rmtree(f'{tmp}/cache', ignore_errors=True)
    # 6 jobs: upstream and oracle, integer and math, and the decided-gap pass over math. The small
    # files stay one shard each.
    base, _ = run(tmp, '--registered', '--no-cache', STUB_LOG=log)
    assert base.returncode == 1 and base.results, base.stderr
    assert '6 jobs in 6 shards: 6 to replay, 0 cached (cache off)' in base.stderr, base.stderr
    calls, records = replays(log)
    assert calls == 6 and records > 0 and not os.path.exists(f'{tmp}/cache')
    for args, n in ((['--shards', '3'], 18), (['--shards', '64'], 384), (['--shards', '5', '--jobs', '2'], 30)):
        p, _ = run(tmp, '--registered', '--no-cache', *args, STUB_LOG=log)
        assert (p.returncode, p.results, p.stdout) == (1, base.results, base.stdout), (args, p.stderr)
        assert replays(log) == (n, records), args  # every record replayed once

    # Cold, then warm: nothing replayed, same results; the cache key does not depend on paths.
    p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log)
    assert (p.returncode, p.results, p.stdout) == (1, base.results, base.stdout), p.stderr
    assert '18 to replay, 0 cached' in p.stderr and replays(log) == (18, records), p.stderr
    assert len(cache_state(tmp)) == 18
    p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log)
    assert (p.returncode, p.results, p.stdout) == (1, base.results, base.stdout), p.stderr
    assert ': 0 to replay, 18 cached' in p.stderr and replays(log) == (0, 0), p.stderr
    shutil.copytree(f'{tmp}/oracle', f'{tmp}/oracle_copy')
    p, _ = run(tmp, '--registered', '--shards', '3', oracle='oracle_copy', STUB_LOG=log)
    assert (p.returncode, p.results) == (1, base.results) and replays(log) == (0, 0), p.stderr
    # --no-cache: every shard replayed, the cache untouched.
    before = cache_state(tmp)
    p, _ = run(tmp, '--registered', '--shards', '3', '--no-cache', STUB_LOG=log)
    assert (p.returncode, p.results) == (1, base.results) and replays(log) == (18, records)
    assert cache_state(tmp) == before

    # A changed runner (script) or entry_points.jsonl replays everything.
    stub = open(f'{tmp}/stub.py').read()
    with open(f'{tmp}/stub.py', 'a') as f:
        f.write('# changed\n')
    p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log)
    assert (p.returncode, p.results) == (1, base.results) and replays(log) == (18, records)
    assert '18 to replay, 0 cached' in p.stderr, p.stderr
    with open(f'{tmp}/stub.py', 'w') as f:
        f.write(stub)
    p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log)
    assert p.results == base.results and replays(log) == (0, 0), p.stderr
    inv = open(os.path.join(ROOT, 'inventory', 'db', 'entry_points.jsonl')).read()
    with open(f'{tmp}/entry_points.jsonl', 'w') as f:
        f.write(inv)
    p, _ = run(tmp, '--registered', '--shards', '3', RJTEST_INVENTORY=f'{tmp}/entry_points.jsonl',
               STUB_LOG=log)
    assert p.results == base.results and replays(log) == (0, 0), p.stderr
    with open(f'{tmp}/entry_points.jsonl', 'w') as f:
        f.write(inv + '\n')
    p, _ = run(tmp, '--registered', '--shards', '3', RJTEST_INVENTORY=f'{tmp}/entry_points.jsonl',
               STUB_LOG=log)
    assert p.results == base.results and replays(log)[0] == 18, p.stderr

    # A changed vector file replays its shards only (oracle math: the "all" and "gap" passes).
    lines = gzip.open(f'{tmp}/oracle_copy/math.jsonl.gz', 'rt').read().splitlines()
    with gzip.open(f'{tmp}/oracle_copy/math.jsonl.gz', 'wt') as f:
        f.write('\n'.join(lines[:-1]) + '\n')
    want, _ = run(tmp, '--registered', '--no-cache', oracle='oracle_copy')
    assert want.returncode == 1 and want.results != base.results
    p, _ = run(tmp, '--registered', '--shards', '3', oracle='oracle_copy', STUB_LOG=log)
    assert (p.returncode, p.results) == (1, want.results), p.stderr
    assert '6 to replay, 12 cached' in p.stderr and replays(log)[0] == 6, p.stderr
    shutil.rmtree(f'{tmp}/oracle_copy')

    # One failing shard: exit 2 and no results, one error naming that shard; the other shards are
    # cached, the failed one is not. Record 27 of GAP (mode 2) is in oracle/math "all" only.
    for env, msg in ((dict(STUB_CRASH=f'{GAP}:27'), 'runner 3\nstub: crash'),
                     (dict(STUB_BAD_SUMMARY=f'{GAP}:27'), 'runner summary ['),
                     (dict(STUB_BAD_LINE=f'{GAP}:27'), 'malformed per-entry line')):
        shutil.rmtree(f'{tmp}/cache')
        open(f'{tmp}/results.jsonl', 'w').write('stale\n')
        p, res = run(tmp, '--registered', '--shards', '3', **env)
        errs = [l for l in p.stderr.splitlines() if l.startswith('run_vectors: error:')]
        assert p.returncode == 2 and p.results is None and 'Traceback' not in p.stderr, p.stderr
        assert len(errs) == 1 and 'oracle/math (all, shard ' in errs[0] and msg in p.stderr, p.stderr
        assert len(cache_state(tmp)) == 17
        p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log)
        assert (p.returncode, p.results) == (1, base.results) and replays(log)[0] == 1, p.stderr

    # The size bound (least recently used first), and lake as the runner (cache off).
    p, _ = run(tmp, '--registered', '--shards', '3', VECTOR_CACHE_MAX_MB='0')
    assert p.results == base.results and cache_state(tmp) == {}, p.stderr
    p, _ = run(tmp, '--registered', VECTOR_CACHE_MAX_MB='x')
    assert p.returncode == 2 and 'VECTOR_CACHE_MAX_MB needs' in p.stderr, p.stderr
    os.makedirs(f'{tmp}/bin')
    with open(f'{tmp}/bin/lake', 'w') as f:
        f.write(f'#!/bin/sh\nexec {sys.executable} {tmp}/stub.py "$@"\n')
    os.chmod(f'{tmp}/bin/lake', 0o755)
    p, _ = run(tmp, '--registered', RJTEST=f'{tmp}/bin/lake')
    assert p.results == base.results and 'result cache off' in p.stderr, p.stderr
    assert cache_state(tmp) == {}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        with open(f'{tmp}/stub.py', 'w') as f:
            f.write(STUB)
        recs = write_sources(tmp)

        p, res = run(tmp, '--registered')
        assert p.returncode == 1, (p.returncode, p.stdout, p.stderr)  # FAIL has failures
        assert set(res) == set(REGISTERED), sorted(res)
        for e in REGISTERED:
            for src in ('upstream', 'oracle'):
                assert res[e][src] == expected(recs, src, e), (e, src, res[e][src],
                                                               expected(recs, src, e))
        assert res[NONE]['oracle'] == dict.fromkeys(expected(recs, 'oracle', NONE), 0)
        assert res[GAP]['oracle']['notTranslated'] == res[GAP]['oracle']['notTranslatedDecided'] > 0
        assert 0 < res[GAP_PART]['oracle']['notTranslatedDecided'] < res[GAP_PART]['oracle']['notTranslated']
        assert 0 < res[GAP_EARLY]['oracle']['notTranslatedDecided'] < res[GAP_EARLY]['oracle']['notTranslated']
        keep = dict(res)
        test_shards_and_cache(tmp)

        p, res = run(tmp, '--entries', 'rj_arith_v_bitop3_b16_w32|rj_arith_v_or_b32_w(32)')
        assert p.returncode == 0 and set(res) == {PASS, UNREG}, (p.returncode, sorted(res), p.stderr)
        assert res[UNREG]['upstream']['notTranslated'] == len(recs[('upstream', UNREG)])
        p, res = run(tmp, '--entries', 'rj_arith_v_bitop3_b16_w32|rj_arith_v_or_b32_w(32)', '--strict')
        assert p.returncode == 1, p.returncode  # UNREG is notTranslated
        p, res = run(tmp, '--family', 'math', '--oracle-only', '--registered')
        assert p.returncode == 0 and set(res) == {e for e, f in FAMILY.items() if f == 'math'}
        assert all(list(r) == ['entry', 'oracle'] for r in res.values()), res
        p, res = run(tmp, '--family', 'math', '--oracle-only', '--registered', '--strict')
        assert p.returncode == 1  # GAP_PART has a notTranslated record outside its decided gap
        p, res = run(tmp, '--entries', 'no_such_entry')
        assert p.returncode == 2, p.returncode
        # --entries searches (re.search, as gen_vectors.py): a substring selects; ^...$ anchors.
        p, res = run(tmp, '--entries', 'bitop3_b16', '--registered')
        assert p.returncode == 0 and set(res) == {PASS}, (p.returncode, sorted(res))
        p, res = run(tmp, '--entries', '^bitop3_b16$')
        assert p.returncode == 2, p.returncode
        # Usage errors: exit 2 with a message, no traceback and no shell error.
        for args, msg in ((['--entries'], '--entries needs an argument'),
                          (['--entries', '('], "--entries '('"),
                          (['--family', 'nosuch'], "--family 'nosuch' is not one of"),
                          (['--jobs', 'x'], '--jobs needs a positive integer'),
                          (['--shards', '0'], '--shards needs a positive integer'),
                          (['--bogus'], "unknown argument '--bogus'")):
            p, res = run(tmp, *args)
            assert p.returncode == 2 and msg in p.stderr and 'Traceback' not in p.stderr \
                and 'unbound' not in p.stderr, (args, p.returncode, p.stderr)

        # A file that does not decompress: exit 2, and an earlier results file is removed.
        shutil.copytree(f'{tmp}/oracle', f'{tmp}/oracle_bad')
        data = open(f'{tmp}/oracle_bad/integer.jsonl.gz', 'rb').read()
        with open(f'{tmp}/oracle_bad/integer.jsonl.gz', 'wb') as f:
            f.write(data[:len(data) // 2])
        open(f'{tmp}/results.jsonl', 'w').write('stale\n')
        p, res = run(tmp, '--registered', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'zcat 1' in p.stderr, (p.returncode, p.stderr)
        p, res = run(tmp, '--registered', '--shards', '2', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'oracle/integer (all, shard 2/2)' in p.stderr \
            and 'zcat 1' in p.stderr, (p.returncode, p.stderr)
        # A selected family without its file in a replayed source: exit 2.
        os.remove(f'{tmp}/oracle_bad/math.jsonl.gz')
        p, res = run(tmp, '--family', 'math', '--registered', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'oracle_bad/math.jsonl.gz' in p.stderr, p.stderr
        p, res = run(tmp, '--family', 'math', '--registered', '--upstream-only', oracle='oracle_bad')
        assert p.returncode == 0 and set(res) == {GAP, GAP_PART, GAP_EARLY}, (p.returncode, p.stderr)

        def lean_status(rows):
            with open(f'{tmp}/results.jsonl', 'w') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
            env = dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py')
            subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'lean_status.py'),
                            '--results', f'{tmp}/results.jsonl', '--out', f'{tmp}/status.json'],
                           cwd=ROOT, env=env, check=True, capture_output=True)
            return json.load(open(f'{tmp}/status.json'))
        st = lean_status(keep[e] for e in REGISTERED)
        got = {e: st['entries'][e]['status'] for e in REGISTERED + [UNREG]}
        assert got == {PASS: 'passing', FAIL: 'failing', NT: 'failing', GAP: 'partial',
                       GAP_PART: 'failing', NONE: 'failing', UP_ONLY: 'failing', GAP_EARLY: 'failing',
                       UNREG: 'not-started'}, got
        assert st['entries'][PASS]['oracle'] == keep[PASS]['oracle']
        assert not st['entries'][UNREG]['registered'] and 'oracle' not in st['entries'][UNREG]
        s = st['summary']
        assert s['registered'] == len(REGISTERED) and s['entries'] == len(st['entries']) == 4064, s
        assert s['by_status'] == {'not-started': 4064 - 8, 'failing': 6, 'partial': 1, 'passing': 1}, s
        # Results without the oracle source (an --upstream-only run): oracle was not requested.
        st = lean_status({'entry': e, 'upstream': keep[e]['upstream']} for e in REGISTERED)
        assert st['entries'][UP_ONLY]['status'] == st['entries'][PASS]['status'] == 'passing'
        open(f'{tmp}/results.jsonl', 'w').write('{"entry": "x", "oracle": {"pass": 1}}\n')
        p = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'lean_status.py'),
                            '--results', f'{tmp}/results.jsonl', '--out', f'{tmp}/status2.json'],
                           cwd=ROOT, env=dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py'),
                           capture_output=True, text=True)
        assert p.returncode == 2 and 'not a run_vectors.sh result line' in p.stderr \
            and 'Traceback' not in p.stderr and not os.path.exists(f'{tmp}/status2.json'), p
    print('test_run_vectors: ok')


if __name__ == '__main__':
    main()
