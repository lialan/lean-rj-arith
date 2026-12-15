# SPDX-License-Identifier: MIT
"""Runner test of scripts/run_vectors.sh and tools/lean_status.py against the rjtest contract.

A stub runner stands in for `lake exe rjtest` (the contract: `--list` prints the registered
entries; `--verdicts -` reads format v1 records from stdin and prints one
{"entry", "pass", "fail", "notTranslated", "verdicts"} line per entry, then "pass N, fail N, notTranslated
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
the affected shards, and so does --exact-nan (passed to the runner, part of the key); --no-cache
neither reads nor writes the cache; one failing shard (runner crash, a malformed per-entry line,
or a summary that disagrees with its per-entry lines) exits 2 without results and is not cached,
while the other shards are; VECTOR_CACHE_MAX_MB bounds the cache; a runner run through lake turns
the cache off.

Manifest check and provenance (tools/vector_provenance.py): the synthetic files come with their
own manifests (UPSTREAM_MANIFEST, ORACLE_MANIFEST); the provenance line names the runner, the
manifests, the selection and the digest of every file replayed. An upstream file whose second
record is overwritten with its first (same record count, other sha256), a record count that
differs from the manifest, oracle records that differ from content_sha256, a file the manifest
does not list, an unreadable manifest and a file that does not decompress each exit 2 before
anything is replayed, naming the file, and remove earlier results; --no-manifest-check replays
them, marked unverified, and lean_status.py refuses such results. lean_status.py accepts results
whose provenance matches the committed manifests, the runner it runs, entry_points.jsonl and the
decided gaps, and refuses (exit 2, nothing written) results without provenance, unverified, by
another runner or an unidentified one (lake), checked against another manifest, with a file
digest that differs from the manifest, of other decided gaps or another inventory, or with a
source that was not replayed.

Usage: test_run_vectors.py   (from the repository root)
"""
import copy
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vector_provenance as vp  # noqa: E402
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
assert sys.argv[1:] in (['--verdicts', '-'], ['--verdicts', '--exact-nan', '-']), sys.argv
if os.environ.get('STUB_ARGV'):
    with open(os.environ['STUB_ARGV'], 'a') as f:
        f.write(' '.join(sys.argv[1:]) + '\n')
counts, seen = {}, set()
for line in sys.stdin:
    if line.strip():
        r = json.loads(line)
        seen.add(f"{r['entry']}:{r['src']['index']}")
        if os.environ.get('STUB_CRASH') in seen:
            print('stub: crash', file=sys.stderr)
            sys.exit(3)
        if os.environ.get('STUB_SKIP') == f"{r['entry']}:{r['src']['index']}":
            continue
        c = counts.setdefault(r['entry'], {'pass': 0, 'fail': 0, 'notTranslated': 0,
                                             'verdicts': ''})
        c['verdicts'] += verdict(r)[0].upper()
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


def write_manifest(tmp, src, d, edit=None):
    """Write the manifest of the files in tmp/d as source src to tmp/d.manifest.json (edit(m)
    may change it first)."""
    files = {}
    for name in sorted(os.listdir(f'{tmp}/{d}')):
        dig = vp.file_digest(f'{tmp}/{d}/{name}')
        files[name] = {'records': dig['records'], vp.PINNED[src]: dig[vp.PINNED[src]]}
    m = {'format': 1, 'files': files}
    if edit:
        edit(m)
    with open(f'{tmp}/{d}.manifest.json', 'w') as f:
        json.dump(m, f)


def write_sources(tmp):
    """Write upstream/ and oracle/ family files and their manifests; return {(source, entry):
    [records]}."""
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
                        f.write(json.dumps(r, separators=None if k % 2 else (',', ':')) + '\n')
        write_manifest(tmp, src, src)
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


def run(tmp, *args, oracle='oracle', upstream='upstream', **extra_env):
    """Run run_vectors.sh; p.results is the text of the result lines after the provenance line,
    p.prov the provenance (None when there are no results)."""
    env = dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py',
               UPSTREAM_VECTORS=f'{tmp}/{upstream}', ORACLE_VECTORS=f'{tmp}/{oracle}',
               UPSTREAM_MANIFEST=f'{tmp}/upstream.manifest.json',
               ORACLE_MANIFEST=f'{tmp}/{oracle}.manifest.json',
               RESULTS=f'{tmp}/results.jsonl', VECTOR_CACHE=f'{tmp}/cache')
    env.update(extra_env)
    p = subprocess.run([os.path.join(ROOT, 'scripts', 'run_vectors.sh'), *args], cwd=ROOT,
                       env=env, capture_output=True, text=True)
    res, p.results, p.prov = {}, None, None
    if os.path.exists(f'{tmp}/results.jsonl'):
        head, *lines = open(f'{tmp}/results.jsonl').read().splitlines()
        p.prov = json.loads(head)['provenance']
        p.results = ''.join(l + '\n' for l in lines)
        res = {json.loads(l)['entry']: json.loads(l) for l in lines}
        os.remove(f'{tmp}/results.jsonl')
    return p, res


def replays(log):
    """(runner --verdicts calls, records they read) since the last call; resets the log."""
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
    for args, n in ((['--shards', '3'], 18), (['--shards', '64'], 384),
                    (['--shards', '5', '--jobs', '2'], 30)):
        p, _ = run(tmp, '--registered', '--no-cache', *args, STUB_LOG=log)
        assert (p.returncode, p.results, p.stdout) == (1, base.results, base.stdout), (args, p.stderr)
        assert p.prov['verdicts'] == base.prov['verdicts']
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
    shutil.copy(f'{tmp}/oracle.manifest.json', f'{tmp}/oracle_copy.manifest.json')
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

    # --exact-nan reaches the runner and is part of the key: every shard replayed once, then
    # cached alongside the runs without it.
    argv_log = f'{tmp}/stub.argv'
    p, _ = run(tmp, '--registered', '--shards', '3', '--exact-nan', STUB_LOG=log,
               STUB_ARGV=argv_log)
    assert p.results == base.results and replays(log) == (18, records), p.stderr
    assert p.prov['exact_nan'] and base.prov['exact_nan'] is False, p.prov
    assert open(argv_log).read() == '--verdicts --exact-nan -\n' * 18
    os.remove(argv_log)
    p, _ = run(tmp, '--registered', '--shards', '3', '--exact-nan', STUB_LOG=log)
    assert p.results == base.results and replays(log) == (0, 0), p.stderr
    p, _ = run(tmp, '--registered', '--shards', '3', STUB_LOG=log, STUB_ARGV=argv_log)
    assert p.results == base.results and replays(log) == (0, 0) and not p.prov['exact_nan']
    p, _ = run(tmp, '--registered', '--shards', '3', '--no-cache', STUB_LOG=log,
               STUB_ARGV=argv_log)
    assert open(argv_log).read() == '--verdicts -\n' * 18
    replays(log)

    # A changed vector file replays its shards only (oracle math: the "all" and "gap" passes).
    lines = gzip.open(f'{tmp}/oracle_copy/math.jsonl.gz', 'rt').read().splitlines()
    with gzip.open(f'{tmp}/oracle_copy/math.jsonl.gz', 'wt') as f:
        f.write('\n'.join(lines[:-1]) + '\n')
    write_manifest(tmp, 'oracle', 'oracle_copy')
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
                     (dict(STUB_SKIP=f'{GAP}:27'), 'counts differ from selected records'),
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

    # The size bound, and lake as the runner (cache off).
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
    assert p.prov['runner'] is None, p.prov
    assert cache_state(tmp) == {}


def test_manifest_check(tmp):
    """Files that do not match their manifest exit 2 before any replay, naming the file;
    --no-manifest-check replays them as unverified results."""
    log = f'{tmp}/stub.log'
    replays(log)
    p, res = run(tmp, '--registered', STUB_LOG=log)
    assert p.returncode == 1 and replays(log)[0] > 0, p.stderr
    prov = p.prov
    assert prov['format'] == vp.FORMAT and prov['manifest_check'] is True and prov['exact_nan'] is False
    assert prov['runner'] == vp.runner_digest([sys.executable, f'{tmp}/stub.py']), prov
    assert prov['manifests'] == {s: vp.sha256_file(f'{tmp}/{s}.manifest.json')
                                 for s in ('upstream', 'oracle')}, prov
    assert prov['files'] == {f'{s}/{f}.jsonl.gz': vp.file_digest(f'{tmp}/{s}/{f}.jsonl.gz')
                             for s in ('oracle', 'upstream') for f in ('integer', 'math')}, prov
    assert prov['selection'] == {
        'entries': '.*', 'family': None, 'registered': True, 'sources': ['upstream', 'oracle'],
        'count': len(REGISTERED),
        'entries_sha256': hashlib.sha256(''.join(e + '\n' for e in res).encode()).hexdigest()}
    assert prov['inventory_sha256'] == vp.sha256_file(os.path.join(ROOT, vp.INVENTORY))
    assert prov['decided_gaps_sha256'] == vp.decided_gaps_sha256(os.path.join(ROOT, vp.GAPS))
    base = p.results

    def refused(what, needle, *args, **kw):
        open(f'{tmp}/results.jsonl', 'w').write('stale\n')
        p, res = run(tmp, '--registered', *args, STUB_LOG=log, **kw)
        assert p.returncode == 2 and p.results is None and needle in p.stderr and \
            'Traceback' not in p.stderr and replays(log) == (0, 0), (what, p.returncode, p.stderr)
        return p

    # The audit case: the second record of a file overwritten with the first (one distinct input
    # fewer, the same record count), so only the sha256 tells.
    shutil.rmtree(f'{tmp}/upstream_t', ignore_errors=True)
    shutil.copytree(f'{tmp}/upstream', f'{tmp}/upstream_t')
    lines = gzip.open(f'{tmp}/upstream_t/integer.jsonl.gz', 'rt').read().splitlines()
    assert lines[1] != lines[0]
    with gzip.open(f'{tmp}/upstream_t/integer.jsonl.gz', 'wt') as f:
        f.write('\n'.join([lines[0], lines[0]] + lines[2:]) + '\n')
    refused('overwritten record', f'{tmp}/upstream_t/integer.jsonl.gz: sha256 ',
            upstream='upstream_t')
    p, res = run(tmp, '--registered', '--no-manifest-check', upstream='upstream_t', STUB_LOG=log)
    assert p.returncode == 1 and p.prov['manifest_check'] is False and p.prov['manifests'] == {}
    assert p.prov['files']['upstream/integer.jsonl.gz'] == {
        'sha256': vp.sha256_file(f'{tmp}/upstream_t/integer.jsonl.gz')}, p.prov
    assert 'unverified' in p.stderr and replays(log)[0] > 0, p.stderr
    # lean_status.py refuses these results.
    with open(f'{tmp}/results.jsonl', 'w') as f:
        f.write(json.dumps({'provenance': p.prov}) + '\n' + p.results)
    q = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'lean_status.py'),
                        '--results', f'{tmp}/results.jsonl', '--out', f'{tmp}/status_u.json'],
                       cwd=ROOT, env=dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py'),
                       capture_output=True, text=True)
    assert q.returncode == 2 and 'unverified results' in q.stderr and \
        not os.path.exists(f'{tmp}/status_u.json'), q.stderr
    os.remove(f'{tmp}/results.jsonl')

    # A record count that differs; a file the manifest does not list; an unreadable manifest.
    def records_plus_one(m):
        m['files']['math.jsonl.gz']['records'] += 1
    write_manifest(tmp, 'upstream', 'upstream', records_plus_one)
    p = refused('record count', f'{tmp}/upstream/math.jsonl.gz: ')
    assert 'records, ' in p.stderr and 'upstream.manifest.json has' in p.stderr, p.stderr
    write_manifest(tmp, 'upstream', 'upstream', lambda m: m['files'].pop('math.jsonl.gz'))
    refused('unlisted file', 'upstream.manifest.json lists no math.jsonl.gz')
    p, res = run(tmp, '--registered', '--family', 'integer', STUB_LOG=log)
    assert p.returncode == 1 and replays(log)[0] > 0, p.stderr  # only integer is read
    write_manifest(tmp, 'upstream', 'upstream')
    refused('unreadable manifest', 'upstream manifest', UPSTREAM_MANIFEST=f'{tmp}/nope.json')
    # Oracle records that differ from content_sha256 (the .gz is not pinned: recompressing the
    # same records passes).
    shutil.rmtree(f'{tmp}/oracle_t', ignore_errors=True)
    shutil.copytree(f'{tmp}/oracle', f'{tmp}/oracle_t')
    shutil.copy(f'{tmp}/oracle.manifest.json', f'{tmp}/oracle_t.manifest.json')
    data = gzip.open(f'{tmp}/oracle_t/math.jsonl.gz').read()
    with gzip.open(f'{tmp}/oracle_t/math.jsonl.gz', 'wb', compresslevel=1) as f:
        f.write(data)
    p, res = run(tmp, '--registered', oracle='oracle_t', STUB_LOG=log)
    assert p.returncode == 1 and p.results == base and replays(log)[0] > 0, p.stderr
    with gzip.open(f'{tmp}/oracle_t/math.jsonl.gz', 'wb') as f:
        f.write(data.replace(b'"rc":2', b'"rc":3', 1))
    refused('oracle content', f'{tmp}/oracle_t/math.jsonl.gz: content_sha256 ', oracle='oracle_t')
    replays(log)


class LeanStatus:
    """lean_status.py on hand-written results whose provenance matches the committed manifests,
    the stub runner, entry_points.jsonl and gaps.jsonl (prov(...) changes it)."""

    def __init__(self, tmp, verdicts):
        # Exercise the consumer against the small source files it is asked to count.
        os.makedirs(f'{tmp}/tools')
        os.makedirs(f'{tmp}/inventory')
        os.symlink(f'{ROOT}/inventory/db', f'{tmp}/inventory/db')
        os.symlink(f'{ROOT}/inventory/upstream.lock.json', f'{tmp}/inventory/upstream.lock.json')
        os.makedirs(f'{tmp}/vectors')
        for src in vp.SOURCES:
            os.symlink(f'{tmp}/{src}', f'{tmp}/vectors/{src}')
        for tool in ('vector_provenance.py', 'lean_status.py'):
            shutil.copy(f'{ROOT}/tools/{tool}', f'{tmp}/tools/')
        self.tmp = tmp
        self.env = dict(os.environ, RJTEST=f'{sys.executable} {tmp}/stub.py')
        for src in vp.SOURCES:
            self.env.pop(src.upper() + "_VECTORS", None)
        files, man = {}, {}
        for src in vp.SOURCES:
            mpath = os.path.join(tmp, vp.MANIFESTS[src])
            manifest = json.load(open(f'{tmp}/{src}.manifest.json'))
            totals = {}
            for name in manifest['files']:
                with gzip.open(f'{tmp}/{src}/{name}') as f:
                    for record in map(json.loads, f):
                        totals.setdefault(record['entry'], {'total': 0})['total'] += 1
            json.dump(dict(manifest, records_by_entry=totals), open(mpath, 'w'))
            man[src] = vp.sha256_file(mpath)
            for name, f in json.load(open(mpath))['files'].items():
                files[f'{src}/{name}'] = {'records': f['records'],
                                          vp.PINNED[src]: f[vp.PINNED[src]]}
        self.base = {
            'format': vp.FORMAT, 'runner': vp.runner_digest([sys.executable, f'{tmp}/stub.py']),
            'exact_nan': False,
            'inventory_sha256': vp.sha256_file(os.path.join(ROOT, vp.INVENTORY)),
            'decided_gaps_sha256': vp.decided_gaps_sha256(os.path.join(ROOT, vp.GAPS)),
            'manifest_check': True, 'manifests': man,
            'selection': {'entries': '.*', 'family': None, 'registered': True,
                          'sources': list(vp.SOURCES)},
            'files': files, 'verdicts': verdicts}

    def write(self, rows, prov=None, sources=None):
        prov = copy.deepcopy(self.base if prov is None else prov)
        rows = list(rows)
        if prov and all(isinstance(r, dict) for r in rows):
            names = ''.join(r['entry'] + '\n' for r in rows)
            prov['selection'].update(count=len(rows), entries_sha256=hashlib.sha256(names.encode()).hexdigest())
        if sources:
            prov['selection']['sources'] = sources
            prov['verdicts'] = {s: prov['verdicts'][s] for s in sources}
        if prov:
            prov['results_sha256'] = vp.results_digest(prov, rows)
        with open(f'{self.tmp}/results.jsonl', 'w') as f:
            if prov is not False:
                f.write(json.dumps({'provenance': prov}) + '\n')
            for r in rows:
                f.write((r if isinstance(r, str) else json.dumps(r)) + '\n')

    def call(self):
        out = f'{self.tmp}/status.json'
        if os.path.exists(out):
            os.remove(out)
        p = subprocess.run([sys.executable, '-I', os.path.join(self.tmp, 'tools', 'lean_status.py'),
                            '--results', f'{self.tmp}/results.jsonl', '--out', out],
                           cwd=ROOT, env=self.env, capture_output=True, text=True)
        p.doc = json.load(open(out)) if os.path.exists(out) else None
        return p

    def run(self, rows, **kw):
        self.write(rows, **kw)
        p = self.call()
        assert p.returncode == 0, p.stderr
        return p.doc


def test_lean_status_refuses(ls, rows):
    """lean_status.py refuses results it cannot trust: exit 2, a message, nothing written."""
    def refused(what, needle, prov=None, rows=rows, **kw):
        ls.write(rows, prov, **kw)
        p = ls.call()
        assert p.returncode == 2 and needle in p.stderr and p.doc is None and \
            'Traceback' not in p.stderr, (what, p.returncode, p.stderr)

    def changed(path, value):
        prov = copy.deepcopy(ls.base)
        obj, keys = prov, path.split('.') if isinstance(path, str) else path
        for k in keys[:-1]:
            obj = obj[k]
        obj[keys[-1]] = value
        return prov

    refused('no provenance', 'no provenance line', prov=False)
    for version in (1, 2):
        refused('older format', f'results format {version}', prov=changed('format', version))
    refused('unverified', 'unverified results', prov=changed('manifest_check', False))
    refused('another runner', 'rjtest differs', prov=changed('runner', ['file:' + '0' * 64]))
    refused('lake', 'not identified', prov=changed('runner', None))
    refused('another manifest', 'checked against another manifest',
            prov=changed('manifests.oracle', '0' * 64))
    key = sorted(k for k in ls.base['files'] if k.startswith('upstream/'))[0]
    refused('file digest', f'{key} differs from', prov=changed(('files', key, 'sha256'), '0' * 64))
    refused('file records', f'{key} differs from',
            prov=changed(('files', key, 'records'), ls.base['files'][key]['records'] + 1))
    refused('missing file digest', 'no digest of oracle/integer.jsonl.gz',
            prov=changed('files', {k: v for k, v in ls.base['files'].items()
                                   if k != 'oracle/integer.jsonl.gz'}))
    refused('decided gaps', 'decided gaps', prov=changed('decided_gaps_sha256', '0' * 64))
    refused('inventory', 'differs from the one rjtest read',
            prov=changed('inventory_sha256', '0' * 64))
    refused('source not replayed', 'expected entry and sources', sources=['upstream'])
    refused('malformed provenance', 'malformed provenance', prov=changed('files', []))
    refused('malformed line', 'not a run_vectors.sh result line',
            rows=['{"oracle": {"pass": 1}}'])
    refused('malformed counts', 'expected entry and sources',
            rows=[{'entry': PASS, 'oracle': {'pass': 1}}])
    bad = copy.deepcopy(rows)
    c = next(r for r in bad if r['entry'] == PASS)['oracle']
    c['pass'] -= 1
    refused('missing count', 'totals differ from replay verdicts', rows=bad)
    refused('missing record', 'records, expected', rows=bad,
            prov=changed(('verdicts', 'oracle', PASS), 'P' * c['pass']))
    c.update(notTranslated=1, notTranslatedDecided=1)
    refused('undeclared gap', 'eligible oracle calls', rows=bad,
            prov=changed(('verdicts', 'oracle', PASS), 'D' + 'P' * c['pass']))
    bad = copy.deepcopy(rows)
    c = next(r for r in bad if r['entry'] == GAP)['oracle']
    c['pass'] += c['notTranslated']
    c.update(notTranslated=0, notTranslatedDecided=0)
    refused('gap promoted to pass', 'totals differ from replay verdicts', rows=bad)
    ls.write(rows)
    path = f'{ls.tmp}/results.jsonl'
    head, rest = open(path).read().split('\n', 1)
    doc = json.loads(head)
    trace = doc['provenance']['verdicts']['oracle'][GAP]
    doc['provenance']['verdicts']['oracle'][GAP] = trace[1:] + trace[:1]
    open(path, 'w').write(json.dumps(doc) + '\n' + rest)
    assert 'replay digest mismatch' in ls.call().stderr
    # A changed runner script: the same results are stale.
    ls.write(rows)
    assert ls.call().returncode == 0
    stub = open(f'{ls.tmp}/stub.py').read()
    with open(f'{ls.tmp}/stub.py', 'a') as f:
        f.write('# changed\n')
    p = ls.call()
    assert p.returncode == 2 and 'rjtest differs' in p.stderr and p.doc is None, p.stderr
    with open(f'{ls.tmp}/stub.py', 'w') as f:
        f.write(stub)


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
        verdicts = p.prov['verdicts']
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

        # A file that does not decompress: exit 2, and an earlier results file is removed; the
        # manifest check finds it before any replay, the shard that reads it without the check.
        shutil.copytree(f'{tmp}/oracle', f'{tmp}/oracle_bad')
        shutil.copy(f'{tmp}/oracle.manifest.json', f'{tmp}/oracle_bad.manifest.json')
        data = open(f'{tmp}/oracle_bad/integer.jsonl.gz', 'rb').read()
        with open(f'{tmp}/oracle_bad/integer.jsonl.gz', 'wb') as f:
            f.write(data[:len(data) // 2])
        open(f'{tmp}/results.jsonl', 'w').write('stale\n')
        p, res = run(tmp, '--registered', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and p.results is None and \
            'oracle_bad/integer.jsonl.gz does not decompress' in p.stderr, p.stderr
        open(f'{tmp}/results.jsonl', 'w').write('stale\n')
        p, res = run(tmp, '--registered', '--no-manifest-check', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'zcat 1' in p.stderr, (p.returncode, p.stderr)
        p, res = run(tmp, '--registered', '--shards', '2', '--no-manifest-check', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'oracle/integer (all, shard 2/2)' in p.stderr \
            and 'zcat 1' in p.stderr, (p.returncode, p.stderr)
        # A selected family without its file in a replayed source: exit 2.
        os.remove(f'{tmp}/oracle_bad/math.jsonl.gz')
        p, res = run(tmp, '--family', 'math', '--registered', oracle='oracle_bad')
        assert p.returncode == 2 and res == {} and 'oracle_bad/math.jsonl.gz' in p.stderr, p.stderr
        p, res = run(tmp, '--family', 'math', '--registered', '--upstream-only', oracle='oracle_bad')
        assert p.returncode == 0 and set(res) == {GAP, GAP_PART, GAP_EARLY}, (p.returncode, p.stderr)
        test_manifest_check(tmp)

        lean_status = LeanStatus(tmp, verdicts)
        st = lean_status.run(keep[e] for e in REGISTERED)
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
        st = lean_status.run(({'entry': e, 'upstream': keep[e]['upstream']} for e in REGISTERED),
                             sources=['upstream'])
        assert st['entries'][UP_ONLY]['status'] == st['entries'][PASS]['status'] == 'passing'
        test_lean_status_refuses(lean_status, [keep[e] for e in REGISTERED])
    print('test_run_vectors: ok')


if __name__ == '__main__':
    main()
