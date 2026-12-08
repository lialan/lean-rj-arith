# SPDX-License-Identifier: MIT
"""Test of tools/exhaustive_coverage.py on a synthetic repository: the coverage rules (a candidate
without a harness, pending or exemption; in two of them; a pending entry with a mirror; a harness
entry without one; repeats), malformed inputs and build, `list` and environment errors (exit 2),
`list` mismatches, the decided-gap classification against the grep pattern of
scripts/run_vectors.sh, and full runs of the real scripts/run_exhaustive_all.sh (which takes its
harnesses from the manifest and classifies the results with --results) with a fake harness and
runner: statuses passing/partial/failing, decided and undecided notTranslated, the report, a
harness error, a coverage problem (nothing replayed) and --strict. Results must carry the
provenance line of scripts/run_exhaustive.sh: results without it, or replayed by another runner,
with another harness build or another entry_points.jsonl are errors (exit 2), not classified.

Usage: test_exhaustive_coverage.py   (from anywhere)
"""
import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    'exhaustive_coverage', os.path.join(ROOT, 'tools', 'exhaustive_coverage.py'))
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)

# The fake harness: `list` prints LIST (default: the entries of RECORDS); ENTRY prints the records
# of RECORDS[ENTRY], each (flags, rc, outcome) with the outcome for the fake runner in src.t.
HARNESS = r'''#!/usr/bin/env python3
import json, sys
RECORDS = %s
LIST = %s
if sys.argv[1:] == ['list']:
    print('\n'.join(LIST if LIST is not None else RECORDS))
    sys.exit(0)
if len(sys.argv) != 2 or sys.argv[1] not in RECORDS:
    print('fake: unknown entry', file=sys.stderr)
    sys.exit(2)
for flags, rc, t in RECORDS[sys.argv[1]]:
    print('{"v":1,"entry":"%%s","flags":"0x%%x","in":{},"out":{"rc":%%d},"src":{"t":"%%s"}}'
          %% (sys.argv[1], flags, rc, t))
'''
# The fake runner: rjtest's output format, the outcome of a record from its src.t.
RUNNER = r'''#!/usr/bin/env python3
import json, sys
assert sys.argv[1:] == ['--per-entry', '-'], sys.argv
counts = {}
for line in sys.stdin:
    r = json.loads(line)
    c = counts.setdefault(r['entry'], {'pass': 0, 'fail': 0, 'notTranslated': 0})
    t = r['src']['t']
    c[t] += 1
    if t == 'fail':
        print('FAIL d mismatch in lane 0\n  ' + line.strip(), file=sys.stderr)
for e in sorted(counts):
    print(json.dumps(dict(entry=e, **counts[e]), separators=(',', ':')))
tot = {k: sum(c[k] for c in counts.values()) for k in ('pass', 'fail', 'notTranslated')}
print('pass %d, fail %d, notTranslated %d' % (tot['pass'], tot['fail'], tot['notTranslated']))
sys.exit(0 if not tot['fail'] and not tot['notTranslated'] else 1)
'''
P, F, N = 'pass', 'fail', 'notTranslated'
RECORDS = {
    'e_pass': [(0x0, 0, P), (0x10000, 0, P), (0x70000, 0, P)],
    # Decided (G3 mode 0): flags below 0x10000 and FP16_OVFL (bit 19) are mode 0 too.
    'e_part': [(0x3, 0, N), (0x80000, 0, N), (0x20000, 0, P)],
    # G1 mode 7 decided; mode 1 and a mode 7 record with a failed reference are not.
    'e_und': [(0x70000, 0, N), (0x10000, 0, N), (0x70000, 7, N), (0x20000, 0, P)],
    'e_fail': [(0x30000, 0, F), (0x30000, 0, P)],
    'e_x': [(0x20000, 0, P)],
}
INVENTORY = [('e_pass', True, 'passing'), ('e_part', True, 'partial'), ('e_und', True, 'failing'),
             ('e_fail', True, 'passing'), ('e_x', False, 'passing'), ('e_new', True, 'not-started'),
             ('e_ex', True, 'passing'), ('e_other', False, 'not-started')]
GAPS = [{'id': 'G3', 'gap': 'G3', 'kind': 'gap'},
        {'gap': 'G3', 'entry': 'e_part', 'mode': 0}, {'gap': 'G1', 'entry': 'e_und', 'mode': 7},
        {'gap': 'G1', 'entry': 'e_und', 'mode': 0}, {'gap': 'G4', 'entry': 'e_und', 'mode': 1}]
MANIFEST = {
    'format': 1,
    'description': 'test',
    'harnesses': {'fake': {
        'source': 'oracle/exhaustive/fake.py',
        'build': 'cp oracle/exhaustive/fake.py build/oracle/fake && chmod +x build/oracle/fake',
        'entries': list(RECORDS)}},
    'generators': {'gen': {'source': 'oracle/gen.c', 'reason': 'no candidate'}},
    'pending': [{'unit': 'unit-a', 'reason': 'no mirror', 'entries': ['e_new']}],
    'exempt': [{'reason': 'too wide', 'entries': ['e_ex']}],
}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


def make_root(tmp, manifest=None, records=None, listed=None, inventory=None, gaps=None):
    root = os.path.join(tmp, 'repo')
    shutil.rmtree(root, ignore_errors=True)
    write(os.path.join(root, 'oracle/exhaustive/fake.py'),
          HARNESS % (repr(records or RECORDS), repr(listed)))
    write(os.path.join(root, 'oracle/gen.c'), '')
    write(os.path.join(root, cov.MANIFEST),
          manifest if isinstance(manifest, str) else json.dumps(manifest or MANIFEST))
    write(os.path.join(root, cov.MAPPING), ''.join(
        json.dumps(r) + '\n' if isinstance(r, dict) else
        json.dumps({'entry': r[0], 'verification': {'exhaustive_candidate': r[1]},
                    'lean': {'status': r[2]}}) + '\n' for r in inventory or INVENTORY))
    write(os.path.join(root, cov.GAPS), ''.join(json.dumps(g) + '\n' for g in gaps or GAPS))
    for f in ('scripts/run_exhaustive.sh', 'scripts/run_exhaustive_all.sh',
              'tools/exhaustive_coverage.py', 'tools/lean_status.py', 'tools/vector_provenance.py'):
        os.makedirs(os.path.dirname(os.path.join(root, f)), exist_ok=True)
        shutil.copy(os.path.join(ROOT, f), os.path.join(root, f))
    write(os.path.join(root, '.gitignore'), 'build/\nreports/\n')
    git = ['git', '-C', root, '-c', 'user.name=t', '-c', 'user.email=t@t']
    for cmd in (['init', '-q', '-b', 'main'], ['add', '-A'], ['commit', '-q', '-m', 'x']):
        subprocess.run(git + cmd, check=True)
    return root


def run(*args):
    """(exit status, stdout, stderr) of the tool's main."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cov.main(list(args))
    return rc, out.getvalue(), err.getvalue()


def expect(rc, args, *needles):
    got, out, err = run(*args)
    assert got == rc, (args, got, out, err)
    for n in needles:
        assert n in out + err, (n, out, err)
    return out + err


def mutated(**changes):
    m = copy.deepcopy(MANIFEST)
    for path, value in changes.items():
        obj, keys = m, path.split('.')
        for k in keys[:-1]:
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        obj[keys[-1]] = value
    return m


# The decided-gap classification against scripts/run_vectors.sh's grep pattern of a (entry, mode)
# pair (copied from there): the same records are selected for every mode and these flags.
def run_vectors_pattern(entry, m):
    digits = f'[{m}{m + 8:x}]'
    flags = f'[0-9a-f]*{digits}[0-9a-f]{{4}}' + ('|[0-9a-f]{1,4}' if m == 0 else '')
    return f'^\\{{"v":1,"entry":"{entry}","flags":"0x({flags})".*"out":\\{{"rc":0[,}}]'


for flags in (0, 3, 0xffff, 0x10000, 0x80000, 0x90000, 0x7ffff, 0xf0000, 0x1230000, 0x500000007):
    for rc in (0, 1, -3, 10):
        line = (f'{{"v":1,"entry":"e","flags":"0x{flags:x}","in":{{}},"out":{{"rc":{rc}'
                + (',"d":[]' if rc == 0 else '') + '},"src":{}}')
        for m in range(8):
            mode, decided = cov.classify(line.encode(), 'e', {m})
            assert mode == (flags >> 16) & 7
            assert decided == bool(re.search(run_vectors_pattern('e', m), line)), (line, m)
for bad in (b'{"v":1,"entry":"f","flags":"0x0"}', b'{"entry":"e","flags":"0x0"}', b''):
    try:
        cov.classify(bad, 'e', {0})
        raise AssertionError(bad)
    except cov.Error:
        pass

with tempfile.TemporaryDirectory() as tmp:
    env = {'RJ': '/nonexistent/rj', 'BUILD': '/nonexistent/build',
           'RJTEST': os.path.join(tmp, 'rjtest')}
    write(env['RJTEST'], RUNNER)
    os.chmod(env['RJTEST'], 0o755)
    os.environ.update(env)

    # Consistent: every candidate covered, pending or exempt.
    root = make_root(tmp)
    out = expect(0, ['--root', root], '6 candidates: 4 covered by 1 harnesses, 1 pending '
                 '(unit-a 1), 1 exempt')
    assert 'e_new\tpending\tunit-a' in out and 'e_ex\texempt\ttoo wide' in out
    assert 'e_pass\tharness\tfake' in out and 'e_x\t' not in out
    expect(0, ['--root', root, '--check'], '4 covered')

    # Coverage rule violations (exit 1).
    root = make_root(tmp, mutated(exempt=[]))
    expect(1, ['--root', root], 'candidate e_ex has no harness and is neither pending nor exempt')
    root = make_root(tmp, mutated(**{'pending.0.entries': ['e_new', 'e_pass']}))
    expect(1, ['--root', root], 'pending: e_pass has a Lean mirror now',
           'candidate e_pass is in more than one of harness, pending')
    root = make_root(tmp, mutated(**{'exempt.0.entries': ['e_ex', 'e_new', 'e_x', 'nope']}))
    expect(1, ['--root', root], 'e_new appears twice', 'exempt: e_x is not an exhaustive '
           'candidate', 'exempt: nope is not an inventory entry')
    root = make_root(tmp, mutated(**{'harnesses.fake.entries': list(RECORDS) + ['e_other',
                                                                              'e_pass', 'zz']}))
    expect(1, ['--root', root], 'e_other has no Lean mirror', 'e_pass listed twice',
           'zz is not an inventory entry')
    root = make_root(tmp, mutated(**{'harnesses.fake.source': 'oracle/missing.c'}))
    expect(1, ['--root', root], 'source oracle/missing.c does not exist',
           'the build command does not compile oracle/missing.c')
    root = make_root(tmp, mutated(generators={'fake': {'source': 'oracle/gen.c', 'reason': 'x'}}))
    expect(1, ['--root', root], 'fake is both a harness and a generator')
    # `list` mismatches: --check only (the default mode builds nothing).
    root = make_root(tmp, listed=['e_pass', 'e_part', 'e_und', 'e_fail', 'e_x', 'e_extra'])
    expect(0, ['--root', root])
    expect(1, ['--root', root, '--check'], "lists ['e_extra'] not in the manifest")
    root = make_root(tmp, listed=['e_part', 'e_pass', 'e_und', 'e_fail'])
    expect(1, ['--root', root, '--check'], "does not list manifest entries ['e_x']")
    root = make_root(tmp, listed=['e_part', 'e_pass', 'e_und', 'e_fail', 'e_x'])
    expect(1, ['--root', root, '--check'], 'in another order')

    # Errors (exit 2): malformed inputs, environment, build and `list` failures, usage.
    for manifest, needle in (
            ('{"format": 1,', 'manifest.json'),
            (mutated(extra=1), "unknown keys ['extra']"),
            (mutated(format=2), 'format 2'),
            (mutated(**{'exempt.0.reason': ' '}), 'exempt[0].reason: a non-empty string'),
            (mutated(**{'pending.0.entries': []}), 'pending[0].entries: a non-empty list'),
            (mutated(**{'harnesses.fake.entries': 'e_pass'}), 'a non-empty list'),
            (mutated(**{'harnesses.fake.build': None}), 'build: a non-empty string'),
            (mutated(harnesses={'a/b': MANIFEST['harnesses']['fake']}), 'a name is letters'),
            (mutated(**{'generators.gen.reason': ''}), 'gen.reason: a non-empty string'),
            (mutated(pending={}), 'pending must be a list')):
        root = make_root(tmp, manifest)
        expect(2, ['--root', root], needle)
    root = make_root(tmp, inventory=INVENTORY + [{'entry': 'e_bad', 'verification': {}}])
    expect(2, ['--root', root], "no 'exhaustive_candidate'")
    root = make_root(tmp, inventory=INVENTORY + [INVENTORY[0]])
    expect(2, ['--root', root], 'e_pass appears twice')
    root = make_root(tmp)
    for var in ('RJ', 'BUILD'):
        saved = os.environ.pop(var)
        expect(2, ['--root', root, '--check'], f'set {var}')
        os.environ[var] = saved
    root = make_root(tmp, mutated(**{'harnesses.fake.build':
                                     'false oracle/exhaustive/fake.py'}))
    expect(2, ['--root', root, '--check'], 'the build command exited 1')
    root = make_root(tmp, mutated(**{'harnesses.fake.build':
                                     'true oracle/exhaustive/fake.py'}))
    expect(2, ['--root', root, '--check'], 'wrote no executable build/oracle/fake')
    # A generator outside the protocol: `list` streams records, or fails.
    root = make_root(tmp, mutated(**{'harnesses.fake.build':
                                     'printf "#!/bin/sh\\nyes x\\n" > build/oracle/fake; '
                                     'chmod +x build/oracle/fake # oracle/exhaustive/fake.py'}))
    expect(2, ['--root', root, '--check'], 'printed more than')
    root = make_root(tmp, mutated(**{'harnesses.fake.build':
                                     'printf "#!/bin/sh\\nexit 3\\n" > build/oracle/fake; '
                                     'chmod +x build/oracle/fake # oracle/exhaustive/fake.py'}))
    expect(2, ['--root', root, '--check'], '`list` exited 3')
    for args in (['--jobs', '2'], ['--check', '--report', 'x'], ['--main', 'main'],
                 ['--results', tmp, '--jobs', '0'], ['--check', '--harnesses'], ['--bogus']):
        with contextlib.redirect_stderr(io.StringIO()):
            assert run('--root', root, *args)[0] == 2, args
    root = make_root(tmp)
    assert run('--root', root, '--harnesses')[:2] == (0, 'fake\n')
    expect(2, ['--root', root, '--results', os.path.join(tmp, 'none')], 'fake.out')

    def run_all(root, *args):
        p = subprocess.run(['bash', os.path.join(root, 'scripts', 'run_exhaustive_all.sh')] +
                           list(args), cwd=tmp, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    # The full run: statuses, decided and undecided notTranslated per mode, the report.
    report = os.path.join(tmp, 'status.md')
    rc, out = run_all(root, '--jobs', '2', '--report', report)
    assert rc == 1, out
    for needle in ('== fake', 'fake: records 13, fail 1, notTranslated 5 (decided 3, undecided 2), '
                   'failing entries 2', 'failing: fake e_und: mode 1: 1 notTranslated; mode 7: 1 '
                   'notTranslated; mode 7: 1 notTranslated decided', 'failing: fake e_fail: mode '
                   '3: 1 fail', '5 entries classified: notTranslated 5 (decided 3, undecided 2), 2 '
                   'failing, 0 errors', 'fake: 5 entries, pass 7, fail 1, notTranslated 5, exit 1'):
        assert needle in out, (needle, out)
    text = open(report).read()
    head = subprocess.run(['git', '-C', root, 'rev-parse', '--short', 'HEAD'], check=True,
                          capture_output=True, text=True).stdout.strip()
    assert f'at commit `{head}` (main `{head}`' in text, text
    rows = {}
    for line in text.splitlines():
        cells = line.split(' | ')
        if line.startswith('| e_') and cells[1] in ('yes', 'no'):
            rows[cells[0][2:]] = line
    assert '| e_pass | yes | fake | 3 | 3 | 0 | 0 | 0 | passing |  |' in rows['e_pass'], rows
    assert ('| e_part | yes | fake | 3 | 1 | 0 | 2 | 2 | partial | mode 0: 2 notTranslated '
            'decided |') in rows['e_part'], rows
    assert ('| e_und | yes | fake | 4 | 1 | 0 | 3 | 1 | failing | mode 1: 1 notTranslated; '
            'mode 7: 1 notTranslated; mode 7: 1 notTranslated decided |') in rows['e_und'], rows
    assert '| e_fail | yes | fake | 2 | 1 | 1 | 0 | 0 | failing | mode 3: 1 fail |' in \
        rows['e_fail'], rows
    assert '| e_x | no | fake | 1 | 1 | 0 | 0 | 0 | passing |' in rows['e_x'], rows
    assert '| fake | 5 | 4 | 13 | 7 | 1 | 5 | 3 | 2 | 2 |' in text, text
    assert '| e_fail | fake | 1 | 0 | mode 3: 1 fail | FAIL d mismatch in lane 0 |' in text, text
    assert '| e_new | unit-a | no mirror |' in text and '| e_ex | exempt | too wide |' in text
    assert 'Covered candidates: 1 passing, 1 partial, 2 failing, 0 not replayed.' in text, text
    assert '## Errors' not in text
    # Every entry passing or partial: exit 0, and 1 under --strict.
    records = {e: [r for r in v if r[2] != F and not (e == 'e_und' and r[0] != 0x20000)]
               for e, v in RECORDS.items()}
    root = make_root(tmp, records=records)
    rc, out = run_all(root, '--jobs', '2')
    assert rc == 0 and '0 failing, 0 errors' in out, out
    rc, out = run_all(root, '--strict')
    assert rc == 1 and '0 failing, 0 errors' in out, out
    # A harness that fails for an entry: the error is reported, the others still classified.
    records = dict(RECORDS, e_pass=[])
    root = make_root(tmp, records=records)
    rc, out = run_all(root, '--report', report)
    assert rc == 2 and 'the harness printed no record' in out and \
        "no result for ['e_pass']" in out, out
    assert '## Errors' in open(report).read()
    # A coverage problem: nothing is replayed.
    root = make_root(tmp, mutated(exempt=[]))
    rc, out = run_all(root)
    assert rc == 1 and 'candidate e_ex has no harness' in out and '== fake' not in out, out
    # No main branch to record in the report.
    root = make_root(tmp)
    expect(2, ['--root', root, '--results', tmp, '--main', 'nope', '--report', report],
           'merge-base')
    # Provenance: the results of scripts/run_exhaustive.sh classify while its runner, harness and
    # entry_points.jsonl are the current ones; stale or unattributed results are errors.
    root = make_root(tmp)
    run_all(root)
    out_dir = os.path.join(tmp, 'out')
    os.makedirs(out_dir, exist_ok=True)
    harness = os.path.join(root, 'build', 'oracle', 'fake')

    def replay(**env):
        p = subprocess.run(['bash', os.path.join(root, 'scripts', 'run_exhaustive.sh'), harness],
                           cwd=tmp, capture_output=True, text=True, env=dict(os.environ, **env))
        assert p.returncode == 1, p.stdout + p.stderr
        write(os.path.join(out_dir, 'fake.out'), p.stdout)
        return p.stdout
    text = replay()
    prov = json.loads(text.splitlines()[-1][len('provenance '):])
    assert prov == {'format': 1, 'runner': cov.vp.runner_digest([env['RJTEST']]),
                    'harness_sha256': cov.vp.sha256_file(harness), 'inventory_sha256': None}, prov
    expect(1, ['--root', root, '--results', out_dir], '2 failing, 0 errors')
    write(os.path.join(out_dir, 'fake.out'), text.replace(text.splitlines()[-1] + '\n', ''))
    expect(2, ['--root', root, '--results', out_dir], 'has no provenance line', '0 entries')
    replay()
    with open(harness, 'a') as f:
        f.write('# rebuilt\n')
    expect(2, ['--root', root, '--results', out_dir], 'another harness than build/oracle/fake')
    replay()
    runner = open(env['RJTEST']).read()
    with open(env['RJTEST'], 'a') as f:
        f.write('# rebuilt\n')
    expect(2, ['--root', root, '--results', out_dir], 'replayed by another rjtest')
    with open(env['RJTEST'], 'w') as f:
        f.write(runner)
    write(os.path.join(root, 'inventory', 'db', 'entry_points.jsonl'), '{}\n')
    expect(2, ['--root', root, '--results', out_dir], 'another entry_points.jsonl')
    os.remove(os.path.join(root, 'inventory', 'db', 'entry_points.jsonl'))
    lake = os.path.join(tmp, 'bin', 'lake')
    write(lake, f'#!/bin/sh\nexec {env["RJTEST"]} "$@"\n')
    os.chmod(lake, 0o755)
    replay(RJTEST=lake)
    expect(2, ['--root', root, '--results', out_dir], 'not identified (RJTEST ran lake)')
print('test_exhaustive_coverage: ok')
