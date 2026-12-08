# SPDX-License-Identifier: MIT
"""Regression test of the two replay-verification audit cases, on the real corpus and runner.

P97 (upstream corpus integrity): a copy of the upstream dual.jsonl.gz whose second
rj_arith_v_dual_mul_f32_w32 record is overwritten with its first (one distinct input fewer, the
same record count, another sha256). `scripts/run_vectors.sh --upstream-only --strict --no-cache`
over that entry passes on the real file, and on the copy exits 2 before replaying, naming the
file and removing earlier results; --no-manifest-check replays the copy (every record passes) as
unverified results, which tools/lean_status.py refuses.

P98 (stale results): a fixture root with the real inventory and copies of the oracle
dual.jsonl.gz and the oracle manifest. A replay of rj_arith_v_dual_fmac_f32_w32 verifies its G4
row (tools/g4_verification.py --entries: 1/1, mode 2). Flipping bit 0 of the expected output
(out.d, lane 0) of its first mode-2 record and updating the fixture's manifest to match (an
experimental manifest) leaves the earlier results stale: g4_verification.py exits 2.
run_vectors.sh refuses the changed file against the committed manifest (exit 2, naming it);
replayed against the experimental manifest, the runner fails that record ("Lean <old>, oracle
<flipped>"), the row is not verified (0/1), and lean_status.py refuses those results (another
manifest than the committed one).

Needs the built runner (RJTEST, else .lake/build/bin/rjtest), the upstream vectors
(UPSTREAM_VECTORS, else vectors/upstream) and the oracle vectors (vectors/oracle, as
`tools/gen_vectors.py --check` leaves them).

Usage: test_replay_provenance.py   (from anywhere)
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import vector_provenance as vp  # noqa: E402

MUL = 'rj_arith_v_dual_mul_f32_w32'
FMAC = 'rj_arith_v_dual_fmac_f32_w32'


def check(cond, what):
    if not cond:
        print(f'test_replay_provenance: FAIL: {what}')
        sys.exit(1)


def records(path):
    with gzip.open(path, 'rb') as f:
        return f.read().splitlines(keepends=True)


def write_gz(path, lines):
    with open(path, 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as f:
            f.writelines(lines)


def of(lines, entry):
    head = f'{{"v":1,"entry":"{entry}",'.encode()
    return [i for i, line in enumerate(lines) if line.startswith(head)]


class Env:
    def __init__(self, tmp, rjtest):
        self.tmp = tmp
        self.env = dict(os.environ, RJTEST=rjtest, VECTOR_CACHE=os.path.join(tmp, 'cache'))

    def run_vectors(self, results, *args, **env):
        p = subprocess.run([os.path.join(ROOT, 'scripts', 'run_vectors.sh'), *args], cwd=ROOT,
                           env=dict(self.env, RESULTS=results, **env), capture_output=True,
                           text=True)
        p.prov = None
        if os.path.exists(results):
            with open(results) as f:
                p.prov = json.loads(f.readline())['provenance']
        return p

    def tool(self, name, *args):
        return subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', name), *args],
                              cwd=ROOT, env=self.env, capture_output=True, text=True)


def p97(e, upstream):
    tmp = e.tmp
    results = os.path.join(tmp, 'p97.jsonl')
    sel = ('--entries', f'^{MUL}$', '--upstream-only', '--strict', '--no-cache')
    p = e.run_vectors(results, *sel, UPSTREAM_VECTORS=upstream)
    check(p.returncode == 0 and p.prov['manifest_check'] and 'fail 0,' in p.stdout,
          f'P97 baseline: {p.returncode} {p.stdout} {p.stderr[-2000:]}')
    lines = records(os.path.join(upstream, 'dual.jsonl.gz'))
    idx = of(lines, MUL)
    check(len(idx) >= 2 and lines[idx[0]] != lines[idx[1]], 'two distinct records of the entry')
    lines[idx[1]] = lines[idx[0]]
    copy = os.path.join(tmp, 'upstream_p97')
    os.makedirs(copy)
    write_gz(os.path.join(copy, 'dual.jsonl.gz'), lines)
    with open(results, 'w') as f:
        f.write('stale\n')
    p = e.run_vectors(results, *sel, UPSTREAM_VECTORS=copy)
    check(p.returncode == 2 and f'{copy}/dual.jsonl.gz: sha256 ' in p.stderr and
          not os.path.exists(results) and 'pass' not in p.stdout,
          f'P97 tampered file: {p.returncode} {p.stdout} {p.stderr[-2000:]}')
    p = e.run_vectors(results, *sel, '--no-manifest-check', UPSTREAM_VECTORS=copy)
    check(p.returncode == 0 and p.prov['manifest_check'] is False and
          f'pass {len(idx)}, fail 0' in p.stdout,
          f'P97 --no-manifest-check: {p.returncode} {p.stdout} {p.stderr[-2000:]}')
    q = e.tool('lean_status.py', '--results', results, '--out', os.path.join(tmp, 'status.json'))
    check(q.returncode == 2 and 'unverified results' in q.stderr and
          not os.path.exists(os.path.join(tmp, 'status.json')),
          f'P97 lean_status on unverified results: {q.returncode} {q.stderr}')
    print(f'test_replay_provenance: P97 ok ({len(idx)} records of {MUL})')


def fixture(tmp):
    root = os.path.join(tmp, 'root')
    db = os.path.join(root, 'inventory', 'db')
    os.makedirs(db)
    real = os.path.join(ROOT, 'inventory', 'db')
    for name in os.listdir(real):
        os.symlink(os.path.join(real, name), os.path.join(db, name))
    for name in ('upstream.lock.json', 'oracle_vectors.manifest.json'):
        shutil.copy(os.path.join(ROOT, 'inventory', name), os.path.join(root, 'inventory'))
    os.makedirs(os.path.join(root, 'vectors', 'oracle'))
    shutil.copy(os.path.join(ROOT, 'vectors', 'oracle', 'dual.jsonl.gz'),
                os.path.join(root, 'vectors', 'oracle'))
    os.makedirs(os.path.join(root, 'build'))
    return root


def p98(e):
    root = fixture(e.tmp)
    results = os.path.join(root, 'build', 'vector_results.jsonl')
    vdir = os.path.join(root, 'vectors', 'oracle')
    manifest = os.path.join(root, 'inventory', 'oracle_vectors.manifest.json')
    sel = ('--entries', f'^{FMAC}$', '--oracle-only', '--no-cache')
    g4 = ('g4_verification.py', '--root', root, '--entries', f'^{FMAC}$', '--out',
          os.path.join(e.tmp, 'g4.json'))

    def verified():
        q = e.tool(*g4)
        if q.returncode:
            return q, None
        with open(os.path.join(e.tmp, 'g4.json')) as f:
            doc = json.load(f)
        os.remove(os.path.join(e.tmp, 'g4.json'))
        return q, (doc['summary']['verified'], doc['summary']['rows'], doc['rows'][FMAC]['2'])

    p = e.run_vectors(results, *sel, ORACLE_VECTORS=vdir)
    check(p.returncode == 0 and p.prov['manifest_check'], f'P98 replay: {p.stderr[-2000:]}')
    q, got = verified()
    check(q.returncode == 0 and got[:2] == (1, 1) and got[2]['verified'],
          f'P98 before the flip: {q.returncode} {q.stdout} {q.stderr} {got}')

    # Flip bit 0 of out.d lane 0 of the first mode-2 rc-0 record, keeping every other byte.
    path = os.path.join(vdir, 'dual.jsonl.gz')
    lines = records(path)
    for i in of(lines, FMAC):
        r = json.loads(lines[i])
        if int(r['flags'], 16) >> 16 & 7 == 2 and r['out']['rc'] == 0:
            break
    old = r['out']['d'][0][0]
    new = hex(int(old, 16) ^ 1)
    before = f'"out":{{"rc":0,"d":[["{old}"'.encode()
    check(lines[i].count(before) == 1, 'the flipped record has out.d first')
    lines[i] = lines[i].replace(before, f'"out":{{"rc":0,"d":[["{new}"'.encode())
    write_gz(path, lines)
    d = vp.file_digest(path)
    with open(manifest) as f:
        man = json.load(f)
    man['files']['dual.jsonl.gz'].update(content_sha256=d['content_sha256'],
                                         records=d['records'], gz_bytes=os.path.getsize(path))
    with open(manifest, 'w') as f:
        json.dump(man, f, indent=1)

    # The earlier results are stale.
    q, got = verified()
    check(q.returncode == 2 and 'stale results' in q.stderr and
          'checked against another manifest' in q.stderr and got is None,
          f'P98 stale results: {q.returncode} {q.stdout} {q.stderr}')
    # A replay against the committed manifest refuses the changed file.
    p = e.run_vectors(results, *sel, ORACLE_VECTORS=vdir)
    check(p.returncode == 2 and f'{path}: content_sha256 ' in p.stderr and p.prov is None,
          f'P98 committed manifest: {p.returncode} {p.stderr[-2000:]}')
    # Against the experimental manifest the runner fails the record: not verified.
    p = e.run_vectors(results, *sel, ORACLE_VECTORS=vdir, ORACLE_MANIFEST=manifest)
    check(p.returncode == 1 and f'Lean {old}, oracle {new}' in p.stderr and
          p.prov['manifests']['oracle'] == vp.sha256_file(manifest),
          f'P98 replay of the flip: {p.returncode} {p.stdout} {p.stderr[-2000:]}')
    q, got = verified()
    check(q.returncode == 0 and got[:2] == (0, 1) and not got[2]['pass'],
          f'P98 after the replay: {q.returncode} {q.stderr} {got}')
    q = e.tool('lean_status.py', '--results', results, '--out', os.path.join(e.tmp, 'st.json'))
    check(q.returncode == 2 and 'checked against another manifest' in q.stderr,
          f'P98 lean_status: {q.returncode} {q.stderr}')
    print(f'test_replay_provenance: P98 ok ({FMAC} mode 2: Lean {old}, oracle {new})')


def main():
    rjtest = os.environ.get('RJTEST') or os.path.join(ROOT, '.lake', 'build', 'bin', 'rjtest')
    upstream = os.environ.get('UPSTREAM_VECTORS') or os.path.join(ROOT, 'vectors', 'upstream')
    for need in (rjtest.split()[0], os.path.join(upstream, 'dual.jsonl.gz'),
                 os.path.join(ROOT, 'vectors', 'oracle', 'dual.jsonl.gz')):
        check(shutil.which(need) or os.path.isfile(need),
              f'{need} is missing (lake build rjtest; vectors/upstream; gen_vectors.py --check)')
    with tempfile.TemporaryDirectory(prefix='test_replay_provenance.') as tmp:
        e = Env(tmp, rjtest)
        p97(e, os.path.realpath(upstream))
        p98(e)
    print('test_replay_provenance: ok')


if __name__ == '__main__':
    main()
