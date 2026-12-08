# SPDX-License-Identifier: MIT
"""Test of tools/g4_verification.py on a fixture root.

The fixture holds the real inventory/db (linked) with gaps.jsonl cut to the G4 rows of four
entries, the real upstream.lock.json, and crafted oracle vectors, manifest and replay results:
  PAIR  rj_arith_s_add_f32            scalar operands, mode 2: distinct NaNs in A and B (verified);
                                      the same NaN in both, mode 0 and rejected (rc 3) records
                                      do not count
  VEC   rj_arith_v_mul_f32_w32_gfx12  VGPR operands, modes 2 and 3: distinct NaNs in one active
                                      lane (mode 2, verified); in an inactive lane, or in A and B
                                      of different lanes (mode 3, not verified)
  ONE   rj_arith_v_cvt_f32_fp8_w32    one FP8 input: an OCP NaN byte (mode 2, verified); 0x7e and
                                      0x80, which are not OCP E4M3 NaNs (mode 3, not verified)
  NOFP  rj_arith_v_cvt_f32_ubyte2_w32 integer source: a NaN kept in a preserved D lane (mode 2,
                                      verified); a written NaN (mode 3, not verified)
Then: a failed record or a notTranslated record of the row's own decided-gap pair clears pass
(one of another mode's pair does not); --check exits 0 on the written file and 1 after a change;
--entries needs --out outside inventory/ and restricts the rows; and every fail-closed input
exits 2 without writing: missing results, an entry missing from them, replayed totals that
differ from the manifest, a partial manifest, another upstream commit, records that differ from
content_sha256, a missing vector file, a malformed record, and a G4 row of mode 2 or 3 covered
by NaN freedom.

Usage: test_g4_verification.py   (from the repository root)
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
TOOL = os.path.join(ROOT, 'tools', 'g4_verification.py')
PAIR, VEC = 'rj_arith_s_add_f32', 'rj_arith_v_mul_f32_w32_gfx12'
ONE, NOFP = 'rj_arith_v_cvt_f32_fp8_w32', 'rj_arith_v_cvt_f32_ubyte2_w32'
ENTRIES = (PAIR, VEC, ONE, NOFP)
FAMILY = {PAIR: 'scalar', VEC: 'fp', ONE: 'conversion', NOFP: 'conversion'}
N1, N2 = '0x7fc00001', '0xffa00002'   # distinct FP32 NaNs (quiet, signalling)


def rec(entry, mode, ins, out, exec_=None, rc=0):
    r = {'v': 1, 'entry': entry, 'flags': hex(mode << 16), 'instruction_flags': '0x0'}
    if exec_ is not None:
        r['exec'] = hex(exec_)
    r['in'] = ins
    r['out'] = {'rc': rc, **out} if rc == 0 else {'rc': rc}
    r['src'] = {'generator': 'test', 'seed': 0, 'index': 0}
    return r


def lanes(values=None, n=32, fill='0x0'):
    """One VGPR of n lane words, values {lane: word}."""
    return [[(values or {}).get(i, fill) for i in range(n)]]


def records():
    full = (1 << 32) - 1
    return {
        PAIR: [rec(PAIR, 2, {'d': '0x0', 'a': N1, 'b': N2}, {'d': '0x7fc00001'}),
               rec(PAIR, 2, {'d': '0x0', 'a': N1, 'b': N1}, {'d': N1}),
               rec(PAIR, 0, {'d': '0x0', 'a': N1, 'b': N2}, {'d': N1}),
               rec(PAIR, 2, {'d': '0x0', 'a': N1, 'b': N2}, {}, rc=3)],
        VEC: [rec(VEC, 2, {'d': lanes(), 'a': lanes({0: N1}), 'b': lanes({0: N2})},
                  {'d': lanes({0: '0x7fc00001'})}, exec_=1),
              rec(VEC, 3, {'d': lanes(), 'a': lanes({1: N1}), 'b': lanes({1: N2})},
                  {'d': lanes()}, exec_=1),
              rec(VEC, 3, {'d': lanes(), 'a': lanes({0: N1}), 'b': lanes({1: N2})},
                  {'d': lanes({0: '0x7fc00001', 1: '0xffe00002'})}, exec_=full)],
        ONE: [rec(ONE, 2, {'d': lanes(), 'a': lanes({0: '0x7f'})},
                  {'d': lanes({0: '0xffc00000'})}, exec_=full),
              rec(ONE, 3, {'d': lanes(), 'a': lanes({0: '0x807e'})},
                  {'d': lanes({0: '0x43e00000'})}, exec_=full)],
        NOFP: [rec(NOFP, 2, {'d': lanes({3: '0x7fc00000'}), 'a': lanes()},
                   {'d': lanes({3: '0x7fc00000'})}, exec_=full),
               rec(NOFP, 3, {'d': lanes(), 'a': lanes()}, {'d': lanes({0: '0x7fc00000'})},
                   exec_=full)],
    }


EXPECT = {PAIR: {'2': (2, 2, 1, 'nan-pair', True)},
          VEC: {'2': (1, 1, 1, 'nan-pair', True), '3': (2, 1, 0, 'nan-pair', False)},
          ONE: {'2': (1, 1, 0, 'nan-input', True), '3': (1, 0, 0, 'nan-input', False)},
          NOFP: {'2': (1, 0, 0, 'no-fp-input', True), '3': (1, 0, 0, 'no-fp-input', False)}}
# (records, nan_input, nan_pair, basis, verified); NOFP's nan_output is 0 in mode 2, 1 in mode 3.


def dumps(r):
    return json.dumps(r, separators=(',', ':'))


class Fixture:
    def __init__(self, base, extra_gaps=(), cover=False):
        self.root = tempfile.mkdtemp(dir=base)
        inv = os.path.join(self.root, 'inventory')
        db = os.path.join(inv, 'db')
        os.makedirs(db)
        real = os.path.join(ROOT, 'inventory', 'db')
        for name in os.listdir(real):
            if name != 'gaps.jsonl':
                os.symlink(os.path.join(real, name), os.path.join(db, name))
        with open(os.path.join(real, 'gaps.jsonl')) as f, \
                open(os.path.join(db, 'gaps.jsonl'), 'w') as g:
            for line in f:
                r = json.loads(line)
                if r.get('entry') in ENTRIES and r['gap'] == 'G4' and \
                        (r['entry'] != PAIR or r['mode'] != 3):
                    if cover and r['entry'] == PAIR and r['mode'] == 2:
                        r['covered_by_nan_freedom'] = True
                    g.write(json.dumps(r) + '\n')
            for r in extra_gaps:
                g.write(json.dumps(r) + '\n')
        shutil.copy(os.path.join(ROOT, 'inventory', 'upstream.lock.json'), inv)
        with open(os.path.join(inv, 'upstream.lock.json')) as f:
            self.commit = json.load(f)['rocm_systems']['commit']
        self.records = records()
        self.results = {e: {'entry': e, 'oracle': {'pass': len(self.records[e]), 'fail': 0,
                                                   'notTranslated': 0,
                                                   'notTranslatedDecided': 0}}
                        for e in ENTRIES}
        self.manifest = None

    def write(self, skip_family=None, corrupt=None):
        vdir = os.path.join(self.root, 'vectors', 'oracle')
        os.makedirs(vdir, exist_ok=True)
        files, by_entry = {}, {}
        for fam in sorted(set(FAMILY.values())):
            lines = [dumps(r) + '\n' for e in ENTRIES if FAMILY[e] == fam
                     for r in self.records[e]]
            if corrupt == fam:
                lines.append('{"v":2}\n')
            data = ''.join(lines).encode()
            files[f'{fam}.jsonl.gz'] = {'records': len(lines),
                                        'content_sha256': hashlib.sha256(data).hexdigest()}
            if fam != skip_family:
                with gzip.open(os.path.join(vdir, f'{fam}.jsonl.gz'), 'wb') as f:
                    f.write(data)
        for e in ENTRIES:
            by_entry[e] = {'total': len(self.records[e])}
        man = {'format': 1, 'upstream_commit': self.commit,
               'generator': {'name': 'tools/gen_vectors.py', 'selection': None},
               'files': files, 'records_by_entry': by_entry}
        if self.manifest:
            man = self.manifest(man)
        with open(os.path.join(self.root, 'inventory', 'oracle_vectors.manifest.json'), 'w') as f:
            json.dump(man, f)
        os.makedirs(os.path.join(self.root, 'build'), exist_ok=True)
        with open(os.path.join(self.root, 'build', 'vector_results.jsonl'), 'w') as f:
            for e in ENTRIES:
                if e in self.results:
                    f.write(json.dumps(self.results[e]) + '\n')
        return self

    @property
    def out(self):
        return os.path.join(self.root, 'inventory', 'g4_verification.json')

    def run(self, *args):
        p = subprocess.run([sys.executable, '-I', TOOL, '--root', self.root, '--jobs', '2', *args],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def doc(self):
        with open(self.out) as f:
            return json.load(f)


def check(cond, what):
    if not cond:
        print(f'FAIL: {what}')
        sys.exit(1)


def main():
    base = tempfile.mkdtemp(prefix='test_g4_verification.')
    try:
        # Baseline.
        fx = Fixture(base).write()
        rc, out = fx.run()
        check(rc == 0, f'baseline exit 0: {rc} {out}')
        doc = fx.doc()
        check(doc['format'] == 1 and doc['upstream_commit'] == fx.commit and
              doc['selection'] is None, 'header')
        check(list(doc['rows']) == [e for e in doc['rows'] if e in ENTRIES] and
              set(doc['rows']) == set(ENTRIES), f'row entries {list(doc["rows"])}')
        for e, modes in EXPECT.items():
            check(set(doc['rows'][e]) == set(modes), f'{e} modes {list(doc["rows"][e])}')
            for m, (n, ni, np_, basis, ok) in modes.items():
                r = doc['rows'][e][m]
                got = (r['records'], r['nan_input'], r['nan_pair'], r['basis'], r['verified'])
                check(got == (n, ni, np_, basis, ok) and r['pass'], f'{e} mode {m}: {r}')
        check(doc['rows'][NOFP]['2']['nan_output'] == 0 and
              doc['rows'][NOFP]['3']['nan_output'] == 1, 'NOFP nan_output')
        check(doc['rows'][PAIR]['2']['fp_inputs'] == [['a', 'f32'], ['b', 'f32']] and
              doc['rows'][NOFP]['2']['fp_inputs'] == [], 'fp_inputs')
        s = doc['summary']
        check((s['rows'], s['verified']) == (7, 4), f'summary {s}')
        check(s['by_mode'] == {'2': {'rows': 4, 'verified': 4}, '3': {'rows': 3, 'verified': 0}},
              f'by_mode {s["by_mode"]}')
        check(s['by_basis'] == {'nan-input': {'rows': 2, 'verified': 1},
                                'nan-pair': {'rows': 3, 'verified': 2},
                                'no-fp-input': {'rows': 2, 'verified': 1}},
              f'by_basis {s["by_basis"]}')
        # --check.
        rc, out = fx.run('--check')
        check(rc == 0 and 'matches' in out, f'--check on the written file: {rc} {out}')
        with open(fx.out, 'a') as f:
            f.write(' ')
        rc, out = fx.run('--check')
        check(rc == 1 and 'differs' in out, f'--check after a change: {rc} {out}')
        # --entries.
        rc, out = fx.run('--entries', '^rj_arith_s_')
        check(rc == 2 and '--out' in out and 'Traceback' not in out, f'--entries alone: {rc} {out}')
        part = os.path.join(base, 'part.json')
        rc, out = fx.run('--entries', '^rj_arith_s_', '--out', part)
        with open(part) as f:
            p = json.load(f)
        check(rc == 0 and list(p['rows']) == [PAIR] and p['selection'] == '^rj_arith_s_',
              f'--entries --out: {rc} {out}')
        # A failed record clears pass.
        fx = Fixture(base)
        fx.results[PAIR]['oracle'].update({'pass': 3, 'fail': 1})
        fx.write()
        rc, out = fx.run()
        r = fx.doc()['rows'][PAIR]['2']
        check(rc == 0 and not r['pass'] and not r['verified'], f'failed record: {r}')
        # notTranslated records in decided gaps: the row's own pair clears pass, another mode's
        # pair does not.
        for mode, ok in ((2, False), (0, True)):
            gap = {'id': f'G3:test:{VEC}:{mode}', 'gap': 'G3', 'kind': 'libm-noncr',
                   'entry': VEC, 'mode': mode}
            fx = Fixture(base, extra_gaps=[gap])
            fx.results[VEC]['oracle'].update({'pass': 1, 'notTranslated': 2,
                                              'notTranslatedDecided': 2})
            fx.write()
            rc, out = fx.run()
            r = fx.doc()['rows'][VEC]['2']
            check(rc == 0 and r['pass'] is ok and r['verified'] is ok,
                  f'decided gap in mode {mode}: {r}')
        # notTranslated outside the decided gaps clears pass.
        fx = Fixture(base)
        fx.results[VEC]['oracle'].update({'pass': 2, 'notTranslated': 1})
        fx.write()
        rc, out = fx.run()
        check(rc == 0 and not fx.doc()['rows'][VEC]['2']['pass'], 'undecided notTranslated')

        # Fail closed: exit 2, nothing written.
        def closed(what, fx, message):
            rc, out = fx.run()
            check(rc == 2 and message in out and not os.path.exists(fx.out) and
                  'Traceback' not in out, f'{what}: exit {rc}, {out}')

        fx = Fixture(base).write()
        os.remove(os.path.join(fx.root, 'build', 'vector_results.jsonl'))
        closed('missing results', fx, 'vector_results.jsonl')
        fx = Fixture(base)
        del fx.results[ONE]
        closed('entry missing from the results', fx.write(), 'no oracle results of')
        fx = Fixture(base)
        fx.results[ONE]['oracle']['pass'] += 1
        closed('replayed total differs from the manifest', fx.write(), 'the manifest has')
        fx = Fixture(base)
        fx.manifest = lambda m: {**m, 'generator': {**m['generator'], 'selection': 'x'}}
        closed('partial manifest', fx.write(), 'full set')
        fx = Fixture(base)
        fx.manifest = lambda m: {**m, 'upstream_commit': '0' * 40}
        closed('another upstream commit', fx.write(), 'the lock pins')

        def bad_sha(m):
            m = copy.deepcopy(m)
            m['files']['fp.jsonl.gz']['content_sha256'] = '0' * 64
            return m
        fx = Fixture(base)
        fx.manifest = bad_sha
        closed('content_sha256 mismatch', fx.write(), 'content_sha256')
        closed('missing vector file', Fixture(base).write(skip_family='fp'), 'is missing')
        closed('malformed record', Fixture(base).write(corrupt='scalar'), 'not a format v1 record')
        closed('covered G4 row', Fixture(base, cover=True).write(), 'covered by NaN freedom')
    finally:
        shutil.rmtree(base)
    print('test_g4_verification: ok')


if __name__ == '__main__':
    main()
