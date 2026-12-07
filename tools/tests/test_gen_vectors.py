# SPDX-License-Identifier: MIT
"""Checks the oracle vector generator (tools/gen_vectors.py) and its output.

1. Determinism: the sample entries below (BITOP3; a Wave64 VALU with a status output; MFMAs with
   a controls word; scalar s_* ops; struct-typed graphics inputs; register files with count, base
   and M0 shapes; a gfx1250 WMMA; a SAVEEXEC form; a reserved-mode-only shape) are generated
   twice with the same seed into temporary directories: same files, same sha256; another seed
   gives other files.
2. Every sample record parses as format v1 with its entry's operand shapes
   (test_record_tests.check_value): key order, canonical hex within the parameter widths, CPU
   level 0, out operands with the extents of their in values, src {"generator", "seed",
   "index"}; rc is 0..3 and mode 4 (reserved) always gives rc 2; every semantic mode and mode 4
   appear; the manifest's hashes, record counts and per-entry by_mode/by_rc hold.
3. Every BITOP3 record passes `lake exe rjtest` (records with DPP may be notTranslated while
   the mirror lacks DPP routing; none fails).
4. Spot checks of three shapes: rj_arith_s_add_u32 (scalar: d = a + b mod 2^32, SCC = carry),
   rj_arith_v_fma_f32_w64 (Wave64 VALU with trapsts: strict mode without modifiers computes a
   single-rounding FMA in active lanes and keeps the old d in inactive lanes; the status operand
   is recorded in modes 3 and 7 only, and accumulates), rj_arith_v_mfma_i32_16x16x16_i8_w64_gfx908
   (controls word: with CBSZ = ABID = BLGP = 0, D = A x B + C in the GFX9 layout with wrapping
   arithmetic, A/B one VGPR, C/D four).
5. Unless --no-full: when vectors/oracle and inventory/oracle_vectors.manifest.json exist (the
   full run), every file's sha256, size and record count and every entry's records by mode and
   rc agree with the manifest, every record has CPU level 0, mode 4 gives rc 2, and the sample
   entries' records equal the full run's (an entry's records do not depend on the selection).

Usage: test_gen_vectors.py [--no-full]   (from the repository root; needs RJ and BUILD, and
       `lake build rjtest`)
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'tests'))
import test_record_tests as V1  # noqa: E402  (format v1 operand checks, FMA reference)

BITOP3 = 'rj_arith_v_bitop3_b32_w32'
SADD = 'rj_arith_s_add_u32'
FMA = 'rj_arith_v_fma_f32_w64'
MFMA = 'rj_arith_v_mfma_i32_16x16x16_i8_w64_gfx908'
SAMPLE = [BITOP3, SADD, FMA, MFMA, 'rj_arith_v_mfma_f32_32x32x8_f16_w64_gfx90a',
          'rj_arith_image_bvh_intersect_ray_w64', 'rj_arith_image_get_lod_w32',
          'rj_arith_s_movrels_b64', 'rj_arith_v_movrels_b32_w32', 'rj_arith_s_and_saveexec_b64',
          'rj_arith_v_wmma_f32_16x16x32_f16_w32', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx942',
          'rj_arith_v_permlane64_b32_w32', 'rj_arith_v_add_co_u32_w64']
PREFIX = re.compile(rb'\{"v":1,"entry":"([^"]+)","flags":"0x([0-9a-f]+)"')
RC = re.compile(rb'"out":\{"rc":(\d)')


def generate(out, seed, entries):
    regex = '^(' + '|'.join(re.escape(e) for e in entries) + ')$'
    manifest = os.path.join(out, 'manifest.json')
    subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'tools', 'gen_vectors.py'),
                    '--entries', regex, '--seed', str(seed), '--out', out, '--manifest', manifest],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(manifest))


def records(out):
    """entry -> records (parsed, file order) of the generated files in out."""
    by = collections.defaultdict(list)
    for name in sorted(os.listdir(out)):
        if name.endswith('.jsonl.gz'):
            with gzip.open(os.path.join(out, name), 'rt') as f:
                for line in f:
                    r = json.loads(line)
                    by[r['entry']].append((name, r))
    return by


def check_record(r, desc, wave):
    """Format v1 checks of one oracle record (docs/vector-format.md); returns (mode, rc)."""
    kinds = [k for _, k, *_ in desc]
    keys = ['v', 'entry', 'flags'] + (['instruction_flags'] if 'K_IFLAGS' in kinds else []) + \
        (['exec'] if 'K_EXEC' in kinds else []) + ['in', 'out', 'src']
    assert list(r) == keys, (r['entry'], list(r))
    flags = V1.hexv(r['flags'], 64, 'flags')
    assert flags & 0xf == 0, r['flags']
    mode = flags >> 16 & 7
    inp, out = r['in'], r['out']
    want_in, want_out = [], []
    for name, kind, shape, size, _bound, _e0 in desc:
        if kind == 'K_EXEC':
            V1.hexv(r['exec'], 8 * size, 'exec')
        elif kind == 'K_IFLAGS':
            V1.hexv(r['instruction_flags'], 64, 'instruction_flags')
        elif kind in ('K_CTRL', 'K_SIN'):
            want_in.append(name)
            V1.hexv(inp[name], 8 * size, name)
        else:
            if kind == 'K_STATUS' and mode not in (3, 7) and name not in inp:
                continue
            want_in.append(name)
            V1.check_value(inp[name], kind, shape, size, wave, f'{r["entry"]}.in.{name}')
            if kind in V1.OUTPUT:
                want_out.append(name)
    assert list(inp) == want_in, (r['entry'], list(inp), want_in)
    rc = out['rc']
    assert rc in (0, 1, 2, 3), rc
    if rc:
        assert list(out) == ['rc'], (r['entry'], list(out))
    else:
        assert list(out) == ['rc'] + want_out, (r['entry'], list(out), want_out)
        for name in want_out:
            kind, shape, size = next((k, s, z) for n, k, s, z, *_ in desc if n == name)
            n = V1.check_value(out[name], kind, shape, size, wave, f'{r["entry"]}.out.{name}')
            assert n == V1.check_value(inp[name], kind, shape, size, wave, name), (r['entry'], name)
    src = r['src']
    assert list(src) == ['generator', 'seed', 'index'] and src['generator'] == 'tools/gen_vectors.py'
    assert isinstance(src['seed'], int) and isinstance(src['index'], int), src
    if mode == 4:
        assert rc == 2, ('reserved mode accepted', r['entry'], r['flags'])
    return mode, rc


def words(v):
    return [int(w, 16) for w in v]


# ---- spot checks ---------------------------------------------------------------------------

def check_s_add_u32(rs):
    """rj_arith_scalar.h: unsigned sum, SCC is the carry-out; errors leave outputs unchanged."""
    n = 0
    for r in rs:
        if r['out']['rc']:
            continue
        a, b = int(r['in']['a'], 16), int(r['in']['b'], 16)
        assert int(r['out']['d'], 16) == (a + b) & 0xffffffff, r
        assert int(r['out']['scc'], 16) == (a + b) >> 32, r
        n += 1
    assert n >= 100, n
    return n


def check_fma(rs):
    n = lanes = 0
    for r in rs:
        mode = int(r['flags'], 16) >> 16 & 7
        assert ('trapsts' in r['in']) == (mode in (3, 7)), (mode, list(r['in']))
        if mode == 7 and r['out']['rc'] == 0:
            old, new = int(r['in']['trapsts'], 16), int(r['out']['trapsts'], 16)
            assert new & old == old, (hex(old), hex(new))  # status accumulates by OR
        if r['flags'] != '0x20000' or r['instruction_flags'] != '0x0' or r['out']['rc']:
            continue
        exec_ = int(r['exec'], 16)
        if not exec_:
            assert r['in']['d'] == r['out']['d'] == [], r['in']['d']
            continue
        a, b, c = (words(r['in'][k][0]) for k in 'abc')
        old, got = words(r['in']['d'][0]), words(r['out']['d'][0])
        for lane in range(64):
            if not exec_ >> lane & 1:
                assert got[lane] == old[lane], ('inactive lane changed', lane)
                continue
            want = V1.fma_f32(a[lane], b[lane], c[lane])
            if want is None:
                assert math.isnan(V1.f32(got[lane])), (lane, hex(got[lane]))
            else:
                assert got[lane] == want, (lane, hex(a[lane]), hex(b[lane]), hex(c[lane]),
                                           hex(got[lane]), hex(want))
            lanes += 1
        n += 1
    assert n >= 5 and lanes >= 200, (n, lanes)
    return n


def check_mfma_i8(rs):
    """GFX9 layout of a 16x16x16 block: A[i][k] in lane i + 16 (k / 4), byte k % 4; B[k][j] in
    lane j + 16 (k / 4), byte k % 4; C/D[i][j] in VGPR i % 4 of lane j + 16 (i / 4)."""
    def s8(w, k):
        x = w >> 8 * k & 0xff
        return x - 256 if x & 0x80 else x
    n = 0
    for r in rs:
        if r['in']['controls'] != '0x0' or r['out']['rc']:
            continue
        a, b = words(r['in']['a'][0]), words(r['in']['b'][0])
        c, d = [words(v) for v in r['in']['c']], [words(v) for v in r['out']['d']]
        assert len(r['in']['a']) == len(r['in']['b']) == 1 and len(c) == len(d) == 4
        for i in range(16):
            for j in range(16):
                acc = sum(s8(a[i + 16 * (k // 4)], k % 4) * s8(b[j + 16 * (k // 4)], k % 4)
                          for k in range(16))
                lane, v = j + 16 * (i // 4), i % 4
                assert d[v][lane] == (c[v][lane] + acc) & 0xffffffff, (i, j, r['flags'])
        n += 1
    assert n >= 20, n
    return n


# ---- the full run --------------------------------------------------------------------------

def scan_full(path):
    """(sha256, bytes, records, {entry: [by_mode counter, by_rc counter]}, sample lines)."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    counts, sample, n = {}, collections.defaultdict(list), 0
    with gzip.open(path, 'rb') as f:
        for line in f:
            m = PREFIX.match(line)
            assert m, line[:100]
            entry, flags = m.group(1).decode(), int(m.group(2), 16)
            rc = int(RC.search(line).group(1))
            assert flags & 0xf == 0, (entry, flags)
            mode = flags >> 16 & 7
            assert mode != 4 or rc == 2, (entry, flags, rc)
            c = counts.setdefault(entry, [collections.Counter(), collections.Counter()])
            c[0][str(mode)] += 1
            c[1][str(rc)] += 1
            if entry in SAMPLE:
                sample[entry].append(json.loads(line))
            n += 1
    return h.hexdigest(), os.path.getsize(path), n, counts, dict(sample)


def check_full(sample_records):
    out, mpath = os.path.join(ROOT, 'vectors', 'oracle'), os.path.join(ROOT, 'inventory',
                                                                       'oracle_vectors.manifest.json')
    if not (os.path.isdir(out) and os.path.exists(mpath)):
        print('test_gen_vectors: no full run (vectors/oracle), skipped')
        return
    man = json.load(open(mpath))
    files = sorted(f for f in os.listdir(out) if f.endswith('.jsonl.gz'))
    assert files == sorted(man['files']), (files, sorted(man['files']))
    with multiprocessing.Pool(min(len(files), os.cpu_count() or 1)) as pool:
        res = dict(zip(files, pool.map(scan_full, [os.path.join(out, f) for f in files])))
    seen = {}
    for f, (sha, size, n, counts, sample) in res.items():
        assert man['files'][f] == {'records': n, 'sha256': sha, 'bytes': size}, f
        for e, (by_mode, by_rc) in counts.items():
            m = man['records_by_entry'][e]
            assert m['total'] == sum(by_mode.values()), e
            assert m['by_mode'] == dict(by_mode) and m['by_rc'] == dict(by_rc), e
        seen.update(counts)
        if man['generator']['seed'] == 1 and man['generator']['budget'] == 400:
            for e, rs in sample.items():
                assert rs == [r for _, r in sample_records[e]], ('selection-dependent records', e)
    assert set(seen) == {e for e, m in man['records_by_entry'].items() if m['total']}
    t = man['totals']
    assert t['records'] == sum(v['records'] for v in man['files'].values())
    print(f'test_gen_vectors: full run: {t["records"]:,} records of {len(seen):,} entries in '
          f'{len(files)} files match the manifest')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-full', action='store_true')
    args = ap.parse_args()
    entries = {}
    for e, (wave, _fam, desc) in V1.load_entries().items():
        if e in SAMPLE:
            entries[e] = (wave, desc)
    assert set(entries) == set(SAMPLE), set(SAMPLE) - set(entries)
    with tempfile.TemporaryDirectory() as tmp:
        dirs = [os.path.join(tmp, x) for x in ('a', 'b', 'c')]
        man_a = generate(dirs[0], 1, SAMPLE)
        man_b = generate(dirs[1], 1, SAMPLE)
        man_c = generate(dirs[2], 2, SAMPLE)
        assert man_a == man_b, 'regeneration differs'
        assert all(man_a['files'][f]['sha256'] != man_c['files'][f]['sha256'] for f in man_a['files'])
        by = records(dirs[0])
        assert set(by) == set(SAMPLE), set(SAMPLE) - set(by)
        total = 0
        for e, rs in by.items():
            wave, desc = entries[e]
            modes, rcs = collections.Counter(), collections.Counter()
            for _, r in rs:
                mode, rc = check_record(r, desc, wave)
                modes[str(mode)] += 1
                rcs[str(rc)] += 1
            m = man_a['records_by_entry'][e]
            assert m['total'] == len(rs) and m['by_mode'] == dict(modes) and m['by_rc'] == dict(rcs), e
            assert {'0', '1', '2', '3', '4', '7'} <= set(modes), (e, modes)
            total += len(rs)
        for f, v in man_a['files'].items():
            with open(os.path.join(dirs[0], f), 'rb') as fh:
                assert hashlib.sha256(fh.read()).hexdigest() == v['sha256'], f
        assert total == man_a['totals']['records']
        print(f'test_gen_vectors: {total:,} records of {len(SAMPLE)} sample entries well formed, '
              f'regeneration identical')

        bit = os.path.join(tmp, 'bitop3.jsonl')
        with open(bit, 'w') as f:
            for _, r in by[BITOP3]:
                f.write(json.dumps(r, separators=(',', ':')) + '\n')
        p = subprocess.run(['lake', 'exe', 'rjtest', bit], cwd=ROOT, capture_output=True, text=True)
        m = re.search(r'pass (\d+), fail (\d+), notTranslated (\d+)', p.stdout)
        assert m, p.stdout + p.stderr
        passed, failed, nt = map(int, m.groups())
        dpp = sum(1 for _, r in by[BITOP3] if int(r['instruction_flags'], 16) >> 32)
        assert failed == 0 and passed + nt == len(by[BITOP3]) and nt <= dpp, (m.group(0), dpp)
        print(f'test_gen_vectors: BITOP3 rjtest: {m.group(0)} ({dpp} records with DPP)')

        n1 = check_s_add_u32([r for _, r in by[SADD]])
        n2 = check_fma([r for _, r in by[FMA]])
        n3 = check_mfma_i8([r for _, r in by[MFMA]])
        print(f'test_gen_vectors: spot checks: {SADD} {n1}, {FMA} {n2} strict records, {MFMA} {n3}')
        if not args.no_full:
            check_full(by)
    print('test_gen_vectors: ok')


if __name__ == '__main__':
    main()
