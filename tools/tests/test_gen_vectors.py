# SPDX-License-Identifier: MIT
"""Checks the oracle vector generator (tools/gen_vectors.py) and its output.

1. Determinism: the sample entries below (BITOP3; a Wave64 VALU with a status output; MFMAs with
   a controls word; scalar s_* ops; struct-typed graphics inputs; register files with count, base
   and M0 shapes; a gfx1250 WMMA; a SAVEEXEC form; a reserved-mode-only shape; a Wave32 VALU with
   DPP) are generated
   twice with the same seed into temporary directories: same manifest content (content hashes of
   the uncompressed records); another seed gives other records. --check accepts the output,
   accepts a manifest whose sources hash and gzip sizes differ (it regenerates, the records are
   identical), restores a corrupt file, and rejects a manifest whose records_by_entry differs.
   A selection without both --out and --manifest is refused. Regenerating a smaller selection
   deletes only the family files of the previous manifest (other files stay, no temporary file
   is left), and --out at the upstream vector directory is refused. Usage errors exit 2 with a
   message. gen_vectors.atomic_write replaces its file only when the write completes: a reader
   that opened the old file keeps reading it, and a failed write leaves the old file and no
   temporary file.
2. Every sample record parses as format v1 with its entry's operand shapes
   (test_record_tests.check_value): key order, canonical hex within the parameter widths, CPU
   level 0, out operands with the extents of their in values, src {"generator", "seed",
   "index"}; rc is 0..3 and mode 4 (reserved) always gives rc 2; every semantic mode and mode 4
   appear; the manifest's hashes, record counts and per-entry by_mode/by_rc hold.
3. Every BITOP3 record passes `lake exe rjtest` (records with DPP may be notTranslated while
   the mirror lacks DPP routing; none fails).
4. The dpp_control_bit category of rj_arith_v_and_b32_w32 (records mapped to their category
   through src.index and the entry's plan): 4 calls per low control bit, every bit (CLAMP,
   accepted, and the 31 rejected ones) with a valid DPP8 and a valid DPP16 descriptor, in modes 0
   and 2, with all-ones and partial EXEC; every rejected bit gives rc 2 under both valid
   descriptors and CLAMP gives rc 0 under both.
5. The graphics_edge category of rj_arith_image_get_lod_w32 and
   rj_arith_image_bvh_intersect_ray_w64 (records mapped to their category through src.index): 32
   calls per graphics edge input set, each recorded with rc 0; the LOD records hold NaN,
   infinite and FP64 subnormal gradients, nonzero tie directions and min_lod = max_lod; the BVH
   records hold a stride of 64, an unaligned stride, a stride over 256 and NaN ray components;
   no other sample entry plans the category.
6. The nan_pair category (records mapped to it through src.index after the budgeted plan): the
   sample entries plan it exactly when they have a bit-exact G4 candidate row, and the planned
   calls sum to the manifest's planned_by_category nan_pair; each record carries its planned
   flags, and in every rc-0 record each operand of the call's subset holds a NaN of its format
   in every element. Under the step-1 patterns the subset's NaNs differ at every element
   position they share (FNUZ has one NaN, so it is exempt). rj_arith_v_fma_f32_w64 writes a NaN
   in every lane, with the payload of one of that lane's NaN inputs (an operand outside the
   subset keeps its random fill, which can be a NaN).
7. Spot checks of three shapes: rj_arith_s_add_u32 (scalar: d = a + b mod 2^32, SCC = carry),
   rj_arith_v_fma_f32_w64 (Wave64 VALU with trapsts: strict mode without modifiers computes a
   single-rounding FMA in active lanes and keeps the old d in inactive lanes; the status operand
   is recorded in modes 3 and 7 only, and accumulates), rj_arith_v_mfma_i32_16x16x16_i8_w64_gfx908
   (controls word: D = A x B + C in the GFX9 layout with wrapping arithmetic, A/B one VGPR, C/D
   four; CBSZ/ABID broadcast A across Wave64 on gfx908 and BLGP permutes the B lanes, checked
   on records with each field nonzero).
8. Unless --no-full: when vectors/oracle and inventory/oracle_vectors.manifest.json exist (the
   full run, selection null), every file's content hash and record count and every entry's
   records by mode and rc agree with the manifest, every record has CPU level 0, mode 4 gives
   rc 2, and the sample entries' records equal the full run's (an entry's records do not depend
   on the selection).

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
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import test_record_tests as V1  # noqa: E402  (format v1 operand checks, FMA reference)
import gen_vectors  # noqa: E402  (content_sha256, content_view)
import g4_verification  # noqa: E402  (nans: NaN elements of an operand value)

BITOP3 = 'rj_arith_v_bitop3_b32_w32'
SADD = 'rj_arith_s_add_u32'
FMA = 'rj_arith_v_fma_f32_w64'
MFMA = 'rj_arith_v_mfma_i32_16x16x16_i8_w64_gfx908'
AND = 'rj_arith_v_and_b32_w32'
LOD = 'rj_arith_image_get_lod_w32'
BVH = 'rj_arith_image_bvh_intersect_ray_w64'
SAMPLE = [BITOP3, SADD, FMA, MFMA, 'rj_arith_v_mfma_f32_32x32x8_f16_w64_gfx90a',
          'rj_arith_image_bvh_intersect_ray_w64', 'rj_arith_image_get_lod_w32',
          'rj_arith_s_movrels_b64', 'rj_arith_v_movrels_b32_w32', 'rj_arith_s_and_saveexec_b64',
          'rj_arith_v_wmma_f32_16x16x32_f16_w32', 'rj_arith_v_cvt_pk_fp8_f32_w32_gfx942',
          'rj_arith_v_permlane64_b32_w32', 'rj_arith_v_add_co_u32_w64', AND]
PREFIX = re.compile(rb'\{"v":1,"entry":"([^"]+)","flags":"0x([0-9a-f]+)"')
RC = re.compile(rb'"out":\{"rc":(\d)')


GEN = os.path.join(ROOT, 'tools', 'gen_vectors.py')


def generate(out, seed, entries):
    regex = '^(' + '|'.join(re.escape(e) for e in entries) + ')$'
    manifest = os.path.join(out, 'manifest.json')
    subprocess.run([sys.executable, '-I', GEN, '--entries', regex, '--seed', str(seed), '--out', out,
                    '--manifest', manifest], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(manifest))


def check(out, manifest):
    return subprocess.run([sys.executable, '-I', GEN, '--check', '--out', out, '--manifest', manifest],
                          capture_output=True, text=True)


def check_cli(out, man):
    """--check on a sample output directory and its manifest (docstring item 1)."""
    mpath = os.path.join(out, 'manifest.json')
    p = check(out, mpath)
    assert p.returncode == 0 and 'match' in p.stdout and 'regenerating' not in p.stdout, p
    loose = json.loads(json.dumps(man))
    loose['generator']['sources_sha256'] = '0' * 64
    for f in loose['files'].values():
        f['gz_bytes'] += 1
    loose['totals']['bytes_gz'] += 1
    with open(os.path.join(out, 'loose.json'), 'w') as f:
        json.dump(loose, f)
    p = check(out, os.path.join(out, 'loose.json'))
    assert p.returncode == 0 and 'regenerating' in p.stdout and 'identical' in p.stdout, p
    wrong = json.loads(json.dumps(loose))
    wrong['records_by_entry'][SADD]['total'] += 1
    with open(os.path.join(out, 'wrong.json'), 'w') as f:
        json.dump(wrong, f)
    p = check(out, os.path.join(out, 'wrong.json'))
    assert p.returncode == 1 and f'records_by_entry[{SADD}]' in p.stderr, p
    victim = os.path.join(out, sorted(man['files'])[0])
    data = open(victim, 'rb').read()
    with open(victim, 'wb') as f:
        f.write(data[:len(data) // 2])
    p = check(out, mpath)
    assert p.returncode == 0 and 'regenerating: 1 missing or differing' in p.stdout, p
    assert gen_vectors.content_sha256(victim) == man['files'][os.path.basename(victim)]['content_sha256']
    # A selection never goes to the default output directory or manifest (the full set).
    for extra in (['--entries', SADD, '--out', out], ['--family', 'scalar', '--manifest', mpath]):
        p = subprocess.run([sys.executable, '-I', GEN, *extra], capture_output=True, text=True)
        assert p.returncode == 2 and 'partial set' in p.stderr, (extra, p)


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


def mfma_a_lane_gfx908(lane, cbsz, abid):
    """CBSZ/ABID: with CBSZ 1..4 the wave splits into 2^CBSZ blocks and every lane reads block
    ABID mod 2^CBSZ (gfx908 broadcasts across Wave64; rj_arith_mfma_a_source_lane with group 0);
    CBSZ 0 and the reserved 5..7 leave the lane."""
    if not 1 <= cbsz <= 4:
        return lane
    width = 64 >> cbsz
    return abid % (1 << cbsz) * width + lane % width


def mfma_b_lane(lane, blgp):
    """BLGP: 1/2 broadcast lanes 0-31/32-63 to both halves, 3 rotates down 16 lanes, 4..7
    broadcast lanes 16 (BLGP - 4) .. +15 to every 16-lane group."""
    if blgp == 0:
        return lane
    if blgp <= 2:
        return lane % 32 + (blgp - 1) * 32
    if blgp == 3:
        return (lane + 16) % 64
    return lane % 16 + (blgp - 4) * 16


def check_mfma_i8(rs):
    """GFX9 layout of a 16x16x16 block: A[i][k] in lane i + 16 (k / 4), byte k % 4; B[k][j] in
    lane j + 16 (k / 4), byte k % 4; C/D[i][j] in VGPR i % 4 of lane j + 16 (i / 4). The source
    lanes of A and B go through CBSZ/ABID and BLGP."""
    def s8(w, k):
        x = w >> 8 * k & 0xff
        return x - 256 if x & 0x80 else x
    n = collections.Counter()
    for r in rs:
        if r['out']['rc']:
            continue
        ctrl = int(r['in']['controls'], 16)
        cbsz, abid, blgp = ctrl & 7, ctrl >> 3 & 15, ctrl >> 7 & 7
        a, b = words(r['in']['a'][0]), words(r['in']['b'][0])
        c, d = [words(v) for v in r['in']['c']], [words(v) for v in r['out']['d']]
        assert len(r['in']['a']) == len(r['in']['b']) == 1 and len(c) == len(d) == 4
        ra = [a[mfma_a_lane_gfx908(lane, cbsz, abid)] for lane in range(64)]
        rb = [b[mfma_b_lane(lane, blgp)] for lane in range(64)]
        for i in range(16):
            for j in range(16):
                acc = sum(s8(ra[i + 16 * (k // 4)], k % 4) * s8(rb[j + 16 * (k // 4)], k % 4)
                          for k in range(16))
                lane, v = j + 16 * (i // 4), i % 4
                assert d[v][lane] == (c[v][lane] + acc) & 0xffffffff, (i, j, r['flags'], hex(ctrl))
        n['all'] += 1
        n['zero'] += ctrl & 0x3ff == 0
        n['cbsz'] += 1 <= cbsz <= 4
        n['abid'] += 1 <= cbsz <= 4 and abid % (1 << cbsz) != 0
        n['blgp'] += blgp != 0
    assert n['zero'] >= 20 and n['cbsz'] >= 5 and n['abid'] >= 5 and n['blgp'] >= 5, n
    return f"{n['all']} (CBSZ {n['cbsz']}, ABID {n['abid']}, BLGP {n['blgp']})"


def valid_dpp(w):
    """rj-arith valid_dpp (register/dpp.cpp) for a word with a DPP8 or DPP16 descriptor."""
    high = w >> 32 << 32
    if w & gen_vectors.DPP8:
        return not high & ~(gen_vectors.DPP8 | gen_vectors.DPP_FI | 0xffffff << 40)
    if not w & gen_vectors.DPP16 or high & ~(gen_vectors.DPP16 | gen_vectors.DPP_FI |
                                             gen_vectors.DPP_BOUND_CTRL | 0x1ff << 40 |
                                             0xf << 49 | 0xf << 53):
        return False
    ctrl = w >> 40 & 0x1ff
    return any(lo <= ctrl <= hi for _, lo, hi in gen_vectors.DPP16_RANGES)


def check_dpp_control_bit(rs, seed):
    """The dpp_control_bit records of rj_arith_v_and_b32_w32 (docstring item 4)."""
    info, = gen_vectors.load_infos(f'^{AND}$', None)
    plan = gen_vectors.plan_entry(info, 400, gen_vectors.entry_seed(AND, seed))
    cat = [c[0] for c in plan]
    accepted = [b for b in info.accepted if b < 32]
    rejected = [b for b in info.rejected if b < 32]
    assert accepted == [8] and len(rejected) == 31, (accepted, rejected)
    assert cat.count('dpp_control_bit') == 4 * 32, collections.Counter(cat)
    full = (1 << info.exec_bits) - 1
    seen = collections.defaultdict(set)
    rc_by = collections.defaultdict(set)
    for r in rs:
        if cat[r['src']['index']] != 'dpp_control_bit':
            continue
        w = int(r['instruction_flags'], 16)
        low = w & 0xffffffff
        assert low and low & low - 1 == 0, r['instruction_flags']
        assert valid_dpp(w) and bool(w & gen_vectors.DPP8) != bool(w & gen_vectors.DPP16), hex(w)
        bit, kind = low.bit_length() - 1, 'dpp8' if w & gen_vectors.DPP8 else 'dpp16'
        mode, exec_ = int(r['flags'], 16) >> 16 & 7, int(r['exec'], 16)
        assert exec_, r['exec']
        seen[bit].add((kind, mode, exec_ == full))
        rc_by[bit, kind].add(r['out']['rc'])
    want = {('dpp8', 0, True), ('dpp8', 2, False), ('dpp16', 0, False), ('dpp16', 2, True)}
    assert set(seen) == set(accepted + rejected), sorted(set(range(32)) - set(seen))
    assert all(v == want for v in seen.values()), {b: v for b, v in seen.items() if v != want}
    for b in rejected:
        assert rc_by[b, 'dpp8'] == rc_by[b, 'dpp16'] == {2}, (b, rc_by[b, 'dpp8'],
                                                               rc_by[b, 'dpp16'])
    assert rc_by[8, 'dpp8'] == rc_by[8, 'dpp16'] == {0}, (rc_by[8, 'dpp8'], rc_by[8, 'dpp16'])
    return sum(len(v) for v in seen.values())


def check_graphics_edge(by, seed):
    """The graphics_edge records of the sample LOD and BVH entries (docstring item 5)."""
    def f64(h):
        return struct.unpack('<d', struct.pack('<Q', int(h, 16)))[0]

    def f32(h):
        return struct.unpack('<f', struct.pack('<I', int(h, 16)))[0]

    seen = collections.Counter()
    for info in gen_vectors.load_infos('^(' + '|'.join(map(re.escape, SAMPLE)) + ')$', None):
        plan = gen_vectors.plan_entry(info, 400, gen_vectors.entry_seed(info.name, seed))
        sets = collections.Counter(c[4] for c in plan if c[0] == 'graphics_edge')
        want = {LOD: range(16, 20), BVH: range(20, 24)}.get(info.name, [])
        assert sets == {k: 32 for k in want}, (info.name, sets)
        rs = [r for _, r in by[info.name]
              if r['src']['index'] < len(plan) and plan[r['src']['index']][0] == 'graphics_edge']
        assert len(rs) == 32 * len(want) and all(r['out']['rc'] == 0 for r in rs), info.name
        for r in rs:
            if info.name == LOD:
                c = r['in']['controls']
                seen['min=max'] += f64(c['min_lod']) == f64(c['max_lod'])
                for g in r['in']['quad_inputs']:
                    for v in map(f64, g['dx'] + g['dy']):
                        seen['nan'] += math.isnan(v)
                        seen['inf'] += math.isinf(v)
                        seen['subnormal'] += 0 < abs(v) < 2.2250738585072014e-308
                    seen['direction'] += any(int(x, 16) for x in g['rounding'])
            elif info.name == BVH:
                stride = int(r['in']['node_stride'], 16)
                seen['stride 64'] += stride == 64
                seen['unaligned'] += stride % 4 != 0
                seen['wide'] += stride > 256
                seen['ray nan'] += any(math.isnan(f32(x)) for ray in r['in']['rays']
                                       for x in ray['origin'] + ray['direction'] + ray['inverse'])
    missing = {'min=max', 'nan', 'inf', 'subnormal', 'direction', 'stride 64', 'unaligned', 'wide',
               'ray nan'} - {k for k, n in seen.items() if n}
    assert not missing, missing
    return dict(seen)


def check_nan_pair(by, seed, man):
    """The nan_pair records of the sample entries (docstring item 6)."""
    seen, planned = collections.Counter(), 0
    for info in gen_vectors.load_infos('^(' + '|'.join(map(re.escape, SAMPLE)) + ')$', None):
        base = len(gen_vectors.plan_entry(info, 400, gen_vectors.entry_seed(info.name, seed)))
        calls = gen_vectors.plan_nan_pair(info)
        planned += len(calls)
        rs = [r for _, r in by[info.name] if r['src']['index'] >= base]
        assert bool(calls) == bool(rs) == (info.nan_pair is not None), info.name
        assert len(rs) <= len(calls), info.name
        lanes = info.wave or 1
        for r in rs:
            _, flags, _, _, (pattern, subset, _) = calls[r['src']['index'] - base]
            assert int(r['flags'], 16) == flags, (info.name, r['src'])
            if r['out']['rc'] != 0:
                continue
            per_operand = []
            for k, fmt in subset:
                name, size = info.ops[k][0], info.ops[k][3]
                v, w = r['in'][name], g4_verification.WIDTH[fmt]
                if isinstance(v, str):
                    count = max(1, size * 8 // w) * lanes
                elif v and isinstance(v[0], list):
                    count = (len(v) // 2 if w == 64 else len(v) * (32 // w)) * lanes
                else:
                    count = len(v) * max(1, size * 8 // w) * lanes
                got = g4_verification.nans(v, fmt, size, lanes, range(lanes), name)
                assert len(got) == count > 0, (info.name, r['src'], name, len(got), count)
                per_operand.append({p: (w, x) for p, x in got.items()})
            if pattern in (0, 1) and not any(f.endswith('n') for _, f in subset):
                common = set.intersection(*(set(d) for d in per_operand))
                assert all(len({d[p] for d in per_operand}) == len(subset) for p in common), \
                    (info.name, r['src'])
                seen['distinct'] += len(subset) > 1
            if info.name == FMA:
                srcs = [words(r['in'][n][0]) for n in ('a', 'b', 'c')]
                for lane, d in enumerate(words(r['out']['d'][0])):
                    payloads = {x[lane] & 0x3fffff for x in srcs
                                if x[lane] & 0x7f800000 == 0x7f800000 and x[lane] & 0x7fffff}
                    assert d & 0x7f800000 == 0x7f800000 and d & 0x3fffff in payloads, \
                        (r['src'], lane, hex(d))
                seen['fma lanes'] += lanes
            seen[info.name] += 1
    assert planned == man['planned_by_category'].get('nan_pair', 0), planned
    assert seen['distinct'] and seen['fma lanes'], seen
    return dict(seen)


def check_atomic_write(tmp):
    """gen_vectors.atomic_write (docstring item 1)."""
    d = os.path.join(tmp, 'atomic')
    os.makedirs(d)
    p = os.path.join(d, 'f.jsonl.gz')
    with gen_vectors.atomic_write(p) as f:
        f.write(b'old')
    with open(p, 'rb') as reader:
        try:
            with gen_vectors.atomic_write(p) as f:
                f.write(b'partial')
                raise RuntimeError('interrupted')
        except RuntimeError:
            pass
        assert os.listdir(d) == ['f.jsonl.gz'] and open(p, 'rb').read() == b'old'
        with gen_vectors.atomic_write(p) as f:
            f.write(b'new')
        assert reader.read() == b'old' and open(p, 'rb').read() == b'new'
    assert os.listdir(d) == ['f.jsonl.gz']


def check_outputs(tmp, out, man):
    """Only family files of the previous manifest are deleted; vectors/upstream is refused."""
    mpath = os.path.join(out, 'manifest.json')
    subprocess.run([sys.executable, '-I', GEN, '--entries', f'^{SADD}$', '--out', out,
                    '--manifest', mpath], check=True, stdout=subprocess.DEVNULL)
    left = sorted(os.listdir(out))
    assert left == ['manifest.json', 'notes.txt', 'scalar.jsonl.gz', 'stray.jsonl.gz'], left
    assert len(man['files']) > 1 and 'scalar.jsonl.gz' in man['files']
    up = os.path.join(tmp, 'up')
    for out_dir, env in ((os.path.join(ROOT, 'vectors', 'upstream'), {}), (up, {'UPSTREAM_VECTORS': up})):
        p = subprocess.run([sys.executable, '-I', GEN, '--entries', SADD, '--out', out_dir, '--manifest',
                            os.path.join(tmp, 'x.json')], env=dict(os.environ, **env),
                           capture_output=True, text=True)
        assert p.returncode == 2 and 'upstream (V1) vector directory' in p.stderr, (out_dir, p)
    assert not os.path.exists(up) and not os.path.exists(os.path.join(tmp, 'x.json'))
    # Usage errors: exit 2 with a message, no traceback.
    for args, msg in ((['--entries'], 'expected one argument'), (['--entries', '('], "--entries '('"),
                      (['--family', 'nosuch'], "--family 'nosuch' is not one of"),
                      (['--entries', 'no_such_entry', '--out', out, '--manifest', mpath],
                       'no entry selected')):
        p = subprocess.run([sys.executable, '-I', GEN, *args], capture_output=True, text=True)
        assert p.returncode == 2 and msg in p.stderr and 'Traceback' not in p.stderr, (args, p)


# ---- the full run --------------------------------------------------------------------------

def scan_full(path):
    """(content sha256, records, {entry: [by_mode counter, by_rc counter]}, sample lines)."""
    h = hashlib.sha256()
    counts, sample, n = {}, collections.defaultdict(list), 0
    with gzip.open(path, 'rb') as f:
        for line in f:
            h.update(line)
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
    return h.hexdigest(), n, counts, dict(sample)


def check_full(sample_records):
    out, mpath = os.path.join(ROOT, 'vectors', 'oracle'), os.path.join(ROOT, 'inventory',
                                                                       'oracle_vectors.manifest.json')
    if not (os.path.isdir(out) and os.path.exists(mpath)):
        print('test_gen_vectors: no full run (vectors/oracle), skipped')
        return
    man = json.load(open(mpath))
    assert man['format'] == gen_vectors.MANIFEST_FORMAT and man['generator']['selection'] is None, \
        (man['format'], man['generator']['selection'])
    files = sorted(f for f in os.listdir(out) if f.endswith('.jsonl.gz'))
    assert files == sorted(man['files']), (files, sorted(man['files']))
    with multiprocessing.Pool(min(len(files), os.cpu_count() or 1)) as pool:
        res = dict(zip(files, pool.map(scan_full, [os.path.join(out, f) for f in files])))
    seen = {}
    for f, (sha, n, counts, sample) in res.items():
        m = man['files'][f]
        assert (m['records'], m['content_sha256']) == (n, sha), f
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
        os.makedirs(dirs[1])
        for name in ('stray.jsonl.gz', 'notes.txt'):
            open(os.path.join(dirs[1], name), 'w').close()
        man_a = generate(dirs[0], 1, SAMPLE)
        man_b = generate(dirs[1], 1, SAMPLE)
        man_c = generate(dirs[2], 2, SAMPLE)
        assert gen_vectors.content_view(man_a) == gen_vectors.content_view(man_b), 'regeneration differs'
        assert all(man_a['files'][f]['content_sha256'] != man_c['files'][f]['content_sha256']
                   for f in man_a['files'])
        assert man_a['generator']['selection'] == {'entries': man_a['generator']['selection']['entries'],
                                                   'family': None}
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
            assert gen_vectors.content_sha256(os.path.join(dirs[0], f)) == v['content_sha256'], f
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
        n4 = check_dpp_control_bit([r for _, r in by[AND]], 1)
        assert man_a['planned_by_category']['dpp_control_bit'] >= 4 * 32
        print(f'test_gen_vectors: {AND} dpp_control_bit: {n4} records, every low control bit with '
              f'DPP8 and DPP16, rejected bits rc 2')
        n5 = check_graphics_edge(by, 1)
        assert man_a['planned_by_category']['graphics_edge'] == 2 * 4 * 32
        print(f'test_gen_vectors: graphics_edge of {LOD} and {BVH}: {n5}')
        n6 = check_nan_pair(by, 1, man_a)
        print(f'test_gen_vectors: nan_pair: {n6}')
        check_atomic_write(tmp)
        check_cli(dirs[0], man_a)
        print('test_gen_vectors: --check accepts, regenerates and rejects as expected')
        check_outputs(tmp, dirs[1], man_b)
        print('test_gen_vectors: output directory handling as expected')
        if not args.no_full:
            check_full(by)
    print('test_gen_vectors: ok')


if __name__ == '__main__':
    main()
