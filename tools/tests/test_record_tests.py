# SPDX-License-Identifier: MIT
"""Checks the V1 recorded upstream vectors (vectors/upstream) against their manifest.

Every record must parse as vector format v1 (docs/vector-format.md) with the operand shapes
of its entry point (tools/record_tests/gen_wrappers.py classification) and be unique on
(entry, flags, instruction_flags, exec, in); the manifest's file hashes, counts, totals and
records_by_entry must hold; every V1 row needs an explanation; nan_freedom calls (SPEC
section 3) are counted per mode, never in the bit-exact modes 2 and 3, are not V1 rows and are
part of the per-entry NaN-only counts; extents are exact (the BVH NaNVertices test passes one
64-byte node record and its vectors hold exactly that record); three records are checked by hand against the documented semantics: a BITOP3 truth table, an
FMAC whose tied accumulator is the old `d` in `in`, and a Wave64 comparison that reports FP
status in mode 3.

Usage: test_record_tests.py [--manifest FILE] [--vectors DIR] [--discrepancies DIR]
       (defaults: this repository's locations, filled by tools/record_tests/run.sh)
"""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import re
import struct
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'record_tests'))
import gen_wrappers  # noqa: E402  (operand classification shared with the recorder)

HEX = re.compile(r'0x(?:0|[1-9a-f][0-9a-f]*)\Z')
STRUCT_KEYS = {
    'S_RAYS': ['origin', 'direction', 'inverse', 'extent', 'flags', 'node_type'],
    'S_BVHCTL': ['grow', 'sort', 'sort_enabled', 'barycentrics', 'pointer_flags'],
    'S_GRAD': ['dx', 'dy', 'rounding', 'unbounded'],
    'S_LODCTL': ['extents', 'dimensions', 'max_anisotropy', 'bias', 'min_lod', 'max_lod',
                 'resident_min_lod', 'first_level', 'last_level', 'mip_filter', 'perf_mip',
                 'perf_mod'],
}
OUTPUT = ('K_VOUT', 'K_SOUT', 'K_STATUS')


def hexv(s, bits, what):
    assert isinstance(s, str) and HEX.match(s), (what, s)
    v = int(s, 16)
    assert v < 1 << bits, (what, s, bits)
    return v


def load_entries():
    db = os.path.join(ROOT, 'inventory', 'db')
    modes, ops = {}, {}
    for line in open(os.path.join(db, 'entry_modes.jsonl')):
        r = json.loads(line)
        modes.setdefault(r['entry'], {})[r['mode']] = r
    for line in open(os.path.join(db, 'entry_points.jsonl')):
        r = json.loads(line)
        if r['category'] == 'arithmetic':
            desc, _, _, _ = gen_wrappers.describe(r, modes[r['entry']])
            ops[r['entry']] = (r['wave'], r['family'], desc)
    return ops


ENTRIES = None


def check_value(v, kind, shape, size, lanes, what):
    """Validate one pointer operand value; return its extent (None for null)."""
    if v is None:
        return None
    if kind in ('K_VIN', 'K_VOUT'):
        assert isinstance(v, list), what
        for reg in v:
            assert isinstance(reg, list) and len(reg) == lanes, (what, len(reg))
            for w in reg:
                hexv(w, 32, what)
        return len(v)
    if shape == 'S_SCALAR':
        hexv(v, 8 * size, what)
        return 1
    if shape in ('S_ARRAY', 'S_U32ARR', 'S_NODES'):
        assert isinstance(v, list), what
        for w in v:
            hexv(w, 8 * size if shape == 'S_ARRAY' else 32, what)
        return len(v)
    keys = STRUCT_KEYS[shape]
    items = v if shape in ('S_RAYS', 'S_GRAD') else [v]
    assert isinstance(items, list), what
    for it in items:
        assert isinstance(it, dict) and list(it) == keys, (what, it)
        for k, x in it.items():
            for w in x if isinstance(x, list) else [x]:
                hexv(w, 64, what)
    return len(items)


def check_record(r):
    """Assert that r is a well-formed format v1 record of its entry; return its mode."""
    entry = r.get('entry')
    assert entry in ENTRIES, entry
    wave, _family, desc = ENTRIES[entry]
    kinds = {n: k for n, k, *_ in desc}
    keys = ['v', 'entry', 'flags']
    keys += ['instruction_flags'] if 'K_IFLAGS' in kinds.values() else []
    keys += ['exec'] if 'K_EXEC' in kinds.values() else []
    keys += ['in', 'out', 'src']
    assert list(r) == keys, (entry, list(r))
    assert r['v'] == 1
    flags = hexv(r['flags'], 64, 'flags')
    assert flags & 0xf == 0, ('reference flags carry a CPU level', entry, r['flags'])
    mode = flags >> 16 & 7
    status_mode = mode in (3, 7)
    lanes = wave or 0
    inp, out, src = r['in'], r['out'], r['src']
    want_in, want_out, ext = [], [], {}
    for name, kind, shape, size, _bound, _e0 in desc:
        if kind == 'K_EXEC':
            hexv(r['exec'], 8 * size, 'exec')
        elif kind == 'K_IFLAGS':
            hexv(r['instruction_flags'], 64, 'instruction_flags')
        elif kind in ('K_CTRL', 'K_SIN'):
            want_in.append(name)
            hexv(inp[name], 8 * size, name)
        else:
            if kind == 'K_STATUS' and not status_mode:
                assert name not in inp, (entry, name, 'status outside modes 3/7')
                continue
            want_in.append(name)
            n = check_value(inp[name], kind, shape, size, lanes, f'{entry}.in.{name}')
            if n is not None:
                if shape == 'S_NODES':
                    stride = int(inp['node_stride'], 16)
                    n = n * 4 // stride if stride >= 4 and stride % 4 == 0 else n
                ext[name] = n
            if kind in OUTPUT:
                want_out.append(name)
    assert list(inp) == want_in, (entry, list(inp), want_in)
    rc = out['rc']
    assert rc in (0, 1, 2, 3), (entry, rc)
    if rc == 0:
        assert list(out) == ['rc'] + want_out, (entry, list(out), want_out)
        for name in want_out:
            kind, shape, size = next((k, s, z) for n, k, s, z, *_ in desc if n == name)
            n = check_value(out[name], kind, shape, size, lanes, f'{entry}.out.{name}')
            m = check_value(inp[name], kind, shape, size, lanes, f'{entry}.in.{name}')
            assert n == m, (entry, name, n, m)
    else:
        assert list(out) == ['rc'], (entry, list(out))
    assert set(src) <= {'test', 'cpu_level_in_test', 'baseline_matches_test', 'extents',
                        'aliased'}, (entry, list(src))
    assert isinstance(src['test'], str) and ':' in src['test'], src
    assert src['cpu_level_in_test'] in range(16), src
    assert isinstance(src['baseline_matches_test'], bool), src
    assert src['extents'] == ext, (entry, src['extents'], ext)
    for pair in src.get('aliased', []):
        assert len(pair) == 2 and all(p in kinds for p in pair), (entry, pair)
    return mode


# ---- hand checks ---------------------------------------------------------------------------

def active(r):
    return bin(int(r['exec'], 16)).count('1')


def finite32(x):
    return x & 0x7f800000 != 0x7f800000


# First record (file order) of each kind with enough active and inactive lanes to be telling.
def is_bitop3_case(r):
    if r['entry'] != 'rj_arith_v_bitop3_b32_w32' or r['out']['rc'] != 0:
        return False
    table = int(r['instruction_flags'], 16)
    return table >> 32 == 0 and table & 0xff not in (0, 0xff) and 4 <= active(r) <= 28 and \
        all(r['in'][k] is not None for k in 'dabc')


def is_fmac_case(r):
    if r['entry'] != 'rj_arith_v_fmac_f32_w32' or r['flags'] != '0x20000' or r['out']['rc'] != 0:
        return False
    if r['instruction_flags'] != '0x0' or not 8 <= active(r) < 32:
        return False
    exec_ = int(r['exec'], 16)
    words = [[int(w, 16) for w in r['in'][k][0]] for k in 'abd']
    finite = [l for l in range(32) if exec_ >> l & 1 and all(finite32(w[l]) for w in words)]
    return len(finite) >= 8


def is_cmp_status_case(r):
    # Mode 3 without input flushing; IEEE_MODE (bit 22) and output flushing (bit 21) do not
    # affect predicate results (rj_arith_compare.h). Partial EXEC, no modifiers.
    if r['entry'] != 'rj_arith_v_cmp_eq_f32_w64_gfx12' or r['flags'] not in ('0x30000', '0x630000'):
        return False
    return r['out']['rc'] == 0 and r['instruction_flags'] == '0x0' and 8 <= active(r) < 64 and \
        r['out']['d'] != '0x0' and r['in']['excp_flag_user'] != r['out']['excp_flag_user']


CASES = {'bitop3': is_bitop3_case, 'fmac': is_fmac_case, 'cmp_status': is_cmp_status_case}


def check_bitop3(r):
    """rj_arith_integer.h: bit i of D is table[(a_i << 2) | (b_i << 1) | c_i], table =
    instruction_flags[7:0]; inactive lanes keep the old D."""
    table = int(r['instruction_flags'], 16) & 0xff
    exec_ = int(r['exec'], 16)
    words = {k: [int(w, 16) for w in r['in'][k][0]] for k in 'dabc'}
    got = [int(w, 16) for w in r['out']['d'][0]]
    for lane in range(32):
        if not exec_ >> lane & 1:
            assert got[lane] == words['d'][lane], ('inactive lane changed', lane)
            continue
        a, b, c = words['a'][lane], words['b'][lane], words['c'][lane]
        want = 0
        for bit in range(32):
            k = (a >> bit & 1) << 2 | (b >> bit & 1) << 1 | (c >> bit & 1)
            want |= (table >> k & 1) << bit
        assert got[lane] == want, (lane, hex(got[lane]), hex(want))


def f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def round_f32(x):
    """Round an exact rational to binary32, nearest even; returns the bit pattern."""
    if x == 0:
        return 0
    sign = 0x80000000 if x < 0 else 0
    x = abs(x)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Fraction(2) ** e > x:
        e -= 1
    e = max(e, -126)                     # subnormals share the minimum exponent
    q = x / Fraction(2) ** (e - 23)      # significand scaled to an integer grid
    n, rem = divmod(q.numerator, q.denominator)
    if 2 * rem > q.denominator or (2 * rem == q.denominator and n & 1):
        n += 1
    if n == 1 << 24:
        n, e = n >> 1, e + 1
    if e > 127:
        return sign | 0x7f800000
    if n < 1 << 23:
        return sign | n                  # subnormal
    return sign | (e + 127) << 23 | (n - (1 << 23))


def fma_f32(a, b, c):
    """IEEE 754 fusedMultiplyAdd on binary32 bit patterns, nearest even; NaN results as None."""
    fa, fb, fc = f32(a), f32(b), f32(c)
    if any(math.isnan(v) for v in (fa, fb, fc)):
        return None
    if math.isinf(fa) or math.isinf(fb):
        if fa == 0 or fb == 0:
            return None
        p = math.copysign(math.inf, fa) * math.copysign(1, fb)
        if math.isinf(fc) and fc != p:
            return None
        return 0xff800000 if p < 0 else 0x7f800000
    if math.isinf(fc):
        return c
    exact = Fraction(fa) * Fraction(fb) + Fraction(fc)
    if exact == 0:
        prod_neg = (a ^ b) >> 31 & 1
        if fa * fb == 0 and fc == 0:     # exact zero terms: -0 only if both are -0
            return 0x80000000 if prod_neg and c >> 31 else 0
        return 0                          # cancellation: +0 in nearest-even
    return round_f32(exact)


def check_fmac(r):
    """rj_arith_fp.h: FMAC computes D = A * B + D with one rounding (strict, IEEE denormals);
    D is a tied accumulator, so `in` carries the old D; inactive lanes keep it."""
    exec_ = int(r['exec'], 16)
    a, b = ([int(w, 16) for w in r['in'][k][0]] for k in 'ab')
    old = [int(w, 16) for w in r['in']['d'][0]]
    got = [int(w, 16) for w in r['out']['d'][0]]
    checked = 0
    for lane in range(32):
        if not exec_ >> lane & 1:
            assert got[lane] == old[lane], ('inactive lane changed', lane)
            continue
        want = fma_f32(a[lane], b[lane], old[lane])
        if want is None:
            assert math.isnan(f32(got[lane])), (lane, hex(got[lane]))
        else:
            assert got[lane] == want, (lane, hex(a[lane]), hex(b[lane]), hex(old[lane]),
                                       hex(got[lane]), hex(want))
        checked += 1
    assert checked >= 8 and any(got[l] != old[l] for l in range(32) if exec_ >> l & 1)


def check_cmp_status(r):
    """rj_arith_compare.h: D bit l is A == B for active lanes (signed zeros equal, NaN false),
    inactive bits are zero; RDNA4 exact reporting ORs INVALID (bit 0) for a signaling NaN
    operand without CLAMP and INPUT_DENORM (bit 1) for finite pairs holding a subnormal."""
    exec_ = int(r['exec'], 16)
    a, b = ([int(w, 16) for w in r['in'][k][0]] for k in 'ab')
    mask, status = 0, int(r['in']['excp_flag_user'], 16)

    def nan(x):
        return x & 0x7f800000 == 0x7f800000 and x & 0x7fffff

    def snan(x):
        return nan(x) and not x & 0x400000

    def finite(x):
        return x & 0x7f800000 != 0x7f800000

    def sub(x):
        return x & 0x7f800000 == 0 and x & 0x7fffff

    for lane in range(64):
        if not exec_ >> lane & 1:
            continue
        x, y = a[lane], b[lane]
        if not nan(x) and not nan(y) and (x == y or (x | y) & 0x7fffffff == 0):
            mask |= 1 << lane
        if snan(x) or snan(y):
            status |= 1
        if finite(x) and finite(y) and (sub(x) or sub(y)):
            status |= 2
    assert int(r['out']['d'], 16) == mask, (r['out']['d'], hex(mask))
    assert int(r['out']['excp_flag_user'], 16) == status, (r['out']['excp_flag_user'], hex(status))
    assert len(r['in']['a'][0]) == 64


# ---- driver --------------------------------------------------------------------------------

def identity(r):
    """Digest of what identifies a record: (entry, flags, instruction_flags, exec, in)."""
    key = [r['entry'], r['flags'], r.get('instruction_flags'), r.get('exec'), r['in']]
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).digest()


def scan(path):
    """Validate one vector file; return (sha256, records, records per entry and mode, cases,
    mismatches by mode, identity digests)."""
    global ENTRIES
    if ENTRIES is None:
        ENTRIES = load_entries()
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    n, entries, cases, mismatch, ids = 0, {}, {}, [0] * 8, []
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            mode = check_record(r)
            n += 1
            entries.setdefault(r['entry'], [0] * 8)[mode] += 1
            ids.append(identity(r))
            if r['src']['test'].endswith(':BvhIntersection.NaNVertices'):
                # bvh_test.cpp: `uint32_t node[16]`, node_stride sizeof(node), fetch_mask 1.
                assert r['src']['extents']['nodes'] == 1 and len(r['in']['nodes']) == 16, r['src']
            assert ENTRIES[r['entry']][1] + '.jsonl.gz' == os.path.basename(path), r['entry']
            if not r['src']['baseline_matches_test']:
                mismatch[mode] += 1
            for name, pred in CASES.items():
                if name not in cases and pred(r):
                    cases[name] = r
    return h.hexdigest(), n, entries, cases, mismatch, ids


def main():
    global ENTRIES
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=os.path.join(ROOT, 'inventory',
                                                       'upstream_vectors.manifest.json'))
    ap.add_argument('--vectors', default=os.path.join(ROOT, 'vectors', 'upstream'))
    ap.add_argument('--discrepancies', default=os.path.join(ROOT, 'inventory', 'db',
                                                            'discrepancies'))
    args = ap.parse_args()
    man = json.load(open(args.manifest))
    vec = args.vectors
    files = sorted(man['files'])
    assert files and sorted(f for f in os.listdir(vec) if f.endswith('.jsonl.gz')) == files
    with multiprocessing.Pool(min(len(files), os.cpu_count() or 1)) as pool:
        results = dict(zip(files, pool.map(scan, [os.path.join(vec, f) for f in files])))
    ENTRIES = load_entries()

    # Manifest: hashes, counts, totals; records unique across files.
    recorded, cases, mismatch, ids = {}, {}, [0] * 8, set()
    for f, (sha, n, entries, c, mm, digests) in results.items():
        assert man['files'][f]['sha256'] == sha, f
        assert man['files'][f]['records'] == n, (f, n)
        assert man['files'][f]['bytes'] == os.path.getsize(os.path.join(vec, f)), f
        assert not set(entries) & set(recorded)  # an entry lives in one family file
        recorded.update(entries)
        for k, r in c.items():
            cases.setdefault(k, r)
        mismatch = [x + y for x, y in zip(mismatch, mm)]
        ids.update(digests)
        assert len(ids) == sum(results[g][1] for g in files if g <= f), ('duplicate records', f)
    assert man['records_by_entry'] == {
        e: {'total': sum(v), 'by_mode': {str(m): v[m] for m in range(8)}}
        for e, v in sorted(recorded.items())}
    t = man['totals']
    assert t['records'] == sum(v['records'] for v in man['files'].values())
    assert t['bytes_gz'] == sum(v['bytes'] for v in man['files'].values())
    assert t['binaries'] == 224 and not t['binaries_without_stats'], t
    # Survey (SPEC section 2): 14.7M outermost calls of 4,032 of the 4,064 entry points.
    assert t['calls_seen'] == 14703284, t['calls_seen']
    assert t['calls_seen'] == (t['records'] + t['dropped_duplicate'] + t['dropped_by_cap'] +
                               sum(t['not_recorded'].values())), t
    e = man['entries']
    assert e['arithmetic'] == len(ENTRIES) == 4064
    assert e['exercised'] + len(e['not_exercised']) == e['arithmetic'], e
    assert e['exercised'] == 4032 and len(e['not_exercised']) == 32, e
    assert set(e['not_exercised']) <= set(ENTRIES) and not set(e['not_exercised']) & set(recorded)
    assert e['recorded'] == len(recorded) and not e['exercised_not_recorded'], e
    b = man['baseline_matches_test_false']
    assert b['records_by_mode'] == {str(m): mismatch[m] for m in range(8)}, b['records_by_mode']
    assert sum(b['calls_by_mode'].values()) == sum(b['calls_by_category'].values())
    assert sum(b['calls_by_mode_and_category'].values()) == sum(b['calls_by_mode'].values())
    rows = [json.loads(l) for l in open(os.path.join(args.discrepancies, 'V1.jsonl'))]
    assert len(rows) == b['discrepancy_rows'], (len(rows), b['discrepancy_rows'])
    nf = b['nan_freedom_calls_by_mode']
    assert nf == {str(m): b['calls_by_mode_and_category'].get(f'{m}/nan_freedom', 0)
                  for m in range(8)}, nf
    assert nf['2'] == nf['3'] == 0 and not any('/nan_freedom/' in r['subject'] for r in rows), nf
    # Every nan_freedom call has a NaN-only difference, so it is counted in nan_only_calls_by_entry.
    nan_only = man['nan_only_calls_by_entry']
    assert set(nan_only) <= set(ENTRIES) and all(n > 0 for v in nan_only.values() for n in v.values())
    assert all(sum(v.get(str(m), 0) for v in nan_only.values()) >= nf[str(m)] for m in range(8))
    assert all(r['method'] == 'V1' and r['explanation'] and r['count'] > 0 and r['example']
               for r in rows), [r['subject'] for r in rows if not r['explanation']]
    g = man['gtest']
    assert g['identical'] and g['tests'] == g['plain_passed'] == g['recorded_passed'] > 0, g

    # Hand-checked records.
    assert set(cases) == set(CASES), sorted(cases)
    check_bitop3(cases['bitop3'])
    check_fmac(cases['fmac'])
    check_cmp_status(cases['cmp_status'])
    print('test_record_tests: ok')


if __name__ == '__main__':
    main()
