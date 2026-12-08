#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""V1: generate typed `ld --wrap` wrappers that record upstream test calls as vectors.

Writes, for every arithmetic entry point of entry_points.jsonl:
  OUT_DIR/wrappers.cpp   `__wrap_rj_arith_X` with the real prototype (checked against
                         rj_arith.h by static_assert), a call adapter that invokes
                         `__real_rj_arith_X` from a generic argument record, and the operand
                         descriptor table read by tools/record_tests/recorder.cpp
  OUT_DIR/wrap.rsp       one `-Wl,--wrap=rj_arith_X` per entry point

Operand classification is tools/gen_probe.py's (M8 harness): VGPR pointer arrays, pointer
outputs (scalars or per-lane arrays), status pointers (including CDNA fp_status/state), const
pointer inputs (uint32 arrays, BVH nodes/rays/controls, image gradients/LOD controls), values,
and the control word (`instruction_flags`, or a uint64 `controls`/`mode` value).

Initial snapshot extents (a hint) come from M8 (entry_modes.jsonl), maximized over modes:
  VGPR input          read_extent (VGPRs)
  VGPR output         max(write_extent VGPRs, output_read_extent)
  pointer output      max(write_extent, output_read_extent) elements; an output whose extent
                      exceeds 1 is a per-lane or register-file array, otherwise a scalar
  pointer input       read_extent_elems (pointee elements; BVH nodes in records)
  status              1 element
The recorder grows them per call when the baseline re-execution touches a guard page, then
shrinks multi-element operands to the accessed prefix (single pointees keep one element).
The M8 maxima also decide the shape: a pointer output whose extent exceeds 1 is an array.
`d_count`/`a_count` values bound the extents of `d`/`a` (register files).

NaN freedom (docs/SPEC.md section 3) comes from semantic_mapping.jsonl: every output operand
gets the NanFormat of its nan_layout (NF_EXACT for int, fp6, fp4 and unknown), and each entry the
mode masks nan_loose (modes whose nan_freedom is loose, except mode 1) and nan_percall (per-call
modes, and mode 1 when loose: SPEC 3 frees a mode-1 call only when strict rejects it, which the
recorder checks per call). Run tools/build_mapping.py first.

tools/gen_vectors.py reuses the descriptor table through entry_table(direct=True): adapters that
call each entry directly, for the oracle vector generator.

Usage: gen_wrappers.py DB_DIR OUT_DIR
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import gen_probe  # noqa: E402  (M8 classification of parameters)

PIN_SHAPE = {'U32ARR': 'S_U32ARR', 'NODES': 'S_NODES', 'RAYS': 'S_RAYS', 'BVHCTL': 'S_BVHCTL',
             'GRAD': 'S_GRAD', 'LODCTL': 'S_LODCTL'}
VALUE_SIZE = {'uint16_t': 2, 'uint32_t': 4, 'uint64_t': 8}


def extent(modes, key, name, index=None):
    best = 0
    for r in modes.values():
        v = (r.get(key) or {}).get(name)
        if v is None:
            continue
        if isinstance(v, list):
            v = v[index or 0]
        best = max(best, v)
    return best


def describe(rec, modes):
    """Operand descriptors (name, kind, shape, size, bound, e0) in parameter order without
    flags, the C prototype, and the control-word and node_stride operand indexes."""
    args, ops, _ctrl = gen_probe.adapt(rec)
    ops = iter(ops)
    params = rec['params']
    names = [n for _, n, _ in params]
    out, proto = [], []
    for (t, name, role), arg in zip(params, args):
        t = gen_probe.ctype(t)
        proto.append((t, name))
        if arg == 'flags':
            continue
        if arg in ('EXEC32', 'EXEC64'):
            out.append((name, 'K_EXEC', 'S_RAW', VALUE_SIZE[t], -1, 0))
            continue
        if arg == 'ctrl':
            kind = 'K_IFLAGS' if role == 'instruction_flags' else 'K_CTRL'
            out.append((name, kind, 'S_RAW', 8, -1, 0))
            continue
        oname, kind, shape, size, _slot = next(ops)
        assert oname == name, (rec['entry'], oname, name)
        bound = -1
        if name in ('d', 'a') and f'{name}_count' in names:
            bound = names.index(f'{name}_count') - 1  # operand index (flags is not an operand)
        if kind == 'K_SIN':
            out.append((name, 'K_SIN', 'S_RAW', size, -1, 0))
        elif kind == 'K_VIN':
            out.append((name, kind, 'S_RAW', 0, bound, extent(modes, 'read_extent', name)))
        elif kind == 'K_VOUT':
            e0 = max(extent(modes, 'write_extent', name, 0),
                     extent(modes, 'output_read_extent', name))
            out.append((name, kind, 'S_RAW', 0, bound, e0))
        elif kind == 'K_SOUT':
            e0 = max(extent(modes, 'write_extent', name), extent(modes, 'output_read_extent', name))
            shape = 'S_ARRAY' if e0 > 1 or bound >= 0 else 'S_SCALAR'
            out.append((name, kind, shape, size, bound, max(e0, 1)))
        elif kind == 'K_STATUS':
            out.append((name, kind, 'S_SCALAR', size, -1, 1))
        elif kind == 'K_PIN':
            e0 = extent(modes, 'read_extent_elems', name)
            if shape in ('BVHCTL', 'LODCTL'):
                e0 = 1
            out.append((name, kind, PIN_SHAPE[shape], 4 if shape == 'U32ARR' else 0, bound, e0))
        else:
            raise AssertionError((rec['entry'], name, kind))
    stride = names.index('node_stride') - 1 if 'node_stride' in names else -1
    ctrl_index = next((i for i, o in enumerate(out) if o[1] in ('K_IFLAGS', 'K_CTRL')), -1)
    assert len(out) <= 16, rec['entry']
    return out, proto, ctrl_index, stride


NAN_CODE = {'f16': 'NF_F16', 'bf16': 'NF_BF16', 'f32': 'NF_F32', 'f64': 'NF_F64',
            'fp8_e4m3': 'NF_FP8', 'bf8_e5m2': 'NF_BF8', 'fp8_e4m3_fnuz': 'NF_FP8_FNUZ',
            'bf8_e5m2_fnuz': 'NF_BF8_FNUZ'}


def nan_masks(rec):
    """(nan_loose, nan_percall) mode masks of a semantic_mapping record."""
    loose = percall = 0
    for m, mm in rec['modes'].items():
        f = mm.get('nan_freedom', 'none')
        if f == 'loose' and m != '1':
            loose |= 1 << int(m)
        elif f in ('loose', 'per-call'):
            percall |= 1 << int(m)
    return loose, percall


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def load_db(db, read=read_jsonl):
    """(arithmetic entry_points records, semantic_mapping by entry, entry_modes by entry and
    mode) from DB_DIR; read(path) gives the records of a JSON-lines file."""
    recs = [r for r in read(os.path.join(db, 'entry_points.jsonl'))
            if r['category'] == 'arithmetic']
    mapping = {}
    for r in read(os.path.join(db, 'semantic_mapping.jsonl')):
        mapping[r['entry']] = r
    modes = {}
    for r in read(os.path.join(db, 'entry_modes.jsonl')):
        modes.setdefault(r['entry'], {})[r['mode']] = r
    return recs, mapping, modes


def entry_table(recs, mapping, modes, direct=False):
    """C++ lines of one call adapter per entry of recs and the rec::ENTRIES descriptor table.

    The recorder (direct=False) gets `__wrap_<entry>` definitions recording each call and
    adapters calling `__real_<entry>`; the oracle vector generator (direct=True,
    tools/gen_vectors.py) gets adapters calling the entry itself."""
    lines, table = [], []
    for i, r in enumerate(recs):
        e = r['entry']
        ops, proto, ctrl, stride = describe(r, modes[e])
        decl = ', '.join(f'{t} {n}' for t, n in proto)
        types = ', '.join(t for t, _ in proto)
        call = ['A.flags']
        fill = []
        for k, (name, kind, *_rest) in enumerate(ops):
            t = proto[k + 1][0]
            if kind in ('K_EXEC', 'K_IFLAGS', 'K_CTRL', 'K_SIN'):
                call.append(f'({t})A.val[{k}]')
                fill.append(f'rec_args.val[{k}] = {name};')
            else:
                call.append(f'({t})A.ptr[{k}]')
                fill.append(f'rec_args.ptr[{k}] = (const void *){name};')
        if direct:
            lines.append(f'static int call_{i}(const rec::Args &A) {{ return {e}({", ".join(call)}); }}')
        else:
            lines.append(f'extern "C" int __real_{e}({types});')
            lines.append(f'static int call_{i}(const rec::Args &A) {{ return __real_{e}({", ".join(call)}); }}')
            lines.append(f'extern "C" int __wrap_{e}({decl}) {{')
            lines.append(f'  rec::Args rec_args{{}}; rec_args.flags = {proto[0][1]};')
            lines.append('  ' + ' '.join(fill))
            lines.append(f'  return rec::record({i}, rec_args);')
            lines.append('}')
            lines.append(f'static_assert(std::is_same_v<decltype(&{e}), decltype(&__wrap_{e})>);')
        m = mapping[e]
        fmt = {o['name']: NAN_CODE.get(o['nan_layout']['format'], 'NF_EXACT')
               for o in m['operands']['outputs']}
        loose, percall = nan_masks(m)
        desc = ', '.join(f'{{"{n}", rec::{k}, rec::{s}, {z}, {b}, {e0}, '
                         f'rec::{fmt.get(n, "NF_EXACT") if k in ("K_VOUT", "K_SOUT") else "NF_EXACT"}}}'
                         for n, k, s, z, b, e0 in ops)
        table.append(f'    {{"{e}", "{r["family"]}", call_{i}, {r["wave"] or 0}, {len(ops)}, {ctrl}, '
                     f'{stride}, {loose:#x}, {percall:#x}, {{{desc}}}}},')
    return lines + ['', 'namespace rec {', 'const Entry ENTRIES[] = {'] + table + [
        '};', 'const int NENTRY = int(sizeof ENTRIES / sizeof ENTRIES[0]);', '} // namespace rec']


def main():
    db, out_dir = sys.argv[1], sys.argv[2]
    recs, mapping, modes = load_db(db)
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        '// SPDX-License-Identifier: MIT',
        '// Generated by tools/record_tests/gen_wrappers.py; do not edit.',
        '#include "rj_arith/rj_arith.h"',
        '#include "recorder.h"',
        '',
        '#include <type_traits>',
        '',
    ] + entry_table(recs, mapping, modes)
    with open(os.path.join(out_dir, 'wrappers.cpp'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(out_dir, 'wrap.rsp'), 'w') as f:
        f.write(''.join(f'-Wl,--wrap={r["entry"]}\n' for r in recs))
    print(f'{len(recs)} wrappers -> {out_dir}')


if __name__ == '__main__':
    main()
