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

Initial snapshot extents come from M8 (entry_modes.jsonl), maximized over modes:
  VGPR input          read_extent (VGPRs)
  VGPR output         max(write_extent VGPRs, output_read_extent)
  pointer output      max(write_extent, output_read_extent) elements; an output whose extent
                      exceeds 1 is a per-lane or register-file array, otherwise a scalar
  pointer input       read_extent_elems (pointee elements; BVH nodes in records)
  status              1 element
The recorder grows them per call when the baseline re-execution touches a guard page.
`d_count`/`a_count` values bound the extents of `d`/`a` (register files).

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


def mode7_class(matches):
    """How Compatibility resolves for an entry, from the M8 output comparison."""
    s = set(matches)
    if s & {2, 3}:
        return 'R7_EXACT'
    if s == {1}:
        return 'R7_BEST_EFFORT'
    if 0 in s:
        return 'R7_LOOSE'
    return 'R7_DEDICATED'


def describe(rec, modes, probe):
    """Operand descriptors (name, kind, shape, size, bound, e0) in parameter order without
    flags, the C prototype, the control-word and node_stride operand indexes, and the mode-7
    resolution class."""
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
    return out, proto, ctrl_index, stride, mode7_class(probe['mode7_matches'])


def main():
    db, out_dir = sys.argv[1], sys.argv[2]
    recs = [json.loads(l) for l in open(os.path.join(db, 'entry_points.jsonl'))]
    recs = [r for r in recs if r['category'] == 'arithmetic']
    modes = {}
    for l in open(os.path.join(db, 'entry_modes.jsonl')):
        r = json.loads(l)
        modes.setdefault(r['entry'], {})[r['mode']] = r
    probe = {}
    for l in open(os.path.join(db, 'entry_probe.jsonl')):
        r = json.loads(l)
        probe[r['entry']] = r
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        '// SPDX-License-Identifier: MIT',
        '// Generated by tools/record_tests/gen_wrappers.py; do not edit.',
        '#include "rj_arith/rj_arith.h"',
        '#include "recorder.h"',
        '',
        '#include <type_traits>',
        '',
    ]
    table = []
    for i, r in enumerate(recs):
        e = r['entry']
        ops, proto, ctrl, stride, r7 = describe(r, modes[e], probe[e])
        decl = ', '.join(f'{t} {n}' for t, n in proto)
        types = ', '.join(t for t, _ in proto)
        lines.append(f'extern "C" int __real_{e}({types});')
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
        lines.append(f'static int call_{i}(const rec::Args &A) {{ return __real_{e}({", ".join(call)}); }}')
        lines.append(f'extern "C" int __wrap_{e}({decl}) {{')
        lines.append(f'  rec::Args rec_args{{}}; rec_args.flags = {proto[0][1]};')
        lines.append('  ' + ' '.join(fill))
        lines.append(f'  return rec::record({i}, rec_args);')
        lines.append('}')
        lines.append(f'static_assert(std::is_same_v<decltype(&{e}), decltype(&__wrap_{e})>);')
        desc = ', '.join(f'{{"{n}", rec::{k}, rec::{s}, {z}, {b}, {e0}}}' for n, k, s, z, b, e0 in ops)
        table.append(f'    {{"{e}", "{r["family"]}", call_{i}, {r["wave"] or 0}, {len(ops)}, {ctrl}, '
                     f'{stride}, rec::{r7}, {{{desc}}}}},')
    lines += ['', 'namespace rec {', 'const Entry ENTRIES[] = {'] + table + [
        '};', 'const int NENTRY = int(sizeof ENTRIES / sizeof ENTRIES[0]);', '} // namespace rec']
    with open(os.path.join(out_dir, 'wrappers.cpp'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(out_dir, 'wrap.rsp'), 'w') as f:
        f.write(''.join(f'-Wl,--wrap={r["entry"]}\n' for r in recs))
    print(f'{len(recs)} wrappers -> {out_dir}')


if __name__ == '__main__':
    main()
