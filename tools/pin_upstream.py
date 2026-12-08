#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write inventory/upstream.lock.json: everything the reference model R(e, m) depends on.

Usage: pin_upstream.py UPSTREAM_DIR BUILD_DIR REPO_DIR
  UPSTREAM_DIR contains rocm-systems/ and rocjitsu-test-corpus/.
"""
import ctypes
import ctypes.util
import hashlib
import json
import os
import platform
import shlex
import struct
import subprocess
import sys


def sh(*cmd, cwd=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else 'unknown'


def first_line(*cmd):
    out = sh(*cmd)
    return out.splitlines()[0] if out and out != 'unknown' else 'unknown'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_info(path):
    return {
        'url': sh('git', 'remote', 'get-url', 'origin', cwd=path),
        'commit': sh('git', 'rev-parse', 'HEAD', cwd=path),
        'commit_date': sh('git', 'log', '-1', '--format=%cI', cwd=path),
        'branch': sh('git', 'rev-parse', '--abbrev-ref', 'HEAD', cwd=path),
        'sparse_paths': sh('git', 'sparse-checkout', 'list', cwd=path).splitlines(),
        'dirty': sh('git', 'status', '--porcelain', cwd=path) not in ('', 'unknown'),
    }


def cmake_cache(build, keys):
    out = {}
    for line in open(os.path.join(build, 'CMakeCache.txt')):
        if ':' in line and '=' in line and not line.startswith(('//', '#')):
            k, v = line.rstrip('\n').split('=', 1)
            name = k.split(':')[0]
            if name in keys:
                out[name] = v
    return out


def arith_flag_sets(build):
    """Distinct compile-flag sets of rj-arith translation units, baseline vs SIMD."""
    sets = {}
    for e in json.load(open(os.path.join(build, 'compile_commands.json'))):
        f = e['file']
        if '/lib/arith/src/' not in f:
            continue
        args = shlex.split(e['command']) if 'command' in e else e['arguments']
        flags = sorted({a for a in args[1:] if a.startswith(('-f', '-m', '-O', '-std', '-D'))})
        kind = 'simd' if '/x86_64/' in f else 'baseline'
        sets.setdefault(kind, {}).setdefault(' '.join(flags), 0)
        sets[kind][' '.join(flags)] += 1
    return sets


FMA3_PROBE = {'fmaf(1, qNaN 0x7fc00009, sNaN 0x7f800005)': '0x7fc00009',
              'fma(0, inf, qNaN 0x7ff8000000000009)': '0x7ff8000000000009'}


def fma_probe():
    """glibc's fmaf/fma, as the dynamic linker resolves them (dlsym runs the ifunc), on NaN
    operands that tell its implementations apart; the same probe as oracle/host_ieee/gen.c. The
    fma3 path returns the first NaN quieted and a NaN addend for 0 * inf + qNaN; the software path
    returns sNaN 5 quieted (0x7fc00005) and the default NaN (0xfff8000000000000)."""
    libm = ctypes.CDLL(ctypes.util.find_library('m'))
    fmaf, fma = libm.fmaf, libm.fma
    fmaf.argtypes, fmaf.restype = [ctypes.c_float] * 3, ctypes.c_float
    fma.argtypes, fma.restype = [ctypes.c_double] * 3, ctypes.c_double
    f32 = lambda bits: ctypes.c_float.from_buffer_copy(struct.pack('<I', bits))
    f64 = lambda bits: ctypes.c_double.from_buffer_copy(struct.pack('<Q', bits))
    bits64 = lambda v: struct.unpack('<Q', struct.pack('<d', v))[0]
    # ctypes widens the float result to a Python float (double) exactly; narrow its bits back.
    v = fmaf(f32(0x3f800000), f32(0x7fc00009), f32(0x7f800005))
    r = bits64(v)
    if (r >> 52) & 0x7ff == 0x7ff:
        r32 = (r >> 32) & 0x80000000 | 0x7f800000 | (r >> 29) & 0x7fffff
    else:
        r32 = struct.unpack('<I', struct.pack('<f', v))[0]
    r64 = bits64(fma(f64(0), f64(0x7ff0000000000000), f64(0x7ff8000000000009)))
    return dict(zip(FMA3_PROBE, (f'{r32:#010x}', f'{r64:#018x}')))


def libm_dispatch():
    """What selects libm's fmaf/fma implementation at run time, and the one selected. glibc 2.35
    takes the fma3 path (__fmaf_fma3/__fma_fma3) when FMA is usable, decided from the CPU fma bit
    alone (no AVX2 check), else FMA4, else SSE2 software; the behavioural probe decides."""
    flags = set()
    with open('/proc/cpuinfo') as f:
        for line in f:
            if line.startswith('flags'):
                flags = set(line.split(':', 1)[1].split())
                break
    probe = fma_probe()
    fma3 = probe == FMA3_PROBE
    if not fma3:
        print(f'pin_upstream: glibc is not on its fma3 fmaf/fma path: {probe}', file=sys.stderr)
    return {
        'glibc': os.confstr('CS_GNU_LIBC_VERSION'),
        'cpu_flags': {name: name in flags for name in ('fma', 'fma4')},
        'glibc_tunables': os.environ.get('GLIBC_TUNABLES'),
        'probe': probe,
        'selected': '__fmaf_fma3/__fma_fma3 (fma3 path)' if fma3 else 'not the fma3 path',
        'requirement': 'glibc on its fma3 fmaf/fma path (FMA usable; glibc 2.35 tests the CPU '
                       'fma bit alone), as the probe shows (docs/SPEC.md section 3)',
    }


def main():
    up, build, repo = (os.path.abspath(p) for p in sys.argv[1:4])
    rs = os.path.join(up, 'rocm-systems')
    isa_dir = os.path.join(rs, 'shared/machine-readable-isa')
    cache = cmake_cache(build, {'CMAKE_BUILD_TYPE', 'CMAKE_CXX_COMPILER', 'CMAKE_C_COMPILER',
                                'CMAKE_CXX_FLAGS', 'CMAKE_CXX_FLAGS_RELEASE', 'CMAKE_MAKE_PROGRAM',
                                'BUILD_TESTING', 'CMAKE_COMMAND'})
    cxx = cache.get('CMAKE_CXX_COMPILER', 'c++')
    lock = {
        'rocm_systems': git_info(rs),
        'rocjitsu_test_corpus': git_info(os.path.join(up, 'rocjitsu-test-corpus')),
        'mr_isa': {
            'source': open(os.path.join(isa_dir, 'SOURCE')).read().strip(),
            'files': {n: sha256(os.path.join(isa_dir, 'isa', n))
                      for n in sorted(os.listdir(os.path.join(isa_dir, 'isa')))},
        },
        'build': {
            'dir': build,
            'cmake_cache': cache,
            'arith_flag_sets': arith_flag_sets(build),
            'librj_arith_sha256': sha256(os.path.join(build, 'lib/arith/src/librj_arith.a')),
        },
        'toolchain': {
            'cxx': first_line(cxx, '--version'),
            'cmake': first_line(cache.get('CMAKE_COMMAND', 'cmake'), '--version'),
            'ninja': first_line(cache.get('CMAKE_MAKE_PROGRAM', 'ninja'), '--version'),
            'ir_clang': first_line(os.path.expanduser('~/.local/bin/clang++-22'), '--version'),
            'glibc': first_line('ldd', '--version'),
            'binutils_nm': first_line('nm', '--version'),
            'lean': open(os.path.join(repo, 'lean-toolchain')).read().strip(),
        },
        'host': {
            'uname': ' '.join(platform.uname()),
            'cpu': next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo')
                         if l.startswith('model name')), 'unknown'),
            'libm_dispatch': libm_dispatch(),
        },
        'reference_model': {
            'cpu_level': 'RJ_CPU_BASELINE (flags[3:0] = 0)',
            'host_fp_environment': 'round-to-nearest-even, denormals enabled, exceptions masked',
        },
    }
    os.makedirs(os.path.join(repo, 'inventory'), exist_ok=True)
    with open(os.path.join(repo, 'inventory', 'upstream.lock.json'), 'w') as f:
        json.dump(lock, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({k: lock[k].get('commit', '') for k in ('rocm_systems', 'rocjitsu_test_corpus')}))


if __name__ == '__main__':
    main()
