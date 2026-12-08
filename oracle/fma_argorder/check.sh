#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Re-pin probe of the host operand orders (gap G4) that the Lean kernels hard-code as
# binary-observed definitions (`RjArith.Amdgpu.Fp.FmaFamily.fmamkHostFma`, `fmaakHostFma`,
# `madHostProduct`, `madHostSum`, `RjArith.Amdgpu.Fp.Mixed.mixedFmaHostFma`, `mixedMadHostFma`,
# `mixedBf16HostFma`, `RjArith.Amdgpu.Fp.Div.divFma64HostFma`): build argorder.c against the pinned
# library and oracle/fma_shim/fmashim.c as an LD_PRELOAD shim, run it at CPU level 0, name the
# logged arguments (A, B, C, K) and surviving NaNs, and compare with expected.txt (each distinct
# call once: the scalar paths evaluate every lane). A difference means the pinned
# binary passes host operands in another order: update the named definitions and expected.txt.
# Needs RJ (emulation/rocjitsu of the pinned checkout) and BUILD (its build directory).
# Usage: oracle/fma_argorder/check.sh [--print]   (--print: write the observed orders to stdout)
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/../.."
here=oracle/fma_argorder
out=build/oracle/fma_argorder
mkdir -p "$out"
gcc-13 -std=c2x -O2 -Wall -Werror -fPIC -shared oracle/fma_shim/fmashim.c -o "$out/fmashim.so" -ldl
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  "$here/argorder.c" "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o "$out/argorder"
LD_PRELOAD="$PWD/$out/fmashim.so" "$out/argorder" 2> "$out/raw.txt"
python3 -I - "$out/raw.txt" > "$out/observed.txt" <<'PY'
import sys
names = {'3fc00000': 'A', '40200000': 'B', '3e800000': 'C', '3f400000': 'K',
         '3ff8000000000000': 'A', '4004000000000000': 'B', '3fd0000000000000': 'C',
         '7fc00001': 'A', '7fc00002': 'B', '7fc00003': 'C'}
rows, label = [], None
for line in open(sys.argv[1]):
    w = line.split()
    if w[0] == '==':
        label = ' '.join(w[1:])
        rows.append([label, []])
    elif w[0] in ('fmaf', 'fma'):
        call = f'{w[0]}({", ".join(names.get(x, x) for x in w[1:])})'
        if call not in rows[-1][1]:
            rows[-1][1].append(call)
    elif w[0] == 'nan':
        rows[-1][1].append(f'nan {names.get(w[1], w[1])}')
    else:
        rows[-1][1].append(' '.join(w))
for label, calls in rows:
    print(f'{label}: {"; ".join(calls) if calls else "(no host call)"}')
PY
if [ "${1:-}" = --print ]; then
  cat "$out/observed.txt"
  exit 0
fi
if ! diff -u "$here/expected.txt" "$out/observed.txt"; then
  echo "fma_argorder: host operand orders differ from $here/expected.txt" >&2
  exit 1
fi
echo "fma_argorder: $(wc -l < "$here/expected.txt") paths match"
