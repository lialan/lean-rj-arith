#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Re-pin probe of the host fmaf/fma operand orders of the gfx1250 FP WMMA/SWMMAC baseline paths
# (gap G4) that the Lean kernels hard-code as binary-observed definitions
# (`RjArith.Amdgpu.Matrix.wmmaF32FmaOrder`, `wmmaF64FmaOrder`, `wmmaBf16FmaOrder`,
# `gfx1250ScaledFmaOrder`, `swmmacFmaOrder`): build argorder.c against the pinned library and
# oracle/fma_shim/fmashim.c as an LD_PRELOAD shim, run it at CPU level 0 in modes 0 and 7, name
# the first two logged arguments (A, B; the third is the running accumulator, `_`) and compare the
# distinct first-argument orders per path with expected.txt. Paths without a host call print
# `(no host call)`. Raw Compatibility (mode 7) SWMMAC runs `matrix_nan_fma(A, B, acc)`, whose fmaf
# the compiler emits as fmaf(B, A, acc); its NaN results are replaced by the A, B, C priority, so
# `RjArith.Amdgpu.Matrix.matrixNanFma` does not depend on that order. A difference means the pinned binary passes the factors in another order (or
# a path moved onto or off fmaf): update the named definitions and expected.txt.
# Needs RJ (emulation/rocjitsu of the pinned checkout) and BUILD (its build directory).
# Usage: oracle/fma_argorder_wmma1250/check.sh [--print]   (--print: write the observed orders)
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/../.."
here=oracle/fma_argorder_wmma1250
out=build/oracle/fma_argorder_wmma1250
mkdir -p "$out"
gcc-13 -std=c2x -O2 -Wall -Werror -fPIC -shared oracle/fma_shim/fmashim.c -o "$out/fmashim.so" -ldl
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  "$here/argorder.c" "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o "$out/argorder"
LD_PRELOAD="$PWD/$out/fmashim.so" "$out/argorder" 2> "$out/raw.txt"
python3 -I - "$out/raw.txt" > "$out/observed.txt" <<'PY'
import sys
names = {'3fc00000': 'A', '40200000': 'B', '40400000': 'B',
         '3ff8000000000000': 'A', '4004000000000000': 'B'}
rows = []
for line in open(sys.argv[1]):
    w = line.split()
    if w[0] == '==':
        rows.append([' '.join(w[1:]), []])
    elif w[0] in ('fmaf', 'fma'):
        call = f'{w[0]}({names.get(w[1], w[1])}, {names.get(w[2], w[2])}, _)'
        if call not in rows[-1][1]:
            rows[-1][1].append(call)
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
  echo "fma_argorder_wmma1250: host operand orders differ from $here/expected.txt" >&2
  exit 1
fi
echo "fma_argorder_wmma1250: $(wc -l < "$here/expected.txt") paths match"
