#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Re-pin probe of the host fmaf/fma NaN orders of the gfx950 FP32 and FP64 MFMA Compatibility
# (mode 7) reductions (gap G4) that the Lean kernels hard-code as binary-observed definitions
# (`RjArith.Amdgpu.Matrix.Mfma.gfx950F32FmaOrder`, `mfmaF64FmaOrder`): build verify.c against the
# pinned library, run it at CPU level 0 and compare its per-shape counts of checked, skipped,
# A-won and B-won (output, step) pairs and mismatches with expected.txt. verify.c places NaN
# factors at one step and checks every pair whose choice reaches D against its copy of the rule
# (`a_wins`, kept in sync with `gfx950F32FmaOrder`). A difference means the pinned binary picks
# the NaNs in another order: update the named definitions, `a_wins` and expected.txt.
# Needs RJ (emulation/rocjitsu of the pinned checkout) and BUILD (its build directory).
# Usage: oracle/fma_order_mfma_gfx950/check.sh [--print]   (--print: write the observed counts)
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/../.."
here=oracle/fma_order_mfma_gfx950
out=build/oracle/fma_order_mfma_gfx950
mkdir -p "$out"
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  "$here/verify.c" "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o "$out/verify"
"$out/verify" > "$out/observed.txt" || true
if [ "${1:-}" = --print ]; then
  cat "$out/observed.txt"
  exit 0
fi
if ! diff -u "$here/expected.txt" "$out/observed.txt"; then
  echo "fma_order_mfma_gfx950: NaN orders differ from $here/expected.txt" >&2
  exit 1
fi
echo "fma_order_mfma_gfx950: $(wc -l < "$here/expected.txt") shapes match"
