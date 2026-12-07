#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build, lint, regenerate oracle vectors from the pinned upstream build, replay them in Lean.
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/.."
lake build
lake exe rjlint
mkdir -p vectors build/oracle
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_bitop3.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_bitop3
build/oracle/gen_bitop3 20000 > vectors/bitop3.jsonl
lake exe rjtest vectors/bitop3.jsonl
