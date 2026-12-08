#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build every exhaustive oracle harness into build/oracle and replay all of its entries through
# scripts/run_exhaustive.sh (scripts/ci.sh replays a smoke subset of each), then print one total
# line per harness. The register sweeps (oracle/gen_register_sweeps.c) run in full in
# scripts/ci.sh and are not repeated here.
#
# Usage: run_exhaustive_all.sh [--jobs N] [--strict]
#   --jobs N  entries replayed in parallel, per harness (default: nproc)
#   --strict  also fail on notTranslated records (math_unary_f16 and math_b_f16 have expected ones)
# Exit status: 0 when every harness passes, else the highest exit status of run_exhaustive.sh
# (1: a record failed, or was notTranslated under --strict; 2: a harness or runner error).
# Environment: RJ and BUILD as for scripts/ci.sh; RJTEST as for scripts/run_exhaustive.sh.
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/.."
ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --jobs)
      [ $# -ge 2 ] || { echo "run_exhaustive_all: --jobs needs a value" >&2; exit 2; }
      ARGS+=(--jobs "$2"); shift 2 ;;
    --strict) ARGS+=(--strict); shift ;;
    *) sed -n '/^# Usage:/,/^#   --strict/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
  esac
done
HARNESSES=(
  oracle/exhaustive/conversion_basic.c
  oracle/exhaustive/conv_lowp.c
  oracle/exhaustive/not_b16.c
  oracle/exhaustive/frexp_exp_i16_f16.c
  oracle/exhaustive/math_unary_f16.c
  oracle/exhaustive/math_b_f16.c
  oracle/gen_scalar_exhaustive.c
)
mkdir -p build/oracle
for src in "${HARNESSES[@]}"; do
  gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" "$src" \
    "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
    -o "build/oracle/$(basename "$src" .c)"
done
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$PWD/.lake/build/bin/rjtest"
fi
export RJTEST
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
status=0
for src in "${HARNESSES[@]}"; do
  name=$(basename "$src" .c)
  echo "== $name"
  start=$SECONDS rc=0
  scripts/run_exhaustive.sh "${ARGS[@]}" "build/oracle/$name" | tee "$WORK/$name.out" || rc=$?
  total=$(sed -n 's/^run_exhaustive: \([0-9]* entries,.*\)/\1/p' "$WORK/$name.out")
  echo "$name: ${total:-no totals}, exit $rc, $((SECONDS - start)) s" >> "$WORK/summary"
  [ "$rc" -le "$status" ] || status=$rc
done
echo "== totals"
cat "$WORK/summary"
exit "$status"
