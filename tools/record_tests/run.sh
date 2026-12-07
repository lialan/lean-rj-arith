#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# V1: run the upstream tests unwrapped and recorded, then merge the recordings.
#
# Runs every executable listed in $RECORD_DIR/tests.txt (written by relink.sh), or the names
# in $TESTS, twice in parallel: the original from the upstream test directory, and the
# relinked copy with RJ_RECORD_DIR set. Both write gtest JSON results. Some tests pass
# uninitialized output buffers, whose pre-call contents (stale stack words) become `in`
# operands; the recorded run has a fixed environment, relative paths and no address
# randomization (setarch -R) so that those words do not depend on addresses. Then merge.py
# folds the recordings into the vector files, the manifest and V1.jsonl, and compares the
# gtest results.
#
# Usage: run.sh [JOBS]
# Environment: BUILD; optional output locations (defaults in this repository):
#   RECORD_DIR  relinked executables from relink.sh          (build/record)
#   RUN_DIR     per-run recordings, gtest reports, samples   ($RECORD_DIR)
#   VECTOR_DIR  vector files                                 (vectors/upstream)
#   MANIFEST    manifest                                     (inventory/upstream_vectors.manifest.json)
#   DISC_DIR    directory of V1.jsonl                        (inventory/db/discrepancies)
#   TESTS       space-separated executable names to run instead of all of tests.txt
set -euo pipefail
: "${BUILD:?set BUILD to the pinned upstream build directory}"
JOBS=${1:-32}
cd "$(dirname "$0")/../.."
ROOT=$PWD
RECORD_DIR=$(realpath -m "${RECORD_DIR:-$ROOT/build/record}")
RUN_DIR=$(realpath -m "${RUN_DIR:-$RECORD_DIR}")
VECTOR_DIR=$(realpath -m "${VECTOR_DIR:-$ROOT/vectors/upstream}")
MANIFEST=$(realpath -m "${MANIFEST:-$ROOT/inventory/upstream_vectors.manifest.json}")
DISC_DIR=$(realpath -m "${DISC_DIR:-$ROOT/inventory/db/discrepancies}")
[ -s "$RECORD_DIR/tests.txt" ] || { echo "run tools/record_tests/relink.sh first" >&2; exit 1; }
mkdir -p "$RUN_DIR"
if [ -n "${TESTS:-}" ]; then
  for t in $TESTS; do grep "/$t\$" "$RECORD_DIR/tests.txt"; done > "$RUN_DIR/run_tests.txt"
else
  cp "$RECORD_DIR/tests.txt" "$RUN_DIR/run_tests.txt"
fi
rm -rf "$RUN_DIR/out" "$RUN_DIR/gtest"
mkdir -p "$RUN_DIR/out" "$RUN_DIR/gtest/plain" "$RUN_DIR/gtest/record"
if [ "$RUN_DIR" != "$RECORD_DIR" ]; then
  # The recorded binaries run as ./<name> from $RUN_DIR/bin so that argv, environment and
  # relative paths are the same strings wherever the run directory is.
  rm -rf "$RUN_DIR/bin"
  mkdir -p "$RUN_DIR/bin"
  while read -r rel; do ln -s "$RECORD_DIR/bin/$(basename "$rel")" "$RUN_DIR/bin/"; done \
    < "$RUN_DIR/run_tests.txt"
fi

run_one() {
  local kind=$1 rel=$2 name start rc
  name=$(basename "$rel")
  start=$(date +%s.%N)
  set +e
  if [ "$kind" = plain ]; then
    (cd "$BUILD/lib/arith/tests" && "$BUILD/$rel" --gtest_output="json:$RUN_DIR/gtest/plain/$name.json") \
      > "$RUN_DIR/gtest/plain/$name.log" 2>&1
  else
    mkdir -p "$RUN_DIR/out/$name"
    (cd "$RUN_DIR/bin" && env -i PATH=/usr/bin:/bin LC_ALL=C RJ_RECORD_DIR="../out/$name" \
      setarch "$(uname -m)" -R "./$name" --gtest_output="json:../gtest/record/$name.json") \
      > "$RUN_DIR/gtest/record/$name.log" 2>&1
  fi
  rc=$?
  set -e
  printf '%s\t%s\t%d\t%.2f\n' "$kind" "$name" "$rc" "$(echo "$(date +%s.%N) - $start" | bc)" \
    >> "$RUN_DIR/gtest/runs.tsv"
}
export -f run_one
export BUILD RUN_DIR

start=$(date +%s)
{
  # Recorded runs first, the largest call counts of the survey first (better packing).
  for t in rj_arith_rcp_rsq_sqrt_f64_test rj_arith_inherited_math_goldens_test; do
    if grep -q "/$t\$" "$RUN_DIR/run_tests.txt"; then echo "record lib/arith/tests/$t"; fi
  done
  { grep -v -e '/rj_arith_rcp_rsq_sqrt_f64_test$' -e '/rj_arith_inherited_math_goldens_test$' \
    "$RUN_DIR/run_tests.txt" || true; } | sed 's/^/record /'
  sed 's/^/plain /' "$RUN_DIR/run_tests.txt"
} | xargs -P "$JOBS" -L1 bash -c 'run_one "$0" "$1"'
echo "tests ran in $(( $(date +%s) - start )) s"

python3 -I tools/record_tests/merge.py --run-dir "$RUN_DIR" --vectors "$VECTOR_DIR" \
  --manifest "$MANIFEST" --discrepancies "$DISC_DIR"
