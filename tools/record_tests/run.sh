#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# V1: run the upstream tests unwrapped and recorded, then merge the recordings.
#
# Runs every executable listed in build/record/tests.txt (written by relink.sh) twice, in
# parallel: the original from the upstream test directory, and the relinked copy with
# RJ_RECORD_DIR set. Both write gtest JSON results. Some tests pass uninitialized output
# buffers, whose pre-call contents (stale stack words) become `in` operands; the recorded run
# has a fixed environment, relative paths and no address randomization (setarch -R) so that
# those words do not depend on addresses. Words that still vary per process (stack-protector
# canaries, timer readings) make a few hundred records differ between runs. Then
# merge.py folds the recordings into vectors/upstream/<family>.jsonl.gz, the manifest
# inventory/upstream_vectors.manifest.json and inventory/db/discrepancies/V1.jsonl, and
# compares the gtest results.
#
# Usage: run.sh [JOBS]    (environment: BUILD)
set -euo pipefail
: "${BUILD:?set BUILD to the pinned upstream build directory}"
JOBS=${1:-32}
cd "$(dirname "$0")/../.."
ROOT=$PWD
OUT=$ROOT/build/record
[ -s "$OUT/tests.txt" ] || { echo "run tools/record_tests/relink.sh first" >&2; exit 1; }
rm -rf "$OUT/out" "$OUT/gtest"
mkdir -p "$OUT/out" "$OUT/gtest/plain" "$OUT/gtest/record"

run_one() {
  local kind=$1 rel=$2 name start rc
  name=$(basename "$rel")
  start=$(date +%s.%N)
  set +e
  if [ "$kind" = plain ]; then
    (cd "$BUILD/lib/arith/tests" && "$BUILD/$rel" --gtest_output="json:$OUT/gtest/plain/$name.json") \
      > "$OUT/gtest/plain/$name.log" 2>&1
  else
    mkdir -p "$OUT/out/$name"
    (cd "$OUT/bin" && env -i PATH=/usr/bin:/bin LC_ALL=C RJ_RECORD_DIR="../out/$name" \
      setarch "$(uname -m)" -R "./$name" --gtest_output="json:../gtest/record/$name.json") \
      > "$OUT/gtest/record/$name.log" 2>&1
  fi
  rc=$?
  set -e
  printf '%s\t%s\t%d\t%.2f\n' "$kind" "$name" "$rc" "$(echo "$(date +%s.%N) - $start" | bc)" \
    >> "$OUT/gtest/runs.tsv"
}
export -f run_one
export BUILD OUT

start=$(date +%s)
{
  # Recorded runs first, the largest call counts of the survey first (better packing).
  for t in rj_arith_rcp_rsq_sqrt_f64_test rj_arith_inherited_math_goldens_test; do
    grep -q "/$t\$" "$OUT/tests.txt" && echo "record lib/arith/tests/$t"
  done
  grep -v -e '/rj_arith_rcp_rsq_sqrt_f64_test$' -e '/rj_arith_inherited_math_goldens_test$' \
    "$OUT/tests.txt" | sed 's/^/record /'
  sed 's/^/plain /' "$OUT/tests.txt"
} | xargs -P "$JOBS" -L1 bash -c 'run_one "$0" "$1"'
echo "tests ran in $(( $(date +%s) - start )) s"

python3 -I tools/record_tests/merge.py
