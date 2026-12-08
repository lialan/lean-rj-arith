#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build every exhaustive oracle harness of oracle/exhaustive/manifest.json into build/oracle and
# replay all of its entries through scripts/run_exhaustive.sh (scripts/ci.sh replays a smoke
# subset of each), then classify the notTranslated records: every one must be in a decided gap
# (a G1/G3 (entry, mode) pair of inventory/db/gaps.jsonl with a successful reference). Prints one
# total line per harness. The manifest is the harness list: `tools/exhaustive_coverage.py --check`
# builds every harness and checks that every exhaustive candidate has one (or is pending with its
# unit, or exempt) and that every harness lists its manifest entries; `--results` classifies the
# replay. The register sweeps (oracle/gen_register_sweeps.c) run in full in scripts/ci.sh and
# are not repeated here.
#
# Usage: run_exhaustive_all.sh [--jobs N] [--strict] [--report FILE]
#   --jobs N       entries replayed in parallel, per harness (default: nproc)
#   --strict       also fail on notTranslated records in decided gaps
#   --report FILE  also write the per-entry Markdown report (reports/exhaustive_status.md)
# Exit status: 0 when every record passes or is notTranslated in a decided gap; 1 when a record
# failed or was notTranslated outside the decided gaps (or at all under --strict), or the
# coverage check failed (nothing is replayed then); 2 on a build, harness or runner error.
# Environment: RJ and BUILD as for scripts/ci.sh; RJTEST as for scripts/run_exhaustive.sh.
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
usage() { sed -n '/^# Usage:/,/^#   --report/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
JOBS=$(nproc) STRICT=() REPORT=
while [ $# -gt 0 ]; do
  case $1 in
    --jobs)
      [ $# -ge 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]] ||
        { echo "run_exhaustive_all: --jobs needs a positive integer" >&2; exit 2; }
      JOBS=$2; shift 2 ;;
    --strict) STRICT=(--strict); shift ;;
    --report)
      [ $# -ge 2 ] || { echo "run_exhaustive_all: --report needs a file" >&2; exit 2; }
      REPORT=$(realpath -m "$2"); shift 2 ;;
    *) usage ;;
  esac
done
cd "$(dirname "$0")/.."
python3 -I tools/exhaustive_coverage.py --check
names=$(python3 -I tools/exhaustive_coverage.py --harnesses)
mapfile -t HARNESSES <<< "$names"
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$PWD/.lake/build/bin/rjtest"
fi
export RJTEST
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
status=0
for name in "${HARNESSES[@]}"; do
  echo "== $name"
  start=$SECONDS rc=0
  scripts/run_exhaustive.sh --jobs "$JOBS" "${STRICT[@]}" "build/oracle/$name" |
    tee "$WORK/$name.out" || rc=$?
  total=$(sed -n 's/^run_exhaustive: \([0-9]* entries,.*\)/\1/p' "$WORK/$name.out")
  echo "$name: ${total:-no totals}, exit $rc, $((SECONDS - start)) s" >> "$WORK/summary"
  [ "$rc" -le "$status" ] || status=$rc
done
echo "== decided gaps"
rc=0
python3 -I tools/exhaustive_coverage.py --results "$WORK" --jobs "$JOBS" \
  ${REPORT:+--report "$REPORT"} || rc=$?
[ "$rc" -le "$status" ] || status=$rc
echo "== totals"
cat "$WORK/summary"
exit "$status"
