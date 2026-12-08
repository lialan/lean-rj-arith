#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Replay the records of an exhaustive oracle harness through the Lean runner, entry by entry.
#
# A harness (a program under oracle/exhaustive/, built by the caller against the pinned
# librj_arith) prints the entries it covers for `HARNESS list` and the v1 records of one entry for
# `HARNESS ENTRY`. Each selected entry is streamed through `HARNESS ENTRY | rjtest --per-entry -`
# (entries in parallel; records are not stored) and gives one line, in the order selected:
#   ENTRY pass N fail N notTranslated N
# then the totals and the provenance (tools/vector_provenance.py) of the replay:
#   provenance {"format": 1, "runner", "harness_sha256", "inventory_sha256"}
# (the sha256 of the rjtest binary, as RJTEST word digests, of the harness, whose records depend
# only on it and the entry, and of the entry_points.jsonl rjtest read), which
# tools/exhaustive_coverage.py --results requires to match the current ones. A harness that fails (exit status other than 0, e.g. an unknown entry) or
# prints no record of its entry, a record of another entry, or a runner exit status other than 0
# or 1 is an error.
#
# Usage: run_exhaustive.sh [--jobs N] [--strict] HARNESS [ENTRY...]
#   HARNESS   the harness executable
#   ENTRY     the entries to replay (default: every entry `HARNESS list` prints)
#   --jobs N  entries replayed in parallel (default: nproc)
#   --strict  also exit 1 when a record is notTranslated
# Exit status: 1 when a record fails (rjtest counts malformed records as failures), 2 on usage,
# harness or runner errors, else 0.
# Environment: RJTEST (runner command; default: `lake build rjtest`, then .lake/build/bin/rjtest).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
JOBS=$(nproc) STRICT=0
usage() { sed -n '/^# Usage:/,/^#   --strict/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "run_exhaustive: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    --jobs)
      [ $# -ge 2 ] && [[ $2 =~ ^[1-9][0-9]*$ ]] || die "--jobs needs a positive integer"
      JOBS=$2; shift 2 ;;
    --strict) STRICT=1; shift ;;
    -h | --help) usage ;;
    -*) echo "run_exhaustive: unknown argument '$1'" >&2; usage ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || usage
HARNESS=$(realpath -m "$1")
shift
[ -x "$HARNESS" ] || die "$HARNESS is not an executable harness"
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$ROOT/.lake/build/bin/rjtest"
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
if [ $# -gt 0 ]; then
  printf '%s\n' "$@" > "$WORK/entries.txt"
elif ! "$HARNESS" list > "$WORK/entries.txt"; then
  die "'$HARNESS list' failed"
fi
[ -s "$WORK/entries.txt" ] || die "no entries to replay"

# Job k (line k of entries.txt) writes out.k.{jsonl,log,hlog,status}; status holds the exit codes
# of the harness and the runner.
replay() {
  local entry out="$WORK/out.$1"
  entry=$(sed -n "${1}p" "$WORK/entries.txt")
  "$HARNESS" "$entry" 2> "$out.hlog" | $RJTEST --per-entry - > "$out.jsonl" 2> "$out.log"
  echo "${PIPESTATUS[*]}" > "$out.status"
}
export -f replay
export WORK RJTEST HARNESS
seq "$(wc -l < "$WORK/entries.txt")" | xargs -P "$JOBS" -n1 bash -c 'replay "$0"'

python3 -I - "$WORK" "$STRICT" "$RJTEST" "$HARNESS" <<'PY'
import json, sys
sys.path.insert(0, 'tools')
import vector_provenance as vp
work, strict, rjtest, harness_path = sys.argv[1], sys.argv[2] == '1', sys.argv[3], sys.argv[4]
entries = open(f'{work}/entries.txt').read().split('\n')[:-1]
status, total = 0, {'pass': 0, 'fail': 0, 'notTranslated': 0}


def error(msg):
    global status
    print(f'run_exhaustive: {msg}', file=sys.stderr)
    status = 2


for k, entry in enumerate(entries, 1):
    out = f'{work}/out.{k}'
    harness, runner = open(f'{out}.status').read().split()
    if harness != '0':
        error(f'{entry}: harness exit status {harness}: {open(out + ".hlog").read().strip()}')
        continue
    if runner not in ('0', '1'):
        error(f'{entry}: runner exit status {runner}: {open(out + ".log").read().strip()[-400:]}')
        continue
    rows = [json.loads(line) for line in open(f'{out}.jsonl') if line.startswith('{')]
    other = sorted({r['entry'] for r in rows} - {entry})
    if other:
        error(f'{entry}: the harness printed records of {", ".join(other)}')
        continue
    if not rows:
        error(f'{entry}: the harness printed no record')
        continue
    counts = {key: sum(r[key] for r in rows) for key in total}
    for key in total:
        total[key] += counts[key]
    print(f'{entry} pass {counts["pass"]} fail {counts["fail"]} '
          f'notTranslated {counts["notTranslated"]}')
    # rjtest also exits 1 on notTranslated records.
    malformed = runner == '1' and not counts['fail'] and not counts['notTranslated']
    if malformed:
        print(f'run_exhaustive: {entry}: malformed records (see the runner log)', file=sys.stderr)
    if status < 2 and (malformed or counts['fail'] or strict and counts['notTranslated']):
        status = 1
print(f'run_exhaustive: {len(entries)} entries, pass {total["pass"]}, fail {total["fail"]}, '
      f'notTranslated {total["notTranslated"]}')
# The shell runs $RJTEST word-split, unquoted.
print('provenance ' + json.dumps(vp.exhaustive_provenance(rjtest.split(), harness_path, '.'),
                                 separators=(',', ':')))
sys.exit(status)
PY
