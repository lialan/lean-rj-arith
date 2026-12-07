#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Replay the recorded upstream vectors (V1) and the generated oracle vectors through the Lean
# runner and write per-entry results.
#
# Every selected family file of each source is streamed through `zcat | grep | rjtest
# --per-entry -` (files in parallel): grep keeps the records of the selected entries. The
# per-entry lines of rjtest are folded into $RESULTS (default build/vector_results.jsonl), one
# line per selected entry in inventory order:
#   {"entry": E, "upstream": {"pass", "fail", "notTranslated", "notTranslatedDecided"},
#    "oracle": {...}}
# A source key is present when that source was replayed (zeros when it holds no record of the
# entry). notTranslatedDecided counts the notTranslated records of decided-gap (entry, mode)
# pairs (docs/SPEC.md section 11, decision 3: the G1 and G3 rows of inventory/db/gaps.jsonl),
# from a second pass over just those records. tools/lean_status.py reads the results.
#
# Usage: run_vectors.sh [--entries REGEX] [--family NAME] [--registered]
#                       [--upstream-only | --oracle-only] [--strict] [--jobs N]
#   --entries REGEX  regular expression (Python re) matched against the whole entry name
#   --family NAME    only that family's files
#   --registered     only the entries `rjtest --list` names
#   --strict         also exit 1 when a record is notTranslated outside the decided gaps
# Exit status: 1 when a record fails (rjtest counts malformed records as failures), 2 on usage
# or runner errors, else 0.
# Environment: RJTEST (runner command; default: `lake build rjtest`, then .lake/build/bin/rjtest),
#   UPSTREAM_VECTORS (default vectors/upstream), ORACLE_VECTORS (default vectors/oracle),
#   RESULTS (default build/vector_results.jsonl).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
ENTRIES='.*' FAMILY='' REGISTERED=0 SOURCES='upstream oracle' STRICT=0
JOBS=$(nproc)
usage() { sed -n '/^# Usage:/,/^#   --strict/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    --entries) ENTRIES=${2:?}; shift 2 ;;
    --family) FAMILY=${2:?}; shift 2 ;;
    --registered) REGISTERED=1; shift ;;
    --upstream-only) SOURCES=upstream; shift ;;
    --oracle-only) SOURCES=oracle; shift ;;
    --strict) STRICT=1; shift ;;
    --jobs) JOBS=${2:?}; shift 2 ;;
    *) usage ;;
  esac
done
UPSTREAM_VECTORS=$(realpath -m "${UPSTREAM_VECTORS:-$ROOT/vectors/upstream}")
ORACLE_VECTORS=$(realpath -m "${ORACLE_VECTORS:-$ROOT/vectors/oracle}")
RESULTS=$(realpath -m "${RESULTS:-$ROOT/build/vector_results.jsonl}")
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$ROOT/.lake/build/bin/rjtest"
fi
for src in $SOURCES; do
  dir=$([ "$src" = upstream ] && echo "$UPSTREAM_VECTORS" || echo "$ORACLE_VECTORS")
  ls "$dir"/*.jsonl.gz > /dev/null 2>&1 || { echo "run_vectors: no $src vectors in $dir" >&2; exit 2; }
done
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# Selected entries, their grep patterns, and the decided-gap (entry, mode) patterns.
REGISTERED_LIST=/dev/null
if [ "$REGISTERED" = 1 ]; then
  REGISTERED_LIST=$WORK/registered.txt
  if ! $RJTEST --list > "$REGISTERED_LIST" 2> "$WORK/list.log"; then
    cat "$WORK/list.log" >&2
    echo "run_vectors: '$RJTEST --list' failed (the runner must implement --list and --per-entry)" >&2
    exit 2
  fi
fi
python3 -I - "$ENTRIES" "$FAMILY" "$REGISTERED" "$REGISTERED_LIST" "$WORK" <<'PY'
import json, re, sys
regex, family, registered, reg_list, work = sys.argv[1:]
reg = {l.strip() for l in open(reg_list) if l.strip()} if registered == '1' else None
entries = []
for line in open('inventory/db/entry_points.jsonl'):
    r = json.loads(line)
    if r['category'] != 'arithmetic' or not re.fullmatch(regex, r['entry']):
        continue
    if (family and r['family'] != family) or (reg is not None and r['entry'] not in reg):
        continue
    entries.append((r['entry'], r['family']))
names = {e for e, _ in entries}
with open(f'{work}/entries.tsv', 'w') as f:
    f.writelines(f'{e}\t{fam}\n' for e, fam in entries)
with open(f'{work}/families.txt', 'w') as f:
    f.writelines(f'{fam}\n' for fam in sorted({fam for _, fam in entries}))
with open(f'{work}/patterns.txt', 'w') as f:
    f.writelines(f'{{"v":1,"entry":"{e}",\n' for e, _ in entries)
# flags: semantics mode in bits 18..16, i.e. the low 3 bits of the fifth hex digit from the right.
gap_families, gaps = set(), []
fam_of = dict(entries)
for line in open('inventory/db/gaps.jsonl'):
    g = json.loads(line)
    if g.get('gap') in ('G1', 'G3') and g.get('entry') in names:
        m = g['mode']
        digits = f'[{m}{m + 8:x}]'
        flags = f'[0-9a-f]*{digits}[0-9a-f]{{4}}' + ('|[0-9a-f]{1,4}' if m == 0 else '')
        gaps.append(f'^\\{{"v":1,"entry":"{g["entry"]}","flags":"0x({flags})"')
        gap_families.add(fam_of[g['entry']])
with open(f'{work}/gaps.txt', 'w') as f:
    f.writelines(p + '\n' for p in sorted(set(gaps)))
with open(f'{work}/gap_families.txt', 'w') as f:
    f.writelines(x + '\n' for x in sorted(gap_families))
print(f'run_vectors: {len(entries)} entries selected, {len(set(gaps))} decided-gap (entry, mode) pairs',
      file=sys.stderr)
PY
[ -s "$WORK/entries.tsv" ] || { echo "run_vectors: no entry selected" >&2; exit 2; }

# Jobs: "<source> <pass> <file>"; pass "all" replays every selected record, "gap" the
# decided-gap records only.
: > "$WORK/jobs.txt"
for src in $SOURCES; do
  dir=$([ "$src" = upstream ] && echo "$UPSTREAM_VECTORS" || echo "$ORACLE_VECTORS")
  for f in "$dir"/*.jsonl.gz; do
    fam=$(basename "$f" .jsonl.gz)
    [ -n "$FAMILY" ] && [ "$fam" != "$FAMILY" ] && continue
    grep -qx "$fam" "$WORK/families.txt" || continue
    echo "$src all $f" >> "$WORK/jobs.txt"
    if grep -qx "$fam" "$WORK/gap_families.txt"; then echo "$src gap $f" >> "$WORK/jobs.txt"; fi
  done
done
replay() {
  local src=$1 pass=$2 file=$3 out
  out="$WORK/out.$src.$pass.$(basename "$file" .jsonl.gz)"
  if [ "$pass" = all ]; then
    zcat "$file" | { grep -F -f "$WORK/patterns.txt" || true; } | $RJTEST --per-entry - \
      > "$out.jsonl" 2> "$out.log" || true
  else
    zcat "$file" | { grep -E -f "$WORK/gaps.txt" || true; } | $RJTEST --per-entry - \
      > "$out.jsonl" 2> "$out.log" || true
  fi
}
export -f replay
export WORK RJTEST
xargs -P "$JOBS" -L1 bash -c 'replay "$0" "$1" "$2"' < "$WORK/jobs.txt"

python3 -I - "$WORK" "$RESULTS" "$SOURCES" "$STRICT" <<'PY'
import glob, json, os, re, sys
work, results, sources, strict = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4] == '1'
SUMMARY = re.compile(r'pass (\d+), fail (\d+), notTranslated (\d+)\Z')
entries = [l.split('\t')[0] for l in open(f'{work}/entries.tsv')]
keys = ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')
res = {e: {s: dict.fromkeys(keys, 0) for s in sources} for e in entries}
errors = []
for path in sorted(glob.glob(f'{work}/out.*.jsonl')):
    _, src, pas, fam = os.path.basename(path)[:-6].split('.', 3)
    lines = open(path).read().splitlines()
    total = [0, 0, 0]
    summary = None
    for line in lines:
        if line.startswith('{'):
            r = json.loads(line)
            if r['entry'] not in res:
                errors.append(f'{src}/{fam}: unexpected entry {r["entry"]}')
                continue
            c = res[r['entry']][src]
            if pas == 'all':
                for k in ('pass', 'fail', 'notTranslated'):
                    c[k] += r[k]
            else:
                c['notTranslatedDecided'] += r['notTranslated']
            total = [total[0] + r['pass'], total[1] + r['fail'], total[2] + r['notTranslated']]
        elif SUMMARY.match(line):
            summary = [int(x) for x in SUMMARY.match(line).groups()]
    if summary is None or summary != total:
        log = open(path[:-6] + '.log').read()[-1500:]
        errors.append(f'{src}/{fam} ({pas}): runner summary {summary}, per-entry total {total}\n{log}')
os.makedirs(os.path.dirname(results), exist_ok=True)
with open(results, 'w') as f:
    for e in entries:
        f.write(json.dumps({'entry': e, **res[e]}) + '\n')
fails = nt = 0
for s in sources:
    t = {k: sum(res[e][s][k] for e in entries) for k in keys}
    fails += t['fail']
    nt += t['notTranslated'] - t['notTranslatedDecided']
    print(f'run_vectors: {s}: pass {t["pass"]:,}, fail {t["fail"]:,}, notTranslated '
          f'{t["notTranslated"]:,} ({t["notTranslatedDecided"]:,} in decided gaps) over '
          f'{sum(1 for e in entries if any(res[e][s][k] for k in keys)):,} entries')
for e in errors:
    print(f'run_vectors: error: {e}', file=sys.stderr)
for log in sorted(glob.glob(f'{work}/out.*.all.*.log')):
    text = open(log).read()
    if 'FAIL' in text or 'ERROR' in text:
        print(f'--- {os.path.basename(log)[4:-4]}\n{text[:2000]}', file=sys.stderr)
print(f'run_vectors: {len(entries)} entries -> {results}')
sys.exit(2 if errors else 1 if fails or (strict and nt) else 0)
PY
