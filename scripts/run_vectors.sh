#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Replay the recorded upstream vectors (V1) and the generated oracle vectors through the Lean
# runner and write per-entry results.
#
# The file <family>.jsonl.gz of every selected entry's family must exist in each replayed source
# (else exit 2); each is streamed through `zcat | grep | rjtest --per-entry -` (files in
# parallel): grep keeps the records of the selected entries. The
# per-entry lines of rjtest are folded into $RESULTS (default build/vector_results.jsonl), one
# line per selected entry in inventory order (written only when every replay succeeded: a file
# that does not decompress, a grep error, a runner exit status other than 0 or 1, or a runner
# summary that disagrees with its per-entry lines exits 2 and removes $RESULTS):
#   {"entry": E, "upstream": {"pass", "fail", "notTranslated", "notTranslatedDecided"},
#    "oracle": {...}}
# A source key is present when that source was replayed (zeros when it holds no record of the
# entry). notTranslatedDecided counts the notTranslated records of decided-gap (entry, mode)
# pairs (docs/SPEC.md section 11, decision 3: the G1 and G3 rows of inventory/db/gaps.jsonl)
# whose reference succeeded (out.rc 0), from a second pass over just those records. tools/lean_status.py reads the results.
#
# Usage: run_vectors.sh [--entries REGEX] [--family NAME] [--registered]
#                       [--upstream-only | --oracle-only] [--strict] [--jobs N]
#   --entries REGEX  Python regular expression searched in each entry name (re.search, as
#                    tools/gen_vectors.py --entries; anchor with ^...$ for exact names)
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
die() { echo "run_vectors: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    --entries | --family | --jobs)
      [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs an argument"
      case $1 in
        --entries) ENTRIES=$2 ;;
        --family) FAMILY=$2 ;;
        --jobs) [[ $2 =~ ^[1-9][0-9]*$ ]] || die "--jobs needs a positive integer, not '$2'"; JOBS=$2 ;;
      esac
      shift 2 ;;
    --registered) REGISTERED=1; shift ;;
    --upstream-only) SOURCES=upstream; shift ;;
    --oracle-only) SOURCES=oracle; shift ;;
    --strict) STRICT=1; shift ;;
    -h | --help) usage ;;
    *) echo "run_vectors: unknown argument '$1'" >&2; usage ;;
  esac
done
python3 -I - "$ENTRIES" "$FAMILY" <<'PY' || exit 2
import json, re, sys
regex, family = sys.argv[1:]
try:
    re.compile(regex)
except re.error as e:
    print(f'run_vectors: --entries {regex!r}: {e}', file=sys.stderr)
    sys.exit(2)
fams = {r['family'] for r in map(json.loads, open('inventory/db/entry_points.jsonl'))
        if r['category'] == 'arithmetic'}
if family and family not in fams:
    print(f'run_vectors: --family {family!r} is not one of {", ".join(sorted(fams))}', file=sys.stderr)
    sys.exit(2)
PY
UPSTREAM_VECTORS=$(realpath -m "${UPSTREAM_VECTORS:-$ROOT/vectors/upstream}")
ORACLE_VECTORS=$(realpath -m "${ORACLE_VECTORS:-$ROOT/vectors/oracle}")
RESULTS=$(realpath -m "${RESULTS:-$ROOT/build/vector_results.jsonl}")
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$ROOT/.lake/build/bin/rjtest"
fi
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
    if r['category'] != 'arithmetic' or not re.search(regex, r['entry']):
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
        # Only records whose reference succeeded (out.rc 0): a mirror that answers notTranslated
        # before validating rejected inputs is not in a decided gap.
        gaps.append(f'^\\{{"v":1,"entry":"{g["entry"]}","flags":"0x({flags})".*"out":\\{{"rc":0[,}}]')
        gap_families.add(fam_of[g['entry']])
with open(f'{work}/gaps.txt', 'w') as f:
    f.writelines(p + '\n' for p in sorted(set(gaps)))
with open(f'{work}/gap_families.txt', 'w') as f:
    f.writelines(x + '\n' for x in sorted(gap_families))
print(f'run_vectors: {len(entries)} entries selected, {len(set(gaps))} decided-gap (entry, mode) pairs',
      file=sys.stderr)
PY
[ -s "$WORK/entries.tsv" ] || { echo "run_vectors: no entry selected" >&2; exit 2; }

# Jobs: "<source>\t<pass>\t<file>"; pass "all" replays every selected record, "gap" the
# decided-gap records only.
# Every selected family needs its file in every replayed source.
: > "$WORK/jobs.txt"
MISSING=()
for src in $SOURCES; do
  dir=$([ "$src" = upstream ] && echo "$UPSTREAM_VECTORS" || echo "$ORACLE_VECTORS")
  while read -r fam; do
    f="$dir/$fam.jsonl.gz"
    if [ ! -f "$f" ]; then
      MISSING+=("$f")
      continue
    fi
    printf '%s\tall\t%s\n' "$src" "$f" >> "$WORK/jobs.txt"
    if grep -qx "$fam" "$WORK/gap_families.txt"; then printf '%s\tgap\t%s\n' "$src" "$f" >> "$WORK/jobs.txt"; fi
  done < "$WORK/families.txt"
done
if [ ${#MISSING[@]} -gt 0 ]; then
  printf 'run_vectors: missing vector file %s\n' "${MISSING[@]}" >&2
  echo "run_vectors: every selected family needs a file in each replayed source" \
    "(tools/record_tests/run.sh for upstream, tools/gen_vectors.py for oracle)" >&2
  exit 2
fi
# Job k (line k of jobs.txt) writes out.<source>.<pass>.<family>.{jsonl,log,zlog,status}; status
# holds the exit codes of zcat, grep and the runner.
replay() {
  local src pass file out
  IFS=$'\t' read -r src pass file < <(sed -n "${1}p" "$WORK/jobs.txt")
  out="$WORK/out.$src.$pass.$(basename "$file" .jsonl.gz)"
  if [ "$pass" = all ]; then
    zcat -- "$file" 2> "$out.zlog" | grep -F -f "$WORK/patterns.txt" \
      | $RJTEST --per-entry - > "$out.jsonl" 2> "$out.log"
  else
    zcat -- "$file" 2> "$out.zlog" | grep -E -f "$WORK/gaps.txt" \
      | $RJTEST --per-entry - > "$out.jsonl" 2> "$out.log"
  fi
  echo "${PIPESTATUS[*]}" > "$out.status"
}
export -f replay
export WORK RJTEST
seq "$(wc -l < "$WORK/jobs.txt")" | xargs -P "$JOBS" -n1 bash -c 'replay "$0"'

python3 -I - "$WORK" "$RESULTS" "$SOURCES" "$STRICT" <<'PY'
import json, os, re, sys
work, results, sources, strict = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4] == '1'
SUMMARY = re.compile(r'pass (\d+), fail (\d+), notTranslated (\d+)\Z')
entries = [l.split('\t')[0] for l in open(f'{work}/entries.tsv')]
keys = ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')
res = {e: {s: dict.fromkeys(keys, 0) for s in sources} for e in entries}
errors = []


def tail(p, n=1500):
    return open(p, errors='replace').read()[-n:] if os.path.exists(p) else ''


for job in open(f'{work}/jobs.txt').read().splitlines():
    src, pas, file = job.split('\t')
    fam = os.path.basename(file)[:-len('.jsonl.gz')]
    base = f'{work}/out.{src}.{pas}.{fam}'
    path = base + '.jsonl'
    if not os.path.exists(base + '.status'):
        errors.append(f'{src}/{fam} ({pas}): replay did not run')
        continue
    zst, gst, rst = (int(x) for x in open(base + '.status').read().split())
    if zst or gst > 1 or rst > 1:
        errors.append(f'{src}/{fam} ({pas}): {file}: exit status zcat {zst}, grep {gst}, runner '
                      f'{rst}\n{tail(base + ".zlog")}{tail(base + ".log")}')
        continue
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
        errors.append(f'{src}/{fam} ({pas}): runner summary {summary}, per-entry total {total}\n'
                      f'{tail(base + ".log")}')
if errors:
    for e in errors:
        print(f'run_vectors: error: {e}', file=sys.stderr)
    if os.path.exists(results):
        os.remove(results)  # never leave results of an earlier run in place
    print(f'run_vectors: {len(errors)} replay error(s); no results written', file=sys.stderr)
    sys.exit(2)
os.makedirs(os.path.dirname(results), exist_ok=True)
with open(results + '.tmp', 'w') as f:
    for e in entries:
        f.write(json.dumps({'entry': e, **res[e]}) + '\n')
os.replace(results + '.tmp', results)
fails = nt = 0
for s in sources:
    t = {k: sum(res[e][s][k] for e in entries) for k in keys}
    fails += t['fail']
    nt += t['notTranslated'] - t['notTranslatedDecided']
    print(f'run_vectors: {s}: pass {t["pass"]:,}, fail {t["fail"]:,}, notTranslated '
          f'{t["notTranslated"]:,} ({t["notTranslatedDecided"]:,} in decided gaps) over '
          f'{sum(1 for e in entries if any(res[e][s][k] for k in keys)):,} entries')
for name in sorted(os.listdir(work)):
    if name.startswith('out.') and '.all.' in name and name.endswith('.log'):
        text = open(os.path.join(work, name)).read()
        if 'FAIL' in text or 'ERROR' in text:
            print(f'--- {name[4:-4]}\n{text[:2000]}', file=sys.stderr)
print(f'run_vectors: {len(entries)} entries -> {results}')
sys.exit(1 if fails or (strict and nt) else 0)
PY
