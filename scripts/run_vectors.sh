#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Replay the recorded upstream vectors (V1) and the generated oracle vectors through the Lean
# runner and write per-entry results.
#
# The file <family>.jsonl.gz of every selected entry's family must exist in each replayed source
# (else exit 2). Each (source, pass, file) job is split into n shards, run in parallel (--jobs,
# largest first); shard k streams the whole file through
# `zcat | grep | awk 'NR % n == k' | rjtest --per-entry -` (no awk when n is 1): grep keeps the
# records of the selected entries, awk every n-th of those. n is min(32, ceil(S / 16 MiB)), S
# estimating the selected uncompressed bytes: the file's uncompressed size (gzip trailer) times
# the fraction of the family's inventory entries that are selected (pass "gap": that have a
# decided-gap pair), so small files and small selections stay one shard. Every shard decompresses
# the whole file (about 7 s for the largest) while the runner's time per byte varies about 30x
# between families (mfma is the slowest); the 16 MiB target favours the slow families. --shards N
# uses N for every file. The per-entry lines of all shards are summed into $RESULTS (default
# build/vector_results.jsonl; the sums, so the file, do not depend on n), one line per selected
# entry in inventory order (written only when every shard succeeded: a file that does not
# decompress, a grep or awk error, a runner exit status other than 0 or 1, a malformed per-entry
# line, or a runner summary that disagrees with the shard's per-entry lines exits 2 and removes
# $RESULTS):
#   {"entry": E, "upstream": {"pass", "fail", "notTranslated", "notTranslatedDecided"},
#    "oracle": {...}}
# A source key is present when that source was replayed (zeros when it holds no record of the
# entry). notTranslatedDecided counts the notTranslated records of decided-gap (entry, mode) pairs
# (docs/SPEC.md section 11, decision 3: the G1 and G3 rows of inventory/db/gaps.jsonl) whose
# reference succeeded (out.rc 0), from a second pass ("gap") over just those records.
# tools/lean_status.py reads the results.
#
# Result cache: the runner output (stdout, stderr, exit status) of every shard that succeeded is
# kept in $VECTOR_CACHE/<key>.json and reused instead of replaying the shard when the whole key
# matches: the RJTEST command with each word that names a file replaced by the file's sha256 (the
# runner binary, which links the RjArith and RjArithTest objects and the Lean runtime statically,
# or an interpreter and its script); the sha256 of the entry_points.jsonl that rjtest reads at run
# time ($RJTEST_INVENTORY, else inventory/db/entry_points.jsonl); the sha256 of the vector file;
# the sha256 of the pass's selection (the grep patterns: every selected entry, or every decided-gap
# pair); the pass; and the shard index and count. A failed shard is not kept. --no-cache, or an
# RJTEST run through lake (the key would not see the runner lake runs), neither reads nor writes
# the cache. After each run the least recently used entries are deleted until the cache holds at
# most $VECTOR_CACHE_MAX_MB MiB; `rm -rf build/vector_cache` empties it.
#
# Usage: run_vectors.sh [--entries REGEX] [--family NAME] [--registered]
#                       [--upstream-only | --oracle-only] [--jobs N] [--shards N] [--no-cache]
#                       [--strict]
#   --entries REGEX  Python regular expression searched in each entry name (re.search, as
#                    tools/gen_vectors.py --entries; anchor with ^...$ for exact names)
#   --family NAME    only that family's files
#   --registered     only the entries `rjtest --list` names
#   --jobs N         shards replayed at a time (default: nproc)
#   --shards N       split every file into N shards (default: the size rule above)
#   --no-cache       replay every shard; do not read or write the result cache
#   --strict         also exit 1 when a record is notTranslated outside the decided gaps
# Exit status: 1 when a record fails (rjtest counts malformed records as failures), 2 on usage
# or runner errors, else 0.
# Environment: RJTEST (runner command; default: `lake build rjtest`, then .lake/build/bin/rjtest),
#   UPSTREAM_VECTORS (default vectors/upstream), ORACLE_VECTORS (default vectors/oracle),
#   RESULTS (default build/vector_results.jsonl), VECTOR_CACHE (default build/vector_cache),
#   VECTOR_CACHE_MAX_MB (default 1024), RJTEST_INVENTORY (read by rjtest).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
ENTRIES='.*' FAMILY='' REGISTERED=0 SOURCES='upstream oracle' STRICT=0 SHARDS='' USE_CACHE=1
JOBS=$(nproc)
usage() { sed -n '/^# Usage:/,/^#   --strict/p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
die() { echo "run_vectors: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case $1 in
    --entries | --family | --jobs | --shards)
      [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs an argument"
      case $1 in
        --entries) ENTRIES=$2 ;;
        --family) FAMILY=$2 ;;
        --jobs) [[ $2 =~ ^[1-9][0-9]*$ ]] || die "--jobs needs a positive integer, not '$2'"; JOBS=$2 ;;
        --shards) [[ $2 =~ ^[1-9][0-9]*$ ]] || die "--shards needs a positive integer, not '$2'"; SHARDS=$2 ;;
      esac
      shift 2 ;;
    --registered) REGISTERED=1; shift ;;
    --upstream-only) SOURCES=upstream; shift ;;
    --oracle-only) SOURCES=oracle; shift ;;
    --no-cache) USE_CACHE=0; shift ;;
    --strict) STRICT=1; shift ;;
    -h | --help) usage ;;
    *) echo "run_vectors: unknown argument '$1'" >&2; usage ;;
  esac
done
CACHE_MAX_MB=${VECTOR_CACHE_MAX_MB:-1024}
[[ $CACHE_MAX_MB =~ ^[0-9]+$ ]] || die "VECTOR_CACHE_MAX_MB needs a nonnegative integer, not '$CACHE_MAX_MB'"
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
CACHE=''
[ "$USE_CACHE" = 0 ] || CACHE=$(realpath -m "${VECTOR_CACHE:-$ROOT/build/vector_cache}")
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
python3 -I - "$ENTRIES" "$FAMILY" "$REGISTERED" "$REGISTERED_LIST" "$WORK" <<'PY' || exit 2
import collections, json, re, sys
regex, family, registered, reg_list, work = sys.argv[1:]
reg = {l.strip() for l in open(reg_list) if l.strip()} if registered == '1' else None
entries = []
family_size = collections.Counter()
for line in open('inventory/db/entry_points.jsonl'):
    r = json.loads(line)
    if r['category'] != 'arithmetic':
        continue
    family_size[r['family']] += 1
    if not re.search(regex, r['entry']):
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
gap_families, gaps, gap_entries = set(), [], set()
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
        gap_entries.add(g['entry'])
with open(f'{work}/gaps.txt', 'w') as f:
    f.writelines(p + '\n' for p in sorted(set(gaps)))
with open(f'{work}/gap_families.txt', 'w') as f:
    f.writelines(x + '\n' for x in sorted(gap_families))
# Per selected family: selected entries, entries with a decided-gap pair, inventory entries.
with open(f'{work}/family_sizes.tsv', 'w') as f:
    for fam in sorted({fam for _, fam in entries}):
        sel = sum(1 for _, x in entries if x == fam)
        gsel = sum(1 for e in gap_entries if fam_of[e] == fam)
        f.write(f'{fam}\t{sel}\t{gsel}\t{family_size[fam]}\n')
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

# Shards: shards.tsv line s is "<job>\t<k>\t<n>" (job = line of jobs.txt); shards.json adds the
# cache key. A cached shard's output is copied to out.<job>.<k>.{jsonl,log,status}; runs.txt lists
# the other shards, largest first.
python3 -I - "$WORK" "$RJTEST" "$SHARDS" "$CACHE" <<'PY' || exit 2
import hashlib, json, math, os, shutil, struct, sys
from concurrent.futures import ThreadPoolExecutor
work, rjtest, shards_opt, cache = sys.argv[1:]
SHARD_BYTES, MAX_SHARDS = 16 << 20, 32
VERSION = 'run_vectors shard cache 1'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


jobs = [l.split('\t') for l in open(f'{work}/jobs.txt').read().splitlines()]
sizes = {}
for line in open(f'{work}/family_sizes.tsv'):
    fam, *counts = line.split('\t')
    sizes[fam] = [int(x) for x in counts]
words = rjtest.split()  # the shell runs $RJTEST word-split, unquoted
if cache and os.path.basename(words[0]) == 'lake':
    print(f'run_vectors: result cache off: RJTEST {rjtest!r} runs lake', file=sys.stderr)
    cache = ''
if cache:
    # Each word that names a file stands for its contents (where the runner lives is irrelevant).
    runner = []
    for i, w in enumerate(words):
        p = shutil.which(w) if i == 0 else w
        runner.append(f'file:{sha256(p)}' if p and os.path.isfile(p) else f'arg:{w}')
    inv = os.environ.get('RJTEST_INVENTORY', 'inventory/db/entry_points.jsonl')
    fixed = [VERSION, 'runner ' + ' '.join(runner),
             'inventory ' + (sha256(inv) if os.path.isfile(inv) else '-')]
    selection = {'all': sha256(f'{work}/patterns.txt'), 'gap': sha256(f'{work}/gaps.txt')}
    files = sorted({file for _, _, file in jobs})
    with ThreadPoolExecutor(8) as ex:
        file_hash = dict(zip(files, ex.map(sha256, files)))
    try:
        os.makedirs(cache, exist_ok=True)
    except OSError as e:
        print(f'run_vectors: result cache off: {e}', file=sys.stderr)
        cache = ''


def selected_bytes(file, pas):
    """Estimated uncompressed bytes of the selected records of a file."""
    sel, gap_sel, total = sizes[os.path.basename(file)[:-len('.jsonl.gz')]]
    with open(file, 'rb') as f:
        gz = f.seek(0, 2)
        raw = 0
        if gz >= 18:
            f.seek(-4, 2)
            raw = struct.unpack('<I', f.read(4))[0]  # ISIZE: uncompressed size mod 2^32
    return max(raw, gz) * (sel if pas == 'all' else gap_sel) / max(total, 1)


shards, runs = [], []
for j, (src, pas, file) in enumerate(jobs, 1):
    est = selected_bytes(file, pas)
    n = int(shards_opt) if shards_opt else max(1, min(MAX_SHARDS, math.ceil(est / SHARD_BYTES)))
    for k in range(n):
        s = {'job': j, 'k': k, 'n': n, 'key': None, 'keytext': None, 'cached': False}
        shards.append(s)
        if cache:
            s['keytext'] = '\n'.join(fixed + [f'vectors {file_hash[file]}',
                                              f'selection {selection[pas]}', f'pass {pas}',
                                              f'shard {k}/{n}'])
            s['key'] = hashlib.sha256(s['keytext'].encode()).hexdigest()
            path = f'{cache}/{s["key"]}.json'
            try:
                c = json.load(open(path))
                if c['key'] != s['keytext']:
                    raise ValueError('key mismatch')
                base = f'{work}/out.{j}.{k}'
                for ext, text in (('jsonl', c['stdout']), ('log', c['stderr']),
                                  ('status', ' '.join(map(str, c['status'])) + '\n')):
                    with open(f'{base}.{ext}', 'w') as f:
                        f.write(text)
                os.utime(path)  # least recently used goes first
                s['cached'] = True
                continue
            except FileNotFoundError:
                pass
            except (OSError, ValueError, KeyError, TypeError) as e:
                print(f'run_vectors: ignoring cache entry {path}: {e}', file=sys.stderr)
        runs.append((-est / n, len(shards)))
with open(f'{work}/shards.tsv', 'w') as f:
    f.writelines(f'{s["job"]}\t{s["k"]}\t{s["n"]}\n' for s in shards)
json.dump(shards, open(f'{work}/shards.json', 'w'))
with open(f'{work}/runs.txt', 'w') as f:
    f.writelines(f'{line}\n' for _, line in sorted(runs))
hits = sum(s['cached'] for s in shards)
print(f'run_vectors: {len(jobs)} jobs in {len(shards)} shards: {len(runs)} to replay, {hits} cached'
      + ('' if cache else ' (cache off)'), file=sys.stderr)
PY

# Shard s (line s of shards.tsv) writes out.<job>.<k>.{jsonl,log,zlog,status}; status holds the
# exit codes of zcat, grep, awk (0 without awk) and the runner.
replay() {
  local job k n src pass file out sel
  IFS=$'\t' read -r job k n < <(sed -n "${1}p" "$WORK/shards.tsv")
  IFS=$'\t' read -r src pass file < <(sed -n "${job}p" "$WORK/jobs.txt")
  out="$WORK/out.$job.$k"
  if [ "$pass" = all ]; then sel=(-F -f "$WORK/patterns.txt"); else sel=(-E -f "$WORK/gaps.txt"); fi
  if [ "$n" = 1 ]; then
    zcat -- "$file" 2> "$out.zlog" | grep "${sel[@]}" \
      | $RJTEST --per-entry - > "$out.jsonl" 2> "$out.log"
    local st=("${PIPESTATUS[@]}")
    echo "${st[0]} ${st[1]} 0 ${st[2]}" > "$out.status"
  else
    zcat -- "$file" 2> "$out.zlog" | grep "${sel[@]}" | awk -v k="$k" -v n="$n" 'NR % n == k' \
      | $RJTEST --per-entry - > "$out.jsonl" 2> "$out.log"
    echo "${PIPESTATUS[*]}" > "$out.status"
  fi
}
export -f replay
export WORK RJTEST
xargs -r -P "$JOBS" -n1 bash -c 'replay "$0"' < "$WORK/runs.txt"

python3 -I - "$WORK" "$RESULTS" "$SOURCES" "$STRICT" "$CACHE" "$CACHE_MAX_MB" <<'PY'
import json, os, re, sys
work, results, sources, strict = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4] == '1'
cache, cache_max = sys.argv[5], int(sys.argv[6]) << 20
SUMMARY = re.compile(r'pass (\d+), fail (\d+), notTranslated (\d+)\Z')
entries = [l.split('\t')[0] for l in open(f'{work}/entries.tsv')]
keys = ('pass', 'fail', 'notTranslated', 'notTranslatedDecided')
res = {e: {s: dict.fromkeys(keys, 0) for s in sources} for e in entries}
errors = []
jobs = [l.split('\t') for l in open(f'{work}/jobs.txt').read().splitlines()]
shards = json.load(open(f'{work}/shards.json'))
cache_errors = []


def tail(p, n=1500):
    return open(p, errors='replace').read()[-n:] if os.path.exists(p) else ''


def store(s, base, status):
    """Keep a successful shard's output in the cache (atomically: a reader never sees half)."""
    path = f'{cache}/{s["key"]}.json'
    try:
        with open(f'{path}.{os.getpid()}.tmp', 'w') as f:
            json.dump({'key': s['keytext'], 'status': status, 'stdout': open(base + '.jsonl').read(),
                       'stderr': open(base + '.log').read()}, f)
        os.replace(f'{path}.{os.getpid()}.tmp', path)
    except OSError as e:
        cache_errors.append(str(e))


for s in shards:
    src, pas, file = jobs[s['job'] - 1]
    fam = os.path.basename(file)[:-len('.jsonl.gz')]
    what = f'{src}/{fam} ({pas}' + (f', shard {s["k"] + 1}/{s["n"]})' if s['n'] > 1 else ')')
    base = f'{work}/out.{s["job"]}.{s["k"]}'
    nerr = len(errors)
    if not os.path.exists(base + '.status'):
        errors.append(f'{what}: replay did not run')
        continue
    try:
        status = [int(x) for x in open(base + '.status').read().split()]
        zst, gst, ast, rst = status
    except ValueError:
        errors.append(f'{what}: malformed exit statuses {open(base + ".status").read()!r}')
        continue
    if zst or gst > 1 or ast or rst > 1:
        errors.append(f'{what}: {file}: exit status zcat {zst}, grep {gst}, awk {ast}, runner '
                      f'{rst}\n{tail(base + ".zlog")}{tail(base + ".log")}')
        continue
    lines = open(base + '.jsonl').read().splitlines()
    total = [0, 0, 0]
    summary = None
    for line in lines:
        if line.startswith('{'):
            try:
                r = json.loads(line)
                r = {k: r[k] for k in ('entry', 'pass', 'fail', 'notTranslated')}
            except (ValueError, KeyError, TypeError):
                errors.append(f'{what}: malformed per-entry line {line[:200]!r}')
                continue
            if r['entry'] not in res:
                errors.append(f'{what}: unexpected entry {r["entry"]}')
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
        errors.append(f'{what}: runner summary {summary}, per-entry total {total}\n'
                      f'{tail(base + ".log")}')
    if s['key'] and not s['cached'] and len(errors) == nerr:
        store(s, base, status)
if any(s['key'] for s in shards):
    if cache_errors:
        print(f'run_vectors: warning: {len(cache_errors)} shard(s) not cached: {cache_errors[0]}',
              file=sys.stderr)
    # Keep at most cache_max bytes: delete the least recently used (oldest mtime) entries first.
    files = []
    for e in os.scandir(cache):
        try:
            if e.is_file():
                st = e.stat()
                files.append((st.st_mtime, st.st_size, e.path))
        except FileNotFoundError:
            pass
    size = sum(sz for _, sz, _ in files)
    for _, sz, path in sorted(files):
        if size <= cache_max:
            break
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        size -= sz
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
# The runner's failure lines (at most --max-failures per shard) of each "all" job, shards in order.
for j, (src, pas, file) in sorted(enumerate(jobs, 1), key=lambda x: (x[1][0], x[1][2])):
    if pas == 'all':
        text = ''.join(open(f'{work}/out.{j}.{s["k"]}.log').read() for s in shards if s['job'] == j)
        if 'FAIL' in text or 'ERROR' in text:
            print(f'--- {src}.all.{os.path.basename(file)[:-len(".jsonl.gz")]}\n{text[:2000]}',
                  file=sys.stderr)
print(f'run_vectors: {len(entries)} entries -> {results}')
sys.exit(1 if fails or (strict and nt) else 0)
PY
