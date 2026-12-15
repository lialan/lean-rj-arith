#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Replay the recorded upstream vectors (V1) and the generated oracle vectors through the Lean
# runner and write per-entry results.
#
# The file <family>.jsonl.gz of every selected entry's family must exist in each replayed source
# (else exit 2), and before anything is replayed every such file must match its manifest:
# inventory/upstream_vectors.manifest.json (the .gz sha256 and the record count) for upstream,
# inventory/oracle_vectors.manifest.json (the sha256 of the uncompressed records, content_sha256,
# and the record count) for oracle ($UPSTREAM_MANIFEST and $ORACLE_MANIFEST name others). A file
# the manifest does not list, or that differs or does not decompress, exits 2 naming it and removes
# $RESULTS. --no-manifest-check skips the check, for ad-hoc vector sets: the results then say
# manifest_check false, and tools/lean_status.py and tools/g4_verification.py refuse them.
#
# Each (source, pass, file) job is split into n shards, run in parallel (--jobs,
# largest first); shard k streams the whole file through
# `zcat | select_vectors.py | rjtest --verdicts -`. The selector parses every n-th JSON record
# and keeps matching entries. n is min(32, ceil(S / 16 MiB)), S
# estimating the selected uncompressed bytes: the file's uncompressed size (gzip trailer) times
# the fraction of the family's inventory entries that are selected (pass "gap": that have a
# decided-gap pair), so small files and small selections stay one shard. Every shard decompresses
# the whole file (about 7 s for the largest) while the runner's time per byte varies about 30x
# between families (mfma is the slowest); the 16 MiB target favours the slow families. --shards N
# uses N for every file. The per-entry lines of all shards are summed into $RESULTS (default
# build/vector_results.jsonl; the sums, so the file, do not depend on n), after a provenance line,
# one line per selected entry in inventory order (written only when every shard succeeded: a file
# that does not decompress, a selector error, a runner exit status other than 0 or 1, a
# malformed per-entry line, or a runner summary that disagrees with the shard's per-entry lines
# exits 2 and removes $RESULTS):
#   {"provenance": {"format": 3, "runner", "exact_nan", "inventory_sha256", "decided_gaps_sha256",
#                   "manifest_check", "manifests", "selection", "files", "verdicts", "results_sha256"}}
#   {"entry": E, "upstream": {"pass", "fail", "notTranslated", "notTranslatedDecided"},
#    "oracle": {...}}
# The provenance (tools/vector_provenance.py) names the rjtest binary that ran (its sha256), the
# entry_points.jsonl it read, the decided-gap pairs, whether the manifest check ran and against
# which manifests, the selection, and the digests of every vector file replayed (sha256 of the .gz,
# record count and sha256 of the records): with the selection they say which records each count is
# of. A source key is present when that source was replayed (zeros when it holds no record of the
# entry). notTranslatedDecided counts the notTranslated records of decided-gap (entry, mode) pairs
# (docs/SPEC.md section 11, decision 3: the G1 and G3 rows of inventory/db/gaps.jsonl) whose
# reference succeeded (out.rc 0), from a second pass ("gap") over just those records.
# Verdict strings are interleaved back into input order by source and entry. A decided gap
# is marked D only when both passes agree. results_sha256 covers the provenance and counts.
# tools/lean_status.py and tools/g4_verification.py read the results, and refuse them unless the
# provenance matches the current rjtest, inventory, gaps, manifests and vector files.
#
# Result cache: the runner output (stdout, stderr, exit status) of every shard that succeeded is
# kept in $VECTOR_CACHE/<key>.json and reused instead of replaying the shard when the whole key
# matches: the RJTEST command with each word that names a file replaced by the file's sha256 (the
# runner binary, which links the RjArith and RjArithTest objects and the Lean runtime statically,
# or an interpreter and its script) and the runner arguments (--exact-nan); the sha256 of the
# entry_points.jsonl that rjtest reads at run time ($RJTEST_INVENTORY, else
# inventory/db/entry_points.jsonl); the sha256 of the vector file; the sha256 of the pass's
# selection (the selection files: every selected entry, or every decided-gap pair); the pass; and the
# shard index and count. A failed shard is not kept. --no-cache, or an RJTEST run through lake (the
# key would not see the runner lake runs; the provenance does not name it either, so the consumers
# refuse such results), neither reads nor writes the cache. After each run the least recently used
# entries are deleted until the cache holds at most $VECTOR_CACHE_MAX_MB MiB;
# `rm -rf build/vector_cache` empties it.
#
# Usage: run_vectors.sh [--entries REGEX] [--family NAME] [--registered]
#                       [--upstream-only | --oracle-only] [--jobs N] [--shards N] [--no-cache]
#                       [--no-manifest-check] [--exact-nan] [--strict]
#   --entries REGEX      Python regular expression searched in each entry name (re.search, as
#                        tools/gen_vectors.py --entries; anchor with ^...$ for exact names)
#   --family NAME        only that family's files
#   --registered         only the entries `rjtest --list` names
#   --jobs N             shards replayed at a time (default: nproc)
#   --shards N           split every file into N shards (default: the size rule above)
#   --no-cache           replay every shard; do not read or write the result cache
#   --no-manifest-check  replay files the manifests do not describe; the results are unverified
#   --exact-nan          pass --exact-nan to rjtest
#   --strict             also exit 1 when a record is notTranslated outside the decided gaps
# Exit status: 1 when a record fails (rjtest counts malformed records as failures), 2 on usage
# or runner errors or a vector file that does not match its manifest, else 0.
# Environment: RJTEST (runner command; default: `lake build rjtest`, then .lake/build/bin/rjtest),
#   UPSTREAM_VECTORS (default vectors/upstream), ORACLE_VECTORS (default vectors/oracle),
#   UPSTREAM_MANIFEST (default inventory/upstream_vectors.manifest.json), ORACLE_MANIFEST
#   (default inventory/oracle_vectors.manifest.json), RESULTS (default build/vector_results.jsonl),
#   VECTOR_CACHE (default build/vector_cache), VECTOR_CACHE_MAX_MB (default 1024),
#   RJTEST_INVENTORY (read by rjtest).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
ENTRIES='.*' FAMILY='' REGISTERED=0 SOURCES='upstream oracle' STRICT=0 SHARDS='' USE_CACHE=1
MANIFEST_CHECK=1 EXACT_NAN=0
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
    --no-manifest-check) MANIFEST_CHECK=0; shift ;;
    --exact-nan) EXACT_NAN=1; shift ;;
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
UPSTREAM_MANIFEST=$(realpath -m "${UPSTREAM_MANIFEST:-$ROOT/inventory/upstream_vectors.manifest.json}")
ORACLE_MANIFEST=$(realpath -m "${ORACLE_MANIFEST:-$ROOT/inventory/oracle_vectors.manifest.json}")
RESULTS=$(realpath -m "${RESULTS:-$ROOT/build/vector_results.jsonl}")
CACHE=''
[ "$USE_CACHE" = 0 ] || CACHE=$(realpath -m "${VECTOR_CACHE:-$ROOT/build/vector_cache}")
if [ -z "${RJTEST:-}" ]; then
  lake build rjtest >&2
  RJTEST="$ROOT/.lake/build/bin/rjtest"
fi
RUNNER_ARGS='--verdicts -'
[ "$EXACT_NAN" = 0 ] || RUNNER_ARGS='--verdicts --exact-nan -'
# Only repository manifests attest the guard-page measurements of short operands.
if [ "$MANIFEST_CHECK" = 1 ] &&
   { [[ "$SOURCES" != *upstream* ]] || [ "$UPSTREAM_MANIFEST" = "$ROOT/inventory/upstream_vectors.manifest.json" ]; } &&
   { [[ "$SOURCES" != *oracle* ]] || [ "$ORACLE_MANIFEST" = "$ROOT/inventory/oracle_vectors.manifest.json" ]; }; then
  RUNNER_ARGS="--recorded-extents $RUNNER_ARGS"
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# Selected entries and decided-gap (entry, mode) pairs.
REGISTERED_LIST=/dev/null
if [ "$REGISTERED" = 1 ]; then
  REGISTERED_LIST=$WORK/registered.txt
  if ! $RJTEST --list > "$REGISTERED_LIST" 2> "$WORK/list.log"; then
    cat "$WORK/list.log" >&2
    echo "run_vectors: '$RJTEST --list' failed (the runner must implement --list and --verdicts)" >&2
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
with open(f'{work}/all.json', 'w') as f:
    json.dump(dict.fromkeys(sorted(names)), f)
gaps = collections.defaultdict(list)
fam_of = dict(entries)
for line in open('inventory/db/gaps.jsonl'):
    g = json.loads(line)
    if g.get('gap') in ('G1', 'G3') and g.get('entry') in names:
        gaps[g['entry']].append(g['mode'])
gap_entries = set(gaps)
gap_families = {fam_of[e] for e in gaps}
with open(f'{work}/gap.json', 'w') as f:
    json.dump(gaps, f, sort_keys=True)
with open(f'{work}/gap_families.txt', 'w') as f:
    f.writelines(x + '\n' for x in sorted(gap_families))
# Per selected family: selected entries, entries with a decided-gap pair, inventory entries.
with open(f'{work}/family_sizes.tsv', 'w') as f:
    for fam in sorted({fam for _, fam in entries}):
        sel = sum(1 for _, x in entries if x == fam)
        gsel = sum(1 for e in gap_entries if fam_of[e] == fam)
        f.write(f'{fam}\t{sel}\t{gsel}\t{family_size[fam]}\n')
print(f'run_vectors: {len(entries)} entries selected, {sum(map(len, gaps.values()))} decided-gap (entry, mode) pairs',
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

# Vector files and provenance: the digests of every file the jobs read, checked against the
# manifests unless --no-manifest-check, before anything is replayed; provenance.json is the
# provenance line of the results (tools/vector_provenance.py), and its runner digest and file
# sha256s are reused in the cache keys.
python3 -I - "$WORK" "$RJTEST" "$RUNNER_ARGS" "$MANIFEST_CHECK" "$UPSTREAM_MANIFEST" \
  "$ORACLE_MANIFEST" "$RESULTS" "$ENTRIES" "$FAMILY" "$REGISTERED" "$SOURCES" <<'PY' || exit 2
import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, 'tools')
import vector_provenance as vp
(work, rjtest, runner_args, check, up_manifest, oracle_manifest, results, regex, family,
 registered, sources) = sys.argv[1:]
check = check == '1'
manifests = {'upstream': up_manifest, 'oracle': oracle_manifest}
jobs = [l.split('\t') for l in open(f'{work}/jobs.txt').read().splitlines()]
files = sorted({(src, file) for src, _, file in jobs})
entries = [l.split('\t')[0] for l in open(f'{work}/entries.tsv')]


def digest(item):
    src, file = item
    try:
        return vp.file_digest(file) if check else {'sha256': vp.sha256_file(file)}
    except (vp.ProvenanceError, OSError) as e:
        return str(e)


problems, man_sha, loaded = [], {}, {}
if check:
    for src in sorted({src for src, _ in files}):
        try:
            with open(manifests[src]) as f:
                loaded[src] = json.load(f)
            man_sha[src] = vp.sha256_file(manifests[src])
        except (OSError, ValueError) as e:
            problems.append(f'{src} manifest {manifests[src]}: {e}')
with ThreadPoolExecutor(max(1, min(16, len(files)))) as ex:
    digests = dict(zip(files, ex.map(digest, files)))
for (src, file), d in digests.items():
    if isinstance(d, str):
        problems.append(d)
    elif src in loaded:
        problems += vp.manifest_problems(src, file, d, loaded[src], manifests[src])
if problems:
    for p in problems:
        print(f'run_vectors: {p}', file=sys.stderr)
    if os.path.exists(results):
        os.remove(results)  # never leave results of an earlier run in place
    print(f'run_vectors: {len(problems)} vector file problem(s); nothing replayed, no results '
          f'written' + (' (--no-manifest-check replays files the manifests do not describe, as '
                        'unverified results)' if check else ''), file=sys.stderr)
    sys.exit(2)
inv = os.environ.get('RJTEST_INVENTORY') or 'inventory/db/entry_points.jsonl'
names = ''.join(e + '\n' for e in entries).encode()
prov = {
    'format': vp.FORMAT,
    'runner': vp.runner_digest(rjtest.split()),  # the shell runs $RJTEST word-split, unquoted
    'exact_nan': '--exact-nan' in runner_args.split(),
    'inventory_sha256': vp.sha256_or_none(inv),
    'decided_gaps_sha256': vp.decided_gaps_sha256(vp.GAPS),
    'manifest_check': check,
    'manifests': man_sha,
    'selection': {'entries': regex, 'family': family or None, 'registered': registered == '1',
                  'sources': sources.split(), 'count': len(entries),
                  'entries_sha256': hashlib.sha256(names).hexdigest()},
    'files': {f'{src}/{os.path.basename(file)}': digests[(src, file)] for src, file in files},
}
json.dump(prov, open(f'{work}/provenance.json', 'w'))
json.dump({file: d['sha256'] for (_, file), d in digests.items()}, open(f'{work}/sha256.json', 'w'))
if check:
    print(f'run_vectors: {len(files)} vector files match the manifests', file=sys.stderr)
else:
    print(f'run_vectors: --no-manifest-check: {len(files)} vector files not checked against the '
          f'manifests; the results are unverified', file=sys.stderr)
PY

# Shards: shards.tsv line s is "<job>\t<k>\t<n>" (job = line of jobs.txt); shards.json adds the
# cache key. A cached shard's output is copied to out.<job>.<k>.{jsonl,log,status}; runs.txt lists
# the other shards, largest first.
python3 -I - "$WORK" "$RJTEST" "$RUNNER_ARGS" "$SHARDS" "$CACHE" <<'PY' || exit 2
import hashlib, json, math, os, struct, sys
work, rjtest, runner_args, shards_opt, cache = sys.argv[1:]
SHARD_BYTES, MAX_SHARDS = 16 << 20, 32
VERSION = 'run_vectors shard cache 4'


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
prov = json.load(open(f'{work}/provenance.json'))
if cache and prov['runner'] is None:
    print(f'run_vectors: result cache off: RJTEST {rjtest!r} runs lake', file=sys.stderr)
    cache = ''
if cache:
    # Each word of RJTEST that names a file stands for its contents (where the runner lives is
    # irrelevant), then the runner arguments.
    fixed = [VERSION, 'runner ' + ' '.join(prov['runner']), 'args ' + runner_args,
             'inventory ' + (prov['inventory_sha256'] or '-')]
    selection = {'all': sha256(f'{work}/all.json'), 'gap': sha256(f'{work}/gap.json')}
    file_hash = json.load(open(f'{work}/sha256.json'))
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
                for ext, text in (('jsonl', c['stdout']), ('log', c['stderr']), ('counts', c['counts']),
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

# Save the selected line numbers with the runner output, including on cache hits.
replay() {
  local job k n src pass file out
  IFS=$'\t' read -r job k n < <(sed -n "${1}p" "$WORK/shards.tsv")
  IFS=$'\t' read -r src pass file < <(sed -n "${job}p" "$WORK/jobs.txt")
  out="$WORK/out.$job.$k"
  zcat -- "$file" 2> "$out.zlog" \
    | python3 -I tools/select_vectors.py "$WORK/$pass.json" "$pass" "$k" "$n" "$out.counts" \
    | $RJTEST $RUNNER_ARGS > "$out.jsonl" 2> "$out.log"
  echo "${PIPESTATUS[*]}" > "$out.status"
}
export -f replay
export WORK RJTEST RUNNER_ARGS
xargs -r -P "$JOBS" -n1 bash -c 'replay "$0"' < "$WORK/runs.txt"

python3 -I - "$WORK" "$RESULTS" "$SOURCES" "$STRICT" "$CACHE" "$CACHE_MAX_MB" <<'PY'
import json, os, re, sys
sys.path.insert(0, 'tools')
import vector_provenance as vp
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
outcomes = {src: {e: {} for e in entries} for src in sources}
gap_outcomes = {src: {e: {} for e in entries} for src in sources}


def tail(p, n=1500):
    return open(p, errors='replace').read()[-n:] if os.path.exists(p) else ''


def store(s, base, status):
    """Keep a successful shard's output in the cache (atomically: a reader never sees half)."""
    path = f'{cache}/{s["key"]}.json'
    try:
        with open(f'{path}.{os.getpid()}.tmp', 'w') as f:
            json.dump({'key': s['keytext'], 'status': status, 'stdout': open(base + '.jsonl').read(),
                       'counts': open(base + '.counts').read(), 'stderr': open(base + '.log').read()}, f)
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
        zst, sel, rst = status
    except ValueError:
        errors.append(f'{what}: malformed exit statuses {open(base + ".status").read()!r}')
        continue
    if zst or sel or rst > 1:
        errors.append(f'{what}: {file}: exit status zcat {zst}, selector {sel}, runner '
                      f'{rst}\n{tail(base + ".zlog")}{tail(base + ".log")}')
        continue
    expected = json.load(open(base + '.counts'))
    lines = open(base + '.jsonl').read().splitlines()
    total = [0, 0, 0]
    summary = None
    for line in lines:
        if line.startswith('{'):
            try:
                r = json.loads(line, object_pairs_hook=vp.unique_fields)
                verdicts = r['verdicts']
                r = {k: r[k] for k in ('entry', 'pass', 'fail', 'notTranslated')}
            except (ValueError, KeyError, TypeError):
                errors.append(f'{what}: malformed per-entry line {line[:200]!r}')
                continue
            if r['entry'] not in res:
                errors.append(f'{what}: unexpected entry {r["entry"]}')
                continue
            indices = expected.pop(r['entry'], [])
            if any(type(r[key]) is not int or r[key] < 0 for key in keys[:3]) or \
                    not indices or not isinstance(verdicts, str) or len(indices) != len(verdicts) or \
                    [r[key] for key in keys[:3]] != [verdicts.count(v) for v in 'PFN'] or \
                    sum(r[key] for key in keys[:3]) != len(indices):
                errors.append(f'{what}: counts differ from selected records for {r["entry"]}')
                continue
            target = outcomes if pas == 'all' else gap_outcomes
            target[src][r['entry']].update(zip(indices, verdicts))
            c = res[r['entry']][src]
            if pas == 'all':
                for k in ('pass', 'fail', 'notTranslated'):
                    c[k] += r[k]
            else:
                c['notTranslatedDecided'] += r['notTranslated']
            total = [total[0] + r['pass'], total[1] + r['fail'], total[2] + r['notTranslated']]
        elif SUMMARY.match(line):
            summary = [int(x) for x in SUMMARY.match(line).groups()]
    if expected:
        errors.append(f'{what}: missing results for {len(expected)} selected entries')
    if len(errors) == nerr and (summary is None or summary != total):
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
prov = json.load(open(f'{work}/provenance.json'))
prov['verdicts'] = {src: {} for src in sources}
for src in sources if not errors else []:
    for e, trace in outcomes[src].items():
        for i, v in gap_outcomes[src][e].items():
            if trace.get(i) != v:
                errors.append(f'{src}/{e}: gap replay disagrees at line {i}')
            elif v == 'N':
                trace[i] = 'D'
        prov['verdicts'][src][e] = ''.join(trace[i] for i in sorted(trace))
if errors:
    for e in errors:
        print(f'run_vectors: error: {e}', file=sys.stderr)
    if os.path.exists(results):
        os.remove(results)  # never leave results of an earlier run in place
    print(f'run_vectors: {len(errors)} replay error(s); no results written', file=sys.stderr)
    sys.exit(2)
os.makedirs(os.path.dirname(results), exist_ok=True)
with open(results + '.tmp', 'w') as f:
    rows = [{'entry': e, **res[e]} for e in entries]
    prov['results_sha256'] = vp.results_digest(prov, rows)
    f.write(json.dumps({'provenance': prov}) + '\n')
    for row in rows:
        f.write(json.dumps(row) + '\n')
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
