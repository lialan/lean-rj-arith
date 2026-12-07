#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build and lint; run the runner, generator and vector-script tests; replay the BITOP3 smoke
# vectors; then replay the upstream (V1) and oracle vectors of every entry rjtest registers.
#
# Oracle vectors (vectors/oracle) are regenerated with the seed and budget of
# inventory/oracle_vectors.manifest.json when a file is missing or differs from its hash, or the
# generator sources changed since the manifest was written; the regenerated manifest must then
# equal the committed one (generation is deterministic). Upstream
# vectors come from tools/record_tests/relink.sh && tools/record_tests/run.sh (vectors/upstream,
# or UPSTREAM_VECTORS for another checkout's copy).
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
: "${BUILD:?set BUILD to the pinned upstream build directory}"
cd "$(dirname "$0")/.."
UPSTREAM_VECTORS=$(realpath -m "${UPSTREAM_VECTORS:-vectors/upstream}")
export UPSTREAM_VECTORS
ls "$UPSTREAM_VECTORS"/*.jsonl.gz > /dev/null 2>&1 || {
  echo "ci: no upstream vectors in $UPSTREAM_VECTORS (run tools/record_tests/relink.sh and run.sh," \
    "or set UPSTREAM_VECTORS)" >&2
  exit 1
}
lake build
lake exe rjlint
lake build rjtest
python3 -I tools/tests/test_rjtest_malformed.py
python3 -I tools/tests/test_rjtest_nan.py
python3 -I tools/tests/test_run_vectors.py

# BITOP3 smoke vectors.
mkdir -p vectors build/oracle
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_bitop3.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_bitop3
build/oracle/gen_bitop3 20000 > vectors/bitop3.jsonl
lake exe rjtest vectors/bitop3.jsonl

# Oracle vectors of every entry, reproduced when missing or stale.
if ! python3 -I - <<'PY'
import hashlib, json, os, sys
sys.path.insert(0, 'tools')
import gen_vectors
m = json.load(open('inventory/oracle_vectors.manifest.json'))
if m['generator']['sources_sha256'] != gen_vectors.sources_sha256():
    sys.exit(1)
for name, f in m['files'].items():
    p = os.path.join('vectors', 'oracle', name)
    if not os.path.exists(p) or os.path.getsize(p) != f['bytes']:
        sys.exit(1)
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != f['sha256']:
        sys.exit(1)
PY
then
  read -r SEED BUDGET < <(python3 -I -c 'import json; g = json.load(open("inventory/oracle_vectors.manifest.json"))["generator"]; print(g["seed"], g["budget"])')
  python3 -I tools/gen_vectors.py --seed "$SEED" --budget "$BUDGET"
  git diff --exit-code inventory/oracle_vectors.manifest.json
fi
python3 -I tools/tests/test_gen_vectors.py

# Every vector of the entries with a registered Lean mirror.
scripts/run_vectors.sh --registered
