#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build and lint; run the runner, registry and citation tests; replay the BITOP3 smoke vectors
# (default and DPP); check the oracle vectors and run
# the generator tests; then replay the upstream (V1) and oracle vectors of every entry rjtest
# registers.
#
# Oracle vectors (vectors/oracle): `tools/gen_vectors.py --check` regenerates them when a file is
# missing or its records differ from inventory/oracle_vectors.manifest.json, or the generator
# sources changed since the manifest was written, and then requires the same records (per-file
# content hashes, records_by_entry; generation is deterministic). Upstream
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
python3 -I tools/tests/test_rjtest_outputs.py
python3 -I tools/tests/test_registry.py
python3 -I tools/tests/test_compare_int_mirrors.py
python3 -I tools/tests/test_compare_fp_mirrors.py
python3 -I tools/tests/test_compare_fp_arch_mirrors.py
python3 -I tools/tests/test_scalar_int_mirrors.py
python3 -I tools/tests/test_math_unary_mirrors.py
python3 -I tools/tests/test_scalar_fp_mirrors.py
python3 -I tools/tests/test_rjtest_scalar_int.py
python3 -I tools/tests/test_gen_integer_matrix.py
python3 -I tools/tests/test_fp_misc_mirrors.py
python3 -I tools/tests/test_check_lean_citations.py
python3 -I tools/check_lean_citations.py "$RJ"
python3 -I tools/tests/test_run_vectors.py

# BITOP3 smoke vectors.
mkdir -p vectors build/oracle
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_bitop3.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_bitop3
build/oracle/gen_bitop3 20000 > vectors/bitop3.jsonl
lake exe rjtest vectors/bitop3.jsonl
build/oracle/gen_bitop3 20000 dpp > vectors/bitop3_dpp.jsonl
lake exe rjtest vectors/bitop3_dpp.jsonl

# Register sweeps (exhaustive mov_b16, every DS_SWIZZLE offset, relative-move edges), the
# V_SWAP_B16 aliasing check (outside format v1), and the verbatim-table check.
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_register_sweeps.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_register_sweeps
for mode in mov_b16 swizzle relative; do
  build/oracle/gen_register_sweeps "$mode" > "vectors/register_$mode.jsonl"
  lake exe rjtest "vectors/register_$mode.jsonl"
done
build/oracle/gen_register_sweeps swap_b16_alias > vectors/register_swap_b16_alias.jsonl
lake env lean --run tools/tests/check_swap_alias.lean vectors/register_swap_b16_alias.jsonl
# FP16 LOG/EXP (gap G2) against the upstream FNV digests of hardware captures.
lake exe check_half_log_exp_digests
python3 -I tools/check_lean_tables.py "$RJ"
# host IEEE reference (RjArith.Float.Host) against the oracle host libm: a fixed, deterministic
# case set incl. NaN operands in every position (the generator refuses a non-fma3 libm path).
mkdir -p build/oracle
cc -O2 oracle/host_ieee/gen.c -o build/oracle/host_ieee -lm
build/oracle/host_ieee 200000 > build/oracle/host_ieee.txt
lake env lean --run oracle/host_ieee/check.lean build/oracle/host_ieee.txt

# Gap G2: RjArith.Scalar.HalfExpLog against the library's exact FP16 exp2/log2 on every input.
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_half_exp_log.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_half_exp_log
build/oracle/gen_half_exp_log > build/oracle/half_exp_log.txt
lake env lean --run tools/tests/check_half_exp_log.lean build/oracle/half_exp_log.txt

# Scalar FP: every FP16 input of the exact pseudo-scalar EXP/LOG/RCP/RSQ/SQRT rows (the "ci"
# subset of the pseudo-scalar generator), and corner vectors of the gfx1150 conversions and
# integral rounding and of MUL/FMA near the output-flush threshold.
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_scalar_pseudo.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
  -o build/oracle/gen_scalar_pseudo
for entry in $(build/oracle/gen_scalar_pseudo list); do
  build/oracle/gen_scalar_pseudo "$entry" 0 1 ci
done | lake exe rjtest -
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/gen_scalar_fp_corners.c "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" \
  -lm -o build/oracle/gen_scalar_fp_corners
build/oracle/gen_scalar_fp_corners | lake exe rjtest -

# Oracle vectors of every entry, reproduced when missing or stale, against the committed manifest
# of the full set (the default manifest must have selection null; --check enforces it).
git diff --exit-code -- inventory/oracle_vectors.manifest.json
python3 -I tools/gen_vectors.py --check
python3 -I tools/tests/test_gen_vectors.py

# Every vector of the entries with a registered Lean mirror; the translation status derived from
# the results must equal the committed inventory/lean_status.json, and the inventory (which reads
# it) must regenerate identically.
scripts/run_vectors.sh --registered
python3 -I tools/lean_status.py
git diff --exit-code -- inventory/lean_status.json
scripts/check_inventory.sh
