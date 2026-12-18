#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build and lint; run the runner, registry and citation tests; replay the BITOP3 smoke vectors
# (default and DPP); check the oracle vectors and run
# the generator tests; then replay the upstream (V1) and oracle vectors of every entry rjtest
# registers, and check the G4 NaN-input verification derived from that replay.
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
[[ $(cat lean-toolchain) == leanprover/lean4:v4.37.0 ]]
[[ $(lean --githash) == 8ace68f13a4e75a6379035dc8cb6366221ca8c1d ]]
python3 -I - <<'PYTHON'
import json
manifest = json.load(open("lake-manifest.json"))
if manifest["name"].strip("«»") != "lean-rj-arith" or manifest["packages"] != []:
    raise SystemExit("unexpected Lake manifest")
if json.load(open("inventory/upstream.lock.json"))["toolchain"]["lean"] != open("lean-toolchain").read().strip():
    raise SystemExit("upstream lock and lean-toolchain disagree")
PYTHON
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
python3 -I tools/tests/test_rjtest_exact_nan.py
python3 -I tools/tests/test_rjtest_outputs.py
python3 -I tools/tests/test_registry.py
python3 -I tools/tests/test_compare_int_mirrors.py
python3 -I tools/tests/test_compare_fp_mirrors.py
python3 -I tools/tests/test_compare_fp_arch_mirrors.py
python3 -I tools/tests/test_fp_fma_div_mirrors.py
python3 -I tools/tests/test_graphics_mirrors.py
python3 -I tools/gen/graphics_mirrors.py "$RJ" --check
python3 -I tools/tests/test_fp_half_mirrors.py
python3 -I tools/tests/test_conversion_lowp_mirrors.py
python3 -I tools/tests/test_scalar_int_mirrors.py
python3 -I tools/tests/test_math_unary_mirrors.py
python3 -I tools/tests/test_math_b_mirrors.py
python3 -I tools/tests/test_conversion_basic_mirrors.py
python3 -I tools/tests/test_wmma1250_mirrors.py
python3 -I tools/gen/wmma1250_mirrors.py "$RJ" --check
python3 -I tools/tests/test_scalar_fp_mirrors.py
python3 -I tools/tests/test_rjtest_scalar_int.py
python3 -I tools/tests/test_gen_integer_matrix.py
python3 -I tools/tests/test_gen_matrix_dot_fp.py
python3 -I tools/tests/test_fp_misc_mirrors.py
python3 -I tools/tests/test_dual_mirrors.py
python3 -I tools/tests/test_fp64_mirrors.py
python3 -I tools/tests/test_mfma_fp_mirrors.py
python3 -I tools/tests/test_check_lean_citations.py
# Every `Upstream:` citation resolves, and the text it cites matches
# inventory/upstream_citations.manifest.json (after reviewing new or changed cited text, e.g. on a
# re-pin or a merge that adds citations: `python3 tools/check_lean_citations.py "$RJ" --update`).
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
# Exhaustive basic conversions (oracle/exhaustive/conversion_basic.c through
# scripts/run_exhaustive.sh), smoke subset: a 4-bit, an 8-bit and a 16-bit entry and an older-CDNA
# `_gfx9` wrapper. All 110: `scripts/run_exhaustive.sh build/oracle/conversion_basic`.
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/exhaustive/conversion_basic.c "$BUILD/lib/arith/src/librj_arith.a" \
  "$BUILD/lib/cpu/librj_cpu.a" -lm -o build/oracle/conversion_basic
scripts/run_exhaustive.sh build/oracle/conversion_basic rj_arith_v_cvt_off_f32_i4_w64 \
  rj_arith_v_sat_pk4_i4_i8_w32 rj_arith_v_cvt_norm_i16_f16_w64 rj_arith_v_cvt_f32_f16_w64_gfx9
# The other exhaustive harnesses through scripts/run_exhaustive.sh: V_NOT_B16, FP16 FREXP_EXP and
# the scalar 16-bit immediates in full (seconds each); FP16 unary math (a rounding, a SQRT and a
# gfx908 entry) and math-b 16-bit (a gfx942 RCP, a gfx908 SIN taking its controls in `mode` and a
# gfx1250 BF16 EXP) smoke subsets, every pass. One harness in full: `scripts/run_exhaustive.sh
# build/oracle/HARNESS`; every harness in full: `scripts/run_exhaustive_all.sh` (minutes).
for src in oracle/exhaustive/not_b16.c oracle/exhaustive/frexp_exp_i16_f16.c \
  oracle/gen_scalar_exhaustive.c oracle/exhaustive/math_unary_f16.c \
  oracle/exhaustive/math_b_f16.c; do
  gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" "$src" \
    "$BUILD/lib/arith/src/librj_arith.a" "$BUILD/lib/cpu/librj_cpu.a" -lm \
    -o "build/oracle/$(basename "$src" .c)"
done
scripts/run_exhaustive.sh build/oracle/not_b16
scripts/run_exhaustive.sh build/oracle/frexp_exp_i16_f16
scripts/run_exhaustive.sh build/oracle/gen_scalar_exhaustive
scripts/run_exhaustive.sh build/oracle/math_unary_f16 rj_arith_v_rndne_f16_w64_gfx12 \
  rj_arith_v_sqrt_f16_w32_gfx12 rj_arith_v_frexp_mant_f16_w32_gfx908
scripts/run_exhaustive.sh build/oracle/math_b_f16 rj_arith_v_rcp_f16_w64_gfx942 \
  rj_arith_v_sin_f16_w32_gfx908 rj_arith_v_exp_bf16_w32_gfx1250
# Exhaustive low-precision conversions (oracle/exhaustive/conv_lowp.c), smoke subset: an FP8 and
# an FP16 widening, a gfx1250 wide widening and a stochastic narrowing. All 140 (about 14M
# records): `scripts/run_exhaustive.sh --strict build/oracle/conv_lowp`.
gcc-13 -std=c2x -O2 -Wall -Werror -I"$RJ/lib/arith/include" -I"$RJ/lib/cpu/include" \
  oracle/exhaustive/conv_lowp.c "$BUILD/lib/arith/src/librj_arith.a" \
  "$BUILD/lib/cpu/librj_cpu.a" -lm -o build/oracle/conv_lowp
scripts/run_exhaustive.sh --strict build/oracle/conv_lowp rj_arith_v_cvt_f32_fp8_w32_gfx950 \
  rj_arith_v_cvt_f16_bf8_w64 rj_arith_v_cvt_scale_pk8_f16_fp4_w32_gfx1250 \
  rj_arith_v_cvt_scalef32_sr_pk8_fp8_f32_w32_gfx1250
# FP16 LOG/EXP (gap G2) against the upstream FNV digests of hardware captures.
lake exe check_half_log_exp_digests
# The decode-once multiply-add step of the gfx1250 WMMA kernels against the reference step in
# compiled code (proved equal: MulAddOrder.stepDec_eq).
lake exe check_wmma1250_fastpath
python3 -I tools/tests/test_check_lean_tables.py
python3 -I tools/check_lean_tables.py "$RJ"
# host IEEE reference (RjArith.Float.Host) against the oracle host libm: a fixed, deterministic
# case set incl. NaN operands in every position (the generator refuses a non-fma3 libm path).
mkdir -p build/oracle
cc -O2 oracle/host_ieee/gen.c -o build/oracle/host_ieee -lm
build/oracle/host_ieee 200000 > build/oracle/host_ieee.txt
lake env lean --run oracle/host_ieee/check.lean build/oracle/host_ieee.txt
# Host operand orders of the pinned library's fmaf/fma, `*` and `+` calls (gap G4) against the
# binary-observed definitions of the FMA, mixed and division kernels.
oracle/fma_argorder/check.sh
# Host fmaf/fma operand orders of the gfx1250 WMMA/SWMMAC baseline paths (gap G4) against the
# binary-observed orders the Lean kernels hard-code.
oracle/fma_argorder_wmma1250/check.sh
# NaN orders of the gfx950 FP32/FP64 MFMA Compatibility reductions (gap G4) against the
# binary-observed rules the Lean kernels hard-code.
oracle/fma_order_mfma_gfx950/check.sh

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
# Every exhaustive candidate has a harness in oracle/exhaustive/manifest.json (or is pending
# with its unit, or exempt) and every harness lists its manifest entries. The full run:
# `scripts/run_exhaustive_all.sh --report oracle/exhaustive/status.md`.
python3 -I tools/tests/test_exhaustive_coverage.py
python3 -I tools/exhaustive_coverage.py --check

# Oracle vectors of every entry, reproduced when missing or stale, against the committed manifest
# of the full set (the default manifest must have selection null; --check enforces it).
git diff --exit-code -- inventory/oracle_vectors.manifest.json
# The manifest fingerprints every input of the generator (generator.inputs_sha256: its code files
# and the inventory fields it reads); a changed input regenerates and fails (exit 1) even when the
# records are identical, until the regenerated manifest (build/oracle/gen/check.manifest.json) is
# committed. The input lists themselves are checked by test_gen_vectors.py (items 9 and 10).
python3 -I tools/gen_vectors.py --check
python3 -I tools/tests/test_gen_vectors.py
# Aliasing configurations (oracle/alias): a smoke run of a few entries per family in every
# configuration their family allows, against the functional prediction from separate storage
# (known mismatches in oracle/alias/classification.json), plus the modelled configurations (the
# aliased swaps), whose aliased calls `lake exe check_alias_rules` checks against the Lean
# aliased-call mirrors; then the enumeration test. The full run (seconds):
# `python3 oracle/alias/alias_check.py --report oracle/alias/status.md`.
python3 -I oracle/alias/alias_check.py --smoke
python3 -I tools/tests/test_alias_check.py --harness build/oracle/alias/alias_check

# The replay-verification audit cases on the real corpus: run_vectors.sh refuses vector files that
# differ from the manifests (P97), and lean_status.py and g4_verification.py refuse results whose
# provenance does not match the current runner, manifests and files (P98).
python3 -I tools/tests/test_replay_provenance.py
# Every vector of the entries with a registered Lean mirror; the translation status derived from
# the results must equal the committed inventory/lean_status.json, and the inventory (which reads
# it) must regenerate identically. run_vectors.sh checks every vector file against its manifest
# first, and reuses the shard results it cached for the same rjtest binary, entry_points.jsonl,
# vector files and selection (an earlier replay of this build); the results carry their
# provenance, which lean_status.py and g4_verification.py check.
scripts/run_vectors.sh --registered
python3 -I tools/lean_status.py
git diff --exit-code -- inventory/lean_status.json
# The bit-exact G4 rows (modes 2 and 3) verified by NaN-input oracle records of this replay must
# equal the committed inventory/g4_verification.json (which the inventory reads).
python3 -I tools/tests/test_g4_verification.py
python3 -I tools/g4_verification.py --check
scripts/check_inventory.sh
