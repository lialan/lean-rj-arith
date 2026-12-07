#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run the inventory tests that need no rebuild, then validate the database and reports, including
# a regeneration of the derived tables and reports into a temporary directory (diffed against the
# committed files). Needs RJ (emulation/rocjitsu of the pinned checkout). The gfx1250 join test
# runs under the amdisa generator environment when it exists.
set -euo pipefail
: "${RJ:?set RJ to emulation/rocjitsu of the pinned rocm-systems checkout}"
cd "$(dirname "$0")/.."
DB=inventory/db
AMDISA_PY="${AMDISA_PY:-$HOME/venv-amdisa-gen/bin/python}"
[ -x "$AMDISA_PY" ] || AMDISA_PY=python3
python3 -I tools/tests/test_discover_api.py "$DB/entry_points.jsonl"
python3 -I tools/tests/test_resolve_impl.py "$DB/impl.jsonl"
python3 -I tools/tests/test_ir_callgraph.py "$DB/functions.jsonl" "$DB/closure.jsonl"
python3 -I tools/tests/test_probe.py "$DB"
python3 -I tools/tests/test_dynamic_closure.py "$DB"
"$AMDISA_PY" -I tools/tests/test_gfx1250_join.py "$DB/gfx1250_instructions.jsonl" \
  "$DB/discrepancies/M7.jsonl"
python3 -I tools/tests/test_inventory_mapping.py "$DB"
python3 -I tools/validate_inventory.py inventory --regenerate
