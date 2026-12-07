# lean-rj-arith

A pure Lean 4 re-implementation of the arithmetic semantics of rocjitsu's
`rj-arith` library (ROCm/rocm-systems, `emulation/rocjitsu/lib/arith`), meant
to be the arithmetic foundation of a Lean AMDGPU ISA semantics and
program-equivalence prover. gfx1250 (CDNA5) first, then gfx950 and gfx942.

The reference model is the pinned upstream C++ library called at the baseline
CPU level, per entry point and semantics mode. The Lean library never calls it:
the oracle lives in `oracle/` and only produces test vectors.

## Status

Phase 0 (inventory) has not started; the repository holds the plan, the survey
it is based on, and a verified seed that proves the pipeline end to end on one
entry point (`rj_arith_v_bitop3_b32_w32`: 20,000 oracle vectors match).

- [docs/SPEC.md](docs/SPEC.md): project specification (refined prompt)
- [docs/plans/2026-12-07-phase0-batch0.md](docs/plans/2026-12-07-phase0-batch0.md): step-by-step plan
- [docs/findings/2026-12-07-upstream-survey.md](docs/findings/2026-12-07-upstream-survey.md): evidence with citations

## License

MIT (`LICENSE`). Material derived from rocjitsu keeps AMD's MIT notice (`NOTICE`).

## Layout

| Path | Content |
|---|---|
| `RjArith/` | core library: Lean `Init`/`Std` only, no `Float`, no FFI |
| `RjArithLint/` | `rjlint`: rejects axioms, opaque/partial/unsafe/extern definitions, `Float`, `sorry` |
| `RjArithTest/` | `rjtest`: replays JSONL oracle vectors |
| `oracle/` | C programs linking the pinned `librj_arith.a` |
| `tools/` | inventory tools (Python stdlib); `tools/prototypes/` holds survey scripts |
| `inventory/` | `upstream.lock.json` and the Phase 0 database |

## Build (on nod)

```bash
export RJ=$HOME/rj-arith-upstream/rocm-systems/emulation/rocjitsu
export BUILD=$HOME/rj-arith-upstream/build-e74d2436
export PATH=$HOME/.elan/bin:$HOME/.local/bin:$PATH
lake build && lake exe rjlint
gcc-13 -std=c2x -O2 -I$RJ/lib/arith/include -I$RJ/lib/cpu/include oracle/gen_bitop3.c \
  $BUILD/lib/arith/src/librj_arith.a $BUILD/lib/cpu/librj_cpu.a -lm -o /tmp/gen_bitop3
mkdir -p vectors && /tmp/gen_bitop3 20000 > vectors/bitop3.jsonl
lake exe rjtest vectors/bitop3.jsonl     # pass 20000, fail 0, notTranslated 0
```
