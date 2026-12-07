# Vector format v1

Format v1 is the canonical format of every oracle and test vector in this repository: the
generated oracle vectors (`oracle/gen_bitop3.c` → `vectors/bitop3.jsonl`), the recorded
upstream test calls (`tools/record_tests/` → `vectors/upstream/<family>.jsonl.gz`), and the
vectors of later tasks. `lake exe rjtest FILE...` replays uncompressed files
(`RjArithTest/Vectors.lean`).

## Line

One JSON object per line, keys in this order:

```json
{"v": 1, "entry": "rj_arith_v_bitop3_b32_w32", "flags": "0x20000", "instruction_flags": "0xe8",
 "exec": "0xffff00ff",
 "in": {"d": [["0x0", ...]], "a": [["0x1", ...]], "b": [[...]], "c": [[...]]},
 "out": {"rc": 0, "d": [["0x1", ...]]},
 "src": {"test": "rj_arith_integer_boolean_test:IntegerBitop3B32W32.Arithmetic",
         "cpu_level_in_test": 2, "baseline_matches_test": true,
         "extents": {"d": 1, "a": 1, "b": 1, "c": 1}}}
```

| Key | Content |
|---|---|
| `v` | `1` |
| `entry` | public entry point name |
| `flags` | the `flags` argument of the reference call. Reference vectors are computed at CPU level 0, so bits 3..0 are 0; the semantics mode is bits 18..16 |
| `instruction_flags` | the `instruction_flags` argument; present iff the entry point has that parameter |
| `exec` | the EXEC argument (32 or 64 bits); present iff the entry point has an EXEC parameter |
| `in` | every input operand, and the contents of every output operand before the call |
| `out` | `rc`, and when `rc` is 0 every output operand after the call; on error only `rc` |
| `src` | provenance (below) |

The reference is `R(e, m)` of [SPEC §3](SPEC.md): the pinned upstream library called at CPU
level 0, with every operand in its own storage (no aliasing between operands).

## Values

All numbers are lowercase hexadecimal strings with a `0x` prefix and no leading zeros
(`"0x0"`, `"0x3f800000"`). Operands are keyed by their C parameter name.

| Parameter | Encoding |
|---|---|
| VGPR operand (`uint32_t *const *`, `const uint32_t *const *`) | list of VGPRs, each a list of lane words: 32 lanes for `_w32`, 64 for `_w64` entry points (`[["0x..", ...], ...]`). One-VGPR operands are one-element lists |
| value parameter (`uint16_t`/`uint32_t`/`uint64_t`, e.g. `controls`, `mode`, `literal`, `selector`, `a_count`, `m0`) | hex string in `in` |
| pointer to one scalar (`uint32_t *`/`uint64_t *` carry, condition masks, SCC, `d` of compares, MODE) | hex string of the pointee |
| status pointer (`trapsts`, `excp_flag_user`, CDNA `fp_status`/`state`) | hex string; present in `in` and `out` only in modes 3 and 7 (modes 0..2 never access status storage; the recorder would include an access it observed and count it in the manifest) |
| element array (per-lane arrays behind `uint32_t *`: `d` of `V_PERM_B32` uniform, `V_CNDMASK` in place, `V_ADD_LSHL` scalar/vector; SGPR files of `S_MOVREL*`; `const uint32_t *` inputs such as `scale_a`, `scale_b`) | list of hex strings |
| struct (`rj_arith_bvh_controls`, `rj_arith_image_lod_controls`) | object of named hex fields; `float`/`double` fields are their bit patterns, array fields are lists |
| struct array (`rj_arith_bvh_ray` per lane, `rj_arith_image_gradients` per quad) | list of such objects |
| BVH `nodes` (`const void *`) | flat list of 32-bit words; `node_stride` bytes per record |
| null pointer | `null` (upstream tests pass null pointers to check that validation errors, and EXEC = 0 where allowed, return before operand access) |

Structure field names follow `rj_arith_graphics.h` and `image_footprint.h`: rays
`origin`, `direction`, `inverse` (lists of 3), `extent`, `flags`, `node_type`; BVH controls
`grow`, `sort`, `sort_enabled`, `barycentrics`, `pointer_flags`; gradients `dx`, `dy` (lists
of 3 doubles), `rounding` (list of 4), `unbounded`; LOD controls `extents` (list of 3),
`dimensions`, `max_anisotropy`, `bias`, `min_lod`, `max_lod`, `resident_min_lod`,
`first_level`, `last_level`, `mip_filter`, `perf_mip`, `perf_mod`.

## Extents

The number of VGPRs or elements of a pointer operand is its extent. Recorded vectors start
from the M8 extent of the operand (`inventory/db/entry_modes.jsonl`, maximized over modes:
read extents for inputs, write and output-read extents for outputs, one element for scalars
and status) and grow it whenever the reference execution touches a guard page beyond it;
`d_count`/`a_count` bound register-file operands. An output has the same extent in `in` and
`out`. BVH `nodes` extents count `node_stride`-byte records. Because the start is the default-control extent, an operand may carry VGPRs that a
particular call does not access (for example FP4/FP6 formats of the F8F6F4 matrix
instructions); the reference does not depend on them. `src.extents` gives the extents used.

## Provenance (`src`)

Recorded upstream test calls (`tools/record_tests/`):

| Key | Content |
|---|---|
| `test` | `"<test binary>:<Suite.Name>"` of the first call with these inputs; `<none>` outside a test |
| `cpu_level_in_test` | CPU level (`flags` bits 3..0) of that call |
| `baseline_matches_test` | whether that call's own rc and outputs equal `out` |
| `extents` | extent of every pointer operand present in `in` |
| `aliased` | optional: pairs of operands whose test storage overlapped (`["d", "d"]`: two VGPRs of `d`). The reference uses separate storage; when two outputs overlap the test result depends on store order, so `baseline_matches_test` can be false by construction |

Generated oracle vectors: `{"generator": "<source>", "seed": n, "index": n}`.

## Deduplication and volume (recorded vectors)

A record is identified by `(entry, flags, instruction_flags, exec, in)`; only the first
occurrence is kept (binaries in name order, calls in test order). At most 64 records are kept
per (entry, semantics mode, control word) and 2,000 per entry, where the control word is
`instruction_flags` or the `controls`/`mode` value parameter of matrix forms.
`inventory/upstream_vectors.manifest.json` records per-file counts and SHA-256 hashes, the
drops, and the baseline-versus-test comparison.

Recorded files are reproducible except where a test passes an uninitialized output buffer:
its pre-call contents are stale stack words, and some of them (stack-protector canaries, timer
readings) differ in every process even with address randomization disabled, which
`tools/record_tests/run.sh` does. On nod two runs differed in 244 of the 1,350,451 records
(conversion 1, fp 2, math 238, mfma 3); the manifest hashes identify one run's files.
