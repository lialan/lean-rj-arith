# Vector format v1

Format v1 is the canonical format of every oracle and test vector in this repository: the
generated oracle vectors (`tools/gen_vectors.py` → `vectors/oracle/<family>.jsonl.gz` for every
arithmetic entry, manifest `inventory/oracle_vectors.manifest.json`; the BITOP3 smoke vectors
`oracle/gen_bitop3.c` → `vectors/bitop3.jsonl`), the recorded upstream test calls
(`tools/record_tests/` → `vectors/upstream/<family>.jsonl.gz`), and the vectors of later tasks.
`lake exe rjtest [--list] [--per-entry | --verdicts] [--max-failures N] [--exact-nan] [FILE|-]...` replays files, or
standard input for `-` (`zcat vectors/upstream/integer.jsonl.gz | lake exe rjtest -`), against the
mirror registry (`RjArithTest/Vectors.lean`; `docs/lean_library_design.md`, "Mirror calling
convention"). `--list` prints the registered entry points; `--per-entry` prints
`{"entry":...,"pass":n,"fail":n,"notTranslated":n}` per entry before the summary
`pass N, fail N, notTranslated N`; `--max-failures N` (default 5) bounds the failures printed;
`--exact-nan` turns NaN freedom off (see "Exact NaN comparison" below). The
exit code is 0 only when there were records and none failed or was untranslated.
`--verdicts` adds a string of per-record results in input order to each entry line.
The letters `P`, `F` and `N` mean pass, fail and notTranslated.
`scripts/run_vectors.sh` streams the compressed upstream and oracle files through it per entry,
splitting large files into record shards replayed in parallel, and keeps each shard's output in a
result cache (`build/vector_cache/`; the script's header comment has the shard rule and the key).
Replay result format 3 restores each entry's file order across shards and marks a decided
gap as `D` when both passes agree. A digest binds these strings, the replay inputs and the
entry totals. This detects edits to saved results. Independent verification still requires
replaying the pinned vectors. Regenerate older results with `scripts/run_vectors.sh --registered`.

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
level 0 in the default host FP environment, with every operand in its own storage (no aliasing
between operands).

`lake exe rjtest` rejects, as a failure, any line outside this format: a duplicate key, an
unknown or missing key (top level, `in`, `out`, judged against the entry's parameters in
`inventory/db/entry_points.jsonl`; status storage may be absent), a missing `src`, a nonzero CPU
level in `flags`, an output in `out` when `rc` is not 0, an output whose extent in `out` differs
from `in`, an operand whose extent in `in` differs from `src.extents` (an operand the reference
accessed must be present and not null; BVH `nodes` hold `node_stride / 4` words per recorded
record), a VGPR whose lane count is not the entry's wave size, and any number that is not
canonical hex or is wider than its parameter (`tools/tests/test_rjtest_malformed.py` checks
this). These checks run for every record; entries without a mirror then count as
`notTranslated`.

## Comparison

`rjtest` builds a `Frame` (`RjArith/Core/Frame.lean`) of `flags`, `instruction_flags`, `exec`
and `in`, calls the entry's Lean mirror on it and compares `rc` exactly. On success the mirror
returns a `MirrorOut` (`RjArith/Core/Output.lean`): for each output operand a representative
value with its freedom; for a VGPR output an element layout (format and VGPRs per lane) and a
freedom map per (lane, element), for a scalar word a format and per-element freedom, for status an
exact word; for a struct output its named fields. Operands are matched by name: `out` must hold
exactly the mirror's output operands besides `rc`, and a missing or unexpected operand rejects the
vector; the exceptions are status storage the record does not hold (modes 0..2), which the mirror
must leave at its pre-call value, and a null output pointer (`null` in `out`) that the mirror does
not return because upstream does not write through it (optional outputs such as `exec` of the
scalar EXEC updates and `mode` of `S_ROUND_MODE`/`S_DENORM_MODE`).
Successful calls in modes 3 and 7 require each declared status key in both `in` and `out`,
even for a null pointer. In modes 0 through 2, both keys may be omitted together.

Mirrors read whole declared operands, while records hold exact extents. For successful
active calls, a short operand that prevents strict evaluation needs independent support.
For Boolean instructions, relative moves and the supported RDNA unary F32 operations,
the runner checks active reads after DPP routing, including whether source A supplies a constant zero. Otherwise a standalone replay rejects
unresolved short reads, even if two stand-ins agree. Optional status words can be
absent. `scripts/run_vectors.sh` uses `--recorded-extents` only when checking against
the repository manifests, trusting the recorder's guard-page measurements for those
files. Custom manifests and unchecked replays do not supply that evidence.

The following comparison is an additional consistency check. When the mirror reads
storage the record does not hold (`[]`, `null`, a prefix, status storage absent in modes 0..2),
`rjtest` runs it twice with different stand-ins for that storage, zeros and a pattern. The
reference did not read that storage, so the two results must agree on everything the record
holds (rc and the recorded output extents); otherwise the vector fails and names the operand
(`operand a: absent although lanes are active (the Lean result depends on it)`). Output storage
outside the record must keep its stand-in: the reference did not write it. Each result is then
compared as below. The vector passes when every output operand in `out` is in the allowed set of the
representative ([SPEC §3](SPEC.md), NaN freedom): each element equals the representative's,
or it is free and both are NaN. A lane's elements are its VGPR words concatenated (VGPR 0
lowest) and cut at the format width, so an `f64` in two VGPRs is one element and packed `f16`
two elements per word. Bits above the last whole element, which exist whenever 32 times the
VGPR count is not a multiple of the width (`fp6` in 4 VGPRs: 21 elements and 2 bits; `f64` in
an odd number of VGPRs), compare exactly. Mirrors free only the written elements
of active lanes of floating-point outputs of loose-model calls. Everything else (inactive
lanes, preserved halves, integer outputs, bit-exact calls) must match bit for bit, and so must
every element whose representative is not NaN, which keeps the sign of infinities. A failure
names the operand, lane and element, the format, whether the element was free, both values
and, for a free element, which side is not NaN:

```
FAIL operand d lane 0 element 1 (f16, exact): Lean 0x7e00, oracle 0x7e01
FAIL operand d lane 0 element 0 (f32, free): Lean 0x7fc00000, oracle 0x7f800000; the oracle's element is not NaN
```

The test-only entry `__test_nan_freedom` exercises this comparison
(`tools/tests/test_rjtest_nan.py`, vectors in `tools/tests/rjtest_nan/`). It stands in for a
mirror whose result is one operand `d`: `in.rep` is the representative (a VGPR list of 1 to 64
lanes), `in.format` its element format (`f16`, `bf16`, `f32`, `f64`, `fp8_e4m3`, `bf8_e5m2`,
`fp8_e4m3_fnuz`, `bf8_e5m2_fnuz`, `fp6`, `fp4`, `int`), bit `e` of `in.written` marks element
`e` written, and elements written in lanes active in `exec` are free. `out.d` is checked
against it; `flags` and `out.rc` are 0. `rjtest` rejects the entry unless `src.test` is
`"nan_freedom"`.

### Exact NaN comparison

`rjtest --exact-nan` compares every output bit for bit, NaN or not: the mirror's freedom map is
ignored (`ExactNan.mirrorOut` in `RjArithTest/Vectors.lean`; its allowed set is the representative
alone, `ExactNan.allowed_iff`). It is a diagnostic for re-pins and NaN investigations, not the
acceptance criterion: NaN-free records whose oracle picked another NaN fail under it. A record
that fails the exact comparison but passes the default one differs from the mirror only in the
NaN bits of free elements. It counts as a failure (the exit code is 1) and is also reported on
its own: printed as `FAIL (nan-free mismatch) ...` (the element is shown as `exact`), counted in a
line `nan-free mismatch N` before the unchanged summary line, and, with `--per-entry`, as
`"nanFreeMismatch":n` in each entry's line (the key is absent without the flag).

```
FAIL (nan-free mismatch) operand d lane 7 element 0 (f32, exact): Lean 0xffda655c, oracle 0xffda655d
nan-free mismatch 1
pass 0, fail 1, notTranslated 0
```

`tools/tests/test_rjtest_exact_nan.py` (vectors in `tools/tests/rjtest_exact_nan/`, oracle records
of `rj_arith_v_add_f32_w32`) checks that a mode-0 record with one flipped NaN payload bit passes by
default and is a nan-free mismatch with `--exact-nan`, and that the same flip in a mode-2
(bit-exact) record fails both ways.

## Values

All numbers are canonical hexadecimal strings: a `0x` prefix, lowercase digits, no leading
zeros (`"0x0"`, `"0x3f800000"`), and no wider than the parameter (64 bits for `flags` and
`instruction_flags`, the wave size for `exec`, 32 bits for lane words). Operands are keyed by
their C parameter name.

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
| operand not accessed | `[]` for multi-element operands (VGPR lists, element arrays, struct arrays, nodes); see Extents |

Structure field names follow `rj_arith_graphics.h` and `image_footprint.h`: rays
`origin`, `direction`, `inverse` (lists of 3), `extent`, `flags`, `node_type`; BVH controls
`grow`, `sort`, `sort_enabled`, `barycentrics`, `pointer_flags`; gradients `dx`, `dy` (lists
of 3 doubles), `rounding` (list of 4), `unbounded`; LOD controls `extents` (list of 3),
`dimensions`, `max_anisotropy`, `bias`, `min_lod`, `max_lod`, `resident_min_lod`,
`first_level`, `last_level`, `mip_filter`, `perf_mip`, `perf_mod`.

## Extents

The number of VGPRs or elements of a pointer operand is its extent, and recorded extents are
exact per call: a multi-element operand (VGPR list, element array, struct array, BVH nodes)
holds exactly the prefix that the reference execution accesses, read or written. The recorder
and the oracle generator share this computation (`tools/record_tests/reference.h`; the generator
reads its own generated buffers where the recorder reads test memory). The recorder
starts from the M8 extent (`inventory/db/entry_modes.jsonl`, maximized over modes) as a hint,
grows it whenever the reference execution touches a guard page beyond it, then shrinks it by
binary search to the smallest extent that still runs without touching a guard. An operand the
call does not access is therefore `[]`: errors return before operand access, so error records
usually have empty operands, and so do destinations when EXEC is 0. Single-pointee operands
(scalar pointers, status, `rj_arith_bvh_controls`, `rj_arith_image_lod_controls`) always carry
their one element; a record whose non-null single pointee cannot be read is dropped (counted as
`unreadable_scalar`). `d_count`/`a_count` bound register-file operands. An output has the same
extent in `in` and `out`; a touched VGPR is recorded with all its lanes. BVH `nodes` extents
count `node_stride`-byte records. `src.extents` gives the extents.

## Provenance (`src`)

Recorded upstream test calls (`tools/record_tests/`):

| Key | Content |
|---|---|
| `test` | `"<test binary>:<Suite.Name>"` of the first call with these inputs; `<none>` outside a test |
| `cpu_level_in_test` | CPU level (`flags` bits 3..0) of that call |
| `baseline_matches_test` | whether that call's own rc and outputs equal `out` |
| `extents` | extent of every pointer operand present in `in` |
| `aliased` | optional: pairs of operands whose test storage overlapped (`["d", "d"]`: two VGPRs of `d`). The reference uses separate storage; when two outputs overlap the test result depends on store order, so `baseline_matches_test` can be false by construction. The recorder then re-runs the call at CPU level 0 with the test's overlap layout reproduced in private memory and reports a mismatch only if that re-run differs from the test's result |

A recorded call whose test result differs from the reference is classified per call in the
manifest (`baseline_matches_test_false`; categories in `tools/record_tests/merge.py`). Kind
`nan_freedom`: the call is NaN-free under [SPEC §3](SPEC.md) (its entry's `nan_freedom` in
`inventory/db/semantic_mapping.jsonl`: loose in mode 0 or 7; in mode 1 (loose or per-call) only
when strict rejects the call), rc and status agree, and every differing output element is a NaN
in both results in the format of the operand's `nan_layout` (lane bits split into elements; lanes
outside EXEC must be equal). The test's result is then in the reference's allowed set: such calls
are counted per mode (`nan_freedom_calls_by_mode`) and are not V1 rows; the record keeps the CPU
level 0 result in `out`. The check cannot tell written elements from preserved ones inside EXEC
(the other half or bytes under HIGH_D, SDWA or CVT_BYTE, lanes that DPP suppresses); both runs
start from the same pre-call contents, so only an upstream write bug could hide there.
`nan_only_calls_by_entry` counts, per entry and mode, every mismatch with such a NaN-only
difference, NaN-free or not.

Generated oracle vectors: `{"generator": "<source>", "seed": n, "index": n}`. For
`tools/gen_vectors.py`, `seed` is the entry's seed (derived from the entry name and the
generator's `--seed`) and `index` the call's position in the entry's plan, so a record can be
regenerated; the manifest records the generator version, parameters and source hash, the
per-file record counts and sha256 of the uncompressed records (the gzip sizes are
informational), and the records per entry by mode and rc; `gen_vectors.py --check` verifies
the files against it. A generated
record has no `extents` (its operands give them) and no `aliased` (operands never overlap).

## Deduplication and volume (recorded vectors)

A record is identified by `(entry, flags, instruction_flags, exec, in)`; only the first
occurrence is kept (binaries in name order, calls in test order). At most 64 records are kept
per (entry, semantics mode, control word) and 2,000 per entry, where the control word is
`instruction_flags` or the `controls`/`mode` value parameter of matrix forms.
`inventory/upstream_vectors.manifest.json` records per-file counts and SHA-256 hashes, the
drops, and the baseline-versus-test comparison.

Recorded files are reproducible except where a test passes an uninitialized output buffer
whose VGPRs the call accesses: their pre-call contents (in `in`, and in `out` for lanes or
halves the call preserves) are stale stack words, and some of them (stack-protector canaries,
timer readings) differ in every process even with address randomization disabled, which
`tools/record_tests/run.sh` does. On nod two runs differed in 248 of the 1,231,686 records
(conversion 2, fp 2, graphics 1, math 240, mfma 3), each only in such a destination; the
manifest hashes identify one run's files.
