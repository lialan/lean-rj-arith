# Lean library design (after Phase 0)

How the Phase 0 findings shape `RjArith`. The rules in `docs/SPEC.md` §5-§6 stay
in force; this note records what the data added.

## Modules from the primitive groups

`inventory/db/primitives.jsonl` groups the 9,480 C++ functions into 27 semantic
primitives (no function unattached). Their Lean homes:

| Primitive groups | Lean module | Notes |
|---|---|---|
| validation-dispatch, source-modifiers, output-modifiers | `Core/Validation`, `Core/Flags`, `Amdgpu/Modifiers` | validation reaches 4,066 entries; modifiers are shared by most FP entries |
| lane-permutation-exec | `Core/Wave`, `Core/Dpp`, `Lane/*` | reaches 2,539 entries through EXEC handling and DPP |
| bit-layer, integer-ops, dual-issue | `Int/*`, `Amdgpu/Dual` | no host FP; Batch 1 |
| compare-predicates, selection, nan-policy | `Amdgpu/Compare`, `Amdgpu/Select` | compare predicates are the largest group by entries |
| decode, parametric-rounding, stochastic-narrowing, integral-rounding, round-to-odd, fp64-rounding, status-classification | `Float/Format`, `Float/Unpacked`, `Float/Round`, `Float/Status`, `Amdgpu/Policy` | generic, parameterised by format and policy ("Float layer" below) |
| exact-fma, fp-arithmetic, aligned-dot-accumulation, ordered-fma-chain, matrix-layouts | `Float/Exact`, `Float/Host`, `Amdgpu/Fp/*`, `Amdgpu/Dot`, `Amdgpu/Matrix` | `Float/Host` models the host IEEE operations of loose and compatibility paths |
| fixed-point-transcendental, two-over-pi-table, division-helpers | `Amdgpu/Math` | integer models; the 2/pi table is computed, not copied |
| graphics-fixed-point | `Amdgpu/Graphics` | last |
| host-libm-math | none | the G1/G3 behaviour is `notTranslated`; G2 is defined mathematically |

## Naming

- Entry mirror: `RjArith.Api.<entry> : Mirror` in module `RjArith.Api.<Family>`, registered in
  `RjArith.Api.<Family>.registry` ("Mirror calling convention" below).
- Kernel: by primitive group and forwarding template, e.g. `RjArith.Int.bitop3` (the Wave32
  template `bitop3<Half>`) and `RjArith.Int.bitop3Wave64`, with per-lane helpers beside them
  (`RjArith.Int.truthTable`); `semantic_mapping.jsonl` records the proposed module and kernel per
  entry.

## Mirror calling convention

Every entry point `rj_arith_<e>` has one mirror, `RjArith.Api.rj_arith_<e> : Mirror`, in module
`RjArith.Api.<Family>`, where

```lean
abbrev Mirror := Frame → Except RjError MirrorOut      -- RjArith/Core/Frame.lean
```

A mirror is a thin adapter: it decodes its operands from the frame, runs the entry's prologue
(usually `resolveAndValidate`), calls the family's typed kernel and wraps the result. Kernels
stay typed and frame-free (`BitVec`, `Vgpr n`, explicit `flags`/`mode`/`exec`), so the prover
uses them directly; each mirror has an `_eq` theorem that states it equals prologue plus kernel on
a complete frame, proved by `frame_simp [mirror]`. The BITOP3 Wave32 mirror is the pattern:

```lean
/-- `V_BITOP3_B32`, Wave32: truth table in `instruction_flags[7:0]`, CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:470-479 @ e74d2436 -/
def rj_arith_v_bitop3_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitop3 false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

theorem rj_arith_v_bitop3_b32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_bitop3_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitop3 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bitop3_b32_w32]
```

### Template mirrors

When many entry points instantiate one upstream template with different arguments (the 144
integer compares are `compare_wave32`/`compare_wave64<Bits, Signed, Predicate>`), the mirror is
written once as a builder over the template arguments, and the frame equation is proved once, at
template level:

```lean
def mirrorWave32 (w : Int.Width) (signed : Bool) (p : ComparePredicate) : Mirror := fun f =>
  maskOut 32 <$> do
    let flags ← resolveAndValidate f.flags semStrict
    Int.compareWave32 w signed p flags (← f.instructionFlags) (← f.exec 32)
      (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)

theorem mirrorWave32_eq (w : Int.Width) (signed : Bool) (p : ComparePredicate)
    (flags inst : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    mirrorWave32 w signed p
        (.complete flags (some inst) (some exec.toNat) [("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      maskOut 32 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.compareWave32 w signed p flags inst exec a b) := by
  frame_simp [mirrorWave32]
```

Each entry point is still its own `def rj_arith_<e> : Mirror`, with its own docstring and
`Upstream:` line (the entry's definition), registered as usual, and its `_eq` theorem is the
template instance, by `rfl`; together with the builder's frame equation it gives the convention's
"prologue plus kernel" statement:

```lean
def rj_arith_v_cmp_lt_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .less

theorem rj_arith_v_cmp_lt_i16_w32_eq :
    rj_arith_v_cmp_lt_i16_w32 = CompareInt.mirrorWave32 .b16 true .less := rfl
```

Rules: the builder (and any result helper such as `maskOut`) lives in the family namespace
(`RjArith.Api.CompareInt`) with an `Upstream:` line of its own, since `rjlint` requires one for
every `RjArith.Api` definition; a builder only covers entry points whose upstream bodies are the
same prologue and template call. When the entry list is mechanical, generate the module from the
pinned source with a committed generator that has a `--check` mode and a test
(`tools/gen/compare_int_mirrors.py`, `tools/tests/test_compare_int_mirrors.py`), and do not edit
the generated file by hand.

### Frames (`RjArith/Core/Frame.lean`)

`Frame` mirrors one vector-format-v1 record: `flags`, `instructionFlags? : Option (BitVec 64)`
and `exec? : Option Nat` (`none` for entry points without them; the accessors
`f.instructionFlags` and `f.exec n` fail with `badFrame` then), and
`operands : List (String × Operand)` by C parameter name, inputs and the pre-call contents of
outputs alike. `Operand` has one constructor per v1 value kind: `vgprs` (VGPR-major lane words),
`word` (value parameters such as `controls`/`mode`/`literal`, and pointees of scalar pointers),
`elems` (element arrays behind `uint32_t *`), `struct` and `structs` (named fields), `null`,
`empty` (`[]`) and `text` (test-only entries).

Accessors state the shape the entry declares and return `Except RjError`:

| Accessor | Result |
|---|---|
| `f.exec n`, `f.instructionFlags` | `BitVec n`, `BitVec 64`; `badFrame` when the record lacks them or EXEC is wider |
| `f.vgprs name n regs`, `f.vgpr name n` | `Vector (Vgpr n) regs`, `Vgpr n` |
| `f.word name w` | `BitVec w` |
| `f.elems name w count`, `f.elem name w i` | `Vector (BitVec w) count`; element `i` (data-dependent reads such as BVH `nodes`) |
| `f.struct name`, `f.structs name count` | the fields as a `Frame`, one `Frame` per element |
| `f.isNull name`, `f.has name`, `f.text name` | null pointers, status storage present (modes 3 and 7), test-only text |

`RjError.badFrame msg` (Lean-only, `code? = none`, never equal to an upstream rc, counted as a
failure) reports a missing or mis-shaped operand: more VGPRs or elements than declared, a lane
count other than the wave size, a word wider than its parameter, the wrong operand kind.

Records hold exact extents: an operand the reference did not access is `[]` (EXEC 0, early
errors), a null pointer is `null`, and a partly accessed operand is a prefix (format-dependent
WMMA/MFMA operands, register files, opsel-selected halves). Mirrors are still written against the
declared shape and may decode every operand before validating. `Frame.fill` decides what storage
outside the record reads as: `none` (strict) makes it `badFrame`; `some g` makes word `i` of
operand `name` (flat index: `reg * lanes + lane`, element index, 0 for a word; struct fields are
`name.field`, `name[j].field`) read as `g name i`.

Proofs use complete frames, where `fill` is never consulted: `Frame.complete flags inst exec ops`
with operands built by `Operand.ofVgprs` (any VGPR count, e.g. WMMA operands), `Operand.ofVgpr`,
`Operand.ofWord` (literals, controls, carry-in), `Operand.ofElems` (element arrays) and
`Operand.struct`; `Frame.ofVgprs` is the one-VGPR special case. Every accessor reads its operand
through a function of the operand (`Frame.readVgprs`, `readWord`, `readElems`, `readElem`,
`readStruct`, `readExec`), and the lemmas `readVgprs_ofVgprs`, `readWord_ofWord`,
`readElems_ofElems`, `readElem_ofElems`, `readStruct_struct` and `readExec_toNat` rewrite a
complete operand back to its value. The tactic `frame_simp [t, ...]` is `simp` with exactly these
lemmas plus the given terms; `_eq` theorems are `by frame_simp [mirror]` (an `example` in
`RjArith/Core/Frame.lean` reads back every operand kind).

### Results (`RjArith/Core/Output.lean`)

`MirrorOut` holds the wave size `lanes` and the outputs in C parameter order, each an `Output`:

- `.vgprs (o : OutOperand n)`: layout (format, VGPRs per lane) and per-(lane, element) freedom;
- `.word (o : OutWord)`: a scalar output word of `width` bits with an element format and
  per-element freedom (scalar FP results such as `s_add_f32`'s `d` can be NaN-free in loose mode);
  `Output.mask name x` builds an exact integer word (carry, masks, SCC);
- `.elems (o : OutElems)`: element-array words with per-(word, element) freedom;
- `.status name rep`: the whole status register after OR accumulation, always exact. A record of
  mode 0..2 holds no status storage; the runner then accepts the output only if it equals the
  storage's pre-call value (the C contract: those modes leave status unchanged);
- `.struct name fields`: a struct output (`rj_arith_image_footprint`), fields `OutField.word` and
  `OutField.elems` matched by name (`tools/tests/test_rjtest_outputs.py`).

A status output takes one of two forms:

- an entry that can report FP status always emits it: it reads the pre-call word with
  `f.word name 32` and returns `.status name (old ||| causes)` (`RjArith.Api.fpBinaryOut`); a
  record without status storage (modes 0..2) then runs with stand-in storage ("Test runner"
  below), where the result must equal the stand-in's pre-call value;
- an entry whose status is never written (every mode rejects FP status reporting, e.g. the basic
  conversions, `RjArith.Api.ConversionBasic.out`) echoes the recorded word, `.status name old`,
  only when the record has non-null storage for it (`f.has name && !f.isNull name`), and emits
  no status output otherwise, so such records need no stand-in run.

`MirrorOut.vgpr name fmt v` is the common single-VGPR result. Errors carry no outputs (the C
contract leaves every output unchanged). The allowed relation has `Bool` and `Prop` forms with
agreement lemmas (`Output.allowed_iff`, `MirrorOut.allowed_iff`), `allowed_refl` for outputs and
results, and `Output.allowed_exact`/`MirrorOut.allowed_exact` (no free element: only the
representative); `MirrorOut.vgpr_exact` and `MirrorOut.vgpr_of_map_ok` discharge the shape of
single-VGPR mirrors (`bitop3_results_exact`).

### Registries

Each family module exports `RjArith.Api.<Family>.registry : List (String × Mirror)`, written
`mirrors% [rj_arith_x, rj_arith_y]` so that a registered name is always the mirror's own name, and
`RjArith/Api/Registry.lean` concatenates them into `RjArith.Api.registry`. An entry point that is
not registered is `notTranslated`. Rules, all checked:

- `rjlint`: every `RjArith.Api.*` definition has an `Upstream:` line (compiler auxiliaries such as
  `match_1` are exempt), and every `RjArith.Api.rj_arith_*` definition has type `Mirror`;
- `tools/tests/test_registry.py`: `lake exe rjtest --list` names are unique and declared in
  `inventory/db/entry_points.jsonl`; every `def rj_arith_*` in `RjArith/Api/` is registered; every
  family registry is part of `RjArith.Api.registry`.

Test-only mirrors (`__test_nan_freedom`) are registered only in the test package
(`RjArithTest.testRegistry`) and are not listed by `--list`.

### Flags (`RjArith/Core/Flags.lean`)

Every field of `flags` (CPU level and feature bits, semantics, FP16_OVFL, input/output denormal
flush, IEEE, DX10_CLAMP_OFF, rounding, F16 input-denormal override, FP32 intermediate rounding)
and `instruction_flags` (ALU NEG/ABS/OMOD/CLAMP/HIGH_A..D, MIX F16/BF16 selectors, ALU/CVT SDWA,
packed NEG/CLAMP/half selectors, DPP8/DPP16 fields, the exception-cause bits) is a `BitVec 64`
constant with its upstream name in lowerCamelCase (`RJ_ARITH_FP_IEEE_MODE` is `fpIeeeMode`).
Mirrors test them as upstream does (`flags &&& fpIeeeMode != 0`); typed views decode them all:
`FlagFields.decode`, `AluModifiers.decode`, `PackedModifiers.decode`, `DppControls.decode?` (with
`Dpp16Ctrl`, `Rounding`, `Omod`, `F16InputDenormals`). `validation.h` is translated beside them:
`resolveCompatibility`, `cpuLevelAtLeast`, `isExact`, `reportsFpStatus`, `withoutFpStatus`,
`validateSemantics`, `looseOnly` (returns the resolved flags that upstream updates in place),
`validate`, the FMA masks, and `resolveAndValidate` (the common entry prologue).
`RjArith.Core.Validation` re-exports the module under its SPEC name.

### DPP (`RjArith/Core/Dpp.lean`)

`Dpp.valid` (`valid_dpp`), `Dpp.dpp8Source`, `Dpp.dpp16Source` (routed source and effective
EXEC: row/bank masks, BOUND_CTRL, FI, `row_shl`/`row_shr` validity), `Dpp.route`,
`Dpp.halfWaveFlags` and the two templates every VALU family reuses:

```lean
-- `if (mode >> 32) return execute_dpp(..., uint32_t(mode) ...)` around a Wave32 body
Dpp.dispatch (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32)
  (run : BitVec 64 → BitVec 32 → Vgpr 32 → Except RjError α) : Except RjError α
-- validate with EXEC 0, `empty` on empty EXEC, run the halves with their own DPP16 rows, combine
Dpp.wave64Halves (exec mode : BitVec 64) (empty : β)
  (run : Nat → BitVec 64 → BitVec 32 → Except RjError α) (combine : α → α → β) : Except RjError β
```

The Wave64 template follows `bitop3_wave64`/`boolean_wave64`/`carry.cpp run_wave64`: the
Wave32 function runs once with EXEC 0 on the full controls (its validation; the result is
discarded), an empty EXEC returns `empty`, and otherwise the low then the high half run with
`halfWaveFlags` (their own two DPP16 rows) and `execHalf`, and `combine` assembles the result.
One VGPR destination: `empty := d`, `combine := Vgpr.ofHalves` (BITOP3). Carry/borrow: the half
returns `(d, carry)`, `empty := (d, 0)` (an empty EXEC writes carry 0), `combine lo hi :=
(Vgpr.ofHalves lo.1 hi.1, hi.2 ++ lo.2)`. Compares: `combine lo hi := hi ++ lo` on the half masks.
FP status: the half returns its cause bits and `combine` ORs them before the mirror ORs them into
the old register. Family-specific Wave32 behaviour (carry's own DPP flow with no zero-mask early
return, SUBREV routing B) stays in the Wave32 function.

`Dpp.execute` keeps `execute_dpp`'s order of checks: no DPP8/DPP16 bit or an invalid descriptor
is `INVALID_FLAGS` before anything else; then the instruction runs with EXEC 0, so it validates its
own (low 32-bit) controls before any routing and its unchanged result is returned for an empty
EXEC or a zero DPP16 row or bank mask; otherwise it runs on the routed source with the routed
EXEC. The body must leave its outputs unchanged for EXEC 0 (`dpp.h:64-66`). Families that call
`dpp8_source`/`dpp16_source` directly (compares, carry, class) use `Dpp.route` with their own
order. Routing indices are `BitVec 5` formulas, so `bv_decide` proves routing facts for all
controls (`dpp8Lane_group`, `dpp16Lane_row`, identities); `decode?_isSome` ties the decoder to
`valid_dpp`.

### Compiled `BitVec` arithmetic (`RjArith/Core/BitVecRuntime.lean`)

The core definitions of `BitVec.ofNat`, `~~~`, `+`, `-`, `*`, `<<<`, `setWidth`, `extractLsb'`
and `allOnes` compute `2 ^ n` at run time (a big-number allocation for `n ≥ 32`, about 50 ns).
`@[csimp]` theorems prove each equal to a version that reads `2 ^ n` from a table, and the compiler
substitutes them in executables (`rjtest`): the BITOP3 Wave32 kernel went from 6.5 µs to 1.6 µs
per call. Definitions, proofs, `decide` and `bv_decide` are unaffected; there is no
`implemented_by`, `extern` or axiom. Kernels are therefore written with ordinary `BitVec`
operators; hoisting per-call constants out of per-lane functions still pays (BITOP3's table words).

`Nat` powers and `BitVec` literals go through core instances (`instNatPowNat`, `BitVec.instOfNat`)
that the compiler inlines into `Nat.pow` and the core `BitVec.ofNat` before any `@[csimp]` on
those functions can apply (a `@[csimp]` on `Nat.pow` has no effect), so the instances themselves
are replaced (`instNatPowNat_csimp`, `instOfNat_csimp`): every `2 ^ e` in compiled code reads the
table (`e ≤ 1024`, else a shift) instead of GMP's `pow`, which took 66% of the instructions of an
FP32 FMA replay. A `@[csimp]` only affects code compiled in modules that import it:
`Core/Wave.lean` imports `BitVecRuntime`, so `Core/NaN.lean`, `Float/Format.lean` and everything
after them are covered; a new module that imports neither `Core.Wave` nor `Core.Basic` must import
it to get the replacements. `Float/Format.lean` likewise replaces `mag`, `expField` and `fracField`
by division-free versions (`mag_csimp`, `expField_csimp`, `fracField_csimp`).

The runtime's `Nat.shiftLeft` builds a GMP number on every call (about 1100 instructions, even for
`1 <<< 3`), so `<<<` on `Nat` is replaced the same way, through its instance
(`instShiftLeftNat_csimp`): `natShiftLeft n k` is `n * pow2 k` for `k < 64` (a scalar product when
it fits) and the runtime shift otherwise. `BitVec.cons` (each step of `laneMask`) is compiled in the
core library, out of reach of that replacement, and gets its own (`cons_csimp`, through `ofNat`).
On nod this removed 7% of the instructions of an FP32 FMA replay and 13% of a DIV_FMAS one.

### Compiled Float layer

The rounding path has its own `@[csimp]` replacements; each states that the definition equals a
faster one, and the definitions stay the specification:

- `bitLen_csimp` (`Float/Exact`): `bitLen` by a six-step binary search on a `UInt64` for values
  below `2^62`, the steps summed in `UInt64` (`bitLenU64_eq`, from `bitLenShift_spec` and
  `bitLen_shift_step`); the runtime's `Nat.log2` tests one bit per iteration.
- `roundSigned_csimp` (`Float/Round`): `roundMag` runs once when the delivered quantum is the
  unbounded one, as for every normal result, instead of twice.
- `maxFinite_csimp`, `isNaN_csimp`, `isInf_csimp`, `isZero_csimp`, `finiteValue_csimp`
  (`Float/Unpacked`): constants, one mask and compare, or shifts and masks for FP32, FP16 and BF16
  (each proved by `omega` on the format's literals), the definitions for other formats. The format
  is tested by its fields (`Format.isIeee`, `eq_of_isIeee`): the derived `DecidableEq Format`
  costs about 60 instructions per test.
- `Amdgpu/Fp/Div`: the DIV_FMAS/DIV_SCALE/DIV_FIXUP lane functions are evaluated once per EXEC
  lane (`divWrite_csimp`, `divFmasScalar_csimp`, `divScaleRun_csimp`: tabulate with
  `Vector.ofFn`, prove that the consumer reads only EXEC lanes, and prove the tabulation through a
  lemma that takes the table as a parameter; inline `let`s hit `whnf` timeouts); source modifiers
  are read with `getLsbD` (`divSource_csimp`), FP64 lanes are joined and split in `UInt64`
  (`divLane_csimp`, `divWrite_csimp`), Wave64 halves are sliced (`divHalf_csimp`), and the fixup
  exponent is divided in `Nat` before the `Int` cast (`fixupValue_csimp`; an `Int` outside the
  32-bit range is a big integer).
- `Float/RoundEq`: `RoundEq P x y` says `x` and `y` round alike to any precision up to `P` bits in
  every mode and exponent range (`round_congr`). `Exact.addR P` is `Exact.add` up to `RoundEq P`
  (`roundEq_addR`): a zero addend is dropped, and an addend wholly below the other's rounding
  position becomes one sticky bit (`farSum`) instead of shifting the other addend down by the
  exponent difference (hundreds of bits for random exponents). The proof folds the low bits of the
  exact sum into a sticky bit (`roundEq_sticky`, from `roundMagS_sticky`) and widens with
  `roundEq_shiftLeft`. Rounding happens at the call site, so each hot site has a compiled twin
  that rounds `addR` and a `@[csimp]` proved by `round_fma_addR`/`round_add_addR`: `Host.add`,
  `Host.fma`, `fmaValueF32`, `mixedFmaHalfValue`, `FmaOrder.stepDec`, `nanFmaStepDec`,
  `MulAddOrder.stepDec`. A new kernel that rounds an exact sum in a hot loop can do the same.
- `Float/Host`: `add_csimp`, `mul_csimp` and `fma_csimp` evaluate FP32 on the encoding bits
  (`addBitsF32`, `mulBitsF32`, `fmaBitsF32`; `add_f32_eq`, `mul_f32_eq`, `fma_f32_eq`): each
  operand is classified by one mask and compare and decoded once by `finiteValueF32`, where the
  definitions decode it per predicate.

### Compiled output comparison (`RjArith/Core/NaN.lean`, "Executable fast path")

`OutOperand.allowed` and `ElemLayout.elem`/`rest` read every element through `laneBits`, which
concatenates all words of a lane into one `BitVec (32 * regs)`; for a 32-VGPR Wave64 operand
(an MFMA/WMMA accumulator) one call took about 35 ms. They remain the specification, and
`@[csimp]` theorems proved from them make compiled code use word-level versions:

- `allowedFast` (`allowed_csimp`, `allowedFast_eq`): an observed value equal to the
  representative (every exact output that passes) needs one comparison of the word arrays; any
  other value is checked lane by lane with `laneAllowedFast` (`laneAllowedFast_eq`);
- `laneAllowedFast`: when the format width divides 32 (f16, bf16, f32, the FP8 formats, fp4,
  int) no element crosses a word, so a word equal to the representative's passes and only words
  that differ are split into elements (`ElemLayout.elem_word`; the lane has no bits above its last
  element, `rest_of_dvd`). For f64 and fp6 a lane whose words all equal the representative's
  passes (`laneBits_congr`), and other lanes are checked element by element;
- `elemFast`/`restFast` (`elem_csimp`, `rest_csimp`): an element is a slice of one word, or of
  two adjacent words (`hi ++ lo`) when it crosses a VGPR boundary (an f64, some fp6 elements);
  the bits above the last whole element lie in one word. Both rest on `getLsbD_laneBits` (bit
  `m` of a lane is bit `m % 32` of word `m / 32`). `explainOperand` in the runner uses them too.

`allowedArray` (and so `Output.allowed`) is defined after the `@[csimp]` theorems so that its
compiled code calls `allowedFast`. On nod, per call on a 32-VGPR Wave64 operand: exact and equal
34 ms → 1.4 µs; free f32 with NaN payloads changed in a seventh of the words 34 ms → 55 µs; free
f16 66 ms → 0.15 ms; free f64 18 ms → 0.21 ms; fp6 176 ms → 1.3 µs (equal). The runner's whole
comparison of a free f32 output (`compareOut`, including the JSON-to-word conversion) is now about
0.15 ms; parsing the record dominates the replay.

### Test runner (`lake exe rjtest`)

`rjtest [--list] [--per-entry] [--max-failures N] [--exact-nan] [FILE|-]...` replays v1 records (`-` is standard input, e.g.
`zcat integer.jsonl.gz | lake exe rjtest -`). Per record: format checks; the mirror from the
registry (none: `notTranslated`); checks against the entry's declaration in
`inventory/db/entry_points.jsonl` (`in` holds exactly its operands, status storage optional; `out`
only outputs; `exec`/`instruction_flags` present iff declared; widths; VGPR lane counts); a
`Frame`; then the mirror:

1. strictly (`fill = none`); unless that fails with `badFrame`, its result is compared;
2. otherwise with stand-in storage twice (zeros, then a pattern): both results must agree on all
   that the record observes (rc, recorded output extents), since the reference did not read that
   storage. If they differ, the operand whose stand-in changes the result is reported (`operand a:
   absent although lanes are active (the Lean result depends on it)`). Each result is then
   compared.

Comparison is by output name with `Output.allowed` (NaN freedom); outputs present in the record
with a shorter extent than the mirror's are compared on the recorded prefix, and the rest must
equal the pre-call value the mirror read (unchanged). A null pointer in `out` (upstream tests pass
null status pointers where a call must not report) passes only when the mirror leaves that storage
unchanged. `--per-entry` prints
`{"entry":...,"pass":n,"fail":n,"notTranslated":n}` per entry before the summary. `--exact-nan`
compares without NaN freedom (`ExactNan.mirrorOut`, every output exact) and reports a failure the
loose comparison accepts as a nan-free mismatch (`docs/vector-format.md`). Throughput on
nod: about 36,000 generated BITOP3 records per second, 23,000 for the upstream BITOP3 records (a
sixth of them need the stand-in runs).

Start-up reads `inventory/db/entry_points.jsonl` once and indexes it by entry name (the last line
for a name wins); a declaration is parsed when a record first names its entry, then cached. A
malformed declaration is therefore reported at its entry's first record, and one for an entry
that no record uses is not reported at all: check the whole inventory with the inventory tools,
not with `rjtest`. The stand-in `pattern` is computed in `UInt64` (`pattern_eq`: the `Nat`
definition mod `2^64`); lines are split by a newline search with `USize` indices and hex digits
decoded in `UInt64` (up to 16 at a time, then `Nat`), neither of which changes results. An empty
input now costs about 93M instructions (568M before), most of it module initialisation.


## Operands and aliasing

- M8 measured exact read and write extents for every operand, and recorded vectors hold exact
  extents; mirrors decode whole declared operands and kernels take whole operand vectors, so
  `rjtest` supplies stand-ins for storage outside a record (`Frame.fill`).
- 719 output operands are also read (tied accumulators, partial 16-bit writes,
  swaps). Their old values are explicit kernel inputs, beside the inactive-lane
  old values that `Vgpr.mapExec` already takes.
- 87 entries document a write order between outputs (e.g. the carry of
  `v_add_co_u32` after VGPR D); it matters only when outputs alias, and V1
  confirmed every recorded aliasing case against a re-execution.

## Matrix layouts

`RjArith/Matrix/Layout.lean` (namespace `RjArith.Matrix`) holds every register layout of the
matrix entry points that does not depend on the element format, so the integer kernels
(`RjArith/Int/MatrixI8.lean`, `RjArith/Int/Dot.lean`) and the FP MFMA/WMMA/SWMMAC units use the
same definitions. A layout maps logical coordinates to storage; the kernel reads the element and
decodes it (`extend8`, an FP decoder).

- **Addressing.** `Word` (VGPR, lane; upstream `MfmaWord`), `Field` (VGPR, lane, bit offset;
  `SparseField`), `word v w` (total: zero outside the operand), `Field.read` (the field and the
  bits above it) and `Field.bits v width`. Upstream decoders flatten operands as
  `(elem / PerWord * Lanes + lane) * PerWord + elem % PerWord`: `flatIndex lanes perWord lane elem`
  builds that index and `Field.ofFlat lanes perWord i` decodes it (`p[i / (PerWord * Lanes)][i /
  PerWord % Lanes] >> (32 / PerWord * (i % PerWord))`); `Field.ofFlat_flatIndex` relates them.
- **Outputs as bijections.** Upstream kernels store element `x` at `loc x` in a loop over the
  logical elements. Lean kernels compute each output word from its own coordinates instead:
  `gather regs lanes coord f` is the operand whose word `w` is `f (coord w)`. For a
  `Bijection regs lanes inRange loc coord` (loc lands in the operand, `coord` inverts it both
  ways) the two are equal, and `word_gather` gives the per-element statement
  `word (gather … f) (loc x) = f x`. Bijections are checked per shape by `decide +kernel` over all
  words and elements (`Bijection.ofTriples`, `Bijection.ofPairs`): `mfmaOutput_bijection_<M>_<B>`
  for the five signed-byte MFMA output shapes, `gfx1250Output_bijection`,
  `swmmacDest_bijection_32`/`_64`. A new shape adds one such lemma.
- **Tables.** Kernels decode each operand once (`tabulate2`/`tabulate3`) and read it with
  `Tab2.get`/`Tab3.get`, which fall back to the decoding function outside the table, so
  `Tab3.get_tabulate : Tab3.get (tabulate3 a b c f) f = f` removes tables from proofs. Tables must
  be `let`-bound data: a function that returns a closure over a table it builds itself (a
  "memo" combinator) is eta-expanded by the compiler and rebuilds the table on every call (733 ms
  instead of 1 ms for one 32x32x4_2b call). The gfx1250 FP kernels also tabulate each input's
  decoded `Option Exact` (`toExactF32`, proved equal to `Format.f32.toExact?`;
  `exactProductFactor?`) and run a step with finite operands as one exact operation and one
  rounding: `fmaChainDec_eq` and `nanFmaChainDec_eq` prove the fused chains equal to
  `fmaChain`/`nanFmaChain`; the unfused `MulAddOrder.stepDec` is valid because
  `exactProductFactor?` admits only factors whose products are exact in binary32
  (`roundRne_mul_exactProductFactor`), and `MulAddOrder.stepDec_eq`/`mulAddChainDec_eq` prove it
  equal to `mulAddChain`; `check_wmma1250_fastpath` remains as a compiled smoke test.
- **CDNA dense MFMA (Wave64, `src/mfma/layout.h`).** `MfmaShape` (`m`, `k`, `batch`) with
  `multirows`, `blocksPerReg`, `perLane`, `outRegs`; `mfmaOutput` and its inverse
  `mfmaOutputCoord`; `mfmaSourceLane`/`mfmaSourceLocal`/`mfmaInputIndex` (`mfma_input_index`) for
  A and B; lane controls `mfmaASourceLane` (`rj_arith_mfma_a_source_lane`: CBSZ, ABID and the
  broadcast group width), `mfmaALane`, `mfmaBLane` (BLGP) and `mfmaPermuteInput`. Which group
  width and controls a target uses is a property of each binding, not of the layout: the
  signed-byte table is `Int.MfmaI8.binding` (`RjArith/Int/MatrixI8.lean`, checked against every
  entry by `mfmaI8_bindings`); FP bindings define their own (gfx950 FP32 uses a different A rule,
  `a_lane_f32_gfx950`, and B rule, `b_lane_perm_gfx950`, which are not here).
- **CDNA sparse SMFMAC (`src/mfma/sparse_layout.h`).** `SmfmacLayout` (CDNA3/CDNA4 × 16-bit/8-bit),
  `smfmacSparseLoc` (compressed A element and selector nibble), `smfmacDenseLoc` (dense B) and the
  ABID metadata-set selection `smfmacIndexShift setBits controls` (`set_bits = M * K / 64`); the
  integer forms' own expression is `smfmacIntegerIndexShift` (`smfmacIndexShift_integer`).
- **gfx1250 (Wave32).** `gfx1250Input perWord block index k` (`swmmac1250_input_index<Bits,
  Block>`: dense 8-bit WMMA is `perWord = 4, block = 16`, dense 16-bit `2, 8`
  (`gfx1250_half_index`), sparse B `K / 4`, compressed A `K / 8`), `gfx1250Output` (32-bit C/D)
  and its inverse, `gfx1250PackedOutput` (packed 16-bit C/D), `gfx1250SparseSelected` (2:4
  metadata of compressed position `t`). FP forms: `gfx1250F32Input` (FP32 A/B),
  `gfx1250PackedOutputPair` (packed 16-bit C/D by row pair), the mixed-format layouts of
  `src/wmma/gfx1250_mixed.h` (`gfx1250MixedInput`, `gfx1250MixedPiece`, `gfx1250MixedOutput`,
  M 16 or 32) with `readPacked` (`matrix_read_packed`) and `matrixFormatBits`, the scale operand
  byte `gfx1250ScaleField`, and the gfx1251 FP64 register pairs `gfx1251F64Input`/
  `gfx1251F64Output` (`src/common/dense_f64.h`), each output with its bijection lemma.
- **gfx11/gfx12 WMMA (`src/wmma/layout.h`).** `wmmaHalfInput`, `wmmaHalfOutput`, `wmmaGfx12W32K`,
  `wmmaGfx12PackedLocal`, `wmmaGfx12IntegerStageK`.
- **gfx12 SWMMAC (`src/wmma/sparse_layout.h`).** `SwmmacIndex.bankBits`/`mask`/`shift`,
  `swmmacAField`, `swmmacIndexSlot`, `swmmacSelectedK`, `swmmacBField` (8- and 16-bit),
  `swmmac4Position`, `swmmac4IndexSlot`, `swmmac4AField`, `swmmac4BField` (4-bit), and the
  destination `swmmacDest` (Wave64 32-lane sections), which equals the gfx12 32-bit
  `wmmaHalfOutput` (`swmmacDest_eq_wmmaHalfOutput`).
- **Controls.** `mfmaCbszMask`, `mfmaAbidShift`, `mfmaBlgpShift`, `wmmaSignedA`, `wmmaSignedB`,
  `wmmaClamp`, `swmmacIndexKey1`/`2` and `matrixIgnoredFpFlags` (`kMatrixIgnoredFpFlags`).

A layout fixes where an element is, never the order in which a kernel combines elements:
accumulation order and grouping (the gfx942-exact even/odd grouping, `sparse_float_row`'s order,
the two CLAMP stages of gfx12 integer SWMMAC) stay in the kernels.

The element decoders are not layouts and sit with the kernels: FP8/BF8 (`fp8ToF32`), FP6/BF6/FP4
(`matrixDecodeSubbyte`, `matrixDecode`, `src/mfma/mixed_formats.h`) in
`RjArith/Amdgpu/Matrix/Accumulate.lean`; the gfx1250 scale decoders (`decodeScale`: E8M0, E5M3,
E4M3) and the FP64 pair read (`f64Read`) in `RjArith/Amdgpu/Matrix/Wmma1250.lean`.

Not covered yet (FP units add them beside the existing definitions): the gfx950 FP32 MFMA lane
rules (`a_lane_f32_gfx950`, `b_lane_perm_gfx950`), MFMA F64's 64-bit elements spread over two
VGPRs, and `mfma_clamp_overflow`.

The integer kernels state each output element over logical matrices (`MatrixI8.aElem`/`bElem`):
`matrixI8Kernel_wrap` (`D[i][j] = C[i][j] + Σ_k A[i][k] * B[k][j]` modulo 2^32 for any output
bijection), `matrixI8Elem_sat` (saturated once) and `matrixI8Elem_perPass` (gfx950, per
16-element K pass); for whole calls `mfmaI8_gfx908_32x32x8_wrap` and `mfmaI8_wmma_wrap` (operand
placement `mfmaI8_gfx908_32x32x8_placement`); sparse `sparseI8Kernel_word`/`sparseI8Elem_wrap`
and gfx12 `swmmacKernel_word`/`swmmacElem_wrap`, for whole calls `smfmacI8_16x16x64_wrap` and
`swmmacI32_iu8_w32_wrap`; DOT lanes `dotLane_wrap`, `dotLane_clamp_signed` and
`dotLane_clamp_unsigned`. The vector-tested integer paths are tied to the
helpers FP units reuse: `MatrixI8.index_eq_permuteInput` (`mfmaInputIndex` then
`mfmaPermuteInput`), `SparseI8.pair_selected_wmma` (`gfx1250SparseSelected`) and
`smfmacIndexShift_integer` (`smfmacIndexShift`).

## Semantics modes

- Mirrors take the raw `flags` and reproduce the upstream validation order;
  reserved modes return `INVALID_FLAGS`.
- Mode 1 (best-effort) falls back to loose where strict rejects, as upstream
  does; 707 entries are loose in mode 1.
- Mode 7 is translated per entry from the probe: it equals an explicit mode for
  3,886 entries; the 178 with dedicated behaviour (78 numerically) get their own
  definitions.
- Data-dependent rejection (8 gfx1250 packed FP16 min/max entries reject NaN
  inputs in strict mode) is part of the mirror, not an error of the port.

## NaN freedom

`Core/NaN` implements SPEC decision 6. `ElemFormat.isNaN` classifies f16, bf16, f32, f64, OCP
and FNUZ FP8 encodings with masks that `bv_decide` bit-blasts. `laneBits` concatenates a
lane's VGPR words with `++` (VGPR 0 lowest) and `ElemLayout.elem` slices it with
`extractLsb'`; `elem_one`/`elem_two` rewrite elements of one- and two-VGPR operands into
slices of the words, so with `ElemFormat.width` in the simp set `bv_decide` proves element
facts (`isNaN_f64_two`). Mirrors return a `MirrorOut`: per VGPR output operand
the representative value and a per-(lane, element) `Freedom` map, `Freedom.exact` or
`Freedom.written exec written` for floating-point outputs of loose-model calls. Proofs quantify
over `OutOperand.Allowed`/`MirrorOut.Allowed` (Bool forms `allowed`, agreement lemmas), never
over the representative alone, and use `allowed_refl`, `allowed_exact`, `allowed_nonNaN`,
`allowed_NaN`, `allowed_lane_exact` and `allowed_inactive`. Bits above the last whole element
(whenever 32 times the VGPR count is not a multiple of the width, e.g. `fp6` in 4 VGPRs or
`f64` in an odd number of VGPRs) compare exactly, a stricter reading than the SPEC text.
Scalar words (per-element freedom), element arrays, structs and status registers (exact) are
the other `Output` kinds of `MirrorOut` (`RjArith/Core/Output.lean`, "Mirror calling
convention"). Compiled code evaluates `allowed`, `elem` and `rest` through proved-equal
word-level definitions ("Compiled output comparison").

## Float layer

`RjArith/Float/` is the floating-point layer every FP family builds on; `RjArith/Amdgpu/` adds the
AMDGPU guest controls and policies. It is generic over formats, total, kernel-reducible (closed
examples check with `decide +kernel`) and free of `Float`. The FP32 binary family
(`RjArith/Amdgpu/Fp/Binary.lean`, 52 entries) is its pilot.

### Modules

| Module | Contents |
|---|---|
| `Float/Format` | `Format`: `signed`, `expBits`, `manBits`, `bias`, `specials` (`ieee`; `nanAllOnes`: no ∞, the all-ones magnitude is the NaN, the all-ones exponent otherwise normal; `fnuz`: one NaN `0x80`, no −0; `none`), `subnormals` (false: a zero exponent field is normal, E8M0). Instances `f16`, `bf16`, `f32`, `f64`, `tf32`, `fp8E4M3`, `bf8E5M2`, `fp8E4M3Fnuz`, `bf8E5M2Fnuz`, `fp6E2M3`, `fp6E3M2`, `fp4E2M1`, `e8m0`; `Format.ofElem?` maps every floating `ElemFormat` (`fp6` is ambiguous and has no NaN). Field accessors, `emin`, `maxFiniteMag` |
| `Float/Exact` | `Exact`: `(-1)^neg * sig * 2^exp` (`Nat` significand, `Int` exponent, signed zeros). Exact `add`/`sub`/`mul`/`fma` with the IEEE zero-sign rule (needs the `RoundingMode`); `div`/`sqrt` return sticky proxies (at least `prec + 2` bits, last bit set iff inexact) that round like the true result to any precision up to `prec` (callers decide division by zero first); `cmp`/`cmpAbs`; `RoundingMode` (`nearestEven`, `towardPos`, `towardNeg`, `towardZero`, `nearestUp` = ties toward +∞) |
| `Float/Unpacked` | `Class`, `Value` (finite `Exact`, `inf`, `nan neg quiet payload`), `Format.decode`/`classify`/`finiteValue`/`toExact?`, special encodings (`zeroBits`, `infBits`, `maxFiniteBits`, `nanBits`: the largest finite value on a format without a NaN), `quiet`, `negBits`/`absBits`, `flushSubnormal` (keep sign or `+0`), and `NaNRule f` (quiet or not, or a canonical encoding of the format's width) with `select`: the first NaN in a caller-given priority order |
| `Float/Round` | `round f opts x : Rounded f` (encoding and `Status`), `RoundOpts`: `mode`; `tininess` = `beforeRounding` (the exact value; IEEE "before rounding"), `unboundedExponent` (rounded to the format's precision with an unbounded exponent; IEEE "after rounding" and upstream's `rounding_status.h` rule) or `deliveredResult` (the delivered, gradually underflowed result is subnormal or zero; upstream's host-result tests); `flushOutput` (tiny → zero of its sign, inexact and underflow; a format without a zero applies `noSubnormalTiny` with the flags it has without flushing); `overflow` = `ieee` (∞, or the format's NaN without ∞, for nearest and away-from-zero rounding; largest finite toward zero) or `saturate`; `underflowNeedsInexact`; `unsignedNegative` (`nan`, `magnitude`, `smallest`) and `noSubnormalTiny` (`nan`, `smallest`) for unsigned formats and formats without subnormals or zero (E8M0), both defaulting to the NaN with invalid so that no value is chosen silently (on a format without a NaN, `Format.hasNaN` false, that rule gives the distinct `Rounded.missingNaN` outcome, invalid with a non-NaN encoding, which no predefined format reaches). Overflow is judged on the unbounded-exponent rounding and inexact on the delivered value; tininess follows the `tininess` option (default `unboundedExponent`). Also `roundPrec` (unbounded exponent), `roundOdd` (round to odd, upstream's FP64 intermediates), `roundsUp`/`roundMag` (the increment rule of `round_increment.h`), `roundingCauses` (`rounding_causes`) |
| `Float/Narrow` | the bit-level narrowings of FP32 encodings that upstream's FP8/BF8/FP6/BF6/FP4 conversions use, with nearest-even or stochastic rounding (`Rounding.nearestEven`, `Rounding.stochastic seed`): `narrowFinite` (`narrow_finite`, FP4/FP6/BF6), `narrowFp8` (`narrow_fp8`, policies gfx12, gfx950, FNUZ, OCP, E5M3, saturation, output flushing), `scaledNarrowFp8Gfx950`, `scaledNarrowEncode`, `nextSeed` (`narrow_next_seed`), `sigMask` (`scaled_sig_mask`) ("Stochastic rounding" below); the FP32 to BF16/FP16 rules of `float16_conversion_impl.h`: `narrowBf16`, `narrowF16Sr` (inherited), `narrowBf16Gfx950`, `narrowF16SrGfx950` |
| `Float/Convert` | the format-generic conversion model of `conversion/model/conversion.h`: `FloatRounding` (direction, `flushTiny`, `saturate`, power-of-two `prescale`) and its `RoundOpts` (unbounded-exponent tininess); `narrow` and `widen` between formats (one rounding of the exact value; NaNs keep sign and top payload bits, quieted, `widen` optionally not), `fromInteger`, `f32ToInteger` (saturating, any `RoundingMode`, `NanResult` zero or saturate by sign) |
| `Float/Half` | the FP16 encoders shared by many families (`common/float_encoding.h`, `common/half_conversion.h`), on encodings (FP16 as `BitVec 16`: sign bit 15, exponent bits 14-10, fraction bits 9-0): `floatToF16` (`float_to_f16`: nearest even, no flushing, optional saturation, NaN payload truncated but nonzero and unquieted) |
| `Float/RoundEq` | `RoundEq P x y` (same rounding to every precision up to `P` bits, `round_congr`) and `Exact.addR` (`add` with a far addend folded into a sticky bit, `roundEq_addR`), for the compiled twins of the rounding sites (see "Compiled Float layer") |
| `Float/Status` | `Status`: invalid, input denormal, div0, overflow, underflow, inexact; `or`; `causes`/`ofCauses` convert to the `RJ_ARITH_EXCEPTION_*` bits |
| `Float/Host` | the C++ `float`/`double` operations of loose and compatibility code at CPU level 0: `add`, `sub`, `mul`, `div`, `sqrt`, `fma` (glibc 2.35 `fmaf`), `convert` (`cvtss2sd`/`cvtsd2ss`), comparisons, `isFinite`, `fabs`; correctly rounded to nearest even with gradual underflow; NaNs by the x86 SSE rule (quiet copy of the first NaN operand in source order, else the second; invalid operations give the default NaN `0xffc00000`/`0xfff8000000000000`; conversions keep sign and top payload bits) |
| `Amdgpu/Policy` | `GuestFp` (guest rounding as `RoundingMode`, input/output flushing, IEEE, DX10_CLAMP_OFF, FP16_OVFL, FP16 input-denormal override), decoded once per call by `GuestFp.ofFlags`; `Fp32Target` (`isRdna3`, `isGfx1250`; `gfx11`, `gfx942Legacy`, `gfx12`, `gfx1250`); `defaultNaNF32`; `fmaNaN t g : NaNRule .f32` (order A, B, C; quiet unless RDNA3 without IEEE; 0 × ∞ first); `SelectionNaN` (`number`, `propagate`, `legacy firstNaN`) |
| `Amdgpu/Modifiers` | `alu.h` (ABS, then NEG, then input flushing; bitwise and host OMOD; CLAMP; the RDNA3 OMOD gate; FP16 OMOD thresholds), `float_output.h` (`floatOutput`, `selectionOutput`, `divisionScaleBits`, generic over IEEE formats), `output_modifier.h` (`OutputPolicy.scale`/`clampBits`/`apply`), SDWA output (`sdwaScaleF32`, `scaleSdwaWave`, `withSdwaOutput`) |
| `Amdgpu/Fp/Fma` | the FP32 FMA model (`fmaValueF32`, `fmaInstructionValue`) and the `fma.cpp` templates the binary family calls (`fmaWithDpp`, `fmaEntry`) |

### Stochastic rounding

Upstream's conversions to the 8-, 6- and 4-bit formats do not round exact values: they narrow
the FP32 source encoding with integer operations, so `Float/Narrow` translates those procedures
bit for bit instead of extending `round`. A narrowing takes `Rounding.nearestEven` or
`Rounding.stochastic seed`; the seed is the 32-bit SR operand of the instruction. SR comes in two
forms, both faithful to the upstream helpers:

- *aligned* (`narrow_finite` without gfx950, CDNA `narrow_fp8`): the addend is the seed's top
  `shift` bits, `(sig + (seed >> (32 - shift))) >> shift`, with `shift = 23 - F + alignment`, so it
  is aligned to the discarded bits of the source significand at the target's position (subnormal
  targets discard more); values below half the smallest nonzero target value are a signed zero
  (the tiny cutoff of `narrow_finite`);
- *fixed-width* (RDNA gfx12/gfx950 `narrow_fp8`, gfx950 `narrow_finite` and
  `scaled_narrow_fp8_gfx950`): the significand is first shifted right by the subnormal alignment
  (and, for scaled conversions, masked to the source format's precision, `sigMask` of F32, F16 or
  BF16), then `(aligned + (seed >> (9 + F))) >> (23 - F)`.

Both then add the target exponent (`(exponent - 1) << F`) and clamp to the largest code
(`max_code`, or the FP8 policy's `limit`, one below the terminal code when saturating). Packed SR
forms advance the seed per element with `nextSeed` (`(s << 1) ^ (s >> 31 ? 0xc5 : 0)`). The
conversion batch calls these per element; nearest-even narrowing equals `round` on ordinary values
(`narrow_examples`) but keeps upstream's NaN codes, saturation and tiny cutoff, which `round` does
not model.

### Writing a kernel on the layer

1. Follow upstream's control structure: validation, DPP, EXEC and modifiers in upstream order
   (`Core/Flags`, `Core/Dpp`, `Amdgpu/Modifiers`).
2. One flag pattern: raw `flags` only for validation and the semantics mode (`validate`,
   `resolveCompatibility`, `isExact`, `reportsFpStatus`); every guest FP control through a
   `GuestFp` decoded once per call (`let g := GuestFp.ofFlags flags`) and passed to the helpers
   (`aluInputBits x m g.flushIn`, `scaleOmodF32Bits v omod g.rounding`,
   `rdna3OutputModifiers g inst`); target template parameters as an `Fp32Target` (or the
   family's own target record).
3. Handle special operands explicitly in upstream's order, with the NaN policy as data: a
   `NaNRule` and an operand list (`fmaValueF32` checks 0 × ∞ before any NaN, then
   `(fmaNaN t g).select [a, b, c]`).
4. Compute the finite case as one exact value (`Format.finiteValue`, `Exact.add/mul/fma`, or a
   `div`/`sqrt` proxy) and one `round` with explicit `RoundOpts` from the guest controls
   (`g.rounding`, `flushOutput := g.flushOut`, the tininess rule upstream states).
5. Upstream's integer models build round-to-odd FP64 intermediates (`fma_finite_round_odd`) and
   narrow them (`fma_narrow_f32`). Round-to-odd at `p + 2` or more bits followed by rounding to
   `p` bits equals rounding the exact value directly, so a kernel rounds the exact value once
   (the specification form the prover wants); when an intermediate has fewer bits, or upstream
   observes the intermediate itself, use `Exact.roundOdd`/`roundPrec` explicitly. The FP32 FMA
   (`fmaValueF32` = `round .f32 { mode, tininess := .unboundedExponent, flushOutput }` of
   `a * b + c`) is validated this way against every FP32 binary vector. `Float/FmaInteger`
   transliterates `fma_finite_round_odd` and proves it returns the binary64 encoding of
   `Exact.roundOdd 53` of the exact sum for every nonzero result (`fmaFiniteRoundOdd_eq`).
6. Host-float code (loose loops, inherited status classifiers) translates operation by
   operation with `Float/Host`, in source order: `x + y` is `Host.add f x y` (the NaN of a
   two-NaN call is `x`'s). Those NaNs matter only on bit-exact paths (gap G4); in this unit they
   reach only status causes or NaN-free loose outputs.
7. Status: `Rounded.status` or `roundingCauses`, ORed per lane and converted with
   `Status.causes`; classify from the (routed) sources before the destination is written.
8. Results that feed NaN freedom report which lanes they wrote (`Amdgpu.Fp.BinaryResult`), so a
   mirror frees exactly the written lanes of loose calls.

Later batches extend rather than replace: FP16/BF16 arithmetic uses `round .f16`/`.bf16`
(with `overflow := .saturate` where upstream saturates under FP16_OVFL), conversions round to the
8-, 6- and 4-bit formats with their own overflow rules and `nearestUp` for integer destinations,
FP64 uses `round .f64` and the `div`/`sqrt` proxies, and stochastic rounding is the bit-level
`Float/Narrow` API above.

### Validation

Each module checks boundary examples with `decide +kernel` (subnormal ties and directed
rounding of tiny values, overflow thresholds per mode, the three tininess rules with flushing,
small-format overflow, host NaN propagation and conversions, OMOD/CLAMP/SDWA scaling, FMA NaN
order and zero signs, the MUL and ADD status classifiers). End to end, the FP32 binary entries
pass all upstream (V1) and oracle vectors in every mode (strict: the FMA model; loose: `Float/Host`;
modes 3 and 7: the status classifiers), plus larger sets: `tools/gen_vectors.py --budget 4000
--seed 20261207` for the 52 entries and `oracle/gen_fp32_binary.c`, which concentrates operands
on the subnormal, overflow, cancellation and tie boundaries with every rounding mode, flushing,
IEEE mode, OMOD, CLAMP, SDWA and DPP. Two reference checks test the layer below the entry points:
`oracle/host_ieee` compares `Float/Host` with the C compiler and glibc on the oracle host (float
and double `+ - * / sqrt fma`, conversions, comparisons, NaN operands; it refuses to run unless
its NaN probe shows glibc on the fma3 `fmaf`/`fma` path the reference requires, docs/SPEC.md §3), and `oracle/fp_helpers`
compiles the upstream headers themselves (`fma_value_f32` with any addend, `fma_narrow_f32`,
`rounding_causes`, the status classifiers, selections, `alu.h`, `float_output.h` for FP16/32/64,
`output_modifier.h`, SDWA scaling, and every narrowing of `Float/Narrow` with both rounding forms,
all FP8 policies and the FP4/FP6/BF6 targets, on FP32 exponent fields 88 to 160 (through the FP8
top-of-range branch) with SR seeds at the carry thresholds of both SR forms) and replays their
results through the Lean translations
(`lake env lean --run oracle/<check>/check.lean FILE`). `oracle/round_ref` checks `round` itself
against an exact Python reference (`fpref.py`, Fractions) for every format, mode, tininess rule,
flush and overflow choice and the unsigned and no-subnormal rules (E8M0), and checks that rounding
the round-to-odd intermediate `Exact.roundOdd (manBits + 3) x` gives the same encoding and flags.

## Host floating point

- No `Float` anywhere in `RjArith`. Loose and compatibility paths that use host IEEE operations
  are modelled by `Float/Host` ("Float layer" above): correctly rounded binary32 and binary64
  in the default environment, with the x86 SSE NaN rule made explicit.
- NaN payloads from host operations depend on the compiled code (G4, observed for 107 entries;
  the baseline WMMA reduction alternates operand order with k mod 4). `Float/Host` takes
  operands in source order; a site whose compiled order differs gets a named NaN rule observed
  from the pinned binary and re-checked on every re-pin.

## Proofs

- Integer, bit and lane kernels are written over `BitVec` operations that
  `bv_decide` supports (the BITOP3 seed proves selector, XOR3 and operand-swap
  lemmas for all inputs). `rjlint` reports the compiler trust these proofs add.
- FP kernels get exact-value specifications beside the implementations; small
  IEEE formats are cross-checked against `fp-lean` in the test package.
