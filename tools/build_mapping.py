#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Phase 0 join: semantic mapping, primitives, gaps, qualification and gfx1250 coverage.

Reads only committed data: the per-method tables in inventory/db (M1 entry_points, M4 impl, M5
functions/closure, M5b dynamic_closure and m5b_nan_only, M7 gfx1250_instructions, M8
entry_modes/entry_probe/control_combinations, discrepancies/*), the optional V1 manifest
(inventory/upstream_vectors.manifest.json), the optional translation status
(inventory/lean_status.json, tools/lean_status.py), docs/SPEC.md, RjArith/Api/*.lean and upstream text
(header contracts and COVERAGE.md under $RJ/lib/arith), and writes
  inventory/db/semantic_mapping.jsonl  one record per M1 declaration (SPEC 7.2 schema)
  inventory/db/primitives.jsonl        semantic primitive groups -> M5 functions -> entries
  inventory/db/gaps.jsonl              SPEC 10 gaps G1-G6, generated (entry, mode) gap rows and
                                       modelable libm notes
  inventory/db/gfx1250_coverage.jsonl  final gfx1250 classification per M7 instruction
  inventory/views/{public_api,semantic_mapping,gfx1250_instruction_mapping,discrepancies}.csv
  inventory/views/primitive_graph.dot
Derived values come from the tables or cited upstream text; anything else is "unknown".
tools/validate_inventory.py --regenerate reruns this tool and report.py and diffs the outputs.

Per-entry record (semantic_mapping.jsonl), beyond the M1/M4 fields copied verbatim (signature
params are [type, name]; roles are in operands). Fields with no content (per-mode host_fp_ops,
libm, gaps, g4, primitives, data_dependent_rc, nan_freedom; operands.reads_output(_by_mode)) are
omitted, so absence means none (for nan_freedom: the value "none", which is written only
together with a rule):
  architectures   the arch suffix, plus "gfx1250" when M7 lists the entry in some instruction's
                  rj_wave32_reachable. Only the gfx1250 VM bindings were joined, so the list is a
                  lower bound; an unsuffixed entry no gfx1250 instruction reaches is ["unknown"].
  gfx1250_instructions  M7 instructions whose rj_wave32_reachable contains the entry.
  isa_mnemonics   one {arch gfx1250, mnemonic, encodings (M7 xml_encodings)} per such instruction,
                  then {arch other, mnemonic "unknown"} (no other VM bindings were joined).
  controls        M8 control-bit probe (see controls()): param, accepted[mode] = [control-word
                  mask, flags mask] for modes 0 and 2 ("unknown" where the default-control rc is
                  not 0), unsupported/crash masks when non-zero; other modes unknown.
  exec            semantics "masked" when the declaration has exec_mask, else "ignores EXEC", citing
                  rj_arith_common.h; details "unknown".
  write_order     header sentences that state an output write order (WRITE_ORDER), with
                  file:line (TextIndex.write_order): those of the entry's contract that apply to it
                  by the contract rule below; else those of the entry a `same ... contract as
                  rj_arith_X` sentence names; else, for a spelling note (SPELLING), those of the
                  declaration above the note; else, for an entry with two or more outputs, those of
                  the nearest section block above it (a comment block followed by a blank line and
                  another comment block). A sentence naming an output the entry lacks (OUTPUT_WORDS)
                  is dropped. Else "unknown".
  modes[m]        the semantic modes 0, 1, 2, 3, 7: support (entry_probe.mode_support), any_success
                  (some M8 input set returns rc 0), data_dependent_rc, qualification (below);
                  for modes with any_success the M5b host FP ops (from the M5 fp_ops of the
                  executed functions), primitives when they differ from primitives.dynamic; libm
                  calls (reference build; each name classified "gap:<id>" or "modelable"), gap ids
                  and g4 (the G4 row kinds: observed, candidate). Mode 7 adds compat: probe (label
                  of entry_probe.mode7_matches: [] -> dedicated; contains 2 -> strict; else
                  contains 3 -> strict+status; [1] -> best-effort; else contains 0 -> loose),
                  matches (numeric_matches only where they differ), static (M4 compat_resolution as
                  a label) and consistent (the static mode is in the match set; "unknown" without
                  an M4 value). nan_freedom, nan_freedom_rule, nan_freedom_controls and
                  nan_freedom_control_exceptions: NaN freedom (below). The reserved modes 4..6 are summarized in reserved_modes.
  operands        inputs/outputs by M1 role with M8 extents: read_extent(_elems) of mode 0 (plus
                  the mode-7 value where it differs), write_extent (or write_extent_by_mode where
                  successful modes differ), output_read/value_extent, reads_output(_by_mode);
                  every output has nan_layout (below).
  closure         static (M5): size, host_fp, fp_ops, libm, libm_shipped, external class counts,
                  status "closed" unless an external is unresolved; dynamic_size (M5b) per mode.
  primitives      static: primitive ids of the static closure's functions; dynamic: union over
                  the modes with any_success of the executed functions' primitives.
  gaps            gap ids over all modes (per-mode ids are in modes[m].gaps).
  qualification_text  the entry-level text tier (rule 3 below) with its evidence clauses
                  ({at file:line, quote sentence, match kind}) or the ambiguous candidates;
                  status_tier/status_evidence_at for mode 3; isa_identity_at lists ISA-identity
                  clauses that matched the entry (recorded, never a tier).
  lean            mirror and mirror_module: for an entry inventory/lean_status.json records as
                  registered, the declared name of its mirror (namespaces as declared) and the
                  module RjArith.Api.<File> declaring it, found through the `mirrors%` registries
                  of RjArith/Api/*.lean; otherwise mirror is the conventional RjArith.Api.<entry>
                  and mirror_module is absent (no unit has created it; the Lean kernels behind a
                  mirror are named by its unit, not planned here). kernel_source: the final entry
                  after public forwards (forwards_to.kind "public") when it differs. strategy
                  names the forwarding shape (kind and target). status: the entry's status in
                  inventory/lean_status.json (not-started, failing, partial or passing;
                  tools/lean_status.py: registered rjtest mirror and vector results),
                  "not-started" when that file is absent. Utility entries (category utility:
                  no int f(uint64_t flags, ...) contract, so no rjtest mirror or vectors) have
                  status "utility" and no mirror; kernel and kernel_module name the Lean def
                  under RjArith/ (outside RjArith/Api) whose doc comment's first line names the
                  entry in backticks, when one exists.
  verification    upstream_vectors: per-entry record count from the V1 manifest (a
                  records_by_entry map at top level or under "entries"; entries missing from the
                  map count 0); without such a map, 0 for entries the manifest lists as not
                  exercised and "pending" otherwise (also when the manifest is absent).
                  differential "planned"; proofs [].
                  exhaustive_candidate: 0 < per-lane input bits <= 24 (exhaustive_bits, with the
                  per-operand terms in exhaustive_rule). Bits come from the M8 extents (maximum of
                  modes 0 and 7): every vgpr_in operand counts 32 bits per VGPR read, except that
                  a single-element non-packed source read as one VGPR counts the element width of
                  the mnemonic's source type (last type token: f16/bf16/i16/u16/b16 16,
                  fp8/bf8/i8/u8/e8m0 8, fp6/bf6 6, fp4 4); packed (pk), dot, sad/msad/qsad/mqsad/
                  lerp and matrix (mfma/smfmac/wmma/swmmac) operations never reduce. Scalar
                  parameters count their C width (the controls/mode modifier words are excluded,
                  like instruction_flags, because control bits are enumerated separately); const
                  pointer inputs count read elements x pointee width. Outputs in reads_output
                  count 32 bits per VGPR (output_value_extent) or pointee width per element,
                  except the preserved remainder of a single-element destination narrower than
                  32 bits (old upper half of an FP16 result), which counts 0. Missing extents or
                  unknown pointee types give "unknown" (not a candidate).

Qualification tier per (entry, mode), first rule that applies. Evidence is a list of
{at, quote}; for text tiers it is the string "qualification_text" (or
"qualification_text.status" for mode 3), pointing at the entry-level evidence; an unknown text
tier has no evidence field.
  1. rejected       no M8 input set returns rc 0 in that mode (modes 4..6 always); a
                    data-dependent rc (some sets rejected) is noted, not rejected.
  2. loose          mode 0 (rj_arith_common.h: "Mode 0 is loose."); mode 1 when modes 2 and 3
                    both have no successful input set and mode 1's rc and output hashes equal
                    mode 0's on every input set (best-effort "permits loose fallback"; recorded in
                    the rule field); mode 7 when its probe match set contains 0 and neither 2 nor 3.
  3. text tier      the entry's header contract and COVERAGE.md are split into sentences
                    (contract blocks are found by matching M1's contract text in the header;
                    COVERAGE.md headings and tables are skipped; a sentence may start with a
                    lower-case gfx name or identifier such as bit_exact_strict_with_fp_status) and the sentences into clauses at ";" and at ", while"/
                    ", plus"/", whereas". A clause's tier:
                    isa-identity ("ISA identity", "share(s) RDNA 3's", "equivalence (is) assumed",
                    "assume(s/d) X match/equal", "assumed (to be) equal", "assume(s) gfx...");
                    inherited-model ("inherit*" followed within five words by model, arithmetic,
                    behavior, software, emulator, numerics or rules; "unqualified";
                    "without/no/not (a) (new) (empirical) (hardware) qualification";
                    "software-model reuse"; "not (x) qualified"; "not/n't inherit" does not count;
                    a clause about SDWA states a feature, not the entry, and does not count);
                    hw-captured only for a capture/calibration/qualification statement about
                    results (HW: "calibrat*", "hardware-captured", "captured on/against",
                    "captured <device>", "captures establish/match/show/confirm/qualify",
                    "match(es) ... captures", "against ... captures", "(<device> captures)",
                    "empirically exact on", "qualified against"), not bare device names, "matching
                    hardware", "captured raw encodings" or "captured before writes"; a phrase is
                    negated by not/no/without/pending/until/never/nor/n't within the six words
                    before it or by "is/are/does not" within the four words after it. An
                    adjectival claim ("MI350X-calibrated packed FP16 X") covers only the names
                    after it when there are any. A capture clause whose subject is a modifier or
                    feature (FEATURE_SUBJECT: OMOD, CLAMP, SDWA, DPP, NaN priority, modifiers,
                    RJ_ARITH_ flags) or that qualifies results "with active/effective
                    [<arch>] <feature>" is feature-scoped: recorded in
                    qualification_text.feature_scope_at, never a tier. A capture clause that names
                    capture devices (DEVICE: MI300X, MI350X, W7900, RX 7900, RX 5700, RX 6800, or
                    gfx ids naming captures) none of which belongs to the entry's architecture
                    (gfx10 covers gfx1010/gfx1030, gfx9 covers gfx908/gfx90a) is dropped and
                    recorded in device_mismatch_at.
                    Within a clause isa-identity or inherited-model take precedence over
                    hw-captured (they qualify the capture claim); isa-identity together with
                    inherited-model makes the clause ambiguous.
                    A contract clause applies when it names the entry's architecture as a subject
                    or names no architecture at all; when the contract block covers several forms
                    (distinct mnemonic/suffix pairs) it must also name this entry's form: named
                    mnemonics (V_/S_ names, typed "FP32 OP" spellings, bare operation words
                    matched against mnemonic components) decide first, else type descriptors
                    ("single BF8", "packed FP8/BF8", "FP32") must share a type with the mnemonic
                    and agree on packing. A COVERAGE.md clause applies when it names the
                    entry (an rj_arith_ name, or a suffixed v_/s_ entry stem, with {a,b}
                    alternatives; wave suffix ignored), or names the entry's architecture as a
                    subject together with its mnemonic (V_/S_ names with "/"-alternatives, braces
                    and `_*` prefixes; "FP16/FP32/FP64/F16/F32/F64/BF16 OP/OP" spellings; matrix
                    shape lists such as "FP32 MFMA (`32x32x2`, ...)") or, only in clauses that name
                    no operation at all (no mnemonic and no bare operation word), a word of its M1
                    family. Only names some M1 mnemonic or entry stem equals or extends count
                    (flags such as UNSUPPORTED_FP_STATUS do not).
                    Architecture mentions: suffix aliases (gfx950: MI350X, CDNA4, CDNA3/4;
                    gfx942: MI300X, CDNA3; gfx1250: CDNA5; gfx12: RDNA4, gfx1200, gfx1201; gfx1150:
                    gfx1151, RDNA3.5; gfx1010: RDNA1, RX 5700; gfx1030: RDNA2, RX 6800; gfx10:
                    RDNA1/2; gfx908: CDNA1; gfx90a: CDNA2; gfx9: CDNA1/2; unsuffixed: "unsuffixed",
                    "without _gfx12", RDNA3, gfx1100, gfx11, W7900, RX 7900). A mention is a reference, not a
                    subject, when followed by "'s", when it sits in "the ... <arch> ... model", or
                    when one of with/against/than/from/to/of/as/like/match*/follow*/inherit*/
                    share*/reus*/retain* precedes it within two words (after an optional "the").
                    ISA-identity clauses describe instructions of one architecture reusing another
                    architecture's entries, so they are recorded in isa_identity_at and never
                    assigned as a per-entry tier.
                    All remaining applicable clauses must agree; otherwise (or with an ambiguous
                    clause) the tier is "unknown" and the candidates are listed in
                    qualification_text.ambiguous. The text tier applies to modes 1, 2 and 7 when
                    rules 1-2 leave them open; mode 3 uses only the clauses that themselves state
                    FP-status behaviour positively (a STATUS mention and no STATUS_NEG word:
                    unsupported, rejected, no, not, without, keeping, unused, ...), and is
                    "unknown" without one; mode 3 is hw-captured only when the entry-level tier is
                    hw-captured too. No applicable clause:
                    "unknown". The match kind (contract:arch, contract:block, coverage:entry,
                    coverage:mnemonic+arch, coverage:family+arch) records how each clause was
                    attached.

Primitives: each M5 function is attached to the first group whose path pattern matches its
defined_file (PRIMITIVES below: the 23 survey groups plus validation-dispatch, fp-arithmetic,
host-libm-math and dual-issue, which the file layout needs); unmatched functions are
unattached. primitive_graph.dot has an edge P -> Q weighted by the number of call/reference
edges from functions of P to functions of Q.

Gaps: G1-G6 are parsed from docs/SPEC.md section 10 (with the section 11 decision 3 applied to
G1/G3). Generated rows (all lower bounds: M5b closures cover default controls and the eight M8
input sets): every (entry, mode) whose M5b libm_called (reference build) contains tanhf (G1),
exp2/log2 (G2) or exp2f/log2f (G3), kind libm-noncr, and the mode-0 rows again for mode 1 where
its nan_freedom is per-call (the calls strict rejects run the loose model, which the
default-control mode-1 closure need not show, e.g. gfx950 V_EXP_F32 with an active OMOD,
cdna_unary.cpp:81-90; evidence_mode 0 marks the cited mode-0 closure); every (entry, mode) of
inventory/db/m5b_nan_only.jsonl (NaN-only output differences between the instrumented and
reference builds, written by tools/dynamic_closure.py; the triple counts must equal M5b's
m8_outputs:nan_only row), kind nan-observed; and every (entry, mode) with any_success whose
dynamic closure performs host FP arithmetic (any M5 fp_op except fcmp, fabs, copysign,
is.fpclass and fneg, or a libm call), kind nan-candidate: the value is IEEE-modelable but the NaN
payload is binary-dependent unless the path repairs it. Correctly rounded libm calls (fma, fmaf,
sqrt, frexp, ldexp, ldexpf, nextafter, fmod) give one "modelable" note row per function, not
gaps.

NaN freedom (docs/SPEC.md section 3 "NaN freedom (decision 6)"; section 11 decision 6). A call is
NaN-free when it executes the loose model; then only written floating-point output elements are
free (a NaN may be any NaN of the element's format), everything else stays exact. Per arithmetic
(entry, mode), modes[m].nan_freedom is
  loose      every successful call of the mode is NaN-free;
  per-call   a call is NaN-free exactly when strict semantics reject it (mode 2 returns rc != 0 at
             CPU level 0 for the call's inputs and controls);
  unknown    the data cannot decide; treated as not NaN-free;
  none       bit-exact; the field is omitted (absence means "none") unless a rule decided it
             (exact-closure, helper-strict, upstream-nan-priority). Utility entries: n/a.
nan_freedom_rule names the rule behind a written value; nan_freedom_controls is the [control-word
mask, flags mask] of control bits M8 accepts alone in mode 0 and not in mode 2 (a single-bit
summary); nan_freedom_control_exceptions lists the two- and three-bit combinations (M8
control_combinations, mode 1 accepting them) on which that summary is wrong, as {controls (the
same mask form), strict: "rejects" (no bit is rejected alone) or "accepts" (one is)}, e.g. gfx950
V_MFMA_F32 strict accepts FLUSH_INPUT with FLUSH_OUTPUT and rejects CBSZ 5 and 6
(mfma_f32.cpp:412);
nan_freedom_evidence lists {at, quote} upstream citations (helper or exact resolver sites, NaN
promises, best-effort fallbacks).
Conservative reading of SPEC 3 (fewer calls free; closures are the M5b dynamic closures over the
eight M8 input sets with default controls, P = entry_probe.mode7_matches, S = M4
compat_resolution):
  mode 0     loose (SPEC 3: "mode 0").
  modes 2, 3 none (SPEC 3: bit-exact paths).
  mode 1     (SPEC 3: "mode 1 when strict semantics would reject that call (best-effort
             fallback)".) Mode 1 never succeeds: none. Mode 2 succeeds on no input set: per-call
             (strict-fallback, below) when a function of the mode-1 closure holds a best-effort
             fallback (its guard holds for every probed call but not for other controls, e.g.
             gfx950 V_MAD_MIX_F32 outside IEEE mode, mixed_mad.cpp:179-190); else loose
             (strict-rejects) when the mode-1 closure equals the mode-0 closure, i.e. the fallback
             executes the loose model's code; else none (exact-closure, the exact resolver sites
             as evidence) when mode 7 is exact by code (M4 static strict or strict+status, or
             helper-strict: only exact literals at the resolver sites of the mode-7 closure), the
             mode-1 closure equals the mode-7 closure and mode 1
             gives mode 7's rc and outputs on every input set (best effort runs the exact path
             that strict refuses to promise, e.g. the integer model of gfx1250 V_ADD_F32 or
             gfx908 FP16 RCP, half_unary.cpp:409-414); else unknown (closure-differs: best-effort
             runs code that mode 0 does not, so a strict rejection alone does not show that the
             loose model runs). Mode 2 data-dependent:
             per-call (strict-data) when on every input set mode 1 equals mode 0 where mode 2
             rejects and mode 2 where it accepts (rc and output hashes) and the mode-1 closure lies
             in the union of the mode-0 and mode-2 closures; else unknown (data-split). Mode 2
             succeeds on every input set: unknown (not-strict) when mode 1 differs from mode 2 on
             an input set; else per-call (strict-controls) when a control bit is accepted in mode
             0 but not in mode 2; else per-call (strict-fallback) when the mode-1 and mode-2
             closures are equal and a function of the mode-1 closure holds a best-effort fallback
             (SourceIndex.fallback_sites: under one guard, strict returns
             RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS and best effort reruns the call with
             RJ_ARITH_SEMANTICS_LOOSE; e.g. gfx950_trans_f64 under an active OMOD, fp64.cpp:1603,
             which the default-control probe never activates); else per-call
             (strict-combinations) when strict rejects a two- or three-bit combination that mode
             1 accepts although it accepts each bit alone (e.g. gfx950 V_CVT_F16_F32 keeps SDWA
             only under an active OMOD, SDWA with OMOD and FLUSH_OUTPUT, conversion16.cpp:806);
             else none. The per-call rows that record nan_freedom_controls (strict-controls,
             strict-data) also record their nan_freedom_control_exceptions.
  mode 7     (SPEC 3: "mode 7 when the code that runs in mode 7 is the loose model's (its probe
             match set contains mode 0, or its static resolution is LOOSE through
             resolve_compatibility(..., LOOSE) or loose_only and nothing on the path reads the
             semantics before that resolution)"; the resolution that counts is the one the code
             executes.) A LOOSE resolution frees mode 7 only with probe evidence and equal
             closures of modes 7 and 0 (static-loose, probe-loose): the unqualified gfx10
             V_INTERP_P1/P2_F32 compute `loose` before loose_only resolves Compatibility
             (interp_gfx10.cpp:92-93) and run the deterministic fma_f32 path in mode 7 (P = [1]:
             unknown, best-effort-only). Decision table in the
             nan_freedom_mode7 docstring. Inputs: the M4 static resolution of the entry body
             (strict wins over the probe, e.g. gfx942 V_CEIL_F32 runs its exact path in mode 7);
             helper-level resolution, which M4 leaves unresolved: the resolve_compatibility and
             loose_only call sites in the functions the mode-7 M5b closure executes (only exact
             literals: none, helper-strict, e.g. gfx908 V_SIN_F16 at half_trig.cpp:184; an
             unconditional exact or best-effort site next to one that may be LOOSE keeps a
             probe-loose entry unknown, helper-mixed); the probe match set P; equal M5b closures
             of modes 7 and 0. Interpretations: "contains mode 0" is the compat probe label loose
             (0 in P, neither 2 nor 3), since P contains 0 for most exact entries too; P is the
             full match set (status included), not mode7_numeric_matches; probe evidence needs
             equal closures; a best-effort resolution is none when mode 1 is none.
             Upstream NaN promises (project decision I1): where an upstream header or source
             comment attached to the entry promises Compatibility NaN behaviour (NaN priority,
             selection, policy, payload, quieting, canonical NaNs), mode 7 is none
             (upstream-nan-priority) even if the probe or a LOOSE resolution would allow
             freedom. Attached: the governing header comment block (the last one before the
             declaration) of the entry and of the public entries it reaches, unless the block
             names only other architectures than its entry's; the comments above and inside the
             functions of the mode-7 closure, skipping pieces that name only other architectures
             (shared templates); when the entry's definition starts by resolving Compatibility to
             LOOSE, only its own header block and definition comments (entry_promises). The gap
             report lists the promised entries whose data shows NaN-only differences (U4).
             An exact value without an M4 static resolution or a promise is unknown
             (reaches-loose) when a public entry the entry reaches is loose in mode 7, since
             controls the probe did not set may hand it the unresolved Compatibility.
nan_layout (operands.outputs[*]; SPEC 3 "Element formats"): {format, width} of the elements an
output's lane bits split into (its VGPR words for one lane concatenated, VGPR 0 lowest; a pointer
output's bytes little-endian), plus why when unknown:
  int        status (status_out, fp_status, state), masks and SCC (carry, condition, exec, scc,
             mode) and every output of a comparison (v_cmp*, v_cmpx*, s_cmp*, s_cmpk*, *_class_*),
             of the pointee width ("unknown", with why, for another C type);
  otherwise  the destination type of the mnemonic: DEST_TYPE_OVERRIDE for mnemonics whose first
             type token is a source type, with the header sentence in at/quote
             (V_INTERP_P10_F16_F32 and its RTZ form write FP32 D, rj_arith_graphics.h:224;
             gfx10 V_INTERP_P1LL/P1LV_F16 write FP32, rj_arith_graphics.h:89; audited against the
             headers: the other mnemonics with two different type tokens outside conversions and
             matrix operations, which name the destination first); else its first type
             token; for MFMA/SMFMAC/WMMA/
             SWMMAC the token after the operation (scale/scale16 skipped, bf16f32 is bf16):
             f16/bf16 16, f32 32, f64 64, fp6/bf6 fp6 6, fp4 4, integer types (i, u, b, iu) int
             of their width, fp8/bf8 8: FNUZ fp8_e4m3_fnuz/bf8_e5m2_fnuz for _gfx942 and the
             unsuffixed MFMA/SMFMAC forms (rj_arith_mfma.h:456, :580), OCP fp8_e4m3/bf8_e5m2 for
             _gfx950, _gfx12, _gfx1250 and the unsuffixed conversions (rj_arith_conversion.h:109,
             :1690); an FP8 destination of a _gfx1250 or unsuffixed form whose governing header
             comment block (the last one before the declaration) has a sentence saying CLAMP
             selects unsigned E5M3 (rj_arith_conversion.h:1608, :1694; cited in at/quote) adds
             clamp fp8_e5m3: the format of calls with CLAMP set, whose sole NaN is 0xff, so
             freedom cannot change them (common/x86_64/fp8.h:53); no type token (image_*) is
             unknown. Packed results
             (pk, F16/BF16 WMMA) split per element by the width.
G4 rows (gaps.jsonl, SPEC 3 "Effect on gaps") carry nan_freedom (of their (entry, mode)) and
covered_by_nan_freedom: true for loose, and for per-call nan-observed rows all of whose input sets
mode 2 rejects; false otherwise (a per-call nan-candidate row spans every input set). The
nan-candidate rows of modes 2 and 3 that inventory/g4_verification.json (tools/g4_verification.py)
lists carry oracle_verified (its verified: the row's rc-0 oracle records hold NaN inputs, two
distinct NaNs in one element position when the entry has two or more floating-point inputs, and
every oracle record of the entry replays through its Lean mirror) and oracle_basis (nan-pair,
nan-input or no-fp-input). A verified row holds for the pinned build; a re-pin re-verifies it.

gfx1250 classification (gfx1250_coverage.jsonl): class_final carries non-arith, vm-arith and
unclassified from M7 class_static. For rj-arith instructions, entries = rj_wave32_reachable:
rj-arith/host-dependent if one of them has a mode-7 row of G1, G2, G3 or G4 observed that NaN
freedom does not cover (covered rows are named in reason), else
rj-arith/exact if one of them has mode_support[2] == "ok" and the VM does not refuse strict
(refuses_bit_exact_strict false), else rj-arith/compat-only; reason names every cause (gap rows;
the VM refusal; a data-dependent mode 2; entries rejecting mode 2; entries accepting it). Flags:
shared (an entry without the _gfx1250 suffix), vm_partial (a vm_partial_aspect other than
operand-decoding), host_ieee_mode7 (an entry has a G4 candidate row in mode 7),
host_ieee_mode7_open (one of those rows is not covered by NaN freedom).

Usage: build_mapping.py [--db DIR] [--manifest PATH]
Environment: RJ (emulation/rocjitsu of the pinned checkout).
"""
import argparse
import collections
import csv
import fnmatch
import itertools
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARITH_REL = 'emulation/rocjitsu/lib/arith'
MODES = range(8)
SEM_MODES = (0, 1, 2, 3, 7)
RESERVED = (4, 5, 6)
EXPLICIT = (0, 1, 2, 3)
NONCR_GAP = {'tanhf': 'G1', 'exp2': 'G2', 'log2': 'G2', 'exp2f': 'G3', 'log2f': 'G3'}
MODELABLE = ('fma', 'fmaf', 'sqrt', 'frexp', 'ldexp', 'ldexpf', 'nextafter', 'fmod')
M4_MODE = {'RJ_ARITH_SEMANTICS_LOOSE': 0, 'RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT': 1,
           'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT': 2,
           'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS': 3}
MODE_LABEL = {0: 'loose', 1: 'best-effort', 2: 'strict', 3: 'strict+status'}
TIERS = ('hw-captured', 'inherited-model', 'isa-identity', 'loose', 'rejected', 'unknown')

# (id, name, description, defined_file patterns relative to lib/arith/). First match wins.
PRIMITIVES = [
    ('validation-dispatch', 'Validation and dispatch',
     'Semantics and control validation (resolve_compatibility, validate_semantics, validate), '
     'CPU-level dispatch and guest MODE decoding.',
     ['src/common/validation.h', 'src/common/cpu_limit.cpp', 'src/common/wave_alignment.h',
      'src/common/internal.h', 'src/common/isa.h', 'src/common/simd.h', 'src/common/compiler.h',
      'src/scalar/guest_mode.cpp', 'src/scalar/gfx1150_policy.h']),
    ('bit-layer', 'Bit layer', 'Raw-word helpers: bit casts, bit scans, 128-bit integers.',
     ['src/common/bits.h', 'src/common/uint128.h']),
    ('decode', 'Format decode and widening',
     'IEEE, BF16, FP8/BF8, FP6/BF6, FP4 and E8M0 decode, classification, format traits and '
     '(scaled) widening conversions.',
     ['src/common/float_encoding.h', 'src/common/float_formats.h', 'src/common/half_conversion.h',
      'src/conversion/model/fp_format.h', 'src/conversion/model/denormal.h',
      'src/conversion/model/input_denormal.h', 'src/mfma/fp8_formats.h', 'src/mfma/mixed_formats.h',
      'src/conversion/fp8_conversion.cpp', 'src/conversion/scaled_widen*',
      'src/conversion/wide_scaled_widen.cpp']),
    ('parametric-rounding', 'Parametric rounding',
     'Rounding of exact values to a destination format under guest rounding, tininess and flush '
     'parameters: the conversion model, FP16/32/64/integer/normalized/packed conversions.',
     ['src/conversion/model/conversion.h', 'src/conversion/model/round_increment.h',
      'src/conversion/float_conversion.h', 'src/conversion/float16_conversion*',
      'src/conversion/conversion16.cpp', 'src/conversion/conversion32.cpp',
      'src/conversion/conversion64.cpp', 'src/conversion/byte_conversion.cpp',
      'src/conversion/normalized.cpp', 'src/conversion/integer_conversion.cpp',
      'src/conversion/older_cdna.cpp', 'src/conversion/pack.cpp',
      'src/conversion/packed_conversion.cpp', 'src/conversion/nibble_pack.cpp',
      'src/common/packed16.h', 'src/scalar/scalar_convert.cpp', 'src/scalar/scalar_pack.cpp']),
    ('stochastic-narrowing', 'Stochastic and low-precision narrowing',
     'Narrowing to FP8/BF8/FP6/BF6/FP4 with nearest or stochastic rounding, including scaled forms.',
     ['src/conversion/fp8_narrow*', 'src/conversion/finite_narrow.h',
      'src/conversion/scaled_narrow*', 'src/conversion/wide_scaled_narrow.cpp']),
    ('exact-fma', 'Exact FMA',
     'Integer fused multiply-add cores (FP32/FP16/mixed) with round-to-odd FP64 intermediates.',
     ['src/fp/fma_integer.h', 'src/fp/fma_scalar.h', 'src/fp/fma.cpp', 'src/fp/half_fma_scalar.h',
      'src/fp/half_fma.cpp', 'src/fp/mixed_fma*', 'src/fp/packed_fma.cpp',
      'src/fp/scalar_repair.cpp', 'src/scalar/scalar_fma.cpp']),
    ('fp-arithmetic', 'Ordinary FP arithmetic',
     'FP16/FP32/BF16 ADD/SUB/MUL/MAD/LDEXP/FREXP adapters over the exact cores and host loose '
     'paths (added: the entry translation units of these operations).',
     ['src/fp/binary.cpp', 'src/fp/binary_impl.h', 'src/fp/half_binary.cpp', 'src/fp/half_mad.cpp',
      'src/fp/separately_rounded_mad.cpp', 'src/fp/mixed_mad.cpp', 'src/fp/legacy_mul.cpp',
      'src/fp/ldexp.cpp', 'src/fp/frexp_exp.cpp', 'src/fp/half_exponent.cpp',
      'src/fp/packed_f32.cpp', 'src/fp/packed_bf16.cpp', 'src/fp/mixed_bf16.cpp',
      'src/fp/gfx1150_fp32.cpp', 'src/fp/gfx908_fp32.cpp', 'src/scalar/scalar_fp.cpp']),
    ('fp64-rounding', 'FP64 rounding', 'FP64 arithmetic and rounding helpers.',
     ['src/fp/fp64*', 'src/fp/packed_f64_gfx1251.cpp']),
    ('integral-rounding', 'Integral rounding',
     'TRUNC/CEIL/FLOOR/RNDNE, FRACT and mantissa extraction helpers.',
     ['src/common/round_integral.h', 'src/scalar/scalar_round.cpp', 'src/math/fract.h',
      'src/math/frexp_mant.h']),
    ('round-to-odd', 'Round to odd', 'Round-to-odd FP64 intermediates and their narrowing.',
     ['src/graphics/rounding.h']),
    ('status-classification', 'Status classification',
     'FP exception cause classification for TRAPSTS/EXCP_FLAG_USER.',
     ['src/fp/compatibility_*_status.h', 'src/fp/gfx10_half_status.h',
      'src/fp/gfx942_half_status.h', 'src/fp/mul_exceptions.h', 'src/fp/rounding_status.h',
      'src/scalar/fp_status.h', 'src/math/trig_exceptions.h', 'src/compare/signaling_clamp.h']),
    ('source-modifiers', 'Source modifiers',
     'ABS/NEG, half and packed selectors, lane/byte selection of sources.',
     ['src/conversion/model/source_modifier.h', 'src/conversion/model/lane_select.h',
      'src/common/packed_alu.h', 'src/dot/operand_halves.h', 'src/wmma/flags.h']),
    ('output-modifiers', 'Output modifiers',
     'OMOD/CLAMP, guest denormal output rules, SDWA output passes.',
     ['src/common/alu.h', 'src/conversion/model/output_modifier.h', 'src/fp/float_output.h',
      'src/common/sdwa_output.h', 'src/common/sdwa_dispatch.*']),
    ('nan-policy', 'NaN policy', 'NaN priority and repair rules of matrix and dot paths.',
     ['src/mfma/nan_fma.h', 'src/dot/scalar_repair.cpp']),
    ('selection', 'Selection', 'MIN/MAX/MIN3/MAX3/MED3/MINIMUM/MAXIMUM selection rules.',
     ['src/fp/minmax*', 'src/fp/half_minmax.cpp', 'src/fp/selection_bits.h']),
    ('compare-predicates', 'Compare predicates',
     'Integer and FP compare/class predicates and CMPX masks.',
     ['src/compare/*', 'src/scalar/scalar_compare.cpp']),
    ('fixed-point-transcendental', 'Fixed-point transcendental models',
     'Integer models of RCP/RSQ/SQRT/EXP/LOG/SIN/COS (capture-fitted tables) and the unary math '
     'translation units.',
     ['src/math/*_model.h', 'src/math/unary_exact.h', 'src/math/unary_f64_exact.h',
      'src/math/half_unary_exact.h', 'src/math/trig_coefficients.h', 'src/math/unary.cpp',
      'src/math/half_unary.cpp', 'src/math/half_trig.cpp', 'src/math/trig.cpp',
      'src/math/rcp_iflag.cpp', 'src/math/cdna_unary.cpp', 'src/math/cdna_half.cpp',
      'src/scalar/pseudo_scalar.cpp']),
    ('two-over-pi-table', '2/pi table', 'TRIG_PREOP 2/pi chunk table.',
     ['src/math/trig_preop.cpp', 'src/math/cdna_trig_preop.cpp']),
    ('division-helpers', 'Division helpers', 'DIV_SCALE, DIV_FMAS and DIV_FIXUP.',
     ['src/fp/div_*']),
    ('aligned-dot-accumulation', 'Aligned dot accumulation',
     'Fixed-point aligned dot products (gfx11/gfx12 DOT and WMMA models, exact gfx950 mixed MFMA).',
     ['src/dot/dot.h', 'src/dot/gfx11_dot2.h', 'src/dot/half_dot.cpp', 'src/dot/fp8_dot.cpp',
      'src/dot/dot.cpp', 'src/dot/cdna_dot.cpp', 'src/mfma/mixed_exact.h',
      'src/wmma/swmmac_exact*']),
    ('integer-ops', 'Integer operations',
     'Integer/bitwise ALU kernels: carry, shifts, bitfields, counts, BITOP3, SAD, MAD, integer '
     'DOT/MFMA/WMMA.',
     ['src/integer/*', 'src/scalar/scalar_integer.cpp', 'src/scalar/scalar_boolean.cpp',
      'src/scalar/scalar_count.cpp', 'src/scalar/scalar_field.cpp', 'src/scalar/scalar_shift.cpp',
      'src/mfma/integer.h', 'src/mfma/matrix_i8.cpp', 'src/mfma/sparse_matrix_i8.cpp',
      'src/mfma/sparse_integer.h', 'src/mfma/gfx1250_integer_dispatch.h',
      'src/dot/integer_dot.cpp', 'src/wmma/swmmac_integer*']),
    ('ordered-fma-chain', 'Ordered FMA chain',
     'Sequential FP accumulation of matrix products (MFMA/SMFMAC/WMMA/SWMMAC reductions).',
     ['src/mfma/reduction.h', 'src/mfma/mixed.h', 'src/mfma/f32_model.h', 'src/mfma/backends.h',
      'src/mfma/mfma_*.cpp', 'src/mfma/smfmac_float.cpp', 'src/mfma/sparse_float.h',
      'src/mfma/gfx942_exact.*', 'src/common/dense_f64*', 'src/wmma/gfx1250_*.h',
      'src/wmma/wmma*.cpp', 'src/wmma/swmmac*.cpp', 'src/wmma/swmmac_float*']),
    ('matrix-layouts', 'Matrix layouts', 'MFMA/WMMA operand and sparse-index lane layouts.',
     ['src/mfma/layout.h', 'src/mfma/sparse_layout.h', 'src/wmma/layout.h',
      'src/wmma/sparse_layout.h', 'include/rj_arith/detail/rj_arith_mfma.h']),
    ('lane-permutation-exec', 'Lane permutation and EXEC',
     'DPP8/DPP16 routing, permlane, swizzle, DS permute, moves, CNDMASK, EXEC masks.',
     ['src/register/*', 'src/common/exec_mask.h', 'src/scalar/scalar_exec.cpp',
      'src/scalar/scalar_move.cpp', 'src/scalar/scalar_relative_move.cpp']),
    ('graphics-fixed-point', 'Graphics fixed point',
     'Interpolation, cube map, image LOD, BVH and MULLIT arithmetic.', ['src/graphics/*']),
    ('host-libm-math', 'Host C-math calls',
     'libm-backed semantics: typed C-math wrappers, loose FP32 unary math (exp2f/log2f), gfx1250 '
     'TANH (tanhf) (added: these files are where host libm is the semantics).',
     ['src/common/math.h', 'src/math/unary_impl.h', 'src/math/tanh_gfx1250.cpp',
      'src/math/bf16_gfx1250.cpp']),
    ('dual-issue', 'Dual issue (VOPD)',
     'VOPD slot adapters over ordinary entry points (added: the dual/ translation units).',
     ['src/dual/*']),
]

ARCH_ALIASES = {
    'gfx1250': [r'gfx1250', r'CDNA5'],
    'gfx950': [r'gfx950', r'MI350X', r'CDNA4', r'CDNA3/4'],
    'gfx942': [r'gfx942', r'MI300X', r'CDNA3(?!/4)'],
    'gfx12': [r'gfx12(?![0-9])', r'RDNA ?4', r'gfx120[01]'],
    'gfx1150': [r'gfx115[01]', r'RDNA ?3\.5'],
    'gfx1010': [r'gfx1010', r'RDNA ?1(?!/)', r'RX 5700'],
    'gfx1030': [r'gfx1030', r'RDNA ?2', r'RX 6800'],
    'gfx10': [r'gfx10(?![0-9])', r'RDNA ?1/2'],
    'gfx908': [r'gfx908', r'CDNA1(?!/)'],
    'gfx90a': [r'gfx90a', r'CDNA2'],
    'gfx9': [r'gfx9(?![0-9a-z])', r'CDNA1/2'],
    None: [r'[Uu]nsuffixed', r'without _gfx12', r'RDNA ?3(?![.0-9])', r'gfx1100', r'gfx11(?![0-9])',
           r'W7900', r'RX 7900'],
}
ARCH_RE = {k: re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(v) + r')', re.I if k is None else 0)
           for k, v in ARCH_ALIASES.items()}
ANY_ARCH = re.compile(r'(?<![A-Za-z0-9])(?:' + '|'.join(p for v in ARCH_ALIASES.values() for p in v)
                      + r')')
REF_BEFORE = re.compile(
    r"\b(?:with|against|than|from|to|of|as|like|match\w*|follow\w*|inherit\w*|share\w*|reus\w*|"
    r"retain\w*)\s+(?:the\s+)?(?:[\w/.`'-]+\s+){0,2}$", re.I)
MODEL_AFTER = re.compile(r'^[\w/.`)(-]*(?:\s+[\w/.`-]+){0,3}\s+models?\b')
# A capture/calibration/qualification statement about results (not a bare device name,
# "matching hardware", "captured raw encodings", "the captured ... table", "captured before").
HW = re.compile(
    r"\bcalibrat\w*|\bhardware-captured\b|\bcaptured (?:on|against)\b|"
    r"\bcaptured (?:gfx\w+|MI\d+X|RX \d+|W\d+)|"
    r"\bcaptures? (?:[\w`/.,()-]+ ){0,3}(?:establish|match|show|confirm|qualif)\w*|"
    r"\bmatch(?:es|ed|ing)? (?:the )?(?:[\w/`()-]+ ){0,4}captures\b|"
    r"\bagainst (?:the )?(?:physical )?(?:[\w/`()-]+ ){0,4}captures\b|"
    r"\((?:[\w-]+ ){1,3}captures\)|\bempirically exact on\b|\bqualified against\b", re.I)
NEG_BEFORE = re.compile(r"(?:\b(?:not|no|without|pending|until|never|nor)\b|n't)"
                        r"(?:\W+\w+){0,5}\W*$", re.I)
NEG_AFTER = re.compile(r"^(?:\W*[\w`-]+){0,4}?\W*(?:is|are|does|do|did)\s+not\b", re.I)
INH = re.compile(r"\binherit\w*\s+(?:[\w/'.-]+\s+){0,4}?(?:models?|arithmetic|behaviou?r|software|"
                 r"emulator|numerics?|rules)\b(?!-)|"
                 r'\bunqualified\b|\b(?:without|no|not)\s+(?:a\s+)?(?:new\s+)?'
                 r'(?:empirical\s+)?(?:hardware\s+)?qualification\b|\bsoftware-model reuse\b|'
                 r'\bnot\s+(?:\w+\s+)?qualified\b', re.I)
INH_NEG = re.compile(r"(?:\bnot|n't)\s+$", re.I)
STATUS = re.compile(r"FP[- ]status|status report\w*|\breport\w* (?:FP |exception )?status|TRAPSTS|"
                    r"EXCP_FLAG_USER|bit_exact_strict_with_fp_status|\bmode 3\b", re.I)
WRITE_ORDER = re.compile(
    r"writes occur in order|(?:written|stored) (?:last|after (?:VGPR|all VGPR|D\b))|"
    r"stored after all VGPR|stored in register order|ascending destination-register stores|"
    r"last store wins|later writes win|writes D\[0\] before D\[1\]|then D1, then carry are "
    r"written|writes low then high|high word (?:is written last|wins)|D\[?1\]? wins|"
    r"condition is written after", re.I)
# A contract sentence that hands the entry another entry's contract, a contract block that only
# respells the declarations above it, and the output words of write-order sentences (an entry
# without that output parameter takes no such sentence).
SAME_CONTRACT = re.compile(r"\bsame\b[^.;]*?\bcontract as (rj_arith_\w+)", re.I)
SPELLING = re.compile(r"\bspellings?\b", re.I)
OUTPUT_WORDS = {'carry': re.compile(r"\bcarry\b", re.I), 'scc': re.compile(r"\bSCC\b")}
FORM_TYPE = {'FP8': 'fp8', 'BF8': 'bf8', 'FP6': 'fp6', 'BF6': 'bf6', 'FP4': 'fp4', 'FP16': 'f16',
             'F16': 'f16', 'BF16': 'bf16', 'FP32': 'f32', 'F32': 'f32', 'FP64': 'f64', 'F64': 'f64',
             'XF32': 'xf32', 'E8M0': 'e8m0', 'I8': 'i8', 'U8': 'u8', 'I16': 'i16', 'U16': 'u16',
             'I32': 'i32', 'U32': 'u32', 'I64': 'i64', 'U64': 'u64', 'B16': 'b16', 'B32': 'b32',
             'B64': 'b64'}
_FT = '|'.join(sorted(FORM_TYPE, key=len, reverse=True))
FORM_DESC = re.compile(r'(?:\b((?i:single|packed|pk))\s+)?(?<![A-Za-z0-9_])((?:' + _FT + r')(?:/(?:'
                       + _FT + r'))*)(?![A-Za-z0-9_])')
MATRIX_SHAPES = re.compile(r'\b(FP32|FP64|F32|F64|FP16|F16|BF16|XF32)\s+(MFMA|SMFMAC|WMMA|SWMMAC)\s*'
                           r'\(((?:\s*`[0-9a-z_]+`\s*,?)+)\)')
ISA = re.compile(r"\bISA identity\b|\bshares?\s+RDNA ?3's|\bequivalence (?:is )?assum\w*|"
                 r"\bassum(?:e|es|ed|ing)\s+(?:that\s+)?\S+\s+(?:match\w*|equal\w*)|"
                 r"\bassumed\s+(?:to\s+be\s+)?equal\b|\bassum\w*\s+gfx\w+", re.I)
FAMILY_WORDS = {
    'compare': r'\b(?:comparisons?|CMPX?|predicates?)\b',
    'conversion': r'\b(?:conversions?|narrowing|widening|packing)\b',
    'math': r'\b(?:math|transcendentals?|SFU|TRANS)\b',
    'fp': r'\b(?:FP(?:16|32|64)?|half|floating(?:[- ]point)?|packed|binary)\s+(?:[\w/]+\s+){0,3}'
          r'arithmetic\b|\bselection\b|\bdivision\b',
    'mfma': r'\b(?:MFMA|SMFMAC|matrix)\b',
    'wmma': r'\b(?:WMMA|SWMMAC|matrix)\b',
    'dot': r'\b(?:DOT\w*|dots|dot products?)\b',
    'integer': r'\binteger (?:arithmetic|operations?|dot|forms?|matrix|instructions?)\b',
    'scalar': r'\b(?:SALU|scalar (?:floating point|FP|arithmetic|comparisons?|operations?|forms?|'
              r'math))\b',
    'dual': r'\b(?:VOPD|dual)\b',
    'graphics': r'\b(?:interpolation|VINTERP|VINTRP|INTERP\w*)\b',
    'register': r'\b(?:register-routing|permlane\w*|swizzle|permutations?)\b',
}
FAMILY_RE = {k: re.compile(v, re.I if k not in ('fp',) else 0) for k, v in FAMILY_WORDS.items()}
ENTRY_TOKEN = re.compile(r'`((?:rj_arith_)?[vs]_[a-z0-9_{},]+)`')
UPPER_MNEMONIC = re.compile(r'(?<![A-Za-z0-9_])((?:[VS]_)?[A-Z][A-Z0-9{},]*(?:_[A-Z0-9{},]+)+'
                            r'(?:/[A-Z0-9_{},]+)*)')
SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z`(_\-]|gfx\d|[a-z][a-z0-9]*_[a-z0-9_]+)')
NO_SPLIT_BEFORE = re.compile(r'(?:\be\.g|\bi\.e|\bvs|\bcf)\.$')
CLAUSE_SPLIT = re.compile(r';\s*|,\s+(?=(?:while|plus|whereas)\b)')
TYPE_WIDTH = {'bf16': 16, 'fp8': 8, 'bf8': 8, 'fp6': 6, 'bf6': 6, 'fp4': 4, 'e8m0': 8,
              'xf32': 32, 'tf32': 32, 'i4': 4, 'u4': 4, 'iu8': 8, 'iu4': 4}
TYPE_TOKEN = re.compile(r'^(?:[fiub](?:8|16|32|64)|bf16|fp8|bf8|fp6|bf6|fp4|e8m0|xf32|tf32|iu8|'
                        r'iu4|i4|u4)$')
VALUE_SCALARS = {'a', 'b', 'c', 'literal', 'lo', 'hi'}
BOOL_SCALARS = {'condition', 'input_scc', 'input_carry'}
CONTROL_SCALARS = {'controls', 'mode'}
C_WIDTH = {'uint8_t': 8, 'uint16_t': 16, 'uint32_t': 32, 'uint64_t': 64, 'int32_t': 32}


def path(*parts):
    return os.path.join(ROOT, *parts)


def jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f]


def read_text(p):
    with open(p) as f:
        return f.read()


def read_lines(p):
    return read_text(p).splitlines()


def load_json(p):
    with open(p) as f:
        return json.load(f)


def dump_jsonl(p, rows):
    with open(p, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, separators=(',', ':')) + '\n')


# ---------------------------------------------------------------- loading
class Db:
    def __init__(self, db, manifest_path):
        self.dir = db
        self.lock = load_json(os.path.join(os.path.dirname(db), 'upstream.lock.json'))
        self.commit = self.lock['rocm_systems']['commit']
        self.entries = jsonl(os.path.join(db, 'entry_points.jsonl'))
        self.order = [r['entry'] for r in self.entries]
        self.ep = {r['entry']: r for r in self.entries}
        self.impl = {r['entry']: r for r in jsonl(os.path.join(db, 'impl.jsonl'))}
        self.functions = jsonl(os.path.join(db, 'functions.jsonl'))
        self.closure = {r['entry']: r for r in jsonl(os.path.join(db, 'closure.jsonl'))}
        self.modes, self.modes_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'entry_modes.jsonl')), 1):
            self.modes[(r['entry'], r['mode'])] = r
            self.modes_line[(r['entry'], r['mode'])] = i
        self.probe, self.probe_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'entry_probe.jsonl')), 1):
            self.probe[r['entry']] = r
            self.probe_line[r['entry']] = i
        self.combos = {r['entry']: r for r in jsonl(os.path.join(db, 'control_combinations.jsonl'))}
        self.dyn, self.dyn_line = {}, {}
        for i, r in enumerate(jsonl(os.path.join(db, 'dynamic_closure.jsonl')), 1):
            self.dyn[(r['entry'], r['mode'])] = r
            self.dyn_line[(r['entry'], r['mode'])] = i
        self.gfx = jsonl(os.path.join(db, 'gfx1250_instructions.jsonl'))
        self.disc = {}
        ddir = os.path.join(db, 'discrepancies')
        for name in sorted(os.listdir(ddir)):
            if name.endswith('.jsonl'):
                self.disc[name[:-len('.jsonl')]] = jsonl(os.path.join(ddir, name))
        self.manifest = None
        if manifest_path and os.path.exists(manifest_path):
            self.manifest = load_json(manifest_path)
        status_path = os.path.join(os.path.dirname(db), 'lean_status.json')
        self.lean_status = (load_json(status_path)['entries'] if os.path.exists(status_path)
                            else {})
        verification_path = os.path.join(os.path.dirname(db), 'g4_verification.json')
        self.g4_verification = {}
        if os.path.exists(verification_path):
            for e, ms in load_json(verification_path)['rows'].items():
                for m, v in ms.items():
                    self.g4_verification[(e, int(m))] = v


# ---------------------------------------------------------------- primitives
def attach_primitives(functions):
    """M5 function id -> primitive id (or None)."""
    out = []
    for f in functions:
        rel = (f['defined_file'] or '').replace('lib/arith/', '', 1)
        pid = None
        for p, _, _, pats in PRIMITIVES:
            if any(fnmatch.fnmatchcase(rel, pat) for pat in pats):
                pid = p
                break
        out.append(pid)
    return out


# ---------------------------------------------------------------- upstream text
def split_sentences(text):
    """[(start, sentence)] with offsets into text."""
    out, start = [], 0
    for m in SENTENCE_END.finditer(text):
        if NO_SPLIT_BEFORE.search(text[:m.start()]):
            continue
        out.append((start, text[start:m.start()]))
        start = m.end()
    if text[start:].strip():
        out.append((start, text[start:]))
    return out


def split_clauses(sentence):
    return [c for c in CLAUSE_SPLIT.split(sentence) if c.strip()]


class Passage:
    """A run of source lines joined with single spaces; offset -> line number."""

    def __init__(self, at_file, first_line, pieces):
        self.at_file = at_file
        self.text, self.starts = '', []
        for i, p in enumerate(pieces):
            if self.text:
                self.text += ' '
            self.starts.append((len(self.text), first_line + i))
            self.text += p

    def line_of(self, offset):
        line = self.starts[0][1]
        for off, ln in self.starts:
            if off <= offset:
                line = ln
        return line

    def sentences(self):
        for off, s in split_sentences(self.text):
            # skip leading whitespace so the cited line is the sentence's first word
            lead = len(s) - len(s.lstrip())
            yield f'{self.at_file}:{self.line_of(off + lead)}', s.strip()


def header_blocks(rj):
    """header name -> [(first line, last line, joined text (M1 style))]."""
    out = {}
    hdir = os.path.join(rj, 'lib/arith/include/rj_arith/detail')
    for name in sorted(os.listdir(hdir)):
        if not name.endswith('.h'):
            continue
        lines = read_lines(os.path.join(hdir, name))
        blocks, i = [], 0
        while i < len(lines):
            if lines[i].strip().startswith('//'):
                j = i
                while j < len(lines) and lines[j].strip().startswith('//'):
                    j += 1
                pieces = [ln.strip()[2:].strip() for ln in lines[i:j]]
                blocks.append((i + 1, j, pieces))
                i = j
            else:
                i += 1
        out[name] = blocks
    return out


def section_blocks(rj):
    """header name -> [(first line, last line, pieces)] of the section blocks: comment blocks
    followed by a blank line and then another comment block (a preamble, not a contract)."""
    hdir = os.path.join(rj, 'lib/arith/include/rj_arith/detail')
    out = {}
    for name, blocks in header_blocks(rj).items():
        lines = read_lines(os.path.join(hdir, name))
        out[name] = []
        for first, last, pieces in blocks:
            k = last
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k > last and k < len(lines) and lines[k].strip().startswith('//'):
                out[name].append((first, last, pieces))
    return out


def coverage_passages(rj):
    lines = read_lines(os.path.join(rj, 'lib/arith/COVERAGE.md'))
    at = f'{ARITH_REL}/COVERAGE.md'
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith(('#', '|')):
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(('#', '|')):
            j += 1
        out.append(Passage(at, i + 1, [ln.strip() for ln in lines[i:j]]))
        i = j
    return out


def expand_braces(token):
    parts = re.split(r'(\{[^{}]*\})', token)
    choices = [p[1:-1].split(',') if p.startswith('{') else [p] for p in parts]
    return [''.join(c) for c in itertools.product(*choices)]


def arch_mentions(text, suffix):
    """(the entry's architecture is named as a subject, some architecture is named at all)."""
    any_arch = bool(ANY_ARCH.search(text)) or bool(ARCH_RE[None].search(text))
    for m in ARCH_RE[suffix].finditer(text):
        before, after = text[:m.start()], text[m.end():]
        if after.startswith("'s") or REF_BEFORE.search(before):
            continue
        if re.search(r'\bthe\s+(?:[\w/.`-]+\s+){0,2}$', before) and MODEL_AFTER.match(after):
            continue
        return True, True
    return False, any_arch


# Architectures a capture device may stand for, per entry suffix (shared gfx10 stages are captured
# on gfx1010 and gfx1030; _gfx9 serves gfx908/gfx90a).
ARCH_COVERS = {'gfx10': {'gfx10', 'gfx1010', 'gfx1030'}, 'gfx9': {'gfx9', 'gfx908', 'gfx90a'}}
# A capture statement whose subject is a modifier or feature, or that qualifies results "with
# active/effective <feature>", documents that feature rather than the operation.
FEATURE_SUBJECT = re.compile(
    r"^\W*(?:(?:active|effective|the|its|guest|ordinary|legacy)\s+)*"
    r"(?:(?:RDNA ?\d(?:\.\d)?|CDNA\d|gfx\w+|MI\d+X|_gfx\w+|`[^`]*`)\s+)?"
    r"(?:OMOD|CLAMP|SDWA|DPP\w*|NaN (?:priority|selection|quieting)|output modifiers?|"
    r"source modifiers?|modifiers?|RJ_ARITH_\w+)\b", re.I)
FEATURE_WITH = re.compile(r"\bwith (?:an? )?(?:active|effective) (?:[\w.]+ )?(?:OMOD|CLAMP|SDWA|DPP\w*)\b",
                          re.I)
# Capture devices: product names anywhere in a clause, and gfx ids that name captures
# ("the gfx1100 and gfx1201 captures").
DEVICE = re.compile(r"MI300X|MI350X|W7900|RX 7900|RX 5700|RX 6800|"
                    r"gfx\d{3,4}[a-z]?(?=(?:`?\s*(?:and|/|,)\s*`?gfx\d{3,4}[a-z]?)*`?\s+captures?\b)")
STATUS_NEG = re.compile(r"unsupported|UNSUPPORTED|reject\w*|\bno\b|\bnot\b|without|refus\w*|pending|"
                        r"\bkeeping\b|unused|untouched|unchanged|\bleaves?\b|\bomit\w*", re.I)


def hw_claims(text):
    """The non-negated capture/calibration phrases of a clause (a negation word within the six
    words before a phrase, or "is/are/does not" within the four words after it, negates it)."""
    return [m for m in HW.finditer(text)
            if not (NEG_BEFORE.search(text[:m.start()]) or NEG_AFTER.search(text[m.end():]))]


def hw_devices(text):
    """Architectures of the capture devices a clause names (DEVICE); empty when it names none."""
    return frozenset(k for d in DEVICE.findall(text) for k, rx in ARCH_RE.items() if rx.search(d))


def hw_claim(text):
    return bool(hw_claims(text))


def feature_scoped(text):
    return bool(FEATURE_SUBJECT.search(text) or FEATURE_WITH.search(text))


def status_positive(text):
    """The clause states FP-status behaviour positively (a STATUS mention and no negation)."""
    return bool(STATUS.search(text)) and not STATUS_NEG.search(text)


def device_allows(clause, suffix):
    """The clause names no capture device, or one of the entry's architecture."""
    devs = hw_devices(clause)
    return not devs or bool(devs & ARCH_COVERS.get(suffix, {suffix}))


SDWA = re.compile(r'\bSDWA\b|_SDWA\b')


def clause_info(text):
    """{'tier', 'feature'}: the clause tier (rules in the module docstring) and whether a capture
    claim in it was feature-scoped (and so dropped)."""
    tiers, feature = set(), False
    if ISA.search(text):
        tiers.add('isa-identity')
    if not SDWA.search(text) and any(not INH_NEG.search(text[:m.start()]) for m in INH.finditer(text)):
        tiers.add('inherited-model')
    if hw_claim(text):
        if feature_scoped(text):
            feature = True
        else:
            tiers.add('hw-captured')
    if {'isa-identity', 'inherited-model'} <= tiers:
        return {'tier': 'ambiguous', 'feature': feature}
    for t in ('isa-identity', 'inherited-model', 'hw-captured'):
        if t in tiers:
            return {'tier': t, 'feature': feature}
    return {'tier': None, 'feature': feature}


def clause_tier(text):
    return clause_info(text)['tier']


TYPED_OPS = re.compile(r'\b(BF16|FP16|FP32|FP64|F16|F32|F64)\s+([A-Z][A-Z0-9_]*(?:/[A-Z][A-Z0-9_]*)*)'
                       r'(?![A-Za-z0-9_])')
TYPE_SUFFIX = {'BF16': 'bf16', 'FP16': 'f16', 'F16': 'f16', 'FP32': 'f32', 'F32': 'f32',
               'FP64': 'f64', 'F64': 'f64', 'XF32': 'xf32'}
KNOWN = {'mnemonics': set(), 'stems': set()}


def plausible(name):
    """A name some M1 mnemonic or entry stem equals or extends (so flags like UNSUPPORTED_FP_STATUS
    or FP16_OVFL are not taken for mnemonics); '=' marks an rj_arith_ name, '*' a prefix."""
    n = name.lstrip('=').rstrip('*').rstrip('_')
    if n in KNOWN['mnemonics'] or n in KNOWN['stems']:
        return True
    return any(x.startswith(n + '_') for x in KNOWN['prefixes'].get(n.split('_')[1] if '_' in n else n, ()))


def mnemonic_names(clause):
    """Lower-case mnemonics and entry stems (no rj_arith_, no wave suffix) named in a clause;
    '=' marks an rj_arith_ spelling and a trailing '*' a prefix (`V_CMP_*`). Matrix shape lists
    ("FP32 MFMA (`32x32x2`, ...)") expand to v_mfma_f32_<shape>_f32 style names."""
    names = set()
    for m in TYPED_OPS.finditer(clause):
        for op in m.group(2).split('/'):
            if op not in TYPE_SUFFIX:
                names.add(f'v_{op.lower()}_{TYPE_SUFFIX[m.group(1)]}')
    for m in MATRIX_SHAPES.finditer(clause):
        t = TYPE_SUFFIX[m.group(1).upper()]
        out = 'f64' if t == 'f64' else 'f32'
        for shape in re.findall(r'`([0-9a-z_]+)`', m.group(3)):
            names.add(f'v_{m.group(2).lower()}_{out}_{shape}_{t}')
    for m in ENTRY_TOKEN.finditer(clause):
        for x in expand_braces(m.group(1)):
            full = x.startswith('rj_arith_')
            x = re.sub(r'_w(?:32|64)(?=_|$)', '', re.sub(r'^rj_arith_', '', x))
            names.add(('=' if full else '') + x)
    for m in re.finditer(r'(?<![A-Za-z0-9_])([VS]_[A-Z0-9_]*?)_\*', clause):
        names.add(m.group(1).lower() + '_*')
    for m in UPPER_MNEMONIC.finditer(re.sub(r'(?<![A-Za-z0-9_])[VS]_[A-Z0-9_]*?_\*', ' ', clause)):
        alts = m.group(1).split('/')
        head = alts[0]
        tokens = [head]
        for alt in alts[1:]:
            # "DIV_FIXUP_F32/F64": a short alternative replaces the trailing component(s)
            k = alt.count('_') + 1
            base = head.split('_')
            tokens.append('_'.join(base[:-k] + alt.split('_')) if len(base) > k else alt)
        for tok in tokens:
            for x in expand_braces(tok):
                x = x.lower()
                if x.startswith(('v_', 's_')):
                    names.add(x)
                else:
                    names.update({'v_' + x, 's_' + x})
    for m in re.finditer(r'(?<![A-Za-z0-9_/])([A-Z][A-Z0-9]+)(?![A-Za-z0-9_])', clause):
        op = m.group(1).lower()
        if op in KNOWN['prefixes'] and not TYPE_TOKEN.match(op):
            names.add('~' + op)
    return {n for n in names if n.startswith('~') or plausible(n)}


def hw_scope(clause):
    """Names an adjectival capture claim ("MI350X-calibrated packed FP16 X") is limited to: when
    every non-negated capture phrase is such an adjective and names follow the first one, those
    names; else None (the claim covers the clause)."""
    ms = [m for m in HW.finditer(clause)
          if not (NEG_BEFORE.search(clause[:m.start()]) or NEG_AFTER.search(clause[m.end():]))]
    if not ms or any(m.start() == 0 or clause[m.start() - 1] != '-' for m in ms):
        return None
    after = {n for n in mnemonic_names(clause[ms[0].end():]) if not n.startswith('~')}
    return after or None


def entry_types(mnemonic):
    toks = mnemonic.split('_')
    return {t for t in toks if TYPE_TOKEN.match(t)}, 'pk' in toks or mnemonic.startswith('v_pk_')


def form_applies(clause, rec, stem):
    """For a contract block covering several forms: the clause must name this entry's form. Named
    mnemonics (exact, prefix or `_*`) decide first; otherwise type descriptors ("single BF8",
    "packed FP8/BF8", "FP32") must share a type with the mnemonic and agree on packing; a clause
    with neither applies to the whole block."""
    names = mnemonic_names(clause)
    mn = rec['mnemonic']
    if names:
        for n in names:
            if n.startswith('~'):
                if n[1:] in mn.split('_'):
                    return True
                continue
            n = n.lstrip('=')
            base = n.rstrip('*').rstrip('_')
            if n in (mn, stem) or mn.startswith(base + '_') or stem.startswith(base + '_'):
                return True
        return False
    descs = FORM_DESC.findall(clause)
    if descs:
        types, pk = entry_types(mn)
        for q, ts in descs:
            want = {FORM_TYPE[t.upper()] for t in ts.split('/')}
            if want & types and (not q or (q.lower() == 'single') != pk):
                return True
        return False
    return True


class TextIndex:
    def __init__(self, rj, entries):
        for r in entries:
            KNOWN['mnemonics'].add(r['mnemonic'])
            KNOWN['stems'].add(re.sub(r'_w(?:32|64)(?=_|$)', '', r['entry'][len('rj_arith_'):]))
        KNOWN['prefixes'] = collections.defaultdict(set)
        for x in KNOWN['mnemonics'] | KNOWN['stems']:
            if '_' in x:
                KNOWN['prefixes'][x.split('_')[1]].add(x)
        self.blocks = header_blocks(rj)
        self.coverage = []
        for p in coverage_passages(rj):
            for at, sentence in p.sentences():
                for clause in split_clauses(sentence):
                    info = clause_info(clause)
                    tier = info['tier']
                    if tier or info['feature']:
                        self.coverage.append((at, sentence, clause, tier, mnemonic_names(clause),
                                              hw_scope(clause) if tier == 'hw-captured' else None))
        self.common_lines = {}
        common = os.path.join(rj, 'lib/arith/include/rj_arith/detail/rj_arith_common.h')
        keys = ('Mode 0 is loose.', 'Mode 1 prefers exact results but permits loose fallback.',
                'EXEC-dependent Wave32 entry points use a 32-bit exec_mask',
                'Scalar, pseudo-scalar, WMMA and SWMMAC instructions ignore EXEC and omit exec_mask.')
        for i, line in enumerate(read_lines(common), 1):
            for key in keys:
                if key in line:
                    self.common_lines[key] = f'{ARITH_REL}/include/rj_arith/detail/rj_arith_common.h:{i}'
        # contract block of each entry, and the distinct (mnemonic, suffix) forms each block covers
        self.passage, forms = {}, collections.defaultdict(set)
        for r in entries:
            p = self.contract_passage(r)
            self.passage[r['entry']] = p
            if isinstance(p, Passage):
                forms[(p.at_file, p.starts[0][1])].add((r['mnemonic'], r['arch_suffix']))
        self.multi = {e: isinstance(p, Passage) and len(forms[(p.at_file, p.starts[0][1])]) > 1
                      for e, p in self.passage.items()}
        self.sections = section_blocks(rj)
        self.recs = {r['entry']: r for r in entries}
        self.by_header = collections.defaultdict(list)
        for r in entries:
            self.by_header[r['header']].append((int(r['declared_at'].rsplit(':', 1)[1]), r))
        self.orders = {}

    def write_order(self, rec, seen=()):
        """The write-order statements of an entry (see `write_order` in the module docstring)."""
        e = rec['entry']
        if e in self.orders:
            return self.orders[e]
        names = {n for _, n, _ in rec['params']}
        outputs = sum(1 for _, _, role in rec['params'] if role in ('vgpr_out', 'scalar_out'))

        def fits(sentence):
            return all(n in names or not word.search(sentence) for n, word in OUTPUT_WORDS.items())
        stem = re.sub(r'_w(?:32|64)(?=_|$)', '', e[len('rj_arith_'):])
        passage, order, refs = self.passage[e], [], []
        if isinstance(passage, Passage):
            for at, sentence in passage.sentences():
                if WRITE_ORDER.search(sentence) and fits(sentence) and \
                        self.contract_applies(rec, stem, sentence)[0]:
                    order.append({'at': at, 'quote': sentence})
                refs += [m.group(1) for m in SAME_CONTRACT.finditer(sentence)]
        decl = int(rec['declared_at'].rsplit(':', 1)[1])
        top = passage.starts[0][1] if isinstance(passage, Passage) else decl
        if not order and refs:
            order = [x for ref in refs if ref in self.recs and ref not in seen + (e,)
                     for x in self.write_order(self.recs[ref], seen + (e,)) or []
                     if fits(x['quote'])]
        elif not order and isinstance(passage, Passage) and SPELLING.search(passage.text):
            above = [r for line, r in self.by_header[rec['header']] if line < top]
            if above:
                prev = max(above, key=lambda r: int(r['declared_at'].rsplit(':', 1)[1]))
                order = [x for x in self.write_order(prev, seen + (e,)) or [] if fits(x['quote'])]
        if not order and outputs >= 2:
            blocks = [b for b in self.sections.get(rec['header'], []) if b[1] < top]
            if blocks:
                first, _, pieces = blocks[-1]
                section = Passage(f'{ARITH_REL}/include/rj_arith/detail/{rec["header"]}', first,
                                  pieces)
                order = [{'at': at, 'quote': sentence} for at, sentence in section.sentences()
                         if WRITE_ORDER.search(sentence) and fits(sentence)]
        self.orders[e] = order
        return order

    def sentence_at(self, header, phrase):
        """file:line of the header comment line on which phrase starts."""
        rel = f'{ARITH_REL}/include/rj_arith/detail/{header}'
        for first, last, pieces in self.blocks[header]:
            for i, piece in enumerate(pieces):
                if phrase.split()[0] in piece and phrase in ' '.join(pieces[i:i + 3]) and \
                        ' '.join(pieces[i:i + 3]).find(phrase) <= len(piece):
                    return f'{rel}:{first + i}'
        raise KeyError((header, phrase))

    def contract_passage(self, rec):
        if not rec['contract']:
            return None
        decl = int(rec['declared_at'].rsplit(':', 1)[1])
        best = None
        for first, last, pieces in self.blocks.get(rec['header'], []):
            if last < decl and ' '.join(pieces) == rec['contract']:
                best = (first, pieces)
        if best is None:
            return 'mismatch'
        return Passage(f'{ARITH_REL}/include/rj_arith/detail/{rec["header"]}', best[0], best[1])

    def contract_applies(self, rec, stem, clause):
        """(applies, kind) for a contract clause or sentence."""
        subject, named = arch_mentions(clause, rec['arch_suffix'])
        if named and not subject:
            return False, None
        if self.multi[rec['entry']] and not form_applies(clause, rec, stem):
            return False, None
        return True, 'contract:' + ('arch' if subject else 'block')

    def qualify(self, rec):
        """Entry-level text tier: {'tier', 'evidence', 'ambiguous'?, 'status_tier',
        'status_evidence_at', 'contract'?} and the write-order statements."""
        suffix, hits = rec['arch_suffix'], []
        stem = re.sub(r'_w(?:32|64)(?=_|$)', '', rec['entry'][len('rj_arith_'):])
        passage = self.passage[rec['entry']]
        if passage == 'mismatch':
            return {'tier': 'unknown', 'evidence': [], 'status_tier': 'unknown',
                    'contract': 'not located in header'}, 'unknown'
        if passage:
            for at, sentence in passage.sentences():
                for clause in split_clauses(sentence):
                    info = clause_info(clause)
                    if not (info['tier'] or info['feature']):
                        continue
                    ok, kind = self.contract_applies(rec, stem, clause)
                    if ok:
                        hits.append((info['tier'], at, sentence, kind, clause, info['feature']))

        def named(x, ns):
            return any(n == x or (n.endswith('*') and x.startswith(n[:-1])) for n in ns)
        for at, sentence, clause, tier, names, scope in self.coverage:
            if scope is not None and not (named(rec['mnemonic'], scope) or stem in scope
                                          or '=' + stem in scope):
                continue
            if '=' + stem in names or (suffix and stem in names):
                kind = 'coverage:entry'
            else:
                subject, _ = arch_mentions(clause, suffix)
                if not subject:
                    continue
                if named(rec['mnemonic'], names):
                    kind = 'coverage:mnemonic+arch'
                elif not names and FAMILY_RE.get(rec['family']) and \
                        FAMILY_RE[rec['family']].search(clause):
                    kind = 'coverage:family+arch'
                else:
                    continue
            hits.append((tier, at, sentence, kind, clause, clause_info(clause)['feature']))
        # A feature-scoped capture statement is recorded, never a tier; a capture statement whose
        # devices are all of another architecture is dropped.
        feature_at = sorted({h[1] for h in hits if h[5]})
        blocked_at = sorted({h[1] for h in hits if h[0] == 'hw-captured'
                             and not device_allows(h[4], suffix)})
        hits = [h for h in hits if h[0] and not (h[0] == 'hw-captured'
                                                 and not device_allows(h[4], suffix))]
        # ISA-identity statements describe instructions of one architecture reusing another's
        # entries; a tier is per entry, so they are recorded but never assigned.
        isa_at = sorted({h[1] for h in hits if h[0] == 'isa-identity'})
        hits = [h for h in hits if h[0] != 'isa-identity']
        seen, evidence, status = {}, [], {}
        for tier, at, sentence, kind, clause, _ in hits:
            key = (tier, at, sentence)
            if key not in seen:
                seen[key] = len(evidence)
                evidence.append({'tier': tier, 'at': at, 'quote': sentence, 'match': kind})
            # mode 3: the FP-status statement must be positive and in the clause of the claim
            if status_positive(clause):
                status[key] = evidence[seen[key]]
        status = list(status.values())

        def resolve(ev):
            tiers = {h['tier'] for h in ev}
            if not ev:
                return 'unknown', False
            if len(tiers) == 1 and 'ambiguous' not in tiers:
                return next(iter(tiers)), False
            return 'unknown', True
        tier, amb = resolve(evidence)
        stier, _ = resolve(status)
        if stier == 'hw-captured' and tier != 'hw-captured':
            stier = 'unknown'
        out = {'tier': tier, 'evidence': [], 'status_tier': stier}
        if amb:
            out['ambiguous'] = [{k: v for k, v in x.items() if k != 'quote'} for x in evidence]
        else:
            out['evidence'] = [{k: v for k, v in x.items() if k != 'tier'} for x in evidence]
        if isa_at:
            out['isa_identity_at'] = isa_at
        if feature_at:
            out['feature_scope_at'] = feature_at
        if blocked_at:
            out['device_mismatch_at'] = blocked_at
        if stier != 'unknown':
            out['status_evidence_at'] = sorted({x['at'] for x in status})
            if amb:
                out['status_evidence'] = [{k: v for k, v in x.items() if k != 'tier'} for x in status]
        return out, self.write_order(rec) or 'unknown'


# ---------------------------------------------------------------- per-mode facts
def success(db, e, m):
    return 0 in db.modes[(e, m)]['rc_by_input'].values()


def same_outputs(db, e, a, b):
    """Modes a and b give equal rc and output hashes on every M8 input set."""
    ra, rb = db.modes[(e, a)], db.modes[(e, b)]
    return ra['rc_by_input'] == rb['rc_by_input'] and \
        (ra['outputs_hash_by_input'] or {}) == (rb['outputs_hash_by_input'] or {})


def mode_qualification(db, text, tq, e, m, mode1_loose):
    rec = db.modes[(e, m)]
    rcs = rec['rc_by_input']
    at_modes = f'inventory/db/entry_modes.jsonl:{db.modes_line[(e, m)]}'
    if 0 not in rcs.values():
        codes = sorted(set(rcs.values()))
        return {'tier': 'rejected',
                'evidence': [{'at': at_modes, 'quote': f'rc {codes}'}]}
    note = None
    if rec['data_dependent_rc']:
        bad = sorted(s for s, rc in rcs.items() if rc != 0)
        note = f'data-dependent rc: input sets {bad} return {sorted({rcs[s] for s in bad})}'
    if m == 0:
        key = 'Mode 0 is loose.'
        q = {'tier': 'loose',
             'evidence': [{'at': text.common_lines[key], 'quote': key}]}
    elif m == 1 and mode1_loose:
        key = 'Mode 1 prefers exact results but permits loose fallback.'
        q = {'tier': 'loose', 'rule': 'interpretation: no exact mode, outputs equal mode 0',
             'evidence': [
                 {'at': text.common_lines[key], 'quote': key},
                 {'at': f'inventory/db/entry_modes.jsonl:{db.modes_line[(e, 2)]}',
                  'quote': 'modes 2 and 3 return no rc 0'},
                 {'at': f'inventory/db/entry_modes.jsonl:{db.modes_line[(e, 1)]}',
                  'quote': 'mode 1 rc and outputs equal mode 0 on all input sets'}]}
    else:
        q = None
        if m == 7:
            matches = db.probe[e]['mode7_matches']
            if 0 in matches and not {2, 3} & set(matches):
                q = {'tier': 'loose', 'evidence': [
                    {'at': f'inventory/db/entry_probe.jsonl:{db.probe_line[e]}',
                     'quote': f'mode7_matches {matches}'}]}
        if q is None and m == 3:
            q = {'tier': tq['status_tier']}
            if q['tier'] != 'unknown':
                q['evidence'] = 'qualification_text.status'
        elif q is None:
            q = {'tier': tq['tier']}
            if q['tier'] != 'unknown':
                q['evidence'] = 'qualification_text'
            if tq.get('ambiguous'):
                q['ambiguous'] = True
    if note:
        q['note'] = note
    return q


def compat_record(db, e):
    p, impl = db.probe[e], db.impl[e]
    matches, numeric = p['mode7_matches'], p['mode7_numeric_matches']
    s = set(matches)
    if not s:
        probe = 'dedicated'
    elif 2 in s:
        probe = 'strict'
    elif 3 in s:
        probe = 'strict+status'
    elif s == {1}:
        probe = 'best-effort'
    else:
        probe = 'loose'
    static = impl['compat_resolution']
    smode = M4_MODE.get(static)
    out = {'probe': probe, 'matches': matches,
           'static': MODE_LABEL[smode] if smode is not None else 'unknown',
           'consistent': (smode in s) if smode is not None else 'unknown'}
    if numeric != matches:
        out['numeric_matches'] = numeric
    return out


# ---------------------------------------------------------------- NaN freedom (SPEC 3)
NAN_FREEDOM = ('loose', 'per-call', 'none', 'unknown')
NAN_FORMATS = ('f16', 'bf16', 'f32', 'f64', 'fp8_e4m3', 'bf8_e5m2', 'fp8_e4m3_fnuz',
               'bf8_e5m2_fnuz', 'fp6', 'fp4', 'int', 'unknown')


def dyn_functions(db, e, m):
    return frozenset(db.dyn[(e, m)]['functions'])


def strict_only_controls(db, e):
    """[control-word mask, flags mask] of the control bits M8 accepts alone in mode 0 but not in
    mode 2, or None when there is none or a mode was not probed."""
    acc = db.probe[e]['accepted_controls']
    a0, a2 = acc.get('0'), acc.get('2')
    if not a0 or not a2:
        return None
    masks = []
    for k in ('instruction_flags', 'flags'):
        only = (set((a0.get(k) or {}).get('accepted', []))
                - set((a2.get(k) or {}).get('accepted', [])))
        masks.append(hex(sum(1 << b for b in only)))
    return masks if masks != ['0x0', '0x0'] else None


def control_exceptions(db, e):
    """[{controls, strict}] of the two- and three-bit control combinations of the M8 combination
    pass (control_combinations.jsonl) on which the single-bit summary is wrong and mode 1
    succeeds: strict rejects although no bit is rejected alone (strict "rejects"), or accepts
    although one is (strict "accepts")."""
    return [{'controls': x['controls'], 'strict': 'rejects' if x['rc']['2'] else 'accepts'}
            for x in db.combos[e]['exceptions'] or [] if x['rc']['1'] == 0]


def control_fields(mask, exceptions):
    """The nan_freedom_controls and nan_freedom_control_exceptions fields of a per-call mode."""
    out = {'nan_freedom_controls': mask} if mask else {}
    if exceptions:
        out['nan_freedom_control_exceptions'] = exceptions
    return out or None


def exact_mode7_sites(db, src, e):
    """[{at, quote}] of the exact resolver sites of the mode-7 closure when mode 7 is exact by
    code: M4 static strict or strict+status, or unresolved with only exact literals at the sites
    (helper-strict); else None."""
    sites = src.resolver_sites(db.dyn[(e, 7)]['functions'])
    exact = [{'at': at, 'quote': name} for at, name, m in sites if m <= EXACT_SEM]
    static = M4_MODE.get(db.impl[e]['compat_resolution'])
    if static in (2, 3) or (static is None and sites and len(exact) == len(sites)):
        return exact or None
    return None


def nan_freedom_mode1(db, src, e):
    """(freedom, rule, controls, evidence) of mode 1; see the module docstring."""
    if not success(db, e, 1):
        return 'none', None, None, None
    if not success(db, e, 2):
        c1 = dyn_functions(db, e, 1)
        sites = src.fallback_sites(c1)
        if sites:
            return 'per-call', 'strict-fallback', None, sites
        if c1 == dyn_functions(db, e, 0):
            return 'loose', 'strict-rejects', None, None
        if success(db, e, 7) and c1 == dyn_functions(db, e, 7) and same_outputs(db, e, 1, 7):
            sites = exact_mode7_sites(db, src, e)
            if sites:
                return 'none', 'exact-closure', None, sites
        return 'unknown', 'closure-differs', None, None
    r0, r1, r2 = (db.modes[(e, m)] for m in (0, 1, 2))
    mask, exceptions = strict_only_controls(db, e), control_exceptions(db, e)
    ctrl = control_fields(mask, exceptions)
    if r2['data_dependent_rc']:
        def out(r, s):
            return r['rc_by_input'][s], (r['outputs_hash_by_input'] or {}).get(s)
        split = all(out(r1, s) == out(r0 if rc else r2, s) for s, rc in r2['rc_by_input'].items())
        inside = dyn_functions(db, e, 1) <= dyn_functions(db, e, 0) | dyn_functions(db, e, 2)
        return (('per-call', 'strict-data', ctrl, None) if split and inside
                else ('unknown', 'data-split', None, None))
    if not same_outputs(db, e, 1, 2):
        return 'unknown', 'not-strict', None, None
    if mask:
        return 'per-call', 'strict-controls', ctrl, None
    if dyn_functions(db, e, 1) == dyn_functions(db, e, 2):
        sites = src.fallback_sites(db.dyn[(e, 1)]['functions'])
        if sites:
            return 'per-call', 'strict-fallback', None, sites
    if any(x['strict'] == 'rejects' for x in exceptions):
        return 'per-call', 'strict-combinations', ctrl, None
    return 'none', None, None, None


# ---------------------------------------------------------------- upstream source scans
EXACT_SEM = {'BIT_EXACT_STRICT', 'BIT_EXACT_STRICT_WITH_FP_STATUS'}
RESOLVER_CALL = re.compile(r'\b(resolve_compatibility|loose_only)\s*\(')
STATUS_ONLY = re.compile(r'\breports_fp_status\s*\(\s*(?:rocjitsu::arith::)?\Z')
LOOSE_FIRST = re.compile(
    r'\s*(?:flags\s*=\s*(?:rocjitsu::arith::)?resolve_compatibility\s*\(\s*flags\s*,\s*'
    r'RJ_ARITH_SEMANTICS_LOOSE\s*\)\s*;|if\s*\(\s*int\s+error\s*=\s*(?:rocjitsu::arith::)?'
    r'loose_only\s*\(\s*flags\b)')
SEM_LITERAL = re.compile(r'RJ_ARITH_SEMANTICS_(\w+)')
CONST_BIT = re.compile(r'\s*constexpr\s+uint(?:32|64)_t\s+(RJ_ARITH_\w+)\s*=\s*1U?L*L*\s*<<\s*'
                       r'(\d+)\s*;')
NAN_TERM = re.compile(r'\b-?[sq]?NaNs?\b|\bquiet')
NAN_PIECE_SPLIT = re.compile(r';\s*|\.\s+|,\s+(?=(?:and|whereas|while)\b)')
FALLBACK_STRICT = re.compile(
    r'\bif\s*\(\s*semantics\s*==\s*RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT\s*\)\s*\{')
FALLBACK_BEST_EFFORT = re.compile(
    r'\s*if\s*\(\s*semantics\s*==\s*RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT\s*\)\s*\{')
FALLBACK_REJECT = 'return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;'
FALLBACK_LOOSE = 'RJ_ARITH_SEMANTICS_LOOSE'


def split_code_comment(line):
    """(code, comment) of one C++ source line; // inside string or character literals is code."""
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == '\\':
                i += 1
            elif ch == quote:
                quote = None
        elif ch in '"\'':
            quote = ch
        elif line.startswith('//', i):
            return line[:i], line[i + 2:].strip()
        i += 1
    return line, ''


class SourceIndex:
    """Function bodies and comments of the pinned portable sources (M5 definition sites)."""

    def __init__(self, rj, functions):
        self.rj, self.functions, self.files, self.cache = rj, functions, {}, {}
        self.by_name = collections.defaultdict(list)
        for f in functions:
            self.by_name[f['name']].append(f['id'])

    def lines(self, rel):
        if rel not in self.files:
            p = os.path.join(self.rj, rel)
            self.files[rel] = read_lines(p) if os.path.exists(p) else []
        return self.files[rel]

    def function(self, fid):
        """(at file, [(line, code, comment)] of the body, [(line, comment)] of the comment block
        directly above the definition, template header lines skipped)."""
        if fid in self.cache:
            return self.cache[fid]
        f = self.functions[fid]
        rel, start = f['defined_file'], f['defined_line']
        lines = self.lines(rel)
        body, depth, opened = [], 0, False
        for i in range(start - 1, min(start - 1 + 2000, len(lines))):
            code, comment = split_code_comment(lines[i])
            body.append((i + 1, code, comment))
            depth += code.count('{') - code.count('}')
            opened = opened or '{' in code
            if opened and depth <= 0:
                break
        j = start - 2
        while j >= 0 and lines[j].strip() and not lines[j].strip().startswith('//') and \
                not lines[j].rstrip().endswith((';', '}', '{')):
            j -= 1
        doc = []
        while j >= 0 and lines[j].strip().startswith('//'):
            doc.insert(0, (j + 1, lines[j].strip()[2:].strip()))
            j -= 1
        out = (f'emulation/rocjitsu/{rel}', body, doc)
        self.cache[fid] = out
        return out

    def params(self, fid):
        """Parameter names of a function (from its signature)."""
        _, body, _ = self.function(fid)
        text = ''.join(code + '\n' for _, code, _ in body)
        a = text.find('(')
        depth, k = 1, a + 1
        while a >= 0 and k < len(text) and depth:
            depth += {'(': 1, ')': -1}.get(text[k], 0)
            k += 1
        names, level, piece = set(), 0, ''
        for ch in text[a + 1:k - 1] + ',':
            level += {'(': 1, ')': -1, '<': 1, '>': -1}.get(ch, 0)
            if ch == ',' and level == 0:
                m = re.search(r'(\w+)\s*(?:\[[^\]]*\])?\s*(?:=.*)?$', piece.strip(), re.S)
                if m:
                    names.add(m.group(1))
                piece = ''
            else:
                piece += ch
        return names

    def resolver_calls(self, fids):
        """[(file:line, callee, semantics argument text, function id)] of the
        resolve_compatibility and loose_only calls in the given functions (validation.h, which
        defines them, excluded; the argument text is empty for loose_only). A call that is the
        argument of reports_fp_status only decides FP-status reporting, not the arithmetic path
        (div_fixup.cpp:246, :712), and is skipped."""
        calls = []
        for fid in sorted(fids):
            if self.functions[fid]['defined_file'].endswith('common/validation.h'):
                continue
            at, body, _ = self.function(fid)
            text, starts = '', []
            for line, code, _ in body:
                starts.append((len(text), line))
                text += code + '\n'
            for m in RESOLVER_CALL.finditer(text):
                if STATUS_ONLY.search(text, max(0, m.start() - 80), m.start()):
                    continue
                depth, k = 1, m.end()
                while k < len(text) and depth:
                    depth += {'(': 1, ')': -1}.get(text[k], 0)
                    k += 1
                args, arg = text[m.end():k - 1], ''
                if m.group(1) == 'resolve_compatibility':
                    level = 0
                    for q, ch in enumerate(args):
                        level += {'(': 1, ')': -1}.get(ch, 0)
                        if ch == ',' and level == 0:
                            arg = args[q + 1:]
                            break
                line = max(ln for off, ln in starts if off <= m.start())
                calls.append((f'{at}:{line}', m.group(1), arg, fid))
        return calls

    def resolver_sites(self, fids):
        """[(file:line, callee, frozenset of semantics literals or {'?'})] of resolver_calls."""
        return sorted({(at, name, frozenset({'LOOSE'} if name == 'loose_only' else
                                            set(SEM_LITERAL.findall(arg)) or {'?'}))
                       for at, name, arg, _ in self.resolver_calls(fids)})

    def constant_bit(self, name):
        """Bit number of a single-bit RJ_ARITH_* constant of the public headers, or None."""
        if not hasattr(self, 'bits'):
            self.bits = {}
            inc = os.path.join(self.rj, 'lib', 'arith', 'include')
            for root, _, names in os.walk(inc):
                for n in sorted(names):
                    for line in read_lines(os.path.join(root, n)):
                        m = CONST_BIT.match(line)
                        if m:
                            self.bits[m.group(1)] = int(m.group(2))
        return self.bits.get(name)

    def runtime_loose_sites(self, fids):
        """[(site {at, quote}, parameter is flags, bits)] of the resolve_compatibility calls
        whose semantics argument chooses between LOOSE and another semantics by a condition on a
        parameter of the calling function, e.g. gfx942 V_CVT_F16_F32 resolves LOOSE only under
        SDWA (conversion16.cpp:721). bits: the bit numbers of the single-bit RJ_ARITH_*
        constants the condition names (None when it names none, e.g. `instruction_flags ?`).
        Conditions on template parameters (fixed per entry) or on locals are not followed."""
        out = []
        for at, name, arg, fid in self.resolver_calls(fids):
            level, cond = 0, None
            for q, ch in enumerate(arg):
                level += {'(': 1, ')': -1}.get(ch, 0)
                if ch == '?' and level == 0:
                    cond, rest = arg[:q], arg[q + 1:]
                    break
            if cond is None:
                continue
            lits = set(SEM_LITERAL.findall(rest))
            words = set(re.findall(r'\w+', cond))
            on = words & self.params(fid)
            if 'LOOSE' in lits and lits - {'LOOSE'} and on:
                bits = {self.constant_bit(w) for w in words if w.startswith('RJ_ARITH_')} - {None}
                out.append(({'at': at, 'quote': name}, on == {'flags'}, frozenset(bits) or None))
        return sorted(out, key=lambda x: x[0]['at'])

    def fallback_sites(self, fids):
        """[{at, quote}] of the best-effort fallbacks in the given functions (validation.h
        excluded): a block `if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT) {...}` that
        returns RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS, directly followed (so under the same guard)
        by a block `if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_BEST_EFFORT) {...}` that names
        RJ_ARITH_SEMANTICS_LOOSE. Cited: the strict rejection and the loose line of each."""
        sites = []
        for fid in sorted(fids):
            if self.functions[fid]['defined_file'].endswith('common/validation.h'):
                continue
            at, body, _ = self.function(fid)
            text, starts = '', []
            for line, code, _ in body:
                starts.append((len(text), line, code.strip()))
                text += code + '\n'

            def close(k):
                depth = 1
                while k < len(text) and depth:
                    depth += {'{': 1, '}': -1}.get(text[k], 0)
                    k += 1
                return k

            def cite(off):
                _, line, code = max(x for x in starts if x[0] <= off)
                return {'at': f'{at}:{line}', 'quote': code}

            for m in FALLBACK_STRICT.finditer(text):
                end = close(m.end())
                reject = text.find(FALLBACK_REJECT, m.end(), end)
                be = FALLBACK_BEST_EFFORT.match(text, end)
                if reject < 0 or not be:
                    continue
                loose = text.find(FALLBACK_LOOSE, be.end(), close(be.end()))
                if loose >= 0:
                    sites += [cite(reject), cite(loose)]
        found = {(x['at'], x['quote']): x for x in sites}
        return [found[k] for k in sorted(found)]

    def resolves_loose_first(self, name):
        """The definition of public entry `name` starts with `flags = resolve_compatibility(flags,
        RJ_ARITH_SEMANTICS_LOOSE);` or `if (int error = loose_only(flags, ...))`: nothing, not
        even a saved copy of the flags (fp64.cpp:2106), sees the unresolved Compatibility."""
        fids = self.by_name.get(name, [])
        if len(fids) != 1:
            return False
        _, body, _ = self.function(fids[0])
        code = '\n'.join(c for _, c, _ in body)
        lo = code.find('{')
        return lo >= 0 and bool(LOOSE_FIRST.match(code, lo + 1))

    def name_sites(self, fids, name):
        """[{at, quote: name}] of the body lines of the given functions whose code names `name`
        (a whole identifier; validation.h excluded)."""
        word = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])')
        out = []
        for fid in sorted(fids):
            if self.functions[fid]['defined_file'].endswith('common/validation.h'):
                continue
            at, body, _ = self.function(fid)
            out += [{'at': f'{at}:{line}', 'quote': name} for line, code, _ in body
                    if word.search(code)]
        found = {x['at']: x for x in out}
        return [found[k] for k in sorted(found)]

    def comment_passages(self, fids):
        """Passages of the comment blocks above and inside the given functions."""
        out = []
        for fid in sorted(fids):
            if self.functions[fid]['defined_file'].endswith('common/validation.h'):
                continue
            at, body, doc = self.function(fid)
            groups, run = [], []
            for line, comment in doc + [(line, c) for line, _, c in body]:
                if comment and run and run[-1][0] == line - 1:
                    run.append((line, comment))
                elif comment:
                    if run:
                        groups.append(run)
                    run = [(line, comment)]
            if run:
                groups.append(run)
            out += [Passage(at, g[0][0], [c for _, c in g]) for g in groups]
        return out


def arch_names(text):
    """Architecture keys (suffixes, None for unsuffixed) whose aliases a text names."""
    return {k for k, rx in ARCH_RE.items() if rx.search(text)}


def nan_promises(passages, archs=None):
    """[{at, quote}] of sentences in which one piece (split at ';', '. ' and ', and/whereas/
    while') names Compatibility together with a NaN term (NaN, sNaN, qNaN, quiet...). With archs,
    a piece that names architectures must name one of archs."""
    out = []
    for p in passages:
        for at, sentence in p.sentences():
            for x in NAN_PIECE_SPLIT.split(sentence):
                named = arch_names(x) if archs is not None else set()
                if re.search(r'\bCompatibility\b', x) and NAN_TERM.search(x) and \
                        (not named or named & archs):
                    out.append({'at': at, 'quote': sentence})
                    break
    return out


def entry_promises(db, text, src, e, archs_of):
    """Compatibility NaN promises for entry e: its governing header comment block and those of the
    public entries it reaches (M4 public_callees, transitively), and the comments above and inside
    the functions its mode-7 M5b closure executes. A header block that names architectures, none
    of them archs_of(x) of its entry x, is another declaration group's contract and is skipped
    (rj_arith_fp.h:136, the gfx950 legacy multiply, is the last block above the gfx1250
    V_MUL_DX9_ZERO_F32); source comment pieces (shared templates) naming only architectures other
    than archs_of(e) are skipped. When e's
    definition starts by resolving Compatibility to LOOSE (SourceIndex.resolves_loose_first), no
    other function sees Compatibility, so only e's own header block and the comments of e's own
    definition count (gfx1250 V_RCP_F64, fp64.cpp:1493, against the fp64 template comment at
    fp64.cpp:79)."""
    own = src.resolves_loose_first(e)
    seen, todo, found = set(), [e], []
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        blk = governing_block(text, db.ep[x])
        named = arch_names(blk[1]) if blk else set()
        if blk and (not named or named & archs_of(x)):
            found += nan_promises([blk[2]])
        if not own:
            todo += [y for y in db.impl[x]['public_callees'] if y in db.ep]
    fids = [f for f in db.dyn[(e, 7)]['functions'] if not own or db.functions[f]['name'] == e]
    found += nan_promises(src.comment_passages(fids), archs_of(e))
    found = {(x['at'], x['quote']): x for x in found}
    return [found[k] for k in sorted(found)]


def nan_freedom_mode7(db, text, src, e, mode1, archs_of):
    """(freedom, rule, evidence) of mode 7 given mode 1's freedom. Decision table (first row that
    applies; S = M4 compat_resolution of the entry body or its public forwards, H = the semantics
    arguments of the resolve_compatibility/loose_only sites in the functions of the mode-7 closure,
    P = entry_probe.mode7_matches, C7 = C0: the mode-7 and mode-0 M5b closures are equal, R = the
    sites of H whose semantics argument picks LOOSE or another semantics by a condition on a
    parameter of the calling function (SourceIndex.runtime_loose_sites) and whose condition can
    hold: one of the bits it names, or any bit when it names none, is accepted alone in mode 0;
    e.g. gfx942 V_CVT_F16_F32 resolves LOOSE only under SDWA, conversion16.cpp:721, so the
    default-control probe sees only its exact path):
      mode 7 never succeeds                                    none
      S strict or strict+status                                none
      S unresolved, H only strict or strict+status literals    none     helper-strict (sites)
      S LOOSE, 0 in P and C7 = C0                              loose    static-loose
      S LOOSE, otherwise                                       unknown  static-loose-differs
      S best-effort (or unresolved with H only best-effort: helper-best-effort):
        mode 1 none (strict accepts every call)                none
        mode 1 loose, 0 in P and C7 = C0                       loose    static-best-effort
        otherwise                                              unknown  static-best-effort-differs
      S unresolved, P has 2 or 3 and (0 not in P, or C7 equals a successful mode-2/3 closure):
        R nonempty                                             unknown  compat-conditional (R)
        otherwise                                              none
      S unresolved, 0 in P, neither 2 nor 3, C7 = C0:
        R nonempty                                             unknown  compat-conditional (R)
        H has an unconditional strict, strict+status or best-effort site and another site that
        may resolve to LOOSE or is not a literal              unknown  helper-mixed (sites)
        otherwise                                              loose    probe-loose
      otherwise                                                unknown  dedicated (P = []),
                                                               best-effort-only (P = [1]),
                                                               closure-differs, probe-ambiguous
    Then a loose or unknown value becomes none (upstream-nan-priority, the sentences as evidence)
    when an upstream header or source comment attached to the entry promises Compatibility NaN
    behaviour (entry_promises: Compatibility with NaN priority, selection, policy, payload,
    quieting or canonical NaNs). Finally (nan_freedoms, reaches_loose) a successful none without
    an M4 static value or a promise becomes unknown (reaches-loose, the closure lines naming the
    callee as evidence) when a public entry it reaches (M4 public_callees, transitively) is loose
    in mode 7: the helper-level or probed exact resolution covers default controls, while other
    controls may hand the unresolved Compatibility to that entry (gfx950 FP16 DIV_FIXUP passes an
    active-OMOD call without DPP to the gfx942 entry, div_fixup.cpp:641-663, :741)."""
    if not success(db, e, 7):
        return 'none', None, None
    p = set(db.probe[e]['mode7_matches'])
    static = M4_MODE.get(db.impl[e]['compat_resolution'])
    f7 = dyn_functions(db, e, 7)
    as_loose = 0 in p and f7 == dyn_functions(db, e, 0)
    exact = p & {2, 3}
    if static in (2, 3):
        return 'none', None, None
    sites, cite, prefix, runtime = [], None, 'static', []
    if static is None:
        acc = (db.probe[e]['accepted_controls'] or {}).get('0') or {}
        for site, on_flags, bits in src.runtime_loose_sites(db.dyn[(e, 7)]['functions']):
            accepted = set((acc.get('flags' if on_flags else 'instruction_flags') or {})
                           .get('accepted', []))
            if accepted & bits if bits else accepted:
                runtime.append(site)
        sites = src.resolver_sites(db.dyn[(e, 7)]['functions'])
        cite = [{'at': at, 'quote': name} for at, name, _ in sites] or None
        union = set().union(*(m for _, _, m in sites))
        if union and union <= EXACT_SEM:
            return 'none', 'helper-strict', cite
        if union == {'BIT_EXACT_BEST_EFFORT'}:
            static, prefix = 1, 'helper'
    evidence = cite if prefix == 'helper' else None
    if static == 0:
        out = ('loose', 'static-loose') if as_loose else ('unknown', 'static-loose-differs')
    elif static == 1:
        if mode1 == 'none':
            return 'none', None, evidence
        out = ((('loose', f'{prefix}-best-effort') if mode1 == 'loose' and as_loose
                else ('unknown', f'{prefix}-best-effort-differs')))
    elif exact and (0 not in p or any(m in p and success(db, e, m)
                                      and f7 == dyn_functions(db, e, m) for m in (2, 3))):
        if not runtime:
            return 'none', None, None
        out, evidence = ('unknown', 'compat-conditional'), runtime
    elif as_loose and not exact:
        fixed = [x for x in sites if x[2] <= EXACT_SEM | {'BIT_EXACT_BEST_EFFORT'}]
        if runtime:
            out, evidence = ('unknown', 'compat-conditional'), runtime
        elif fixed and len(fixed) < len(sites):
            out, evidence = ('unknown', 'helper-mixed'), cite
        else:
            out = ('loose', 'probe-loose')
    elif not p:
        out = ('unknown', 'dedicated')
    elif p == {1}:
        out = ('unknown', 'best-effort-only')
    else:
        out = ('unknown', 'closure-differs' if not exact else 'probe-ambiguous')
    promises = entry_promises(db, text, src, e, archs_of)
    if promises:
        return 'none', 'upstream-nan-priority', promises
    return out[0], out[1], evidence


def public_reach(db, e):
    """The public entries e reaches through M4 public_callees, transitively."""
    seen, todo = set(), list(db.impl[e]['public_callees'])
    while todo:
        x = todo.pop()
        if x in seen or x not in db.impl:
            continue
        seen.add(x)
        todo += db.impl[x]['public_callees']
    return seen


def reaches_loose(db, src, e, f7s):
    """(unknown, reaches-loose, evidence) when mode 7 of e is none without an M4 static value
    or a promise and a public entry e reaches is loose in mode 7; else None. Evidence: the lines
    of the mode-7 closure's functions that name such an entry."""
    f, rule, _ = f7s[e]
    if f != 'none' or rule == 'upstream-nan-priority' or db.impl[e]['compat_resolution'] or \
            not success(db, e, 7):
        return None
    loose = sorted(x for x in public_reach(db, e) if f7s.get(x, ('none',))[0] == 'loose')
    if not loose:
        return None
    fids = db.dyn[(e, 7)]['functions']
    cite = [x for name in loose for x in src.name_sites(fids, name)]
    return 'unknown', 'reaches-loose', cite or None


def nan_freedoms(db, text, src):
    """{(entry, mode): (freedom, rule, controls, evidence)} for every arithmetic entry and mode
    0..7."""
    out, f1s, f7s = {}, {}, {}
    reach = {x for g in db.gfx for x in g['rj_wave32_reachable']}
    arith = [e for e in db.order if db.ep[e]['category'] == 'arithmetic']

    def archs_of(x):
        return {db.ep[x]['arch_suffix']} | ({'gfx1250'} if x in reach else set())
    for e in arith:
        f1s[e] = nan_freedom_mode1(db, src, e)
        f7s[e] = nan_freedom_mode7(db, text, src, e, f1s[e][0], archs_of)
    f7s.update({e: x for e in arith for x in [reaches_loose(db, src, e, f7s)] if x})
    for e in arith:
        f1, f7 = f1s[e], f7s[e]
        for m in MODES:
            if m == 1:
                out[(e, m)] = f1
            elif m == 7:
                out[(e, m)] = (f7[0], f7[1], None, f7[2])
            else:
                out[(e, m)] = ('loose' if m == 0 else 'none', None, None, None)
    return out


def g4_covered(db, g, freedom):
    """SPEC 3 "Effect on gaps": a G4 row is covered when its (entry, mode) is loose, or per-call
    with mode 2 rejecting every input set of a nan-observed row."""
    if freedom == 'loose':
        return True
    if freedom == 'per-call' and g['kind'] == 'nan-observed':
        rcs = db.modes[(g['entry'], 2)]['rc_by_input']
        return all(rcs[s] != 0 for s in g['input_sets'])
    return False


VECTOR_MATRIX = re.compile(r'^v_(?:mfma|smfmac|wmma|swmmac)_')
COMPARE_OP = re.compile(r'^[vs]_cmpx?k?_|_class_')
MASK_OUTPUTS = {'carry', 'condition', 'exec', 'scc', 'mode'}
STATUS_OUTPUTS = {'fp_status', 'state'}
NAN_FLOAT = {'f16': ('f16', 16), 'bf16': ('bf16', 16), 'f32': ('f32', 32), 'f64': ('f64', 64),
             'fp6': ('fp6', 6), 'bf6': ('fp6', 6), 'fp4': ('fp4', 4)}


# Mnemonics whose first type token is a source type: destination type and the header sentence
# that states it.
DEST_TYPE_OVERRIDE = {
    'v_interp_p10_f16_f32': ('f32', 'rj_arith_graphics.h', 'P10 reads FP16 C and writes FP32 D'),
    'v_interp_p10_rtz_f16_f32': ('f32', 'rj_arith_graphics.h', 'P10 reads FP16 C and writes FP32 D'),
    'v_interp_p1ll_f16': ('f32', 'rj_arith_graphics.h', 'All other inputs/results are FP32'),
    'v_interp_p1lv_f16': ('f32', 'rj_arith_graphics.h', 'All other inputs/results are FP32'),
}


def destination_type(mnemonic):
    """Destination type token of a mnemonic (DEST_TYPE_OVERRIDE first), or None."""
    if mnemonic in DEST_TYPE_OVERRIDE:
        return DEST_TYPE_OVERRIDE[mnemonic][0]
    toks = mnemonic.split('_')
    if VECTOR_MATRIX.match(mnemonic):
        rest = [t for t in toks[2:] if not re.fullmatch(r'scale\d*', t)]
        t = rest[0] if rest else ''
        m = re.fullmatch(r'(bf16|f16)f32', t)
        return m.group(1) if m else t if TYPE_TOKEN.match(t) else None
    return next((t for t in toks if TYPE_TOKEN.match(t)), None)


def governing_block(text, rec):
    """(file:line, text, Passage) of the last header comment block before the entry's
    declaration, or None."""
    decl = int(rec['declared_at'].rsplit(':', 1)[1])
    best = None
    for first, last, pieces in text.blocks.get(rec['header'], []):
        if last < decl:
            best = (first, pieces)
    if best is None:
        return None
    at_file = f'{ARITH_REL}/include/rj_arith/detail/{rec["header"]}'
    return f'{at_file}:{best[0]}', ' '.join(best[1]), Passage(at_file, best[0], best[1])


def nan_layout(text, rec, ctype, name, role):
    """{format, width} of an output operand (see the module docstring), with why when unknown."""
    mn, sfx = rec['mnemonic'], rec['arch_suffix']
    ptype = re.sub(r'\[\[\w+\]\]|\bconst\b|\*', '', ctype).strip()
    if role == 'status_out' or name in STATUS_OUTPUTS | MASK_OUTPUTS or COMPARE_OP.search(mn):
        if ptype not in C_WIDTH:
            return {'format': 'int', 'width': 'unknown', 'why': f'pointee type {ptype}'}
        return {'format': 'int', 'width': C_WIDTH[ptype]}
    t = destination_type(mn)
    if t is None:
        return {'format': 'unknown', 'width': 'unknown', 'why': 'no destination type in the mnemonic'}
    if t in NAN_FLOAT:
        f, w = NAN_FLOAT[t]
        out = {'format': f, 'width': w}
        if mn in DEST_TYPE_OVERRIDE:
            _, header, phrase = DEST_TYPE_OVERRIDE[mn]
            out.update(at=text.sentence_at(header, phrase), quote=phrase)
        return out
    if t in ('fp8', 'bf8'):
        if t == 'fp8' and sfx in (None, 'gfx1250'):
            blk = governing_block(text, rec)
            said = [(at, x) for at, x in blk[2].sentences() if 'E5M3' in x and 'CLAMP' in x] \
                if blk else []
            if said:
                return {'format': 'fp8_e4m3', 'width': 8, 'clamp': 'fp8_e5m3',
                        'at': said[0][0], 'quote': said[0][1]}
        if sfx == 'gfx942' or (sfx is None and VECTOR_MATRIX.match(mn)):
            return {'format': t.replace('fp8', 'fp8_e4m3').replace('bf8', 'bf8_e5m2') + '_fnuz',
                    'width': 8}
        if sfx in (None, 'gfx950', 'gfx12', 'gfx1250'):
            return {'format': 'fp8_e4m3' if t == 'fp8' else 'bf8_e5m2', 'width': 8}
        return {'format': 'unknown', 'width': 8, 'why': f'FP8 encoding of {sfx} not documented'}
    if re.fullmatch(r'(?:[iub]|iu)\d+', t):
        return {'format': 'int', 'width': int(re.sub(r'^[a-z]+', '', t))}
    return {'format': 'unknown', 'width': 'unknown', 'why': f'destination type {t}'}


# ---------------------------------------------------------------- NaN-only evidence
NAN_ISSUE = re.compile(r'in (\d+) \(entry, mode, input set\) triples over (\d+) entries '
                       r'\(by mode (\{[^}]*\})\)')


def nan_expected(db):
    rows = db.disc.get('M5b', [])
    for i, r in enumerate(rows, 1):
        if r['subject'] == 'm8_outputs:nan_only':
            n, k, by = NAN_ISSUE.search(r['issue']).groups()
            by = {int(a): int(b) for a, b in re.findall(r'(\d+): (\d+)', by)}
            return i, int(n), int(k), by
    return None, 0, 0, {}


def nan_observed(db):
    """{(entry, mode): (input sets, line)} from inventory/db/m5b_nan_only.jsonl, checked against the
    counts in M5b's m8_outputs:nan_only row; returns it with that row's line."""
    line, n, k, by = nan_expected(db)
    if any(r['subject'].startswith('m8_outputs:') and r['subject'] != 'm8_outputs:nan_only'
           for r in db.disc.get('M5b', [])):
        sys.exit('M5b has non-NaN output differences; review them before deriving G4 rows')
    out = {}
    for i, r in enumerate(jsonl(os.path.join(db.dir, 'm5b_nan_only.jsonl')), 1):
        out[(r['entry'], r['mode'])] = (r['input_sets'], i)
    got_by = collections.Counter()
    for (e, m), (sets, _) in out.items():
        got_by[m] += len(sets)
    got = (sum(got_by.values()), len({e for e, _ in out}), dict(got_by))
    if got != (n, k, by):
        sys.exit(f'm5b_nan_only.jsonl: {got}; M5b row says {(n, k, by)}')
    return out, line


HOST_NON_ARITH = {'fcmp', 'llvm.fabs', 'llvm.copysign', 'llvm.is.fpclass', 'fneg'}


def host_arith(db, d):
    """(sorted host FP arithmetic ops, sorted libm calls) of one dynamic closure record."""
    ops = set()
    for i in d['functions']:
        ops.update(db.functions[i]['fp_ops'])
    return sorted(ops - HOST_NON_ARITH), sorted(d['libm_called'] or {})


# ---------------------------------------------------------------- gaps
def spec_gaps(spec_path):
    rows, decision = [], None
    lines = read_lines(spec_path)
    for i, line in enumerate(lines, 1):
        m = re.match(r'^\| (G\d) \| (.*) \|$', line)
        if m:
            cells = [c.strip() for c in m.group(2).split(' | ')]
            rows.append({'id': m.group(1), 'title': cells[0], 'where': cells[1],
                         'affects': cells[2], 'resolution_path': cells[3],
                         'source': f'docs/SPEC.md:{i}'})
        if re.match(r'^3\. Host-libm-dependent', line.strip()):
            text = [line.strip()]
            for nxt in lines[i:]:
                if not nxt.strip() or re.match(r'^\d+\. ', nxt.strip()):
                    break
                text.append(nxt.strip())
            decision = (i, ' '.join(text))
    return rows, decision


def build_gaps(db, nan, nan_line, spec_path, freedom):
    static, decision = spec_gaps(spec_path)
    rank = {e: i for i, e in enumerate(db.order)}
    generated, notes = [], []
    pairs = collections.defaultdict(list)        # libm name -> [(entry, mode, calls)]
    for (e, m), r in db.dyn.items():
        for name, calls in (r['libm_called'] or {}).items():
            pairs[name].append((e, m, calls))
    for name in sorted(n for n in pairs if n in NONCR_GAP):
        seen = {(e, m) for e, m, _ in pairs[name]}
        # Per-call mode 1: the calls strict rejects run mode 0's loose model, which the
        # default-control mode-1 closure does not show.
        fallback = [(e, 1, calls, 0) for e, m, calls in pairs[name]
                    if m == 0 and (e, 1) not in seen and freedom[(e, 1)][0] == 'per-call']
        rows = [(e, m, calls, m) for e, m, calls in pairs[name]] + fallback
        for e, m, calls, at in sorted(rows, key=lambda x: (rank[x[0]], x[1])):
            row = {
                'id': f'{NONCR_GAP[name]}:{e}:{m}:{name}', 'gap': NONCR_GAP[name],
                'kind': 'libm-noncr', 'entry': e, 'mode': m, 'function': name,
                'max_calls_per_entry_call': calls,
                'resolution': ('notTranslated (SPEC 11 decision 3)'
                               if NONCR_GAP[name] in ('G1', 'G3') else 'open (SPEC 10 G2)'),
                'evidence': f'inventory/db/dynamic_closure.jsonl:{db.dyn_line[(e, at)]}'}
            if at != m:
                row['evidence_mode'] = at
            generated.append(row)
    for (e, m), (sets, line) in sorted(nan.items(), key=lambda kv: (rank[kv[0][0]], kv[0][1])):
        generated.append({
            'id': f'G4:observed:{e}:{m}', 'gap': 'G4', 'kind': 'nan-observed', 'entry': e, 'mode': m,
            'input_sets': sets,
            'resolution': 'binary-observed NaN rule (SPEC 10 G4)',
            'evidence': f'inventory/db/m5b_nan_only.jsonl:{line}',
            'source_row': f'inventory/db/discrepancies/M5b.jsonl:{nan_line}'})
    for e in db.order:
        if db.ep[e]['category'] != 'arithmetic':
            continue
        for m in MODES:
            d = db.dyn[(e, m)]
            if not d['any_success']:
                continue
            ops, libm = host_arith(db, d)
            if ops or libm:
                generated.append({
                    'id': f'G4:candidate:{e}:{m}', 'gap': 'G4', 'kind': 'nan-candidate', 'entry': e,
                    'mode': m, 'ops': ops, 'libm': libm,
                    'resolution': 'IEEE-modelable value, binary-dependent NaN payload unless '
                                  'repaired (SPEC 10 G4)',
                    'evidence': f'inventory/db/dynamic_closure.jsonl:{db.dyn_line[(e, m)]}'})
    for name in MODELABLE:
        dyn = collections.Counter(m for _, m, _ in pairs.get(name, []))
        stat = sum(1 for c in db.closure.values() if name in c['libm_shipped'])
        notes.append({'id': f'N:{name}', 'gap': None, 'kind': 'modelable', 'function': name,
                      'dynamic_pairs_by_mode': {str(k): v for k, v in sorted(dyn.items())},
                      'dynamic_entries': len({e for e, _, _ in pairs.get(name, [])}),
                      'static_entries': stat,
                      'note': 'correctly rounded libm function: modelable exactly '
                              '(SPEC 10 "Not gaps")'})
    for g in generated:
        if g['gap'] == 'G4':
            f = freedom[(g['entry'], g['mode'])][0]
            g['nan_freedom'] = f
            g['covered_by_nan_freedom'] = g4_covered(db, g, f)
            v = db.g4_verification.get((g['entry'], g['mode']))
            if v is not None and g['kind'] == 'nan-candidate':
                g['oracle_verified'], g['oracle_basis'] = v['verified'], v['basis']
    counts = collections.Counter(g['gap'] for g in generated)
    by_kind = collections.defaultdict(collections.Counter)
    for g in generated:
        by_kind[g['gap']][g['kind']] += 1
    entries = collections.defaultdict(set)
    for g in generated:
        entries[g['gap']].add(g['entry'])
    out = []
    for s in static:
        s = dict(s, gap=s['id'], kind='gap', upstream_commit=db.commit,
                 generated_rows=counts.get(s['id'], 0),
                 generated_by_kind=dict(sorted(by_kind[s['id']].items())),
                 generated_entries=len(entries.get(s['id'], ())))
        if s['id'] in ('G1', 'G3') and decision:
            s['decision'] = {'text': decision[1], 'source': f'docs/SPEC.md:{decision[0]}'}
        if s['id'] == 'G5':
            s['glibc'] = db.lock['toolchain']['glibc']
        out.append(s)
    for g in generated + notes:
        g['upstream_commit'] = db.commit
    return out + generated + notes


# ---------------------------------------------------------------- lean mirrors
LEAN_SCOPE = re.compile(r'(namespace|section|end)\b[ \t]*(\S*)')
LEAN_MIRROR_DEF = re.compile(r'(?:(?:private|protected|noncomputable|partial)\s+)*def\s+(rj_arith_\w+)\b')
LEAN_REGISTRY = re.compile(r'mirrors%\s*\[([^\]]*)\]')


def lean_mirrors():
    """entry -> (declared name, module) of the mirror listed by a `mirrors%` registry in
    RjArith/Api/*.lean; the module is the file declaring the def (else the registry's)."""
    api = path('RjArith', 'Api')
    declared, listed = {}, {}
    for name in sorted(os.listdir(api)) if os.path.isdir(api) else ():
        if not name.endswith('.lean'):
            continue
        module, text, scopes = f'RjArith.Api.{name[:-5]}', read_text(os.path.join(api, name)), []
        for line in text.splitlines():
            m = LEAN_SCOPE.match(line)
            if m:
                if m.group(1) == 'end':
                    if scopes:
                        scopes.pop()
                else:
                    scopes.append(m.group(2) if m.group(1) == 'namespace' else '')
                continue
            d = LEAN_MIRROR_DEF.match(line)
            if d:
                full = '.'.join([x for x in scopes if x] + [d.group(1)])
                declared.setdefault(d.group(1), (full, module))
        for reg in LEAN_REGISTRY.finditer(text):
            for ident in re.findall(r'[\w.]+', reg.group(1)):
                listed.setdefault(ident.rsplit('.', 1)[-1], module)
    return {e: declared.get(e, (f'RjArith.Api.{e}', mod)) for e, mod in listed.items()}


LEAN_DOC_DEF = re.compile(r'/--((?:(?!-/).)*)-/\s*(?:@\[[^\]]*\]\s*)?'
                          r'(?:(?:private|protected|noncomputable|partial)\s+)*def\s+([\w.]+)', re.S)


def lean_scopes(text):
    """The namespaces open at the end of text (LEAN_SCOPE, as lean_mirrors tracks them)."""
    scopes = []
    for line in text.splitlines():
        m = LEAN_SCOPE.match(line)
        if m and m.group(1) == 'end':
            if scopes:
                scopes.pop()
        elif m:
            scopes.append(m.group(2) if m.group(1) == 'namespace' else '')
    return [x for x in scopes if x]


def lean_utility_kernels(utilities):
    """utility entry -> (declared name, module) of the first def under RjArith/ outside
    RjArith/Api whose doc comment's first line names the entry in backticks."""
    base, found = path('RjArith'), {}
    for dirpath, dirs, files in sorted(os.walk(base)):
        dirs.sort()
        if os.path.relpath(dirpath, base).split(os.sep)[0] == 'Api':
            continue
        for name in sorted(f for f in files if f.endswith('.lean')):
            p = os.path.join(dirpath, name)
            text = read_text(p)
            named = [u for u in utilities if f'`{u}`' in text]
            if not named:
                continue
            module = 'RjArith.' + os.path.relpath(p, base)[:-len('.lean')].replace(os.sep, '.')
            for d in LEAN_DOC_DEF.finditer(text):
                first = d.group(1).split('\n', 1)[0]
                for u in named:
                    if f'`{u}`' in first and u not in found:
                        found[u] = ('.'.join(lean_scopes(text[:d.start()]) + [d.group(2)]), module)
    return found


def kernel_source(db, e):
    """The final entry after public forwards."""
    seen, cur = set(), e
    while db.impl[cur]['forwards_to']['kind'] == 'public' and cur not in seen:
        seen.add(cur)
        target = db.impl[cur]['forwards_to']['name']
        if target not in db.impl:
            break
        cur = target
    return cur


def lean_record(db, e, mirrors, utility, kernels):
    """The lean record of entry e; see the module docstring."""
    own = db.impl[e]['forwards_to']
    if own['kind'] == 'public':
        strategy = f'public-forward {own["name"]}'
    elif own['kind'] in ('explicit-template', 'internal'):
        strategy = f'{own["kind"]} {own["name"]}'
    else:
        strategy = 'inline'
    if utility:
        rec = {'strategy': strategy, 'status': 'utility'}
        if e in kernels:
            rec['kernel'], rec['kernel_module'] = kernels[e]
    else:
        rec = {'mirror': f'RjArith.Api.{e}', 'strategy': strategy, 'status': 'not-started'}
    cur = kernel_source(db, e)
    if cur != e:
        rec['kernel_source'] = cur
    if not utility and e in db.lean_status:
        rec['status'] = db.lean_status[e]['status']
        if db.lean_status[e]['registered'] and e in mirrors:
            rec['mirror'], rec['mirror_module'] = mirrors[e]
    return rec


# ---------------------------------------------------------------- exhaustive candidates
MATRIX_OP = re.compile(r'(?:^|_)(?:mfma|smfmac|wmma|swmmac)(?:_|$)')
DOT_LIKE = re.compile(r'(?:^|_)(?:dot\d+c?|sad|msad|qsad|mqsad|lerp|sad_u\d+)(?:_|$)')


def type_width(t):
    return TYPE_WIDTH.get(t) or int(re.sub(r'^[a-z]+', '', t))


def exhaustive(db, rec):
    """Per-lane input bits from M8 extents; see the module docstring."""
    def unknown(why):
        return {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown', 'exhaustive_rule': why}
    e, mn = rec['entry'], rec['mnemonic']
    toks = mn.split('_')
    types = [t for t in toks if TYPE_TOKEN.match(t)]
    src_w = type_width(types[-1]) if types else None
    dst_w = type_width(types[0]) if types else None
    packed = 'pk' in toks or mn.startswith('v_pk_')
    single = not (packed or MATRIX_OP.search(mn) or DOT_LIKE.search(mn))
    m0, m7 = db.modes[(e, 0)], db.modes[(e, 7)]

    def ext(key, name):
        vals = [x.get(key, {}).get(name) for x in (m0, m7)]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None
    params = {n: (t.strip(), role) for t, n, role in rec['params']}
    bits, parts = 0, []
    for name, (ctype, role) in params.items():
        if role == 'vgpr_in':
            n = ext('read_extent', name)
            if n is None:
                return unknown(f'no M8 read extent for {name}')
            b = src_w if single and n == 1 and src_w and src_w < 32 else 32 * n
        elif role == 'scalar_in':
            if name in CONTROL_SCALARS:
                continue
            b = C_WIDTH.get(ctype)
            if b is None:
                return unknown(f'scalar input {name} of type {ctype}')
        elif role == 'scalar_out' and ctype.startswith('const'):
            n = ext('read_extent_elems', name)
            w = C_WIDTH.get(ctype.replace('const', '').replace('*', '').strip())
            if n is None or w is None:
                return unknown(f'pointer input {name} ({ctype})')
            b = n * w
        else:
            continue
        bits += b
        parts.append(f'{name}:{b}')
    p = db.probe[e]
    read = set(p['reads_output']) | {n for v in p['reads_output_by_mode'].values() for n in v}
    for name in sorted(read):
        ctype, role = params[name]
        n = ext('output_value_extent', name) or ext('output_read_extent', name) or 1
        if role == 'vgpr_out' and single and dst_w and dst_w < 32 and n == 1:
            parts.append(f'{name}:0 (preserved)')
            continue
        w = 32 if role == 'vgpr_out' else C_WIDTH.get(ctype.replace('*', '').strip(), 32)
        bits += n * w
        parts.append(f'{name}:{n * w} (output)')
    return {'exhaustive_candidate': 0 < bits <= 24, 'exhaustive_bits': bits,
            'exhaustive_rule': ' + '.join(parts) or 'no input operand'}


# ---------------------------------------------------------------- operands
def operands(db, text, e, ok_modes):
    rec = db.ep[e]
    m0 = db.modes.get((e, 0), {})
    m7 = db.modes.get((e, 7), {})
    ins, outs = [], []
    for ctype, name, role in rec['params']:
        if role in ('flags', 'instruction_flags', 'exec'):
            continue
        item = {'name': name, 'role': role}
        is_input = role in ('vgpr_in', 'scalar_in') or (role == 'scalar_out' and
                                                         ctype.strip().startswith('const'))
        if is_input:
            for key in ('read_extent', 'read_extent_elems'):
                if name in m0.get(key, {}):
                    item[key] = m0[key][name]
                    if (m7.get(key) or {}).get(name, m0[key][name]) != m0[key][name]:
                        item[key + '_mode7'] = m7[key][name]
            if name in m0.get('read_extent_varies', []):
                item['read_extent_varies'] = True
            ins.append(item)
        else:
            values = {m: db.modes[(e, m)]['write_extent'].get(name) for m in ok_modes
                      if db.modes[(e, m)]['write_extent']}
            distinct = {json.dumps(v) for v in values.values()}
            if len(distinct) == 1:
                item['write_extent'] = next(iter(values.values()))
            elif distinct:
                item['write_extent_by_mode'] = {str(m): v for m, v in values.items()}
            for key in ('output_read_extent', 'output_value_extent'):
                if name in m0.get(key, {}):
                    item[key] = m0[key][name]
            item['nan_layout'] = nan_layout(text, rec, ctype, name, role)
            outs.append(item)
    p = db.probe.get(e, {})
    out = {'inputs': ins, 'outputs': outs}
    if p.get('reads_output'):
        out['reads_output'] = p['reads_output']
    if p.get('reads_output_by_mode'):
        out['reads_output_by_mode'] = p['reads_output_by_mode']
    return out


# ---------------------------------------------------------------- main join
def controls(db, e):
    """M8 control-bit probe (modes 0 and 2; each bit set alone, default inputs). accepted[mode] =
    [control-word mask, flags mask] of bits returning rc 0 (control word bits 0..63 of
    instruction_flags or the controls/mode parameter; flags bits 19..29); unsupported likewise
    for rc 1/3 (only when non-zero); every other probed bit returned rc 2 (rejected). A mode whose
    default-control rc is not 0 was not probed: "unknown". Other modes: "unknown"."""
    p = db.probe[e]
    out = {'param': p['control_param'] or 'none', 'accepted': {}}
    for mode, v in sorted(p['accepted_controls'].items()):
        if v is None:
            out['accepted'][mode] = 'unknown'
            continue
        for key, field in (('accepted', 'accepted'), ('unsupported', 'unsupported'),
                           ('crash', 'crash')):
            masks = [('unknown' if v.get(k) is None else
                      hex(sum(1 << b for b in v[k].get(field, [])))) for k in ('instruction_flags', 'flags')]
            if key == 'accepted' or any(m not in ('0x0', 'unknown') for m in masks):
                out.setdefault(key, {})[mode] = masks
    return out


def build(db, text, gaps_rows, prim_ids, freedom):
    fn_prim = prim_ids
    reach = collections.defaultdict(list)
    for g in db.gfx:
        for e in g['rj_wave32_reachable']:
            reach[e].append(g['instruction'])
    gap_by_pair = collections.defaultdict(list)
    for g in gaps_rows:
        if g.get('entry') is not None:
            gap_by_pair[(g['entry'], g['mode'])].append((g['gap'], g['kind']))
    encodings = {g['instruction']: g['xml_encodings'] for g in db.gfx}
    mirrors = lean_mirrors()
    kernels = lean_utility_kernels([r['entry'] for r in db.entries if r['category'] != 'arithmetic'])
    man = db.manifest or {}
    counts = man.get('records_by_entry') or (man.get('entries') or {}).get('records_by_entry')
    not_exercised = set((man.get('entries') or {}).get('not_exercised', []))
    out = []
    for rec in db.entries:
        e = rec['entry']
        impl, clo = db.impl[e], db.closure[e]
        utility = rec['category'] != 'arithmetic'
        archs = sorted({x for x in [rec['arch_suffix']] if x} | ({'gfx1250'} if e in reach else set()))
        r = {'upstream_commit': db.commit, 'entry': e, 'category': rec['category'],
             'utility': utility, 'family': rec['family'], 'header': rec['header'],
             'signature': {'ret': rec['ret'], 'params': [[t, n] for t, n, _ in rec['params']]},
             'declared_at': rec['declared_at'], 'defined_at': impl['defined_at'],
             'body_sha256': impl['body_sha256'], 'forwards_to': impl['forwards_to'],
             'public_callees': impl['public_callees'], 'wave': rec['wave'],
             'arch_suffix': rec['arch_suffix'], 'mnemonic': rec['mnemonic'],
             'architectures': archs or ['unknown'],
             'gfx1250_instructions': sorted(reach.get(e, []))}
        static_prims = sorted({fn_prim[i] for i in clo['functions'] if fn_prim[i]})
        r['closure'] = {
            'static_size': clo['closure_size'], 'host_fp': clo['host_fp'],
            'fp_ops': sorted(clo['fp_ops']),
            'libm': clo['libm'], 'libm_shipped': clo['libm_shipped'],
            'external': {k: len(v) for k, v in clo['external'].items()},
            'status': 'unresolved' if clo['external'].get('unresolved') else 'closed'}
        r['primitives'] = {'static': static_prims, 'dynamic': []}
        tq, order = text.qualify(rec) if not utility else (
            {'tier': 'n/a', 'evidence': [], 'status_tier': 'n/a'}, 'unknown')
        r['qualification_text'] = tq
        r['isa_mnemonics'] = [{'arch': 'gfx1250', 'mnemonic': i, 'encodings': encodings[i]}
                              for i in r['gfx1250_instructions']] + [{'arch': 'other',
                                                                      'mnemonic': 'unknown'}]
        key = ('EXEC-dependent Wave32 entry points use a 32-bit exec_mask' if rec['has_exec'] else
               'Scalar, pseudo-scalar, WMMA and SWMMAC instructions ignore EXEC and omit exec_mask.')
        r['exec'] = {'semantics': 'masked' if rec['has_exec'] else 'ignores EXEC',
                     'details': 'unknown', 'at': text.common_lines[key]}
        r['write_order'] = order
        r['controls'] = controls(db, e) if not utility else 'unknown'
        if utility:
            r['modes'] = {str(m): {'support': 'n/a'} for m in SEM_MODES}
            r['operands'] = operands(db, text, e, [])
        else:
            ok = [m for m in MODES if success(db, e, m)]
            mode1_loose = (not success(db, e, 2) and not success(db, e, 3)
                           and same_outputs(db, e, 0, 1))
            modes, dyn_sizes, prims_by_mode = {}, {}, {}
            reserved = {str(m): (db.probe[e]['mode_support'][str(m)],
                                 mode_qualification(db, text, tq, e, m, mode1_loose)['tier'])
                        for m in RESERVED}
            if len(set(reserved.values())) == 1:
                support, tier = next(iter(reserved.values()))
                r['reserved_modes'] = {'support': support, 'tier': tier,
                                       'at': f'inventory/db/entry_modes.jsonl:'
                                             f'{db.modes_line[(e, RESERVED[0])]}'}
            else:
                r['reserved_modes'] = {m: {'support': a, 'tier': b} for m, (a, b) in reserved.items()}
            for m in SEM_MODES:
                d, mr = db.dyn[(e, m)], db.modes[(e, m)]
                mm = {'support': db.probe[e]['mode_support'][str(m)],
                      'any_success': d['any_success'],
                      'qualification': mode_qualification(db, text, tq, e, m, mode1_loose)}
                if mr['data_dependent_rc']:
                    mm['data_dependent_rc'] = True
                if d['any_success']:
                    fp_ops = collections.Counter()
                    for i in d['functions']:
                        fp_ops.update(db.functions[i]['fp_ops'])
                    prims_by_mode[m] = sorted({fn_prim[i] for i in d['functions'] if fn_prim[i]})
                    if fp_ops:
                        mm['host_fp_ops'] = dict(sorted(fp_ops.items()))
                libm = d['libm_called'] or {}
                if libm:
                    mm['libm'] = {n: (f'gap:{NONCR_GAP[n]}' if n in NONCR_GAP else
                                      'modelable' if n in MODELABLE else 'unknown') for n in libm}
                if gap_by_pair.get((e, m)):
                    mm['gaps'] = sorted({gid for gid, _ in gap_by_pair[(e, m)]})
                    g4 = sorted(k.split('-')[1] for gid, k in gap_by_pair[(e, m)] if gid == 'G4')
                    if g4:
                        mm['g4'] = g4
                if m == 7:
                    mm['compat'] = compat_record(db, e)
                f, rule, ctrl, evidence = freedom[(e, m)]
                if f != 'none' or rule:
                    mm['nan_freedom'] = f
                    if rule:
                        mm['nan_freedom_rule'] = rule
                    if ctrl:
                        mm.update(ctrl)
                    if evidence:
                        mm['nan_freedom_evidence'] = evidence
                modes[str(m)] = mm
                dyn_sizes[str(m)] = d['size']
            union = sorted({p for ps in prims_by_mode.values() for p in ps})
            r['primitives']['dynamic'] = union
            for m, ps in prims_by_mode.items():
                if ps != union:
                    modes[str(m)]['primitives'] = ps
            r['_prims_by_mode'] = prims_by_mode
            r['modes'] = modes
            r['closure']['dynamic_size'] = dyn_sizes
            r['operands'] = operands(db, text, e, ok)
        r['gaps'] = sorted({gid for m in MODES for gid, _ in gap_by_pair.get((e, m), [])})
        r['lean'] = lean_record(db, e, mirrors, utility, kernels)
        if counts is not None:
            vectors = counts.get(e, 0)
        elif e in not_exercised:
            vectors = 0
        else:
            vectors = 'pending'
        r['verification'] = dict({'upstream_vectors': vectors, 'differential': 'planned'},
                                 **(exhaustive(db, rec) if not utility else
                                    {'exhaustive_candidate': False, 'exhaustive_bits': 'unknown',
                                     'exhaustive_rule': 'utility'}),
                                 proofs=[])
        out.append(r)
    return out


def build_primitives(db, mapping, fn_prim):
    by_prim = collections.defaultdict(list)
    for i, p in enumerate(fn_prim):
        by_prim[p].append(i)
    gfx_entries = {r['entry'] for r in mapping if r['gfx1250_instructions']}
    rows = []
    for pid, name, desc, pats in PRIMITIVES:
        ids = by_prim.get(pid, [])
        static = [r['entry'] for r in mapping if pid in r['primitives']['static']]
        dyn = {str(m): [r['entry'] for r in mapping if pid in r.get('_prims_by_mode', {}).get(m, [])]
               for m in SEM_MODES}
        fp_ops = collections.Counter()
        libm = set()
        for i in ids:
            fp_ops.update(db.functions[i]['fp_ops'])
            libm.update(db.functions[i]['libm_shipped'])
        files = sorted({db.functions[i]['defined_file'] for i in ids})
        rows.append({'id': pid, 'name': name, 'description': desc, 'upstream_commit': db.commit,
                     'file_patterns': [f'{ARITH_REL}/{p}' for p in pats],
                     'files': files, 'functions': ids, 'function_count': len(ids),
                     'entries_static': static, 'entries_static_count': len(static),
                     'entries_dynamic': dyn,
                     'entries_dynamic_count': {m: len(v) for m, v in dyn.items()},
                     'gfx1250_entries': sum(1 for e in static if e in gfx_entries),
                     'host_fp': bool(fp_ops or libm), 'fp_ops': dict(sorted(fp_ops.items())),
                     'libm_shipped': sorted(libm)})
    return rows


def primitive_graph(db, fn_prim, out_path):
    edges = collections.Counter()
    for f in db.functions:
        p = fn_prim[f['id']]
        for j in f['calls'] + f['refs']:
            q = fn_prim[j]
            if p != q:
                edges[(p or 'unattached', q or 'unattached')] += 1
    with open(out_path, 'w') as f:
        f.write('// Generated by tools/build_mapping.py; edge weight = call/reference edges '
                'between M5 functions of the two groups.\ndigraph primitives {\n  rankdir=LR;\n')
        for pid, name, _, _ in PRIMITIVES:
            f.write(f'  "{pid}" [label="{name}"];\n')
        f.write('  "unattached" [label="(unattached)", style=dashed];\n')
        for (p, q), n in sorted(edges.items()):
            f.write(f'  "{p}" -> "{q}" [label="{n}"];\n')
        f.write('}\n')
    return edges


def gfx1250_coverage(db, mapping, gaps_rows):
    by_entry = {r['entry']: r for r in mapping}
    gap7, cand7, free7, open7 = collections.defaultdict(list), set(), set(), set()
    for g in gaps_rows:
        if g.get('entry') is None or g['mode'] != 7:
            continue
        if g['kind'] == 'nan-observed' and g['covered_by_nan_freedom']:
            free7.add(g['entry'])
        elif g['kind'] in ('libm-noncr', 'nan-observed'):
            gap7[g['entry']].append(g['gap'] + ('-observed' if g['kind'] == 'nan-observed' else ''))
        elif g['kind'] == 'nan-candidate':
            cand7.add(g['entry'])
            if not g['covered_by_nan_freedom']:
                open7.add(g['entry'])
    out = []
    for g in db.gfx:
        entries = g['rj_wave32_reachable']
        direct = {e for e in g['rj_direct'] if e in entries}
        rec = {'instruction': g['instruction'], 'upstream_commit': db.commit,
               'functional_group': g['functional_group'], 'family': g['family'],
               'class_static': g['class_static'], 'entries': entries,
               'entries_via_helpers_only': sorted(set(entries) - direct)}
        if g['class_static'] != 'rj-arith':
            rec['class_final'] = g['class_static']
            rec['reason'] = f'class_static {g["class_static"]} ({g["class_reason"]})'
        else:
            hd = sorted({(e, gid) for e in entries for gid in gap7.get(e, [])})
            support = {e: by_entry[e]['modes']['2']['support'] for e in entries}
            strict = [e for e in entries if support[e] == 'ok']
            dd = [e for e in entries if support[e] == 'data-dependent']
            if hd:
                rec['class_final'] = 'rj-arith/host-dependent'
                rec['reason'] = 'mode 7 gap rows: ' + ', '.join(f'{e} {gid}' for e, gid in hd)
            elif strict and not g['refuses_bit_exact_strict']:
                rec['class_final'] = 'rj-arith/exact'
                rec['reason'] = ('mode 2 ok for default controls and the VM accepts strict: '
                                 + ', '.join(strict))
            else:
                rec['class_final'] = 'rj-arith/compat-only'
                causes = []
                if g['refuses_bit_exact_strict']:
                    causes.append('VM refuses bit_exact_strict before rj-arith '
                                  '(M7 refuses_bit_exact_strict)')
                if dd:
                    causes.append('mode 2 data-dependent (some M8 input sets rejected) for '
                                  + ', '.join(dd))
                others = [e for e in entries if support[e] != 'ok' and e not in dd]
                if others:
                    causes.append('mode 2 rejected: ' + ', '.join(f'{e} {support[e]}' for e in others))
                if strict:
                    causes.append(', '.join(strict) + (' accepts' if len(strict) == 1 else ' accept')
                                  + ' mode 2')
                rec['reason'] = '; '.join(causes)
            free = sorted(e for e in entries if e in free7)
            if free:
                rec['reason'] += ('; mode 7 G4 observed rows covered by NaN freedom (SPEC 3): '
                                  + ', '.join(free))
        rec['flags'] = {
            'shared': any(not e.endswith('_gfx1250') for e in entries),
            'vm_partial': any(a != 'operand-decoding' for a in g['vm_partial_aspects']),
            'host_ieee_mode7': any(e in cand7 for e in entries),
            'host_ieee_mode7_open': any(e in open7 for e in entries)}
        rec['shared_entries'] = sorted(e for e in entries if not e.endswith('_gfx1250'))
        rec['vm_partial_aspects'] = g['vm_partial_aspects']
        rec['refuses_bit_exact_strict'] = g['refuses_bit_exact_strict']
        out.append(rec)
    return out


# ---------------------------------------------------------------- views
def write_csv(p, header, rows):
    with open(p, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def views(db, mapping, coverage, views_dir):
    write_csv(os.path.join(views_dir, 'public_api.csv'),
              ['entry', 'category', 'family', 'header', 'wave', 'arch_suffix', 'mnemonic', 'ret',
               'params', 'declared_at', 'defined_at', 'forward_kind', 'forward_target'],
              [[r['entry'], r['category'], r['family'], r['header'], r['wave'] or '',
                r['arch_suffix'] or '', r['mnemonic'], r['signature']['ret'],
                '; '.join(f'{t} {n} [{role}]' for t, n, role in db.ep[r['entry']]['params']),
                r['declared_at'], r['defined_at'], r['forwards_to']['kind'] or '',
                r['forwards_to']['name'] or ''] for r in mapping])
    header = (['entry', 'category', 'family', 'arch_suffix', 'wave', 'architectures',
               'gfx1250_instructions']
              + [f'support_{m}' for m in SEM_MODES] + [f'tier_{m}' for m in SEM_MODES]
              + [f'nan_freedom_{m}' for m in SEM_MODES]
              + ['compat_probe', 'compat_static', 'compat_consistent', 'static_closure',
                 'host_fp', 'libm_shipped', 'primitives', 'gaps', 'lean_mirror',
                 'lean_mirror_module', 'lean_status', 'exhaustive_candidate', 'exhaustive_bits',
                 'upstream_vectors'])
    rows = []
    for r in mapping:
        modes = r['modes']
        compat = modes['7'].get('compat', {})
        rows.append([r['entry'], r['category'], r['family'], r['arch_suffix'] or '', r['wave'] or '',
                     ' '.join(r['architectures']), ' '.join(r['gfx1250_instructions'])]
                    + [modes[str(m)]['support'] for m in SEM_MODES]
                    + [modes[str(m)].get('qualification', {}).get('tier', 'n/a') for m in SEM_MODES]
                    + [modes[str(m)].get('nan_freedom', 'n/a' if r['utility'] else 'none')
                       for m in SEM_MODES]
                    + [compat.get('probe', ''), compat.get('static', ''),
                       compat.get('consistent', ''), r['closure']['static_size'],
                       r['closure']['host_fp'], ' '.join(r['closure']['libm_shipped']),
                       ' '.join(r['primitives']['static']), ' '.join(r['gaps']),
                       r['lean'].get('mirror', ''), r['lean'].get('mirror_module', ''),
                       r['lean']['status'], r['verification']['exhaustive_candidate'],
                       r['verification']['exhaustive_bits'], r['verification']['upstream_vectors']])
    write_csv(os.path.join(views_dir, 'semantic_mapping.csv'), header, rows)
    write_csv(os.path.join(views_dir, 'gfx1250_instruction_mapping.csv'),
              ['instruction', 'functional_group', 'family', 'class_static', 'class_final',
               'shared', 'vm_partial', 'host_ieee_mode7', 'host_ieee_mode7_open',
               'vm_partial_aspects', 'entries', 'reason'],
              [[c['instruction'], c['functional_group'] or '', c['family'] or '',
                c['class_static'], c['class_final'], c['flags']['shared'], c['flags']['vm_partial'],
                c['flags']['host_ieee_mode7'], c['flags']['host_ieee_mode7_open'],
                ' '.join(c['vm_partial_aspects']), ' '.join(c['entries']), c['reason']]
               for c in coverage])
    rows = []
    for method, items in sorted(db.disc.items()):
        for d in items:
            rows.append([d.get('method', method), d.get('subject', d.get('entry')), d['issue'],
                         d.get('explanation') or ''])
    write_csv(os.path.join(views_dir, 'discrepancies.csv'),
              ['method', 'subject', 'issue', 'explanation'], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=path('inventory', 'db'))
    ap.add_argument('--manifest', default=path('inventory', 'upstream_vectors.manifest.json'))
    args = ap.parse_args()
    rj = os.environ['RJ']
    db = Db(args.db, args.manifest)
    text = TextIndex(rj, db.entries)
    fn_prim = attach_primitives(db.functions)
    gaps_path = os.path.join(args.db, 'gaps.jsonl')
    nan, nan_line = nan_observed(db)
    freedom = nan_freedoms(db, text, SourceIndex(rj, db.functions))
    gaps_rows = build_gaps(db, nan, nan_line, path('docs', 'SPEC.md'), freedom)
    mapping = build(db, text, gaps_rows, fn_prim, freedom)
    prims = build_primitives(db, mapping, fn_prim)
    coverage = gfx1250_coverage(db, mapping, gaps_rows)
    views_dir = os.path.join(os.path.dirname(args.db), 'views')
    os.makedirs(views_dir, exist_ok=True)
    edges = primitive_graph(db, fn_prim, os.path.join(views_dir, 'primitive_graph.dot'))
    for r in mapping:
        r.pop('_prims_by_mode', None)
    dump_jsonl(os.path.join(args.db, 'semantic_mapping.jsonl'), mapping)
    dump_jsonl(os.path.join(args.db, 'primitives.jsonl'), prims)
    dump_jsonl(gaps_path, gaps_rows)
    dump_jsonl(os.path.join(args.db, 'gfx1250_coverage.jsonl'), coverage)
    views(db, mapping, coverage, views_dir)
    tiers = collections.Counter((m, r['modes'][str(m)]['qualification']['tier'])
                                for r in mapping if not r['utility'] for m in SEM_MODES)
    print(f'semantic_mapping: {len(mapping)} entries')
    for m in SEM_MODES:
        print(f'  mode {m} tiers: ' + ', '.join(f'{t} {tiers[(m, t)]}' for t in TIERS if tiers[(m, t)]))
    print('primitives: ' + ', '.join(f'{p["id"]} {p["function_count"]}' for p in prims)
          + f'; unattached {sum(1 for p in fn_prim if p is None)}; graph edges {len(edges)}')
    print('gaps: ' + ', '.join(f'{k} {v}' for k, v in sorted(collections.Counter(
        (g['gap'] or g['kind'], g['kind']) for g in gaps_rows).items(), key=lambda kv: str(kv[0]))))
    for m in SEM_MODES:
        fr = collections.Counter(r['modes'][str(m)].get('nan_freedom', 'none')
                                 for r in mapping if not r['utility'])
        print(f'  mode {m} nan_freedom: ' + ', '.join(f'{f} {fr[f]}' for f in NAN_FREEDOM if fr[f]))
    lay = collections.Counter(o['nan_layout']['format'] for r in mapping
                              for o in r['operands']['outputs'])
    print('nan_layout: ' + ', '.join(f'{f} {lay[f]}' for f in NAN_FORMATS if lay[f]))
    g4 = collections.Counter((g['mode'], g['kind'], g['covered_by_nan_freedom']) for g in gaps_rows
                             if g.get('gap') == 'G4' and g.get('entry'))
    print('G4 covered/open by mode: ' + ', '.join(
        f'{m} {k.split("-")[1]} {g4[(m, k, True)]}/{g4[(m, k, False)]}'
        for m in SEM_MODES for k in ('nan-observed', 'nan-candidate') if g4[(m, k, True)] + g4[(m, k, False)]))
    ver = collections.Counter((g['mode'], g['oracle_verified']) for g in gaps_rows
                              if 'oracle_verified' in g)
    print('G4 oracle-verified/unverified by mode (inventory/g4_verification.json): ' + (', '.join(
        f'{m} {ver[(m, True)]}/{ver[(m, False)]}' for m in SEM_MODES
        if ver[(m, True)] + ver[(m, False)]) or 'none'))
    print('gfx1250 class_final: ' + ', '.join(
        f'{k} {v}' for k, v in collections.Counter(c['class_final'] for c in coverage).most_common()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
