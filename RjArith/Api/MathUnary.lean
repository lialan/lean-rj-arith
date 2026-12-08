-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Math.HalfUnary

/-!
# FP32 and FP16 unary math mirrors

Entry-point mirrors of `src/math/unary.cpp` and `src/math/half_unary.cpp` (declared in
`rj_arith_math.h`): TRUNC, CEIL, RNDNE, FLOOR, SQRT, RCP, RSQ, EXP, LOG, FRACT and FREXP_MANT on
FP32 and FP16, for gfx11 (unsuffixed `trapsts` forms), gfx12, gfx942, gfx908 and gfx950, Wave32
and Wave64. The kernels are `RjArith.Amdgpu.Math.unaryEntry` and `halfUnaryEntry` (and their
Wave64 forms).

Every mirror returns `d` (binary32, or the binary16 half `ALU_HIGH_D` selects) and its status word,
ORed with the call's causes (only FP32 SQRT reports, in FP-status semantics). NaN freedom follows
docs/SPEC.md §3 and the inventory's `nan_freedom` per entry and mode (`unaryMirror`): mode 0 is
loose for every entry; mode 1 and mode 7 are NaN-free where the inventory says so, gfx950 mode 1
per call (when the same call in strict semantics is rejected); every other mode is bit-exact
(`UnaryFreedom.nanFreeCall`). For 16-bit formats only the written half is free.

The gfx908 FP16 RCP, RSQ, SQRT, EXP and LOG entries (Wave32 and Wave64) are bit-exact in mode 1,
overriding the inventory's `unknown` (`MODE1_EXACT` in `tools/gen/math_unary_mirrors.py`):
`prepare_older_half_trans_flags` rejects both strict modes before any output access
(half_unary.cpp:407-412) and resolves only mode 7 (to strict), so mode 1 reaches `run` as
BEST_EFFORT, where `is_exact` holds (common/validation.h:58-62) and the call takes `unary_exact`
(half_unary.cpp:345) rather than the loose SIMD path the comment at half_unary.cpp:413 mentions.
Mode 1 thus runs the closure of mode 7, whose freedom is already `none`; a probe of all 65,536
inputs under 8 control sets per entry (FP flags, OMOD/CLAMP, NEG/ABS/HIGH_D) found mode 1 and
mode 7 equal bit for bit.

Gaps: loose FP32 and FP16 EXP/LOG (mode 0 of the gfx11, gfx12 and gfx908 forms) call glibc
`exp2f`/`log2f` and give `notTranslated` (G3); the exact FP16 EXP/LOG use correctly rounded
`exp2`/`log2` (G2, `RjArith.Amdgpu.Math.CorrectExp2Log2`).
-/
namespace RjArith.Amdgpu.Math
open RjArith

/-- NaN freedom of a semantics mode (docs/SPEC.md §3): bit-exact, NaN-free, or NaN-free when the
same call in strict semantics is rejected (`per-call`). -/
inductive ModeFreedom where
  | exact
  | loose
  | perCall
  deriving DecidableEq, Repr

/-- The inventory's NaN freedom of modes 1 and 7 of an entry (mode 0 is always loose).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
structure UnaryFreedom where
  mode1 : ModeFreedom
  mode7 : ModeFreedom
  deriving DecidableEq, Repr

/-- The flags of the same call in strict semantics.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ e74d2436 -/
def unaryStrictFlags (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- Whether a call with `flags` is NaN-free under `rule`: loose semantics always; best effort per
`rule.mode1` (`perCall`: when `strictRejects ()`, that is, the same call in strict semantics is
rejected); Compatibility per `rule.mode7`; every other mode is bit-exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def UnaryFreedom.nanFreeCall (rule : UnaryFreedom) (flags : BitVec 64)
    (strictRejects : Unit → Bool) : Bool :=
  let semantics := flags &&& semanticsMask
  if semantics == semLoose then true
  else if semantics == semBestEffort then
    match rule.mode1 with
    | .loose => true
    | .perCall => strictRejects ()
    | .exact => false
  else if semantics == semCompatibility then rule.mode7 == .loose
  else false

/-- A unary math mirror: read the status word, the controls, EXEC, `d` and `a`, run the kernel
`run flags inst exec d a`, and return `d` (elements of `fmt`; for 16-bit formats only the half
`ALU_HIGH_D` selects is written) with the written lanes (16-bit: the written half) free on
NaN-free calls (`UnaryFreedom.nanFreeCall`: mode 0; modes 1 and 7 per `rule`), and the status
word ORed with the call's causes.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:140-191 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def unaryMirror {n : Nat} (fmt : ElemFormat) (status : String) (rule : UnaryFreedom)
    (run : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n →
      Except RjError (MathResult n)) : Mirror := fun f => do
  let old ← f.word status 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let r ← run f.flags inst exec d a
  let nanFree := rule.nanFreeCall f.flags fun _ =>
    match run (unaryStrictFlags f.flags) inst exec d a with
    | .error _ => true
    | .ok _ => false
  let half := fmt.width == 16
  let element : Nat := if half && inst &&& aluHighD != 0 then 1 else 0
  let free : Freedom n :=
    if nanFree then Freedom.written r.written fun e => !half || e == element
    else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d], free }
  return ⟨n, [.vgprs out, .status status (old ||| r.causes)]⟩

end RjArith.Amdgpu.Math

namespace RjArith.Api
open RjArith RjArith.Amdgpu
open RjArith.Amdgpu.Math (unaryMirror)


/-- `V_TRUNC_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:460-471 @ e74d2436 -/
def rj_arith_v_trunc_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .trunc flags inst exec d a

/-- `V_TRUNC_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:474-486 @ e74d2436 -/
def rj_arith_v_trunc_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:489-500 @ e74d2436 -/
def rj_arith_v_ceil_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .ceil flags inst exec d a

/-- `V_CEIL_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:503-515 @ e74d2436 -/
def rj_arith_v_ceil_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .ceil flags inst exec d a

/-- `V_RNDNE_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:518-529 @ e74d2436 -/
def rj_arith_v_rndne_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .rndne flags inst exec d a

/-- `V_RNDNE_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:532-544 @ e74d2436 -/
def rj_arith_v_rndne_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .rndne flags inst exec d a

/-- `V_FLOOR_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:547-558 @ e74d2436 -/
def rj_arith_v_floor_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .floor flags inst exec d a

/-- `V_FLOOR_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:561-573 @ e74d2436 -/
def rj_arith_v_floor_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .floor flags inst exec d a

/-- `V_SQRT_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:576-585 @ e74d2436 -/
def rj_arith_v_sqrt_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .sqrt flags inst exec d a

/-- `V_SQRT_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:588-598 @ e74d2436 -/
def rj_arith_v_sqrt_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .sqrt flags inst exec d a

/-- `V_RCP_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:601-612 @ e74d2436 -/
def rj_arith_v_rcp_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .rcp flags inst exec d a

/-- `V_RCP_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:615-627 @ e74d2436 -/
def rj_arith_v_rcp_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .rcp flags inst exec d a

/-- `V_RSQ_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:630-641 @ e74d2436 -/
def rj_arith_v_rsq_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .rsq flags inst exec d a

/-- `V_RSQ_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:644-656 @ e74d2436 -/
def rj_arith_v_rsq_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .rsq flags inst exec d a

/-- `V_EXP_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .exp`; loose EXP is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:659-670 @ e74d2436 -/
def rj_arith_v_exp_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .exp flags inst exec d a

/-- `V_EXP_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .exp`; loose EXP is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:673-685 @ e74d2436 -/
def rj_arith_v_exp_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .exp flags inst exec d a

/-- `V_LOG_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .log`; loose LOG is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:688-699 @ e74d2436 -/
def rj_arith_v_log_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .log flags inst exec d a

/-- `V_LOG_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .log`; loose LOG is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:702-714 @ e74d2436 -/
def rj_arith_v_log_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .log flags inst exec d a

/-- `V_FRACT_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:717-729 @ e74d2436 -/
def rj_arith_v_fract_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .fract flags inst exec d a

/-- `V_FRACT_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:732-744 @ e74d2436 -/
def rj_arith_v_fract_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .fract flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx11, Wave32: `unaryEntry (.rdna true) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:747-758 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w32 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna true) .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx12, Wave32: `unaryEntry (.rdna false) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:761-772 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w32_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry (.rdna false) .frexpMant flags inst exec d a

/-- `V_TRUNC_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:775-787 @ e74d2436 -/
def rj_arith_v_trunc_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .trunc flags inst exec d a

/-- `V_TRUNC_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:790-802 @ e74d2436 -/
def rj_arith_v_trunc_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:805-817 @ e74d2436 -/
def rj_arith_v_ceil_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .ceil flags inst exec d a

/-- `V_CEIL_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:820-832 @ e74d2436 -/
def rj_arith_v_ceil_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .ceil flags inst exec d a

/-- `V_RNDNE_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:835-847 @ e74d2436 -/
def rj_arith_v_rndne_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .rndne flags inst exec d a

/-- `V_RNDNE_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:850-862 @ e74d2436 -/
def rj_arith_v_rndne_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .rndne flags inst exec d a

/-- `V_FLOOR_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:865-877 @ e74d2436 -/
def rj_arith_v_floor_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .floor flags inst exec d a

/-- `V_FLOOR_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:880-892 @ e74d2436 -/
def rj_arith_v_floor_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .floor flags inst exec d a

/-- `V_SQRT_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:895-904 @ e74d2436 -/
def rj_arith_v_sqrt_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .sqrt flags inst exec d a

/-- `V_SQRT_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:907-917 @ e74d2436 -/
def rj_arith_v_sqrt_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .sqrt flags inst exec d a

/-- `V_RCP_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:920-931 @ e74d2436 -/
def rj_arith_v_rcp_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .rcp flags inst exec d a

/-- `V_RCP_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:934-946 @ e74d2436 -/
def rj_arith_v_rcp_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .rcp flags inst exec d a

/-- `V_RSQ_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:949-960 @ e74d2436 -/
def rj_arith_v_rsq_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .rsq flags inst exec d a

/-- `V_RSQ_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:963-975 @ e74d2436 -/
def rj_arith_v_rsq_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .rsq flags inst exec d a

/-- `V_EXP_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .exp`; loose EXP is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:978-989 @ e74d2436 -/
def rj_arith_v_exp_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .exp flags inst exec d a

/-- `V_EXP_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .exp`; loose EXP is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:992-1004 @ e74d2436 -/
def rj_arith_v_exp_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .exp flags inst exec d a

/-- `V_LOG_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .log`; loose LOG is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1007-1018 @ e74d2436 -/
def rj_arith_v_log_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .log flags inst exec d a

/-- `V_LOG_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .log`; loose LOG is gap G3.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1021-1033 @ e74d2436 -/
def rj_arith_v_log_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .log flags inst exec d a

/-- `V_FRACT_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1036-1048 @ e74d2436 -/
def rj_arith_v_fract_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .fract flags inst exec d a

/-- `V_FRACT_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1051-1063 @ e74d2436 -/
def rj_arith_v_fract_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .fract flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx11, Wave64: `unaryEntryWave64 (.rdna true) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1066-1077 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w64 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna true) .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx12, Wave64: `unaryEntryWave64 (.rdna false) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1080-1092 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w64_gfx12 : Mirror :=
  unaryMirror .f32 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 (.rdna false) .frexpMant flags inst exec d a

/-- `V_TRUNC_F32`, gfx942, Wave32: `unaryEntry .gfx942 .trunc`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1095-1111 @ e74d2436 -/
def rj_arith_v_trunc_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .trunc flags inst exec d a

/-- `V_TRUNC_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .trunc`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1114-1130 @ e74d2436 -/
def rj_arith_v_trunc_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx942, Wave32: `unaryEntry .gfx942 .ceil`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1133-1149 @ e74d2436 -/
def rj_arith_v_ceil_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .ceil flags inst exec d a

/-- `V_CEIL_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .ceil`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1152-1168 @ e74d2436 -/
def rj_arith_v_ceil_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .ceil flags inst exec d a

/-- `V_FLOOR_F32`, gfx942, Wave32: `unaryEntry .gfx942 .floor`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1171-1187 @ e74d2436 -/
def rj_arith_v_floor_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .floor flags inst exec d a

/-- `V_FLOOR_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .floor`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1190-1206 @ e74d2436 -/
def rj_arith_v_floor_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .floor flags inst exec d a

/-- `V_RNDNE_F32`, gfx942, Wave32: `unaryEntry .gfx942 .rndne`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1209-1225 @ e74d2436 -/
def rj_arith_v_rndne_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .rndne flags inst exec d a

/-- `V_RNDNE_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .rndne`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1228-1244 @ e74d2436 -/
def rj_arith_v_rndne_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .rndne flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx942, Wave32: `unaryEntry .gfx942 .frexpMant`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1247-1263 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .frexpMant`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1266-1282 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .frexpMant flags inst exec d a

/-- `V_FRACT_F32`, gfx942, Wave32: `unaryEntry .gfx942 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1285-1297 @ e74d2436 -/
def rj_arith_v_fract_f32_w32_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx942 .fract flags inst exec d a

/-- `V_FRACT_F32`, gfx942, Wave64: `unaryEntryWave64 .gfx942 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1300-1312 @ e74d2436 -/
def rj_arith_v_fract_f32_w64_gfx942 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx942 .fract flags inst exec d a

/-- `V_TRUNC_F32`, gfx908, Wave32: `unaryEntry .gfx908 .trunc`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1315-1326 @ e74d2436 -/
def rj_arith_v_trunc_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx908, Wave32: `unaryEntry .gfx908 .ceil`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1329-1340 @ e74d2436 -/
def rj_arith_v_ceil_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .ceil flags inst exec d a

/-- `V_RNDNE_F32`, gfx908, Wave32: `unaryEntry .gfx908 .rndne`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1343-1354 @ e74d2436 -/
def rj_arith_v_rndne_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .rndne flags inst exec d a

/-- `V_FLOOR_F32`, gfx908, Wave32: `unaryEntry .gfx908 .floor`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1357-1368 @ e74d2436 -/
def rj_arith_v_floor_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .floor flags inst exec d a

/-- `V_TRUNC_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .trunc`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1371-1382 @ e74d2436 -/
def rj_arith_v_trunc_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .ceil`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1385-1396 @ e74d2436 -/
def rj_arith_v_ceil_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .ceil flags inst exec d a

/-- `V_RNDNE_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .rndne`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1399-1410 @ e74d2436 -/
def rj_arith_v_rndne_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .rndne flags inst exec d a

/-- `V_FLOOR_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .floor`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1413-1424 @ e74d2436 -/
def rj_arith_v_floor_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "state" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .floor flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx908, Wave32: `unaryEntry .gfx908 .frexpMant`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1427-1440 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .frexpMant`; mode 1 is NaN-free,
mode 7 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1443-1456 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .frexpMant flags inst exec d a

/-- `V_FRACT_F32`, gfx908, Wave32: `unaryEntry .gfx908 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1459-1472 @ e74d2436 -/
def rj_arith_v_fract_f32_w32_gfx908 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx908 .fract flags inst exec d a

/-- `V_FRACT_F32`, gfx908, Wave64: `unaryEntryWave64 .gfx908 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1475-1488 @ e74d2436 -/
def rj_arith_v_fract_f32_w64_gfx908 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx908 .fract flags inst exec d a

/-- `V_TRUNC_F32`, gfx950, Wave32: `unaryEntry .gfx950 .trunc`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1490-1495 @ e74d2436 -/
def rj_arith_v_trunc_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .trunc flags inst exec d a

/-- `V_TRUNC_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .trunc`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1497-1502 @ e74d2436 -/
def rj_arith_v_trunc_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .trunc flags inst exec d a

/-- `V_CEIL_F32`, gfx950, Wave32: `unaryEntry .gfx950 .ceil`; mode 1 is NaN-free when strict rejects
the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1504-1509 @ e74d2436 -/
def rj_arith_v_ceil_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .ceil flags inst exec d a

/-- `V_CEIL_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .ceil`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1511-1516 @ e74d2436 -/
def rj_arith_v_ceil_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .ceil flags inst exec d a

/-- `V_FLOOR_F32`, gfx950, Wave32: `unaryEntry .gfx950 .floor`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1518-1523 @ e74d2436 -/
def rj_arith_v_floor_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .floor flags inst exec d a

/-- `V_FLOOR_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .floor`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1525-1530 @ e74d2436 -/
def rj_arith_v_floor_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .floor flags inst exec d a

/-- `V_RNDNE_F32`, gfx950, Wave32: `unaryEntry .gfx950 .rndne`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1532-1537 @ e74d2436 -/
def rj_arith_v_rndne_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .rndne flags inst exec d a

/-- `V_RNDNE_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .rndne`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1539-1544 @ e74d2436 -/
def rj_arith_v_rndne_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .rndne flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx950, Wave32: `unaryEntry .gfx950 .frexpMant`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1546-1551 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .frexpMant`; mode 1 is NaN-free
when strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1553-1558 @ e74d2436 -/
def rj_arith_v_frexp_mant_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .frexpMant flags inst exec d a

/-- `V_FRACT_F32`, gfx950, Wave32: `unaryEntry .gfx950 .fract`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1560-1565 @ e74d2436 -/
def rj_arith_v_fract_f32_w32_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntry .gfx950 .fract flags inst exec d a

/-- `V_FRACT_F32`, gfx950, Wave64: `unaryEntryWave64 .gfx950 .fract`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:1567-1572 @ e74d2436 -/
def rj_arith_v_fract_f32_w64_gfx950 : Mirror :=
  unaryMirror .f32 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.unaryEntryWave64 .gfx950 .fract flags inst exec d a

/-- `V_TRUNC_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:464-472 @ e74d2436 -/
def rj_arith_v_trunc_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .trunc flags inst exec d a

/-- `V_TRUNC_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:477-486 @ e74d2436 -/
def rj_arith_v_trunc_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:491-499 @ e74d2436 -/
def rj_arith_v_ceil_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .ceil flags inst exec d a

/-- `V_CEIL_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:504-513 @ e74d2436 -/
def rj_arith_v_ceil_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .ceil flags inst exec d a

/-- `V_RNDNE_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:518-526 @ e74d2436 -/
def rj_arith_v_rndne_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .rndne flags inst exec d a

/-- `V_RNDNE_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:531-540 @ e74d2436 -/
def rj_arith_v_rndne_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .rndne flags inst exec d a

/-- `V_FLOOR_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:545-553 @ e74d2436 -/
def rj_arith_v_floor_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .floor flags inst exec d a

/-- `V_FLOOR_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:558-567 @ e74d2436 -/
def rj_arith_v_floor_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .floor flags inst exec d a

/-- `V_SQRT_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:572-580 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .sqrt flags inst exec d a

/-- `V_SQRT_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:585-594 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .sqrt flags inst exec d a

/-- `V_RCP_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:599-606 @ e74d2436 -/
def rj_arith_v_rcp_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .rcp flags inst exec d a

/-- `V_RCP_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:611-620 @ e74d2436 -/
def rj_arith_v_rcp_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .rcp flags inst exec d a

/-- `V_RSQ_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:625-632 @ e74d2436 -/
def rj_arith_v_rsq_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .rsq flags inst exec d a

/-- `V_RSQ_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:637-646 @ e74d2436 -/
def rj_arith_v_rsq_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .rsq flags inst exec d a

/-- `V_EXP_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .exp`; loose EXP is gap G3, exact
modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:651-660 @ e74d2436 -/
def rj_arith_v_exp_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .exp flags inst exec d a

/-- `V_LOG_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .log`; loose LOG is gap G3, exact
modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:665-674 @ e74d2436 -/
def rj_arith_v_log_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .log flags inst exec d a

/-- `V_FRACT_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:679-687 @ e74d2436 -/
def rj_arith_v_fract_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .fract flags inst exec d a

/-- `V_FRACT_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:692-701 @ e74d2436 -/
def rj_arith_v_fract_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .fract flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:706-714 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx12, Wave32: `halfUnaryEntry (.rdna false) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:719-728 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w32_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna false) .frexpMant flags inst exec d a

/-- `V_TRUNC_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:733-741 @ e74d2436 -/
def rj_arith_v_trunc_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .trunc flags inst exec d a

/-- `V_TRUNC_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .trunc`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:746-755 @ e74d2436 -/
def rj_arith_v_trunc_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:760-768 @ e74d2436 -/
def rj_arith_v_ceil_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .ceil flags inst exec d a

/-- `V_CEIL_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .ceil`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:773-782 @ e74d2436 -/
def rj_arith_v_ceil_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .ceil flags inst exec d a

/-- `V_RNDNE_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:787-795 @ e74d2436 -/
def rj_arith_v_rndne_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .rndne flags inst exec d a

/-- `V_RNDNE_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .rndne`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:800-809 @ e74d2436 -/
def rj_arith_v_rndne_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .rndne flags inst exec d a

/-- `V_FLOOR_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:814-822 @ e74d2436 -/
def rj_arith_v_floor_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .floor flags inst exec d a

/-- `V_FLOOR_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .floor`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:827-836 @ e74d2436 -/
def rj_arith_v_floor_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .floor flags inst exec d a

/-- `V_SQRT_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:841-849 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .sqrt flags inst exec d a

/-- `V_SQRT_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .sqrt`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:854-863 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .sqrt flags inst exec d a

/-- `V_RCP_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:868-876 @ e74d2436 -/
def rj_arith_v_rcp_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .rcp flags inst exec d a

/-- `V_RCP_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .rcp`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:881-890 @ e74d2436 -/
def rj_arith_v_rcp_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .rcp flags inst exec d a

/-- `V_RSQ_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:895-903 @ e74d2436 -/
def rj_arith_v_rsq_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .rsq flags inst exec d a

/-- `V_RSQ_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .rsq`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:908-917 @ e74d2436 -/
def rj_arith_v_rsq_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .rsq flags inst exec d a

/-- `V_EXP_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .exp`; loose EXP is gap G3,
exact modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:922-931 @ e74d2436 -/
def rj_arith_v_exp_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .exp flags inst exec d a

/-- `V_LOG_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .log`; loose LOG is gap G3,
exact modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:936-945 @ e74d2436 -/
def rj_arith_v_log_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .log flags inst exec d a

/-- `V_FRACT_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:950-958 @ e74d2436 -/
def rj_arith_v_fract_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .fract flags inst exec d a

/-- `V_FRACT_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .fract`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:963-972 @ e74d2436 -/
def rj_arith_v_fract_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .fract flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:977-985 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx12, Wave64: `halfUnaryEntryWave64 (.rdna false) .frexpMant`.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:990-999 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w64_gfx12 : Mirror :=
  unaryMirror .f16 "excp_flag_user" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna false) .frexpMant flags inst exec d a

/-- `V_EXP_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .exp`; loose EXP is gap G3, exact modes
use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1004-1011 @ e74d2436 -/
def rj_arith_v_exp_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .exp flags inst exec d a

/-- `V_LOG_F16`, gfx11, Wave32: `halfUnaryEntry (.rdna true) .log`; loose LOG is gap G3, exact modes
use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1016-1023 @ e74d2436 -/
def rj_arith_v_log_f16_w32 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry (.rdna true) .log flags inst exec d a

/-- `V_EXP_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .exp`; loose EXP is gap G3, exact
modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1028-1036 @ e74d2436 -/
def rj_arith_v_exp_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .exp flags inst exec d a

/-- `V_LOG_F16`, gfx11, Wave64: `halfUnaryEntryWave64 (.rdna true) .log`; loose LOG is gap G3, exact
modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1041-1049 @ e74d2436 -/
def rj_arith_v_log_f16_w64 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 (.rdna true) .log flags inst exec d a

/-- `V_TRUNC_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .trunc`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1052-1068 @ e74d2436 -/
def rj_arith_v_trunc_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .trunc flags inst exec d a

/-- `V_TRUNC_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .trunc`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1071-1087 @ e74d2436 -/
def rj_arith_v_trunc_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .ceil`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1090-1106 @ e74d2436 -/
def rj_arith_v_ceil_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .ceil flags inst exec d a

/-- `V_CEIL_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .ceil`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1109-1125 @ e74d2436 -/
def rj_arith_v_ceil_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .ceil flags inst exec d a

/-- `V_FLOOR_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .floor`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1128-1144 @ e74d2436 -/
def rj_arith_v_floor_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .floor flags inst exec d a

/-- `V_FLOOR_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .floor`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1147-1163 @ e74d2436 -/
def rj_arith_v_floor_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .floor flags inst exec d a

/-- `V_RNDNE_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .rndne`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1166-1182 @ e74d2436 -/
def rj_arith_v_rndne_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .rndne flags inst exec d a

/-- `V_RNDNE_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .rndne`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1185-1201 @ e74d2436 -/
def rj_arith_v_rndne_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .rndne flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .frexpMant`; mode 1 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1204-1220 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .frexpMant`; mode 1 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1223-1239 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .frexpMant flags inst exec d a

/-- `V_FRACT_F16`, gfx942, Wave32: `halfUnaryEntry .gfx942 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1242-1255 @ e74d2436 -/
def rj_arith_v_fract_f16_w32_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx942 .fract flags inst exec d a

/-- `V_FRACT_F16`, gfx942, Wave64: `halfUnaryEntryWave64 .gfx942 .fract`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1258-1271 @ e74d2436 -/
def rj_arith_v_fract_f16_w64_gfx942 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx942 .fract flags inst exec d a

/-- `V_TRUNC_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .trunc`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1274-1283 @ e74d2436 -/
def rj_arith_v_trunc_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .ceil`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1286-1295 @ e74d2436 -/
def rj_arith_v_ceil_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .ceil flags inst exec d a

/-- `V_RNDNE_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .rndne`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1298-1307 @ e74d2436 -/
def rj_arith_v_rndne_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .rndne flags inst exec d a

/-- `V_FLOOR_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .floor`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1310-1319 @ e74d2436 -/
def rj_arith_v_floor_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .floor flags inst exec d a

/-- `V_TRUNC_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .trunc`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1322-1331 @ e74d2436 -/
def rj_arith_v_trunc_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .ceil`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1334-1343 @ e74d2436 -/
def rj_arith_v_ceil_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .ceil flags inst exec d a

/-- `V_RNDNE_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .rndne`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1346-1355 @ e74d2436 -/
def rj_arith_v_rndne_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .rndne flags inst exec d a

/-- `V_FLOOR_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .floor`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1358-1367 @ e74d2436 -/
def rj_arith_v_floor_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .floor flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .frexpMant`; mode 1 is NaN-free,
mode 7 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1370-1379 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .frexpMant`; mode 1 is
NaN-free, mode 7 is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1382-1391 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .frexpMant flags inst exec d a

/-- `V_RCP_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908Trans .rcp`; mode 1 is bit-exact (override
of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1394-1403 @ e74d2436 -/
def rj_arith_v_rcp_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908Trans .rcp flags inst exec d a

/-- `V_RCP_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908Trans .rcp`; mode 1 is bit-exact
(override of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1406-1416 @ e74d2436 -/
def rj_arith_v_rcp_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908Trans .rcp flags inst exec d a

/-- `V_RSQ_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908Trans .rsq`; mode 1 is bit-exact (override
of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1419-1428 @ e74d2436 -/
def rj_arith_v_rsq_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908Trans .rsq flags inst exec d a

/-- `V_RSQ_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908Trans .rsq`; mode 1 is bit-exact
(override of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1431-1441 @ e74d2436 -/
def rj_arith_v_rsq_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908Trans .rsq flags inst exec d a

/-- `V_SQRT_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908Trans .sqrt`; mode 1 is bit-exact (override
of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1444-1454 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908Trans .sqrt flags inst exec d a

/-- `V_SQRT_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908Trans .sqrt`; mode 1 is bit-exact
(override of the inventory's `unknown`, see the module doc).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1457-1468 @ e74d2436 -/
def rj_arith_v_sqrt_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908Trans .sqrt flags inst exec d a

/-- `V_EXP_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908Trans .exp`; mode 1 is bit-exact (override
of the inventory's `unknown`, see the module doc), loose EXP is gap G3, exact modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1471-1480 @ e74d2436 -/
def rj_arith_v_exp_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908Trans .exp flags inst exec d a

/-- `V_EXP_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908Trans .exp`; mode 1 is bit-exact
(override of the inventory's `unknown`, see the module doc), loose EXP is gap G3, exact modes use
G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1483-1493 @ e74d2436 -/
def rj_arith_v_exp_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908Trans .exp flags inst exec d a

/-- `V_LOG_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908Trans .log`; mode 1 is bit-exact (override
of the inventory's `unknown`, see the module doc), loose LOG is gap G3, exact modes use G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1496-1505 @ e74d2436 -/
def rj_arith_v_log_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908Trans .log flags inst exec d a

/-- `V_LOG_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908Trans .log`; mode 1 is bit-exact
(override of the inventory's `unknown`, see the module doc), loose LOG is gap G3, exact modes use
G2.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1508-1518 @ e74d2436 -/
def rj_arith_v_log_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.exact, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908Trans .log flags inst exec d a

/-- `V_FRACT_F16`, gfx908, Wave32: `halfUnaryEntry .gfx908 .fract`; mode 1 is NaN-free, mode 7 is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1521-1530 @ e74d2436 -/
def rj_arith_v_fract_f16_w32_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx908 .fract flags inst exec d a

/-- `V_FRACT_F16`, gfx908, Wave64: `halfUnaryEntryWave64 .gfx908 .fract`; mode 1 is NaN-free, mode 7
is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1533-1542 @ e74d2436 -/
def rj_arith_v_fract_f16_w64_gfx908 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.loose, .loose⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx908 .fract flags inst exec d a

/-- `V_TRUNC_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .trunc`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1544-1549 @ e74d2436 -/
def rj_arith_v_trunc_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .trunc flags inst exec d a

/-- `V_TRUNC_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .trunc`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1551-1556 @ e74d2436 -/
def rj_arith_v_trunc_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .trunc flags inst exec d a

/-- `V_CEIL_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .ceil`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1558-1563 @ e74d2436 -/
def rj_arith_v_ceil_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .ceil flags inst exec d a

/-- `V_CEIL_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .ceil`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1565-1570 @ e74d2436 -/
def rj_arith_v_ceil_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .ceil flags inst exec d a

/-- `V_FLOOR_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .floor`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1572-1577 @ e74d2436 -/
def rj_arith_v_floor_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .floor flags inst exec d a

/-- `V_FLOOR_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .floor`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1579-1584 @ e74d2436 -/
def rj_arith_v_floor_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .floor flags inst exec d a

/-- `V_RNDNE_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .rndne`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1586-1591 @ e74d2436 -/
def rj_arith_v_rndne_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .rndne flags inst exec d a

/-- `V_RNDNE_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .rndne`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1593-1598 @ e74d2436 -/
def rj_arith_v_rndne_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .rndne flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .frexpMant`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1600-1605 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .frexpMant flags inst exec d a

/-- `V_FREXP_MANT_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .frexpMant`; mode 1 is
NaN-free when strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1607-1612 @ e74d2436 -/
def rj_arith_v_frexp_mant_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .frexpMant flags inst exec d a

/-- `V_FRACT_F16`, gfx950, Wave32: `halfUnaryEntry .gfx950 .fract`; mode 1 is NaN-free when strict
rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1614-1619 @ e74d2436 -/
def rj_arith_v_fract_f16_w32_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntry .gfx950 .fract flags inst exec d a

/-- `V_FRACT_F16`, gfx950, Wave64: `halfUnaryEntryWave64 .gfx950 .fract`; mode 1 is NaN-free when
strict rejects the call.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:1621-1626 @ e74d2436 -/
def rj_arith_v_fract_f16_w64_gfx950 : Mirror :=
  unaryMirror .f16 "trapsts" ⟨.perCall, .exact⟩ fun flags inst exec d a =>
    Math.halfUnaryEntryWave64 .gfx950 .fract flags inst exec d a

namespace MathUnary

/-- The FP32 and FP16 unary math registry: every `src/math/unary.cpp` and
`src/math/half_unary.cpp` entry point, in source order.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary.cpp:460-1572 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary.cpp:464-1626 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_trunc_f32_w32,
    rj_arith_v_trunc_f32_w32_gfx12,
    rj_arith_v_ceil_f32_w32,
    rj_arith_v_ceil_f32_w32_gfx12,
    rj_arith_v_rndne_f32_w32,
    rj_arith_v_rndne_f32_w32_gfx12,
    rj_arith_v_floor_f32_w32,
    rj_arith_v_floor_f32_w32_gfx12,
    rj_arith_v_sqrt_f32_w32,
    rj_arith_v_sqrt_f32_w32_gfx12,
    rj_arith_v_rcp_f32_w32,
    rj_arith_v_rcp_f32_w32_gfx12,
    rj_arith_v_rsq_f32_w32,
    rj_arith_v_rsq_f32_w32_gfx12,
    rj_arith_v_exp_f32_w32,
    rj_arith_v_exp_f32_w32_gfx12,
    rj_arith_v_log_f32_w32,
    rj_arith_v_log_f32_w32_gfx12,
    rj_arith_v_fract_f32_w32,
    rj_arith_v_fract_f32_w32_gfx12,
    rj_arith_v_frexp_mant_f32_w32,
    rj_arith_v_frexp_mant_f32_w32_gfx12,
    rj_arith_v_trunc_f32_w64,
    rj_arith_v_trunc_f32_w64_gfx12,
    rj_arith_v_ceil_f32_w64,
    rj_arith_v_ceil_f32_w64_gfx12,
    rj_arith_v_rndne_f32_w64,
    rj_arith_v_rndne_f32_w64_gfx12,
    rj_arith_v_floor_f32_w64,
    rj_arith_v_floor_f32_w64_gfx12,
    rj_arith_v_sqrt_f32_w64,
    rj_arith_v_sqrt_f32_w64_gfx12,
    rj_arith_v_rcp_f32_w64,
    rj_arith_v_rcp_f32_w64_gfx12,
    rj_arith_v_rsq_f32_w64,
    rj_arith_v_rsq_f32_w64_gfx12,
    rj_arith_v_exp_f32_w64,
    rj_arith_v_exp_f32_w64_gfx12,
    rj_arith_v_log_f32_w64,
    rj_arith_v_log_f32_w64_gfx12,
    rj_arith_v_fract_f32_w64,
    rj_arith_v_fract_f32_w64_gfx12,
    rj_arith_v_frexp_mant_f32_w64,
    rj_arith_v_frexp_mant_f32_w64_gfx12,
    rj_arith_v_trunc_f32_w32_gfx942,
    rj_arith_v_trunc_f32_w64_gfx942,
    rj_arith_v_ceil_f32_w32_gfx942,
    rj_arith_v_ceil_f32_w64_gfx942,
    rj_arith_v_floor_f32_w32_gfx942,
    rj_arith_v_floor_f32_w64_gfx942,
    rj_arith_v_rndne_f32_w32_gfx942,
    rj_arith_v_rndne_f32_w64_gfx942,
    rj_arith_v_frexp_mant_f32_w32_gfx942,
    rj_arith_v_frexp_mant_f32_w64_gfx942,
    rj_arith_v_fract_f32_w32_gfx942,
    rj_arith_v_fract_f32_w64_gfx942,
    rj_arith_v_trunc_f32_w32_gfx908,
    rj_arith_v_ceil_f32_w32_gfx908,
    rj_arith_v_rndne_f32_w32_gfx908,
    rj_arith_v_floor_f32_w32_gfx908,
    rj_arith_v_trunc_f32_w64_gfx908,
    rj_arith_v_ceil_f32_w64_gfx908,
    rj_arith_v_rndne_f32_w64_gfx908,
    rj_arith_v_floor_f32_w64_gfx908,
    rj_arith_v_frexp_mant_f32_w32_gfx908,
    rj_arith_v_frexp_mant_f32_w64_gfx908,
    rj_arith_v_fract_f32_w32_gfx908,
    rj_arith_v_fract_f32_w64_gfx908,
    rj_arith_v_trunc_f32_w32_gfx950,
    rj_arith_v_trunc_f32_w64_gfx950,
    rj_arith_v_ceil_f32_w32_gfx950,
    rj_arith_v_ceil_f32_w64_gfx950,
    rj_arith_v_floor_f32_w32_gfx950,
    rj_arith_v_floor_f32_w64_gfx950,
    rj_arith_v_rndne_f32_w32_gfx950,
    rj_arith_v_rndne_f32_w64_gfx950,
    rj_arith_v_frexp_mant_f32_w32_gfx950,
    rj_arith_v_frexp_mant_f32_w64_gfx950,
    rj_arith_v_fract_f32_w32_gfx950,
    rj_arith_v_fract_f32_w64_gfx950,
    rj_arith_v_trunc_f16_w32,
    rj_arith_v_trunc_f16_w32_gfx12,
    rj_arith_v_ceil_f16_w32,
    rj_arith_v_ceil_f16_w32_gfx12,
    rj_arith_v_rndne_f16_w32,
    rj_arith_v_rndne_f16_w32_gfx12,
    rj_arith_v_floor_f16_w32,
    rj_arith_v_floor_f16_w32_gfx12,
    rj_arith_v_sqrt_f16_w32,
    rj_arith_v_sqrt_f16_w32_gfx12,
    rj_arith_v_rcp_f16_w32,
    rj_arith_v_rcp_f16_w32_gfx12,
    rj_arith_v_rsq_f16_w32,
    rj_arith_v_rsq_f16_w32_gfx12,
    rj_arith_v_exp_f16_w32_gfx12,
    rj_arith_v_log_f16_w32_gfx12,
    rj_arith_v_fract_f16_w32,
    rj_arith_v_fract_f16_w32_gfx12,
    rj_arith_v_frexp_mant_f16_w32,
    rj_arith_v_frexp_mant_f16_w32_gfx12,
    rj_arith_v_trunc_f16_w64,
    rj_arith_v_trunc_f16_w64_gfx12,
    rj_arith_v_ceil_f16_w64,
    rj_arith_v_ceil_f16_w64_gfx12,
    rj_arith_v_rndne_f16_w64,
    rj_arith_v_rndne_f16_w64_gfx12,
    rj_arith_v_floor_f16_w64,
    rj_arith_v_floor_f16_w64_gfx12,
    rj_arith_v_sqrt_f16_w64,
    rj_arith_v_sqrt_f16_w64_gfx12,
    rj_arith_v_rcp_f16_w64,
    rj_arith_v_rcp_f16_w64_gfx12,
    rj_arith_v_rsq_f16_w64,
    rj_arith_v_rsq_f16_w64_gfx12,
    rj_arith_v_exp_f16_w64_gfx12,
    rj_arith_v_log_f16_w64_gfx12,
    rj_arith_v_fract_f16_w64,
    rj_arith_v_fract_f16_w64_gfx12,
    rj_arith_v_frexp_mant_f16_w64,
    rj_arith_v_frexp_mant_f16_w64_gfx12,
    rj_arith_v_exp_f16_w32,
    rj_arith_v_log_f16_w32,
    rj_arith_v_exp_f16_w64,
    rj_arith_v_log_f16_w64,
    rj_arith_v_trunc_f16_w32_gfx942,
    rj_arith_v_trunc_f16_w64_gfx942,
    rj_arith_v_ceil_f16_w32_gfx942,
    rj_arith_v_ceil_f16_w64_gfx942,
    rj_arith_v_floor_f16_w32_gfx942,
    rj_arith_v_floor_f16_w64_gfx942,
    rj_arith_v_rndne_f16_w32_gfx942,
    rj_arith_v_rndne_f16_w64_gfx942,
    rj_arith_v_frexp_mant_f16_w32_gfx942,
    rj_arith_v_frexp_mant_f16_w64_gfx942,
    rj_arith_v_fract_f16_w32_gfx942,
    rj_arith_v_fract_f16_w64_gfx942,
    rj_arith_v_trunc_f16_w32_gfx908,
    rj_arith_v_ceil_f16_w32_gfx908,
    rj_arith_v_rndne_f16_w32_gfx908,
    rj_arith_v_floor_f16_w32_gfx908,
    rj_arith_v_trunc_f16_w64_gfx908,
    rj_arith_v_ceil_f16_w64_gfx908,
    rj_arith_v_rndne_f16_w64_gfx908,
    rj_arith_v_floor_f16_w64_gfx908,
    rj_arith_v_frexp_mant_f16_w32_gfx908,
    rj_arith_v_frexp_mant_f16_w64_gfx908,
    rj_arith_v_rcp_f16_w32_gfx908,
    rj_arith_v_rcp_f16_w64_gfx908,
    rj_arith_v_rsq_f16_w32_gfx908,
    rj_arith_v_rsq_f16_w64_gfx908,
    rj_arith_v_sqrt_f16_w32_gfx908,
    rj_arith_v_sqrt_f16_w64_gfx908,
    rj_arith_v_exp_f16_w32_gfx908,
    rj_arith_v_exp_f16_w64_gfx908,
    rj_arith_v_log_f16_w32_gfx908,
    rj_arith_v_log_f16_w64_gfx908,
    rj_arith_v_fract_f16_w32_gfx908,
    rj_arith_v_fract_f16_w64_gfx908,
    rj_arith_v_trunc_f16_w32_gfx950,
    rj_arith_v_trunc_f16_w64_gfx950,
    rj_arith_v_ceil_f16_w32_gfx950,
    rj_arith_v_ceil_f16_w64_gfx950,
    rj_arith_v_floor_f16_w32_gfx950,
    rj_arith_v_floor_f16_w64_gfx950,
    rj_arith_v_rndne_f16_w32_gfx950,
    rj_arith_v_rndne_f16_w64_gfx950,
    rj_arith_v_frexp_mant_f16_w32_gfx950,
    rj_arith_v_frexp_mant_f16_w64_gfx950,
    rj_arith_v_fract_f16_w32_gfx950,
    rj_arith_v_fract_f16_w64_gfx950]

end MathUnary

end RjArith.Api
