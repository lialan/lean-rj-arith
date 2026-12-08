-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Except
import RjArith.Int.Compare
import RjArith.Amdgpu.Policy

/-!
# Floating-point compares

`V_CMP_{LT,EQ,LE,GT,LG,GE,O,U,NGE,NLG,NGT,NLE,NEQ,NLT}_F{16,32,64}` and the `V_CMPX` forms,
Wave32 and Wave64, from `src/compare/float_compare.cpp` and the shared helpers of
`src/compare/float_compare_impl.h` and `src/compare/predicate.h`, at CPU level 0:

- `floatCompareResult` is `float_compare_result<Predicate, Mask>`: predicates 8..15 complement
  predicate `15 - p`, the others are the integer predicate (`RjArith.integerCompareResult`) of
  the `less`/`equal` masks restricted to ordered lanes (O is the ordered mask itself);
- `floatCompareExceptions` is `float_compare_exceptions<Bits>`, the per-lane FP-status
  classifier (INVALID for signaling NaNs, or any NaN when signaling; INPUT_DENORM for a finite
  pair with a preserved subnormal); the architecture-specific compare files (gfx950, ...) call it
  directly;
- `laneCompare` is one iteration of `evaluate_wave32`'s baseline loop on the selected operands
  (`compare_input`, which is `RjArith.Int.laneOperand`): ABS, then NEG, then input flushing, the
  ordered test, and the sign-magnitude-to-unsigned key whose unsigned order is the FP order
  (`orderKey`; signed zeros compare equal);
- `evaluateWave32` is `evaluate_wave32<Bits, Predicate>` (prevalidated controls): empty EXEC,
  DPP8/DPP16 routing of A (`Dpp.route`), the inherited Compatibility classification
  (`classifyCompatibility`), the loop, and the reported causes of mode 3; it returns an
  `Evaluation` (mask, reported causes, Compatibility status);
- `compareWave32` and `compareWave64` are `compare_wave32`/`compare_wave64<Bits, Predicate>`, the
  bodies of the `_gfx12` entry points: Compatibility resolves to strict, `validateCompare`, then
  the evaluation (Wave64: two halves with their own DPP16 rows, statuses ORed before the
  wave-wide Compatibility gate); they return the mask and the causes to OR into `excp_flag_user`;
- `compareEntryWave32`/`compareEntryWave64` are the unsuffixed (RDNA3, `trapsts`) entry points:
  resolve Compatibility to strict, reject reserved modes and strict-with-status, then the gfx12
  body with the resolved flags (no status is ever written). The gfx10/gfx908/gfx1150/gfx950
  adapters call these and the gfx12 bodies as their numeric comparators.

**CMPX.** As for the integer compares, the `V_CMPX` entry points are the `V_CMP` entry points:
`d` receives the replacement EXEC mask, which the VM writes to EXEC.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:17-41 @ e74d2436
-/
namespace RjArith

/-- The ordered predicate that an unordered predicate complements (`15 - p` for codes 8..15,
`CompareTrue` giving `CompareFalse`); ordered predicates are their own base.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:41-43 @ e74d2436 -/
def ComparePredicate.floatBase : ComparePredicate → ComparePredicate
  | .unordered => .ordered
  | .notGreaterEqual => .greaterEqual
  | .notLessGreater => .notEqual
  | .notGreater => .greater
  | .notLessEqual => .lessEqual
  | .notEqualUnordered => .equal
  | .notLess => .less
  | .alwaysTrue => .alwaysFalse
  | p => p

/-- `float_compare_result<Predicate, Mask>`: the predicate's mask from the per-lane `less`,
`equal` and `ordered` masks. The base predicate (`floatBase`) holds on ordered lanes where its
integer relation holds (O: on ordered lanes); predicates 8..15 are its complement, so NaNs satisfy
the unordered forms. The Boolean overload (scalar SCC callers) is the instance at one-bit masks.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:38-59 @ e74d2436 -/
def floatCompareResult {w : Nat} (p : ComparePredicate) (less equal ordered : BitVec w) :
    BitVec w :=
  let base := p.floatBase
  let holds := if base == .ordered then ordered else integerCompareResult base less equal &&& ordered
  if 8 ≤ p.code then ~~~holds else holds

/-- Predicates 8..15 are the complements of their ordered bases (before the EXEC mask): the
`s_not`/`s_andn2` identities between `V_CMP_U` and `V_CMP_O`, `V_CMP_NGE` and `V_CMP_GE`, and so
on. -/
theorem floatCompareResult_complement {w : Nat} (p : ComparePredicate) (h : 8 ≤ p.code)
    (less equal ordered : BitVec w) :
    floatCompareResult p less equal ordered =
      ~~~floatCompareResult p.floatBase less equal ordered := by
  cases p <;> simp_all [floatCompareResult, ComparePredicate.floatBase, ComparePredicate.code]

namespace Amdgpu.Compare
open RjArith.Int (Width)

/-- `(1 << (Bits - 1)) - 1`: the magnitude bits of a binary16/32/64 encoding.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:20 @ e74d2436 -/
def magnitude (w : Width) : BitVec 64 := w.signBit - 1

/-- The positive-infinity encoding (exponent all ones, zero fraction), `infinity`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:21-23 @ e74d2436 -/
def infinity : Width → BitVec 64
  | .b16 => 0x7c00
  | .b32 => 0x7f800000
  | .b64 => 0x7ff0000000000000

/-- The quiet bit (top fraction bit), `quiet`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:24 @ e74d2436 -/
def quietBit : Width → BitVec 64
  | .b16 => 0x200
  | .b32 => 0x400000
  | .b64 => 0x8000000000000

/-- `float_compare_exceptions<Bits>(a, b, flush, signaling)`: the FP-status causes of one
participating lane, from the selected encodings before sign modifiers. When either magnitude is
infinite or NaN: INVALID if either is a NaN that signals (a signaling NaN, or any NaN when
`signaling`, i.e. CLAMP), else nothing (nonfinite operands suppress denormal reporting for the
pair); otherwise INPUT_DENORM if inputs are not flushed and either operand is a nonzero encoding
with a zero exponent.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:15-36 @ e74d2436 -/
def floatCompareExceptions (w : Width) (a b : BitVec 64) (flush : Bool) (signaling : Bool := false) :
    BitVec 32 :=
  let a := a &&& magnitude w
  let b := b &&& magnitude w
  let inf := infinity w
  if inf.ule a || inf.ule b then
    if (inf.ult a && (signaling || a &&& quietBit w == 0)) ||
        (inf.ult b && (signaling || b &&& quietBit w == 0)) then exceptionInvalid
    else 0
  else if !flush && ((a != 0 && a &&& inf == 0) || (b != 0 && b &&& inf == 0)) then
    exceptionInputDenorm
  else 0

/-- ABS (clear the sign), then NEG (flip it), on a selected encoding (`Bits`-bit value in a
`uint64_t`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:141-152 @ e74d2436 -/
def sourceModifiers (w : Width) (abs neg : Bool) (x : BitVec 64) : BitVec 64 :=
  let x := if abs then x &&& magnitude w else x
  if neg then x ^^^ w.signBit else x

/-- Input flushing after modifiers: an encoding with a zero exponent (`!(x & infinity)`: a
subnormal or zero) becomes the zero of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:153-160 @ e74d2436 -/
def flushInput (w : Width) (flush : Bool) (x : BitVec 64) : BitVec 64 :=
  if flush && x &&& infinity w == 0 then x &&& w.signBit else x

/-- The ordering key of a non-NaN encoding: `-0` becomes `+0`, then negative encodings have all
bits flipped and positive ones the sign bit, so that unsigned order on keys is the FP order
(`av ^= av & sign ? (sign | magnitude) : sign`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:161-169 @ e74d2436 -/
def orderKey (w : Width) (x : BitVec 64) : BitVec 64 :=
  let x := if x &&& magnitude w == 0 then 0 else x
  x ^^^ (if x &&& w.signBit != 0 then w.signBit ||| magnitude w else w.signBit)

/-- One iteration of the baseline loop of `evaluate_wave32` on the selected encodings `x` (A)
and `y` (B): ABS_A/B, NEG_A/B, input flushing, then `(less, equal, ordered)`: `ordered` when
neither magnitude exceeds infinity, `less`/`equal` the unsigned order of the keys (meaningful
only on ordered lanes, which `floatCompareResult` enforces).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:133-173 @ e74d2436 -/
def laneCompare (w : Width) (mode : BitVec 64) (flush : Bool) (x y : BitVec 64) :
    Bool × Bool × Bool :=
  let av := flushInput w flush (sourceModifiers w (mode &&& aluAbsA != 0) (mode &&& aluNegA != 0) x)
  let bv := flushInput w flush (sourceModifiers w (mode &&& aluAbsB != 0) (mode &&& aluNegB != 0) y)
  let ordered := (av &&& magnitude w).ule (infinity w) && (bv &&& magnitude w).ule (infinity w)
  let ka := orderKey w av
  let kb := orderKey w bv
  (ka.ult kb, ka == kb, ordered)

/-- `compare_input<Bits>` of lane `i`: the selected encoding of operand `a` (`HIGH_A`/`HIGH_B` in
`high` choose the 16-bit half; 64 bits read `a[0]` low and `a[1]` high).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:50-61 @ e74d2436 -/
def laneInput (w : Width) (high : Bool) {n : Nat} (a : Vector (Vgpr n) w.words) (i : Nat) :
    BitVec 64 :=
  Int.laneOperand w high (Int.laneWord a 0 i) (Int.laneWord a 1 i)

/-- The OR of `f i` over the lanes `i` of `exec`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:136-140 @ e74d2436 -/
def activeCauses (exec : BitVec 32) (f : Fin 32 → BitVec 32) : BitVec 32 :=
  (List.finRange 32).foldl (init := 0) fun acc i => if exec.getLsbD i.val then acc ||| f i else acc

/-- `CompatibilityStatus`: the inherited Compatibility causes and whether some active selected
operand was nonfinite, accumulated across Wave64 halves before the wave-wide gate.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:42-48 @ e74d2436 -/
structure CompatibilityStatus where
  causes : BitVec 32 := 0
  nonfinite : Bool := false
  deriving DecidableEq, Repr

/-- Accumulate two statuses (`|=` on both fields).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:78-80 @ e74d2436 -/
def CompatibilityStatus.or (s t : CompatibilityStatus) : CompatibilityStatus :=
  ⟨s.causes ||| t.causes, s.nonfinite || t.nonfinite⟩

/-- The causes a status reports: its causes when some active operand was nonfinite, else none
(`if (status.nonfinite) *excp_flag_user |= status.causes`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:194-196 @ e74d2436 -/
def CompatibilityStatus.reported (s : CompatibilityStatus) : BitVec 32 :=
  if s.nonfinite then s.causes else 0

/-- `classify_compatibility<Bits>`: over the active lanes, whether a selected operand of A or B
is nonfinite, and the causes of `float_compare_exceptions` with signaling on (any NaN is
INVALID), from the selected encodings (`x`, `y`) before modifiers.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:63-82 @ e74d2436 -/
def classifyCompatibility (w : Width) (flush : Bool) (exec : BitVec 32)
    (x y : Fin 32 → BitVec 64) : CompatibilityStatus where
  causes := activeCauses exec fun i => floatCompareExceptions w (x i) (y i) flush true
  nonfinite := (List.finRange 32).any fun i =>
    exec.getLsbD i.val &&
      ((infinity w).ule (x i &&& magnitude w) || (infinity w).ule (y i &&& magnitude w))

/-- The result of `evaluate_wave32` on one Wave32: the mask `d`, the causes it ORs into the
status word when the resolved semantics report (mode 3; 0 otherwise), and the inherited
Compatibility status it accumulates (empty unless requested).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:84-179 @ e74d2436 -/
structure Evaluation where
  d : BitVec 32 := 0
  exceptions : BitVec 32 := 0
  compat : CompatibilityStatus := {}
  deriving DecidableEq, Repr

/-- `evaluate_wave32` for controls without DPP bits (`mode >> 32 == 0`; the recursive call after
routing): an empty EXEC gives the mask 0 and nothing else; otherwise the Compatibility
classification (`compat`: Compatibility with CLAMP), then the baseline loop over all 32 lanes
(`less`, `equal`, `ordered` of every lane), the predicate's mask `& exec`, and in reporting modes
(`report`) the OR of `float_compare_exceptions` (signaling with CLAMP) over the active lanes.
Inputs flush with the guest's `flushIn` (`g`, decoded once by the caller).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:89-92,107-178 @ e74d2436 -/
def evaluateWave32Body (w : Width) (p : ComparePredicate) (g : GuestFp) (report : Bool)
    (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (compat : Bool) :
    Evaluation :=
  if exec == 0 then {}
  else
    let flush := g.flushIn
    let x (i : Fin 32) : BitVec 64 := laneInput w (mode &&& aluHighA != 0) a i
    let y (i : Fin 32) : BitVec 64 := laneInput w (mode &&& aluHighB != 0) b i
    let lane (i : Fin 32) := laneCompare w mode flush (x i) (y i)
    let less := laneMask fun i => (lane i).1
    let equal := laneMask fun i => (lane i).2.1
    let ordered := laneMask fun i => (lane i).2.2
    { d := floatCompareResult p less equal ordered &&& exec
      exceptions :=
        if report then
          activeCauses exec fun i =>
            floatCompareExceptions w (x i) (y i) flush (mode &&& aluClamp != 0)
        else 0
      compat := if compat then classifyCompatibility w flush exec x y else {} }

/-- `evaluate_wave32<Bits, Predicate>` with prevalidated controls: an empty EXEC gives the mask
0; FP16/FP32 controls with bits 32..63 route A (`Dpp.route`: DPP8, or DPP16 with its filtered
EXEC) and run the body with the low 32 bits of `mode`; otherwise the body runs directly (FP64
never routes). `compat` requests the Compatibility classification (on the routed sources).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:84-105 @ e74d2436 -/
def evaluateWave32 (w : Width) (p : ComparePredicate) (g : GuestFp) (report : Bool)
    (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (compat : Bool) :
    Evaluation :=
  if exec == 0 then {}
  else if w != .b64 && mode >>> 32 != 0 then
    let routed := Dpp.route exec mode (a[0]'w.words_pos)
    evaluateWave32Body w p g report (mode &&& 0xffffffff) routed.2
      (a.set 0 routed.1 w.words_pos) b compat
  else evaluateWave32Body w p g report mode exec a b compat

/-- Instruction bits a floating compare accepts besides DPP (`known`): CLAMP, ABS_A/B, NEG_A/B,
and HIGH_A/B for 16 bits.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:29-31 @ e74d2436 -/
def known (w : Width) : BitVec 64 :=
  aluClamp ||| aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB |||
    (if w == .b16 then aluHighA ||| aluHighB else 0)

/-- Guest FP controls a floating compare accepts: input and output flushing, IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:32-35 @ e74d2436 -/
def fpControls : BitVec 64 := fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode

/-- `validate_compare<Bits>`: with any of bits 32..63 set, FP64 rejects DPP and the others need a
DPP8 or DPP16 bit and a valid descriptor; then `validate` with the low 32 bits outside `known`
and the accepted guest FP controls.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:20-40 @ e74d2436 -/
def validateCompare (w : Width) (flags mode : BitVec 64) : Except RjError Unit := do
  if mode >>> 32 != 0 then
    if w == .b64 then throw .invalidFlags
    if mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then throw .invalidFlags
  validate flags ((mode &&& 0xffffffff) &&& ~~~known w) fpControls

/-- `compare_wave32<Bits, Predicate>` (the `_gfx12` Wave32 entry points): resolve Compatibility
to strict, `validateCompare`, decode the guest FP controls once (`GuestFp.ofFlags`), then
`evaluateWave32` with the Compatibility classification when the call was in Compatibility with
CLAMP. Returns the mask `d` and the causes to OR into
`excp_flag_user`: the reported causes (mode 3) and the Compatibility causes when some active
selected operand was nonfinite.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:181-198 @ e74d2436 -/
def compareWave32 (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semStrict
  validateCompare w flags mode
  let r := evaluateWave32 w p (GuestFp.ofFlags flags) (reportsFpStatus flags) mode exec a b
    (compatibility && mode &&& aluClamp != 0)
  return (r.d, r.exceptions ||| r.compat.reported)

/-- `compare_wave64<Bits, Predicate>` (the `_gfx12` Wave64 entry points): resolve Compatibility
to strict, `validateCompare`; an empty EXEC gives the mask 0; otherwise the guest FP controls are
decoded once (`GuestFp.ofFlags`) and the low then the high half run `evaluateWave32` with their
own DPP16 rows (`Dpp.halfWaveFlags`) and EXEC half, and `d = hi ++ lo`. Reporting modes OR
both halves' causes; otherwise the halves' Compatibility statuses are accumulated first and
reported when some active operand of either half was nonfinite.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:200-275 @ e74d2436 -/
def compareWave64 (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semStrict
  let compatReporting := compatibility && mode &&& aluClamp != 0
  validateCompare w flags mode
  if exec == 0 then return (0, 0)
  let g := GuestFp.ofFlags flags
  let report := reportsFpStatus flags
  let half (h : Nat) : Evaluation :=
    evaluateWave32 w p g report (Dpp.halfWaveFlags mode h) (execHalf exec h)
      (a.map fun v => v.half h) (b.map fun v => v.half h) compatReporting
  let lo := half 0
  let hi := half 1
  let causes :=
    if report then lo.exceptions ||| hi.exceptions
    else (lo.compat.or hi.compat).reported
  return (hi.d ++ lo.d, causes)

/-- The unsuffixed (RDNA3) Wave32 entry points `rj_arith_v_cmp[x]_<p>_f<Bits>_w32`: resolve
Compatibility to strict, reject reserved modes, reject strict-with-status
(`UNSUPPORTED_FP_STATUS`), then the gfx12 body with the resolved flags; `trapsts` is never
written (the resolved flags neither report nor request Compatibility causes).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:1997-2008 @ e74d2436 -/
def compareEntryWave32 (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (← compareWave32 w p flags mode exec a b).1

/-- The unsuffixed (RDNA3) Wave64 entry points `rj_arith_v_cmp[x]_<p>_f<Bits>_w64`, as
`compareEntryWave32` over `compareWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:3257-3268 @ e74d2436 -/
def compareEntryWave64 (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (← compareWave64 w p flags mode exec a b).1

/-! ## Lemmas -/

/-- The Wave32 loop sets only EXEC lanes. -/
theorem evaluateWave32Body_le_exec (w : Width) (p : ComparePredicate) (g : GuestFp)
    (report : Bool) (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words)
    (compat : Bool) : (evaluateWave32Body w p g report mode exec a b compat).d &&& ~~~exec = 0 := by
  unfold evaluateWave32Body
  split
  · simp
  · simp only
    generalize floatCompareResult p _ _ _ = x
    bv_decide

/-- Within EXEC, predicates 8..15 are the complements of their ordered bases, lane by lane
(`V_CMP_NGE = EXEC & ~V_CMP_GE`, `V_CMP_U = EXEC & ~V_CMP_O`, ...): signaling and quiet NaN
lanes both land on the unordered side. -/
theorem evaluateWave32Body_complement (w : Width) (p : ComparePredicate) (h : 8 ≤ p.code)
    (g : GuestFp) (report : Bool) (mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) (compat : Bool) :
    (evaluateWave32Body w p g report mode exec a b compat).d =
      exec &&& ~~~(evaluateWave32Body w p.floatBase g report mode exec a b compat).d := by
  unfold evaluateWave32Body
  split
  · rename_i he
    simp only [beq_iff_eq] at he
    subst he
    simp
  · simp only [floatCompareResult_complement p h]
    generalize floatCompareResult p.floatBase _ _ _ = x
    bv_decide

/-- DPP routing keeps the mask within EXEC. -/
theorem evaluateWave32_le_exec (w : Width) (p : ComparePredicate) (g : GuestFp) (report : Bool)
    (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (compat : Bool) :
    (evaluateWave32 w p g report mode exec a b compat).d &&& ~~~exec = 0 := by
  unfold evaluateWave32
  split
  · simp
  split
  · have h1 := Dpp.route_exec_le exec mode (a[0]'w.words_pos)
    generalize Dpp.route exec mode (a[0]'w.words_pos) = r at h1 ⊢
    have hb := evaluateWave32Body_le_exec w p g report (mode &&& 0xffffffff) r.2
      (a.set 0 r.1 w.words_pos) b compat
    generalize (evaluateWave32Body _ _ _ _ _ r.2 _ _ _).d = x at hb ⊢
    generalize r.2 = e at h1 hb ⊢
    bv_decide
  · exact evaluateWave32Body_le_exec ..

/-- CMPX, Wave32: the replacement EXEC is a subset of EXEC (and so is every CMP mask). -/
theorem compareWave32_le_exec (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (r : BitVec 32 × BitVec 32)
    (h : compareWave32 w p flags mode exec a b = .ok r) : r.1 &&& ~~~exec = 0 := by
  unfold compareWave32 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  cases h
  exact evaluateWave32_le_exec ..

/-- CMPX, Wave64: the replacement EXEC is a subset of EXEC. -/
theorem compareWave64_le_exec (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) (r : BitVec 64 × BitVec 32)
    (h : compareWave64 w p flags mode exec a b = .ok r) : r.1 &&& ~~~exec = 0 := by
  unfold compareWave64 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    simp
  · cases h
    have l := evaluateWave32_le_exec w p (GuestFp.ofFlags (resolveCompatibility flags semStrict))
      (reportsFpStatus (resolveCompatibility flags semStrict)) (Dpp.halfWaveFlags mode 0)
      (execHalf exec 0) (a.map fun v => v.half 0)
      (b.map fun v => v.half 0)
      ((flags &&& semanticsMask == semCompatibility) && mode &&& aluClamp != 0)
    have k := evaluateWave32_le_exec w p (GuestFp.ofFlags (resolveCompatibility flags semStrict))
      (reportsFpStatus (resolveCompatibility flags semStrict)) (Dpp.halfWaveFlags mode 1)
      (execHalf exec 1) (a.map fun v => v.half 1)
      (b.map fun v => v.half 1)
      ((flags &&& semanticsMask == semCompatibility) && mode &&& aluClamp != 0)
    generalize (evaluateWave32 w p _ _ _ (execHalf exec 0) _ _ _).d = lo at l ⊢
    generalize (evaluateWave32 w p _ _ _ (execHalf exec 1) _ _ _).d = hi at k ⊢
    simp only [execHalf] at l k
    bv_decide

/-- CMPX through the unsuffixed Wave32 entry points stays within EXEC. -/
theorem compareEntryWave32_le_exec (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (r : BitVec 32)
    (h : compareEntryWave32 w p flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold compareEntryWave32 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
  · obtain ⟨_, hy, h⟩ := Except.bind_eq_ok h
    cases h
    exact compareWave32_le_exec _ _ _ _ _ _ _ _ hy

/-- CMPX through the unsuffixed Wave64 entry points stays within EXEC. -/
theorem compareEntryWave64_le_exec (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) (r : BitVec 64)
    (h : compareEntryWave64 w p flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold compareEntryWave64 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
  · obtain ⟨_, hy, h⟩ := Except.bind_eq_ok h
    cases h
    exact compareWave64_le_exec _ _ _ _ _ _ _ _ hy

/-- Without status reporting and Compatibility reporting the loop reports nothing. -/
theorem evaluateWave32Body_quiet (w : Width) (p : ComparePredicate) (g : GuestFp)
    (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    (evaluateWave32Body w p g false mode exec a b false).exceptions = 0 ∧
      (evaluateWave32Body w p g false mode exec a b false).compat = {} := by
  unfold evaluateWave32Body
  split <;> simp

/-- `evaluateWave32_quiet`: as `evaluateWave32Body_quiet`, through DPP routing. -/
theorem evaluateWave32_quiet (w : Width) (p : ComparePredicate) (g : GuestFp)
    (mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    (evaluateWave32 w p g false mode exec a b false).exceptions = 0 ∧
      (evaluateWave32 w p g false mode exec a b false).compat = {} := by
  unfold evaluateWave32
  split
  · simp
  split
  · exact evaluateWave32Body_quiet ..
  · exact evaluateWave32Body_quiet ..

/-- Only strict-with-status (mode 3) and Compatibility (mode 7) can write `excp_flag_user`: in
the other modes a Wave32 compare reports no causes. -/
theorem compareWave32_causes_zero (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (r : BitVec 32 × BitVec 32)
    (h3 : flags &&& semanticsMask ≠ semStrictWithFpStatus)
    (h7 : flags &&& semanticsMask ≠ semCompatibility)
    (h : compareWave32 w p flags mode exec a b = .ok r) : r.2 = 0 := by
  have hc : (flags &&& semanticsMask == semCompatibility) = false := by simpa using h7
  have hres : resolveCompatibility flags semStrict = flags := by simp [resolveCompatibility, h7]
  have hrep : reportsFpStatus flags = false := by simp [reportsFpStatus, h3]
  unfold compareWave32 at h
  rw [hc, hres] at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  cases h
  obtain ⟨he, hs⟩ := evaluateWave32_quiet w p (GuestFp.ofFlags flags) mode exec a b
  simp [Bool.false_and, hrep, he, hs, CompatibilityStatus.reported]

/-- Only strict-with-status (mode 3) and Compatibility (mode 7) can write `excp_flag_user`: in
the other modes a Wave64 compare reports no causes. -/
theorem compareWave64_causes_zero (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) (r : BitVec 64 × BitVec 32)
    (h3 : flags &&& semanticsMask ≠ semStrictWithFpStatus)
    (h7 : flags &&& semanticsMask ≠ semCompatibility)
    (h : compareWave64 w p flags mode exec a b = .ok r) : r.2 = 0 := by
  have hc : (flags &&& semanticsMask == semCompatibility) = false := by simpa using h7
  have hres : resolveCompatibility flags semStrict = flags := by simp [resolveCompatibility, h7]
  have hrep : reportsFpStatus flags = false := by simp [reportsFpStatus, h3]
  unfold compareWave64 at h
  rw [hc, hres] at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    rfl
  · cases h
    obtain ⟨_, s0⟩ := evaluateWave32_quiet w p (GuestFp.ofFlags flags) (Dpp.halfWaveFlags mode 0)
      (execHalf exec 0) (a.map fun v => v.half 0) (b.map fun v => v.half 0)
    obtain ⟨_, s1⟩ := evaluateWave32_quiet w p (GuestFp.ofFlags flags) (Dpp.halfWaveFlags mode 1)
      (execHalf exec 1) (a.map fun v => v.half 1) (b.map fun v => v.half 1)
    simp [Bool.false_and, hrep, s0, s1, CompatibilityStatus.or, CompatibilityStatus.reported]

end Amdgpu.Compare
end RjArith
