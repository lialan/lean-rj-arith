-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Compare.Float
import RjArith.Amdgpu.Compare.Class
import RjArith.Amdgpu.Compare.Constant

/-!
# Architecture-specific floating compares

`V_CMP`/`V_CMPX` with all sixteen predicates (F and T included), FP16/FP32/FP64, of gfx908
(`src/compare/float_compare_gfx908.cpp`, Wave64), gfx10 (`float_compare_gfx10.cpp` for FP32/FP64,
`float_compare_half_gfx10.cpp` for FP16), gfx1150 (`float_compare_gfx1150.cpp`) and gfx950
(`float_compare_gfx950.cpp`), at CPU level 0. Every entry point is an adapter around the
comparators of the generic compare unit, which compute every mask; the adapters only add a status
policy, here a parameter of one kernel per upstream template:

- gfx908 and gfx10, `compare_with_signaling_clamp<Constant>` (`signalingClamp`): Compatibility
  with CLAMP ORs INVALID into `trapsts` when the unordered compare at the same controls has a lane
  (a participating NaN, quiet or signaling, after DPP filtering). Gfx10 F and T (`Constant`) also
  accept strict with FP status under the same rule; the other forms reject it. Otherwise the
  result is the unsuffixed comparator's (`numericWave32`).
- gfx1150, `compare_gfx1150` (`compareGfx1150`): only Compatibility with `DX10_CLAMP_OFF` reports,
  INVALID when CLAMP and the unordered compare has a lane, or without CLAMP when a participating
  operand is a signaling NaN (`signalingNanLanesWave32`: the unsuffixed CLASS tests of A after DPP
  and of B with class mask 1). Otherwise the unsuffixed comparator, `DX10_CLAMP_OFF` cleared.
- gfx950, `resolve_gfx950_flags` (`gfx950Flags`): Compatibility resolves to strict with FP status,
  and FP status survives only with `DX10_CLAMP_OFF`; relational predicates run the gfx12
  comparator (`compareGfx950Wave32`), F and T the unsuffixed constant compare, whose status mode
  ORs `float_compare_exceptions` over the participating lanes (`constantCausesWave32`).

The kernels return the mask `d` (for CMPX the replacement EXEC, which the VM writes to EXEC) and
the causes to OR into `trapsts`. No form accepts SDWA (`ALU_SDWA` is outside every accepted
instruction mask), and no new FP arithmetic is involved: the masks and causes are the generic
unit's.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1664-1671,2416-2424,2768-2775,3185-3190,3396-3404 @ e74d2436
-/
namespace RjArith.Amdgpu.Compare
open RjArith.Int (Width)

/-! ## The unsuffixed comparators -/

/-- The unsuffixed Wave32 comparator `rj_arith_v_cmp[x]_<p>_f<Bits>_w32` that the adapters call
as `numeric`: the floating compare (`compareEntryWave32`) or, for F and T, the floating constant
compare (`constantEntryWave32`, operands unread). Neither writes `trapsts`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:1997-2008 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:245-253 @ e74d2436 -/
def numericWave32 (w : Width) (p : ComparePredicate) (flags mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32) :=
  match p with
  | .alwaysFalse => constantEntryWave32 false w true flags mode exec
  | .alwaysTrue => constantEntryWave32 true w true flags mode exec
  | p => compareEntryWave32 w p flags mode exec a b

/-- The unsuffixed Wave64 comparator `rj_arith_v_cmp[x]_<p>_f<Bits>_w64`, as `numericWave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare.cpp:3257-3268 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:565-573 @ e74d2436 -/
def numericWave64 (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64) :=
  match p with
  | .alwaysFalse => constantEntryWave64 false w true flags mode exec
  | .alwaysTrue => constantEntryWave64 true w true flags mode exec
  | p => compareEntryWave64 w p flags mode exec a b

/-! ## gfx908 and gfx10: `compare_with_signaling_clamp` -/

/-- `compare_with_signaling_clamp<Constant>` over a wave's comparators at given resolved flags
(`numeric`: the entry's unsuffixed comparator, `unordered`: the unsuffixed U compare, both at the
entry's controls, EXEC and operands). `signal` is CLAMP in Compatibility, or (F and T of gfx10,
`constant`) in strict with FP status. Compatibility resolves to strict and reserved modes are
rejected; strict with FP status is `UNSUPPORTED_FP_STATUS` unless `constant`, which runs it as
strict. Without `signal` the result is `numeric`'s; with it, `numeric`'s mask (computed first) and
INVALID when `unordered` has a lane. Returns the mask and the causes to OR into `trapsts`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/signaling_clamp.h:22-64 @ e74d2436 -/
def signalingClamp {m : Nat} (constant : Bool) (flags mode : BitVec 64)
    (numeric unordered : BitVec 64 → Except RjError (BitVec m)) :
    Except RjError (BitVec m × BitVec 32) := do
  let reporting := reportsFpStatus flags
  let signal := (flags &&& semanticsMask == semCompatibility || constant && reporting) &&
    mode &&& aluClamp != 0
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if reporting && !constant then throw .unsupportedFpStatus
  let flags := if reporting then (flags &&& ~~~semanticsMask) ||| semStrict else flags
  let result ← numeric flags
  if !signal then return (result, 0)
  let nans ← unordered flags
  return (result, if nans != 0 then exceptionInvalid else 0)

/-- A gfx908/gfx10 Wave32 compare of predicate `p`: `signalingClamp` over the unsuffixed
comparators (`constant` for the gfx10 F and T forms).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx10.cpp:31-37 @ e74d2436 -/
def signalingClampWave32 (constant : Bool) (w : Width) (p : ComparePredicate)
    (flags mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    Except RjError (BitVec 32 × BitVec 32) :=
  signalingClamp constant flags mode (numericWave32 w p · mode exec a b)
    (compareEntryWave32 w .unordered · mode exec a b)

/-- A gfx908/gfx10 Wave64 compare of predicate `p`, as `signalingClampWave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx908.cpp:22-28 @ e74d2436 -/
def signalingClampWave64 (constant : Bool) (w : Width) (p : ComparePredicate)
    (flags mode exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) :
    Except RjError (BitVec 64 × BitVec 32) :=
  signalingClamp constant flags mode (numericWave64 w p · mode exec a b)
    (compareEntryWave64 w .unordered · mode exec a b)

/-! ## gfx1150: `compare_gfx1150` -/

/-- The class masks of the gfx1150 status path (`signaling_nan_classes`): bit 0, signaling NaN,
in every lane.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:15-24 @ e74d2436 -/
def signalingNanClasses (n : Nat) : Vgpr n := Vector.replicate n 1

/-- The EXEC and A that the gfx1150 status path classifies, Wave32: FP16/FP32 controls with bits
32..63 route A once (`Dpp.route`: DPP8, or DPP16 with its filtered EXEC); otherwise both are
unchanged. B is never permuted.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:56-79 @ e74d2436 -/
def classSourceWave32 (w : Width) (mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) : BitVec 32 × Vector (Vgpr 32) w.words :=
  if w != .b64 && mode >>> 32 != 0 then
    let r := Dpp.route exec mode (a[0]'w.words_pos)
    (r.2, a.set 0 r.1 w.words_pos)
  else (exec, a)

/-- The EXEC and A that the gfx1150 status path classifies, Wave64: each half is routed with its
own EXEC half and DPP16 rows (`Dpp.halfWaveFlags`; DPP8 controls are unchanged).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:56-79 @ e74d2436 -/
def classSourceWave64 (w : Width) (mode exec : BitVec 64) (a : Vector (Vgpr 64) w.words) :
    BitVec 64 × Vector (Vgpr 64) w.words :=
  if w != .b64 && mode >>> 32 != 0 then
    let half (h : Nat) :=
      Dpp.route (execHalf exec h) (Dpp.halfWaveFlags mode h) ((a[0]'w.words_pos).half h)
    ((half 1).2 ++ (half 0).2, a.set 0 (Vgpr.ofHalves (half 0).1 (half 1).1) w.words_pos)
  else (exec, a)

/-- The lanes of the gfx1150 status path without CLAMP, Wave32: the unsuffixed CLASS test with
class mask 1 (signaling NaN) of A after `classSourceWave32` (raw encodings, HIGH_A only) ORed with
that of B (its half selected by HIGH_B), both under the routed EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:51-89 @ e74d2436 -/
def signalingNanLanesWave32 (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32) := do
  let src := classSourceWave32 w mode exec a
  let first ← classEntryWave32 w flags (mode &&& aluHighA) src.1 src.2 (signalingNanClasses 32)
  let second ← classEntryWave32 w flags (if mode &&& aluHighB != 0 then aluHighA else 0) src.1 b
    (signalingNanClasses 32)
  return first ||| second

/-- `signalingNanLanesWave32` for a Wave64 (`classSourceWave64`, the Wave64 CLASS tests).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:51-89 @ e74d2436 -/
def signalingNanLanesWave64 (w : Width) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64) := do
  let src := classSourceWave64 w mode exec a
  let first ← classEntryWave64 w flags (mode &&& aluHighA) src.1 src.2 (signalingNanClasses 64)
  let second ← classEntryWave64 w flags (if mode &&& aluHighB != 0 then aluHighA else 0) src.1 b
    (signalingNanClasses 64)
  return first ||| second

/-- `compare_gfx1150` and its status path `compare_gfx1150_status`, over a wave's comparators at
given flags (`numeric`, `unordered` as for `signalingClamp`; `signalingNans` the lanes of
`signalingNanLanesWave32`). In Compatibility with `DX10_CLAMP_OFF`, the flags become strict
without `DX10_CLAMP_OFF`, `numeric`'s mask is computed first, and on a nonempty EXEC INVALID is
reported when `unordered` (CLAMP) or else `signalingNans` has a lane. Otherwise the result is
`numeric`'s with `DX10_CLAMP_OFF` cleared, and nothing is reported.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:31-111 @ e74d2436 -/
def compareGfx1150 {m : Nat} (flags mode : BitVec 64) (exec : BitVec m)
    (numeric unordered signalingNans : BitVec 64 → Except RjError (BitVec m)) :
    Except RjError (BitVec m × BitVec 32) := do
  if flags &&& semanticsMask == semCompatibility && flags &&& fpDx10ClampOff != 0 then
    let flags := (flags &&& ~~~(fpDx10ClampOff ||| semanticsMask)) ||| semStrict
    let result ← numeric flags
    let invalid ← if exec == 0 then pure 0
      else if mode &&& aluClamp != 0 then unordered flags else signalingNans flags
    return (result, if invalid != 0 then exceptionInvalid else 0)
  else
    return (← numeric (flags &&& ~~~fpDx10ClampOff), 0)

/-- A gfx1150 Wave32 compare of predicate `p`: `compareGfx1150` over the unsuffixed comparators.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:116-121 @ e74d2436 -/
def compareGfx1150Wave32 (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    Except RjError (BitVec 32 × BitVec 32) :=
  compareGfx1150 flags mode exec (numericWave32 w p · mode exec a b)
    (compareEntryWave32 w .unordered · mode exec a b) (signalingNanLanesWave32 w · mode exec a b)

/-- A gfx1150 Wave64 compare of predicate `p`, as `compareGfx1150Wave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx1150.cpp:124-129 @ e74d2436 -/
def compareGfx1150Wave64 (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64 × BitVec 32) :=
  compareGfx1150 flags mode exec (numericWave64 w p · mode exec a b)
    (compareEntryWave64 w .unordered · mode exec a b) (signalingNanLanesWave64 w · mode exec a b)

/-! ## gfx950 -/

/-- `resolve_gfx950_flags`: Compatibility resolves to strict with FP status (`DX10_CLAMP_OFF`
cleared); FP status survives only when `DX10_CLAMP_OFF` was set (guest `MODE.DX10_CLAMP == 0`),
else strict with FP status becomes strict (`withoutFpStatus`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:22-28 @ e74d2436 -/
def gfx950Flags (flags : BitVec 64) : BitVec 64 :=
  let resolved := resolveCompatibility (flags &&& ~~~fpDx10ClampOff) semStrictWithFpStatus
  if flags &&& fpDx10ClampOff != 0 then resolved else withoutFpStatus resolved

/-- `compare_relational_gfx950`, Wave32: the gfx12 comparator (`compareWave32`) at
`gfx950Flags`; its causes (strict with FP status: INVALID, INPUT_DENORM) go to `trapsts`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:30-37 @ e74d2436 -/
def compareGfx950Wave32 (w : Width) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    Except RjError (BitVec 32 × BitVec 32) :=
  compareWave32 w p (gfx950Flags flags) mode exec a b

/-- `compare_relational_gfx950`, Wave64: `compareWave64` at `gfx950Flags`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:30-37 @ e74d2436 -/
def compareGfx950Wave64 (w : Width) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64 × BitVec 32) :=
  compareWave64 w p (gfx950Flags flags) mode exec a b

/-- The causes of `compare_constant_gfx950_status` on one Wave32: on a nonempty EXEC, FP16/FP32
controls with bits 32..63 route A (`Dpp.route`), then the OR over the participating lanes of
`float_compare_exceptions` of the selected raw encodings (HIGH_A/HIGH_B), with input flushing
from `flags` and signaling with CLAMP. This is the cause loop of `evaluateWave32` (at reporting
`flags`); the predicate's mask is not used.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:39-50,64-104 @ e74d2436 -/
def constantCausesWave32 (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) : BitVec 32 :=
  (evaluateWave32 w .alwaysFalse flags mode exec a b false).exceptions

/-- The causes of `compare_constant_gfx950_status` on a Wave64: the OR of both halves, each with
its EXEC half and DPP16 rows (`Dpp.halfWaveFlags`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:64-104 @ e74d2436 -/
def constantCausesWave64 (w : Width) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : BitVec 32 :=
  let half (h : Nat) : BitVec 32 :=
    constantCausesWave32 w flags (Dpp.halfWaveFlags mode h) (execHalf exec h)
      (a.map fun v => v.half h) (b.map fun v => v.half h)
  half 0 ||| half 1

/-- `compare_constant_gfx950` over a wave's constant comparator (`numeric` at given flags) and
cause loop (`causes` at given flags): resolve `gfx950Flags`; when they report FP status, the mask
of `numeric` without FP status, then the causes; otherwise `numeric`'s mask and no causes.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:52-121 @ e74d2436 -/
def constantGfx950 {m : Nat} (flags : BitVec 64) (numeric : BitVec 64 → Except RjError (BitVec m))
    (causes : BitVec 64 → BitVec 32) : Except RjError (BitVec m × BitVec 32) := do
  let flags := gfx950Flags flags
  if reportsFpStatus flags then
    let d ← numeric (withoutFpStatus flags)
    return (d, causes flags)
  return (← numeric flags, 0)

/-- A gfx950 Wave32 F (`value = false`) or T compare: `constantGfx950` over the unsuffixed
floating constant compare and `constantCausesWave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:126-131 @ e74d2436 -/
def constantGfx950Wave32 (value : Bool) (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32 × BitVec 32) :=
  constantGfx950 flags (constantEntryWave32 value w true · mode exec)
    (constantCausesWave32 w · mode exec a b)

/-- A gfx950 Wave64 F or T compare, as `constantGfx950Wave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_gfx950.cpp:134-139 @ e74d2436 -/
def constantGfx950Wave64 (value : Bool) (w : Width) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64 × BitVec 32) :=
  constantGfx950 flags (constantEntryWave64 value w true · mode exec)
    (constantCausesWave64 w · mode exec a b)

end RjArith.Amdgpu.Compare
