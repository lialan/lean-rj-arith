-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Compare.Float

/-!
# Floating-point class tests

`V_CMP_CLASS_F{16,32,64}` and `V_CMPX_CLASS_F{16,32,64}`, Wave32 and Wave64, from
`src/compare/class.cpp` at CPU level 0:

- `classIndex` is the class bit of one lane's encoding (signaling NaN 0, quiet NaN 1, negative
  infinity 2, negative normal 3, negative subnormal 4, negative zero 5, then the positive classes
  6..9 from zero to infinity), from the raw encoding after ABS_A and NEG_A, and `classifyLane`
  tests that bit of the lane's class mask (B, its high half with HIGH_B for 16 bits);
- `classifyWave32` is `classify_wave32<Bits>`: Compatibility resolves to strict, the DPP and
  control checks (`validateClass`), the empty-EXEC result 0, DPP8/DPP16 routing of A, then the
  loop `& exec`; `classifyWave64` is `classify_wave64<Bits>`: validation with EXEC 0, then the two
  halves (`Dpp.wave64Halves`, `d = hi ++ lo`);
- `classEntryWave32`/`classEntryWave64` are the unsuffixed entry points: resolve Compatibility,
  reject reserved modes and strict-with-status, then the template. The `_gfx12` entry points are
  the templates themselves (strict-with-status succeeds without FP status).

Classification reads encodings only: no FP status, and flushing, IEEE mode and CLAMP are
accepted without effect.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1574-1602 @ e74d2436
-/
namespace RjArith.Amdgpu.Compare
open RjArith.Int (Width)

/-- Fraction bits of the word that holds the exponent (`fraction_bits`): 10 for FP16, 23 for
FP32, 20 for the high word of FP64.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:70 @ e74d2436 -/
def fractionBits : Width → Nat
  | .b16 => 10
  | .b32 => 23
  | .b64 => 20

/-- The exponent field's all-ones value (`exponent_mask`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:71 @ e74d2436 -/
def exponentMask : Width → BitVec 32
  | .b16 => 31
  | .b32 => 255
  | .b64 => 2047

/-- The sign bit of the word that holds the exponent (`sign`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:72 @ e74d2436 -/
def classSign : Width → BitVec 32
  | .b16 => 0x8000
  | _ => 0x80000000

/-- The class index of one lane (the bit of B's class mask it tests). `hiWord` is the word that
holds sign and exponent (`a[1]` for FP64, else `a[0]`), `loWord` the low word of an FP64
(ORed into the fraction; ignored otherwise). FP16 selects the half with HIGH_A; then ABS_A clears
and NEG_A flips the sign. A NaN gives its quiet bit (0 signaling, 1 quiet); otherwise infinity
9, normal 8, subnormal 7, zero 6, and a negative sign gives `11 - index`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:81-105 @ e74d2436 -/
def classIndex (w : Width) (mode : BitVec 64) (hiWord loWord : BitVec 32) : BitVec 32 :=
  let high :=
    if w == .b16 then (hiWord >>> (if mode &&& aluHighA != 0 then 16 else 0)) &&& 0xffff
    else hiWord
  let high := if mode &&& aluAbsA != 0 then high &&& ~~~classSign w else high
  let high := if mode &&& aluNegA != 0 then high ^^^ classSign w else high
  let fb := fractionBits w
  let exponent := (high >>> fb) &&& exponentMask w
  let fraction := high &&& ((1 <<< fb) - 1) ||| (if w == .b64 then loWord else 0)
  if exponent == exponentMask w && fraction != 0 then (high >>> (fb - 1)) &&& 1
  else
    let index : BitVec 32 :=
      if exponent == exponentMask w then 9
      else if exponent != 0 then 8
      else if fraction != 0 then 7
      else 6
    if high &&& classSign w != 0 then 11 - index else index

/-- One lane of the baseline loop: the class bit `classIndex` of the lane's class mask `classes`
(B's word, shifted right by 16 with HIGH_B for FP16).
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:80-107 @ e74d2436 -/
def classifyLane (w : Width) (mode : BitVec 64) (hiWord loWord classes : BitVec 32) : Bool :=
  let classes :=
    if w == .b16 && mode &&& aluHighB != 0 then classes >>> 16 else classes
  (classes >>> classIndex w mode hiWord loWord) &&& 1 != 0

/-- The baseline loop over the 32 lanes of a Wave32 (every lane), `& exec`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:69-108 @ e74d2436 -/
def classifyLanes (w : Width) (mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) : BitVec 32 :=
  laneMask (fun i =>
    classifyLane w mode (Int.laneWord a (if w == .b64 then 1 else 0) i) (Int.laneWord a 0 i)
      (b.lane i)) &&& exec

/-- Instruction bits a class test accepts besides DPP (`known`): ABS_A, NEG_A, CLAMP, and
HIGH_A/B for 16 bits.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:33-34 @ e74d2436 -/
def classKnown (w : Width) : BitVec 64 :=
  aluAbsA ||| aluNegA ||| aluClamp ||| (if w == .b16 then aluHighA ||| aluHighB else 0)

/-- The control checks of `classify_wave32` (on flags with Compatibility resolved): with any of
bits 32..63 set, FP64 rejects DPP and the others need a DPP8 or DPP16 bit and a valid descriptor;
then `validate` with the low 32 bits outside `classKnown` and the accepted guest FP controls
(flushing, IEEE mode).
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:25-40 @ e74d2436 -/
def validateClass (w : Width) (flags mode : BitVec 64) : Except RjError Unit := do
  if mode >>> 32 != 0 then
    if w == .b64 then throw .invalidFlags
    if mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then throw .invalidFlags
  validate flags ((mode &&& 0xffffffff) &&& ~~~classKnown w) fpControls

/-- `classify_wave32<Bits>` for controls without DPP bits (the top-level call, and the recursive
call after routing): resolve Compatibility to strict, validate, an empty EXEC gives 0, otherwise
the loop.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:24-44,69-109 @ e74d2436 -/
def classifyWave32Body (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) : Except RjError (BitVec 32) := do
  let flags := resolveCompatibility flags semStrict
  validateClass w flags mode
  if exec == 0 then return 0
  return classifyLanes w mode exec a b

/-- `classify_wave32<Bits>`: the lane mask `d` of one Wave32. Compatibility resolves to strict;
`validateClass`; an empty EXEC gives 0; FP16/FP32 controls with bits 32..63 route A
(`Dpp.route`: DPP8, or DPP16 with its filtered EXEC) and run the body with the low 32 bits of
`mode` (B stays in its lane); otherwise the loop.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:19-110 @ e74d2436 -/
def classifyWave32 (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) : Except RjError (BitVec 32) :=
  if mode >>> 32 == 0 || w == .b64 then classifyWave32Body w flags mode exec a b
  else do
    let flags := resolveCompatibility flags semStrict
    validateClass w flags mode
    if exec == 0 then return 0
    let routed := Dpp.route exec mode (a[0]'w.words_pos)
    classifyWave32Body w flags (mode &&& 0xffffffff) routed.2 (a.set 0 routed.1 w.words_pos) b

/-- `classify_wave64<Bits>`: validate all controls with one EXEC-0 Wave32 run; an empty EXEC gives
0; otherwise the low then the high half run `classifyWave32` with their own DPP16 rows and EXEC
half (`Dpp.wave64Halves`), `d = hi ++ lo`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:112-148 @ e74d2436 -/
def classifyWave64 (w : Width) (flags mode exec : BitVec 64) (a : Vector (Vgpr 64) w.words)
    (b : Vgpr 64) : Except RjError (BitVec 64) :=
  Dpp.wave64Halves exec mode 0
    (fun h mode exec => classifyWave32 w flags mode exec (a.map fun v => v.half h) (b.half h))
    fun lo hi => hi ++ lo

/-- The unsuffixed Wave32 class entry points: resolve Compatibility to strict, reject reserved
modes and strict-with-status (`UNSUPPORTED_FP_STATUS`), then `classify_wave32`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:154-164 @ e74d2436 -/
def classEntryWave32 (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) : Except RjError (BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  classifyWave32 w flags mode exec a b

/-- The unsuffixed Wave64 class entry points, as `classEntryWave32` over `classify_wave64`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/class.cpp:238-248 @ e74d2436 -/
def classEntryWave64 (w : Width) (flags mode exec : BitVec 64) (a : Vector (Vgpr 64) w.words)
    (b : Vgpr 64) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  classifyWave64 w flags mode exec a b

/-! ## Lemmas -/

/-- `V_CMP_CLASS_F32 x, SNAN|QNAN` is `V_CMP_U_F32 x, x`, lane by lane. -/
theorem classifyLane_nan_b32 (x : BitVec 32) :
    classifyLane .b32 0 x 0 3 =
      !(laneCompare .b32 0 false (x.setWidth 64) (x.setWidth 64)).2.2 := by
  simp (config := { decide := true }) only [classifyLane, classIndex, laneCompare, sourceModifiers,
    flushInput, orderKey, magnitude, infinity, fractionBits, exponentMask, classSign,
    Width.signBit]
  bv_decide

/-- `V_CMP_CLASS_F16 x, SNAN|QNAN` is `V_CMP_U_F16 x, x` on the low half. -/
theorem classifyLane_nan_b16 (x : BitVec 32) :
    classifyLane .b16 0 x 0 3 =
      !(laneCompare .b16 0 false (Int.laneOperand .b16 false x 0)
        (Int.laneOperand .b16 false x 0)).2.2 := by
  simp (config := { decide := true }) only [classifyLane, classIndex, laneCompare, sourceModifiers,
    flushInput, orderKey, magnitude, infinity, fractionBits, exponentMask, classSign,
    Width.signBit, Int.laneOperand]
  bv_decide

/-- `V_CMP_CLASS_F64 x, SNAN|QNAN` is `V_CMP_U_F64 x, x`. -/
theorem classifyLane_nan_b64 (lo hi : BitVec 32) :
    classifyLane .b64 0 hi lo 3 =
      !(laneCompare .b64 0 false (Int.laneOperand .b64 false lo hi)
        (Int.laneOperand .b64 false lo hi)).2.2 := by
  simp (config := { decide := true }) only [classifyLane, classIndex, laneCompare, sourceModifiers,
    flushInput, orderKey, magnitude, infinity, fractionBits, exponentMask, classSign,
    Width.signBit, Int.laneOperand]
  bv_decide

/-- The class index is always one of the ten classes: with all ten class bits (in both halves,
for FP16 with HIGH_B) every lane holds. -/
theorem classifyLane_all (w : Width) (mode : BitVec 64) (hi lo : BitVec 32) :
    classifyLane w mode hi lo 0x03ff03ff = true := by
  simp only [classifyLane, classIndex]
  generalize (mode &&& aluHighA != 0) = ha
  generalize (mode &&& aluHighB != 0) = hb
  generalize (mode &&& aluAbsA != 0) = sa
  generalize (mode &&& aluNegA != 0) = na
  cases w <;> cases ha <;> cases hb <;> cases sa <;> cases na <;>
    simp (config := { decide := true }) only [fractionBits, exponentMask, classSign, ite_true,
      ite_false] <;>
    bv_decide

/-- The class loop sets only EXEC lanes. -/
theorem classifyLanes_le_exec (w : Width) (mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) :
    classifyLanes w mode exec a b &&& ~~~exec = 0 := by
  simp only [classifyLanes]
  generalize laneMask _ = x
  bv_decide

/-- `classifyWave32Body` stays within EXEC. -/
theorem classifyWave32Body_le_exec (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) (r : BitVec 32)
    (h : classifyWave32Body w flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold classifyWave32Body at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    simp
  · cases h
    exact classifyLanes_le_exec ..

/-- CMPX class, Wave32: the replacement EXEC is a subset of EXEC. -/
theorem classifyWave32_le_exec (w : Width) (flags mode : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) (r : BitVec 32)
    (h : classifyWave32 w flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold classifyWave32 at h
  split at h
  · exact classifyWave32Body_le_exec _ _ _ _ _ _ _ h
  · obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
    split at h
    · cases h
      simp
    · have hb := classifyWave32Body_le_exec _ _ _ _ _ _ _ h
      have hr := Dpp.route_exec_le exec mode (a[0]'w.words_pos)
      generalize (Dpp.route exec mode (a[0]'w.words_pos)).2 = e at hb hr
      bv_decide

/-- CMPX class, Wave64: the replacement EXEC is a subset of EXEC. -/
theorem classifyWave64_le_exec (w : Width) (flags mode exec : BitVec 64)
    (a : Vector (Vgpr 64) w.words) (b : Vgpr 64) (r : BitVec 64)
    (h : classifyWave64 w flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold classifyWave64 Dpp.wave64Halves at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    simp
  · obtain ⟨lo, hlo, h⟩ := Except.bind_eq_ok h
    obtain ⟨hi, hhi, h⟩ := Except.bind_eq_ok h
    cases h
    have l := classifyWave32_le_exec _ _ _ _ _ _ _ hlo
    have k := classifyWave32_le_exec _ _ _ _ _ _ _ hhi
    simp only [execHalf] at l k
    bv_decide

end RjArith.Amdgpu.Compare
