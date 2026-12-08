-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Compare.Float

/-!
# Constant compares

`V_CMP_{F,T}` and `V_CMPX_{F,T}` for `I16/U16/I32/U32/I64/U64` and `F16/F32/F64`, Wave32 and
Wave64, from `src/compare/constant_compare.cpp` at CPU level 0. All are the `compare<Mask>`
template (`constantCompare`): floating forms reject strict-with-status first, then the DPP checks
(64-bit forms reject DPP), then `validate` with the form's accepted bits; F gives 0 and T gives
EXEC, after DPP16 row/bank/boundary filtering (`dpp16FilterExec`, per 32-lane half). Operand values
are never read and no status is written.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1087-1096,1170-1172,1206-1210 @ e74d2436
-/
namespace RjArith.Amdgpu.Compare
open RjArith.Int (Width)

/-- The EXEC half `exec` after DPP16 filtering for half `h` (`dpp16_source` on zero sources with
the half's row bits, `Dpp.halfWaveFlags`): the lanes the row and bank masks enable and, without
BOUND_CTRL, that have a readable source.
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:42-56 @ e74d2436 -/
def dpp16FilterExec (mode : BitVec 64) (exec : BitVec 32) (h : Nat) : BitVec 32 :=
  (Dpp.dpp16Source exec (Dpp.halfWaveFlags mode h) (Vector.replicate 32 0)).2

/-- The checks of `compare<Mask>`: floating forms reject strict-with-status
(`UNSUPPORTED_FP_STATUS`) before anything else; with any of bits 32..63 set, 64-bit forms reject
DPP and the others need a DPP8 or DPP16 bit and a valid descriptor; then `validate` with the low
32 bits outside the accepted bits (floating: CLAMP, ABS_A/B, NEG_A/B; HIGH_A/B for 16 bits) and
the accepted guest FP controls (floating: flushing and IEEE mode; integer: none).
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:21-41 @ e74d2436 -/
def validateConstant (w : Width) (floating : Bool) (flags mode : BitVec 64) :
    Except RjError Unit := do
  if floating && reportsFpStatus flags then throw .unsupportedFpStatus
  if mode >>> 32 != 0 then
    if w == .b64 || mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then throw .invalidFlags
  let high := if w == .b16 then aluHighA ||| aluHighB else 0
  let knownBits := if floating then aluClamp ||| aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB ||| high
    else high
  validate flags ((mode &&& 0xffffffff) &&& ~~~knownBits) (if floating then fpControls else 0)

/-- `compare<uint32_t>` (Wave32): after `validateConstant`, F (`value = false`) gives 0 and T
gives EXEC, filtered by DPP16 (`dpp16FilterExec`, rows 0 and 1) when EXEC is nonempty.
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:19-63 @ e74d2436 -/
def constantCompareWave32 (value : Bool) (w : Width) (floating : Bool) (flags mode : BitVec 64)
    (exec : BitVec 32) : Except RjError (BitVec 32) := do
  validateConstant w floating flags mode
  if !value then return 0
  if exec != 0 && mode &&& dpp16 != 0 then return dpp16FilterExec mode exec 0
  return exec

/-- `compare<uint64_t>` (Wave64): as `constantCompareWave32`, filtering each EXEC half with its
own two DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:19-63 @ e74d2436 -/
def constantCompareWave64 (value : Bool) (w : Width) (floating : Bool) (flags mode : BitVec 64)
    (exec : BitVec 64) : Except RjError (BitVec 64) := do
  validateConstant w floating flags mode
  if !value then return 0
  if exec != 0 && mode &&& dpp16 != 0 then
    return dpp16FilterExec mode (execHalf exec 1) 1 ++ dpp16FilterExec mode (execHalf exec 0) 0
  return exec

/-- A Wave32 constant-compare entry point: resolve Compatibility to strict, reject reserved
modes, then `compare<uint32_t>`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:69-76 @ e74d2436 -/
def constantEntryWave32 (value : Bool) (w : Width) (floating : Bool) (flags mode : BitVec 64)
    (exec : BitVec 32) : Except RjError (BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  constantCompareWave32 value w floating flags mode exec

/-- A Wave64 constant-compare entry point: resolve Compatibility to strict, reject reserved
modes, then `compare<uint64_t>`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/constant_compare.cpp:389-396 @ e74d2436 -/
def constantEntryWave64 (value : Bool) (w : Width) (floating : Bool) (flags mode : BitVec 64)
    (exec : BitVec 64) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  constantCompareWave64 value w floating flags mode exec

/-! ## Lemmas -/

/-- DPP16 filtering never adds lanes to EXEC. -/
theorem dpp16FilterExec_le (mode : BitVec 64) (exec : BitVec 32) (h : Nat) :
    dpp16FilterExec mode exec h &&& ~~~exec = 0 :=
  Dpp.dpp16Source_exec_le ..

/-- `V_CMPX_{F,T}`, Wave32: the replacement EXEC is a subset of EXEC. -/
theorem constantCompareWave32_le_exec (value : Bool) (w : Width) (floating : Bool)
    (flags mode : BitVec 64) (exec r : BitVec 32)
    (h : constantCompareWave32 value w floating flags mode exec = .ok r) : r &&& ~~~exec = 0 := by
  unfold constantCompareWave32 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    simp
  split at h
  · cases h
    exact dpp16FilterExec_le ..
  · cases h
    simp

/-- `V_CMPX_{F,T}`, Wave64: the replacement EXEC is a subset of EXEC. -/
theorem constantCompareWave64_le_exec (value : Bool) (w : Width) (floating : Bool)
    (flags mode exec r : BitVec 64)
    (h : constantCompareWave64 value w floating flags mode exec = .ok r) : r &&& ~~~exec = 0 := by
  unfold constantCompareWave64 at h
  obtain ⟨_, _, h⟩ := Except.bind_eq_ok h
  split at h
  · cases h
    simp
  split at h
  · cases h
    have l := dpp16FilterExec_le mode (execHalf exec 0) 0
    have k := dpp16FilterExec_le mode (execHalf exec 1) 1
    generalize dpp16FilterExec mode (execHalf exec 0) 0 = lo at l ⊢
    generalize dpp16FilterExec mode (execHalf exec 1) 1 = hi at k ⊢
    simp only [execHalf] at l k
    bv_decide
  · cases h
    simp

end RjArith.Amdgpu.Compare
