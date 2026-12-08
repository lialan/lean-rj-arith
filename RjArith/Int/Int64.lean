-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# 64-bit integer arithmetic over VGPR pairs

`V_ADD_NC_U64`, `V_SUB_NC_U64`, `V_MUL_U64`, `V_{MIN,MAX}_{U64,I64}` and `V_LSHL_ADD_U64`.
Every 64-bit operand is a low/high VGPR pair, except the `V_LSHL_ADD_U64` shift count (one VGPR).
`integer64Evaluate` is `evaluate<Op>`, `integer64` the Wave32 template `run<Op>` (no DPP:
bits 32..63 fail validation), `integer64Wave64` the Wave64 template `run64<Op>`
(`Dpp.wave64Halves` without half controls: upstream passes the same controls to both halves).
The operand shapes depend on the operation, as in upstream's `run<Op>`: `b` has
`op.bRegs` VGPRs (one shift count for SHIFT_ADD, else two) and `c` has `op.cRegs` (the SHIFT_ADD
addend pair, else none: upstream passes a null pointer).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1170-1225 @ e74d2436
-/
namespace RjArith.Int

/-- `Integer64`: the operation of a 64-bit entry point.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.h:12 @ e74d2436 -/
inductive Integer64Op where
  | add
  | sub
  | mul
  | minU
  | maxU
  | minI
  | maxI
  | shiftAdd
  deriving DecidableEq, Repr

/-- VGPRs of the `b` operand: the SHIFT_ADD count is one VGPR, other operations read a pair.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:65-70 @ e74d2436 -/
def Integer64Op.bRegs : Integer64Op → Nat
  | .shiftAdd => 1
  | _ => 2

/-- VGPRs of the `c` operand: the SHIFT_ADD addend pair; no other operation has `c`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:65-70 @ e74d2436 -/
def Integer64Op.cRegs : Integer64Op → Nat
  | .shiftAdd => 2
  | _ => 0

theorem Integer64Op.bRegs_pos (op : Integer64Op) : 0 < op.bRegs := by
  cases op <;> decide

/-- The MIN/MAX branch of `evaluate<Op>`: compare unsigned, or signed by flipping both sign
bits (`bias`); `a` wins ties.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:31-37 @ e74d2436 -/
def integer64MinMax (signedOrder maximum : Bool) (a b : BitVec 64) : BitVec 64 :=
  let bias : BitVec 64 := if signedOrder then 0x8000000000000000 else 0
  let less := decide ((a ^^^ bias) < (b ^^^ bias))
  if less != maximum then a else b

/-- `evaluate<Op>`: wrapping 64-bit arithmetic; only ADD (to `UINT64_MAX`) and SUB (to 0) honor
CLAMP. SHIFT_ADD decodes only `b[2:0]`, and encodings 5..7 shift by zero. MIN/MAX compare
unsigned, or signed by flipping the sign bits (`bias`), and return `a` on ties.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:19-38 @ e74d2436 -/
def integer64Evaluate (op : Integer64Op) (a b c : BitVec 64) (clamp : Bool) : BitVec 64 :=
  match op with
  | .add =>
    let result := a + b
    if clamp && result < a then BitVec.allOnes 64 else result
  | .sub => if clamp && a < b then 0 else a - b
  | .mul => a * b
  | .shiftAdd =>
    let shift := b &&& 7
    (a <<< (if shift ≤ 4 then shift else 0)) + c
  | .minU => integer64MinMax false false a b
  | .maxU => integer64MinMax false true a b
  | .minI => integer64MinMax true false a b
  | .maxI => integer64MinMax true true a b

/-- `run<Op>` on one Wave32: validate the controls with CLAMP accepted (any of bits 32..63 is
`INVALID_FLAGS`); an empty EXEC changes nothing; otherwise every lane's 64-bit result is staged
and D0 then D1 are written in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:41-81 @ e74d2436 -/
def integer64 (op : Integer64Op) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a : Vector (Vgpr 32) 2) (b : Vector (Vgpr 32) op.bRegs) (c : Vector (Vgpr 32) op.cRegs) :
    Except RjError (Vector (Vgpr 32) 2) := do
  validate flags (mode &&& ~~~aluClamp)
  if exec == 0 then return d
  let clamp := mode &&& aluClamp != 0
  return Wide.mapExec64 exec d fun i =>
    let x := Wide.lane64 a i
    let y : BitVec 64 :=
      (if h : 1 < op.bRegs then (b[1]'h)[i] else 0) ++ (b[0]'op.bRegs_pos)[i]
    let z : BitVec 64 := if h : 1 < op.cRegs then (c[1]'h)[i] ++ (c[0]'(by omega))[i] else 0
    integer64Evaluate op x y z clamp

/-- `run64<Op>`: validate with EXEC 0, keep `d` for an empty EXEC, otherwise run `integer64` on
both halves with the same controls.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:84-109 @ e74d2436 -/
def integer64Wave64 (op : Integer64Op) (flags mode exec : BitVec 64) (d a : Vector (Vgpr 64) 2)
    (b : Vector (Vgpr 64) op.bRegs) (c : Vector (Vgpr 64) op.cRegs) :
    Except RjError (Vector (Vgpr 64) 2) :=
  Dpp.wave64Halves exec mode d
    (fun h _ exec => integer64 op flags mode exec (Wide.halves d h) (Wide.halves a h)
      (Wide.halves b h) (Wide.halves c h))
    Wide.ofHalves

/-! ## Lane facts (all inputs, by `bv_decide`) -/

/-- The biased unsigned order of MIN_I64/MAX_I64 is the signed order. -/
theorem integer64_bias_slt (a b : BitVec 64) :
    ((a ^^^ 0x8000000000000000) < (b ^^^ 0x8000000000000000)) ↔ a.slt b := by
  bv_decide

theorem integer64Evaluate_minI (a b c : BitVec 64) (clamp : Bool) :
    integer64Evaluate .minI a b c clamp = if a.slt b then a else b := by
  simp only [integer64Evaluate, integer64MinMax]
  bv_decide

theorem integer64Evaluate_maxU (a b c : BitVec 64) (clamp : Bool) :
    integer64Evaluate .maxU a b c clamp = if a < b then b else a := by
  simp only [integer64Evaluate, integer64MinMax]
  bv_decide

/-- `V_LSHL_ADD_U64` with a count of at most 4 is `(a << count) + c`; counts 5..7 add `a`. -/
theorem integer64Evaluate_shiftAdd (a b c : BitVec 64) (clamp : Bool) :
    integer64Evaluate .shiftAdd a b c clamp =
      if b &&& 7 ≤ 4 then (a <<< (b &&& 7)) + c else a + c := by
  simp only [integer64Evaluate]
  split <;> simp

/-- Unclamped ADD and SUB wrap. -/
theorem integer64Evaluate_add_sub (a b c : BitVec 64) :
    integer64Evaluate .add a b c false = a + b ∧ integer64Evaluate .sub a b c false = a - b := by
  simp [integer64Evaluate]

/-- Clamped ADD saturates exactly on unsigned overflow. -/
theorem integer64Evaluate_add_clamp (a b c : BitVec 64) :
    integer64Evaluate .add a b c true =
      if BitVec.uaddOverflow a b then BitVec.allOnes 64 else a + b := by
  simp only [integer64Evaluate]
  bv_decide

end RjArith.Int
