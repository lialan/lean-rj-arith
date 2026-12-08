-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Sums of absolute differences

`V_SAD_U8`, `V_SAD_HI_U8`, `V_SAD_U16`, `V_SAD_U32`, `V_MSAD_U8` (one VGPR per operand) and the
quad forms `V_QSAD_PK_U16_U8`, `V_MQSAD_PK_U16_U8` (A and C/D are VGPR pairs, results packed in
halfwords) and `V_MQSAD_U32_U8` (A a pair, C/D four VGPRs). `sadDifference` is `difference<Bits,
Masked>`, `sadLane` the per-lane body of `sad<Op>`, `sad` the Wave32 template (DPP routes A
through `execute_dpp` for the single forms; the quad forms reject bits 32..63), `sadWave64` the
Wave64 template `sad_wave64<Op>` (`Dpp.wave64Halves`). Operand shapes depend on the operation
(`SadOp.inputs`, `SadOp.outputs`), as in upstream's `sad<Op>`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:183-249 @ e74d2436
-/
namespace RjArith.Int

/-- `Sad`: the SAD operation.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.h:14 @ e74d2436 -/
inductive SadOp where
  | u8
  | highU8
  | u16
  | u32
  | maskedU8
  | quadU16
  | maskedQuadU16
  | maskedQuadU32
  deriving DecidableEq, Repr

/-- `sad_quad`: a quad of overlapping byte windows over a two-VGPR A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad_impl.h:13 @ e74d2436 -/
def SadOp.quad : SadOp → Bool
  | .quadU16 | .maskedQuadU16 | .maskedQuadU32 => true
  | _ => false

/-- `sad_packed`: results packed into 16-bit halves.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad_impl.h:16 @ e74d2436 -/
def SadOp.packed : SadOp → Bool
  | .quadU16 | .maskedQuadU16 => true
  | _ => false

/-- `sad_masked`: zero B fields contribute nothing.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad_impl.h:19-21 @ e74d2436 -/
def SadOp.masked : SadOp → Bool
  | .maskedU8 | .maskedQuadU16 | .maskedQuadU32 => true
  | _ => false

/-- `sad_outputs`: destination (and C) VGPRs.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad_impl.h:24 @ e74d2436 -/
def SadOp.outputs : SadOp → Nat
  | .maskedQuadU32 => 4
  | .quadU16 | .maskedQuadU16 => 2
  | _ => 1

/-- VGPRs of A: two for the quad forms, else one.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:124 @ e74d2436 -/
def SadOp.inputs : SadOp → Nat
  | .quadU16 | .maskedQuadU16 | .maskedQuadU32 => 2
  | _ => 1

/-- `V_SAD_HI_U8`: the sum is shifted into the high half.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:88-90 @ e74d2436 -/
def SadOp.high : SadOp → Bool
  | .highU8 => true
  | _ => false

/-- Field width of the differences: 32 for `V_SAD_U32`, 16 for `V_SAD_U16`, else bytes.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:72-74 @ e74d2436 -/
def SadOp.bits : SadOp → Nat
  | .u32 => 32
  | .u16 => 16
  | _ => 8

theorem SadOp.inputs_pos (op : SadOp) : 0 < op.inputs := by
  cases op <;> decide

/-- `difference<Bits, Masked>`: the sum over the `32 / bits` fields of `|a_f - b_f|`, skipping
fields whose B value is zero when masked; wraps modulo 2^32 (only `V_SAD_U32` can wrap).
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:21-32 @ e74d2436 -/
def sadDifference (bits : Nat) (masked : Bool) (a b : BitVec 32) : BitVec 32 :=
  let fieldMask : BitVec 32 := BitVec.allOnes 32 >>> (32 - bits)
  (List.range (32 / bits)).foldl (fun sum field =>
    let x := (a >>> (field * bits)) &&& fieldMask
    let y := (b >>> (field * bits)) &&& fieldMask
    if !masked || y != 0 then sum + (if y < x then x - y else y - x) else sum) 0

/-- Output VGPR `r` of one lane of `sad<Op>`. `source` is A (the quad forms: `a[1]:a[0]`), and
window `w` compares bytes `w .. w + 3` of it with `b`; `V_SAD_HI_U8` shifts the sum left by 16.
Packed forms: VGPR `r` holds windows `2r` (low half) and `2r + 1` (high half), each the sum plus
the corresponding halfword of `c[r]`, saturated to `0xffff` with CLAMP or else truncated to 16
bits. Other forms: VGPR `r` is window `r` plus `c[r]` in 64 bits, saturated to `UINT32_MAX` with
CLAMP or else truncated.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:78-101 @ e74d2436 -/
def sadLane (op : SadOp) (clamp : Bool) (source : BitVec 64) (b : BitVec 32)
    (c : Fin op.outputs → BitVec 32) (r : Fin op.outputs) : BitVec 32 :=
  let windowSum (w : Nat) : BitVec 32 :=
    let sum := sadDifference op.bits op.masked ((source >>> (8 * w)).extractLsb' 0 32) b
    if op.high then sum <<< 16 else sum
  if op.packed then
    let half (w shift : Nat) : BitVec 32 :=
      let value := windowSum w + ((c r >>> shift) &&& 0xffff)
      let value := if clamp then ArithBits.uminimum value 0xffff else value &&& 0xffff
      value <<< shift
    half (2 * r.val) 0 ||| half (2 * r.val + 1) 16
  else
    let value : BitVec 64 := (windowSum r.val).setWidth 64 + (c r).setWidth 64
    (if clamp then ArithBits.uminimum value Wide.uint32Max else value).extractLsb' 0 32

/-- `sad<Op>` on one Wave32. With bits 32..63 set the quad forms fail and the single forms run
through `execute_dpp` (`Dpp.dispatch`, routing A); the low 32 bits are validated with CLAMP
accepted; an empty EXEC changes nothing; otherwise every lane's outputs are staged and written
VGPR by VGPR in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:36-111 @ e74d2436 -/
def sad (op : SadOp) (flags mode : BitVec 64) (exec : BitVec 32) (d : Vector (Vgpr 32) op.outputs)
    (a : Vector (Vgpr 32) op.inputs) (b : Vgpr 32) (c : Vector (Vgpr 32) op.outputs) :
    Except RjError (Vector (Vgpr 32) op.outputs) :=
  if mode >>> 32 != 0 && op.quad then .error .invalidFlags
  else
    Dpp.dispatch exec mode (a[0]'op.inputs_pos) fun mode exec a0 => do
      validate flags (mode &&& ~~~aluClamp)
      if exec == 0 then return d
      let clamp := mode &&& aluClamp != 0
      return Wide.mapExecRegs exec d fun i =>
        let source : BitVec 64 := (if h : 1 < op.inputs then (a[1]'h)[i] else 0) ++ a0[i]
        Vector.ofFn (sadLane op clamp source b[i] fun r => c[r][i])

/-- `sad_wave64<Op>`: validate all controls with EXEC 0, keep `d` for an empty EXEC, then run
`sad` on both halves, each with its own two DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:114-149 @ e74d2436 -/
def sadWave64 (op : SadOp) (flags mode exec : BitVec 64) (d : Vector (Vgpr 64) op.outputs)
    (a : Vector (Vgpr 64) op.inputs) (b : Vgpr 64) (c : Vector (Vgpr 64) op.outputs) :
    Except RjError (Vector (Vgpr 64) op.outputs) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => sad op flags mode exec (Wide.halves d h) (Wide.halves a h) (b.half h)
      (Wide.halves c h))
    Wide.ofHalves

/-! ## Lane facts (all inputs, by `bv_decide`) -/

/-- The 32-bit difference is the absolute difference. -/
theorem sadDifference_u32 (a b : BitVec 32) :
    sadDifference 32 false a b = if b < a then a - b else b - a := by
  simp only [sadDifference, List.range, List.range.loop, List.foldl]
  bv_decide

/-- A byte SAD of equal operands is zero. -/
theorem sadDifference_u8_self (a : BitVec 32) : sadDifference 8 false a a = 0 := by
  simp only [sadDifference, List.range, List.range.loop, List.foldl]
  bv_decide

/-- A byte SAD is at most `4 * 255`. -/
theorem sadDifference_u8_le (a b : BitVec 32) : sadDifference 8 false a b ≤ 1020 := by
  simp only [sadDifference, List.range, List.range.loop, List.foldl]
  bv_decide

end RjArith.Int
