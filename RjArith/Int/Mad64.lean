-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# 32x32+64 multiply-add with carry

`V_MAD_CO_U64_U32`, `V_MAD_CO_I64_I32` (and their RDNA3 spellings `V_MAD_U64_U32`,
`V_MAD_I64_I32`, and the no-carry forms `V_MAD_NC_*`): a 32-bit product added to a 64-bit
accumulator in a low/high VGPR pair, with a scalar carry mask holding bit 64 of the full sum
(unsigned carry, or the sign of the 65-bit signed sum). `mad64Lane` is one lane of
`run<Signed>`, `mad64` the Wave32 template (no DPP; the entry points reject bits 32..63 before
it), `mad64Wave64` the Wave64 template `run_wave64<Signed>` (`Dpp.wave64Halves` without half
controls: upstream passes the same controls to both halves).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:67-95 @ e74d2436
-/
namespace RjArith.Int

/-- One lane of `run<Signed>`: `sum = product + c` modulo 2^64 for the unsigned or signed 64-bit
product of `a` and `b`. Unsigned: the carry is the unsigned overflow `sum < product`, and CLAMP
saturates an overflow to `UINT64_MAX`. Signed: the carry is the sign of the 65-bit sum
(`sum[63]` xor signed overflow), and CLAMP saturates a signed overflow to `INT64_MIN` or
`INT64_MAX` by the product's sign. Returns the 64-bit result and the carry bit.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:42-71 @ e74d2436 -/
def mad64Lane (signed clamp : Bool) (a b : BitVec 32) (c : BitVec 64) : BitVec 64 × Bool :=
  let product : BitVec 64 :=
    if signed then a.signExtend 64 * b.signExtend 64 else a.setWidth 64 * b.setWidth 64
  let sum := product + c
  if signed then
    let overflow := ((product ^^^ sum) &&& (c ^^^ sum)).msb
    let co := sum.msb ^^ overflow
    (if clamp && overflow then
        (if product.msb then 0x8000000000000000 else 0x7fffffffffffffff)
      else sum, co)
  else
    let overflow := sum < product
    (if clamp && overflow then BitVec.allOnes 64 else sum, overflow)

/-- `run<Signed>` on one Wave32 (`mode` is the `uint32_t` control word): validate it with CLAMP
accepted; an empty EXEC leaves `d` and writes carry 0; otherwise every lane's result is staged,
D0 then D1 are written in active lanes, and the carry mask keeps the active lanes' bits.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:18-82 @ e74d2436 -/
def mad64 (signed : Bool) (flags : BitVec 64) (mode : BitVec 32) (exec : BitVec 32)
    (d : Vector (Vgpr 32) 2) (a b : Vgpr 32) (c : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2 × BitVec 32) := do
  validate flags (mode.setWidth 64 &&& ~~~aluClamp)
  if exec == 0 then return (d, 0)
  let clamp := mode.setWidth 64 &&& aluClamp != 0
  let lanes : Vector (BitVec 64 × Bool) 32 := Vector.ofFn fun i =>
    mad64Lane signed clamp a[i] b[i] (Wide.lane64 c i)
  return (Wide.mapExec64 exec d fun i => lanes[i].1, laneMask (fun i => lanes[i].2) &&& exec)

/-- `run_wave64<Signed>`: validate with EXEC 0, return `(d, 0)` for an empty EXEC, otherwise run
`mad64` on both halves with the same controls; the 64-bit carry is the high half's mask above
the low half's.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:86-114 @ e74d2436 -/
def mad64Wave64 (signed : Bool) (flags : BitVec 64) (mode : BitVec 32) (exec : BitVec 64)
    (d : Vector (Vgpr 64) 2) (a b : Vgpr 64) (c : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2 × BitVec 64) :=
  Dpp.wave64Halves exec (mode.setWidth 64) (d, 0)
    (fun h _ exec => mad64 signed flags mode exec (Wide.halves d h) (a.half h) (b.half h)
      (Wide.halves c h))
    fun lo hi => (Wide.ofHalves lo.1 hi.1, hi.2 ++ lo.2)

/-! ## Lane facts -/

/-- Upstream's signed widening `int64_t(av) - (int64_t(av >> 31) << 32)` is sign extension. -/
theorem mad64_signed_widening (a : BitVec 32) :
    a.setWidth 64 - ((a >>> 31).setWidth 64 <<< 32) = a.signExtend 64 := by
  bv_decide

/-- The unsigned carry is bit 64 of the 65-bit sum, for any product `p`. -/
theorem mad64_unsigned_carry (p c : BitVec 64) :
    (p + c < p) = (p.setWidth 65 + c.setWidth 65).getLsbD 64 := by
  bv_decide

/-- The signed carry is the sign of the 65-bit sum of the sign-extended product and
accumulator, for any product `p`. -/
theorem mad64_signed_carry (p c : BitVec 64) :
    ((p + c).msb ^^ ((p ^^^ (p + c)) &&& (c ^^^ (p + c))).msb) =
      (p.signExtend 65 + c.signExtend 65).msb := by
  bv_decide

/-- The carry mask bit of a lane, for any CLAMP: bit 64 of the 65-bit unsigned sum, or the sign
of the 65-bit signed sum (the product is an atom, so no multiplier is bit-blasted). -/
theorem mad64Lane_carry (clamp : Bool) (a b : BitVec 32) (c : BitVec 64) :
    (mad64Lane false clamp a b c).2 =
        ((a.setWidth 64 * b.setWidth 64).setWidth 65 + c.setWidth 65).getLsbD 64 ∧
      (mad64Lane true clamp a b c).2 =
        ((a.signExtend 64 * b.signExtend 64).signExtend 65 + c.signExtend 65).msb := by
  simp only [mad64Lane]
  generalize a.setWidth 64 * b.setWidth 64 = p
  generalize a.signExtend 64 * b.signExtend 64 = q
  cases clamp <;> simp only [Bool.false_eq_true, Bool.true_and, Bool.false_and, ↓reduceIte] <;>
    bv_decide

/-- Unsigned MAD64 with a zero accumulator is the full 64-bit product (no carry), whose words are
`V_MUL_LO_U32` and `V_MUL_HI_U32` (`integerMulLane_hi_lo`). -/
theorem mad64Lane_zero (clamp : Bool) (a b : BitVec 32) :
    mad64Lane false clamp a b 0 = (a.setWidth 64 * b.setWidth 64, false) := by
  simp [mad64Lane]

/-- Without CLAMP the result is the wrapping `product + c`. -/
theorem mad64Lane_noclamp (signed : Bool) (a b : BitVec 32) (c : BitVec 64) :
    (mad64Lane signed false a b c).1 =
      (if signed then a.signExtend 64 * b.signExtend 64 else a.setWidth 64 * b.setWidth 64) +
        c := by
  cases signed <;> simp [mad64Lane]

/-! ## Structural lemmas -/

/-- With valid controls, `mad64` is the EXEC lifting of `mad64Lane` into the D0/D1 pair, and the
carry mask holds the active lanes' carry bits (for every EXEC, empty included). -/
theorem mad64_lift (signed : Bool) (flags : BitVec 64) (mode exec : BitVec 32)
    (d : Vector (Vgpr 32) 2) (a b : Vgpr 32) (c : Vector (Vgpr 32) 2)
    (hv : validate flags (mode.setWidth 64 &&& ~~~aluClamp) = .ok ()) :
    mad64 signed flags mode exec d a b c =
      .ok (Wide.mapExec64 exec d (fun i =>
            (mad64Lane signed (mode.setWidth 64 &&& aluClamp != 0) a[i] b[i] (Wide.lane64 c i)).1),
          laneMask (fun i => (mad64Lane signed (mode.setWidth 64 &&& aluClamp != 0) a[i] b[i]
            (Wide.lane64 c i)).2) &&& exec) := by
  unfold mad64
  simp only [hv, Fin.getElem_fin, Vector.getElem_ofFn]
  by_cases he : exec = 0
  · subst he
    simp only [beq_self_eq_true, ↓reduceIte, Wide.and_zero, Wide.mapExec64_zero]
    rfl
  · have h : (exec == 0) = false := by simpa using he
    simp only [h, Bool.false_eq_true, ↓reduceIte]
    rfl

end RjArith.Int
