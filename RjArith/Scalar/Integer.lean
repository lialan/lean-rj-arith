-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar integer arithmetic (`scalar_integer.cpp`)

Additions and subtractions with SCC carry, borrow or signed overflow, absolute values, min/max
with SCC as the comparison, multiplications, 64-bit additions, the `*K` immediate forms and the
sign extensions. Each kernel returns `d` (and SCC where the instruction writes it) exactly as
upstream computes them; the RDNA3 spellings (`S_ADD_U32`, `S_ADDC_U32`, `S_ADDK_I32`, ...)
forward to the RDNA4 kernels after the same prologue.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:1-526 @ e74d2436
-/
namespace RjArith.Scalar

/-- `S_ADD_CO_U32`: the 64-bit sum `uint64_t(a) + b`; `d` is its low word and SCC its high word
(the carry out).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:19-36 @ e74d2436 -/
def addCoU32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let wide : BitVec 64 := a.setWidth 64 + b.setWidth 64
  (wide.setWidth 32, (wide >>> 32).setWidth 32)

/-- `S_SUB_CO_U32`: `d = a - b`, SCC is the borrow `a < b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:40-56 @ e74d2436 -/
def subCoU32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  (a - b, scc (a.ult b))

/-- `S_ADD_CO_I32`: `d = a + b`, SCC is signed overflow `(~(a ^ b) & (a ^ d)) >> 31`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:60-76 @ e74d2436 -/
def addCoI32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let r := a + b
  (r, (~~~(a ^^^ b) &&& (a ^^^ r)) >>> 31)

/-- `S_SUB_CO_I32`: `d = a - b`, SCC is signed overflow `((a ^ b) & (a ^ d)) >> 31`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:80-96 @ e74d2436 -/
def subCoI32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let r := a - b
  (r, ((a ^^^ b) &&& (a ^^^ r)) >>> 31)

/-- `S_ADD_CO_CI_U32`: the 64-bit sum `uint64_t(a) + b + (input_scc & 1)`; `d` is its low word,
SCC its high word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:100-117 @ e74d2436 -/
def addCoCiU32 (a b sccIn : BitVec 32) : BitVec 32 × BitVec 32 :=
  let wide : BitVec 64 := a.setWidth 64 + b.setWidth 64 + (sccIn &&& 1).setWidth 64
  (wide.setWidth 32, (wide >>> 32).setWidth 32)

/-- `S_SUB_CO_CI_U32`: the 64-bit subtrahend `uint64_t(b) + (input_scc & 1)`;
`d = a - uint32_t(subtrahend)`, SCC is `uint64_t(a) < subtrahend`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:121-138 @ e74d2436 -/
def subCoCiU32 (a b sccIn : BitVec 32) : BitVec 32 × BitVec 32 :=
  let subtrahend : BitVec 64 := b.setWidth 64 + (sccIn &&& 1).setWidth 64
  (a - subtrahend.setWidth 32, scc ((a.setWidth 64).ult subtrahend))

/-- `S_ABS_I32`: `d = a & 0x80000000 ? 0 - a : a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:142-158 @ e74d2436 -/
def absI32 (a : BitVec 32) : BitVec 32 × BitVec 32 :=
  withScc (if a &&& 0x80000000 != 0 then 0 - a else a)

/-- `S_ABSDIFF_I32`: the absolute value of the wrapped difference `a - b` (the subtraction wraps
before ABS), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:162-179 @ e74d2436 -/
def absdiffI32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let difference := a - b
  withScc (if difference &&& 0x80000000 != 0 then 0 - difference else difference)

/-- `S_MIN_I32`: SCC is `(a ^ 0x80000000) < (b ^ 0x80000000)` (signed `a < b`), `d = SCC ? a : b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:183-199 @ e74d2436 -/
def minI32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let cc := (a ^^^ 0x80000000).ult (b ^^^ 0x80000000)
  (if cc then a else b, scc cc)

/-- `S_MIN_U32`: SCC is `a < b`, `d = SCC ? a : b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:203-219 @ e74d2436 -/
def minU32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let cc := a.ult b
  (if cc then a else b, scc cc)

/-- `S_MAX_I32`: SCC is `(a ^ 0x80000000) > (b ^ 0x80000000)` (signed `a > b`), `d = SCC ? a : b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:223-239 @ e74d2436 -/
def maxI32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let cc := (b ^^^ 0x80000000).ult (a ^^^ 0x80000000)
  (if cc then a else b, scc cc)

/-- `S_MAX_U32`: SCC is `a > b`, `d = SCC ? a : b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:243-259 @ e74d2436 -/
def maxU32 (a b : BitVec 32) : BitVec 32 × BitVec 32 :=
  let cc := b.ult a
  (if cc then a else b, scc cc)

/-- `S_MUL_I32`: the low word of the product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:263-278 @ e74d2436 -/
def mulI32 (a b : BitVec 32) : BitVec 32 := a * b

/-- `S_MUL_HI_U32`: the high word of the unsigned 64-bit product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:282-297 @ e74d2436 -/
def mulHiU32 (a b : BitVec 32) : BitVec 32 :=
  ((a.setWidth 64 * b.setWidth 64) >>> 32).setWidth 32

/-- `extend_integer<32, true>`: `int64_t(value) - ((value & sign) ? 1 << 32 : 0)`, the signed
value of a word as a 64-bit two's complement word.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:50-64 @ e74d2436 -/
def extendSigned32 (a : BitVec 32) : BitVec 64 :=
  a.setWidth 64 - (if a &&& 0x80000000 != 0 then 0x100000000 else 0)

/-- `S_MUL_HI_I32`: the high word of the signed 64-bit product of the sign-extended operands
(`uint64_t(x * y) >> 32`; the product of two 32-bit signed values fits in 64 bits, so the
two's complement product is exact).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:301-318 @ e74d2436 -/
def mulHiI32 (a b : BitVec 32) : BitVec 32 :=
  ((extendSigned32 a * extendSigned32 b) >>> 32).setWidth 32

/-- `S_ADD_NC_U64`: the 64-bit sum, no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:322-337 @ e74d2436 -/
def addNcU64 (a b : BitVec 64) : BitVec 64 := a + b

/-- `S_SUB_NC_U64`: the 64-bit difference, no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:341-356 @ e74d2436 -/
def subNcU64 (a b : BitVec 64) : BitVec 64 := a - b

/-- `S_MUL_U64`: the low 64 bits of the product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:360-375 @ e74d2436 -/
def mulU64 (a b : BitVec 64) : BitVec 64 := a * b

/-- `S_ADDK_CO_I32`: `d = old d + signed immediate`, SCC is signed overflow as in
`S_ADD_CO_I32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:379-396 @ e74d2436 -/
def addkCoI32 (d : BitVec 32) (imm : BitVec 16) : BitVec 32 × BitVec 32 :=
  let a := d
  let b := signedImmediate imm
  let r := a + b
  (r, (~~~(a ^^^ b) &&& (a ^^^ r)) >>> 31)

/-- `S_MULK_I32`: `d = old d * signed immediate`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:400-416 @ e74d2436 -/
def mulkI32 (d : BitVec 32) (imm : BitVec 16) : BitVec 32 := d * signedImmediate imm

/-- `S_SEXT_I32_I8`: `sign_extend_word<8>`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:420-433 @ e74d2436 -/
def sextI32I8 (a : BitVec 32) : BitVec 32 := signExtendWord 8 a

/-- `S_SEXT_I32_I16`: `sign_extend_word<16>`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:437-450 @ e74d2436 -/
def sextI32I16 (a : BitVec 32) : BitVec 32 := signExtendWord 16 a

/-! ## Lemmas for combining (all inputs, by `bv_decide`) -/

/-- `S_ADD_CO_U32`/`S_ADD_U32`: `d` is the wrapped sum and SCC the unsigned carry, which is
`d < a`. -/
theorem addCoU32_eq (a b : BitVec 32) :
    addCoU32 a b = (a + b, scc (BitVec.uaddOverflow a b)) ∧
      (addCoU32 a b).2 = scc ((a + b).ult a) := by
  simp only [addCoU32, scc, Prod.mk.injEq]
  bv_decide

/-- `S_ADD_CO_I32`/`S_ADD_I32`: SCC is signed overflow (`BitVec.saddOverflow`). -/
theorem addCoI32_eq (a b : BitVec 32) : addCoI32 a b = (a + b, scc (BitVec.saddOverflow a b)) := by
  simp only [addCoI32, scc, Prod.mk.injEq]
  bv_decide

/-- `S_SUB_CO_I32`/`S_SUB_I32`: SCC is signed overflow (`BitVec.ssubOverflow`). -/
theorem subCoI32_eq (a b : BitVec 32) : subCoI32 a b = (a - b, scc (BitVec.ssubOverflow a b)) := by
  simp only [subCoI32, scc, Prod.mk.injEq]
  bv_decide

/-- A 64-bit addition split into `S_ADD_U32` on the low words and `S_ADDC_U32` on the high words,
chained through SCC, is the 64-bit sum (`S_ADD_NC_U64`); the final SCC is the 64-bit carry. -/
theorem add64_chain (alo ahi blo bhi : BitVec 32) :
    let lo := addCoU32 alo blo
    let hi := addCoCiU32 ahi bhi lo.2
    hi.1 ++ lo.1 = addNcU64 (ahi ++ alo) (bhi ++ blo) ∧
      hi.2 = scc (BitVec.uaddOverflow (ahi ++ alo) (bhi ++ blo)) := by
  simp only [addCoU32, addCoCiU32, addNcU64, scc]
  bv_decide

/-- A 64-bit subtraction split into `S_SUB_U32` and `S_SUBB_U32` chained through SCC is the
64-bit difference (`S_SUB_NC_U64`); the final SCC is the 64-bit borrow. -/
theorem sub64_chain (alo ahi blo bhi : BitVec 32) :
    let lo := subCoU32 alo blo
    let hi := subCoCiU32 ahi bhi lo.2
    hi.1 ++ lo.1 = subNcU64 (ahi ++ alo) (bhi ++ blo) ∧
      hi.2 = scc ((ahi ++ alo).ult (bhi ++ blo)) := by
  simp only [subCoU32, subCoCiU32, subNcU64, scc]
  bv_decide

/-- With carry-in 0, `S_ADD_CO_CI_U32` is `S_ADD_CO_U32` and `S_SUB_CO_CI_U32` is
`S_SUB_CO_U32`; only bit 0 of the incoming SCC word is read. -/
theorem coCi_zero (a b s : BitVec 32) :
    addCoCiU32 a b (s &&& ~~~1) = addCoU32 a b ∧ subCoCiU32 a b (s &&& ~~~1) = subCoU32 a b := by
  simp only [addCoCiU32, addCoU32, subCoCiU32, subCoU32, scc, Prod.mk.injEq]
  bv_decide

/-- Min and max are the signed and unsigned selections, SCC the strict comparison. -/
theorem minmax_eq (a b : BitVec 32) :
    minI32 a b = (if a.slt b then a else b, scc (a.slt b)) ∧
      maxI32 a b = (if b.slt a then a else b, scc (b.slt a)) ∧
      minU32 a b = (if a.ult b then a else b, scc (a.ult b)) ∧
      maxU32 a b = (if b.ult a then a else b, scc (b.ult a)) := by
  simp only [minI32, maxI32, minU32, maxU32, scc, Prod.mk.injEq]
  bv_decide

/-- `S_ABSDIFF_I32 a 0` is `S_ABS_I32 a`. -/
theorem absdiff_zero (a : BitVec 32) : absdiffI32 a 0 = absI32 a := by
  simp only [absdiffI32, absI32, withScc, scc, Prod.mk.injEq]
  bv_decide

/-- `extend_integer<32, true>` is sign extension. -/
theorem extendSigned32_eq (a : BitVec 32) : extendSigned32 a = a.signExtend 64 := by
  unfold extendSigned32
  bv_decide

/-- `S_MUL_HI_I32` is the high word of the product of the sign-extended operands, and
`S_MUL_HI_U32` the high word of the product of the zero-extended operands; with `S_MUL_I32` they
form the full unsigned 64-bit product. -/
theorem mulHi_eq (a b : BitVec 32) :
    mulHiI32 a b = ((a.signExtend 64 * b.signExtend 64) >>> 32).setWidth 32 ∧
      mulHiU32 a b ++ mulI32 a b = a.setWidth 64 * b.setWidth 64 := by
  refine ⟨by simp only [mulHiI32, extendSigned32_eq], ?_⟩
  simp only [mulHiU32, mulI32]
  bv_decide

/-- `S_ADDK_CO_I32` is `S_ADD_CO_I32` with the sign-extended immediate, and `S_MULK_I32` is
`S_MUL_I32` with it. -/
theorem kForms_eq (d : BitVec 32) (imm : BitVec 16) :
    addkCoI32 d imm = addCoI32 d (imm.signExtend 32) ∧ mulkI32 d imm = mulI32 d (imm.signExtend 32) := by
  simp [addkCoI32, addCoI32, mulkI32, mulI32, signedImmediate_eq]

end RjArith.Scalar
