-- SPDX-License-Identifier: MIT
import RjArith.Core.NaN

/-!
# Floating-point formats

A `Format` describes one binary floating-point encoding: sign bit (or none), exponent and
fraction widths, bias, how the encodings outside the finite range are used (`Specials`) and
whether the zero exponent field holds subnormals. Every element format of `RjArith.ElemFormat`
that carries floating-point data has a `Format` (`Format.ofElem?`), and the generic layer
(`RjArith.Float.Unpacked`, `RjArith.Float.Round`, `RjArith.Float.Host`) works for all of them:

| Format | Fields (sign.exp.frac) | Bias | Specials | Upstream |
|---|---|---|---|---|
| `f16` | 1.5.10 | 15 | IEEE | `IeeeFormat<16>` |
| `bf16` | 1.8.7 | 127 | IEEE | |
| `f32` | 1.8.23 | 127 | IEEE | `IeeeFormat<32>` |
| `f64` | 1.11.52 | 1023 | IEEE | `IeeeFormat<64>` |
| `tf32` | 1.8.10 | 127 | IEEE | |
| `fp8E4M3` | 1.4.3 | 7 | NaN = S.1111.111, no ∞ | OCP FP8 |
| `bf8E5M2` | 1.5.2 | 15 | IEEE | OCP BF8 |
| `fp8E4M3Fnuz` | 1.4.3 | 8 | NaN = `0x80`, no ∞, no −0 | FNUZ FP8 |
| `bf8E5M2Fnuz` | 1.5.2 | 16 | NaN = `0x80`, no ∞, no −0 | FNUZ BF8 |
| `fp6E2M3`, `fp6E3M2` | 1.2.3, 1.3.2 | 1, 3 | none | OCP FP6 |
| `fp4E2M1` | 1.2.1 | 1 | none | OCP FP4 |
| `e8m0` | 0.8.0 | 127 | NaN = `0xff`, no zero | OCP scale |

IEEE binary16/32/64 come from upstream's `IeeeFormat` and `fp_format::Format`; the OCP FP8/BF8
(E4M3FN/E5M2), FNUZ (bias 8/16, sole NaN `0x80`), FP4 E2M1, FP6/BF6 and E8M0 encodings are
defined by the conversion and matrix headers and the narrowing code cited below.
Unsigned and extended-exponent variants are `Format` values with `signed := false`,
`specials := .nanAllOnes` (the all-ones exponent holds normals) or `subnormals := false`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:19-26 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/fp_format.h:16-38 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h:109,680,2124,2232,2674-2677 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:454-457 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/finite_narrow.h:4-14 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow_impl.h:23-37 @ e74d2436
-/
namespace RjArith.Float

/-- How a format uses the encodings outside its finite range. -/
inductive Specials where
  /-- IEEE 754: the all-ones exponent holds infinities (zero fraction) and NaNs (nonzero
  fraction, quiet when the fraction's top bit is set). -/
  | ieee
  /-- No infinities; the all-ones exponent holds normals, except the all-ones magnitude, which
  is the NaN of either sign (OCP FP8 E4M3 `S.1111.111`, E8M0 `0xff`). -/
  | nanAllOnes
  /-- FNUZ: no infinities and no negative zero; the encoding with only the sign bit set is the
  single NaN (`0x80`). -/
  | fnuz
  /-- No infinities and no NaN (OCP FP6, FP4). -/
  | none
  deriving DecidableEq, Repr

/-- A binary floating-point encoding: value `(-1)^s * 1.f * 2^(e - bias)` for normal exponent
fields `e`, `(-1)^s * 0.f * 2^(1 - bias)` for subnormals. -/
structure Format where
  /-- Whether the top bit is a sign bit. -/
  signed : Bool := true
  /-- Width of the exponent field. -/
  expBits : Nat
  /-- Width of the fraction field (explicit significand bits). -/
  manBits : Nat
  /-- Exponent bias. -/
  bias : Nat
  /-- How the encodings outside the finite range are used. -/
  specials : Specials := .ieee
  /-- Whether the zero exponent field holds zeros and subnormals (`false`: it is a normal
  exponent, as in E8M0). -/
  subnormals : Bool := true
  deriving DecidableEq, Repr

namespace Format

/-- 1 for signed formats, 0 for unsigned ones. -/
def signBits (f : Format) : Nat := cond f.signed 1 0

/-- Encoding width in bits. -/
def width (f : Format) : Nat := f.signBits + f.expBits + f.manBits

/-- IEEE binary16. -/
def f16 : Format := { expBits := 5, manBits := 10, bias := 15 }
/-- bfloat16. -/
def bf16 : Format := { expBits := 8, manBits := 7, bias := 127 }
/-- IEEE binary32. -/
def f32 : Format := { expBits := 8, manBits := 23, bias := 127 }
/-- IEEE binary64. -/
def f64 : Format := { expBits := 11, manBits := 52, bias := 1023 }
/-- TF32 (19 bits: the binary32 exponent with a 10-bit fraction). -/
def tf32 : Format := { expBits := 8, manBits := 10, bias := 127 }
/-- OCP FP8 E4M3: no infinities, NaN `S.1111.111`. -/
def fp8E4M3 : Format := { expBits := 4, manBits := 3, bias := 7, specials := .nanAllOnes }
/-- OCP BF8 E5M2: IEEE-style infinities and NaNs. -/
def bf8E5M2 : Format := { expBits := 5, manBits := 2, bias := 15 }
/-- FNUZ FP8 E4M3: single NaN `0x80`, no infinities, no negative zero. -/
def fp8E4M3Fnuz : Format := { expBits := 4, manBits := 3, bias := 8, specials := .fnuz }
/-- FNUZ BF8 E5M2: single NaN `0x80`, no infinities, no negative zero. -/
def bf8E5M2Fnuz : Format := { expBits := 5, manBits := 2, bias := 16, specials := .fnuz }
/-- OCP FP6 E2M3. -/
def fp6E2M3 : Format := { expBits := 2, manBits := 3, bias := 1, specials := .none }
/-- OCP FP6 E3M2. -/
def fp6E3M2 : Format := { expBits := 3, manBits := 2, bias := 3, specials := .none }
/-- OCP FP4 E2M1. -/
def fp4E2M1 : Format := { expBits := 2, manBits := 1, bias := 1, specials := .none }
/-- OCP E8M0 scale: unsigned powers of two `2^(e - 127)`, NaN `0xff`, no zero. -/
def e8m0 : Format :=
  { signed := false, expBits := 8, manBits := 0, bias := 127, specials := .nanAllOnes,
    subnormals := false }

/-- Whether `f` is the signed IEEE format with subnormals of exponent width `e`, fraction width
`m` and bias `b`, by comparing fields: the compiled fast paths for `f32`, `f16` and `bf16` test
this (`eq_of_isIeee`) instead of the derived `DecidableEq`, which costs about 60 instructions. -/
@[inline] def isIeee (f : Format) (e m b : Nat) : Bool :=
  f.manBits == m && f.expBits == e && f.bias == b && f.signed && f.specials == .ieee &&
    f.subnormals

theorem eq_of_isIeee {f : Format} {e m b : Nat} (h : f.isIeee e m b = true) :
    f = { expBits := e, manBits := m, bias := b } := by
  obtain ⟨signed, e', m', b', sp, sub⟩ := f
  simp only [isIeee, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
  subst_vars
  rfl

/-- The `Format` of an element format of NaN freedom; `none` for `int` and for `fp6`, whose
`ElemFormat` does not say which of E2M3 and E3M2 it is (neither has a NaN). -/
def ofElem? : ElemFormat → Option Format
  | .f16 => some f16
  | .bf16 => some bf16
  | .f32 => some f32
  | .f64 => some f64
  | .fp8E4M3 => some fp8E4M3
  | .bf8E5M2 => some bf8E5M2
  | .fp8E4M3Fnuz => some fp8E4M3Fnuz
  | .bf8E5M2Fnuz => some bf8E5M2Fnuz
  | .fp6 => none
  | .fp4 => some fp4E2M1
  | .int => none

/-! ## Fields -/

/-- The all-ones exponent field. -/
def expAllOnes (f : Format) : Nat := 2 ^ f.expBits - 1

/-- `2^manBits`: the implicit leading significand bit of normals. -/
def hidden (f : Format) : Nat := 2 ^ f.manBits

/-- The magnitude mask: every bit below the sign. -/
def magMask (f : Format) : Nat := 2 ^ (f.expBits + f.manBits) - 1

/-- The sign bit of the encoding (`0` for unsigned formats). -/
def signMask (f : Format) : Nat := cond f.signed (2 ^ (f.expBits + f.manBits)) 0

/-- The quiet bit of IEEE NaNs: the fraction's top bit (`0` without a fraction). -/
def quietMask (f : Format) : Nat := if f.manBits = 0 then 0 else 2 ^ (f.manBits - 1)

/-- Whether an encoding is negative (sign bit set). -/
def neg (f : Format) (x : BitVec f.width) : Bool := f.signed && x.toNat ≥ 2 ^ (f.expBits + f.manBits)

/-- The magnitude bits of an encoding (exponent and fraction fields). -/
def mag (f : Format) (x : BitVec f.width) : Nat := x.toNat % 2 ^ (f.expBits + f.manBits)

/-- The biased exponent field. -/
def expField (f : Format) (x : BitVec f.width) : Nat := f.mag x / 2 ^ f.manBits

/-- The fraction field. -/
def fracField (f : Format) (x : BitVec f.width) : Nat := x.toNat % 2 ^ f.manBits

/-! Compiled code reads the fields without dividing: the `@[csimp]` theorems below replace `mag`,
`expField` and `fracField` (which stay the specification) by a test and subtraction, a shift and
a mask (`2 ^ n` itself compiles to a table read, `RjArith.Core.BitVecRuntime`). -/

theorem width_le (f : Format) : f.width ≤ f.expBits + f.manBits + 1 := by
  unfold width signBits; cases f.signed <;> simp only [Bool.cond_false, Bool.cond_true] <;> omega

/-- `mag` without division: an encoding is below `2 ^ (expBits + manBits + 1)`. -/
def magImpl (f : Format) (x : BitVec f.width) : Nat :=
  if x.toNat < 2 ^ (f.expBits + f.manBits) then x.toNat else x.toNat - 2 ^ (f.expBits + f.manBits)

@[csimp] theorem mag_csimp : @mag = @magImpl := by
  funext f x
  unfold mag magImpl
  split
  · exact Nat.mod_eq_of_lt ‹_›
  · have hw : 2 ^ f.width ≤ 2 ^ (f.expBits + f.manBits) * 2 := by
      rw [← Nat.pow_succ]; exact Nat.pow_le_pow_right (by decide) (width_le f)
    have hx := x.isLt
    rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]

/-- `expField` with a shift. -/
def expFieldImpl (f : Format) (x : BitVec f.width) : Nat := f.mag x >>> f.manBits

@[csimp] theorem expField_csimp : @expField = @expFieldImpl := by
  funext f x; simp only [expField, expFieldImpl, Nat.shiftRight_eq_div_pow]

/-- `fracField` with a mask. -/
def fracFieldImpl (f : Format) (x : BitVec f.width) : Nat := x.toNat &&& (2 ^ f.manBits - 1)

@[csimp] theorem fracField_csimp : @fracField = @fracFieldImpl := by
  funext f x; simp only [fracField, fracFieldImpl, Nat.and_two_pow_sub_one_eq_mod]

/-- The encoding with sign `neg` and magnitude bits `mag` (`mag` below `2^(expBits+manBits)`;
the sign is dropped for unsigned formats). -/
def encode (f : Format) (neg : Bool) (mag : Nat) : BitVec f.width :=
  BitVec.ofNat f.width ((if neg then f.signMask else 0) + mag % 2 ^ (f.expBits + f.manBits))

/-- The smallest normal unbiased exponent (`1 - bias`; `-bias` without subnormals). -/
def emin (f : Format) : Int := (cond f.subnormals 1 0 : Int) - f.bias

/-- The magnitude encoding of the largest finite value. -/
def maxFiniteMag (f : Format) : Nat :=
  match f.specials with
  | .ieee => f.expAllOnes * 2 ^ f.manBits - 1
  | .nanAllOnes => f.magMask - 1
  | .fnuz | .none => f.magMask

/-- Whether the format has infinities. -/
def hasInf (f : Format) : Bool := f.specials == .ieee

/-- Whether the format has a NaN encoding: IEEE formats with a fraction field, the `nanAllOnes`
formats and signed FNUZ formats. `specials := .none`, an IEEE format without fraction bits (its
all-ones exponent holds only infinities) and an unsigned FNUZ format (no sign bit for the `0x80`
NaN) have none; every predefined format but FP6 and FP4 has one. -/
def hasNaN (f : Format) : Bool :=
  match f.specials with
  | .ieee => f.manBits != 0
  | .nanAllOnes => true
  | .fnuz => f.signed
  | .none => false

/-- Whether the format has a zero (formats without subnormals, such as E8M0, have none). -/
def hasZero (f : Format) : Bool := f.subnormals

/-- Whether the format has a negative zero. -/
def hasNegZero (f : Format) : Bool := f.signed && f.specials != .fnuz && f.subnormals

end Format

/-! ## Width facts -/

theorem Format.width_f16 : Format.f16.width = 16 := rfl
theorem Format.width_bf16 : Format.bf16.width = 16 := rfl
theorem Format.width_f32 : Format.f32.width = 32 := rfl
theorem Format.width_f64 : Format.f64.width = 64 := rfl
theorem Format.width_tf32 : Format.tf32.width = 19 := rfl
theorem Format.width_fp8 : Format.fp8E4M3.width = 8 ∧ Format.bf8E5M2.width = 8 ∧
    Format.fp8E4M3Fnuz.width = 8 ∧ Format.bf8E5M2Fnuz.width = 8 := ⟨rfl, rfl, rfl, rfl⟩
theorem Format.width_small : Format.fp6E2M3.width = 6 ∧ Format.fp6E3M2.width = 6 ∧
    Format.fp4E2M1.width = 4 ∧ Format.e8m0.width = 8 := ⟨rfl, rfl, rfl, rfl⟩

/-- Every format of `ofElem?` has the element format's width. -/
theorem Format.ofElem?_width : ∀ e : ElemFormat, ∀ f, Format.ofElem? e = some f → f.width = e.width := by
  intro e f h
  cases e <;> simp [Format.ofElem?] at h <;> subst h <;> rfl

/-- Largest finite values of the 8-bit formats: OCP E4M3 448 (`0x7e`), BF8 57344 (`0x7b`), FNUZ
`0x7f`. -/
theorem Format.maxFiniteMag_boundaries :
    Format.f32.maxFiniteMag = 0x7f7fffff ∧ Format.f16.maxFiniteMag = 0x7bff ∧
    Format.f64.maxFiniteMag = 0x7fefffffffffffff ∧ Format.fp8E4M3.maxFiniteMag = 0x7e ∧
    Format.bf8E5M2.maxFiniteMag = 0x7b ∧ Format.fp8E4M3Fnuz.maxFiniteMag = 0x7f ∧
    Format.fp4E2M1.maxFiniteMag = 0x7 ∧ Format.e8m0.maxFiniteMag = 0xfe := by
  decide +kernel

end RjArith.Float
