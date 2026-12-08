-- SPDX-License-Identifier: MIT
import RjArith.Float.Format
import RjArith.Float.Exact

/-!
# Decoding, classification and encoding

`Format.decode` turns an encoding into a `Value`: a finite `Exact` value (zeros keep their sign),
a signed infinity, or a NaN with its sign, quiet bit and payload (the fraction field). Classes
(`Class`: zero, subnormal, normal, infinite, quiet NaN, signaling NaN), the special encodings
(signed zeros, infinities, largest finite values, canonical NaNs), input flushing of subnormals
and NaN propagation rules (`NaNRule`) are defined here for every `Format`.

FNUZ formats have one NaN, which counts as quiet; the OCP E4M3 NaN `S.1111.111` has its fraction's
top bit set and counts as quiet too. Formats without subnormals (E8M0) decode a zero exponent field
as a normal.
Upstream: emulation/rocjitsu/lib/arith/src/fp/selection_bits.h:17-35 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:27-43 @ e74d2436
-/
namespace RjArith.Float

/-- IEEE 754 classes of an encoding. -/
inductive Class where
  | zero
  | subnormal
  | normal
  | infinite
  | quietNaN
  | signalingNaN
  deriving DecidableEq, Repr

/-- A decoded encoding. -/
inductive Value where
  /-- A finite value (zeros included, with their sign). -/
  | finite (x : Exact)
  /-- An infinity. -/
  | inf (neg : Bool)
  /-- A NaN: sign, quiet bit, payload (the fraction field). -/
  | nan (neg quiet : Bool) (payload : Nat)
  deriving DecidableEq, Repr

namespace Format

/-- Whether an encoding is a NaN. -/
def isNaN (f : Format) (x : BitVec f.width) : Bool :=
  match f.specials with
  | .ieee => f.expField x == f.expAllOnes && f.fracField x != 0
  | .nanAllOnes => f.mag x == f.magMask
  | .fnuz => f.neg x && f.mag x == 0
  | .none => false

/-- Whether an encoding is an infinity. -/
def isInf (f : Format) (x : BitVec f.width) : Bool :=
  f.specials == .ieee && f.expField x == f.expAllOnes && f.fracField x == 0

/-- Whether an encoding is a zero. -/
def isZero (f : Format) (x : BitVec f.width) : Bool :=
  f.subnormals && f.mag x == 0 && !f.isNaN x

/-- Whether an encoding is subnormal (nonzero with a zero exponent field). -/
def isSubnormal (f : Format) (x : BitVec f.width) : Bool :=
  f.subnormals && f.expField x == 0 && f.fracField x != 0

/-- Whether an encoding is finite (not infinite and not NaN). -/
def isFinite (f : Format) (x : BitVec f.width) : Bool := !f.isNaN x && !f.isInf x

/-- Whether a NaN is signaling: an IEEE NaN whose fraction's top bit is clear. -/
def isSignaling (f : Format) (x : BitVec f.width) : Bool :=
  f.specials == .ieee && f.isNaN x && f.fracField x < f.quietMask

/-- The class of an encoding. -/
def classify (f : Format) (x : BitVec f.width) : Class :=
  if f.isNaN x then (if f.isSignaling x then .signalingNaN else .quietNaN)
  else if f.isInf x then .infinite
  else if f.isZero x then .zero
  else if f.isSubnormal x then .subnormal
  else .normal

/-- The finite value of an encoding that is neither NaN nor infinite (garbage otherwise):
`0.f * 2^emin` for subnormals and zeros, `1.f * 2^(e - bias)` for normals. -/
def finiteValue (f : Format) (x : BitVec f.width) : Exact :=
  let e := f.expField x
  let m := f.fracField x
  if f.subnormals && e = 0 then ⟨f.neg x, m, f.emin - f.manBits⟩
  else ⟨f.neg x, f.hidden + m, (e : Int) - f.bias - f.manBits⟩

/-- Decode an encoding. A NaN's quiet flag agrees with `classify` (`!isSignaling`): IEEE NaNs are
quiet when the fraction's top bit is set, the FNUZ and `nanAllOnes` NaNs are always quiet. -/
def decode (f : Format) (x : BitVec f.width) : Value :=
  if f.isNaN x then .nan (f.neg x) (!f.isSignaling x) (f.fracField x)
  else if f.isInf x then .inf (f.neg x)
  else .finite (f.finiteValue x)

/-- The finite value of an encoding, `none` for infinities and NaNs. -/
def toExact? (f : Format) (x : BitVec f.width) : Option Exact :=
  if f.isFinite x then some (f.finiteValue x) else Option.none

/-! ## Special encodings -/

/-- The zero of sign `neg` (`+0` when the format has no negative zero). Only meaningful when
`hasZero`: without one (E8M0) this is the encoding of the smallest normal, and `round` never
delivers it as a zero. -/
def zeroBits (f : Format) (neg : Bool) : BitVec f.width := f.encode (neg && f.hasNegZero) 0

/-- The infinity of sign `neg` (IEEE formats). -/
def infBits (f : Format) (neg : Bool) : BitVec f.width := f.encode neg (f.expAllOnes * f.hidden)

/-- The largest finite value of sign `neg`. -/
def maxFiniteBits (f : Format) (neg : Bool) : BitVec f.width := f.encode neg f.maxFiniteMag

/-- The largest finite value as an `Exact`. -/
def maxFinite (f : Format) : Exact := f.finiteValue (f.maxFiniteBits false)

/-- `maxFinite` as compiled (`maxFinite_csimp`): constants for FP32, FP64, FP16 and BF16. -/
def maxFiniteImpl (f : Format) : Exact :=
  if f = .f32 then ⟨false, 0xffffff, 104⟩
  else if f = .f64 then ⟨false, 0x1fffffffffffff, 971⟩
  else if f = .f16 then ⟨false, 0x7ff, 5⟩
  else if f = .bf16 then ⟨false, 0xff, 120⟩
  else f.maxFinite

@[csimp] theorem maxFinite_csimp : @maxFinite = @maxFiniteImpl := by
  funext f
  unfold maxFiniteImpl
  repeat' split
  all_goals first | rfl | (subst_vars; decide +kernel)

/-- The smallest normal magnitude `2^emin`. -/
def minNormal (f : Format) : Exact := .pow2 f.emin

/-- The canonical NaN of sign `neg`: IEEE all-ones exponent with only the quiet bit
(`0x7fc00000`, or `0xffc00000` negative), the all-ones magnitude of `nanAllOnes` formats, the
FNUZ `0x80`. A format without NaN (`hasNaN` false: `specials := .none`, an IEEE format without
fraction bits, an unsigned FNUZ format) gives its largest finite value of sign `neg`, which is not
a NaN: `RjArith.Float.round` reports that case as `Rounded.missingNaN`, and overflow uses it as
the saturated value. -/
def nanBits (f : Format) (neg : Bool) : BitVec f.width :=
  if !f.hasNaN then f.maxFiniteBits neg
  else match f.specials with
    | .ieee => f.encode neg (f.expAllOnes * f.hidden + f.quietMask)
    | .nanAllOnes => f.encode neg f.magMask
    | .fnuz => f.encode true 0
    | .none => f.maxFiniteBits neg

/-- Set the quiet bit of an IEEE NaN (any other encoding is returned unchanged). -/
def quiet (f : Format) (x : BitVec f.width) : BitVec f.width :=
  if f.specials == .ieee && f.isNaN x then x ||| BitVec.ofNat f.width f.quietMask else x

/-- Flip the sign bit (`NEG`; unsigned formats are unchanged). -/
def negBits (f : Format) (x : BitVec f.width) : BitVec f.width :=
  x ^^^ BitVec.ofNat f.width f.signMask

/-- Clear the sign bit (`ABS`). -/
def absBits (f : Format) (x : BitVec f.width) : BitVec f.width :=
  x &&& ~~~(BitVec.ofNat f.width f.signMask)

/-- Replace a subnormal by a zero, of the same sign (`keepSign`, as `alu_input_bits` does) or
positive.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:34-36 @ e74d2436 -/
def flushSubnormal (f : Format) (x : BitVec f.width) (keepSign : Bool := true) : BitVec f.width :=
  if f.isSubnormal x then f.zeroBits (keepSign && f.neg x) else x

end Format

/-! ## NaN propagation -/

/-- How an operation with NaN operands of format `f` chooses its NaN result: the first NaN
operand in the caller's priority order, quieted when `quiet` is set, or the encoding `canonical`
instead when it is given (typed by the format, so it always has the format's width). Policies of
specific operations (x86 SSE in `RjArith.Float.Host`, AMDGPU instructions in
`RjArith.Amdgpu.Policy`) are values of this structure plus an operand order. -/
structure NaNRule (f : Format) where
  quiet : Bool := true
  canonical : Option (BitVec f.width) := none

/-- The NaN result for operands `ops` (in priority order), or `none` when no operand is a NaN. -/
def NaNRule.select {f : Format} (r : NaNRule f) (ops : List (BitVec f.width)) :
    Option (BitVec f.width) :=
  match ops.find? f.isNaN with
  | none => none
  | some x =>
    some <| match r.canonical with
      | some c => c
      | none => if r.quiet then f.quiet x else x

/-! ## Agreement with `ElemFormat.isNaN` and boundaries -/

/-- On the 8-bit formats, `Format.isNaN` is `ElemFormat.isNaN` (all 256 encodings each). -/
theorem Format.isNaN_fp8 :
    (List.range 256).all (fun i =>
      Format.fp8E4M3.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .fp8E4M3 (BitVec.ofNat 8 i) &&
      Format.bf8E5M2.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .bf8E5M2 (BitVec.ofNat 8 i) &&
      Format.fp8E4M3Fnuz.isNaN (BitVec.ofNat _ i) ==
        ElemFormat.isNaN .fp8E4M3Fnuz (BitVec.ofNat 8 i) &&
      Format.bf8E5M2Fnuz.isNaN (BitVec.ofNat _ i) ==
        ElemFormat.isNaN .bf8E5M2Fnuz (BitVec.ofNat 8 i)) = true := by
  decide +kernel

/-- `Format.isNaN` agrees with `ElemFormat.isNaN` at the f16, bf16, f32 and f64 boundaries. -/
theorem Format.isNaN_boundaries :
    [0x7c00, 0xfc00, 0x7bff, 0x7c01, 0x7e00, 0xfe00, 0x0001].all (fun i =>
      Format.f16.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .f16 (BitVec.ofNat 16 i)) &&
    [0x7f80, 0xff80, 0x7f7f, 0x7f81, 0x7fc0, 0xffc0].all (fun i =>
      Format.bf16.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .bf16 (BitVec.ofNat 16 i)) &&
    [0x7f800000, 0xff800000, 0x7f7fffff, 0x7f800001, 0x7fc00000, 0xffc00000].all (fun i =>
      Format.f32.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .f32 (BitVec.ofNat 32 i)) &&
    [0x7ff0000000000000, 0xfff0000000000000, 0x7fefffffffffffff, 0x7ff0000000000001,
      0x7ff8000000000000, 0xfff8000000000000].all (fun i =>
      Format.f64.isNaN (BitVec.ofNat _ i) == ElemFormat.isNaN .f64 (BitVec.ofNat 64 i)) = true := by
  decide +kernel

theorem Format.classify_f32 :
    Format.f32.classify 0x00000000 = .zero ∧ Format.f32.classify 0x80000000 = .zero ∧
    Format.f32.classify 0x00000001 = .subnormal ∧ Format.f32.classify 0x807fffff = .subnormal ∧
    Format.f32.classify 0x00800000 = .normal ∧ Format.f32.classify 0x7f7fffff = .normal ∧
    Format.f32.classify 0x7f800000 = .infinite ∧ Format.f32.classify 0xff800000 = .infinite ∧
    Format.f32.classify 0x7f800001 = .signalingNaN ∧ Format.f32.classify 0x7fbfffff = .signalingNaN ∧
    Format.f32.classify 0x7fc00000 = .quietNaN ∧ Format.f32.classify 0xffffffff = .quietNaN := by
  decide +kernel

theorem Format.classify_small :
    Format.fp8E4M3.classify 0x7e = .normal ∧ Format.fp8E4M3.classify 0x7f = .quietNaN ∧
    Format.fp8E4M3.classify 0x80 = .zero ∧ Format.fp8E4M3Fnuz.classify 0x80 = .quietNaN ∧
    Format.fp8E4M3Fnuz.classify 0x00 = .zero ∧ Format.bf8E5M2.classify 0x7c = .infinite ∧
    Format.bf8E5M2.classify 0x7d = .signalingNaN ∧ Format.fp4E2M1.classify 0xf = .normal ∧
    Format.fp4E2M1.classify 0x1 = .subnormal ∧ Format.e8m0.classify 0x00 = .normal ∧
    Format.e8m0.classify 0xff = .quietNaN := by
  decide +kernel

/-- Values at the f32 boundaries: the smallest subnormal `2^-149`, the smallest normal `2^-126`,
the largest finite `(2 - 2^-23) * 2^127`; FP8 E4M3 448 and FNUZ 240. -/
theorem Format.decode_boundaries :
    Format.f32.decode 0x00000001 = .finite ⟨false, 1, -149⟩ ∧
    Format.f32.decode 0x80800000 = .finite ⟨true, 0x800000, -149⟩ ∧
    Format.f32.decode 0x7f7fffff = .finite ⟨false, 0xffffff, 104⟩ ∧
    Format.f32.decode 0xff800000 = .inf true ∧
    Format.f32.decode 0x7fc00001 = .nan false true 0x400001 ∧
    Format.f32.decode 0x7f800001 = .nan false false 0x000001 ∧
    Format.fp8E4M3Fnuz.decode 0x80 = .nan true true 0 ∧
    Format.fp8E4M3.decode 0xff = .nan true true 7 ∧
    Format.fp8E4M3.decode 0x7e = .finite ⟨false, 14, 5⟩ ∧
    Format.fp8E4M3Fnuz.decode 0x7f = .finite ⟨false, 15, 4⟩ ∧
    Format.e8m0.decode 0x00 = .finite ⟨false, 1, -127⟩ := by
  decide +kernel

theorem Format.special_boundaries :
    Format.f32.nanBits true = 0xffc00000 ∧ Format.f64.nanBits true = 0xfff8000000000000 ∧
    Format.f16.nanBits false = 0x7e00 ∧ Format.f32.infBits true = 0xff800000 ∧
    Format.f32.zeroBits true = 0x80000000 ∧ Format.fp8E4M3Fnuz.zeroBits true = 0x00 ∧
    Format.fp8E4M3.nanBits true = 0xff ∧ Format.f32.quiet 0x7f800001 = 0x7fc00001 ∧
    Format.f32.flushSubnormal 0x80000001 = 0x80000000 ∧
    Format.f32.flushSubnormal 0x80000001 (keepSign := false) = 0x00000000 ∧
    Format.f32.flushSubnormal 0x00800000 = 0x00800000 := by
  decide +kernel

/-- Every predefined format but FP6 and FP4 has a NaN. -/
theorem Format.hasNaN_predefined :
    ([Format.f16, .bf16, .f32, .f64, .tf32, .fp8E4M3, .bf8E5M2, .fp8E4M3Fnuz, .bf8E5M2Fnuz,
      .e8m0].all Format.hasNaN && ![Format.fp6E2M3, .fp6E3M2, .fp4E2M1].any Format.hasNaN) =
      true := by
  decide +kernel

/-- A format without a NaN (`hasNaN` false) has no NaN encoding. -/
theorem Format.isNaN_of_hasNaN_false (f : Format) (h : f.hasNaN = false) (x : BitVec f.width) :
    f.isNaN x = false := by
  unfold Format.hasNaN at h
  unfold Format.isNaN
  cases hs : f.specials <;> simp_all [Format.neg, Format.fracField, Nat.mod_one]

/-- Without a NaN, `nanBits` is the largest finite value (FP4 `±6`, an unsigned FNUZ E4M3 `0x7f`),
not a NaN. -/
theorem Format.nanBits_without_nan :
    Format.fp4E2M1.nanBits true = 0xf ∧ Format.fp6E3M2.nanBits false = 0x1f ∧
    ({ signed := false, expBits := 4, manBits := 3, bias := 8, specials := .fnuz } : Format).nanBits
      false = 0x7f ∧
    ({ expBits := 5, manBits := 0, bias := 15 } : Format).nanBits false = 0x1e := by
  decide +kernel

/-! ## Binary32 decode -/

/-- `Format.f32.toExact?` with the binary32 constants folded in (`toExactF32_eq`): the sign, the
biased exponent and the fraction by literal divisions, `none` for the all-ones exponent
(infinities and NaNs). The decode-once matrix kernels call it on every accumulator. -/
def toExactF32 (x : BitVec 32) : Option Exact :=
  let b := x.toNat
  let e := b % 0x80000000 / 0x800000
  let m := b % 0x800000
  if e = 0xff then none
  else if e = 0 then some ⟨decide (b ≥ 0x80000000), m, -149⟩
  else some ⟨decide (b ≥ 0x80000000), 0x800000 + m, (e : Int) - 150⟩

theorem toExactF32_eq (x : BitVec 32) : toExactF32 x = Format.f32.toExact? x := by
  unfold Format.toExact? Format.isFinite Format.isNaN Format.isInf Format.finiteValue
    Format.expField Format.fracField Format.mag Format.neg
  generalize hb : @BitVec.toNat (Format.width Format.f32) x = b
  have hb' : x.toNat = b := hb
  simp only [toExactF32, hb', Format.expAllOnes, Format.hidden, Format.emin, Format.f32,
    Nat.reduceAdd, Nat.reducePow, Nat.reduceSub, Bool.true_and, Bool.cond_true]
  by_cases he : b % 2147483648 / 8388608 = 255
  · by_cases hm : b % 8388608 = 0 <;> simp [he, hm]
  · by_cases h0 : b % 2147483648 / 8388608 = 0
    · simp only [h0, ↓reduceIte]; simp
    · simp only [he, h0, ↓reduceIte]; simp [he]; omega

end RjArith.Float
