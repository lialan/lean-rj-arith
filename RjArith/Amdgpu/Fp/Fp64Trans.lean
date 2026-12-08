-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Amdgpu.Math.Tables

/-!
# FP64 TRANS-unit reciprocal, reciprocal square root and square root

The exact FP64 `V_RCP_F64`, `V_RSQ_F64` and `V_SQRT_F64` model that the FP64 family runs in exact
modes (`fp64_exact` in `src/fp/fp64.cpp`): `math/trans_f64_model.h` (an empirical fixed-point
piecewise cubic over the FP32 coefficient ROM, fitted to gfx1201/gfx1100 captures) and the source
and output modifiers of `math/unary_f64_exact.h`. Everything is integer arithmetic on the encoding;
guest rounding never affects the result.

The coefficient tables are the FP32 TRANS models' (`math/{rcp,rsq,sqrt}_model.h`), the verbatim
copies of `RjArith.Amdgpu.Math.Tables`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:1-201 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:1-67 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.Fp64Trans
open RjArith.Amdgpu.Math.Tables (rcpCoefficients rsqCoefficients sqrtCoefficients)

/-! ## Coefficient tables -/

/-- Entry `i` of row `row` of a flat coefficient table whose rows have `2^k` entries
(`coefficients[row][i]`); every index the datapaths form is in range. -/
def tab {k n : Nat} (table : Vector Nat n) (row : Nat) (i : BitVec k) : Nat :=
  table.getD (row * 2 ^ k + i.toNat) 0

/-! ## `trans_f64_model.h` -/

/-- The sign bit (`kSign`). -/
def kSign : BitVec 64 := 0x8000000000000000
/-- The positive infinity (`kInfinity`). -/
def kInfinity : BitVec 64 := 0x7ff0000000000000
/-- The quiet bit (`kQuiet`). -/
def kQuiet : BitVec 64 := 0x0008000000000000
/-- The smallest normal magnitude (`kMinNormal`). -/
def kMinNormal : BitVec 64 := 0x0010000000000000
/-- The fraction field (`kFraction`). -/
def kFraction : BitVec 64 := 0x000fffffffffffff

/-- `x / 2^shift` rounded to nearest, ties to even (`round_shift`, `shift ≥ 1`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:42-47 @ e74d2436 -/
def roundShift (x shift : Nat) : Nat :=
  let q := x >>> shift
  let r := x % 2 ^ shift
  let half := 2 ^ (shift - 1)
  q + (if r > half || (r == half && q % 2 == 1) then 1 else 0)

/-- The second- and third-order terms of the datapaths (`higher_order`): `f` is the 24-bit offset
into the segment; the square keeps the top 17 bits of `f`, the cubic coefficient multiplies the top
20 bits plus one rounded at `cubicShift`, and the product rounds one bit higher once it reaches
2^47. The inner difference never wraps (`inner_positive`, `innerPositive_tables`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:49-61 @ e74d2436 -/
def higherOrder (packed f quadraticShift cubicShift : Nat) : Nat :=
  let quadratic := packed &&& 0xffff
  let cubic := packed >>> 16
  let top := f >>> 7
  let square := (top * top) >>> 10
  let inner := (quadratic <<< quadraticShift) - roundShift (cubic * ((f >>> 4) + 1)) cubicShift
  let product := inner * square
  if product ≥ 2 ^ 47 then roundShift product 24 * 2 else roundShift product 23

/-- `inner_positive`: the quadratic term exceeds the largest cubic term in every segment.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:63-77 @ e74d2436 -/
def innerPositive (packed : List Nat) (quadraticShift cubicShift : Nat) : Bool :=
  packed.all fun p =>
    roundShift ((p >>> 16) <<< 20) cubicShift < (p &&& 0xffff) <<< quadraticShift

/-- The upstream `static_assert`s on the packed rows (`coefficients[2]`): `higherOrder`'s natural
subtraction is the C++ unsigned one. -/
theorem innerPositive_tables :
    innerPositive (rcpCoefficients.toList.drop 64) 8 12 = true ∧
    innerPositive (rsqCoefficients.toList.drop 128) 9 11 = true ∧
    innerPositive (sqrtCoefficients.toList.drop 64) 8 11 = true := by
  decide +kernel

/-- `1 / (1 + m29 / 2^29) * 2^35` for `m29 ≠ 0` (`rcp_datapath`), modulo 2^64: the top 5 bits
select the segment, the low 24 are the offset into it.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:79-90 @ e74d2436 -/
def rcpDatapath (m29 : BitVec 29) : BitVec 64 :=
  let segment := m29.extractLsb' 24 5
  let f := (m29.extractLsb' 0 24).toNat
  let linearProduct := tab rcpCoefficients 1 segment * f
  let linear : Nat := if linearProduct ≥ 2 ^ 44 then roundShift linearProduct 21
    else (linearProduct + 0x17ffff) >>> 21
  let constant : Nat := tab rcpCoefficients 0 segment * 512 + (if segment ≠ 0 then 256 else 0)
  BitVec.ofInt 64
    ((constant : Int) - linear * 64 + higherOrder (tab rcpCoefficients 2 segment) f 8 12)

/-- `1 / sqrt((1 + m29 / 2^29) * 2^parity) * 2^36` (`rsq_datapath`), modulo 2^64; the table
index is `parity * 32 + segment`; the last segment's linear term does not see offset bits 4 and 5.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:92-104 @ e74d2436 -/
def rsqDatapath (parity : BitVec 1) (m29 : BitVec 29) : BitVec 64 :=
  let segment := m29.extractLsb' 24 5
  let index := parity ++ segment
  let f := (m29.extractLsb' 0 24).toNat
  let linearInput := if segment = 31 then f &&& 0xffffcf else f
  let linearProduct := tab rsqCoefficients 1 index * linearInput
  let linear : Nat :=
    (linearProduct + (if linearProduct ≥ 2 ^ 43 then 0x17ffff else 0x1bffff)) >>> 21
  let constant : Nat := tab rsqCoefficients 0 index * 1024 + (if segment ≠ 0 then 512 else 0)
  BitVec.ofInt 64
    ((constant : Int) - linear * 128 + higherOrder (tab rsqCoefficients 2 index) f 9 11)

/-- `sqrt((1 + m28 / 2^28) * 2^parity) * 2^35` (`sqrt_datapath`), modulo 2^64; the table index
is `parity * 16 + segment`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:106-119 @ e74d2436 -/
def sqrtDatapath (parity : BitVec 1) (m28 : BitVec 28) : BitVec 64 :=
  let segment := m28.extractLsb' 24 4
  let index := parity ++ segment
  let f := (m28.extractLsb' 0 24).toNat
  let linearProduct := tab sqrtCoefficients 1 index * f
  let linear : Nat := if linearProduct ≥ 2 ^ 45 then roundShift linearProduct 22
    else (linearProduct + 2 ^ 20) >>> 22
  let constant : Nat :=
    2 ^ 35 + tab sqrtCoefficients 0 index * 1024 + (if segment ≠ 15 then 512 else 0)
  BitVec.ofInt 64
    ((constant : Int) + linear * 128 - higherOrder (tab sqrtCoefficients 2 index) f 8 11)

/-- `(2^52 + fraction52) * 2^(exponent - 52)` as an encoding (`encode`): infinity above the
normal range, the fields in it, and below it the significand shifted right (truncated).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:121-131 @ e74d2436 -/
def encode (exponent : Int) (fraction52 : BitVec 64) : BitVec 64 :=
  if exponent > 1023 then kInfinity
  else if exponent ≥ -1022 then (BitVec.ofInt 64 (exponent + 1023) <<< 52) ||| fraction52
  else (kMinNormal ||| fraction52) >>> (-1022 - exponent).toNat

/-- Leading zeros of a 64-bit word (`countl_zero`; 64 for zero).
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:19-24 @ e74d2436 -/
def countlZero (x : BitVec 64) : Nat := if x = 0 then 64 else 63 - x.toNat.log2

/-- The three operations of the TRANS model. -/
inductive Op where
  | rcp
  | rsq
  | sqrt
  deriving DecidableEq, Repr

/-- One finite, nonzero, positive source after input flushing (`trans_f64_magnitude<Op>`):
normalize a subnormal, handle the power-of-two neighbours, run the datapath and encode.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:133-169 @ e74d2436 -/
def magnitude (op : Op) (mag : BitVec 64) : BitVec 64 :=
  let exponent0 : Int := ((mag >>> 52).toNat : Int) - 1023
  let fraction0 := mag &&& kFraction
  let (exponent, fraction) : Int × BitVec 64 :=
    if exponent0 = -1023 then
      let shift := countlZero fraction0 - 11
      (-1022 - (shift : Int), (fraction0 <<< shift) &&& kFraction)
    else (exponent0, fraction0)
  match op with
  | .rcp =>
    let m29 := fraction.extractLsb' 23 29
    if fraction = 0 then encode (-exponent) 0
    else if fraction = kFraction then encode (-exponent - 1) 0 + 1
    else if m29 = 0 then (if -exponent > 1023 then kInfinity else encode (-exponent) 0 - 1)
    else encode (-exponent - 1) ((rcpDatapath m29 - (1 <<< 34 : BitVec 64)) <<< 18)
  | .rsq =>
    let parity := (exponent % 2).toNat
    let half := (exponent - parity) / 2
    let m29 := fraction.extractLsb' 23 29
    if parity == 0 && m29 == 0 then encode (-half) 0 - (if fraction ≠ 0 then 1 else 0)
    else encode (-half - 1) ((rsqDatapath (.ofNat 1 parity) m29 - (1 <<< 35 : BitVec 64)) <<< 17)
  | .sqrt =>
    let parity := (exponent % 2).toNat
    let half := (exponent - parity) / 2
    encode half ((sqrtDatapath (.ofNat 1 parity) (fraction.extractLsb' 24 28) -
      (1 <<< 35 : BitVec 64)) <<< 17)

/-- RCP, RSQ or SQRT of a source with ABS/NEG and input flushing applied (`trans_f64_bits<Op>`):
NaNs keep sign and payload (quieted when `quietNaN`); a negative RSQ/SQRT source gives `-NaN`;
zeros give signed infinity (RCP, RSQ) or themselves (SQRT); infinities give zero (RCP keeps the
sign, RSQ `+0`) or `+∞` (SQRT).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:171-199 @ e74d2436 -/
def bits (op : Op) (x : BitVec 64) (quietNaN : Bool) : BitVec 64 :=
  let sign := x &&& kSign
  let mag := x &&& ~~~kSign
  if mag > kInfinity then (if quietNaN then x ||| kQuiet else x)
  else
    let special : Option (BitVec 64) :=
      match op with
      | .rcp =>
        if mag = 0 then some (sign ||| kInfinity)
        else if mag = kInfinity then some sign
        else none
      | _ =>
        if mag = 0 then some (if op = .rsq then sign ||| kInfinity else x)
        else if sign ≠ 0 then some (kSign ||| kInfinity ||| kQuiet)
        else if mag = kInfinity then some (if op = .rsq then 0 else kInfinity)
        else none
    match special with
    | some r => r
    | none => sign ||| magnitude op mag

/-! ## `unary_f64_exact.h` -/

/-- Output flushing, OMOD and CLAMP of a TRANS-unit result (`trans_f64_exact_output`): OMOD on a
finite result zeroes a zero or subnormal (`+0`), halves by an exponent step (the smallest normal
becomes a signed zero) and doubles or quadruples to infinity on overflow (no guest rounding);
CLAMP (unless DX10_CLAMP_OFF keeps a NaN) maps negatives and NaNs to `+0` and caps at 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:18-46 @ e74d2436 -/
def exactOutput (flushOut dx10ClampOff : Bool) (mode : BitVec 64) (value : BitVec 64) :
    BitVec 64 :=
  let value := if flushOut && (value &&& ~~~kSign) < kMinNormal then value &&& kSign else value
  let omod := ((mode >>> 6) &&& 3).toNat
  let mag := value &&& ~~~kSign
  let value :=
    if omod ≠ 0 && mag < kInfinity then
      let exponent := (mag >>> 52).toNat
      if exponent = 0 then 0
      else if omod = 3 && exponent = 1 then value &&& kSign
      else if omod ≠ 3 && exponent + omod ≥ 2047 then (value &&& kSign) ||| kInfinity
      else if omod = 3 then value - kMinNormal
      else value + (BitVec.ofNat 64 omod <<< 52)
    else value
  if mode &&& aluClamp ≠ 0 && (!dx10ClampOff || (value &&& ~~~kSign) ≤ kInfinity) then
    (if value &&& kSign ≠ 0 || (value &&& ~~~kSign) > kInfinity then 0
     else if value > 0x3ff0000000000000 then 0x3ff0000000000000 else value)
  else value

/-- One raw source through the TRANS model with A's ABS and NEG, input flushing and the output
modifiers (`trans_f64_exact_value<Op>`); `mode` holds the effective OMOD.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:48-65 @ e74d2436 -/
def exactValue (op : Op) (flushIn flushOut dx10ClampOff : Bool) (mode : BitVec 64)
    (input : BitVec 64) (quietNaN : Bool) : BitVec 64 :=
  let input := if mode &&& aluAbsA ≠ 0 then input &&& ~~~kSign else input
  let input := if mode &&& aluNegA ≠ 0 then input ^^^ kSign else input
  let input := if flushIn && (input &&& ~~~kSign) < kMinNormal then input &&& kSign else input
  exactOutput flushOut dx10ClampOff mode (bits op input quietNaN)

/-! ## Examples -/

/-- Powers of two are exact; neighbours of powers of two; special operands. -/
theorem bits_examples :
    bits .rcp 0x4000000000000000 true = 0x3fe0000000000000 ∧
    bits .rsq 0x3ff0000000000000 true = 0x3ff0000000000000 ∧
    bits .rsq 0x4010000000000000 true = 0x3fe0000000000000 ∧
    bits .rcp 0x8000000000000000 true = 0xfff0000000000000 ∧
    bits .rsq 0xbff0000000000000 true = 0xfff8000000000000 ∧
    bits .sqrt 0x8000000000000000 true = 0x8000000000000000 ∧
    bits .rcp 0x7ff4000000000001 true = 0x7ffc000000000001 ∧
    bits .rcp 0x7ff4000000000001 false = 0x7ff4000000000001 ∧
    bits .rsq 0x7ff0000000000000 true = 0 := by
  decide +kernel

end RjArith.Amdgpu.Fp.Fp64Trans
