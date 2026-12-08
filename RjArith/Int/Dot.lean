-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Flags
import RjArith.Core.Wave

/-!
# Integer DOT

Packed INT16/INT8/INT4 dot products with a 32-bit accumulator (`src/dot/integer_dot.cpp`):
`V_DOT2_{I32_I16,U32_U16}`, `V_DOT4_{I32_IU8,U32_U8,I32_I8}`, `V_DOT8_{I32_IU4,U32_U4,I32_I4}`,
the accumulating `V_DOT2C/DOT4C/DOT8C_I32_*` and the gfx1250 `V_DOT4_{I32_IU8,U32_U8}`, in
Wave32 and Wave64. `dotLane` is one lane of `dot<Bits, Unsigned>` (64-bit integer sum of C and
the products of the packed factors, then the optional saturation, low 32 bits), `dotWord` adds the
source-half selection of `with_dot_halves`, and `dot` is `run<Bits, Unsigned, FixedSigned,
Accumulate, IgnoreClamp>` for either wave size (validation, then `dotWord` on the active lanes).

Without CLAMP a lane is the wrapping sum `C + Σ A_i * B_i` of 32-bit sign- or zero-extended
factors (`dotLane_wrap`); with CLAMP the exact sum saturates to the signed or unsigned 32-bit
range (`dotLane_clamp_signed`, `dotLane_clamp_unsigned`). The arithmetic is the same in every
semantics mode (`rj_arith_dot.h:207-209`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:84-90,193-226,255-262 @ e74d2436
-/
namespace RjArith.Int

/-! ## Controls (`rj_arith_dot.h`) -/

/-- `RJ_ARITH_DOT_SIGNED_A`: signed A factors of the IU forms.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:193-197 @ e74d2436 -/
def dotSignedA : BitVec 64 := 0x1

/-- `RJ_ARITH_DOT_SIGNED_B`: signed B factors of the IU forms.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:198 @ e74d2436 -/
def dotSignedB : BitVec 64 := 0x2

/-- `RJ_ARITH_DOT_CLAMP`: saturate the final sum to the signed or unsigned 32-bit range.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:199 @ e74d2436 -/
def dotClamp : BitVec 64 := 0x40

/-- `RJ_ARITH_DOT_LO_A_HIGH`: the low A half (term 0) comes from bits 31:16.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:85-87 @ e74d2436 -/
def dotLoAHigh : BitVec 64 := 0x80

/-- `RJ_ARITH_DOT_LO_B_HIGH`: the low B half comes from bits 31:16.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:88 @ e74d2436 -/
def dotLoBHigh : BitVec 64 := 0x100

/-- `RJ_ARITH_DOT_HI_A_LOW`: the high A half (term 1) comes from bits 15:0.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:89 @ e74d2436 -/
def dotHiALow : BitVec 64 := 0x200

/-- `RJ_ARITH_DOT_HI_B_LOW`: the high B half comes from bits 15:0.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:90 @ e74d2436 -/
def dotHiBLow : BitVec 64 := 0x400

/-- `kDotHalfSelection`: the four source-half selectors.
Upstream: emulation/rocjitsu/lib/arith/src/dot/operand_halves.h:14-15 @ e74d2436 -/
def dotHalfSelection : BitVec 64 := dotLoAHigh ||| dotLoBHigh ||| dotHiALow ||| dotHiBLow

/-! ## Kernel -/

/-- `rocjitsu::arith::clamp(value, low, high)`: `value < low ? low : high < value ? high : value`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:36-39 @ e74d2436 -/
def clampInt (value low high : Int) : Int :=
  if value < low then low else if high < value then high else value

/-- `with_dot_halves`, one source word: the low half of the staged word is bits 31:16 of `x` when
`LO_<op>_HIGH` is set (else 15:0), the high half bits 15:0 when `HI_<op>_LOW` is set (else
31:16); `operand` is 0 for A and 1 for B (the B flag is the next bit). The C++
`((x >> low) & 0xffff) | ((x >> high) << 16)` is computed in 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/dot/operand_halves.h:19-33 @ e74d2436 -/
def dotHalves (inst : BitVec 64) (operand : Nat) (x : BitVec 32) : BitVec 32 :=
  let low : Nat := if inst &&& (dotLoAHigh <<< operand) != 0 then 16 else 0
  let high : Nat := if inst &&& (dotHiALow <<< operand) != 0 then 0 else 16
  ((x >>> low) &&& 0xffff) ||| ((x >>> high) <<< 16)

/-- Without selectors the staged word is the source word. -/
theorem dotHalves_default (operand : Nat) (x : BitVec 32) : dotHalves 0 operand x = x := by
  simp only [dotHalves]
  bv_decide

/-- Factor `i` of a packed word as an integer: the `bits`-bit field at bit `bits * i`
(`(x >> shift) & ((1 << Bits) - 1)`), sign-extended when `signed` (`(x ^ sign) - sign` with
`sign = 1 << (Bits - 1)`, `signExtend_xor_sub`).
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:50-51,58-61 @ e74d2436 -/
def dotFactor (bits : Nat) (signed : Bool) (x : BitVec 32) (i : Nat) : Int :=
  let v := x.extractLsb' (bits * i) bits
  if signed then v.toInt else v.toNat

/-- `dot<Bits, Unsigned>` on one lane after half selection: the 64-bit sum of C (sign-extended for
the signed forms, zero-extended for `Unsigned`) and the `32 / bits` products of corresponding
factors (signed per `SIGNED_A`/`SIGNED_B`); under CLAMP saturated to `[INT32_MIN, INT32_MAX]` or
`[0, UINT32_MAX]`; the low 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:50-68 @ e74d2436 -/
def dotLane (bits : Nat) (unsigned : Bool) (inst : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let signA := inst &&& dotSignedA != 0
  let signB := inst &&& dotSignedB != 0
  let init : Int := if unsigned then c.toNat else c.toInt
  let sum := (List.range (32 / bits)).foldl
    (fun s i => s + dotFactor bits signA a i * dotFactor bits signB b i) init
  let sum := if inst &&& dotClamp != 0 then
      clampInt sum (if unsigned then 0 else -2147483648) (if unsigned then 4294967295 else 2147483647)
    else sum
  BitVec.ofInt 32 sum

/-- `dot<Bits, Unsigned>` on one lane: with any half selector set, A and B are staged by
`with_dot_halves` and the call repeats without the selectors.
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:43-49 @ e74d2436 -/
def dotWord (bits : Nat) (unsigned : Bool) (inst : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  if inst &&& dotHalfSelection != 0 then
    dotLane bits unsigned (inst &&& ~~~dotHalfSelection) (dotHalves inst 0 a) (dotHalves inst 1 b) c
  else dotLane bits unsigned inst a b c

/-- The template arguments of `run<Bits, Unsigned, FixedSigned, Accumulate, IgnoreClamp>`:
factor width, unsigned C/D and factors, fixed signed factors (SIGNED_A/B rejected, then forced),
D as the accumulator (DOTC: every instruction flag rejected), and CLAMP accepted but ignored
(gfx1250 DOT4).
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:77-80 @ e74d2436 -/
structure IntDot where
  bits : Nat
  unsigned : Bool
  fixedSigned : Bool
  accumulate : Bool
  ignoreClamp : Bool
  deriving DecidableEq, Repr

/-- The instruction flags an integer DOT accepts: none for DOTC; otherwise the half selectors and
CLAMP, plus SIGNED_A/B on the IU forms.
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:84-88 @ e74d2436 -/
def IntDot.known (cfg : IntDot) : BitVec 64 :=
  if cfg.accumulate then 0
  else dotHalfSelection ||| dotClamp |||
    (if cfg.unsigned || cfg.fixedSigned then 0 else dotSignedA ||| dotSignedB)

/-- `run<Bits, Unsigned, FixedSigned, Accumulate, IgnoreClamp>` for a wave of `n` lanes: resolve
Compatibility to strict; reject unknown `flags` bits (no guest FP control is accepted) and
instruction flags outside `IntDot.known` (DPP included); an empty EXEC changes nothing; the fixed
signed forms then set SIGNED_A/B, gfx1250 drops CLAMP, and every active lane of D gets `dotWord`
of its A, B and C (D itself for DOTC); inactive lanes keep D. The Wave64 form runs the two 32-lane
halves with their own EXEC halves; lanes are independent, so that is the lane map below. No mode
changes the integer result.
Upstream: emulation/rocjitsu/lib/arith/src/dot/integer_dot.cpp:19-121 @ e74d2436 -/
def dot {n : Nat} (cfg : IntDot) (flags inst : BitVec 64) (exec : BitVec n) (d a b c : Vgpr n) :
    Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (inst &&& ~~~cfg.known)
  if exec == 0 then return d
  let inst := if cfg.fixedSigned then inst ||| dotSignedA ||| dotSignedB else inst
  let inst := if cfg.ignoreClamp then inst &&& ~~~dotClamp else inst
  let inst := inst &&& 0xffffffff
  let c := if cfg.accumulate then d else c
  return Vgpr.mapExec exec d fun i => dotWord cfg.bits cfg.unsigned inst a[i] b[i] c[i]

/-! ## Lemmas -/

/-- Upstream's `(x ^ sign) - sign` sign extension of a `bits`-bit field held in a 32-bit word is
`BitVec.signExtend` (for the factor widths 4, 8 and 16). -/
theorem signExtend_xor_sub (x4 : BitVec 4) (x8 : BitVec 8) (x16 : BitVec 16) :
    (x4.setWidth 32 ^^^ 0x8) - 0x8 = x4.signExtend 32 ∧
    (x8.setWidth 32 ^^^ 0x80) - 0x80 = x8.signExtend 32 ∧
    (x16.setWidth 32 ^^^ 0x8000) - 0x8000 = x16.signExtend 32 := by
  bv_decide

/-- Factor `i` as a 32-bit word: sign- or zero-extended. -/
def dotFactorWord (bits : Nat) (signed : Bool) (x : BitVec 32) (i : Nat) : BitVec 32 :=
  let v := x.extractLsb' (bits * i) bits
  if signed then v.signExtend 32 else v.setWidth 32

theorem ofInt_dotFactor (bits : Nat) (signed : Bool) (x : BitVec 32) (i : Nat) :
    BitVec.ofInt 32 (dotFactor bits signed x i) = dotFactorWord bits signed x i := by
  unfold dotFactor dotFactorWord
  cases signed
  · simp only [Bool.false_eq_true, ite_false, BitVec.ofInt_natCast, BitVec.ofNat_toNat]
  · rfl

private theorem ofInt_foldl_dot (l : List Nat) (f g : Nat → Int) (init : Int) :
    BitVec.ofInt 32 (l.foldl (fun s i => s + f i * g i) init) =
      l.foldl (fun s i => s + BitVec.ofInt 32 (f i) * BitVec.ofInt 32 (g i)) (BitVec.ofInt 32 init) := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih, BitVec.ofInt_add, BitVec.ofInt_mul]

/-- Without CLAMP an integer DOT lane wraps: D = C + Σ A_i * B_i modulo 2^32, with each factor
sign- or zero-extended to 32 bits (`SIGNED_A`, `SIGNED_B`); signed and unsigned C give the same
word. -/
theorem dotLane_wrap (bits : Nat) (unsigned : Bool) (inst : BitVec 64) (a b c : BitVec 32)
    (h : inst &&& dotClamp = 0) :
    dotLane bits unsigned inst a b c =
      (List.range (32 / bits)).foldl (fun s i =>
        s + dotFactorWord bits (inst &&& dotSignedA != 0) a i *
          dotFactorWord bits (inst &&& dotSignedB != 0) b i) c := by
  unfold dotLane
  simp only [h, bne_self_eq_false, Bool.false_eq_true, ite_false]
  rw [ofInt_foldl_dot]
  simp only [ofInt_dotFactor]
  congr 1
  cases unsigned
  · simp [BitVec.ofInt_toInt]
  · simp [BitVec.ofInt_natCast, BitVec.ofNat_toNat]

/-- With CLAMP a signed integer DOT lane is the exact sum saturated to the int32 range. -/
theorem dotLane_clamp_signed (bits : Nat) (inst : BitVec 64) (a b c : BitVec 32)
    (h : (inst &&& dotClamp != 0) = true) :
    dotLane bits false inst a b c = BitVec.ofInt 32 (clampInt
      ((List.range (32 / bits)).foldl (fun s i =>
        s + dotFactor bits (inst &&& dotSignedA != 0) a i *
          dotFactor bits (inst &&& dotSignedB != 0) b i) c.toInt)
      (-2147483648) 2147483647) := by
  simp only [dotLane, h, ite_true, Bool.false_eq_true, ite_false]

/-- With CLAMP an unsigned integer DOT lane is the exact sum saturated to `[0, UINT32_MAX]`. -/
theorem dotLane_clamp_unsigned (bits : Nat) (inst : BitVec 64) (a b c : BitVec 32)
    (h : (inst &&& dotClamp != 0) = true) :
    dotLane bits true inst a b c = BitVec.ofInt 32 (clampInt
      ((List.range (32 / bits)).foldl (fun s i =>
        s + dotFactor bits (inst &&& dotSignedA != 0) a i *
          dotFactor bits (inst &&& dotSignedB != 0) b i) (c.toNat : Int))
      0 4294967295) := by
  simp only [dotLane, h, ite_true]

end RjArith.Int
