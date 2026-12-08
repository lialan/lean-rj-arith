-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.Models

/-!
# Correctly rounded FP16 `exp2` and `log2` (gap G2)

The exact FP16 EXP and LOG models (`half_unary_exact_value<Exp/Log>`) evaluate host `exp2` and
`log2` in binary64 and narrow the result to FP16 with `half_fma_narrow` (nearest even, optional
FP16_OVFL saturation). Gap G2 (docs/SPEC.md) defines these results as the correctly rounded FP16
values instead, computed here with exact integer interval arithmetic and no tables:

- `exp2` of `x = n + r` (`n = ⌊x⌋`, `r` a binary fraction of at most 24 bits) is
  `2^n * ∏ 2^(2^-i)` over the set bits of `r`; each root `2^(2^-i)` is bracketed by repeated
  integer square roots of 2 rounded down and up.
- `log2` of `x = y * 2^E` (`y ∈ [1, 2)`) is `E + log2 y`, whose binary digits come from repeated
  squaring of `y`; squaring a lower bound rounded down and an upper bound rounded up gives digit
  strings bounding `log2 y` from below and (plus one unit) from above.

Both bounds are rounded to FP16; when they agree the common value is the correctly rounded
result. Otherwise the precision doubles (64 to 2048 bits). Results that are exact (`exp2` of an
integer, `log2` of a power of two) are computed exactly, every other result is irrational, so a
precision that separates it from the FP16 rounding boundaries exists. An undecided input is an
explicit `notTranslated` error rather than a guess, and so is an input outside the domain (a
non-finite `exp2` input, a zero, negative or non-finite `log2` input), which the callers handle
before calling.

That 2048 bits decide every FP16 input is not proved; it is established by computation. The CI
check `RjArithTest/HalfLogExpDigests.lean` (`lake exe check_half_log_exp_digests`, run by
`scripts/ci.sh`) evaluates FP16 EXP and LOG on all 65,536 encodings under every denormal mode,
with and without FP16_OVFL, so every finite input reaches `correctExp2F16` and every positive
finite input reaches `correctLog2F16`, with both values of `saturate`; an undecided input would
fail that check. It matches the 32 FNV digests of FP16 hardware captures in upstream
`MathHalfLogExp.CapturedDigests`. The exhaustive comparison with upstream,
`oracle/exhaustive/math_unary_f16.c` pass `g2` (all 65,536 inputs of every FP16 EXP and LOG entry
in modes 1, 2 and 7 under every combination of input flushing, output flushing, FP16_OVFL and
IEEE; run by hand, not by `scripts/ci.sh`), found no input where the upstream binary64 evaluation
and narrowing differs from the correctly rounded value, so there is no exception list.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:40-80 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-! ## Interval search -/

namespace G2

/-- `⌈√n⌉`. -/
def ceilSqrt (n : Nat) : Nat :=
  let s := Exact.isqrt n
  if s * s = n then s else s + 1

/-- Bounds `(lo, hi)` of `2^(2^-i) * 2^p` for `i = 1 .. 24`: `lo ≤ 2^(2^-i) * 2^p ≤ hi`, from
repeated square roots of `2 * 2^p`, rounded down for `lo` and up for `hi`. -/
def rootTwoBounds (p : Nat) : Array (Nat × Nat) :=
  ((List.range 24).foldl (fun (acc : Array (Nat × Nat) × Nat × Nat) _ =>
    let (out, lo, hi) := acc
    let lo := Exact.isqrt (lo * 2 ^ p)
    let hi := ceilSqrt (hi * 2 ^ p)
    (out.push (lo, hi), lo, hi)) (#[], 2 * 2 ^ p, 2 * 2 ^ p)).1

/-- The root bounds at the first precisions, computed once. -/
def rootTwoBounds64 : Array (Nat × Nat) := rootTwoBounds 64

def rootTwoBounds128 : Array (Nat × Nat) := rootTwoBounds 128

/-- The precisions of the bounded search, in bits. -/
def precisions : List Nat := [64, 128, 256, 512, 1024, 2048]

/-- Bounds of `2^(m * 2^-24)` at precision `p`: `(lo, hi, e)` with
`lo * 2^e ≤ 2^(m * 2^-24) ≤ hi * 2^e`. -/
def exp2Bounds (p : Nat) (m : Int) : Nat × Nat × Int :=
  let n := m / 2 ^ 24
  let r := (m % 2 ^ 24).toNat
  let roots := if p = 64 then rootTwoBounds64 else if p = 128 then rootTwoBounds128
    else rootTwoBounds p
  let (lo, hi) := (List.range 24).foldl (fun (acc : Nat × Nat) i =>
    if r / 2 ^ (23 - i) % 2 = 1 then
      let (rl, rh) := roots.getD i (0, 0)
      (acc.1 * rl / 2 ^ p, (acc.2 * rh + 2 ^ p - 1) / 2 ^ p)
    else acc) (2 ^ p, 2 ^ p)
  (lo, hi, n - p)

/-- Bounds of `log2 y` for `y = s * 2^-k ∈ (1, 2)` at precision `p`, as numerators over
`2^(p / 2)`: `(lo, hi)` with `lo ≤ log2 y * 2^(p/2) ≤ hi`. -/
def log2Bounds (p : Nat) (s k : Nat) : Nat × Nat :=
  let one := 2 ^ p
  let y := s * 2 ^ p / 2 ^ k
  let digits := p / 2
  let (_, _, bLo, bHi) := (List.range digits).foldl
    (fun (acc : Nat × Nat × Nat × Nat) _ =>
      let (zl, zh, bl, bh) := acc
      let zl := zl * zl / one
      let zh := (zh * zh + one - 1) / one
      let (zl, bl) := if zl ≥ 2 * one then (zl / 2, 2 * bl + 1) else (zl, 2 * bl)
      let (zh, bh) := if zh ≥ 2 * one then ((zh + 1) / 2, 2 * bh + 1) else (zh, 2 * bh)
      (zl, zh, bl, bh)) (y, y, 0, 0)
  (bLo, bHi + 1)

/-- Round a signed value `v * 2^e` to FP16 nearest even; overflow gives infinity, or the largest
finite value when `saturate`. -/
def roundF16 (saturate : Bool) (v : Int) (e : Int) : BitVec 16 :=
  (round .f16 { overflow := if saturate then .saturate else .ieee } ⟨v < 0, v.natAbs, e⟩).bits

/-- Search the precisions for agreeing roundings of the bounds `bounds p = (lo, hi, e)`. -/
def searchRound (saturate : Bool) (bounds : Nat → Int × Int × Int) : Option (BitVec 16) :=
  precisions.findSome? fun p =>
    let (lo, hi, e) := bounds p
    let a := roundF16 saturate lo e
    if a == roundF16 saturate hi e then some a else none

end G2

open G2

/-! ## Entry points -/

/-- Correctly rounded FP16 `exp2` of a finite FP16 input, clamped to [-32, 32] like upstream
(gap G2): `+∞` or, when `saturate`, `0x7bff` on overflow. A non-finite input is an error.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:73-77 @ e74d2436 -/
def correctExp2F16 (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) := do
  if x &&& 0x7c00 == 0x7c00 then
    throw (.notTranslated s!"G2 exp2 of FP16 {x}: the input is not finite")
  let v := Format.f16.finiteValue x
  let m : Int := (if v.neg then -1 else 1) * ((v.sig * 2 ^ (v.exp + 24).toNat : Nat) : Int)
  let m := max (-32 * 2 ^ 24) (min (32 * 2 ^ 24) m)
  if m % 2 ^ 24 = 0 then return roundF16 saturate 1 (m / 2 ^ 24)
  else match searchRound saturate fun p =>
      let (lo, hi, e) := exp2Bounds p m
      ((lo : Int), (hi : Int), e) with
    | some r => return r
    | none => throw (.notTranslated s!"G2 exp2 of FP16 {x} undecided at 2048 bits")

/-- Correctly rounded FP16 `log2` of a positive finite nonzero FP16 input (gap G2). A zero,
negative or non-finite input is an error.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:62-72 @ e74d2436 -/
def correctLog2F16 (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) := do
  if x &&& 0x8000 != 0 || x &&& 0x7fff == 0 || x &&& 0x7c00 == 0x7c00 then
    throw (.notTranslated s!"G2 log2 of FP16 {x}: the input is not positive and finite")
  let v := Format.f16.finiteValue x
  let width := bitLen v.sig
  -- `x = y * 2^E` with `y = sig * 2^-(width - 1) ∈ [1, 2)`.
  let exponent : Int := v.exp + width - 1
  if v.sig = 2 ^ (width - 1) then return roundF16 saturate exponent 0
  else match searchRound saturate fun p =>
      let (lo, hi) := log2Bounds p v.sig (width - 1)
      let scale : Int := 2 ^ (p / 2)
      (exponent * scale + (lo : Int), exponent * scale + (hi : Int), -((p / 2 : Nat) : Int)) with
    | some r => return r
    | none => throw (.notTranslated s!"G2 log2 of FP16 {x} undecided at 2048 bits")

/-! ## Examples -/

/-- Exact and rounded results: `exp2 1 = 2`, `exp2 0.5 = √2 ≈ 0x3da8`, `exp2 -1 = 0.5`,
`exp2 16` overflows, `log2 2 = 1`, `log2 3 ≈ 1.585 = 0x3e57`, `log2 0.75 ≈ -0.415 = 0xb6a4`;
`exp2 ∞`, `log2 0` and `log2 -1` are errors. -/
theorem correct_examples :
    (correctExp2F16 0x3c00 false).toOption = some 0x4000 ∧
    (correctExp2F16 0x3800 false).toOption = some 0x3da8 ∧
    (correctExp2F16 0xbc00 false).toOption = some 0x3800 ∧
    (correctExp2F16 0x4c00 false).toOption = some 0x7c00 ∧
    (correctExp2F16 0x4c00 true).toOption = some 0x7bff ∧
    (correctLog2F16 0x4000 false).toOption = some 0x3c00 ∧
    (correctLog2F16 0x4200 false).toOption = some 0x3e57 ∧
    (correctLog2F16 0x3a00 false).toOption = some 0xb6a4 ∧
    (correctExp2F16 0x7c00 false).toOption = none ∧
    (correctLog2F16 0x0000 false).toOption = none ∧
    (correctLog2F16 0xbc00 false).toOption = none := by
  decide +kernel

end RjArith.Amdgpu.Math
