-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon

/-!
# FP16 EXP and LOG of the exact pseudo-scalar models (gap G2)

`half_unary_exact_value<Exp/Log>` (used by the exact modes of `V_S_EXP_F16`/`V_S_LOG_F16` and the
VALU FP16 EXP/LOG models) narrows a host `double` `exp2`/`log2` of the FP16 input to FP16 with
`half_fma_narrow` (nearest even; overflow gives `0x7bff` under FP16_OVFL, else infinity). Per gap
G2 (docs/SPEC.md §10/§11) this module defines that result as the correctly rounded FP16 value
of the exact real `2^x` or `log2 x`, without host floating point and without tables:

- exact cases are rounded directly: `2^x` for integral `x` (after upstream's clamp to
  `[-32, 32]`), and `log2 x = e` for `x = 2^e`;
- otherwise `2^x = 2^n · e^(f · ln 2)` (`x = n + f`, `0 < f < 1`) and
  `log2 x = e + ln(m) / ln 2` (`x = m · 2^e`, `1 < m < 2`, `ln m = 2 atanh((m - 1) / (m + 1))`)
  are enclosed in dyadic intervals of `p` fractional bits computed with `Nat` floor/ceiling
  arithmetic: `ln 2 = Σ 1/(k 2^k)`, the exponential and `atanh` series with their tails bounded;
- the interval ends are rounded with `RjArith.Float.round` (nearest even, `.saturate` overflow
  under FP16_OVFL); since rounding is monotone, equal roundings of both ends are the rounding of
  the value. Otherwise `p` doubles (fuel 6: 40 bits up to 1280 bits). Neither value can be an FP16
  rounding midpoint (`2^x` is irrational for non-integral rational `x`, `log2 x` for `x` not a
  power of two), so refinement terminates; `notTranslated` reports exhausted fuel, which no FP16
  input reaches: `scripts/ci.sh` runs `tools/tests/check_half_exp_log.lean`, which
  evaluates both functions on every input below and fails on an error result.

Validation: `oracle/gen_half_exp_log.c` tabulates the library's strict-mode
`rj_arith_v_s_{exp,log}_f16` without modifiers or flush controls, which return upstream's
narrowed FP64 `exp2`/`log2` unchanged, for every finite FP16 input (`exp2Half`) and every
positive finite nonzero input (`log2Half`), FP16_OVFL clear and set: 190,462 calls;
`tools/tests/check_half_exp_log.lean` compares this module against the table. Every input agrees
with the correctly rounded value, so the exception lists (`exp2Exceptions`, `log2Exceptions`,
inputs where upstream's double rounding or libm error would differ) are empty.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:41-78 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436
-/
namespace RjArith.Scalar.HalfExpLog
open RjArith RjArith.Float

/-- `⌈a / b⌉` for `b > 0`. -/
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

/-- Bounds `(lo, hi)` with `lo ≤ 2^p · ln 2 ≤ hi`, from `ln 2 = Σ_{k ≥ 1} 1 / (k 2^k)`: `p + 18`
terms at 16 guard bits (floored for `lo`, ceiled for `hi`), whose tail is below a quarter guard
unit. -/
def ln2Bounds (p : Nat) : Nat × Nat :=
  let q := p + 16
  let (lo, hi) := (List.range (q + 2)).foldl (init := (0, 0)) fun (lo, hi) i =>
    let d := (i + 1) * 2 ^ (i + 1)
    (lo + 2 ^ q / d, hi + ceilDiv (2 ^ q) d)
  (lo / 2 ^ 16, ceilDiv (hi + 1) (2 ^ 16))

/-- A lower bound on `2^p · e^(t / 2^p)` for `t ≤ 2^p`: the Taylor terms computed with floored
products, summed until a term floors to zero. -/
def expLower (p t : Nat) : Nat :=
  go (p + 8) 1 (2 ^ p) (2 ^ p)
where
  go : Nat → Nat → Nat → Nat → Nat
    | 0, _, _, acc => acc
    | fuel + 1, k, term, acc =>
      let term := term * t / (k * 2 ^ p)
      if term = 0 then acc else go fuel (k + 1) term (acc + term)

/-- An upper bound on `2^p · e^(t / 2^p)` for `t ≤ 2^p`: the Taylor terms computed with ceiled
products; once a term is at most one unit (or the fuel ends) the remaining series from that term
on is at most twice it (consecutive ratios `t / (j + 1) ≤ 1/2`). -/
def expUpper (p t : Nat) : Nat :=
  go (p + 8) 1 (2 ^ p) (2 ^ p)
where
  go : Nat → Nat → Nat → Nat → Nat
    | 0, _, term, acc => acc + 2 * term
    | fuel + 1, k, term, acc =>
      let term := ceilDiv (term * t) (k * 2 ^ p)
      if term ≤ 1 then acc + 2 * term else go fuel (k + 1) term (acc + term)

/-- Bounds on `2^p · atanh(z)` for `0 < z < 1/3` given as bounds `zl ≤ 2^p z ≤ zh`: the series
`Σ z^(2j+1) / (2j+1)` with floored (`lo`) and ceiled (`hi`) powers; the upper sum adds one more
power plus a unit, above the tail (`z^2 / (1 - z^2) ≤ 1/8`). -/
def atanhBounds (p zl zh : Nat) : Nat × Nat :=
  (lower (p + 8) 0 zl 0, upper (p + 8) 0 zh 0)
where
  lower : Nat → Nat → Nat → Nat → Nat
    | 0, _, _, acc => acc
    | fuel + 1, j, pow, acc =>
      if pow = 0 then acc
      else lower fuel (j + 1) (pow * zl * zl / 2 ^ (2 * p)) (acc + pow / (2 * j + 1))
  upper : Nat → Nat → Nat → Nat → Nat
    | 0, _, pow, acc => acc + pow + 1
    | fuel + 1, j, pow, acc =>
      let acc := acc + ceilDiv pow (2 * j + 1)
      if pow ≤ 1 then acc + pow + 1
      else upper fuel (j + 1) (ceilDiv (pow * zh * zh) (2 ^ (2 * p))) acc

/-- The dyadic value `v / 2^p` of an integer numerator. -/
def ofInt (v : Int) (p : Nat) : Exact := ⟨v < 0, v.natAbs, -(p : Int)⟩

/-- Round both ends of the enclosures `bounds p` at doubling precisions `p` until they round
alike; `none` when `fuel` runs out. -/
def refine (o : RoundOpts) (bounds : Nat → Exact × Exact) : Nat → Nat → Option (BitVec 16)
  | 0, _ => none
  | fuel + 1, p =>
    let (lo, hi) := bounds p
    let a := (round .f16 o lo).bits
    if a == (round .f16 o hi).bits then some a else refine o bounds fuel (2 * p)

/-- The rounding of the FP16 results: nearest even, overflow to the largest finite value under
`saturate` (`half_fma_narrow(bits, saturate)`, rounding 0).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:32-57 @ e74d2436 -/
def opts (saturate : Bool) : RoundOpts := { overflow := if saturate then .saturate else .ieee }

/-- Inputs where upstream's `half_fma_narrow` of glibc's `exp2` differs from the correctly
rounded `2^x`, with upstream's result. Empty: the exhaustive comparison
(`tools/tests/check_half_exp_log.lean`) found no such input.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:69-74 @ e74d2436 -/
def exp2Exceptions : List (BitVec 16 × BitVec 16) := []

/-- Inputs where upstream's `half_fma_narrow` of glibc's `log2` differs from the correctly
rounded `log2 x`, with upstream's result. Empty (see `exp2Exceptions`).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:59-68 @ e74d2436 -/
def log2Exceptions : List (BitVec 16 × BitVec 16) := []

/-- `half_fma_narrow(bits(exp2(clamp(double(x), -32, 32))), saturate)` for a finite FP16
encoding `x` (either sign, subnormals included): the FP16 nearest-even rounding of `2^x`,
overflow giving `0x7bff` under `saturate` and infinity otherwise (see the module docstring).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:69-74 @ e74d2436 -/
def exp2Half (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) :=
  match exp2Exceptions.lookup x with
  | some r => .ok r
  | none =>
    let v := Format.f16.finiteValue x
    -- `x * 2^24` is an integer (`v.exp ≥ -24`); upstream clamps `x` to `[-32, 32]`.
    let num : Int := (if v.neg then -1 else 1) * ((v.sig * 2 ^ (v.exp + 24).toNat : Nat) : Int)
    let lim : Int := 32 * 2 ^ 24
    let num := if num < -lim then -lim else if lim < num then lim else num
    -- `x = n + r / 2^24` with `0 ≤ r < 2^24`.
    let n : Int := if 0 ≤ num then num.toNat / 2 ^ 24 else -((ceilDiv num.natAbs (2 ^ 24) : Nat) : Int)
    let r : Nat := (num - n * 2 ^ 24).toNat
    if r = 0 then .ok (round .f16 (opts saturate) (.pow2 n)).bits
    else
      let bounds (p : Nat) : Exact × Exact :=
        let (l2lo, l2hi) := ln2Bounds p
        let tl := r * l2lo / 2 ^ 24
        let th := ceilDiv (r * l2hi) (2 ^ 24)
        (⟨false, expLower p tl, n - p⟩, ⟨false, expUpper p th, n - p⟩)
      match refine (opts saturate) bounds 6 40 with
      | some b => .ok b
      | none => .error (.notTranslated s!"G2 FP16 exp2: no rounding decision for {hexNat x.toNat}")

/-- `half_fma_narrow(bits(log2(double(x))), saturate)` for a positive finite nonzero FP16
encoding `x` (subnormals included): the FP16 nearest-even rounding of `log2 x` (never
overflowing; see the module docstring).
Upstream: emulation/rocjitsu/lib/arith/src/math/half_unary_exact.h:59-68 @ e74d2436 -/
def log2Half (x : BitVec 16) (saturate : Bool) : Except RjError (BitVec 16) :=
  match log2Exceptions.lookup x with
  | some r => .ok r
  | none =>
    let v := Format.f16.finiteValue x
    -- `x = (m / 2^10) · 2^e` with `2^10 ≤ m < 2^11`.
    let shift := 11 - bitLen v.sig
    let m := v.sig * 2 ^ shift
    let e : Int := v.exp + 10 - shift
    if m = 2 ^ 10 then .ok (round .f16 (opts saturate) ⟨e < 0, e.natAbs, 0⟩).bits
    else
      let bounds (p : Nat) : Exact × Exact :=
        let (l2lo, l2hi) := ln2Bounds p
        -- `z = (m - 2^10) / (m + 2^10)`, `ln(m / 2^10) = 2 atanh z`.
        let zl := (m - 2 ^ 10) * 2 ^ p / (m + 2 ^ 10)
        let zh := ceilDiv ((m - 2 ^ 10) * 2 ^ p) (m + 2 ^ 10)
        let (al, ah) := atanhBounds p zl zh
        let lo := 2 * al * 2 ^ p / l2hi
        let hi := ceilDiv (2 * ah * 2 ^ p) l2lo
        (ofInt (e * 2 ^ p + lo) p, ofInt (e * 2 ^ p + hi) p)
      match refine (opts saturate) bounds 6 40 with
      | some b => .ok b
      | none => .error (.notTranslated s!"G2 FP16 log2: no rounding decision for {hexNat x.toNat}")

/-! ## Examples -/

theorem exp2Half_examples :
    (exp2Half 0x0000 false).toOption = some 0x3c00 ∧ (exp2Half 0x3c00 false).toOption = some 0x4000 ∧
    (exp2Half 0x4c00 false).toOption = some 0x7c00 ∧ (exp2Half 0x4c00 true).toOption = some 0x7bff ∧
    (exp2Half 0xcc00 false).toOption = some 0x0100 ∧ (exp2Half 0xce40 false).toOption = some 0 ∧
    (exp2Half 0x3800 false).toOption = some 0x3da8 := by
  decide +kernel

theorem log2Half_examples :
    (log2Half 0x0001 false).toOption = some 0xce00 ∧ (log2Half 0x3bff false).toOption = some 0x91c6 ∧
    (log2Half 0x3c00 false).toOption = some 0 ∧ (log2Half 0x3c01 false).toOption = some 0x15c5 ∧
    (log2Half 0x7bff true).toOption = some 0x4c00 := by
  decide +kernel

end RjArith.Scalar.HalfExpLog
