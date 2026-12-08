-- SPDX-License-Identifier: MIT
import RjArith.Core.Dpp
import RjArith.Amdgpu.Matrix.Accumulate
import RjArith.Int.Dot

/-!
# Floating-point DOT

The empirical dot-product models shared by the gfx11/gfx12 FP DOT and WMMA kernels, and the FP
DOT entry kernels:

* `dotBits`: the gfx12 fixed-grid model `dot_bits<LeftFormat, RightFormat, Packed, N>`
  (`src/dot/dot.h`) for FP16/BF16 (DOT2, DOT4 steps of WMMA) and OCP FP8/BF8 (DOT4, DOT8) factors,
  with FP32 or packed 16-bit results; `packF16`/`packedSpecial` are `packed16::pack_f16` and
  `packed16::special`;
* `gfx11Dot2Bits`: the inherited gfx11 DOT2 model `gfx11_dot2_bits<Bf16, Packed>`
  (`src/dot/gfx11_dot2.h`);
* `gfx950Exact`: the gfx950 FP16 DOT2 exact model `dot2_f16_gfx950_exact` (`cdna_dot.cpp`);
* the entry kernels of `dot.cpp` (`dot2F32`: `V_DOT2_F32_F16/BF16`, gfx11 and gfx12, and
  `V_DOT2ACC_F32_F16`), `half_dot.cpp` (`halfDot`: `V_DOT2_F16_F16`, `V_DOT2_BF16_BF16`),
  `fp8_dot.cpp` (`fp8Dot`: `V_DOT4_F32_{FP8,BF8}_{FP8,BF8}`) and `cdna_dot.cpp` (`cdnaDot`,
  `dotF16Gfx950`: gfx942/gfx950 `V_DOT2(C)_F32_F16/BF16`), each on one Wave32 with DPP routing of
  A (`Dpp.dispatch`; the CDNA forms reject DPP) and on Wave64 as two independent halves
  (`Dpp.wave64Halves`).

The models are integer arithmetic on encodings (`Int`/`Nat`); every intermediate of upstream's
`int64_t`/`uint64_t` arithmetic stays in range for all inputs (group sums keep at most 28
magnitude bits, alignment shifts are at most 26), so the unbounded arithmetic is faithful. Exact
modes (best effort, strict, strict with FP status) run these models; Loose runs the host-float
reference (`fmaf` chains through `fmaChain .f32 .ab`, or rounded products and sums), and every
Loose call of these entries is NaN-free (docs/SPEC.md §3, `inventory/db/semantic_mapping.jsonl`
`nan_freedom`), so the NaN operand priority of the host operations is not observable and no
binary-observed G4 rule is needed: the host operations take their operands in source order
(A, B, C).

The compiled `fmaf` argument orders of the pinned binary (observed with an `fmaf` interposer)
are not all source order: (B, A, C) for the `dot.cpp` FP16 forms, the gfx12 `wmma.cpp` FP16/BF16
forms and `swmmac_float_accumulate` (the gfx12 FP16/BF16 SWMMAC); (A, B, C) for the BF16 DOT,
the FP8 DOT, the gfx11 FP16 WMMA and the gfx12 FP8 WMMA; the gfx11 BF16 WMMA changes the order
with k (e.g. `AAAAAAABAABBBBBB`, which factor comes first in each of the sixteen steps). If a
re-pin ever makes these Loose calls NaN-observable, the first two groups are one `FmaOrder` per
chain (`.ba`, `.ab`), but a single `FmaOrder` per chain cannot express the gfx11 BF16 WMMA.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:20-266 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/dot/gfx11_dot2.h:18-222 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/packed16.h:13-86 @ e74d2436
-/
namespace RjArith.Amdgpu.Dot
open RjArith RjArith.Float RjArith.Amdgpu.Matrix

/-! ## Controls -/

/-- `RJ_ARITH_DOT_NEG_LO_A`: negate the low (first) A factor.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:78 @ e74d2436 -/
def dotNegLoA : BitVec 64 := 0x1
/-- `RJ_ARITH_DOT_NEG_LO_B`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:79 @ e74d2436 -/
def dotNegLoB : BitVec 64 := 0x2
/-- `RJ_ARITH_DOT_NEG_C`: negate C (after ABS_C).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:80 @ e74d2436 -/
def dotNegC : BitVec 64 := 0x4
/-- `RJ_ARITH_DOT_NEG_HI_A`: negate the high (second) A factor.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:81 @ e74d2436 -/
def dotNegHiA : BitVec 64 := 0x8
/-- `RJ_ARITH_DOT_NEG_HI_B`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:82 @ e74d2436 -/
def dotNegHiB : BitVec 64 := 0x10
/-- `RJ_ARITH_DOT_ABS_C`: clear C's sign.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_dot.h:83 @ e74d2436 -/
def dotAbsC : BitVec 64 := 0x20

/-! ## Model constants and terms -/

/-- `kFactorNan`: the result of a NaN factor (and of FP8 invalid products).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:22 @ e74d2436 -/
def factorNan : Nat := 0xffc00a3d
/-- `kInvalidProductNan`: the default NaN of an invalid FP16/BF16 product or sum.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:23 @ e74d2436 -/
def invalidProductNan : Nat := 0xffc00000
/-- `kQuietNanBit`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:24 @ e74d2436 -/
def quietNanBit : Nat := 0x00400000
/-- `kEmptyExponent`: the leading exponent of a zero term.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:25 @ e74d2436 -/
def emptyExponent : Int := -1024

/-- `Term`: a nonnegative integer significand times `2^exp`, with a sign.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:29-36 @ e74d2436 -/
structure Term where
  sig : Nat
  exp : Int
  neg : Bool
  deriving DecidableEq, Repr

/-- `Term::leading_exponent`: `exp + bit_width(sig) - 1`, or `emptyExponent` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:38-41 @ e74d2436 -/
def Term.leading (t : Term) : Int := if t.sig = 0 then emptyExponent else t.exp + Nat.log2 t.sig

/-- `InputFormat`: the factor formats of the gfx12 model.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:44 @ e74d2436 -/
inductive DotFormat where
  | f16
  | bf16
  | fp8
  | bf8
  deriving DecidableEq, Repr

namespace DotFormat

/-- `is_f8`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:48 @ e74d2436 -/
def isF8 : DotFormat → Bool
  | .fp8 | .bf8 => true
  | _ => false

/-- `fraction_bits`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:50 @ e74d2436 -/
def fractionBits : DotFormat → Nat
  | .f16 => 10
  | .bf16 => 7
  | .fp8 => 3
  | .bf8 => 2

/-- `bias`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:51 @ e74d2436 -/
def bias : DotFormat → Nat
  | .f16 => 15
  | .bf16 => 127
  | .fp8 => 7
  | .bf8 => 15

/-- `infinity` (FP8 E4M3 has none; its value is unused).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:53 @ e74d2436 -/
def infinity : DotFormat → Nat
  | .f16 => 0x7c00
  | .bf16 => 0x7f80
  | _ => 0x7c

/-- `magnitude_mask`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:54 @ e74d2436 -/
def magnitudeMask (f : DotFormat) : Nat := if f.isF8 then 0x7f else 0x7fff

/-- `Factor::nan` (E4M3: `S.1111.111`).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:58-63 @ e74d2436 -/
def nan (f : DotFormat) (x : Nat) : Bool :=
  if f = .fp8 then x &&& 0x7f == 0x7f else decide (x &&& f.magnitudeMask > f.infinity)

/-- `Factor::inf`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:66-71 @ e74d2436 -/
def inf (f : DotFormat) (x : Nat) : Bool := f != .fp8 && x &&& f.magnitudeMask == f.infinity

/-- `Factor::negative` of an encoding of the format's width.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:74 @ e74d2436 -/
def negative (f : DotFormat) (x : Nat) : Bool := x >>> (if f.isF8 then 7 else 15) != 0

/-- `Factor::exponent_field`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:77 @ e74d2436 -/
def exponentField (f : DotFormat) (x : Nat) : Nat := (x &&& f.magnitudeMask) >>> f.fractionBits

/-- `Factor::significand`: subnormals keep their fraction.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:80-85 @ e74d2436 -/
def significand (f : DotFormat) (x : Nat) : Nat :=
  let fraction := x &&& (2 ^ f.fractionBits - 1)
  if f.exponentField x ≠ 0 then 2 ^ f.fractionBits ||| fraction else fraction

/-- `Factor::alignment_exponent`: `max(exponent_field, 1) - bias`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:88-90 @ e74d2436 -/
def alignment (f : DotFormat) (x : Nat) : Int := (max (f.exponentField x) 1 : Nat) - (f.bias : Int)

end DotFormat

/-- `Factor::product`: the exact product term of two factors.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:93-97 @ e74d2436 -/
def product (lf rf : DotFormat) (x y : Nat) : Term :=
  ⟨lf.significand x * rf.significand y,
    lf.alignment x + rf.alignment y - lf.fractionBits - rf.fractionBits, lf.negative x != rf.negative y⟩

/-- `shift_round_even(value, shift)`: `value * 2^-shift` rounded to nearest even (a left shift for
`shift ≤ 0`, zero from 64 on).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:101-111 @ e74d2436 -/
def shiftRoundEven (value : Nat) (shift : Int) : Nat :=
  if shift ≤ 0 then value <<< (-shift).toNat
  else if shift ≥ 64 then 0
  else
    let n := shift.toNat
    let q := value >>> n
    let tail := value % 2 ^ n
    let half := 2 ^ (n - 1)
    q + (if decide (tail > half) || (tail == half && q % 2 == 1) then 1 else 0)

/-- `pack(units, grid)`: signed grid units to an FP32 encoding, rounding to nearest even once
(directly on the subnormal grid below `2^-126`); zero is +0, overflow infinity.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:114-137 @ e74d2436 -/
def pack (units grid : Int) : Nat :=
  if units = 0 then 0
  else
    let sign := if units < 0 then 0x80000000 else 0
    let mag := units.natAbs
    let top : Int := Nat.log2 mag
    let exponent := top + grid
    if exponent < -126 then
      let fraction := shiftRoundEven mag (-149 - grid)
      if fraction ≠ 0 then sign ||| fraction else 0
    else
      let sig := shiftRoundEven mag (top - 23)
      let (sig, exponent) := if sig = 0x1000000 then (sig >>> 1, exponent + 1) else (sig, exponent)
      if exponent > 127 then sign ||| 0x7f800000
      else sign ||| (exponent + 127).toNat <<< 23 ||| (sig &&& 0x7fffff)

/-- `align(term, grid, accumulator)`: the term in units of `2^grid`, discarding low bits by
arithmetic floor (a negative term with discarded bits loses one more unit, except an accumulator
whose magnitude vanished entirely).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:141-150 @ e74d2436 -/
def align (t : Term) (grid : Int) (accumulator : Bool := false) : Int :=
  let shift := t.exp - grid
  let mag : Nat :=
    if t.sig = 0 ∨ shift ≤ -64 then 0
    else if shift < 0 then t.sig >>> (-shift).toNat
    else t.sig <<< shift.toNat
  let tail := t.sig != 0 && decide (shift < 0) &&
    (decide (shift ≤ -64) || t.sig % 2 ^ (-shift).toNat != 0)
  if t.neg then -(mag : Int) - (if tail && (!accumulator || mag != 0) then 1 else 0) else mag

/-- `packed16::special<Bf16>`: a special FP32 result narrowed to FP16/BF16 (the factor NaN has a
format-specific payload).
Upstream: emulation/rocjitsu/lib/arith/src/common/packed16.h:41-50 @ e74d2436 -/
def packedSpecial (bf16 : Bool) (bits : Nat) : Nat :=
  if bits = factorNan then (if bf16 then 0xfffd else 0xfe3d)
  else if bf16 then (bits >>> 16) % 0x10000
  else (bits >>> 16 &&& 0x8000) ||| 0x7c00 ||| (bits >>> 13 &&& 1023)

/-- `packed16::pack_f16(units, grid, frame_negative, fp16_ovfl)`: signed grid units rounded once
to FP16 (nearest even, on the subnormal grid below `2^-14`); the sign is flipped by
`frameNegative`; overflow is infinity, or 65504 under FP16_OVFL.
Upstream: emulation/rocjitsu/lib/arith/src/common/packed16.h:55-86 @ e74d2436 -/
def packF16 (units grid : Int) (frameNegative ovfl : Bool) : Nat :=
  if units = 0 then 0
  else
    let sign := if decide (units < 0) != frameNegative then 0x8000 else 0
    let mag := units.natAbs
    let top : Int := Nat.log2 mag
    let exponent := top + grid
    let shift : Int := if exponent < -14 then -24 - grid else top - 10
    let sig :=
      if shift ≤ 0 then mag <<< (-shift).toNat
      else if shift ≥ 64 then 0
      else
        let n := shift.toNat
        let q := mag >>> n
        let tail := mag % 2 ^ n
        let half := 2 ^ (n - 1)
        q + (if decide (tail > half) || (tail == half && q % 2 == 1) then 1 else 0)
    if exponent < -14 then (if sig ≠ 0 then sign ||| sig else 0)
    else
      let (sig, exponent) := if sig = 2048 then (sig >>> 1, exponent + 1) else (sig, exponent)
      if exponent > 15 then sign ||| (if ovfl then 0x7bff else 0x7c00)
      else sign ||| (exponent + 15).toNat <<< 10 ||| (sig &&& 1023)

/-- Consecutive groups of `n` elements (the last one shorter if `n` does not divide the length). -/
def chunks {α : Type} (n : Nat) (l : List α) : List (List α) :=
  (List.range ((l.length + n - 1) / n)).map fun g => (l.drop (g * n)).take n

/-! ## gfx12 model -/

/-- `dot_bits<LeftFormat, RightFormat, Packed, N>(a, b, acc, fp16_ovfl)`, the empirical gfx1201
dot product of `N` factor pairs (`a`, `b`: encodings of their formats) plus the FP32 accumulator
`acc`. Factor NaNs give `kFactorNan`; then invalid products (∞ × 0, opposing infinities) the
default NaN (`kFactorNan` for FP8/BF8); then an accumulator NaN, quieted; then infinities.
Otherwise every product and C go on a common grid (the largest product grid, or C's leading
exponent minus 26, at least C's floor), products are summed exactly per group (2 for FP16/BF16,
4 for FP8/BF8) on the group's grid and each group floored onto the common grid, and the total is
rounded once: to FP32, to FP16 (`packF16`) or, for packed BF16, to FP32 then truncated. Special
results of packed forms are narrowed by `packedSpecial`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:153-244 @ e74d2436 -/
def dotBits (lf rf : DotFormat) (packed : Bool) (a b : List Nat) (acc : Nat) (ovfl : Bool := false) :
    Nat :=
  let isF8 := lf.isF8
  let bf16 := lf == .bf16
  let special (bits : Nat) : Nat := if packed then packedSpecial bf16 bits else bits
  let pairs := a.zip b
  if pairs.any (fun p => lf.nan p.1 || rf.nan p.2) then special factorNan
  else
    let invalid := pairs.any fun p =>
      (lf.inf p.1 && rf.significand p.2 == 0) || (rf.inf p.2 && lf.significand p.1 == 0)
    let infs := pairs.filter fun p => lf.inf p.1 || rf.inf p.2
    let posInf := infs.any fun p => lf.negative p.1 == rf.negative p.2
    let negInf := infs.any fun p => lf.negative p.1 != rf.negative p.2
    if invalid || (posInf && negInf) then special (if isF8 then factorNan else invalidProductNan)
    else if acc % 0x80000000 > 0x7f800000 then special (acc ||| quietNanBit)
    else
      let posInf := posInf || acc == 0x7f800000
      let negInf := negInf || acc == 0xff800000
      if posInf || negInf then
        special (if posInf && negInf then (if isF8 then factorNan else invalidProductNan)
          else if negInf then 0xff800000 else 0x7f800000)
      else
        let products := pairs.map fun p =>
          let t := product lf rf p.1 p.2
          (t, if t.sig ≠ 0 then lf.alignment p.1 + rf.alignment p.2 - 24 else emptyExponent)
        let productGrid := products.foldl (fun m p => max m p.2) emptyExponent
        let accExp := acc >>> 23 &&& 255
        let c : Term := ⟨if accExp ≠ 0 then acc &&& 0x7fffff ||| 0x800000 else acc &&& 0x7fffff,
          ((max accExp 1 : Nat) : Int) - 150, acc >>> 31 != 0⟩
        let cFloor : Int := if packed && !bf16 then -14 else -126
        let grid := max productGrid (max cFloor c.leading - 26)
        let total := (chunks (if isF8 then 4 else 2) products).foldl (fun total grp =>
            let groupGrid := grp.foldl (fun m p => max m p.2) emptyExponent
            let group : Int := grp.foldl (fun s p => s + align p.1 groupGrid) 0
            total + align ⟨group.natAbs, groupGrid, decide (group < 0)⟩ grid)
          (align c grid (decide (grid > cFloor)))
        if packed then (if bf16 then pack total grid >>> 16 else packF16 total grid false ovfl)
        else pack total grid

/-- `gfx12_dot_bits<Bf16, N, Packed>`: `dotBits` with FP16 or BF16 factors on both sides.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:249-255 @ e74d2436 -/
def gfx12DotBits (bf16 packed : Bool) (a b : List Nat) (acc : Nat) (ovfl : Bool := false) : Nat :=
  let f : DotFormat := if bf16 then .bf16 else .f16
  dotBits f f packed a b acc ovfl

/-- `gfx12_dot8_f32<ABf8, BBf8>` and the FP8 DOT4 step: `dotBits` with FP8 (`bf8 = false`) or BF8
factors and an FP32 result.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.h:260-266 @ e74d2436 -/
def fp8DotBits (bf8A bf8B : Bool) (a b : List Nat) (acc : Nat) : Nat :=
  dotBits (if bf8A then .bf8 else .fp8) (if bf8B then .bf8 else .fp8) false a b acc

/-! ## gfx11 model -/

/-- The gfx11 `pack(units, grid, frame_negative)`: round to a 24-bit significand first, then
flush below `2^-126` to zero (no subnormal results) and overflow to infinity; the sign is flipped
by `frameNegative`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/gfx11_dot2.h:95-119 @ e74d2436 -/
def gfx11Pack (units grid : Int) (frameNegative : Bool) : Nat :=
  if units = 0 then 0
  else
    let sign := if decide (units < 0) != frameNegative then 0x80000000 else 0
    let mag := units.natAbs
    let top : Int := Nat.log2 mag
    let sig := shiftRoundEven mag (top - 23)
    let (sig, exponent) := if sig = 0x1000000 then (sig >>> 1, top + grid + 1) else (sig, top + grid)
    if exponent < -126 then 0
    else if exponent > 127 then sign ||| 0x7f800000
    else sign ||| (exponent + 127).toNat <<< 23 ||| (sig &&& 0x7fffff)

/-- `gfx11_dot2_bits<Bf16, Packed>(a0, b0, a1, b1, acc, fp16_ovfl)`, the inherited gfx11 DOT2
model: factor NaNs, then invalid products (BF16 subnormal factors count as zero), opposing
product infinities, an accumulator NaN (quieted) and infinities give special results. Otherwise
C (FP32 subnormals flushed) and both products are placed on one grid in C's sign frame: an
opposing term contributes `-m - 1` for its floored magnitude `m`, also when zero. The sum is
packed with `gfx11Pack` (FP32, or truncated to BF16) or `packF16`, with C's sign as frame.
Upstream: emulation/rocjitsu/lib/arith/src/dot/gfx11_dot2.h:40-79,126-208 @ e74d2436 -/
def gfx11Dot2Bits (bf16 packed : Bool) (a0 b0 a1 b1 acc : Nat) (ovfl : Bool := false) : Nat :=
  let f : DotFormat := if bf16 then .bf16 else .f16
  let special (bits : Nat) : Nat := if packed then packedSpecial bf16 bits else bits
  let sig (x : Nat) : Nat := if bf16 && f.exponentField x == 0 then 0 else f.significand x
  let invalidPair (x y : Nat) : Bool := (f.inf x && sig y == 0) || (f.inf y && sig x == 0)
  let infSign (x y : Nat) : Option Bool :=
    if f.inf x || f.inf y then some (f.negative x != f.negative y) else none
  let prod (x y : Nat) : Term :=
    ⟨sig x * sig y, f.alignment x + f.alignment y - 2 * f.fractionBits, f.negative x != f.negative y⟩
  if f.nan a0 || f.nan b0 || f.nan a1 || f.nan b1 then special factorNan
  else if invalidPair a0 b0 || invalidPair a1 b1 then special invalidProductNan
  else
    let posInf := infSign a0 b0 == some false || infSign a1 b1 == some false
    let negInf := infSign a0 b0 == some true || infSign a1 b1 == some true
    if posInf && negInf then special invalidProductNan
    else if acc % 0x80000000 > 0x7f800000 then special (acc ||| quietNanBit)
    else
      let posInf := posInf || acc == 0x7f800000
      let negInf := negInf || acc == 0xff800000
      if posInf || negInf then
        special (if posInf && negInf then invalidProductNan
          else if negInf then 0xff800000 else 0x7f800000)
      else
        let p0 := prod a0 b0
        let p1 := prod a1 b1
        let accExp := acc >>> 23 &&& 255
        let c : Term :=
          ⟨if accExp ≠ 0 then acc &&& 0x7fffff ||| 0x800000 else 0, (accExp : Int) - 150,
            acc >>> 31 != 0⟩
        if c.sig = 0 ∧ p0.sig = 0 ∧ p1.sig = 0 then 0
        else
          let productGrid :=
            max (if p0.sig ≠ 0 then f.alignment a0 + f.alignment b0 else emptyExponent)
              (if p1.sig ≠ 0 then f.alignment a1 + f.alignment b1 else emptyExponent) - 24
          let cLeading := if packed && !bf16 then max (-14) c.leading else c.leading
          let grid := max productGrid (max cLeading (max p0.leading p1.leading) - 26)
          let total := [c, p0, p1].foldl (fun total t =>
            let shift := t.exp - grid
            let mag : Nat :=
              if t.sig = 0 ∨ shift ≤ -64 then 0
              else if shift < 0 then t.sig >>> (-shift).toNat
              else t.sig <<< shift.toNat
            total + if t.neg != c.neg then -(mag : Int) - 1 else mag) 0
          if packed then
            (if bf16 then gfx11Pack total grid c.neg >>> 16 else packF16 total grid c.neg ovfl)
          else gfx11Pack total grid c.neg

/-! ## Conversions -/

/-- `float_to_bf16`: nearest-even FP32 → BF16; a NaN keeps its high half and is quieted.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:80-86 @ e74d2436 -/
def f32ToBf16 (x : BitVec 32) : BitVec 16 :=
  let bits := x.toNat
  if bits % 0x80000000 > 0x7f800000 then BitVec.ofNat 16 (bits >>> 16 ||| 0x40)
  else BitVec.ofNat 16 ((bits + 0x7fff + (bits >>> 16 &&& 1)) >>> 16)

/-- `packed16::widen<Bf16>`: a 16-bit FP16 or BF16 encoding widened exactly to FP32 (signaling
NaNs kept), equal to `f16_to_float`/`bf16_to_float`.
Upstream: emulation/rocjitsu/lib/arith/src/common/packed16.h:17-38 @ e74d2436 -/
def widen16 (bf16 : Bool) (h : BitVec 16) : BitVec 32 := if bf16 then bf16ToF32 h else f16ToF32 h

/-- The 16-bit half of a word at bit `shift` (`uint16_t(x >> shift)`). -/
def half16 (x : BitVec 32) (shift : Nat) : BitVec 16 := (x >>> shift).setWidth 16

/-- `x ^ 0x8000` when `negate`. -/
def flipSign16 (x : BitVec 16) (negate : Bool) : BitVec 16 := if negate then x ^^^ 0x8000 else x

/-- C after `RJ_ARITH_DOT_ABS_C` then `RJ_ARITH_DOT_NEG_C`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:103-105 @ e74d2436 -/
def dotAccumulator (c : BitVec 32) (inst : BitVec 64) : BitVec 32 :=
  (c &&& (if inst &&& dotAbsC != 0 then 0x7fffffff else 0xffffffff)) ^^^
    (if inst &&& dotNegC != 0 then 0x80000000 else 0)

/-! ## Entry kernels -/

/-- The outcome of a DOT call on `n` lanes: the destination and the lanes written (EXEC, after
DPP16 filtering).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:126-131 @ e74d2436 -/
structure DotResult (n : Nat) where
  d : Vgpr n
  written : BitVec n

/-- An unchanged destination.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:38-40 @ e74d2436 -/
def DotResult.unchanged {n : Nat} (d : Vgpr n) : DotResult n := ⟨d, 0⟩

/-- Wave64 result from two Wave32 halves, low half first.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:163-172 @ e74d2436 -/
def DotResult.ofHalves (lo hi : DotResult 32) : DotResult 64 :=
  ⟨Vgpr.ofHalves lo.d hi.d, hi.written ++ lo.written⟩

/-- Write `f i` to the active lanes of `d`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:126-130 @ e74d2436 -/
def DotResult.map {n : Nat} (exec : BitVec n) (d : Vgpr n) (f : Fin n → BitVec 32) : DotResult n :=
  ⟨Vgpr.mapExec exec d f, exec⟩

/-! ### FP16/BF16 DOT2 with FP32 results (`dot.cpp`) -/

/-- One lane of `dot<Bf16, Gfx11>`: the two factor pairs selected by LO_A_HIGH/LO_B_HIGH/
HI_A_LOW/HI_B_LOW and negated by NEG_LO/NEG_HI, C with ABS/NEG; exact modes run `gfx12DotBits`
(N = 2) or `gfx11Dot2Bits`, Loose two `fmaf` steps from C (NaN-free, source order). CLAMP is
accepted and ignored.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:83-124 @ e74d2436 -/
def dot2F32Lane (bf16 gfx11 exact : Bool) (inst : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let shift (flag : BitVec 64) (set unset : Nat) : Nat := if inst &&& flag != 0 then set else unset
  let left0 := flipSign16 (half16 a (shift Int.dotLoAHigh 16 0)) (inst &&& dotNegLoA != 0)
  let left1 := flipSign16 (half16 a (shift Int.dotHiALow 0 16)) (inst &&& dotNegHiA != 0)
  let right0 := flipSign16 (half16 b (shift Int.dotLoBHigh 16 0)) (inst &&& dotNegLoB != 0)
  let right1 := flipSign16 (half16 b (shift Int.dotHiBLow 0 16)) (inst &&& dotNegHiB != 0)
  let acc := dotAccumulator c inst
  if exact then
    BitVec.ofNat 32 <|
      if gfx11 then gfx11Dot2Bits bf16 false left0.toNat right0.toNat left1.toNat right1.toNat acc.toNat
      else gfx12DotBits bf16 false [left0.toNat, left1.toNat] [right0.toNat, right1.toNat] acc.toNat
  else
    fmaChain .f32 .ab 2 (fun j => widen16 bf16 (if j = 0 then left0 else left1))
      (fun j => widen16 bf16 (if j = 0 then right0 else right1)) acc

/-- `dot<Bf16, Gfx11>` on one Wave32: DPP routes A (bits 32..63, `Dpp.dispatch`); then
`instruction_flags` bits outside 0..10 are INVALID_FLAGS (no guest FP control is accepted), an
empty EXEC changes nothing, and every active lane gets `dot2F32Lane` (`flags` already resolved).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:23-132 @ e74d2436 -/
def dot2F32 (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (DotResult 32) :=
  Dpp.dispatch exec inst a fun inst exec a => do
    validate flags (inst &&& ~~~0x7ff)
    if exec == 0 then return .unchanged d
    return .map exec d fun i => dot2F32Lane bf16 gfx11 (isExact flags) inst a[i] b[i] c[i]

/-- `dot_wave64<Bf16, Gfx11>`: the controls validated on an empty Wave32 first, then the two
halves with their EXEC halves and DPP row masks.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:135-174 @ e74d2436 -/
def dot2F32Wave64 (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => dot2F32 bf16 gfx11 flags inst exec (d.half h) (a.half h) (b.half h) (c.half h))
    DotResult.ofHalves

/-- The prologue of the FP16/BF16 DOT2 entries (`dot.cpp`, `half_dot.cpp`): resolve
Compatibility to strict, reject reserved semantics, and with `noStatus` (gfx11, packed results)
reject strict with FP status (UNSUPPORTED_FP_STATUS). Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:210-223 @ e74d2436 -/
def dotPrologue (flags : BitVec 64) (noStatus : Bool) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if noStatus && reportsFpStatus flags then throw .unsupportedFpStatus
  return flags

/-- `V_DOT2_F32_F16/BF16` entries, Wave32 (`gfx11`: the `trapsts` forms, mode 3 unsupported;
gfx12: `excp_flag_user` is never written).
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:180-243 @ e74d2436 -/
def dot2F32Entry (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (DotResult 32) := do
  let flags ← dotPrologue flags gfx11
  dot2F32 bf16 gfx11 flags inst exec d a b c

/-- `V_DOT2_F32_F16/BF16` entries, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:267-330 @ e74d2436 -/
def dot2F32EntryWave64 (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) := do
  let flags ← dotPrologue flags gfx11
  dot2F32Wave64 bf16 gfx11 flags inst exec d a b c

/-- The `V_DOT2ACC_F32_F16` check (gfx11 VOP2 form): any of `instruction_flags` bits 0..31 is
UNSUPPORTED_FP_STATUS in mode 3 and INVALID_FLAGS otherwise; DPP (bits 32..63) passes.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:256-260 @ e74d2436 -/
def dot2AccCheck (flags inst : BitVec 64) : Except RjError Unit :=
  if inst &&& 0xffffffff != 0 then
    .error (if reportsFpStatus flags then .unsupportedFpStatus else .invalidFlags)
  else .ok ()

/-- `rj_arith_v_dot2acc_f32_f16_w32`: the prologue and `dot2AccCheck`, then the gfx11 FP16 DOT2
with D as C.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:248-262 @ e74d2436 -/
def dot2AccEntry (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (DotResult 32) := do
  let flags ← dotPrologue flags false
  dot2AccCheck flags inst
  dot2F32Entry false true flags inst exec d a b d

/-- `rj_arith_v_dot2acc_f32_f16_w64`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/dot.cpp:335-349 @ e74d2436 -/
def dot2AccEntryWave64 (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (DotResult 64) := do
  let flags ← dotPrologue flags false
  dot2AccCheck flags inst
  dot2F32EntryWave64 false true flags inst exec d a b d

/-! ### FP16/BF16 DOT2 with packed 16-bit results (`half_dot.cpp`) -/

/-- The ABS (`controls & 0x8`) then NEG (`controls & 0x1`) modifiers of one 16-bit operand; B and C
use the controls shifted right by 1 and 2.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:65-73 @ e74d2436 -/
def halfModify (x : BitVec 16) (controls : BitVec 64) : BitVec 16 :=
  let x := if controls &&& aluAbsA != 0 then x &&& 0x7fff else x
  if controls &&& aluNegA != 0 then x ^^^ 0x8000 else x

/-- `input<Bf16>` of the Loose path: the modifiers, BF16 encodings with a zero exponent flushed to
signed zero, then widened.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:22-37 @ e74d2436 -/
def halfInput (bf16 : Bool) (x : BitVec 16) (controls : BitVec 64) : BitVec 32 :=
  let x := halfModify x controls
  let x := if bf16 && x &&& 0x7f80 == 0 then x &&& 0x8000 else x
  widen16 bf16 x

/-- The 16-bit result of one lane of the packed DOT2 (`dot<Bf16, Gfx11>` in `half_dot.cpp`): both
halves of A and B with their modifiers, C's half (HIGH_C) with its modifiers; exact modes widen C
and run `gfx11Dot2Bits` or `gfx12DotBits` (N = 2) with packed results and FP16_OVFL; Loose rounds
`(a0 * b0 + a1 * b1) + c` in host FP32 (NaN-free, source order) to BF16 (subnormal results
flushed to signed zero) or FP16 (`float_to_f16` with FP16_OVFL).
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:62-139 @ e74d2436 -/
def halfDotLane (bf16 gfx11 exact ovfl : Bool) (inst : BitVec 64) (a b c : BitVec 32) : BitVec 16 :=
  let cHalf := half16 c (if inst &&& aluHighC != 0 then 16 else 0)
  if exact then
    let av (h : Nat) := halfModify (half16 a (16 * h)) inst
    let bv (h : Nat) := halfModify (half16 b (16 * h)) (inst >>> 1)
    let wide := widen16 bf16 (halfModify cHalf (inst >>> 2))
    BitVec.ofNat 16 <|
      if gfx11 then
        gfx11Dot2Bits bf16 true (av 0).toNat (bv 0).toNat (av 1).toNat (bv 1).toNat wide.toNat ovfl
      else gfx12DotBits bf16 true [(av 0).toNat, (av 1).toNat] [(bv 0).toNat, (bv 1).toNat] wide.toNat ovfl
  else
    let p0 := Host.mul .f32 (halfInput bf16 (half16 a 0) inst) (halfInput bf16 (half16 b 0) (inst >>> 1))
    let p1 := Host.mul .f32 (halfInput bf16 (half16 a 16) inst) (halfInput bf16 (half16 b 16) (inst >>> 1))
    let value := Host.add .f32 (Host.add .f32 p0 p1) (halfInput bf16 cHalf (inst >>> 2))
    if bf16 then
      let r := f32ToBf16 value
      if r &&& 0x7f80 == 0 then r &&& 0x8000 else r
    else f32ToF16 value ovfl

/-- `dot<Bf16, Gfx11>` of `half_dot.cpp` on one Wave32: DPP routes A; the six ABS/NEG bits and
HIGH_C/HIGH_D are the accepted controls, input/output denormal flushing and IEEE mode the
accepted (ignored) FP flags; an empty EXEC changes nothing; active lanes replace the half of D
that HIGH_D selects, keeping the other half.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:41-146 @ e74d2436 -/
def halfDot (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (DotResult 32) :=
  Dpp.dispatch exec inst a fun inst exec a => do
    validate flags (inst &&& ~~~(63 ||| aluHighC ||| aluHighD))
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode)
    if exec == 0 then return .unchanged d
    let dShift := if inst &&& aluHighD != 0 then 16 else 0
    let ovfl := flags &&& fp16Ovfl != 0
    return .map exec d fun i =>
      let r := halfDotLane bf16 gfx11 (isExact flags) ovfl inst a[i] b[i] c[i]
      (d[i] &&& ~~~((0xffff : BitVec 32) <<< dShift)) ||| r.setWidth 32 <<< dShift

/-- `dot_wave64<Bf16, Gfx11>` of `half_dot.cpp`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:150-199 @ e74d2436 -/
def halfDotWave64 (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => halfDot bf16 gfx11 flags inst exec (d.half h) (a.half h) (b.half h) (c.half h))
    DotResult.ofHalves

/-- `V_DOT2_F16_F16`/`V_DOT2_BF16_BF16` entries, Wave32: strict Compatibility, mode 3
unsupported.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:206-270 @ e74d2436 -/
def halfDotEntry (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (DotResult 32) := do
  let flags ← dotPrologue flags true
  halfDot bf16 gfx11 flags inst exec d a b c

/-- `V_DOT2_F16_F16`/`V_DOT2_BF16_BF16` entries, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/dot/half_dot.cpp:276-340 @ e74d2436 -/
def halfDotEntryWave64 (bf16 gfx11 : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) := do
  let flags ← dotPrologue flags true
  halfDotWave64 bf16 gfx11 flags inst exec d a b c

/-! ### FP8/BF8 DOT4 (`fp8_dot.cpp`) -/

/-- One lane of `dot<Bf8A, Bf8B>`: with half selectors, A and B are first staged by
`with_dot_halves`; C with ABS/NEG; exact modes run `fp8DotBits` on the four bytes, Loose four
`fmaf` steps from C (NaN-free, source order).
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:48-105 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/dot/operand_halves.h:19-33 @ e74d2436 -/
def fp8DotLane (bf8A bf8B exact : Bool) (inst : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let staged := inst &&& Int.dotHalfSelection != 0
  let a := if staged then Int.dotHalves inst 0 a else a
  let b := if staged then Int.dotHalves inst 1 b else b
  let byte (x : BitVec 32) (i : Nat) : BitVec 8 := (x >>> (8 * i)).setWidth 8
  let acc := dotAccumulator c inst
  if exact then
    BitVec.ofNat 32 <| fp8DotBits bf8A bf8B ((List.range 4).map fun i => (byte a i).toNat)
      ((List.range 4).map fun i => (byte b i).toNat) acc.toNat
  else
    fmaChain .f32 .ab 4 (fun i => fp8ToF32 bf8A (byte a i)) (fun i => fp8ToF32 bf8B (byte b i)) acc

/-- `dot<Bf8A, Bf8B>` on one Wave32: DPP routes A; the half selectors, NEG_C and ABS_C are the
accepted controls (no guest FP control); an empty EXEC changes nothing; active lanes get
`fp8DotLane`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:22-112 @ e74d2436 -/
def fp8Dot (bf8A bf8B : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (DotResult 32) :=
  Dpp.dispatch exec inst a fun inst exec a => do
    validate flags (inst &&& ~~~(Int.dotHalfSelection ||| dotNegC ||| dotAbsC))
    if exec == 0 then return .unchanged d
    return .map exec d fun i => fp8DotLane bf8A bf8B (isExact flags) inst a[i] b[i] c[i]

/-- `dot_wave64<Bf8A, Bf8B>`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:116-146 @ e74d2436 -/
def fp8DotWave64 (bf8A bf8B : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => fp8Dot bf8A bf8B flags inst exec (d.half h) (a.half h) (b.half h) (c.half h))
    DotResult.ofHalves

/-- `V_DOT4_F32_{FP8,BF8}_{FP8,BF8}` entries, Wave32: strict Compatibility (mode 3 runs the
exact model; there is no status operand).
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:152-196 @ e74d2436 -/
def fp8DotEntry (bf8A bf8B : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (DotResult 32) := do
  let flags ← dotPrologue flags false
  fp8Dot bf8A bf8B flags inst exec d a b c

/-- `V_DOT4_F32_{FP8,BF8}_{FP8,BF8}` entries, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/dot/fp8_dot.cpp:200-244 @ e74d2436 -/
def fp8DotEntryWave64 (bf8A bf8B : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (DotResult 64) := do
  let flags ← dotPrologue flags false
  fp8DotWave64 bf8A bf8B flags inst exec d a b c

/-! ### CDNA DOT2 (`cdna_dot.cpp`) -/

/-- One lane of the CDNA `dot<Bf16, Accumulate>`: the factor halves selected and negated as in
`dot2F32Lane`, widened; `(a0 * b0 + a1 * b1) + c` in host FP32 (every call of this path is
NaN-free, source order).
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:173-192 @ e74d2436 -/
def cdnaLane (bf16 : Bool) (mode : BitVec 64) (a b c : BitVec 32) : BitVec 32 :=
  let factor (x : BitVec 32) (shift : Nat) (negate : Bool) : BitVec 32 :=
    widen16 bf16 (flipSign16 (half16 x shift) negate)
  let a0 := if mode &&& Int.dotLoAHigh != 0 then 16 else 0
  let b0 := if mode &&& Int.dotLoBHigh != 0 then 16 else 0
  let a1 := if mode &&& Int.dotHiALow != 0 then 0 else 16
  let b1 := if mode &&& Int.dotHiBLow != 0 then 0 else 16
  let low := Host.mul .f32 (factor a a0 (mode &&& dotNegLoA != 0)) (factor b b0 (mode &&& dotNegLoB != 0))
  let high := Host.mul .f32 (factor a a1 (mode &&& dotNegHiA != 0)) (factor b b1 (mode &&& dotNegHiB != 0))
  Host.add .f32 (Host.add .f32 low high) (dotAccumulator c mode)

/-- The CDNA prologue: resolve Compatibility to Loose; reject controls (all of them for the
accumulating DOT2C, bits above 10 otherwise; DPP included) and FP flags other than the ignored
matrix controls (INVALID_FLAGS). Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:137-140 @ e74d2436 -/
def cdnaPrologue (accumulate : Bool) (flags mode : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (mode &&& ~~~(if accumulate then 0 else 0x7ff)) RjArith.Matrix.matrixIgnoredFpFlags
  return flags

/-- The CDNA `dot<Bf16, Accumulate>` on any wave size: `cdnaPrologue`, the exact modes 2 and 3
UNSUPPORTED_SEMANTICS (best effort runs the Loose model), an empty EXEC changes nothing, active
lanes get `cdnaLane` with C, or D for DOT2C.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:131-195 @ e74d2436 -/
def cdnaDot {n : Nat} (bf16 accumulate : Bool) (flags mode : BitVec 64) (exec : BitVec n)
    (d a b c : Vgpr n) : Except RjError (DotResult n) := do
  let flags ← cdnaPrologue accumulate flags mode
  if semBestEffort < flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return .unchanged d
  let c := if accumulate then d else c
  return .map exec d fun i => cdnaLane bf16 mode a[i] b[i] c[i]

/-- `decode` of `dot2_f16_gfx950_exact`: an FP32 encoding (a widened FP16 factor) as a signed
11-bit significand on the `2^-14` floor, its exponent, and whether it is an infinity or NaN.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:27-37 @ e74d2436 -/
def gfx950Decode (bits : Nat) : Int × Int × Bool :=
  let ef : Int := (bits >>> 23 &&& 0xff : Nat)
  let e := max ef 1 - 127
  let fm : Nat := bits &&& 0x7fffff ||| (if ef ≠ 0 then 0x800000 else 0)
  let below := min (max (-14 - e) 0) 31
  let mag : Int := (fm >>> below.toNat >>> 13 : Nat)
  (if bits >>> 31 != 0 then -mag else mag, max e (-14), ef == 0xff)

/-- `dot2_f16_gfx950_exact(lo_a, lo_b, hi_a, hi_b, c)`: both FP16 products exactly, aligned to
the larger product exponent by truncation toward zero (in sixteenths), combined with C on the
larger of the two exponents by arithmetic floor, normalised to a 32-bit window and rounded to
nearest even into an FP32 encoding (an exponent field `exp + 126` plus a 24-bit significand,
saturating at infinity); a zero magnitude is +0. Infinities and NaNs among the factors and C
override the result: a NaN, ∞ × 0 or opposing infinities give `0xffc00000`, else the signed
infinity.
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:22-123 @ e74d2436 -/
def gfx950Exact (loA loB hiA hiB : BitVec 16) (c : BitVec 32) : BitVec 32 :=
  let a0 := (f16ToF32 loA).toNat
  let a1 := (f16ToF32 hiA).toNat
  let b0 := (f16ToF32 loB).toNat
  let b1 := (f16ToF32 hiB).toNat
  let (am0, ae0, ai0) := gfx950Decode a0
  let (am1, ae1, ai1) := gfx950Decode a1
  let (bm0, be0, bi0) := gfx950Decode b0
  let (bm1, be1, bi1) := gfx950Decode b1
  let pm0 := am0 * bm0
  let pm1 := am1 * bm1
  let pe0 : Int := if pm0 ≠ 0 then ae0 + be0 else -999
  let pe1 : Int := if pm1 ≠ 0 then ae1 + be1 else -999
  let topE := max (max (-999) pe0) pe1
  let alignOne (pm pe : Int) : Int :=
    if pm = 0 then 0
    else
      let rsh := topE - pe
      let scaled := pm * 16
      if rsh ≤ 0 then scaled
      else if rsh < 62 then (scaled + (if scaled < 0 then 2 ^ rsh.toNat - 1 else 0)) / 2 ^ rsh.toNat
      else 0
  let dotSum := alignOne pm0 pe0 + alignOne pm1 pe1
  let cb := c.toNat
  let cef : Int := (cb >>> 23 &&& 0xff : Nat)
  let ce := max cef 1 - 127
  let cmag : Int := (cb &&& 0x7fffff ||| (if cef ≠ 0 then 0x800000 else 0) : Nat)
  let cm := if cb >>> 31 != 0 then -cmag else cmag
  let te := max topE ce
  let dotPart := dotSum * 256 / 2 ^ (min (te - topE) 63).toNat
  let cPart := cm * 2 / 2 ^ (min (te - ce) 63).toNat * 256
  let total := dotPart + cPart
  let ttop : Int := Nat.log2 (total.natAbs ||| 1)
  let ne := max (ttop + te - 32) (-126)
  let right := ne - te + 1
  let lsh := min (max (-right) 0) 31
  let rsh := min (max right 0) 63
  let fixed := total * 2 ^ lsh.toNat / 2 ^ rsh.toNat
  let mag := fixed.natAbs
  let tb : Int := Nat.log2 (mag ||| 1)
  let exp := max (tb + ne - 31) (-126)
  let dropped := (min (max (exp - 23 - ne + 31) 1) 63).toNat
  let kept := mag >>> dropped
  let rem := mag % 2 ^ dropped
  let half := 2 ^ (dropped - 1)
  let rup := if decide (rem > half) || (rem == half && kept % 2 == 1) then 1 else 0
  let bits := (exp + 126).toNat <<< 23 + kept + rup
  let bounded := min bits 0x7f800000
  let res : Nat :=
    if mag ≠ 0 ∧ bounded ≠ 0 then bounded ||| (if fixed < 0 then 0x80000000 else 0) else 0
  if ai0 || ai1 || bi0 || bi1 || cef == 0xff then
    let classify (ab bb : Nat) : Bool × Option Bool :=
      let s := (ab ^^^ bb) >>> 31 != 0
      let aS := ab >>> 23 &&& 0xff == 0xff
      let bS := bb >>> 23 &&& 0xff == 0xff
      let an := aS && ab &&& 0x7fffff != 0
      let bn := bS && bb &&& 0x7fffff != 0
      let az := ab &&& 0x7fffffff == 0
      let bz := bb &&& 0x7fffffff == 0
      if an || bn || (aS && bz) || (bS && az) then (true, none)
      else if aS || bS then (false, some s) else (false, none)
    let (n0, i0) := classify a0 b0
    let (n1, i1) := classify a1 b1
    let (nc, ic) : Bool × Option Bool :=
      if cef == 0xff then (if cb &&& 0x7fffff != 0 then (true, none) else (false, some (cb >>> 31 != 0)))
      else (false, none)
    let nan := n0 || n1 || nc
    let pos := i0 == some false || i1 == some false || ic == some false
    let neg := i0 == some true || i1 == some true || ic == some true
    if nan || (pos && neg) then 0xffc00000
    else if pos then 0x7f800000
    else if neg then 0xff800000
    else BitVec.ofNat 32 res
  else BitVec.ofNat 32 res

/-- `dot_f16_gfx950<Accumulate>` on any wave size: the CDNA prologue, strict with FP status
UNSUPPORTED_FP_STATUS, Loose (resolved Compatibility included) the CDNA host-float model; the
exact modes 1 and 2: an empty EXEC changes nothing, active lanes get `gfx950Exact` of the selected
and negated halves and C with ABS/NEG (D for DOT2C).
Upstream: emulation/rocjitsu/lib/arith/src/dot/cdna_dot.cpp:269-310 @ e74d2436 -/
def dotF16Gfx950 {n : Nat} (accumulate : Bool) (flags mode : BitVec 64) (exec : BitVec n)
    (d a b c : Vgpr n) : Except RjError (DotResult n) := do
  let flags ← cdnaPrologue accumulate flags mode
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if !isExact flags then return ← cdnaDot false accumulate flags mode exec d a b c
  if exec == 0 then return .unchanged d
  let c := if accumulate then d else c
  let a0 := if mode &&& Int.dotLoAHigh != 0 then 16 else 0
  let b0 := if mode &&& Int.dotLoBHigh != 0 then 16 else 0
  let a1 := if mode &&& Int.dotHiALow != 0 then 0 else 16
  let b1 := if mode &&& Int.dotHiBLow != 0 then 0 else 16
  return .map exec d fun i =>
    gfx950Exact (flipSign16 (half16 a[i] a0) (mode &&& dotNegLoA != 0))
      (flipSign16 (half16 b[i] b0) (mode &&& dotNegLoB != 0))
      (flipSign16 (half16 a[i] a1) (mode &&& dotNegHiA != 0))
      (flipSign16 (half16 b[i] b1) (mode &&& dotNegHiB != 0)) (dotAccumulator c[i] mode)

/-! ## Checks -/

/-- gfx12 model examples: `1·1 + 1·1 + 0 = 2`; a factor NaN; ∞ × 0; an accumulator NaN is
quieted; `−0 + (−0)·1` stays −0 only through C's floor rule (here `1·(−0)` with C = −0 gives +0);
the FP8 DOT4 `1·1 + 0 + 0 + 0 + 0.5 = 1.5`; packed FP16 `1·1 + 1·1 + 1 = 3` (0x4200) and the
packed FP16 factor NaN payload. -/
theorem dotBits_examples :
    gfx12DotBits false false [0x3c00, 0x3c00] [0x3c00, 0x3c00] 0 = 0x40000000 ∧
    gfx12DotBits false false [0x7e00, 0x3c00] [0x3c00, 0x3c00] 0 = factorNan ∧
    gfx12DotBits false false [0x7c00, 0x3c00] [0x0000, 0x3c00] 0 = invalidProductNan ∧
    gfx12DotBits false false [0x3c00, 0x3c00] [0x3c00, 0x3c00] 0x7f800001 = 0x7fc00001 ∧
    gfx12DotBits false false [0x3c00, 0x0000] [0x8000, 0x0000] 0x80000000 = 0 ∧
    fp8DotBits false false [0x38, 0, 0, 0] [0x38, 0, 0, 0] 0x3f000000 = 0x3fc00000 ∧
    gfx12DotBits false true [0x3c00, 0x3c00] [0x3c00, 0x3c00] 0x3f800000 = 0x4200 ∧
    gfx12DotBits false true [0x7e00, 0x3c00] [0x3c00, 0x3c00] 0 = 0xfe3d := by
  decide +kernel

/-- gfx11 model examples: `1·1 + 1·1 + 0 = 2`, `1·1 + 1·1 + 1 = 3` packed FP16, a factor NaN,
and the opposing zero product, which costs one grid unit in C's sign frame. With C = 1 the grid
is `2^-26` and the FP32 rounding removes the unit (`1 + (−0)·1 + 0·0 = 1`, `0x3f800000`); with
C = +0 the `1·1` product sets a `2^-24` grid and the unit survives (`1·1 + (−0)·1 + 0 = 1 - 2^-24`,
`0x3f7fffff`). Both match the strict `rj_arith_v_dot2_f32_f16_w32`.
Upstream: emulation/rocjitsu/lib/arith/src/dot/gfx11_dot2.h:103,180-198 @ e74d2436 -/
theorem gfx11Dot2Bits_examples :
    gfx11Dot2Bits false false 0x3c00 0x3c00 0x3c00 0x3c00 0 = 0x40000000 ∧
    gfx11Dot2Bits false true 0x3c00 0x3c00 0x3c00 0x3c00 0x3f800000 = 0x4200 ∧
    gfx11Dot2Bits false false 0x8000 0x3c00 0x0000 0x0000 0x3f800000 = 0x3f800000 ∧
    gfx11Dot2Bits false false 0x3c00 0x3c00 0x8000 0x3c00 0 = 0x3f7fffff ∧
    gfx11Dot2Bits true false 0x7fc1 0x3f80 0 0 0 = factorNan := by
  decide +kernel

/-- gfx950 exact examples: `1·1 + 1·1 + 0 = 2`, `1·1 + 0 + 1 = 2`, ∞ × 0, `∞ + 1`. -/
theorem gfx950Exact_examples :
    gfx950Exact 0x3c00 0x3c00 0x3c00 0x3c00 0 = 0x40000000 ∧
    gfx950Exact 0x3c00 0x3c00 0 0 0x3f800000 = 0x40000000 ∧
    gfx950Exact 0x7c00 0 0 0 0 = 0xffc00000 ∧
    gfx950Exact 0x7c00 0x3c00 0 0 0x3f800000 = 0x7f800000 := by
  decide +kernel

end RjArith.Amdgpu.Dot
