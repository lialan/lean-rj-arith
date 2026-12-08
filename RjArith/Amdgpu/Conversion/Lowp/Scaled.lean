-- SPDX-License-Identifier: MIT
import RjArith.Float.Narrow
import RjArith.Amdgpu.Policy
import RjArith.Amdgpu.Conversion.Lowp.Encoding

/-!
# Scaled FP8/BF8/FP4 conversions (gfx950 SCALEF32, single and pair)

The kernels of `src/conversion/scaled_narrow.cpp` and `src/conversion/scaled_widen.cpp` at CPU
level 0, for any wave size (these entries have no DPP; Wave32 and Wave64 run the same loop):

- `narrow` is `convert<Lanes, Src, Dst, Stochastic>` of the scaled narrowing: Compatibility
  resolves to strict, the accepted controls are validated (CVT_BYTE for stochastic and FP4 forms,
  else HIGH_D; FLUSH_INPUT_DENORMALS), then per active lane each source element is decoded
  (`decodeSource`: FP32, or the low FP16/BF16 half, input denormals optionally flushed), divided
  by the E8M0-style scale `2^(e - 127)` through the host multiplication by its exact reciprocal
  (`scaleElem`; exponent 255 substitutes the quiet NaN of the element's sign) and encoded by
  `RjArith.Float.Narrow.scaledNarrowEncode` with the gfx950 rules; pair forms encode a second
  element (stochastic FP4 with the next seed, `nextSeed`), and the result replaces the selected
  byte, half or FP4 pair of D;
- `widen` is `convert<Lanes, Src, Dst, Packed>` of the scaled widening: validation (HIGH_A or
  CVT_BYTE, HIGH_D for single FP16 results; FLUSH_OUTPUT_DENORMALS), then per active lane each
  selected FP4/FP8/BF8 element is decoded (`decodeGfx950`, NaNs as `0xffc00000`), multiplied by
  `2^(e - 127)` on the host and rounded to the destination (`encodeScaledWiden`); exponent 255
  gives the destination's negative quiet NaN.

Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:1-129 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:1-119 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen_impl.h:12-30 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.Lowp.Scaled
open RjArith RjArith.Float RjArith.Float.Narrow
open RjArith.Float.Half (f16ToF32 fp8ToF32)

/-! ## Scales -/

/-- The scale exponent field, bits 23..30 of an FP32 scale operand.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:86 @ e74d2436 -/
def scaleExponent (scale : BitVec 32) : Nat := ((scale >>> 23) &&& 255).toNat

/-- The exact reciprocal of the scale `2^(e - 127)` as FP32 bits: `2^(127 - e)`, the subnormal
`2^-127` for `e = 254`; `1.0` for `e = 255`, whose result is replaced by a NaN.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:86-91 @ e74d2436 -/
def inverseScale (exponent : Nat) : BitVec 32 :=
  if exponent == 255 then 0x3f800000
  else if exponent == 254 then 0x00400000
  else BitVec.ofNat 32 ((254 - exponent) * 2 ^ 23)

/-- The scale `2^(e - 127)` of a widening as FP32 bits; exponent zero is the subnormal `2^-127`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:83-86 @ e74d2436 -/
def widenScale (exponent : Nat) : BitVec 32 :=
  if exponent == 0 then 0x00400000 else BitVec.ofNat 32 (exponent * 2 ^ 23)

/-! ## Narrowing -/

/-- `decode<Src>(raw, flush_input)`: an FP32 source, or the low half of `raw` as FP16
(`f16_to_float`, NaNs unquieted) or BF16 (the high half of an FP32); with `flushInput` a source
with a zero exponent field becomes the zero of its sign (`flush_denorm_f32` on FP32 and BF16).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:22-34 @ e74d2436 -/
def decodeSource (src : Source) (flushInput : Bool) (raw : BitVec 32) : BitVec 32 :=
  match src with
  | .f16 =>
    let h : BitVec 16 := raw.setWidth 16
    f16ToF32 (if flushInput then Format.f16.flushSubnormal h else h)
  | .bf16 =>
    let b := (raw.setWidth 16).setWidth 32 <<< 16
    if flushInput then flushDenormF32 b else b
  | .f32 => if flushInput then flushDenormF32 raw else raw

/-- `scale_elem`: the decoded source divided by the scale, as the host FP32 product with the
exact reciprocal (one rounding; a NaN source is quieted, x86 SSE rule); exponent 255 gives the
quiet NaN of the decoded value's sign.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:92-98 @ e74d2436 -/
def scaleElem (src : Source) (flushInput : Bool) (exponent : Nat) (raw : BitVec 32) :
    BitVec 32 :=
  let decoded := decodeSource src flushInput raw
  if exponent == 255 then (decoded &&& 0x80000000) ||| 0x7fc00000
  else Host.mulF32 decoded (inverseScale exponent)

/-- The rounding of an element: nearest even, or stochastic with `seed`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:99-101 @ e74d2436 -/
def rounding (stochastic : Bool) (seed : BitVec 32) : Narrow.Rounding :=
  if stochastic then .stochastic seed else .nearestEven

/-- The controls a scaled narrowing accepts: CVT_BYTE for stochastic and FP4 forms, else HIGH_D.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:42-46 @ e74d2436 -/
def narrowKnown (dst : Dest) (stochastic : Bool) : BitVec 64 :=
  if stochastic || dst == .fp4 then cvtByte3 else aluHighD

/-- One lane of the scaled narrowing loop: A (FP32, or the low FP16/BF16 half) scaled and encoded
(seed B when stochastic); pair forms (RNE, and stochastic FP4) encode a second element (B for
FP32 RNE, A[1] for stochastic FP32 FP4, A's high half for FP16/BF16) with the next seed, shifted
by 8 bits (4 for FP4); the result replaces the selected bits of the old destination word.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:77-119 @ e74d2436 -/
def narrowLane (src : Source) (dst : Dest) (stochastic saturate flushInput : Bool) (shift : Nat)
    (old a0 a1 b scale : BitVec 32) : BitVec 32 :=
  let fp4 := dst == .fp4
  let exponent := scaleExponent scale
  let seed := if stochastic then b else 0
  let encode (seed raw : BitVec 32) : BitVec 32 :=
    scaledNarrowEncode dst true (rounding stochastic seed) (scaleElem src flushInput exponent raw)
      saturate (sigMask src)
  let value := encode seed a0
  let value :=
    if !stochastic || fp4 then
      let upper := if src == .f32 then (if stochastic then a1 else b) else a0 >>> 16
      let next := if stochastic then nextSeed seed else 0
      value ||| (encode next upper <<< (if fp4 then 4 else 8))
    else value
  let selected : BitVec 32 := (if stochastic || fp4 then 0xff else 0xffff) <<< shift
  (old &&& ~~~selected) ||| (value <<< shift)

/-- `convert<Lanes, Src, Dst, Stochastic>` of `scaled_narrow.cpp` on `n` lanes: Compatibility
resolves to strict; validate the controls (`narrowKnown`) and the guest flags (FLUSH_INPUT
accepted); an empty EXEC changes nothing; then every active lane gets `narrowLane` with the scale
C (stochastic and FP32 forms) or B. `a1` is the second A register of stochastic FP32 FP4; `c` is
unused by the FP16/BF16 pair forms, which have none.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_narrow.cpp:36-128 @ e74d2436 -/
def narrow {n : Nat} (src : Source) (dst : Dest) (stochastic : Bool) (flags : BitVec 64)
    (exec : BitVec n) (mode : BitVec 64) (d a0 a1 b c : Vgpr n) :
    Except RjError (Result n 1) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~(narrowKnown dst stochastic)) fpFlushInputDenormals
  if exec == 0 then return .unchanged #v[d]
  let scale := if stochastic || src == .f32 then c else b
  let shift :=
    if stochastic || dst == .fp4 then 8 * cvtByte mode
    else if mode &&& aluHighD != 0 then 16 else 0
  let g := GuestFp.ofFlags flags
  let saturate := g.fp16Ovfl
  let flushInput := g.flushIn
  return ⟨#v[Vgpr.mapExec exec d fun lane =>
    narrowLane src dst stochastic saturate flushInput shift d[lane] a0[lane] a1[lane] b[lane]
      scale[lane]], exec⟩

/-! ## Widening -/

/-- Source formats of scaled widening (`ScaledSource`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.h:10 @ e74d2436 -/
inductive WSource where
  | fp4
  | fp8
  | bf8
  | fp6
  | bf6
  deriving DecidableEq, Repr

/-- The OCP format of a scaled widening source.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:20-36 @ e74d2436 -/
def WSource.format : WSource → Format
  | .fp4 => .fp4E2M1
  | .fp8 => .fp8E4M3
  | .bf8 => .bf8E5M2
  | .fp6 => .fp6E2M3
  | .bf6 => .fp6E3M2

/-- Element width in bits. -/
def WSource.bits (s : WSource) : Nat := s.format.width

/-- A source element widened to FP32 exactly: OCP FP8/BF8 by `fp8_to_float` (`fp8ToF32`), FP4 and
FP6/BF6 by `toF32`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:21-36 @ e74d2436 -/
def WSource.decode (s : WSource) (code : BitVec 32) : BitVec 32 :=
  match s with
  | .fp8 => fp8ToF32 false (code.setWidth 8)
  | .bf8 => fp8ToF32 true (code.setWidth 8)
  | _ => toF32 s.format code

/-- Destination formats of scaled widening (`ScaledDestination`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.h:11 @ e74d2436 -/
inductive WDest where
  | f32
  | f16
  | bf16
  deriving DecidableEq, Repr

/-- `decode<Src>` of `scaled_widen.cpp`: an FP4/FP8/BF8 code widened to FP32 exactly, every
FP8/BF8 NaN canonicalized to `0xffc00000` (gfx950).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:24-37 @ e74d2436 -/
def decodeGfx950 (src : WSource) (code : BitVec 32) : BitVec 32 :=
  let r := src.decode code
  if r &&& 0x7fffffff > 0x7f800000 then 0xffc00000 else r

/-- `encode_scaled_widen<Dst>(value, saturate, flush_output)`: FP32 kept, FP16 by `float_to_f16`
(`Half.floatToF16`, saturating finite overflow under `saturate`), BF16 by `float_to_bf16` with a
finite value rounded to infinity becoming the largest finite value under `saturate` (this is
`narrowBf16Gfx950` at nearest even without input flushing); with `flushOutput` a result with a
zero exponent field becomes the zero of its sign. 16-bit results are zero-extended.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen_impl.h:13-30 @ e74d2436 -/
def encodeScaledWiden (dst : WDest) (value : BitVec 32) (saturate flushOutput : Bool) :
    BitVec 32 :=
  match dst with
  | .f32 => if flushOutput then flushDenormF32 value else value
  | .f16 =>
    let r := Half.floatToF16 value saturate
    (if flushOutput then Format.f16.flushSubnormal r else r).setWidth 32
  | .bf16 =>
    let r := narrowBf16Gfx950 .nearestEven value saturate false
    (if flushOutput then Format.bf16.flushSubnormal r else r).setWidth 32

/-- The negative quiet NaN a widening writes for scale exponent 255, per destination format.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:89-92 @ e74d2436 -/
def WDest.nan : WDest → BitVec 32
  | .f32 => 0xffc00000
  | .f16 => 0xfe00
  | .bf16 => 0xffc0

/-- The controls a scaled widening accepts: HIGH_A for packed FP8/BF8, CVT_BYTE otherwise, and
HIGH_D for single FP16 results.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:45-48 @ e74d2436 -/
def widenKnown (src : WSource) (dst : WDest) (packed : Bool) : BitVec 64 :=
  (if packed && src != .fp4 then aluHighA else cvtByte3) |||
    (if !packed && dst == .f16 then aluHighD else 0)

/-- One lane of the scaled widening loop: the selected element(s) of A (two for packed forms, the
second 8 bits above, 4 for FP4) decoded, scaled by B's exponent and encoded; packed FP32 fills
two words, packed FP16/BF16 one word (low, high), single FP16 replaces the low or HIGH_D half of
the old word, single FP32 the whole word.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:80-110 @ e74d2436 -/
def widenLane (r : Nat) (src : WSource) (dst : WDest) (packed flushOutput : Bool)
    (shift dShift : Nat) (old a b : BitVec 32) : Vector (BitVec 32) r :=
  let raw := a >>> shift
  let exponent := scaleExponent b
  let value (e : Nat) : BitVec 32 :=
    if exponent == 255 then dst.nan
    else encodeScaledWiden dst
      (Host.mulF32 (decodeGfx950 src (raw >>> (e * (if src == .fp4 then 4 else 8))))
        (widenScale exponent)) false flushOutput
  let word :=
    if packed then value 0 ||| (value 1 <<< 16)
    else if dst == .f16 then (old &&& ~~~((0xffff : BitVec 32) <<< dShift)) ||| (value 0 <<< dShift)
    else value 0
  Vector.ofFn fun k => if packed && dst == .f32 then value k.val else word

/-- `convert<Lanes, Src, Dst, Packed>` of `scaled_widen.cpp` on `n` lanes: Compatibility resolves
to strict; validate the controls (`widenKnown`) and the guest flags (FLUSH_OUTPUT accepted); an
empty EXEC changes nothing; then every active lane gets `widenLane`. `r` is the destination's
VGPR count: 2 for packed FP32, else 1.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/scaled_widen.cpp:39-118 @ e74d2436 -/
def widen {n : Nat} (r : Nat) (src : WSource) (dst : WDest) (packed : Bool) (flags : BitVec 64)
    (exec : BitVec n) (mode : BitVec 64) (d : Vector (Vgpr n) r) (a b : Vgpr n) :
    Except RjError (Result n r) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~(widenKnown src dst packed)) fpFlushOutputDenormals
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  let flushOutput := g.flushOut
  let shift :=
    if packed && src != .fp4 then (if mode &&& aluHighA != 0 then 16 else 0) else 8 * cvtByte mode
  let dShift := if mode &&& aluHighD != 0 then 16 else 0
  let lanes := Vector.ofFn fun lane : Fin n =>
    widenLane r src dst packed flushOutput shift dShift (regLane d 0 lane) a[lane] b[lane]
  return ⟨Vector.ofFn fun k => Vgpr.mapExec exec d[k] fun lane => lanes[lane][k], exec⟩

/-! ## Examples -/

/-- Scaled narrowing of 1.0 and 3.0 with scale 2^1 (exponent 128) to an FP8 pair (0.5 = `0x30`,
1.5 = `0x3c`), exponent 255 gives the gfx950 NaN `0xff`, stochastic FP4 pair from A[0]/A[1];
widening an FP8 pair (1.0, NaN) with scale 2^-1, FP4 `0x7` (6.0) to BF16 with scale 2^127
saturates only when asked, and exponent 255 gives `0xfe00`. -/
theorem scaled_examples :
    narrowLane .f32 .fp8 false false false 0 0 0x3f800000 0 0x40400000 0x40000000 = 0x3c30 ∧
    narrowLane .f32 .fp8 false false false 16 0xffff 0x3f800000 0 0x40400000 0x7f800000 =
      0xffffffff ∧
    narrowLane .f32 .fp4 true false false 8 0 0x3f800000 0x40400000 0 0x3f800000 = 0x5200 ∧
    widenLane 2 .fp8 .f32 true false 0 0 0 0x7f38 0x3f000000 =
      #v[(0x3f000000 : BitVec 32), 0xffc00000] ∧
    widenLane 1 .fp4 .bf16 true false 0 0 0 0x77 0x7f000000 = #v[(0x7f807f80 : BitVec 32)] ∧
    encodeScaledWiden .bf16 0x7f7ff000 true false = 0x7f7f ∧
    widenLane 1 .fp8 .f16 false false 0 16 0x1234 0x38 0x7f800000 =
      #v[(0xfe001234 : BitVec 32)] := by
  decide +kernel

/-! ## Lemmas -/

/-- Widening is exact: every FP4, FP6 and BF6 code widened to FP32 and narrowed back with the
gfx950 rules (nearest even) is the same code. -/
theorem toF32_narrow_finite : ∀ c, c < 64 → let x : BitVec 32 := BitVec.ofNat 32 c
    scaledNarrowEncode .fp6 true .nearestEven (toF32 .fp6E2M3 x) false = x ∧
    scaledNarrowEncode .bf6 true .nearestEven (toF32 .fp6E3M2 x) false = x ∧
    (c ≥ 16 ∨ scaledNarrowEncode .fp4 true .nearestEven (toF32 .fp4E2M1 x) false = x) := by
  decide +kernel

/-- Every non-NaN FP8/BF8 code (BF8 infinities included) round-trips through the gfx950 scaled
decoding and the gfx950 scaled narrowing at scale 1. -/
theorem decodeGfx950_narrow : ∀ c, c < 256 → let x : BitVec 32 := BitVec.ofNat 32 c
    (x &&& 0x7f = 0x7f ∨
      scaledNarrowEncode .fp8 true .nearestEven (decodeGfx950 .fp8 x) false = x) ∧
    (x &&& 0x7f > 0x7c ∨
      scaledNarrowEncode .bf8 true .nearestEven (decodeGfx950 .bf8 x) false = x) := by
  decide +kernel

end RjArith.Amdgpu.Conversion.Lowp.Scaled
