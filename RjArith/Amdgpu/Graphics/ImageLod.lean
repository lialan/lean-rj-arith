-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Graphics.Rounding

/-!
# IMAGE_GET_LOD and the sampler footprint

The numeric part of `IMAGE_GET_LOD` (`image_lod.cpp`, CPU level 0): per active quad, the
inherited fixed-point footprint of the captured screen derivatives (`image_lod_scalar.h`), then
the bias, clamp, residency and mip-filter ordering (`image_lod_output.h`); the selected mip and
the raw LOD are written to the two VGPRs of D for every active lane of the quad. Descriptor
decoding and texture fetching belong to the caller. The two library utilities the sampler shares,
`rj_arith_detail_image_footprint` and `rj_arith_detail_image_mip_fraction`, are `imageFootprint`
and `mipFraction`.

Upstream evaluates the model in C++ `double`. The `double` helpers below (`floor`, `ceil`,
`frexp`'s exponent, the `scale` of `image_lod_scalar.h`, `copysign`, and the `cvttsd2si`
conversions) are local to this unit: the Float layer has no `double` rounding-to-integral or
`frexp` (flagged as missing Float primitives). Arithmetic and comparisons use `Float.Host`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:1-108 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:1-213 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_output.h:1-49 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-! ## `double` helpers (local) -/

/-- `0.5`. -/
def f64Half : BitVec 64 := 0x3fe0000000000000
/-- `1.0`. -/
def f64One : BitVec 64 := 0x3ff0000000000000
/-- `256.0`. -/
def f64Of256 : BitVec 64 := 0x4070000000000000
/-- `1024.0`. -/
def f64Of1024 : BitVec 64 := 0x4090000000000000
/-- `2047.0`. -/
def f64Of2047 : BitVec 64 := 0x409ffc0000000000
/-- `double(0x1.fffffep127f)`, the largest binary32 value. -/
def f64MaxFloat : BitVec 64 := 0x47efffffe0000000

/-- `__builtin_signbit` of a `double`. -/
def signbitF64 (x : BitVec 64) : Bool := x.msb

/-- `__builtin_copysign(x, y)`. -/
def copysignF64 (x y : BitVec 64) : BitVec 64 :=
  (x &&& 0x7fffffffffffffff) ||| (y &&& 0x8000000000000000)

/-- An integer converted to `double` (`sitofp`/`uitofp`), correctly rounded (exact below 2^53). -/
def ofIntF64 (i : Int) : BitVec 64 := Host.roundRne .f64 ⟨decide (i < 0), i.natAbs, 0⟩

/-- `maximum` of `image_lod_scalar.h` on `double`: `a < b ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:11 @ e74d2436 -/
def maxF64 (a b : BitVec 64) : BitVec 64 := if Host.lt .f64 a b then b else a

/-- `minimum` of `image_lod_scalar.h` on `double`: `b < a ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:13 @ e74d2436 -/
def minF64 (a b : BitVec 64) : BitVec 64 := if Host.lt .f64 b a then b else a

/-- `clamp` of `image_lod_scalar.h` on `double`: `value < low ? low : high < value ? high : value`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:15-17 @ e74d2436 -/
def clampF64 (value low high : BitVec 64) : BitVec 64 :=
  if Host.lt .f64 value low then low else if Host.lt .f64 high value then high else value

/-- Rounding to an integral `double`. -/
inductive IntegralRounding where
  | floor
  | ceil
  deriving DecidableEq, Repr

/-- glibc `floor`/`ceil` of a `double`: NaNs quieted, infinities and integral values unchanged,
zero results keep the sign of the source. -/
def roundIntegralF64 (r : IntegralRounding) (x : BitVec 64) : BitVec 64 :=
  if Format.f64.isNaN x then x ||| 0x0008000000000000
  else if !Format.f64.isFinite x then x
  else
    let v := Format.f64.finiteValue x
    if v.exp ≥ 0 then x
    else
      let k := (-v.exp).toNat
      let q := v.sig / 2 ^ k
      let up := v.sig % 2 ^ k != 0 && (if r == .floor then v.neg else !v.neg)
      let mag := if up then q + 1 else q
      if mag == 0 then x &&& 0x8000000000000000 else Host.roundRne .f64 ⟨v.neg, mag, 0⟩

/-- `__builtin_floor`. -/
def floorF64 (x : BitVec 64) : BitVec 64 := roundIntegralF64 .floor x

/-- `__builtin_ceil`. -/
def ceilF64 (x : BitVec 64) : BitVec 64 := roundIntegralF64 .ceil x

/-- `frexp_exponent`: the biased exponent field minus 1022 for normal values; glibc `frexp`'s
exponent otherwise (0 for zeros, infinities and NaNs; the normalized exponent of a subnormal).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:22-30 @ e74d2436 -/
def frexpExponentF64 (x : BitVec 64) : Int :=
  let e := ((x >>> 52) &&& 0x7ff).toNat
  if e != 0 && e != 0x7ff then (e : Int) - 1022
  else if e == 0x7ff then 0
  else
    let m := (x &&& 0xfffffffffffff).toNat
    if m == 0 then 0 else ((Nat.log2 m + 1 : Nat) : Int) - 1074

/-- `scale`: multiplication by the normal power of two `2^exponent` (one rounding), `ldexp`
outside the normal exponent range.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:33-38 @ e74d2436 -/
def scaleF64 (value : BitVec 64) (exponent : Int) : BitVec 64 :=
  if -1022 ≤ exponent && exponent ≤ 1023 then
    Host.mulF64 value (BitVec.ofNat 64 ((exponent + 1023).toNat <<< 52))
  else Host.ldexp .f64 value exponent

/-- The value of a finite `double` truncated toward zero; `none` for infinities and NaNs. -/
def truncF64? (x : BitVec 64) : Option Int :=
  if Format.f64.isFinite x then
    let v := Format.f64.finiteValue x
    let mag : Nat := if v.exp ≥ 0 then v.sig * 2 ^ v.exp.toNat else v.sig / 2 ^ (-v.exp).toNat
    some (if v.neg then -(mag : Int) else mag)
  else none

/-- `static_cast<int32_t>(double)` as compiled (`cvttsd2si`): truncation toward zero; NaNs and
values outside the `int32_t` range give `INT32_MIN`. -/
def toInt32F64 (x : BitVec 64) : BitVec 32 :=
  match truncF64? x with
  | some i => if -2 ^ 31 ≤ i && i < 2 ^ 31 then BitVec.ofInt 32 i else 0x80000000
  | none => 0x80000000

/-- `uint32_t(double)` as compiled for x86-64 (64-bit `cvttsd2si`, low word): truncation toward
zero modulo 2^32; NaNs and values outside the `int64_t` range give 0. -/
def toUInt32F64 (x : BitVec 64) : BitVec 32 :=
  match truncF64? x with
  | some i => if -2 ^ 63 ≤ i && i < 2 ^ 63 then BitVec.ofInt 32 i else 0
  | none => 0

/-- `__builtin_fmod(x, 2.0) != 0`: false exactly for zeros and even integers (a NaN result,
from an infinite or NaN `x`, compares unequal). -/
def fmodTwoNonzero (x : BitVec 64) : Bool :=
  if !Format.f64.isFinite x then true
  else
    let v := Format.f64.finiteValue x
    !(v.sig == 0 || v.exp ≥ 1 || v.sig % 2 ^ (1 - v.exp).toNat == 0)

/-! ## Records -/

/-- `rj_arith_image_gradients`: one quad's captured derivatives (`double` bits), the cube
unfolding tie directions (`int32_t`) and the unbounded flag.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/image_footprint.h:13-18 @ e74d2436 -/
structure Gradients where
  dx : Vector (BitVec 64) 3
  dy : Vector (BitVec 64) 3
  rounding : Vector (BitVec 32) 4
  unbounded : BitVec 32
  deriving DecidableEq, Repr

/-- The zero record upstream substitutes for inactive quads. -/
def Gradients.zero : Gradients := ⟨#v[0, 0, 0], #v[0, 0, 0], #v[0, 0, 0, 0], 0⟩

/-- `rj_arith_image_footprint`: the aligned fixed-point derivatives (`int32_t`), the two norms and
the major/minor LODs (`int32_t`, 1/256 units).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/image_footprint.h:20-24 @ e74d2436 -/
structure Footprint where
  fixed : Vector (BitVec 32) 6
  norms : Vector (BitVec 32) 2
  lods : Vector (BitVec 32) 2
  deriving DecidableEq, Repr

/-- The zero footprint `{{}, {}, {-8192, -16384}}`. -/
def Footprint.zero : Footprint :=
  ⟨#v[0, 0, 0, 0, 0, 0], #v[0, 0], #v[BitVec.ofInt 32 (-8192), BitVec.ofInt 32 (-16384)]⟩

/-- `rj_arith_image_lod_controls`: resolved sampler controls (`double` fields as bits).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:21-25 @ e74d2436 -/
structure LodControls where
  extents : Vector (BitVec 32) 3
  dimensions : BitVec 32
  maxAnisotropy : BitVec 32
  bias : BitVec 64
  minLod : BitVec 64
  maxLod : BitVec 64
  residentMinLod : BitVec 64
  firstLevel : BitVec 32
  lastLevel : BitVec 32
  mipFilter : BitVec 32
  perfMip : BitVec 32
  perfMod : BitVec 32
  deriving DecidableEq, Repr

/-! ## Footprint (`image_lod_scalar.h`) -/

/-- `bit_width`: significant bits of a word, 0 for zero.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:19 @ e74d2436 -/
def bitWidth32 (v : BitVec 32) : Nat := if v == 0 then 0 else v.toNat.log2 + 1

/-- `__builtin_abs` on an `int32_t` (`INT32_MIN` stays). -/
def absInt32 (x : BitVec 32) : BitVec 32 := if x.msb then -x else x

/-- `polygon_norm`: the five-projection fixed-point norm of `(x, y)`, in `uint32_t` arithmetic
(the larger and smaller magnitudes are chosen as `int`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:49-56 @ e74d2436 -/
def polygonNorm (x y : BitVec 32) : BitVec 32 :=
  let ax := absInt32 x
  let ay := absInt32 y
  let a := if ax.slt ay then ay else ax
  let b := if ay.slt ax then ay else ax
  let mx (p q : BitVec 32) : BitVec 32 := if p.ult q then q else p
  (mx (mx (256 * a + 16 * b) (250 * a + 56 * b))
      (mx (238 * a + 96 * b) (mx (221 * a + 130 * b) (197 * a + 164 * b))) + 128) >>> 8

/-- The eight log-segment bases and slopes of `logarithm`. -/
def lodLogBases : List (BitVec 32) := [0, 175, 330, 471, 599, 717, 827, 929]

/-- See `lodLogBases`. -/
def lodLogSlopes : List (BitVec 32) := [176, 155, 142, 129, 119, 110, 102, 95]

/-- `logarithm`: fixed8 LOD of an aligned norm (`-8192` for zero) by eight linear segments, in
`uint32_t` arithmetic. Footprint norms stay below 2^14 (the aligned derivatives are at most 4094
in magnitude), so the segment is below 8 and no divisor wraps to zero.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:58-72 @ e74d2436 -/
def logarithm (norm : BitVec 32) (exponent : Int) : BitVec 32 :=
  if norm == 0 then BitVec.ofInt 32 (-8192)
  else
    let leading := bitWidth32 norm - 1
    let den : BitVec 32 := 1 <<< leading
    let fraction := (norm - den) * 1024
    let segment := fraction / (128 * den)
    let base := lodLogBases.getD segment.toNat 0
    let slope := lodLogSlopes.getD segment.toNat 0
    let log := (base * 128 * den + slope * (fraction - segment * 128 * den) + 256 * den) /
      (512 * den)
    BitVec.ofInt 32 ((exponent - 11 + leading) * 256) + log

/-- The extent multiplier of `footprint_2d`/`footprint_3d`: the extent's mantissa with ten
fractional bits, truncated (`floor(scale(double(extent), 10 - extent_exponent)) / 1024`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:93-94 @ e74d2436 -/
def extentMantissa (extent : BitVec 32) : BitVec 64 :=
  Host.div .f64 (floorF64 (scaleF64 (ofIntF64 extent.toNat) (10 - ((bitWidth32 extent : Int) - 1))))
    f64Of1024

/-- `footprint_2d`: align and quantize the screen derivatives `(xu, xv)`, `(yu, yv)` to eleven
bits per coordinate (ties per the cube rounding directions), scale by the extent mantissas,
align to the common exponent, then the two polygon norms, major and minor axes and their LODs.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:74-125 @ e74d2436 -/
def footprint2d (xu xv yu yv : BitVec 64) (width height : BitVec 32)
    (directions : Vector (BitVec 32) 4) : Footprint :=
  let g : Vector (BitVec 64) 4 := #v[xu, xv, yu, yv]
  let largest : Vector (BitVec 64) 2 :=
    #v[maxF64 (Host.fabs .f64 xu) (Host.fabs .f64 yu), maxF64 (Host.fabs .f64 xv) (Host.fabs .f64 yv)]
  let isZero (x : BitVec 64) : Bool := Host.eq .f64 x 0
  if isZero largest[0] && isZero largest[1] then Footprint.zero
  else
    let extents : Vector (BitVec 32) 2 := #v[width, height]
    -- Per coordinate `c`: `exponents[c]` and `scaled[c]`, `scaled[c + 2]`.
    let coordinate (c : Fin 2) : Int × BitVec 64 × BitVec 64 :=
      if isZero largest[c] then (0, 0, 0)
      else
        let ce := frexpExponentF64 largest[c]
        let ee : Int := (bitWidth32 extents[c] : Int) - 1
        let em := extentMantissa extents[c]
        let one (i : Fin 4) : BitVec 64 :=
          let gi := g[i]
          let mantissa := scaleF64 (Host.fabs .f64 gi) (11 - ce)
          let r := directions[i]
          let towardZero := r != 0 && r.msb != signbitF64 gi
          let significand := minF64 f64Of2047
            (if towardZero then ceilF64 (Host.subF64 mantissa f64Half)
             else floorF64 (Host.addF64 mantissa f64Half))
          floorF64 (Host.addF64 (Host.mulF64 (copysignF64 significand gi) em) f64Half)
        (ce + ee, one ⟨c.val, by have := c.isLt; omega⟩, one ⟨c.val + 2, by have := c.isLt; omega⟩)
    let (e0, s0, s2) := coordinate 0
    let (e1, s1, s3) := coordinate 1
    let exponent := if isZero largest[0] then e1 else if isZero largest[1] then e0 else max e0 e1
    let fix (s : BitVec 64) (e : Int) : BitVec 32 :=
      toInt32F64 (floorF64 (Host.addF64 (scaleF64 s (e - exponent)) f64Half))
    let f0 := fix s0 e0
    let f1 := fix s1 e1
    let f2 := fix s2 e0
    let f3 := fix s3 e1
    let first := polygonNorm (f0 + f3) (f1 - f2)
    let second := polygonNorm (f0 - f3) (f1 + f2)
    let major := (first + second) >>> 1
    let minor := absInt32 ((first - second).sshiftRight 1)
    ⟨#v[f0, f1, 0, f2, f3, 0], #v[first, second],
      #v[logarithm major exponent,
        if minor != 0 then logarithm minor exponent else BitVec.ofInt 32 (-16384)]⟩

/-- `finite_gradient`: NaN derivatives become `+0`, infinities the largest binary32 value of
their sign.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:190-194 @ e74d2436 -/
def finiteGradient (v : BitVec 64) : BitVec 64 :=
  if Format.f64.isNaN v then 0
  else if Format.f64.isInf v then copysignF64 f64MaxFloat v
  else v

/-- `footprint_3d`: sanitize the six derivatives as `finiteGradient` does, quantize each nonzero
coordinate to eleven bits (nearest, ties up), scale by the extent mantissas, align to the
largest exponent, then the nested XY/Z polygon norms and the major LOD.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:128-188 @ e74d2436 -/
def footprint3d (dx dy : Vector (BitVec 64) 3) (extents : Vector (BitVec 32) 3) : Footprint :=
  let g : Vector (BitVec 64) 6 := Vector.ofFn fun i : Fin 6 =>
    finiteGradient (if h : i.val < 3 then dx[i.val] else dy[i.val - 3]'(by have := i.isLt; omega))
  let largest : Vector (BitVec 64) 3 := Vector.ofFn fun c : Fin 3 =>
    maxF64 (Host.fabs .f64 (g[c.val]'(by have := c.isLt; omega)))
      (Host.fabs .f64 (g[c.val + 3]'(by have := c.isLt; omega)))
  let isZero (x : BitVec 64) : Bool := Host.eq .f64 x 0
  if isZero largest[0] && isZero largest[1] && isZero largest[2] then Footprint.zero
  else
    -- `exponents[c]` and the scaled pair `scaled[c]`, `scaled[c + 3]` of a nonzero coordinate.
    let coordinate (c : Fin 3) : Option (Int × BitVec 64 × BitVec 64) :=
      if isZero largest[c] then none
      else
        let ce := frexpExponentF64 largest[c]
        let em := extentMantissa extents[c]
        let one (i : Nat) (hi : i < 6) : BitVec 64 :=
          let gi := g[i]
          let significand := minF64 f64Of2047
            (floorF64 (Host.addF64 (scaleF64 (Host.fabs .f64 gi) (11 - ce)) f64Half))
          floorF64 (Host.addF64 (Host.mulF64 (copysignF64 significand gi) em) f64Half)
        some (ce + ((bitWidth32 extents[c] : Int) - 1), one c.val (by have := c.isLt; omega),
          one (c.val + 3) (by have := c.isLt; omega))
    let coords := Vector.ofFn coordinate
    let exponent : Int := coords.toList.foldl
      (fun m o => match o with | some (e, _) => max m e | none => m) (-2 ^ 31)
    let fixedPair (c : Fin 3) : BitVec 32 × BitVec 32 :=
      match coords[c] with
      | some (e, s, t) =>
        let fix (v : BitVec 64) : BitVec 32 :=
          toInt32F64 (floorF64 (Host.addF64 (scaleF64 v (e - exponent)) f64Half))
        (fix s, fix t)
      | none => (0, 0)
    let (f0, f3) := fixedPair 0
    let (f1, f4) := fixedPair 1
    let (f2, f5) := fixedPair 2
    let first := polygonNorm (polygonNorm f0 f1) f2
    let second := polygonNorm (polygonNorm f3 f4) f5
    ⟨#v[f0, f1, f2, f3, f4, f5], #v[first, second],
      #v[logarithm (if first.ult second then second else first) exponent,
        BitVec.ofInt 32 (-16384)]⟩

/-- `footprint`: the 3D model for three dimensions, else the 2D model on sanitized derivatives
(the V derivatives `+0` and the height 1 for one dimension).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:196-205 @ e74d2436 -/
def footprint (input : Gradients) (extents : Vector (BitVec 32) 3) (dimensions : BitVec 32) :
    Footprint :=
  if dimensions == 3 then footprint3d input.dx input.dy extents
  else
    let one := dimensions == 1
    footprint2d (finiteGradient input.dx[0]) (if one then 0 else finiteGradient input.dx[1])
      (finiteGradient input.dy[0]) (if one then 0 else finiteGradient input.dy[1]) extents[0]
      (if one then 1 else extents[1]) input.rounding

/-- `rj_arith_detail_image_footprint` at CPU level 0 (the sampler's footprint bridge; its other
`cpu_flags` fields are ignored).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:14-24 @ e74d2436 -/
def imageFootprint (input : Gradients) (extents : Vector (BitVec 32) 3) (dimensions : BitVec 32) :
    Footprint :=
  footprint input extents dimensions

/-- `mip_fraction` (`rj_arith_detail_image_mip_fraction`): remap a fixed8 mip fraction by the
performance controls, `clamp(2048 + (fraction - 128) * gain, 0, 4096) / 16` in `int32_t`
arithmetic (wrapping). The documented ranges are `perf_mip` 0..15 and `perf_mod` 0..7; upstream
indexes its tables without checks, so a call that would read past `scales` or `gains` is
`badFrame` here (upstream behaviour is undefined).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_scalar.h:207-212 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:26-29 @ e74d2436 -/
def mipFraction (fraction perfMip perfMod : BitVec 32) : Except RjError (BitVec 32) := do
  let scales : List (BitVec 32) := [0, 2, 5, 7, 9, 11, 14, 16]
  let gains : List (BitVec 32) := [16, 17, 18, 20, 24, 32, 34, 36, 40, 48, 64, 72, 80, 96, 128, 192]
  let some scale := scales[perfMod.toNat]?
    | throw (.badFrame s!"mip_fraction: perf_mod {perfMod.toNat} is outside 0..7")
  let index := (perfMip * scale) >>> 4
  let some gain := gains[index.toNat]?
    | throw (.badFrame s!"mip_fraction: perf_mip {perfMip.toNat} is outside 0..15")
  let v := 2048 + (fraction - 128) * gain
  let v : BitVec 32 := if v.slt 0 then 0 else if (4096 : BitVec 32).slt v then 4096 else v
  return v / 16

/-! ## GET_LOD (`image_lod_output.h`, `image_lod.cpp`) -/

/-- `round_even8`: quantize to fixed8 with nearest-even ties, in `double`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_output.h:11-14 @ e74d2436 -/
def roundEven8 (value : BitVec 64) : BitVec 64 :=
  let scaled := Host.mulF64 value f64Of256
  let lower := floorF64 scaled
  let fraction := Host.subF64 scaled lower
  let up := Host.lt .f64 f64Half fraction ||
    (Host.eq .f64 fraction f64Half && fmodTwoNonzero lower)
  Host.div .f64 (Host.addF64 lower (if up then f64One else 0)) f64Of256

/-- Count trailing zero bits (`__builtin_ctz`; 32 for zero, which upstream never passes). -/
def ctz32 (x : BitVec 32) : Nat := ((List.range 32).find? fun i => x.getLsbD i).getD 32

/-- `lod_values<Gfx10>`: anisotropic reduction of the major LOD (1D/2D), bias, the unbounded
override, the raw LOD (0 for a zero isotropic footprint on gfx11), the min/max clamp, then gfx10
(mip filter on: clamp to the view's levels, else 0) or gfx11 (residency clamp, fixed8
nearest-even, POINT-less filter from the resident level, then the view's levels) and the
selected level (rounded for POINT, plus the remapped fraction for LINEAR). Returns the selected
and raw binary32 values; `mipFraction` errors propagate.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod_output.h:16-48 @ e74d2436 -/
def lodValues (gfx10 : Bool) (fp : Footprint) (input : Gradients) (control : LodControls) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let zero := fp.norms[0] == 0 && fp.norms[1] == 0
  let fixed : Int := fp.lods[0].toInt
  let fixed :=
    if control.maxAnisotropy != 0 && control.dimensions.toNat < 3 then
      let reduction : Int := ctz32 control.maxAnisotropy * 256
      if zero then -16384 else max (-16384) (max fp.lods[1].toInt (fixed - reduction))
    else fixed
  let value := Host.addF64 (Host.div .f64 (ofIntF64 fixed) f64Of256) control.bias
  let value := if input.unbounded != 0 then control.maxLod else value
  let raw := Host.f64ToF32 (if !gfx10 && zero && control.maxAnisotropy == 0 then 0 else value)
  let lod := clampF64 value control.minLod control.maxLod
  let levels := ofIntF64 (control.lastLevel - control.firstLevel).toNat
  let first := ofIntF64 control.firstLevel.toNat
  let lod :=
    if gfx10 then (if control.mipFilter != 0 then clampF64 lod 0 levels else 0)
    else
      let lod := roundEven8 (maxF64 lod (Host.subF64 control.residentMinLod first))
      let lod := if control.mipFilter == 0 then
          Host.subF64 (floorF64 control.residentMinLod) first
        else lod
      clampF64 lod 0 levels
  let level := floorF64 (Host.addF64 lod (if control.mipFilter == 1 then f64Half else 0))
  let level ←
    if control.mipFilter == 2 then do
      let fraction ← mipFraction (toUInt32F64 (Host.mulF64 (Host.subF64 lod level) f64Of256))
        control.perfMip control.perfMod
      pure (Host.addF64 level (Host.div .f64 (ofIntF64 fraction.toNat) f64Of256))
    else pure level
  return (Host.f64ToF32 level, raw)

/-- Whether quad `q` has an active lane. -/
def quadActive {n : Nat} (exec : BitVec n) (q : Nat) : Bool := (exec >>> (4 * q)) &&& 15 != 0

/-- `get_lod<Lanes, Gfx10>` at CPU level 0: loose-only (Compatibility runs Loose; exact modes are
unsupported), no instruction controls; an empty EXEC changes nothing; each active quad's
footprint and `lodValues` (inactive quads read as zero records and are skipped), then D[0] (the
selected mip) and D[1] (the raw LOD) of every active lane from its quad.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/image_lod.cpp:33-81 @ e74d2436 -/
def getLod (gfx10 : Bool) {n : Nat} (flags mode : BitVec 64) (exec : BitVec n)
    (d : Vector (Vgpr n) 2) (quads : Nat → Gradients) (control : LodControls) :
    Except RjError (Vector (Vgpr n) 2) := do
  let flags ← looseOnly flags false
  validate flags mode
  if exec == 0 then return d
  let results ← (List.range (n / 4)).mapM fun q =>
    if quadActive exec q then
      lodValues gfx10 (footprint (quads q) control.extents control.dimensions) (quads q) control
    else pure (0, 0)
  let results := results.toArray
  return #v[Vgpr.mapExec exec d[0] fun i => (results.getD (i.val / 4) (0, 0)).1,
    Vgpr.mapExec exec d[1] fun i => (results.getD (i.val / 4) (0, 0)).2]

/-! ## Examples -/

/-- The `double` helpers: floor/ceil signs, `frexp` exponents, conversions. -/
theorem lodHelpers_examples :
    floorF64 0xbfd3333333333333 = 0xbff0000000000000 ∧
    ceilF64 0xbfd3333333333333 = 0x8000000000000000 ∧
    floorF64 0x3fd3333333333333 = 0 ∧
    ceilF64 0x400c000000000000 = 0x4010000000000000 ∧
    frexpExponentF64 0x3ff0000000000000 = 1 ∧
    frexpExponentF64 0x0000000000000001 = -1073 ∧
    toInt32F64 0xc00c000000000000 = BitVec.ofInt 32 (-3) ∧
    toInt32F64 0x41e0000000000000 = 0x80000000 ∧
    fmodTwoNonzero 0x4008000000000000 = true ∧
    fmodTwoNonzero 0x4010000000000000 = false ∧
    roundEven8 0x3f60000000000000 = 0 ∧
    roundEven8 0x3f68000000000000 = 0x3f70000000000000 := by
  decide +kernel

/-- Fixed-point stages: polygon norm, logarithm segments, mip remapping. -/
theorem lodFixed_examples :
    polygonNorm 256 0 = 256 ∧
    logarithm 2048 0 = 0 ∧
    logarithm 1024 0 = BitVec.ofInt 32 (-256) ∧
    logarithm 0 5 = BitVec.ofInt 32 (-8192) ∧
    (mipFraction 128 0 0).toOption = some 128 ∧
    (mipFraction 255 15 7).toOption = some 256 ∧
    (mipFraction 0 0 8).toOption = none := by
  decide +kernel

end RjArith.Amdgpu.Graphics
