-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary

/-!
# FP16 binary arithmetic and selection

The kernels of `src/fp/half_binary.cpp`: FP16 ADD, SUB, SUBREV and MUL, the FP16 selections
(MIN_NUM/MAX_NUM, MINIMUM/MAXIMUM, legacy MIN/MAX), ordinary and packed, for gfx10 (gfx1010,
gfx1030), gfx11 (`rdna3`), gfx12, CDNA (gfx908, gfx942, gfx950) and gfx1250, Wave32 and Wave64,
at CPU level 0, with the FP16 encoding helpers they share (`common/float_encoding.h`,
`common/packed_alu.h`, `fp/half_fma_scalar.h`) and the inherited Compatibility FP-status
classifiers (`fp/gfx942_half_status.h`, `fp/gfx10_half_status.h`).

- `halfBinary` is the `half_binary<Op, Packed, Rdna3, ExactCapable>` template: DPP routing of A
  (ordinary forms), validation, the strict-semantics opt-out, the RDNA3 OMOD gate, then one of
  three models: `packedArithmeticModes` (packed exact or guest-rounded arithmetic), the
  directed-rounding model `arithmeticModes`, or the scalar loop `halfBinaryScalar`.
- The CDNA, gfx10, gfx950 and gfx1250 policies (`cdnaBinary`, `looseOnlyPrologue`,
  `gfx10BinaryPolicy`, `gfx950Binary`, `cdnaPackedSelection`) choose the output policy
  (`HalfOutputPolicy`), the semantics resolution and the Compatibility causes.

Host `float` and `double` arithmetic is modelled by `RjArith.Float.Host` on encodings: finite FP16
sums and products are exact in `double`, so `double` values are FP64 encodings (`f16ToF64`)
combined with `Host.addF64`/`Host.mulF64`, and the integer narrowing `halfFmaNarrow` translates
upstream's FP64-to-FP16 rounding bit for bit.

Kernels return a `BinaryResult`: the destination, the lanes the call may write (for NaN freedom
of loose calls) and the exception causes to OR into the status word.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1-777 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-77 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-77 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.Half
open RjArith.Float

/-! ## FP16 encodings and FP64 intermediates -/

/-- Widen FP16 bits to FP32 bits (`f16_to_float`): subnormals become normals; a NaN keeps its
sign and payload (shifted up, not quieted).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (h : BitVec 16) : BitVec 32 :=
  let sign : Nat := if h.getLsbD 15 then 0x80000000 else 0
  let exponent := ((h >>> 10) &&& 31).toNat
  let fraction := (h &&& 1023).toNat
  BitVec.ofNat 32 <|
    if exponent = 31 then sign + 0x7f800000 + fraction * 2 ^ 13
    else if exponent = 0 then
      if fraction = 0 then sign
      else
        -- Shift the leading one to bit 10; each step lowers the exponent from 1.
        let shift := 11 - bitLen fraction
        sign + (113 - shift) * 2 ^ 23 + (fraction * 2 ^ shift % 1024) * 2 ^ 13
    else sign + (exponent + 112) * 2 ^ 23 + fraction * 2 ^ 13

/-- Narrow FP32 bits to FP16 with nearest-even rounding (`float_to_f16`): a NaN keeps the top
payload bits (a payload that vanishes becomes 1, not quieted); finite overflow gives infinity, or
the largest finite value when `saturate` (FP16_OVFL).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def f32ToF16 (bits : BitVec 32) (saturate : Bool := false) : BitVec 16 :=
  let sign : Nat := if bits.getLsbD 31 then 0x8000 else 0
  let exponent := ((bits >>> 23) &&& 255).toNat
  let fraction := (bits &&& 0x7fffff).toNat
  let overflow := sign + if saturate then 0x7bff else 0x7c00
  BitVec.ofNat 16 <|
    if exponent = 255 then
      let payload := fraction / 2 ^ 13
      sign + 0x7c00 + (if fraction ≠ 0 then (if payload ≠ 0 then payload else 1) else 0)
    else
      let adjusted : Int := (exponent : Int) - 112
      if adjusted ≤ 0 then
        if adjusted < -10 then sign
        else
          let significand := fraction + 0x800000
          let shift := (14 - adjusted).toNat
          let rounded := significand / 2 ^ shift
          let tail := significand % 2 ^ shift
          let half := 2 ^ (shift - 1)
          sign + rounded + (if tail > half || (tail = half && rounded % 2 = 1) then 1 else 0)
      else if adjusted ≥ 31 then overflow
      else
        let rounded := fraction / 2 ^ 13
        let tail := fraction % 8192
        let rounded := rounded + (if tail > 4096 || (tail = 4096 && rounded % 2 = 1) then 1 else 0)
        let (rounded, adjusted) := if rounded = 1024 then (0, adjusted + 1) else (rounded, adjusted)
        if adjusted ≥ 31 then overflow else sign + adjusted.toNat * 1024 + rounded

/-- `double(f16_to_float(h))`: the FP64 encoding of FP16 bits (`Host.f32ToF64` quiets a NaN, as
`cvtss2sd` does).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:160 @ e74d2436 -/
def f16ToF64 (h : BitVec 16) : BitVec 64 := Host.f32ToF64 (f16ToF32 h)

/-- Whether FP64 bits are a NaN (`__builtin_isnan` on a `double`). -/
def isNaNF64 (x : BitVec 64) : Bool := x &&& 0x7fffffffffffffff > 0x7ff0000000000000

/-- Whether FP16 bits are a NaN. -/
def isNaNF16 (x : BitVec 16) : Bool := x &&& 0x7fff > 0x7c00

/-- Replace an FP16 subnormal by the zero of its sign (guest input or output flushing). -/
def flushF16 (x : BitVec 16) : BitVec 16 := if x &&& 0x7fff < 0x400 then x &&& 0x8000 else x

/-- Round finite FP64 bits to FP16 in the guest rounding mode with optional finite saturation
(`half_fma_narrow`): integer rounding of the FP64 significand; values below `2^-25` give a signed
zero (or the smallest subnormal rounding away from zero); overflow gives infinity, or the largest
finite value when saturating or rounding toward zero.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:29-57 @ e74d2436 -/
def halfFmaNarrow (bits : BitVec 64) (saturate : Bool) (rm : RoundingMode := .nearestEven) :
    BitVec 16 :=
  let exponent := ((bits >>> 52) &&& 2047).toNat
  let neg := bits.getLsbD 63
  let sign : Nat := if neg then 0x8000 else 0
  let directed := rm != .nearestEven
  let away := rm.awayFromZero neg
  let overflow : Nat := if saturate || (directed && !away) then 0x7bff else 0x7c00
  BitVec.ofNat 16 <|
    if exponent < 998 then
      sign + (if away && bits &&& 0x7fffffffffffffff != 0 then 1 else 0)
    else if exponent > 1038 then sign + overflow
    else
      let shift := if exponent < 1009 then 1051 - exponent else 42
      let significand := (bits &&& 0x000fffffffffffff).toNat + 2 ^ 52
      let rounded :=
        significand / 2 ^ shift + (if exponent ≥ 1009 then (exponent - 1009) * 1024 else 0)
      let remainder := significand % 2 ^ shift
      let halfway := 2 ^ (shift - 1)
      let up := if directed then away && remainder ≠ 0
        else remainder > halfway || (remainder = halfway && rounded % 2 = 1)
      let rounded := rounded + if up then 1 else 0
      sign + if rounded ≥ 0x7c00 then overflow else rounded

/-- Whether an unrounded FP64 value, rounded to FP16 precision in the guest mode with an unbounded
exponent range, lies below `2^limit` (`half_rounds_below`): `|v|` below `2^limit` less half a unit
(nearest), less a unit (away from zero, where equality also counts), or `2^limit` (toward zero).
NaNs and infinities are never below. The `double` threshold arithmetic is exact.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:59-66 @ e74d2436 -/
def halfRoundsBelow (value : BitVec 64) (limit : Int) (rm : RoundingMode) : Bool :=
  match Format.toExact? .f64 value with
  | none => false
  | some v =>
    let away := rm.awayFromZero (Format.neg .f64 value)
    let bound := Exact.pow2 limit
    let threshold : Exact :=
      if rm == .nearestEven then Exact.sub .nearestEven bound (Exact.pow2 (limit - 12))
      else if away then Exact.sub .nearestEven bound (Exact.pow2 (limit - 11))
      else bound
    let c := Exact.cmpAbs v threshold
    c == .lt || (away && c == .eq)

/-- FP16 tininess of an FMA result (`half_fma_tiny`): subnormal or zero, or the smallest normal
reached only by rounding at subnormal precision.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:68-72 @ e74d2436 -/
def halfFmaTiny (value : BitVec 64) (rounded : BitVec 16) (rm : RoundingMode) : Bool :=
  let magnitude := rounded &&& 0x7fff
  magnitude < 0x400 || (magnitude == 0x400 && halfRoundsBelow value (-14) rm)

/-- Clamp FP16 bits to [0, 1], NaNs to `+0` (`half_fma_clamp`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma_scalar.h:74-77 @ e74d2436 -/
def halfFmaClamp (v : BitVec 16) : BitVec 16 :=
  if v &&& 0x8000 != 0 || v &&& 0x7fff > 0x7c00 then 0
  else if v > 0x3c00 then 0x3c00
  else v

/-- The ALU modes of one packed result half (`packed_half_instruction_flags`): the NEG bits of
the half, the source-half selectors as `ALU_HIGH_A/B/C` (the high half inverts the default
high-half choice), and `PK_CLAMP` as `ALU_CLAMP`.
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:15-23 @ e74d2436 -/
def packedHalfInstructionFlags (mode : BitVec 64) (high : Bool) : BitVec 64 :=
  let selected := if high then ~~~(mode >>> 10) &&& 7 else (mode >>> 7) &&& 7
  let negation := (mode >>> (if high then 3 else 0)) &&& 7
  negation ||| (selected <<< 9) ||| (if mode &&& pkClamp != 0 then aluClamp else 0)

/-- Whether a selected FP16 source half of an active lane is a NaN (`packed_f16_has_nan`).
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:25-44 @ e74d2436 -/
def packedF16HasNaN {n : Nat} (exec : BitVec n) (mode : BitVec 64) (inputs : List (Vgpr n)) :
    Bool :=
  (List.finRange n).any fun i => exec[i.val] && [false, true].any fun high =>
    let selected := packedHalfInstructionFlags mode high >>> 9
    (inputs.zip (List.range inputs.length)).any fun (v, k) =>
      let shift := if selected.getLsbD k then 16 else 0
      (v[i] >>> shift) &&& 0x7fff > 0x7c00

/-- The FP16 half of a word that `high` selects (`uint16_t(word >> (high ? 16 : 0))`). -/
def halfOf (word : BitVec 32) (high : Bool) : BitVec 16 :=
  (word >>> (if high then 16 else 0)).setWidth 16

/-- `-0.0` as FP64 bits. -/
def f64NegZero : BitVec 64 := 0x8000000000000000
/-- `+∞` as FP64 bits (`__builtin_inf()`). -/
def f64Inf : BitVec 64 := 0x7ff0000000000000
/-- `1.0` as FP64 bits. -/
def f64One : BitVec 64 := 0x3ff0000000000000
/-- The OMOD scales `{1, 2, 4, 0.5}` as FP64 bits. -/
def f64OmodScale : Nat → BitVec 64
  | 1 => 0x4000000000000000
  | 2 => 0x4010000000000000
  | 3 => 0x3fe0000000000000
  | _ => 0x3ff0000000000000

/-- Output choices of the FP16 binary models (`HalfOutputPolicy`): `roundedTininess` judges
tininess on the FP16 result, `scaleBeforeRounding` keeps CDNA's OMOD order, and
`negativeInvalidQNaN` gives fresh invalid results the negative default NaN.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.h:22-26 @ e74d2436 -/
structure HalfOutputPolicy where
  roundedTininess : Bool := false
  scaleBeforeRounding : Bool := false
  negativeInvalidQNaN : Bool := false
  deriving DecidableEq, Repr

/-! ## The three models of `half_binary` -/

/-- One result half of `packed_arithmetic_modes` (packed ADD/MUL in exact or guest-rounded
modes): selected halves, NEG, input flushing; NaN operands give the first NaN (quieted unless
RDNA3 runs without IEEE mode); ∞ − ∞ and 0 × ∞ give `0xfe00`; finite operands are added or
multiplied exactly in `double` and narrowed in the guest mode; CLAMP (a NaN kept under
DX10_CLAMP_OFF on RDNA3); output flushing with tininess after rounding.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:31-113 @ e74d2436 -/
def packedArithmeticHalf (multiply rdna3 : Bool) (g : GuestFp) (out : HalfOutputPolicy)
    (m : BitVec 64) (aw bw : BitVec 32) : BitVec 16 :=
  let x := halfOf aw (m &&& aluHighA != 0)
  let y := halfOf bw (m &&& aluHighB != 0)
  let x := if m &&& aluNegA != 0 then x ^^^ 0x8000 else x
  let y := if m &&& aluNegB != 0 then y ^^^ 0x8000 else y
  let x := if g.flushIn then flushF16 x else x
  let y := if g.flushIn then flushF16 y else y
  let mx := x &&& 0x7fff
  let my := y &&& 0x7fff
  let finite (value : BitVec 64) : BitVec 16 × BitVec 64 :=
    (halfFmaNarrow value g.fp16Ovfl g.rounding, value)
  let (encoded, value) : BitVec 16 × BitVec 64 :=
    if mx > 0x7c00 || my > 0x7c00 then
      ((if mx > 0x7c00 then x else y) ||| (if !rdna3 || g.ieee then 0x200 else 0), f64Inf)
    else if !multiply then
      if mx == 0x7c00 && my == 0x7c00 && (x ^^^ y) &&& 0x8000 != 0 then (0xfe00, f64Inf)
      else if mx == 0x7c00 || my == 0x7c00 then (if mx == 0x7c00 then x else y, f64Inf)
      else
        let value := Host.addF64 (f16ToF64 x) (f16ToF64 y)
        let value := if Host.eq .f64 value 0 && (x ^^^ y) &&& 0x8000 != 0 then
            (if g.rounding == .towardNeg then f64NegZero else 0)
          else value
        finite value
    else
      if (mx == 0 && my == 0x7c00) || (my == 0 && mx == 0x7c00) then (0xfe00, f64Inf)
      else if mx == 0x7c00 || my == 0x7c00 then (((x ^^^ y) &&& 0x8000) ||| 0x7c00, f64Inf)
      else finite (Host.mulF64 (f16ToF64 x) (f16ToF64 y))
  let preserveNaN := rdna3 && g.dx10ClampOff && isNaNF16 encoded
  let encoded := if m &&& aluClamp != 0 && !preserveNaN then halfFmaClamp encoded else encoded
  let tiny : Bool := if out.roundedTininess then encoded &&& 0x7fff < 0x400
    else halfRoundsBelow value (-14) g.rounding
  if g.flushOut && tiny then encoded &&& 0x8000 else encoded

/-- `packed_arithmetic_modes<Op, Rdna3>` on one Wave32: both result halves of every lane
(`packedArithmeticHalf`), whole words written to the active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:31-113 @ e74d2436 -/
def packedArithmeticModes (multiply rdna3 : Bool) (g : GuestFp) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) (out : HalfOutputPolicy) : Vgpr 32 :=
  let lo := packedHalfInstructionFlags inst false
  let hi := packedHalfInstructionFlags inst true
  Vgpr.mapExec exec d fun i =>
    (packedArithmeticHalf multiply rdna3 g out hi a[i] b[i]).setWidth 32 <<< 16 |||
      (packedArithmeticHalf multiply rdna3 g out lo a[i] b[i]).setWidth 32

/-- One lane of `arithmetic_modes<Op, Rdna3>` (ordinary ADD/SUB/SUBREV/MUL with a directed guest
rounding): selected halves, input flushing, ABS, NEG, the operation's sign flip; the exact `double`
sum (cancellation gives `-0` only rounding down) or product; in exact modes the first NaN source;
FP16 tininess with an unbounded exponent; exact modes round to FP16 before OMOD (unless
`scaleBeforeRounding`); OMOD zeroes tiny results (and halving the smallest binade gives a signed
zero) and scales in `double`; exact NaNs are quieted (or the negative default NaN when
`negativeInvalidQNaN`); CLAMP in `double`; narrowing in the guest mode (`float_to_f16` for NaN
and infinity); output flushing; and the RDNA3 input-sNaN preservation.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:115-247 @ e74d2436 -/
def arithmeticModesLane (op : BinaryOp) (g : GuestFp) (inst : BitVec 64)
    (exact preserveInputSnan : Bool) (out : HalfOutputPolicy) (aw bw : BitVec 32) : BitVec 16 :=
  let omod := omodField inst
  let x := halfOf aw (inst &&& aluHighA != 0)
  let y := halfOf bw (inst &&& aluHighB != 0)
  let x := if g.flushIn then flushF16 x else x
  let y := if g.flushIn then flushF16 y else y
  let x := if inst &&& aluAbsA != 0 then x &&& 0x7fff else x
  let y := if inst &&& aluAbsB != 0 then y &&& 0x7fff else y
  let x := if inst &&& aluNegA != 0 then x ^^^ 0x8000 else x
  let y := if inst &&& aluNegB != 0 then y ^^^ 0x8000 else y
  let y := if op == .sub then y ^^^ 0x8000 else y
  let x := if op == .subrev then x ^^^ 0x8000 else x
  let lhs := f16ToF64 x
  let rhs := f16ToF64 y
  let value :=
    if op == .mul then Host.mulF64 lhs rhs
    else
      let v := Host.addF64 lhs rhs
      if Host.eq .f64 v 0 && (x ^^^ y) &&& 0x8000 != 0 then
        (if g.rounding == .towardNeg then f64NegZero else 0)
      else v
  let value := if exact then (if isNaNF64 lhs then lhs else if isNaNF64 rhs then rhs else value)
    else value
  let narrow (v : BitVec 64) : BitVec 16 := halfFmaNarrow v g.fp16Ovfl g.rounding
  let tiny : Bool :=
    if out.roundedTininess then Host.isFinite .f64 value && narrow value &&& 0x7fff < 0x400
    else halfRoundsBelow value (-14) g.rounding
  let value := if exact && !out.scaleBeforeRounding && omod ≠ 0 && Host.isFinite .f64 value then
      f16ToF64 (narrow value)
    else value
  let value :=
    if omod ≠ 0 then
      let value :=
        if !out.scaleBeforeRounding && tiny then 0
        else if !out.scaleBeforeRounding && omod = 3 && halfRoundsBelow value (-13) g.rounding then
          (if Host.lt .f64 value 0 then f64NegZero else 0)
        else value
      Host.mulF64 value (f64OmodScale omod)
    else value
  let value :=
    if exact && isNaNF64 value then
      if out.negativeInvalidQNaN && !isNaNF64 lhs && !isNaNF64 rhs then 0xfff8000000000000
      else value ||| 0x0008000000000000
    else value
  let nan := isNaNF64 value
  let value :=
    if inst &&& aluClamp != 0 && !(nan && g.dx10ClampOff) then
      (if !Host.gt .f64 value 0 then 0 else if Host.gt .f64 value f64One then f64One else value)
    else value
  let encoded :=
    if value &&& 0x7fffffffffffffff ≥ f64Inf then f32ToF16 (Host.f64ToF32 value) g.fp16Ovfl
    else narrow value
  let encoded :=
    if g.flushOut && (if out.roundedTininess then encoded &&& 0x7fff < 0x400 else tiny) then
      encoded &&& 0x8000
    else encoded
  let encoded := if out.scaleBeforeRounding && omod ≠ 0 && encoded &&& 0x7fff < 0x400 then 0
    else encoded
  if preserveInputSnan && isNaNF16 encoded then
    (if isNaNF16 x then x else if isNaNF16 y then y else encoded)
  else encoded

/-- `arithmetic_modes<Op, Rdna3>` on one Wave32: the active lanes get `arithmeticModesLane` in the
half `ALU_HIGH_D` selects; the other half is kept.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:115-247 @ e74d2436 -/
def arithmeticModes (op : BinaryOp) (g : GuestFp) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) (exact preserveInputSnan : Bool) (out : HalfOutputPolicy) : Vgpr 32 :=
  let shift : Nat := if inst &&& aluHighD != 0 then 16 else 0
  Vgpr.mapExec exec d fun i =>
    (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) |||
      ((arithmeticModesLane op g inst exact preserveInputSnan out a[i] b[i]).setWidth 32 <<< shift)

/-- One result half of `half_binary_scalar<Op, Packed, GuestDenormals, Rdna3>`: selected halves
(flushed when `guestDenormals`), widened to `float` with ABS/NEG; host `float` ADD/SUB/SUBREV/MUL
or the FP32 selection; FP16 tininess (after rounding); in exact modes the first NaN source; for
ordinary arithmetic with OMOD, tiny results become `+0` and exact modes round to FP16 first; exact
NaNs are quieted (or `0xffc00000` when `negativeInvalidQNaN`); DX10_CLAMP_OFF keeps a NaN through
CLAMP; arithmetic narrows `alu_output_f16<true>` (or `alu_output` when `scaleBeforeRounding`),
selections narrow and apply `selection_output`; RDNA3 input-sNaN preservation; output flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:249-405 @ e74d2436 -/
def halfBinaryScalarHalf (op : BinaryOp) (packed guestDenormals rdna3 : Bool) (g : GuestFp)
    (exact preserveInputSnan : Bool) (out : HalfOutputPolicy) (m : BitVec 64) (aw bw : BitVec 32) :
    BitVec 16 :=
  let arithmetic := op.isArithmetic
  let aBits := halfOf aw (m &&& aluHighA != 0)
  let bBits := halfOf bw (m &&& aluHighB != 0)
  let aBits := if guestDenormals && g.flushIn then flushF16 aBits else aBits
  let bBits := if guestDenormals && g.flushIn then flushF16 bBits else bBits
  let x := aluInputBits (f16ToF32 aBits) m
  let y := aluInputBits (f16ToF32 bBits) (m >>> 1)
  let (x, y, value) : BitVec 32 × BitVec 32 × BitVec 32 :=
    match op.selection? with
    | some (nan, maximum) => (x, y, select nan maximum x y g.ieee)
    | none => match op with
      | .sub => let y := y ^^^ 0x80000000; (x, y, Host.addF32 x y)
      | .subrev => let x := x ^^^ 0x80000000; (x, y, Host.addF32 x y)
      | .mul => (x, y, Host.mulF32 x y)
      | _ => (x, y, Host.addF32 x y)
  let tiny := arithmetic &&
    (if out.roundedTininess then f32ToF16 value g.fp16Ovfl &&& 0x7fff < 0x400
     else halfRoundsBelow (Host.f32ToF64 value) (-14) .nearestEven)
  let value := if arithmetic && exact then
      (if isNaNF32 x then x else if isNaNF32 y then y else value)
    else value
  let value := if arithmetic && !packed && !out.scaleBeforeRounding && m &&& aluOmodMask != 0 then
      (if tiny then 0 else if exact then f16ToF32 (f32ToF16 value g.fp16Ovfl) else value)
    else value
  let value := if arithmetic && exact && isNaNF32 value then
      (if out.negativeInvalidQNaN && !isNaNF32 x && !isNaNF32 y then 0xffc00000
       else value ||| 0x00400000)
    else value
  let m := if g.dx10ClampOff && isNaNF32 value then m &&& ~~~aluClamp else m
  let encoded : BitVec 16 :=
    if arithmetic then
      f32ToF16 (if out.scaleBeforeRounding then aluOutput value m else aluOutputF16 true value m)
        g.fp16Ovfl
    else selectionOutput .f16 (f32ToF16 value) m g
  let encoded :=
    if rdna3 && arithmetic && preserveInputSnan && m &&& aluClamp == 0 then
      (if isNaNF32 x then f32ToF16 x else if isNaNF32 y then f32ToF16 y else encoded)
    else encoded
  let encoded :=
    if guestDenormals && arithmetic && g.flushOut &&
        (if out.roundedTininess then encoded &&& 0x7fff < 0x400 else tiny) then
      encoded &&& 0x8000
    else encoded
  if out.scaleBeforeRounding && m &&& aluOmodMask != 0 && encoded &&& 0x7fff < 0x400 then 0
  else encoded

/-- `half_binary_scalar<Op, Packed, GuestDenormals, Rdna3>` on one Wave32: packed forms compute
both halves (`packed_half_instruction_flags`) and write whole words; ordinary forms write the half
`ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:249-405 @ e74d2436 -/
def halfBinaryScalar (op : BinaryOp) (packed guestDenormals rdna3 : Bool) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b : Vgpr 32) (exact preserveInputSnan : Bool)
    (out : HalfOutputPolicy) : Vgpr 32 :=
  let half (m : BitVec 64) (i : Fin 32) : BitVec 32 :=
    (halfBinaryScalarHalf op packed guestDenormals rdna3 g exact preserveInputSnan out m a[i]
      b[i]).setWidth 32
  if packed then
    let lo := packedHalfInstructionFlags inst false
    let hi := packedHalfInstructionFlags inst true
    Vgpr.mapExec exec d fun i => half hi i <<< 16 ||| half lo i
  else
    let m := inst &&& 0xffffffff
    let shift : Nat := if inst &&& aluHighD != 0 then 16 else 0
    Vgpr.mapExec exec d fun i =>
      (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (half m i <<< shift)

/-! ## `half_binary` -/

/-- The template parameters of `half_binary<Op, Packed, Rdna3, ExactCapable>` and its runtime
choices (`exact`, the output policy, `force_quiet_snan`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:407-415 @ e74d2436 -/
structure HalfBinary where
  op : BinaryOp
  packed : Bool := false
  rdna3 : Bool := false
  exactCapable : Bool := false
  exact : Bool := false
  out : HalfOutputPolicy := {}
  forceQuietSnan : Bool := false

/-- The body of `half_binary` after DPP routing: validation (packed or ordinary modifiers; guest
flushing, IEEE, rounding and DX10_CLAMP_OFF on RDNA3), arithmetic without an exact model rejects
strict semantics, the RDNA3 OMOD gate of ordinary forms, an empty EXEC changes nothing, then the
model (CPU level 0): packed exact arithmetic or packed arithmetic with guest rounding or
DX10_CLAMP_OFF clamping → `packedArithmeticModes`; ordinary arithmetic with guest rounding →
`arithmeticModes`; otherwise `halfBinaryScalar` (packed forms skip guest flushing when neither
flush control is set).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:426-511 @ e74d2436 -/
def halfBinaryBody (h : HalfBinary) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) := do
  let known := if h.packed then
      pkNegLoA ||| pkNegLoB ||| pkNegHiA ||| pkNegHiB ||| pkClamp ||| pkLoAHigh ||| pkLoBHigh |||
        pkHiALow ||| pkHiBLow
    else aluNegA ||| aluNegB ||| aluAbsA ||| aluAbsB ||| aluOmodHalf ||| aluClamp ||| aluHighA |||
        aluHighB ||| aluHighD
  let arithmetic := h.op.isArithmetic
  validate flags (inst &&& ~~~known) (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    fpIeeeMode ||| fpRoundMask ||| if h.rdna3 then fpDx10ClampOff else 0)
  if arithmetic && !h.exactCapable && semStrict ≤ flags &&& semanticsMask then
    throw .unsupportedSemantics
  let g := GuestFp.ofFlags flags
  let inst := if h.rdna3 && !h.packed then rdna3OutputModifiers g inst else inst
  if exec == 0 then return d
  let preserve := !h.forceQuietSnan && h.rdna3 && h.exact && !g.ieee
  let multiply := h.op == .mul
  if h.packed && arithmetic && h.exactCapable && isExact flags then
    return packedArithmeticModes multiply h.rdna3 g exec inst d a b h.out
  if !h.packed && arithmetic && g.rounding != .nearestEven then
    return arithmeticModes h.op g exec inst d a b h.exact preserve h.out
  if h.packed && arithmetic &&
      (g.rounding != .nearestEven || (inst &&& pkClamp != 0 && g.dx10ClampOff)) then
    return packedArithmeticModes multiply h.rdna3 g exec inst d a b h.out
  let guestDenormals := !h.packed || g.flushIn || g.flushOut
  return halfBinaryScalar h.op h.packed guestDenormals h.rdna3 g exec inst d a b h.exact preserve
    h.out

/-- `half_binary` on one Wave32: with DPP controls, ordinary forms run through `execute_dpp`
(routing A) and packed forms fail; then `halfBinaryBody`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:407-425 @ e74d2436 -/
def halfBinary (h : HalfBinary) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (Vgpr 32) :=
  if h.packed && inst >>> 32 != 0 then throw .invalidFlags
  else Dpp.dispatch exec inst a fun inst exec a => halfBinaryBody h flags exec inst d a b

/-- `half_binary_wave64`: validate the whole controls with EXEC 0, keep D for an empty EXEC, then
run the low and the high half with their own DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:513-542 @ e74d2436 -/
def halfBinaryWave64 (h : HalfBinary) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec inst d
    (fun k inst exec => halfBinary h flags exec inst (d.half k) (a.half k) (b.half k))
    Vgpr.ofHalves

/-! ## Compatibility FP-status classifiers -/

/-- The causes of one lane of the inherited gfx942 FP16 classifier (`gfx942_half_causes`), on
prepared sources: the operation's sign flip; NaN or infinite operands raise invalid for a
signaling NaN, 0 × ∞ or ∞ − ∞ and nothing else; subnormal operands raise input-denormal; the
exact `double` result overflows past the unbounded-exponent limit of the guest rounding;
otherwise inexact when the FP16 rounding differs, with underflow for a subnormal or zero result.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx942_half_status.h:20-83 @ e74d2436 -/
def gfx942HalfLaneCauses (op : BinaryOp) (rm : RoundingMode) (aBits bBits : BitVec 16) :
    BitVec 32 :=
  let bBits := if op == .sub then bBits ^^^ 0x8000 else bBits
  let aBits := if op == .subrev then aBits ^^^ 0x8000 else aBits
  let x := aBits &&& 0x7fff
  let y := bBits &&& 0x7fff
  if x ≥ 0x7c00 || y ≥ 0x7c00 then
    let snan := (x > 0x7c00 && aBits &&& 0x200 == 0) || (y > 0x7c00 && bBits &&& 0x200 == 0)
    let invalid := if op == .mul then (x == 0 && y == 0x7c00) || (y == 0 && x == 0x7c00)
      else x == 0x7c00 && y == 0x7c00 && (aBits ^^^ bBits) &&& 0x8000 != 0
    if snan || invalid then exceptionInvalid else 0
  else
    let denorm := if (x != 0 && x < 0x400) || (y != 0 && y < 0x400) then exceptionInputDenorm
      else 0
    let lhs := f16ToF64 aBits
    let rhs := f16ToF64 bBits
    let exact := if op == .mul then Host.mulF64 lhs rhs else Host.addF64 lhs rhs
    let magnitude := Host.fabs .f64 exact
    let away := (rm == .towardPos && Host.gt .f64 exact 0) ||
      (rm == .towardNeg && Host.lt .f64 exact 0)
    if Host.ge .f64 magnitude 0x40f0000000000000 ||
        (rm == .nearestEven && Host.ge .f64 magnitude 0x40effe0000000000) ||
        (away && Host.gt .f64 magnitude 0x40effc0000000000) then
      denorm ||| exceptionOverflow ||| exceptionInexact
    else
      let rounded := halfFmaNarrow exact false rm
      if Host.ne .f64 exact (f16ToF64 rounded) then
        denorm ||| exceptionInexact |||
          (if rounded &&& 0x7fff < 0x400 then exceptionUnderflow else 0)
      else denorm

/-- `gfx942_half_causes<Op>`: the OR of `gfx942HalfLaneCauses` over the lanes of `exec`, on the
halves `ALU_HIGH_A/B` select, flushed per the guest, then ABS and NEG.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx942_half_status.h:20-83 @ e74d2436 -/
def gfx942HalfCauses {n : Nat} (op : BinaryOp) (g : GuestFp) (exec : BitVec n)
    (modifiers : BitVec 64) (a b : Vgpr n) : BitVec 32 :=
  let source (raw : BitVec 32) (high : Bool) (k : Nat) : BitVec 16 :=
    let bits := halfOf raw high
    let bits := if g.flushIn then flushF16 bits else bits
    let bits := if modifiers &&& (aluAbsA <<< k) != 0 then bits &&& 0x7fff else bits
    if modifiers &&& (aluNegA <<< k) != 0 then bits ^^^ 0x8000 else bits
  (List.finRange n).foldl (init := 0) fun c i =>
    if exec[i.val] then
      c ||| gfx942HalfLaneCauses op g.rounding (source a[i] (modifiers &&& aluHighA != 0) 0)
        (source b[i] (modifiers &&& aluHighB != 0) 1)
    else c

/-- Causes of OMOD scaling of the rounded half (`gfx10_half_output_causes`): a result rounded to
zero underflows; OMOD ×2/×4 past the largest exponent overflows; halving the smallest normal
binade underflows (saturation applied first).
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx10_half_status.h:20-40 @ e74d2436 -/
def gfx10HalfOutputCauses (exact : BitVec 64) (arithmetic : BitVec 16) (saturate : Bool)
    (omod : Nat) : BitVec 32 :=
  let magnitude := arithmetic &&& 0x7fff
  if magnitude == 0 && Host.ne .f64 exact 0 then exceptionUnderflow ||| exceptionInexact
  else
    let magnitude := if magnitude == 0x7c00 && saturate then 0x7bff else magnitude
    let exponent := (magnitude >>> 10).toNat
    if exponent ≠ 0 && exponent ≠ 31 then
      if (omod = 1 || omod = 2) && exponent + omod ≥ 31 then exceptionOverflow ||| exceptionInexact
      else if omod = 3 && exponent = 1 then exceptionUnderflow ||| exceptionInexact
      else 0
    else 0

/-- The causes of one lane of the inherited gfx10 classifier (`gfx10_half_causes`): special
operands as in `gfx942HalfLaneCauses`; the exact `double` result narrowed in the guest mode and
flushed per the guest; the OMOD causes; then gfx1010's encoded overflow and tininess tests, or
gfx1030's unbounded-exponent classification (`RjArith.Float.roundingCauses`, the `round_finite`
test of the conversion model).
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx10_half_status.h:42-129 @ e74d2436 -/
def gfx10HalfLaneCauses (op : BinaryOp) (gfx1010 : Bool) (g : GuestFp) (omod : Nat)
    (x y : BitVec 16) : BitVec 32 :=
  let y := if op == .sub then y ^^^ 0x8000 else y
  let x := if op == .subrev then x ^^^ 0x8000 else x
  let mx := x &&& 0x7fff
  let my := y &&& 0x7fff
  if mx ≥ 0x7c00 || my ≥ 0x7c00 then
    let snan := (mx > 0x7c00 && x &&& 0x200 == 0) || (my > 0x7c00 && y &&& 0x200 == 0)
    let invalid := if op == .mul then (mx == 0 && my == 0x7c00) || (my == 0 && mx == 0x7c00)
      else mx == 0x7c00 && my == 0x7c00 && (x ^^^ y) &&& 0x8000 != 0
    if snan || invalid then exceptionInvalid else 0
  else
    let denorm := if (mx != 0 && mx < 0x400) || (my != 0 && my < 0x400) then exceptionInputDenorm
      else 0
    let lhs := f16ToF64 x
    let rhs := f16ToF64 y
    let exact := if op == .mul then Host.mulF64 lhs rhs else Host.addF64 lhs rhs
    let arithmetic := halfFmaNarrow exact false g.rounding
    let arithmetic := if g.flushOut then flushF16 arithmetic else arithmetic
    let c := denorm ||| gfx10HalfOutputCauses exact arithmetic g.fp16Ovfl omod
    if gfx1010 then
      let magnitude := Host.fabs .f64 exact
      let c := if arithmetic &&& 0x7fff == 0x7c00 || Host.ge .f64 magnitude 0x40f0000000000000 then
          c ||| exceptionOverflow
        else c
      if Host.ne .f64 (f16ToF64 arithmetic) exact then
        c ||| exceptionInexact |||
          (if Host.ne .f64 exact 0 && Host.lt .f64 magnitude 0x3f10000000000000 then
            exceptionUnderflow else 0)
      else c
    else
      let e := Format.finiteValue .f64 exact
      c ||| (roundingCauses .f16 g.rounding e (round .f16 { mode := g.rounding } e).bits).causes

/-- `gfx10_half_causes<Op, Gfx1010>`: the OR of `gfx10HalfLaneCauses` over the lanes of `exec`, on
the low halves, flushed per the guest, then ABS and NEG; OMOD from the (gated) modifiers.
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx10_half_status.h:42-129 @ e74d2436 -/
def gfx10HalfCauses (op : BinaryOp) (gfx1010 : Bool) (g : GuestFp) (exec : BitVec 32)
    (modifiers : BitVec 64) (a b : Vgpr 32) : BitVec 32 :=
  let source (raw : BitVec 32) (k : Nat) : BitVec 16 :=
    let x := raw.setWidth 16
    let x := if g.flushIn then flushF16 x else x
    let x := if modifiers &&& (aluAbsA <<< k) != 0 then x &&& 0x7fff else x
    if modifiers &&& (aluNegA <<< k) != 0 then x ^^^ 0x8000 else x
  (List.finRange 32).foldl (init := 0) fun c i =>
    if exec[i.val] then
      c ||| gfx10HalfLaneCauses op gfx1010 g (omodField modifiers) (source a[i] 0) (source b[i] 1)
    else c

/-! ## Target policies -/

/-- The DPP-routed source A and the reporting mask of a Compatibility classifier: DPP8 keeps
EXEC, DPP16 replaces it by the lanes it writes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:582-597 @ e74d2436 -/
def reportingSource (exec : BitVec 32) (mode : BitVec 64) (a : Vgpr 32) : Vgpr 32 × BitVec 32 :=
  if mode >>> 32 == 0 then (a, exec)
  else if mode &&& dpp8 != 0 then (Dpp.dpp8Source exec mode a, exec)
  else Dpp.dpp16Source exec mode a

/-- The `half_binary` model of `cdna_binary<Op, Packed, Rdna3, Report>` after its prologue:
Compatibility selects the inherited output order (rounded tininess; CDNA's OMOD order with SDWA)
and runs the hardware stages (`exact`); ordinary forms drop SDWA and quiet signaling NaNs;
Compatibility resolves to loose and FP-status semantics are refused (strict is refused by
`half_binary`, which has no exact model here). Returns the model, the resolved flags, the
controls and whether the call is Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:543-574 @ e74d2436 -/
def cdnaPrologue (op : BinaryOp) (packed rdna3 : Bool) (flags mode : BitVec 64) :
    Except RjError (HalfBinary × BitVec 64 × BitVec 64 × Bool) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let out : HalfOutputPolicy :=
    { roundedTininess := compatibility,
      scaleBeforeRounding := compatibility && !packed && mode &&& aluSdwa != 0 }
  let mode := if packed then mode else mode &&& ~~~aluSdwa
  let flags := resolveCompatibility flags semLoose
  validateSemantics flags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return ({ op, packed, rdna3, exact := compatibility, out, forceQuietSnan := !packed }, flags,
    mode, compatibility)

/-- `cdna_binary<Op, Packed, Rdna3, Report>` on one Wave32 (`cdnaPrologue`, then `half_binary`).
With `report` (gfx942), Compatibility classifies the routed sources (`gfx942HalfCauses`) before
the write and ORs the causes on success.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:543-611 @ e74d2436 -/
def cdnaBinary (op : BinaryOp) (packed rdna3 report : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let (h, flags, mode, compatibility) ← cdnaPrologue op packed rdna3 flags mode
  if !report || !compatibility || exec == 0 then
    return ⟨← halfBinary h flags exec mode d a b, exec, 0⟩
  let _ ← halfBinary h flags 0 mode d a b
  let (source, reporting) := reportingSource exec (Dpp.halfWaveFlags mode 0) a
  let causes := gfx942HalfCauses op (.ofFlags flags) reporting (mode &&& 0xffffffff) source b
  return ⟨← halfBinary h flags exec mode d a b, exec, causes⟩

/-- `cdna_binary` on a Wave64 (`half_binary_wave64`); with `report`, Compatibility classifies
both halves' routed sources first.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:543-611 @ e74d2436 -/
def cdnaBinaryWave64 (op : BinaryOp) (packed rdna3 report : Bool) (flags exec mode : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let (h, flags, mode, compatibility) ← cdnaPrologue op packed rdna3 flags mode
  if !report || !compatibility || exec == 0 then
    return ⟨← halfBinaryWave64 h flags exec mode d a b, exec, 0⟩
  let _ ← halfBinaryWave64 h flags 0 mode d a b
  let (s0, r0) := reportingSource (execHalf exec 0) (Dpp.halfWaveFlags mode 0) (a.half 0)
  let (s1, r1) := reportingSource (execHalf exec 1) (Dpp.halfWaveFlags mode 1) (a.half 1)
  let causes := gfx942HalfCauses op (.ofFlags flags) (r1 ++ r0) (mode &&& 0xffffffff)
    (Vgpr.ofHalves s0 s1) b
  return ⟨← halfBinaryWave64 h flags exec mode d a b, exec, causes⟩

/-- The prologue of `loose_only_binary<Op, Rdna3>`: `loose_only` (Compatibility resolves to
loose, exact requests are refused), FP-status semantics refused; the model is `half_binary`
without an exact model, running the hardware stages in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:613-633 @ e74d2436 -/
def looseOnlyPrologue (op : BinaryOp) (rdna3 : Bool) (flags : BitVec 64) :
    Except RjError (HalfBinary × BitVec 64) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← looseOnly flags true
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return ({ op, rdna3, exact := compatibility }, flags)

/-- `gfx10_binary_policy<Op, Gfx1010>` on one Wave32: Compatibility resolves to loose; HIGH_A/B/D
are invalid; FP-status semantics refused; `half_binary` on RDNA3 rules without an exact model
(gfx1010 quiets signaling NaNs and judges tininess after rounding in Compatibility). In
Compatibility, gfx1030 and gfx1010 ADD classify the routed sources (`gfx10HalfCauses`, OMOD gated)
before running on the DPP-written lanes, and report on success.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:635-688 @ e74d2436 -/
def gfx10BinaryPolicy (op : BinaryOp) (gfx1010 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validateSemantics flags
  if mode &&& (aluHighA ||| aluHighB ||| aluHighD) != 0 then throw .invalidFlags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let h : HalfBinary :=
    { op, rdna3 := true, exact := compatibility,
      out := { roundedTininess := compatibility && gfx1010 }, forceQuietSnan := gfx1010 }
  let reporting := !gfx1010 || op == .add
  if exec == 0 || !compatibility || !reporting then
    return ⟨← halfBinary h flags exec mode d a b, exec, 0⟩
  let _ ← halfBinary h flags 0 mode d a b
  let (source, writeMask) := reportingSource exec mode a
  let g := GuestFp.ofFlags flags
  let causes := gfx10HalfCauses op gfx1010 g writeMask
    (rdna3OutputModifiers g (mode &&& 0xffffffff)) source b
  return ⟨← halfBinary h flags writeMask (mode &&& 0xffffffff) d source b, exec, causes⟩

/-- `gfx10_binary_wave64<Op, Gfx1010>`: validate with EXEC 0, keep D for an empty EXEC, run both
halves (their own DPP16 rows) and report the accumulated causes in Compatibility (gfx1030, and
gfx1010 ADD).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:690-717 @ e74d2436 -/
def gfx10BinaryWave64 (op : BinaryOp) (gfx1010 : Bool) (flags exec mode : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let r ← Dpp.wave64Halves exec mode (.unchanged d)
    (fun k mode exec =>
      gfx10BinaryPolicy op gfx1010 flags exec mode (d.half k) (a.half k) (b.half k))
    BinaryResult.ofHalves
  let report := (!gfx1010 || op == .add) && flags &&& semanticsMask == semCompatibility
  return { r with written := exec, causes := if report then r.causes else 0 }

/-- The prologue of `gfx950_binary<Op, Packed>`. Packed: Compatibility resolves to loose (and
runs the hardware stages), FP-status semantics and DPP refused, fresh invalid results are the
negative default NaN. Ordinary: SDWA is dropped (its active OMOD selects CDNA's output order in
Compatibility), Compatibility resolves to strict, FP-status semantics refused, the controls are
validated with EXEC 0, and strict requests with DPP or active SDWA OMOD are refused. Returns the
model and the resolved flags and controls.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:719-777 @ e74d2436 -/
def gfx950Prologue (op : BinaryOp) (packed : Bool) (flags mode : BitVec 64) (d a b : Vgpr 32) :
    Except RjError (HalfBinary × BitVec 64 × BitVec 64) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  if packed then
    let flags := resolveCompatibility flags semLoose
    validateSemantics flags
    if reportsFpStatus flags then throw .unsupportedFpStatus
    if mode >>> 32 != 0 then throw .invalidFlags
    return ({ op, packed := true, rdna3 := true, exactCapable := true,
              exact := compatibility || isExact flags, out := { negativeInvalidQNaN := true } },
            flags, mode)
  else
    let requestedMode2 := flags &&& semanticsMask == semStrict
    let activeSdwaOmod := mode &&& aluSdwa != 0 &&
      rdna3OutputModifiers (.ofFlags flags) mode &&& aluOmodMask != 0
    let uncapturedDpp := mode >>> 32 != 0
    let mode := mode &&& ~~~aluSdwa
    let flags := resolveCompatibility flags semStrict
    validateSemantics flags
    if reportsFpStatus flags then throw .unsupportedFpStatus
    let h : HalfBinary :=
      { op, rdna3 := true, exactCapable := true, exact := isExact flags,
        out := { roundedTininess := compatibility && activeSdwaOmod,
                 scaleBeforeRounding := compatibility && activeSdwaOmod,
                 negativeInvalidQNaN := true } }
    let _ ← halfBinary h flags 0 mode d a b
    if requestedMode2 && (uncapturedDpp || activeSdwaOmod) then throw .unsupportedSemantics
    return (h, flags, mode)

/-- `gfx950_binary<Op, Packed>` on one Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:719-777 @ e74d2436 -/
def gfx950Binary (op : BinaryOp) (packed : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let (h, flags, mode) ← gfx950Prologue op packed flags mode d a b
  return ⟨← halfBinary h flags exec mode d a b, exec, 0⟩

/-- `gfx950_binary<Op, Packed>` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:719-777 @ e74d2436 -/
def gfx950BinaryWave64 (op : BinaryOp) (packed : Bool) (flags exec mode : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let (h, flags, mode) ← gfx950Prologue op packed flags mode (d.half 0) (a.half 0) (b.half 0)
  return ⟨← halfBinaryWave64 h flags exec mode d a b, exec, 0⟩

/-! ## Entry prologues -/

/-- The prologue of the gfx11/gfx12 packed ADD/MUL entries: Compatibility resolves to loose (and
runs the exact stages), reserved and FP-status semantics are refused. Returns whether the call is
Compatibility and the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:994-1014 @ e74d2436 -/
def halfLoosePrologue (flags : BitVec 64) : Except RjError (Bool × BitVec 64) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validateSemantics flags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (compatibility, flags)

/-- `cdna_packed_selection` (gfx1250 packed MINIMUM/MAXIMUM) around the entry `call` (given the
flags and EXEC): strict calls validate with EXEC 0 and are refused when an active selected source
is a NaN; `call` runs; Compatibility then makes every NaN half `0x7e00` and flushes subnormal
halves per the guest.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1860-1900 @ e74d2436 -/
def cdnaPackedSelection {n : Nat} (call : BitVec 64 → BitVec n → Except RjError (Vgpr n))
    (flags : BitVec 64) (exec : BitVec n) (inst : BitVec 64) (a b : Vgpr n) :
    Except RjError (Vgpr n) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  if flags &&& semanticsMask == semStrict then
    let _ ← call flags 0
    if packedF16HasNaN exec inst [a, b] then throw .unsupportedSemantics
  let d ← call flags exec
  if !compatibility then return d
  let g := GuestFp.ofFlags flags
  let canon (bits : BitVec 16) : BitVec 32 :=
    let bits := if isNaNF16 bits then 0x7e00 else bits
    (if g.flushOut then flushF16 bits else bits).setWidth 32
  return Vgpr.mapExec exec d fun i => canon (halfOf d[i] true) <<< 16 ||| canon (halfOf d[i] false)

/-! ## Entry kernels -/

/-- A Wave32 entry that resolves Compatibility to strict (`strictPrologue`), then `half_binary`
(arithmetic runs the exact stages in the exact modes), behind F16 SDWA output processing when
`sdwa` (the ordinary legacy MIN/MAX entries).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:784-798 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1122-1141 @ e74d2436 -/
def halfStrictEntry (h : HalfBinary) (sdwa : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let flags ← strictPrologue flags
  let h := { h with exact := h.op.isArithmetic && isExact flags }
  let run (inst : BitVec 64) := halfBinary h flags exec inst d a b
  let d ← if sdwa then withSdwaOutput .f16 (.ofFlags flags) exec inst run (fun t d => t d)
    else run inst
  return ⟨d, exec, 0⟩

/-- `halfStrictEntry` on a Wave64 (`half_binary_wave64`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1196-1212 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1536-1555 @ e74d2436 -/
def halfStrictEntryWave64 (h : HalfBinary) (sdwa : Bool) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let flags ← strictPrologue flags
  let h := { h with exact := h.op.isArithmetic && isExact flags }
  let run (inst : BitVec 64) := halfBinaryWave64 h flags exec inst d a b
  let d ← if sdwa then withSdwaOutput .f16 (.ofFlags flags) exec inst run (fun t d => t d)
    else run inst
  return ⟨d, exec, 0⟩

/-- The gfx11/gfx12 packed ADD/MUL entries on one Wave32: `halfLoosePrologue`, then packed
`half_binary` with its exact model, running the exact stages in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:994-1014 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1610-1627 @ e74d2436 -/
def halfPackedLooseEntry (h : HalfBinary) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let (compatibility, flags) ← halfLoosePrologue flags
  return ⟨← halfBinary { h with exact := compatibility } flags exec inst d a b, exec, 0⟩

/-- `halfPackedLooseEntry` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1408-1429 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1646-1663 @ e74d2436 -/
def halfPackedLooseEntryWave64 (h : HalfBinary) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let (compatibility, flags) ← halfLoosePrologue flags
  return ⟨← halfBinaryWave64 { h with exact := compatibility } flags exec inst d a b, exec, 0⟩

/-- `loose_only_binary<Op, Rdna3>` on one Wave32 (gfx10 and gfx1250 ADD/SUB/SUBREV).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:613-633 @ e74d2436 -/
def looseOnlyBinary (op : BinaryOp) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let (h, flags) ← looseOnlyPrologue op rdna3 flags
  return ⟨← halfBinary h flags exec inst d a b, exec, 0⟩

/-- `loose_only_binary<Op, Rdna3>` on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:613-633 @ e74d2436 -/
def looseOnlyBinaryWave64 (op : BinaryOp) (rdna3 : Bool) (flags exec inst : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let (h, flags) ← looseOnlyPrologue op rdna3 flags
  return ⟨← halfBinaryWave64 h flags exec inst d a b, exec, 0⟩

/-- The gfx1250 packed MINIMUM/MAXIMUM entries on one Wave32: `cdnaPackedSelection` around the
packed strict entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1904-1912 @ e74d2436 -/
def pkSelectionGfx1250 (op : BinaryOp) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let call (flags : BitVec 64) (exec : BitVec 32) : Except RjError (Vgpr 32) := do
    return (← halfStrictEntry { op, packed := true, exactCapable := true } false flags exec inst d
      a b).d
  return ⟨← cdnaPackedSelection call flags exec inst a b, exec, 0⟩

/-- The gfx1250 packed MINIMUM/MAXIMUM entries on a Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1913-1921 @ e74d2436 -/
def pkSelectionGfx1250Wave64 (op : BinaryOp) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) := do
  let call (flags exec : BitVec 64) : Except RjError (Vgpr 64) := do
    return (← halfStrictEntryWave64 { op, packed := true, exactCapable := true } false flags exec
      inst d a b).d
  return ⟨← cdnaPackedSelection call flags exec inst a b, exec, 0⟩

/-! ## Examples -/

/-- Encoding boundaries: subnormal widening, NaN payloads, ties to even, overflow with and
without saturation. -/
theorem halfEncoding_examples :
    f16ToF32 0x0001 = 0x33800000 ∧ f16ToF32 0x03ff = 0x387fc000 ∧ f16ToF32 0x7c01 = 0x7f802000 ∧
    f16ToF32 0xbc00 = 0xbf800000 ∧ f32ToF16 0x33800000 = 0x0001 ∧ f32ToF16 0x33000000 = 0x0000 ∧
    f32ToF16 0x33000001 = 0x0001 ∧ f32ToF16 0x477ff000 = 0x7c00 ∧
    f32ToF16 0x477ff000 true = 0x7bff ∧ f32ToF16 0x7f800001 = 0x7c01 ∧
    f32ToF16 0xffc00000 = 0xfe00 ∧ f32ToF16 0x3f801000 = 0x3c00 := by
  decide +kernel

/-- `halfFmaNarrow`: ties to even, the smallest subnormal, directed rounding and overflow. -/
theorem halfFmaNarrow_examples :
    halfFmaNarrow 0x3ff0000000000000 false = 0x3c00 ∧
    halfFmaNarrow 0x3ff0020000000000 false = 0x3c00 ∧
    halfFmaNarrow 0x3ff0060000000000 false = 0x3c02 ∧
    halfFmaNarrow 0x3e70000000000000 false = 0x0001 ∧
    halfFmaNarrow 0x3e60000000000000 false = 0x0000 ∧
    halfFmaNarrow 0x3e60000000000000 false .towardPos = 0x0001 ∧
    halfFmaNarrow 0xbe60000000000000 false .towardPos = 0x8000 ∧
    halfFmaNarrow 0x40f0000000000000 false = 0x7c00 ∧
    halfFmaNarrow 0x40f0000000000000 true = 0x7bff ∧
    halfFmaNarrow 0x40f0000000000000 false .towardZero = 0x7bff ∧
    halfFmaNarrow 0x40effe0000000000 false = 0x7c00 ∧
    halfFmaNarrow 0x40effe0000000000 false .towardZero = 0x7bff := by
  decide +kernel

/-- Packed selectors: the default low half reads low halves, the default high half high halves. -/
theorem packedHalfInstructionFlags_examples :
    packedHalfInstructionFlags 0 false = 0 ∧
    packedHalfInstructionFlags 0 true = aluHighA ||| aluHighB ||| aluHighC ∧
    packedHalfInstructionFlags (pkNegHiA ||| pkClamp ||| pkHiBLow) true =
      aluNegA ||| aluHighA ||| aluHighC ||| aluClamp := by
  decide +kernel

end RjArith.Amdgpu.Fp.Half
