-- SPDX-License-Identifier: MIT
import RjArith.Core.Dpp
import RjArith.Amdgpu.Modifiers

/-!
# Basic conversions: FP16, FP32 and FP64 to and from integers and between float formats

The kernels of `src/conversion/conversion16.cpp`, `conversion32.cpp` and `conversion64.cpp`, at
CPU level 0, Wave32 and Wave64, and the shared conversion model they use:

- `narrow`, `widen`, `fromInteger`, `f32ToInteger` and `ToFloat` translate
  `conversion/model/conversion.h`: one rounding of the exact source value (`RjArith.Float.round`
  with unbounded-exponent tininess, so `flush_tiny` flushes exactly the results that are tiny
  after rounding with an unbounded exponent), then `output_modifier::apply`
  (`RjArith.Amdgpu.OutputPolicy.apply`);
- `floatPolicy` and the per-lane `convert16Lane`, `convert32Lane`, `convert64Lane` translate
  `conversion/float_conversion.h`;
- `convert16W32`/`convert32W32`/`convert64W32` are the `convert<Op, ...>` templates (DPP routing
  of source A, validation, the semantics and FP-status checks, the EXEC-masked loop) and the
  `W64` forms their `convert_wave64` splits;
- `entry16`, `entry32`, `entry64` are the prologues of the public entry points (Compatibility
  resolution, `loose_only`, the RDNA3 OMOD gate, forwarding between targets) and `cvt16W32` ...
  `cvt64W64` the entry points themselves, parameterized by `Target` and the operation.

Every kernel returns a `Result`: the destination VGPRs and the lanes written (the NaN freedom of
loose calls frees only written lanes).
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float

/-! ## Results and wave helpers -/

/-- A conversion result: `r` destination VGPRs and the lanes the call wrote. -/
structure Result (n r : Nat) where
  d : Vector (Vgpr n) r
  written : BitVec n

/-- An unchanged destination: nothing written. -/
def Result.unchanged {n r : Nat} (d : Vector (Vgpr n) r) : Result n r := ⟨d, 0⟩

/-- The Wave64 result of a low and a high Wave32 half. -/
def Result.ofHalves {r : Nat} (lo hi : Result 32 r) : Result 64 r :=
  ⟨Vector.ofFn fun k => Vgpr.ofHalves lo.d[k] hi.d[k], hi.written ++ lo.written⟩

/-- Half `h` of Wave64 VGPRs (`d[reg] + half * 32` upstream). -/
def halves {r : Nat} (v : Vector (Vgpr 64) r) (h : Nat) : Vector (Vgpr 32) r := v.map (·.half h)

/-- Word `k` of lane `i` of an operand of `r` VGPRs, zero past the last VGPR. -/
def regLane {n r : Nat} (v : Vector (Vgpr n) r) (k : Nat) (i : Fin n) : BitVec 32 :=
  if h : k < r then v[k][i] else 0

/-- The Wave64 template of the families whose source A accepts DPP (`convert_wave64`): validate
on one Wave32 with EXEC 0 and the full controls, then run the halves with
`Dpp.halfWaveFlags` (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:106-128 @ e74d2436 -/
def wave64Dpp {r : Nat} (exec inst : BitVec 64) (d : Vector (Vgpr 64) r)
    (run : Nat → BitVec 64 → BitVec 32 → Except RjError (Result 32 r)) :
    Except RjError (Result 64 r) :=
  Dpp.wave64Halves exec inst (Result.unchanged d) run Result.ofHalves

/-- The Wave64 template of `conversion64.cpp` (no DPP): validate with EXEC 0, then run both
halves with the same controls.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:99-128 @ e74d2436 -/
def wave64Plain {r : Nat} (exec : BitVec 64) (d : Vector (Vgpr 64) r)
    (run : Nat → BitVec 32 → Except RjError (Result 32 r)) : Except RjError (Result 64 r) := do
  let _ ← run 0 0
  if exec == 0 then return Result.unchanged d
  let lo ← run 0 (execHalf exec 0)
  let hi ← run 1 (execHalf exec 1)
  return Result.ofHalves lo hi

/-- Whether resolved semantics are strict or stricter (`(flags & SEMANTICS_MASK) >=
RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT`). -/
def strictOrAbove (flags : BitVec 64) : Bool := semStrict ≤ flags &&& semanticsMask

/-- The target an entry point belongs to: `_gfx12` (`gfx12`), the unsuffixed RDNA3 spelling
(`rdna3`), `_gfx942`, `_gfx950`, `_gfx1250` and `_gfx10` (older CDNA and RDNA1/2/3.5). -/
inductive Target where
  | gfx12
  | rdna3
  | gfx942
  | gfx950
  | gfx1250
  | gfx10
  deriving DecidableEq, Repr

/-! ## `conversion/model/conversion.h` -/

/-- Rounding of a float destination (`FloatRounding`): direction, flushing of tiny results,
saturation instead of overflow to infinity, and an exact power-of-two prescale (SDWA OMOD).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:166-172 @ e74d2436 -/
structure FloatRounding where
  direction : RoundingMode := .nearestEven
  flushTiny : Bool := false
  saturate : Bool := false
  prescale : Int := 0
  deriving DecidableEq, Repr

/-- The `round` options of a float destination: `round_magnitude` flushes a result unless the
value is normal or rounds (at the destination precision, unbounded exponent) to the smallest
normal, which is unbounded-exponent tininess; `resolve_overflow` is the IEEE overflow rule of
the direction, or the largest finite value when saturating.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:209-269 @ e74d2436 -/
def FloatRounding.opts (p : FloatRounding) : RoundOpts :=
  { mode := p.direction, tininess := .unboundedExponent, flushOutput := p.flushTiny,
    overflow := if p.saturate then .saturate else .ieee }

/-- Narrow to a format with fewer fraction bits (`narrow<From, To>`): a NaN becomes the quiet
NaN of its sign keeping the top payload bits, an infinity stays, a finite value is scaled by
`2^prescale` and rounded once (`round_finite`, `resolve_overflow`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:279-321 @ e74d2436 -/
def narrow (src dst : Format) (p : FloatRounding) (x : BitVec src.width) : BitVec dst.width :=
  match src.decode x with
  | .nan neg _ payload =>
    dst.encode neg (dst.expAllOnes * dst.hidden ||| dst.quietMask |||
      payload >>> (src.manBits - dst.manBits))
  | .inf neg => dst.infBits neg
  | .finite v => (round dst p.opts (v.scale p.prescale)).bits

/-- Widen exactly to a format with more fraction bits (`widen<From, To>`, then the `quiet_nan`
choice of `ToFloat::convert`): a NaN keeps its sign and payload and is quieted unless
`quietNaN` is false and it is signaling.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:326-351 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:449-456 @ e74d2436 -/
def widen (src dst : Format) (quietNaN : Bool) (x : BitVec src.width) : BitVec dst.width :=
  match src.decode x with
  | .nan neg quiet payload =>
    dst.encode neg (dst.expAllOnes * dst.hidden |||
      (if quietNaN || quiet then dst.quietMask else 0) ||| payload <<< (dst.manBits - src.manBits))
  | .inf neg => dst.infBits neg
  | .finite v => (round dst {} v).bits

/-- An integer magnitude of sign `neg`, scaled by `2^prescale` and rounded once
(`from_integer`); zero is `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:355-370 @ e74d2436 -/
def fromInteger (dst : Format) (p : FloatRounding) (neg : Bool) (mag : Nat) : BitVec dst.width :=
  (round dst p.opts ⟨neg, mag, p.prescale⟩).bits

/-- The NaN result of an FP32-to-integer conversion (`NanResult`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:45-49 @ e74d2436 -/
inductive NanResult where
  | zero
  | saturateBySign
  deriving DecidableEq, Repr

/-- Saturating FP32 to a `width`-bit integer (`f32_to_integer<Int>`), as 32-bit two's
complement: the value rounded to an integer in `rounding` (`nearestUp` for NEAREST_UP), clamped
to the integer's range (an unsigned destination clamps negative values to 0); infinities
saturate by sign; NaNs give 0 or saturate by sign.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:87-130 @ e74d2436 -/
def f32ToInteger (signed : Bool) (width : Nat) (rounding : RoundingMode) (nan : NanResult)
    (bits : BitVec 32) : BitVec 32 :=
  let highest : Nat := if signed then 2 ^ (width - 1) - 1 else 2 ^ width - 1
  let negativeLimit : Nat := if signed then 2 ^ (width - 1) else 0
  let saturated (neg : Bool) : BitVec 32 :=
    if neg then -BitVec.ofNat 32 negativeLimit else BitVec.ofNat 32 highest
  match Format.f32.decode bits with
  | .nan neg _ _ => if nan == .saturateBySign then saturated neg else 0
  | .inf neg => saturated neg
  | .finite v =>
    let units := (roundMag rounding v.neg v.sig v.exp 0).1
    if v.neg then -BitVec.ofNat 32 (min units negativeLimit)
    else BitVec.ofNat 32 (min units highest)

/-- The policy of a conversion to a float format (`ToFloat<From, To>`): source ABS/NEG, input
flushing, one rounding, output modifiers, and NaN quieting of widenings.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:395-408 @ e74d2436 -/
structure ToFloat where
  abs : Bool := false
  neg : Bool := false
  flushIn : Bool := false
  rounding : FloatRounding := {}
  output : OutputPolicy := {}
  quietNaN : Bool := true

/-- A float source (`ToFloat::evaluate` and `convert`): ABS, NEG, input flushing (keeping the
sign), `narrow` or `widen`, then OMOD and CLAMP on the destination format.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:422-459 @ e74d2436 -/
def ToFloat.float (t : ToFloat) (src dst : Format) (x : BitVec src.width) : BitVec dst.width :=
  let x := if t.abs then src.absBits x else x
  let x := if t.neg then src.negBits x else x
  let x := if t.flushIn then src.flushSubnormal x else x
  let y := if dst.manBits < src.manBits then narrow src dst t.rounding x
    else widen src dst t.quietNaN x
  t.output.apply dst y

/-- An integer source of `width` bits held in the low bits of `raw` (`ToFloat::convert`,
integer case): magnitude and sign, `fromInteger`, then OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:422-441 @ e74d2436 -/
def ToFloat.integer (t : ToFloat) (signed : Bool) (width : Nat) (dst : Format) (raw : BitVec 32) :
    BitVec dst.width :=
  let value := raw.toNat % 2 ^ width
  let neg := signed && value ≥ 2 ^ (width - 1)
  t.output.apply dst (fromInteger dst t.rounding neg (if neg then 2 ^ width - value else value))

/-! ## `conversion/float_conversion.h` -/

/-- The `ToFloat` policy of an instruction (`float_policy<From, To>`): ABS/NEG of operand A,
input flushing, the guest rounding, tiny results flushed under output flushing or any OMOD,
FP16 saturation under `FP16_OVFL` (`saturate`, for FP16 destinations), and the instruction's
OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:22-39 @ e74d2436 -/
def floatPolicy (g : GuestFp) (mode : BitVec 64) (saturate : Bool) (quietNaN : Bool := true) :
    ToFloat where
  abs := mode &&& aluAbsA != 0
  neg := mode &&& aluNegA != 0
  flushIn := g.flushIn
  rounding :=
    { direction := g.rounding, flushTiny := g.flushOut || mode &&& aluOmodMask != 0, saturate }
  output :=
    { omod := omodField mode, clamp := mode &&& aluClamp != 0,
      clampNaNToZero := !g.dx10ClampOff, roundMode := g.rounding, fp16Ovfl := g.fp16Ovfl }
  quietNaN

/-- The 16-bit conversions (`Conversion16`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.h:13-20 @ e74d2436 -/
inductive Op16 where
  | signedToHalf
  | unsignedToHalf
  | halfToSigned
  | halfToUnsigned
  | floatToHalf
  | halfToFloat
  deriving DecidableEq, Repr

/-- The SDWA prescale of OMOD (`{0, 1, 2, -1}[omod]`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:53-57 @ e74d2436 -/
def sdwaPrescale (mode : BitVec 64) : Int :=
  match omodField mode with
  | 1 => 1
  | 2 => 2
  | 3 => -1
  | _ => 0

/-- One lane of a 16-bit conversion (`convert16<Op>`): the source half `ALU_HIGH_A` selects
(not for FP32 sources); conversions to FP16 apply SDWA OMOD as an exact prescale and make a
result without exponent `+0`; FP16 to integers widen (ABS/NEG and input flushing only), then
truncate with NaN giving 0.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:42-74 @ e74d2436 -/
def convert16Lane (op : Op16) (g : GuestFp) (mode : BitVec 64) (quietNaN : Bool)
    (raw : BitVec 32) : BitVec 32 :=
  let raw := if op == .floatToHalf then raw
    else (raw >>> (if mode &&& aluHighA != 0 then 16 else 0)) &&& 0xffff
  match op with
  | .halfToFloat => (floatPolicy g mode false quietNaN).float .f16 .f32 (raw.setWidth 16)
  | .halfToSigned | .halfToUnsigned =>
    let wide := (floatPolicy { g with flushOut := false } (mode &&& (aluAbsA ||| aluNegA)) false).float
      .f16 .f32 (raw.setWidth 16)
    f32ToInteger (op == .halfToSigned) 16 .towardZero .zero wide &&& 0xffff
  | _ =>
    let t := floatPolicy g mode g.fp16Ovfl
    let sdwa := mode &&& cvtSdwa != 0
    let t := if sdwa then
        { t with rounding := { t.rounding with prescale := sdwaPrescale mode },
                 output := { t.output with omod := 0 } }
      else t
    let r : BitVec 16 := match op with
      | .signedToHalf => t.integer true 16 .f16 raw
      | .unsignedToHalf => t.integer false 16 .f16 raw
      | _ => t.float .f32 .f16 raw
    let r := r.setWidth 32
    if sdwa && mode &&& aluOmodMask != 0 && r &&& 0x7c00 == 0 then 0 else r

/-- The 32-bit conversions (`Conversion32`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.h:13-20 @ e74d2436 -/
inductive Op32 where
  | signedToFloat
  | unsignedToFloat
  | floatToSigned
  | floatToUnsigned
  | nearest
  | floor
  deriving DecidableEq, Repr

/-- One lane of a 32-bit conversion (`convert32<Op>`): I32/U32 to FP32 through `floatPolicy`;
FP32 to I32/U32 after ABS, NEG and input flushing, truncating with NaN giving 0, or (NEAREST,
FLOOR) rounding half up or down with NaNs saturating by sign.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:77-96 @ e74d2436 -/
def convert32Lane (op : Op32) (g : GuestFp) (mode : BitVec 64) (raw : BitVec 32) : BitVec 32 :=
  match op with
  | .signedToFloat => (floatPolicy g mode false).integer true 32 .f32 raw
  | .unsignedToFloat => (floatPolicy g mode false).integer false 32 .f32 raw
  | _ =>
    let x := aluInputBits raw mode g.flushIn
    let rounding : RoundingMode :=
      if op == .nearest then .nearestUp else if op == .floor then .towardNeg else .towardZero
    let nan : NanResult := if op == .nearest || op == .floor then .saturateBySign else .zero
    f32ToInteger (op != .floatToUnsigned) 32 rounding nan x

/-- The 64-bit conversions (`Conversion64`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.h:13-20 @ e74d2436 -/
inductive Op64 where
  | signedToDouble
  | unsignedToDouble
  | floatToDouble
  | doubleToFloat
  | doubleToSigned
  | doubleToUnsigned
  deriving DecidableEq, Repr

/-- VGPRs of the destination: two for an FP64 result. -/
def Op64.outRegs : Op64 → Nat
  | .signedToDouble | .unsignedToDouble | .floatToDouble => 2
  | _ => 1

/-- VGPRs of source A: two for an FP64 source. -/
def Op64.inRegs : Op64 → Nat
  | .doubleToFloat | .doubleToSigned | .doubleToUnsigned => 2
  | _ => 1

/-- ABS then NEG of an FP64 source (`fp64_input`), without input flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:105-114 @ e74d2436 -/
def fp64Input (mode : BitVec 64) (raw : BitVec 64) : BitVec 64 :=
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffffffffffff else raw
  if mode &&& aluNegA != 0 then raw ^^^ 0x8000000000000000 else raw

/-- FP64 to U32 by the C rules of `convert<DoubleToUnsigned>`: `!(value > 0)` (NaN, zeros,
negatives) gives 0, `value >= 2^32` the maximum, otherwise truncation.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:72-76 @ e74d2436 -/
def doubleToU32 (x : BitVec 64) : BitVec 32 :=
  match Format.f64.decode x with
  | .nan .. => 0
  | .inf neg => if neg then 0 else 0xffffffff
  | .finite v =>
    if v.neg then 0
    else
      let m := (roundMag .towardZero false v.sig v.exp 0).1
      if m ≥ 2 ^ 32 then 0xffffffff else BitVec.ofNat 32 m

/-- FP64 to I32 by the C rules of `convert<DoubleToSigned>`: NaN gives 0, `value >= 2^31` the
maximum, `value <= -2^31` the minimum, otherwise truncation toward zero.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:77-82 @ e74d2436 -/
def doubleToI32 (x : BitVec 64) : BitVec 32 :=
  match Format.f64.decode x with
  | .nan .. => 0
  | .inf neg => if neg then 0x80000000 else 0x7fffffff
  | .finite v =>
    let m := (roundMag .towardZero v.neg v.sig v.exp 0).1
    if v.neg then (if m ≥ 2 ^ 31 then 0x80000000 else -BitVec.ofNat 32 m)
    else if m ≥ 2 ^ 31 then 0x7fffffff else BitVec.ofNat 32 m

/-- One lane of a 64-bit conversion (`convert64<Op>` and the FP64-to-integer loop of
`convert<Op>`), as the low 32 or 64 bits of the result; `raw` holds source A (two VGPRs for
FP64 sources, the low word in VGPR 0).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:99-111 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:58-94 @ e74d2436 -/
def convert64Lane (op : Op64) (g : GuestFp) (mode : BitVec 64) (quietNaN : Bool)
    (raw : BitVec 64) : BitVec 64 :=
  match op with
  | .signedToDouble => (floatPolicy g mode false).integer true 32 .f64 (raw.setWidth 32)
  | .unsignedToDouble => (floatPolicy g mode false).integer false 32 .f64 (raw.setWidth 32)
  | .floatToDouble => (floatPolicy g mode false quietNaN).float .f32 .f64 (raw.setWidth 32)
  | .doubleToFloat => ((floatPolicy g mode false).float .f64 .f32 raw).setWidth 64
  | .doubleToSigned => (doubleToI32 (fp64Input mode raw)).setWidth 64
  | .doubleToUnsigned => (doubleToU32 (fp64Input mode raw)).setWidth 64

/-! ## `conversion16.cpp` -/

/-- Template parameters of `convert<Op, AcceptExact, AllowSdwaWiden>` and its runtime
arguments `quiet_nan` and `preserve_half`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:22-24 @ e74d2436 -/
structure Cfg16 where
  acceptExact : Bool := true
  allowSdwaWiden : Bool := false
  quietNaN : Bool := true
  preserveHalf : Bool := true
  deriving DecidableEq, Repr

/-- `convert<Op, ...>` below DPP routing: validation (SDWA only where the configuration knows
it), SDWA and non-exact templates rejected in strict modes, FP status unsupported, then the
EXEC-masked loop; 16-bit results go to the half `ALU_HIGH_D` selects, preserving the other
half, or zero-extend (`preserveHalf` false without `ALU_HIGH_D`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:35-102 @ e74d2436 -/
def convert16Core (op : Op16) (c : Cfg16) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (Result 32 1) := do
  let fromInteger := op == .signedToHalf || op == .unsignedToHalf
  let toHalf := fromInteger || op == .floatToHalf
  let known : BitVec 64 :=
    (if (!c.preserveHalf && toHalf) || c.allowSdwaWiden then cvtSdwa else 0) |||
      aluOmodMask ||| aluClamp ||| (if fromInteger then 0 else aluAbsA ||| aluNegA) |||
      (if op == .floatToHalf then 0 else aluHighA) ||| (if op == .halfToFloat then 0 else aluHighD)
  validate flags (inst &&& ~~~known)
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
      fpDx10ClampOff)
  let sdwa := inst &&& cvtSdwa != 0
  if sdwa && strictOrAbove flags then throw .unsupportedSemantics
  if (!c.acceptExact || sdwa) && strictOrAbove flags then throw .unsupportedSemantics
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return Result.unchanged #v[d]
  let g := GuestFp.ofFlags flags
  let quiet := c.quietNaN || (c.allowSdwaWiden && sdwa && inst &&& aluOmodMask != 0)
  let sd := if inst &&& aluHighD != 0 then 16 else 0
  let keep := op != .halfToFloat && (c.preserveHalf || inst &&& aluHighD != 0)
  let out := Vgpr.mapExec exec d fun i =>
    let r := convert16Lane op g inst quiet a[i]
    if keep then (d[i] &&& ~~~((0xffff : BitVec 32) <<< sd)) ||| (r <<< sd) else r
  return ⟨#v[out], exec⟩

/-- `convert<Op, ...>` on one Wave32: SDWA with DPP is invalid; DPP routes source A
(`Dpp.dispatch`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:22-34 @ e74d2436 -/
def convert16W32 (op : Op16) (c : Cfg16) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (Result 32 1) := do
  if inst >>> 32 != 0 && inst &&& cvtSdwa != 0 then throw .invalidFlags
  Dpp.dispatch exec inst a fun inst exec a => convert16Core op c flags inst exec d a

/-- `convert_wave64<Op, ...>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:106-128 @ e74d2436 -/
def convert16W64 (op : Op16) (c : Cfg16) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e => convert16W32 op c flags inst e (d.half h) (a.half h)

/-- The `_gfx12` prologue: DX10_CLAMP_OFF ignored, Compatibility resolves to strict, FP status
unsupported.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:135-150 @ e74d2436 -/
def entry16Gfx12 (flags inst : BitVec 64) : Except RjError (BitVec 64 × BitVec 64 × Cfg16) := do
  let flags ← resolveAndValidate (flags &&& ~~~fpDx10ClampOff) semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (flags, inst, {})

/-- The unsuffixed (RDNA3) prologue: Compatibility resolves to strict (FP16 to FP32 with SDWA:
loose), FP status unsupported, the RDNA3 OMOD gate except for FP16 to integers; FP16 to FP32
widens SDWA and quiets NaNs only in IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:351-570 @ e74d2436 -/
def entry16Rdna3 (op : Op16) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Cfg16) := do
  let target := if op == .halfToFloat && inst &&& cvtSdwa != 0 then semLoose else semStrict
  let flags ← resolveAndValidate flags target
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let inst := if op == .halfToSigned || op == .halfToUnsigned then inst
    else rdna3OutputModifiers (GuestFp.ofFlags flags) inst
  let c : Cfg16 := if op == .halfToFloat
    then { allowSdwaWiden := true, quietNaN := flags &&& fpIeeeMode != 0 } else {}
  return (flags, inst, c)

/-- The `_gfx942` prologue: Compatibility resolves to strict (loose with SDWA for the
conversions to FP16), FP status unsupported, the RDNA3 OMOD gate, low-half results
zero-extended; FP16 to FP32 forwards to the unsuffixed entry.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:573-752 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:958-968 @ e74d2436 -/
def entry16Gfx942 (op : Op16) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Cfg16) := do
  if op == .halfToFloat then entry16Rdna3 op flags inst
  else
    let toInteger := op == .halfToSigned || op == .halfToUnsigned
    let target := if !toInteger && inst &&& cvtSdwa != 0 then semLoose else semStrict
    let flags ← resolveAndValidate flags target
    if reportsFpStatus flags then throw .unsupportedFpStatus
    return (flags, rdna3OutputModifiers (GuestFp.ofFlags flags) inst, { preserveHalf := false })

/-- The `_gfx950` prologue: FP32/FP16 conversions without DPP drop SDWA when no OMOD survives
the RDNA3 gate; then the `_gfx942` entry.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:755-823 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:972-992 @ e74d2436 -/
def entry16Gfx950 (op : Op16) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Cfg16) :=
  let inst :=
    if (op == .floatToHalf || op == .halfToFloat) && inst >>> 32 == 0 &&
        rdna3OutputModifiers (GuestFp.ofFlags flags) inst &&& aluOmodMask == 0 then
      inst &&& ~~~cvtSdwa
    else inst
  entry16Gfx942 op flags inst

/-- The prologue of a conversion16 entry point of target `t`; `_gfx1250` and `_gfx10` are
`loose_only` (with a status operand) before the `_gfx12` and `_gfx942` entries.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:826-955 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:996-1102 @ e74d2436 -/
def entry16 (t : Target) (op : Op16) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Cfg16) := do
  match t with
  | .gfx12 => entry16Gfx12 flags inst
  | .rdna3 => entry16Rdna3 op flags inst
  | .gfx942 => entry16Gfx942 op flags inst
  | .gfx950 => entry16Gfx950 op flags inst
  | .gfx1250 => entry16Gfx12 (← looseOnly flags true) inst
  | .gfx10 => entry16Gfx942 op (← looseOnly flags true) inst

/-- A conversion16 entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:135-1102 @ e74d2436 -/
def cvt16W32 (t : Target) (op : Op16) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let (flags, inst, c) ← entry16 t op flags inst
  convert16W32 op c flags inst exec d a

/-- A conversion16 entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion16.cpp:135-1102 @ e74d2436 -/
def cvt16W64 (t : Target) (op : Op16) (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Result 64 1) := do
  let (flags, inst, c) ← entry16 t op flags inst
  convert16W64 op c flags inst exec d a

/-! ## `conversion32.cpp` -/

/-- `convert<Op, true>` below DPP routing (every entry instantiates `AcceptExact`): validation
(CLAMP, and ABS/NEG for FP32 sources, OMOD except for NEAREST/FLOOR), FP status unsupported,
the EXEC-masked loop.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:22-78 @ e74d2436 -/
def convert32Core (op : Op32) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let toFloat := op == .signedToFloat || op == .unsignedToFloat
  let known : BitVec 64 := aluClamp ||| (if toFloat then 0 else aluAbsA ||| aluNegA) |||
    (if op == .nearest || op == .floor then 0 else aluOmodMask)
  validate flags (inst &&& ~~~known)
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return Result.unchanged #v[d]
  let g := GuestFp.ofFlags flags
  return ⟨#v[Vgpr.mapExec exec d fun i => convert32Lane op g inst a[i]], exec⟩

/-- `convert<Op, true>` on one Wave32 (DPP routes source A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:22-33 @ e74d2436 -/
def convert32W32 (op : Op32) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) :=
  Dpp.dispatch exec inst a fun inst exec a => convert32Core op flags inst exec d a

/-- `convert_wave64<Op, true>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:82-102 @ e74d2436 -/
def convert32W64 (op : Op32) (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e => convert32W32 op flags inst e (d.half h) (a.half h)

/-- The `_gfx12` prologue (also the unsuffixed NEAREST/FLOOR entries): Compatibility resolves
to strict; FP status unsupported for FP32 to I32/U32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:108-270 @ e74d2436 -/
def entry32Gfx12 (op : Op32) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if (op == .floatToSigned || op == .floatToUnsigned) && reportsFpStatus flags then
    throw .unsupportedFpStatus
  return (flags, inst)

/-- The unsuffixed prologue: I32/U32 to FP32 apply the RDNA3 OMOD gate, FP32 to I32/U32 reject
FP status, then the `_gfx12` entry; NEAREST/FLOOR are the `_gfx12`-style entries themselves.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:274-386 @ e74d2436 -/
def entry32Rdna3 (op : Op32) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64) := do
  match op with
  | .nearest | .floor => entry32Gfx12 op flags inst
  | .signedToFloat | .unsignedToFloat =>
    let flags ← resolveAndValidate flags semStrict
    entry32Gfx12 op flags (rdna3OutputModifiers (GuestFp.ofFlags flags) inst)
  | .floatToSigned | .floatToUnsigned =>
    let flags ← resolveAndValidate flags semStrict
    if reportsFpStatus flags then throw .unsupportedFpStatus
    entry32Gfx12 op flags inst

/-- The prologue of a conversion32 entry point of target `t`: `_gfx942` and `_gfx950` forward
to the unsuffixed entry; `_gfx1250` is `loose_only` (a status operand for FP32 to I32/U32)
before the `_gfx12` entry (NEAREST/FLOOR: the unsuffixed one); `_gfx10` is `loose_only` before
the unsuffixed entry.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:389-765 @ e74d2436 -/
def entry32 (t : Target) (op : Op32) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64) := do
  let status := op == .floatToSigned || op == .floatToUnsigned
  match t with
  | .gfx12 => entry32Gfx12 op flags inst
  | .rdna3 | .gfx942 | .gfx950 => entry32Rdna3 op flags inst
  | .gfx1250 =>
    let flags ← looseOnly flags status
    if op == .nearest || op == .floor then entry32Rdna3 op flags inst
    else entry32Gfx12 op flags inst
  | .gfx10 => entry32Rdna3 op (← looseOnly flags status) inst

/-- A conversion32 entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:108-765 @ e74d2436 -/
def cvt32W32 (t : Target) (op : Op32) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let (flags, inst) ← entry32 t op flags inst
  convert32W32 op flags inst exec d a

/-- A conversion32 entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion32.cpp:108-765 @ e74d2436 -/
def cvt32W64 (t : Target) (op : Op32) (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Result 64 1) := do
  let (flags, inst) ← entry32 t op flags inst
  convert32W64 op flags inst exec d a

/-! ## `conversion64.cpp` -/

/-- `convert<Op, true>` on one Wave32 (no DPP; `mode` is the 32-bit `uint32_t` parameter):
validation (DX10_CLAMP_OFF accepted; OMOD, CLAMP, and ABS/NEG for float sources), FP status
unsupported, the EXEC-masked loop writing one or two VGPRs.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:21-95 @ e74d2436 -/
def convert64W32 (op : Op64) (quietNaN : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) op.outRegs) (a : Vector (Vgpr 32) op.inRegs) :
    Except RjError (Result 32 op.outRegs) := do
  let mode := inst &&& 0xffffffff
  let fromInteger := op == .signedToDouble || op == .unsignedToDouble
  let known : BitVec 64 := aluOmodMask ||| aluClamp ||| (if fromInteger then 0 else aluNegA ||| aluAbsA)
  validate flags (mode &&& ~~~known)
    (fpDx10ClampOff ||| fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals |||
      fpFlushOutputDenormals)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return Result.unchanged d
  let g := GuestFp.ofFlags flags
  let vals : Vector (BitVec 64) 32 := Vector.ofFn fun i =>
    if exec[i.val] then convert64Lane op g mode quietNaN (regLane a 1 i ++ regLane a 0 i) else 0
  return ⟨Vector.ofFn fun k => Vgpr.mapExec exec d[k] fun i =>
    (vals[i] >>> (32 * k.val)).setWidth 32, exec⟩

/-- `convert_wave64<Op, true>`: the controls are not split (no DPP).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:99-128 @ e74d2436 -/
def convert64W64 (op : Op64) (quietNaN : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) op.outRegs) (a : Vector (Vgpr 64) op.inRegs) :
    Except RjError (Result 64 op.outRegs) :=
  wave64Plain exec d fun h e => convert64W32 op quietNaN flags inst e (halves d h) (halves a h)

/-- The `_gfx12` prologue: DX10_CLAMP_OFF ignored, Compatibility resolves to strict, FP status
unsupported (not for I32/U32 to FP64), controls above bit 31 invalid.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:134-362 @ e74d2436 -/
def entry64Gfx12 (op : Op64) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  let flags ← resolveAndValidate (flags &&& ~~~fpDx10ClampOff) semStrict
  if op != .signedToDouble && op != .unsignedToDouble && reportsFpStatus flags then
    throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  return (flags, inst, true)

/-- The unsuffixed prologue: I32/U32 to FP64 apply the RDNA3 OMOD gate and FP64 to I32/U32
reject FP status before the `_gfx12` entry; FP32/FP64 conversions reject FP status, apply the
OMOD gate and reject controls above bit 31, then run the template directly (DX10_CLAMP_OFF
kept; FP32 to FP64 quiets NaNs only in IEEE mode).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:366-565 @ e74d2436 -/
def entry64Rdna3 (op : Op64) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  let flags ← resolveAndValidate flags semStrict
  match op with
  | .signedToDouble | .unsignedToDouble =>
    entry64Gfx12 op flags (rdna3OutputModifiers (GuestFp.ofFlags flags) inst)
  | .doubleToSigned | .doubleToUnsigned =>
    if reportsFpStatus flags then throw .unsupportedFpStatus
    entry64Gfx12 op flags inst
  | .floatToDouble | .doubleToFloat =>
    if reportsFpStatus flags then throw .unsupportedFpStatus
    let inst := rdna3OutputModifiers (GuestFp.ofFlags flags) inst
    if inst >>> 32 != 0 then throw .invalidFlags
    return (flags, inst, op == .doubleToFloat || flags &&& fpIeeeMode != 0)

/-- The prologue of a conversion64 entry point of target `t`: `_gfx942` and `_gfx950` forward
to the unsuffixed entry; `_gfx1250` and `_gfx10` are `loose_only` (a status operand except for
I32/U32 to FP64) before the `_gfx12` and unsuffixed entries.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:569-944 @ e74d2436 -/
def entry64 (t : Target) (op : Op64) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  let status := op != .signedToDouble && op != .unsignedToDouble
  match t with
  | .gfx12 => entry64Gfx12 op flags inst
  | .rdna3 | .gfx942 | .gfx950 => entry64Rdna3 op flags inst
  | .gfx1250 => entry64Gfx12 op (← looseOnly flags status) inst
  | .gfx10 => entry64Rdna3 op (← looseOnly flags status) inst

/-- A conversion64 entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:134-944 @ e74d2436 -/
def cvt64W32 (t : Target) (op : Op64) (flags inst : BitVec 64) (exec : BitVec 32)
    (d : Vector (Vgpr 32) op.outRegs) (a : Vector (Vgpr 32) op.inRegs) :
    Except RjError (Result 32 op.outRegs) := do
  let (flags, inst, quiet) ← entry64 t op flags inst
  convert64W32 op quiet flags inst exec d a

/-- A conversion64 entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/conversion64.cpp:134-944 @ e74d2436 -/
def cvt64W64 (t : Target) (op : Op64) (flags inst : BitVec 64) (exec : BitVec 64)
    (d : Vector (Vgpr 64) op.outRegs) (a : Vector (Vgpr 64) op.inRegs) :
    Except RjError (Result 64 op.outRegs) := do
  let (flags, inst, quiet) ← entry64 t op flags inst
  convert64W64 op quiet flags inst exec d a

end RjArith.Amdgpu.Conversion
