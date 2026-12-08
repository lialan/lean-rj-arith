-- SPDX-License-Identifier: MIT
import RjArith.Core.Wave
import RjArith.Amdgpu.Policy

/-!
# Source and output modifiers

The ALU modifier helpers of `common/alu.h` (source ABS/NEG and input flushing, OMOD scaling in
its bitwise and host-float forms, CLAMP, the RDNA3 OMOD gate), the format-generic output
processing of `fp/float_output.h` (`floatOutput`, `selectionOutput`, `divisionScaleBits`), the
output-modifier model of `conversion/model/output_modifier.h`, SDWA output processing
(`with_sdwa_output`, `scale_sdwa_wave`, `sdwa_scale_f32`, `sdwa_finalize_f16`), and the packed FP16
controls of `common/packed_alu.h` (`packedHalfInstructionFlags`, `packedF16HasNaN`).

Order of modifiers: sources apply ABS, then NEG, then guest input flushing (keeping the sign);
results apply OMOD, then CLAMP. Modifier words follow upstream's convention: the modifiers of
operand `k` are shifted down to operand A's bit positions (`instruction_flags >> k`).
Host-float steps (`scaleOmod`, `aluOutput`, `aluOutputF16`, `scaleOmodF32`) use
`RjArith.Float.Host`.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:1-146 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:1-134 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:1-130 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:1-122 @ e74d2436
-/
namespace RjArith.Amdgpu
open RjArith.Float

/-! ## `common/alu.h` -/

/-- gfx11 disables OMOD under IEEE mode or when output denormals are preserved
(`rdna3_output_modifiers`).
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:18-23 @ e74d2436 -/
def rdna3OutputModifiers (g : GuestFp) (inst : BitVec 64) : BitVec 64 :=
  if !g.flushOut || g.ieee then inst &&& ~~~aluOmodMask else inst

/-- ABS, then NEG, then guest input flushing of FP32 bits (`alu_input_bits`). `modifiers` holds
the operand's modifiers at operand A's positions (`ALU_ABS_A`, `ALU_NEG_A`); `flushIn` is the
guest's `GuestFp.flushIn` (upstream passes `flags`, default none); flushing keeps the sign.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:25-38 @ e74d2436 -/
def aluInputBits (bits : BitVec 32) (modifiers : BitVec 64) (flushIn : Bool := false) : BitVec 32 :=
  let bits := if modifiers &&& aluAbsA != 0 then bits &&& 0x7fffffff else bits
  let bits := if modifiers &&& aluNegA != 0 then bits ^^^ 0x80000000 else bits
  if flushIn && bits &&& 0x7f800000 == 0 then bits &&& 0x80000000
  else bits

/-- Replace an FP32 subnormal by the zero of its sign (`flush_denorm_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:40-43 @ e74d2436 -/
def flushDenormF32 (x : BitVec 32) : BitVec 32 := aluInputBits x 0 (flushIn := true)

/-- Clamp FP32 bits to [0, 1]; a NaN becomes +0 unless `preserveNaN` (`clamp_f32_bits`).
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:50-57 @ e74d2436 -/
def clampF32Bits (bits : BitVec 32) (preserveNaN : Bool) : BitVec 32 :=
  let nan := bits &&& 0x7fffffff > 0x7f800000
  if nan && preserveNaN then bits
  else if bits &&& 0x80000000 != 0 || nan then 0
  else if bits > 0x3f800000 then 0x3f800000
  else bits

/-- The OMOD field (`(modifiers >> 6) & 3`): 0 none, 1 ×2, 2 ×4, 3 ×0.5. -/
def omodField (modifiers : BitVec 64) : Nat := ((modifiers >>> 6) &&& 3).toNat

/-- Host OMOD scaling of a `float` (`scale_omod`): `value * 2`, `* 4` or `* 0.5f`.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:59-73 @ e74d2436 -/
def scaleOmod (value : BitVec 32) (modifiers : BitVec 64) : BitVec 32 :=
  match omodField modifiers with
  | 1 => Host.mulF32 value 0x40000000
  | 2 => Host.mulF32 value 0x40800000
  | 3 => Host.mulF32 value 0x3f000000
  | _ => value

/-- Host OMOD, then CLAMP mapping NaNs to zero (`alu_output`).
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:75-81 @ e74d2436 -/
def aluOutput (value : BitVec 32) (modifiers : BitVec 64) : BitVec 32 :=
  let value := scaleOmod value modifiers
  if modifiers &&& aluClamp != 0 then clampF32Bits value false else value

/-- OMOD and CLAMP of an FP16 result held in FP32 (`alu_output_f16<AfterRounding>`): OMOD makes
a result below the FP16 minimum normal `+0`, and halving one below twice that minimum a signed
zero; `afterRounding` compares against the round-to-nearest-even thresholds.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:83-103 @ e74d2436 -/
def aluOutputF16 (afterRounding : Bool) (value : BitVec 32) (modifiers : BitVec 64) : BitVec 32 :=
  let value :=
    if modifiers &&& aluOmodHalf != 0 then
      let smallest : BitVec 32 := if afterRounding then 0x387ff000 else 0x38800000
      let twice : BitVec 32 := if afterRounding then 0x38fff000 else 0x39000000
      let mag := value &&& 0x7fffffff
      if mag < smallest then 0
      else if modifiers &&& aluOmodHalf == aluOmodHalf && mag < twice then value &&& 0x80000000
      else value
    else value
  aluOutput value modifiers

/-- Bitwise OMOD scaling of a rounded FP32 result (`scale_omod_f32_bits`): NaN and infinity
unchanged; zero and subnormal results become `+0`; halving the smallest normal binade gives a
signed zero; doubling past the range gives infinity or the largest finite value per the guest
rounding `rounding`.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:105-124 @ e74d2436 -/
def scaleOmodF32Bits (bits : BitVec 32) (omod : Nat) (rounding : RoundingMode) : BitVec 32 :=
  let mag := bits &&& 0x7fffffff
  if omod = 0 || mag ≥ 0x7f800000 then bits
  else
    let exponent := (mag >>> 23).toNat
    if exponent = 0 then 0
    else if omod = 3 then (if exponent = 1 then bits &&& 0x80000000 else bits - 0x800000)
    else if exponent + omod ≥ 255 then
      let neg := bits &&& 0x80000000 != 0
      (bits &&& 0x80000000) ||| (if rounding.overflowsToInf neg then 0x7f800000 else 0x7f7fffff)
    else bits + BitVec.ofNat 32 (omod * 2 ^ 23)

/-- Host OMOD of a rounded FP32 result (`scale_omod_f32`): with OMOD, zero and subnormal results
become `+0` and halving below twice the minimum normal gives a signed zero, then `scaleOmod`.
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:126-140 @ e74d2436 -/
def scaleOmodF32 (value : BitVec 32) (modifiers : BitVec 64) : BitVec 32 :=
  let omod := omodField modifiers
  let value :=
    if omod ≠ 0 then
      let mag := value &&& 0x7fffffff
      if mag < 0x00800000 then 0
      else if omod = 3 && mag < 0x01000000 then value &&& 0x80000000
      else value
    else value
  scaleOmod value modifiers

/-- `scaleOmodF32`, then CLAMP mapping NaNs to zero (`alu_output_f32`).
Upstream: emulation/rocjitsu/lib/arith/src/common/alu.h:142-146 @ e74d2436 -/
def aluOutputF32 (value : BitVec 32) (modifiers : BitVec 64) : BitVec 32 :=
  let value := scaleOmodF32 value modifiers
  if modifiers &&& aluClamp != 0 then clampF32Bits value false else value

/-! ## `fp/float_output.h` (IEEE formats of 16, 32 and 64 bits) -/

/-- The finite-overflow result magnitude of division and selection: infinity for nearest
rounding and rounding away from zero, the largest finite value otherwise
(`division_overflow`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:28-34 @ e74d2436 -/
def divisionOverflow (f : Format) (neg : Bool) (rounding : RoundingMode) : Nat :=
  f.expAllOnes * f.hidden - (if rounding.overflowsToInf neg then 0 else 1)

/-- Scale IEEE bits by `2^adjustment` with guest rounding and gradual underflow; zeros and
infinities are kept and NaNs quieted (`division_scale_bits`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:36-81 @ e74d2436 -/
def divisionScaleBits (f : Format) (raw : BitVec f.width) (adjustment : Int)
    (rounding : RoundingMode := .nearestEven) :
    BitVec f.width :=
  let neg := f.neg raw
  let sign := if neg then f.signMask else 0
  let mag := f.mag raw
  let inf := f.expAllOnes * f.hidden
  if mag ≥ inf then raw ||| BitVec.ofNat f.width (if mag > inf then f.quietMask else 0)
  else if mag = 0 then raw
  else
    let field := mag / f.hidden
    let frac := mag % f.hidden
    -- A subnormal is normalized: shifted until the hidden bit is set, its exponent lowered.
    let (sig, exp0) : Nat × Int :=
      if field ≠ 0 then (frac + f.hidden, field)
      else let k := f.manBits + 1 - bitLen frac; (frac <<< k, 1 - (k : Int))
    let exponent := exp0 + adjustment
    if exponent ≥ 2 * f.bias + 1 then BitVec.ofNat f.width (sign + divisionOverflow f neg rounding)
    else if exponent > 0 then BitVec.ofNat f.width (sign + exponent.toNat * f.hidden + sig % f.hidden)
    else
      let shift := (1 - exponent).toNat
      let away := rounding.awayFromZero neg
      if shift > f.manBits + 1 then BitVec.ofNat f.width (sign + if away then 1 else 0)
      else
        let unit := 2 ^ shift
        let rounded := sig / unit
        let rem := sig % unit
        let up := if rounding == .nearestEven then
            rem > unit / 2 || (rem = unit / 2 && rounded % 2 = 1)
          else away && rem ≠ 0
        BitVec.ofNat f.width (sign + rounded + if up then 1 else 0)

/-- OMOD and CLAMP of IEEE bits (`float_output`): with OMOD, a zero or subnormal becomes `+0`,
a result scaled below the normal range a signed zero, one scaled past it `overflow` (with its
sign); CLAMP makes negatives and NaNs `+0` and caps at 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:83-116 @ e74d2436 -/
def floatOutput (f : Format) (result : BitVec f.width) (inst : BitVec 64)
    (overflow : Nat := f.expAllOnes * f.hidden) : BitVec f.width :=
  let omod := omodField inst
  let inf := f.expAllOnes * f.hidden
  let r : Nat :=
    if omod ≠ 0 then
      let mag := f.mag result
      let sign := if f.neg result then f.signMask else 0
      let field := f.expField result
      if field = 0 then 0
      else if mag < inf then
        let exponent : Int := field + (if omod = 3 then -1 else (omod : Int))
        if exponent ≤ 0 then sign
        else if exponent ≥ 2 * f.bias + 1 then sign + overflow
        else sign + exponent.toNat * f.hidden + f.fracField result
      else result.toNat
    else result.toNat
  let one := f.bias * f.hidden
  let r :=
    if inst &&& aluClamp != 0 then
      (if r ≥ f.signMask || r > inf then 0 else if r > one then one else r)
    else r
  BitVec.ofNat f.width r

/-- Output modifiers of a selection result (`selection_output`): finite overflow follows the
guest rounding (and FP16_OVFL saturation for FP16); DX10_CLAMP_OFF keeps a NaN through CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:118-132 @ e74d2436 -/
def selectionOutput (f : Format) (bits : BitVec f.width) (inst : BitVec 64) (g : GuestFp) :
    BitVec f.width :=
  let infinity := g.rounding.overflowsToInf (f.neg bits) && !(f.width == 16 && g.fp16Ovfl)
  let inst := if g.dx10ClampOff && f.isNaN bits then inst &&& ~~~aluClamp else inst
  floatOutput f bits inst (f.expAllOnes * f.hidden - if infinity then 0 else 1)

/-! ## `conversion/model/output_modifier.h` -/

/-- Output-modifier settings fixed per instruction (`output_modifier::Policy`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:17-29 @ e74d2436 -/
structure OutputPolicy where
  /-- Effective OMOD: 0 none, 1 ×2, 2 ×4, 3 ×0.5. -/
  omod : Nat := 0
  clamp : Bool := false
  /-- Whether CLAMP turns a NaN into +0. -/
  clampNaNToZero : Bool := false
  /-- `MODE.FP_ROUND` of the result format. -/
  roundMode : RoundingMode := .nearestEven
  /-- Saturate FP16 overflow to the largest finite value. -/
  fp16Ovfl : Bool := false
  deriving DecidableEq, Repr

/-- Signed infinity or the largest finite value on overflow (`detail::overflow`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:39-48 @ e74d2436 -/
def OutputPolicy.overflow (p : OutputPolicy) (f : Format) (neg : Bool) : Nat :=
  let saturate := f.width == 16 && p.fp16Ovfl
  let toInf := p.roundMode.overflowsToInf neg
  (if neg then f.signMask else 0) +
    (if toInf && !saturate then f.expAllOnes * f.hidden else f.expAllOnes * f.hidden - 1)

/-- Stage 1, OMOD (`output_modifier::scale`): NaN and infinity unchanged, zero and subnormal
`+0`, halving the smallest normal binade a signed zero, overflow per `overflow`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:52-95 @ e74d2436 -/
def OutputPolicy.scale (p : OutputPolicy) (f : Format) (bits : BitVec f.width) : BitVec f.width :=
  if p.omod = 0 then bits
  else
    let field := f.expField bits
    if field = f.expAllOnes then bits
    else if field = 0 then 0
    else if p.omod = 3 then
      (if field = 1 then BitVec.ofNat f.width (if f.neg bits then f.signMask else 0)
       else bits - BitVec.ofNat f.width f.hidden)
    else if field ≥ f.expAllOnes - p.omod then BitVec.ofNat f.width (p.overflow f (f.neg bits))
    else bits + BitVec.ofNat f.width (p.omod * f.hidden)

/-- Stage 2, CLAMP to [+0, 1.0] (`output_modifier::clamp`): NaN to `+0` when `clampNaNToZero`,
else kept.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:97-122 @ e74d2436 -/
def OutputPolicy.clampBits (p : OutputPolicy) (f : Format) (bits : BitVec f.width) :
    BitVec f.width :=
  if !p.clamp then bits
  else if f.mag bits > f.expAllOnes * f.hidden then (if p.clampNaNToZero then 0 else bits)
  else if f.neg bits then 0
  else if f.mag bits > (f.expAllOnes / 2) * f.hidden then BitVec.ofNat f.width ((f.expAllOnes / 2) * f.hidden)
  else bits

/-- OMOD, then CLAMP (`output_modifier::apply`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/output_modifier.h:124-128 @ e74d2436 -/
def OutputPolicy.apply (p : OutputPolicy) (f : Format) (bits : BitVec f.width) : BitVec f.width :=
  p.clampBits f (p.scale f bits)

/-! ## SDWA output processing -/

/-- Which output pass an SDWA-capable entry uses (`SdwaOutput`).
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.h:14-15 @ e74d2436 -/
inductive SdwaOutput where
  | f16
  | f32Mode
  | f32Nearest
  deriving DecidableEq, Repr

/-- The output policy of an SDWA pass (`sdwa_output_policy`).
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:19-26 @ e74d2436 -/
def sdwaOutputPolicy (g : GuestFp) (mode : BitVec 64) (output : SdwaOutput := .f32Mode) :
    OutputPolicy where
  omod := omodField mode
  clamp := mode &&& aluClamp != 0
  clampNaNToZero := !g.dx10ClampOff
  roundMode := if output == .f32Nearest then .nearestEven else g.rounding
  fp16Ovfl := g.fp16Ovfl

/-- SDWA OMOD of FP32 bits with the old rounding, NaN and tiny-output rules (`sdwa_scale_f32`):
subnormal inputs are normalized and scaled; a scaled result below the normal range rounds (in the
policy's mode) to the smallest normal or becomes `+0`; NaNs are quieted; zeros become `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:28-60 @ e74d2436 -/
def sdwaScaleF32 (bits : BitVec 32) (p : OutputPolicy) : BitVec 32 :=
  if p.omod = 0 then bits
  else
    let sign := bits &&& 0x80000000
    let field := (bits >>> 23) &&& 0xff
    let fraction := bits &&& 0x7fffff
    let subnormal := field == 0
    -- A bias of 128 keeps even a normalized minimum subnormal's exponent positive.
    let shift : BitVec 32 := 24 - BitVec.ofNat 32 (bitLen (fraction ||| 1).toNat)
    let significand := if subnormal then fraction <<< shift else fraction ||| 0x800000
    let exponent : BitVec 32 := if subnormal then 129 - shift else field + 128
    let exponent := if p.omod = 3 then exponent - 1 else exponent + BitVec.ofNat 32 p.omod
    let normal := sign ||| ((exponent - 128) <<< 23) ||| (significand &&& 0x7fffff)
    let negative := sign != 0
    let overflow := BitVec.ofNat 32 (p.overflow .f32 negative)
    let tiny := exponent < 129
    let right : BitVec 32 := if tiny then 129 - exponent else 1
    let kept := significand >>> right
    let discarded := significand &&& (((1 : BitVec 32) <<< right) - 1)
    let halfway := (1 : BitVec 32) <<< (right - 1)
    let up := roundsUp p.roundMode negative kept.toNat discarded.toNat halfway.toNat
    let rounded := kept + (if up then 1 else 0)
    let underflow := if rounded == 0x800000 then sign ||| 0x800000 else 0
    let scaled := if exponent ≥ 383 then overflow else if tiny then underflow else normal
    let special := if fraction == 0 then bits else bits ||| 0x400000
    let zero := subnormal && fraction == 0
    if field == 0xff then special else if zero then 0 else scaled

/-- SDWA output of one word (`sdwa_scale_word`): F32 mode scaling then CLAMP, F32 nearest
`OutputPolicy.apply`, or F16 `apply` on the half that `ALU_HIGH_D` selects (the other half kept).
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:62-94 @ e74d2436 -/
def sdwaScaleWord (output : SdwaOutput) (bits : BitVec 32) (mode : BitVec 64) (p : OutputPolicy) :
    BitVec 32 :=
  match output with
  | .f32Nearest => p.apply .f32 bits
  | .f32Mode => p.clampBits .f32 (sdwaScaleF32 bits p)
  | .f16 =>
    let shift := if mode &&& aluHighD != 0 then 16 else 0
    let half : BitVec 16 := (bits >>> shift).setWidth 16
    let field := p.apply .f16 half
    (bits &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (field.setWidth 32 <<< shift)

/-- SDWA finalization of an already rounded FP16 result (`sdwa_finalize_f16`): an active OMOD
turns zeros and subnormals into `+0`; then CLAMP (`OutputPolicy.clampBits`).
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:94-104 @ e74d2436 -/
def sdwaFinalizeF16 (bits : BitVec 16) (p : OutputPolicy) : BitVec 16 :=
  let bits := if p.omod ≠ 0 && bits &&& 0x7c00 == 0 then 0 else bits
  p.clampBits .f16 bits

/-- `sdwa_finalize_packed_f16`: `sdwaFinalizeF16` on both halves of a packed result.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:115-120 @ e74d2436 -/
def sdwaFinalizePackedF16 (bits : BitVec 32) (p : OutputPolicy) : BitVec 32 :=
  sdwaFinalizeF16 ((bits >>> 16).setWidth 16) p ++ sdwaFinalizeF16 (bits.setWidth 16) p

/-- Scale and clamp the active lanes of a rounded result (`scale_sdwa_wave` at CPU level 0): the
RDNA3 OMOD gate (F32 nearest ignores the output-denormal gate), then `sdwaScaleWord` when OMOD or
CLAMP remains.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.cpp:54-80 @ e74d2436 -/
def scaleSdwaWave {n : Nat} (g : GuestFp) (exec : BitVec n) (mode : BitVec 64) (d : Vgpr n)
    (output : SdwaOutput) : Vgpr n :=
  let gate := if output == .f32Nearest then { g with flushOut := true } else g
  let mode := rdna3OutputModifiers gate (mode &&& 0xffffffff)
  if mode &&& (aluOmodMask ||| aluClamp) == 0 then d
  else
    let p := sdwaOutputPolicy g mode output
    Vgpr.mapExec exec d fun i => sdwaScaleWord output d[i] mode p

/-- Defer SDWA output modifiers until the core call succeeds (`with_sdwa_output`): without
`ALU_SDWA` run `evaluate mode`; with it, DPP bits are invalid, the core runs without SDWA, OMOD
and CLAMP, and a successful result with a nonempty EXEC gets `scaleSdwaWave` on its destination
(`mapD` applies a destination transformation to the core's result).
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_dispatch.h:60-78 @ e74d2436 -/
def withSdwaOutput {α : Type} {n : Nat} (output : SdwaOutput) (g : GuestFp) (exec : BitVec n)
    (mode : BitVec 64) (evaluate : BitVec 64 → Except RjError α)
    (mapD : (Vgpr n → Vgpr n) → α → α) : Except RjError α := do
  if mode &&& aluSdwa == 0 then evaluate mode
  else if mode >>> 32 != 0 then throw .invalidFlags
  else
    let r ← evaluate (mode &&& ~~~(aluSdwa ||| aluOmodMask ||| aluClamp))
    if exec != 0 then return mapD (fun d => scaleSdwaWave g exec mode d output) r
    else return r

/-! ## `common/packed_alu.h` -/

/-- The ALU modes of one packed result half (`packed_half_instruction_flags`): the NEG bits of
the half, the source-half selectors as `ALU_HIGH_A/B/C` (`OP_SEL` for the low half, inverted
`OP_SEL_HI` for the high half), and `PK_CLAMP` as `ALU_CLAMP`.
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:15-23 @ e74d2436 -/
def packedHalfInstructionFlags (mode : BitVec 64) (high : Bool) : BitVec 64 :=
  let selected := if high then ~~~(mode >>> 10) &&& 7 else (mode >>> 7) &&& 7
  let negation := (mode >>> (if high then 3 else 0)) &&& 7
  negation ||| (selected <<< 9) ||| (if mode &&& pkClamp != 0 then aluClamp else 0)

/-- Whether a selected FP16 source half of an active lane is a NaN (`packed_f16_has_nan`); the
`k`-th input is operand `k` (A, B, C).
Upstream: emulation/rocjitsu/lib/arith/src/common/packed_alu.h:25-44 @ e74d2436 -/
def packedF16HasNaN {n : Nat} (exec : BitVec n) (mode : BitVec 64) (inputs : List (Vgpr n)) :
    Bool :=
  (List.finRange n).any fun i => exec[i.val] && [false, true].any fun high =>
    let selected := packedHalfInstructionFlags mode high >>> 9
    (inputs.zip (List.range inputs.length)).any fun (v, k) =>
      let shift := if selected.getLsbD k then 16 else 0
      (v[i] >>> shift) &&& 0x7fff > 0x7c00

/-! ## Examples -/

theorem modifier_examples :
    aluInputBits 0x80000001 (aluAbsA ||| aluNegA) = 0x80000001 ∧
    aluInputBits 0x00000001 aluNegA (flushIn := true) = 0x80000000 ∧
    clampF32Bits 0x7fc00000 false = 0 ∧ clampF32Bits 0x7fc00000 true = 0x7fc00000 ∧
    clampF32Bits 0x40000000 false = 0x3f800000 ∧ clampF32Bits 0x80000001 false = 0 ∧
    scaleOmodF32Bits 0x00800000 3 .nearestEven = 0x00000000 ∧
    scaleOmodF32Bits 0x80800000 3 .nearestEven = 0x80000000 ∧
    scaleOmodF32Bits 0x7f000000 2 .nearestEven = 0x7f800000 ∧
    scaleOmodF32Bits 0x7f000000 2 .towardZero = 0x7f7fffff ∧
    scaleOmodF32Bits 0x80000001 1 .nearestEven = 0x00000000 ∧
    scaleOmodF32Bits 0x3f800000 2 .nearestEven = 0x40800000 ∧
    rdna3OutputModifiers (.ofFlags 0) 0xc0 = 0 ∧
    rdna3OutputModifiers (.ofFlags fpFlushOutputDenormals) 0xc0 = 0xc0 := by
  decide +kernel

theorem output_examples :
    floatOutput .f32 0x00800000 aluOmodHalf = 0x00000000 ∧
    floatOutput .f32 0x7f000000 aluOmod4 = 0x7f800000 ∧
    floatOutput .f16 0x3c00 aluOmod2 = 0x4000 ∧
    selectionOutput .f16 0x7800 aluOmod4 (.ofFlags fp16Ovfl) = 0x7bff ∧
    selectionOutput .f32 0x7fc00001 aluClamp (.ofFlags fpDx10ClampOff) = 0x7fc00001 ∧
    divisionScaleBits .f32 0x00000001 23 = 0x00800000 ∧
    divisionScaleBits .f32 0x00800000 (-1) = 0x00400000 ∧
    divisionScaleBits .f32 0x00c00000 (-24) = 0x00000001 ∧
    divisionScaleBits .f32 0x7f800001 5 = 0x7fc00001 := by
  decide +kernel

/-- SDWA FP32 OMOD: a subnormal doubled stays exact, halving the smallest normal rounds to it or
gives `+0`, NaNs are quieted, zeros become `+0`. -/
theorem sdwa_examples :
    sdwaScaleF32 0x00400000 { omod := 1 } = 0x00800000 ∧
    sdwaScaleF32 0x00800001 { omod := 3 } = 0x00000000 ∧
    sdwaScaleF32 0x00ffffff { omod := 3 } = 0x00800000 ∧
    sdwaScaleF32 0x80000000 { omod := 2 } = 0x00000000 ∧
    sdwaScaleF32 0x7f800001 { omod := 2 } = 0x7fc00001 ∧
    sdwaScaleF32 0x7f000000 { omod := 2, roundMode := .towardZero } = 0x7f7fffff ∧
    sdwaScaleF32 0x40000000 { omod := 3 } = 0x3f800000 := by
  decide +kernel

/-- Packed selectors: the default low half reads low halves, the default high half high halves;
PK_CLAMP becomes CLAMP. -/
theorem packedHalfInstructionFlags_examples :
    packedHalfInstructionFlags 0 false = 0 ∧
    packedHalfInstructionFlags 0 true = aluHighA ||| aluHighB ||| aluHighC ∧
    packedHalfInstructionFlags (pkClamp ||| pkNegHiB) true = 0xf02 ∧
    packedHalfInstructionFlags (pkNegHiA ||| pkClamp ||| pkHiBLow) true =
      aluNegA ||| aluHighA ||| aluHighC ||| aluClamp := by
  decide +kernel

end RjArith.Amdgpu
