-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.FmaFamily

/-!
# Division helpers: DIV_SCALE, DIV_FMAS and DIV_FIXUP

The integer models of `fp/div_scale_impl.h` (`division_scale`), `fp/div_fmas_impl.h`
(`division_round`, `division_fmas`) and `fp/div_fixup_impl.h` (`fixup_value` and its three
exception classifiers) for FP16, FP32 and FP64 (`f : Format`, encodings as `Nat`), and the
validation and dispatch of the entry points of `div_scale.cpp`, `div_fmas.cpp` and
`div_fixup.cpp`.

Operands of one (FP16, FP32) or two (FP64) VGPRs are `Vector (Vgpr n) r`: `divLane` reads lane
`i` as one integer (VGPR `k` holds bits `32k .. 32k + 31`) and `divWrite` stores the staged
results of the lanes of EXEC. Wave64 entries run the Wave32 kernels on each half.

The Loose DIV_FMAS path without guest rounding (`native_scaled`) calls other entry points: the
FP32 FMA entries (`fmaEntry`, this unit) and the FP64 FMA and FP32/FP64 LDEXP entries, whose
kernels belong to the FP64 and exponent units. `divNativeFma64` and `divNativeLdexp` model what
that path calls (`fp64<Fma, Rdna3, false, true>` and `ldexp<Fp64, Rdna3>` behind their entry
prologues, scalar path) and are to be replaced by those units' kernels.

Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale_impl.h:1-118 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas_impl.h:1-244 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup_impl.h:1-200 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.Div
open RjArith.Float

/-! ## Operands and IEEE encodings -/

/-- Lane `i` of an operand of `r` VGPRs as one integer: VGPR `k` holds bits `32k .. 32k + 31`
(`a[0][lane] | uint64_t(a[1][lane]) << 32` for FP64).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:63-68 @ e74d2436 -/
def divLane {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) : Nat :=
  Fin.foldl r (fun acc k => acc + v[k][i].toNat * 2 ^ (32 * k.val)) 0

/-- `divLane` joining the two words of an FP64 lane in `UInt64` (one allocation for a lane at
or above `2^63` instead of a big product and a big sum); compiled code uses it
(`divLane_csimp`). -/
def divLaneFast {n r : Nat} (v : Vector (Vgpr n) r) (i : Fin n) : Nat :=
  if h : r = 2 then
    ((v[0]'(by omega))[i].toNat.toUInt64 + (v[1]'(by omega))[i].toNat.toUInt64 * 4294967296).toNat
  else divLane v i

@[csimp] theorem divLane_csimp : @divLane = @divLaneFast := by
  funext n r v i
  unfold divLaneFast
  split
  · subst r
    have h0 := (v[0])[i].isLt
    have h1 := (v[1])[i].isLt
    simp only [divLane, Fin.foldl_succ, Fin.foldl_zero, Nat.toUInt64_eq, UInt64.toNat_add,
      UInt64.toNat_mul, UInt64.toNat_ofNat'] at *
    simp at *
    omega
  · rfl

/-- The staged stores of the division helpers: lane `i` of EXEC gets `value i` (VGPR `k` taking
bits `32k .. 32k + 31`), the other lanes keep `old`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:74-80 @ e74d2436 -/
def divWrite {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r) (value : Fin n → Nat) :
    Vector (Vgpr n) r :=
  Vector.ofFn fun k => Vgpr.mapExec exec old[k] fun i => BitVec.ofNat 32 (value i / 2 ^ (32 * k.val))

/-- Word `k < 2` of `v` from `v` as `UInt64` (no big `Nat` division for `v ≥ 2^63`). -/
theorem divWord_uint64 (v k : Nat) (hk : k < 2) :
    BitVec.ofNat 32 (v / 2 ^ (32 * k)) =
      BitVec.ofNat 32 ((v.toUInt64 >>> (32 * k).toUInt64).toUInt32.toNat) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_ofNat, UInt64.toNat_toUInt32, UInt64.toNat_shiftRight, Nat.toUInt64_eq,
    UInt64.toNat_ofNat', Nat.shiftRight_eq_div_pow]
  rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;> simp <;> omega

/-- `divWrite` evaluating `value` once per lane of EXEC (`divWrite` evaluates it once per VGPR),
FP64 words taken from the value as `UInt64`; compiled code uses it (`divWrite_csimp`). -/
def divWriteOnce {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r) (value : Fin n → Nat) :
    Vector (Vgpr n) r :=
  let vals : Vector Nat n := Vector.ofFn fun i => if exec[i.val] then value i else 0
  if r = 2 then
    let words : Vector UInt64 n := vals.map Nat.toUInt64
    Vector.ofFn fun k => Vgpr.mapExec exec old[k] fun i =>
      BitVec.ofNat 32 ((words[i] >>> (32 * k.val).toUInt64).toUInt32.toNat)
  else
    Vector.ofFn fun k => Vgpr.mapExec exec old[k] fun i =>
      BitVec.ofNat 32 (vals[i] / 2 ^ (32 * k.val))

/-- `divWrite` reads `value` only on the lanes of EXEC. -/
theorem divWrite_congr {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r)
    (v w : Fin n → Nat) (h : ∀ i : Fin n, exec[i.val] = true → v i = w i) :
    divWrite exec old v = divWrite exec old w := by
  unfold divWrite
  apply Vector.ext
  intro k hk
  simp only [Vector.getElem_ofFn]
  apply Vector.ext
  intro i hi
  simp only [Vgpr.mapExec, Vector.getElem_ofFn]
  by_cases he : exec[i] = true
  · simp only [he, ite_true, h ⟨i, hi⟩ he]
  · simp only [he]; rfl

@[csimp] theorem divWrite_csimp : @divWrite = @divWriteOnce := by
  funext n r exec old value
  rw [divWrite_congr exec old value (fun i =>
    (Vector.ofFn fun i : Fin n => if exec[i.val] then value i else 0)[i]) (fun i h => by simp [h])]
  unfold divWriteOnce
  split
  · next hr =>
    unfold divWrite
    apply Vector.ext
    intro k hk
    simp only [Vector.getElem_ofFn]
    congr 1
    funext i
    simp only [Fin.getElem_fin, Vector.getElem_map]
    rw [divWord_uint64 _ _ (by omega)]
  · rfl

/-- Lanes `32h .. 32h + 31` of every VGPR of a Wave64 operand (`d[reg] + half * 32`). -/
def divHalf {r : Nat} (v : Vector (Vgpr 64) r) (h : Nat) : Vector (Vgpr 32) r := v.map (·.half h)

/-- `divHalf` slicing each VGPR with `Vector.extract` (`Vgpr.half` builds it lane by lane through a
closure); compiled code uses it (`divHalf_csimp`). -/
def divHalfSlice {r : Nat} (v : Vector (Vgpr 64) r) (h : Nat) : Vector (Vgpr 32) r :=
  if hh : h < 2 then v.map fun a => (a.extract (32 * h) (32 * h + 32)).cast (by omega)
  else divHalf v h

@[csimp] theorem divHalf_csimp : @divHalf = @divHalfSlice := by
  funext r v h
  unfold divHalfSlice
  split
  · apply Vector.ext
    intro k hk
    apply Vector.ext
    intro i hi
    simp only [divHalf, Vector.getElem_map, Vgpr.half, Vgpr.lane, Vector.getElem_ofFn,
      Vector.getElem_cast, Vector.getElem_extract]
    simp [show 32 * h + i < 64 by omega]
  · rfl

/-- A Wave64 operand from its two Wave32 halves. -/
def divOfHalves {r : Nat} (lo hi : Vector (Vgpr 32) r) : Vector (Vgpr 64) r :=
  Vector.ofFn fun k => Vgpr.ofHalves lo[k] hi[k]

/-- The encoding of `+∞` (`IeeeFormat::infinity`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/float_output.h:19-26 @ e74d2436 -/
def ieeeInf (f : Format) : Nat := f.expAllOnes * f.hidden

/-- The magnitude bits of an encoding (`x & (sign - 1)`). -/
def ieeeMag (f : Format) (x : Nat) : Nat := x % f.signMask

/-- The sign bit of an encoding. -/
def ieeeNeg (f : Format) (x : Nat) : Bool := x ≥ f.signMask

/-- The sign bit for sign `neg`. -/
def ieeeSign (f : Format) (neg : Bool) : Nat := if neg then f.signMask else 0

/-- The biased exponent field of an encoding. -/
def ieeeExp (f : Format) (x : Nat) : Nat := ieeeMag f x / f.hidden

/-- Source modifiers: ABS clears the sign, then NEG flips it. -/
def ieeeSource (f : Format) (x : Nat) (abs neg : Bool) : Nat :=
  let x := if abs then ieeeMag f x else x
  if neg then (if ieeeNeg f x then x - f.signMask else x + f.signMask) else x

/-- Source `k` (0 = A, 1 = B, 2 = C) with the ABS and NEG bits of `mode` for that source
(`mode & (RJ_ARITH_ALU_ABS_A << k)`, then `mode & (RJ_ARITH_ALU_NEG_A << k)`). -/
def divSource (f : Format) (mode : BitVec 64) (k : Nat) (x : Nat) : Nat :=
  ieeeSource f x (mode &&& (aluAbsA <<< k) != 0) (mode &&& (aluNegA <<< k) != 0)

/-- `x &&& (2^j <<< k)` is nonzero exactly when bit `j + k` of `x` is set. -/
theorem and_twoPow_shiftLeft_ne_zero {w : Nat} (x : BitVec w) (j k : Nat) :
    (x &&& (BitVec.twoPow w j <<< k) != 0) = x.getLsbD (j + k) := by
  rw [BitVec.twoPow, ← BitVec.shiftLeft_add, ← BitVec.twoPow, BitVec.and_twoPow]
  cases h : x.getLsbD (j + k)
  · simp
  · have hlt := BitVec.lt_of_getLsbD h
    have hne : BitVec.twoPow w (j + k) ≠ 0#w := by
      intro he
      have := congrArg (fun y => y.getLsbD (j + k)) he
      simp [hlt] at this
    simpa using hne

/-- `divSource` reading the ABS and NEG bits of source `k` without shifting a mask (a `Nat`
shift allocates); compiled code uses it (`divSource_csimp`). -/
def divSourceBits (f : Format) (mode : BitVec 64) (k : Nat) (x : Nat) : Nat :=
  ieeeSource f x (mode.getLsbD (3 + k)) (mode.getLsbD (0 + k))

@[csimp] theorem divSource_csimp : @divSource = @divSourceBits := by
  funext f mode k x
  have ha : aluAbsA = BitVec.twoPow 64 3 := by decide
  have hn : aluNegA = BitVec.twoPow 64 0 := by decide
  rw [divSource, divSourceBits, ha, hn, and_twoPow_shiftLeft_ne_zero,
    and_twoPow_shiftLeft_ne_zero]

/-- A zero or subnormal becomes the zero of its sign (`if (!(x & infinity)) x &= sign`). -/
def ieeeFlush (f : Format) (x : Nat) : Nat :=
  if ieeeExp f x == 0 then ieeeSign f (ieeeNeg f x) else x

/-- `float_output` on an encoding held as `Nat`. -/
def floatOutputNat (f : Format) (x : Nat) (inst : BitVec 64) (overflow : Nat) : Nat :=
  (floatOutput f (BitVec.ofNat f.width x) inst overflow).toNat

/-! ## DIV_SCALE -/

/-- `division_scale<Width>` (FP32 or FP64): NEG modifiers, guest input flushing, then the scale
decision from the exponent gap of numerator C and denominator B (thresholds 96/768, scales
64/128; `post_scale` is the lane's condition bit); a zero B or C gives the default NaN, a NaN A
is kept unquieted when `quietNaN` is clear, otherwise A is scaled with gradual underflow; on RDNA
(`rdnaScaleDown`) a scale-down below the denormal window overflows and inside it flushes or
truncates (FP32, or FP64 with OMOD); then output flushing, DX10_CLAMP_OFF and `float_output`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale_impl.h:26-116 @ e74d2436 -/
def divisionScale (f : Format) (a b c : Nat) (mode : BitVec 64) (quietNaN : Bool)
    (g : GuestFp) (rdnaScaleDown : Bool) : Nat × Bool :=
  let narrow := f.width == 32
  let threshold : Int := if narrow then 96 else 768
  let scale : Int := if narrow then 64 else 128
  let a := ieeeSource f a false (mode &&& aluNegA != 0)
  let b := ieeeSource f b false (mode &&& aluNegB != 0)
  let c := ieeeSource f c false (mode &&& aluNegC != 0)
  let a := if g.flushIn then ieeeFlush f a else a
  let b := if g.flushIn then ieeeFlush f b else b
  let c := if g.flushIn then ieeeFlush f c else c
  let inf := ieeeInf f
  let bm := ieeeMag f b
  let cm := ieeeMag f c
  let de : Int := ieeeExp f b
  let ne : Int := ieeeExp f c
  let delta := ne - de
  let isDenominator := a == b
  let (adjustment, postScale) : Int × Bool :=
    if delta ≥ threshold then (if isDenominator then scale else 0, true)
    else if de == 0 then (scale, false)
    else if de ≥ 2 * (f.bias : Int) - 1 then
      let post := decide (delta ≤ -threshold)
      (if post && !isDenominator then 0 else -scale, post)
    else if delta ≤ -threshold then (if isDenominator then 0 else scale, true)
    else if ne ≤ (f.manBits : Int) + 1 then (scale, false)
    else (0, false)
  let rounding := g.rounding
  let am := ieeeMag f a
  let aNeg := ieeeNeg f a
  let scaled (rm : RoundingMode) : Nat :=
    (divisionScaleBits f (BitVec.ofNat f.width a) adjustment rm).toNat
  let value : Nat :=
    if bm == 0 || cm == 0 then f.signMask + inf + f.quietMask
    else if !quietNaN && am > inf then a
    else if rdnaScaleDown && adjustment < 0 && am != 0 && am < inf then
      let field : Int := ieeeExp f a
      let exponent0 : Int :=
        if field != 0 then field else 1 - ((f.manBits : Int) + 1 - (bitLen am : Int))
      let exponent := exponent0 + adjustment
      if exponent < (if narrow then 0 else -11) then
        ieeeSign f aNeg + divisionOverflow f aNeg rounding
      else if exponent ≤ 0 then
        if g.flushOut then ieeeSign f aNeg
        else if narrow || mode &&& aluOmodMask != 0 then scaled .towardZero
        else scaled rounding
      else scaled rounding
    else scaled rounding
  let value := if g.flushOut then ieeeFlush f value else value
  let mode := if g.dx10ClampOff && ieeeMag f value > inf then mode &&& ~~~aluClamp else mode
  (floatOutputNat f value mode (divisionOverflow f (ieeeNeg f value) rounding), postScale)

/-- `run<Width, Rdna3, Cdna>`'s controls: gfx11 (`rdna3`) drops OMOD unless outputs are flushed
with IEEE clear; NEG A–C, OMOD and CLAMP with the rounding, denormal and IEEE controls
(DX10_CLAMP_OFF on gfx11) are accepted. Returns the effective modifiers (low 32 bits).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:19-40 @ e74d2436 -/
def divScaleControls (rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (inst : BitVec 64) :
    Except RjError (BitVec 64) := do
  let mode := inst &&& 0xffffffff
  let mode := if rdna3 && (!g.flushOut || g.ieee) then mode &&& ~~~aluOmodMask else mode
  validate flags (mode &&& ~~~(aluNegA ||| aluNegB ||| aluNegC ||| aluOmodMask ||| aluClamp))
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
      (if rdna3 then fpDx10ClampOff else 0))
  return mode

/-- `run<Width, Rdna3, Cdna>` (Wave32): the controls, then for a non-empty EXEC
`divisionScale` on every lane (NaN A unquieted on gfx11, RDNA scale-down unless CDNA); returns
the written D and the condition mask restricted to EXEC (zero for an empty EXEC).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:17-83 @ e74d2436 -/
def divScaleRun {r : Nat} (f : Format) (rdna3 cdna : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let mode ← divScaleControls rdna3 flags g inst
  if exec == 0 then return (d, 0)
  let lane (i : Fin 32) : Nat × Bool :=
    divisionScale f (divLane a i) (divLane b i) (divLane c i) mode (!rdna3) g (!cdna)
  return (divWrite exec d fun i => (lane i).1, laneMask (fun i => (lane i).2) &&& exec)

/-- `divScaleRun` computing `divisionScale` once per lane (`divScaleRun` evaluates it for the
value and again for the condition mask); compiled code uses it (`divScaleRun_csimp`). -/
def divScaleRunOnce {r : Nat} (f : Format) (rdna3 cdna : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let mode ← divScaleControls rdna3 flags g inst
  if exec == 0 then return (d, 0)
  let lanes : Vector (Nat × Bool) 32 := Vector.ofFn fun i =>
    divisionScale f (divLane a i) (divLane b i) (divLane c i) mode (!rdna3) g (!cdna)
  return (divWrite exec d fun i => lanes[i].1, laneMask (fun i => lanes[i].2) &&& exec)

@[csimp] theorem divScaleRun_csimp : @divScaleRun = @divScaleRunOnce := by
  funext r f rdna3 cdna flags g exec inst d a b c
  simp only [divScaleRun, divScaleRunOnce, Fin.getElem_fin, Vector.getElem_ofFn]

/-- `run_wave64<Width, Rdna3, Cdna>`: the controls (an EXEC-0 run), then each half; the
condition mask is the two halves' masks (zero for an empty EXEC).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:85-119 @ e74d2436 -/
def divScaleWave64 {r : Nat} (f : Format) (rdna3 cdna : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) :
    Except RjError (Vector (Vgpr 64) r × BitVec 64) := do
  let _ ← divScaleControls rdna3 flags g inst
  if exec == 0 then return (d, 0)
  let (lo, cl) ← divScaleRun f rdna3 cdna flags g (execHalf exec 0) inst (divHalf d 0)
    (divHalf a 0) (divHalf b 0) (divHalf c 0)
  let (hi, ch) ← divScaleRun f rdna3 cdna flags g (execHalf exec 1) inst (divHalf d 1)
    (divHalf a 1) (divHalf b 1) (divHalf c 1)
  return (divOfHalves lo hi, ch ++ cl)

/-- The gfx11 (`rdna3`) and gfx12 DIV_SCALE entries (Wave32): resolve Compatibility to strict,
reject reserved semantics and DPP, then `run<Width, rdna3>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:152-182 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:216-259 @ e74d2436 -/
def divScaleEntry {r : Nat} (f : Format) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  divScaleRun f rdna3 false flags (GuestFp.ofFlags flags) exec inst d a b c

/-- The gfx11 and gfx12 DIV_SCALE entries, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:184-214 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:231-273 @ e74d2436 -/
def divScaleEntryWave64 {r : Nat} (f : Format) (rdna3 : Bool) (flags exec inst : BitVec 64)
    (d a b c : Vector (Vgpr 64) r) : Except RjError (Vector (Vgpr 64) r × BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  divScaleWave64 f rdna3 false flags (GuestFp.ofFlags flags) exec inst d a b c

/-- `run_cdna`'s prologue: resolve Compatibility to loose, validate (all 64 control bits) with
DX10_CLAMP_OFF accepted, reject strict modes, then drop OMOD, CLAMP and DX10_CLAMP_OFF. Returns
the flags and modifiers of the CDNA run (`run<Width, false, true>`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:121-146 @ e74d2436 -/
def divScaleCdna (flags inst : BitVec 64) : Except RjError (BitVec 64 × BitVec 64) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (inst &&& ~~~(aluNegA ||| aluNegB ||| aluNegC ||| aluOmodMask ||| aluClamp))
    (fpRoundMask ||| fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode |||
      fpDx10ClampOff)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  return (flags &&& ~~~fpDx10ClampOff, inst &&& ~~~(aluOmodMask ||| aluClamp))

/-- `run_gfx950`'s prologue: resolve Compatibility to strict, reject reserved semantics and DPP,
validate as gfx11 with EXEC 0, reject OMOD or CLAMP in the strict modes 2 and 3, then drop them.
Returns the flags and modifiers of the run (`run<Width, true, false>`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:306-339 @ e74d2436 -/
def divScaleGfx950 (flags : BitVec 64) (g : GuestFp) (inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64) := do
  let semantics := flags &&& semanticsMask
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  let _ ← divScaleControls true flags g inst
  if inst &&& (aluOmodMask ||| aluClamp) != 0 &&
      (semantics == semStrict || semantics == semStrictWithFpStatus) then
    throw .unsupportedSemantics
  return (flags, inst &&& ~~~(aluOmodMask ||| aluClamp))

/-! ## DIV_FMAS -/

/-- `division_shift_jam`: shift a 128-bit value right, ORing a sticky one for discarded nonzero
bits.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas_impl.h:49-58 @ e74d2436 -/
def divShiftJam (v : Nat) (distance : Int) : Nat :=
  if distance ≤ 0 then v
  else if distance ≥ 128 then (if v == 0 then 0 else 1)
  else
    let k := distance.toNat
    (v / 2 ^ k) ||| (if v % 2 ^ k == 0 then 0 else 1)

/-- `division_round<Width>`: round `sig * 2^exponent` with the guest rounding (`div_round`):
overflow to `divisionOverflow`; with OMOD round at normal precision without gradual underflow and
flush a tiny result to `+0`; with `flushOutput` a result below the normal range is a signed zero
unless it reaches the smallest normal at normal precision. Also returns the causes (inexact,
underflow judged after rounding at normal precision, overflow; OMOD suppresses inexact).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas_impl.h:22-47 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas_impl.h:60-150 @ e74d2436 -/
def divisionRound (f : Format) (sig : Nat) (exponent : Int) (neg omod : Bool)
    (rounding : RoundingMode) (flushOutput : Bool) : Nat × BitVec 32 :=
  let sign := ieeeSign f neg
  let overflow := sign + divisionOverflow f neg rounding
  let overflowCauses := exceptionOverflow ||| (if omod then 0 else exceptionInexact)
  if sig == 0 then (sign, 0) else
  let highest : Int := (sig.log2 : Nat)
  if highest + exponent > f.bias then (overflow, overflowCauses) else
  let normalShift : Int := highest - f.manBits
  let subnormalShift : Int := 1 - (f.bias : Int) - f.manBits - exponent
  let shift := if omod || normalShift > subnormalShift then normalShift else subnormalShift
  let (kept, guard, sticky) : Nat × Bool × Bool :=
    if shift ≤ 0 then (sig * 2 ^ (-shift).toNat, false, false)
    else
      let s := shift.toNat
      (if s ≥ 128 then 0 else sig / 2 ^ s,
        s ≤ 128 && (sig / 2 ^ (s - 1)) % 2 == 1,
        if s > 128 then sig != 0 else s > 1 && sig % 2 ^ (s - 1) != 0)
  let causes : BitVec 32 :=
    if !omod && (guard || sticky) then
      let tiny := decide (highest + exponent < 1 - (f.bias : Int))
      let tiny :=
        if highest + exponent == -(f.bias : Int) && normalShift > 0 then
          let leading := 2 ^ highest.toNat
          let midpoint := leading + (leading - 2 ^ (normalShift.toNat - 1))
          if midpoint ≤ sig then false else tiny
        else tiny
      exceptionInexact ||| (if tiny then exceptionUnderflow else 0)
    else 0
  let away := rounding.awayFromZero neg
  let reachesNormal : Bool :=
    if highest + exponent == -(f.bias : Int) && normalShift > 0 then
      let ns := normalShift.toNat
      let normalGuard := (sig / 2 ^ (ns - 1)) % 2 == 1
      let normalSticky := ns > 1 && sig % 2 ^ (ns - 1) != 0
      sig / 2 ^ ns == 2 ^ (f.manBits + 1) - 1 &&
        (if rounding == .nearestEven then normalGuard else (normalGuard || normalSticky) && away)
    else false
  if flushOutput && shift > normalShift && !reachesNormal then (sign, causes) else
  let up := (rounding == .nearestEven && guard && (sticky || kept % 2 == 1)) ||
    ((guard || sticky) && away)
  let kept := if up then kept + 1 else kept
  let resultExponent := exponent + shift + f.manBits
  let (kept, resultExponent) : Nat × Int :=
    if kept ≥ 2 ^ (f.manBits + 1) then (kept / 2, resultExponent + 1) else (kept, resultExponent)
  if resultExponent > f.bias then (overflow, causes ||| overflowCauses)
  else if omod && resultExponent < 1 - (f.bias : Int) then (0, causes)
  else if kept < f.hidden then (sign + kept, causes)
  else (sign + (resultExponent + f.bias).toNat * f.hidden + kept % f.hidden, causes)

/-- `division_fmas<Width>`: `(A * B + C) * 2^adjustment` with one guest rounding
(`divisionRound`), the adjustment ±64/±128 when `postScale` (its sign from C's exponent against
the bias); ABS/NEG sources; NaN and infinity cases in upstream's order (NaN A, NaN B, invalid,
NaN C, infinite product, infinite C), propagated NaNs quieted when `quietNaN`; CDNA
(`gradualBeforeOmod`) rounds gradually and ignores OMOD and output flushing in the rounding.
Then OMOD overflow cause, DX10_CLAMP_OFF and `float_output`. The causes are returned unless
CLAMP is set.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas_impl.h:152-242 @ e74d2436 -/
def divisionFmas (f : Format) (a b c : Nat) (postScale : Bool) (mode : BitVec 64)
    (rounding : RoundingMode) (dx10ClampOff quietNaN flushOutput gradualBeforeOmod : Bool) :
    Nat × BitVec 32 :=
  let inf := ieeeInf f
  let q := if quietNaN then f.quietMask else 0
  let a := divSource f mode 0 a
  let b := divSource f mode 1 b
  let c := divSource f mode 2 c
  let am := ieeeMag f a
  let bm := ieeeMag f b
  let cm := ieeeMag f c
  let pn := ieeeNeg f a != ieeeNeg f b
  let cn := ieeeNeg f c
  let (result, causes) : Nat × BitVec 32 :=
    if am > inf then (a ||| q, 0)
    else if bm > inf then (b ||| q, 0)
    else if (am == inf && bm == 0) || (bm == inf && am == 0) ||
        ((am == inf || bm == inf) && cm == inf && pn != cn) then
      (f.signMask + inf + f.quietMask, 0)
    else if cm > inf then (c ||| q, 0)
    else if am == inf || bm == inf then (ieeeSign f pn + inf, 0)
    else if cm == inf then (c, 0)
    else
      let ae := am / f.hidden
      let be := bm / f.hidden
      let ce := cm / f.hidden
      let significand (m e : Nat) : Nat := m % f.hidden + (if e != 0 then f.hidden else 0)
      let product := significand am ae * significand bm be
      let addend := significand cm ce
      let pe : Int := ((if ae != 0 then ae else 1 : Nat) : Int) + ((if be != 0 then be else 1 : Nat) : Int) -
        2 * ((f.bias + f.manBits : Nat) : Int)
      let se : Int := ((if ce != 0 then ce else 1 : Nat) : Int) - f.bias - f.manBits
      let adjustment : Int :=
        if postScale then (if ce > f.bias then 1 else -1) * (if f.width == 32 then 64 else 128)
        else 0
      let omod := mode &&& aluOmodMask != 0 && !gradualBeforeOmod
      let flush := flushOutput && !gradualBeforeOmod
      if product == 0 && addend == 0 then
        (if (if pn == cn then pn else rounding == .towardNeg) then f.signMask else 0, 0)
      else if product == 0 then divisionRound f addend (se + adjustment) cn omod rounding flush
      else if addend == 0 then divisionRound f product (pe + adjustment) pn omod rounding flush
      else
        let pt := product.log2
        let ct := addend.log2
        let exponent := max (pe + pt) (se + ct)
        let p := divShiftJam (product * 2 ^ (126 - pt)) (exponent - pe - pt)
        let s := divShiftJam (addend * 2 ^ (126 - ct)) (exponent - se - ct)
        let negative :=
          if pn == cn then pn else if p > s then pn else if s > p then cn
          else rounding == .towardNeg
        let sum := if pn == cn then p + s else if p > s then p - s else s - p
        divisionRound f sum (exponent - 126 + adjustment) negative omod rounding flush
  let omod := omodField mode
  let mag := ieeeMag f result
  let causes :=
    if (omod == 1 || omod == 2) && mag < inf && mag / f.hidden + omod ≥ 2 * f.bias + 1 then
      causes ||| exceptionOverflow
    else causes
  let causes := if mode &&& aluClamp != 0 then 0 else causes
  let outMode := if dx10ClampOff && mag > inf then mode &&& ~~~aluClamp else mode
  (floatOutputNat f result outMode (divisionOverflow f (ieeeNeg f result) rounding), causes)

/-- `scalar<Width>`: `divisionFmas` on every lane (condition bit `i` scales lane `i`), output
flushing of every staged result, stores to the lanes of EXEC; the causes of the EXEC lanes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:18-52 @ e74d2436 -/
def divFmasScalar {r : Nat} (f : Format) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) (flushOutput : Bool)
    (rounding : RoundingMode) (dx10ClampOff quietNaN gradualBeforeOmod : Bool) :
    Vector (Vgpr 32) r × BitVec 32 :=
  let lane (i : Fin 32) : Nat × BitVec 32 :=
    divisionFmas f (divLane a i) (divLane b i) (divLane c i) (condition.getLsbD i.val) mode
      rounding dx10ClampOff quietNaN flushOutput gradualBeforeOmod
  let value (i : Fin 32) : Nat :=
    let v := (lane i).1
    if flushOutput then ieeeFlush f v else v
  let causes := Fin.foldl 32 (fun acc i => if exec.getLsbD i.val then acc ||| (lane i).2 else acc) 0
  (divWrite exec d value, causes)

/-- `divFmasScalar` computing `divisionFmas` once per lane of EXEC (`divFmasScalar` evaluates
it for the value and again for the causes); compiled code uses it (`divFmasScalar_csimp`). -/
def divFmasScalarOnce {r : Nat} (f : Format) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) (flushOutput : Bool)
    (rounding : RoundingMode) (dx10ClampOff quietNaN gradualBeforeOmod : Bool) :
    Vector (Vgpr 32) r × BitVec 32 :=
  let lanes : Vector (Nat × BitVec 32) 32 := Vector.ofFn fun i =>
    if exec.getLsbD i.val then
      divisionFmas f (divLane a i) (divLane b i) (divLane c i) (condition.getLsbD i.val) mode
        rounding dx10ClampOff quietNaN flushOutput gradualBeforeOmod
    else (0, 0)
  let value (i : Fin 32) : Nat :=
    let v := lanes[i].1
    if flushOutput then ieeeFlush f v else v
  let causes :=
    Fin.foldl 32 (fun acc i => if exec.getLsbD i.val then acc ||| lanes[i].2 else acc) 0
  (divWrite exec d value, causes)

/-- Reading per-lane results from a table that agrees with them on the lanes of EXEC changes
neither the writes nor the folded causes. -/
theorem divScalar_tabulate {r : Nat} (exec : BitVec 32) (d : Vector (Vgpr 32) r)
    (lane : Fin 32 → Nat × BitVec 32) (value : Nat → Nat) (lanes : Vector (Nat × BitVec 32) 32)
    (hl : ∀ i : Fin 32, exec.getLsbD i.val = true → lanes[i] = lane i) :
    (divWrite exec d (fun i => value (lane i).1),
      Fin.foldl 32 (fun acc i => if exec.getLsbD i.val then acc ||| (lane i).2 else acc) 0) =
    (divWrite exec d (fun i => value lanes[i].1),
      Fin.foldl 32 (fun acc i => if exec.getLsbD i.val then acc ||| lanes[i].2 else acc) 0) := by
  have hw : divWrite exec d (fun i => value (lane i).1) =
      divWrite exec d (fun i => value lanes[i].1) :=
    divWrite_congr exec d _ _ fun i h => by
      rw [hl i (by simpa [BitVec.getLsbD_eq_getElem] using h)]
  have hc : (fun acc (i : Fin 32) => if exec.getLsbD i.val then acc ||| (lane i).2 else acc) =
      (fun acc (i : Fin 32) => if exec.getLsbD i.val then acc ||| lanes[i].2 else acc) := by
    funext acc i
    cases h : exec.getLsbD i.val
    · simp
    · simp [hl i h]
  rw [hw, hc]

@[csimp] theorem divFmasScalar_csimp : @divFmasScalar = @divFmasScalarOnce := by
  funext r f exec mode d a b c condition flushOutput rounding dx10ClampOff quietNaN
    gradualBeforeOmod
  exact divScalar_tabulate exec d (fun i => divisionFmas f (divLane a i) (divLane b i)
    (divLane c i) (condition.getLsbD i.val) mode rounding dx10ClampOff quietNaN flushOutput
    gradualBeforeOmod) (fun v => if flushOutput then ieeeFlush f v else v) _
    (fun i h => by simp [h])

/-! ### The Loose path: FP64 FMA and LDEXP entries -/

/-- `fp64_nan_priority<true>`: the first NaN of X and Y (quieted when `quietSnan`), the default
NaN for `0 × ∞`, then a NaN Z, then the default NaN for any other NaN result.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:50-79 @ e74d2436 -/
def divFma64NaN (value x y z : Nat) (quietSnan : Bool) : Nat :=
  let f := Format.f64
  let inf := ieeeInf f
  let q := if quietSnan then f.quietMask else 0
  let xm := ieeeMag f x
  let ym := ieeeMag f y
  if xm > inf then x ||| q
  else if ym > inf then y ||| q
  else if (xm == 0 && ym == inf) || (xm == inf && ym == 0) then f.signMask + inf + f.quietMask
  else if ieeeMag f z > inf then z ||| q
  else if ieeeMag f value > inf then f.signMask + inf + f.quietMask
  else value

/-- The FP64 FMA entry's host call (`fp64<Fma>` loose and round-to-nearest paths): binary-observed
(G4), pinned e74d2436. The source writes `__builtin_fma(x, y, z)`; the binary calls `fma(B, A, C)`
(`oracle/fma_argorder` re-checks it on a re-pin).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:214-216 @ e74d2436 -/
def divFma64HostFma (x y z : Nat) : Nat :=
  let f := Format.f64
  (Host.fma f (BitVec.ofNat f.width y) (BitVec.ofNat f.width x) (BitVec.ofNat f.width z)).toNat

/-- `fma_flush_tiny_f64`: a rounded `X * Y + Z` equal to the smallest normal becomes the zero of
its sign when the exact sum is zero or, rounded to 53 bits with an unbounded exponent, below the
smallest normal (`fma_tiny_f64`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:155-178 @ e74d2436 -/
def divFma64FlushTiny (result x y z : Nat) (rounding : RoundingMode) : Nat :=
  let f := Format.f64
  if ieeeMag f result == f.hidden then
    let sum := Exact.fma rounding (f.finiteValue (BitVec.ofNat f.width x))
      (f.finiteValue (BitVec.ofNat f.width y)) (f.finiteValue (BitVec.ofNat f.width z))
    if sum.sig == 0 || (Exact.roundPrec rounding 53 sum).1.cmpAbs f.minNormal == .lt then
      ieeeSign f (ieeeNeg f result)
    else result
  else result

/-- One lane of `fp64<Fma, Rdna3, false, true>` (scalar path): ABS/NEG sources, guest input
flushing, host `fma` (`divFma64HostFma`; a directed guest rounding of finite sources rounds the
exact sum once, `fma_finite_f64`), `fp64_nan_priority<true>`, `fma_flush_tiny_f64` under output
flushing or OMOD,
DX10_CLAMP_OFF, `fp64_output` (exponent-step OMOD with guest overflow, then CLAMP; equal to
`float_output`), output flushing. `inst` already carries gfx11's OMOD gate.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:189-224 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:323-357 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:42-48 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:104-114 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:133-169 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:150-153 @ e74d2436 -/
def divFma64Lane (rdna3 : Bool) (g : GuestFp) (inst : BitVec 64) (a b c : Nat) : Nat :=
  let f := Format.f64
  let quietSnan := !rdna3 || g.ieee
  let flush (v : Nat) : Nat := if ieeeMag f v < f.hidden then ieeeSign f (ieeeNeg f v) else v
  let x := divSource f inst 0 a
  let y := divSource f inst 1 b
  let z := divSource f inst 2 c
  let x := if g.flushIn then flush x else x
  let y := if g.flushIn then flush y else y
  let z := if g.flushIn then flush z else z
  let finite (v : Nat) : Bool := ieeeExp f v != f.expAllOnes
  let opts : RoundOpts := { mode := g.rounding }
  let value : Nat :=
    if g.rounding != .nearestEven && finite x && finite y && finite z then
      (round f opts (Exact.fma g.rounding (f.finiteValue (BitVec.ofNat f.width x))
        (f.finiteValue (BitVec.ofNat f.width y)) (f.finiteValue (BitVec.ofNat f.width z)))).bits.toNat
    else
      divFma64HostFma x y z
  let value := divFma64NaN value x y z quietSnan
  let value :=
    if g.flushOut || omodField inst != 0 then divFma64FlushTiny value x y z g.rounding else value
  let mode := if g.dx10ClampOff && ieeeMag f value > ieeeInf f then inst &&& ~~~aluClamp else inst
  let value := floatOutputNat f value mode (divisionOverflow f (ieeeNeg f value) g.rounding)
  if g.flushOut then flush value else value

/-- `rj_arith_v_fma_f64_w32` (`rdna3`) and `rj_arith_v_fma_f64_w32_gfx12` as the Loose
DIV_FMAS path calls them: resolve Compatibility to strict, reject reserved semantics and DPP,
validate the FMA controls, reject status reporting, apply gfx11's OMOD gate, keep D for an empty
EXEC, then `divFma64Lane` on the lanes of EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:80-122 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:487-516 @ e74d2436 -/
def divNativeFma64 (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  validate flags (inst &&& ~~~kFma32InstructionFlags)
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
      (if rdna3 then fpDx10ClampOff else 0))
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let g := GuestFp.ofFlags flags
  let inst := if rdna3 then rdna3OutputModifiers g inst else inst
  if exec == 0 then return d
  return divWrite exec d fun i =>
    divFma64Lane rdna3 g inst (divLane a i) (divLane b i) (divLane c i)

/-- `ldexp_bits<Width>`: scale by `2^adjustment` (clamped to ±4096) with guest rounding; NaNs
quieted when `quietSnan`, infinities kept; zeros and (input-flushed) subnormals become signed
zeros; overflow to infinity or the largest finite value; a subnormal result is rounded, then
zero under output flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:20-70 @ e74d2436 -/
def ldexpBits (f : Format) (bits : Nat) (adjustment : Int) (g : GuestFp) (quietSnan : Bool) :
    Nat :=
  let inf := ieeeInf f
  let mag := ieeeMag f bits
  let neg := ieeeNeg f bits
  let sign := ieeeSign f neg
  if mag ≥ inf then bits ||| (if mag > inf && quietSnan then f.quietMask else 0) else
  let field := mag / f.hidden
  let fraction := mag % f.hidden
  if mag == 0 || (field == 0 && g.flushIn) then sign else
  let (sig, exponent) : Nat × Int :=
    if field != 0 then (fraction + f.hidden, field)
    else
      let k := f.manBits + 1 - bitLen fraction
      (fraction * 2 ^ k, 1 - (k : Int))
  let away := g.rounding.awayFromZero neg
  let overflow := sign + (if g.rounding == .nearestEven || away then inf else inf - 1)
  let adjustment := max (-4096) (min 4096 adjustment)
  let exponent := exponent + adjustment
  if exponent ≥ 2 * (f.bias : Int) + 1 then overflow
  else if exponent > 0 then sign + exponent.toNat * f.hidden + sig % f.hidden
  else
    let shift := (1 - exponent).toNat
    let kept := if shift ≥ f.width then 0 else sig / 2 ^ shift
    let guard := shift ≤ f.width && (sig / 2 ^ (shift - 1)) % 2 == 1
    let sticky := if shift > f.width then sig != 0 else shift > 1 && sig % 2 ^ (shift - 1) != 0
    let kept :=
      if (g.rounding == .nearestEven && guard && (sticky || kept % 2 == 1)) ||
          (away && (guard || sticky)) then kept + 1
      else kept
    sign + (if g.flushOut then 0 else kept)

/-- `ldexp_value<Width>`: ABS/NEG of A, `ldexpBits` (OMOD also flushes the subnormal result),
then `ldexp_output` (DX10_CLAMP_OFF keeps a NaN through CLAMP; `float_output` with the guest
overflow).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:72-107 @ e74d2436 -/
def ldexpValue (f : Format) (input : Nat) (adjustment : Int) (g : GuestFp) (inst : BitVec 64)
    (quietSnan : Bool) : Nat :=
  let input := divSource f inst 0 input
  let value := ldexpBits f input adjustment
    (if inst &&& aluOmodMask != 0 then { g with flushOut := true } else g) quietSnan
  let inst := if g.dx10ClampOff && ieeeMag f value > ieeeInf f then inst &&& ~~~aluClamp else inst
  floatOutputNat f value inst (divisionOverflow f (ieeeNeg f value) g.rounding)

/-- `rj_arith_v_ldexp_f{32,64}_w32` (`rdna3`) and their gfx12 forms as the Loose DIV_FMAS path
calls them (no DPP): resolve Compatibility to strict, reject reserved semantics, status
reporting and DPP, validate (NEG/ABS A, OMOD, CLAMP; DX10_CLAMP_OFF on gfx11), gfx11's OMOD gate,
keep D for an empty EXEC, then `ldexpValue` with the signed exponents on the lanes of EXEC
(signaling NaNs quieted except on gfx11 with IEEE clear in an exact mode).
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:108-137 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:197-258 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:318-359 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:387-443 @ e74d2436 -/
def divNativeLdexp {r : Nat} (f : Format) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a : Vector (Vgpr 32) r) (exponent : Vgpr 32) :
    Except RjError (Vector (Vgpr 32) r) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  validate flags (inst &&& ~~~(aluNegA ||| aluAbsA ||| aluOmodHalf ||| aluClamp))
    (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpRoundMask |||
      (if rdna3 then fpDx10ClampOff else 0))
  let g := GuestFp.ofFlags flags
  let inst := if rdna3 then rdna3OutputModifiers g inst else inst
  if exec == 0 then return d
  let quietSnan := !rdna3 || g.ieee || !isExact flags
  return divWrite exec d fun i => ldexpValue f (divLane a i) exponent[i].toInt g inst quietSnan

/-- The FMA and LDEXP entries of the Loose DIV_FMAS path for one format and architecture. -/
structure DivNative (r : Nat) where
  fma : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
    Vector (Vgpr 32) r → Vector (Vgpr 32) r → Except RjError (Vector (Vgpr 32) r)
  ldexp : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
    Vgpr 32 → Except RjError (Vector (Vgpr 32) r)

/-- FP32: `rj_arith_v_fma_f32_w32{,_gfx12}` (`fmaEntry`) and `rj_arith_v_ldexp_f32_w32{,_gfx12}`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:61-66 @ e74d2436 -/
def divNativeF32 (rdna3 : Bool) : DivNative 1 where
  fma flags exec inst d a b c := do
    return #v[← fmaEntry (if rdna3 then .gfx11 else .gfx12) flags exec inst d[0] a[0] b[0] c[0]]
  ldexp := divNativeLdexp .f32 rdna3

/-- FP64: `rj_arith_v_fma_f64_w32{,_gfx12}` and `rj_arith_v_ldexp_f64_w32{,_gfx12}`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:61-66 @ e74d2436 -/
def divNativeF64 (rdna3 : Bool) : DivNative 2 where
  fma := divNativeFma64 rdna3
  ldexp := divNativeLdexp .f64 rdna3

/-- `native_scaled<Width, Rdna3>`: the FMA on all lanes without output flushing, OMOD and CLAMP,
then LDEXP on the lanes of EXEC with OMOD and CLAMP, by ±64/±128 (sign from raw C's exponent
against the bias) on the lanes whose condition bit is set, else by 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:54-88 @ e74d2436 -/
def divFmasNativeScaled {r : Nat} (f : Format) (native : DivNative r) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) :
    Except RjError (Vector (Vgpr 32) r) := do
  let outputModifiers := aluOmodMask ||| aluClamp
  let result ← native.fma (flags &&& ~~~fpFlushOutputDenormals) (BitVec.allOnes 32)
    (mode &&& ~~~outputModifiers) d a b c
  let scale : Int := if f.width == 32 then 64 else 128
  let exponents : Vgpr 32 := Vector.ofFn fun i =>
    if condition.getLsbD i.val then
      BitVec.ofInt 32 (if ieeeExp f (divLane c i) > f.bias then scale else -scale)
    else 0
  native.ldexp flags exec (mode &&& outputModifiers) d result exponents

/-- `run<Width, Rdna3, Cdna>` (Wave32): gfx11's OMOD gate; status reporting is unsupported on
RDNA3 or with output flushing, guest rounding or a non-exact mode; validate the ABS/NEG/OMOD/CLAMP
and guest FP controls; keep D for an empty EXEC; a Loose call without guest rounding (and not
CDNA Compatibility, `preserveCompat`) takes the native path (input flushing dropped; scaled when
any condition bit is set); otherwise `divFmasScalar` (NaNs quieted on CDNA, gfx12 or with IEEE).
Returns D and the reported causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:90-167 @ e74d2436 -/
def divFmasRun {r : Nat} (f : Format) (rdna3 cdna : Bool) (native : DivNative r)
    (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) (preserveCompat : Bool) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let mode := inst &&& 0xffffffff
  let mode := if rdna3 && (!g.flushOut || g.ieee) then mode &&& ~~~aluOmodMask else mode
  if reportsFpStatus flags &&
      (rdna3 || g.flushOut || flags &&& fpRoundMask != 0 || !isExact flags) then
    throw .unsupportedFpStatus
  validate flags (mode &&& ~~~kFma32InstructionFlags)
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
      (if rdna3 then fpDx10ClampOff else 0))
  if exec == 0 then return (d, 0)
  if !preserveCompat && !isExact flags && flags &&& fpRoundMask == 0 then
    let nativeFlags := flags &&& ~~~fpFlushInputDenormals
    if condition != 0 then
      return (← divFmasNativeScaled f native nativeFlags exec mode d a b c condition, 0)
    return (← native.fma nativeFlags exec mode d a b c, 0)
  let quietNaN := cdna || !rdna3 || g.ieee
  let (d, causes) :=
    divFmasScalar f exec mode d a b c condition g.flushOut g.rounding g.dx10ClampOff quietNaN cdna
  return (d, if reportsFpStatus flags then causes else 0)

/-- `run_wave64<Width, Rdna3, Cdna>`: validate with an EXEC-0 run, keep D for an empty EXEC,
then each half with its condition bits; the causes of both halves.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:169-206 @ e74d2436 -/
def divFmasWave64 {r : Nat} (f : Format) (rdna3 cdna : Bool) (native : DivNative r)
    (flags : BitVec 64) (g : GuestFp) (exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r)
    (condition : BitVec 64) (preserveCompat : Bool) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) := do
  let _ ← divFmasRun f rdna3 cdna native flags g 0 inst (divHalf d 0) (divHalf a 0)
    (divHalf b 0) (divHalf c 0) 0 preserveCompat
  if exec == 0 then return (d, 0)
  let (lo, el) ← divFmasRun f rdna3 cdna native flags g (execHalf exec 0) inst (divHalf d 0)
    (divHalf a 0) (divHalf b 0) (divHalf c 0) (condition.extractLsb' 0 32) preserveCompat
  let (hi, eh) ← divFmasRun f rdna3 cdna native flags g (execHalf exec 1) inst (divHalf d 1)
    (divHalf a 1) (divHalf b 1) (divHalf c 1) (condition.extractLsb' 32 32) preserveCompat
  return (divOfHalves lo hi, el ||| eh)

/-- The gfx11 (`rdna3`) and gfx12 DIV_FMAS entries' prologue: resolve Compatibility to strict,
reject reserved semantics and DPP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:213-225 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:281-294 @ e74d2436 -/
def divFmasPrologue (flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- The CDNA (gfx942, gfx1250) DIV_FMAS entries' prologue: remember Compatibility, resolve it to
loose, reject reserved semantics, strict modes and DPP. Returns the flags and whether the call
keeps the Compatibility integer model.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:353-371 @ e74d2436 -/
def divFmasCdnaPrologue (flags inst : BitVec 64) : Except RjError (BitVec 64 × Bool) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validateSemantics flags
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if inst >>> 32 != 0 then throw .invalidFlags
  return (flags, compatibility)

/-- `run_gfx950`'s prologue (DIV_FMAS): resolve Compatibility to strict, reject reserved
semantics and DPP, validate as gfx11 strict with EXEC 0, reject mode 3; with an active OMOD
(flushed outputs, IEEE clear) strict is unsupported and best-effort runs loose. `check` is the
EXEC-0 gfx11 run.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:480-521 @ e74d2436 -/
def divFmasGfx950 (check : BitVec 64 → Except RjError Unit) (flags : BitVec 64) (g : GuestFp)
    (inst : BitVec 64) : Except RjError (BitVec 64) := do
  let semantics := flags &&& semanticsMask
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  check ((flags &&& ~~~semanticsMask) ||| semStrict)
  if semantics == semStrictWithFpStatus then throw .unsupportedFpStatus
  if inst &&& aluOmodMask != 0 && g.flushOut && !g.ieee then
    if semantics == semStrict then throw .unsupportedSemantics
    if semantics == semBestEffort then return (flags &&& ~~~semanticsMask) ||| semLoose
  return flags

/-! ## DIV_FIXUP -/

/-- `fixup_value<Width, Rdna3>`: repair quotient P from denominator B and numerator C (ABS/NEG
sources): NaN C, then NaN B (quieted unless gfx11 with IEEE clear), the default NaN for `0/0` and
`∞/∞`, signed infinity for `x/0` and `∞/x`, signed zero for `0/x` and `x/∞`, the extreme-underflow
recovery (wide formats), else P's magnitude with an overflowing P recovered to the guest overflow
(FP16_OVFL saturating, not on CDNA); CDNA FP16 scales OMOD by `division_scale_bits` first; then
DX10_CLAMP_OFF and `float_output` with the guest (or saturated) overflow.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup_impl.h:21-101 @ e74d2436 -/
def fixupValue (f : Format) (rdna3 : Bool) (p b c : Nat) (mode : BitVec 64) (saturate : Bool)
    (rounding : RoundingMode) (flushOutput dx10ClampOff ieee cdna : Bool) : Nat :=
  let p := divSource f mode 0 p
  let b := divSource f mode 1 b
  let c := divSource f mode 2 c
  let inf := ieeeInf f
  let bm := ieeeMag f b
  let cm := ieeeMag f c
  let pm := ieeeMag f p
  let neg := ieeeNeg f b != ieeeNeg f c
  let sign := ieeeSign f neg
  let half := f.width == 16
  let overflow := if half && saturate then inf - 1 else divisionOverflow f neg rounding
  let q := if !rdna3 || ieee then f.quietMask else 0
  let result :=
    if cm > inf then c ||| q
    else if bm > inf then b ||| q
    else if (bm == 0 && cm == 0) || (bm == inf && cm == inf) then f.signMask + inf + f.quietMask
    else if bm == 0 || cm == inf then sign + inf
    else if cm == 0 || bm == inf then sign
    else if !half && (cm / f.hidden : Int) - (bm / f.hidden : Int) <
        -((f.bias + f.manBits : Nat) : Int) then
      sign + (if !flushOutput && rounding.awayFromZero neg then 1 else 0)
    else
      let recovery := if half && saturate && !cdna then inf - 1 else divisionOverflow f neg rounding
      sign + (if pm ≥ inf then recovery else pm)
  let (result, mode) : Nat × BitVec 64 :=
    if half && cdna then
      let omod := omodField mode
      let result :=
        if omod != 0 then
          let finite := ieeeMag f result < inf
          let r := (divisionScaleBits f (BitVec.ofNat f.width result)
            (if omod == 3 then -1 else (omod : Int))).toNat
          let r := if saturate && finite && ieeeMag f r == inf then
              ieeeSign f (ieeeNeg f r) + (inf - 1)
            else r
          if ieeeExp f r == 0 then 0 else r
        else result
      (result, mode &&& aluClamp)
    else (result, mode)
  let mode := if dx10ClampOff && ieeeMag f result > inf then mode &&& ~~~aluClamp else mode
  floatOutputNat f result mode overflow

/-- `fixupValue` dividing the magnitudes by `hidden` in `Nat` before the `Int` cast (an `Int` above
`2^31` is a big integer); compiled code uses it (`fixupValue_csimp`). -/
def fixupValueNatExp (f : Format) (rdna3 : Bool) (p b c : Nat) (mode : BitVec 64) (saturate : Bool)
    (rounding : RoundingMode) (flushOutput dx10ClampOff ieee cdna : Bool) : Nat :=
  let p := divSource f mode 0 p
  let b := divSource f mode 1 b
  let c := divSource f mode 2 c
  let inf := ieeeInf f
  let bm := ieeeMag f b
  let cm := ieeeMag f c
  let pm := ieeeMag f p
  let neg := ieeeNeg f b != ieeeNeg f c
  let sign := ieeeSign f neg
  let half := f.width == 16
  let overflow := if half && saturate then inf - 1 else divisionOverflow f neg rounding
  let q := if !rdna3 || ieee then f.quietMask else 0
  let result :=
    if cm > inf then c ||| q
    else if bm > inf then b ||| q
    else if (bm == 0 && cm == 0) || (bm == inf && cm == inf) then f.signMask + inf + f.quietMask
    else if bm == 0 || cm == inf then sign + inf
    else if cm == 0 || bm == inf then sign
    else if !half && ((cm / f.hidden : Nat) : Int) - ((bm / f.hidden : Nat) : Int) <
        -((f.bias + f.manBits : Nat) : Int) then
      sign + (if !flushOutput && rounding.awayFromZero neg then 1 else 0)
    else
      let recovery := if half && saturate && !cdna then inf - 1 else divisionOverflow f neg rounding
      sign + (if pm ≥ inf then recovery else pm)
  let (result, mode) : Nat × BitVec 64 :=
    if half && cdna then
      let omod := omodField mode
      let result :=
        if omod != 0 then
          let finite := ieeeMag f result < inf
          let r := (divisionScaleBits f (BitVec.ofNat f.width result)
            (if omod == 3 then -1 else (omod : Int))).toNat
          let r := if saturate && finite && ieeeMag f r == inf then
              ieeeSign f (ieeeNeg f r) + (inf - 1)
            else r
          if ieeeExp f r == 0 then 0 else r
        else result
      (result, mode &&& aluClamp)
    else (result, mode)
  let mode := if dx10ClampOff && ieeeMag f result > inf then mode &&& ~~~aluClamp else mode
  floatOutputNat f result mode overflow

@[csimp] theorem fixupValue_csimp : @fixupValue = @fixupValueNatExp := by
  funext f rdna3 p b c mode saturate rounding flushOutput dx10ClampOff ieee cdna
  simp only [fixupValue, fixupValueNatExp, Int.natCast_ediv]

/-- `fixup_legacy_exceptions<Width>` (before CLAMP, on modified sources): input denormal,
invalid (signaling NaN, `0/0`, `∞/∞`) or division by zero, the extreme-underflow or overflow
causes of finite operands; OMOD drops underflow and inexact, and ×2/×4 adds overflow when the
unscaled fixup result (gfx11 model) would overflow.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup_impl.h:103-143 @ e74d2436 -/
def fixupLegacyExceptions (f : Format) (p b c : Nat) (mode : BitVec 64) (g : GuestFp) :
    BitVec 32 :=
  let inf := ieeeInf f
  let d := ieeeMag f b
  let n := ieeeMag f c
  let quiet (x : Nat) : Bool := (x / f.quietMask) % 2 == 1
  let causes : BitVec 32 :=
    if (d != 0 && d < f.hidden) || (n != 0 && n < f.hidden) then exceptionInputDenorm else 0
  let causes :=
    if (d > inf && !quiet d) || (n > inf && !quiet n) || (d == 0 && n == 0) ||
        (d == inf && n == inf) then causes ||| exceptionInvalid
    else if d == 0 && n != 0 && n < inf then causes ||| exceptionFloatDiv0
    else causes
  let causes :=
    if d != 0 && d < inf && n != 0 && n < inf then
      if (n / f.hidden : Int) - (d / f.hidden : Int) < -((f.bias + f.manBits : Nat) : Int) then
        causes ||| exceptionUnderflow ||| exceptionInexact
      else if ieeeMag f p ≥ inf then causes ||| exceptionOverflow ||| exceptionInexact
      else causes
    else causes
  let omod := omodField mode
  let causes :=
    if omod != 0 then causes &&& ~~~(exceptionUnderflow ||| exceptionInexact) else causes
  if omod == 1 || omod == 2 then
    let value := ieeeMag f (fixupValue f true p b c (mode &&& ~~~(aluOmodMask ||| aluClamp)) false
      g.rounding g.flushOut true false false)
    if value < inf && value / f.hidden + omod ≥ 2 * f.bias + 1 then causes ||| exceptionOverflow
    else causes
  else causes

/-- `fixup_exceptions<Width>` (gfx12, unmodified sources): nothing under CLAMP; invalid for a
signaling NaN, nothing for a quiet NaN; invalid for `0/0` and `∞/∞`; division by zero; input
denormal; then for finite nonzero operands the extreme-underflow (wide formats) or overflow
causes (OMOD drops underflow and inexact; ×2/×4 overflow of P).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup_impl.h:154-198 @ e74d2436 -/
def fixupExceptions (f : Format) (p b c : Nat) (mode : BitVec 64) : BitVec 32 :=
  let inf := ieeeInf f
  let p := ieeeMag f p
  let b := ieeeMag f b
  let c := ieeeMag f c
  let quiet (x : Nat) : Bool := (x / f.quietMask) % 2 == 1
  if mode &&& aluClamp != 0 then 0
  else if (b > inf && !quiet b) || (c > inf && !quiet c) then exceptionInvalid
  else if b > inf || c > inf then 0
  else if (b == 0 && c == 0) || (b == inf && c == inf) then exceptionInvalid
  else if b == 0 && c != 0 && c < inf then exceptionFloatDiv0
  else
    let causes : BitVec 32 :=
      if (b != 0 && b < f.hidden) || (c != 0 && c < f.hidden) then exceptionInputDenorm else 0
    if b == 0 || c == 0 || b ≥ inf || c ≥ inf then causes
    else
      let omod := omodField mode
      if f.width != 16 &&
          (c / f.hidden : Int) - (b / f.hidden : Int) < -((f.bias + f.manBits : Nat) : Int) then
        causes ||| (if omod != 0 then 0 else exceptionUnderflow ||| exceptionInexact)
      else if p ≥ inf then
        causes ||| exceptionOverflow ||| (if omod != 0 then 0 else exceptionInexact)
      else if (omod == 1 || omod == 2) && p / f.hidden + omod ≥ 2 * f.bias + 1 then
        causes ||| exceptionOverflow
      else causes

/-- `validate_controls<Width, Rdna3>`: ABS/NEG A–C, OMOD, CLAMP (and HIGH A–D for FP16) with the
guest denormal, IEEE and rounding controls (DX10_CLAMP_OFF on `rdna3`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:69-81 @ e74d2436 -/
def fixupControls (f : Format) (rdna3 : Bool) (flags mode : BitVec 64) : Except RjError Unit :=
  validate flags
    (mode &&& ~~~(kFma32InstructionFlags |||
      (if f.width == 16 then aluHighA ||| aluHighB ||| aluHighC ||| aluHighD else 0)))
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
      (if rdna3 then fpDx10ClampOff else 0))

/-- `run<Width, Rdna3, Cdna, Gfx950>` (Wave32), with `run_flushed` folded in: the controls;
FP16 status reporting with guest rounding in an exact mode is unsupported; keep D for an empty
EXEC; input flushing flushes B and C (FP16: the selected halves); the gfx11/CDNA wide classifiers
(legacy on modified sources for CDNA, else only with DX10_CLAMP_OFF) or gfx12's
`fixupExceptions` on the lanes of EXEC; `fixupValue` on every lane (CDNA other than gfx950
quiets NaNs and keeps its FP16 OMOD); FP16 results go to the HIGH_D half. Returns D and the
reported causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:25-67 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:83-222 @ e74d2436 -/
def fixupRun {r : Nat} (f : Format) (rdna3 cdna gfx950 : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let mode := inst &&& 0xffffffff
  fixupControls f rdna3 flags mode
  let half := f.width == 16
  let report := reportsFpStatus flags
  if half && flags &&& fpRoundMask != 0 && report && isExact flags then
    throw .unsupportedFpStatus
  if exec == 0 then return (d, 0)
  let cdnaNumeric := cdna && !gfx950
  let select (v : Vector (Vgpr 32) r) (i : Fin 32) (high : Bool) : Nat :=
    if half then (divLane v i / (if high then 2 ^ 16 else 1)) % 2 ^ 16 else divLane v i
  let av (i : Fin 32) : Nat := select a i (mode &&& aluHighA != 0)
  let bv (i : Fin 32) : Nat :=
    let x := select b i (mode &&& aluHighB != 0)
    if g.flushIn then ieeeFlush f x else x
  let cv (i : Fin 32) : Nat :=
    let x := select c i (mode &&& aluHighC != 0)
    if g.flushIn then ieeeFlush f x else x
  let active (k : Fin 32 → BitVec 32) : BitVec 32 :=
    Fin.foldl 32 (fun acc i => if exec.getLsbD i.val then acc ||| k i else acc) 0
  let sourceModifiers := aluAbsA ||| aluAbsB ||| aluAbsC ||| aluNegA ||| aluNegB ||| aluNegC
  let wide : BitVec 32 :=
    if rdna3 && !half && report then
      active fun i =>
        if cdna then
          fixupLegacyExceptions f (divSource f mode 0 (av i)) (divSource f mode 1 (bv i))
            (divSource f mode 2 (cv i)) (mode &&& ~~~sourceModifiers) g
        else if g.dx10ClampOff then fixupLegacyExceptions f (av i) (bv i) (cv i) mode g
        else 0
    else 0
  let value (i : Fin 32) : Nat :=
    fixupValue f rdna3 (av i) (bv i) (cv i) mode g.fp16Ovfl g.rounding g.flushOut g.dx10ClampOff
      (cdnaNumeric || g.ieee) cdnaNumeric
  let gfx12 : BitVec 32 :=
    if report && !rdna3 then active fun i => fixupExceptions f (av i) (bv i) (cv i) mode else 0
  let d :=
    if half then
      let shift := if mode &&& aluHighD != 0 then 16 else 0
      divWrite exec d fun i =>
        let old := divLane d i
        old % 2 ^ shift + value i * 2 ^ shift + old / 2 ^ (shift + 16) * 2 ^ (shift + 16)
    else divWrite exec d value
  return (d, if report then wide ||| gfx12 else 0)

/-- `run_wave64<Width, Rdna3, Cdna>` over a Wave32 entry `entry` (`Dpp.wave64Halves`: validate
with EXEC 0, keep D for an empty EXEC, each half with its DPP16 rows); the causes of both halves.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:224-276 @ e74d2436 -/
def fixupWave64 {r : Nat}
    (entry : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
      Vector (Vgpr 32) r → Vector (Vgpr 32) r → Except RjError (Vector (Vgpr 32) r × BitVec 32))
    (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) :=
  Dpp.wave64Halves exec inst (d, 0)
    (fun h mode e => entry flags e mode (divHalf d h) (divHalf a h) (divHalf b h) (divHalf c h))
    (fun lo hi => (divOfHalves lo.1 hi.1, lo.2 ||| hi.2))

/-- The gfx12 FP16 DIV_FIXUP entry (Wave32): resolve Compatibility to strict, reject reserved
semantics, then `run<16, false>` through `execute_dpp`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:309-322 @ e74d2436 -/
def fixupGfx12Half (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 1) : Except RjError (Vector (Vgpr 32) 1 × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  let g := GuestFp.ofFlags flags
  Dpp.dispatch exec inst a[0] fun inst e src =>
    fixupRun .f16 false false false flags g e inst d #v[src] b c

/-- The gfx12 FP32/FP64 DIV_FIXUP entries (Wave32): resolve Compatibility to strict with status,
reject reserved semantics and DPP, then `run<Width, false>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:324-365 @ e74d2436 -/
def fixupGfx12Wide {r : Nat} (f : Format) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrictWithFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  fixupRun f false false false flags (GuestFp.ofFlags flags) exec inst d a b c

/-- The gfx12 DIV_FIXUP entries, Wave64: resolve Compatibility (strict for FP16, strict with
status otherwise), reject reserved semantics, then `run_wave64` over the Wave32 entry `entry`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:367-409 @ e74d2436 -/
def fixupGfx12Wave64 {r : Nat} (half : Bool)
    (entry : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
      Vector (Vgpr 32) r → Vector (Vgpr 32) r → Except RjError (Vector (Vgpr 32) r × BitVec 32))
    (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) := do
  let flags ← resolveAndValidate flags (if half then semStrict else semStrictWithFpStatus)
  fixupWave64 entry flags exec inst d a b c

/-- The gfx11 FP32/FP64 DIV_FIXUP entries (Wave32): strict with status and DX10_CLAMP_OFF
validates (DPP invalid, EXEC-0 run) and is unsupported; otherwise resolve Compatibility to
strict with status, reject reserved semantics and DPP, gfx11's OMOD gate, then
`run<Width, true>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:411-443 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:456-488 @ e74d2436 -/
def fixupGfx11Wide {r : Nat} (f : Format) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  -- Resolving keeps the guest controls (`GuestFp.ofFlags_resolveCompatibility`).
  let g := GuestFp.ofFlags flags
  if flags &&& semanticsMask == semStrictWithFpStatus && flags &&& fpDx10ClampOff != 0 then
    if inst >>> 32 != 0 then throw .invalidFlags
    let _ ← fixupRun f true false false flags g 0 inst d a b c
    throw .unsupportedFpStatus
  let flags ← resolveAndValidate flags semStrictWithFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  let inst := if !g.flushOut || g.ieee then inst &&& ~~~aluOmodMask else inst
  fixupRun f true false false flags g exec inst d a b c

/-- The gfx11 FP16 DIV_FIXUP entry (Wave32): resolve Compatibility to strict, reject reserved
semantics, validate the controls and the DPP word, reject status reporting, gfx11's OMOD gate,
then `run<16, true>` (through `execute_dpp` with DPP) without status. `g` is the decoded guest
controls of `flags` (resolving keeps them, `GuestFp.ofFlags_resolveCompatibility`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:501-535 @ e74d2436 -/
def fixupGfx11HalfG (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 1) : Except RjError (Vector (Vgpr 32) 1 × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrict
  fixupControls .f16 true flags (inst &&& 0xffffffff)
  if !Dpp.valid inst then throw .invalidFlags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let inst := if !g.flushOut || g.ieee then inst &&& ~~~aluOmodMask else inst
  Dpp.dispatch exec inst a[0] fun inst e src =>
    fixupRun .f16 true false false flags g e inst d #v[src] b c

/-- `fixupGfx11HalfG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:501-535 @ e74d2436 -/
def fixupGfx11Half (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 1) : Except RjError (Vector (Vgpr 32) 1 × BitVec 32) :=
  fixupGfx11HalfG flags (GuestFp.ofFlags flags) exec inst d a b c

/-- `run_cdna<Width, Older>` (gfx942 `older`, gfx1250): remember the semantics, resolve
Compatibility (loose for FP16, strict with status otherwise), reject reserved semantics and DPP,
validate (DX10_CLAMP_OFF on gfx942), reject strict modes, gfx942's OMOD gate, then
`run<Width, true, true>`. `g` is the decoded guest controls of `flags` (resolving keeps them,
`GuestFp.ofFlags_resolveCompatibility`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:278-305 @ e74d2436 -/
def fixupCdnaG {r : Nat} (f : Format) (older : Bool) (flags : BitVec 64) (g : GuestFp)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let semantics := flags &&& semanticsMask
  let flags ← resolveAndValidate flags
    (if f.width == 16 then semLoose else semStrictWithFpStatus)
  if inst >>> 32 != 0 then throw .invalidFlags
  fixupControls f older flags inst
  if semantics == semStrict || semantics == semStrictWithFpStatus then
    throw .unsupportedSemantics
  let inst := if older && (!g.flushOut || g.ieee) then inst &&& ~~~aluOmodMask else inst
  fixupRun f true true false flags g exec inst d a b c

/-- `fixupCdnaG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:278-305 @ e74d2436 -/
def fixupCdna {r : Nat} (f : Format) (older : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) :=
  fixupCdnaG f older flags (GuestFp.ofFlags flags) exec inst d a b c

/-- `gfx950_fixup_f16`: with an active OMOD (flushed outputs, IEEE clear) validate through
`call` with EXEC 0, reject strict, run best-effort as loose, then DPP calls `call` and the rest
`fallback` (the gfx942 entry); without it, `call` (the gfx11 entry). Both get the guest controls
decoded once (`g`; the semantics change keeps them).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:638-664 @ e74d2436 -/
def fixupGfx950Half {n : Nat} {α : Type}
    (call fallback : BitVec 64 → GuestFp → BitVec n → BitVec 64 → Except RjError α)
    (flags : BitVec 64) (exec : BitVec n) (inst : BitVec 64) : Except RjError α := do
  let semantics := flags &&& semanticsMask
  let g := GuestFp.ofFlags flags
  if inst &&& aluOmodMask != 0 && g.flushOut && !g.ieee then
    let _ ← call flags g 0 inst
    if semantics == semStrict then throw .unsupportedSemantics
    let flags :=
      if semantics == semBestEffort then (flags &&& ~~~semanticsMask) ||| semLoose else flags
    if inst >>> 32 != 0 then call flags g exec inst else fallback flags g exec inst
  else call flags g exec inst

/-- `run_gfx950_wide<Width>`: resolve Compatibility to strict with status, reject reserved
semantics and DPP, validate as gfx11, reject mode 3; an active OMOD is unsupported in strict and
runs best-effort as loose, otherwise OMOD is dropped; then `run<Width, true, true, true>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:666-699 @ e74d2436 -/
def fixupGfx950Wide {r : Nat} (f : Format) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let semantics := flags &&& semanticsMask
  let resolved ← resolveAndValidate flags semStrictWithFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  fixupControls f true resolved inst
  if semantics == semStrictWithFpStatus then throw .unsupportedFpStatus
  -- `resolved` and the loose rerun keep the guest controls of `flags`.
  let g := GuestFp.ofFlags flags
  let (resolved, inst) ←
    if inst &&& aluOmodMask != 0 && g.flushOut && !g.ieee then do
      if semantics == semStrict then throw .unsupportedSemantics
      pure (if semantics == semBestEffort then (flags &&& ~~~semanticsMask) ||| semLoose
        else resolved, inst)
    else pure (resolved, inst &&& ~~~aluOmodMask)
  fixupRun f true true true resolved g exec inst d a b c

/-! ## Entry points -/

/-- The CDNA (gfx942) DIV_SCALE entries, Wave32: `run_cdna<Width, 32>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:121-146 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:275-297 @ e74d2436 -/
def divScaleCdnaEntry {r : Nat} (f : Format) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let (flags, inst) ← divScaleCdna flags inst
  divScaleRun f false true flags (GuestFp.ofFlags flags) exec inst d a b c

/-- The CDNA (gfx942) DIV_SCALE entries, Wave64: `run_cdna<Width, 64>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:121-146 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:283-305 @ e74d2436 -/
def divScaleCdnaEntryWave64 {r : Nat} (f : Format) (flags exec inst : BitVec 64)
    (d a b c : Vector (Vgpr 64) r) : Except RjError (Vector (Vgpr 64) r × BitVec 64) := do
  let (flags, inst) ← divScaleCdna flags inst
  divScaleWave64 f false true flags (GuestFp.ofFlags flags) exec inst d a b c

/-- The gfx950 DIV_SCALE entries, Wave32: `run_gfx950<Width, 32>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:306-339 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:343-362 @ e74d2436 -/
def divScaleGfx950Entry {r : Nat} (f : Format) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  -- Resolving keeps the guest controls (`GuestFp.ofFlags_resolveStrict`), so `g` stays valid.
  let g := GuestFp.ofFlags flags
  let (flags, inst) ← divScaleGfx950 flags g inst
  divScaleRun f true false flags g exec inst d a b c

/-- The gfx950 DIV_SCALE entries, Wave64: `run_gfx950<Width, 64>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:306-339 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:350-369 @ e74d2436 -/
def divScaleGfx950EntryWave64 {r : Nat} (f : Format) (flags exec inst : BitVec 64)
    (d a b c : Vector (Vgpr 64) r) : Except RjError (Vector (Vgpr 64) r × BitVec 64) := do
  -- Resolving keeps the guest controls (`GuestFp.ofFlags_resolveStrict`), so `g` stays valid.
  let g := GuestFp.ofFlags flags
  let (flags, inst) ← divScaleGfx950 flags g inst
  divScaleWave64 f true false flags g exec inst d a b c

/-- The gfx11 (`rdna3`) and gfx12 DIV_FMAS entries, Wave32: the prologue, then
`run<Width, rdna3>` with the matching FMA/LDEXP entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:213-246 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:281-316 @ e74d2436 -/
def divFmasEntry {r : Nat} (f : Format) (rdna3 : Bool) (native : DivNative r) (flags : BitVec 64)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let flags ← divFmasPrologue flags inst
  divFmasRun f rdna3 false native flags (GuestFp.ofFlags flags) exec inst d a b c condition false

/-- The gfx11 (`rdna3`) and gfx12 DIV_FMAS entries, Wave64: the prologue, then `run_wave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:247-280 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:317-352 @ e74d2436 -/
def divFmasEntryWave64 {r : Nat} (f : Format) (rdna3 : Bool) (native : DivNative r)
    (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) (condition : BitVec 64) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) := do
  let flags ← divFmasPrologue flags inst
  divFmasWave64 f rdna3 false native flags (GuestFp.ofFlags flags) exec inst d a b c condition
    false

/-- The CDNA DIV_FMAS entries, Wave32 (gfx942 `rdna3`, gfx1250): the CDNA prologue, then
`run<Width, rdna3, true>` (Compatibility keeps the integer model).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:353-373 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:395-436 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:458-476 @ e74d2436 -/
def divFmasCdnaEntry {r : Nat} (f : Format) (rdna3 : Bool) (native : DivNative r)
    (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r)
    (condition : BitVec 32) : Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  let (flags, compatibility) ← divFmasCdnaPrologue flags inst
  divFmasRun f rdna3 true native flags (GuestFp.ofFlags flags) exec inst d a b c condition
    compatibility

/-- The gfx942 DIV_FMAS entries, Wave64: the CDNA prologue, then `run_wave64<Width, true, true>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:374-394 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:437-457 @ e74d2436 -/
def divFmasCdnaEntryWave64 {r : Nat} (f : Format) (rdna3 : Bool) (native : DivNative r)
    (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) (condition : BitVec 64) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) := do
  let (flags, compatibility) ← divFmasCdnaPrologue flags inst
  divFmasWave64 f rdna3 true native flags (GuestFp.ofFlags flags) exec inst d a b c condition
    compatibility

/-- The gfx950 DIV_FMAS entries, Wave32: `run_gfx950<Width, 32>` (gfx11 model and FMA/LDEXP
entries).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:480-531 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:541-547 @ e74d2436 -/
def divFmasGfx950Entry {r : Nat} (f : Format) (native : DivNative r) (flags : BitVec 64)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) r) (condition : BitVec 32) :
    Except RjError (Vector (Vgpr 32) r × BitVec 32) := do
  -- Resolving keeps the guest controls (`GuestFp.ofFlags_resolveStrict`), so `g` stays valid.
  let g := GuestFp.ofFlags flags
  let check (flags : BitVec 64) : Except RjError Unit := do
    let _ ← divFmasRun f true false native flags g 0 inst d a b c 0 false
  let flags ← divFmasGfx950 check flags g inst
  divFmasRun f true false native flags g exec inst d a b c condition false

/-- The gfx950 DIV_FMAS entries, Wave64: `run_gfx950<Width, 64>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:480-523 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:533-539 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:549-555 @ e74d2436 -/
def divFmasGfx950EntryWave64 {r : Nat} (f : Format) (native : DivNative r)
    (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) r) (condition : BitVec 64) :
    Except RjError (Vector (Vgpr 64) r × BitVec 32) := do
  -- Resolving keeps the guest controls (`GuestFp.ofFlags_resolveStrict`), so `g` stays valid.
  let g := GuestFp.ofFlags flags
  let check (flags : BitVec 64) : Except RjError Unit := do
    let _ ← divFmasRun f true false native flags g 0 inst (divHalf d 0) (divHalf a 0)
      (divHalf b 0) (divHalf c 0) 0 false
  let flags ← divFmasGfx950 check flags g inst
  divFmasWave64 f true false native flags g exec inst d a b c condition false

/-- The gfx950 FP16 DIV_FIXUP entries (and their legacy forms), Wave32: `gfx950_fixup_f16` over
the gfx11 entry with the gfx942 entry as fallback.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:737-743 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:753-759 @ e74d2436 -/
def fixupGfx950HalfEntry (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 1) : Except RjError (Vector (Vgpr 32) 1 × BitVec 32) :=
  fixupGfx950Half (fun fl g e i => fixupGfx11HalfG fl g e i d a b c)
    (fun fl g e i => fixupCdnaG .f16 true fl g e i d a b c) flags exec inst

/-- The gfx950 FP16 DIV_FIXUP entries (and their legacy forms), Wave64: `gfx950_fixup_f16` over
the gfx11 Wave64 entry with the gfx942 Wave64 entry as fallback.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:745-751 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:761-767 @ e74d2436 -/
def fixupGfx950HalfEntryWave64 (flags exec inst : BitVec 64) (d a b c : Vector (Vgpr 64) 1) :
    Except RjError (Vector (Vgpr 64) 1 × BitVec 32) :=
  fixupGfx950Half (fun fl g e i => fixupWave64 (fun fl => fixupGfx11HalfG fl g) fl e i d a b c)
    (fun fl g e i => fixupWave64 (fun fl => fixupCdnaG .f16 true fl g) fl e i d a b c) flags exec
    inst

end RjArith.Amdgpu.Fp.Div
