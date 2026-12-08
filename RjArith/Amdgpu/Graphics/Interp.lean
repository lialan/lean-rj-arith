-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Graphics.Rounding

/-!
# Parameter interpolation

`V_INTERP_*` arithmetic (memory access belongs to the caller):

- RDNA3/RDNA4 FP32 (`interp32.cpp`): `P10 = A[quad 1] * B + C[quad 0]`,
  `P2 = A[quad 2] * B + C`, where `A[quad k]` is lane `k` of the lane's quad;
- RDNA3/RDNA4 mixed FP16/FP32 (`interp16.cpp`): A (and C of P10) are FP16 halves; P10 writes
  FP32, P2 writes the FP16 half `HIGH_D` selects; the `_rtz` forms round toward zero;
- gfx10 (`interp_gfx10.cpp`): per-lane `A * B + C` stages on coefficients read by the caller,
  `MOV`, `P1`, `P2` (FP32), `P1LL`, `P1LV` (FP16 coefficients) and `P2_F16` (FP16 result), with
  OMOD and CLAMP; the gfx1010 FP32 stages are unfused (`unfusedMadF32Gfx1010`).

The RDNA3/RDNA4 forms evaluate host `fmaf` per lane at CPU level 0 and hand guest-controlled
calls (any guest rounding or denormal control) and, in the exact modes, a Wave32 block with a NaN
result (FP32) or a nonfinite source (FP16) to the gfx11 mixed FMA entries (`interpGuest`,
`RjArith.Amdgpu.Fp.Mixed.mixedFmaEntry`). gfx10 calls the gfx11 mixed FMA lane for loose
nearest-even work and the entries for exact `P2_F16`, and the compensated FP64 models of
`graphics/rounding.h` (`RjArith.Amdgpu.Graphics.fmaF32`, `fmaF32ToF16Nearest`) otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:1-165 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:1-340 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:1-489 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_guest.h:1-46 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-! ## Guest-controlled interpolation (`interp_guest.h`) -/

/-- Guest controls that send RDNA3/RDNA4 interpolation to the mixed FMA model
(`interp_round_denorm_flags`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_guest.h:13-15 @ e74d2436 -/
def interpRoundDenormFlags : BitVec 64 :=
  fpRoundMask ||| fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpInputDenormalsF16Mask

/-- Guest controls RDNA3/RDNA4 interpolation accepts (`interp_fp_flags`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_guest.h:16-17 @ e74d2436 -/
def interpFpFlags : BitVec 64 := interpRoundDenormFlags ||| fpIeeeMode ||| fpDx10ClampOff

/-- The first lane of the quad of lane `i` (`lane & ~3`). -/
def quadBase (i : Nat) : Nat := i / 4 * 4

/-- `interp_guest<P2, Half, Rtz>`: broadcast the quad coefficients (A from quad lane 2 for P2, 1
for P10; C from quad lane 0 for P10), force strict semantics (and round-toward-zero for `rtz`),
mark A (and C of P10) as FP16 for `half`, then the public RDNA3 mixed FMA entry: MIXHI/MIXLO per
`HIGH_D` (cleared) for half P2, else MIX into FP32.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_guest.h:19-44 @ e74d2436 -/
def interpGuest (p2 half rtz : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  let av := Vector.ofFn fun i : Fin 32 => a.lane (quadBase i.val + if p2 then 2 else 1)
  let cv := Vector.ofFn fun i : Fin 32 => if p2 then c[i] else c.lane (quadBase i.val)
  let flags := (flags &&& ~~~semanticsMask) ||| semStrict
  let flags := if rtz then (flags &&& ~~~fpRoundMask) ||| fpRoundZero else flags
  let mode := if half then mode ||| mixF16A ||| (if p2 then 0 else mixF16C) else mode
  if half && p2 then
    let dst : Fp.Mixed.MixedDst := if mode &&& aluHighD != 0 then .high else .low
    Fp.Mixed.mixedFmaEntry dst .gfx11 flags exec (mode &&& ~~~aluHighD) d av b cv
  else Fp.Mixed.mixedFmaEntry .float .gfx11 flags exec mode d av b cv

/-! ## RDNA3/RDNA4 FP32 interpolation (`interp32.cpp`) -/

/-- `run<P2>` of `interp32.cpp` on one Wave32: NEG and CLAMP accepted with the interpolation
guest controls; an empty EXEC changes nothing; guest-controlled calls go to `interpGuest`;
otherwise host `fmaf` per lane of the quad-broadcast, negated sources, and in the exact modes a
NaN in an active lane sends the whole block to `interpGuest`; results get CLAMP (`alu_output`,
NaNs to `+0`) unless DX10_CLAMP_OFF keeps a NaN.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:21-78 @ e74d2436 -/
def interp32 (p2 : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  validate flags (mode &&& ~~~(aluNegA ||| aluNegB ||| aluNegC ||| aluClamp)) interpFpFlags
  if exec == 0 then return d
  if flags &&& interpRoundDenormFlags != 0 then return ← interpGuest p2 false false flags mode exec d a b c
  let g := GuestFp.ofFlags flags
  let values := Vector.ofFn fun i : Fin 32 =>
    let quad := quadBase i.val
    let x := aluInputBits (a.lane (quad + if p2 then 2 else 1)) mode
    let y := aluInputBits b[i] (mode >>> 1)
    let z := aluInputBits (if p2 then c[i] else c.lane quad) (mode >>> 2)
    Host.fma .f32 x y z
  if isExact flags && (exec &&& laneMask fun i => Format.f32.isNaN values[i]) != 0 then
    interpGuest p2 false false flags mode exec d a b c
  else
    return Vgpr.mapExec exec d fun i =>
      let v := values[i]
      if g.dx10ClampOff && Format.f32.isNaN v then v else aluOutput v mode

/-- `run_wave64<P2>`: validate with EXEC 0, keep D for an empty EXEC, then both halves with the
same controls (quads never cross a half).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:80-103 @ e74d2436 -/
def interp32Wave64 (p2 : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => interp32 p2 flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The public entries' prologue (`rj_arith_v_interp_*` of `interp32.cpp`/`interp16.cpp`):
Compatibility resolves to strict, reserved semantics and controls above bit 31 are rejected.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:109-120 @ e74d2436 -/
def interpPrologue (flags mode : BitVec 64) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if mode >>> 32 != 0 then throw .invalidFlags
  return flags

/-- `rj_arith_v_interp_p10_f32_w32` / `rj_arith_v_interp_p2_f32_w32`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:107-135 @ e74d2436 -/
def interp32Entry (p2 : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  let flags ← interpPrologue flags mode
  interp32 p2 flags mode exec d a b c

/-- `rj_arith_v_interp_p10_f32_w64` / `rj_arith_v_interp_p2_f32_w64`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:137-165 @ e74d2436 -/
def interp32EntryWave64 (p2 : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  let flags ← interpPrologue flags mode
  interp32Wave64 p2 flags mode exec d a b c

/-! ## RDNA3/RDNA4 mixed FP16/FP32 interpolation (`interp16.cpp`) -/

/-- `interp16_rtz_float`: host `fmaf` for nonfinite sources, else the exact `a * b + c` rounded
toward zero to binary32 (gradual underflow; upstream truncates the FP64 round-to-odd value).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:27-48 @ e74d2436 -/
def interp16RtzFloat (a b c : BitVec 32) : BitVec 32 :=
  if nonfiniteF32 a || nonfiniteF32 b || nonfiniteF32 c then Host.fma .f32 a b c
  else
    (round .f32 { mode := .towardZero } (Exact.fma .towardZero (Format.f32.finiteValue a)
      (Format.f32.finiteValue b) (Format.f32.finiteValue c))).bits

/-- `interp16_rtz_half`: `Fp.Mixed.mixedFmaSpecial` for nonfinite sources, else the exact
`a * b + c` rounded toward zero to binary16 (overflow gives the largest finite value); CLAMP maps
NaNs to `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:50-72 @ e74d2436 -/
def interp16RtzHalf (a b c : BitVec 32) (clamp : Bool) : BitVec 16 :=
  let result : BitVec 16 :=
    if nonfiniteF32 a || nonfiniteF32 b || nonfiniteF32 c then Fp.Mixed.mixedFmaSpecial a b c
    else
      (round .f16 { mode := .towardZero } (Exact.fma .towardZero (Format.f32.finiteValue a)
        (Format.f32.finiteValue b) (Format.f32.finiteValue c))).bits
  if clamp then Fp.HalfFmaScalar.halfFmaClamp result else result

/-- Replace the FP16 half of `old` at bit `shift` (0 or 16) by `h`. -/
def writeHalf (old : BitVec 32) (h : BitVec 16) (shift : Nat) : BitVec 32 :=
  (old &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (h.setWidth 32 <<< shift)

/-- One lane of `run<P2, Rtz>` of `interp16.cpp` at CPU level 0 on decoded sources `x`, `y`, `z`
(A and P10's C widened from FP16, NEG applied).
P2, Loose: host `fmaf`; with RTZ or FP16_OVFL an infinite result of finite sources becomes the
largest finite value; the host CLAMP (a NaN kept under DX10_CLAMP_OFF); narrowed toward zero
(RTZ, finite) or by `float_to_f16` with FP16_OVFL saturation.
P2, exact: `interp16RtzHalf` or `mixedFmaHalfValue` with only FP16_OVFL of the guest controls.
P10: `interp16RtzFloat` (RTZ, exact) or host `fmaf`, then the host CLAMP.
`g` is the decoded guest controls, `gOvfl` those of FP16_OVFL alone (decoded once per call).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:143-179 @ e74d2436 -/
def interp16Lane (p2 rtz exact : Bool) (g gOvfl : GuestFp) (mode : BitVec 64)
    (old x y z : BitVec 32) : BitVec 32 :=
  let clamp := mode &&& aluClamp != 0
  let clampOut (v : BitVec 32) : BitVec 32 :=
    if clamp && !(g.dx10ClampOff && Format.f32.isNaN v) then hostClampF32 v else v
  if p2 then
    let h : BitVec 16 :=
      if !exact then
        let v := Host.fma .f32 x y z
        let v :=
          if (rtz || g.fp16Ovfl) && Format.f32.isInf v && !nonfiniteF32 x && !nonfiniteF32 y &&
              !nonfiniteF32 z then (v &&& 0x80000000) ||| 0x7f7fffff
          else v
        let v := clampOut v
        if rtz && Format.f32.isFinite v then
          (round .f16 { mode := .towardZero } (Format.f32.finiteValue v)).bits
        else Half.floatToF16 v g.fp16Ovfl
      else if rtz then interp16RtzHalf x y z clamp
      else Fp.Mixed.mixedFmaHalfValue x y z clamp gOvfl
    writeHalf old h (if mode &&& aluHighD != 0 then 16 else 0)
  else clampOut (if rtz && exact then interp16RtzFloat x y z else Host.fma .f32 x y z)

/-- `run<P2, Rtz>` of `interp16.cpp` on one Wave32: NEG, CLAMP, HIGH_A and HIGH_D (P2) or HIGH_C
(P10) accepted with the interpolation guest controls; an empty EXEC changes nothing;
guest-controlled calls go to `interpGuest`; in the exact modes a nonfinite source of an active
lane sends the whole block to `interpGuest`; otherwise `interp16Lane`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:78-187 @ e74d2436 -/
def interp16 (p2 rtz : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  let known := aluNegA ||| aluNegB ||| aluNegC ||| aluClamp ||| aluHighA |||
    (if p2 then aluHighD else aluHighC)
  validate flags (mode &&& ~~~known) interpFpFlags
  if exec == 0 then return d
  if flags &&& interpRoundDenormFlags != 0 then return ← interpGuest p2 true rtz flags mode exec d a b c
  let exact := isExact flags
  let g := GuestFp.ofFlags flags
  let gOvfl := GuestFp.ofFlags (flags &&& fp16Ovfl)
  let sa : Nat := if mode &&& aluHighA != 0 then 16 else 0
  let sc : Nat := if mode &&& aluHighC != 0 then 16 else 0
  let neg (v : BitVec 32) (bit : BitVec 64) : BitVec 32 :=
    if mode &&& bit != 0 then v ^^^ 0x80000000 else v
  let sources := Vector.ofFn fun i : Fin 32 =>
    let quad := quadBase i.val
    let x := RjArith.Float.Half.f16ToF32 ((a.lane (quad + if p2 then 2 else 1) >>> sa).setWidth 16)
    let z := if p2 then c[i] else RjArith.Float.Half.f16ToF32 ((c.lane quad >>> sc).setWidth 16)
    (neg x aluNegA, neg b[i] aluNegB, neg z aluNegC)
  let nonfinite := laneMask fun i : Fin 32 =>
    let (x, y, z) := sources[i]
    nonfiniteF32 x || nonfiniteF32 y || nonfiniteF32 z
  if exact && exec &&& nonfinite != 0 then interpGuest p2 true rtz flags mode exec d a b c
  else
    return Vgpr.mapExec exec d fun i =>
      let (x, y, z) := sources[i]
      interp16Lane p2 rtz exact g gOvfl mode d[i] x y z

/-- `run_wave64<P2, Rtz>`: validate with EXEC 0, keep D for an empty EXEC, then both halves.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:189-212 @ e74d2436 -/
def interp16Wave64 (p2 rtz : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => interp16 p2 rtz flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- `rj_arith_v_interp_p{10,2}{,_rtz}_f16_f32_w32`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:216-277 @ e74d2436 -/
def interp16Entry (p2 rtz : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let flags ← interpPrologue flags mode
  interp16 p2 rtz flags mode exec d a b c

/-- `rj_arith_v_interp_p{10,2}{,_rtz}_f16_f32_w64`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:279-340 @ e74d2436 -/
def interp16EntryWave64 (p2 rtz : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  let flags ← interpPrologue flags mode
  interp16Wave64 p2 rtz flags mode exec d a b c

/-! ## gfx10 interpolation (`interp_gfx10.cpp`) -/

/-- The gfx10 interpolation stages (`Stage`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:18 @ e74d2436 -/
inductive InterpStage where
  | mov
  | p1
  | p2
  | p1ll
  | p1lv
  | p2Half
  deriving DecidableEq, Repr

/-- FP16 coefficient A (`half`). -/
def InterpStage.half : InterpStage → Bool
  | .p1ll | .p1lv | .p2Half => true
  | _ => false

/-- FP16 C (`half_c`). -/
def InterpStage.halfC : InterpStage → Bool
  | .p1ll | .p1lv => true
  | _ => false

/-- FP16 result (`half_out`). -/
def InterpStage.halfOut : InterpStage → Bool
  | .p2Half => true
  | _ => false

/-- The RDNA1 (gfx1010) unfused `P1`/`P2` model (`unfused_mad_f32_gfx1010`): sources flushed
unconditionally; 0 × ∞ gives `0xffc00000`; the first NaN, quieted in IEEE mode; the product
rounded in `rounding` with tiny products flushed (unbounded-exponent tininess); infinities by the
IEEE rules; exact zero sums by IEEE signs; otherwise the sum rounded in `rounding` with gradual
underflow, then a subnormal result flushed to the zero of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:24-75 @ e74d2436 -/
def unfusedMadF32Gfx1010 (a b c : BitVec 32) (rounding : RoundingMode) (ieee : Bool) :
    BitVec 32 :=
  let a := flushDenormF32 a
  let b := flushDenormF32 b
  let c := flushDenormF32 c
  let aAbs := a &&& 0x7fffffff
  let bAbs := b &&& 0x7fffffff
  let cAbs := c &&& 0x7fffffff
  if (aAbs == 0 && bAbs == 0x7f800000) || (bAbs == 0 && aAbs == 0x7f800000) then 0xffc00000
  else match [a, b, c].find? (fun x => x &&& 0x7fffffff > 0x7f800000) with
  | some nan => nan ||| (if ieee then 0x00400000 else 0)
  | none =>
    let psign := (a ^^^ b) &&& 0x80000000
    let product : BitVec 32 :=
      if aAbs == 0x7f800000 || bAbs == 0x7f800000 then psign ||| 0x7f800000
      else if aAbs == 0 || bAbs == 0 then psign
      else
        flushDenormF32
          (narrowF32 (Exact.mul (Format.f32.finiteValue a) (Format.f32.finiteValue b)) true rounding)
    let pAbs := product &&& 0x7fffffff
    if pAbs == 0x7f800000 || cAbs == 0x7f800000 then
      if pAbs == 0x7f800000 && cAbs == 0x7f800000 && (product ^^^ c) &&& 0x80000000 != 0 then
        0xffc00000
      else if pAbs == 0x7f800000 then product
      else c
    else if pAbs == 0 && cAbs == 0 then
      if product &&& 0x80000000 != 0 && c &&& 0x80000000 != 0 then 0x80000000
      else if (product ^^^ c) &&& 0x80000000 != 0 && rounding == .towardNeg then 0x80000000
      else 0
    else
      let sum := Exact.add rounding (Format.f32.finiteValue product) (Format.f32.finiteValue c)
      if sum.sig == 0 then (if rounding == .towardNeg then 0x80000000 else 0)
      else flushDenormF32 (narrowF32 sum false rounding)

/-- The gfx11 mixed FMA entry family a gfx10 wave calls for exact `P2_F16` (MIXLO/MIXHI of the
wave's width): `Fp.Mixed.mixedFmaEntry` (Wave32) or `Fp.Mixed.mixedFmaEntryWave64`, taking
the destination, the guest flags, EXEC and the instruction controls. -/
abbrev MixEntry (n : Nat) :=
  Fp.Mixed.MixedDst → BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
    Except RjError (Vgpr n)

/-- `interpolate<Op, Lanes, Qualified, Unfused>` at CPU level 0 for a wave of `n` lanes.
Qualified entries resolve Compatibility to strict and are loose only in mode 0; unqualified
entries are loose-only (`loose_only`), loose unless Compatibility was requested. Then the stage's
controls (source-2 modifiers are ignored except for `P1LV` and `P2_F16`), FP16 input-denormal
encoding 3, FP-status semantics (qualified, fused) are rejected; an empty EXEC changes nothing.
Exact qualified `P2_F16` is the mixed FMA entry (`mix`) on the stage's mixed controls. Otherwise,
per active lane: loose nearest-even work is the gfx11 mixed FMA lane (`mixedFmaLane`, FP16 into a
zeroed low half, without CLAMP for FP32) with the arithmetic flags (no output flushing for
`P2_F16`); `MOV` copies A; directed or exact work is `fmaF32ToF16Nearest` (`P2_F16`),
`unfusedMadF32Gfx1010` (exact gfx1010) or `fmaF32` on the stage's sources (FP16 coefficients
widened with their input-denormal policy). `P2_F16` flushes a subnormal half when output denormals
are flushed and writes the half `HIGH_D` selects; FP32 stages apply bitwise OMOD (the RDNA3 gate,
gfx1010 always as if flushing outputs) and CLAMP (NaN kept under DX10_CLAMP_OFF).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:77-328 @ e74d2436 -/
def interpGfx10 {n : Nat} (stage : InterpStage) (qualified unfused : Bool) (mix : MixEntry n)
    (flags mode : BitVec 64) (exec : BitVec n) (d a b c : Vgpr n) : Except RjError (Vgpr n) := do
  let (flags, loose) ←
    if qualified then do
      let flags ← resolveAndValidate flags semStrict
      pure (flags, !isExact flags)
    else do
      let loose := flags &&& semanticsMask != semCompatibility
      let flags ← looseOnly flags false
      pure (flags, loose)
  let half := stage.half
  let halfC := stage.halfC
  let halfOut := stage.halfOut
  let known := aluNegB ||| aluNegC ||| aluAbsB ||| aluAbsC ||| aluClamp ||| aluOmodMask |||
    (if half then aluHighA else 0) ||| (if halfOut then aluHighD else 0)
  validate flags (mode &&& ~~~known)
    (kFmaGuestFpFlags ||| fpDx10ClampOff ||| fpInputDenormalsF16Mask)
  if flags &&& fpInputDenormalsF16Mask == fpInputDenormalsF16Mask then throw .invalidFlags
  if qualified && !unfused && reportsFpStatus flags then throw .unsupportedFpStatus
  let mode := if stage != .p1lv && stage != .p2Half then mode &&& ~~~(aluNegC ||| aluAbsC)
    else mode
  if exec == 0 then return d
  let highA := mode &&& aluHighA != 0
  let mixedMode := (mode &&& 0xffffffff &&& ~~~(aluOmodMask ||| aluHighD)) |||
    (if half then mixF16A else 0) ||| (if halfC then mixF16C else 0) |||
    (if halfC && highA then aluHighC else 0)
  if halfOut && qualified && !loose then
    return ← mix (if mode &&& aluHighD != 0 then .high else .low) flags exec mixedMode d a b c
  let g := GuestFp.ofFlags flags
  -- `native`: the mixed FMA entries with the arithmetic flags (Loose has no guest rounding).
  let native := stage != .mov && loose && flags &&& fpRoundMask == 0
  let arithmetic := if halfOut then flags &&& ~~~fpFlushOutputDenormals else flags
  let ga := GuestFp.ofFlags arithmetic
  let nativeMode := if halfOut then mixedMode else mixedMode &&& ~~~aluClamp
  let halfInput (bits : BitVec 32) : BitVec 32 :=
    let v : BitVec 16 := (bits >>> (if highA then 16 else 0)).setWidth 16
    let v := if g.flushInF16.getD false && v &&& 0x7c00 == 0 then v &&& 0x8000 else v
    RjArith.Float.Half.f16ToF32 v
  let clamp := mode &&& aluClamp != 0
  let outputFlags := if unfused then flags ||| fpFlushOutputDenormals else flags
  let omod := omodField (rdna3OutputModifiers (GuestFp.ofFlags outputFlags) mode)
  return Vgpr.mapExec exec d fun i =>
    let x := if half then halfInput a[i] else a[i]
    if stage == .mov then x
    else
      let y := aluInputBits b[i] (mode >>> 1)
      let z := aluInputBits (if halfC then halfInput c[i] else c[i]) (mode >>> 2)
      let value : BitVec 32 :=
        if native then
          Fp.Mixed.mixedFmaLane (if halfOut then .low else .float) .gfx11 arithmetic ga
            nativeMode 0 a[i] b[i] c[i]
        else if halfOut then
          (fmaF32ToF16Nearest x (aluInputBits y 0 g.flushIn) (aluInputBits z 0 g.flushIn)
            g.rounding clamp g.fp16Ovfl (!g.dx10ClampOff)).setWidth 32
        else if unfused && !loose then unfusedMadF32Gfx1010 x y z g.rounding g.ieee
        else fmaF32 x y z g.rounding g.flushIn g.flushOut g.ieee
      if halfOut then
        let value := if g.flushOut && value &&& 0x7c00 == 0 then value &&& 0x8000 else value
        writeHalf d[i] (value.setWidth 16) (if mode &&& aluHighD != 0 then 16 else 0)
      else
        let value := scaleOmodF32Bits value omod g.rounding
        if clamp then clampF32Bits value g.dx10ClampOff else value

/-- The gfx10 Wave32 entries: `interpGfx10` with the gfx11 Wave32 mixed FMA entries.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:331-337 @ e74d2436 -/
def interpGfx10Entry (stage : InterpStage) (qualified unfused : Bool) (flags mode : BitVec 64)
    (exec : BitVec 32) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  interpGfx10 stage qualified unfused (fun dst => Fp.Mixed.mixedFmaEntry dst .gfx11) flags mode
    exec d a b c

/-- The gfx10 Wave64 entries: `interpGfx10` with the gfx11 Wave64 mixed FMA entries.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:339-345 @ e74d2436 -/
def interpGfx10EntryWave64 (stage : InterpStage) (qualified unfused : Bool)
    (flags mode exec : BitVec 64) (d a b c : Vgpr 64) : Except RjError (Vgpr 64) :=
  interpGfx10 stage qualified unfused (fun dst => Fp.Mixed.mixedFmaEntryWave64 dst .gfx11) flags
    mode exec d a b c

/-! ## Examples -/

/-- The unfused gfx1010 model: product rounding and flushing, IEEE zero signs, NaN quieting. -/
theorem unfusedMadF32Gfx1010_examples :
    unfusedMadF32Gfx1010 0x3f800000 0x3f800000 0x3f800000 .nearestEven false = 0x40000000 ∧
    unfusedMadF32Gfx1010 0x3f800001 0x3f800001 0xbf800000 .nearestEven false = 0x34800000 ∧
    unfusedMadF32Gfx1010 0x00800000 0x3f000000 0 .nearestEven false = 0 ∧
    unfusedMadF32Gfx1010 0x3f800000 0x3f800000 0xbf800000 .towardNeg false = 0x80000000 ∧
    unfusedMadF32Gfx1010 0x7f800001 0 0 .nearestEven true = 0x7fc00001 ∧
    unfusedMadF32Gfx1010 0x00000001 0x7f800000 0 .nearestEven false = 0xffc00000 := by
  decide +kernel

end RjArith.Amdgpu.Graphics
