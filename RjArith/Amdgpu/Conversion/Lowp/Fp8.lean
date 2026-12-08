-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Policy
import RjArith.Amdgpu.Conversion.Lowp.Encoding

/-!
# FP8/BF8 conversions (unscaled)

The kernels of `src/conversion/fp8_conversion.cpp` (FP8/BF8 widening to FP32 or FP16, single and
packed) and `src/conversion/fp8_narrow.cpp` (FP32/FP16 narrowing to FP8/BF8 with nearest-even or
stochastic rounding) at CPU level 0, Wave32 and Wave64:

- `widenWave32`/`widenWave64` are `convert<Bf8, Packed, Half>`/`convert_wave64`: DPP routing of A
  (packed forms reject DPP), validation of the accepted controls, then per lane the selected byte
  (CVT_BYTE) or half (HIGH_A) widened by `widenCode` under a `WidenPolicy` (gfx12 and gfx950
  canonicalize every NaN to `0xffc00000`, gfx942 decodes FNUZ, the OCP policy keeps the NaN's sign,
  gfx1250 selects E5M3 under CLAMP), and for FP16 destinations `float_to_f16` with FP16_OVFL
  saturation into the low or HIGH_D half;
- `narrowWave32`/`narrowWave64` are `convert<Bf8, Stochastic, Half>`/`convert_wave64` of the
  narrowing: DPP routing of A, the FP16 source-modifier rewrites, validation (gfx950 accepts output
  flushing), then per lane ABS/NEG on the FP32 (or widened FP16) sources and
  `RjArith.Float.Narrow.narrowFp8` under the policy: packed forms write two bytes into the low or
  HIGH_D half, stochastic forms one CVT_BYTE byte with B as the seed;
- `NarrowEntry` and `narrowEntry`/`narrowEntryWave64` are the entry prologues: Compatibility
  resolves to strict, the gfx1250 and FP16 FP8 forms select E5M3 under CLAMP, and the CDNA
  entries drop ignored modifiers (`cdnaNarrowMode`).

Every computation is exact in every mode (these entries have no loose model; Loose runs the same
code), so mirrors free NaNs only as the inventory's NaN freedom says.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:1-147 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:1-143 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.Lowp.Fp8
open RjArith RjArith.Float RjArith.Float.Narrow
open RjArith.Float.Half (f16ToF32 fp8ToF32)

/-! ## Widening -/

/-- Encoding and NaN policy of FP8/BF8 widening (`Fp8WidenPolicy`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.h:13-14 @ e74d2436 -/
inductive WidenPolicy where
  | gfx12
  | gfx942
  | gfx950
  | ocpSignedNan
  | gfx1250
  | e5m3
  deriving DecidableEq, Repr

/-- The source format a policy decodes: E5M3, FNUZ on gfx942, OCP E4M3/E5M2 otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:70-88 @ e74d2436 -/
def WidenPolicy.format (p : WidenPolicy) (bf8 : Bool) : Format :=
  match p with
  | .e5m3 => Lowp.e5m3
  | .gfx942 => if bf8 then .bf8E5M2Fnuz else .fp8E4M3Fnuz
  | _ => if bf8 then .bf8E5M2 else .fp8E4M3

/-- The `widen` lambda of `convert`: the low byte of `code` widened to FP32 under the policy
(OCP FP8/BF8 by `fp8ToF32`, FNUZ and E5M3 by `toF32`). Finite values and infinities are exact;
NaNs become `0xffc00000` on gfx12 and gfx950 (RX 9070 and MI350X canonicalize either sign) and
the quiet NaN of their sign otherwise (FNUZ `0x80` and E5M3 `0xff` included).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:69-89 @ e74d2436 -/
def widenCode (p : WidenPolicy) (bf8 : Bool) (code : BitVec 32) : BitVec 32 :=
  let r := match p with
    | .gfx942 | .e5m3 => toF32 (p.format bf8) code
    | _ => fp8ToF32 bf8 (code.setWidth 8)
  if (p == .gfx12 || p == .gfx950) && r &&& 0x7fffffff > 0x7f800000 then 0xffc00000 else r

/-- The instruction controls a widening accepts: HIGH_A (packed) or CVT_BYTE (single), CLAMP for
the gfx1250 policy, and for FP16 destinations HIGH_D plus the ignored ABS/NEG/OMOD/CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:35-39 @ e74d2436 -/
def widenKnown (packed half : Bool) (p : WidenPolicy) : BitVec 64 :=
  (if packed then aluHighA else cvtByte3) ||| (if p == .gfx1250 then aluClamp else 0) |||
    (if half then aluHighD ||| aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp else 0)

/-- The destination words of one lane: `r` FP32 words (the selected byte, and the next byte of
a packed pair), or one word holding the FP16 result(s): both halves for packed forms, the low or
HIGH_D half for single forms with the other half of `old` kept.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:66-110 @ e74d2436 -/
def widenLane (r : Nat) (bf8 packed half ovfl : Bool) (p : WidenPolicy) (shift dShift : Nat)
    (old a : BitVec 32) : Vector (BitVec 32) r :=
  let raw := a >>> shift
  if half then
    let value := (Half.floatToF16 (widenCode p bf8 raw) ovfl).setWidth 32
    let word :=
      if packed then
        value ||| ((Half.floatToF16 (widenCode p bf8 (raw >>> 8)) ovfl).setWidth 32 <<< 16)
      else (old &&& ~~~((0xffff : BitVec 32) <<< dShift)) ||| (value <<< dShift)
    Vector.replicate r word
  else Vector.ofFn fun k => widenCode p bf8 (raw >>> (8 * k.val))

/-- `convert<Bf8, Packed, Half>` of `fp8_conversion.cpp` on one Wave32: with DPP bits, packed
forms are `INVALID_FLAGS` and single forms run through `execute_dpp` (A routed); validate the
accepted controls (`widenKnown`) and the guest flags; an empty EXEC changes nothing; the gfx1250
policy becomes E5M3 under CLAMP and OCP otherwise; then every active lane gets `widenLane`. `r`
is the destination's VGPR count: 2 for packed FP32, else 1.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:20-119 @ e74d2436 -/
def widenWave32 (r : Nat) (bf8 packed half : Bool) (policy : WidenPolicy) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (d : Vector (Vgpr 32) r) (a : Vgpr 32) :
    Except RjError (Result 32 r) :=
  let body (mode : BitVec 64) (exec : BitVec 32) (a : Vgpr 32) : Except RjError (Result 32 r) := do
    validate flags (mode &&& ~~~(widenKnown packed half policy))
    if exec == 0 then return .unchanged d
    let p : WidenPolicy :=
      if policy == .gfx1250 then (if mode &&& aluClamp != 0 then .e5m3 else .ocpSignedNan)
      else policy
    let shift := if packed then (if mode &&& aluHighA != 0 then 16 else 0) else 8 * cvtByte mode
    let dShift := if mode &&& aluHighD != 0 then 16 else 0
    let g := GuestFp.ofFlags flags
    let ovfl := g.fp16Ovfl
    let lanes := Vector.ofFn fun lane : Fin 32 =>
      widenLane r bf8 packed half ovfl p shift dShift (regLane d 0 lane) a[lane]
    return ⟨Vector.ofFn fun k => Vgpr.mapExec exec d[k] fun lane => lanes[lane][k], exec⟩
  if mode >>> 32 != 0 then
    if packed then .error .invalidFlags
    else Dpp.execute exec mode a (body (mode &&& 0xffffffff))
  else body mode exec a

/-- `convert_wave64` of `fp8_conversion.cpp`: validate with an empty EXEC, then the two Wave32
halves with their own DPP16 rows (`wave64Dpp`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:121-145 @ e74d2436 -/
def widenWave64 (r : Nat) (bf8 packed half : Bool) (policy : WidenPolicy) (flags : BitVec 64)
    (exec : BitVec 64) (mode : BitVec 64) (d : Vector (Vgpr 64) r) (a : Vgpr 64) :
    Except RjError (Result 64 r) :=
  wave64Dpp exec mode d fun h m e =>
    widenWave32 r bf8 packed half policy flags e m (halves d h) (a.half h)

/-! ## Narrowing -/

/-- The source-modifier rewrites of FP16 narrowing: stochastic forms convert the selected raw
half (ABS_A/NEG_A dropped); packed forms read both halves of A, so A's modifiers apply to both
(ABS_B/NEG_B replaced by ABS_A/NEG_A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:33-42 @ e74d2436 -/
def halfMode (stochastic : Bool) (mode : BitVec 64) : BitVec 64 :=
  if stochastic then mode &&& ~~~(aluAbsA ||| aluNegA)
  else (mode &&& ~~~(aluAbsB ||| aluNegB)) ||| (if mode &&& aluAbsA != 0 then aluAbsB else 0) |||
    (if mode &&& aluNegA != 0 then aluNegB else 0)

/-- The instruction controls a narrowing accepts: ABS_A/NEG_A, CVT_BYTE (stochastic) or
ABS_B/NEG_B/HIGH_D (packed), HIGH_A for FP16 sources.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:43-47 @ e74d2436 -/
def narrowKnown (stochastic half : Bool) : BitVec 64 :=
  aluAbsA ||| aluNegA ||| (if stochastic then cvtByte3 else aluAbsB ||| aluNegB ||| aluHighD) |||
    (if half then aluHighA else 0)

/-- ABS then NEG on FP32 bits, as the narrowing loop applies them.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:85-91 @ e74d2436 -/
def absNeg (abs neg : Bool) (x : BitVec 32) : BitVec 32 :=
  (if abs then x &&& 0x7fffffff else x) ^^^ (if neg then 0x80000000 else 0)

/-- One lane of the narrowing loop: FP16 sources widened (`f16_to_float`, the packed form's B is
A's high half, the stochastic form reads the low or HIGH_A half), ABS/NEG applied, A narrowed
(stochastic: seed B), for packed forms B narrowed to the next byte; the result replaces the
selected byte or half of the old destination word.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:73-95 @ e74d2436 -/
def narrowLane (bf8 stochastic half saturate flushOut : Bool) (policy : Fp8Policy)
    (mode : BitVec 64) (shift : Nat) (old a b : BitVec 32) : BitVec 32 :=
  let bv := if half && !stochastic then f16ToF32 ((a >>> 16).setWidth 16) else b
  let av :=
    if half then
      f16ToF32 ((a >>> (if stochastic && mode &&& aluHighA != 0 then 16 else 0)).setWidth 16)
    else a
  let av := absNeg (mode &&& aluAbsA != 0) (mode &&& aluNegA != 0) av
  let value :=
    narrowFp8 bf8 (if stochastic then .stochastic bv else .nearestEven) av saturate policy flushOut
  let value :=
    if stochastic then value
    else value ||| (narrowFp8 bf8 .nearestEven (absNeg (mode &&& aluAbsB != 0)
      (mode &&& aluNegB != 0) bv) saturate policy flushOut <<< 8)
  let selected : BitVec 32 := (if stochastic then 0xff else 0xffff) <<< shift
  (old &&& ~~~selected) ||| (value <<< shift)

/-- `convert<Bf8, Stochastic, Half>` of `fp8_narrow.cpp` on one Wave32: DPP routes A through
`execute_dpp`; the FP16 modifier rewrites (`halfMode`); validation (`narrowKnown`, gfx950 also
accepts FLUSH_OUTPUT_DENORMALS); an empty EXEC changes nothing; FP16_OVFL saturates FP32 sources;
then every active lane gets `narrowLane`. `b` is the packed form's second source or the stochastic
seed (unused by packed FP16 forms, which have none).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:20-102 @ e74d2436 -/
def narrowWave32 (bf8 stochastic half : Bool) (policy : Fp8Policy) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (d a b : Vgpr 32) : Except RjError (Result 32 1) :=
  let body (mode : BitVec 64) (exec : BitVec 32) (a : Vgpr 32) :
      Except RjError (Result 32 1) := do
    let mode := if half then halfMode stochastic mode else mode
    validate flags (mode &&& ~~~(narrowKnown stochastic half))
      (if policy == .gfx950 then fpFlushOutputDenormals else 0)
    if exec == 0 then return .unchanged #v[d]
    let g := GuestFp.ofFlags flags
    let saturate := !half && g.fp16Ovfl
    let flushOut := policy == .gfx950 && g.flushOut
    let shift :=
      if stochastic then 8 * cvtByte mode else if mode &&& aluHighD != 0 then 16 else 0
    return ⟨#v[Vgpr.mapExec exec d fun lane =>
      narrowLane bf8 stochastic half saturate flushOut policy mode shift d[lane] a[lane] b[lane]],
      exec⟩
  if mode >>> 32 != 0 then Dpp.execute exec mode a (body (mode &&& 0xffffffff))
  else body mode exec a

/-- `convert_wave64` of `fp8_narrow.cpp`: validate with an empty EXEC, then the two Wave32 halves
with their own DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:104-128 @ e74d2436 -/
def narrowWave64 (bf8 stochastic half : Bool) (policy : Fp8Policy) (flags : BitVec 64)
    (exec : BitVec 64) (mode : BitVec 64) (d a b : Vgpr 64) : Except RjError (Result 64 1) :=
  wave64Dpp exec mode #v[d] fun h m e =>
    narrowWave32 bf8 stochastic half policy flags e m (d.half h) (a.half h) (b.half h)

/-- `cdna_narrow_mode<Stochastic>`: CLAMP and OMOD are ignored; stochastic forms and the raw E5M3
path also ignore ABS_B/NEG_B (B is a seed or unused), and E5M3 ignores ABS_A/NEG_A.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:130-141 @ e74d2436 -/
def cdnaNarrowMode (stochastic : Bool) (mode : BitVec 64) (policy : Fp8Policy) : BitVec 64 :=
  let ignored := aluClamp ||| aluOmodMask |||
    (if stochastic || policy == .e5m3 then aluAbsB ||| aluNegB else 0) |||
    (if policy == .e5m3 then aluAbsA ||| aluNegA else 0)
  mode &&& ~~~ignored

/-- The policy choice of a narrowing entry point: its base policy, whether CLAMP selects E5M3
(gfx1250 and FP16-source FP8), and whether the CDNA modifier filter applies (every entry with an
explicit policy).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:145-651 @ e74d2436 -/
structure NarrowEntry where
  base : Fp8Policy
  clampE5m3 : Bool := false
  cdna : Bool := true
  deriving DecidableEq, Repr

/-- The entry's policy for `mode` (E5M3 under CLAMP where the entry allows it).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:465 @ e74d2436 -/
def NarrowEntry.policy (e : NarrowEntry) (mode : BitVec 64) : Fp8Policy :=
  if e.clampE5m3 && mode &&& aluClamp != 0 then .e5m3 else e.base

/-- The controls the entry hands to `convert` (`cdna_narrow_mode` where it applies).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:466-471 @ e74d2436 -/
def NarrowEntry.mode (e : NarrowEntry) (stochastic : Bool) (mode : BitVec 64) : BitVec 64 :=
  if e.cdna then cdnaNarrowMode stochastic mode (e.policy mode) else mode

/-- A Wave32 narrowing entry point: Compatibility resolves to strict, reserved modes are
rejected, then `narrowWave32` with the entry's policy and controls.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:417-431 @ e74d2436 -/
def narrowEntry (bf8 stochastic half : Bool) (e : NarrowEntry) (flags : BitVec 64)
    (exec : BitVec 32) (mode : BitVec 64) (d a b : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let flags ← resolveAndValidate flags semStrict
  narrowWave32 bf8 stochastic half (e.policy mode) flags exec (e.mode stochastic mode) d a b

/-- A Wave64 narrowing entry point (`narrowEntry` with `narrowWave64`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow.cpp:433-447 @ e74d2436 -/
def narrowEntryWave64 (bf8 stochastic half : Bool) (e : NarrowEntry) (flags : BitVec 64)
    (exec : BitVec 64) (mode : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Result 64 1) := do
  let flags ← resolveAndValidate flags semStrict
  narrowWave64 bf8 stochastic half (e.policy mode) flags exec (e.mode stochastic mode) d a b

/-! ## Examples -/

/-- Widening policies on NaN codes (gfx12 canonical negative, OCP keeps the sign, FNUZ `0x80`,
E5M3 `0xff`); FP32 narrowing of 1.0 with ABS/NEG; FP16 packed narrowing of (1.0, −2.0). -/
theorem fp8_examples :
    widenCode .gfx12 false 0x7f = 0xffc00000 ∧ widenCode .ocpSignedNan false 0x7f = 0x7fc00000 ∧
    widenCode .gfx942 false 0x80 = 0xffc00000 ∧ widenCode .e5m3 false 0xff = 0x7fc00000 ∧
    widenCode .gfx12 true 0x3c = 0x3f800000 ∧ widenCode .gfx942 true 0x40 = 0x3f800000 ∧
    narrowLane false false false false false .gfx12 aluNegA 0 0x12345678 0x3f800000 0x3f800000 =
      0x123438b8 ∧
    narrowLane false false true false false .ocp 0 16 0 0xc0003c00 0 = 0xc0380000 := by
  decide +kernel

/-! ## Lemmas -/

/-- Widening is exact: every non-NaN OCP E4M3 and E5M2 code (infinities included) widened to FP32
and narrowed back with the OCP policy (nearest even, no saturation) is the same code. -/
theorem widenCode_narrow_ocp : ∀ c, c < 256 → let x : BitVec 32 := BitVec.ofNat 32 c
    (x &&& 0x7f = 0x7f ∨
      narrowFp8 false .nearestEven (widenCode .ocpSignedNan false x) false .ocp = x) ∧
    (x &&& 0x7f > 0x7c ∨
      narrowFp8 true .nearestEven (widenCode .ocpSignedNan true x) false .ocp = x) := by
  decide +kernel

/-- Every FNUZ FP8 and BF8 code but the NaN `0x80` round-trips through the gfx942 widening and
the FNUZ narrowing. -/
theorem widenCode_narrow_fnuz : ∀ c, c < 256 → let x : BitVec 32 := BitVec.ofNat 32 c
    x = 0x80 ∨
      (narrowFp8 false .nearestEven (widenCode .gfx942 false x) false .fnuz = x ∧
       narrowFp8 true .nearestEven (widenCode .gfx942 true x) false .fnuz = x) := by
  decide +kernel

/-- Every unsigned E5M3 code but the NaN `0xff` round-trips through the E5M3 widening and
narrowing. -/
theorem widenCode_narrow_e5m3 : ∀ c, c < 255 → let x : BitVec 32 := BitVec.ofNat 32 c
    narrowFp8 false .nearestEven (widenCode .e5m3 false x) false .e5m3 = x := by
  decide +kernel

end RjArith.Amdgpu.Conversion.Lowp.Fp8
