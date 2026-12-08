-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Basic

/-!
# Normalized conversions: FP32/FP16 to SNORM16/UNORM16

The kernels of `src/conversion/normalized.cpp` at CPU level 0, Wave32 and Wave64:
`V_CVT_PK_NORM_{I16,U16}_F32`, `V_CVT_PK_NORM_{I16,U16}_F16` and `V_CVT_NORM_{I16,U16}_F16`.
`normalized` is the per-element model: the source (an FP16 half, widened exactly, with the
FP16 input flush when enabled, or FP32 bits) after ABS and NEG, NaN giving 0, clamped to
`[0, 1]` or `[-1, 1]`, multiplied exactly by 65535 or 32767 (the upstream `double` product is
exact) and rounded to the nearest integer, ties to even (`floor` plus the fraction test).
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float

/-- The shapes of the normalized conversions (`NormalizedForm`): two FP32 sources, two FP16
halves, or one FP16 half into a destination half.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.h:13 @ e74d2436 -/
inductive NormForm where
  | packedFloat
  | packedHalf
  | half
  deriving DecidableEq, Repr

/-- One normalized element (`normalized<Unsigned, Half>`), zero-extended. `mode` holds the
element's controls at operand A's positions (`ALU_ABS_A`, `ALU_NEG_A`, `ALU_HIGH_A`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:20-49 @ e74d2436 -/
def normalized (unsigned half : Bool) (raw : BitVec 32) (mode : BitVec 64) (flushInput : Bool) :
    BitVec 32 :=
  let value : Value :=
    if half then
      let bits : BitVec 16 := (raw >>> (if mode &&& aluHighA != 0 then 16 else 0)).setWidth 16
      let bits := if flushInput && bits &&& 0x7fff < 0x400 then bits &&& 0x8000 else bits
      Format.f16.decode bits
    else Format.f32.decode raw
  let sign (neg : Bool) : Bool :=
    let neg := if mode &&& aluAbsA != 0 then false else neg
    if mode &&& aluNegA != 0 then !neg else neg
  let lower : Exact := if unsigned then Exact.zero else Exact.pow2 0 true
  let one : Exact := Exact.pow2 0
  let clamp (x : Exact) : Exact :=
    if x.cmp lower == .lt then lower else if x.cmp one == .gt then one else x
  let scaled (x : Exact) : BitVec 32 :=
    let p := Exact.mul (clamp x) ⟨false, if unsigned then 65535 else 32767, 0⟩
    let m := BitVec.ofNat 32 (roundMag .nearestEven p.neg p.sig p.exp 0).1
    (if p.neg then -m else m) &&& 0xffff
  match value with
  | .nan .. => 0
  | .inf neg => scaled (Exact.pow2 0 (sign neg))
  | .finite x => scaled { x with neg := sign x.neg }

/-- `convert<Unsigned, Form, true>` below DPP routing (every entry instantiates `AcceptExact`):
validation (only IEEE mode and the denormal flushes are accepted), FP status unsupported, the
EXEC-masked loop. A unary result goes to the half `ALU_HIGH_D` selects, preserving the other
half, or zero-extends (`preserveHalf` false without `ALU_HIGH_D`); packed results put source B
(controls shifted by one) in the high half.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:53-123 @ e74d2436 -/
def normCore (unsigned : Bool) (form : NormForm) (preserveHalf : Bool) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let unary := form == .half
  let half := form != .packedFloat
  let known : BitVec 64 := aluAbsA ||| aluNegA ||| aluClamp ||| (if half then aluHighA else 0) |||
    (if unary then aluHighD ||| aluOmodMask
     else aluAbsB ||| aluNegB ||| (if half then aluHighB else 0))
  validate flags (inst &&& ~~~known) (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return Result.unchanged #v[d]
  let flushInput := half && flags &&& fpFlushInputDenormals != 0
  let shift := if inst &&& aluHighD != 0 then 16 else 0
  let out := Vgpr.mapExec exec d fun i =>
    let low := normalized unsigned half a[i] inst flushInput
    if unary then
      if preserveHalf || shift != 0 then (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (low <<< shift)
      else low
    else low ||| (normalized unsigned half b[i] (inst >>> 1) flushInput <<< 16)
  return ⟨#v[out], exec⟩

/-- `convert<Unsigned, Form, true>` on one Wave32 (DPP routes source A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:53-62 @ e74d2436 -/
def normW32 (unsigned : Bool) (form : NormForm) (preserveHalf : Bool) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b : Vgpr 32) : Except RjError (Result 32 1) :=
  Dpp.dispatch exec inst a fun inst exec a => normCore unsigned form preserveHalf flags inst exec d a b

/-- `convert_wave64<Unsigned, Form, true>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:127-152 @ e74d2436 -/
def normW64 (unsigned : Bool) (form : NormForm) (preserveHalf : Bool) (flags inst : BitVec 64)
    (exec : BitVec 64) (d a b : Vgpr 64) : Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e =>
    normW32 unsigned form preserveHalf flags inst e (d.half h) (a.half h) (b.half h)

/-- The `_gfx12` prologue (packed FP16): Compatibility resolves to strict, FP status
unsupported.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:185-216 @ e74d2436 -/
def entryNormGfx12 (flags inst : BitVec 64) : Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return (flags, inst, true)

/-- The unsuffixed prologue: Compatibility resolves to strict; packed FP16 rejects FP status and
forwards to the `_gfx12` entry.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:158-180 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:220-240 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:331-392 @ e74d2436 -/
def entryNormRdna3 (form : NormForm) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  let flags ← resolveAndValidate flags semStrict
  if form == .packedHalf then
    if reportsFpStatus flags then throw .unsupportedFpStatus
    entryNormGfx12 flags inst
  else return (flags, inst, true)

/-- The `_gfx942` prologue: the unary FP16 form resolves to strict and zero-extends low-half
results; the packed forms forward to the unsuffixed entries.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:397-440 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:644-695 @ e74d2436 -/
def entryNormGfx942 (form : NormForm) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  if form == .half then return (← resolveAndValidate flags semStrict, inst, false)
  else entryNormRdna3 form flags inst

/-- The prologue of a normalized entry point of target `t`: `_gfx950` forwards to `_gfx942`;
`_gfx10` is `loose_only` (a status operand for packed FP16) before the `_gfx942` entry;
`_gfx1250` is `loose_only` before the `_gfx12` entry (packed FP16, with a status operand) or the
unsuffixed one.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:445-835 @ e74d2436 -/
def entryNorm (t : Target) (form : NormForm) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64 × Bool) := do
  match t with
  | .gfx12 => entryNormGfx12 flags inst
  | .rdna3 => entryNormRdna3 form flags inst
  | .gfx942 | .gfx950 => entryNormGfx942 form flags inst
  | .gfx10 => entryNormGfx942 form (← looseOnly flags (form == .packedHalf)) inst
  | .gfx1250 =>
    if form == .packedHalf then entryNormGfx12 (← looseOnly flags true) inst
    else entryNormRdna3 form (← looseOnly flags false) inst

/-- A normalized entry point, Wave32 (`b` is unused by the unary form).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:158-835 @ e74d2436 -/
def cvtNormW32 (t : Target) (unsigned : Bool) (form : NormForm) (flags inst : BitVec 64)
    (exec : BitVec 32) (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let (flags, inst, preserve) ← entryNorm t form flags inst
  normW32 unsigned form preserve flags inst exec d a b

/-- A normalized entry point, Wave64 (`b` is unused by the unary form).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/normalized.cpp:158-835 @ e74d2436 -/
def cvtNormW64 (t : Target) (unsigned : Bool) (form : NormForm) (flags inst : BitVec 64)
    (exec : BitVec 64) (d a b : Vgpr 64) : Except RjError (Result 64 1) := do
  let (flags, inst, preserve) ← entryNorm t form flags inst
  normW64 unsigned form preserve flags inst exec d a b

end RjArith.Amdgpu.Conversion
