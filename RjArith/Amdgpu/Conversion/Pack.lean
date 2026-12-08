-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Basic

/-!
# Integer conversions and packing

The kernels of `src/conversion/{integer_conversion,pack,nibble_pack,packed_conversion}.cpp` at
CPU level 0, Wave32 and Wave64: 16-bit sign and zero extension and saturating 32-to-16-bit
packing (`V_CVT_I32_I16`, `V_CVT_U32_U16`, `V_CVT_PK_{I16_I32,U16_U32}`), saturating INT16-to-U8
packing and FP16 half selection (`V_SAT_PK_U8_I16`, `V_PACK_B32_F16`), nibble packing
(`V_SAT_PK4_{I4_I8,U4_U8}`), and pairwise FP32 packing into round-toward-zero FP16 or saturated
16-bit integers (`V_CVT_PK_RTZ_F16_F32`, `V_CVT_PK_{I16,U16}_F32`).
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float RjArith.Float.Convert

/-! ## `integer_conversion.cpp` -/

/-- Saturate a 32-bit integer to 16 bits (`narrow<Unsigned>`): unsigned clamps to 65535;
signed keeps values in `[-32768, 32767]` (low half) and saturates by sign otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:19-28 @ e74d2436 -/
def narrowInt (unsigned : Bool) (raw : BitVec 32) : BitVec 32 :=
  if unsigned then (if raw.toNat > 65535 then 65535 else raw)
  else if (raw + 32768).toNat > 65535 then (if raw >>> 31 != 0 then 0x8000 else 0x7fff)
  else raw &&& 0xffff

/-- `convert<Unsigned, Packed>` below DPP routing: validation (only `ALU_HIGH_A` for the
16-bit sources, no guest FP controls), the EXEC-masked loop.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:41-77 @ e74d2436 -/
def intCore (unsigned packed : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (Result 32 1) := do
  validate flags (inst &&& ~~~(if packed then 0 else aluHighA))
  if exec == 0 then return Result.unchanged #v[d]
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    if packed then narrowInt unsigned a[i] ||| (narrowInt unsigned b[i] <<< 16)
    else
      let half := (a[i] >>> (if inst &&& aluHighA != 0 then 16 else 0)) &&& 0xffff
      if unsigned then half else (half ^^^ 0x8000) - 0x8000], exec⟩

/-- `convert<Unsigned, Packed>` on one Wave32 (DPP routes source A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:32-40 @ e74d2436 -/
def intW32 (unsigned packed : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (Result 32 1) :=
  Dpp.dispatch exec inst a fun inst exec a => intCore unsigned packed flags inst exec d a b

/-- `convert_wave64<Unsigned, Packed>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:82-106 @ e74d2436 -/
def intW64 (unsigned packed : Bool) (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e =>
    intW32 unsigned packed flags inst e (d.half h) (a.half h) (b.half h)

/-- An integer conversion entry point, Wave32: Compatibility resolves to strict (`b` is unused
by the 16-bit sources).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:112-154 @ e74d2436 -/
def cvtIntW32 (unsigned packed : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  intW32 unsigned packed (← resolveAndValidate flags semStrict) inst exec d a b

/-- An integer conversion entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/integer_conversion.cpp:158-200 @ e74d2436 -/
def cvtIntW64 (unsigned packed : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Result 64 1) := do
  intW64 unsigned packed (← resolveAndValidate flags semStrict) inst exec d a b

/-! ## `pack.cpp` -/

/-- A signed 16-bit value clamped to `[0, 255]`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:67-70 @ e74d2436 -/
def satU8 (raw : BitVec 32) : BitVec 32 :=
  if raw &&& 0x8000 != 0 then 0 else if raw.toNat > 255 then 255 else raw

/-- One `V_PACK_B32_F16` half: the selected half of `raw`, FP16 input flushing (keeping the
sign), quieting of a NaN, then ABS and NEG at operand A's positions of `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:79-106 @ e74d2436 -/
def packHalf (raw : BitVec 32) (mode : BitVec 64) (flushIn quietNaN : Bool) : BitVec 32 :=
  let x := (raw >>> (if mode &&& aluHighA != 0 then 16 else 0)) &&& 0xffff
  let x := if flushIn && x &&& 0x7fff < 0x400 then x &&& 0x8000 else x
  let x := if quietNaN && x &&& 0x7fff > 0x7c00 then x ||| 0x200 else x
  let x := if mode &&& aluAbsA != 0 then x &&& 0x7fff else x
  if mode &&& aluNegA != 0 then x ^^^ 0x8000 else x

/-- `run<Saturate>` below DPP routing: validation (`ALU_HIGH_D` and CLAMP for saturation; half
selection, ABS and NEG of both sources, IEEE mode and the denormal flushes for packing), the
EXEC-masked loop. Saturated bytes go to the half `ALU_HIGH_D` selects, preserving the other half,
or zero-extend (`preserveHalf` false without `ALU_HIGH_D`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:30-115 @ e74d2436 -/
def packCore (saturate quietNaN preserveHalf : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let known : BitVec 64 := if saturate then aluHighD ||| aluClamp
    else aluHighA ||| aluHighB ||| aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB
  validate flags (inst &&& ~~~known)
    (if saturate then 0 else fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if exec == 0 then return Result.unchanged #v[d]
  let flushIn := flags &&& fpFlushInputDenormals != 0
  let shift := if inst &&& aluHighD != 0 then 16 else 0
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    if saturate then
      let packed := satU8 (a[i] &&& 0xffff) ||| (satU8 (a[i] >>> 16) <<< 8)
      if preserveHalf || shift != 0 then
        (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (packed <<< shift)
      else packed
    else packHalf a[i] inst flushIn quietNaN ||| (packHalf b[i] (inst >>> 1) flushIn quietNaN <<< 16)],
    exec⟩

/-- `run<Saturate>` on one Wave32 (DPP routes source A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:19-29 @ e74d2436 -/
def packW32 (saturate quietNaN preserveHalf : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) :=
  Dpp.dispatch exec inst a fun inst exec a =>
    packCore saturate quietNaN preserveHalf flags inst exec d a b

/-- `run_wave64<Saturate>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:120-145 @ e74d2436 -/
def packW64 (saturate quietNaN preserveHalf : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e =>
    packW32 saturate quietNaN preserveHalf flags inst e (d.half h) (a.half h) (b.half h)

/-- The prologue of `V_SAT_PK_U8_I16` of target `t` (`.rdna3` unsuffixed or `.gfx942`):
Compatibility resolves to strict; `_gfx942` zero-extends low-half results. Returns the flags,
NaN quieting and half preservation of `run<true>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:151-158 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:253-273 @ e74d2436 -/
def entrySatPk (t : Target) (flags : BitVec 64) : Except RjError (BitVec 64 × Bool × Bool) := do
  return (← resolveAndValidate flags semStrict, true, t != .gfx942)

/-- The prologue of `V_PACK_B32_F16` of target `t`: `_gfx12` resolves to strict and rejects FP
status, quieting NaNs; unsuffixed also validates the guest FP controls and quiets NaNs only in
IEEE mode; `_gfx942`/`_gfx950` forward to unsuffixed; `_gfx10` and `_gfx1250` are `loose_only`
before `_gfx942` and `_gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:163-351 @ e74d2436 -/
def entryPackB32 (t : Target) (flags : BitVec 64) : Except RjError (BitVec 64 × Bool × Bool) := do
  let gfx12 (flags : BitVec 64) : Except RjError (BitVec 64 × Bool × Bool) := do
    let flags ← resolveAndValidate flags semStrict
    if reportsFpStatus flags then throw .unsupportedFpStatus
    return (flags, true, true)
  let rdna3 (flags : BitVec 64) : Except RjError (BitVec 64 × Bool × Bool) := do
    let flags ← resolveAndValidate flags semStrict
    if reportsFpStatus flags then throw .unsupportedFpStatus
    validate flags 0 (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
    return (flags, flags &&& fpIeeeMode != 0, true)
  match t with
  | .gfx12 => gfx12 flags
  | .gfx1250 => gfx12 (← looseOnly flags true)
  | .gfx10 => rdna3 (← looseOnly flags true)
  | _ => rdna3 flags

/-- A `V_SAT_PK_U8_I16` (`saturate`) or `V_PACK_B32_F16` entry point, Wave32 (`b` is unused by
saturation).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:151-351 @ e74d2436 -/
def cvtPackW32 (t : Target) (saturate : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let (flags, quiet, preserve) ← if saturate then entrySatPk t flags else entryPackB32 t flags
  packW32 saturate quiet preserve flags inst exec d a b

/-- A `V_SAT_PK_U8_I16` (`saturate`) or `V_PACK_B32_F16` entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/pack.cpp:179-351 @ e74d2436 -/
def cvtPackW64 (t : Target) (saturate : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Result 64 1) := do
  let (flags, quiet, preserve) ← if saturate then entrySatPk t flags else entryPackB32 t flags
  packW64 saturate quiet preserve flags inst exec d a b

/-! ## `nibble_pack.cpp` -/

/-- Four bytes of `raw` saturated to nibbles (signed `[-8, 7]` or unsigned `[0, 15]`) and packed
into a halfword.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/nibble_pack.cpp:64-74 @ e74d2436 -/
def nibbles (signed : Bool) (raw : BitVec 32) : BitVec 32 :=
  (List.range 4).foldl (init := 0) fun packed e =>
    let v := ((raw >>> (8 * e)) &&& 0xff).toNat
    let n : Nat := if signed then
        (if v ≥ 128 then (if v < 248 then 8 else v - 240) else min v 7)
      else min v 15
    packed ||| (BitVec.ofNat 32 n <<< (4 * e))

/-- `run<32, Signed>` below DPP routing: validation (`ALU_HIGH_D` and CLAMP, no guest FP
controls), the EXEC-masked loop inserting the nibbles into the half `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/nibble_pack.cpp:43-79 @ e74d2436 -/
def nibbleCore (signed : Bool) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  validate flags (inst &&& ~~~(aluHighD ||| aluClamp))
  if exec == 0 then return Result.unchanged #v[d]
  let shift := if inst &&& aluHighD != 0 then 16 else 0
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    (d[i] &&& ~~~((0xffff : BitVec 32) <<< shift)) ||| (nibbles signed a[i] <<< shift)], exec⟩

/-- `run<32, Signed>`: Compatibility resolves to strict (its validation is `validate`'s), then
DPP routing of source A recurses with the low 32 control bits.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/nibble_pack.cpp:13-23 @ e74d2436 -/
def nibbleW32 (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) :=
  let flags := resolveCompatibility flags semStrict
  Dpp.dispatch exec mode a fun mode exec a => nibbleCore signed flags mode exec d a

/-- `run<64, Signed>`: with DPP, the Wave32 run validates with EXEC 0 and runs on both halves
(`Dpp.halfWaveFlags`); without DPP the 64-lane loop equals the two Wave32 halves, so the same
template applies.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/nibble_pack.cpp:13-80 @ e74d2436 -/
def nibbleW64 (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Result 64 1) :=
  wave64Dpp exec mode #v[d] fun h mode e => nibbleW32 signed flags mode e (d.half h) (a.half h)

/-! ## `packed_conversion.cpp` -/

/-- The pairwise FP32 conversions (`PackedConversion`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.h:13 @ e74d2436 -/
inductive PackedOp where
  | halfRtz
  | signed
  | unsigned
  deriving DecidableEq, Repr

/-- The FP16 policy of `narrow<HalfRtz>`: the guest controls with the rounding forced toward
zero, through `float_policy` without instruction controls (input flushing, output flushing as
tiny-result flushing, `FP16_OVFL` saturation, no output modifiers).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:29-32 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:22-39 @ e74d2436 -/
def halfRtzPolicy (flags : BitVec 64) : ToFloat :=
  let g := GuestFp.ofFlags ((flags &&& ~~~fpRoundMask) ||| fpRoundZero)
  floatPolicy g 0 g.fp16Ovfl

/-- One packed element (`narrow<Op>`): ABS and NEG at operand A's positions of `mode`, then
FP16 by `rtz` (the call's `halfRtzPolicy`, built once per call), or the `float` truncated toward
zero and saturated to a 16-bit integer (NaN gives 0, unsigned clamps values not above 0 to 0).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:20-44 @ e74d2436 -/
def packedNarrow (op : PackedOp) (rtz : ToFloat) (raw : BitVec 32) (mode : BitVec 64) :
    BitVec 32 :=
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  let raw := if mode &&& aluNegA != 0 then raw ^^^ 0x80000000 else raw
  match op with
  | .halfRtz =>
    let r : BitVec 16 := rtz.float .f32 .f16 raw
    r.setWidth 32
  | .signed => f32ToInteger true 16 .towardZero .zero raw &&& 0xffff
  | .unsigned => f32ToInteger false 16 .towardZero .zero raw &&& 0xffff

/-- SDWA finalization of one FP16 field (`sdwa_finalize_f16`): with OMOD a result without
exponent becomes `+0`, then CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/common/sdwa_output.h:96-104 @ e74d2436 -/
def sdwaFinalizeF16 (p : OutputPolicy) (bits : BitVec 32) : BitVec 32 :=
  let h : BitVec 16 := bits.setWidth 16
  let h := if p.omod != 0 && h &&& 0x7c00 == 0 then 0 else h
  (p.clampBits .f16 h).setWidth 32

/-- `convert<Op, true, AllowSdwa>` below DPP routing: validation (ABS/NEG of both sources,
CLAMP, OMOD for FP16, SDWA when allowed; DX10 clamp only with SDWA), SDWA under exact semantics
unsupported, FP status unsupported, the RDNA3 OMOD gate for SDWA, then the EXEC-masked loop
packing source A (low) and source B (controls shifted by one), each half SDWA-finalized.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:61-118 @ e74d2436 -/
def packedCore (op : PackedOp) (allowSdwa : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let sdwa := inst &&& cvtSdwa != 0
  let known : BitVec 64 := aluAbsA ||| aluAbsB ||| aluNegA ||| aluNegB ||| aluClamp |||
    (if op == .halfRtz then aluOmodMask else 0) ||| (if allowSdwa then cvtSdwa else 0)
  validate flags (inst &&& ~~~known)
    (fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
      (if allowSdwa && sdwa then fpDx10ClampOff else 0))
  if sdwa && strictOrAbove flags then throw .unsupportedSemantics
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let g := GuestFp.ofFlags flags
  let inst := if sdwa then rdna3OutputModifiers g inst else inst
  if exec == 0 then return Result.unchanged #v[d]
  let output := sdwaOutputPolicy g (inst &&& 0xffffffff)
  let rtz := halfRtzPolicy flags
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    let r := packedNarrow op rtz a[i] inst ||| (packedNarrow op rtz b[i] (inst >>> 1) <<< 16)
    if sdwa then sdwaFinalizeF16 output (r &&& 0xffff) ||| (sdwaFinalizeF16 output (r >>> 16) <<< 16)
    else r], exec⟩

/-- `convert<Op, true, AllowSdwa>` on one Wave32: DPP with SDWA is invalid; DPP routes source A.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:48-60 @ e74d2436 -/
def packedW32 (op : PackedOp) (allowSdwa : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  if inst >>> 32 != 0 && inst &&& cvtSdwa != 0 then throw .invalidFlags
  Dpp.dispatch exec inst a fun inst exec a => packedCore op allowSdwa flags inst exec d a b

/-- `convert_wave64<Op, true, AllowSdwa>`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:123-144 @ e74d2436 -/
def packedW64 (op : PackedOp) (allowSdwa : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Result 64 1) :=
  wave64Dpp exec inst #v[d] fun h inst e =>
    packedW32 op allowSdwa flags inst e (d.half h) (a.half h) (b.half h)

/-- The prologue of a pairwise conversion of target `t`, returning the flags and whether SDWA
is accepted. `_gfx12`: strict resolution, FP status unsupported. Unsuffixed RTZ: resolution to
loose for SDWA (else strict), FP status unsupported, SDWA accepted; unsuffixed I16/U16: strict
resolution and FP status before `_gfx12`. `_gfx1250`: `loose_only` before `_gfx12`. RTZ
`_gfx942`/`_gfx950`: SDWA invalid, then unsuffixed; `_gfx10`: `loose_only` before `_gfx942`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:152-496 @ e74d2436 -/
def entryPacked (t : Target) (op : PackedOp) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × Bool) := do
  let gfx12 (flags : BitVec 64) : Except RjError (BitVec 64 × Bool) := do
    let flags ← resolveAndValidate flags semStrict
    if reportsFpStatus flags then throw .unsupportedFpStatus
    return (flags, false)
  let rdna3 (flags : BitVec 64) : Except RjError (BitVec 64 × Bool) := do
    let sdwa := op == .halfRtz && inst &&& cvtSdwa != 0
    let flags ← resolveAndValidate flags (if sdwa then semLoose else semStrict)
    if reportsFpStatus flags then throw .unsupportedFpStatus
    if op == .halfRtz then return (flags, true) else gfx12 flags
  let gfx942 (flags : BitVec 64) : Except RjError (BitVec 64 × Bool) := do
    if inst &&& cvtSdwa != 0 then throw .invalidFlags
    rdna3 flags
  match t with
  | .gfx12 => gfx12 flags
  | .gfx1250 => gfx12 (← looseOnly flags true)
  | .rdna3 => rdna3 flags
  | .gfx942 | .gfx950 => gfx942 flags
  | .gfx10 => gfx942 (← looseOnly flags true)

/-- A pairwise conversion entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:152-496 @ e74d2436 -/
def cvtPackedW32 (t : Target) (op : PackedOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (Result 32 1) := do
  let (flags, allowSdwa) ← entryPacked t op flags inst
  packedW32 op allowSdwa flags inst exec d a b

/-- A pairwise conversion entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/packed_conversion.cpp:207-496 @ e74d2436 -/
def cvtPackedW64 (t : Target) (op : PackedOp) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (Result 64 1) := do
  let (flags, allowSdwa) ← entryPacked t op flags inst
  packedW64 op allowSdwa flags inst exec d a b

end RjArith.Amdgpu.Conversion
