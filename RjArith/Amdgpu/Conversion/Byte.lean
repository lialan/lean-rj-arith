-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Basic

/-!
# Byte conversions

The kernels of `src/conversion/byte_conversion.cpp` at CPU level 0, Wave32 and Wave64:
`V_CVT_F32_UBYTE{0..3}` (an unsigned byte to FP32), `V_CVT_OFF_F32_I4` (a signed nibble
divided by 16), `V_CVT_PK_U8_F32` (FP32 to a saturated byte inserted into a packed word) and
`V_CVT_PKACCUM_U8_F32`. The byte and nibble values are exact FP32 values; their OMOD and CLAMP
are the host `alu_output` (`RjArith.Amdgpu.aluOutput`).
-/
namespace RjArith.Amdgpu.Conversion
open RjArith RjArith.Float RjArith.Float.Convert

/-- The exact FP32 encoding of `value * 2^exp` (`float(byte)`, `float(nibble) * 0.0625f`). -/
def exactF32 (neg : Bool) (value : Nat) (exp : Int) : BitVec 32 :=
  (round .f32 {} ⟨neg, value, exp⟩).bits

/-- `convert<Byte>` below DPP routing: validation (OMOD and CLAMP accepted), the EXEC-masked
loop converting byte `byte` of source A with `alu_output`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:21-64 @ e74d2436 -/
def byteCore (byte : Nat) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  validate flags (inst &&& ~~~(aluOmodMask ||| aluClamp))
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if exec == 0 then return Result.unchanged #v[d]
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    aluOutput (exactF32 false ((a[i] >>> (8 * byte)) &&& 0xff).toNat 0) inst], exec⟩

/-- `convert<Byte>` on one Wave32 (DPP routes source A).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:21-29 @ e74d2436 -/
def byteW32 (byte : Nat) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) :=
  Dpp.dispatch exec inst a fun inst exec a => byteCore byte flags inst exec d a

/-- The nibble loop of `rj_arith_v_cvt_off_f32_i4_w32_gfx12` below its DPP recursion: the same
validation as `byteCore`, then the signed low nibble of source A times 1/16 with `alu_output`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:131-165 @ e74d2436 -/
def offI4Core (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  validate flags (inst &&& ~~~(aluOmodMask ||| aluClamp))
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if exec == 0 then return Result.unchanged #v[d]
  return ⟨#v[Vgpr.mapExec exec d fun i =>
    let nibble := (a[i] &&& 15).toNat
    let value := if nibble ≥ 8 then exactF32 true (16 - nibble) (-4) else exactF32 false nibble (-4)
    aluOutput value inst], exec⟩

/-- `rj_arith_v_cvt_off_f32_i4_w32_gfx12`: Compatibility resolves to strict, then DPP routing
of source A recurses into the entry with the low 32 control bits (whose repeated prologue is
idempotent), or the nibble loop runs directly.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:118-166 @ e74d2436 -/
def offI4Gfx12W32 (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let flags ← resolveAndValidate flags semStrict
  Dpp.dispatch exec inst a fun inst exec a => offI4Core flags inst exec d a

/-- One lane of `PackU8`: ABS, NEG and input flushing of FP32 source `value`, saturation to an
unsigned byte in the guest rounding (NaN gives 0), inserted at byte `selector & 3` of `packed`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/model/conversion.h:135-151 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/float_conversion.h:113-120 @ e74d2436 -/
def packU8Lane (g : GuestFp) (mode : BitVec 64) (value selector packed : BitVec 32) : BitVec 32 :=
  let byte := f32ToInteger false 8 g.rounding .zero (aluInputBits value mode g.flushIn)
  let shift := (selector &&& 3) <<< 3
  (packed &&& ~~~((0xff : BitVec 32) <<< shift)) ||| (byte <<< shift)

/-- The packing loop of `rj_arith_v_cvt_pk_u8_f32_w32_gfx12` below its DPP recursion:
validation (ABS/NEG of A and CLAMP accepted), the EXEC-masked `PackU8` loop.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:190-220 @ e74d2436 -/
def pkU8Core (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Result 32 1) := do
  validate flags (inst &&& ~~~(aluAbsA ||| aluNegA ||| aluClamp))
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if exec == 0 then return Result.unchanged #v[d]
  let g := GuestFp.ofFlags flags
  return ⟨#v[Vgpr.mapExec exec d fun i => packU8Lane g inst a[i] b[i] c[i]], exec⟩

/-- `rj_arith_v_cvt_pk_u8_f32_w32_gfx12`: Compatibility resolves to strict, FP status
unsupported, then DPP routing of source A recurses into the entry with the low 32 control bits
(idempotent prologue), or the packing loop runs directly.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:171-221 @ e74d2436 -/
def pkU8Gfx12W32 (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Result 32 1) := do
  let flags ← resolveAndValidate flags semStrict
  if reportsFpStatus flags then throw .unsupportedFpStatus
  Dpp.dispatch exec inst a fun inst exec a => pkU8Core flags inst exec d a b c

/-- `rj_arith_v_cvt_pk_u8_f32_w64_gfx12`: Compatibility resolves to strict, then the Wave32
entry validates with EXEC 0 and runs on both halves (`Dpp.halfWaveFlags`).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:310-337 @ e74d2436 -/
def pkU8Gfx12W64 (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Result 64 1) := do
  let flags ← resolveAndValidate flags semStrict
  wave64Dpp exec inst #v[d] fun h inst e =>
    pkU8Gfx12W32 flags inst e (d.half h) (a.half h) (b.half h) (c.half h)

/-- The byte-to-FP32 conversions (`convert<Byte>` with `Byte` 0..3) and the nibble conversion
(`Byte` 4 in `convert_wave64`). -/
inductive ByteOp where
  | ubyte (byte : Nat)
  | offI4
  deriving DecidableEq, Repr

/-- The `_gfx12` Wave32 instruction of a byte conversion: `convert<Byte>` (after the entry's
strict resolution) or the nibble entry.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:70-166 @ e74d2436 -/
def byteGfx12W32 (op : ByteOp) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    Except RjError (Result 32 1) := do
  match op with
  | .ubyte byte => byteW32 byte (← resolveAndValidate flags semStrict) inst exec d a
  | .offI4 => offI4Gfx12W32 flags inst exec d a

/-- The `_gfx12` Wave64 entry of a byte conversion: strict resolution, then `convert_wave64`
with `convert<Byte>` or the nibble entry as the Wave32 instruction.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:226-305 @ e74d2436 -/
def byteGfx12W64 (op : ByteOp) (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    Except RjError (Result 64 1) := do
  let flags ← resolveAndValidate flags semStrict
  wave64Dpp exec inst #v[d] fun h inst e =>
    match op with
    | .ubyte byte => byteW32 byte flags inst e (d.half h) (a.half h)
    | .offI4 => offI4Gfx12W32 flags inst e (d.half h) (a.half h)

/-- The prologue of a byte conversion of target `t` before its `_gfx12` entry: the unsuffixed
entries resolve to strict and apply the RDNA3 OMOD gate; `_gfx12` has none.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:341-467 @ e74d2436 -/
def entryByte (t : Target) (flags inst : BitVec 64) : Except RjError (BitVec 64 × BitVec 64) := do
  match t with
  | .rdna3 =>
    let flags ← resolveAndValidate flags semStrict
    return (flags, rdna3OutputModifiers (GuestFp.ofFlags flags) inst)
  | _ => return (flags, inst)

/-- A byte conversion entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:70-467 @ e74d2436 -/
def cvtByteW32 (t : Target) (op : ByteOp) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vgpr 32) : Except RjError (Result 32 1) := do
  let (flags, inst) ← entryByte t flags inst
  byteGfx12W32 op flags inst exec d a

/-- A byte conversion entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:254-467 @ e74d2436 -/
def cvtByteW64 (t : Target) (op : ByteOp) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a : Vgpr 64) : Except RjError (Result 64 1) := do
  let (flags, inst) ← entryByte t flags inst
  byteGfx12W64 op flags inst exec d a

/-- `V_CVT_PK_U8_F32` and `V_CVT_PKACCUM_U8_F32` (`accum`) prologues before the `_gfx12` packing
entry, returning the flags and controls it runs with. PK_U8: unsuffixed resolves to strict and
rejects FP status; `_gfx942`/`_gfx950` forward to it; `_gfx10` and `_gfx1250` are `loose_only`
before `_gfx942` and `_gfx12`. PKACCUM (unsuffixed): `loose_only`, validation of ABS/NEG, CLAMP
and OMOD, then round toward zero without input flushing and no controls; `_gfx942`/`_gfx950`:
loose with any control (else strict), validation, FP status and strict with controls
unsupported, then no controls.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:472-698 @ e74d2436 -/
def entryPkU8 (t : Target) (accum : Bool) (flags inst : BitVec 64) :
    Except RjError (BitVec 64 × BitVec 64) := do
  let accumMask : BitVec 64 := aluAbsA ||| aluNegA ||| aluClamp ||| aluOmodMask
  let accumFp : BitVec 64 :=
    fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals
  let rdna3 (flags : BitVec 64) : Except RjError (BitVec 64 × BitVec 64) := do
    let flags ← resolveAndValidate flags semStrict
    if reportsFpStatus flags then throw .unsupportedFpStatus
    return (flags, inst)
  if accum then
    match t with
    | .gfx942 | .gfx950 =>
      let flags := resolveCompatibility flags (if inst != 0 then semLoose else semStrict)
      validate flags (inst &&& ~~~accumMask) accumFp
      if reportsFpStatus flags then throw .unsupportedFpStatus
      if inst != 0 && flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
      return (flags, 0)
    | _ =>
      let flags ← looseOnly flags true
      validate flags (inst &&& ~~~accumMask) accumFp
      return ((flags &&& ~~~(fpRoundMask ||| fpFlushInputDenormals)) ||| fpRoundZero, 0)
  else
    match t with
    | .gfx12 => return (flags, inst)
    | .gfx1250 => return (← looseOnly flags true, inst)
    | .gfx10 => rdna3 (← looseOnly flags true)
    | _ => rdna3 flags

/-- A PK_U8/PKACCUM_U8 entry point, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:171-221 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:472-698 @ e74d2436 -/
def cvtPkU8W32 (t : Target) (accum : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Result 32 1) := do
  let (flags, inst) ← entryPkU8 t accum flags inst
  pkU8Gfx12W32 flags inst exec d a b c

/-- A PK_U8/PKACCUM_U8 entry point, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:310-337 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/byte_conversion.cpp:472-698 @ e74d2436 -/
def cvtPkU8W64 (t : Target) (accum : Bool) (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Result 64 1) := do
  let (flags, inst) ← entryPkU8 t accum flags inst
  pkU8Gfx12W64 flags inst exec d a b c

end RjArith.Amdgpu.Conversion
