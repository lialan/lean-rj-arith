-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Basic

/-!
# `flags` and `instruction_flags`

Every field of the two control words of rj-arith entry points, with total decoders, and the
shared validation helpers of `src/common/validation.h` in upstream order.

Constants keep the upstream names in lowerCamelCase (`RJ_ARITH_FP_IEEE_MODE` is `fpIeeeMode`,
`RJ_ARITH_ALU_HIGH_A` is `aluHighA`). All are `BitVec 64` masks over the 64-bit control word they
belong to, except the exception-cause bits, which are `BitVec 32` status bits. Mirrors test them
the way upstream does (`flags &&& fpIeeeMode != 0`); the decoders (`FlagFields.decode`,
`AluModifiers.decode`, `PackedModifiers.decode`, `DppControls.decode?`) give named, typed views
for proofs and for families with many fields.

Host floating-point bit casts of `validation.h` (`as_float`, `as_bits`, `as_double`,
`double_bits`) have no counterpart: Lean values stay `BitVec`.

Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-227 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:19-114 @ e74d2436
Upstream: emulation/rocjitsu/lib/cpu/include/rj_cpu/rj_cpu.h:14-30 @ e74d2436
-/
namespace RjArith

/-! ## `flags`: CPU level (`rj_cpu.h:14-30`) -/

/-- Bits 0..3: the CPU level, an enumeration. -/
def cpuLevelMask : BitVec 64 := 0xf
def cpuBaseline : BitVec 64 := 0
def cpuX86_64V3 : BitVec 64 := 1
def cpuX86_64V4 : BitVec 64 := 2
def cpuX86_64Zen4 : BitVec 64 := 3
/-- Bits 4..15: reserved CPU feature bits; none is defined, so `validate` rejects them. -/
def cpuFeaturesMask : BitVec 64 := 0xfff0

/-! ## `flags`: semantics and guest FP controls (`rj_arith_common.h:17-77`) -/

/-- Bits 16..18: the semantics mode, an ordered enumeration (4..6 reserved, 7 compatibility). -/
def semanticsMask : BitVec 64 := 0x70000
def semLoose : BitVec 64 := 0
def semBestEffort : BitVec 64 := 0x10000
def semStrict : BitVec 64 := 0x20000
def semStrictWithFpStatus : BitVec 64 := 0x30000
def semCompatibility : BitVec 64 := 0x70000
/-- Bit 19: guest `MODE.FP16_OVFL`. -/
def fp16Ovfl : BitVec 64 := 0x80000
/-- Bit 20: flush guest input subnormals. -/
def fpFlushInputDenormals : BitVec 64 := 0x100000
/-- Bit 21: flush guest output subnormals. -/
def fpFlushOutputDenormals : BitVec 64 := 0x200000
/-- Bit 22: guest `MODE.IEEE`. -/
def fpIeeeMode : BitVec 64 := 0x400000
/-- Bit 23: disable RDNA3 `MODE.DX10_CLAMP`. -/
def fpDx10ClampOff : BitVec 64 := 0x800000
/-- Bits 24..25: guest rounding, an enumeration (`Rounding`). -/
def fpRoundMask : BitVec 64 := 0x3000000
def fpRoundUp : BitVec 64 := 0x1000000
def fpRoundDown : BitVec 64 := 0x2000000
def fpRoundZero : BitVec 64 := 0x3000000
/-- Bits 26..27: FP16 input-denormal override, an enumeration (`F16InputDenormals`). -/
def fpInputDenormalsF16Mask : BitVec 64 := 0xc000000
def fpFlushInputDenormalsF16 : BitVec 64 := 0x4000000
def fpPreserveInputDenormalsF16 : BitVec 64 := 0x8000000
/-- Bits 28..29: FP32 intermediate rounding of mixed instructions (`Rounding`). -/
def fpRoundIntermediateF32Mask : BitVec 64 := 0x30000000
def fpRoundIntermediateF32Up : BitVec 64 := 0x10000000
def fpRoundIntermediateF32Down : BitVec 64 := 0x20000000
def fpRoundIntermediateF32Zero : BitVec 64 := 0x30000000

/-! ## `instruction_flags`: ALU modifiers (`rj_arith_common.h:180-227`) -/

def aluNegA : BitVec 64 := 0x1
def aluNegB : BitVec 64 := 0x2
def aluNegC : BitVec 64 := 0x4
def aluAbsA : BitVec 64 := 0x8
def aluAbsB : BitVec 64 := 0x10
def aluAbsC : BitVec 64 := 0x20
/-- Bits 6..7: OMOD, an enumeration (`Omod`). -/
def aluOmodShift : Nat := 6
def aluOmodMask : BitVec 64 := 0xc0
def aluOmod2 : BitVec 64 := 0x40
def aluOmod4 : BitVec 64 := 0x80
def aluOmodHalf : BitVec 64 := 0xc0
def aluClamp : BitVec 64 := 0x100
/-- Bits 9..12: True16 source/destination half selectors; zero selects the low half. -/
def aluHighA : BitVec 64 := 0x200
def aluHighB : BitVec 64 := 0x400
def aluHighC : BitVec 64 := 0x800
def aluHighD : BitVec 64 := 0x1000
/-- Bits 13..15: mixed-FMA source formats (FP16, or BF16 for BF16 entry points). -/
def mixF16A : BitVec 64 := 0x2000
def mixF16B : BitVec 64 := 0x4000
def mixF16C : BitVec 64 := 0x8000
def mixBf16A : BitVec 64 := 0x2000
def mixBf16B : BitVec 64 := 0x4000
def mixBf16C : BitVec 64 := 0x8000
/-- Bit 16: inherited SDWA processing (`RJ_ARITH_CVT_SDWA` and `RJ_ARITH_ALU_SDWA`). -/
def cvtSdwa : BitVec 64 := 0x10000
def aluSdwa : BitVec 64 := 0x10000

/-! ## `instruction_flags`: packed modifiers (`rj_arith_common.h:158-178`) -/

def pkNegLoA : BitVec 64 := 0x1
def pkNegLoB : BitVec 64 := 0x2
def pkNegLoC : BitVec 64 := 0x4
def pkNegHiA : BitVec 64 := 0x8
def pkNegHiB : BitVec 64 := 0x10
def pkNegHiC : BitVec 64 := 0x20
def pkClamp : BitVec 64 := 0x40
def pkLoAHigh : BitVec 64 := 0x80
def pkLoBHigh : BitVec 64 := 0x100
def pkLoCHigh : BitVec 64 := 0x200
def pkHiALow : BitVec 64 := 0x400
def pkHiBLow : BitVec 64 := 0x800
def pkHiCLow : BitVec 64 := 0x1000

/-! ## `instruction_flags`: DPP (`rj_arith_common.h:118-146`) -/

def dpp8 : BitVec 64 := 0x100000000
def dppFi : BitVec 64 := 0x200000000
/-- Bits 40..63: eight 3-bit DPP8 lane selectors, selector 0 lowest. -/
def dpp8SelectShift : Nat := 40
def dpp8SelectMask : BitVec 64 := 0xffffff0000000000
def dpp16 : BitVec 64 := 0x400000000
def dppBoundCtrl : BitVec 64 := 0x800000000
/-- Bits 40..48: the architectural 9-bit DPP16 control. -/
def dppCtrlShift : Nat := 40
def dppCtrlMask : BitVec 64 := 0x1ff0000000000
/-- Bits 49..52: DPP16 row mask. -/
def dppRowShift : Nat := 49
def dppRowMask : BitVec 64 := 0x1e000000000000
/-- Bits 53..56: DPP16 bank mask. -/
def dppBankShift : Nat := 53
def dppBankMask : BitVec 64 := 0x1e0000000000000

/-! ## FP exception causes (`rj_arith_common.h:148-156`), bits of 32-bit status words -/

def exceptionInvalid : BitVec 32 := 0x1
def exceptionInputDenorm : BitVec 32 := 0x2
def exceptionFloatDiv0 : BitVec 32 := 0x4
def exceptionOverflow : BitVec 32 := 0x8
def exceptionUnderflow : BitVec 32 := 0x10
def exceptionInexact : BitVec 32 := 0x20
def exceptionIntDiv0 : BitVec 32 := 0x40

/-! ## Decoders -/

/-- Rounding enumeration of `RJ_ARITH_FP_ROUND_MASK` and
`RJ_ARITH_FP_ROUND_INTERMEDIATE_F32_MASK`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:56-77 @ e74d2436 -/
inductive Rounding where
  | nearestEven
  | up
  | down
  | zero
  deriving DecidableEq, Repr

def Rounding.ofField (x : BitVec 2) : Rounding :=
  if x == 0 then .nearestEven else if x == 1 then .up else if x == 2 then .down else .zero

/-- FP16 input-denormal override (`RJ_ARITH_FP_INPUT_DENORMALS_F16_MASK`): 0 inherits
`FP_FLUSH_INPUT_DENORMALS`, 1 flushes, 2 preserves, 3 is invalid.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:64-69 @ e74d2436 -/
inductive F16InputDenormals where
  | inherit
  | flush
  | preserve
  | invalid
  deriving DecidableEq, Repr

def F16InputDenormals.ofField (x : BitVec 2) : F16InputDenormals :=
  if x == 0 then .inherit else if x == 1 then .flush else if x == 2 then .preserve else .invalid

/-- Every field of `flags`. `semantics` is the raw 3-bit field (`Semantics.ofField` names it);
`undefinedBits` holds bits 30..63, which no upstream constant defines.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-77 @ e74d2436
Upstream: emulation/rocjitsu/lib/cpu/include/rj_cpu/rj_cpu.h:14-30 @ e74d2436 -/
structure FlagFields where
  cpuLevel : BitVec 4
  cpuFeatures : BitVec 12
  semantics : BitVec 3
  fp16Ovfl : Bool
  flushInputDenormals : Bool
  flushOutputDenormals : Bool
  ieeeMode : Bool
  dx10ClampOff : Bool
  rounding : Rounding
  inputDenormalsF16 : F16InputDenormals
  roundIntermediateF32 : Rounding
  undefinedBits : BitVec 34
  deriving DecidableEq, Repr

def FlagFields.decode (flags : BitVec 64) : FlagFields where
  cpuLevel := flags.extractLsb' 0 4
  cpuFeatures := flags.extractLsb' 4 12
  semantics := flags.extractLsb' 16 3
  fp16Ovfl := flags.getLsbD 19
  flushInputDenormals := flags.getLsbD 20
  flushOutputDenormals := flags.getLsbD 21
  ieeeMode := flags.getLsbD 22
  dx10ClampOff := flags.getLsbD 23
  rounding := .ofField (flags.extractLsb' 24 2)
  inputDenormalsF16 := .ofField (flags.extractLsb' 26 2)
  roundIntermediateF32 := .ofField (flags.extractLsb' 28 2)
  undefinedBits := flags.extractLsb' 30 34

/-- The semantics mode of `flags`, `none` for the reserved values 4..6. -/
def FlagFields.semantics? (f : FlagFields) : Option Semantics :=
  Semantics.ofField f.semantics.toNat

/-- OMOD output scaling (`RJ_ARITH_ALU_OMOD_MASK`): none, ×2, ×4, ÷2.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:188-194 @ e74d2436 -/
inductive Omod where
  | none
  | mul2
  | mul4
  | div2
  deriving DecidableEq, Repr

def Omod.ofField (x : BitVec 2) : Omod :=
  if x == 0 then .none else if x == 1 then .mul2 else if x == 2 then .mul4 else .div2

/-- The ALU fields of `instruction_flags` (bits 0..16). `mixA..C` are `MIX_F16_*` and
`MIX_BF16_*` (same positions); `sdwa` is `ALU_SDWA` and `CVT_SDWA` (same bit). Which fields an
entry accepts is part of its own validation, not of this decoding.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:180-227 @ e74d2436 -/
structure AluModifiers where
  negA : Bool
  negB : Bool
  negC : Bool
  absA : Bool
  absB : Bool
  absC : Bool
  omod : Omod
  clamp : Bool
  highA : Bool
  highB : Bool
  highC : Bool
  highD : Bool
  mixA : Bool
  mixB : Bool
  mixC : Bool
  sdwa : Bool
  deriving DecidableEq, Repr

def AluModifiers.decode (inst : BitVec 64) : AluModifiers where
  negA := inst.getLsbD 0
  negB := inst.getLsbD 1
  negC := inst.getLsbD 2
  absA := inst.getLsbD 3
  absB := inst.getLsbD 4
  absC := inst.getLsbD 5
  omod := .ofField (inst.extractLsb' 6 2)
  clamp := inst.getLsbD 8
  highA := inst.getLsbD 9
  highB := inst.getLsbD 10
  highC := inst.getLsbD 11
  highD := inst.getLsbD 12
  mixA := inst.getLsbD 13
  mixB := inst.getLsbD 14
  mixC := inst.getLsbD 15
  sdwa := inst.getLsbD 16

/-- The packed (VOP3P) fields of `instruction_flags` (bits 0..12).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:158-178 @ e74d2436 -/
structure PackedModifiers where
  negLoA : Bool
  negLoB : Bool
  negLoC : Bool
  negHiA : Bool
  negHiB : Bool
  negHiC : Bool
  clamp : Bool
  loAHigh : Bool
  loBHigh : Bool
  loCHigh : Bool
  hiALow : Bool
  hiBLow : Bool
  hiCLow : Bool
  deriving DecidableEq, Repr

def PackedModifiers.decode (inst : BitVec 64) : PackedModifiers where
  negLoA := inst.getLsbD 0
  negLoB := inst.getLsbD 1
  negLoC := inst.getLsbD 2
  negHiA := inst.getLsbD 3
  negHiB := inst.getLsbD 4
  negHiC := inst.getLsbD 5
  clamp := inst.getLsbD 6
  loAHigh := inst.getLsbD 7
  loBHigh := inst.getLsbD 8
  loCHigh := inst.getLsbD 9
  hiALow := inst.getLsbD 10
  hiBLow := inst.getLsbD 11
  hiCLow := inst.getLsbD 12

/-- DPP8 selector `i` (bits `40 + 3i .. 42 + 3i`): the lane, within the group of eight, that
lane `i` of the group reads.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:118-126 @ e74d2436 -/
def dpp8Selector (inst : BitVec 64) (i : Fin 8) : BitVec 3 :=
  inst.extractLsb' (dpp8SelectShift + 3 * i.val) 3

/-- The 9-bit DPP16 control (bits 40..48). -/
def dppCtrl (inst : BitVec 64) : BitVec 9 := inst.extractLsb' dppCtrlShift 9

/-- The DPP16 row mask (bits 49..52): bit `r` enables destination row `r` (16 lanes). -/
def dppRows (inst : BitVec 64) : BitVec 4 := inst.extractLsb' dppRowShift 4

/-- The DPP16 bank mask (bits 53..56): bit `k` enables lanes `4k..4k+3` of every row. -/
def dppBanks (inst : BitVec 64) : BitVec 4 := inst.extractLsb' dppBankShift 4

/-- A decoded DPP16 control: the architectural encoding of `rj_arith_common.h:128-133`.
Shift and rotate amounts are 1..15.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:128-138 @ e74d2436 -/
inductive Dpp16Ctrl where
  /-- `0x000..0x0ff`: lane `k` of each quad reads lane `sel[2k+1:2k]` of the quad. -/
  | quadPerm (sel : BitVec 8)
  /-- `0x101..0x10f`: lane `k` of each row reads lane `k + n`. -/
  | rowShl (n : BitVec 4)
  /-- `0x111..0x11f`: lane `k` of each row reads lane `k - n`. -/
  | rowShr (n : BitVec 4)
  /-- `0x121..0x12f`: lane `k` of each row reads lane `(k - n) mod 16`. -/
  | rowRor (n : BitVec 4)
  /-- `0x140`: lane `k` reads lane `15 - k`. -/
  | rowMirror
  /-- `0x141`: lane `k` reads lane `k xor 7`. -/
  | rowHalfMirror
  /-- `0x150..0x15f`: every lane of a row reads lane `n`. -/
  | rowShare (n : BitVec 4)
  /-- `0x160..0x16f`: lane `k` reads lane `k xor n`. -/
  | rowXmask (n : BitVec 4)
  deriving DecidableEq, Repr

/-- Decode a 9-bit DPP16 control; `none` for the encodings upstream rejects (`valid_dpp`).
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:56-59 @ e74d2436 -/
def Dpp16Ctrl.decode? (ctrl : BitVec 9) : Option Dpp16Ctrl :=
  let n : BitVec 4 := ctrl.setWidth 4
  if ctrl ≤ 0xff then some (.quadPerm (ctrl.setWidth 8))
  else if 0x101 ≤ ctrl ∧ ctrl ≤ 0x10f then some (.rowShl n)
  else if 0x111 ≤ ctrl ∧ ctrl ≤ 0x11f then some (.rowShr n)
  else if 0x121 ≤ ctrl ∧ ctrl ≤ 0x12f then some (.rowRor n)
  else if ctrl = 0x140 then some .rowMirror
  else if ctrl = 0x141 then some .rowHalfMirror
  else if 0x150 ≤ ctrl ∧ ctrl ≤ 0x15f then some (.rowShare n)
  else if 0x160 ≤ ctrl ∧ ctrl ≤ 0x16f then some (.rowXmask n)
  else none

/-- The architectural encoding of a DPP16 control. -/
def Dpp16Ctrl.encode : Dpp16Ctrl → BitVec 9
  | .quadPerm sel => sel.setWidth 9
  | .rowShl n => 0x100 ||| n.setWidth 9
  | .rowShr n => 0x110 ||| n.setWidth 9
  | .rowRor n => 0x120 ||| n.setWidth 9
  | .rowMirror => 0x140
  | .rowHalfMirror => 0x141
  | .rowShare n => 0x150 ||| n.setWidth 9
  | .rowXmask n => 0x160 ||| n.setWidth 9

/-- The DPP fields of `instruction_flags` (bits 32..63).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:118-146 @ e74d2436 -/
inductive DppControls where
  /-- Bits 32..63 are zero: no DPP. -/
  | none
  /-- `RJ_ARITH_DPP8`: eight lane selectors (selector `i` for lane `i` of each group of eight)
  and FI. -/
  | dpp8 (selectors : Vector (BitVec 3) 8) (fi : Bool)
  /-- `RJ_ARITH_DPP16`: control, row and bank masks, BOUND_CTRL and FI. -/
  | dpp16 (ctrl : Dpp16Ctrl) (rows banks : BitVec 4) (boundCtrl fi : Bool)
  deriving Repr

/-- Decode bits 32..63 of `instruction_flags`; `none` (the `Option`) exactly when upstream's
`valid_dpp` rejects them (`Dpp.decode?_isSome` in `RjArith.Core.Dpp`).
Upstream: emulation/rocjitsu/lib/arith/src/register/dpp.cpp:42-60 @ e74d2436 -/
def DppControls.decode? (inst : BitVec 64) : Option DppControls :=
  let high := inst &&& ~~~0xffffffff
  let fi := inst &&& RjArith.dppFi != 0
  if high == 0 then some .none
  else if inst &&& RjArith.dpp8 != 0 then
    if high &&& ~~~(RjArith.dpp8 ||| RjArith.dppFi ||| RjArith.dpp8SelectMask) == 0 then
      some (.dpp8 (Vector.ofFn (dpp8Selector inst)) fi)
    else Option.none
  else if inst &&& RjArith.dpp16 == 0 ||
      high &&& ~~~(RjArith.dpp16 ||| RjArith.dppFi ||| RjArith.dppBoundCtrl |||
        RjArith.dppCtrlMask ||| RjArith.dppRowMask ||| RjArith.dppBankMask) != 0 then Option.none
  else (Dpp16Ctrl.decode? (dppCtrl inst)).map fun c =>
    .dpp16 c (dppRows inst) (dppBanks inst) (inst &&& RjArith.dppBoundCtrl != 0) fi

/-- Encoding inverts decoding: every control word that decodes is the encoding of its decoded
control (all 512 control words checked). -/
theorem Dpp16Ctrl.encode_decode? :
    ∀ ctrl : BitVec 9, (Dpp16Ctrl.decode? ctrl).all (fun c => c.encode == ctrl) = true := by
  decide

/-! ## Validation helpers (`src/common/validation.h`) -/

/-- Guest FP controls shared by FP16 and FP32 FMA.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:19-22 @ e74d2436 -/
def kFmaGuestFpFlags : BitVec 64 :=
  fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask

/-- Supported instruction fields of the FP32 FMA family.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:24-27 @ e74d2436 -/
def kFma32InstructionFlags : BitVec 64 :=
  aluNegA ||| aluNegB ||| aluNegC ||| aluAbsA ||| aluAbsB ||| aluAbsC ||| aluOmodMask ||| aluClamp

/-- Supported instruction fields of the FP16 FMA family.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:28-30 @ e74d2436 -/
def kFma16InstructionFlags : BitVec 64 :=
  kFma32InstructionFlags ||| aluHighA ||| aluHighB ||| aluHighC ||| aluHighD

/-- Replace Compatibility by `semantics`; explicit modes are unchanged (`resolve_compatibility`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:44-50 @ e74d2436 -/
def resolveCompatibility (flags semantics : BitVec 64) : BitVec 64 :=
  if flags &&& semanticsMask == semCompatibility then (flags &&& ~~~semanticsMask) ||| semantics
  else flags

/-- The caller-selected CPU level is at least `level` (`cpu_level_at_least`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:52-55 @ e74d2436 -/
def cpuLevelAtLeast (flags level : BitVec 64) : Bool :=
  level ≤ flags &&& cpuLevelMask

/-- Resolved semantics are one of the exact modes 1..3 (`is_exact`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:57-62 @ e74d2436 -/
def isExact (flags : BitVec 64) : Bool :=
  let s := flags &&& semanticsMask
  semBestEffort ≤ s && s ≤ semStrictWithFpStatus

/-- Resolved semantics require guest FP status reporting (`reports_fp_status`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:64-67 @ e74d2436 -/
def reportsFpStatus (flags : BitVec 64) : Bool :=
  flags &&& semanticsMask == semStrictWithFpStatus

/-- Strict with FP status becomes strict, for a numeric sub-operation of an instruction that
computes its own status (`without_fp_status`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:69-74 @ e74d2436 -/
def withoutFpStatus (flags : BitVec 64) : BitVec 64 :=
  if reportsFpStatus flags then (flags &&& ~~~semanticsMask) ||| semStrict else flags

/-- Accept modes 0..3; reject reserved or unresolved compatibility modes (`validate_semantics`).
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:76-81 @ e74d2436 -/
def validateSemantics (flags : BitVec 64) : Except RjError Unit :=
  if semStrictWithFpStatus < flags &&& semanticsMask then .error .invalidFlags else .ok ()

/-- Resolve Compatibility to Loose and reject exact requests of an entry point without a
checked exact model (`loose_only`). Upstream updates `flags` in place; the Lean function
returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:83-99 @ e74d2436 -/
def looseOnly (flags : BitVec 64) (statusOperand : Bool) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semLoose
  validateSemantics flags
  let exactRequest := semStrict ≤ flags &&& semanticsMask
  if exactRequest && !(statusOperand && reportsFpStatus flags) then
    throw .unsupportedSemantics
  return flags

/-- Reject unknown `flags` bits (anything but CPU level, semantics, FP16_OVFL and the entry's
supported guest FP controls), CPU levels above Zen 4, unsupported instruction bits and reserved
semantics, without accessing operands (`validate`). Callers mask out their supported
instruction bits.
Upstream: emulation/rocjitsu/lib/arith/src/common/validation.h:101-114 @ e74d2436 -/
def validate (flags unsupportedInstructionFlags : BitVec 64) (supportedFpFlags : BitVec 64 := 0) :
    Except RjError Unit :=
  let known := cpuLevelMask ||| semanticsMask ||| fp16Ovfl
  if flags &&& ~~~(known ||| supportedFpFlags) != 0 || cpuX86_64Zen4 < flags &&& cpuLevelMask ||
      unsupportedInstructionFlags != 0 || semStrictWithFpStatus < flags &&& semanticsMask then
    .error .invalidFlags
  else .ok ()

/-- The entry prologue of most exact-capable entry points: resolve Compatibility to `target`,
then reject reserved semantics. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:474-477 @ e74d2436 -/
def resolveAndValidate (flags target : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags target
  validateSemantics flags
  return flags

/-! ## Lemmas -/

/-- Resolution never leaves Compatibility behind when the target is an explicit mode. -/
theorem resolveCompatibility_ne_compat (flags target : BitVec 64)
    (h : target &&& semanticsMask = target) (ht : target ≠ semCompatibility) :
    resolveCompatibility flags target &&& semanticsMask ≠ semCompatibility := by
  unfold resolveCompatibility semanticsMask semCompatibility at *
  split <;> bv_decide

/-- `validate` implies `validateSemantics`. -/
theorem validateSemantics_of_validate {flags u s : BitVec 64} (h : validate flags u s = .ok ()) :
    validateSemantics flags = .ok () := by
  unfold validate at h
  unfold validateSemantics
  by_cases hs : semStrictWithFpStatus < flags &&& semanticsMask
  · simp [hs] at h
  · simp [hs]

end RjArith
