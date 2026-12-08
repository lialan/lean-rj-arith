-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Binary

/-!
# FP32 binary arithmetic and selection mirrors

Entry-point mirrors of `src/fp/binary.cpp` (declared in `rj_arith_fp.h`): FP32 ADD, SUB, SUBREV,
MUL and MUL_DX9_ZERO, and the MIN_NUM/MAX_NUM, MINIMUM/MAXIMUM and legacy MIN/MAX selections, for
gfx11 (unsuffixed `trapsts` forms), gfx12 (`_gfx12` and unsuffixed `excp_flag_user` forms),
gfx942 and gfx1250, Wave32 and Wave64. The kernels are in `RjArith.Amdgpu.Fp` (`binaryEntry`,
`binaryPolicy` and their Wave64 forms).

Every mirror returns `d` (binary32, one VGPR) and its status word (`trapsts` or
`excp_flag_user`), ORed with the causes the call reports (`fpBinaryOut`). In mode 0 (loose) the
written lanes of `d` are NaN-free (docs/SPEC.md §3); every other mode is bit-exact: the exact
modes run the integer FMA model or the exact selections, and Compatibility resolves to strict for
all these entries (`inventory/db/semantic_mapping.jsonl`, `nan_freedom`).
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

/-- The result of an FP32 binary entry: `d` as binary32 elements, the written lanes free in mode
0 (the loose model), and the status word `old` ORed with the call's causes (the C entry ORs into
`*trapsts`/`*excp_flag_user`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:370-374 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def fpBinaryOut {n : Nat} (flags : BitVec 64) (statusName : String) (old : BitVec 32)
    (r : Amdgpu.Fp.BinaryResult n) : MirrorOut :=
  let free : Freedom n :=
    if flags &&& semanticsMask == semLoose then Freedom.written r.written fun _ => true
    else Freedom.exact
  let d : OutOperand n := { name := "d", layout := ⟨.f32, 1⟩, rep := #v[r.d], free }
  ⟨n, [.vgprs d, .status statusName (old ||| r.causes)]⟩

/-- `V_ADD_F32`, gfx11, Wave32: `binaryEntry .add` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:413-427 @ e74d2436 -/
def rj_arith_v_add_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .add true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_ADD_F32`, gfx11, Wave64: `binaryEntryWave64 .add` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:634-649 @ e74d2436 -/
def rj_arith_v_add_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .add true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUB_F32`, gfx11, Wave32: `binaryEntry .sub` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:442-456 @ e74d2436 -/
def rj_arith_v_sub_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .sub true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUB_F32`, gfx11, Wave64: `binaryEntryWave64 .sub` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:664-679 @ e74d2436 -/
def rj_arith_v_sub_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .sub true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUBREV_F32`, gfx11, Wave32: `binaryEntry .subrev` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:471-485 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .subrev true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUBREV_F32`, gfx11, Wave64: `binaryEntryWave64 .subrev` (RDNA3, SDWA output);
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:694-709 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .subrev true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx11, Wave32: `binaryEntry .minLegacy` (RDNA3, SDWA output);
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:594-609 @ e74d2436 -/
def rj_arith_v_min_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .minLegacy true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx11, Wave64: `binaryEntryWave64 .minLegacy` (RDNA3, SDWA output);
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:819-834 @ e74d2436 -/
def rj_arith_v_min_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .minLegacy true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx11, Wave32: `binaryEntry .maxLegacy` (RDNA3, SDWA output);
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:614-629 @ e74d2436 -/
def rj_arith_v_max_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .maxLegacy true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx11, Wave64: `binaryEntryWave64 .maxLegacy` (RDNA3, SDWA output);
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:839-854 @ e74d2436 -/
def rj_arith_v_max_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .maxLegacy true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx942, Wave32: `binaryEntry .minLegacyCdna` (RDNA3, SDWA output);
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:857-872 @ e74d2436 -/
def rj_arith_v_min_f32_w32_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .minLegacyCdna true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx942, Wave64: `binaryEntryWave64 .minLegacyCdna` (RDNA3, SDWA output);
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:875-890 @ e74d2436 -/
def rj_arith_v_min_f32_w64_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .minLegacyCdna true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx942, Wave32: `binaryEntry .maxLegacyCdna` (RDNA3, SDWA output);
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:893-908 @ e74d2436 -/
def rj_arith_v_max_f32_w32_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .maxLegacyCdna true true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx942, Wave64: `binaryEntryWave64 .maxLegacyCdna` (RDNA3, SDWA output);
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:911-926 @ e74d2436 -/
def rj_arith_v_max_f32_w64_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .maxLegacyCdna true true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx11, Wave32: `binaryEntry .mulDx9Zero` (RDNA3);
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:560-572 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .mulDx9Zero true false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx11, Wave64: `binaryEntryWave64 .mulDx9Zero` (RDNA3);
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:784-796 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .mulDx9Zero true false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx12, Wave32: `binaryEntry .mulDx9Zero` (non-RDNA3);
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:577-589 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .mulDx9Zero false false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx12, Wave64: `binaryEntryWave64 .mulDx9Zero` (non-RDNA3);
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:801-814 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .mulDx9Zero false false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx1250, Wave32: `binaryEntry .minNum` (non-RDNA3);
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:929-941 @ e74d2436 -/
def rj_arith_v_min_num_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .minNum false false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .minNum` (non-RDNA3);
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:944-957 @ e74d2436 -/
def rj_arith_v_min_num_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .minNum false false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx1250, Wave32: `binaryEntry .maxNum` (non-RDNA3);
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:960-972 @ e74d2436 -/
def rj_arith_v_max_num_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .maxNum false false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .maxNum` (non-RDNA3);
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:975-988 @ e74d2436 -/
def rj_arith_v_max_num_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .maxNum false false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx1250, Wave32: `binaryEntry .minimum` (non-RDNA3);
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:991-1003 @ e74d2436 -/
def rj_arith_v_minimum_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .minimum false false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .minimum` (non-RDNA3);
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1006-1019 @ e74d2436 -/
def rj_arith_v_minimum_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .minimum false false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx1250, Wave32: `binaryEntry .maximum` (non-RDNA3);
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1022-1034 @ e74d2436 -/
def rj_arith_v_maximum_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .maximum false false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .maximum` (non-RDNA3);
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1037-1050 @ e74d2436 -/
def rj_arith_v_maximum_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .maximum false false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx12, Wave32: `binaryPolicy .add` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:432-437 @ e74d2436 -/
def rj_arith_v_add_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .add false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx12, Wave64: `binaryPolicyWave64 .add` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:654-659 @ e74d2436 -/
def rj_arith_v_add_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .add false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx12, Wave32: `binaryPolicy .sub` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:461-466 @ e74d2436 -/
def rj_arith_v_sub_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .sub false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx12, Wave64: `binaryPolicyWave64 .sub` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:684-689 @ e74d2436 -/
def rj_arith_v_sub_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .sub false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx12, Wave32: `binaryPolicy .subrev` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:490-495 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .subrev false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx12, Wave64: `binaryPolicyWave64 .subrev` (non-RDNA3);
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:714-719 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .subrev false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx12, Wave32: `binaryPolicy .mul` (non-RDNA3);
the hardware MUL classifier in Compatibility and strict+status.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:510-515 @ e74d2436 -/
def rj_arith_v_mul_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .mul false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx12, Wave64: `binaryPolicyWave64 .mul` (non-RDNA3);
the hardware MUL classifier in Compatibility and strict+status.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:734-739 @ e74d2436 -/
def rj_arith_v_mul_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .mul false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx11, Wave32: `binaryPolicy .mul` (RDNA3);
native-nearest MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:500-505 @ e74d2436 -/
def rj_arith_v_mul_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryPolicy .mul true false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_F32`, gfx11, Wave64: `binaryPolicyWave64 .mul` (RDNA3);
native-nearest MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:724-729 @ e74d2436 -/
def rj_arith_v_mul_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryPolicyWave64 .mul true false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_NUM_F32`, gfx12, Wave32: `binaryPolicy .minNum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:520-525 @ e74d2436 -/
def rj_arith_v_min_num_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .minNum false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .minNum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:744-749 @ e74d2436 -/
def rj_arith_v_min_num_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .minNum false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx12, Wave32: `binaryPolicy .maxNum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:530-535 @ e74d2436 -/
def rj_arith_v_max_num_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .maxNum false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .maxNum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:754-759 @ e74d2436 -/
def rj_arith_v_max_num_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .maxNum false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx12, Wave32: `binaryPolicy .minimum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:540-545 @ e74d2436 -/
def rj_arith_v_minimum_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .minimum false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .minimum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:764-769 @ e74d2436 -/
def rj_arith_v_minimum_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .minimum false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx12, Wave32: `binaryPolicy .maximum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:550-555 @ e74d2436 -/
def rj_arith_v_maximum_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .maximum false false f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .maximum` (non-RDNA3);
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:774-779 @ e74d2436 -/
def rj_arith_v_maximum_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .maximum false false f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx1250, Wave32: `binaryPolicy .add` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1079-1084 @ e74d2436 -/
def rj_arith_v_add_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .add false true f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx1250, Wave64: `binaryPolicyWave64 .add` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1087-1092 @ e74d2436 -/
def rj_arith_v_add_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .add false true f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx1250, Wave32: `binaryPolicy .sub` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1095-1100 @ e74d2436 -/
def rj_arith_v_sub_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .sub false true f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx1250, Wave64: `binaryPolicyWave64 .sub` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1103-1108 @ e74d2436 -/
def rj_arith_v_sub_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .sub false true f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx1250, Wave32: `binaryPolicy .subrev` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1111-1117 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .subrev false true f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx1250, Wave64: `binaryPolicyWave64 .subrev` (non-RDNA3, gfx1250);
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1120-1126 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .subrev false true f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx1250, Wave32: `binaryPolicy .mul` (non-RDNA3, gfx1250);
strict rejected; range-only MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1129-1134 @ e74d2436 -/
def rj_arith_v_mul_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .mul false true f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx1250, Wave64: `binaryPolicyWave64 .mul` (non-RDNA3, gfx1250);
strict rejected; range-only MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1137-1142 @ e74d2436 -/
def rj_arith_v_mul_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .mul false true f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-! On complete frames each mirror is its kernel followed by `fpBinaryOut`. -/

theorem rj_arith_v_add_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .add true true flags inst exec d a b := by
  frame_simp [rj_arith_v_add_f32_w32]

theorem rj_arith_v_add_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .add true true flags inst exec d a b := by
  frame_simp [rj_arith_v_add_f32_w64]

theorem rj_arith_v_sub_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .sub true true flags inst exec d a b := by
  frame_simp [rj_arith_v_sub_f32_w32]

theorem rj_arith_v_sub_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .sub true true flags inst exec d a b := by
  frame_simp [rj_arith_v_sub_f32_w64]

theorem rj_arith_v_subrev_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .subrev true true flags inst exec d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32]

theorem rj_arith_v_subrev_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .subrev true true flags inst exec d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64]

theorem rj_arith_v_min_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .minLegacy true true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w32]

theorem rj_arith_v_min_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .minLegacy true true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w64]

theorem rj_arith_v_max_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .maxLegacy true true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w32]

theorem rj_arith_v_max_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .maxLegacy true true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w64]

theorem rj_arith_v_min_f32_w32_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w32_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .minLegacyCdna true true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w32_gfx942]

theorem rj_arith_v_min_f32_w64_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w64_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .minLegacyCdna true true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w64_gfx942]

theorem rj_arith_v_max_f32_w32_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w32_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .maxLegacyCdna true true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w32_gfx942]

theorem rj_arith_v_max_f32_w64_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w64_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .maxLegacyCdna true true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w64_gfx942]

theorem rj_arith_v_mul_dx9_zero_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .mulDx9Zero true false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w32]

theorem rj_arith_v_mul_dx9_zero_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .mulDx9Zero true false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w64]

theorem rj_arith_v_mul_dx9_zero_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .mulDx9Zero false false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w32_gfx12]

theorem rj_arith_v_mul_dx9_zero_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .mulDx9Zero false false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w64_gfx12]

theorem rj_arith_v_min_num_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .minNum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_min_num_f32_w32_gfx1250]

theorem rj_arith_v_min_num_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .minNum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_min_num_f32_w64_gfx1250]

theorem rj_arith_v_max_num_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .maxNum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_max_num_f32_w32_gfx1250]

theorem rj_arith_v_max_num_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .maxNum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_max_num_f32_w64_gfx1250]

theorem rj_arith_v_minimum_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .minimum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_minimum_f32_w32_gfx1250]

theorem rj_arith_v_minimum_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .minimum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_minimum_f32_w64_gfx1250]

theorem rj_arith_v_maximum_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .maximum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_maximum_f32_w32_gfx1250]

theorem rj_arith_v_maximum_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .maximum false false flags inst exec d a b := by
  frame_simp [rj_arith_v_maximum_f32_w64_gfx1250]

theorem rj_arith_v_add_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .add false false flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w32_gfx12]

theorem rj_arith_v_add_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .add false false flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w64_gfx12]

theorem rj_arith_v_sub_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .sub false false flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w32_gfx12]

theorem rj_arith_v_sub_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .sub false false flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w64_gfx12]

theorem rj_arith_v_subrev_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .subrev false false flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32_gfx12]

theorem rj_arith_v_subrev_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .subrev false false flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64_gfx12]

theorem rj_arith_v_mul_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .mul false false flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32_gfx12]

theorem rj_arith_v_mul_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .mul false false flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w64_gfx12]

theorem rj_arith_v_mul_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryPolicy .mul true false flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32]

theorem rj_arith_v_mul_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryPolicyWave64 .mul true false flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w64]

theorem rj_arith_v_min_num_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .minNum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_min_num_f32_w32]

theorem rj_arith_v_min_num_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .minNum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_min_num_f32_w64]

theorem rj_arith_v_max_num_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .maxNum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_max_num_f32_w32]

theorem rj_arith_v_max_num_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .maxNum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_max_num_f32_w64]

theorem rj_arith_v_minimum_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .minimum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_minimum_f32_w32]

theorem rj_arith_v_minimum_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .minimum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_minimum_f32_w64]

theorem rj_arith_v_maximum_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .maximum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_maximum_f32_w32]

theorem rj_arith_v_maximum_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .maximum false false flags exec inst d a b := by
  frame_simp [rj_arith_v_maximum_f32_w64]

theorem rj_arith_v_add_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .add false true flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w32_gfx1250]

theorem rj_arith_v_add_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .add false true flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w64_gfx1250]

theorem rj_arith_v_sub_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .sub false true flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w32_gfx1250]

theorem rj_arith_v_sub_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .sub false true flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w64_gfx1250]

theorem rj_arith_v_subrev_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .subrev false true flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32_gfx1250]

theorem rj_arith_v_subrev_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .subrev false true flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64_gfx1250]

theorem rj_arith_v_mul_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .mul false true flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32_gfx1250]

theorem rj_arith_v_mul_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .mul false true flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w64_gfx1250]

namespace FpBinary

/-- The FP32 binary registry: every `src/fp/binary.cpp` entry point.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_fp.h:928-1068,1810-1857,2513-2528,3171-3232 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_add_f32_w32,
    rj_arith_v_add_f32_w64,
    rj_arith_v_sub_f32_w32,
    rj_arith_v_sub_f32_w64,
    rj_arith_v_subrev_f32_w32,
    rj_arith_v_subrev_f32_w64,
    rj_arith_v_min_f32_w32,
    rj_arith_v_min_f32_w64,
    rj_arith_v_max_f32_w32,
    rj_arith_v_max_f32_w64,
    rj_arith_v_min_f32_w32_gfx942,
    rj_arith_v_min_f32_w64_gfx942,
    rj_arith_v_max_f32_w32_gfx942,
    rj_arith_v_max_f32_w64_gfx942,
    rj_arith_v_mul_dx9_zero_f32_w32,
    rj_arith_v_mul_dx9_zero_f32_w64,
    rj_arith_v_mul_dx9_zero_f32_w32_gfx12,
    rj_arith_v_mul_dx9_zero_f32_w64_gfx12,
    rj_arith_v_min_num_f32_w32_gfx1250,
    rj_arith_v_min_num_f32_w64_gfx1250,
    rj_arith_v_max_num_f32_w32_gfx1250,
    rj_arith_v_max_num_f32_w64_gfx1250,
    rj_arith_v_minimum_f32_w32_gfx1250,
    rj_arith_v_minimum_f32_w64_gfx1250,
    rj_arith_v_maximum_f32_w32_gfx1250,
    rj_arith_v_maximum_f32_w64_gfx1250,
    rj_arith_v_add_f32_w32_gfx12,
    rj_arith_v_add_f32_w64_gfx12,
    rj_arith_v_sub_f32_w32_gfx12,
    rj_arith_v_sub_f32_w64_gfx12,
    rj_arith_v_subrev_f32_w32_gfx12,
    rj_arith_v_subrev_f32_w64_gfx12,
    rj_arith_v_mul_f32_w32_gfx12,
    rj_arith_v_mul_f32_w64_gfx12,
    rj_arith_v_mul_f32_w32,
    rj_arith_v_mul_f32_w64,
    rj_arith_v_min_num_f32_w32,
    rj_arith_v_min_num_f32_w64,
    rj_arith_v_max_num_f32_w32,
    rj_arith_v_max_num_f32_w64,
    rj_arith_v_minimum_f32_w32,
    rj_arith_v_minimum_f32_w64,
    rj_arith_v_maximum_f32_w32,
    rj_arith_v_maximum_f32_w64,
    rj_arith_v_add_f32_w32_gfx1250,
    rj_arith_v_add_f32_w64_gfx1250,
    rj_arith_v_sub_f32_w32_gfx1250,
    rj_arith_v_sub_f32_w64_gfx1250,
    rj_arith_v_subrev_f32_w32_gfx1250,
    rj_arith_v_subrev_f32_w64_gfx1250,
    rj_arith_v_mul_f32_w32_gfx1250,
    rj_arith_v_mul_f32_w64_gfx1250]

end FpBinary

end RjArith.Api
