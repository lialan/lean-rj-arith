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

/-- `V_ADD_F32`, gfx11, Wave32: `binaryEntry .add .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:413-427 @ e74d2436 -/
def rj_arith_v_add_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .add .gfx11 true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_ADD_F32`, gfx11, Wave64: `binaryEntryWave64 .add .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:634-649 @ e74d2436 -/
def rj_arith_v_add_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .add .gfx11 true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUB_F32`, gfx11, Wave32: `binaryEntry .sub .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:442-456 @ e74d2436 -/
def rj_arith_v_sub_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .sub .gfx11 true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUB_F32`, gfx11, Wave64: `binaryEntryWave64 .sub .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:664-679 @ e74d2436 -/
def rj_arith_v_sub_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .sub .gfx11 true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUBREV_F32`, gfx11, Wave32: `binaryEntry .subrev .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:471-485 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .subrev .gfx11 true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_SUBREV_F32`, gfx11, Wave64: `binaryEntryWave64 .subrev .gfx11` with SDWA output;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:694-709 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .subrev .gfx11 true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx11, Wave32: `binaryEntry .minLegacy .gfx11` with SDWA output;
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:594-609 @ e74d2436 -/
def rj_arith_v_min_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .minLegacy .gfx11 true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx11, Wave64: `binaryEntryWave64 .minLegacy .gfx11` with SDWA output;
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:819-834 @ e74d2436 -/
def rj_arith_v_min_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .minLegacy .gfx11 true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx11, Wave32: `binaryEntry .maxLegacy .gfx11` with SDWA output;
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:614-629 @ e74d2436 -/
def rj_arith_v_max_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .maxLegacy .gfx11 true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx11, Wave64: `binaryEntryWave64 .maxLegacy .gfx11` with SDWA output;
legacy selection, two NaNs give A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:839-854 @ e74d2436 -/
def rj_arith_v_max_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .maxLegacy .gfx11 true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx942, Wave32: `binaryEntry .minLegacyCdna .gfx942Legacy` with SDWA output;
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:857-872 @ e74d2436 -/
def rj_arith_v_min_f32_w32_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .minLegacyCdna .gfx942Legacy true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_F32`, gfx942, Wave64: `binaryEntryWave64 .minLegacyCdna .gfx942Legacy` with SDWA output;
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:875-890 @ e74d2436 -/
def rj_arith_v_min_f32_w64_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .minLegacyCdna .gfx942Legacy true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx942, Wave32: `binaryEntry .maxLegacyCdna .gfx942Legacy` with SDWA output;
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:893-908 @ e74d2436 -/
def rj_arith_v_max_f32_w32_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .maxLegacyCdna .gfx942Legacy true f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MAX_F32`, gfx942, Wave64: `binaryEntryWave64 .maxLegacyCdna .gfx942Legacy` with SDWA output;
CDNA3/4 legacy selection, two NaNs give B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:911-926 @ e74d2436 -/
def rj_arith_v_max_f32_w64_gfx942 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .maxLegacyCdna .gfx942Legacy true f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx11, Wave32: `binaryEntry .mulDx9Zero .gfx11`;
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:560-572 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntry .mulDx9Zero .gfx11 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx11, Wave64: `binaryEntryWave64 .mulDx9Zero .gfx11`;
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:784-796 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryEntryWave64 .mulDx9Zero .gfx11 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx12, Wave32: `binaryEntry .mulDx9Zero .gfx12`;
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:577-589 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .mulDx9Zero .gfx12 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_DX9_ZERO_F32`, gfx12, Wave64: `binaryEntryWave64 .mulDx9Zero .gfx12`;
a zero source gives +0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:801-814 @ e74d2436 -/
def rj_arith_v_mul_dx9_zero_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .mulDx9Zero .gfx12 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx1250, Wave32: `binaryEntry .minNum .gfx1250`;
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:929-941 @ e74d2436 -/
def rj_arith_v_min_num_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .minNum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .minNum .gfx1250`;
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:944-957 @ e74d2436 -/
def rj_arith_v_min_num_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .minNum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx1250, Wave32: `binaryEntry .maxNum .gfx1250`;
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:960-972 @ e74d2436 -/
def rj_arith_v_max_num_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .maxNum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .maxNum .gfx1250`;
numeric selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:975-988 @ e74d2436 -/
def rj_arith_v_max_num_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .maxNum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx1250, Wave32: `binaryEntry .minimum .gfx1250`;
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:991-1003 @ e74d2436 -/
def rj_arith_v_minimum_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .minimum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .minimum .gfx1250`;
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1006-1019 @ e74d2436 -/
def rj_arith_v_minimum_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .minimum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx1250, Wave32: `binaryEntry .maximum .gfx1250`;
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1022-1034 @ e74d2436 -/
def rj_arith_v_maximum_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntry .maximum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx1250, Wave64: `binaryEntryWave64 .maximum .gfx1250`;
NaN-propagating selection, no Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1037-1050 @ e74d2436 -/
def rj_arith_v_maximum_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryEntryWave64 .maximum .gfx1250 false f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx12, Wave32: `binaryPolicy .add .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:432-437 @ e74d2436 -/
def rj_arith_v_add_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .add .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx12, Wave64: `binaryPolicyWave64 .add .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:654-659 @ e74d2436 -/
def rj_arith_v_add_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .add .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx12, Wave32: `binaryPolicy .sub .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:461-466 @ e74d2436 -/
def rj_arith_v_sub_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .sub .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx12, Wave64: `binaryPolicyWave64 .sub .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:684-689 @ e74d2436 -/
def rj_arith_v_sub_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .sub .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx12, Wave32: `binaryPolicy .subrev .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:490-495 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .subrev .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx12, Wave64: `binaryPolicyWave64 .subrev .gfx12`;
inherited Compatibility causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:714-719 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .subrev .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx12, Wave32: `binaryPolicy .mul .gfx12`;
the hardware MUL classifier in Compatibility and strict+status.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:510-515 @ e74d2436 -/
def rj_arith_v_mul_f32_w32_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .mul .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx12, Wave64: `binaryPolicyWave64 .mul .gfx12`;
the hardware MUL classifier in Compatibility and strict+status.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:734-739 @ e74d2436 -/
def rj_arith_v_mul_f32_w64_gfx12 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .mul .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx11, Wave32: `binaryPolicy .mul .gfx11`;
native-nearest MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:500-505 @ e74d2436 -/
def rj_arith_v_mul_f32_w32 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryPolicy .mul .gfx11 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MUL_F32`, gfx11, Wave64: `binaryPolicyWave64 .mul .gfx11`;
native-nearest MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:724-729 @ e74d2436 -/
def rj_arith_v_mul_f32_w64 : Mirror := fun f => do
  let status ← f.word "trapsts" 32
  let r ← Fp.binaryPolicyWave64 .mul .gfx11 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "trapsts" status r

/-- `V_MIN_NUM_F32`, gfx12, Wave32: `binaryPolicy .minNum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:520-525 @ e74d2436 -/
def rj_arith_v_min_num_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .minNum .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MIN_NUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .minNum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:744-749 @ e74d2436 -/
def rj_arith_v_min_num_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .minNum .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx12, Wave32: `binaryPolicy .maxNum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:530-535 @ e74d2436 -/
def rj_arith_v_max_num_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .maxNum .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAX_NUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .maxNum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:754-759 @ e74d2436 -/
def rj_arith_v_max_num_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .maxNum .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx12, Wave32: `binaryPolicy .minimum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:540-545 @ e74d2436 -/
def rj_arith_v_minimum_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .minimum .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MINIMUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .minimum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:764-769 @ e74d2436 -/
def rj_arith_v_minimum_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .minimum .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx12, Wave32: `binaryPolicy .maximum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:550-555 @ e74d2436 -/
def rj_arith_v_maximum_f32_w32 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .maximum .gfx12 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MAXIMUM_F32`, gfx12, Wave64: `binaryPolicyWave64 .maximum .gfx12`;
input causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:774-779 @ e74d2436 -/
def rj_arith_v_maximum_f32_w64 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .maximum .gfx12 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx1250, Wave32: `binaryPolicy .add .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1079-1084 @ e74d2436 -/
def rj_arith_v_add_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .add .gfx1250 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_ADD_F32`, gfx1250, Wave64: `binaryPolicyWave64 .add .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1087-1092 @ e74d2436 -/
def rj_arith_v_add_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .add .gfx1250 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx1250, Wave32: `binaryPolicy .sub .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1095-1100 @ e74d2436 -/
def rj_arith_v_sub_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .sub .gfx1250 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUB_F32`, gfx1250, Wave64: `binaryPolicyWave64 .sub .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1103-1108 @ e74d2436 -/
def rj_arith_v_sub_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .sub .gfx1250 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx1250, Wave32: `binaryPolicy .subrev .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1111-1117 @ e74d2436 -/
def rj_arith_v_subrev_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .subrev .gfx1250 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_SUBREV_F32`, gfx1250, Wave64: `binaryPolicyWave64 .subrev .gfx1250`;
strict rejected; Compatibility runs the strict model without causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1120-1126 @ e74d2436 -/
def rj_arith_v_subrev_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .subrev .gfx1250 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx1250, Wave32: `binaryPolicy .mul .gfx1250`;
strict rejected; range-only MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1129-1134 @ e74d2436 -/
def rj_arith_v_mul_f32_w32_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicy .mul .gfx1250 f.flags (← f.exec 32) (← f.instructionFlags)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-- `V_MUL_F32`, gfx1250, Wave64: `binaryPolicyWave64 .mul .gfx1250`;
strict rejected; range-only MUL causes in Compatibility.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1137-1142 @ e74d2436 -/
def rj_arith_v_mul_f32_w64_gfx1250 : Mirror := fun f => do
  let status ← f.word "excp_flag_user" 32
  let r ← Fp.binaryPolicyWave64 .mul .gfx1250 f.flags (← f.exec 64) (← f.instructionFlags)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)
  return fpBinaryOut f.flags "excp_flag_user" status r

/-! On complete frames each mirror is its kernel followed by `fpBinaryOut`. -/

theorem rj_arith_v_add_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .add .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_add_f32_w32]

theorem rj_arith_v_add_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .add .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_add_f32_w64]

theorem rj_arith_v_sub_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .sub .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_sub_f32_w32]

theorem rj_arith_v_sub_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .sub .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_sub_f32_w64]

theorem rj_arith_v_subrev_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .subrev .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32]

theorem rj_arith_v_subrev_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .subrev .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64]

theorem rj_arith_v_min_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .minLegacy .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w32]

theorem rj_arith_v_min_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .minLegacy .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w64]

theorem rj_arith_v_max_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .maxLegacy .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w32]

theorem rj_arith_v_max_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .maxLegacy .gfx11 true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w64]

theorem rj_arith_v_min_f32_w32_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w32_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .minLegacyCdna .gfx942Legacy true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w32_gfx942]

theorem rj_arith_v_min_f32_w64_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_f32_w64_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .minLegacyCdna .gfx942Legacy true flags inst exec d a b := by
  frame_simp [rj_arith_v_min_f32_w64_gfx942]

theorem rj_arith_v_max_f32_w32_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w32_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .maxLegacyCdna .gfx942Legacy true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w32_gfx942]

theorem rj_arith_v_max_f32_w64_gfx942_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_f32_w64_gfx942 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .maxLegacyCdna .gfx942Legacy true flags inst exec d a b := by
  frame_simp [rj_arith_v_max_f32_w64_gfx942]

theorem rj_arith_v_mul_dx9_zero_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntry .mulDx9Zero .gfx11 false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w32]

theorem rj_arith_v_mul_dx9_zero_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryEntryWave64 .mulDx9Zero .gfx11 false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w64]

theorem rj_arith_v_mul_dx9_zero_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .mulDx9Zero .gfx12 false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w32_gfx12]

theorem rj_arith_v_mul_dx9_zero_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_dx9_zero_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .mulDx9Zero .gfx12 false flags inst exec d a b := by
  frame_simp [rj_arith_v_mul_dx9_zero_f32_w64_gfx12]

theorem rj_arith_v_min_num_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .minNum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_min_num_f32_w32_gfx1250]

theorem rj_arith_v_min_num_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .minNum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_min_num_f32_w64_gfx1250]

theorem rj_arith_v_max_num_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .maxNum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_max_num_f32_w32_gfx1250]

theorem rj_arith_v_max_num_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .maxNum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_max_num_f32_w64_gfx1250]

theorem rj_arith_v_minimum_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .minimum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_minimum_f32_w32_gfx1250]

theorem rj_arith_v_minimum_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .minimum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_minimum_f32_w64_gfx1250]

theorem rj_arith_v_maximum_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntry .maximum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_maximum_f32_w32_gfx1250]

theorem rj_arith_v_maximum_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryEntryWave64 .maximum .gfx1250 false flags inst exec d a b := by
  frame_simp [rj_arith_v_maximum_f32_w64_gfx1250]

theorem rj_arith_v_add_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .add .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w32_gfx12]

theorem rj_arith_v_add_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .add .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w64_gfx12]

theorem rj_arith_v_sub_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .sub .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w32_gfx12]

theorem rj_arith_v_sub_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .sub .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w64_gfx12]

theorem rj_arith_v_subrev_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .subrev .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32_gfx12]

theorem rj_arith_v_subrev_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .subrev .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64_gfx12]

theorem rj_arith_v_mul_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .mul .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32_gfx12]

theorem rj_arith_v_mul_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .mul .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w64_gfx12]

theorem rj_arith_v_mul_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryPolicy .mul .gfx11 flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32]

theorem rj_arith_v_mul_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("trapsts", .ofWord status)]) =
      fpBinaryOut flags "trapsts" status <$> Fp.binaryPolicyWave64 .mul .gfx11 flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w64]

theorem rj_arith_v_min_num_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .minNum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_min_num_f32_w32]

theorem rj_arith_v_min_num_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_min_num_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .minNum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_min_num_f32_w64]

theorem rj_arith_v_max_num_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .maxNum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_max_num_f32_w32]

theorem rj_arith_v_max_num_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_max_num_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .maxNum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_max_num_f32_w64]

theorem rj_arith_v_minimum_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .minimum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_minimum_f32_w32]

theorem rj_arith_v_minimum_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_minimum_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .minimum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_minimum_f32_w64]

theorem rj_arith_v_maximum_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .maximum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_maximum_f32_w32]

theorem rj_arith_v_maximum_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_maximum_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .maximum .gfx12 flags exec inst d a b := by
  frame_simp [rj_arith_v_maximum_f32_w64]

theorem rj_arith_v_add_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .add .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w32_gfx1250]

theorem rj_arith_v_add_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_add_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .add .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_add_f32_w64_gfx1250]

theorem rj_arith_v_sub_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .sub .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w32_gfx1250]

theorem rj_arith_v_sub_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_sub_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .sub .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_sub_f32_w64_gfx1250]

theorem rj_arith_v_subrev_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .subrev .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w32_gfx1250]

theorem rj_arith_v_subrev_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_subrev_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .subrev .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_subrev_f32_w64_gfx1250]

theorem rj_arith_v_mul_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicy .mul .gfx1250 flags exec inst d a b := by
  frame_simp [rj_arith_v_mul_f32_w32_gfx1250]

theorem rj_arith_v_mul_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mul_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("excp_flag_user", .ofWord status)]) =
      fpBinaryOut flags "excp_flag_user" status <$> Fp.binaryPolicyWave64 .mul .gfx1250 flags exec inst d a b := by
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
