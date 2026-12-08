-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Half

/-!
# FP16 and packed arithmetic mirrors

Entry-point mirrors of `src/fp/half_binary.cpp` (declared in `rj_arith_fp.h`): FP16 ADD, SUB,
SUBREV and MUL, the FP16 selections, ordinary and packed, for gfx10 (gfx1010, gfx1030), gfx11,
gfx12, CDNA (gfx908, gfx942, gfx950) and gfx1250, Wave32 and Wave64. The kernels are in
`RjArith.Amdgpu.Fp` (`RjArith.Amdgpu.Fp.Half`).

Every mirror returns `d` (FP16 elements, one VGPR) and its status word (`trapsts` or
`excp_flag_user`), ORed with the causes the call reports. NaN freedom follows the inventory
(`inventory/db/semantic_mapping.jsonl`, `modes[m].nan_freedom`, docs/SPEC.md §3): the written
elements of active lanes are free in the entry's loose modes, and in its per-call modes when
strict semantics (mode 2) reject the call; every other call is bit-exact.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace FpHalf

/-- Whether a call is NaN-free (docs/SPEC.md §3): its requested mode is one of the entry's `loose`
modes, or one of its `perCall` modes and strict semantics would reject the call
(`strictRejects`, which reruns the entry in mode 2: the best-effort fallback).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-23 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def nanFree (loose perCall : List Nat) (flags : BitVec 64) (strictRejects : Unit → Bool) : Bool :=
  let mode := semanticsField flags
  loose.contains mode || (perCall.contains mode && strictRejects ())

/-- `flags` with its semantics replaced by bit-exact strict (mode 2).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-23 @ e74d2436 -/
def strictFlags (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- The result of an FP16 entry: `d` as FP16 elements (element 0 the low half), the elements
`written` of the written lanes free when the call is NaN-free, and the status word `old` ORed
with the call's causes (the C entry ORs into `*trapsts`/`*excp_flag_user`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:604-610 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def halfOut {n : Nat} (free : Bool) (written : Nat → Bool) (statusName : String) (old : BitVec 32)
    (r : Amdgpu.Fp.BinaryResult n) : MirrorOut :=
  let fr : Freedom n := if free then Freedom.written r.written written else Freedom.exact
  let d : OutOperand n := { name := "d", layout := ⟨.f16, 1⟩, rep := #v[r.d], free := fr }
  ⟨n, [.vgprs d, .status statusName (old ||| r.causes)]⟩

/-- The FP16 elements an entry writes: both halves (packed), or the half `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:394-403 @ e74d2436 -/
def halfWritten (packed : Bool) (inst : BitVec 64) (e : Nat) : Bool :=
  packed || e == (if inst &&& aluHighD != 0 then 1 else 0)

/-- A two-source FP16 entry on `n` lanes (`d`, `a`, `b` and the status word `statusName`):
run `kernel` on the frame, then `halfOut` with the entry's NaN-freedom modes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:784-798 @ e74d2436 -/
def halfMirror2 (n : Nat) (statusName : String) (packed : Bool) (loose perCall : List Nat)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Amdgpu.Fp.BinaryResult n)) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let r ← kernel f.flags exec inst d a b
  let free := nanFree loose perCall f.flags fun _ =>
    kernel (strictFlags f.flags) exec inst d a b matches .error _
  return halfOut free (halfWritten packed inst) statusName status r

end FpHalf

open FpHalf

/-- `V_ADD_F16`, gfx11, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:784-796 @ e74d2436 -/
def rj_arith_v_add_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .add, rdna3 := true, exactCapable := true } false)

/-- `V_ADD_F16`, gfx12, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:801-814 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .add, exactCapable := true } false)

/-- `V_SUB_F16`, gfx11, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:819-831 @ e74d2436 -/
def rj_arith_v_sub_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .sub, rdna3 := true, exactCapable := true } false)

/-- `V_SUB_F16`, gfx12, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:836-849 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .sub, exactCapable := true } false)

/-- `V_SUBREV_F16`, gfx11, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:854-866 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .subrev, rdna3 := true, exactCapable := true } false)

/-- `V_SUBREV_F16`, gfx12, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:871-884 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .subrev, exactCapable := true } false)

/-- `V_MUL_F16`, gfx11, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:889-901 @ e74d2436 -/
def rj_arith_v_mul_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .mul, rdna3 := true, exactCapable := true } false)

/-- `V_MUL_F16`, gfx12, Wave32: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:906-919 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .mul, exactCapable := true } false)

/-- `V_MIN_NUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:924-936 @ e74d2436 -/
def rj_arith_v_min_num_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .minNum } false)

/-- `V_MAX_NUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:941-953 @ e74d2436 -/
def rj_arith_v_max_num_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .maxNum } false)

/-- `V_MINIMUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:958-971 @ e74d2436 -/
def rj_arith_v_minimum_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .minimum } false)

/-- `V_MAXIMUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:976-989 @ e74d2436 -/
def rj_arith_v_maximum_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfStrictEntry { op := .maximum } false)

/-- `V_PK_ADD_F16`, gfx12, Wave32: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:994-1011 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfPackedLooseEntry { op := .add, packed := true, exactCapable := true })

/-- `V_PK_MUL_F16`, gfx12, Wave32: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1016-1033 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfPackedLooseEntry { op := .mul, packed := true, exactCapable := true })

/-- `V_PK_MIN_NUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1038-1054 @ e74d2436 -/
def rj_arith_v_pk_min_num_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfStrictEntry { op := .minNum, packed := true, exactCapable := true } false)

/-- `V_PK_MAX_NUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1059-1075 @ e74d2436 -/
def rj_arith_v_pk_max_num_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfStrictEntry { op := .maxNum, packed := true, exactCapable := true } false)

/-- `V_PK_MINIMUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1080-1096 @ e74d2436 -/
def rj_arith_v_pk_minimum_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfStrictEntry { op := .minimum, packed := true, exactCapable := true } false)

/-- `V_PK_MAXIMUM_F16`, gfx12, Wave32: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1101-1117 @ e74d2436 -/
def rj_arith_v_pk_maximum_f16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.halfStrictEntry { op := .maximum, packed := true, exactCapable := true } false)

/-- `V_MIN_F16`, gfx11, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1122-1137 @ e74d2436 -/
def rj_arith_v_min_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .minLegacy, rdna3 := true } true)

/-- `V_MAX_F16`, gfx11, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1142-1157 @ e74d2436 -/
def rj_arith_v_max_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .maxLegacy, rdna3 := true } true)

/-- `V_PK_MIN_F16`, gfx11, Wave32: strict prologue, then the exact legacy selection; NaN-free: loose
in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1162-1174 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .minLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx11, Wave32: strict prologue, then the exact legacy selection; NaN-free: loose
in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1179-1191 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .maxLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_ADD_F16`, gfx11, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1196-1208 @ e74d2436 -/
def rj_arith_v_add_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .add, rdna3 := true, exactCapable := true } false)

/-- `V_ADD_F16`, gfx12, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1213-1226 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .add, exactCapable := true } false)

/-- `V_SUB_F16`, gfx11, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1231-1243 @ e74d2436 -/
def rj_arith_v_sub_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .sub, rdna3 := true, exactCapable := true } false)

/-- `V_SUB_F16`, gfx12, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1248-1261 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .sub, exactCapable := true } false)

/-- `V_SUBREV_F16`, gfx11, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1266-1278 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .subrev, rdna3 := true, exactCapable := true } false)

/-- `V_SUBREV_F16`, gfx12, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1283-1296 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .subrev, exactCapable := true } false)

/-- `V_MUL_F16`, gfx11, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1301-1313 @ e74d2436 -/
def rj_arith_v_mul_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .mul, rdna3 := true, exactCapable := true } false)

/-- `V_MUL_F16`, gfx12, Wave64: strict prologue, then `half_binary` (exact stages in the exact
modes); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1318-1331 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .mul, exactCapable := true } false)

/-- `V_MIN_NUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1336-1349 @ e74d2436 -/
def rj_arith_v_min_num_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .minNum } false)

/-- `V_MAX_NUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1354-1367 @ e74d2436 -/
def rj_arith_v_max_num_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .maxNum } false)

/-- `V_MINIMUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1372-1385 @ e74d2436 -/
def rj_arith_v_minimum_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .minimum } false)

/-- `V_MAXIMUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1390-1403 @ e74d2436 -/
def rj_arith_v_maximum_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfStrictEntryWave64 { op := .maximum } false)

/-- `V_PK_ADD_F16`, gfx12, Wave64: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1408-1425 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfPackedLooseEntryWave64 { op := .add, packed := true, exactCapable := true })

/-- `V_PK_MUL_F16`, gfx12, Wave64: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1430-1447 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfPackedLooseEntryWave64 { op := .mul, packed := true, exactCapable := true })

/-- `V_PK_MIN_NUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1452-1468 @ e74d2436 -/
def rj_arith_v_pk_min_num_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfStrictEntryWave64 { op := .minNum, packed := true, exactCapable := true } false)

/-- `V_PK_MAX_NUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1473-1489 @ e74d2436 -/
def rj_arith_v_pk_max_num_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfStrictEntryWave64 { op := .maxNum, packed := true, exactCapable := true } false)

/-- `V_PK_MINIMUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1494-1510 @ e74d2436 -/
def rj_arith_v_pk_minimum_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfStrictEntryWave64 { op := .minimum, packed := true, exactCapable := true } false)

/-- `V_PK_MAXIMUM_F16`, gfx12, Wave64: strict prologue, then the exact selection; NaN-free: loose in
mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1515-1531 @ e74d2436 -/
def rj_arith_v_pk_maximum_f16_w64 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.halfStrictEntryWave64 { op := .maximum, packed := true, exactCapable := true } false)

/-- `V_MIN_F16`, gfx11, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1536-1551 @ e74d2436 -/
def rj_arith_v_min_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .minLegacy, rdna3 := true } true)

/-- `V_MAX_F16`, gfx11, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1556-1571 @ e74d2436 -/
def rj_arith_v_max_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .maxLegacy, rdna3 := true } true)

/-- `V_PK_MIN_F16`, gfx11, Wave64: strict prologue, then the exact legacy selection; NaN-free: loose
in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1576-1588 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .minLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx11, Wave64: strict prologue, then the exact legacy selection; NaN-free: loose
in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1593-1605 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .maxLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_ADD_F16`, gfx11, Wave32: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1610-1623 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfPackedLooseEntry { op := .add, packed := true, rdna3 := true, exactCapable := true })

/-- `V_PK_MUL_F16`, gfx11, Wave32: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1628-1641 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfPackedLooseEntry { op := .mul, packed := true, rdna3 := true, exactCapable := true })

/-- `V_PK_ADD_F16`, gfx11, Wave64: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1646-1659 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfPackedLooseEntryWave64
      { op := .add, packed := true, rdna3 := true, exactCapable := true })

/-- `V_PK_MUL_F16`, gfx11, Wave64: Compatibility resolves to loose, then packed `half_binary`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1664-1677 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfPackedLooseEntryWave64
      { op := .mul, packed := true, rdna3 := true, exactCapable := true })

/-- `V_MIN_F16`, gfx942, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1680-1695 @ e74d2436 -/
def rj_arith_v_min_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .minLegacyCdna, rdna3 := true } true)

/-- `V_MIN_F16`, gfx942, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1698-1713 @ e74d2436 -/
def rj_arith_v_min_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .minLegacyCdna, rdna3 := true } true)

/-- `V_MAX_F16`, gfx942, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1716-1731 @ e74d2436 -/
def rj_arith_v_max_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .maxLegacyCdna, rdna3 := true } true)

/-- `V_MAX_F16`, gfx942, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1734-1749 @ e74d2436 -/
def rj_arith_v_max_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .maxLegacyCdna, rdna3 := true } true)

/-- `V_PK_MIN_F16`, gfx942, Wave32: strict prologue, then the exact legacy selection; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1752-1764 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .minLegacyCdna, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MIN_F16`, gfx942, Wave64: strict prologue, then the exact legacy selection; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1767-1779 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .minLegacyCdna, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx942, Wave32: strict prologue, then the exact legacy selection; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1782-1794 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .maxLegacyCdna, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx942, Wave64: strict prologue, then the exact legacy selection; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1797-1809 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .maxLegacyCdna, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_MIN_F16`, gfx950, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output (forwards to the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1812-1816 @ e74d2436 -/
def rj_arith_v_min_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .minLegacy, rdna3 := true } true)

/-- `V_MIN_F16`, gfx950, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output (forwards to the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1818-1822 @ e74d2436 -/
def rj_arith_v_min_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .minLegacy, rdna3 := true } true)

/-- `V_MAX_F16`, gfx950, Wave32: strict prologue, then the exact legacy selection with F16 SDWA
output (forwards to the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1824-1828 @ e74d2436 -/
def rj_arith_v_max_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfStrictEntry { op := .maxLegacy, rdna3 := true } true)

/-- `V_MAX_F16`, gfx950, Wave64: strict prologue, then the exact legacy selection with F16 SDWA
output (forwards to the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1830-1834 @ e74d2436 -/
def rj_arith_v_max_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfStrictEntryWave64 { op := .maxLegacy, rdna3 := true } true)

/-- `V_PK_MIN_F16`, gfx950, Wave32: strict prologue, then the exact legacy selection (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1836-1840 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .minLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MIN_F16`, gfx950, Wave64: strict prologue, then the exact legacy selection (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1842-1846 @ e74d2436 -/
def rj_arith_v_pk_min_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .minLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx950, Wave32: strict prologue, then the exact legacy selection (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1848-1852 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.halfStrictEntry
      { op := .maxLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MAX_F16`, gfx950, Wave64: strict prologue, then the exact legacy selection (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1854-1858 @ e74d2436 -/
def rj_arith_v_pk_max_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.halfStrictEntryWave64
      { op := .maxLegacy, packed := true, rdna3 := true, exactCapable := true } false)

/-- `V_PK_MINIMUM_F16`, gfx1250, Wave32: `cdna_packed_selection` around the packed strict entry;
NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1904-1910 @ e74d2436 -/
def rj_arith_v_pk_minimum_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] [1]
    (Fp.pkSelectionGfx1250 .minimum)

/-- `V_PK_MINIMUM_F16`, gfx1250, Wave64: `cdna_packed_selection` around the packed strict entry;
NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1913-1919 @ e74d2436 -/
def rj_arith_v_pk_minimum_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] [1]
    (Fp.pkSelectionGfx1250Wave64 .minimum)

/-- `V_PK_MAXIMUM_F16`, gfx1250, Wave32: `cdna_packed_selection` around the packed strict entry;
NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1922-1928 @ e74d2436 -/
def rj_arith_v_pk_maximum_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] [1]
    (Fp.pkSelectionGfx1250 .maximum)

/-- `V_PK_MAXIMUM_F16`, gfx1250, Wave64: `cdna_packed_selection` around the packed strict entry;
NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1931-1937 @ e74d2436 -/
def rj_arith_v_pk_maximum_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] [1]
    (Fp.pkSelectionGfx1250Wave64 .maximum)

/-- `V_ADD_F16`, gfx908, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1940-1945 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx908 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .add false true false)

/-- `V_ADD_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1948-1953 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .add false true true)

/-- `V_ADD_F16`, gfx908, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1956-1961 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx908 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .add false true false)

/-- `V_ADD_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1964-1969 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .add false true true)

/-- `V_SUB_F16`, gfx908, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1972-1977 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx908 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .sub false true false)

/-- `V_SUB_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1980-1985 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .sub false true true)

/-- `V_SUB_F16`, gfx908, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1988-1993 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx908 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .sub false true false)

/-- `V_SUB_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:1996-2001 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .sub false true true)

/-- `V_SUBREV_F16`, gfx908, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2004-2009 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx908 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .subrev false true false)

/-- `V_SUBREV_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2012-2017 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .subrev false true true)

/-- `V_SUBREV_F16`, gfx908, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2020-2025 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx908 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .subrev false true false)

/-- `V_SUBREV_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2028-2033 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .subrev false true true)

/-- `V_MUL_F16`, gfx908, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2036-2041 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx908 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .mul false true false)

/-- `V_MUL_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2044-2049 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .mul false true true)

/-- `V_MUL_F16`, gfx908, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2052-2057 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx908 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .mul false true false)

/-- `V_MUL_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages, with gfx942 causes); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2060-2065 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .mul false true true)

/-- `V_PK_MUL_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2068-2073 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" true [0, 1] []
    (Fp.cdnaBinary .mul true true false)

/-- `V_PK_MUL_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2076-2081 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" true [0, 1] []
    (Fp.cdnaBinaryWave64 .mul true true false)

/-- `V_PK_MUL_F16`, gfx1250, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2084-2090 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "trapsts" true [0, 1] []
    (Fp.cdnaBinary .mul true false false)

/-- `V_PK_MUL_F16`, gfx1250, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2092-2098 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "trapsts" true [0, 1] []
    (Fp.cdnaBinaryWave64 .mul true false false)

/-- `V_PK_ADD_F16`, gfx942, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2101-2106 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" true [0, 1] []
    (Fp.cdnaBinary .add true true false)

/-- `V_PK_ADD_F16`, gfx942, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2109-2114 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" true [0, 1] []
    (Fp.cdnaBinaryWave64 .add true true false)

/-- `V_ADD_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2116-2121 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] [1]
    (Fp.gfx950Binary .add false)

/-- `V_ADD_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2123-2128 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] [1]
    (Fp.gfx950BinaryWave64 .add false)

/-- `V_SUB_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2130-2135 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] [1]
    (Fp.gfx950Binary .sub false)

/-- `V_SUB_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2137-2142 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] [1]
    (Fp.gfx950BinaryWave64 .sub false)

/-- `V_SUBREV_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2144-2149 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] [1]
    (Fp.gfx950Binary .subrev false)

/-- `V_SUBREV_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2151-2156 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] [1]
    (Fp.gfx950BinaryWave64 .subrev false)

/-- `V_MUL_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2158-2163 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" false [0] [1]
    (Fp.gfx950Binary .mul false)

/-- `V_MUL_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2165-2170 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" false [0] [1]
    (Fp.gfx950BinaryWave64 .mul false)

/-- `V_PK_ADD_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2172-2177 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.gfx950Binary .add true)

/-- `V_PK_ADD_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2179-2184 @ e74d2436 -/
def rj_arith_v_pk_add_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.gfx950BinaryWave64 .add true)

/-- `V_PK_MUL_F16`, gfx950, Wave32: `gfx950_binary`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2186-2191 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.gfx950Binary .mul true)

/-- `V_PK_MUL_F16`, gfx950, Wave64: `gfx950_binary`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2193-2198 @ e74d2436 -/
def rj_arith_v_pk_mul_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.gfx950BinaryWave64 .mul true)

/-- `V_MUL_F16`, gfx1250, Wave32: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2201-2206 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.cdnaBinary .mul false false false)

/-- `V_MUL_F16`, gfx1250, Wave64: `cdna_binary` (no exact model; Compatibility runs the inherited
stages); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2209-2214 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.cdnaBinaryWave64 .mul false false false)

/-- `V_ADD_F16`, gfx1250, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2217-2223 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0, 1, 7] []
    (Fp.looseOnlyBinary .add false)

/-- `V_ADD_F16`, gfx1250, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2226-2232 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0, 1, 7] []
    (Fp.looseOnlyBinaryWave64 .add false)

/-- `V_SUB_F16`, gfx1250, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2235-2241 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0, 1, 7] []
    (Fp.looseOnlyBinary .sub false)

/-- `V_SUB_F16`, gfx1250, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2244-2250 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0, 1, 7] []
    (Fp.looseOnlyBinaryWave64 .sub false)

/-- `V_SUBREV_F16`, gfx1250, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2253-2259 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx1250 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0, 1] []
    (Fp.looseOnlyBinary .subrev false)

/-- `V_SUBREV_F16`, gfx1250, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2262-2268 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx1250 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0, 1] []
    (Fp.looseOnlyBinaryWave64 .subrev false)

/-- `V_ADD_F16`, gfx10, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2271-2276 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx10 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinary .add true)

/-- `V_ADD_F16`, gfx10, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2279-2284 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx10 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinaryWave64 .add true)

/-- `V_SUB_F16`, gfx10, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2287-2292 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx10 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinary .sub true)

/-- `V_SUB_F16`, gfx10, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2295-2300 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx10 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinaryWave64 .sub true)

/-- `V_SUBREV_F16`, gfx10, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2303-2308 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx10 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinary .subrev true)

/-- `V_SUBREV_F16`, gfx10, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2311-2316 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx10 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinaryWave64 .subrev true)

/-- `V_MUL_F16`, gfx10, Wave32: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2319-2324 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx10 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinary .mul true)

/-- `V_MUL_F16`, gfx10, Wave64: `loose_only_binary`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2327-2332 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx10 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.looseOnlyBinaryWave64 .mul true)

/-- `V_ADD_F16`, gfx1010, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2335-2340 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx1010 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .add true)

/-- `V_ADD_F16`, gfx1010, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2343-2348 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx1010 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .add true)

/-- `V_SUB_F16`, gfx1010, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2351-2356 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx1010 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .sub true)

/-- `V_SUB_F16`, gfx1010, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2359-2364 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx1010 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .sub true)

/-- `V_SUBREV_F16`, gfx1010, Wave32: `gfx10_binary_policy` (inherited Compatibility causes);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2367-2373 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx1010 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .subrev true)

/-- `V_SUBREV_F16`, gfx1010, Wave64: `gfx10_binary_policy` (inherited Compatibility causes);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2376-2382 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx1010 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .subrev true)

/-- `V_MUL_F16`, gfx1010, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2385-2390 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx1010 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .mul true)

/-- `V_MUL_F16`, gfx1010, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2393-2398 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx1010 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .mul true)

/-- `V_ADD_F16`, gfx1030, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2401-2406 @ e74d2436 -/
def rj_arith_v_add_f16_w32_gfx1030 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .add false)

/-- `V_ADD_F16`, gfx1030, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2409-2414 @ e74d2436 -/
def rj_arith_v_add_f16_w64_gfx1030 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .add false)

/-- `V_SUB_F16`, gfx1030, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2417-2422 @ e74d2436 -/
def rj_arith_v_sub_f16_w32_gfx1030 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .sub false)

/-- `V_SUB_F16`, gfx1030, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2425-2430 @ e74d2436 -/
def rj_arith_v_sub_f16_w64_gfx1030 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .sub false)

/-- `V_SUBREV_F16`, gfx1030, Wave32: `gfx10_binary_policy` (inherited Compatibility causes);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2433-2439 @ e74d2436 -/
def rj_arith_v_subrev_f16_w32_gfx1030 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .subrev false)

/-- `V_SUBREV_F16`, gfx1030, Wave64: `gfx10_binary_policy` (inherited Compatibility causes);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2442-2448 @ e74d2436 -/
def rj_arith_v_subrev_f16_w64_gfx1030 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .subrev false)

/-- `V_MUL_F16`, gfx1030, Wave32: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2451-2456 @ e74d2436 -/
def rj_arith_v_mul_f16_w32_gfx1030 : Mirror :=
  halfMirror2 32 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryPolicy .mul false)

/-- `V_MUL_F16`, gfx1030, Wave64: `gfx10_binary_policy` (inherited Compatibility causes); NaN-free:
loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:2459-2464 @ e74d2436 -/
def rj_arith_v_mul_f16_w64_gfx1030 : Mirror :=
  halfMirror2 64 "trapsts" false [0, 1] []
    (Fp.gfx10BinaryWave64 .mul false)

namespace FpHalf

/-- Every FP16 and packed arithmetic mirror, by upstream name.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:779-2466 @ e74d2436 -/
def registry : List (String × Mirror) := mirrors% [
    rj_arith_v_add_f16_w32,
    rj_arith_v_add_f16_w32_gfx12,
    rj_arith_v_sub_f16_w32,
    rj_arith_v_sub_f16_w32_gfx12,
    rj_arith_v_subrev_f16_w32,
    rj_arith_v_subrev_f16_w32_gfx12,
    rj_arith_v_mul_f16_w32,
    rj_arith_v_mul_f16_w32_gfx12,
    rj_arith_v_min_num_f16_w32,
    rj_arith_v_max_num_f16_w32,
    rj_arith_v_minimum_f16_w32,
    rj_arith_v_maximum_f16_w32,
    rj_arith_v_pk_add_f16_w32_gfx12,
    rj_arith_v_pk_mul_f16_w32_gfx12,
    rj_arith_v_pk_min_num_f16_w32,
    rj_arith_v_pk_max_num_f16_w32,
    rj_arith_v_pk_minimum_f16_w32,
    rj_arith_v_pk_maximum_f16_w32,
    rj_arith_v_min_f16_w32,
    rj_arith_v_max_f16_w32,
    rj_arith_v_pk_min_f16_w32,
    rj_arith_v_pk_max_f16_w32,
    rj_arith_v_add_f16_w64,
    rj_arith_v_add_f16_w64_gfx12,
    rj_arith_v_sub_f16_w64,
    rj_arith_v_sub_f16_w64_gfx12,
    rj_arith_v_subrev_f16_w64,
    rj_arith_v_subrev_f16_w64_gfx12,
    rj_arith_v_mul_f16_w64,
    rj_arith_v_mul_f16_w64_gfx12,
    rj_arith_v_min_num_f16_w64,
    rj_arith_v_max_num_f16_w64,
    rj_arith_v_minimum_f16_w64,
    rj_arith_v_maximum_f16_w64,
    rj_arith_v_pk_add_f16_w64_gfx12,
    rj_arith_v_pk_mul_f16_w64_gfx12,
    rj_arith_v_pk_min_num_f16_w64,
    rj_arith_v_pk_max_num_f16_w64,
    rj_arith_v_pk_minimum_f16_w64,
    rj_arith_v_pk_maximum_f16_w64,
    rj_arith_v_min_f16_w64,
    rj_arith_v_max_f16_w64,
    rj_arith_v_pk_min_f16_w64,
    rj_arith_v_pk_max_f16_w64,
    rj_arith_v_pk_add_f16_w32,
    rj_arith_v_pk_mul_f16_w32,
    rj_arith_v_pk_add_f16_w64,
    rj_arith_v_pk_mul_f16_w64,
    rj_arith_v_min_f16_w32_gfx942,
    rj_arith_v_min_f16_w64_gfx942,
    rj_arith_v_max_f16_w32_gfx942,
    rj_arith_v_max_f16_w64_gfx942,
    rj_arith_v_pk_min_f16_w32_gfx942,
    rj_arith_v_pk_min_f16_w64_gfx942,
    rj_arith_v_pk_max_f16_w32_gfx942,
    rj_arith_v_pk_max_f16_w64_gfx942,
    rj_arith_v_min_f16_w32_gfx950,
    rj_arith_v_min_f16_w64_gfx950,
    rj_arith_v_max_f16_w32_gfx950,
    rj_arith_v_max_f16_w64_gfx950,
    rj_arith_v_pk_min_f16_w32_gfx950,
    rj_arith_v_pk_min_f16_w64_gfx950,
    rj_arith_v_pk_max_f16_w32_gfx950,
    rj_arith_v_pk_max_f16_w64_gfx950,
    rj_arith_v_pk_minimum_f16_w32_gfx1250,
    rj_arith_v_pk_minimum_f16_w64_gfx1250,
    rj_arith_v_pk_maximum_f16_w32_gfx1250,
    rj_arith_v_pk_maximum_f16_w64_gfx1250,
    rj_arith_v_add_f16_w32_gfx908,
    rj_arith_v_add_f16_w32_gfx942,
    rj_arith_v_add_f16_w64_gfx908,
    rj_arith_v_add_f16_w64_gfx942,
    rj_arith_v_sub_f16_w32_gfx908,
    rj_arith_v_sub_f16_w32_gfx942,
    rj_arith_v_sub_f16_w64_gfx908,
    rj_arith_v_sub_f16_w64_gfx942,
    rj_arith_v_subrev_f16_w32_gfx908,
    rj_arith_v_subrev_f16_w32_gfx942,
    rj_arith_v_subrev_f16_w64_gfx908,
    rj_arith_v_subrev_f16_w64_gfx942,
    rj_arith_v_mul_f16_w32_gfx908,
    rj_arith_v_mul_f16_w32_gfx942,
    rj_arith_v_mul_f16_w64_gfx908,
    rj_arith_v_mul_f16_w64_gfx942,
    rj_arith_v_pk_mul_f16_w32_gfx942,
    rj_arith_v_pk_mul_f16_w64_gfx942,
    rj_arith_v_pk_mul_f16_w32_gfx1250,
    rj_arith_v_pk_mul_f16_w64_gfx1250,
    rj_arith_v_pk_add_f16_w32_gfx942,
    rj_arith_v_pk_add_f16_w64_gfx942,
    rj_arith_v_add_f16_w32_gfx950,
    rj_arith_v_add_f16_w64_gfx950,
    rj_arith_v_sub_f16_w32_gfx950,
    rj_arith_v_sub_f16_w64_gfx950,
    rj_arith_v_subrev_f16_w32_gfx950,
    rj_arith_v_subrev_f16_w64_gfx950,
    rj_arith_v_mul_f16_w32_gfx950,
    rj_arith_v_mul_f16_w64_gfx950,
    rj_arith_v_pk_add_f16_w32_gfx950,
    rj_arith_v_pk_add_f16_w64_gfx950,
    rj_arith_v_pk_mul_f16_w32_gfx950,
    rj_arith_v_pk_mul_f16_w64_gfx950,
    rj_arith_v_mul_f16_w32_gfx1250,
    rj_arith_v_mul_f16_w64_gfx1250,
    rj_arith_v_add_f16_w32_gfx1250,
    rj_arith_v_add_f16_w64_gfx1250,
    rj_arith_v_sub_f16_w32_gfx1250,
    rj_arith_v_sub_f16_w64_gfx1250,
    rj_arith_v_subrev_f16_w32_gfx1250,
    rj_arith_v_subrev_f16_w64_gfx1250,
    rj_arith_v_add_f16_w32_gfx10,
    rj_arith_v_add_f16_w64_gfx10,
    rj_arith_v_sub_f16_w32_gfx10,
    rj_arith_v_sub_f16_w64_gfx10,
    rj_arith_v_subrev_f16_w32_gfx10,
    rj_arith_v_subrev_f16_w64_gfx10,
    rj_arith_v_mul_f16_w32_gfx10,
    rj_arith_v_mul_f16_w64_gfx10,
    rj_arith_v_add_f16_w32_gfx1010,
    rj_arith_v_add_f16_w64_gfx1010,
    rj_arith_v_sub_f16_w32_gfx1010,
    rj_arith_v_sub_f16_w64_gfx1010,
    rj_arith_v_subrev_f16_w32_gfx1010,
    rj_arith_v_subrev_f16_w64_gfx1010,
    rj_arith_v_mul_f16_w32_gfx1010,
    rj_arith_v_mul_f16_w64_gfx1010,
    rj_arith_v_add_f16_w32_gfx1030,
    rj_arith_v_add_f16_w64_gfx1030,
    rj_arith_v_sub_f16_w32_gfx1030,
    rj_arith_v_sub_f16_w64_gfx1030,
    rj_arith_v_subrev_f16_w32_gfx1030,
    rj_arith_v_subrev_f16_w64_gfx1030,
    rj_arith_v_mul_f16_w32_gfx1030,
    rj_arith_v_mul_f16_w64_gfx1030]

end FpHalf

end RjArith.Api
