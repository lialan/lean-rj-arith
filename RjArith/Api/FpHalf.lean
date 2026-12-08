-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Half
import RjArith.Amdgpu.Fp.HalfFma
import RjArith.Amdgpu.Fp.Packed

/-!
# FP16 and packed arithmetic mirrors

Entry-point mirrors (declared in `rj_arith_fp.h`) of
- `src/fp/half_binary.cpp`: FP16 ADD, SUB, SUBREV and MUL, the FP16 selections, ordinary and
  packed, for gfx10 (gfx1010, gfx1030), gfx11, gfx12, CDNA (gfx908, gfx942, gfx950) and gfx1250;
- `src/fp/half_fma.cpp`: FP16 FMA, FMAC, FMAMK and FMAAK for gfx11 and gfx12;
- `src/fp/half_mad.cpp`: half MAD and MAD_LEGACY (gfx9 legacy, gfx90a, gfx950);
- `src/fp/packed_fma.cpp`: packed FP16 FMA and FMAC for gfx11, gfx12, gfx942 and gfx950;
- `src/fp/packed_bf16.cpp`: packed BF16 FMA, ADD, MUL, MIN_NUM and MAX_NUM (gfx1250);
- `src/fp/packed_f32.cpp`: packed FP32 FMA, ADD and MUL for gfx942, gfx950 and gfx1250.

Each in Wave32 and, where upstream has one, Wave64. The kernels are in `RjArith.Amdgpu.Fp`
(`RjArith.Amdgpu.Fp.Half`, `RjArith.Amdgpu.Fp.HalfFma`, `RjArith.Amdgpu.Fp.Packed`).

Every mirror returns `d` (FP16 or BF16 elements in one VGPR, or FP32 elements in two VGPRs for
packed FP32) and its status word (`trapsts` or `excp_flag_user`), ORed with the causes the call
reports. NaN freedom follows the inventory (`inventory/db/semantic_mapping.jsonl`,
`modes[m].nan_freedom`, docs/SPEC.md §3): the written elements of active lanes are free in the
entry's loose modes, and in its per-call modes when strict semantics (mode 2) reject the call;
every other call is bit-exact.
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

/-- The result of an FP16 (or BF16, `fmt`) entry: `d` as 16-bit elements (element 0 the low half),
the elements
`written` of the written lanes free when the call is NaN-free, and the status word `old` ORed
with the call's causes (the C entry ORs into `*trapsts`/`*excp_flag_user`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:604-610 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def halfOut {n : Nat} (free : Bool) (written : Nat → Bool) (statusName : String) (old : BitVec 32)
    (r : Amdgpu.Fp.BinaryResult n) (fmt : ElemFormat := .f16) : MirrorOut :=
  let fr : Freedom n := if free then Freedom.written r.written written else Freedom.exact
  let d : OutOperand n := { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d], free := fr }
  ⟨n, [.vgprs d, .status statusName (old ||| r.causes)]⟩

/-- The FP16 elements an entry writes: both halves (packed), or the half `ALU_HIGH_D` selects.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:394-403 @ e74d2436 -/
def halfWritten (packed : Bool) (inst : BitVec 64) (e : Nat) : Bool :=
  packed || e == (if inst &&& aluHighD != 0 then 1 else 0)

/-- A two-source 16-bit entry on `n` lanes (`d`, `a`, `b` and the status word `statusName`;
FMAC forms read `d` as the accumulator): run `kernel` on the frame, then `halfOut` with the entry's
NaN-freedom modes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:784-798 @ e74d2436 -/
def halfMirror2 (n : Nat) (statusName : String) (packed : Bool) (loose perCall : List Nat)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Amdgpu.Fp.BinaryResult n)) (fmt : ElemFormat := .f16) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let r ← kernel f.flags exec inst d a b
  let free := nanFree loose perCall f.flags fun _ =>
    kernel (strictFlags f.flags) exec inst d a b matches .error _
  return halfOut free (halfWritten packed inst) statusName status r fmt

/-- A three-source 16-bit entry on `n` lanes (`d`, `a`, `b`, `c` and the status word): as
`halfMirror2`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:204-213 @ e74d2436 -/
def halfMirror3 (n : Nat) (statusName : String) (packed : Bool) (loose perCall : List Nat)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Amdgpu.Fp.BinaryResult n)) (fmt : ElemFormat := .f16) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let c ← f.vgpr "c" n
  let r ← kernel f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    kernel (strictFlags f.flags) exec inst d a b c matches .error _
  return halfOut free (halfWritten packed inst) statusName status r fmt

/-- An FP16 FMAMK/FMAAK entry on `n` lanes (`d`, `a`, `b`, the 16-bit `literal` and the status
word): as `halfMirror2`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:245-272 @ e74d2436 -/
def halfMirrorLiteral (n : Nat) (statusName : String) (loose perCall : List Nat)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → BitVec 16 →
      Except RjError (Amdgpu.Fp.BinaryResult n)) : Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let literal ← f.word "literal" 16
  let r ← kernel f.flags exec inst d a b literal
  let free := nanFree loose perCall f.flags fun _ =>
    kernel (strictFlags f.flags) exec inst d a b literal matches .error _
  return halfOut free (halfWritten false inst) statusName status r

/-- A packed FP32 entry on `n` lanes: `d`, `a`, `b` (and `c` when `three`) are two VGPRs; run
`kernel` (a two-source kernel gets `d` as its unused C), then return `d` as FP32 elements with
both elements of active lanes free when the call is NaN-free, and the unchanged status word
(packed FP32 entries never write it).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:141-166 @ e74d2436 -/
def f32PairMirror (n : Nat) (statusName : String) (three : Bool) (loose : List Nat)
    (kernel : BitVec 64 → BitVec n → BitVec 64 → Vector (Vgpr n) 2 → Vector (Vgpr n) 2 →
      Vector (Vgpr n) 2 → Vector (Vgpr n) 2 → Except RjError (Vector (Vgpr n) 2)) :
    Mirror := fun f => do
  let status ← f.word statusName 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgprs "d" n 2
  let a ← f.vgprs "a" n 2
  let b ← f.vgprs "b" n 2
  let c ← if three then f.vgprs "c" n 2 else pure d
  let r ← kernel f.flags exec inst d a b c
  let fr : Freedom n := if nanFree loose [] f.flags (fun _ => false) then
      Freedom.written exec fun _ => true
    else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨.f32, 2⟩, rep := r, free := fr }
  return ⟨n, [.vgprs out, .status statusName status]⟩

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

/-- `V_FMA_F16`, gfx12, Wave32: resolve Compatibility to strict, then `run` (DPP routes A);
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:207-213 @ e74d2436 -/
def rj_arith_v_fma_f16_w32_gfx12 : Mirror :=
  halfMirror3 32 "excp_flag_user" false [0] []
    (Fp.halfFmaEntry false)

/-- `V_FMAC_F16`, gfx12, Wave32: resolve Compatibility to strict, FMAC validation, then `run` with C
= D; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:218-243 @ e74d2436 -/
def rj_arith_v_fmac_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" false [0] []
    (Fp.halfFmacEntry false)

/-- `V_FMAMK_F16`, gfx12, Wave32: resolve Compatibility to strict, no DPP, then `run` on `A*K+B`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:248-257 @ e74d2436 -/
def rj_arith_v_fmamk_f16_w32_gfx12 : Mirror :=
  halfMirrorLiteral 32 "excp_flag_user" [0] []
    (Fp.halfFmaLiteralEntry true false)

/-- `V_FMAAK_F16`, gfx12, Wave32: resolve Compatibility to strict, no DPP, then `run` on `A*B+K`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:262-272 @ e74d2436 -/
def rj_arith_v_fmaak_f16_w32_gfx12 : Mirror :=
  halfMirrorLiteral 32 "excp_flag_user" [0] []
    (Fp.halfFmaLiteralEntry false false)

/-- `V_FMA_F16`, gfx12, Wave64: resolve Compatibility to strict, then `run` (DPP routes A);
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:277-283 @ e74d2436 -/
def rj_arith_v_fma_f16_w64_gfx12 : Mirror :=
  halfMirror3 64 "excp_flag_user" false [0] []
    (Fp.halfFmaEntryWave64 false)

/-- `V_FMAC_F16`, gfx12, Wave64: resolve Compatibility to strict, FMAC validation, then `run` with C
= D; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:288-308 @ e74d2436 -/
def rj_arith_v_fmac_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" false [0] []
    (Fp.halfFmacEntryWave64 false)

/-- `V_FMAMK_F16`, gfx12, Wave64: resolve Compatibility to strict, no DPP, then `run` on `A*K+B`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:313-322 @ e74d2436 -/
def rj_arith_v_fmamk_f16_w64_gfx12 : Mirror :=
  halfMirrorLiteral 64 "excp_flag_user" [0] []
    (Fp.halfFmaLiteralEntryWave64 true false)

/-- `V_FMAAK_F16`, gfx12, Wave64: resolve Compatibility to strict, no DPP, then `run` on `A*B+K`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:327-337 @ e74d2436 -/
def rj_arith_v_fmaak_f16_w64_gfx12 : Mirror :=
  halfMirrorLiteral 64 "excp_flag_user" [0] []
    (Fp.halfFmaLiteralEntryWave64 false false)

/-- `V_FMA_F16`, gfx11, Wave32: resolve Compatibility to strict, then `run` (DPP routes A);
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:341-347 @ e74d2436 -/
def rj_arith_v_fma_f16_w32 : Mirror :=
  halfMirror3 32 "trapsts" false [0] []
    (Fp.halfFmaEntry true)

/-- `V_FMA_F16`, gfx11, Wave64: resolve Compatibility to strict, then `run` (DPP routes A);
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:351-357 @ e74d2436 -/
def rj_arith_v_fma_f16_w64 : Mirror :=
  halfMirror3 64 "trapsts" false [0] []
    (Fp.halfFmaEntryWave64 true)

/-- `V_FMAC_F16`, gfx11, Wave32: resolve Compatibility to strict, FMAC validation, then `run` with C
= D; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:361-388 @ e74d2436 -/
def rj_arith_v_fmac_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" false [0] []
    (Fp.halfFmacEntry true)

/-- `V_FMAC_F16`, gfx11, Wave64: resolve Compatibility to strict, FMAC validation, then `run` with C
= D; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:392-414 @ e74d2436 -/
def rj_arith_v_fmac_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" false [0] []
    (Fp.halfFmacEntryWave64 true)

/-- `V_FMAMK_F16`, gfx11, Wave32: resolve Compatibility to strict, no DPP, then `run` on `A*K+B`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:418-427 @ e74d2436 -/
def rj_arith_v_fmamk_f16_w32 : Mirror :=
  halfMirrorLiteral 32 "trapsts" [0] []
    (Fp.halfFmaLiteralEntry true true)

/-- `V_FMAMK_F16`, gfx11, Wave64: resolve Compatibility to strict, no DPP, then `run` on `A*K+B`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:431-440 @ e74d2436 -/
def rj_arith_v_fmamk_f16_w64 : Mirror :=
  halfMirrorLiteral 64 "trapsts" [0] []
    (Fp.halfFmaLiteralEntryWave64 true true)

/-- `V_FMAAK_F16`, gfx11, Wave32: resolve Compatibility to strict, no DPP, then `run` on `A*B+K`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:444-453 @ e74d2436 -/
def rj_arith_v_fmaak_f16_w32 : Mirror :=
  halfMirrorLiteral 32 "trapsts" [0] []
    (Fp.halfFmaLiteralEntry false true)

/-- `V_FMAAK_F16`, gfx11, Wave64: resolve Compatibility to strict, no DPP, then `run` on `A*B+K`;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:457-466 @ e74d2436 -/
def rj_arith_v_fmaak_f16_w64 : Mirror :=
  halfMirrorLiteral 64 "trapsts" [0] []
    (Fp.halfFmaLiteralEntryWave64 false true)

/-- `V_MAD_F16`, gfx11, Wave32: `run` (rounded FP32 intermediate); NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:183-187 @ e74d2436 -/
def rj_arith_v_mad_f16_w32 : Mirror :=
  halfMirror3 32 "trapsts" false [0, 1, 7] []
    (Fp.halfMad false)

/-- `V_MAD_F16`, gfx11, Wave64: `run` (rounded FP32 intermediate); NaN-free: loose in modes 0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:190-194 @ e74d2436 -/
def rj_arith_v_mad_f16_w64 : Mirror :=
  halfMirror3 64 "trapsts" false [0, 1, 7] []
    (Fp.halfMadWave64 false)

/-- `V_MAD_LEGACY_F16`, gfx11, Wave32: `run` (rounded FP32 intermediate); NaN-free: loose in modes
0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:197-202 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w32 : Mirror :=
  halfMirror3 32 "trapsts" false [0, 1, 7] []
    (Fp.halfMad false)

/-- `V_MAD_LEGACY_F16`, gfx11, Wave64: `run` (rounded FP32 intermediate); NaN-free: loose in modes
0, 1, 7.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:205-210 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w64 : Mirror :=
  halfMirror3 64 "trapsts" false [0, 1, 7] []
    (Fp.halfMadWave64 false)

/-- `V_MAD_F16`, gfx90a, Wave32: `run<true>` (two separately rounded FP16 steps in Compatibility);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:213-218 @ e74d2436 -/
def rj_arith_v_mad_f16_w32_gfx90a : Mirror :=
  halfMirror3 32 "trapsts" false [0, 1] []
    (Fp.halfMad true)

/-- `V_MAD_F16`, gfx90a, Wave64: `run<true>` (two separately rounded FP16 steps in Compatibility);
NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:221-226 @ e74d2436 -/
def rj_arith_v_mad_f16_w64_gfx90a : Mirror :=
  halfMirror3 64 "trapsts" false [0, 1] []
    (Fp.halfMadWave64 true)

/-- `V_MAD_LEGACY_F16`, gfx90a, Wave32: `run<true>` (two separately rounded FP16 steps in
Compatibility); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:229-235 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w32_gfx90a : Mirror :=
  halfMirror3 32 "trapsts" false [0, 1] []
    (Fp.halfMad true)

/-- `V_MAD_LEGACY_F16`, gfx90a, Wave64: `run<true>` (two separately rounded FP16 steps in
Compatibility); NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:238-244 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w64_gfx90a : Mirror :=
  halfMirror3 64 "trapsts" false [0, 1] []
    (Fp.halfMadWave64 true)

/-- `V_MAD_F16`, gfx950, Wave32: `run_gfx950` (two separately rounded FP16 steps in the exact modes
or with a guest rounding); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:246-251 @ e74d2436 -/
def rj_arith_v_mad_f16_w32_gfx950 : Mirror :=
  halfMirror3 32 "trapsts" false [0] []
    (Fp.halfMadGfx950)

/-- `V_MAD_F16`, gfx950, Wave64: `run_gfx950` (two separately rounded FP16 steps in the exact modes
or with a guest rounding); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:253-258 @ e74d2436 -/
def rj_arith_v_mad_f16_w64_gfx950 : Mirror :=
  halfMirror3 64 "trapsts" false [0] []
    (Fp.halfMadGfx950Wave64)

/-- `V_MAD_LEGACY_F16`, gfx950, Wave32: `run_gfx950` (two separately rounded FP16 steps in the exact
modes or with a guest rounding); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:260-266 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w32_gfx950 : Mirror :=
  halfMirror3 32 "trapsts" false [0] []
    (Fp.halfMadGfx950)

/-- `V_MAD_LEGACY_F16`, gfx950, Wave64: `run_gfx950` (two separately rounded FP16 steps in the exact
modes or with a guest rounding); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:268-274 @ e74d2436 -/
def rj_arith_v_mad_legacy_f16_w64_gfx950 : Mirror :=
  halfMirror3 64 "trapsts" false [0] []
    (Fp.halfMadGfx950Wave64)

/-- `V_PK_FMA_F16`, gfx12, Wave32: resolve Compatibility to strict, then packed `run`; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:166-178 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w32_gfx12 : Mirror :=
  halfMirror3 32 "excp_flag_user" true [0] []
    (Fp.packedFmaEntry { rdna3 := false } false)

/-- `V_PK_FMAC_F16`, gfx12, Wave32: resolve Compatibility to strict, then packed `run` with C = D;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:183-194 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w32_gfx12 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0] []
    (Fp.packedFmacEntry { rdna3 := false, accumulate := true } false)

/-- `V_PK_FMA_F16`, gfx12, Wave64: resolve Compatibility to strict, then packed `run`; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:199-211 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w64_gfx12 : Mirror :=
  halfMirror3 64 "excp_flag_user" true [0] []
    (Fp.packedFmaEntryWave64 { rdna3 := false } false)

/-- `V_PK_FMAC_F16`, gfx12, Wave64: resolve Compatibility to strict, then packed `run` with C = D;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:216-227 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w64_gfx12 : Mirror :=
  halfMirror2 64 "excp_flag_user" true [0] []
    (Fp.packedFmacEntryWave64 { rdna3 := false, accumulate := true } false)

/-- `V_PK_FMA_F16`, gfx11, Wave32: resolve Compatibility to strict, then packed `run`; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:231-243 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w32 : Mirror :=
  halfMirror3 32 "trapsts" true [0] []
    (Fp.packedFmaEntry { rdna3 := true } false)

/-- `V_PK_FMAC_F16`, gfx11, Wave32: resolve Compatibility to strict, then packed `run` with C = D;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:247-258 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w32 : Mirror :=
  halfMirror2 32 "trapsts" true [0] []
    (Fp.packedFmacEntry { rdna3 := true, accumulate := true } false)

/-- `V_PK_FMA_F16`, gfx11, Wave64: resolve Compatibility to strict, then packed `run`; NaN-free:
loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:262-274 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w64 : Mirror :=
  halfMirror3 64 "trapsts" true [0] []
    (Fp.packedFmaEntryWave64 { rdna3 := true } false)

/-- `V_PK_FMAC_F16`, gfx11, Wave64: resolve Compatibility to strict, then packed `run` with C = D;
NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:278-289 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w64 : Mirror :=
  halfMirror2 64 "trapsts" true [0] []
    (Fp.packedFmacEntryWave64 { rdna3 := true, accumulate := true } false)

/-- `V_PK_FMAC_F16`, gfx942, Wave32: CDNA FMAC; a requested strict mode is refused; NaN-free: loose
in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:293-309 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w32_gfx942 : Mirror :=
  halfMirror2 32 "trapsts" true [0, 1] []
    (Fp.packedFmacEntry { rdna3 := true, accumulate := true, cdna := true } true)

/-- `V_PK_FMAC_F16`, gfx942, Wave64: CDNA FMAC; a requested strict mode is refused; NaN-free: loose
in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:313-329 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w64_gfx942 : Mirror :=
  halfMirror2 64 "trapsts" true [0, 1] []
    (Fp.packedFmacEntryWave64 { rdna3 := true, accumulate := true, cdna := true } true)

/-- `V_PK_FMA_F16`, gfx950, Wave32: resolve Compatibility to strict, then packed `run` (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:331-336 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w32_gfx950 : Mirror :=
  halfMirror3 32 "trapsts" true [0] []
    (Fp.packedFmaEntry { rdna3 := true } false)

/-- `V_PK_FMA_F16`, gfx950, Wave64: resolve Compatibility to strict, then packed `run` (forwards to
the unsuffixed entry); NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:338-343 @ e74d2436 -/
def rj_arith_v_pk_fma_f16_w64_gfx950 : Mirror :=
  halfMirror3 64 "trapsts" true [0] []
    (Fp.packedFmaEntryWave64 { rdna3 := true } false)

/-- `V_PK_FMAC_F16`, gfx950, Wave32: CDNA FMAC; a requested strict mode refuses SDWA; NaN-free:
loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:345-366 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w32_gfx950 : Mirror :=
  halfMirror2 32 "trapsts" true [0] [1]
    (Fp.pkFmacGfx950)

/-- `V_PK_FMAC_F16`, gfx950, Wave64: CDNA FMAC; a requested strict mode refuses SDWA; NaN-free:
loose in mode 0; per call in mode 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:368-390 @ e74d2436 -/
def rj_arith_v_pk_fmac_f16_w64_gfx950 : Mirror :=
  halfMirror2 64 "trapsts" true [0] [1]
    (Fp.pkFmacGfx950Wave64)

/-- `V_PK_FMA_BF16`, gfx1250, Wave32: packed BF16 `run<Fma>`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:143-148 @ e74d2436 -/
def rj_arith_v_pk_fma_bf16_w32 : Mirror :=
  halfMirror3 32 "excp_flag_user" true [0, 1] []
    (Fp.packedBf16 .fma) (fmt := .bf16)

/-- `V_PK_ADD_BF16`, gfx1250, Wave32: packed BF16 `run`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:151-156 @ e74d2436 -/
def rj_arith_v_pk_add_bf16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0, 1] []
    (Fp.packedBf16Binary .add) (fmt := .bf16)

/-- `V_PK_MUL_BF16`, gfx1250, Wave32: packed BF16 `run`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:159-164 @ e74d2436 -/
def rj_arith_v_pk_mul_bf16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0, 1] []
    (Fp.packedBf16Binary .mul) (fmt := .bf16)

/-- `V_PK_MIN_NUM_BF16`, gfx1250, Wave32: packed BF16 `run`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:167-172 @ e74d2436 -/
def rj_arith_v_pk_min_num_bf16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0, 1] []
    (Fp.packedBf16Binary .min) (fmt := .bf16)

/-- `V_PK_MAX_NUM_BF16`, gfx1250, Wave32: packed BF16 `run`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:175-180 @ e74d2436 -/
def rj_arith_v_pk_max_num_bf16_w32 : Mirror :=
  halfMirror2 32 "excp_flag_user" true [0, 1] []
    (Fp.packedBf16Binary .max) (fmt := .bf16)

/-- `V_PK_FMA_F32`, gfx942, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:161-166 @ e74d2436 -/
def rj_arith_v_pk_fma_f32_w32_gfx942 : Mirror :=
  f32PairMirror 32 "trapsts" true [0, 1]
    (Fp.packedF32 .fma true false)

/-- `V_PK_FMA_F32`, gfx942, Wave64: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:169-174 @ e74d2436 -/
def rj_arith_v_pk_fma_f32_w64_gfx942 : Mirror :=
  f32PairMirror 64 "trapsts" true [0, 1]
    (Fp.packedF32Wave64 .fma true false)

/-- `V_PK_FMA_F32`, gfx1250, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:177-183 @ e74d2436 -/
def rj_arith_v_pk_fma_f32_w32_gfx1250 : Mirror :=
  f32PairMirror 32 "excp_flag_user" true [0, 1]
    (Fp.packedF32 .fma false false)

/-- `V_PK_ADD_F32`, gfx942, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:186-191 @ e74d2436 -/
def rj_arith_v_pk_add_f32_w32_gfx942 : Mirror :=
  f32PairMirror 32 "trapsts" false [0, 1]
    (Fp.packedF32 .add true false)

/-- `V_PK_ADD_F32`, gfx942, Wave64: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:194-199 @ e74d2436 -/
def rj_arith_v_pk_add_f32_w64_gfx942 : Mirror :=
  f32PairMirror 64 "trapsts" false [0, 1]
    (Fp.packedF32Wave64 .add true false)

/-- `V_PK_ADD_F32`, gfx1250, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:202-208 @ e74d2436 -/
def rj_arith_v_pk_add_f32_w32_gfx1250 : Mirror :=
  f32PairMirror 32 "excp_flag_user" false [0, 1]
    (Fp.packedF32 .add false false)

/-- `V_PK_MUL_F32`, gfx942, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:211-216 @ e74d2436 -/
def rj_arith_v_pk_mul_f32_w32_gfx942 : Mirror :=
  f32PairMirror 32 "trapsts" false [0, 1]
    (Fp.packedF32 .mul true false)

/-- `V_PK_MUL_F32`, gfx942, Wave64: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:219-224 @ e74d2436 -/
def rj_arith_v_pk_mul_f32_w64_gfx942 : Mirror :=
  f32PairMirror 64 "trapsts" false [0, 1]
    (Fp.packedF32Wave64 .mul true false)

/-- `V_PK_MUL_F32`, gfx1250, Wave32: `packed_arithmetic`; NaN-free: loose in modes 0, 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:227-233 @ e74d2436 -/
def rj_arith_v_pk_mul_f32_w32_gfx1250 : Mirror :=
  f32PairMirror 32 "excp_flag_user" false [0, 1]
    (Fp.packedF32 .mul false false)

/-- `V_PK_FMA_F32`, gfx950, Wave32: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:235-241 @ e74d2436 -/
def rj_arith_v_pk_fma_f32_w32_gfx950 : Mirror :=
  f32PairMirror 32 "trapsts" true [0]
    (Fp.packedF32 .fma true true)

/-- `V_PK_FMA_F32`, gfx950, Wave64: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:243-249 @ e74d2436 -/
def rj_arith_v_pk_fma_f32_w64_gfx950 : Mirror :=
  f32PairMirror 64 "trapsts" true [0]
    (Fp.packedF32Wave64 .fma true true)

/-- `V_PK_ADD_F32`, gfx950, Wave32: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:251-256 @ e74d2436 -/
def rj_arith_v_pk_add_f32_w32_gfx950 : Mirror :=
  f32PairMirror 32 "trapsts" false [0]
    (Fp.packedF32 .add true true)

/-- `V_PK_ADD_F32`, gfx950, Wave64: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:258-263 @ e74d2436 -/
def rj_arith_v_pk_add_f32_w64_gfx950 : Mirror :=
  f32PairMirror 64 "trapsts" false [0]
    (Fp.packedF32Wave64 .add true true)

/-- `V_PK_MUL_F32`, gfx950, Wave32: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:265-270 @ e74d2436 -/
def rj_arith_v_pk_mul_f32_w32_gfx950 : Mirror :=
  f32PairMirror 32 "trapsts" false [0]
    (Fp.packedF32 .mul true true)

/-- `V_PK_MUL_F32`, gfx950, Wave64: `packed_arithmetic`; NaN-free: loose in mode 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:272-277 @ e74d2436 -/
def rj_arith_v_pk_mul_f32_w64_gfx950 : Mirror :=
  f32PairMirror 64 "trapsts" false [0]
    (Fp.packedF32Wave64 .mul true true)

namespace FpHalf

/-- Every FP16 and packed arithmetic mirror, by upstream name.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_binary.cpp:779-2464 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_fma.cpp:204-466 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_mad.cpp:181-274 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_fma.cpp:163-390 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:142-180 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:160-277 @ e74d2436 -/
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
    rj_arith_v_mul_f16_w64_gfx1030,
    rj_arith_v_fma_f16_w32_gfx12,
    rj_arith_v_fmac_f16_w32_gfx12,
    rj_arith_v_fmamk_f16_w32_gfx12,
    rj_arith_v_fmaak_f16_w32_gfx12,
    rj_arith_v_fma_f16_w64_gfx12,
    rj_arith_v_fmac_f16_w64_gfx12,
    rj_arith_v_fmamk_f16_w64_gfx12,
    rj_arith_v_fmaak_f16_w64_gfx12,
    rj_arith_v_fma_f16_w32,
    rj_arith_v_fma_f16_w64,
    rj_arith_v_fmac_f16_w32,
    rj_arith_v_fmac_f16_w64,
    rj_arith_v_fmamk_f16_w32,
    rj_arith_v_fmamk_f16_w64,
    rj_arith_v_fmaak_f16_w32,
    rj_arith_v_fmaak_f16_w64,
    rj_arith_v_mad_f16_w32,
    rj_arith_v_mad_f16_w64,
    rj_arith_v_mad_legacy_f16_w32,
    rj_arith_v_mad_legacy_f16_w64,
    rj_arith_v_mad_f16_w32_gfx90a,
    rj_arith_v_mad_f16_w64_gfx90a,
    rj_arith_v_mad_legacy_f16_w32_gfx90a,
    rj_arith_v_mad_legacy_f16_w64_gfx90a,
    rj_arith_v_mad_f16_w32_gfx950,
    rj_arith_v_mad_f16_w64_gfx950,
    rj_arith_v_mad_legacy_f16_w32_gfx950,
    rj_arith_v_mad_legacy_f16_w64_gfx950,
    rj_arith_v_pk_fma_f16_w32_gfx12,
    rj_arith_v_pk_fmac_f16_w32_gfx12,
    rj_arith_v_pk_fma_f16_w64_gfx12,
    rj_arith_v_pk_fmac_f16_w64_gfx12,
    rj_arith_v_pk_fma_f16_w32,
    rj_arith_v_pk_fmac_f16_w32,
    rj_arith_v_pk_fma_f16_w64,
    rj_arith_v_pk_fmac_f16_w64,
    rj_arith_v_pk_fmac_f16_w32_gfx942,
    rj_arith_v_pk_fmac_f16_w64_gfx942,
    rj_arith_v_pk_fma_f16_w32_gfx950,
    rj_arith_v_pk_fma_f16_w64_gfx950,
    rj_arith_v_pk_fmac_f16_w32_gfx950,
    rj_arith_v_pk_fmac_f16_w64_gfx950,
    rj_arith_v_pk_fma_bf16_w32,
    rj_arith_v_pk_add_bf16_w32,
    rj_arith_v_pk_mul_bf16_w32,
    rj_arith_v_pk_min_num_bf16_w32,
    rj_arith_v_pk_max_num_bf16_w32,
    rj_arith_v_pk_fma_f32_w32_gfx942,
    rj_arith_v_pk_fma_f32_w64_gfx942,
    rj_arith_v_pk_fma_f32_w32_gfx1250,
    rj_arith_v_pk_add_f32_w32_gfx942,
    rj_arith_v_pk_add_f32_w64_gfx942,
    rj_arith_v_pk_add_f32_w32_gfx1250,
    rj_arith_v_pk_mul_f32_w32_gfx942,
    rj_arith_v_pk_mul_f32_w64_gfx942,
    rj_arith_v_pk_mul_f32_w32_gfx1250,
    rj_arith_v_pk_fma_f32_w32_gfx950,
    rj_arith_v_pk_fma_f32_w64_gfx950,
    rj_arith_v_pk_add_f32_w32_gfx950,
    rj_arith_v_pk_add_f32_w64_gfx950,
    rj_arith_v_pk_mul_f32_w32_gfx950,
    rj_arith_v_pk_mul_f32_w64_gfx950]

end FpHalf

end RjArith.Api
