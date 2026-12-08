-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Int.Add
import RjArith.Int.Int16
import RjArith.Int.Int16Ternary
import RjArith.Int.Ternary
import RjArith.Int.MinMax

/-!
Entry-point mirrors of the integer arithmetic unit of `rj_arith_integer.h`: 32-bit add/subtract
(`integer_add.cpp`), 16-bit arithmetic (`integer16.cpp`), 16-bit multiply-add and selections
(`integer16_ternary.cpp`), three-input operations (`integer_ternary.cpp`) and 32-bit selections
(`integer_minmax.cpp`).

Every VALU entry point of these files has the same shape: resolve Compatibility to strict and
reject reserved semantics (`resolveAndValidate`), for packed forms reject controls above bit 31,
then run the Wave32 or Wave64 template of its family with the entry's operation and signedness.
The mirrors are therefore instances of two frame adapters, `IntegerArith.vop2` (sources A, B)
and `IntegerArith.vop3` (sources A, B, C), applied to a typed kernel; `vop2_eq`/`vop3_eq` state
that an adapter is that prologue followed by the kernel, so each mirror `vop2 n ctl p k`
unfolds (by `rfl`) to an instance of them; `vop2_ofVgprs`, `vop3_ofVgprs`, `vop2_complete_mode`
and `vop3_complete_mode` are the `_eq` theorems on complete frames. The destination `d` is one
integer VGPR; outputs are exact in every mode (integer results have no NaN freedom). The
controls are the `instruction_flags` argument (`Frame.instructionFlags`) or, where the header
names it so, a value parameter `mode` (`IntegerArith.modeWord`).

`rj_arith_v_add_lshl_u32_s_v_2_w32` (scalar addend, element arrays, no controls) has its own
mirror.
-/
namespace RjArith.Api
open RjArith

namespace IntegerArith

/-- How a mirror reads its entry's instruction controls from the frame.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:138-1383 @ e74d2436 -/
abbrev Controls := Frame → Except RjError (BitVec 64)

/-- The instruction controls of entry points whose header declaration calls them `mode` (a
value parameter; the vector records follow the declared names). The others read the
`instruction_flags` argument (`Frame.instructionFlags`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:138-1383 @ e74d2436 -/
def modeWord (f : Frame) : Except RjError (BitVec 64) := f.word "mode" 64

/-- A typed two-source kernel: `flags`, controls, EXEC, D, A, B.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:19-21 @ e74d2436 -/
abbrev Kernel2 (n : Nat) :=
  BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Vgpr n → Except RjError (Vgpr n)

/-- A typed three-source kernel: `flags`, controls, EXEC, D, A, B, C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:59-61 @ e74d2436 -/
abbrev Kernel3 (n : Nat) :=
  BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Vgpr n → Vgpr n → Except RjError (Vgpr n)

/-- The entry prologue of the unit: resolve Compatibility to strict, reject reserved semantics,
and for packed forms reject controls above bit 31 (`instruction_flags >> 32`). Returns the
resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:161-167 @ e74d2436 -/
def prologue (flags inst : BitVec 64) (packed : Bool) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags semStrict
  if packed && inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- The mirror of a two-source VALU entry point of `n` lanes: `prologue`, then the kernel on D,
A, B; the result is the integer VGPR `d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:158-170 @ e74d2436 -/
def vop2 (n : Nat) (ctl : Controls) (packed : Bool) (k : Kernel2 n) : Mirror := fun f =>
  MirrorOut.vgpr "d" .int <$> do
    let inst ← ctl f
    let flags ← prologue f.flags inst packed
    k flags inst (← f.exec n) (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n)

/-- The mirror of a three-source VALU entry point of `n` lanes: `prologue`, then the kernel on D,
A, B, C; the result is the integer VGPR `d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:178-189 @ e74d2436 -/
def vop3 (n : Nat) (ctl : Controls) (packed : Bool) (k : Kernel3 n) : Mirror := fun f =>
  MirrorOut.vgpr "d" .int <$> do
    let inst ← ctl f
    let flags ← prologue f.flags inst packed
    k flags inst (← f.exec n) (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n) (← f.vgpr "c" n)

/-- On a frame whose operands read back as values, `vop2` is the prologue followed by the
kernel. -/
theorem vop2_eq {n : Nat} (ctl : Controls) (packed : Bool) (k : Kernel2 n) (f : Frame)
    (inst : BitVec 64) (exec : BitVec n) (d a b : Vgpr n) (hc : ctl f = .ok inst)
    (he : f.exec n = .ok exec) (hd : f.vgpr "d" n = .ok d) (ha : f.vgpr "a" n = .ok a)
    (hb : f.vgpr "b" n = .ok b) :
    vop2 n ctl packed k f =
      MirrorOut.vgpr "d" .int <$> (prologue f.flags inst packed >>= fun flags =>
        k flags inst exec d a b) := by
  simp only [vop2, hc, he, hd, ha, hb, Frame.ok_bind]

/-- On a frame whose operands read back as values, `vop3` is the prologue followed by the
kernel. -/
theorem vop3_eq {n : Nat} (ctl : Controls) (packed : Bool) (k : Kernel3 n) (f : Frame)
    (inst : BitVec 64) (exec : BitVec n) (d a b c : Vgpr n) (hc : ctl f = .ok inst)
    (he : f.exec n = .ok exec) (hd : f.vgpr "d" n = .ok d) (ha : f.vgpr "a" n = .ok a)
    (hb : f.vgpr "b" n = .ok b) (hc' : f.vgpr "c" n = .ok c) :
    vop3 n ctl packed k f =
      MirrorOut.vgpr "d" .int <$> (prologue f.flags inst packed >>= fun flags =>
        k flags inst exec d a b c) := by
  simp only [vop3, hc, he, hd, ha, hb, hc', Frame.ok_bind]

/-- Complete frames (`instruction_flags` controls) satisfy the hypotheses of `vop2_eq`. -/
theorem vop2_ofVgprs {n : Nat} (packed : Bool) (k : Kernel2 n) (flags inst : BitVec 64)
    (exec : BitVec n) (d a b : Vgpr n) :
    vop2 n Frame.instructionFlags packed k
        (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (prologue flags inst packed >>= fun flags =>
        k flags inst exec d a b) :=
  vop2_eq _ _ _ _ _ _ _ _ _ (by frame_simp) (by frame_simp) (by frame_simp)
    (by frame_simp) (by frame_simp)

/-- Complete frames (controls in the value parameter `mode`) satisfy the hypotheses of
`vop2_eq`. -/
theorem vop2_complete_mode {n : Nat} (packed : Bool) (k : Kernel2 n) (flags inst : BitVec 64)
    (exec : BitVec n) (d a b : Vgpr n) :
    vop2 n modeWord packed k (.complete flags none (some exec.toNat)
        [("mode", .ofWord inst), ("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      MirrorOut.vgpr "d" .int <$> (prologue flags inst packed >>= fun flags =>
        k flags inst exec d a b) :=
  vop2_eq _ _ _ _ _ _ _ _ _ (by frame_simp [modeWord]) (by frame_simp) (by frame_simp)
    (by frame_simp) (by frame_simp)

/-- Complete frames (`instruction_flags` controls) satisfy the hypotheses of `vop3_eq`. -/
theorem vop3_ofVgprs {n : Nat} (packed : Bool) (k : Kernel3 n) (flags inst : BitVec 64)
    (exec : BitVec n) (d a b c : Vgpr n) :
    vop3 n Frame.instructionFlags packed k
        (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (prologue flags inst packed >>= fun flags =>
        k flags inst exec d a b c) :=
  vop3_eq _ _ _ _ _ _ _ _ _ _ (by frame_simp) (by frame_simp) (by frame_simp)
    (by frame_simp) (by frame_simp) (by frame_simp)

/-- Complete frames (controls in the value parameter `mode`) satisfy the hypotheses of
`vop3_eq`. -/
theorem vop3_complete_mode {n : Nat} (packed : Bool) (k : Kernel3 n) (flags inst : BitVec 64)
    (exec : BitVec n) (d a b c : Vgpr n) :
    vop3 n modeWord packed k (.complete flags none (some exec.toNat)
        [("mode", .ofWord inst), ("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b),
          ("c", .ofVgpr c)]) =
      MirrorOut.vgpr "d" .int <$> (prologue flags inst packed >>= fun flags =>
        k flags inst exec d a b c) :=
  vop3_eq _ _ _ _ _ _ _ _ _ _ (by frame_simp [modeWord]) (by frame_simp) (by frame_simp)
    (by frame_simp) (by frame_simp) (by frame_simp)

/-- Every successful result of the adapters is the single exact integer VGPR `d`. -/
theorem vop_results_exact {n : Nat} (ctl : Controls) (packed : Bool) (k2 : Kernel2 n)
    (k3 : Kernel3 n) (f : Frame) (m : MirrorOut)
    (h : vop2 n ctl packed k2 f = .ok m ∨ vop3 n ctl packed k3 f = .ok m) :
    ∀ o ∈ m.outs, o.Exact := by
  rcases h with h | h <;>
  · obtain ⟨_, rfl⟩ := MirrorOut.vgpr_of_map_ok h
    exact MirrorOut.vgpr_exact _ _ _

end IntegerArith

open IntegerArith

/-- `V_ADD_LSHL_U32` with a scalar addend and a fixed shift of 2, Wave32: `d` and `b` are
32-element arrays and `a` a value; no instruction controls. `d` is an exact integer array.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:159-187 @ e74d2436 -/
def rj_arith_v_add_lshl_u32_s_v_2_w32 : Mirror := fun f => do
  let d ← Int.Ternary.addShift2 f.flags (← f.exec 32) (← f.elems "d" 32 32) (← f.word "a" 32)
    (← f.elems "b" 32 32)
  return .single (n := 32)
    (.elems { name := "d", fmt := .int, rep := d.toArray, free := fun _ _ => false })

theorem rj_arith_v_add_lshl_u32_s_v_2_w32_eq (flags : BitVec 64) (exec a : BitVec 32)
    (d b : Vector (BitVec 32) 32) :
    rj_arith_v_add_lshl_u32_s_v_2_w32 (.complete flags none (some exec.toNat)
        [("d", .ofElems d), ("a", .ofWord a), ("b", .ofElems b)]) =
      (fun d => MirrorOut.single (n := 32)
        (.elems { name := "d", fmt := .int, rep := d.toArray, free := fun _ _ => false })) <$>
        Int.Ternary.addShift2 flags exec d a b := by
  frame_simp [rj_arith_v_add_lshl_u32_s_v_2_w32]

/-- `V_ADD_NC_U32`, Wave32: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:137-146 @ e74d2436 -/
def rj_arith_v_add_nc_u32_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Add.binary .add false)

/-- `V_SUB_NC_U32`, Wave32: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:150-159 @ e74d2436 -/
def rj_arith_v_sub_nc_u32_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Add.binary .sub false)

/-- `V_SUBREV_NC_U32`, Wave32: B minus A, DPP routes B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:163-172 @ e74d2436 -/
def rj_arith_v_subrev_nc_u32_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Add.binary .subrev false)

/-- `V_ADD_NC_I32`, Wave32: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:176-185 @ e74d2436 -/
def rj_arith_v_add_nc_i32_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Add.binary .add true)

/-- `V_SUB_NC_I32`, Wave32: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:189-198 @ e74d2436 -/
def rj_arith_v_sub_nc_i32_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Add.binary .sub true)

/-- `V_ADD3_U32`, Wave32: wrapping sum of A, B and C (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:202-211 @ e74d2436 -/
def rj_arith_v_add3_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Add.arithmetic .add3 false)

/-- `V_ADD_NC_U32`, Wave64: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:215-224 @ e74d2436 -/
def rj_arith_v_add_nc_u32_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Add.binaryWave64 .add false)

/-- `V_SUB_NC_U32`, Wave64: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:228-237 @ e74d2436 -/
def rj_arith_v_sub_nc_u32_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Add.binaryWave64 .sub false)

/-- `V_SUBREV_NC_U32`, Wave64: B minus A, DPP routes B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:241-250 @ e74d2436 -/
def rj_arith_v_subrev_nc_u32_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Add.binaryWave64 .subrev false)

/-- `V_ADD_NC_I32`, Wave64: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:254-263 @ e74d2436 -/
def rj_arith_v_add_nc_i32_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Add.binaryWave64 .add true)

/-- `V_SUB_NC_I32`, Wave64: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:267-276 @ e74d2436 -/
def rj_arith_v_sub_nc_i32_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Add.binaryWave64 .sub true)

/-- `V_ADD3_U32`, Wave64: wrapping sum of A, B and C (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_add.cpp:280-289 @ e74d2436 -/
def rj_arith_v_add3_u32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Add.arithmeticWave64 .add3 false)

/-- `V_PK_ADD_I16`, Wave32: packed elements: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:158-170 @ e74d2436 -/
def rj_arith_v_pk_add_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .add true true)

/-- `V_PK_SUB_I16`, Wave32: packed elements: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:174-186 @ e74d2436 -/
def rj_arith_v_pk_sub_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .sub true true)

/-- `V_PK_ADD_U16`, Wave32: packed elements: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:190-202 @ e74d2436 -/
def rj_arith_v_pk_add_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .add false true)

/-- `V_PK_SUB_U16`, Wave32: packed elements: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:206-218 @ e74d2436 -/
def rj_arith_v_pk_sub_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .sub false true)

/-- `V_PK_MIN_I16`, Wave32: packed elements: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:222-234 @ e74d2436 -/
def rj_arith_v_pk_min_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .min true true)

/-- `V_PK_MAX_I16`, Wave32: packed elements: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:238-250 @ e74d2436 -/
def rj_arith_v_pk_max_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .max true true)

/-- `V_PK_MIN_U16`, Wave32: packed elements: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:254-266 @ e74d2436 -/
def rj_arith_v_pk_min_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .min false true)

/-- `V_PK_MAX_U16`, Wave32: packed elements: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:270-282 @ e74d2436 -/
def rj_arith_v_pk_max_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .max false true)

/-- `V_PK_MUL_LO_U16`, Wave32: packed elements: low 16 bits of the product (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:286-298 @ e74d2436 -/
def rj_arith_v_pk_mul_lo_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .mul false true)

/-- `V_PK_LSHLREV_B16`, Wave32: packed elements: B shifted left by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:302-314 @ e74d2436 -/
def rj_arith_v_pk_lshlrev_b16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .shiftLeft false true)

/-- `V_PK_LSHRREV_B16`, Wave32: packed elements: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:318-330 @ e74d2436 -/
def rj_arith_v_pk_lshrrev_b16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .shiftRight false true)

/-- `V_PK_ASHRREV_I16`, Wave32: packed elements: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:334-346 @ e74d2436 -/
def rj_arith_v_pk_ashrrev_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .shiftRight true true)

/-- `V_ADD_NC_I16`, Wave32: True16 halves: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:350-359 @ e74d2436 -/
def rj_arith_v_add_nc_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .add true false)

/-- `V_SUB_NC_I16`, Wave32: True16 halves: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:363-372 @ e74d2436 -/
def rj_arith_v_sub_nc_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .sub true false)

/-- `V_ADD_NC_U16`, Wave32: True16 halves: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:376-385 @ e74d2436 -/
def rj_arith_v_add_nc_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .add false false)

/-- `V_SUB_NC_U16`, Wave32: True16 halves: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:389-398 @ e74d2436 -/
def rj_arith_v_sub_nc_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .sub false false)

/-- `V_MIN_I16`, Wave32: True16 halves: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:402-410 @ e74d2436 -/
def rj_arith_v_min_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .min true false)

/-- `V_MAX_I16`, Wave32: True16 halves: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:414-422 @ e74d2436 -/
def rj_arith_v_max_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .max true false)

/-- `V_MIN_U16`, Wave32: True16 halves: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:426-434 @ e74d2436 -/
def rj_arith_v_min_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .min false false)

/-- `V_MAX_U16`, Wave32: True16 halves: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:438-446 @ e74d2436 -/
def rj_arith_v_max_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .max false false)

/-- `V_MUL_LO_U16`, Wave32: True16 halves: low 16 bits of the product (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:450-459 @ e74d2436 -/
def rj_arith_v_mul_lo_u16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .mul false false)

/-- `V_LSHLREV_B16`, Wave32: True16 halves: B shifted left by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:463-472 @ e74d2436 -/
def rj_arith_v_lshlrev_b16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .shiftLeft false false)

/-- `V_LSHRREV_B16`, Wave32: True16 halves: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:476-485 @ e74d2436 -/
def rj_arith_v_lshrrev_b16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .shiftRight false false)

/-- `V_ASHRREV_I16`, Wave32: True16 halves: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:489-498 @ e74d2436 -/
def rj_arith_v_ashrrev_i16_w32 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .shiftRight true false)

/-- `V_PK_ADD_I16`, Wave64: packed elements: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:502-514 @ e74d2436 -/
def rj_arith_v_pk_add_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .add true true)

/-- `V_PK_SUB_I16`, Wave64: packed elements: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:518-530 @ e74d2436 -/
def rj_arith_v_pk_sub_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .sub true true)

/-- `V_PK_ADD_U16`, Wave64: packed elements: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:534-546 @ e74d2436 -/
def rj_arith_v_pk_add_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .add false true)

/-- `V_PK_SUB_U16`, Wave64: packed elements: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:550-562 @ e74d2436 -/
def rj_arith_v_pk_sub_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .sub false true)

/-- `V_PK_MIN_I16`, Wave64: packed elements: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:566-578 @ e74d2436 -/
def rj_arith_v_pk_min_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .min true true)

/-- `V_PK_MAX_I16`, Wave64: packed elements: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:582-594 @ e74d2436 -/
def rj_arith_v_pk_max_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .max true true)

/-- `V_PK_MIN_U16`, Wave64: packed elements: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:598-610 @ e74d2436 -/
def rj_arith_v_pk_min_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .min false true)

/-- `V_PK_MAX_U16`, Wave64: packed elements: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:614-626 @ e74d2436 -/
def rj_arith_v_pk_max_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .max false true)

/-- `V_PK_MUL_LO_U16`, Wave64: packed elements: low 16 bits of the product (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:630-642 @ e74d2436 -/
def rj_arith_v_pk_mul_lo_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .mul false true)

/-- `V_PK_LSHLREV_B16`, Wave64: packed elements: B shifted left by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:646-658 @ e74d2436 -/
def rj_arith_v_pk_lshlrev_b16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .shiftLeft false true)

/-- `V_PK_LSHRREV_B16`, Wave64: packed elements: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:662-674 @ e74d2436 -/
def rj_arith_v_pk_lshrrev_b16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .shiftRight false true)

/-- `V_PK_ASHRREV_I16`, Wave64: packed elements: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:678-690 @ e74d2436 -/
def rj_arith_v_pk_ashrrev_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .shiftRight true true)

/-- `V_ADD_NC_I16`, Wave64: True16 halves: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:694-703 @ e74d2436 -/
def rj_arith_v_add_nc_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .add true false)

/-- `V_SUB_NC_I16`, Wave64: True16 halves: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:707-716 @ e74d2436 -/
def rj_arith_v_sub_nc_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .sub true false)

/-- `V_ADD_NC_U16`, Wave64: True16 halves: A plus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:720-729 @ e74d2436 -/
def rj_arith_v_add_nc_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .add false false)

/-- `V_SUB_NC_U16`, Wave64: True16 halves: A minus B; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:733-742 @ e74d2436 -/
def rj_arith_v_sub_nc_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .sub false false)

/-- `V_MIN_I16`, Wave64: True16 halves: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:746-754 @ e74d2436 -/
def rj_arith_v_min_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .min true false)

/-- `V_MAX_I16`, Wave64: True16 halves: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:758-766 @ e74d2436 -/
def rj_arith_v_max_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .max true false)

/-- `V_MIN_U16`, Wave64: True16 halves: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:770-778 @ e74d2436 -/
def rj_arith_v_min_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .min false false)

/-- `V_MAX_U16`, Wave64: True16 halves: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:782-790 @ e74d2436 -/
def rj_arith_v_max_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .max false false)

/-- `V_MUL_LO_U16`, Wave64: True16 halves: low 16 bits of the product (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:794-803 @ e74d2436 -/
def rj_arith_v_mul_lo_u16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .mul false false)

/-- `V_LSHLREV_B16`, Wave64: True16 halves: B shifted left by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:807-816 @ e74d2436 -/
def rj_arith_v_lshlrev_b16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .shiftLeft false false)

/-- `V_LSHRREV_B16`, Wave64: True16 halves: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:820-829 @ e74d2436 -/
def rj_arith_v_lshrrev_b16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .shiftRight false false)

/-- `V_ASHRREV_I16`, Wave64: True16 halves: B shifted right by A[3:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:833-842 @ e74d2436 -/
def rj_arith_v_ashrrev_i16_w64 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .shiftRight true false)

/-- `V_MUL_LO_U16`, Wave32, gfx942: True16 halves: product; CLAMP saturates the full product.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:845-854 @ e74d2436 -/
def rj_arith_v_mul_lo_u16_w32_gfx942 : Mirror :=
  vop2 32 Frame.instructionFlags false (Int.Int16.arithmetic .mulClamp false false)

/-- `V_MUL_LO_U16`, Wave64, gfx942: True16 halves: product; CLAMP saturates the full product.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:857-866 @ e74d2436 -/
def rj_arith_v_mul_lo_u16_w64_gfx942 : Mirror :=
  vop2 64 Frame.instructionFlags false (Int.Int16.arithmeticWave64 .mulClamp false false)

/-- `V_PK_MUL_LO_U16`, Wave32, gfx942: packed elements: product; CLAMP saturates the full product.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:869-881 @ e74d2436 -/
def rj_arith_v_pk_mul_lo_u16_w32_gfx942 : Mirror :=
  vop2 32 Frame.instructionFlags true (Int.Int16.arithmetic .mulClamp false true)

/-- `V_PK_MUL_LO_U16`, Wave64, gfx942: packed elements: product; CLAMP saturates the full product.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16.cpp:884-896 @ e74d2436 -/
def rj_arith_v_pk_mul_lo_u16_w64_gfx942 : Mirror :=
  vop2 64 Frame.instructionFlags true (Int.Int16.arithmeticWave64 .mulClamp false true)

/-- `V_PK_MAD_I16`, Wave32: packed elements: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:178-189 @ e74d2436 -/
def rj_arith_v_pk_mad_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .mad true true)

/-- `V_PK_MAD_U16`, Wave32: packed elements: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:193-204 @ e74d2436 -/
def rj_arith_v_pk_mad_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .mad false true)

/-- `V_MAD_U16`, Wave32: True16 halves: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:208-217 @ e74d2436 -/
def rj_arith_v_mad_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .mad false false)

/-- `V_MAD_I16`, Wave32: True16 halves: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:221-230 @ e74d2436 -/
def rj_arith_v_mad_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .mad true false)

/-- `V_MIN3_U16`, Wave32: True16 halves: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:234-243 @ e74d2436 -/
def rj_arith_v_min3_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .min false false)

/-- `V_MIN3_I16`, Wave32: True16 halves: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:247-256 @ e74d2436 -/
def rj_arith_v_min3_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .min true false)

/-- `V_MAX3_U16`, Wave32: True16 halves: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:260-269 @ e74d2436 -/
def rj_arith_v_max3_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .max false false)

/-- `V_MAX3_I16`, Wave32: True16 halves: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:273-282 @ e74d2436 -/
def rj_arith_v_max3_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .max true false)

/-- `V_MED3_U16`, Wave32: True16 halves: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:286-295 @ e74d2436 -/
def rj_arith_v_med3_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .median false false)

/-- `V_MED3_I16`, Wave32: True16 halves: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:299-308 @ e74d2436 -/
def rj_arith_v_med3_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Int16Ternary.ternary .median true false)

/-- `V_PK_MAD_I16`, Wave64: packed elements: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:312-323 @ e74d2436 -/
def rj_arith_v_pk_mad_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .mad true true)

/-- `V_PK_MAD_U16`, Wave64: packed elements: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:327-338 @ e74d2436 -/
def rj_arith_v_pk_mad_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .mad false true)

/-- `V_MAD_U16`, Wave64: True16 halves: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:342-351 @ e74d2436 -/
def rj_arith_v_mad_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .mad false false)

/-- `V_MAD_I16`, Wave64: True16 halves: A * B + C; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:355-364 @ e74d2436 -/
def rj_arith_v_mad_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .mad true false)

/-- `V_MIN3_U16`, Wave64: True16 halves: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:368-377 @ e74d2436 -/
def rj_arith_v_min3_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .min false false)

/-- `V_MIN3_I16`, Wave64: True16 halves: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:381-390 @ e74d2436 -/
def rj_arith_v_min3_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .min true false)

/-- `V_MAX3_U16`, Wave64: True16 halves: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:394-403 @ e74d2436 -/
def rj_arith_v_max3_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .max false false)

/-- `V_MAX3_I16`, Wave64: True16 halves: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:407-416 @ e74d2436 -/
def rj_arith_v_max3_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .max true false)

/-- `V_MED3_U16`, Wave64: True16 halves: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:420-429 @ e74d2436 -/
def rj_arith_v_med3_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .median false false)

/-- `V_MED3_I16`, Wave64: True16 halves: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:433-442 @ e74d2436 -/
def rj_arith_v_med3_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Int16Ternary.ternaryWave64 .median true false)

/-- `V_PK_ADD_MIN_I16`, Wave32: packed elements: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:446-458 @ e74d2436 -/
def rj_arith_v_pk_add_min_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .addMin true true)

/-- `V_PK_ADD_MIN_I16`, Wave64: packed elements: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:462-474 @ e74d2436 -/
def rj_arith_v_pk_add_min_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .addMin true true)

/-- `V_PK_ADD_MIN_U16`, Wave32: packed elements: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:478-490 @ e74d2436 -/
def rj_arith_v_pk_add_min_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .addMin false true)

/-- `V_PK_ADD_MIN_U16`, Wave64: packed elements: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:494-506 @ e74d2436 -/
def rj_arith_v_pk_add_min_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .addMin false true)

/-- `V_PK_ADD_MAX_I16`, Wave32: packed elements: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:510-522 @ e74d2436 -/
def rj_arith_v_pk_add_max_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .addMax true true)

/-- `V_PK_ADD_MAX_I16`, Wave64: packed elements: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:526-538 @ e74d2436 -/
def rj_arith_v_pk_add_max_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .addMax true true)

/-- `V_PK_ADD_MAX_U16`, Wave32: packed elements: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:542-554 @ e74d2436 -/
def rj_arith_v_pk_add_max_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .addMax false true)

/-- `V_PK_ADD_MAX_U16`, Wave64: packed elements: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:558-570 @ e74d2436 -/
def rj_arith_v_pk_add_max_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .addMax false true)

/-- `V_PK_MIN3_I16`, Wave32: packed elements: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:573-585 @ e74d2436 -/
def rj_arith_v_pk_min3_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .min true true)

/-- `V_PK_MIN3_I16`, Wave64: packed elements: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:588-600 @ e74d2436 -/
def rj_arith_v_pk_min3_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .min true true)

/-- `V_PK_MIN3_U16`, Wave32: packed elements: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:603-615 @ e74d2436 -/
def rj_arith_v_pk_min3_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .min false true)

/-- `V_PK_MIN3_U16`, Wave64: packed elements: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:618-630 @ e74d2436 -/
def rj_arith_v_pk_min3_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .min false true)

/-- `V_PK_MAX3_I16`, Wave32: packed elements: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:633-645 @ e74d2436 -/
def rj_arith_v_pk_max3_i16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .max true true)

/-- `V_PK_MAX3_I16`, Wave64: packed elements: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:648-660 @ e74d2436 -/
def rj_arith_v_pk_max3_i16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .max true true)

/-- `V_PK_MAX3_U16`, Wave32: packed elements: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:663-675 @ e74d2436 -/
def rj_arith_v_pk_max3_u16_w32 : Mirror :=
  vop3 32 Frame.instructionFlags true (Int.Int16Ternary.ternary .max false true)

/-- `V_PK_MAX3_U16`, Wave64: packed elements: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer16_ternary.cpp:678-690 @ e74d2436 -/
def rj_arith_v_pk_max3_u16_w64 : Mirror :=
  vop3 64 Frame.instructionFlags true (Int.Int16Ternary.ternaryWave64 .max false true)

/-- `V_LSHL_ADD_U32`, Wave32: (A << B[4:0]) + C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:149-157 @ e74d2436 -/
def rj_arith_v_lshl_add_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .shiftAdd)

/-- `V_ADD_LSHL_U32`, Wave32: (A + B) << C[4:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:191-199 @ e74d2436 -/
def rj_arith_v_add_lshl_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .addShift)

/-- `V_LSHL_OR_B32`, Wave32: (A << B[4:0]) | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:203-211 @ e74d2436 -/
def rj_arith_v_lshl_or_b32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .shiftOr)

/-- `V_AND_OR_B32`, Wave32: (A & B) | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:215-223 @ e74d2436 -/
def rj_arith_v_and_or_b32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .andOr)

/-- `V_OR3_B32`, Wave32: A | B | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:227-235 @ e74d2436 -/
def rj_arith_v_or3_b32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .or3)

/-- `V_XOR3_B32`, Wave32: A ^ B ^ C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:239-247 @ e74d2436 -/
def rj_arith_v_xor3_b32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .xor3)

/-- `V_XAD_U32`, Wave32: (A ^ B) + C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:251-259 @ e74d2436 -/
def rj_arith_v_xad_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .xorAdd)

/-- `V_LERP_U8`, Wave32: per-byte rounded average of A and B, rounding bit from C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:263-271 @ e74d2436 -/
def rj_arith_v_lerp_u8_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .lerp)

/-- `V_LSHL_ADD_U32`, Wave64: (A << B[4:0]) + C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:275-284 @ e74d2436 -/
def rj_arith_v_lshl_add_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .shiftAdd)

/-- `V_ADD_LSHL_U32`, Wave64: (A + B) << C[4:0].
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:288-297 @ e74d2436 -/
def rj_arith_v_add_lshl_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .addShift)

/-- `V_LSHL_OR_B32`, Wave64: (A << B[4:0]) | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:301-310 @ e74d2436 -/
def rj_arith_v_lshl_or_b32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .shiftOr)

/-- `V_AND_OR_B32`, Wave64: (A & B) | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:314-322 @ e74d2436 -/
def rj_arith_v_and_or_b32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .andOr)

/-- `V_OR3_B32`, Wave64: A | B | C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:326-334 @ e74d2436 -/
def rj_arith_v_or3_b32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .or3)

/-- `V_XOR3_B32`, Wave64: A ^ B ^ C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:338-346 @ e74d2436 -/
def rj_arith_v_xor3_b32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .xor3)

/-- `V_XAD_U32`, Wave64: (A ^ B) + C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:350-359 @ e74d2436 -/
def rj_arith_v_xad_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .xorAdd)

/-- `V_LERP_U8`, Wave64: per-byte rounded average of A and B, rounding bit from C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:363-371 @ e74d2436 -/
def rj_arith_v_lerp_u8_w64 : Mirror :=
  vop3 64 modeWord false (Int.Ternary.ternaryWave64 .lerp)

/-- `V_MAD_U32`, Wave32: A * B + C modulo 2^32 (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:374-382 @ e74d2436 -/
def rj_arith_v_mad_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.Ternary.ternary .mad)

/-- `V_MAD_U32`, Wave64: A * B + C modulo 2^32 (CLAMP ignored).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_ternary.cpp:385-393 @ e74d2436 -/
def rj_arith_v_mad_u32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.Ternary.ternaryWave64 .mad)

/-- `V_MIN_I32`, Wave32: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:158-166 @ e74d2436 -/
def rj_arith_v_min_i32_w32 : Mirror :=
  vop2 32 modeWord false (Int.MinMax.binary .min true)

/-- `V_MAX_I32`, Wave32: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:170-178 @ e74d2436 -/
def rj_arith_v_max_i32_w32 : Mirror :=
  vop2 32 modeWord false (Int.MinMax.binary .max true)

/-- `V_MIN3_I32`, Wave32: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:182-190 @ e74d2436 -/
def rj_arith_v_min3_i32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .min3 true)

/-- `V_MAX3_I32`, Wave32: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:194-202 @ e74d2436 -/
def rj_arith_v_max3_i32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .max3 true)

/-- `V_MINMAX_I32`, Wave32: max(min(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:206-214 @ e74d2436 -/
def rj_arith_v_minmax_i32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .minmax true)

/-- `V_MAXMIN_I32`, Wave32: min(max(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:218-226 @ e74d2436 -/
def rj_arith_v_maxmin_i32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .maxmin true)

/-- `V_MED3_I32`, Wave32: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:230-238 @ e74d2436 -/
def rj_arith_v_med3_i32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .median true)

/-- `V_MIN_U32`, Wave32: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:242-250 @ e74d2436 -/
def rj_arith_v_min_u32_w32 : Mirror :=
  vop2 32 modeWord false (Int.MinMax.binary .min false)

/-- `V_MAX_U32`, Wave32: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:254-262 @ e74d2436 -/
def rj_arith_v_max_u32_w32 : Mirror :=
  vop2 32 modeWord false (Int.MinMax.binary .max false)

/-- `V_MIN3_U32`, Wave32: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:266-274 @ e74d2436 -/
def rj_arith_v_min3_u32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .min3 false)

/-- `V_MAX3_U32`, Wave32: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:278-286 @ e74d2436 -/
def rj_arith_v_max3_u32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .max3 false)

/-- `V_MINMAX_U32`, Wave32: max(min(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:290-298 @ e74d2436 -/
def rj_arith_v_minmax_u32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .minmax false)

/-- `V_MAXMIN_U32`, Wave32: min(max(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:302-310 @ e74d2436 -/
def rj_arith_v_maxmin_u32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .maxmin false)

/-- `V_MED3_U32`, Wave32: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:314-322 @ e74d2436 -/
def rj_arith_v_med3_u32_w32 : Mirror :=
  vop3 32 modeWord false (Int.MinMax.minmax .median false)

/-- `V_MIN_I32`, Wave64: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:326-334 @ e74d2436 -/
def rj_arith_v_min_i32_w64 : Mirror :=
  vop2 64 modeWord false (Int.MinMax.binaryWave64 .min true)

/-- `V_MAX_I32`, Wave64: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:338-346 @ e74d2436 -/
def rj_arith_v_max_i32_w64 : Mirror :=
  vop2 64 modeWord false (Int.MinMax.binaryWave64 .max true)

/-- `V_MIN3_I32`, Wave64: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:350-359 @ e74d2436 -/
def rj_arith_v_min3_i32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .min3 true)

/-- `V_MAX3_I32`, Wave64: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:363-372 @ e74d2436 -/
def rj_arith_v_max3_i32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .max3 true)

/-- `V_MINMAX_I32`, Wave64: max(min(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:376-385 @ e74d2436 -/
def rj_arith_v_minmax_i32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .minmax true)

/-- `V_MAXMIN_I32`, Wave64: min(max(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:389-398 @ e74d2436 -/
def rj_arith_v_maxmin_i32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .maxmin true)

/-- `V_MED3_I32`, Wave64: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:402-411 @ e74d2436 -/
def rj_arith_v_med3_i32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .median true)

/-- `V_MIN_U32`, Wave64: minimum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:415-423 @ e74d2436 -/
def rj_arith_v_min_u32_w64 : Mirror :=
  vop2 64 modeWord false (Int.MinMax.binaryWave64 .min false)

/-- `V_MAX_U32`, Wave64: maximum.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:427-435 @ e74d2436 -/
def rj_arith_v_max_u32_w64 : Mirror :=
  vop2 64 modeWord false (Int.MinMax.binaryWave64 .max false)

/-- `V_MIN3_U32`, Wave64: minimum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:439-448 @ e74d2436 -/
def rj_arith_v_min3_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .min3 false)

/-- `V_MAX3_U32`, Wave64: maximum of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:452-461 @ e74d2436 -/
def rj_arith_v_max3_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .max3 false)

/-- `V_MINMAX_U32`, Wave64: max(min(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:465-474 @ e74d2436 -/
def rj_arith_v_minmax_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .minmax false)

/-- `V_MAXMIN_U32`, Wave64: min(max(A, B), C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:478-487 @ e74d2436 -/
def rj_arith_v_maxmin_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .maxmin false)

/-- `V_MED3_U32`, Wave64: median of three.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:491-500 @ e74d2436 -/
def rj_arith_v_med3_u32_w64 : Mirror :=
  vop3 64 modeWord false (Int.MinMax.minmaxWave64 .median false)

/-- `V_ADD_MIN_I32`, Wave32: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:503-511 @ e74d2436 -/
def rj_arith_v_add_min_i32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.MinMax.minmax .addMin true)

/-- `V_ADD_MIN_I32`, Wave64: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:514-523 @ e74d2436 -/
def rj_arith_v_add_min_i32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.MinMax.minmaxWave64 .addMin true)

/-- `V_ADD_MIN_U32`, Wave32: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:526-534 @ e74d2436 -/
def rj_arith_v_add_min_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.MinMax.minmax .addMin false)

/-- `V_ADD_MIN_U32`, Wave64: min(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:537-546 @ e74d2436 -/
def rj_arith_v_add_min_u32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.MinMax.minmaxWave64 .addMin false)

/-- `V_ADD_MAX_I32`, Wave32: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:549-557 @ e74d2436 -/
def rj_arith_v_add_max_i32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.MinMax.minmax .addMax true)

/-- `V_ADD_MAX_I32`, Wave64: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:560-569 @ e74d2436 -/
def rj_arith_v_add_max_i32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.MinMax.minmaxWave64 .addMax true)

/-- `V_ADD_MAX_U32`, Wave32: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:572-580 @ e74d2436 -/
def rj_arith_v_add_max_u32_w32 : Mirror :=
  vop3 32 Frame.instructionFlags false (Int.MinMax.minmax .addMax false)

/-- `V_ADD_MAX_U32`, Wave64: max(saturated A + B, C).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_minmax.cpp:583-592 @ e74d2436 -/
def rj_arith_v_add_max_u32_w64 : Mirror :=
  vop3 64 Frame.instructionFlags false (Int.MinMax.minmaxWave64 .addMax false)

namespace IntegerArith

/-- The integer arithmetic registry: every entry point of `integer_add.cpp`, `integer16.cpp`,
`integer16_ternary.cpp`, `integer_ternary.cpp` and `integer_minmax.cpp`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:138-1383 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_add_nc_u32_w32, rj_arith_v_sub_nc_u32_w32, rj_arith_v_subrev_nc_u32_w32,
    rj_arith_v_add_nc_i32_w32, rj_arith_v_sub_nc_i32_w32, rj_arith_v_add3_u32_w32,
    rj_arith_v_add_nc_u32_w64, rj_arith_v_sub_nc_u32_w64, rj_arith_v_subrev_nc_u32_w64,
    rj_arith_v_add_nc_i32_w64, rj_arith_v_sub_nc_i32_w64, rj_arith_v_add3_u32_w64,
    rj_arith_v_pk_add_i16_w32, rj_arith_v_pk_sub_i16_w32, rj_arith_v_pk_add_u16_w32,
    rj_arith_v_pk_sub_u16_w32, rj_arith_v_pk_min_i16_w32, rj_arith_v_pk_max_i16_w32,
    rj_arith_v_pk_min_u16_w32, rj_arith_v_pk_max_u16_w32, rj_arith_v_pk_mul_lo_u16_w32,
    rj_arith_v_pk_lshlrev_b16_w32, rj_arith_v_pk_lshrrev_b16_w32, rj_arith_v_pk_ashrrev_i16_w32,
    rj_arith_v_add_nc_i16_w32, rj_arith_v_sub_nc_i16_w32, rj_arith_v_add_nc_u16_w32,
    rj_arith_v_sub_nc_u16_w32, rj_arith_v_min_i16_w32, rj_arith_v_max_i16_w32,
    rj_arith_v_min_u16_w32, rj_arith_v_max_u16_w32, rj_arith_v_mul_lo_u16_w32,
    rj_arith_v_lshlrev_b16_w32, rj_arith_v_lshrrev_b16_w32, rj_arith_v_ashrrev_i16_w32,
    rj_arith_v_pk_add_i16_w64, rj_arith_v_pk_sub_i16_w64, rj_arith_v_pk_add_u16_w64,
    rj_arith_v_pk_sub_u16_w64, rj_arith_v_pk_min_i16_w64, rj_arith_v_pk_max_i16_w64,
    rj_arith_v_pk_min_u16_w64, rj_arith_v_pk_max_u16_w64, rj_arith_v_pk_mul_lo_u16_w64,
    rj_arith_v_pk_lshlrev_b16_w64, rj_arith_v_pk_lshrrev_b16_w64, rj_arith_v_pk_ashrrev_i16_w64,
    rj_arith_v_add_nc_i16_w64, rj_arith_v_sub_nc_i16_w64, rj_arith_v_add_nc_u16_w64,
    rj_arith_v_sub_nc_u16_w64, rj_arith_v_min_i16_w64, rj_arith_v_max_i16_w64,
    rj_arith_v_min_u16_w64, rj_arith_v_max_u16_w64, rj_arith_v_mul_lo_u16_w64,
    rj_arith_v_lshlrev_b16_w64, rj_arith_v_lshrrev_b16_w64, rj_arith_v_ashrrev_i16_w64,
    rj_arith_v_mul_lo_u16_w32_gfx942, rj_arith_v_mul_lo_u16_w64_gfx942,
    rj_arith_v_pk_mul_lo_u16_w32_gfx942, rj_arith_v_pk_mul_lo_u16_w64_gfx942,
    rj_arith_v_pk_mad_i16_w32, rj_arith_v_pk_mad_u16_w32, rj_arith_v_mad_u16_w32,
    rj_arith_v_mad_i16_w32, rj_arith_v_min3_u16_w32, rj_arith_v_min3_i16_w32,
    rj_arith_v_max3_u16_w32, rj_arith_v_max3_i16_w32, rj_arith_v_med3_u16_w32,
    rj_arith_v_med3_i16_w32, rj_arith_v_pk_mad_i16_w64, rj_arith_v_pk_mad_u16_w64,
    rj_arith_v_mad_u16_w64, rj_arith_v_mad_i16_w64, rj_arith_v_min3_u16_w64,
    rj_arith_v_min3_i16_w64, rj_arith_v_max3_u16_w64, rj_arith_v_max3_i16_w64,
    rj_arith_v_med3_u16_w64, rj_arith_v_med3_i16_w64, rj_arith_v_pk_add_min_i16_w32,
    rj_arith_v_pk_add_min_i16_w64, rj_arith_v_pk_add_min_u16_w32, rj_arith_v_pk_add_min_u16_w64,
    rj_arith_v_pk_add_max_i16_w32, rj_arith_v_pk_add_max_i16_w64, rj_arith_v_pk_add_max_u16_w32,
    rj_arith_v_pk_add_max_u16_w64, rj_arith_v_pk_min3_i16_w32, rj_arith_v_pk_min3_i16_w64,
    rj_arith_v_pk_min3_u16_w32, rj_arith_v_pk_min3_u16_w64, rj_arith_v_pk_max3_i16_w32,
    rj_arith_v_pk_max3_i16_w64, rj_arith_v_pk_max3_u16_w32, rj_arith_v_pk_max3_u16_w64,
    rj_arith_v_lshl_add_u32_w32, rj_arith_v_add_lshl_u32_s_v_2_w32, rj_arith_v_add_lshl_u32_w32,
    rj_arith_v_lshl_or_b32_w32, rj_arith_v_and_or_b32_w32, rj_arith_v_or3_b32_w32,
    rj_arith_v_xor3_b32_w32, rj_arith_v_xad_u32_w32, rj_arith_v_lerp_u8_w32,
    rj_arith_v_lshl_add_u32_w64, rj_arith_v_add_lshl_u32_w64, rj_arith_v_lshl_or_b32_w64,
    rj_arith_v_and_or_b32_w64, rj_arith_v_or3_b32_w64, rj_arith_v_xor3_b32_w64,
    rj_arith_v_xad_u32_w64, rj_arith_v_lerp_u8_w64, rj_arith_v_mad_u32_w32, rj_arith_v_mad_u32_w64,
    rj_arith_v_min_i32_w32, rj_arith_v_max_i32_w32, rj_arith_v_min3_i32_w32,
    rj_arith_v_max3_i32_w32, rj_arith_v_minmax_i32_w32, rj_arith_v_maxmin_i32_w32,
    rj_arith_v_med3_i32_w32, rj_arith_v_min_u32_w32, rj_arith_v_max_u32_w32,
    rj_arith_v_min3_u32_w32, rj_arith_v_max3_u32_w32, rj_arith_v_minmax_u32_w32,
    rj_arith_v_maxmin_u32_w32, rj_arith_v_med3_u32_w32, rj_arith_v_min_i32_w64,
    rj_arith_v_max_i32_w64, rj_arith_v_min3_i32_w64, rj_arith_v_max3_i32_w64,
    rj_arith_v_minmax_i32_w64, rj_arith_v_maxmin_i32_w64, rj_arith_v_med3_i32_w64,
    rj_arith_v_min_u32_w64, rj_arith_v_max_u32_w64, rj_arith_v_min3_u32_w64,
    rj_arith_v_max3_u32_w64, rj_arith_v_minmax_u32_w64, rj_arith_v_maxmin_u32_w64,
    rj_arith_v_med3_u32_w64, rj_arith_v_add_min_i32_w32, rj_arith_v_add_min_i32_w64,
    rj_arith_v_add_min_u32_w32, rj_arith_v_add_min_u32_w64, rj_arith_v_add_max_i32_w32,
    rj_arith_v_add_max_i32_w64, rj_arith_v_add_max_u32_w32, rj_arith_v_add_max_u32_w64]

end IntegerArith

end RjArith.Api
