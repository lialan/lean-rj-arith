-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Int.Compare

/-!
Entry-point mirrors of the integer compares (`rj_arith_compare.h`, "Integer comparisons"):
`V_CMP_{LT,EQ,LE,GT,NE,GE}_{I,U}{16,32,64}` and the `V_CMPX` forms, Wave32 and Wave64, 144
entry points. Every entry resolves Compatibility to strict, rejects reserved modes and runs
`compare_wave32` or `compare_wave64` at its template arguments, so each mirror is
`CompareInt.mirrorWave32` or `CompareInt.mirrorWave64` at those arguments (`_eq` theorems below).
The CMPX entry points are the CMP entry points; their `d` is the replacement EXEC mask, which the
VM writes to EXEC. `d` is one exact integer word in every mode: loose and best-effort run the same
exact code, and the outputs are lane masks, so no NaN freedom applies.
-/
namespace RjArith.Api
open RjArith

namespace CompareInt

/-- The result of an integer compare: the lane mask `d`, one exact word of the wave's width.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1276-1284 @ e74d2436 -/
def maskOut (lanes : Nat) (d : BitVec lanes) : MirrorOut :=
  .single (Output.mask (n := lanes) "d" d)

/-- A Wave32 integer compare entry point at template arguments `(Bits, Signed, Predicate)`:
resolve Compatibility to strict, reject reserved modes, run `compare_wave32`. A and B are one
VGPR for 16 and 32 bits, a low/high pair for 64 bits.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:195-203 @ e74d2436 -/
def mirrorWave32 (w : Int.Width) (signed : Bool) (p : ComparePredicate) : Mirror := fun f =>
  maskOut 32 <$> do
    let flags ← resolveAndValidate f.flags semStrict
    Int.compareWave32 w signed p flags (← f.instructionFlags) (← f.exec 32)
      (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)

/-- A Wave64 integer compare entry point at template arguments `(Bits, Signed, Predicate)`:
resolve Compatibility to strict, reject reserved modes, run `compare_wave64`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1059-1067 @ e74d2436 -/
def mirrorWave64 (w : Int.Width) (signed : Bool) (p : ComparePredicate) : Mirror := fun f =>
  maskOut 64 <$> do
    let flags ← resolveAndValidate f.flags semStrict
    Int.compareWave64 w signed p flags (← f.instructionFlags) (← f.exec 64)
      (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)

/-- On a complete frame the Wave32 mirror is the entry prologue followed by the kernel. -/
theorem mirrorWave32_eq (w : Int.Width) (signed : Bool) (p : ComparePredicate)
    (flags inst : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    mirrorWave32 w signed p
        (.complete flags (some inst) (some exec.toNat) [("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      maskOut 32 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.compareWave32 w signed p flags inst exec a b) := by
  frame_simp [mirrorWave32]

/-- On a complete frame the Wave64 mirror is the entry prologue followed by the kernel. -/
theorem mirrorWave64_eq (w : Int.Width) (signed : Bool) (p : ComparePredicate)
    (flags inst : BitVec 64) (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) :
    mirrorWave64 w signed p
        (.complete flags (some inst) (some exec.toNat) [("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      maskOut 64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.compareWave64 w signed p flags inst exec a b) := by
  frame_simp [mirrorWave64]

/-- Every successful integer compare result is the single exact word `d`. -/
theorem maskOut_exact (lanes : Nat) (d : BitVec lanes) :
    ∀ o ∈ (maskOut lanes d).outs, o.Exact := by
  intro o ho
  simp only [maskOut, MirrorOut.single] at ho
  cases ho with
  | head => intro _; rfl
  | tail _ h => cases h

end CompareInt

/-- `V_CMP_LT_I16`, Wave32: the condition mask `d = (a < b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:195-203 @ e74d2436 -/
def rj_arith_v_cmp_lt_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .less

/-- `V_CMP_EQ_I16`, Wave32: the condition mask `d = (a = b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:207-215 @ e74d2436 -/
def rj_arith_v_cmp_eq_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .equal

/-- `V_CMP_LE_I16`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:219-227 @ e74d2436 -/
def rj_arith_v_cmp_le_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .lessEqual

/-- `V_CMP_GT_I16`, Wave32: the condition mask `d = (a > b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:231-239 @ e74d2436 -/
def rj_arith_v_cmp_gt_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .greater

/-- `V_CMP_NE_I16`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:243-251 @ e74d2436 -/
def rj_arith_v_cmp_ne_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .notEqual

/-- `V_CMP_GE_I16`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:255-263 @ e74d2436 -/
def rj_arith_v_cmp_ge_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .greaterEqual

/-- `V_CMPX_LT_I16`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:267-275 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .less

/-- `V_CMPX_EQ_I16`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:279-287 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .equal

/-- `V_CMPX_LE_I16`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:291-299 @ e74d2436 -/
def rj_arith_v_cmpx_le_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .lessEqual

/-- `V_CMPX_GT_I16`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:303-311 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .greater

/-- `V_CMPX_NE_I16`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:315-323 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .notEqual

/-- `V_CMPX_GE_I16`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:327-335 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i16_w32 : Mirror := CompareInt.mirrorWave32 .b16 true .greaterEqual

/-- `V_CMP_LT_U16`, Wave32: the condition mask `d = (a < b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:339-347 @ e74d2436 -/
def rj_arith_v_cmp_lt_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .less

/-- `V_CMP_EQ_U16`, Wave32: the condition mask `d = (a = b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:351-359 @ e74d2436 -/
def rj_arith_v_cmp_eq_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .equal

/-- `V_CMP_LE_U16`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:363-371 @ e74d2436 -/
def rj_arith_v_cmp_le_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .lessEqual

/-- `V_CMP_GT_U16`, Wave32: the condition mask `d = (a > b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:375-383 @ e74d2436 -/
def rj_arith_v_cmp_gt_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .greater

/-- `V_CMP_NE_U16`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:387-395 @ e74d2436 -/
def rj_arith_v_cmp_ne_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .notEqual

/-- `V_CMP_GE_U16`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:399-407 @ e74d2436 -/
def rj_arith_v_cmp_ge_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .greaterEqual

/-- `V_CMPX_LT_U16`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:411-419 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .less

/-- `V_CMPX_EQ_U16`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:423-431 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .equal

/-- `V_CMPX_LE_U16`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:435-443 @ e74d2436 -/
def rj_arith_v_cmpx_le_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .lessEqual

/-- `V_CMPX_GT_U16`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:447-455 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .greater

/-- `V_CMPX_NE_U16`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:459-467 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .notEqual

/-- `V_CMPX_GE_U16`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:471-479 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u16_w32 : Mirror := CompareInt.mirrorWave32 .b16 false .greaterEqual

/-- `V_CMP_LT_I32`, Wave32: the condition mask `d = (a < b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:483-491 @ e74d2436 -/
def rj_arith_v_cmp_lt_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .less

/-- `V_CMP_EQ_I32`, Wave32: the condition mask `d = (a = b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:495-503 @ e74d2436 -/
def rj_arith_v_cmp_eq_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .equal

/-- `V_CMP_LE_I32`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:507-515 @ e74d2436 -/
def rj_arith_v_cmp_le_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .lessEqual

/-- `V_CMP_GT_I32`, Wave32: the condition mask `d = (a > b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:519-527 @ e74d2436 -/
def rj_arith_v_cmp_gt_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .greater

/-- `V_CMP_NE_I32`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:531-539 @ e74d2436 -/
def rj_arith_v_cmp_ne_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .notEqual

/-- `V_CMP_GE_I32`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:543-551 @ e74d2436 -/
def rj_arith_v_cmp_ge_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .greaterEqual

/-- `V_CMPX_LT_I32`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:555-563 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .less

/-- `V_CMPX_EQ_I32`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:567-575 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .equal

/-- `V_CMPX_LE_I32`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:579-587 @ e74d2436 -/
def rj_arith_v_cmpx_le_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .lessEqual

/-- `V_CMPX_GT_I32`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:591-599 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .greater

/-- `V_CMPX_NE_I32`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:603-611 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .notEqual

/-- `V_CMPX_GE_I32`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:615-623 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i32_w32 : Mirror := CompareInt.mirrorWave32 .b32 true .greaterEqual

/-- `V_CMP_LT_U32`, Wave32: the condition mask `d = (a < b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:627-635 @ e74d2436 -/
def rj_arith_v_cmp_lt_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .less

/-- `V_CMP_EQ_U32`, Wave32: the condition mask `d = (a = b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:639-647 @ e74d2436 -/
def rj_arith_v_cmp_eq_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .equal

/-- `V_CMP_LE_U32`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:651-659 @ e74d2436 -/
def rj_arith_v_cmp_le_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .lessEqual

/-- `V_CMP_GT_U32`, Wave32: the condition mask `d = (a > b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:663-671 @ e74d2436 -/
def rj_arith_v_cmp_gt_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .greater

/-- `V_CMP_NE_U32`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:675-683 @ e74d2436 -/
def rj_arith_v_cmp_ne_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .notEqual

/-- `V_CMP_GE_U32`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:687-695 @ e74d2436 -/
def rj_arith_v_cmp_ge_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .greaterEqual

/-- `V_CMPX_LT_U32`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:699-707 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .less

/-- `V_CMPX_EQ_U32`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:711-719 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .equal

/-- `V_CMPX_LE_U32`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:723-731 @ e74d2436 -/
def rj_arith_v_cmpx_le_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .lessEqual

/-- `V_CMPX_GT_U32`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:735-743 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .greater

/-- `V_CMPX_NE_U32`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:747-755 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .notEqual

/-- `V_CMPX_GE_U32`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:759-767 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u32_w32 : Mirror := CompareInt.mirrorWave32 .b32 false .greaterEqual

/-- `V_CMP_LT_I64`, Wave32: the condition mask `d = (a < b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:771-779 @ e74d2436 -/
def rj_arith_v_cmp_lt_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .less

/-- `V_CMP_EQ_I64`, Wave32: the condition mask `d = (a = b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:783-791 @ e74d2436 -/
def rj_arith_v_cmp_eq_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .equal

/-- `V_CMP_LE_I64`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:795-803 @ e74d2436 -/
def rj_arith_v_cmp_le_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .lessEqual

/-- `V_CMP_GT_I64`, Wave32: the condition mask `d = (a > b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:807-815 @ e74d2436 -/
def rj_arith_v_cmp_gt_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .greater

/-- `V_CMP_NE_I64`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:819-827 @ e74d2436 -/
def rj_arith_v_cmp_ne_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .notEqual

/-- `V_CMP_GE_I64`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:831-839 @ e74d2436 -/
def rj_arith_v_cmp_ge_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .greaterEqual

/-- `V_CMPX_LT_I64`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:843-851 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .less

/-- `V_CMPX_EQ_I64`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:855-863 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .equal

/-- `V_CMPX_LE_I64`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:867-875 @ e74d2436 -/
def rj_arith_v_cmpx_le_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .lessEqual

/-- `V_CMPX_GT_I64`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:879-887 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .greater

/-- `V_CMPX_NE_I64`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:891-899 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .notEqual

/-- `V_CMPX_GE_I64`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:903-911 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i64_w32 : Mirror := CompareInt.mirrorWave32 .b64 true .greaterEqual

/-- `V_CMP_LT_U64`, Wave32: the condition mask `d = (a < b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:915-923 @ e74d2436 -/
def rj_arith_v_cmp_lt_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .less

/-- `V_CMP_EQ_U64`, Wave32: the condition mask `d = (a = b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:927-935 @ e74d2436 -/
def rj_arith_v_cmp_eq_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .equal

/-- `V_CMP_LE_U64`, Wave32: the condition mask `d = (a ≤ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:939-947 @ e74d2436 -/
def rj_arith_v_cmp_le_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .lessEqual

/-- `V_CMP_GT_U64`, Wave32: the condition mask `d = (a > b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:951-959 @ e74d2436 -/
def rj_arith_v_cmp_gt_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .greater

/-- `V_CMP_NE_U64`, Wave32: the condition mask `d = (a ≠ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:963-971 @ e74d2436 -/
def rj_arith_v_cmp_ne_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .notEqual

/-- `V_CMP_GE_U64`, Wave32: the condition mask `d = (a ≥ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:975-983 @ e74d2436 -/
def rj_arith_v_cmp_ge_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .greaterEqual

/-- `V_CMPX_LT_U64`, Wave32: the replacement EXEC `d = (a < b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:987-995 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .less

/-- `V_CMPX_EQ_U64`, Wave32: the replacement EXEC `d = (a = b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:999-1007 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .equal

/-- `V_CMPX_LE_U64`, Wave32: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1011-1019 @ e74d2436 -/
def rj_arith_v_cmpx_le_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .lessEqual

/-- `V_CMPX_GT_U64`, Wave32: the replacement EXEC `d = (a > b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1023-1031 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .greater

/-- `V_CMPX_NE_U64`, Wave32: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1035-1043 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .notEqual

/-- `V_CMPX_GE_U64`, Wave32: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1047-1055 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u64_w32 : Mirror := CompareInt.mirrorWave32 .b64 false .greaterEqual

/-- `V_CMP_LT_I16`, Wave64: the condition mask `d = (a < b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1059-1067 @ e74d2436 -/
def rj_arith_v_cmp_lt_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .less

/-- `V_CMP_EQ_I16`, Wave64: the condition mask `d = (a = b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1071-1079 @ e74d2436 -/
def rj_arith_v_cmp_eq_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .equal

/-- `V_CMP_LE_I16`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1083-1091 @ e74d2436 -/
def rj_arith_v_cmp_le_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .lessEqual

/-- `V_CMP_GT_I16`, Wave64: the condition mask `d = (a > b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1095-1103 @ e74d2436 -/
def rj_arith_v_cmp_gt_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .greater

/-- `V_CMP_NE_I16`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1107-1115 @ e74d2436 -/
def rj_arith_v_cmp_ne_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .notEqual

/-- `V_CMP_GE_I16`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1119-1127 @ e74d2436 -/
def rj_arith_v_cmp_ge_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .greaterEqual

/-- `V_CMPX_LT_I16`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1131-1139 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .less

/-- `V_CMPX_EQ_I16`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1143-1151 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .equal

/-- `V_CMPX_LE_I16`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1155-1163 @ e74d2436 -/
def rj_arith_v_cmpx_le_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .lessEqual

/-- `V_CMPX_GT_I16`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1167-1175 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .greater

/-- `V_CMPX_NE_I16`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1179-1187 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .notEqual

/-- `V_CMPX_GE_I16`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1191-1199 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i16_w64 : Mirror := CompareInt.mirrorWave64 .b16 true .greaterEqual

/-- `V_CMP_LT_U16`, Wave64: the condition mask `d = (a < b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1203-1211 @ e74d2436 -/
def rj_arith_v_cmp_lt_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .less

/-- `V_CMP_EQ_U16`, Wave64: the condition mask `d = (a = b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1215-1223 @ e74d2436 -/
def rj_arith_v_cmp_eq_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .equal

/-- `V_CMP_LE_U16`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1227-1235 @ e74d2436 -/
def rj_arith_v_cmp_le_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .lessEqual

/-- `V_CMP_GT_U16`, Wave64: the condition mask `d = (a > b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1239-1247 @ e74d2436 -/
def rj_arith_v_cmp_gt_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .greater

/-- `V_CMP_NE_U16`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1251-1259 @ e74d2436 -/
def rj_arith_v_cmp_ne_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .notEqual

/-- `V_CMP_GE_U16`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1263-1271 @ e74d2436 -/
def rj_arith_v_cmp_ge_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .greaterEqual

/-- `V_CMPX_LT_U16`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1275-1283 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .less

/-- `V_CMPX_EQ_U16`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1287-1295 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .equal

/-- `V_CMPX_LE_U16`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1299-1307 @ e74d2436 -/
def rj_arith_v_cmpx_le_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .lessEqual

/-- `V_CMPX_GT_U16`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1311-1319 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .greater

/-- `V_CMPX_NE_U16`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1323-1331 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .notEqual

/-- `V_CMPX_GE_U16`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 16-bit,
HIGH_A/HIGH_B select halves, DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1335-1343 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u16_w64 : Mirror := CompareInt.mirrorWave64 .b16 false .greaterEqual

/-- `V_CMP_LT_I32`, Wave64: the condition mask `d = (a < b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1347-1355 @ e74d2436 -/
def rj_arith_v_cmp_lt_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .less

/-- `V_CMP_EQ_I32`, Wave64: the condition mask `d = (a = b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1359-1367 @ e74d2436 -/
def rj_arith_v_cmp_eq_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .equal

/-- `V_CMP_LE_I32`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1371-1379 @ e74d2436 -/
def rj_arith_v_cmp_le_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .lessEqual

/-- `V_CMP_GT_I32`, Wave64: the condition mask `d = (a > b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1383-1391 @ e74d2436 -/
def rj_arith_v_cmp_gt_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .greater

/-- `V_CMP_NE_I32`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1395-1403 @ e74d2436 -/
def rj_arith_v_cmp_ne_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .notEqual

/-- `V_CMP_GE_I32`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1407-1415 @ e74d2436 -/
def rj_arith_v_cmp_ge_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .greaterEqual

/-- `V_CMPX_LT_I32`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1419-1427 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .less

/-- `V_CMPX_EQ_I32`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1431-1439 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .equal

/-- `V_CMPX_LE_I32`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1443-1451 @ e74d2436 -/
def rj_arith_v_cmpx_le_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .lessEqual

/-- `V_CMPX_GT_I32`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1455-1463 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .greater

/-- `V_CMPX_NE_I32`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1467-1475 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .notEqual

/-- `V_CMPX_GE_I32`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1479-1487 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i32_w64 : Mirror := CompareInt.mirrorWave64 .b32 true .greaterEqual

/-- `V_CMP_LT_U32`, Wave64: the condition mask `d = (a < b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1491-1499 @ e74d2436 -/
def rj_arith_v_cmp_lt_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .less

/-- `V_CMP_EQ_U32`, Wave64: the condition mask `d = (a = b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1503-1511 @ e74d2436 -/
def rj_arith_v_cmp_eq_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .equal

/-- `V_CMP_LE_U32`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1515-1523 @ e74d2436 -/
def rj_arith_v_cmp_le_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .lessEqual

/-- `V_CMP_GT_U32`, Wave64: the condition mask `d = (a > b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1527-1535 @ e74d2436 -/
def rj_arith_v_cmp_gt_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .greater

/-- `V_CMP_NE_U32`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1539-1547 @ e74d2436 -/
def rj_arith_v_cmp_ne_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .notEqual

/-- `V_CMP_GE_U32`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1551-1559 @ e74d2436 -/
def rj_arith_v_cmp_ge_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .greaterEqual

/-- `V_CMPX_LT_U32`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1563-1571 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .less

/-- `V_CMPX_EQ_U32`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1575-1583 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .equal

/-- `V_CMPX_LE_U32`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1587-1595 @ e74d2436 -/
def rj_arith_v_cmpx_le_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .lessEqual

/-- `V_CMPX_GT_U32`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1599-1607 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .greater

/-- `V_CMPX_NE_U32`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1611-1619 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .notEqual

/-- `V_CMPX_GE_U32`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 32-bit,
DPP8/DPP16 route A, two Wave32 halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1623-1631 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u32_w64 : Mirror := CompareInt.mirrorWave64 .b32 false .greaterEqual

/-- `V_CMP_LT_I64`, Wave64: the condition mask `d = (a < b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1635-1643 @ e74d2436 -/
def rj_arith_v_cmp_lt_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .less

/-- `V_CMP_EQ_I64`, Wave64: the condition mask `d = (a = b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1647-1655 @ e74d2436 -/
def rj_arith_v_cmp_eq_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .equal

/-- `V_CMP_LE_I64`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1659-1667 @ e74d2436 -/
def rj_arith_v_cmp_le_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .lessEqual

/-- `V_CMP_GT_I64`, Wave64: the condition mask `d = (a > b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1671-1679 @ e74d2436 -/
def rj_arith_v_cmp_gt_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .greater

/-- `V_CMP_NE_I64`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1683-1691 @ e74d2436 -/
def rj_arith_v_cmp_ne_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .notEqual

/-- `V_CMP_GE_I64`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1695-1703 @ e74d2436 -/
def rj_arith_v_cmp_ge_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .greaterEqual

/-- `V_CMPX_LT_I64`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1707-1715 @ e74d2436 -/
def rj_arith_v_cmpx_lt_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .less

/-- `V_CMPX_EQ_I64`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1719-1727 @ e74d2436 -/
def rj_arith_v_cmpx_eq_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .equal

/-- `V_CMPX_LE_I64`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1731-1739 @ e74d2436 -/
def rj_arith_v_cmpx_le_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .lessEqual

/-- `V_CMPX_GT_I64`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1743-1751 @ e74d2436 -/
def rj_arith_v_cmpx_gt_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .greater

/-- `V_CMPX_NE_I64`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1755-1763 @ e74d2436 -/
def rj_arith_v_cmpx_ne_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .notEqual

/-- `V_CMPX_GE_I64`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; signed 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1767-1775 @ e74d2436 -/
def rj_arith_v_cmpx_ge_i64_w64 : Mirror := CompareInt.mirrorWave64 .b64 true .greaterEqual

/-- `V_CMP_LT_U64`, Wave64: the condition mask `d = (a < b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1779-1787 @ e74d2436 -/
def rj_arith_v_cmp_lt_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .less

/-- `V_CMP_EQ_U64`, Wave64: the condition mask `d = (a = b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1791-1799 @ e74d2436 -/
def rj_arith_v_cmp_eq_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .equal

/-- `V_CMP_LE_U64`, Wave64: the condition mask `d = (a ≤ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1803-1811 @ e74d2436 -/
def rj_arith_v_cmp_le_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .lessEqual

/-- `V_CMP_GT_U64`, Wave64: the condition mask `d = (a > b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1815-1823 @ e74d2436 -/
def rj_arith_v_cmp_gt_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .greater

/-- `V_CMP_NE_U64`, Wave64: the condition mask `d = (a ≠ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1827-1835 @ e74d2436 -/
def rj_arith_v_cmp_ne_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .notEqual

/-- `V_CMP_GE_U64`, Wave64: the condition mask `d = (a ≥ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1839-1847 @ e74d2436 -/
def rj_arith_v_cmp_ge_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .greaterEqual

/-- `V_CMPX_LT_U64`, Wave64: the replacement EXEC `d = (a < b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1851-1859 @ e74d2436 -/
def rj_arith_v_cmpx_lt_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .less

/-- `V_CMPX_EQ_U64`, Wave64: the replacement EXEC `d = (a = b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1863-1871 @ e74d2436 -/
def rj_arith_v_cmpx_eq_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .equal

/-- `V_CMPX_LE_U64`, Wave64: the replacement EXEC `d = (a ≤ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1875-1883 @ e74d2436 -/
def rj_arith_v_cmpx_le_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .lessEqual

/-- `V_CMPX_GT_U64`, Wave64: the replacement EXEC `d = (a > b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1887-1895 @ e74d2436 -/
def rj_arith_v_cmpx_gt_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .greater

/-- `V_CMPX_NE_U64`, Wave64: the replacement EXEC `d = (a ≠ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1899-1907 @ e74d2436 -/
def rj_arith_v_cmpx_ne_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .notEqual

/-- `V_CMPX_GE_U64`, Wave64: the replacement EXEC `d = (a ≥ b) & EXEC`; unsigned 64-bit,
low/high VGPR pairs, DPP rejected, two Wave32 halves or the single-lane shortcut.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:1911-1919 @ e74d2436 -/
def rj_arith_v_cmpx_ge_u64_w64 : Mirror := CompareInt.mirrorWave64 .b64 false .greaterEqual

/-! Each mirror is its template instance (combine with `CompareInt.mirrorWave32_eq` and
`CompareInt.mirrorWave64_eq`). -/

theorem rj_arith_v_cmp_lt_i16_w32_eq :
    rj_arith_v_cmp_lt_i16_w32 = CompareInt.mirrorWave32 .b16 true .less := rfl
theorem rj_arith_v_cmp_eq_i16_w32_eq :
    rj_arith_v_cmp_eq_i16_w32 = CompareInt.mirrorWave32 .b16 true .equal := rfl
theorem rj_arith_v_cmp_le_i16_w32_eq :
    rj_arith_v_cmp_le_i16_w32 = CompareInt.mirrorWave32 .b16 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i16_w32_eq :
    rj_arith_v_cmp_gt_i16_w32 = CompareInt.mirrorWave32 .b16 true .greater := rfl
theorem rj_arith_v_cmp_ne_i16_w32_eq :
    rj_arith_v_cmp_ne_i16_w32 = CompareInt.mirrorWave32 .b16 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i16_w32_eq :
    rj_arith_v_cmp_ge_i16_w32 = CompareInt.mirrorWave32 .b16 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i16_w32_eq :
    rj_arith_v_cmpx_lt_i16_w32 = CompareInt.mirrorWave32 .b16 true .less := rfl
theorem rj_arith_v_cmpx_eq_i16_w32_eq :
    rj_arith_v_cmpx_eq_i16_w32 = CompareInt.mirrorWave32 .b16 true .equal := rfl
theorem rj_arith_v_cmpx_le_i16_w32_eq :
    rj_arith_v_cmpx_le_i16_w32 = CompareInt.mirrorWave32 .b16 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i16_w32_eq :
    rj_arith_v_cmpx_gt_i16_w32 = CompareInt.mirrorWave32 .b16 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i16_w32_eq :
    rj_arith_v_cmpx_ne_i16_w32 = CompareInt.mirrorWave32 .b16 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i16_w32_eq :
    rj_arith_v_cmpx_ge_i16_w32 = CompareInt.mirrorWave32 .b16 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u16_w32_eq :
    rj_arith_v_cmp_lt_u16_w32 = CompareInt.mirrorWave32 .b16 false .less := rfl
theorem rj_arith_v_cmp_eq_u16_w32_eq :
    rj_arith_v_cmp_eq_u16_w32 = CompareInt.mirrorWave32 .b16 false .equal := rfl
theorem rj_arith_v_cmp_le_u16_w32_eq :
    rj_arith_v_cmp_le_u16_w32 = CompareInt.mirrorWave32 .b16 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u16_w32_eq :
    rj_arith_v_cmp_gt_u16_w32 = CompareInt.mirrorWave32 .b16 false .greater := rfl
theorem rj_arith_v_cmp_ne_u16_w32_eq :
    rj_arith_v_cmp_ne_u16_w32 = CompareInt.mirrorWave32 .b16 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u16_w32_eq :
    rj_arith_v_cmp_ge_u16_w32 = CompareInt.mirrorWave32 .b16 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u16_w32_eq :
    rj_arith_v_cmpx_lt_u16_w32 = CompareInt.mirrorWave32 .b16 false .less := rfl
theorem rj_arith_v_cmpx_eq_u16_w32_eq :
    rj_arith_v_cmpx_eq_u16_w32 = CompareInt.mirrorWave32 .b16 false .equal := rfl
theorem rj_arith_v_cmpx_le_u16_w32_eq :
    rj_arith_v_cmpx_le_u16_w32 = CompareInt.mirrorWave32 .b16 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u16_w32_eq :
    rj_arith_v_cmpx_gt_u16_w32 = CompareInt.mirrorWave32 .b16 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u16_w32_eq :
    rj_arith_v_cmpx_ne_u16_w32 = CompareInt.mirrorWave32 .b16 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u16_w32_eq :
    rj_arith_v_cmpx_ge_u16_w32 = CompareInt.mirrorWave32 .b16 false .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_i32_w32_eq :
    rj_arith_v_cmp_lt_i32_w32 = CompareInt.mirrorWave32 .b32 true .less := rfl
theorem rj_arith_v_cmp_eq_i32_w32_eq :
    rj_arith_v_cmp_eq_i32_w32 = CompareInt.mirrorWave32 .b32 true .equal := rfl
theorem rj_arith_v_cmp_le_i32_w32_eq :
    rj_arith_v_cmp_le_i32_w32 = CompareInt.mirrorWave32 .b32 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i32_w32_eq :
    rj_arith_v_cmp_gt_i32_w32 = CompareInt.mirrorWave32 .b32 true .greater := rfl
theorem rj_arith_v_cmp_ne_i32_w32_eq :
    rj_arith_v_cmp_ne_i32_w32 = CompareInt.mirrorWave32 .b32 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i32_w32_eq :
    rj_arith_v_cmp_ge_i32_w32 = CompareInt.mirrorWave32 .b32 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i32_w32_eq :
    rj_arith_v_cmpx_lt_i32_w32 = CompareInt.mirrorWave32 .b32 true .less := rfl
theorem rj_arith_v_cmpx_eq_i32_w32_eq :
    rj_arith_v_cmpx_eq_i32_w32 = CompareInt.mirrorWave32 .b32 true .equal := rfl
theorem rj_arith_v_cmpx_le_i32_w32_eq :
    rj_arith_v_cmpx_le_i32_w32 = CompareInt.mirrorWave32 .b32 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i32_w32_eq :
    rj_arith_v_cmpx_gt_i32_w32 = CompareInt.mirrorWave32 .b32 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i32_w32_eq :
    rj_arith_v_cmpx_ne_i32_w32 = CompareInt.mirrorWave32 .b32 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i32_w32_eq :
    rj_arith_v_cmpx_ge_i32_w32 = CompareInt.mirrorWave32 .b32 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u32_w32_eq :
    rj_arith_v_cmp_lt_u32_w32 = CompareInt.mirrorWave32 .b32 false .less := rfl
theorem rj_arith_v_cmp_eq_u32_w32_eq :
    rj_arith_v_cmp_eq_u32_w32 = CompareInt.mirrorWave32 .b32 false .equal := rfl
theorem rj_arith_v_cmp_le_u32_w32_eq :
    rj_arith_v_cmp_le_u32_w32 = CompareInt.mirrorWave32 .b32 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u32_w32_eq :
    rj_arith_v_cmp_gt_u32_w32 = CompareInt.mirrorWave32 .b32 false .greater := rfl
theorem rj_arith_v_cmp_ne_u32_w32_eq :
    rj_arith_v_cmp_ne_u32_w32 = CompareInt.mirrorWave32 .b32 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u32_w32_eq :
    rj_arith_v_cmp_ge_u32_w32 = CompareInt.mirrorWave32 .b32 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u32_w32_eq :
    rj_arith_v_cmpx_lt_u32_w32 = CompareInt.mirrorWave32 .b32 false .less := rfl
theorem rj_arith_v_cmpx_eq_u32_w32_eq :
    rj_arith_v_cmpx_eq_u32_w32 = CompareInt.mirrorWave32 .b32 false .equal := rfl
theorem rj_arith_v_cmpx_le_u32_w32_eq :
    rj_arith_v_cmpx_le_u32_w32 = CompareInt.mirrorWave32 .b32 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u32_w32_eq :
    rj_arith_v_cmpx_gt_u32_w32 = CompareInt.mirrorWave32 .b32 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u32_w32_eq :
    rj_arith_v_cmpx_ne_u32_w32 = CompareInt.mirrorWave32 .b32 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u32_w32_eq :
    rj_arith_v_cmpx_ge_u32_w32 = CompareInt.mirrorWave32 .b32 false .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_i64_w32_eq :
    rj_arith_v_cmp_lt_i64_w32 = CompareInt.mirrorWave32 .b64 true .less := rfl
theorem rj_arith_v_cmp_eq_i64_w32_eq :
    rj_arith_v_cmp_eq_i64_w32 = CompareInt.mirrorWave32 .b64 true .equal := rfl
theorem rj_arith_v_cmp_le_i64_w32_eq :
    rj_arith_v_cmp_le_i64_w32 = CompareInt.mirrorWave32 .b64 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i64_w32_eq :
    rj_arith_v_cmp_gt_i64_w32 = CompareInt.mirrorWave32 .b64 true .greater := rfl
theorem rj_arith_v_cmp_ne_i64_w32_eq :
    rj_arith_v_cmp_ne_i64_w32 = CompareInt.mirrorWave32 .b64 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i64_w32_eq :
    rj_arith_v_cmp_ge_i64_w32 = CompareInt.mirrorWave32 .b64 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i64_w32_eq :
    rj_arith_v_cmpx_lt_i64_w32 = CompareInt.mirrorWave32 .b64 true .less := rfl
theorem rj_arith_v_cmpx_eq_i64_w32_eq :
    rj_arith_v_cmpx_eq_i64_w32 = CompareInt.mirrorWave32 .b64 true .equal := rfl
theorem rj_arith_v_cmpx_le_i64_w32_eq :
    rj_arith_v_cmpx_le_i64_w32 = CompareInt.mirrorWave32 .b64 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i64_w32_eq :
    rj_arith_v_cmpx_gt_i64_w32 = CompareInt.mirrorWave32 .b64 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i64_w32_eq :
    rj_arith_v_cmpx_ne_i64_w32 = CompareInt.mirrorWave32 .b64 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i64_w32_eq :
    rj_arith_v_cmpx_ge_i64_w32 = CompareInt.mirrorWave32 .b64 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u64_w32_eq :
    rj_arith_v_cmp_lt_u64_w32 = CompareInt.mirrorWave32 .b64 false .less := rfl
theorem rj_arith_v_cmp_eq_u64_w32_eq :
    rj_arith_v_cmp_eq_u64_w32 = CompareInt.mirrorWave32 .b64 false .equal := rfl
theorem rj_arith_v_cmp_le_u64_w32_eq :
    rj_arith_v_cmp_le_u64_w32 = CompareInt.mirrorWave32 .b64 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u64_w32_eq :
    rj_arith_v_cmp_gt_u64_w32 = CompareInt.mirrorWave32 .b64 false .greater := rfl
theorem rj_arith_v_cmp_ne_u64_w32_eq :
    rj_arith_v_cmp_ne_u64_w32 = CompareInt.mirrorWave32 .b64 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u64_w32_eq :
    rj_arith_v_cmp_ge_u64_w32 = CompareInt.mirrorWave32 .b64 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u64_w32_eq :
    rj_arith_v_cmpx_lt_u64_w32 = CompareInt.mirrorWave32 .b64 false .less := rfl
theorem rj_arith_v_cmpx_eq_u64_w32_eq :
    rj_arith_v_cmpx_eq_u64_w32 = CompareInt.mirrorWave32 .b64 false .equal := rfl
theorem rj_arith_v_cmpx_le_u64_w32_eq :
    rj_arith_v_cmpx_le_u64_w32 = CompareInt.mirrorWave32 .b64 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u64_w32_eq :
    rj_arith_v_cmpx_gt_u64_w32 = CompareInt.mirrorWave32 .b64 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u64_w32_eq :
    rj_arith_v_cmpx_ne_u64_w32 = CompareInt.mirrorWave32 .b64 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u64_w32_eq :
    rj_arith_v_cmpx_ge_u64_w32 = CompareInt.mirrorWave32 .b64 false .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_i16_w64_eq :
    rj_arith_v_cmp_lt_i16_w64 = CompareInt.mirrorWave64 .b16 true .less := rfl
theorem rj_arith_v_cmp_eq_i16_w64_eq :
    rj_arith_v_cmp_eq_i16_w64 = CompareInt.mirrorWave64 .b16 true .equal := rfl
theorem rj_arith_v_cmp_le_i16_w64_eq :
    rj_arith_v_cmp_le_i16_w64 = CompareInt.mirrorWave64 .b16 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i16_w64_eq :
    rj_arith_v_cmp_gt_i16_w64 = CompareInt.mirrorWave64 .b16 true .greater := rfl
theorem rj_arith_v_cmp_ne_i16_w64_eq :
    rj_arith_v_cmp_ne_i16_w64 = CompareInt.mirrorWave64 .b16 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i16_w64_eq :
    rj_arith_v_cmp_ge_i16_w64 = CompareInt.mirrorWave64 .b16 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i16_w64_eq :
    rj_arith_v_cmpx_lt_i16_w64 = CompareInt.mirrorWave64 .b16 true .less := rfl
theorem rj_arith_v_cmpx_eq_i16_w64_eq :
    rj_arith_v_cmpx_eq_i16_w64 = CompareInt.mirrorWave64 .b16 true .equal := rfl
theorem rj_arith_v_cmpx_le_i16_w64_eq :
    rj_arith_v_cmpx_le_i16_w64 = CompareInt.mirrorWave64 .b16 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i16_w64_eq :
    rj_arith_v_cmpx_gt_i16_w64 = CompareInt.mirrorWave64 .b16 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i16_w64_eq :
    rj_arith_v_cmpx_ne_i16_w64 = CompareInt.mirrorWave64 .b16 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i16_w64_eq :
    rj_arith_v_cmpx_ge_i16_w64 = CompareInt.mirrorWave64 .b16 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u16_w64_eq :
    rj_arith_v_cmp_lt_u16_w64 = CompareInt.mirrorWave64 .b16 false .less := rfl
theorem rj_arith_v_cmp_eq_u16_w64_eq :
    rj_arith_v_cmp_eq_u16_w64 = CompareInt.mirrorWave64 .b16 false .equal := rfl
theorem rj_arith_v_cmp_le_u16_w64_eq :
    rj_arith_v_cmp_le_u16_w64 = CompareInt.mirrorWave64 .b16 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u16_w64_eq :
    rj_arith_v_cmp_gt_u16_w64 = CompareInt.mirrorWave64 .b16 false .greater := rfl
theorem rj_arith_v_cmp_ne_u16_w64_eq :
    rj_arith_v_cmp_ne_u16_w64 = CompareInt.mirrorWave64 .b16 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u16_w64_eq :
    rj_arith_v_cmp_ge_u16_w64 = CompareInt.mirrorWave64 .b16 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u16_w64_eq :
    rj_arith_v_cmpx_lt_u16_w64 = CompareInt.mirrorWave64 .b16 false .less := rfl
theorem rj_arith_v_cmpx_eq_u16_w64_eq :
    rj_arith_v_cmpx_eq_u16_w64 = CompareInt.mirrorWave64 .b16 false .equal := rfl
theorem rj_arith_v_cmpx_le_u16_w64_eq :
    rj_arith_v_cmpx_le_u16_w64 = CompareInt.mirrorWave64 .b16 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u16_w64_eq :
    rj_arith_v_cmpx_gt_u16_w64 = CompareInt.mirrorWave64 .b16 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u16_w64_eq :
    rj_arith_v_cmpx_ne_u16_w64 = CompareInt.mirrorWave64 .b16 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u16_w64_eq :
    rj_arith_v_cmpx_ge_u16_w64 = CompareInt.mirrorWave64 .b16 false .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_i32_w64_eq :
    rj_arith_v_cmp_lt_i32_w64 = CompareInt.mirrorWave64 .b32 true .less := rfl
theorem rj_arith_v_cmp_eq_i32_w64_eq :
    rj_arith_v_cmp_eq_i32_w64 = CompareInt.mirrorWave64 .b32 true .equal := rfl
theorem rj_arith_v_cmp_le_i32_w64_eq :
    rj_arith_v_cmp_le_i32_w64 = CompareInt.mirrorWave64 .b32 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i32_w64_eq :
    rj_arith_v_cmp_gt_i32_w64 = CompareInt.mirrorWave64 .b32 true .greater := rfl
theorem rj_arith_v_cmp_ne_i32_w64_eq :
    rj_arith_v_cmp_ne_i32_w64 = CompareInt.mirrorWave64 .b32 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i32_w64_eq :
    rj_arith_v_cmp_ge_i32_w64 = CompareInt.mirrorWave64 .b32 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i32_w64_eq :
    rj_arith_v_cmpx_lt_i32_w64 = CompareInt.mirrorWave64 .b32 true .less := rfl
theorem rj_arith_v_cmpx_eq_i32_w64_eq :
    rj_arith_v_cmpx_eq_i32_w64 = CompareInt.mirrorWave64 .b32 true .equal := rfl
theorem rj_arith_v_cmpx_le_i32_w64_eq :
    rj_arith_v_cmpx_le_i32_w64 = CompareInt.mirrorWave64 .b32 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i32_w64_eq :
    rj_arith_v_cmpx_gt_i32_w64 = CompareInt.mirrorWave64 .b32 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i32_w64_eq :
    rj_arith_v_cmpx_ne_i32_w64 = CompareInt.mirrorWave64 .b32 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i32_w64_eq :
    rj_arith_v_cmpx_ge_i32_w64 = CompareInt.mirrorWave64 .b32 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u32_w64_eq :
    rj_arith_v_cmp_lt_u32_w64 = CompareInt.mirrorWave64 .b32 false .less := rfl
theorem rj_arith_v_cmp_eq_u32_w64_eq :
    rj_arith_v_cmp_eq_u32_w64 = CompareInt.mirrorWave64 .b32 false .equal := rfl
theorem rj_arith_v_cmp_le_u32_w64_eq :
    rj_arith_v_cmp_le_u32_w64 = CompareInt.mirrorWave64 .b32 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u32_w64_eq :
    rj_arith_v_cmp_gt_u32_w64 = CompareInt.mirrorWave64 .b32 false .greater := rfl
theorem rj_arith_v_cmp_ne_u32_w64_eq :
    rj_arith_v_cmp_ne_u32_w64 = CompareInt.mirrorWave64 .b32 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u32_w64_eq :
    rj_arith_v_cmp_ge_u32_w64 = CompareInt.mirrorWave64 .b32 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u32_w64_eq :
    rj_arith_v_cmpx_lt_u32_w64 = CompareInt.mirrorWave64 .b32 false .less := rfl
theorem rj_arith_v_cmpx_eq_u32_w64_eq :
    rj_arith_v_cmpx_eq_u32_w64 = CompareInt.mirrorWave64 .b32 false .equal := rfl
theorem rj_arith_v_cmpx_le_u32_w64_eq :
    rj_arith_v_cmpx_le_u32_w64 = CompareInt.mirrorWave64 .b32 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u32_w64_eq :
    rj_arith_v_cmpx_gt_u32_w64 = CompareInt.mirrorWave64 .b32 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u32_w64_eq :
    rj_arith_v_cmpx_ne_u32_w64 = CompareInt.mirrorWave64 .b32 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u32_w64_eq :
    rj_arith_v_cmpx_ge_u32_w64 = CompareInt.mirrorWave64 .b32 false .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_i64_w64_eq :
    rj_arith_v_cmp_lt_i64_w64 = CompareInt.mirrorWave64 .b64 true .less := rfl
theorem rj_arith_v_cmp_eq_i64_w64_eq :
    rj_arith_v_cmp_eq_i64_w64 = CompareInt.mirrorWave64 .b64 true .equal := rfl
theorem rj_arith_v_cmp_le_i64_w64_eq :
    rj_arith_v_cmp_le_i64_w64 = CompareInt.mirrorWave64 .b64 true .lessEqual := rfl
theorem rj_arith_v_cmp_gt_i64_w64_eq :
    rj_arith_v_cmp_gt_i64_w64 = CompareInt.mirrorWave64 .b64 true .greater := rfl
theorem rj_arith_v_cmp_ne_i64_w64_eq :
    rj_arith_v_cmp_ne_i64_w64 = CompareInt.mirrorWave64 .b64 true .notEqual := rfl
theorem rj_arith_v_cmp_ge_i64_w64_eq :
    rj_arith_v_cmp_ge_i64_w64 = CompareInt.mirrorWave64 .b64 true .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_i64_w64_eq :
    rj_arith_v_cmpx_lt_i64_w64 = CompareInt.mirrorWave64 .b64 true .less := rfl
theorem rj_arith_v_cmpx_eq_i64_w64_eq :
    rj_arith_v_cmpx_eq_i64_w64 = CompareInt.mirrorWave64 .b64 true .equal := rfl
theorem rj_arith_v_cmpx_le_i64_w64_eq :
    rj_arith_v_cmpx_le_i64_w64 = CompareInt.mirrorWave64 .b64 true .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_i64_w64_eq :
    rj_arith_v_cmpx_gt_i64_w64 = CompareInt.mirrorWave64 .b64 true .greater := rfl
theorem rj_arith_v_cmpx_ne_i64_w64_eq :
    rj_arith_v_cmpx_ne_i64_w64 = CompareInt.mirrorWave64 .b64 true .notEqual := rfl
theorem rj_arith_v_cmpx_ge_i64_w64_eq :
    rj_arith_v_cmpx_ge_i64_w64 = CompareInt.mirrorWave64 .b64 true .greaterEqual := rfl
theorem rj_arith_v_cmp_lt_u64_w64_eq :
    rj_arith_v_cmp_lt_u64_w64 = CompareInt.mirrorWave64 .b64 false .less := rfl
theorem rj_arith_v_cmp_eq_u64_w64_eq :
    rj_arith_v_cmp_eq_u64_w64 = CompareInt.mirrorWave64 .b64 false .equal := rfl
theorem rj_arith_v_cmp_le_u64_w64_eq :
    rj_arith_v_cmp_le_u64_w64 = CompareInt.mirrorWave64 .b64 false .lessEqual := rfl
theorem rj_arith_v_cmp_gt_u64_w64_eq :
    rj_arith_v_cmp_gt_u64_w64 = CompareInt.mirrorWave64 .b64 false .greater := rfl
theorem rj_arith_v_cmp_ne_u64_w64_eq :
    rj_arith_v_cmp_ne_u64_w64 = CompareInt.mirrorWave64 .b64 false .notEqual := rfl
theorem rj_arith_v_cmp_ge_u64_w64_eq :
    rj_arith_v_cmp_ge_u64_w64 = CompareInt.mirrorWave64 .b64 false .greaterEqual := rfl
theorem rj_arith_v_cmpx_lt_u64_w64_eq :
    rj_arith_v_cmpx_lt_u64_w64 = CompareInt.mirrorWave64 .b64 false .less := rfl
theorem rj_arith_v_cmpx_eq_u64_w64_eq :
    rj_arith_v_cmpx_eq_u64_w64 = CompareInt.mirrorWave64 .b64 false .equal := rfl
theorem rj_arith_v_cmpx_le_u64_w64_eq :
    rj_arith_v_cmpx_le_u64_w64 = CompareInt.mirrorWave64 .b64 false .lessEqual := rfl
theorem rj_arith_v_cmpx_gt_u64_w64_eq :
    rj_arith_v_cmpx_gt_u64_w64 = CompareInt.mirrorWave64 .b64 false .greater := rfl
theorem rj_arith_v_cmpx_ne_u64_w64_eq :
    rj_arith_v_cmpx_ne_u64_w64 = CompareInt.mirrorWave64 .b64 false .notEqual := rfl
theorem rj_arith_v_cmpx_ge_u64_w64_eq :
    rj_arith_v_cmpx_ge_u64_w64 = CompareInt.mirrorWave64 .b64 false .greaterEqual := rfl

namespace CompareInt

/-- The integer-compare registry: the 144 entry points of `integer_compare.cpp`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1276-1572 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_cmp_lt_i16_w32, rj_arith_v_cmp_eq_i16_w32, rj_arith_v_cmp_le_i16_w32,
    rj_arith_v_cmp_gt_i16_w32, rj_arith_v_cmp_ne_i16_w32, rj_arith_v_cmp_ge_i16_w32,
    rj_arith_v_cmpx_lt_i16_w32, rj_arith_v_cmpx_eq_i16_w32, rj_arith_v_cmpx_le_i16_w32,
    rj_arith_v_cmpx_gt_i16_w32, rj_arith_v_cmpx_ne_i16_w32, rj_arith_v_cmpx_ge_i16_w32,
    rj_arith_v_cmp_lt_u16_w32, rj_arith_v_cmp_eq_u16_w32, rj_arith_v_cmp_le_u16_w32,
    rj_arith_v_cmp_gt_u16_w32, rj_arith_v_cmp_ne_u16_w32, rj_arith_v_cmp_ge_u16_w32,
    rj_arith_v_cmpx_lt_u16_w32, rj_arith_v_cmpx_eq_u16_w32, rj_arith_v_cmpx_le_u16_w32,
    rj_arith_v_cmpx_gt_u16_w32, rj_arith_v_cmpx_ne_u16_w32, rj_arith_v_cmpx_ge_u16_w32,
    rj_arith_v_cmp_lt_i32_w32, rj_arith_v_cmp_eq_i32_w32, rj_arith_v_cmp_le_i32_w32,
    rj_arith_v_cmp_gt_i32_w32, rj_arith_v_cmp_ne_i32_w32, rj_arith_v_cmp_ge_i32_w32,
    rj_arith_v_cmpx_lt_i32_w32, rj_arith_v_cmpx_eq_i32_w32, rj_arith_v_cmpx_le_i32_w32,
    rj_arith_v_cmpx_gt_i32_w32, rj_arith_v_cmpx_ne_i32_w32, rj_arith_v_cmpx_ge_i32_w32,
    rj_arith_v_cmp_lt_u32_w32, rj_arith_v_cmp_eq_u32_w32, rj_arith_v_cmp_le_u32_w32,
    rj_arith_v_cmp_gt_u32_w32, rj_arith_v_cmp_ne_u32_w32, rj_arith_v_cmp_ge_u32_w32,
    rj_arith_v_cmpx_lt_u32_w32, rj_arith_v_cmpx_eq_u32_w32, rj_arith_v_cmpx_le_u32_w32,
    rj_arith_v_cmpx_gt_u32_w32, rj_arith_v_cmpx_ne_u32_w32, rj_arith_v_cmpx_ge_u32_w32,
    rj_arith_v_cmp_lt_i64_w32, rj_arith_v_cmp_eq_i64_w32, rj_arith_v_cmp_le_i64_w32,
    rj_arith_v_cmp_gt_i64_w32, rj_arith_v_cmp_ne_i64_w32, rj_arith_v_cmp_ge_i64_w32,
    rj_arith_v_cmpx_lt_i64_w32, rj_arith_v_cmpx_eq_i64_w32, rj_arith_v_cmpx_le_i64_w32,
    rj_arith_v_cmpx_gt_i64_w32, rj_arith_v_cmpx_ne_i64_w32, rj_arith_v_cmpx_ge_i64_w32,
    rj_arith_v_cmp_lt_u64_w32, rj_arith_v_cmp_eq_u64_w32, rj_arith_v_cmp_le_u64_w32,
    rj_arith_v_cmp_gt_u64_w32, rj_arith_v_cmp_ne_u64_w32, rj_arith_v_cmp_ge_u64_w32,
    rj_arith_v_cmpx_lt_u64_w32, rj_arith_v_cmpx_eq_u64_w32, rj_arith_v_cmpx_le_u64_w32,
    rj_arith_v_cmpx_gt_u64_w32, rj_arith_v_cmpx_ne_u64_w32, rj_arith_v_cmpx_ge_u64_w32,
    rj_arith_v_cmp_lt_i16_w64, rj_arith_v_cmp_eq_i16_w64, rj_arith_v_cmp_le_i16_w64,
    rj_arith_v_cmp_gt_i16_w64, rj_arith_v_cmp_ne_i16_w64, rj_arith_v_cmp_ge_i16_w64,
    rj_arith_v_cmpx_lt_i16_w64, rj_arith_v_cmpx_eq_i16_w64, rj_arith_v_cmpx_le_i16_w64,
    rj_arith_v_cmpx_gt_i16_w64, rj_arith_v_cmpx_ne_i16_w64, rj_arith_v_cmpx_ge_i16_w64,
    rj_arith_v_cmp_lt_u16_w64, rj_arith_v_cmp_eq_u16_w64, rj_arith_v_cmp_le_u16_w64,
    rj_arith_v_cmp_gt_u16_w64, rj_arith_v_cmp_ne_u16_w64, rj_arith_v_cmp_ge_u16_w64,
    rj_arith_v_cmpx_lt_u16_w64, rj_arith_v_cmpx_eq_u16_w64, rj_arith_v_cmpx_le_u16_w64,
    rj_arith_v_cmpx_gt_u16_w64, rj_arith_v_cmpx_ne_u16_w64, rj_arith_v_cmpx_ge_u16_w64,
    rj_arith_v_cmp_lt_i32_w64, rj_arith_v_cmp_eq_i32_w64, rj_arith_v_cmp_le_i32_w64,
    rj_arith_v_cmp_gt_i32_w64, rj_arith_v_cmp_ne_i32_w64, rj_arith_v_cmp_ge_i32_w64,
    rj_arith_v_cmpx_lt_i32_w64, rj_arith_v_cmpx_eq_i32_w64, rj_arith_v_cmpx_le_i32_w64,
    rj_arith_v_cmpx_gt_i32_w64, rj_arith_v_cmpx_ne_i32_w64, rj_arith_v_cmpx_ge_i32_w64,
    rj_arith_v_cmp_lt_u32_w64, rj_arith_v_cmp_eq_u32_w64, rj_arith_v_cmp_le_u32_w64,
    rj_arith_v_cmp_gt_u32_w64, rj_arith_v_cmp_ne_u32_w64, rj_arith_v_cmp_ge_u32_w64,
    rj_arith_v_cmpx_lt_u32_w64, rj_arith_v_cmpx_eq_u32_w64, rj_arith_v_cmpx_le_u32_w64,
    rj_arith_v_cmpx_gt_u32_w64, rj_arith_v_cmpx_ne_u32_w64, rj_arith_v_cmpx_ge_u32_w64,
    rj_arith_v_cmp_lt_i64_w64, rj_arith_v_cmp_eq_i64_w64, rj_arith_v_cmp_le_i64_w64,
    rj_arith_v_cmp_gt_i64_w64, rj_arith_v_cmp_ne_i64_w64, rj_arith_v_cmp_ge_i64_w64,
    rj_arith_v_cmpx_lt_i64_w64, rj_arith_v_cmpx_eq_i64_w64, rj_arith_v_cmpx_le_i64_w64,
    rj_arith_v_cmpx_gt_i64_w64, rj_arith_v_cmpx_ne_i64_w64, rj_arith_v_cmpx_ge_i64_w64,
    rj_arith_v_cmp_lt_u64_w64, rj_arith_v_cmp_eq_u64_w64, rj_arith_v_cmp_le_u64_w64,
    rj_arith_v_cmp_gt_u64_w64, rj_arith_v_cmp_ne_u64_w64, rj_arith_v_cmp_ge_u64_w64,
    rj_arith_v_cmpx_lt_u64_w64, rj_arith_v_cmpx_eq_u64_w64, rj_arith_v_cmpx_le_u64_w64,
    rj_arith_v_cmpx_gt_u64_w64, rj_arith_v_cmpx_ne_u64_w64, rj_arith_v_cmpx_ge_u64_w64]

end CompareInt

end RjArith.Api
