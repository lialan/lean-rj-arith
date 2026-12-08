-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Int.Mul
import RjArith.Int.Mad
import RjArith.Int.Mad64
import RjArith.Int.Int64
import RjArith.Int.Carry
import RjArith.Int.Sad
import RjArith.Int.PackedU64

/-!
Entry-point mirrors of the wide integer operations of `rj_arith_integer.h`: multiply
(`integer_mul.cpp`), narrow MAD (`integer_mad.cpp`), 32x32+64 MAD with carry (`mad64.cpp`),
64-bit arithmetic (`integer64.cpp`), carry/borrow (`carry.cpp`), SAD (`sad.cpp`) and packed U64
(`packed_u64.cpp`). Every output is integer data, so every result is exact (no NaN freedom).
-/
namespace RjArith.Api
open RjArith

namespace IntegerWide

/-- The result of an entry point whose only output is the VGPR destination `d` (one or more
exact integer VGPRs).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:91-99 @ e74d2436 -/
def outD {n k : Nat} (d : Vector (Vgpr n) k) : MirrorOut := ⟨n, [.vgprs (.exact "d" .int d)]⟩

/-- `d` (a VGPR pair) and the scalar `carry` mask, in C parameter order; upstream writes the mask
after D0 and D1.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:67-76 @ e74d2436 -/
def outDCarry {n k w : Nat} (r : Vector (Vgpr n) k × BitVec w) : MirrorOut :=
  ⟨n, [.vgprs (.exact "d" .int r.1), Output.mask "carry" r.2]⟩

/-- `d` (one VGPR) and the scalar `carry` mask; upstream writes the mask after VGPR D.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:97-107 @ e74d2436 -/
def outDCarry1 {n w : Nat} (r : Vgpr n × BitVec w) : MirrorOut := outDCarry (#v[r.1], r.2)

/-- The common body of the Wave32 `V_MAD_CO_*` entry points: resolve Compatibility to strict,
validate the semantics, reject `instruction_flags` bits 32..63, then `run<Signed>` with the low
32 bits; returns `d` and the carry mask.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:120-146 @ e74d2436 -/
def madCo32 (signed : Bool) (f : Frame) : Except RjError (Vector (Vgpr 32) 2 × BitVec 32) := do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.mad64 signed flags (inst.setWidth 32) (← f.exec 32) (← f.vgprs "d" 32 2) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.vgprs "c" 32 2)

/-- The common body of the Wave64 `V_MAD_CO_*` entry points (`run_wave64<Signed>`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:174-200 @ e74d2436 -/
def madCo64 (signed : Bool) (f : Frame) : Except RjError (Vector (Vgpr 64) 2 × BitVec 64) := do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.mad64Wave64 signed flags (inst.setWidth 32) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgprs "c" 64 2)

/-- Resolving Compatibility to strict twice is resolving it once (proved without `bv_decide`, so
the forwarding `_eq` theorems carry no native-code trust). -/
theorem resolveCompatibility_strict_idem (x : BitVec 64) :
    resolveCompatibility (resolveCompatibility x semStrict) semStrict =
      resolveCompatibility x semStrict := by
  have hs : (x &&& ~~~semanticsMask ||| semStrict) &&& semanticsMask = semStrict := by
    rw [BitVec.and_or_distrib_right, BitVec.and_assoc, BitVec.not_and_self,
      show (0 : BitVec 64) = 0#64 from rfl, BitVec.and_zero, BitVec.zero_or]
    rfl
  unfold resolveCompatibility
  by_cases h : (x &&& semanticsMask == semCompatibility) = true
  · have h2 : ((x &&& ~~~semanticsMask ||| semStrict) &&& semanticsMask == semCompatibility) =
        false := by
      rw [hs]
      rfl
    rw [ite_eq_left h, ite_eq_right (by simp [h2])]
  · rw [ite_eq_right h, ite_eq_right h]

/-- The strict entry prologue accepts its own result unchanged, so a forwarding entry point that
runs it before calling another entry point (`V_MAD_U64_U32` calling `V_MAD_CO_U64_U32`) behaves
as the callee. -/
theorem resolveAndValidate_ok_idem {x y : BitVec 64} (h : resolveAndValidate x semStrict = .ok y) :
    resolveAndValidate y semStrict = .ok y := by
  simp only [resolveAndValidate] at h ⊢
  cases hv : validateSemantics (resolveCompatibility x semStrict) with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
    simp [hv, bind, Except.bind, pure, Except.pure] at h
    subst h
    rw [resolveCompatibility_strict_idem, hv]
    rfl

end IntegerWide

/-- `V_MUL_LO_U32`, Wave32: the low word of the unsigned 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:122-133 @ e74d2436 -/
def rj_arith_v_mul_lo_u32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMul 32 false false flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_LO_U32`, Wave64: the low word of the unsigned 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:215-226 @ e74d2436 -/
def rj_arith_v_mul_lo_u32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMulWave64 32 false false flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_HI_U32`, Wave32: the high word of the unsigned 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:137-148 @ e74d2436 -/
def rj_arith_v_mul_hi_u32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMul 32 false true flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_HI_U32`, Wave64: the high word of the unsigned 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:230-241 @ e74d2436 -/
def rj_arith_v_mul_hi_u32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMulWave64 32 false true flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_HI_I32`, Wave32: the high word of the signed 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:152-163 @ e74d2436 -/
def rj_arith_v_mul_hi_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMul 32 true true flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_HI_I32`, Wave64: the high word of the signed 32x32 product. The entry point rejects
`instruction_flags` bits 32..63 first.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:245-256 @ e74d2436 -/
def rj_arith_v_mul_hi_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  if inst >>> 32 != 0 then throw .invalidFlags
  Int.integerMulWave64 32 true true flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_I32_I24`, Wave32: the low word of the signed 24x24 product (CLAMP saturates). DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:167-175 @ e74d2436 -/
def rj_arith_v_mul_i32_i24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMul 24 true false flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_I32_I24`, Wave64: the low word of the signed 24x24 product (CLAMP saturates). DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:260-268 @ e74d2436 -/
def rj_arith_v_mul_i32_i24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMulWave64 24 true false flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_HI_I32_I24`, Wave32: the high word of the signed 24x24 product. DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:179-187 @ e74d2436 -/
def rj_arith_v_mul_hi_i32_i24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMul 24 true true flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_HI_I32_I24`, Wave64: the high word of the signed 24x24 product. DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:272-280 @ e74d2436 -/
def rj_arith_v_mul_hi_i32_i24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMulWave64 24 true true flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_U32_U24`, Wave32: the low word of the unsigned 24x24 product (CLAMP saturates). DPP
routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:191-199 @ e74d2436 -/
def rj_arith_v_mul_u32_u24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMul 24 false false flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_U32_U24`, Wave64: the low word of the unsigned 24x24 product (CLAMP saturates). DPP
routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:284-292 @ e74d2436 -/
def rj_arith_v_mul_u32_u24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMulWave64 24 false false flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MUL_HI_U32_U24`, Wave32: the high word of the unsigned 24x24 product. DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:203-211 @ e74d2436 -/
def rj_arith_v_mul_hi_u32_u24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMul 24 false true flags inst (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32)

/-- `V_MUL_HI_U32_U24`, Wave64: the high word of the unsigned 24x24 product. DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mul.cpp:296-304 @ e74d2436 -/
def rj_arith_v_mul_hi_u32_u24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  let inst ← f.instructionFlags
  Int.integerMulWave64 24 false true flags inst (← f.exec 64) (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64)

/-- `V_MAD_U32_U16`, Wave32: `unsigned 16x16 product + C` into 32 bits, CLAMP saturates; DPP routes
A. HIGH_A/HIGH_B select the factor halves.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:111-119 @ e74d2436 -/
def rj_arith_v_mad_u32_u16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMad 16 false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_MAD_U32_U16`, Wave64: `unsigned 16x16 product + C` into 32 bits, CLAMP saturates; DPP routes
A. HIGH_A/HIGH_B select the factor halves.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:159-167 @ e74d2436 -/
def rj_arith_v_mad_u32_u16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMadWave64 16 false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_MAD_I32_I16`, Wave32: `signed 16x16 product + C` into 32 bits, CLAMP saturates; DPP routes A.
HIGH_A/HIGH_B select the factor halves.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:123-131 @ e74d2436 -/
def rj_arith_v_mad_i32_i16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMad 16 true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_MAD_I32_I16`, Wave64: `signed 16x16 product + C` into 32 bits, CLAMP saturates; DPP routes A.
HIGH_A/HIGH_B select the factor halves.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:171-179 @ e74d2436 -/
def rj_arith_v_mad_i32_i16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMadWave64 16 true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_MAD_U32_U24`, Wave32: `unsigned 24x24 product + C` into 32 bits, CLAMP saturates; DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:135-143 @ e74d2436 -/
def rj_arith_v_mad_u32_u24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMad 24 false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_MAD_U32_U24`, Wave64: `unsigned 24x24 product + C` into 32 bits, CLAMP saturates; DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:183-191 @ e74d2436 -/
def rj_arith_v_mad_u32_u24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMadWave64 24 false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_MAD_I32_I24`, Wave32: `signed 24x24 product + C` into 32 bits, CLAMP saturates; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:147-155 @ e74d2436 -/
def rj_arith_v_mad_i32_i24_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMad 24 true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_MAD_I32_I24`, Wave64: `signed 24x24 product + C` into 32 bits, CLAMP saturates; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:195-203 @ e74d2436 -/
def rj_arith_v_mad_i32_i24_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integerMadWave64 24 true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_MAD_CO_U64_U32`, Wave32: `unsigned 32x32 product + C` in a VGPR pair, with the carry mask
(bit 64 of the full sum); CLAMP saturates. `instruction_flags` bits 32..63 fail.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:120-131 @ e74d2436 -/
def rj_arith_v_mad_co_u64_u32_w32 : Mirror := fun f =>
  IntegerWide.outDCarry <$> IntegerWide.madCo32 false f

/-- `V_MAD_CO_U64_U32`, Wave64: `unsigned 32x32 product + C` in a VGPR pair, with the carry mask
(bit 64 of the full sum); CLAMP saturates. `instruction_flags` bits 32..63 fail.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:174-185 @ e74d2436 -/
def rj_arith_v_mad_co_u64_u32_w64 : Mirror := fun f =>
  IntegerWide.outDCarry <$> IntegerWide.madCo64 false f

/-- `V_MAD_CO_I64_I32`, Wave32: `signed 32x32 product + C` in a VGPR pair, with the carry mask (bit
64 of the full sum); CLAMP saturates. `instruction_flags` bits 32..63 fail.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:135-146 @ e74d2436 -/
def rj_arith_v_mad_co_i64_i32_w32 : Mirror := fun f =>
  IntegerWide.outDCarry <$> IntegerWide.madCo32 true f

/-- `V_MAD_CO_I64_I32`, Wave64: `signed 32x32 product + C` in a VGPR pair, with the carry mask (bit
64 of the full sum); CLAMP saturates. `instruction_flags` bits 32..63 fail.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:189-200 @ e74d2436 -/
def rj_arith_v_mad_co_i64_i32_w64 : Mirror := fun f =>
  IntegerWide.outDCarry <$> IntegerWide.madCo64 true f

/-- `V_MAD_U64_U32`, Wave32: the RDNA3 spelling of `V_MAD_CO_U64_U32`: resolve Compatibility,
validate the semantics, then call it.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:150-158 @ e74d2436 -/
def rj_arith_v_mad_u64_u32_w32 : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  rj_arith_v_mad_co_u64_u32_w32 { f with flags }

/-- `V_MAD_U64_U32`, Wave64: the RDNA3 spelling of `V_MAD_CO_U64_U32`: resolve Compatibility,
validate the semantics, then call it.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:204-212 @ e74d2436 -/
def rj_arith_v_mad_u64_u32_w64 : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  rj_arith_v_mad_co_u64_u32_w64 { f with flags }

/-- `V_MAD_I64_I32`, Wave32: the RDNA3 spelling of `V_MAD_CO_I64_I32`: resolve Compatibility,
validate the semantics, then call it.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:162-170 @ e74d2436 -/
def rj_arith_v_mad_i64_i32_w32 : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  rj_arith_v_mad_co_i64_i32_w32 { f with flags }

/-- `V_MAD_I64_I32`, Wave64: the RDNA3 spelling of `V_MAD_CO_I64_I32`: resolve Compatibility,
validate the semantics, then call it.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:216-224 @ e74d2436 -/
def rj_arith_v_mad_i64_i32_w64 : Mirror := fun f => do
  let flags ← resolveAndValidate f.flags semStrict
  rj_arith_v_mad_co_i64_i32_w64 { f with flags }

/-- `V_MAD_NC_U64_U32`, Wave32: `V_MAD_CO_U64_U32` with its carry mask discarded; the only output is
`d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:228-233 @ e74d2436 -/
def rj_arith_v_mad_nc_u64_u32_w32 : Mirror := fun f =>
  (IntegerWide.outD ·.1) <$> IntegerWide.madCo32 false f

/-- `V_MAD_NC_U64_U32`, Wave64: `V_MAD_CO_U64_U32` with its carry mask discarded; the only output is
`d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:246-251 @ e74d2436 -/
def rj_arith_v_mad_nc_u64_u32_w64 : Mirror := fun f =>
  (IntegerWide.outD ·.1) <$> IntegerWide.madCo64 false f

/-- `V_MAD_NC_I64_I32`, Wave32: `V_MAD_CO_I64_I32` with its carry mask discarded; the only output is
`d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:237-242 @ e74d2436 -/
def rj_arith_v_mad_nc_i64_i32_w32 : Mirror := fun f =>
  (IntegerWide.outD ·.1) <$> IntegerWide.madCo32 true f

/-- `V_MAD_NC_I64_I32`, Wave64: `V_MAD_CO_I64_I32` with its carry mask discarded; the only output is
`d`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/mad64.cpp:255-260 @ e74d2436 -/
def rj_arith_v_mad_nc_i64_i32_w64 : Mirror := fun f =>
  (IntegerWide.outD ·.1) <$> IntegerWide.madCo64 true f

/-- `V_ADD_NC_U64`, Wave32: A, B and D are VGPR pairs; the wrapping 64-bit sum, CLAMP saturates to
`UINT64_MAX`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:113-121 @ e74d2436 -/
def rj_arith_v_add_nc_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .add flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_ADD_NC_U64`, Wave64: A, B and D are VGPR pairs; the wrapping 64-bit sum, CLAMP saturates to
`UINT64_MAX`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:124-132 @ e74d2436 -/
def rj_arith_v_add_nc_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .add flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_SUB_NC_U64`, Wave32: A, B and D are VGPR pairs; the wrapping 64-bit difference, CLAMP
saturates to 0.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:135-143 @ e74d2436 -/
def rj_arith_v_sub_nc_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .sub flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_SUB_NC_U64`, Wave64: A, B and D are VGPR pairs; the wrapping 64-bit difference, CLAMP
saturates to 0.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:146-154 @ e74d2436 -/
def rj_arith_v_sub_nc_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .sub flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_MUL_U64`, Wave32: A, B and D are VGPR pairs; the low 64 bits of the product, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:157-164 @ e74d2436 -/
def rj_arith_v_mul_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .mul flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_MUL_U64`, Wave64: A, B and D are VGPR pairs; the low 64 bits of the product, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:167-174 @ e74d2436 -/
def rj_arith_v_mul_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .mul flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_MIN_U64`, Wave32: A, B and D are VGPR pairs; the unsigned minimum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:177-184 @ e74d2436 -/
def rj_arith_v_min_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .minU flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_MIN_U64`, Wave64: A, B and D are VGPR pairs; the unsigned minimum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:187-194 @ e74d2436 -/
def rj_arith_v_min_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .minU flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_MAX_U64`, Wave32: A, B and D are VGPR pairs; the unsigned maximum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:197-204 @ e74d2436 -/
def rj_arith_v_max_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .maxU flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_MAX_U64`, Wave64: A, B and D are VGPR pairs; the unsigned maximum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:207-214 @ e74d2436 -/
def rj_arith_v_max_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .maxU flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_MIN_I64`, Wave32: A, B and D are VGPR pairs; the signed minimum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:217-224 @ e74d2436 -/
def rj_arith_v_min_i64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .minI flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_MIN_I64`, Wave64: A, B and D are VGPR pairs; the signed minimum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:227-234 @ e74d2436 -/
def rj_arith_v_min_i64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .minI flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_MAX_I64`, Wave32: A, B and D are VGPR pairs; the signed maximum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:237-244 @ e74d2436 -/
def rj_arith_v_max_i64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .maxI flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
      (← f.vgprs "a" 32 2)
    (← f.vgprs "b" 32 2) #v[]

/-- `V_MAX_I64`, Wave64: A, B and D are VGPR pairs; the signed maximum, CLAMP ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:247-254 @ e74d2436 -/
def rj_arith_v_max_i64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .maxI flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
      (← f.vgprs "a" 64 2)
    (← f.vgprs "b" 64 2) #v[]

/-- `V_LSHL_ADD_U64`, Wave32: `(A << B[2:0]) + C` on VGPR pairs (counts 5..7 shift by zero), CLAMP
ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:257-265 @ e74d2436 -/
def rj_arith_v_lshl_add_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64 .shiftAdd flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
    (← f.vgprs "a" 32 2) (← f.vgprs "b" 32 1) (← f.vgprs "c" 32 2)

/-- `V_LSHL_ADD_U64`, Wave64: `(A << B[2:0]) + C` on VGPR pairs (counts 5..7 shift by zero), CLAMP
ignored.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:268-276 @ e74d2436 -/
def rj_arith_v_lshl_add_u64_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.integer64Wave64 .shiftAdd flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgprs "a" 64 2) (← f.vgprs "b" 64 1) (← f.vgprs "c" 64 2)

/-- `V_ADD_CO_U32`, Wave32: `A + B`, carry out; CLAMP saturates; the carry mask is written after `d`
and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:131-140 @ e74d2436 -/
def rj_arith_v_add_co_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .add false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) 0

/-- `V_ADD_CO_U32`, Wave64: `A + B`, carry out; CLAMP saturates; the carry mask is written after `d`
and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:209-218 @ e74d2436 -/
def rj_arith_v_add_co_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .add false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) 0

/-- `V_SUB_CO_U32`, Wave32: `A - B`, borrow out; CLAMP saturates; the carry mask is written after
`d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:144-153 @ e74d2436 -/
def rj_arith_v_sub_co_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .sub false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) 0

/-- `V_SUB_CO_U32`, Wave64: `A - B`, borrow out; CLAMP saturates; the carry mask is written after
`d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:222-231 @ e74d2436 -/
def rj_arith_v_sub_co_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .sub false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) 0

/-- `V_SUBREV_CO_U32`, Wave32: `B - A`, borrow out; DPP routes B; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:157-166 @ e74d2436 -/
def rj_arith_v_subrev_co_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .subrev false flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) 0

/-- `V_SUBREV_CO_U32`, Wave64: `B - A`, borrow out; DPP routes B; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:235-244 @ e74d2436 -/
def rj_arith_v_subrev_co_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .subrev false flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) 0

/-- `V_ADD_CO_CI_U32`, Wave32: `A + B + carry-in`, carry out; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:170-179 @ e74d2436 -/
def rj_arith_v_add_co_ci_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .add true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.word "input_carry" 32)

/-- `V_ADD_CO_CI_U32`, Wave64: `A + B + carry-in`, carry out; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:248-257 @ e74d2436 -/
def rj_arith_v_add_co_ci_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .add true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.word "input_carry" 64)

/-- `V_SUB_CO_CI_U32`, Wave32: `A - B - borrow-in`, borrow out; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:183-192 @ e74d2436 -/
def rj_arith_v_sub_co_ci_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .sub true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.word "input_carry" 32)

/-- `V_SUB_CO_CI_U32`, Wave64: `A - B - borrow-in`, borrow out; CLAMP saturates; the carry mask is
written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:261-270 @ e74d2436 -/
def rj_arith_v_sub_co_ci_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .sub true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.word "input_carry" 64)

/-- `V_SUBREV_CO_CI_U32`, Wave32: `B - A - borrow-in`, borrow out; DPP routes B; CLAMP saturates;
the carry mask is written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:196-205 @ e74d2436 -/
def rj_arith_v_subrev_co_ci_u32_w32 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carry .subrev true flags (← f.instructionFlags) (← f.exec 32) (← f.vgpr "d" 32)
      (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.word "input_carry" 32)

/-- `V_SUBREV_CO_CI_U32`, Wave64: `B - A - borrow-in`, borrow out; DPP routes B; CLAMP saturates;
the carry mask is written after `d` and is 0 for an empty EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/integer/carry.cpp:274-283 @ e74d2436 -/
def rj_arith_v_subrev_co_ci_u32_w64 : Mirror := fun f => IntegerWide.outDCarry1 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.carryWave64 .subrev true flags (← f.instructionFlags) (← f.exec 64) (← f.vgpr "d" 64)
      (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.word "input_carry" 64)

/-- `V_SAD_U8`, Wave32: byte SAD of A and B plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:155-163 @ e74d2436 -/
def rj_arith_v_sad_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .u8 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 1)
    (← f.vgprs "a" 32 1) (← f.vgpr "b" 32) (← f.vgprs "c" 32 1)

/-- `V_SAD_U8`, Wave64: byte SAD of A and B plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:251-259 @ e74d2436 -/
def rj_arith_v_sad_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .u8 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 1)
    (← f.vgprs "a" 64 1) (← f.vgpr "b" 64) (← f.vgprs "c" 64 1)

/-- `V_SAD_HI_U8`, Wave32: byte SAD of A and B shifted left by 16, plus C; DPP routes A; CLAMP
saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:167-175 @ e74d2436 -/
def rj_arith_v_sad_hi_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .highU8 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 1)
    (← f.vgprs "a" 32 1) (← f.vgpr "b" 32) (← f.vgprs "c" 32 1)

/-- `V_SAD_HI_U8`, Wave64: byte SAD of A and B shifted left by 16, plus C; DPP routes A; CLAMP
saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:263-271 @ e74d2436 -/
def rj_arith_v_sad_hi_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .highU8 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 1)
    (← f.vgprs "a" 64 1) (← f.vgpr "b" 64) (← f.vgprs "c" 64 1)

/-- `V_SAD_U16`, Wave32: halfword SAD of A and B plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:179-187 @ e74d2436 -/
def rj_arith_v_sad_u16_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .u16 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 1)
    (← f.vgprs "a" 32 1) (← f.vgpr "b" 32) (← f.vgprs "c" 32 1)

/-- `V_SAD_U16`, Wave64: halfword SAD of A and B plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:275-283 @ e74d2436 -/
def rj_arith_v_sad_u16_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .u16 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 1)
    (← f.vgprs "a" 64 1) (← f.vgpr "b" 64) (← f.vgprs "c" 64 1)

/-- `V_SAD_U32`, Wave32: `|A - B| + C`; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:191-199 @ e74d2436 -/
def rj_arith_v_sad_u32_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .u32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 1)
    (← f.vgprs "a" 32 1) (← f.vgpr "b" 32) (← f.vgprs "c" 32 1)

/-- `V_SAD_U32`, Wave64: `|A - B| + C`; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:287-295 @ e74d2436 -/
def rj_arith_v_sad_u32_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .u32 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 1)
    (← f.vgprs "a" 64 1) (← f.vgpr "b" 64) (← f.vgprs "c" 64 1)

/-- `V_MSAD_U8`, Wave32: byte SAD skipping zero B bytes, plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:203-211 @ e74d2436 -/
def rj_arith_v_msad_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .maskedU8 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 1)
    (← f.vgprs "a" 32 1) (← f.vgpr "b" 32) (← f.vgprs "c" 32 1)

/-- `V_MSAD_U8`, Wave64: byte SAD skipping zero B bytes, plus C; DPP routes A; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:299-307 @ e74d2436 -/
def rj_arith_v_msad_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .maskedU8 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 1)
    (← f.vgprs "a" 64 1) (← f.vgpr "b" 64) (← f.vgprs "c" 64 1)

/-- `V_QSAD_PK_U16_U8`, Wave32: four overlapping byte-window SADs of the A pair against B, packed
16-bit accumulations in the C/D pairs; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:215-223 @ e74d2436 -/
def rj_arith_v_qsad_pk_u16_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .quadU16 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
    (← f.vgprs "a" 32 2) (← f.vgpr "b" 32) (← f.vgprs "c" 32 2)

/-- `V_QSAD_PK_U16_U8`, Wave64: four overlapping byte-window SADs of the A pair against B, packed
16-bit accumulations in the C/D pairs; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:311-319 @ e74d2436 -/
def rj_arith_v_qsad_pk_u16_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .quadU16 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgprs "a" 64 2) (← f.vgpr "b" 64) (← f.vgprs "c" 64 2)

/-- `V_MQSAD_PK_U16_U8`, Wave32: masked quad SAD (zero B bytes skipped), packed 16-bit accumulations
in the C/D pairs; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:227-235 @ e74d2436 -/
def rj_arith_v_mqsad_pk_u16_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .maskedQuadU16 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 2)
    (← f.vgprs "a" 32 2) (← f.vgpr "b" 32) (← f.vgprs "c" 32 2)

/-- `V_MQSAD_PK_U16_U8`, Wave64: masked quad SAD (zero B bytes skipped), packed 16-bit accumulations
in the C/D pairs; CLAMP saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:323-331 @ e74d2436 -/
def rj_arith_v_mqsad_pk_u16_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .maskedQuadU16 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 2)
    (← f.vgprs "a" 64 2) (← f.vgpr "b" 64) (← f.vgprs "c" 64 2)

/-- `V_MQSAD_U32_U8`, Wave32: masked quad SAD, 32-bit accumulations in four C/D VGPRs; CLAMP
saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:239-247 @ e74d2436 -/
def rj_arith_v_mqsad_u32_u8_w32 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sad .maskedQuadU32 flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 4)
    (← f.vgprs "a" 32 2) (← f.vgpr "b" 32) (← f.vgprs "c" 32 4)

/-- `V_MQSAD_U32_U8`, Wave64: masked quad SAD, 32-bit accumulations in four C/D VGPRs; CLAMP
saturates.
Upstream: emulation/rocjitsu/lib/arith/src/integer/sad.cpp:335-343 @ e74d2436 -/
def rj_arith_v_mqsad_u32_u8_w64 : Mirror := fun f => IntegerWide.outD <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.sadWave64 .maskedQuadU32 flags (← f.instructionFlags) (← f.exec 64) (← f.vgprs "d" 64 4)
    (← f.vgprs "a" 64 2) (← f.vgpr "b" 64) (← f.vgprs "c" 64 4)

/-- `V_PK_ADD_NC_U64`, Wave32 (gfx1251): two U64 sums per lane with per-element NEG_A/NEG_B and
CLAMP. `evaluate<Op>` resolves Compatibility itself and has no separate semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:44-48 @ e74d2436 -/
def rj_arith_v_pk_add_nc_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  Int.packedU64 .add f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 4)
    (← f.vgprs "a" 32 4) (← f.vgprs "b" 32 4) #v[]

/-- `V_PK_SUB_NC_U64`, Wave32 (gfx1251): two U64 differences per lane with per-element NEG_A/NEG_B
and CLAMP. `evaluate<Op>` resolves Compatibility itself and has no separate semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:50-54 @ e74d2436 -/
def rj_arith_v_pk_sub_nc_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  Int.packedU64 .sub f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 4)
    (← f.vgprs "a" 32 4) (← f.vgprs "b" 32 4) #v[]

/-- `V_PK_LSHL_ADD_U64`, Wave32 (gfx1251): two `(A << B) + C` per lane, one U32 count per element;
no controls. `evaluate<Op>` resolves Compatibility itself and has no separate semantics check. The
header restricts active counts to [0,4]. For counts of 64 and above upstream CPU level 0 returns
`(A << (count & 63)) + C` while the AVX2/AVX-512 levels return `C`; the mirror follows level 0, the
reference. Counts above 4 are outside the contract.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:31-36 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:56-60 @ e74d2436 -/
def rj_arith_v_pk_lshl_add_u64_w32 : Mirror := fun f => IntegerWide.outD <$> do
  Int.packedU64 .shiftAdd f.flags (← f.instructionFlags) (← f.exec 32) (← f.vgprs "d" 32 4)
    (← f.vgprs "a" 32 4) (← f.vgprs "b" 32 2) (← f.vgprs "c" 32 4)

/-! On complete frames each mirror is its entry prologue followed by the typed kernel; the
RDNA3 spellings `V_MAD_U64_U32` and `V_MAD_I64_I32` equal the `V_MAD_CO_*` entry points they
call, on every frame. -/

theorem rj_arith_v_mul_lo_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_mul_lo_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMul 32 false false flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_lo_u32_w32] <;> rfl

theorem rj_arith_v_mul_lo_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_mul_lo_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMulWave64 32 false false flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_lo_u32_w64] <;> rfl

theorem rj_arith_v_mul_hi_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_mul_hi_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMul 32 false true flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_hi_u32_w32] <;> rfl

theorem rj_arith_v_mul_hi_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_mul_hi_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMulWave64 32 false true flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_hi_u32_w64] <;> rfl

theorem rj_arith_v_mul_hi_i32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_mul_hi_i32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMul 32 true true flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_hi_i32_w32] <;> rfl

theorem rj_arith_v_mul_hi_i32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_mul_hi_i32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.integerMulWave64 32 true true flags inst exec d a b
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mul_hi_i32_w64] <;> rfl

theorem rj_arith_v_mul_i32_i24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) :
    rj_arith_v_mul_i32_i24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMul 24 true false flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_i32_i24_w32] <;> rfl

theorem rj_arith_v_mul_i32_i24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) :
    rj_arith_v_mul_i32_i24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMulWave64 24 true false flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_i32_i24_w64] <;> rfl

theorem rj_arith_v_mul_hi_i32_i24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) :
    rj_arith_v_mul_hi_i32_i24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMul 24 true true flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_hi_i32_i24_w32] <;> rfl

theorem rj_arith_v_mul_hi_i32_i24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) :
    rj_arith_v_mul_hi_i32_i24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMulWave64 24 true true flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_hi_i32_i24_w64] <;> rfl

theorem rj_arith_v_mul_u32_u24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) :
    rj_arith_v_mul_u32_u24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMul 24 false false flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_u32_u24_w32] <;> rfl

theorem rj_arith_v_mul_u32_u24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) :
    rj_arith_v_mul_u32_u24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMulWave64 24 false false flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_u32_u24_w64] <;> rfl

theorem rj_arith_v_mul_hi_u32_u24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) :
    rj_arith_v_mul_hi_u32_u24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMul 24 false true flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_hi_u32_u24_w32] <;> rfl

theorem rj_arith_v_mul_hi_u32_u24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) :
    rj_arith_v_mul_hi_u32_u24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMulWave64 24 false true flags inst exec d a b) := by
  frame_simp [rj_arith_v_mul_hi_u32_u24_w64] <;> rfl

theorem rj_arith_v_mad_u32_u16_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_mad_u32_u16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMad 16 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_u32_u16_w32]

theorem rj_arith_v_mad_u32_u16_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_mad_u32_u16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMadWave64 16 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_u32_u16_w64]

theorem rj_arith_v_mad_i32_i16_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_mad_i32_i16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMad 16 true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_i32_i16_w32]

theorem rj_arith_v_mad_i32_i16_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_mad_i32_i16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMadWave64 16 true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_i32_i16_w64]

theorem rj_arith_v_mad_u32_u24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_mad_u32_u24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMad 24 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_u32_u24_w32]

theorem rj_arith_v_mad_u32_u24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_mad_u32_u24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMadWave64 24 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_u32_u24_w64]

theorem rj_arith_v_mad_i32_i24_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) :
    rj_arith_v_mad_i32_i24_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMad 24 true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_i32_i24_w32]

theorem rj_arith_v_mad_i32_i24_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b c : Vgpr 64) :
    rj_arith_v_mad_i32_i24_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integerMadWave64 24 true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mad_i32_i24_w64]

theorem rj_arith_v_mad_co_u64_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d c : Vector (Vgpr 32) 2)
    (a b : Vgpr 32) :
    rj_arith_v_mad_co_u64_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outDCarry <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64 false flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_co_u64_u32_w32, IntegerWide.madCo32] <;> rfl

theorem rj_arith_v_mad_co_u64_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d c : Vector (Vgpr 64) 2)
    (a b : Vgpr 64) :
    rj_arith_v_mad_co_u64_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outDCarry <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64Wave64 false flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_co_u64_u32_w64, IntegerWide.madCo64] <;> rfl

theorem rj_arith_v_mad_co_i64_i32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d c : Vector (Vgpr 32) 2)
    (a b : Vgpr 32) :
    rj_arith_v_mad_co_i64_i32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outDCarry <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64 true flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_co_i64_i32_w32, IntegerWide.madCo32] <;> rfl

theorem rj_arith_v_mad_co_i64_i32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d c : Vector (Vgpr 64) 2)
    (a b : Vgpr 64) :
    rj_arith_v_mad_co_i64_i32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outDCarry <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64Wave64 true flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_co_i64_i32_w64, IntegerWide.madCo64] <;> rfl

theorem rj_arith_v_mad_u64_u32_w32_eq
    (f : Frame) : rj_arith_v_mad_u64_u32_w32 f = rj_arith_v_mad_co_u64_u32_w32 f := by
  simp only [rj_arith_v_mad_u64_u32_w32, rj_arith_v_mad_co_u64_u32_w32, IntegerWide.madCo32]
  cases h : resolveAndValidate f.flags semStrict with
  | error e => rfl
  | ok fl =>
    simp only [bind, Except.bind, IntegerWide.resolveAndValidate_ok_idem h]
    rfl

theorem rj_arith_v_mad_u64_u32_w64_eq
    (f : Frame) : rj_arith_v_mad_u64_u32_w64 f = rj_arith_v_mad_co_u64_u32_w64 f := by
  simp only [rj_arith_v_mad_u64_u32_w64, rj_arith_v_mad_co_u64_u32_w64, IntegerWide.madCo64]
  cases h : resolveAndValidate f.flags semStrict with
  | error e => rfl
  | ok fl =>
    simp only [bind, Except.bind, IntegerWide.resolveAndValidate_ok_idem h]
    rfl

theorem rj_arith_v_mad_i64_i32_w32_eq
    (f : Frame) : rj_arith_v_mad_i64_i32_w32 f = rj_arith_v_mad_co_i64_i32_w32 f := by
  simp only [rj_arith_v_mad_i64_i32_w32, rj_arith_v_mad_co_i64_i32_w32, IntegerWide.madCo32]
  cases h : resolveAndValidate f.flags semStrict with
  | error e => rfl
  | ok fl =>
    simp only [bind, Except.bind, IntegerWide.resolveAndValidate_ok_idem h]
    rfl

theorem rj_arith_v_mad_i64_i32_w64_eq
    (f : Frame) : rj_arith_v_mad_i64_i32_w64 f = rj_arith_v_mad_co_i64_i32_w64 f := by
  simp only [rj_arith_v_mad_i64_i32_w64, rj_arith_v_mad_co_i64_i32_w64, IntegerWide.madCo64]
  cases h : resolveAndValidate f.flags semStrict with
  | error e => rfl
  | ok fl =>
    simp only [bind, Except.bind, IntegerWide.resolveAndValidate_ok_idem h]
    rfl

theorem rj_arith_v_mad_nc_u64_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d c : Vector (Vgpr 32) 2)
    (a b : Vgpr 32) :
    rj_arith_v_mad_nc_u64_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      (IntegerWide.outD ·.1) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64 false flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_nc_u64_u32_w32, IntegerWide.madCo32] <;> rfl

theorem rj_arith_v_mad_nc_u64_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d c : Vector (Vgpr 64) 2)
    (a b : Vgpr 64) :
    rj_arith_v_mad_nc_u64_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      (IntegerWide.outD ·.1) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64Wave64 false flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_nc_u64_u32_w64, IntegerWide.madCo64] <;> rfl

theorem rj_arith_v_mad_nc_i64_i32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d c : Vector (Vgpr 32) 2)
    (a b : Vgpr 32) :
    rj_arith_v_mad_nc_i64_i32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      (IntegerWide.outD ·.1) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64 true flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_nc_i64_i32_w32, IntegerWide.madCo32] <;> rfl

theorem rj_arith_v_mad_nc_i64_i32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d c : Vector (Vgpr 64) 2)
    (a b : Vgpr 64) :
    rj_arith_v_mad_nc_i64_i32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      (IntegerWide.outD ·.1) <$> (resolveAndValidate flags semStrict >>= fun flags =>
        if inst >>> 32 = 0 then Int.mad64Wave64 true flags (inst.setWidth 32) exec d a b c
        else throw .invalidFlags) := by
  frame_simp [rj_arith_v_mad_nc_i64_i32_w64, IntegerWide.madCo64] <;> rfl

theorem rj_arith_v_add_nc_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_add_nc_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .add flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_add_nc_u64_w32]

theorem rj_arith_v_add_nc_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_add_nc_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .add flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_add_nc_u64_w64]

theorem rj_arith_v_sub_nc_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_sub_nc_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .sub flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_sub_nc_u64_w32]

theorem rj_arith_v_sub_nc_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_sub_nc_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .sub flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_sub_nc_u64_w64]

theorem rj_arith_v_mul_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_mul_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .mul flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_mul_u64_w32]

theorem rj_arith_v_mul_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_mul_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .mul flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_mul_u64_w64]

theorem rj_arith_v_min_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_min_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .minU flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_min_u64_w32]

theorem rj_arith_v_min_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_min_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .minU flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_min_u64_w64]

theorem rj_arith_v_max_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_max_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .maxU flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_max_u64_w32]

theorem rj_arith_v_max_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_max_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .maxU flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_max_u64_w64]

theorem rj_arith_v_min_i64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_min_i64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .minI flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_min_i64_w32]

theorem rj_arith_v_min_i64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_min_i64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .minI flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_min_i64_w64]

theorem rj_arith_v_max_i64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) :
    rj_arith_v_max_i64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .maxI flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_max_i64_w32]

theorem rj_arith_v_max_i64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) :
    rj_arith_v_max_i64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .maxI flags inst exec d a b #v[]) := by
  frame_simp [rj_arith_v_max_i64_w64]

theorem rj_arith_v_lshl_add_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a c : Vector (Vgpr 32) 2)
    (b : Vector (Vgpr 32) 1) :
    rj_arith_v_lshl_add_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64 .shiftAdd flags inst exec d a b c) := by
  frame_simp [rj_arith_v_lshl_add_u64_w32]

theorem rj_arith_v_lshl_add_u64_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a c : Vector (Vgpr 64) 2)
    (b : Vector (Vgpr 64) 1) :
    rj_arith_v_lshl_add_u64_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.integer64Wave64 .shiftAdd flags inst exec d a b c) := by
  frame_simp [rj_arith_v_lshl_add_u64_w64]

theorem rj_arith_v_add_co_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_add_co_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .add false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_add_co_u32_w32]

theorem rj_arith_v_add_co_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_add_co_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .add false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_add_co_u32_w64]

theorem rj_arith_v_sub_co_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_sub_co_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .sub false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_sub_co_u32_w32]

theorem rj_arith_v_sub_co_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_sub_co_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .sub false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_sub_co_u32_w64]

theorem rj_arith_v_subrev_co_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) :
    rj_arith_v_subrev_co_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .subrev false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_subrev_co_u32_w32]

theorem rj_arith_v_subrev_co_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64) :
    rj_arith_v_subrev_co_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .subrev false flags inst exec d a b 0) := by
  frame_simp [rj_arith_v_subrev_co_u32_w64]

theorem rj_arith_v_add_co_ci_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32)
    (inputCarry : BitVec 32) :
    rj_arith_v_add_co_ci_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .add true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_add_co_ci_u32_w32]

theorem rj_arith_v_add_co_ci_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64)
    (inputCarry : BitVec 64) :
    rj_arith_v_add_co_ci_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .add true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_add_co_ci_u32_w64]

theorem rj_arith_v_sub_co_ci_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32)
    (inputCarry : BitVec 32) :
    rj_arith_v_sub_co_ci_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .sub true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_sub_co_ci_u32_w32]

theorem rj_arith_v_sub_co_ci_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64)
    (inputCarry : BitVec 64) :
    rj_arith_v_sub_co_ci_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .sub true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_sub_co_ci_u32_w64]

theorem rj_arith_v_subrev_co_ci_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32)
    (inputCarry : BitVec 32) :
    rj_arith_v_subrev_co_ci_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carry .subrev true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_subrev_co_ci_u32_w32]

theorem rj_arith_v_subrev_co_ci_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64)
    (d a b : Vgpr 64)
    (inputCarry : BitVec 64) :
    rj_arith_v_subrev_co_ci_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("input_carry", .ofWord inputCarry)]) =
      IntegerWide.outDCarry1 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.carryWave64 .subrev true flags inst exec d a b inputCarry) := by
  frame_simp [rj_arith_v_subrev_co_ci_u32_w64]

theorem rj_arith_v_sad_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 1) (a : Vector (Vgpr 32) 1) :
    rj_arith_v_sad_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .u8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u8_w32]

theorem rj_arith_v_sad_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 1) (a : Vector (Vgpr 64) 1) :
    rj_arith_v_sad_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .u8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u8_w64]

theorem rj_arith_v_sad_hi_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 1) (a : Vector (Vgpr 32) 1) :
    rj_arith_v_sad_hi_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .highU8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_hi_u8_w32]

theorem rj_arith_v_sad_hi_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 1) (a : Vector (Vgpr 64) 1) :
    rj_arith_v_sad_hi_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .highU8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_hi_u8_w64]

theorem rj_arith_v_sad_u16_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 1) (a : Vector (Vgpr 32) 1) :
    rj_arith_v_sad_u16_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .u16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u16_w32]

theorem rj_arith_v_sad_u16_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 1) (a : Vector (Vgpr 64) 1) :
    rj_arith_v_sad_u16_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .u16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u16_w64]

theorem rj_arith_v_sad_u32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 1) (a : Vector (Vgpr 32) 1) :
    rj_arith_v_sad_u32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .u32 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u32_w32]

theorem rj_arith_v_sad_u32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 1) (a : Vector (Vgpr 64) 1) :
    rj_arith_v_sad_u32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .u32 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_sad_u32_w64]

theorem rj_arith_v_msad_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 1) (a : Vector (Vgpr 32) 1) :
    rj_arith_v_msad_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .maskedU8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_msad_u8_w32]

theorem rj_arith_v_msad_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 1) (a : Vector (Vgpr 64) 1) :
    rj_arith_v_msad_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .maskedU8 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_msad_u8_w64]

theorem rj_arith_v_qsad_pk_u16_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 2) (a : Vector (Vgpr 32) 2) :
    rj_arith_v_qsad_pk_u16_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .quadU16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_qsad_pk_u16_u8_w32]

theorem rj_arith_v_qsad_pk_u16_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 2) (a : Vector (Vgpr 64) 2) :
    rj_arith_v_qsad_pk_u16_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .quadU16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_qsad_pk_u16_u8_w64]

theorem rj_arith_v_mqsad_pk_u16_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 2) (a : Vector (Vgpr 32) 2) :
    rj_arith_v_mqsad_pk_u16_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .maskedQuadU16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mqsad_pk_u16_u8_w32]

theorem rj_arith_v_mqsad_pk_u16_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 2) (a : Vector (Vgpr 64) 2) :
    rj_arith_v_mqsad_pk_u16_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .maskedQuadU16 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mqsad_pk_u16_u8_w64]

theorem rj_arith_v_mqsad_u32_u8_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (b : Vgpr 32)
    (d c : Vector (Vgpr 32) 4) (a : Vector (Vgpr 32) 2) :
    rj_arith_v_mqsad_u32_u8_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sad .maskedQuadU32 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mqsad_u32_u8_w32]

theorem rj_arith_v_mqsad_u32_u8_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (b : Vgpr 64)
    (d c : Vector (Vgpr 64) 4) (a : Vector (Vgpr 64) 2) :
    rj_arith_v_mqsad_u32_u8_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgpr b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.sadWave64 .maskedQuadU32 flags inst exec d a b c) := by
  frame_simp [rj_arith_v_mqsad_u32_u8_w64]

theorem rj_arith_v_pk_add_nc_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 4) :
    rj_arith_v_pk_add_nc_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> Int.packedU64 .add flags inst exec d a b #v[] := by
  frame_simp [rj_arith_v_pk_add_nc_u64_w32]

theorem rj_arith_v_pk_sub_nc_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 4) :
    rj_arith_v_pk_sub_nc_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b)]) =
      IntegerWide.outD <$> Int.packedU64 .sub flags inst exec d a b #v[] := by
  frame_simp [rj_arith_v_pk_sub_nc_u64_w32]

theorem rj_arith_v_pk_lshl_add_u64_w32_eq (flags inst : BitVec 64) (exec : BitVec 32)
    (d a c : Vector (Vgpr 32) 4)
    (b : Vector (Vgpr 32) 2) :
    rj_arith_v_pk_lshl_add_u64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgprs a), ("b", .ofVgprs b), ("c", .ofVgprs c)]) =
      IntegerWide.outD <$> Int.packedU64 .shiftAdd flags inst exec d a b c := by
  frame_simp [rj_arith_v_pk_lshl_add_u64_w32]

namespace IntegerWide

/-- The registry of the wide integer operations: every entry point of `integer_mul.cpp`,
`integer_mad.cpp`, `mad64.cpp`, `integer64.cpp`, `carry.cpp`, `sad.cpp` and `packed_u64.cpp`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:17-130 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_mul_lo_u32_w32, rj_arith_v_mul_lo_u32_w64,
    rj_arith_v_mul_hi_u32_w32, rj_arith_v_mul_hi_u32_w64,
    rj_arith_v_mul_hi_i32_w32, rj_arith_v_mul_hi_i32_w64,
    rj_arith_v_mul_i32_i24_w32, rj_arith_v_mul_i32_i24_w64,
    rj_arith_v_mul_hi_i32_i24_w32, rj_arith_v_mul_hi_i32_i24_w64,
    rj_arith_v_mul_u32_u24_w32, rj_arith_v_mul_u32_u24_w64,
    rj_arith_v_mul_hi_u32_u24_w32, rj_arith_v_mul_hi_u32_u24_w64,
    rj_arith_v_mad_u32_u16_w32, rj_arith_v_mad_u32_u16_w64,
    rj_arith_v_mad_i32_i16_w32, rj_arith_v_mad_i32_i16_w64,
    rj_arith_v_mad_u32_u24_w32, rj_arith_v_mad_u32_u24_w64,
    rj_arith_v_mad_i32_i24_w32, rj_arith_v_mad_i32_i24_w64,
    rj_arith_v_mad_co_u64_u32_w32, rj_arith_v_mad_co_u64_u32_w64,
    rj_arith_v_mad_co_i64_i32_w32, rj_arith_v_mad_co_i64_i32_w64,
    rj_arith_v_mad_u64_u32_w32, rj_arith_v_mad_u64_u32_w64,
    rj_arith_v_mad_i64_i32_w32, rj_arith_v_mad_i64_i32_w64,
    rj_arith_v_mad_nc_u64_u32_w32, rj_arith_v_mad_nc_u64_u32_w64,
    rj_arith_v_mad_nc_i64_i32_w32, rj_arith_v_mad_nc_i64_i32_w64,
    rj_arith_v_add_nc_u64_w32, rj_arith_v_add_nc_u64_w64,
    rj_arith_v_sub_nc_u64_w32, rj_arith_v_sub_nc_u64_w64,
    rj_arith_v_mul_u64_w32, rj_arith_v_mul_u64_w64,
    rj_arith_v_min_u64_w32, rj_arith_v_min_u64_w64,
    rj_arith_v_max_u64_w32, rj_arith_v_max_u64_w64,
    rj_arith_v_min_i64_w32, rj_arith_v_min_i64_w64,
    rj_arith_v_max_i64_w32, rj_arith_v_max_i64_w64,
    rj_arith_v_lshl_add_u64_w32, rj_arith_v_lshl_add_u64_w64,
    rj_arith_v_add_co_u32_w32, rj_arith_v_add_co_u32_w64,
    rj_arith_v_sub_co_u32_w32, rj_arith_v_sub_co_u32_w64,
    rj_arith_v_subrev_co_u32_w32, rj_arith_v_subrev_co_u32_w64,
    rj_arith_v_add_co_ci_u32_w32, rj_arith_v_add_co_ci_u32_w64,
    rj_arith_v_sub_co_ci_u32_w32, rj_arith_v_sub_co_ci_u32_w64,
    rj_arith_v_subrev_co_ci_u32_w32, rj_arith_v_subrev_co_ci_u32_w64,
    rj_arith_v_sad_u8_w32, rj_arith_v_sad_u8_w64,
    rj_arith_v_sad_hi_u8_w32, rj_arith_v_sad_hi_u8_w64,
    rj_arith_v_sad_u16_w32, rj_arith_v_sad_u16_w64,
    rj_arith_v_sad_u32_w32, rj_arith_v_sad_u32_w64,
    rj_arith_v_msad_u8_w32, rj_arith_v_msad_u8_w64,
    rj_arith_v_qsad_pk_u16_u8_w32, rj_arith_v_qsad_pk_u16_u8_w64,
    rj_arith_v_mqsad_pk_u16_u8_w32, rj_arith_v_mqsad_pk_u16_u8_w64,
    rj_arith_v_mqsad_u32_u8_w32, rj_arith_v_mqsad_u32_u8_w64,
    rj_arith_v_pk_add_nc_u64_w32, rj_arith_v_pk_sub_nc_u64_w32,
    rj_arith_v_pk_lshl_add_u64_w32]

end IntegerWide

end RjArith.Api
