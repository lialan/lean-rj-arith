-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Int.Boolean
import RjArith.Int.Shift
import RjArith.Int.BitCount
import RjArith.Int.Bitfield

/-!
Entry-point mirrors of the integer bit operations of `rj_arith_integer.h` (Batch 1 unit "integer
bits"): wordwise boolean operations and PRNG (`src/integer/boolean.cpp`, BITOP3 aside), shifts
(`shift.cpp`), saturating byte packs (`byte_shift.cpp`), bit counts (`bit_count.cpp`) and
bitfields (`bitfield.cpp`). Every entry resolves Compatibility to strict and has no FP output:
every result is exact (`integerBits_results_exact`). Kernels: `RjArith.Int.boolean`,
`RjArith.Int.shift32`/`shift64`, `RjArith.Int.ashrPk`, `RjArith.Int.bitCount`,
`RjArith.Int.bitfield`, `RjArith.Int.permUniform` and their Wave64 forms.
-/
namespace RjArith.Api
open RjArith

namespace IntegerBits

/-- The result of the 64-bit shifts: the two-VGPR integer destination `d` (no NaN freedom).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:267-275 @ e74d2436 -/
def out64 {n : Nat} (v : Vector (Vgpr n) 2) : MirrorOut := .single (.vgprs (.exact "d" .int v))

/-- The result of `V_PERM_B32` uniform: the integer element array `d`, one word per lane (no NaN
freedom).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:964-967 @ e74d2436 -/
def outElems {n : Nat} (v : Vgpr n) : MirrorOut :=
  .single (n := n) (.elems { name := "d", fmt := .int, rep := v.toArray, free := fun _ _ => false })

end IntegerBits

/-- `V_AND_B32`, Wave32: bitwise AND of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:143-153 @ e74d2436 -/
def rj_arith_v_and_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .and false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_OR_B32`, Wave32: bitwise OR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:155-164 @ e74d2436 -/
def rj_arith_v_or_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .or false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_XOR_B32`, Wave32: bitwise XOR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:166-176 @ e74d2436 -/
def rj_arith_v_xor_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .xor false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_NOT_B32`, Wave32: bitwise NOT of A; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:178-188 @ e74d2436 -/
def rj_arith_v_not_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .not false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_AND_B16`, Wave32: bitwise AND of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:190-199 @ e74d2436 -/
def rj_arith_v_and_b16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .and true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_OR_B16`, Wave32: bitwise OR of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:201-210 @ e74d2436 -/
def rj_arith_v_or_b16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .or true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_XOR_B16`, Wave32: bitwise XOR of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:212-221 @ e74d2436 -/
def rj_arith_v_xor_b16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .xor true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_NOT_B16`, Wave32: bitwise NOT of the HIGH_A-selected half of A, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:223-233 @ e74d2436 -/
def rj_arith_v_not_b16_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .not true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_XNOR_B32`, Wave32: bitwise XNOR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:235-246 @ e74d2436 -/
def rj_arith_v_xnor_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .xnor false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_AND_B32`, Wave64: bitwise AND of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:248-258 @ e74d2436 -/
def rj_arith_v_and_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .and false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_OR_B32`, Wave64: bitwise OR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:260-270 @ e74d2436 -/
def rj_arith_v_or_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .or false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_XOR_B32`, Wave64: bitwise XOR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:272-282 @ e74d2436 -/
def rj_arith_v_xor_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .xor false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_NOT_B32`, Wave64: bitwise NOT of A; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:284-294 @ e74d2436 -/
def rj_arith_v_not_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .not false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_AND_B16`, Wave64: bitwise AND of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:296-306 @ e74d2436 -/
def rj_arith_v_and_b16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .and true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_OR_B16`, Wave64: bitwise OR of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:308-318 @ e74d2436 -/
def rj_arith_v_or_b16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .or true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_XOR_B16`, Wave64: bitwise XOR of the HIGH_A/HIGH_B-selected halves of A and B, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:320-330 @ e74d2436 -/
def rj_arith_v_xor_b16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .xor true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_NOT_B16`, Wave64: bitwise NOT of the HIGH_A-selected half of A, written to the
HIGH_D-selected half of `d` (the other half is kept); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:332-342 @ e74d2436 -/
def rj_arith_v_not_b16_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .not true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_XNOR_B32`, Wave64: bitwise XNOR of A and B; CLAMP ignored, DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:344-355 @ e74d2436 -/
def rj_arith_v_xnor_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .xnor false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_PRNG_B32`, Wave32: one step of the inherited stochastic-rounding LFSR (`(a << 1) ^ ((0 - (a
>> 31)) & 0xc5)`); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:357-366 @ e74d2436 -/
def rj_arith_v_prng_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.boolean .prng false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_PRNG_B32`, Wave64: one step of the inherited stochastic-rounding LFSR (`(a << 1) ^ ((0 - (a
>> 31)) & 0xc5)`); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:368-377 @ e74d2436 -/
def rj_arith_v_prng_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.booleanWave64 .prng false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_LSHLREV_B32`, Wave32: shift the value B by the count `A & 31`; DPP routes the count A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:131-141 @ e74d2436 -/
def rj_arith_v_lshlrev_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32 .left flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_LSHRREV_B32`, Wave32: shift the value B by the count `A & 31`; DPP routes the count A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:143-153 @ e74d2436 -/
def rj_arith_v_lshrrev_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32 .logicalRight flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_ASHRREV_I32`, Wave32: shift the value B by the count `A & 31`; DPP routes the count A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:155-165 @ e74d2436 -/
def rj_arith_v_ashrrev_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32 .arithmeticRight flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_LSHLREV_B64`, Wave32: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:167-180 @ e74d2436 -/
def rj_arith_v_lshlrev_b64_w32 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64 .left flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "d" 32 2) (← f.vgpr "a" 32) (← f.vgprs "b" 32 2)

/-- `V_LSHRREV_B64`, Wave32: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:182-195 @ e74d2436 -/
def rj_arith_v_lshrrev_b64_w32 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64 .logicalRight flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "d" 32 2) (← f.vgpr "a" 32) (← f.vgprs "b" 32 2)

/-- `V_ASHRREV_I64`, Wave32: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:197-210 @ e74d2436 -/
def rj_arith_v_ashrrev_i64_w32 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64 .arithmeticRight flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "d" 32 2) (← f.vgpr "a" 32) (← f.vgprs "b" 32 2)

/-- `V_LSHLREV_B32`, Wave64: shift the value B by the count `A & 31`; DPP routes the count A. The
controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:212-222 @ e74d2436 -/
def rj_arith_v_lshlrev_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32Wave64 .left flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_LSHRREV_B32`, Wave64: shift the value B by the count `A & 31`; DPP routes the count A. The
controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:224-234 @ e74d2436 -/
def rj_arith_v_lshrrev_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32Wave64 .logicalRight flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_ASHRREV_I32`, Wave64: shift the value B by the count `A & 31`; DPP routes the count A. The
controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:236-246 @ e74d2436 -/
def rj_arith_v_ashrrev_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift32Wave64 .arithmeticRight flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_LSHLREV_B64`, Wave64: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`. The controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:248-261 @ e74d2436 -/
def rj_arith_v_lshlrev_b64_w64 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64Wave64 .left flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgprs "d" 64 2) (← f.vgpr "a" 64) (← f.vgprs "b" 64 2)

/-- `V_LSHRREV_B64`, Wave64: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`. The controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:263-276 @ e74d2436 -/
def rj_arith_v_lshrrev_b64_w64 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64Wave64 .logicalRight flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgprs "d" 64 2) (← f.vgpr "a" 64) (← f.vgprs "b" 64 2)

/-- `V_ASHRREV_I64`, Wave64: shift the two-VGPR value B by the count `A & 63` into the two-VGPR `d`;
any DPP bit is `INVALID_FLAGS`. The controls are the value parameter `mode`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:278-291 @ e74d2436 -/
def rj_arith_v_ashrrev_i64_w64 : Mirror := fun f => IntegerBits.out64 <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.shift64Wave64 .arithmeticRight flags (← f.word "mode" 64) (← f.exec 64)
    (← f.vgprs "d" 64 2) (← f.vgpr "a" 64) (← f.vgprs "b" 64 2)

/-- `V_ASHR_PK_U8_I32`, Wave32: shift A and B arithmetically by `C & 31`, saturate each to [0, 255]
and write the two bytes (A low) to the HIGH_D-selected half of `d`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:101-110 @ e74d2436 -/
def rj_arith_v_ashr_pk_u8_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.ashrPk false flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_ASHR_PK_I8_I32`, Wave32: shift A and B arithmetically by `C & 31`, saturate each to [-128,
127] and write the two bytes (A low) to the HIGH_D-selected half of `d`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:112-121 @ e74d2436 -/
def rj_arith_v_ashr_pk_i8_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.ashrPk true flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_ASHR_PK_U8_I32`, Wave64: shift A and B arithmetically by `C & 31`, saturate each to [0, 255]
and write the two bytes (A low) to the HIGH_D-selected half of `d`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:123-132 @ e74d2436 -/
def rj_arith_v_ashr_pk_u8_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.ashrPkWave64 false flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_ASHR_PK_I8_I32`, Wave64: shift A and B arithmetically by `C & 31`, saturate each to [-128,
127] and write the two bytes (A low) to the HIGH_D-selected half of `d`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:134-143 @ e74d2436 -/
def rj_arith_v_ashr_pk_i8_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.ashrPkWave64 true flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_CLZ_I32_U32`, Wave32: the leading zeros of A (`0xffffffff` for zero); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:132-142 @ e74d2436 -/
def rj_arith_v_clz_i32_u32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .leading flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_CTZ_I32_B32`, Wave32: the trailing zeros of A (`0xffffffff` for zero); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:144-154 @ e74d2436 -/
def rj_arith_v_ctz_i32_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .trailing flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_CLS_I32`, Wave32: the leading zeros of A XOR its sign mask (`0xffffffff` for 0 and -1); DPP
routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:156-166 @ e74d2436 -/
def rj_arith_v_cls_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .sign flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0)

/-- `V_BCNT_U32_B32`, Wave32: the set bits of A plus B; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:168-179 @ e74d2436 -/
def rj_arith_v_bcnt_u32_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .population flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_MBCNT_LO_U32_B32`, Wave32: the set bits of A below the lane index (all of A from lane 32)
plus B; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:181-192 @ e74d2436 -/
def rj_arith_v_mbcnt_lo_u32_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .maskedLow flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_MBCNT_HI_U32_B32`, Wave32: the set bits of A below lane index - 32 (none below lane 32) plus
B; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:194-205 @ e74d2436 -/
def rj_arith_v_mbcnt_hi_u32_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCount .maskedHigh flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32)

/-- `V_MBCNT_LO_U32_B32`, Wave64: the set bits of A below the lane index (all of A from lane 32)
plus B; DPP routes both halves of A before the 64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:207-218 @ e74d2436 -/
def rj_arith_v_mbcnt_lo_u32_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .maskedLow flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_MBCNT_HI_U32_B32`, Wave64: the set bits of A below lane index - 32 (none below lane 32) plus
B; DPP routes both halves of A before the 64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:220-231 @ e74d2436 -/
def rj_arith_v_mbcnt_hi_u32_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .maskedHigh flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_CLZ_I32_U32`, Wave64: the leading zeros of A (`0xffffffff` for zero); DPP routes both halves
of A before the 64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:233-243 @ e74d2436 -/
def rj_arith_v_clz_i32_u32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .leading flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_CTZ_I32_B32`, Wave64: the trailing zeros of A (`0xffffffff` for zero); DPP routes both halves
of A before the 64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:245-255 @ e74d2436 -/
def rj_arith_v_ctz_i32_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .trailing flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_CLS_I32`, Wave64: the leading zeros of A XOR its sign mask (`0xffffffff` for 0 and -1); DPP
routes both halves of A before the 64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:257-267 @ e74d2436 -/
def rj_arith_v_cls_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .sign flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0)

/-- `V_BCNT_U32_B32`, Wave64: the set bits of A plus B; DPP routes both halves of A before the
64-lane count.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:269-280 @ e74d2436 -/
def rj_arith_v_bcnt_u32_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitCountWave64 .population flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64)

/-- `V_BFE_U32`, Wave32: the `C & 31`-bit field of A at offset `B & 31`, zero-extended; DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:236-247 @ e74d2436 -/
def rj_arith_v_bfe_u32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .extractUnsigned flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BFE_I32`, Wave32: the `C & 31`-bit field of A at offset `B & 31`, sign-extended (fields
crossing bit 31 read copies of the sign bit); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:249-260 @ e74d2436 -/
def rj_arith_v_bfe_i32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .extractSigned flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BFI_B32`, Wave32: `(A & B) | (~A & C)`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:262-273 @ e74d2436 -/
def rj_arith_v_bfi_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .insert flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BFM_B32`, Wave32: `((1 << (A & 31)) - 1) << (B & 31)`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:275-285 @ e74d2436 -/
def rj_arith_v_bfm_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .mask flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (Vector.replicate 32 0)

/-- `V_BFREV_B32`, Wave32: A with its bits reversed; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:287-297 @ e74d2436 -/
def rj_arith_v_bfrev_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .reverse flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (Vector.replicate 32 0) (Vector.replicate 32 0)

/-- `V_ALIGNBIT_B32`, Wave32: the low word of `(A:B) >> (C & 31)`; HIGH_C takes the count from C's
high half; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:299-310 @ e74d2436 -/
def rj_arith_v_alignbit_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .alignBit flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_ALIGNBYTE_B32`, Wave32: the low word of `(A:B) >> ((C & 3) * 8)`; HIGH_C takes the count from
C's high half; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:312-323 @ e74d2436 -/
def rj_arith_v_alignbyte_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .alignByte flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_PERM_B32`, Wave32: bytes of `A:B` (and sign or constant fills) selected per byte by C; DPP
routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:325-336 @ e74d2436 -/
def rj_arith_v_perm_b32_w32 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfield .permute flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgpr "d" 32) (← f.vgpr "a" 32) (← f.vgpr "b" 32) (← f.vgpr "c" 32)

/-- `V_BFE_U32`, Wave64: the `C & 31`-bit field of A at offset `B & 31`, zero-extended; DPP routes
A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:338-349 @ e74d2436 -/
def rj_arith_v_bfe_u32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .extractUnsigned flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_BFE_I32`, Wave64: the `C & 31`-bit field of A at offset `B & 31`, sign-extended (fields
crossing bit 31 read copies of the sign bit); DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:351-362 @ e74d2436 -/
def rj_arith_v_bfe_i32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .extractSigned flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_BFI_B32`, Wave64: `(A & B) | (~A & C)`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:364-375 @ e74d2436 -/
def rj_arith_v_bfi_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .insert flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_BFM_B32`, Wave64: `((1 << (A & 31)) - 1) << (B & 31)`; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:377-387 @ e74d2436 -/
def rj_arith_v_bfm_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .mask flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (Vector.replicate 64 0)

/-- `V_BFREV_B32`, Wave64: A with its bits reversed; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:389-399 @ e74d2436 -/
def rj_arith_v_bfrev_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .reverse flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (Vector.replicate 64 0) (Vector.replicate 64 0)

/-- `V_ALIGNBIT_B32`, Wave64: the low word of `(A:B) >> (C & 31)`; HIGH_C takes the count from C's
high half; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:401-412 @ e74d2436 -/
def rj_arith_v_alignbit_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .alignBit flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_ALIGNBYTE_B32`, Wave64: the low word of `(A:B) >> ((C & 3) * 8)`; HIGH_C takes the count from
C's high half; DPP routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:414-425 @ e74d2436 -/
def rj_arith_v_alignbyte_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .alignByte flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-- `V_PERM_B32` with one selector for every lane, Wave32, on element arrays `d`, `a`, `b`: resolves
Compatibility to strict itself, no instruction controls; a full EXEC with selector `0x07060302` or
`0x05040100` packs the high or low halves directly.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:427-430 @ e74d2436 -/
def rj_arith_v_perm_b32_uniform_w32 : Mirror := fun f => IntegerBits.outElems <$> do
  Int.permUniform f.flags (← f.exec 32) (← f.elems "d" 32 32) (← f.elems "a" 32 32)
    (← f.elems "b" 32 32) (← f.word "selector" 32)

/-- `V_PERM_B32` with one selector for every lane, Wave64, on element arrays `d`, `a`, `b`: resolves
Compatibility to strict itself, no instruction controls; a full EXEC with selector `0x07060302` or
`0x05040100` packs the high or low halves directly.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:432-435 @ e74d2436 -/
def rj_arith_v_perm_b32_uniform_w64 : Mirror := fun f => IntegerBits.outElems <$> do
  Int.permUniformWave64 f.flags (← f.exec 64) (← f.elems "d" 32 64) (← f.elems "a" 32 64)
    (← f.elems "b" 32 64) (← f.word "selector" 32)

/-- `V_PERM_B32`, Wave64: bytes of `A:B` (and sign or constant fills) selected per byte by C; DPP
routes A.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:437-448 @ e74d2436 -/
def rj_arith_v_perm_b32_w64 : Mirror := fun f => MirrorOut.vgpr "d" .int <$> do
  let flags ← resolveAndValidate f.flags semStrict
  Int.bitfieldWave64 .permute flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgpr "d" 64) (← f.vgpr "a" 64) (← f.vgpr "b" 64) (← f.vgpr "c" 64)

/-! On complete frames each mirror is its entry prologue followed by the typed kernel. -/

theorem rj_arith_v_and_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_and_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .and false flags inst exec d a b) := by
  frame_simp [rj_arith_v_and_b32_w32]

theorem rj_arith_v_or_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_or_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .or false flags inst exec d a b) := by
  frame_simp [rj_arith_v_or_b32_w32]

theorem rj_arith_v_xor_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_xor_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .xor false flags inst exec d a b) := by
  frame_simp [rj_arith_v_xor_b32_w32]

theorem rj_arith_v_not_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_not_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .not false flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_not_b32_w32]

theorem rj_arith_v_and_b16_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_and_b16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .and true flags inst exec d a b) := by
  frame_simp [rj_arith_v_and_b16_w32]

theorem rj_arith_v_or_b16_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_or_b16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .or true flags inst exec d a b) := by
  frame_simp [rj_arith_v_or_b16_w32]

theorem rj_arith_v_xor_b16_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_xor_b16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .xor true flags inst exec d a b) := by
  frame_simp [rj_arith_v_xor_b16_w32]

theorem rj_arith_v_not_b16_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_not_b16_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .not true flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_not_b16_w32]

theorem rj_arith_v_xnor_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_xnor_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .xnor false flags inst exec d a b) := by
  frame_simp [rj_arith_v_xnor_b32_w32]

theorem rj_arith_v_and_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_and_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .and false flags inst exec d a b) := by
  frame_simp [rj_arith_v_and_b32_w64]

theorem rj_arith_v_or_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_or_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .or false flags inst exec d a b) := by
  frame_simp [rj_arith_v_or_b32_w64]

theorem rj_arith_v_xor_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_xor_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .xor false flags inst exec d a b) := by
  frame_simp [rj_arith_v_xor_b32_w64]

theorem rj_arith_v_not_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_not_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .not false flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_not_b32_w64]

theorem rj_arith_v_and_b16_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_and_b16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .and true flags inst exec d a b) := by
  frame_simp [rj_arith_v_and_b16_w64]

theorem rj_arith_v_or_b16_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_or_b16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .or true flags inst exec d a b) := by
  frame_simp [rj_arith_v_or_b16_w64]

theorem rj_arith_v_xor_b16_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_xor_b16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .xor true flags inst exec d a b) := by
  frame_simp [rj_arith_v_xor_b16_w64]

theorem rj_arith_v_not_b16_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_not_b16_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .not true flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_not_b16_w64]

theorem rj_arith_v_xnor_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_xnor_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .xnor false flags inst exec d a b) := by
  frame_simp [rj_arith_v_xnor_b32_w64]

theorem rj_arith_v_prng_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_prng_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.boolean .prng false flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_prng_b32_w32]

theorem rj_arith_v_prng_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_prng_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.booleanWave64 .prng false flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_prng_b32_w64]

theorem rj_arith_v_lshlrev_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_lshlrev_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32 .left flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshlrev_b32_w32]

theorem rj_arith_v_lshrrev_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_lshrrev_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32 .logicalRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshrrev_b32_w32]

theorem rj_arith_v_ashrrev_i32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_ashrrev_i32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32 .arithmeticRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_ashrrev_i32_w32]

theorem rj_arith_v_lshlrev_b64_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d : Vector (Vgpr 32) 2) (a : Vgpr 32)
    (b : Vector (Vgpr 32) 2) :
    rj_arith_v_lshlrev_b64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64 .left flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshlrev_b64_w32]

theorem rj_arith_v_lshrrev_b64_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d : Vector (Vgpr 32) 2) (a : Vgpr 32)
    (b : Vector (Vgpr 32) 2) :
    rj_arith_v_lshrrev_b64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64 .logicalRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshrrev_b64_w32]

theorem rj_arith_v_ashrrev_i64_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d : Vector (Vgpr 32) 2) (a : Vgpr 32)
    (b : Vector (Vgpr 32) 2) :
    rj_arith_v_ashrrev_i64_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64 .arithmeticRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_ashrrev_i64_w32]

theorem rj_arith_v_lshlrev_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_lshlrev_b32_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32Wave64 .left flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshlrev_b32_w64]

theorem rj_arith_v_lshrrev_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_lshrrev_b32_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32Wave64 .logicalRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshrrev_b32_w64]

theorem rj_arith_v_ashrrev_i32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_ashrrev_i32_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift32Wave64 .arithmeticRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_ashrrev_i32_w64]

theorem rj_arith_v_lshlrev_b64_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d : Vector (Vgpr 64) 2) (a : Vgpr 64)
    (b : Vector (Vgpr 64) 2) :
    rj_arith_v_lshlrev_b64_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64Wave64 .left flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshlrev_b64_w64]

theorem rj_arith_v_lshrrev_b64_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d : Vector (Vgpr 64) 2) (a : Vgpr 64)
    (b : Vector (Vgpr 64) 2) :
    rj_arith_v_lshrrev_b64_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64Wave64 .logicalRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_lshrrev_b64_w64]

theorem rj_arith_v_ashrrev_i64_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d : Vector (Vgpr 64) 2) (a : Vgpr 64)
    (b : Vector (Vgpr 64) 2) :
    rj_arith_v_ashrrev_i64_w64 (.complete flags none (some exec.toNat)
      [("mode", .ofWord inst), ("d", .ofVgprs d), ("a", .ofVgpr a), ("b", .ofVgprs b)]) =
      IntegerBits.out64 <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.shift64Wave64 .arithmeticRight flags inst exec d a b) := by
  frame_simp [rj_arith_v_ashrrev_i64_w64]

theorem rj_arith_v_ashr_pk_u8_i32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_ashr_pk_u8_i32_w32 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.ashrPk false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_ashr_pk_u8_i32_w32]

theorem rj_arith_v_ashr_pk_i8_i32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_ashr_pk_i8_i32_w32 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.ashrPk true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_ashr_pk_i8_i32_w32]

theorem rj_arith_v_ashr_pk_u8_i32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_ashr_pk_u8_i32_w64 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.ashrPkWave64 false flags inst exec d a b c) := by
  frame_simp [rj_arith_v_ashr_pk_u8_i32_w64]

theorem rj_arith_v_ashr_pk_i8_i32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_ashr_pk_i8_i32_w64 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.ashrPkWave64 true flags inst exec d a b c) := by
  frame_simp [rj_arith_v_ashr_pk_i8_i32_w64]

theorem rj_arith_v_clz_i32_u32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_clz_i32_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .leading flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_clz_i32_u32_w32]

theorem rj_arith_v_ctz_i32_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_ctz_i32_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .trailing flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_ctz_i32_b32_w32]

theorem rj_arith_v_cls_i32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_cls_i32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .sign flags inst exec d a (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_cls_i32_w32]

theorem rj_arith_v_bcnt_u32_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_bcnt_u32_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .population flags inst exec d a b) := by
  frame_simp [rj_arith_v_bcnt_u32_b32_w32]

theorem rj_arith_v_mbcnt_lo_u32_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_mbcnt_lo_u32_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .maskedLow flags inst exec d a b) := by
  frame_simp [rj_arith_v_mbcnt_lo_u32_b32_w32]

theorem rj_arith_v_mbcnt_hi_u32_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_mbcnt_hi_u32_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCount .maskedHigh flags inst exec d a b) := by
  frame_simp [rj_arith_v_mbcnt_hi_u32_b32_w32]

theorem rj_arith_v_mbcnt_lo_u32_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_mbcnt_lo_u32_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .maskedLow flags inst exec d a b) := by
  frame_simp [rj_arith_v_mbcnt_lo_u32_b32_w64]

theorem rj_arith_v_mbcnt_hi_u32_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_mbcnt_hi_u32_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .maskedHigh flags inst exec d a b) := by
  frame_simp [rj_arith_v_mbcnt_hi_u32_b32_w64]

theorem rj_arith_v_clz_i32_u32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_clz_i32_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .leading flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_clz_i32_u32_w64]

theorem rj_arith_v_ctz_i32_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_ctz_i32_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .trailing flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_ctz_i32_b32_w64]

theorem rj_arith_v_cls_i32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_cls_i32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .sign flags inst exec d a (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_cls_i32_w64]

theorem rj_arith_v_bcnt_u32_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_bcnt_u32_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitCountWave64 .population flags inst exec d a b) := by
  frame_simp [rj_arith_v_bcnt_u32_b32_w64]

theorem rj_arith_v_bfe_u32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_bfe_u32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .extractUnsigned flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfe_u32_w32]

theorem rj_arith_v_bfe_i32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_bfe_i32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .extractSigned flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfe_i32_w32]

theorem rj_arith_v_bfi_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_bfi_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .insert flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfi_b32_w32]

theorem rj_arith_v_bfm_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    rj_arith_v_bfm_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .mask flags inst exec d a b (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_bfm_b32_w32]

theorem rj_arith_v_bfrev_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_bfrev_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .reverse flags inst exec
          d a (Vector.replicate 32 0) (Vector.replicate 32 0)) := by
  frame_simp [rj_arith_v_bfrev_b32_w32]

theorem rj_arith_v_alignbit_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_alignbit_b32_w32 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .alignBit flags inst exec d a b c) := by
  frame_simp [rj_arith_v_alignbit_b32_w32]

theorem rj_arith_v_alignbyte_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_alignbyte_b32_w32 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .alignByte flags inst exec d a b c) := by
  frame_simp [rj_arith_v_alignbyte_b32_w32]

theorem rj_arith_v_perm_b32_w32_eq
    (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_perm_b32_w32 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfield .permute flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_b32_w32]

theorem rj_arith_v_bfe_u32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_bfe_u32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .extractUnsigned flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfe_u32_w64]

theorem rj_arith_v_bfe_i32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_bfe_i32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .extractSigned flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfe_i32_w64]

theorem rj_arith_v_bfi_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_bfi_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .insert flags inst exec d a b c) := by
  frame_simp [rj_arith_v_bfi_b32_w64]

theorem rj_arith_v_bfm_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64) :
    rj_arith_v_bfm_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .mask flags inst exec d a b (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_bfm_b32_w64]

theorem rj_arith_v_bfrev_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_bfrev_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .reverse flags inst exec
          d a (Vector.replicate 64 0) (Vector.replicate 64 0)) := by
  frame_simp [rj_arith_v_bfrev_b32_w64]

theorem rj_arith_v_alignbit_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_alignbit_b32_w64 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .alignBit flags inst exec d a b c) := by
  frame_simp [rj_arith_v_alignbit_b32_w64]

theorem rj_arith_v_alignbyte_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_alignbyte_b32_w64 (.ofVgprs flags inst exec
      [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .alignByte flags inst exec d a b c) := by
  frame_simp [rj_arith_v_alignbyte_b32_w64]

theorem rj_arith_v_perm_b32_uniform_w32_eq (flags : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32)
    (selector : BitVec 32) :
    rj_arith_v_perm_b32_uniform_w32 (.complete flags none (some exec.toNat)
      [("d", .ofElems d), ("a", .ofElems a), ("b", .ofElems b), ("selector", .ofWord selector)]) =
      IntegerBits.outElems <$> Int.permUniform flags exec d a b selector := by
  frame_simp [rj_arith_v_perm_b32_uniform_w32]

theorem rj_arith_v_perm_b32_uniform_w64_eq (flags : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (selector : BitVec 32) :
    rj_arith_v_perm_b32_uniform_w64 (.complete flags none (some exec.toNat)
      [("d", .ofElems d), ("a", .ofElems a), ("b", .ofElems b), ("selector", .ofWord selector)]) =
      IntegerBits.outElems <$> Int.permUniformWave64 flags exec d a b selector := by
  frame_simp [rj_arith_v_perm_b32_uniform_w64]

theorem rj_arith_v_perm_b32_w64_eq
    (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_perm_b32_w64 (.ofVgprs flags inst exec [("d", d), ("a", a), ("b", b), ("c", c)]) =
      MirrorOut.vgpr "d" .int <$> (resolveAndValidate flags semStrict >>= fun flags =>
        Int.bitfieldWave64 .permute flags inst exec d a b c) := by
  frame_simp [rj_arith_v_perm_b32_w64]

namespace IntegerBits

/-- The registry of the integer bit operations (this unit's `rj_arith_integer.h` entry points).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:44-65,258-275,908-967,1001-1151,1230-1235 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_and_b32_w32, rj_arith_v_or_b32_w32,
    rj_arith_v_xor_b32_w32, rj_arith_v_not_b32_w32,
    rj_arith_v_and_b16_w32, rj_arith_v_or_b16_w32,
    rj_arith_v_xor_b16_w32, rj_arith_v_not_b16_w32,
    rj_arith_v_xnor_b32_w32, rj_arith_v_and_b32_w64,
    rj_arith_v_or_b32_w64, rj_arith_v_xor_b32_w64,
    rj_arith_v_not_b32_w64, rj_arith_v_and_b16_w64,
    rj_arith_v_or_b16_w64, rj_arith_v_xor_b16_w64,
    rj_arith_v_not_b16_w64, rj_arith_v_xnor_b32_w64,
    rj_arith_v_prng_b32_w32, rj_arith_v_prng_b32_w64,
    rj_arith_v_lshlrev_b32_w32, rj_arith_v_lshrrev_b32_w32,
    rj_arith_v_ashrrev_i32_w32, rj_arith_v_lshlrev_b64_w32,
    rj_arith_v_lshrrev_b64_w32, rj_arith_v_ashrrev_i64_w32,
    rj_arith_v_lshlrev_b32_w64, rj_arith_v_lshrrev_b32_w64,
    rj_arith_v_ashrrev_i32_w64, rj_arith_v_lshlrev_b64_w64,
    rj_arith_v_lshrrev_b64_w64, rj_arith_v_ashrrev_i64_w64,
    rj_arith_v_ashr_pk_u8_i32_w32, rj_arith_v_ashr_pk_i8_i32_w32,
    rj_arith_v_ashr_pk_u8_i32_w64, rj_arith_v_ashr_pk_i8_i32_w64,
    rj_arith_v_clz_i32_u32_w32, rj_arith_v_ctz_i32_b32_w32,
    rj_arith_v_cls_i32_w32, rj_arith_v_bcnt_u32_b32_w32,
    rj_arith_v_mbcnt_lo_u32_b32_w32, rj_arith_v_mbcnt_hi_u32_b32_w32,
    rj_arith_v_mbcnt_lo_u32_b32_w64, rj_arith_v_mbcnt_hi_u32_b32_w64,
    rj_arith_v_clz_i32_u32_w64, rj_arith_v_ctz_i32_b32_w64,
    rj_arith_v_cls_i32_w64, rj_arith_v_bcnt_u32_b32_w64,
    rj_arith_v_bfe_u32_w32, rj_arith_v_bfe_i32_w32,
    rj_arith_v_bfi_b32_w32, rj_arith_v_bfm_b32_w32,
    rj_arith_v_bfrev_b32_w32, rj_arith_v_alignbit_b32_w32,
    rj_arith_v_alignbyte_b32_w32, rj_arith_v_perm_b32_w32,
    rj_arith_v_bfe_u32_w64, rj_arith_v_bfe_i32_w64,
    rj_arith_v_bfi_b32_w64, rj_arith_v_bfm_b32_w64,
    rj_arith_v_bfrev_b32_w64, rj_arith_v_alignbit_b32_w64,
    rj_arith_v_alignbyte_b32_w64, rj_arith_v_perm_b32_uniform_w32,
    rj_arith_v_perm_b32_uniform_w64, rj_arith_v_perm_b32_w64]

end IntegerBits


namespace IntegerBits

theorem out64_of_map_ok {n : Nat} {r : Except RjError (Vector (Vgpr n) 2)} {m : MirrorOut}
    (h : out64 <$> r = .ok m) : ∀ o ∈ m.outs, o.Exact := by
  cases r with
  | error e => cases h
  | ok v =>
    cases (Except.ok.inj h)
    intro o ho
    simp only [out64, MirrorOut.single] at ho
    cases ho with
    | head => intro _ _; rfl
    | tail _ h => cases h

theorem outElems_of_map_ok {n : Nat} {r : Except RjError (Vgpr n)} {m : MirrorOut}
    (h : outElems <$> r = .ok m) : ∀ o ∈ m.outs, o.Exact := by
  cases r with
  | error e => cases h
  | ok v =>
    cases (Except.ok.inj h)
    intro o ho
    simp only [outElems, MirrorOut.single] at ho
    cases ho with
    | head => intro _ _; rfl
    | tail _ h => cases h

end IntegerBits

/-- Every successful result of this unit's mirrors is exact integer data (one VGPR, the two
VGPRs of a 64-bit shift, or the element array of `V_PERM_B32` uniform), so its allowed set is the
representative alone (`MirrorOut.allowed_exact`). -/
theorem integerBits_results_exact :
    ∀ p ∈ IntegerBits.registry, ∀ (f : Frame) (m : MirrorOut), p.2 f = .ok m →
      ∀ o ∈ m.outs, o.Exact := by
  intro p hp f m h
  simp only [IntegerBits.registry, List.mem_cons, List.not_mem_nil, or_false] at hp
  repeat' rcases hp with rfl | hp
  all_goals first
    | (obtain ⟨_, rfl⟩ := MirrorOut.vgpr_of_map_ok h; exact MirrorOut.vgpr_exact _ _ _)
    | exact IntegerBits.out64_of_map_ok h
    | exact IntegerBits.outElems_of_map_ok h

end RjArith.Api
