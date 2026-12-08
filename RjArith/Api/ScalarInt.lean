-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic
import RjArith.Scalar.Integer
import RjArith.Scalar.Boolean
import RjArith.Scalar.Count
import RjArith.Scalar.Field
import RjArith.Scalar.Shift
import RjArith.Scalar.Move
import RjArith.Scalar.RelativeMove
import RjArith.Scalar.Exec
import RjArith.Scalar.Pack
import RjArith.Scalar.GuestMode

/-!
# Scalar integer entry points (`rj_arith_scalar.h`)

Mirrors of the SALU integer entry points of `src/scalar/scalar_integer.cpp`, `scalar_boolean.cpp`,
`scalar_count.cpp`, `scalar_field.cpp`, `scalar_shift.cpp`, `scalar_move.cpp`,
`scalar_relative_move.cpp`, `scalar_exec.cpp`, `scalar_pack.cpp` and `guest_mode.cpp`. Each mirror
runs `Scalar.prologue` (Compatibility resolves to strict, reserved modes and every
`instruction_flags` bit are `INVALID_FLAGS`), then its kernel in `RjArith.Scalar`, and returns its
outputs as exact integer words (`Output.mask`) or, for `S_MOVRELD*`, an exact register file
(`Scalar.wordsOut`). Every semantics mode runs the same exact model, so no output has NaN
freedom. Scalar entry points have no lanes; outputs are listed in C parameter order, which is
also the documented write order (`d`, `exec`, `scc` for the EXEC updates).

Pointers that may be null (`exec` of the EXEC updates, `mode` of the MODE setters) are not
written when null, as upstream: the mirror reads no storage behind them and returns no output
for them (`_eq_null` theorems). Register files (`S_MOVREL*`) are read as the frame holds them,
extended to at least the `Scalar.fileWords count` registers the instructions can reach
(`Scalar.readFile`); a written file keeps the frame's length.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_scalar.h:17-23 @ e74d2436
-/
namespace RjArith.Api
open RjArith

/-- `S_ADD_CO_U32`: `d = a + b`, SCC is the carry out.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:19-36 @ e74d2436 -/
def rj_arith_s_add_co_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUB_CO_U32`: `d = a - b`, SCC is the borrow `a < b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:40-56 @ e74d2436 -/
def rj_arith_s_sub_co_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ADD_CO_I32`: `d = a + b`, SCC is signed overflow.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:60-76 @ e74d2436 -/
def rj_arith_s_add_co_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUB_CO_I32`: `d = a - b`, SCC is signed overflow.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:80-96 @ e74d2436 -/
def rj_arith_s_sub_co_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ADD_CO_CI_U32`: `d = a + b + input_scc[0]`, SCC is the carry out.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:100-117 @ e74d2436 -/
def rj_arith_s_add_co_ci_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoCiU32 (← f.word "a" 32) (← f.word "b" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUB_CO_CI_U32`: `d = a - b - input_scc[0]`, SCC is the borrow.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:121-138 @ e74d2436 -/
def rj_arith_s_sub_co_ci_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoCiU32 (← f.word "a" 32) (← f.word "b" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ABS_I32`: two's complement absolute value, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:142-158 @ e74d2436 -/
def rj_arith_s_abs_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.absI32 (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ABSDIFF_I32`: absolute value of the wrapped `a - b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:162-179 @ e74d2436 -/
def rj_arith_s_absdiff_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.absdiffI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MIN_I32`: signed minimum, SCC is signed `a < b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:183-199 @ e74d2436 -/
def rj_arith_s_min_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.minI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MIN_U32`: unsigned minimum, SCC is `a < b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:203-219 @ e74d2436 -/
def rj_arith_s_min_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.minU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MAX_I32`: signed maximum, SCC is signed `a > b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:223-239 @ e74d2436 -/
def rj_arith_s_max_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.maxI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MAX_U32`: unsigned maximum, SCC is `a > b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:243-259 @ e74d2436 -/
def rj_arith_s_max_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.maxU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MUL_I32`: low word of the product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:263-278 @ e74d2436 -/
def rj_arith_s_mul_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mulI32 (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_MUL_HI_U32`: high word of the unsigned product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:282-297 @ e74d2436 -/
def rj_arith_s_mul_hi_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mulHiU32 (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_MUL_HI_I32`: high word of the signed product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:301-318 @ e74d2436 -/
def rj_arith_s_mul_hi_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mulHiI32 (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_ADD_NC_U64`: 64-bit sum, no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:322-337 @ e74d2436 -/
def rj_arith_s_add_nc_u64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.addNcU64 (← f.word "a" 64) (← f.word "b" 64))]

/-- `S_SUB_NC_U64`: 64-bit difference, no SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:341-356 @ e74d2436 -/
def rj_arith_s_sub_nc_u64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.subNcU64 (← f.word "a" 64) (← f.word "b" 64))]

/-- `S_MUL_U64`: low 64 bits of the product.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:360-375 @ e74d2436 -/
def rj_arith_s_mul_u64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mulU64 (← f.word "a" 64) (← f.word "b" 64))]

/-- `S_ADDK_CO_I32`: `d = old d + sext(immediate)`, SCC is signed overflow.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:379-396 @ e74d2436 -/
def rj_arith_s_addk_co_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addkCoI32 (← f.word "d" 32) (← f.word "immediate" 16)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MULK_I32`: `d = old d * sext(immediate)`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:400-416 @ e74d2436 -/
def rj_arith_s_mulk_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mulkI32 (← f.word "d" 32) (← f.word "immediate" 16))]

/-- `S_SEXT_I32_I8`: sign-extend the low byte.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:420-433 @ e74d2436 -/
def rj_arith_s_sext_i32_i8 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.sextI32I8 (← f.word "a" 32))]

/-- `S_SEXT_I32_I16`: sign-extend the low halfword.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:437-450 @ e74d2436 -/
def rj_arith_s_sext_i32_i16 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.sextI32I16 (← f.word "a" 32))]

/-- `S_ADD_U32` (RDNA3 spelling): resolves and validates the semantics, then runs `S_ADD_CO_U32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:453-460 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:19-36 @ e74d2436 -/
def rj_arith_s_add_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUB_U32` (RDNA3 spelling): runs `S_SUB_CO_U32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:464-471 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:40-56 @ e74d2436 -/
def rj_arith_s_sub_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoU32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ADD_I32` (RDNA3 spelling): runs `S_ADD_CO_I32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:475-482 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:60-76 @ e74d2436 -/
def rj_arith_s_add_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUB_I32` (RDNA3 spelling): runs `S_SUB_CO_I32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:486-493 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:80-96 @ e74d2436 -/
def rj_arith_s_sub_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoI32 (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ADDC_U32` (RDNA3 spelling): runs `S_ADD_CO_CI_U32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:497-504 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:100-117 @ e74d2436 -/
def rj_arith_s_addc_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addCoCiU32 (← f.word "a" 32) (← f.word "b" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_SUBB_U32` (RDNA3 spelling): runs `S_SUB_CO_CI_U32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:508-515 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:121-138 @ e74d2436 -/
def rj_arith_s_subb_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.subCoCiU32 (← f.word "a" 32) (← f.word "b" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ADDK_I32` (RDNA3 spelling): runs `S_ADDK_CO_I32` after the same semantics check.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:519-526 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:379-396 @ e74d2436 -/
def rj_arith_s_addk_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.addkCoI32 (← f.word "d" 32) (← f.word "immediate" 16)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_AND_B32`: `d = a & b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:17-34 @ e74d2436 -/
def rj_arith_s_and_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_AND_B64`: `d = a & b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:38-55 @ e74d2436 -/
def rj_arith_s_and_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_OR_B32`: `d = a | b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:59-76 @ e74d2436 -/
def rj_arith_s_or_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_OR_B64`: `d = a | b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:80-97 @ e74d2436 -/
def rj_arith_s_or_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_XOR_B32`: `d = a ^ b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:101-118 @ e74d2436 -/
def rj_arith_s_xor_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xorB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_XOR_B64`: `d = a ^ b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:122-139 @ e74d2436 -/
def rj_arith_s_xor_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xorB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NAND_B32`: `d = ~(a & b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:143-160 @ e74d2436 -/
def rj_arith_s_nand_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.nandB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NAND_B64`: `d = ~(a & b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:164-181 @ e74d2436 -/
def rj_arith_s_nand_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.nandB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NOR_B32`: `d = ~(a | b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:185-202 @ e74d2436 -/
def rj_arith_s_nor_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.norB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NOR_B64`: `d = ~(a | b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:206-223 @ e74d2436 -/
def rj_arith_s_nor_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.norB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_XNOR_B32`: `d = ~(a ^ b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:227-244 @ e74d2436 -/
def rj_arith_s_xnor_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xnorB (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_XNOR_B64`: `d = ~(a ^ b)`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:248-265 @ e74d2436 -/
def rj_arith_s_xnor_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xnorB (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_AND_NOT1_B32`: `d = a & ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:269-286 @ e74d2436 -/
def rj_arith_s_and_not1_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1B (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_AND_NOT1_B64`: `d = a & ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:290-307 @ e74d2436 -/
def rj_arith_s_and_not1_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1B (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_OR_NOT1_B32`: `d = a | ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:311-328 @ e74d2436 -/
def rj_arith_s_or_not1_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1B (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_OR_NOT1_B64`: `d = a | ~b`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:332-349 @ e74d2436 -/
def rj_arith_s_or_not1_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1B (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NOT_B32`: `d = ~a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:353-370 @ e74d2436 -/
def rj_arith_s_not_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.notB (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_NOT_B64`: `d = ~a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:374-391 @ e74d2436 -/
def rj_arith_s_not_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.notB (← f.word "a" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BREV_B32`: reverse the bits.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:395-409 @ e74d2436 -/
def rj_arith_s_brev_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.brevB32 (← f.word "a" 32))]

/-- `S_BREV_B64`: reverse the bits.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:413-427 @ e74d2436 -/
def rj_arith_s_brev_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.brevB64 (← f.word "a" 64))]

/-- `S_ANDN2_B32` (legacy spelling): `S_AND_NOT1_B32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:430-433 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:269-286 @ e74d2436 -/
def rj_arith_s_andn2_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1B (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ORN2_B32` (legacy spelling): `S_OR_NOT1_B32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:436-439 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:311-328 @ e74d2436 -/
def rj_arith_s_orn2_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1B (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ANDN2_B64` (legacy spelling): `S_AND_NOT1_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:442-445 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:290-307 @ e74d2436 -/
def rj_arith_s_andn2_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1B (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ORN2_B64` (legacy spelling): `S_OR_NOT1_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:448-451 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:332-349 @ e74d2436 -/
def rj_arith_s_orn2_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1B (← f.word "a" 64) (← f.word "b" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BCNT0_I32_B32`: number of zero bits, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:17-34 @ e74d2436 -/
def rj_arith_s_bcnt0_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bcnt0B32 (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BCNT0_I32_B64`: number of zero bits of the 64-bit `a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:38-55 @ e74d2436 -/
def rj_arith_s_bcnt0_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bcnt0B64 (← f.word "a" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BCNT1_I32_B32`: number of set bits, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:59-76 @ e74d2436 -/
def rj_arith_s_bcnt1_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bcnt1B32 (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BCNT1_I32_B64`: number of set bits of the 64-bit `a`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:80-97 @ e74d2436 -/
def rj_arith_s_bcnt1_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bcnt1B64 (← f.word "a" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_CTZ_I32_B32`: trailing zeros, `UINT32_MAX` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:101-115 @ e74d2436 -/
def rj_arith_s_ctz_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ctz (← f.word "a" 32))]

/-- `S_CTZ_I32_B64`: trailing zeros of the 64-bit `a`, `UINT32_MAX` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:119-133 @ e74d2436 -/
def rj_arith_s_ctz_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ctz (← f.word "a" 64))]

/-- `S_CLZ_I32_U32`: leading zeros, `UINT32_MAX` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:137-151 @ e74d2436 -/
def rj_arith_s_clz_i32_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clz (← f.word "a" 32))]

/-- `S_CLZ_I32_U64`: leading zeros of the 64-bit `a`, `UINT32_MAX` for zero.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:155-169 @ e74d2436 -/
def rj_arith_s_clz_i32_u64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clz (← f.word "a" 64))]

/-- `S_CLS_I32`: the number of leading bits equal to the sign bit, sign bit included (CLZ of `a` or
`~a`); `UINT32_MAX` for 0 and -1.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:173-188 @ e74d2436 -/
def rj_arith_s_cls_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clsI32 (← f.word "a" 32))]

/-- `S_CLS_I32_I64`: the 64-bit form of `S_CLS_I32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:192-207 @ e74d2436 -/
def rj_arith_s_cls_i32_i64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clsI32I64 (← f.word "a" 64))]

/-- `S_FF0_I32_B32`: `S_CTZ_I32_B32` of `~a`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:210-212 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:101-115 @ e74d2436 -/
def rj_arith_s_ff0_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ff0 (← f.word "a" 32))]

/-- `S_FF0_I32_B64`: `S_CTZ_I32_B64` of `~a`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:215-217 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:119-133 @ e74d2436 -/
def rj_arith_s_ff0_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ff0 (← f.word "a" 64))]

/-- `S_FF1_I32_B32` (legacy spelling): `S_CTZ_I32_B32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:220-222 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:101-115 @ e74d2436 -/
def rj_arith_s_ff1_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ctz (← f.word "a" 32))]

/-- `S_FF1_I32_B64` (legacy spelling): `S_CTZ_I32_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:225-227 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:119-133 @ e74d2436 -/
def rj_arith_s_ff1_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.ctz (← f.word "a" 64))]

/-- `S_FLBIT_I32_B32` (legacy spelling): `S_CLZ_I32_U32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:230-232 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:137-151 @ e74d2436 -/
def rj_arith_s_flbit_i32_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clz (← f.word "a" 32))]

/-- `S_FLBIT_I32_B64` (legacy spelling): `S_CLZ_I32_U64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:235-237 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:155-169 @ e74d2436 -/
def rj_arith_s_flbit_i32_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clz (← f.word "a" 64))]

/-- `S_FLBIT_I32` (legacy spelling): `S_CLS_I32`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:240-242 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:173-188 @ e74d2436 -/
def rj_arith_s_flbit_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clsI32 (← f.word "a" 32))]

/-- `S_FLBIT_I32_I64` (legacy spelling): `S_CLS_I32_I64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:245-247 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_count.cpp:192-207 @ e74d2436 -/
def rj_arith_s_flbit_i32_i64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.clsI32I64 (← f.word "a" 64))]

/-- `S_BFE_U32`: unsigned field of `a` at `b[4:0]`, width `b[22:16]` clipped to the word; SCC is
`d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:40-57 @ e74d2436 -/
def rj_arith_s_bfe_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bfeU (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BFE_I32`: signed field of `a` at `b[4:0]`, width `b[22:16]` clipped to the word; SCC is
`d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:61-78 @ e74d2436 -/
def rj_arith_s_bfe_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bfeI (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BFE_U64`: unsigned field of `a` at `b[5:0]`, width `b[22:16]` clipped to the word; SCC is
`d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:82-99 @ e74d2436 -/
def rj_arith_s_bfe_u64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bfeU (← f.word "a" 64) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BFE_I64`: signed field of `a` at `b[5:0]`, width `b[22:16]` clipped to the word; SCC is
`d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:103-120 @ e74d2436 -/
def rj_arith_s_bfe_i64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.bfeI (← f.word "a" 64) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_BFM_B32`: mask of `a[4:0]` ones at offset `b[4:0]`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:124-140 @ e74d2436 -/
def rj_arith_s_bfm_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bfmB32 (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_BFM_B64`: mask of `a[5:0]` ones at offset `b[5:0]`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:144-160 @ e74d2436 -/
def rj_arith_s_bfm_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bfmB64 (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_BITSET0_B32`: clear bit `b[4:0]` of the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:164-178 @ e74d2436 -/
def rj_arith_s_bitset0_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bitset0 (← f.word "d" 32) (← f.word "b" 32))]

/-- `S_BITSET0_B64`: clear bit `b[5:0]` of the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:182-196 @ e74d2436 -/
def rj_arith_s_bitset0_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bitset0 (← f.word "d" 64) (← f.word "b" 32))]

/-- `S_BITSET1_B32`: set bit `b[4:0]` of the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:200-214 @ e74d2436 -/
def rj_arith_s_bitset1_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bitset1 (← f.word "d" 32) (← f.word "b" 32))]

/-- `S_BITSET1_B64`: set bit `b[5:0]` of the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_field.cpp:218-232 @ e74d2436 -/
def rj_arith_s_bitset1_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.bitset1 (← f.word "d" 64) (← f.word "b" 32))]

/-- `S_LSHL_B32`: `d = a << b[4:0]`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:17-35 @ e74d2436 -/
def rj_arith_s_lshl_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.lshl (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHL_B64`: `d = a << b[5:0]`, SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:39-57 @ e74d2436 -/
def rj_arith_s_lshl_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.lshl (← f.word "a" 64) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHR_B32`: `d = a >> b[4:0]` (logical), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:61-79 @ e74d2436 -/
def rj_arith_s_lshr_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.lshr (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHR_B64`: `d = a >> b[5:0]` (logical), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:83-101 @ e74d2436 -/
def rj_arith_s_lshr_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.lshr (← f.word "a" 64) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ASHR_I32`: `d = a >> b[4:0]` (arithmetic), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:105-124 @ e74d2436 -/
def rj_arith_s_ashr_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.ashr (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ASHR_I64`: `d = a >> b[5:0]` (arithmetic), SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:128-147 @ e74d2436 -/
def rj_arith_s_ashr_i64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.ashr (← f.word "a" 64) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHL1_ADD_U32`: `d = (a << 1) + b`, SCC is the carry out of the wide sum.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:151-168 @ e74d2436 -/
def rj_arith_s_lshl1_add_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := (Scalar.lshlAdd 1) (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHL2_ADD_U32`: `d = (a << 2) + b`, SCC is the carry out of the wide sum.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:172-189 @ e74d2436 -/
def rj_arith_s_lshl2_add_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := (Scalar.lshlAdd 2) (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHL3_ADD_U32`: `d = (a << 3) + b`, SCC is the carry out of the wide sum.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:193-210 @ e74d2436 -/
def rj_arith_s_lshl3_add_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := (Scalar.lshlAdd 3) (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_LSHL4_ADD_U32`: `d = (a << 4) + b`, SCC is the carry out of the wide sum.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_shift.cpp:214-231 @ e74d2436 -/
def rj_arith_s_lshl4_add_u32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := (Scalar.lshlAdd 4) (← f.word "a" 32) (← f.word "b" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_MOV_B32`: `d = a`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:39-45 @ e74d2436 -/
def rj_arith_s_mov_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mov (← f.word "a" 32))]

/-- `S_MOV_B64`: `d = a`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:49-55 @ e74d2436 -/
def rj_arith_s_mov_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.mov (← f.word "a" 64))]

/-- `S_CMOV_B32`: `d = a` when `input_scc[0]` is set, else the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:59-66 @ e74d2436 -/
def rj_arith_s_cmov_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.cmov (← f.word "d" 32) (← f.word "a" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r]

/-- `S_CMOV_B64`: `d = a` when `input_scc[0]` is set, else the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:70-77 @ e74d2436 -/
def rj_arith_s_cmov_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.cmov (← f.word "d" 64) (← f.word "a" 64) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r]

/-- `S_MOVK_I32`: the sign-extended 16-bit immediate.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:81-88 @ e74d2436 -/
def rj_arith_s_movk_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.movkI32 (← f.word "immediate" 16))]

/-- `S_CMOVK_I32`: the sign-extended immediate when `input_scc[0]` is set, else the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:92-99 @ e74d2436 -/
def rj_arith_s_cmovk_i32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.cmovkI32 (← f.word "d" 32) (← f.word "immediate" 16) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r]

/-- `S_GETPC_B64` (gfx11): `pc + 4` cut to 48 bits, sign-extended; resolves and validates the
semantics, then moves it with `S_MOV_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:103-110 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:49-55 @ e74d2436 -/
def rj_arith_s_getpc_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.getpcB64 (← f.word "pc" 64))]

/-- `S_GETPC_B64` (gfx12): `pc + 4` cut to 48 bits, moved with `S_MOV_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:114-117 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:49-55 @ e74d2436 -/
def rj_arith_s_getpc_b64_gfx12 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.getpcB64Gfx12 (← f.word "pc" 64))]

/-- `S_GET_PC_I64` (gfx1250): `pc + 4` cut to 57 bits, sign-extended, moved with `S_MOV_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:121-124 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:49-55 @ e74d2436 -/
def rj_arith_s_get_pc_i64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  return Scalar.out [.mask "d" (Scalar.getPcI64 (← f.word "pc" 64))]

/-- `S_MOVRELS_B32`: `d = a[a_base + m0]` from the register file `a` of `a_count` words (register 0
when out of range).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:47-58 @ e74d2436 -/
def rj_arith_s_movrels_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let count ← f.word "a_count" 32
  let a ← Scalar.readFile f "a" count
  let r := Scalar.movrelsB32 a count (← f.word "a_base" 32) (← f.word "m0" 32)
  return Scalar.out [.mask "d" r]

/-- `S_MOVRELS_B64`: the register pair at `a_base + (m0 & ~1)`, low word at the lower index
(register 0 and its successor when out of range).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:62-73 @ e74d2436 -/
def rj_arith_s_movrels_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let count ← f.word "a_count" 32
  let a ← Scalar.readFile f "a" count
  let r := Scalar.movrelsB64 a count (← f.word "a_base" 32) (← f.word "m0" 32)
  return Scalar.out [.mask "d" r]

/-- `S_MOVRELD_B32`: `d[d_base + m0] = a` in the register file `d` of `d_count` words, discarded
when out of range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:77-90 @ e74d2436 -/
def rj_arith_s_movreld_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let count ← f.word "d_count" 32
  let d ← Scalar.readFile f "d" count
  let r := Scalar.movreldB32 d (← f.word "a" 32) count (← f.word "d_base" 32) (← f.word "m0" 32)
  return Scalar.out [Scalar.wordsOut "d" r]

/-- `S_MOVRELD_B64`: the low and high words of `a` to `d[d_base + (m0 & ~1)]` and the next register,
discarded when out of range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:94-109 @ e74d2436 -/
def rj_arith_s_movreld_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let count ← f.word "d_count" 32
  let d ← Scalar.readFile f "d" count
  let r := Scalar.movreldB64 d (← f.word "a" 64) count (← f.word "d_base" 32) (← f.word "m0" 32)
  return Scalar.out [Scalar.wordsOut "d" r]

/-- `S_MOVRELSD_2_B32`: `d[d_base + m0[25:16]] = a[a_base + m0[9:0]]`, discarded when the
destination is out of range.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:113-128 @ e74d2436 -/
def rj_arith_s_movrelsd_2_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let dCount ← f.word "d_count" 32
  let aCount ← f.word "a_count" 32
  let d ← Scalar.readFile f "d" dCount
  let a ← Scalar.readFile f "a" aCount
  let r := Scalar.movrelsd2B32 d a dCount aCount (← f.word "d_base" 32) (← f.word "a_base" 32)
    (← f.word "m0" 32)
  return Scalar.out [Scalar.wordsOut "d" r]

/-- `S_AND_SAVEEXEC_B32`: EXEC = `exec & a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:38-46 @ e74d2436 -/
def rj_arith_s_and_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_SAVEEXEC_B64`: EXEC = `exec & a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:184-192 @ e74d2436 -/
def rj_arith_s_and_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_SAVEEXEC_B32`: EXEC = `exec | a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:50-58 @ e74d2436 -/
def rj_arith_s_or_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_SAVEEXEC_B64`: EXEC = `exec | a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:196-204 @ e74d2436 -/
def rj_arith_s_or_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_XOR_SAVEEXEC_B32`: EXEC = `exec ^ a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:62-70 @ e74d2436 -/
def rj_arith_s_xor_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xorSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_XOR_SAVEEXEC_B64`: EXEC = `exec ^ a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:208-216 @ e74d2436 -/
def rj_arith_s_xor_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xorSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_NAND_SAVEEXEC_B32`: EXEC = `~(exec & a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:74-82 @ e74d2436 -/
def rj_arith_s_nand_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.nandSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_NAND_SAVEEXEC_B64`: EXEC = `~(exec & a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:220-228 @ e74d2436 -/
def rj_arith_s_nand_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.nandSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_NOR_SAVEEXEC_B32`: EXEC = `~(exec | a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:86-94 @ e74d2436 -/
def rj_arith_s_nor_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.norSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_NOR_SAVEEXEC_B64`: EXEC = `~(exec | a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:232-240 @ e74d2436 -/
def rj_arith_s_nor_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.norSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_XNOR_SAVEEXEC_B32`: EXEC = `~(exec ^ a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:98-106 @ e74d2436 -/
def rj_arith_s_xnor_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xnorSaveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_XNOR_SAVEEXEC_B64`: EXEC = `~(exec ^ a)`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:244-252 @ e74d2436 -/
def rj_arith_s_xnor_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.xnorSaveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT0_SAVEEXEC_B32`: EXEC = `exec & ~a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:110-119 @ e74d2436 -/
def rj_arith_s_and_not0_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Saveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT0_SAVEEXEC_B64`: EXEC = `exec & ~a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:256-265 @ e74d2436 -/
def rj_arith_s_and_not0_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_NOT0_SAVEEXEC_B32`: EXEC = `exec | ~a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:123-131 @ e74d2436 -/
def rj_arith_s_or_not0_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot0Saveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_NOT0_SAVEEXEC_B64`: EXEC = `exec | ~a`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:269-277 @ e74d2436 -/
def rj_arith_s_or_not0_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot0Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT1_SAVEEXEC_B32`: EXEC = `a & ~exec`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:135-144 @ e74d2436 -/
def rj_arith_s_and_not1_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Saveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT1_SAVEEXEC_B64`: EXEC = `a & ~exec`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:281-290 @ e74d2436 -/
def rj_arith_s_and_not1_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_NOT1_SAVEEXEC_B32`: EXEC = `a | ~exec`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:148-156 @ e74d2436 -/
def rj_arith_s_or_not1_saveexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1Saveexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_OR_NOT1_SAVEEXEC_B64`: EXEC = `a | ~exec`, `d` = the incoming EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:294-302 @ e74d2436 -/
def rj_arith_s_or_not1_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT0_WREXEC_B32`: EXEC = `exec & ~a`, `d` = the new EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:160-168 @ e74d2436 -/
def rj_arith_s_and_not0_wrexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Wrexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT0_WREXEC_B64`: EXEC = `exec & ~a`, `d` = the new EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:306-314 @ e74d2436 -/
def rj_arith_s_and_not0_wrexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Wrexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT1_WREXEC_B32`: EXEC = `a & ~exec`, `d` = the new EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:172-180 @ e74d2436 -/
def rj_arith_s_and_not1_wrexec_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Wrexec (← f.word "a" 32) (← f.exec 32)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_AND_NOT1_WREXEC_B64`: EXEC = `a & ~exec`, `d` = the new EXEC, SCC is `new EXEC != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:318-326 @ e74d2436 -/
def rj_arith_s_and_not1_wrexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Wrexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ANDN1_SAVEEXEC_B64` (CDNA spelling): `S_AND_NOT0_SAVEEXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:329-332 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:256-265 @ e74d2436 -/
def rj_arith_s_andn1_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ANDN2_SAVEEXEC_B64` (CDNA spelling): `S_AND_NOT1_SAVEEXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:335-338 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:281-290 @ e74d2436 -/
def rj_arith_s_andn2_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ORN1_SAVEEXEC_B64` (CDNA spelling): `S_OR_NOT0_SAVEEXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:341-344 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:269-277 @ e74d2436 -/
def rj_arith_s_orn1_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot0Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ORN2_SAVEEXEC_B64` (CDNA spelling): `S_OR_NOT1_SAVEEXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:347-350 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:294-302 @ e74d2436 -/
def rj_arith_s_orn2_saveexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.orNot1Saveexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ANDN1_WREXEC_B64` (CDNA spelling): `S_AND_NOT0_WREXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:353-356 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:306-314 @ e74d2436 -/
def rj_arith_s_andn1_wrexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot0Wrexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_ANDN2_WREXEC_B64` (CDNA spelling): `S_AND_NOT1_WREXEC_B64`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:359-362 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:318-326 @ e74d2436 -/
def rj_arith_s_andn2_wrexec_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  let r := Scalar.andNot1Wrexec (← f.word "a" 64) (← f.exec 64)
  return Scalar.out (Scalar.execOuts (f.isNull "exec") r)

/-- `S_PACK_LL_B32_B16`: `d = {b[15:0], a[15:0]}`. Accepts (and ignores) the input and output flush
controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:44-59 @ e74d2436 -/
def rj_arith_s_pack_ll_b32_b16 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  return Scalar.out [.mask "d" (Scalar.packLL (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_PACK_LH_B32_B16`: `d = {b[31:16], a[15:0]}`. Accepts (and ignores) the input and output flush
controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:63-78 @ e74d2436 -/
def rj_arith_s_pack_lh_b32_b16 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  return Scalar.out [.mask "d" (Scalar.packLH (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_PACK_HL_B32_B16`: `d = {b[15:0], a[31:16]}`. Accepts (and ignores) the input and output flush
controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:82-97 @ e74d2436 -/
def rj_arith_s_pack_hl_b32_b16 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  return Scalar.out [.mask "d" (Scalar.packHL (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_PACK_HH_B32_B16`: `d = {b[31:16], a[31:16]}`. Accepts (and ignores) the input and output
flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:101-116 @ e74d2436 -/
def rj_arith_s_pack_hh_b32_b16 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  return Scalar.out [.mask "d" (Scalar.packHH (← f.word "a" 32) (← f.word "b" 32))]

/-- `S_BITREPLICATE_B64_B32`: every bit of `a` doubled. Accepts (and ignores) the input and output
flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:120-141 @ e74d2436 -/
def rj_arith_s_bitreplicate_b64_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  return Scalar.out [.mask "d" (Scalar.bitreplicate (← f.word "a" 32))]

/-- `S_CSELECT_B32`: `a` when `input_scc[0]` is set, else `b`. Accepts (and ignores) the input and
output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:145-160 @ e74d2436 -/
def rj_arith_s_cselect_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.cselect (← f.word "a" 32) (← f.word "b" 32) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r]

/-- `S_CSELECT_B64`: `a` when `input_scc[0]` is set, else `b`. Accepts (and ignores) the input and
output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:164-179 @ e74d2436 -/
def rj_arith_s_cselect_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.cselect (← f.word "a" 64) (← f.word "b" 64) (← f.word "input_scc" 32)
  return Scalar.out [.mask "d" r]

/-- `S_QUADMASK_B32`: one bit per quad of `a` that has a set bit; SCC is `d != 0`. Accepts (and
ignores) the input and output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:183-200 @ e74d2436 -/
def rj_arith_s_quadmask_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.quadmask (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_QUADMASK_B64`: one bit per quad of `a` that has a set bit; SCC is `d != 0`. Accepts (and
ignores) the input and output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:204-221 @ e74d2436 -/
def rj_arith_s_quadmask_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.quadmask (← f.word "a" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_WQM_B32`: every quad of `a` with a set bit becomes all ones; SCC is `d != 0`. Accepts (and
ignores) the input and output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:225-242 @ e74d2436 -/
def rj_arith_s_wqm_b32 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.wqm (← f.word "a" 32)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_WQM_B64`: every quad of `a` with a set bit becomes all ones; SCC is `d != 0`. Accepts (and
ignores) the input and output flush controls of `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:246-263 @ e74d2436 -/
def rj_arith_s_wqm_b64 : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags) Scalar.packFpFlags
  let r := Scalar.wqm (← f.word "a" 64)
  return Scalar.out [.mask "d" r.1, .mask "scc" r.2]

/-- `S_ROUND_MODE`: MODE[3:0] = `immediate[3:0]`, other MODE bits kept; a null `mode` opts out.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:34-41 @ e74d2436 -/
def rj_arith_s_round_mode : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  if f.isNull "mode" then return Scalar.out []
  let r := Scalar.roundMode (← f.word "immediate" 16) (← f.word "mode" 32)
  return Scalar.out [.mask "mode" r]

/-- `S_DENORM_MODE`: MODE[7:4] = `immediate[3:0]`, other MODE bits kept; a null `mode` opts out.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:45-52 @ e74d2436 -/
def rj_arith_s_denorm_mode : Mirror := fun f => do
  Scalar.prologue f.flags (← f.instructionFlags)
  if f.isNull "mode" then return Scalar.out []
  let r := Scalar.denormMode (← f.word "immediate" 16) (← f.word "mode" 32)
  return Scalar.out [.mask "mode" r]

/-! ## Complete frames

On complete frames (`Frame.complete`, every operand present and non-null) each mirror is
`Scalar.prologue` followed by its kernel. -/

theorem rj_arith_s_add_co_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_add_co_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_add_co_u32]

theorem rj_arith_s_sub_co_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_sub_co_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_sub_co_u32]

theorem rj_arith_s_add_co_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_add_co_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_add_co_i32]

theorem rj_arith_s_sub_co_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_sub_co_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_sub_co_i32]

theorem rj_arith_s_add_co_ci_u32_eq (flags inst : BitVec 64) (d a b input_scc scc : BitVec 32) :
    rj_arith_s_add_co_ci_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc),
       ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoCiU32 a b input_scc
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_add_co_ci_u32]

theorem rj_arith_s_sub_co_ci_u32_eq (flags inst : BitVec 64) (d a b input_scc scc : BitVec 32) :
    rj_arith_s_sub_co_ci_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc),
       ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoCiU32 a b input_scc
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_sub_co_ci_u32]

theorem rj_arith_s_abs_i32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_abs_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.absI32 a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_abs_i32]

theorem rj_arith_s_absdiff_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_absdiff_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.absdiffI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_absdiff_i32]

theorem rj_arith_s_min_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_min_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.minI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_min_i32]

theorem rj_arith_s_min_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_min_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.minU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_min_u32]

theorem rj_arith_s_max_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_max_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.maxI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_max_i32]

theorem rj_arith_s_max_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_max_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.maxU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_max_u32]

theorem rj_arith_s_mul_i32_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_mul_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mulI32 a b)])) := by
  frame_simp [rj_arith_s_mul_i32]

theorem rj_arith_s_mul_hi_u32_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_mul_hi_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mulHiU32 a b)])) := by
  frame_simp [rj_arith_s_mul_hi_u32]

theorem rj_arith_s_mul_hi_i32_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_mul_hi_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mulHiI32 a b)])) := by
  frame_simp [rj_arith_s_mul_hi_i32]

theorem rj_arith_s_add_nc_u64_eq (flags inst : BitVec 64) (d a b : BitVec 64) :
    rj_arith_s_add_nc_u64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.addNcU64 a b)])) := by
  frame_simp [rj_arith_s_add_nc_u64]

theorem rj_arith_s_sub_nc_u64_eq (flags inst : BitVec 64) (d a b : BitVec 64) :
    rj_arith_s_sub_nc_u64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.subNcU64 a b)])) := by
  frame_simp [rj_arith_s_sub_nc_u64]

theorem rj_arith_s_mul_u64_eq (flags inst : BitVec 64) (d a b : BitVec 64) :
    rj_arith_s_mul_u64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mulU64 a b)])) := by
  frame_simp [rj_arith_s_mul_u64]

theorem rj_arith_s_addk_co_i32_eq (flags inst : BitVec 64) (d scc : BitVec 32)
    (immediate : BitVec 16) :
    rj_arith_s_addk_co_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("immediate", .ofWord immediate), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addkCoI32 d immediate
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_addk_co_i32]

theorem rj_arith_s_mulk_i32_eq (flags inst : BitVec 64) (d : BitVec 32) (immediate : BitVec 16) :
    rj_arith_s_mulk_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("immediate", .ofWord immediate)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mulkI32 d immediate)])) := by
  frame_simp [rj_arith_s_mulk_i32]

theorem rj_arith_s_sext_i32_i8_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_sext_i32_i8 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.sextI32I8 a)])) := by
  frame_simp [rj_arith_s_sext_i32_i8]

theorem rj_arith_s_sext_i32_i16_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_sext_i32_i16 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.sextI32I16 a)])) := by
  frame_simp [rj_arith_s_sext_i32_i16]

theorem rj_arith_s_add_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_add_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_add_u32]

theorem rj_arith_s_sub_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_sub_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoU32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_sub_u32]

theorem rj_arith_s_add_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_add_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_add_i32]

theorem rj_arith_s_sub_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_sub_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoI32 a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_sub_i32]

theorem rj_arith_s_addc_u32_eq (flags inst : BitVec 64) (d a b input_scc scc : BitVec 32) :
    rj_arith_s_addc_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc),
       ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addCoCiU32 a b input_scc
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_addc_u32]

theorem rj_arith_s_subb_u32_eq (flags inst : BitVec 64) (d a b input_scc scc : BitVec 32) :
    rj_arith_s_subb_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc),
       ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.subCoCiU32 a b input_scc
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_subb_u32]

theorem rj_arith_s_addk_i32_eq (flags inst : BitVec 64) (d scc : BitVec 32)
    (immediate : BitVec 16) :
    rj_arith_s_addk_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("immediate", .ofWord immediate), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.addkCoI32 d immediate
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_addk_i32]

theorem rj_arith_s_and_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_and_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_and_b32]

theorem rj_arith_s_and_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_and_b64]

theorem rj_arith_s_or_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_or_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_or_b32]

theorem rj_arith_s_or_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_or_b64]

theorem rj_arith_s_xor_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_xor_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_xor_b32]

theorem rj_arith_s_xor_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xor_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_xor_b64]

theorem rj_arith_s_nand_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_nand_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_nand_b32]

theorem rj_arith_s_nand_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nand_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_nand_b64]

theorem rj_arith_s_nor_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_nor_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_nor_b32]

theorem rj_arith_s_nor_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nor_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_nor_b64]

theorem rj_arith_s_xnor_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_xnor_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_xnor_b32]

theorem rj_arith_s_xnor_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xnor_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorB a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_xnor_b64]

theorem rj_arith_s_and_not1_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_and_not1_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_and_not1_b32]

theorem rj_arith_s_and_not1_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not1_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_and_not1_b64]

theorem rj_arith_s_or_not1_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_or_not1_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_or_not1_b32]

theorem rj_arith_s_or_not1_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_not1_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_or_not1_b64]

theorem rj_arith_s_not_b32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_not_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.notB a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_not_b32]

theorem rj_arith_s_not_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_not_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.notB a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_not_b64]

theorem rj_arith_s_brev_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_brev_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.brevB32 a)])) := by
  frame_simp [rj_arith_s_brev_b32]

theorem rj_arith_s_brev_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) :
    rj_arith_s_brev_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.brevB64 a)])) := by
  frame_simp [rj_arith_s_brev_b64]

theorem rj_arith_s_andn2_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_andn2_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_andn2_b32]

theorem rj_arith_s_orn2_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_orn2_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_orn2_b32]

theorem rj_arith_s_andn2_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn2_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_andn2_b64]

theorem rj_arith_s_orn2_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_orn2_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1B a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_orn2_b64]

theorem rj_arith_s_bcnt0_i32_b32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_bcnt0_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bcnt0B32 a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bcnt0_i32_b32]

theorem rj_arith_s_bcnt0_i32_b64_eq (flags inst : BitVec 64) (d scc : BitVec 32) (a : BitVec 64) :
    rj_arith_s_bcnt0_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bcnt0B64 a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bcnt0_i32_b64]

theorem rj_arith_s_bcnt1_i32_b32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_bcnt1_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bcnt1B32 a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bcnt1_i32_b32]

theorem rj_arith_s_bcnt1_i32_b64_eq (flags inst : BitVec 64) (d scc : BitVec 32) (a : BitVec 64) :
    rj_arith_s_bcnt1_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bcnt1B64 a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bcnt1_i32_b64]

theorem rj_arith_s_ctz_i32_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_ctz_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ctz a)])) := by
  frame_simp [rj_arith_s_ctz_i32_b32]

theorem rj_arith_s_ctz_i32_b64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_ctz_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ctz a)])) := by
  frame_simp [rj_arith_s_ctz_i32_b64]

theorem rj_arith_s_clz_i32_u32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_clz_i32_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clz a)])) := by
  frame_simp [rj_arith_s_clz_i32_u32]

theorem rj_arith_s_clz_i32_u64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_clz_i32_u64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clz a)])) := by
  frame_simp [rj_arith_s_clz_i32_u64]

theorem rj_arith_s_cls_i32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_cls_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clsI32 a)])) := by
  frame_simp [rj_arith_s_cls_i32]

theorem rj_arith_s_cls_i32_i64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_cls_i32_i64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clsI32I64 a)])) := by
  frame_simp [rj_arith_s_cls_i32_i64]

theorem rj_arith_s_ff0_i32_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_ff0_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ff0 a)])) := by
  frame_simp [rj_arith_s_ff0_i32_b32]

theorem rj_arith_s_ff0_i32_b64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_ff0_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ff0 a)])) := by
  frame_simp [rj_arith_s_ff0_i32_b64]

theorem rj_arith_s_ff1_i32_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_ff1_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ctz a)])) := by
  frame_simp [rj_arith_s_ff1_i32_b32]

theorem rj_arith_s_ff1_i32_b64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_ff1_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.ctz a)])) := by
  frame_simp [rj_arith_s_ff1_i32_b64]

theorem rj_arith_s_flbit_i32_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_flbit_i32_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clz a)])) := by
  frame_simp [rj_arith_s_flbit_i32_b32]

theorem rj_arith_s_flbit_i32_b64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_flbit_i32_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clz a)])) := by
  frame_simp [rj_arith_s_flbit_i32_b64]

theorem rj_arith_s_flbit_i32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_flbit_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clsI32 a)])) := by
  frame_simp [rj_arith_s_flbit_i32]

theorem rj_arith_s_flbit_i32_i64_eq (flags inst : BitVec 64) (d : BitVec 32) (a : BitVec 64) :
    rj_arith_s_flbit_i32_i64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.clsI32I64 a)])) := by
  frame_simp [rj_arith_s_flbit_i32_i64]

theorem rj_arith_s_bfe_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_bfe_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bfeU a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bfe_u32]

theorem rj_arith_s_bfe_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_bfe_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bfeI a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bfe_i32]

theorem rj_arith_s_bfe_u64_eq (flags inst : BitVec 64) (d a : BitVec 64) (b scc : BitVec 32) :
    rj_arith_s_bfe_u64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bfeU a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bfe_u64]

theorem rj_arith_s_bfe_i64_eq (flags inst : BitVec 64) (d a : BitVec 64) (b scc : BitVec 32) :
    rj_arith_s_bfe_i64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.bfeI a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_bfe_i64]

theorem rj_arith_s_bfm_b32_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_bfm_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bfmB32 a b)])) := by
  frame_simp [rj_arith_s_bfm_b32]

theorem rj_arith_s_bfm_b64_eq (flags inst : BitVec 64) (d : BitVec 64) (a b : BitVec 32) :
    rj_arith_s_bfm_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bfmB64 a b)])) := by
  frame_simp [rj_arith_s_bfm_b64]

theorem rj_arith_s_bitset0_b32_eq (flags inst : BitVec 64) (d b : BitVec 32) :
    rj_arith_s_bitset0_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bitset0 d b)])) := by
  frame_simp [rj_arith_s_bitset0_b32]

theorem rj_arith_s_bitset0_b64_eq (flags inst : BitVec 64) (d : BitVec 64) (b : BitVec 32) :
    rj_arith_s_bitset0_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bitset0 d b)])) := by
  frame_simp [rj_arith_s_bitset0_b64]

theorem rj_arith_s_bitset1_b32_eq (flags inst : BitVec 64) (d b : BitVec 32) :
    rj_arith_s_bitset1_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bitset1 d b)])) := by
  frame_simp [rj_arith_s_bitset1_b32]

theorem rj_arith_s_bitset1_b64_eq (flags inst : BitVec 64) (d : BitVec 64) (b : BitVec 32) :
    rj_arith_s_bitset1_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.bitset1 d b)])) := by
  frame_simp [rj_arith_s_bitset1_b64]

theorem rj_arith_s_lshl_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshl_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.lshl a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl_b32]

theorem rj_arith_s_lshl_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (b scc : BitVec 32) :
    rj_arith_s_lshl_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.lshl a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl_b64]

theorem rj_arith_s_lshr_b32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshr_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.lshr a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshr_b32]

theorem rj_arith_s_lshr_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (b scc : BitVec 32) :
    rj_arith_s_lshr_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.lshr a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshr_b64]

theorem rj_arith_s_ashr_i32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_ashr_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.ashr a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_ashr_i32]

theorem rj_arith_s_ashr_i64_eq (flags inst : BitVec 64) (d a : BitVec 64) (b scc : BitVec 32) :
    rj_arith_s_ashr_i64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.ashr a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_ashr_i64]

theorem rj_arith_s_lshl1_add_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshl1_add_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := (Scalar.lshlAdd 1) a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl1_add_u32]

theorem rj_arith_s_lshl2_add_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshl2_add_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := (Scalar.lshlAdd 2) a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl2_add_u32]

theorem rj_arith_s_lshl3_add_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshl3_add_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := (Scalar.lshlAdd 3) a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl3_add_u32]

theorem rj_arith_s_lshl4_add_u32_eq (flags inst : BitVec 64) (d a b scc : BitVec 32) :
    rj_arith_s_lshl4_add_u32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := (Scalar.lshlAdd 4) a b
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_lshl4_add_u32]

theorem rj_arith_s_mov_b32_eq (flags inst : BitVec 64) (d a : BitVec 32) :
    rj_arith_s_mov_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mov a)])) := by
  frame_simp [rj_arith_s_mov_b32]

theorem rj_arith_s_mov_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) :
    rj_arith_s_mov_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.mov a)])) := by
  frame_simp [rj_arith_s_mov_b64]

theorem rj_arith_s_cmov_b32_eq (flags inst : BitVec 64) (d a input_scc : BitVec 32) :
    rj_arith_s_cmov_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("input_scc", .ofWord input_scc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.cmov d a input_scc)])) := by
  frame_simp [rj_arith_s_cmov_b32]

theorem rj_arith_s_cmov_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (input_scc : BitVec 32) :
    rj_arith_s_cmov_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("input_scc", .ofWord input_scc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.cmov d a input_scc)])) := by
  frame_simp [rj_arith_s_cmov_b64]

theorem rj_arith_s_movk_i32_eq (flags inst : BitVec 64) (d : BitVec 32) (immediate : BitVec 16) :
    rj_arith_s_movk_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("immediate", .ofWord immediate)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.movkI32 immediate)])) := by
  frame_simp [rj_arith_s_movk_i32]

theorem rj_arith_s_cmovk_i32_eq (flags inst : BitVec 64) (d input_scc : BitVec 32)
    (immediate : BitVec 16) :
    rj_arith_s_cmovk_i32 (.complete flags (some inst) none
      [("d", .ofWord d), ("immediate", .ofWord immediate), ("input_scc", .ofWord input_scc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.cmovkI32 d immediate input_scc)])) := by
  frame_simp [rj_arith_s_cmovk_i32]

theorem rj_arith_s_getpc_b64_eq (flags inst : BitVec 64) (d pc : BitVec 64) :
    rj_arith_s_getpc_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("pc", .ofWord pc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.getpcB64 pc)])) := by
  frame_simp [rj_arith_s_getpc_b64]

theorem rj_arith_s_getpc_b64_gfx12_eq (flags inst : BitVec 64) (d pc : BitVec 64) :
    rj_arith_s_getpc_b64_gfx12 (.complete flags (some inst) none
      [("d", .ofWord d), ("pc", .ofWord pc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.getpcB64Gfx12 pc)])) := by
  frame_simp [rj_arith_s_getpc_b64_gfx12]

theorem rj_arith_s_get_pc_i64_eq (flags inst : BitVec 64) (d pc : BitVec 64) :
    rj_arith_s_get_pc_i64 (.complete flags (some inst) none
      [("d", .ofWord d), ("pc", .ofWord pc)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.getPcI64 pc)])) := by
  frame_simp [rj_arith_s_get_pc_i64]

theorem rj_arith_s_movrels_b32_eq (flags inst : BitVec 64) (d a_count a_base m0 : BitVec 32)
    {ka : Nat} (a : Vector (BitVec 32) ka) (ha : Scalar.fileWords a_count ≤ ka) :
    rj_arith_s_movrels_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofElems a), ("a_count", .ofWord a_count),
       ("a_base", .ofWord a_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.movrelsB32 a.toArray a_count a_base m0)])) := by
  frame_simp [rj_arith_s_movrels_b32, Scalar.readFile, Scalar.fileFrom_ofElems (hk := ha)]

theorem rj_arith_s_movrels_b64_eq (flags inst : BitVec 64) (d : BitVec 64)
    (a_count a_base m0 : BitVec 32) {ka : Nat} (a : Vector (BitVec 32) ka)
    (ha : Scalar.fileWords a_count ≤ ka) :
    rj_arith_s_movrels_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofElems a), ("a_count", .ofWord a_count),
       ("a_base", .ofWord a_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.movrelsB64 a.toArray a_count a_base m0)])) := by
  frame_simp [rj_arith_s_movrels_b64, Scalar.readFile, Scalar.fileFrom_ofElems (hk := ha)]

theorem rj_arith_s_movreld_b32_eq (flags inst : BitVec 64) (a d_count d_base m0 : BitVec 32)
    {kd : Nat} (d : Vector (BitVec 32) kd) (hd : Scalar.fileWords d_count ≤ kd) :
    rj_arith_s_movreld_b32 (.complete flags (some inst) none
      [("d", .ofElems d), ("a", .ofWord a), ("d_count", .ofWord d_count),
       ("d_base", .ofWord d_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [Scalar.wordsOut "d"
          (Scalar.movreldB32 d.toArray a d_count d_base m0)])) := by
  frame_simp [rj_arith_s_movreld_b32, Scalar.readFile, Scalar.fileFrom_ofElems (hk := hd)]

theorem rj_arith_s_movreld_b64_eq (flags inst : BitVec 64) (a : BitVec 64)
    (d_count d_base m0 : BitVec 32) {kd : Nat} (d : Vector (BitVec 32) kd)
    (hd : Scalar.fileWords d_count ≤ kd) :
    rj_arith_s_movreld_b64 (.complete flags (some inst) none
      [("d", .ofElems d), ("a", .ofWord a), ("d_count", .ofWord d_count),
       ("d_base", .ofWord d_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [Scalar.wordsOut "d"
          (Scalar.movreldB64 d.toArray a d_count d_base m0)])) := by
  frame_simp [rj_arith_s_movreld_b64, Scalar.readFile, Scalar.fileFrom_ofElems (hk := hd)]

theorem rj_arith_s_movrelsd_2_b32_eq (flags inst : BitVec 64)
    (d_count a_count d_base a_base m0 : BitVec 32) {kd : Nat} (d : Vector (BitVec 32) kd)
    (hd : Scalar.fileWords d_count ≤ kd) {ka : Nat} (a : Vector (BitVec 32) ka)
    (ha : Scalar.fileWords a_count ≤ ka) :
    rj_arith_s_movrelsd_2_b32 (.complete flags (some inst) none
      [("d", .ofElems d), ("a", .ofElems a), ("d_count", .ofWord d_count),
       ("a_count", .ofWord a_count), ("d_base", .ofWord d_base), ("a_base", .ofWord a_base),
       ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [Scalar.wordsOut "d"
          (Scalar.movrelsd2B32 d.toArray a.toArray d_count a_count d_base a_base m0)])) := by
  frame_simp [rj_arith_s_movrelsd_2_b32, Scalar.readFile, Scalar.fileFrom_ofElems (hk := hd),
    Scalar.fileFrom_ofElems (hk := ha)]

theorem rj_arith_s_and_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_and_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_and_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_or_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_or_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xor_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_xor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xor_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_xor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xor_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xor_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nand_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_nand_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nand_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nand_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_nand_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nand_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nand_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nand_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nand_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nand_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nand_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.nandSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nand_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nor_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_nor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nor_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_nor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nor_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_nor_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_nor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.norSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_nor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xnor_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_xnor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xnor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xnor_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_xnor_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xnor_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xnor_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xnor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xnor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_xnor_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_xnor_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.xnorSaveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_xnor_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_and_not0_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_and_not0_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not0_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not0_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not0_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_or_not0_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not0_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not0_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_or_not0_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not0_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not0_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_not0_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not0_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not0_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_not0_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not0_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_and_not1_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_and_not1_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not1_saveexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_or_not1_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not1_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not1_saveexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_or_not1_saveexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not1_saveexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not1_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_not1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_or_not1_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_or_not1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_or_not1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_wrexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_and_not0_wrexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_wrexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_wrexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_and_not0_wrexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_wrexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_wrexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not0_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not0_wrexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not0_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not0_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_wrexec_b32_eq (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a exec scc : BitVec 32) :
    rj_arith_s_and_not1_wrexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_wrexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_wrexec_b32_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 32)
    (d a scc : BitVec 32) :
    rj_arith_s_and_not1_wrexec_b32 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_wrexec_b32, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_wrexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not1_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_and_not1_wrexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_and_not1_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_and_not1_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn1_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn1_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn2_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn2_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn2_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn2_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn2_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn2_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_orn1_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_orn1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_orn1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_orn1_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_orn1_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot0Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_orn1_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_orn2_saveexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_orn2_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_orn2_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_orn2_saveexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_orn2_saveexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.orNot1Saveexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_orn2_saveexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn1_wrexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn1_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn1_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn1_wrexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn1_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot0Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn1_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn2_wrexec_b64_eq (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a exec : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn2_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .ofWord exec), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "exec" r.exec, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn2_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_andn2_wrexec_b64_eq_null (flags inst : BitVec 64) (exec_mask : BitVec 64)
    (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_andn2_wrexec_b64 (.complete flags (some inst) (some exec_mask.toNat)
      [("d", .ofWord d), ("a", .ofWord a), ("exec", .null), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst
        let r := Scalar.andNot1Wrexec a exec_mask
        Except.ok (Scalar.out [.mask "d" r.d, .mask "scc" r.scc])) := by
  frame_simp [rj_arith_s_andn2_wrexec_b64, Frame.isNull, Operand.ofWord, Scalar.readWord_word,
    Scalar.execOuts]

theorem rj_arith_s_pack_ll_b32_b16_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_pack_ll_b32_b16 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.packLL a b)])) := by
  frame_simp [rj_arith_s_pack_ll_b32_b16]

theorem rj_arith_s_pack_lh_b32_b16_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_pack_lh_b32_b16 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.packLH a b)])) := by
  frame_simp [rj_arith_s_pack_lh_b32_b16]

theorem rj_arith_s_pack_hl_b32_b16_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_pack_hl_b32_b16 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.packHL a b)])) := by
  frame_simp [rj_arith_s_pack_hl_b32_b16]

theorem rj_arith_s_pack_hh_b32_b16_eq (flags inst : BitVec 64) (d a b : BitVec 32) :
    rj_arith_s_pack_hh_b32_b16 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.packHH a b)])) := by
  frame_simp [rj_arith_s_pack_hh_b32_b16]

theorem rj_arith_s_bitreplicate_b64_b32_eq (flags inst : BitVec 64) (d : BitVec 64)
    (a : BitVec 32) :
    rj_arith_s_bitreplicate_b64_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.bitreplicate a)])) := by
  frame_simp [rj_arith_s_bitreplicate_b64_b32]

theorem rj_arith_s_cselect_b32_eq (flags inst : BitVec 64) (d a b input_scc : BitVec 32) :
    rj_arith_s_cselect_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.cselect a b input_scc)])) := by
  frame_simp [rj_arith_s_cselect_b32]

theorem rj_arith_s_cselect_b64_eq (flags inst : BitVec 64) (d a b : BitVec 64)
    (input_scc : BitVec 32) :
    rj_arith_s_cselect_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("b", .ofWord b), ("input_scc", .ofWord input_scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        Except.ok (Scalar.out [.mask "d" (Scalar.cselect a b input_scc)])) := by
  frame_simp [rj_arith_s_cselect_b64]

theorem rj_arith_s_quadmask_b32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_quadmask_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        let r := Scalar.quadmask a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_quadmask_b32]

theorem rj_arith_s_quadmask_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_quadmask_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        let r := Scalar.quadmask a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_quadmask_b64]

theorem rj_arith_s_wqm_b32_eq (flags inst : BitVec 64) (d a scc : BitVec 32) :
    rj_arith_s_wqm_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        let r := Scalar.wqm a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_wqm_b32]

theorem rj_arith_s_wqm_b64_eq (flags inst : BitVec 64) (d a : BitVec 64) (scc : BitVec 32) :
    rj_arith_s_wqm_b64 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofWord a), ("scc", .ofWord scc)]) =
    (do Scalar.prologue flags inst Scalar.packFpFlags
        let r := Scalar.wqm a
        Except.ok (Scalar.out [.mask "d" r.1, .mask "scc" r.2])) := by
  frame_simp [rj_arith_s_wqm_b64]

theorem rj_arith_s_round_mode_eq (flags inst : BitVec 64) (immediate : BitVec 16)
    (mode : BitVec 32) :
    rj_arith_s_round_mode (.complete flags (some inst) none
      [("immediate", .ofWord immediate), ("mode", .ofWord mode)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "mode" (Scalar.roundMode immediate mode)])) := by
  frame_simp [rj_arith_s_round_mode, Frame.isNull, Operand.ofWord, Scalar.readWord_word]

theorem rj_arith_s_round_mode_eq_null (flags inst : BitVec 64) (immediate : BitVec 16) :
    rj_arith_s_round_mode (.complete flags (some inst) none
      [("immediate", .ofWord immediate), ("mode", .null)]) =
    (fun _ => Scalar.out []) <$> Scalar.prologue flags inst := by
  frame_simp [rj_arith_s_round_mode, Frame.isNull, Operand.ofWord, Scalar.readWord_word]

theorem rj_arith_s_denorm_mode_eq (flags inst : BitVec 64) (immediate : BitVec 16)
    (mode : BitVec 32) :
    rj_arith_s_denorm_mode (.complete flags (some inst) none
      [("immediate", .ofWord immediate), ("mode", .ofWord mode)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "mode" (Scalar.denormMode immediate mode)])) := by
  frame_simp [rj_arith_s_denorm_mode, Frame.isNull, Operand.ofWord, Scalar.readWord_word]

theorem rj_arith_s_denorm_mode_eq_null (flags inst : BitVec 64) (immediate : BitVec 16) :
    rj_arith_s_denorm_mode (.complete flags (some inst) none
      [("immediate", .ofWord immediate), ("mode", .null)]) =
    (fun _ => Scalar.out []) <$> Scalar.prologue flags inst := by
  frame_simp [rj_arith_s_denorm_mode, Frame.isNull, Operand.ofWord, Scalar.readWord_word]

/-! ## Whole register files

A complete frame may hold a register file longer than the 124 registers relative moves can
reach, e.g. 128 words with `a_count = d_count = 128`: the mirrors read it whole and
`S_MOVRELD*` returns all of it. -/

example (flags inst : BitVec 64) (d a_base m0 : BitVec 32) (a : Vector (BitVec 32) 128) :
    rj_arith_s_movrels_b32 (.complete flags (some inst) none
      [("d", .ofWord d), ("a", .ofElems a), ("a_count", .ofWord (128 : BitVec 32)),
       ("a_base", .ofWord a_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [.mask "d" (Scalar.movrelsB32 a.toArray 128 a_base m0)])) :=
  rj_arith_s_movrels_b32_eq flags inst d 128 a_base m0 a (by decide)

example (flags inst : BitVec 64) (a : BitVec 64) (d_base m0 : BitVec 32)
    (d : Vector (BitVec 32) 128) :
    rj_arith_s_movreld_b64 (.complete flags (some inst) none
      [("d", .ofElems d), ("a", .ofWord a), ("d_count", .ofWord (128 : BitVec 32)),
       ("d_base", .ofWord d_base), ("m0", .ofWord m0)]) =
    (do Scalar.prologue flags inst
        Except.ok (Scalar.out [Scalar.wordsOut "d"
          (Scalar.movreldB64 d.toArray a 128 d_base m0)])) :=
  rj_arith_s_movreld_b64_eq flags inst a 128 d_base m0 d (by decide)

/-- On a 128-word file holding `i` in register `i`, TTMP15 (register 123) is reachable from
base 108 but not from base 100, whose region ends at 108 (the read falls back to register 0).
-/
example : let file := ((List.range 128).map (BitVec.ofNat 32)).toArray
    Scalar.movrelsB32 file 128 108 15 = 123 ∧ Scalar.movrelsB32 file 128 100 23 = 0 ∧
      (Scalar.movreldB32 file 0xdead 128 108 15).size = 128 := by
  decide +kernel

/-! ## Exactness

Every output of a scalar integer entry point is an integer word or register file, so every
successful result allows only its representative (`MirrorOut.allowed_exact`). -/

theorem rj_arith_s_add_co_u32_exact :
    ∀ f out, rj_arith_s_add_co_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_co_u32

theorem rj_arith_s_sub_co_u32_exact :
    ∀ f out, rj_arith_s_sub_co_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_co_u32

theorem rj_arith_s_add_co_i32_exact :
    ∀ f out, rj_arith_s_add_co_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_co_i32

theorem rj_arith_s_sub_co_i32_exact :
    ∀ f out, rj_arith_s_sub_co_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_co_i32

theorem rj_arith_s_add_co_ci_u32_exact :
    ∀ f out, rj_arith_s_add_co_ci_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_co_ci_u32

theorem rj_arith_s_sub_co_ci_u32_exact :
    ∀ f out, rj_arith_s_sub_co_ci_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_co_ci_u32

theorem rj_arith_s_abs_i32_exact :
    ∀ f out, rj_arith_s_abs_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_abs_i32

theorem rj_arith_s_absdiff_i32_exact :
    ∀ f out, rj_arith_s_absdiff_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_absdiff_i32

theorem rj_arith_s_min_i32_exact :
    ∀ f out, rj_arith_s_min_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_min_i32

theorem rj_arith_s_min_u32_exact :
    ∀ f out, rj_arith_s_min_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_min_u32

theorem rj_arith_s_max_i32_exact :
    ∀ f out, rj_arith_s_max_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_max_i32

theorem rj_arith_s_max_u32_exact :
    ∀ f out, rj_arith_s_max_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_max_u32

theorem rj_arith_s_mul_i32_exact :
    ∀ f out, rj_arith_s_mul_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mul_i32

theorem rj_arith_s_mul_hi_u32_exact :
    ∀ f out, rj_arith_s_mul_hi_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mul_hi_u32

theorem rj_arith_s_mul_hi_i32_exact :
    ∀ f out, rj_arith_s_mul_hi_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mul_hi_i32

theorem rj_arith_s_add_nc_u64_exact :
    ∀ f out, rj_arith_s_add_nc_u64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_nc_u64

theorem rj_arith_s_sub_nc_u64_exact :
    ∀ f out, rj_arith_s_sub_nc_u64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_nc_u64

theorem rj_arith_s_mul_u64_exact :
    ∀ f out, rj_arith_s_mul_u64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mul_u64

theorem rj_arith_s_addk_co_i32_exact :
    ∀ f out, rj_arith_s_addk_co_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_addk_co_i32

theorem rj_arith_s_mulk_i32_exact :
    ∀ f out, rj_arith_s_mulk_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mulk_i32

theorem rj_arith_s_sext_i32_i8_exact :
    ∀ f out, rj_arith_s_sext_i32_i8 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sext_i32_i8

theorem rj_arith_s_sext_i32_i16_exact :
    ∀ f out, rj_arith_s_sext_i32_i16 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sext_i32_i16

theorem rj_arith_s_add_u32_exact :
    ∀ f out, rj_arith_s_add_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_u32

theorem rj_arith_s_sub_u32_exact :
    ∀ f out, rj_arith_s_sub_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_u32

theorem rj_arith_s_add_i32_exact :
    ∀ f out, rj_arith_s_add_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_add_i32

theorem rj_arith_s_sub_i32_exact :
    ∀ f out, rj_arith_s_sub_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_sub_i32

theorem rj_arith_s_addc_u32_exact :
    ∀ f out, rj_arith_s_addc_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_addc_u32

theorem rj_arith_s_subb_u32_exact :
    ∀ f out, rj_arith_s_subb_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_subb_u32

theorem rj_arith_s_addk_i32_exact :
    ∀ f out, rj_arith_s_addk_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_addk_i32

theorem rj_arith_s_and_b32_exact :
    ∀ f out, rj_arith_s_and_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_b32

theorem rj_arith_s_and_b64_exact :
    ∀ f out, rj_arith_s_and_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_b64

theorem rj_arith_s_or_b32_exact :
    ∀ f out, rj_arith_s_or_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_b32

theorem rj_arith_s_or_b64_exact :
    ∀ f out, rj_arith_s_or_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_b64

theorem rj_arith_s_xor_b32_exact :
    ∀ f out, rj_arith_s_xor_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xor_b32

theorem rj_arith_s_xor_b64_exact :
    ∀ f out, rj_arith_s_xor_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xor_b64

theorem rj_arith_s_nand_b32_exact :
    ∀ f out, rj_arith_s_nand_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nand_b32

theorem rj_arith_s_nand_b64_exact :
    ∀ f out, rj_arith_s_nand_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nand_b64

theorem rj_arith_s_nor_b32_exact :
    ∀ f out, rj_arith_s_nor_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nor_b32

theorem rj_arith_s_nor_b64_exact :
    ∀ f out, rj_arith_s_nor_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nor_b64

theorem rj_arith_s_xnor_b32_exact :
    ∀ f out, rj_arith_s_xnor_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xnor_b32

theorem rj_arith_s_xnor_b64_exact :
    ∀ f out, rj_arith_s_xnor_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xnor_b64

theorem rj_arith_s_and_not1_b32_exact :
    ∀ f out, rj_arith_s_and_not1_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_b32

theorem rj_arith_s_and_not1_b64_exact :
    ∀ f out, rj_arith_s_and_not1_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_b64

theorem rj_arith_s_or_not1_b32_exact :
    ∀ f out, rj_arith_s_or_not1_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not1_b32

theorem rj_arith_s_or_not1_b64_exact :
    ∀ f out, rj_arith_s_or_not1_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not1_b64

theorem rj_arith_s_not_b32_exact :
    ∀ f out, rj_arith_s_not_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_not_b32

theorem rj_arith_s_not_b64_exact :
    ∀ f out, rj_arith_s_not_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_not_b64

theorem rj_arith_s_brev_b32_exact :
    ∀ f out, rj_arith_s_brev_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_brev_b32

theorem rj_arith_s_brev_b64_exact :
    ∀ f out, rj_arith_s_brev_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_brev_b64

theorem rj_arith_s_andn2_b32_exact :
    ∀ f out, rj_arith_s_andn2_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn2_b32

theorem rj_arith_s_orn2_b32_exact :
    ∀ f out, rj_arith_s_orn2_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_orn2_b32

theorem rj_arith_s_andn2_b64_exact :
    ∀ f out, rj_arith_s_andn2_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn2_b64

theorem rj_arith_s_orn2_b64_exact :
    ∀ f out, rj_arith_s_orn2_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_orn2_b64

theorem rj_arith_s_bcnt0_i32_b32_exact :
    ∀ f out, rj_arith_s_bcnt0_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bcnt0_i32_b32

theorem rj_arith_s_bcnt0_i32_b64_exact :
    ∀ f out, rj_arith_s_bcnt0_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bcnt0_i32_b64

theorem rj_arith_s_bcnt1_i32_b32_exact :
    ∀ f out, rj_arith_s_bcnt1_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bcnt1_i32_b32

theorem rj_arith_s_bcnt1_i32_b64_exact :
    ∀ f out, rj_arith_s_bcnt1_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bcnt1_i32_b64

theorem rj_arith_s_ctz_i32_b32_exact :
    ∀ f out, rj_arith_s_ctz_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ctz_i32_b32

theorem rj_arith_s_ctz_i32_b64_exact :
    ∀ f out, rj_arith_s_ctz_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ctz_i32_b64

theorem rj_arith_s_clz_i32_u32_exact :
    ∀ f out, rj_arith_s_clz_i32_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_clz_i32_u32

theorem rj_arith_s_clz_i32_u64_exact :
    ∀ f out, rj_arith_s_clz_i32_u64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_clz_i32_u64

theorem rj_arith_s_cls_i32_exact :
    ∀ f out, rj_arith_s_cls_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cls_i32

theorem rj_arith_s_cls_i32_i64_exact :
    ∀ f out, rj_arith_s_cls_i32_i64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cls_i32_i64

theorem rj_arith_s_ff0_i32_b32_exact :
    ∀ f out, rj_arith_s_ff0_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ff0_i32_b32

theorem rj_arith_s_ff0_i32_b64_exact :
    ∀ f out, rj_arith_s_ff0_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ff0_i32_b64

theorem rj_arith_s_ff1_i32_b32_exact :
    ∀ f out, rj_arith_s_ff1_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ff1_i32_b32

theorem rj_arith_s_ff1_i32_b64_exact :
    ∀ f out, rj_arith_s_ff1_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ff1_i32_b64

theorem rj_arith_s_flbit_i32_b32_exact :
    ∀ f out, rj_arith_s_flbit_i32_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_flbit_i32_b32

theorem rj_arith_s_flbit_i32_b64_exact :
    ∀ f out, rj_arith_s_flbit_i32_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_flbit_i32_b64

theorem rj_arith_s_flbit_i32_exact :
    ∀ f out, rj_arith_s_flbit_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_flbit_i32

theorem rj_arith_s_flbit_i32_i64_exact :
    ∀ f out, rj_arith_s_flbit_i32_i64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_flbit_i32_i64

theorem rj_arith_s_bfe_u32_exact :
    ∀ f out, rj_arith_s_bfe_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfe_u32

theorem rj_arith_s_bfe_i32_exact :
    ∀ f out, rj_arith_s_bfe_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfe_i32

theorem rj_arith_s_bfe_u64_exact :
    ∀ f out, rj_arith_s_bfe_u64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfe_u64

theorem rj_arith_s_bfe_i64_exact :
    ∀ f out, rj_arith_s_bfe_i64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfe_i64

theorem rj_arith_s_bfm_b32_exact :
    ∀ f out, rj_arith_s_bfm_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfm_b32

theorem rj_arith_s_bfm_b64_exact :
    ∀ f out, rj_arith_s_bfm_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bfm_b64

theorem rj_arith_s_bitset0_b32_exact :
    ∀ f out, rj_arith_s_bitset0_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bitset0_b32

theorem rj_arith_s_bitset0_b64_exact :
    ∀ f out, rj_arith_s_bitset0_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bitset0_b64

theorem rj_arith_s_bitset1_b32_exact :
    ∀ f out, rj_arith_s_bitset1_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bitset1_b32

theorem rj_arith_s_bitset1_b64_exact :
    ∀ f out, rj_arith_s_bitset1_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bitset1_b64

theorem rj_arith_s_lshl_b32_exact :
    ∀ f out, rj_arith_s_lshl_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl_b32

theorem rj_arith_s_lshl_b64_exact :
    ∀ f out, rj_arith_s_lshl_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl_b64

theorem rj_arith_s_lshr_b32_exact :
    ∀ f out, rj_arith_s_lshr_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshr_b32

theorem rj_arith_s_lshr_b64_exact :
    ∀ f out, rj_arith_s_lshr_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshr_b64

theorem rj_arith_s_ashr_i32_exact :
    ∀ f out, rj_arith_s_ashr_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ashr_i32

theorem rj_arith_s_ashr_i64_exact :
    ∀ f out, rj_arith_s_ashr_i64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_ashr_i64

theorem rj_arith_s_lshl1_add_u32_exact :
    ∀ f out, rj_arith_s_lshl1_add_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl1_add_u32

theorem rj_arith_s_lshl2_add_u32_exact :
    ∀ f out, rj_arith_s_lshl2_add_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl2_add_u32

theorem rj_arith_s_lshl3_add_u32_exact :
    ∀ f out, rj_arith_s_lshl3_add_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl3_add_u32

theorem rj_arith_s_lshl4_add_u32_exact :
    ∀ f out, rj_arith_s_lshl4_add_u32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_lshl4_add_u32

theorem rj_arith_s_mov_b32_exact :
    ∀ f out, rj_arith_s_mov_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mov_b32

theorem rj_arith_s_mov_b64_exact :
    ∀ f out, rj_arith_s_mov_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_mov_b64

theorem rj_arith_s_cmov_b32_exact :
    ∀ f out, rj_arith_s_cmov_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cmov_b32

theorem rj_arith_s_cmov_b64_exact :
    ∀ f out, rj_arith_s_cmov_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cmov_b64

theorem rj_arith_s_movk_i32_exact :
    ∀ f out, rj_arith_s_movk_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movk_i32

theorem rj_arith_s_cmovk_i32_exact :
    ∀ f out, rj_arith_s_cmovk_i32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cmovk_i32

theorem rj_arith_s_getpc_b64_exact :
    ∀ f out, rj_arith_s_getpc_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_getpc_b64

theorem rj_arith_s_getpc_b64_gfx12_exact :
    ∀ f out, rj_arith_s_getpc_b64_gfx12 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_getpc_b64_gfx12

theorem rj_arith_s_get_pc_i64_exact :
    ∀ f out, rj_arith_s_get_pc_i64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_get_pc_i64

theorem rj_arith_s_movrels_b32_exact :
    ∀ f out, rj_arith_s_movrels_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movrels_b32

theorem rj_arith_s_movrels_b64_exact :
    ∀ f out, rj_arith_s_movrels_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movrels_b64

theorem rj_arith_s_movreld_b32_exact :
    ∀ f out, rj_arith_s_movreld_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movreld_b32

theorem rj_arith_s_movreld_b64_exact :
    ∀ f out, rj_arith_s_movreld_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movreld_b64

theorem rj_arith_s_movrelsd_2_b32_exact :
    ∀ f out, rj_arith_s_movrelsd_2_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_movrelsd_2_b32

theorem rj_arith_s_and_saveexec_b32_exact :
    ∀ f out, rj_arith_s_and_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_and_saveexec_b64_exact :
    ∀ f out, rj_arith_s_and_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_or_saveexec_b32_exact :
    ∀ f out, rj_arith_s_or_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_or_saveexec_b64_exact :
    ∀ f out, rj_arith_s_or_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_xor_saveexec_b32_exact :
    ∀ f out, rj_arith_s_xor_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xor_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_xor_saveexec_b64_exact :
    ∀ f out, rj_arith_s_xor_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xor_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_nand_saveexec_b32_exact :
    ∀ f out, rj_arith_s_nand_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nand_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_nand_saveexec_b64_exact :
    ∀ f out, rj_arith_s_nand_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nand_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_nor_saveexec_b32_exact :
    ∀ f out, rj_arith_s_nor_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nor_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_nor_saveexec_b64_exact :
    ∀ f out, rj_arith_s_nor_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_nor_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_xnor_saveexec_b32_exact :
    ∀ f out, rj_arith_s_xnor_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xnor_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_xnor_saveexec_b64_exact :
    ∀ f out, rj_arith_s_xnor_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_xnor_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_and_not0_saveexec_b32_exact :
    ∀ f out, rj_arith_s_and_not0_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not0_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_and_not0_saveexec_b64_exact :
    ∀ f out, rj_arith_s_and_not0_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not0_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_or_not0_saveexec_b32_exact :
    ∀ f out, rj_arith_s_or_not0_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not0_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_or_not0_saveexec_b64_exact :
    ∀ f out, rj_arith_s_or_not0_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not0_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_and_not1_saveexec_b32_exact :
    ∀ f out, rj_arith_s_and_not1_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_and_not1_saveexec_b64_exact :
    ∀ f out, rj_arith_s_and_not1_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_or_not1_saveexec_b32_exact :
    ∀ f out, rj_arith_s_or_not1_saveexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not1_saveexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_or_not1_saveexec_b64_exact :
    ∀ f out, rj_arith_s_or_not1_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_or_not1_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_and_not0_wrexec_b32_exact :
    ∀ f out, rj_arith_s_and_not0_wrexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not0_wrexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_and_not0_wrexec_b64_exact :
    ∀ f out, rj_arith_s_and_not0_wrexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not0_wrexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_and_not1_wrexec_b32_exact :
    ∀ f out, rj_arith_s_and_not1_wrexec_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_wrexec_b32 using Scalar.execOuts_exact

theorem rj_arith_s_and_not1_wrexec_b64_exact :
    ∀ f out, rj_arith_s_and_not1_wrexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_and_not1_wrexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_andn1_saveexec_b64_exact :
    ∀ f out, rj_arith_s_andn1_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn1_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_andn2_saveexec_b64_exact :
    ∀ f out, rj_arith_s_andn2_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn2_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_orn1_saveexec_b64_exact :
    ∀ f out, rj_arith_s_orn1_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_orn1_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_orn2_saveexec_b64_exact :
    ∀ f out, rj_arith_s_orn2_saveexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_orn2_saveexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_andn1_wrexec_b64_exact :
    ∀ f out, rj_arith_s_andn1_wrexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn1_wrexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_andn2_wrexec_b64_exact :
    ∀ f out, rj_arith_s_andn2_wrexec_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_andn2_wrexec_b64 using Scalar.execOuts_exact

theorem rj_arith_s_pack_ll_b32_b16_exact :
    ∀ f out, rj_arith_s_pack_ll_b32_b16 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_pack_ll_b32_b16

theorem rj_arith_s_pack_lh_b32_b16_exact :
    ∀ f out, rj_arith_s_pack_lh_b32_b16 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_pack_lh_b32_b16

theorem rj_arith_s_pack_hl_b32_b16_exact :
    ∀ f out, rj_arith_s_pack_hl_b32_b16 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_pack_hl_b32_b16

theorem rj_arith_s_pack_hh_b32_b16_exact :
    ∀ f out, rj_arith_s_pack_hh_b32_b16 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_pack_hh_b32_b16

theorem rj_arith_s_bitreplicate_b64_b32_exact :
    ∀ f out, rj_arith_s_bitreplicate_b64_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_bitreplicate_b64_b32

theorem rj_arith_s_cselect_b32_exact :
    ∀ f out, rj_arith_s_cselect_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cselect_b32

theorem rj_arith_s_cselect_b64_exact :
    ∀ f out, rj_arith_s_cselect_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_cselect_b64

theorem rj_arith_s_quadmask_b32_exact :
    ∀ f out, rj_arith_s_quadmask_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_quadmask_b32

theorem rj_arith_s_quadmask_b64_exact :
    ∀ f out, rj_arith_s_quadmask_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_quadmask_b64

theorem rj_arith_s_wqm_b32_exact :
    ∀ f out, rj_arith_s_wqm_b32 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_wqm_b32

theorem rj_arith_s_wqm_b64_exact :
    ∀ f out, rj_arith_s_wqm_b64 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_wqm_b64

theorem rj_arith_s_round_mode_exact :
    ∀ f out, rj_arith_s_round_mode f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_round_mode

theorem rj_arith_s_denorm_mode_exact :
    ∀ f out, rj_arith_s_denorm_mode f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  scalar_exact rj_arith_s_denorm_mode

namespace ScalarInt

/-- The scalar integer registry: every translated entry point of `src/scalar/scalar_integer.cpp`,
`scalar_boolean.cpp`, `scalar_count.cpp`, `scalar_field.cpp`, `scalar_shift.cpp`, `scalar_move.cpp`,
`scalar_relative_move.cpp`, `scalar_exec.cpp`, `scalar_pack.cpp` and `guest_mode.cpp`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_scalar.h:17-23 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_s_add_co_u32, rj_arith_s_sub_co_u32, rj_arith_s_add_co_i32,
    rj_arith_s_sub_co_i32, rj_arith_s_add_co_ci_u32, rj_arith_s_sub_co_ci_u32, rj_arith_s_abs_i32,
    rj_arith_s_absdiff_i32, rj_arith_s_min_i32, rj_arith_s_min_u32, rj_arith_s_max_i32,
    rj_arith_s_max_u32, rj_arith_s_mul_i32, rj_arith_s_mul_hi_u32, rj_arith_s_mul_hi_i32,
    rj_arith_s_add_nc_u64, rj_arith_s_sub_nc_u64, rj_arith_s_mul_u64, rj_arith_s_addk_co_i32,
    rj_arith_s_mulk_i32, rj_arith_s_sext_i32_i8, rj_arith_s_sext_i32_i16, rj_arith_s_add_u32,
    rj_arith_s_sub_u32, rj_arith_s_add_i32, rj_arith_s_sub_i32, rj_arith_s_addc_u32,
    rj_arith_s_subb_u32, rj_arith_s_addk_i32, rj_arith_s_and_b32, rj_arith_s_and_b64,
    rj_arith_s_or_b32, rj_arith_s_or_b64, rj_arith_s_xor_b32, rj_arith_s_xor_b64,
    rj_arith_s_nand_b32, rj_arith_s_nand_b64, rj_arith_s_nor_b32, rj_arith_s_nor_b64,
    rj_arith_s_xnor_b32, rj_arith_s_xnor_b64, rj_arith_s_and_not1_b32, rj_arith_s_and_not1_b64,
    rj_arith_s_or_not1_b32, rj_arith_s_or_not1_b64, rj_arith_s_not_b32, rj_arith_s_not_b64,
    rj_arith_s_brev_b32, rj_arith_s_brev_b64, rj_arith_s_andn2_b32, rj_arith_s_orn2_b32,
    rj_arith_s_andn2_b64, rj_arith_s_orn2_b64, rj_arith_s_bcnt0_i32_b32, rj_arith_s_bcnt0_i32_b64,
    rj_arith_s_bcnt1_i32_b32, rj_arith_s_bcnt1_i32_b64, rj_arith_s_ctz_i32_b32,
    rj_arith_s_ctz_i32_b64, rj_arith_s_clz_i32_u32, rj_arith_s_clz_i32_u64, rj_arith_s_cls_i32,
    rj_arith_s_cls_i32_i64, rj_arith_s_ff0_i32_b32, rj_arith_s_ff0_i32_b64, rj_arith_s_ff1_i32_b32,
    rj_arith_s_ff1_i32_b64, rj_arith_s_flbit_i32_b32, rj_arith_s_flbit_i32_b64,
    rj_arith_s_flbit_i32, rj_arith_s_flbit_i32_i64, rj_arith_s_bfe_u32, rj_arith_s_bfe_i32,
    rj_arith_s_bfe_u64, rj_arith_s_bfe_i64, rj_arith_s_bfm_b32, rj_arith_s_bfm_b64,
    rj_arith_s_bitset0_b32, rj_arith_s_bitset0_b64, rj_arith_s_bitset1_b32, rj_arith_s_bitset1_b64,
    rj_arith_s_lshl_b32, rj_arith_s_lshl_b64, rj_arith_s_lshr_b32, rj_arith_s_lshr_b64,
    rj_arith_s_ashr_i32, rj_arith_s_ashr_i64, rj_arith_s_lshl1_add_u32, rj_arith_s_lshl2_add_u32,
    rj_arith_s_lshl3_add_u32, rj_arith_s_lshl4_add_u32, rj_arith_s_mov_b32, rj_arith_s_mov_b64,
    rj_arith_s_cmov_b32, rj_arith_s_cmov_b64, rj_arith_s_movk_i32, rj_arith_s_cmovk_i32,
    rj_arith_s_getpc_b64, rj_arith_s_getpc_b64_gfx12, rj_arith_s_get_pc_i64,
    rj_arith_s_movrels_b32, rj_arith_s_movrels_b64, rj_arith_s_movreld_b32, rj_arith_s_movreld_b64,
    rj_arith_s_movrelsd_2_b32, rj_arith_s_and_saveexec_b32, rj_arith_s_and_saveexec_b64,
    rj_arith_s_or_saveexec_b32, rj_arith_s_or_saveexec_b64, rj_arith_s_xor_saveexec_b32,
    rj_arith_s_xor_saveexec_b64, rj_arith_s_nand_saveexec_b32, rj_arith_s_nand_saveexec_b64,
    rj_arith_s_nor_saveexec_b32, rj_arith_s_nor_saveexec_b64, rj_arith_s_xnor_saveexec_b32,
    rj_arith_s_xnor_saveexec_b64, rj_arith_s_and_not0_saveexec_b32,
    rj_arith_s_and_not0_saveexec_b64, rj_arith_s_or_not0_saveexec_b32,
    rj_arith_s_or_not0_saveexec_b64, rj_arith_s_and_not1_saveexec_b32,
    rj_arith_s_and_not1_saveexec_b64, rj_arith_s_or_not1_saveexec_b32,
    rj_arith_s_or_not1_saveexec_b64, rj_arith_s_and_not0_wrexec_b32,
    rj_arith_s_and_not0_wrexec_b64, rj_arith_s_and_not1_wrexec_b32, rj_arith_s_and_not1_wrexec_b64,
    rj_arith_s_andn1_saveexec_b64, rj_arith_s_andn2_saveexec_b64, rj_arith_s_orn1_saveexec_b64,
    rj_arith_s_orn2_saveexec_b64, rj_arith_s_andn1_wrexec_b64, rj_arith_s_andn2_wrexec_b64,
    rj_arith_s_pack_ll_b32_b16, rj_arith_s_pack_lh_b32_b16, rj_arith_s_pack_hl_b32_b16,
    rj_arith_s_pack_hh_b32_b16, rj_arith_s_bitreplicate_b64_b32, rj_arith_s_cselect_b32,
    rj_arith_s_cselect_b64, rj_arith_s_quadmask_b32, rj_arith_s_quadmask_b64, rj_arith_s_wqm_b32,
    rj_arith_s_wqm_b64, rj_arith_s_round_mode, rj_arith_s_denorm_mode]

/-- Every mirror of the registry returns exact outputs only (no NaN freedom): the allowed set
of every successful result is its representative. -/
theorem registry_exact :
    ∀ p ∈ registry, ∀ f out, p.2 f = .ok out → ∀ o ∈ out.outs, o.Exact := by
  simp only [registry, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    and_true]
  exact ⟨rj_arith_s_add_co_u32_exact, rj_arith_s_sub_co_u32_exact, rj_arith_s_add_co_i32_exact,
    rj_arith_s_sub_co_i32_exact, rj_arith_s_add_co_ci_u32_exact, rj_arith_s_sub_co_ci_u32_exact,
    rj_arith_s_abs_i32_exact, rj_arith_s_absdiff_i32_exact, rj_arith_s_min_i32_exact,
    rj_arith_s_min_u32_exact, rj_arith_s_max_i32_exact, rj_arith_s_max_u32_exact,
    rj_arith_s_mul_i32_exact, rj_arith_s_mul_hi_u32_exact, rj_arith_s_mul_hi_i32_exact,
    rj_arith_s_add_nc_u64_exact, rj_arith_s_sub_nc_u64_exact, rj_arith_s_mul_u64_exact,
    rj_arith_s_addk_co_i32_exact, rj_arith_s_mulk_i32_exact, rj_arith_s_sext_i32_i8_exact,
    rj_arith_s_sext_i32_i16_exact, rj_arith_s_add_u32_exact, rj_arith_s_sub_u32_exact,
    rj_arith_s_add_i32_exact, rj_arith_s_sub_i32_exact, rj_arith_s_addc_u32_exact,
    rj_arith_s_subb_u32_exact, rj_arith_s_addk_i32_exact, rj_arith_s_and_b32_exact,
    rj_arith_s_and_b64_exact, rj_arith_s_or_b32_exact, rj_arith_s_or_b64_exact,
    rj_arith_s_xor_b32_exact, rj_arith_s_xor_b64_exact, rj_arith_s_nand_b32_exact,
    rj_arith_s_nand_b64_exact, rj_arith_s_nor_b32_exact, rj_arith_s_nor_b64_exact,
    rj_arith_s_xnor_b32_exact, rj_arith_s_xnor_b64_exact, rj_arith_s_and_not1_b32_exact,
    rj_arith_s_and_not1_b64_exact, rj_arith_s_or_not1_b32_exact, rj_arith_s_or_not1_b64_exact,
    rj_arith_s_not_b32_exact, rj_arith_s_not_b64_exact, rj_arith_s_brev_b32_exact,
    rj_arith_s_brev_b64_exact, rj_arith_s_andn2_b32_exact, rj_arith_s_orn2_b32_exact,
    rj_arith_s_andn2_b64_exact, rj_arith_s_orn2_b64_exact, rj_arith_s_bcnt0_i32_b32_exact,
    rj_arith_s_bcnt0_i32_b64_exact, rj_arith_s_bcnt1_i32_b32_exact, rj_arith_s_bcnt1_i32_b64_exact,
    rj_arith_s_ctz_i32_b32_exact, rj_arith_s_ctz_i32_b64_exact, rj_arith_s_clz_i32_u32_exact,
    rj_arith_s_clz_i32_u64_exact, rj_arith_s_cls_i32_exact, rj_arith_s_cls_i32_i64_exact,
    rj_arith_s_ff0_i32_b32_exact, rj_arith_s_ff0_i32_b64_exact, rj_arith_s_ff1_i32_b32_exact,
    rj_arith_s_ff1_i32_b64_exact, rj_arith_s_flbit_i32_b32_exact, rj_arith_s_flbit_i32_b64_exact,
    rj_arith_s_flbit_i32_exact, rj_arith_s_flbit_i32_i64_exact, rj_arith_s_bfe_u32_exact,
    rj_arith_s_bfe_i32_exact, rj_arith_s_bfe_u64_exact, rj_arith_s_bfe_i64_exact,
    rj_arith_s_bfm_b32_exact, rj_arith_s_bfm_b64_exact, rj_arith_s_bitset0_b32_exact,
    rj_arith_s_bitset0_b64_exact, rj_arith_s_bitset1_b32_exact, rj_arith_s_bitset1_b64_exact,
    rj_arith_s_lshl_b32_exact, rj_arith_s_lshl_b64_exact, rj_arith_s_lshr_b32_exact,
    rj_arith_s_lshr_b64_exact, rj_arith_s_ashr_i32_exact, rj_arith_s_ashr_i64_exact,
    rj_arith_s_lshl1_add_u32_exact, rj_arith_s_lshl2_add_u32_exact, rj_arith_s_lshl3_add_u32_exact,
    rj_arith_s_lshl4_add_u32_exact, rj_arith_s_mov_b32_exact, rj_arith_s_mov_b64_exact,
    rj_arith_s_cmov_b32_exact, rj_arith_s_cmov_b64_exact, rj_arith_s_movk_i32_exact,
    rj_arith_s_cmovk_i32_exact, rj_arith_s_getpc_b64_exact, rj_arith_s_getpc_b64_gfx12_exact,
    rj_arith_s_get_pc_i64_exact, rj_arith_s_movrels_b32_exact, rj_arith_s_movrels_b64_exact,
    rj_arith_s_movreld_b32_exact, rj_arith_s_movreld_b64_exact, rj_arith_s_movrelsd_2_b32_exact,
    rj_arith_s_and_saveexec_b32_exact, rj_arith_s_and_saveexec_b64_exact,
    rj_arith_s_or_saveexec_b32_exact, rj_arith_s_or_saveexec_b64_exact,
    rj_arith_s_xor_saveexec_b32_exact, rj_arith_s_xor_saveexec_b64_exact,
    rj_arith_s_nand_saveexec_b32_exact, rj_arith_s_nand_saveexec_b64_exact,
    rj_arith_s_nor_saveexec_b32_exact, rj_arith_s_nor_saveexec_b64_exact,
    rj_arith_s_xnor_saveexec_b32_exact, rj_arith_s_xnor_saveexec_b64_exact,
    rj_arith_s_and_not0_saveexec_b32_exact, rj_arith_s_and_not0_saveexec_b64_exact,
    rj_arith_s_or_not0_saveexec_b32_exact, rj_arith_s_or_not0_saveexec_b64_exact,
    rj_arith_s_and_not1_saveexec_b32_exact, rj_arith_s_and_not1_saveexec_b64_exact,
    rj_arith_s_or_not1_saveexec_b32_exact, rj_arith_s_or_not1_saveexec_b64_exact,
    rj_arith_s_and_not0_wrexec_b32_exact, rj_arith_s_and_not0_wrexec_b64_exact,
    rj_arith_s_and_not1_wrexec_b32_exact, rj_arith_s_and_not1_wrexec_b64_exact,
    rj_arith_s_andn1_saveexec_b64_exact, rj_arith_s_andn2_saveexec_b64_exact,
    rj_arith_s_orn1_saveexec_b64_exact, rj_arith_s_orn2_saveexec_b64_exact,
    rj_arith_s_andn1_wrexec_b64_exact, rj_arith_s_andn2_wrexec_b64_exact,
    rj_arith_s_pack_ll_b32_b16_exact, rj_arith_s_pack_lh_b32_b16_exact,
    rj_arith_s_pack_hl_b32_b16_exact, rj_arith_s_pack_hh_b32_b16_exact,
    rj_arith_s_bitreplicate_b64_b32_exact, rj_arith_s_cselect_b32_exact,
    rj_arith_s_cselect_b64_exact, rj_arith_s_quadmask_b32_exact, rj_arith_s_quadmask_b64_exact,
    rj_arith_s_wqm_b32_exact, rj_arith_s_wqm_b64_exact, rj_arith_s_round_mode_exact,
    rj_arith_s_denorm_mode_exact⟩

end ScalarInt

end RjArith.Api
