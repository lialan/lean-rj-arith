-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Legacy
import RjArith.Int.Bitop3

/-!
# Dual-issue (VOPD) lane kernels

Almost every entry point of `src/dual/` forwards one decoded VOPD slot to the ordinary Wave32
entry point (`RjArith.Api.Dual`, builders in `RjArith/Api/DualMirror.lean`). Two bodies compute
something of their own, and their lane functions are here:

- gfx12 `V_DUAL_MUL_F32` in Compatibility (`dual.cpp:142-180`): the ordinary gfx12 MUL runs on
  the resolved (strict) flags into a staging buffer without status storage; the call then
  reports Rocjitsu's inherited FMA classifier (`compatibilityFmaCauses`) of `a × b + ±0` against
  every staged active lane (`mulCompatLane`, `mulCompatCauses`);
- gfx1150 `V_DUAL_MUL_DX9_ZERO_F32` with output flushing (`dual_gfx1150.cpp:99-133`): the gfx12
  dual entry runs without output flushing and every active lane whose exponent field is zero then
  becomes the zero of its sign (`flushDx9`), so the product is rounded before it is flushed.

gfx1250 `V_DUAL_BITOP2_B32` (`dual_gfx1250.cpp:207-214`) is a plain forward to BITOP3 with a zero
array as C; the lemmas below only document what that means for its table (`bitop2_table`: only
the even table bits matter).

The upstream sources read every source of a slot before writing its destination (FMAC and
DOT2ACC pass `d` as the accumulator; the staged MUL and DX9 bodies write `d` only after the
inherited classifier has read the sources). The Lean mirrors are functions of the pre-call
operands, which is that order. The VM, not rj-arith, owns the pair: both slots read their
sources before either writes (`rj_arith_dual.h` contract).
-/
namespace RjArith.Amdgpu.Dual
open RjArith RjArith.Amdgpu.Fp

/-- The inherited causes of one active lane of the gfx12 VOPD MUL in Compatibility: the FP32 FMA
classifier of `a × b + z` against the staged result, where `z` is the zero with the product's
sign (`(a ^ b) & 0x80000000`). The classifier reads the raw sources (VOPDXY has no modifiers) and
the resolved flags' input flushing and rounding.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:166-169 @ e74d2436 -/
def mulCompatLane (g : GuestFp) (a b result : BitVec 32) : BitVec 32 :=
  compatibilityFmaCauses g a b ((a ^^^ b) &&& 0x80000000) result

/-- The inherited causes of the gfx12 VOPD MUL in Compatibility, ORed over the active lanes
(`mulCompatLane` of each lane's sources and staged result).
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual.cpp:164-171 @ e74d2436 -/
def mulCompatCauses (g : GuestFp) (exec : BitVec 32) (a b results : Vgpr 32) : BitVec 32 :=
  (List.finRange 32).foldl (init := 0) fun causes (i : Fin 32) =>
    if exec.getLsbD i.val then causes ||| mulCompatLane g a[i] b[i] results[i] else causes

/-- The gfx1150 VOPD MUL_DX9_ZERO output flush of one staged lane: a word with a zero exponent
field (a zero or a subnormal) becomes the zero of its sign; everything else, NaNs and
infinities included, is kept.
Upstream: emulation/rocjitsu/lib/arith/src/dual/dual_gfx1150.cpp:128-129 @ e74d2436 -/
def flushDx9 (v : BitVec 32) : BitVec 32 :=
  if v &&& 0x7f800000 != 0 then v else v &&& 0x80000000

/-! ## Lemmas and examples -/

/-- `flushDx9` never changes a NaN: the forwarded result's NaN freedom carries over. -/
theorem flushDx9_of_exp (v : BitVec 32) (h : v &&& 0x7f800000 = 0x7f800000) : flushDx9 v = v := by
  unfold flushDx9
  rw [h]
  rfl

/-- `flushDx9` is the identity on normal numbers, infinities and NaNs, and gives the signed zero
otherwise. -/
theorem flushDx9_eq (v : BitVec 32) :
    flushDx9 v = if v &&& 0x7f800000 = 0 then v &&& 0x80000000 else v := by
  unfold flushDx9
  split <;> simp_all

/-- Flushing subnormals of both signs, keeping zeros, normals, infinities and NaNs. -/
theorem flushDx9_examples :
    flushDx9 0x00400000 = 0 ∧ flushDx9 0x807fffff = 0x80000000 ∧
    flushDx9 0x00000001 = 0 ∧ flushDx9 0x80000000 = 0x80000000 ∧
    flushDx9 0x00800000 = 0x00800000 ∧ flushDx9 0x3f800000 = 0x3f800000 ∧
    flushDx9 0xff800000 = 0xff800000 ∧ flushDx9 0x7fc00001 = 0x7fc00001 ∧
    flushDx9 0xffa00000 = 0xffa00000 := by
  decide +kernel

/-- The inherited MUL causes: an exact product, inexact, overflow (also toward zero), underflow
after rounding, input denormals (suppressed by flushing), a signaling NaN, `0 × ∞`, and the
signed-zero addend of a negative product. -/
theorem mulCompatLane_examples :
    mulCompatLane (.ofFlags 0) 0x40000000 0x40400000 0x40c00000 = 0 ∧
    mulCompatLane (.ofFlags 0) 0x3f800001 0x3f800001 0x3f800002 = exceptionInexact ∧
    mulCompatLane (.ofFlags 0) 0x7f7fffff 0x40000000 0x7f800000 =
      exceptionInexact ||| exceptionOverflow ∧
    mulCompatLane (.ofFlags fpRoundZero) 0x7f7fffff 0x40000000 0x7f7fffff =
      exceptionInexact ||| exceptionOverflow ∧
    mulCompatLane (.ofFlags 0) 0x00800001 0x3f000000 0x00400000 =
      exceptionInexact ||| exceptionUnderflow ∧
    mulCompatLane (.ofFlags 0) 0x00000001 0x3f800000 0x00000001 = exceptionInputDenorm ∧
    mulCompatLane (.ofFlags fpFlushInputDenormals) 0x00000001 0x3f800000 0 = 0 ∧
    mulCompatLane (.ofFlags 0) 0x7f800001 0x3f800000 0x7fc00001 = exceptionInvalid ∧
    mulCompatLane (.ofFlags 0) 0 0x7f800000 0xffc00000 = exceptionInvalid ∧
    mulCompatLane (.ofFlags 0) 0xbf800000 0x40000000 0xc0000000 = 0 ∧
    mulCompatLane (.ofFlags 0) 0x80000000 0x3f800000 0x80000000 = 0 := by
  decide +kernel

/-- `V_DUAL_BITOP2_B32` is BITOP3 with C = 0: bit `i` of the result is table bit
`(a_i << 2) | (b_i << 1)`, so the odd table bits never matter. -/
theorem bitop2_table (a b : BitVec 32) (t : BitVec 8) :
    Int.truthTable a b 0 t = Int.truthTable a b 0 (t &&& 0x55) := by
  rw [Int.truthTable_minterms, Int.truthTable_minterms]
  bv_decide

/-- BITOP2 tables: `0x40` is A AND B, `0x54` is A OR B, `0x14` is A XOR B, `0x11` is NOT B
(with C = 0). -/
theorem bitop2_examples :
    Int.truthTable 0xff00ff00 0xf0f0f0f0 0 0x40 = 0xf000f000 ∧
    Int.truthTable 0xff00ff00 0xf0f0f0f0 0 0x54 = 0xfff0fff0 ∧
    Int.truthTable 0xff00ff00 0xf0f0f0f0 0 0x14 = 0x0ff00ff0 ∧
    Int.truthTable 0xff00ff00 0xf0f0f0f0 0 0x11 = 0x0f0f0f0f := by
  decide +kernel

end RjArith.Amdgpu.Dual
