-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Flags
import RjArith.Core.Frame

/-!
# Scalar (SALU) integer entry points: shared pieces

The scalar integer entry points of `rj_arith_scalar.h` (`src/scalar/scalar_integer.cpp`,
`scalar_boolean.cpp`, `scalar_count.cpp`, `scalar_field.cpp`, `scalar_shift.cpp`,
`scalar_move.cpp`, `scalar_relative_move.cpp`, `scalar_exec.cpp`, `scalar_pack.cpp`,
`guest_mode.cpp`) take scalar words and write scalar words: no EXEC lifting, no DPP, no FP.
Every one starts with the same validation (`prologue`), and every semantics mode runs the same
exact integer model, so the kernels in `RjArith.Scalar` are plain total functions on `BitVec`
words, and the mirrors (`RjArith.Api.ScalarInt`) are `prologue` followed by a kernel.

SCC is an ordinary 32-bit output word holding 0 or 1 (`scc`); the kernels return it beside `d`
as upstream computes it.
-/
namespace RjArith.Scalar

/-- The validation of every scalar integer entry point, in upstream order:
`resolve_compatibility(flags, STRICT)` and `validate_semantics` (reserved modes 4..6 are
`INVALID_FLAGS`), then `instruction_flags >> 32` (`INVALID_FLAGS`), then
`validate(flags, instruction_flags, supportedFp)`: no `instruction_flags` bit is accepted, and the
only accepted `flags` bits besides CPU level, semantics and FP16_OVFL are `supportedFp` (the
flush controls for `scalar_pack.cpp`, none elsewhere). The helpers that validate
`uint32_t(mode)` (`move`, `store_exec`, `set_mode`, the relative-move `validate`) do so after the
`mode >> 32` check, so they validate the same word. All semantics then run the same model.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:21-30 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:17-28 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:18-24 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_relative_move.cpp:18-23 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:18-21 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/guest_mode.cpp:16-28 @ e74d2436 -/
def prologue (flags inst : BitVec 64) (supportedFp : BitVec 64 := 0) : Except RjError Unit := do
  let flags ← resolveAndValidate flags semStrict
  if inst >>> 32 != 0 then throw .invalidFlags
  validate flags inst supportedFp

/-- SCC as upstream stores it: the 32-bit word `uint32_t cc = condition`, 1 or 0.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:30-32 @ e74d2436 -/
def scc (c : Bool) : BitVec 32 := if c then 1 else 0

/-- A result and its SCC `result != 0`, the SCC rule of the boolean, shift, count, field and
pack operations.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_boolean.cpp:29-32 @ e74d2436 -/
def withScc {w : Nat} (r : BitVec w) : BitVec w × BitVec 32 := (r, scc (r != 0))

/-- `uint32_t(immediate) | ((immediate & 0x8000) ? 0xffff0000 : 0)`: the 16-bit immediate of
the `*K` instructions sign-extended to a scalar word (`signed_immediate` in `scalar_move.cpp`,
written inline in `scalar_integer.cpp`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:31-33 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_integer.cpp:391,412 @ e74d2436 -/
def signedImmediate (imm : BitVec 16) : BitVec 32 :=
  imm.setWidth 32 ||| (if imm &&& 0x8000 != 0 then 0xffff0000 else 0)

/-- `sign_extend_word<Bits>`: `((value & (UINT32_MAX >> (32 - Bits))) ^ sign) - sign` with
`sign = 1 << (Bits - 1)`, for `0 < bits ≤ 32`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:43-47 @ e74d2436 -/
def signExtendWord (bits : Nat) (v : BitVec 32) : BitVec 32 :=
  let sign : BitVec 32 := 1 <<< (bits - 1)
  ((v &&& (0xffffffff >>> (32 - bits))) ^^^ sign) - sign

/-! ## Results -/

/-- A scalar entry point's result: its output words in C parameter order (scalar outputs have
no lanes; `MirrorOut.lanes` is 0 by convention). -/
def out (outs : List (Output 0)) : MirrorOut := ⟨0, outs⟩

/-- An exact element-array output of 32-bit words (`S_MOVRELD*` register files). -/
def wordsOut {n : Nat} (name : String) (v : Vector (BitVec 32) n) : Output 0 :=
  .elems { name, fmt := .int, rep := v.toArray, free := fun _ _ => false }

/-- Every output of a scalar result built from `Output.mask` and `wordsOut` is exact, so its
allowed set is the representative alone (`MirrorOut.allowed_exact`). -/
theorem mask_exact {w : Nat} (name : String) (x : BitVec w) : (Output.mask (n := 0) name x).Exact :=
  fun _ => rfl

theorem wordsOut_exact {n : Nat} (name : String) (v : Vector (BitVec 32) n) :
    (wordsOut name v).Exact :=
  fun _ _ => rfl

/-! ## Lemmas -/

/-- `Frame.readWord_ofWord` with `Operand.ofWord` unfolded: `frame_simp` calls that unfold
`Operand.ofWord` to decide `Frame.isNull` (optional output pointers) still read words back. -/
theorem readWord_word {w : Nat} (fill : Option (String → Nat → Nat)) (name : String)
    (x : BitVec w) : Frame.readWord fill name (some (.word x.toNat)) w = .ok x :=
  Frame.readWord_ofWord fill name x

theorem signedImmediate_eq (imm : BitVec 16) : signedImmediate imm = imm.signExtend 32 := by
  unfold signedImmediate
  bv_decide

theorem signExtendWord_8 (v : BitVec 32) : signExtendWord 8 v = (v.setWidth 8).signExtend 32 := by
  simp only [signExtendWord]
  bv_decide

theorem signExtendWord_16 (v : BitVec 32) :
    signExtendWord 16 v = (v.setWidth 16).signExtend 32 := by
  simp only [signExtendWord]
  bv_decide

end RjArith.Scalar
