-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Except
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
def wordsOut (name : String) (v : Array (BitVec 32)) : Output 0 :=
  .elems { name, fmt := .int, rep := v, free := fun _ _ => false }

/-- Every output of a scalar result built from `Output.mask` and `wordsOut` is exact, so its
allowed set is the representative alone (`MirrorOut.allowed_exact`). -/
theorem mask_exact {w : Nat} (name : String) (x : BitVec w) : (Output.mask (n := 0) name x).Exact :=
  fun _ => rfl

theorem wordsOut_exact (name : String) (v : Array (BitVec 32)) :
    (wordsOut name v).Exact :=
  fun _ _ => rfl

/-- A scalar result built from exact outputs is exact (stated through an equation, so that the
lane count stays the literal 0 of `out`). -/
theorem out_exact_of_eq {outs : List (Output 0)} {m : MirrorOut} (h : out outs = m)
    (hx : ∀ o ∈ outs, o.Exact) : ∀ o ∈ m.outs, o.Exact := by
  subst h
  exact hx

/-- Alias of `RjArith.Except.bind_eq_ok`, kept for callers of the old name. -/
@[deprecated RjArith.Except.bind_eq_ok (since := "2026-12-07")]
theorem bind_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {y : β}
    (h : (x >>= f) = .ok y) : ∃ a, x = .ok a ∧ f a = .ok y :=
  Except.bind_eq_ok h

/-- `scalar_peel m`: from `∀ f out, m f = .ok out → ∀ o ∈ out.outs, o.Exact`, peel every
successful bind and branch of mirror `m` down to goals `∀ o ∈ outs, o.Exact` on the output lists
it returns (`Scalar.out outs`). -/
macro "scalar_peel " m:ident : tactic => `(tactic| (
  intro f out h
  unfold $m:ident at h
  repeat' (first
    | (obtain ⟨_, _, h⟩ := RjArith.Except.bind_eq_ok h)
    | (split at h))
  all_goals refine RjArith.Scalar.out_exact_of_eq (Except.ok.inj h) ?_))

/-- `scalar_exact m` proves `∀ f out, m f = .ok out → ∀ o ∈ out.outs, o.Exact` for a scalar
mirror `m` whose results are `Scalar.out` of `Output.mask` and `Scalar.wordsOut` outputs;
`scalar_exact m using l` also accepts output lists that lemma `l` shows exact (`l _ _`, as
`Scalar.execOuts_exact` for the EXEC updates). -/
syntax "scalar_exact " ident (" using " term)? : tactic

macro_rules
  | `(tactic| scalar_exact $m:ident) => `(tactic| (
    scalar_peel $m
    all_goals
      simp only [List.forall_mem_cons, List.not_mem_nil, RjArith.Scalar.mask_exact,
        RjArith.Scalar.wordsOut_exact, true_and, false_implies, implies_true]))
  | `(tactic| scalar_exact $m:ident using $l:term) => `(tactic| (
    scalar_peel $m
    all_goals first
      | exact $l _ _
      | simp only [List.forall_mem_cons, List.not_mem_nil, RjArith.Scalar.mask_exact,
          RjArith.Scalar.wordsOut_exact, true_and, false_implies, implies_true]))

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
