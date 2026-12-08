-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Core.Output

/-!
# Register and lane operations: shared pieces

Helpers shared by the kernels of `src/register/*.cpp` (the `RjArith.Lane.*` modules) and their
mirrors (`RjArith.Api.Register`):

- `noDppValidate`: the prologue of every lane operation without DPP: bits 32..63 of the controls
  are `INVALID_FLAGS`, then `validate` rejects every low bit (upstream spells it out in each file;
  `lane_transfer.cpp` names it `validate`);
- `zeroVgpr`, `regAt`, `setReg`: total, index-based access to register-file views;
- result builders for the output shapes of the register family (one or two exact integer VGPR
  outputs, multi-VGPR outputs, scalar words, element arrays).

All register outputs are raw integer words (`nan_layout` `int` for every output of the family), so
every result is exact: no element is NaN-free in any mode.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:17-393 @ e74d2436
-/
namespace RjArith.Lane

/-- The common prologue of the register operations without DPP or modifiers: any of bits 32..63
of the controls is `INVALID_FLAGS`, then `validate` rejects every low control bit, unknown
`flags` bits, CPU levels above Zen 4 and reserved semantics.
Upstream: emulation/rocjitsu/lib/arith/src/register/lane_transfer.cpp:18-24 @ e74d2436 -/
def noDppValidate (flags mode : BitVec 64) : Except RjError Unit := do
  if mode >>> 32 != 0 then throw .invalidFlags
  validate flags (mode &&& 0xffffffff)

/-- A VGPR of zero words (upstream's `uint32_t zero[Lanes] = {}`).
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:40 @ e74d2436 -/
def zeroVgpr (n : Nat) : Vgpr n := Vector.replicate n 0

/-- Register `i` of a register-file view, zero past the view (total; mirrors pass views that
hold every register the reference accesses).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:183-190 @ e74d2436 -/
def regAt {n r : Nat} (file : Vector (Vgpr n) r) (i : Nat) : Vgpr n :=
  file.getD i (zeroVgpr n)

/-- Replace register `i` of a register-file view (no change past the view): the store of a
relative move or swap into its register file.
Upstream: emulation/rocjitsu/lib/arith/src/register/relative_move.cpp:42 @ e74d2436 -/
def setReg {n r : Nat} (file : Vector (Vgpr n) r) (i : Nat) (v : Vgpr n) : Vector (Vgpr n) r :=
  Vector.ofFn fun j => if j.val = i then v else file[j]

/-- A result with one exact integer VGPR output (raw register words).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:17-21 @ e74d2436 -/
def out1 {n : Nat} (name : String) (v : Vgpr n) : MirrorOut := MirrorOut.vgpr name .int v

/-- A result with two exact integer VGPR outputs `d` and `a` (swaps), in C parameter order.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:40-58 @ e74d2436 -/
def outSwap {n : Nat} (d a : Vgpr n) : MirrorOut := ⟨n, [Output.vgpr "d" .int d, Output.vgpr "a" .int a]⟩

/-- A result with one exact integer output of `r` VGPRs (pair moves, packed permutes, register
files of relative moves).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:292-302 @ e74d2436 -/
def outRegs {n r : Nat} (name : String) (v : Vector (Vgpr n) r) : MirrorOut :=
  .single (n := n) (.vgprs (.exact name .int v))

/-- Two register-file outputs `d` and `a` of `rd` and `ra` VGPRs (relative swaps).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:225-239 @ e74d2436 -/
def outSwapRegs {n rd ra : Nat} (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra) : MirrorOut :=
  ⟨n, [.vgprs (.exact "d" .int d), .vgprs (.exact "a" .int a)]⟩

/-- A result with one exact scalar word `d` (lane reads); the wave size is that of the entry.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:241-263 @ e74d2436 -/
def outWord (n : Nat) (name : String) (x : BitVec 32) : MirrorOut := ⟨n, [Output.mask name x]⟩

/-- A result with one exact element-array output of 32-bit words (`uint32_t *d`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:285-286 @ e74d2436 -/
def outElems {c : Nat} (name : String) (v : Vector (BitVec 32) c) : MirrorOut :=
  ⟨32, [.elems { name, fmt := .int, rep := v.toArray, free := fun _ _ => false }]⟩

/-! ## Lemmas -/

/-- A successful `x >>= f` had a successful `x` (used to extract validation facts). -/
theorem ok_of_bind {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {r : β}
    (h : (x >>= f) = .ok r) : ∃ y, x = .ok y := by
  cases x with
  | error e => exact absurd h (by simp [bind, Except.bind])
  | ok y => exact ⟨y, rfl⟩

theorem error_bind {ε α β : Type} (e : ε) (f : α → Except ε β) :
    (Except.error e >>= f : Except ε β) = .error e := rfl

theorem ok_bind {ε α β : Type} (x : α) (f : α → Except ε β) :
    (Except.ok x >>= f : Except ε β) = f x := rfl

theorem pure_eq_ok {ε α : Type} (x : α) : (pure x : Except ε α) = .ok x := rfl

theorem ok_inj {ε α : Type} {x y : α} (h : (Except.ok x : Except ε α) = .ok y) : x = y :=
  Except.ok.inj h

theorem noDppValidate_high (flags mode : BitVec 64) (h : mode >>> 32 ≠ 0) :
    noDppValidate flags mode = .error .invalidFlags := by
  simp only [noDppValidate, bne_iff_ne, ne_eq, h, not_false_eq_true, ↓reduceIte]
  rfl

theorem regAt_lt {n r : Nat} (file : Vector (Vgpr n) r) (i : Nat) (h : i < r) :
    regAt file i = file[i] := by
  simp [regAt, Vector.getD, h]

theorem setReg_same {n r : Nat} (file : Vector (Vgpr n) r) (i : Nat) (v : Vgpr n) (h : i < r) :
    (setReg file i v)[i] = v := by
  simp [setReg]

theorem setReg_other {n r : Nat} (file : Vector (Vgpr n) r) (i j : Nat) (v : Vgpr n) (h : j < r)
    (hij : j ≠ i) : (setReg file i v)[j] = file[j] := by
  simp [setReg, hij]

end RjArith.Lane
