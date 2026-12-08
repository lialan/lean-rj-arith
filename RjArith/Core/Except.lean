-- SPDX-License-Identifier: MIT
import RjArith.Core.BitVecRuntime

/-!
# `Except` lemmas

Proof helpers about `Except`, the result monad of every rj-arith kernel and mirror, shared by all
layers (`Except.bind_eq_ok` inside `RjArith`).
-/
namespace RjArith.Except

/-- Inversion of a successful `Except` bind: `x` succeeded, and `f` succeeded on its value. -/
theorem bind_eq_ok {ε α β : Type} {x : _root_.Except ε α} {f : α → _root_.Except ε β} {y : β}
    (h : (x >>= f) = .ok y) : ∃ a, x = .ok a ∧ f a = .ok y := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

end RjArith.Except
