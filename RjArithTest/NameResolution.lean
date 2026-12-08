-- SPDX-License-Identifier: MIT
import RjArith

/-!
Name resolution of the shared proof helpers. `RjArith.Except.bind_eq_ok` and
`RjArith.Dpp.route_exec_le` are the only copies; `RjArith.Scalar.bind_eq_ok` is a deprecated
alias. With the Scalar and the AMDGPU compare namespaces both open, inside `RjArith.Scalar`, and
inside `RjArith.Amdgpu.Compare`, each name resolves to exactly one constant (an ambiguous name
would fail to elaborate here).
-/

section
open RjArith.Scalar RjArith.Amdgpu.Compare

set_option linter.deprecated false in
example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  bind_eq_ok h

example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  RjArith.Except.bind_eq_ok h
end

section
open RjArith RjArith.Scalar RjArith.Amdgpu.Compare

example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  Except.bind_eq_ok h

example (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) :
    (Dpp.route exec inst a).2 &&& ~~~exec = 0 :=
  Dpp.route_exec_le exec inst a
end

namespace RjArith.Scalar

set_option linter.deprecated false in
example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  bind_eq_ok h

example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  Except.bind_eq_ok h

end RjArith.Scalar

namespace RjArith.Amdgpu.Compare
open RjArith.Scalar

example {x : Except Unit Nat} {f : Nat → Except Unit Nat} {r : Nat} (h : (x >>= f) = .ok r) :
    ∃ y, x = .ok y ∧ f y = .ok r :=
  Except.bind_eq_ok h

example (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) :
    (Dpp.route exec inst a).2 &&& ~~~exec = 0 :=
  Dpp.route_exec_le exec inst a

end RjArith.Amdgpu.Compare
