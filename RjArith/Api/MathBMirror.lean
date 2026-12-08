-- SPDX-License-Identifier: MIT
import RjArith.Api.MathUnary
import RjArith.Amdgpu.Math.Bf16
import RjArith.Amdgpu.Math.TrigPreop

/-!
# Mirror shapes of the BF16 math and TRIG_PREOP entries

The FP32 and FP16 entries of `RjArith.Api.MathB` use `unaryMirror`; the BF16 entries
(`bf16Mirror`, which frees only the written BF16 half) and TRIG_PREOP (`preopMirror`, an FP64
destination in two VGPRs with a selector operand) have their own shapes. NaN freedom follows
docs/SPEC.md §3 and the inventory's `nan_freedom` (`looseCall`): mode 0 is loose, modes 1 and 7
per the entry's rule, every other mode bit-exact.
-/
namespace RjArith.Amdgpu.Math
open RjArith

/-- Whether a call is NaN-free: loose semantics always; best effort per `rule.mode1` (per call:
when `strictRejects ()`, the same call in strict semantics fails); Compatibility per
`rule.mode7`; every other mode is bit-exact.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:18-30 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def looseCall (flags : BitVec 64) (rule : UnaryFreedom) (strictRejects : Unit → Bool) : Bool :=
  let semantics := flags &&& semanticsMask
  if semantics == semLoose then true
  else if semantics == semBestEffort then
    match rule.mode1 with
    | .loose => true
    | .perCall => strictRejects ()
    | .exact => false
  else if semantics == semCompatibility then rule.mode7 == .loose
  else false

/-- A BF16 math mirror: read the status word, the controls, EXEC, `d` and `a`, run the kernel
`run flags inst exec d a`, and return `d` (BF16 elements; only the half `ALU_HIGH_D` selects is
written, and free on NaN-free calls) and the status word ORed with the call's causes.
Upstream: emulation/rocjitsu/lib/arith/src/math/bf16_gfx1250.cpp:98-225 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def bf16Mirror (status : String) (rule : UnaryFreedom)
    (run : BitVec 64 → BitVec 64 → BitVec 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (MathResult 32)) : Mirror := fun f => do
  let old ← f.word status 32
  let inst ← f.instructionFlags
  let exec ← f.exec 32
  let d ← f.vgpr "d" 32
  let a ← f.vgpr "a" 32
  let r ← run f.flags inst exec d a
  let loose := looseCall f.flags rule fun _ =>
    match run (unaryStrictFlags f.flags) inst exec d a with
    | .error _ => true
    | .ok _ => false
  let element : Nat := if inst &&& aluHighD != 0 then 1 else 0
  let free : Freedom 32 :=
    if loose then Freedom.written r.written fun e => e == element else Freedom.exact
  let out : OutOperand 32 := { name := "d", layout := ⟨.bf16, 1⟩, rep := #v[r.d], free }
  return ⟨32, [.vgprs out, .status status (old ||| r.causes)]⟩

/-- A TRIG_PREOP mirror: read the status word (never written), the controls, EXEC, `d` and `a`
(two VGPRs each; the kernel reads only `a[1]`) and the selector `b`, run the kernel
`run flags inst exec d a[1] b`, and return `d` (one FP64 element per lane in two VGPRs; active
lanes free on NaN-free calls) and the unchanged status word.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:184-255 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:130-152 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def preopMirror {n : Nat} (status : String) (rule : UnaryFreedom)
    (run : BitVec 64 → BitVec 64 → BitVec n → Vector (Vgpr n) 2 → Vgpr n → Vgpr n →
      Except RjError (Vector (Vgpr n) 2)) : Mirror := fun f => do
  let old ← f.word status 32
  let inst ← f.instructionFlags
  let exec ← f.exec n
  let d ← f.vgprs "d" n 2
  let a ← f.vgprs "a" n 2
  let b ← f.vgpr "b" n
  let r ← run f.flags inst exec d a[1] b
  let loose := looseCall f.flags rule fun _ =>
    match run (unaryStrictFlags f.flags) inst exec d a[1] b with
    | .error _ => true
    | .ok _ => false
  let free : Freedom n := if loose then Freedom.written exec fun _ => true else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨.f64, 2⟩, rep := r, free }
  return ⟨n, [.vgprs out, .status status old]⟩

/-- A mirror whose controls are the scalar operand `mode` (the gfx908 FP16 SIN/COS entries take
`uint64_t mode` instead of an `instruction_flags` argument): read it and run `m` with it as the
instruction flags.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:291-337 @ e74d2436 -/
def withModeOperand (m : Mirror) : Mirror := fun f => do
  let mode ← f.word "mode" 64
  m { f with instructionFlags? := some mode }

end RjArith.Amdgpu.Math
