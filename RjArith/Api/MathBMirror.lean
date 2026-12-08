-- SPDX-License-Identifier: MIT
import RjArith.Api.MathUnary
import RjArith.Amdgpu.Math.Bf16
import RjArith.Amdgpu.Math.TrigPreop

/-!
# Mirror shapes of the TRIG_PREOP and gfx908 FP16 SIN/COS entries

The FP32, FP16 and BF16 entries of `RjArith.Api.MathB` use `unaryMirror` (for 16-bit formats
only the written half is free); TRIG_PREOP (`preopMirror`, an FP64 destination in two VGPRs with
a selector operand) has its own shape, and the gfx908 FP16 SIN/COS entries take their controls
as the `mode` operand (`halfTrigModeMirror`). NaN freedom follows docs/SPEC.md §3 and the
inventory's `nan_freedom` (`UnaryFreedom.nanFreeCall`): mode 0 is loose, modes 1 and 7 per the
entry's rule, every other mode bit-exact.
-/
namespace RjArith.Amdgpu.Math
open RjArith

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
  let nanFree := rule.nanFreeCall f.flags fun _ =>
    match run (unaryStrictFlags f.flags) inst exec d a[1] b with
    | .error _ => true
    | .ok _ => false
  let free : Freedom n := if nanFree then Freedom.written exec fun _ => true else Freedom.exact
  let out : OutOperand n := { name := "d", layout := ⟨.f64, 2⟩, rep := r, free }
  return ⟨n, [.vgprs out, .status status old]⟩

/-- A mirror whose controls are the scalar operand `mode` (the gfx908 FP16 SIN/COS entries take
`uint64_t mode` instead of an `instruction_flags` argument): read it and run `m` with it as the
instruction flags.
Upstream: emulation/rocjitsu/lib/arith/src/math/half_trig.cpp:291-337 @ e74d2436 -/
def halfTrigModeMirror (m : Mirror) : Mirror := fun f => do
  let mode ← f.word "mode" 64
  m { f with instructionFlags? := some mode }

end RjArith.Amdgpu.Math
