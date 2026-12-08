-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fp64

/-!
# gfx1251 packed FP64

The kernels of `src/fp/packed_f64_gfx1251.cpp`: `V_PK_{ADD,MUL,FMA,MIN_NUM,MAX_NUM}_F64`, Wave32,
two FP64 elements per lane in four VGPRs (element `e` in VGPRs `2e` and `2e + 1`). The whole
instruction is validated first; each element then runs an existing FP64 entry point on every
lane (`F64.entry`: gfx12 ADD, gfx1250 MUL and FMA, the number-preferring MIN/MAX) with its
element's NEG bits and PK_CLAMP as ALU modifiers, in loose semantics (Compatibility kept for
the composed entries); `publish` canonicalizes two-NaN selections, flushes subnormal outputs
and writes the active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp:1-155 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.F64
open RjArith RjArith.Float

/-- One element of a packed FP64 operand: VGPRs `2e` and `2e + 1`. -/
def elementF64 (v : Vector (Vgpr 32) 4) (e : Fin 2) : Vector (Vgpr 32) 2 :=
  if e.val = 0 then #v[v[0], v[1]] else #v[v[2], v[3]]

/-- The result of one element (`e`): the composed FP64 entry on all 32 lanes, with the
element's NEG bits (A, B, C at ALU NEG_A/NEG_B/NEG_C) and PK_CLAMP as ALU_CLAMP. ADD is the gfx12
entry, MUL and FMA the gfx1250 entries, MIN_NUM and every other operation the MIN_NUM/MAX_NUM
entries (`maxNum` upstream's final `else`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp:78-104 @ e74d2436 -/
def packedElement (op : Op) (numeric inst : BitVec 64) (e : Fin 2) (a b c : Vector (Vgpr 32) 4) :
    Except RjError (Vector (Vgpr 32) 2) :=
  let modifiers := ((inst >>> (3 * e.val)) &&& 7) ||| (if inst &&& pkClamp != 0 then aluClamp else 0)
  let a := elementF64 a e
  let b := elementF64 b e
  let c := elementF64 c e
  let all := BitVec.allOnes 32
  match op with
  | .add => entry semStrict .add { acceptExact := true } numeric modifiers all noSource a b noSource
  | .mul => entry semBestEffort .mul { cdna := true } numeric modifiers all noSource a b noSource
  | .fma => entry semBestEffort .fma { cdna := true } numeric modifiers all noSource a b c
  | .minNum => entry semStrict .minNum {} numeric modifiers all noSource a b noSource
  | _ => entry semStrict .maxNum {} numeric modifiers all noSource a b noSource

/-- Publish the element results (`publish_scalar`): a selection without PK_CLAMP whose raw A
and B elements are both NaN gives `0x7ff8000000000000`; with output flushing a zero or subnormal
becomes the zero of its sign; then the active lanes are written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp:11-43 @ e74d2436 -/
def publish (selection : Bool) (g : GuestFp) (exec : BitVec 32) (inst : BitVec 64)
    (d : Vector (Vgpr 32) 4) (result a b : Vector (Vgpr 32) 4) : Vector (Vgpr 32) 4 :=
  let fix (e : Fin 2) : Vector (BitVec 64) 32 := Vector.ofFn fun i =>
    let bits := laneF64 (elementF64 result e) i
    let bits :=
      if selection && inst &&& pkClamp == 0 && isNaN (laneF64 (elementF64 a e) i) &&
          isNaN (laneF64 (elementF64 b e) i) then 0x7ff8000000000000
      else bits
    if g.flushOut && bits &&& infinity == 0 then bits &&& signBit else bits
  let r0 := writeF64 exec (elementF64 d 0) (fix 0)
  let r1 := writeF64 exec (elementF64 d 1) (fix 1)
  #v[r0[0], r0[1], r1[0], r1[1]]

/-- `packed<Op>` (`V_PK_*_F64`, gfx1251, Wave32): Compatibility resolves to loose; validate (the
NEG_LO/NEG_HI bits of the sources, PK_CLAMP; rounding, IEEE and denormal controls); no FP status;
strict is unsupported; an empty EXEC keeps D; best effort runs the loose model, and the composed
entries see Compatibility again when the call asked for it; each element (`packedElement`),
then `publish`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp:44-119 @ e74d2436 -/
def packed (op : Op) (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vector (Vgpr 32) 4) :
    Except RjError (Vector (Vgpr 32) 4) := do
  let fma := op == .fma
  let selection := op == .minNum || op == .maxNum
  let supported := pkNegLoA ||| pkNegLoB ||| pkNegHiA ||| pkNegHiB ||| pkClamp |||
    if fma then pkNegLoC ||| pkNegHiC else 0
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags (inst &&& ~~~supported)
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
  if exec == 0 then return d
  let flags := (flags &&& ~~~semanticsMask) ||| semLoose
  let numeric := if compatibility then (flags &&& ~~~semanticsMask) ||| semCompatibility else flags
  let r0 ← packedElement op numeric inst 0 a b c
  let r1 ← packedElement op numeric inst 1 a b c
  return publish selection (GuestFp.ofFlags flags) exec inst d #v[r0[0], r0[1], r1[0], r1[1]] a b

/-- A packed operand that no source reads. -/
def noSourcePacked : Vector (Vgpr 32) 4 := Vector.replicate 4 (Vector.replicate 32 0)

/-- `packed<Op>` with the sources A and B (ADD, MUL, MIN_NUM, MAX_NUM).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f64_gfx1251.cpp:121-126 @ e74d2436 -/
def packed2 (op : Op) (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vector (Vgpr 32) 4) :
    Except RjError (Vector (Vgpr 32) 4) :=
  packed op flags inst exec d a b noSourcePacked

/-- Packed MIN_NUM of two NaNs without CLAMP is the canonical `+qNaN`. -/
theorem packed_examples :
    let nan : Vector (Vgpr 32) 4 := Vector.replicate 4 (Vector.replicate 32 0xfff00001)
    (match packed .minNum 0 0 1 noSourcePacked nan nan noSourcePacked with
      | .ok v => v[0][0] == 0 && v[1][0] == 0x7ff80000 && v[3][0] == 0x7ff80000
      | .error _ => false) = true := by
  decide +kernel

end RjArith.Amdgpu.Fp.F64
