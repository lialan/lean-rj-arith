-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Packed U64 arithmetic (gfx1251)

`V_PK_ADD_NC_U64`, `V_PK_SUB_NC_U64` and `V_PK_LSHL_ADD_U64`: two U64 elements per lane, element
`e` in VGPRs `2e` (low) and `2e + 1` (high) of A, B (ADD/SUB), C (LSHL_ADD) and D; the
LSHL_ADD counts are one VGPR per element. `packedU64Element` is one element of the portable
`packed_u64_kernel<Op>` (the reference build has no AVX2), `packedU64` the template
`evaluate<Op>`. There is no DPP and no Wave64 form. Operand shapes depend on the operation
(`PackedU64Op.bRegs`, `PackedU64Op.cRegs`), as in upstream's `evaluate<Op>`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:17-36 @ e74d2436
-/
namespace RjArith.Int

/-- `PackedU64`: the operation of a packed U64 entry point.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.h:8 @ e74d2436 -/
inductive PackedU64Op where
  | add
  | sub
  | shiftAdd
  deriving DecidableEq, Repr

/-- VGPRs of `b`: two U32 counts for SHIFT_ADD, else two U64 elements.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:173-181 @ e74d2436 -/
def PackedU64Op.bRegs : PackedU64Op → Nat
  | .shiftAdd => 2
  | _ => 4

/-- VGPRs of `c`: the SHIFT_ADD addends; ADD and SUB have no `c` (a null pointer upstream).
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:173-181 @ e74d2436 -/
def PackedU64Op.cRegs : PackedU64Op → Nat
  | .shiftAdd => 4
  | _ => 0

/-- Instruction controls `evaluate<Op>` accepts: none for SHIFT_ADD, else NEG_LO_A/B, NEG_HI_A/B
and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:16-20 @ e74d2436 -/
def PackedU64Op.supported : PackedU64Op → BitVec 64
  | .shiftAdd => 0
  | _ => pkNegLoA ||| pkNegLoB ||| pkNegHiA ||| pkNegHiB ||| pkClamp

/-- One ADD/SUB element of `packed_u64_kernel<Op>`: element `e`'s NEG_A and NEG_B (SUB flips
NEG_B) select `x + y`, `x - y`, `y - x` or `-(x + y)`; with CLAMP the mathematical result
saturates to `[0, UINT64_MAX]` (a negated sum is 0), otherwise it wraps.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:146-152,181-195 @ e74d2436 -/
def packedU64Element (op : PackedU64Op) (mode : BitVec 64) (e : Nat) (x y : BitVec 64) :
    BitVec 64 :=
  let negativeA := mode &&& (pkNegLoA <<< (e * 3)) != 0
  let isSub : Bool := match op with
    | .sub => true
    | _ => false
  let negativeB := (mode &&& (pkNegLoB <<< (e * 3)) != 0) != isSub
  let difference := negativeA != negativeB
  let clamp := mode &&& pkClamp != 0
  let left := if negativeA && difference then y else x
  let right := if negativeA && difference then x else y
  let value := if difference then left - right else left + right
  if clamp then
    if difference then (if left < right then 0 else value)
    else if negativeA then 0
    else if value < left then BitVec.allOnes 64
    else value
  else if negativeA && !difference then 0 - value
  else value

/-- `evaluate<Op>`: resolve Compatibility to strict, validate the controls (`op.supported`
accepted; any of bits 32..63 is `INVALID_FLAGS`), change nothing for an empty EXEC, otherwise
stage both elements of every lane (SHIFT_ADD: `(x << (count & 63)) + z`) and write D0..D3 in
active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:11-41 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:81-165 @ e74d2436 -/
def packedU64 (op : PackedU64Op) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a : Vector (Vgpr 32) 4) (b : Vector (Vgpr 32) op.bRegs) (c : Vector (Vgpr 32) op.cRegs) :
    Except RjError (Vector (Vgpr 32) 4) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~op.supported)
  if exec == 0 then return d
  return Wide.mapExecRegs exec d fun i =>
    let element (e : Nat) : BitVec 64 :=
      let x := Wide.pairAt a (2 * e) i
      match op with
      | .shiftAdd => (x <<< ((Wide.regAt b e i &&& 63).setWidth 64)) + Wide.pairAt c (2 * e) i
      | .add | .sub => packedU64Element op mode e x (Wide.pairAt b (2 * e) i)
    let e0 := Wide.words64 (element 0)
    let e1 := Wide.words64 (element 1)
    #v[e0[0], e0[1], e1[0], e1[1]]

/-! ## Element facts (all inputs, by `bv_decide`) -/

/-- Without modifiers ADD and SUB wrap. -/
theorem packedU64Element_plain (x y : BitVec 64) (e : Nat) :
    packedU64Element .add 0 e x y = x + y ∧ packedU64Element .sub 0 e x y = x - y := by
  simp [packedU64Element]

/-- Clamped SUB saturates at zero. -/
theorem packedU64Element_sub_clamp (x y : BitVec 64) :
    packedU64Element .sub pkClamp 0 x y = if x < y then 0 else x - y := by
  simp [packedU64Element, pkClamp, pkNegLoA, pkNegLoB]

end RjArith.Int
