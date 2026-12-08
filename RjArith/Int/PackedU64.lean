-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Packed U64 arithmetic (gfx1251)

`V_PK_ADD_NC_U64`, `V_PK_SUB_NC_U64` and `V_PK_LSHL_ADD_U64`: two U64 elements per lane, element
`e` in VGPRs `2e` (low) and `2e + 1` (high) of A, B (ADD/SUB), C (LSHL_ADD) and D; the
LSHL_ADD counts are one VGPR per element; the header restricts active counts to [0,4]
(`packedU64ShiftAdd` gives the behaviour outside it). `packedU64Element` is one element of the portable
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
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:114-121 @ e74d2436 -/
def PackedU64Op.bRegs : PackedU64Op → Nat
  | .shiftAdd => 2
  | _ => 4

/-- VGPRs of `c`: the SHIFT_ADD addends; ADD and SUB have no `c` (a null pointer upstream).
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:114-121 @ e74d2436 -/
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
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:86-92,121-135 @ e74d2436 -/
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

/-- One SHIFT_ADD element of the portable `packed_u64_kernel<ShiftAdd>`:
`(x << (count & 63)) + z`.

The header restricts active counts to [0,4]. For counts of 64 and above, upstream CPU level 0
(this loop, the reference) computes `(x << (count & 63)) + z`, while the AVX2/AVX-512 levels
(`_mm256_sllv_epi64`/`_mm512_sllv_epi64`, which give 0 for such counts) return `z`. The Lean
model follows level 0; counts above 4 are outside the contract, so no proof should rely on
them.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:31-36 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:116-119 @ e74d2436 -/
def packedU64ShiftAdd (x : BitVec 64) (count : BitVec 32) (z : BitVec 64) : BitVec 64 :=
  (x <<< ((count &&& 63).setWidth 64)) + z

/-- `evaluate<Op>`: resolve Compatibility to strict, validate the controls (`op.supported`
accepted; any of bits 32..63 is `INVALID_FLAGS`), change nothing for an empty EXEC, otherwise
stage both elements of every lane and write D0..D3 in active lanes. Element `e` reads VGPRs
`2e`, `2e + 1` of A and D, and of B (ADD/SUB) or C (SHIFT_ADD); the SHIFT_ADD count is VGPR `e`
of B (`packedU64ShiftAdd`, which documents the count contract and the CPU-level difference for
counts of 64 and above).
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64.cpp:11-41 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:81-165 @ e74d2436 -/
def packedU64 (op : PackedU64Op) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a : Vector (Vgpr 32) 4) (b : Vector (Vgpr 32) op.bRegs) (c : Vector (Vgpr 32) op.cRegs) :
    Except RjError (Vector (Vgpr 32) 4) := do
  let flags := resolveCompatibility flags semStrict
  validate flags (mode &&& ~~~op.supported)
  if exec == 0 then return d
  return Wide.mapExecRegs exec d fun i =>
    let pair (v : Vector (Vgpr 32) 4) (e : Fin 2) : BitVec 64 :=
      v[2 * e.val + 1][i] ++ v[2 * e.val][i]
    let element (e : Fin 2) : BitVec 64 :=
      match op, b, c with
      | .shiftAdd, (b : Vector (Vgpr 32) 2), (c : Vector (Vgpr 32) 4) =>
        packedU64ShiftAdd (pair a e) b[e][i] (pair c e)
      | .add, (b : Vector (Vgpr 32) 4), _ => packedU64Element .add mode e.val (pair a e) (pair b e)
      | .sub, (b : Vector (Vgpr 32) 4), _ => packedU64Element .sub mode e.val (pair a e) (pair b e)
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
