-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Wmma1250

/-!
# gfx1250 floating-point SWMMAC

The baseline (CPU level 0) kernel of the gfx1250 sparse floating-point SWMMAC entry points
(`swmmac_gfx1250_float.cpp`, `swmmac1250_float_kernel<Bits, BfA, BfB, Form>`): 16-bit inputs
with K = 64 (FP16 or BF16; FP32, packed FP16, packed BF16 or BF16F32 results) and OCP FP8/BF8
inputs with K = 128 (FP32 or packed FP16 results). D is the tied accumulator. The compressed A row
selects one dense B row per term through two-bit metadata (`gfx1250SparseSelected`);
INDEX_KEY_1 shifts every metadata word right by 16 first. Loose runs a host `fmaf` chain;
Compatibility (raw mode 7) the `matrix_nan_fma` chain with its deterministic NaN priority. Packed
results round once to nearest even and saturate under FP16_OVFL in every mode.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:10-52 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:41-91 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix
open RjArith RjArith.Float RjArith.Matrix

/-- Binary-observed: the loose gfx1250 SWMMAC baseline `__builtin_fmaf(values[t],
right[selected[t]][col], acc)` calls `fmaf` with the A value first.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:121-126 @ e74d2436 -/
def swmmacFmaOrder : FmaOrder := .ab

/-- The template arguments of `swmmac1250_float_kernel`: element width (16 or 8), BF16/BF8 A and
B, and the result form (0 FP32, 1 packed FP16, 2 packed BF16, 3 packed BF16 from FP32 C).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:41-45 @ e74d2436 -/
structure SwmmacFloat where
  bits : Nat
  bfA : Bool
  bfB : Bool
  form : Nat
  deriving DecidableEq, Repr

namespace SwmmacFloat

/-- `K`: 64 for 16-bit inputs, 128 for FP8/BF8.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:46 @ e74d2436 -/
def kSize (s : SwmmacFloat) : Nat := if s.bits = 16 then 64 else 128

/-- The VGPRs of D: 8 for FP32 and BF16F32 (FP32 C, of which only the first four are written),
4 for the packed FP16/BF16 forms.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:617-621 @ e74d2436 -/
def dRegs (s : SwmmacFloat) : Nat := if s.form = 1 ∨ s.form = 2 then 4 else 8

/-- The index VGPRs: one for 16-bit inputs, two for FP8/BF8.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:27-28 @ e74d2436 -/
def indexRegs (s : SwmmacFloat) : Nat := if s.bits = 16 then 1 else 2

end SwmmacFloat

/-- `smfmac_decode<Count, Bits, Bf, false, 32>` element `i`: the flat `Bits`-bit element widened
(FP8/BF8 by `fp8ToF32`, FP16/BF16 by `f16ToF32`/`bf16ToF32`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:18-47 @ e74d2436 -/
def swmmacDecode {r : Nat} (bits : Nat) (bf : Bool) (v : Vector (Vgpr 32) r) (i : Nat) :
    BitVec 32 :=
  let field := Field.ofFlat 32 (32 / bits) i
  if bits = 8 then fp8ToF32 bf (field.bits v 8)
  else if bf then bf16ToF32 (field.bits v 16) else f16ToF32 (field.bits v 16)

/-- `swmmac1250_narrow<Bf16>(value, saturate)`: BF16 rounds to nearest even (a NaN whose low half
is nonzero gets the discarded-payload marker `0x10000` first), FP16 uses `float_to_f16`; with
`saturate` an infinite result becomes the largest finite value of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:19-39 @ e74d2436 -/
def swmmacNarrow (bf16 : Bool) (x : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let result : BitVec 16 :=
    if bf16 then
      let bits := x.toNat
      let bits :=
        if bits &&& 0x7f800000 != 0x7f800000 then bits + 0x7fff + (bits >>> 16 &&& 1)
        else if bits &&& 0xffff != 0 then bits ||| 0x10000 else bits
      BitVec.ofNat 16 (bits >>> 16)
    else f32ToF16 x saturate
  let infinity : BitVec 16 := if bf16 then 0x7f80 else 0x7c00
  if saturate && result &&& 0x7fff == infinity then result &&& 0x8000 ||| (infinity - 1) else result

/-- The `swmmac1250_float_kernel` accumulator of element (`row`, `col`): the packed FP16/BF16 half
of D (forms 1 and 2), else D's FP32 word.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:65-73 @ e74d2436 -/
def swmmacInitial {r : Nat} (form : Nat) (d : Vector (Vgpr 32) r) (row col : Nat) : BitVec 32 :=
  if form = 1 then f16ToF32 ((gfx1250PackedOutput row col).bits d 16)
  else if form = 2 then bf16ToF32 ((gfx1250PackedOutput row col).bits d 16)
  else word d (gfx1250Output row col)

/-- `evaluate<Bits, BfA, BfB, Form>` with the baseline `swmmac1250_float_kernel`: the prologue
(only INDEX_KEY_1 accepted), the metadata shift, A/B decoded once (`values[row][t]` at
`swmmac1250_input_index<Bits, K / 8>`, `right[k][col]` at `<Bits, K / 4>`), the selected B rows,
and per element the ordered reduction of `sparse_float_row` (`swmmacFmaOrder` in Loose,
`nanFmaChain` in raw Compatibility) from D. Forms 0 stores FP32; forms 1..3 pack rows `2g`,
`2g + 1` (`swmmacNarrow`, BF16 for forms 2 and 3, saturating under FP16_OVFL) into VGPRs 0..3;
form 3 leaves VGPRs 4..7 of D unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_gfx1250_float.cpp:12-52 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:43-91 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:50-129 @ e74d2436 -/
def swmmacFloat {dr ar br ir : Nat} (s : SwmmacFloat) (flags controls : BitVec 64)
    (d : Vector (Vgpr 32) dr) (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br)
    (index : Vector (Vgpr 32) ir) : Except RjError (Vector (Vgpr 32) dr) := do
  loosePrologue flags controls swmmacIndexKey1
  let compat := flags &&& semanticsMask == semCompatibility
  let index : Vector (Vgpr 32) ir :=
    if controls &&& swmmacIndexKey1 != 0 then index.map (fun v : Vgpr 32 => v.map fun w : BitVec 32 => w >>> 16) else index
  let kSize := s.kSize
  let perWord := 32 / s.bits
  let valueF row t := swmmacDecode s.bits s.bfA a (gfx1250Input perWord (kSize / 8) row t)
  let rightF k col := swmmacDecode s.bits s.bfB b (gfx1250Input perWord (kSize / 4) col k)
  let selectedF row t := gfx1250SparseSelected index (kSize / 4) row t
  let values := tabulate2 16 (kSize / 2) valueF
  let right := tabulate2 kSize 16 rightF
  let selected := tabulate2 16 (kSize / 2) selectedF
  let elem row col :=
    let x t := Tab2.get values valueF row t
    let y t := Tab2.get right rightF (Tab2.get selected selectedF row t) col
    let initial := swmmacInitial s.form d row col
    if compat then nanFmaChain (kSize / 2) x y initial
    else fmaChain .f32 swmmacFmaOrder (kSize / 2) x y initial
  let saturate := flags &&& fp16Ovfl != 0
  return gather dr 32 id fun w =>
    if s.form = 0 then
      (if w.reg < 8 then elem (gfx1250OutputCoord w).1 (gfx1250OutputCoord w).2 else word d w)
    else if w.reg < 4 then
      let p := gfx1250PackedOutputPairCoord w
      packPair (swmmacNarrow (s.form ≥ 2) · saturate) (elem (2 * p.1) p.2) (elem (2 * p.1 + 1) p.2)
    else word d w

end RjArith.Amdgpu.Matrix
