-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Mfma

/-!
# CDNA floating-point SMFMAC

The gfx942/gfx950 sparse MFMA with FP16, BF16 or FP8/BF8 inputs and FP32 results
(`smfmac_float.cpp`): A holds the two kept elements of every four along K (2:4 sparsity), whose
positions come from 2-bit selectors in `index`; D is read and written (the tied accumulator).

* the gfx942 forms in the exact modes run the CDNA3 integer model (`Gfx942.sparseExact`);
* otherwise the baseline `smfmac_float_kernel` runs: per output, D followed by `K / 2` `fmaf`
  steps over the selected products, with the inherited deterministic NaN priority
  (`matrixNanFma`) on Compatibility calls; the gfx950 forms clamp with FP16_OVFL.

The Compatibility (mode 7) results keep that NaN priority and are bit-exact (inventory
`nan_freedom` `none`); the other loose calls are NaN-free and use the C++ source order.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/smfmac_float.cpp:1-364 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:17-193 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Mfma.Smfmac
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Matrix RjArith.Amdgpu.Matrix.Mfma
open RjArith.Float.Half (bf16ToF32 f16ToF32)

/-- `smfmac_decode`: element `element` of lane `lane` of a packed operand of `bits`-bit elements
(at `flatIndex`), widened to FP32 (FP8/BF8 by `decodeFp8`, FNUZ when `fnuz`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:17-46 @ e74d2436 -/
def input {r : Nat} (bits : Nat) (bf fnuz : Bool) (v : Vector (Vgpr 64) r) (lane element : Nat) :
    BitVec 32 :=
  if bits = 8 then decodeFp8 bf fnuz ((Field.ofFlat 64 4 (flatIndex 64 4 lane element)).bits v 8)
  else
    let x := (Field.ofFlat 64 2 (flatIndex 64 2 lane element)).bits v 16
    if bf then bf16ToF32 x else f16ToF32 x

/-- The operand layout of `smfmac_float_kernel`: CDNA4 for the wide forms (`M * K * Bits` =
16384), CDNA3 otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:136-138 @ e74d2436 -/
def layout (m k bits : Nat) : SmfmacLayout :=
  let wide := m * k * bits = 16384
  if bits = 16 then (if wide then .cdna4F16 else .cdna3F16)
  else (if wide then .cdna4Fp8 else .cdna3Fp8)

/-- `smfmac_float_kernel<M, K, Bits, BfA, BfB, Fnuz>` at the baseline: output (`row`, `col`) is D
followed by `K / 2` steps over the kept A elements of the row (`smfmacSparseLoc`) times the B
elements (`smfmacDenseLoc`) at the selected depths `4 * (t / 2) + selector`, the selectors read
from `index` shifted right by `shift`: `matrixNanFma` when `preserve` (Compatibility), `fmaf`
otherwise. With `clamp`, an infinite result of a finite D whose factors are all finite becomes the
largest finite value of its sign. Each element is widened and decoded (`toExactF32`) once; the
chains run on the decoded factors (`fmaChainDec`, `nanFmaChainDec`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_float.h:48-193 @ e74d2436 -/
def kernel {dr ar br ir : Nat} (m k bits : Nat) (bfA bfB fnuz preserve clamp : Bool) (shift : Nat)
    (d : Vector (Vgpr 64) dr) (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br)
    (index : Vector (Vgpr 64) ir) : Vector (Vgpr 64) (m * m / 64) :=
  let lay := layout m k bits
  let rightF depth col :=
    let loc := smfmacDenseLoc lay m depth col
    input bits bfB fnuz b loc.1 loc.2
  let right := tabulate2 k m rightF
  let rightEF depth col := toExactF32 (Tab2.get right rightF depth col)
  let rightE := tabulate2 k m rightEF
  let rowF row t :=
    let loc := smfmacSparseLoc lay m k row (t / 2) (t % 2)
    let selector :=
      (word index ⟨0, loc.lane⟩).toNat >>> shift >>> (4 * loc.nibble + 2 * (t % 2)) % 4
    (input bits bfA fnuz a loc.lane loc.element, 4 * (t / 2) + selector)
  let rows := tabulate2 m (k / 2) rowF
  let rowEF row t := toExactF32 (Tab2.get rows rowF row t).1
  let rowsE := tabulate2 m (k / 2) rowEF
  let s : MfmaShape := ⟨m, k, 1⟩
  gather (m * m / 64) 64 (mfmaOutputCoord s) fun p =>
    let row := p.2.1
    let col := p.2.2
    let depth t := (Tab2.get rows rowF row t).2
    let x t := (Tab2.get rows rowF row t).1
    let y t := Tab2.get right rightF (depth t) col
    let xe t := Tab2.get rowsE rowEF row t
    let ye t := Tab2.get rightE rightEF (depth t) col
    let initial := word d (mfmaOutput s row col 0)
    let result : BitVec 32 :=
      if preserve then nanFmaChainDec (k / 2) x y xe ye initial
      else fmaChainDec .ab (k / 2) x y xe ye initial
    if clamp && Format.isInf .f32 result && Format.isFinite .f32 initial &&
        Nat.fold (k / 2) (fun t _ ok =>
          ok && Format.isFinite .f32 (x t) && Format.isFinite .f32 (y t)) true then
      result - 1
    else result

/-- `evaluate<M, K, Bits, BfA, BfB, Fnuz, Gfx942>`: the prologue accepts controls `0x7f`; the gfx942
forms run `Gfx942.sparseExact` in the exact modes (FP16_OVFL as its clamp); otherwise strict
modes are rejected and `kernel` runs with the ABID metadata shift (`smfmacIndexShift`), the
FP16_OVFL clamp on the gfx950 forms, and the NaN priority on Compatibility calls.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/smfmac_float.cpp:12-84 @ e74d2436 -/
def smfmacFloat {dr ar br ir : Nat} (m k bits : Nat) (bfA bfB fnuz gfx942 : Bool)
    (flags controls : BitVec 64) (d : Vector (Vgpr 64) dr) (a : Vector (Vgpr 64) ar)
    (b : Vector (Vgpr 64) br) (index : Vector (Vgpr 64) ir) : Except RjError (Out (m * m / 64)) := do
  let preserve := flags &&& semanticsMask == semCompatibility
  let flags ← prologue flags controls 0x7f
  let g := GuestFp.ofFlags flags
  if gfx942 && isExact flags then
    let format : Gfx942.Format :=
      if bits = 16 then (if bfA then .bf16 else .f16) else fp8Format bfA bfB
    return ⟨Gfx942.sparseExact format m k controls g.fp16Ovfl d a b index, false⟩
  rejectStrict flags
  let clamp := !gfx942 && g.fp16Ovfl
  return ⟨kernel m k bits bfA bfB fnuz preserve clamp (smfmacIndexShift (m * k / 64) controls) d a
    b index, true⟩

end RjArith.Amdgpu.Matrix.Mfma.Smfmac
