-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Accumulate

/-!
# gfx1250 floating-point WMMA

The baseline (CPU level 0) kernels of the gfx1250 dense floating-point WMMA entry points and the
gfx1251 FP64 WMMA:

* `wmmaF32`: `V_WMMA_F32_16X16X4_F32` (`wmma_gfx1250_f32.cpp`, `gfx1250_f32.h`);
* `wmmaHalfF32`/`wmmaHalfPacked`: the FP16/BF16-input forms with FP32 or packed 16-bit results
  (`wmma_gfx1250_half.cpp`, `gfx1250_half.h`; `HalfForm` is upstream's `Wmma1250Form`);
* `wmmaFp8F32`/`wmmaFp8F16`: the OCP FP8/BF8 forms, K = 64 and 128 (`wmma_gfx1250_fp8.cpp`);
* `wmmaMixed`: the mixed-format FP8/BF8/FP6/BF6/FP4 forms, unscaled and block-scaled, 16 or 32
  rows (`wmma_gfx1250_mixed.cpp`, `gfx1250_mixed.h`);
* `wmmaF64`: `V_WMMA_F64_16X16X4_F64` (`wmma_gfx1251_f64.cpp`, `dense_f64_kernel<16, 1, 32>`).

Every entry resolves Compatibility to Loose and rejects the exact modes 2 and 3 after validating
its controls (`loosePrologue`); modes 0, 1 and 7 run the same reduction, except where the
compatibility path differs: the packed-C modifiers and inline C of the 16-bit-result forms, the
FP16_OVFL saturation of the half forms, and the BF16F32 NaN repair. Inputs are decoded once into
tables, each output word is computed from its own coordinates (`RjArith.Matrix.gather` with the
output layout's inverse), and the reductions use the host operations in the binary-observed
operand orders below (gap G4).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:14-103 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:14-80 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:11-80 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix
open RjArith RjArith.Float RjArith.Matrix
open RjArith.Float.Half (bf16ToF32 f16ToF32 fp8ToF32 floatToF16)

/-! ## Controls -/

/-- `RJ_ARITH_WMMA_NEG_LO_A` (accepted and ignored by the FP32-accumulating gfx1250 forms; A
negation of the FP64 form).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:250 @ e74d2436 -/
def wmmaNegLoA : BitVec 64 := 0x1
/-- `RJ_ARITH_WMMA_NEG_LO_B`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:251 @ e74d2436 -/
def wmmaNegLoB : BitVec 64 := 0x2
/-- `RJ_ARITH_WMMA_NEG_C`: negate C (after ABS_C).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:252 @ e74d2436 -/
def wmmaNegC : BitVec 64 := 0x4
/-- `RJ_ARITH_WMMA_NEG_HI_A`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:253 @ e74d2436 -/
def wmmaNegHiA : BitVec 64 := 0x8
/-- `RJ_ARITH_WMMA_NEG_HI_B`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:254 @ e74d2436 -/
def wmmaNegHiB : BitVec 64 := 0x10
/-- `RJ_ARITH_WMMA_ABS_C`: clear C's sign.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:255 @ e74d2436 -/
def wmmaAbsC : BitVec 64 := 0x20
/-- `RJ_ARITH_WMMA_INLINE_C`: packed-C forms broadcast `c[0][0]`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:68 @ e74d2436 -/
def wmmaInlineC : BitVec 64 := 0x400
/-- `RJ_ARITH_WMMA_MIXED_NEG_C`: negate C of the mixed-format forms (after ABS).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:564 @ e74d2436 -/
def wmmaMixedNegC : BitVec 64 := 0x40
/-- `RJ_ARITH_WMMA_MIXED_ABS_C`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:565 @ e74d2436 -/
def wmmaMixedAbsC : BitVec 64 := 0x80

/-- `kWmmaInstructionFlags`: the six A/B/C sign controls every dense gfx1250 FP form accepts.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/flags.h:12-14 @ e74d2436 -/
def wmmaInstructionFlags : BitVec 64 :=
  wmmaNegLoA ||| wmmaNegLoB ||| wmmaNegC ||| wmmaNegHiA ||| wmmaNegHiB ||| wmmaAbsC

/-! ## Prologue and C -/

/-- Reject the exact modes (`(flags & RJ_ARITH_SEMANTICS_MASK) >= BIT_EXACT_STRICT`) of
resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:33-35 @ e74d2436 -/
def rejectExact (flags : BitVec 64) : Except RjError Unit :=
  if semStrict ≤ flags &&& semanticsMask then .error .unsupportedSemantics else .ok ()

/-- The prologue of the dense gfx1250/gfx1251 FP forms and the gfx1250 SWMMAC: resolve
Compatibility to Loose, reject controls outside `allowed` and FP flags other than the ignored
guest controls (INVALID_FLAGS), then the exact modes (UNSUPPORTED_SEMANTICS), all before any
operand is read.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:26-35 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_f32.cpp:21-28 @ e74d2436 -/
def loosePrologue (flags controls allowed : BitVec 64) : Except RjError Unit := do
  let flags := resolveCompatibility flags semLoose
  validate flags (controls &&& ~~~allowed) (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  rejectExact flags

/-- `gfx1250_accumulator`: ABS_C clears the sign of C's encoding, then NEG_C flips it.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:19-28 @ e74d2436 -/
def accumulator (w : BitVec 32) (controls : BitVec 64) : BitVec 32 :=
  let w := if controls &&& wmmaAbsC != 0 then w &&& 0x7fffffff else w
  if controls &&& wmmaNegC != 0 then w ^^^ 0x80000000 else w

/-! ## Binary-observed operand orders (gap G4)

Each rule below was read from the pinned CPU-level-0 object of its kernel
(`build-e74d2436/lib/arith/src/CMakeFiles/rj_arith.dir/wmma/*.cpp.o`, `objdump -d`; AT&T syntax,
so the destination register, which is the first source, is listed last). -/

/-- Binary-observed: the baseline gfx1250 FP16 → FP32 reduction (`acc += x * y`,
`evaluate<F32F16>` in `wmma_gfx1250_half.cpp`) and the FP8/BF8 K = 64 FP32-output reductions
(`evaluate<64, *, *, false>` in `wmma_gfx1250_fp8.cpp`) vectorise four K at a time: `mulps` with
the B values as first source, then four `addss` with the product first for `k % 4` in {0, 1, 2}
and the accumulator first for `k % 4 = 3`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:81-88 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:72-74 @ e74d2436 -/
def gfx1250AddOrderP : MulAddOrder := ⟨true, fun k => k % 4 != 3⟩

/-- Binary-observed: the baseline gfx1250 FP16 → packed FP16 reduction (`evaluate<F16>`) and the
other FP8/BF8 reductions (K = 128, and every packed FP16 output): `mulps` with the B values first,
then `addss` with the accumulator first for `k % 4` in {0, 3} and the product first for {1, 2}.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:81-88 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:72-74 @ e74d2436 -/
def gfx1250AddOrderQ : MulAddOrder := ⟨true, fun k => k % 4 == 1 || k % 4 == 2⟩

/-- Binary-observed: the unscaled gfx1250 mixed-format reduction (`gfx1250_mixed_kernel<M, 0>`)
vectorises over columns: `mulps` with the A value first, then `addps` with the accumulator first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:97-101 @ e74d2436 -/
def gfx1250MixedAddOrder : MulAddOrder := ⟨false, fun _ => false⟩

/-- Binary-observed: `V_WMMA_F32_16X16X4_F32`'s baseline `__builtin_fmaf(rows[row][k],
columns[k][col], acc)` calls `fmaf` with the B value first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_f32.h:38-44 @ e74d2436 -/
def wmmaF32FmaOrder : FmaOrder := .ba

/-- Binary-observed: the BF16-input WMMA reductions (`evaluate<F32Bf16>`, `<Bf16>`, `<Bf16F32>`)
call `fmaf(x, y, acc)` with the A value first.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:84-86 @ e74d2436 -/
def wmmaBf16FmaOrder : FmaOrder := .ab

/-- Binary-observed: the scaled mixed-format block dots (`gfx1250_mixed_kernel<M, Block>`) call
`fmaf` with the B value first; the scaled block sum is then added with the scaled value as first
source (`addss scaled, result`), see `gfx1250ScaledAddFirst`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:81-94 @ e74d2436 -/
def gfx1250ScaledFmaOrder : FmaOrder := .ba

/-- Binary-observed: `result[row][col] += scaled` of the scaled mixed-format kernel compiles to
`scaled + result` (the scaled block value is the first source).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:91-93 @ e74d2436 -/
def gfx1250ScaledAddFirst : Bool := true

/-- Binary-observed: the gfx1251 FP64 WMMA baseline `::fma(rows[row][k], columns[k][col], acc)`
calls `fma` with the B value first.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:136-143 @ e74d2436 -/
def wmmaF64FmaOrder : FmaOrder := .ba

/-! ## FP32 16×16×4 -/

/-- The baseline `wmma_gfx1250_f32_kernel`: element (`row`, `col`) is C (ABS/NEG) followed by four
`fmaf` steps over K (`wmmaF32FmaOrder`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_f32.h:14-47 @ e74d2436 -/
def wmmaF32Kernel {ar br cr : Nat} (controls : BitVec 64) (a : Vector (Vgpr 32) ar)
    (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) : Vector (Vgpr 32) 8 :=
  gather 8 32 gfx1250OutputCoord fun x =>
    fmaChain .f32 wmmaF32FmaOrder 4 (fun k => word a (gfx1250F32Input x.1 k))
      (fun k => word b (gfx1250F32Input x.2 k))
      (accumulator (word c (gfx1250Output x.1 x.2)) controls)

/-- `rj_arith_v_wmma_f32_16x16x4_f32_w32`: the prologue (`kWmmaInstructionFlags`), then
`wmmaF32Kernel`. A and B are 2 VGPRs, C and D 8.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_f32.cpp:16-43 @ e74d2436 -/
def wmmaF32 {ar br cr : Nat} (flags controls : BitVec 64) (a : Vector (Vgpr 32) ar)
    (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) : Except RjError (Vector (Vgpr 32) 8) := do
  loosePrologue flags controls wmmaInstructionFlags
  return wmmaF32Kernel controls a b c

/-! ## FP16/BF16 inputs -/

/-- `Wmma1250Form`: FP16 → FP32, BF16 → FP32, FP16 → packed FP16, BF16 → packed BF16, and BF16
with FP32 C and a packed BF16 result.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_backends.h:20 @ e74d2436 -/
inductive HalfForm where
  | f32F16
  | f32Bf16
  | f16
  | bf16
  | bf16F32
  deriving DecidableEq, Repr

namespace HalfForm

/-- BF16 inputs (`Bf16`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:21 @ e74d2436 -/
def bf16Inputs : HalfForm → Bool
  | .f32F16 | .f16 => false
  | _ => true

/-- Same-type packed C (`PackedC`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:22 @ e74d2436 -/
def packedC : HalfForm → Bool
  | .f16 | .bf16 => true
  | _ => false

/-- The VGPRs of C: 8 FP32 words, 4 packed words, or the single inline word when a packed-C
form has INLINE_C.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:56-67 @ e74d2436 -/
def cRegs (form : HalfForm) (controls : BitVec 64) : Nat :=
  if form.packedC then (if controls &&& wmmaInlineC != 0 then 1 else 4) else 8

/-- The decode-once table entry of an FP32-widened input: BF16 forms (fused `fmaf` chains)
`toExactF32`, FP16 forms (rounded products) `exactProductFactor?`. -/
def decode (form : HalfForm) : BitVec 32 → Option Exact :=
  if form.bf16Inputs then toExactF32 else exactProductFactor?

end HalfForm

/-- `gfx1250_read_c<Form>` after the packed-C adjustments of `evaluate` (`compat`: raw
Compatibility): FP32 C is C's word with ABS/NEG; packed C widens the row's half (FP16 or BF16),
Compatibility ignoring ABS/NEG; with INLINE_C (packed forms) every element reads `c[0][0]`, as
the inherited FP32 encoding in Compatibility and as a widened low half otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:29-45 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:36-48 @ e74d2436 -/
def halfInitial {cr : Nat} (form : HalfForm) (compat : Bool) (controls : BitVec 64)
    (c : Vector (Vgpr 32) cr) (row col : Nat) : BitVec 32 :=
  let widen (h : BitVec 16) : BitVec 32 := if form.bf16Inputs then bf16ToF32 h else f16ToF32 h
  if form.packedC then
    let controls := if compat then controls &&& ~~~(wmmaAbsC ||| wmmaNegC) else controls
    if controls &&& wmmaInlineC != 0 then
      accumulator (if compat then word c ⟨0, 0⟩ else widen ((word c ⟨0, 0⟩).setWidth 16)) controls
    else accumulator (widen ((gfx1250PackedOutput row col).bits c 16)) controls
  else accumulator (word c (gfx1250Output row col)) controls

/-- A decoded FP16 or BF16 input element (`left[i]`/`right[i]` at `gfx1250_half_index(index, k)`
of the flattened eight-VGPR operand).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:69-75 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:15-18 @ e74d2436 -/
def halfInput {r : Nat} (bf16 : Bool) (v : Vector (Vgpr 32) r) (index k : Nat) : BitVec 32 :=
  let h := (Field.ofFlat 32 2 (gfx1250Input 2 8 index k)).bits v 16
  if bf16 then bf16ToF32 h else f16ToF32 h

/-- Binary-observed: `acc += initial` after the BF16 dot of the FP32-C BF16 forms
(`evaluate<F32Bf16>`, `<Bf16F32>`) compiles to `acc + initial` (the dot is the first source).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:90-92 @ e74d2436 -/
def halfDotThenC (dot initial : BitVec 32) : BitVec 32 := Host.add .f32 dot initial

/-- `gfx1250_repair_nan`: a NaN result is recomputed with `matrix_nan_fma` (the dot from +0, then
`matrix_nan_fma(dot, 1.0f, initial)`); other values are kept.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:47-59 @ e74d2436 -/
def halfRepairNan (value : BitVec 32) (x y : Nat → BitVec 32) (initial : BitVec 32) :
    BitVec 32 :=
  if !Fp.isNaNF32 value then value
  else matrixNanFma (nanFmaChain 32 x y 0) 0x3f800000 initial

/-- Element (`row`, `col`) of a half form before narrowing: FP16 forms start at C and add rounded
products (`gfx1250AddOrderP` for FP32 results, `gfx1250AddOrderQ` for packed FP16); BF16 forms
chain `fmaf` (`wmmaBf16FmaOrder`), the FP32-C ones from +0 and adding C last
(`halfDotThenC`); BF16F32 in Compatibility repairs NaN results (`halfRepairNan`). `xe`/`ye` are
the decoded inputs (`HalfForm.decode`): the chains are the decode-once forms of `mulAddChain` and
`fmaChain .f32` (`fmaChainDec_eq`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:76-100 @ e74d2436 -/
def halfElem (form : HalfForm) (compat : Bool) (x y : Nat → BitVec 32)
    (xe ye : Nat → Option Exact) (initial : BitVec 32) : BitVec 32 :=
  match form with
  | .f32F16 => mulAddChainDec gfx1250AddOrderP 32 x y xe ye initial
  | .f16 => mulAddChainDec gfx1250AddOrderQ 32 x y xe ye initial
  | .bf16 => fmaChainDec wmmaBf16FmaOrder 32 x y xe ye initial
  | .f32Bf16 => halfDotThenC (fmaChainDec wmmaBf16FmaOrder 32 x y xe ye 0) initial
  | .bf16F32 =>
    let acc := halfDotThenC (fmaChainDec wmmaBf16FmaOrder 32 x y xe ye 0) initial
    if compat then halfRepairNan acc x y initial else acc

/-- The packed FP16 narrowing of `gfx1250_write_result<F16>`: nearest even, and with `saturate`
finite overflow and infinities become the largest finite value of their sign.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:73-81 @ e74d2436 -/
def narrowF16 (x : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let v := floatToF16 x saturate
  if saturate && v &&& 0x7fff == 0x7c00 then v &&& 0x8000 ||| 0x7bff else v

/-- The packed BF16 narrowing of `gfx1250_write_result<Bf16/Bf16F32>`: truncation (the high half),
and with `saturate` infinities become the largest finite value of their sign.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:82-88 @ e74d2436 -/
def narrowBf16Trunc (x : BitVec 32) (saturate : Bool) : BitVec 16 :=
  let v := (x >>> 16).setWidth 16
  if saturate && v &&& 0x7fff == 0x7f80 then v &&& 0x8000 ||| 0x7f7f else v

/-- A packed result word: the narrowed elements of rows `2g` (low half) and `2g + 1`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:91-92 @ e74d2436 -/
def packPair (narrow : BitVec 32 → BitVec 16) (lo hi : BitVec 32) : BitVec 32 :=
  (narrow lo).setWidth 32 ||| (narrow hi).setWidth 32 <<< 16

/-- The shared part of the half forms' `evaluate`: the prologue (`kWmmaInstructionFlags`, plus
INLINE_C for packed C) and the decoded A/B tables (`left[row][k]`, `right[col][k]`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:17-35,69-75 @ e74d2436 -/
def halfTables {ar br : Nat} (form : HalfForm) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) :
    Except RjError (Vector (Vector (BitVec 32) 32) 16 × Vector (Vector (BitVec 32) 32) 16) := do
  loosePrologue flags controls
    (wmmaInstructionFlags ||| (if form.packedC then wmmaInlineC else 0))
  return (tabulate2 16 32 (halfInput form.bf16Inputs a), tabulate2 16 32 (halfInput form.bf16Inputs b))

/-- `evaluate<F32F16>` and `evaluate<F32Bf16>`: eight FP32 D VGPRs.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:17-103 @ e74d2436 -/
def wmmaHalfF32 {ar br cr : Nat} (form : HalfForm) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) :
    Except RjError (Vector (Vgpr 32) 8) := do
  let compat := flags &&& semanticsMask == semCompatibility
  let (left, right) ← halfTables form flags controls a b
  let x row k := Tab2.get left (halfInput form.bf16Inputs a) row k
  let y col k := Tab2.get right (halfInput form.bf16Inputs b) col k
  let xeF row k := form.decode (x row k)
  let yeF col k := form.decode (y col k)
  let leftE := tabulate2 16 32 xeF
  let rightE := tabulate2 16 32 yeF
  return gather 8 32 gfx1250OutputCoord fun p =>
    halfElem form compat (x p.1) (y p.2) (Tab2.get leftE xeF p.1) (Tab2.get rightE yeF p.2)
      (halfInitial form compat controls c p.1 p.2)

/-- `evaluate<F16>`, `<Bf16>` and `<Bf16F32>`: four packed D VGPRs. FP16 rounds to nearest even,
BF16 truncates; FP16_OVFL saturates outside Compatibility (`gfx1250_write_result` with the raw
flags).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_half.cpp:17-103 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:63-98 @ e74d2436 -/
def wmmaHalfPacked {ar br cr : Nat} (form : HalfForm) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) :
    Except RjError (Vector (Vgpr 32) 4) := do
  let compat := flags &&& semanticsMask == semCompatibility
  let (left, right) ← halfTables form flags controls a b
  let x row k := Tab2.get left (halfInput form.bf16Inputs a) row k
  let y col k := Tab2.get right (halfInput form.bf16Inputs b) col k
  let xeF row k := form.decode (x row k)
  let yeF col k := form.decode (y col k)
  let leftE := tabulate2 16 32 xeF
  let rightE := tabulate2 16 32 yeF
  let saturate := !compat && flags &&& fp16Ovfl != 0
  let narrow (v : BitVec 32) : BitVec 16 :=
    if form == .f16 then narrowF16 v saturate else narrowBf16Trunc v saturate
  let elem row col := halfElem form compat (x row) (y col) (Tab2.get leftE xeF row)
    (Tab2.get rightE yeF col) (halfInitial form compat controls c row col)
  return gather 4 32 gfx1250PackedOutputPairCoord fun p =>
    packPair narrow (elem (2 * p.1) p.2) (elem (2 * p.1 + 1) p.2)

/-! ## OCP FP8/BF8 inputs -/

/-- A decoded FP8 (`bf8 = false`) or BF8 input element at `gfx1250_fp8_index(index, k)` (16-K
lane-half blocks, four bytes per word).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:64-68 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_fp8.h:9-12 @ e74d2436 -/
def fp8Input {r : Nat} (bf8 : Bool) (v : Vector (Vgpr 32) r) (index k : Nat) : BitVec 32 :=
  fp8ToF32 bf8 ((Field.ofFlat 32 4 (gfx1250Input 4 16 index k)).bits v 8)

/-- The FP8 forms' reduction order: K = 64 with FP32 results uses `gfx1250AddOrderP`, every other
instantiation `gfx1250AddOrderQ` (binary-observed).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:69-77 @ e74d2436 -/
def fp8AddOrder (kSize : Nat) (packed : Bool) : MulAddOrder :=
  if kSize = 64 ∧ !packed then gfx1250AddOrderP else gfx1250AddOrderQ

/-- The shared part of the FP8 forms' `evaluate<K, Bf8A, Bf8B, Packed>`: the prologue and the
decoded A/B tables.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:17-32,64-68 @ e74d2436 -/
def fp8Tables {ar br : Nat} (kSize : Nat) (bf8A bf8B packed : Bool) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) :
    Except RjError (Vector (Vector (BitVec 32) kSize) 16 × Vector (Vector (BitVec 32) kSize) 16) := do
  loosePrologue flags controls (wmmaInstructionFlags ||| (if packed then wmmaInlineC else 0))
  return (tabulate2 16 kSize (fp8Input bf8A a), tabulate2 16 kSize (fp8Input bf8B b))

/-- `evaluate<K, Bf8A, Bf8B, false>`: C (ABS/NEG) plus the K rounded products, eight FP32 D
VGPRs.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:17-80 @ e74d2436 -/
def wmmaFp8F32 {ar br cr : Nat} (kSize : Nat) (bf8A bf8B : Bool) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) :
    Except RjError (Vector (Vgpr 32) 8) := do
  let (left, right) ← fp8Tables kSize bf8A bf8B false flags controls a b
  let x row k := Tab2.get left (fp8Input bf8A a) row k
  let y col k := Tab2.get right (fp8Input bf8B b) col k
  let xeF row k := exactProductFactor? (x row k)
  let yeF col k := exactProductFactor? (y col k)
  let leftE := tabulate2 16 kSize xeF
  let rightE := tabulate2 16 kSize yeF
  return gather 8 32 gfx1250OutputCoord fun p =>
    mulAddChainDec (fp8AddOrder kSize false) kSize (x p.1) (y p.2) (Tab2.get leftE xeF p.1)
      (Tab2.get rightE yeF p.2) (halfInitial .f32F16 false controls c p.1 p.2)

/-- `evaluate<K, Bf8A, Bf8B, true>`: packed FP16 C and D (four VGPRs) with the packed-C rules of
the FP16 half form (`halfInitial .f16`); FP16_OVFL saturates in every mode (the resolved flags
reach `gfx1250_write_result` with `saturate_f16 = FP16_OVFL`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_fp8.cpp:17-80 @ e74d2436 -/
def wmmaFp8F16 {ar br cr : Nat} (kSize : Nat) (bf8A bf8B : Bool) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) :
    Except RjError (Vector (Vgpr 32) 4) := do
  let compat := flags &&& semanticsMask == semCompatibility
  let (left, right) ← fp8Tables kSize bf8A bf8B true flags controls a b
  let x row k := Tab2.get left (fp8Input bf8A a) row k
  let y col k := Tab2.get right (fp8Input bf8B b) col k
  let xeF row k := exactProductFactor? (x row k)
  let yeF col k := exactProductFactor? (y col k)
  let leftE := tabulate2 16 kSize xeF
  let rightE := tabulate2 16 kSize yeF
  let saturate := flags &&& fp16Ovfl != 0
  let elem row col := mulAddChainDec (fp8AddOrder kSize true) kSize (x row) (y col)
    (Tab2.get leftE xeF row) (Tab2.get rightE yeF col) (halfInitial .f16 compat controls c row col)
  return gather 4 32 gfx1250PackedOutputPairCoord fun p =>
    packPair (narrowF16 · saturate) (elem (2 * p.1) p.2) (elem (2 * p.1 + 1) p.2)

/-! ## Mixed formats -/

/-- The A/B element format of a mixed-format form (`controls[2:0]`, `controls[5:3]`; FP4 for the
32-row forms): OCP FP8 E4M3 (code 0), BF8 E5M2 (1), FP6 E2M3 (2), BF6 E3M2 (3), FP4 E2M1 (4).
Codes 5..7 are reserved.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:39-45 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:25-29 @ e74d2436 -/
inductive MixedFormat where
  | fp8
  | bf8
  | fp6
  | bf6
  | fp4
  deriving DecidableEq, Repr

/-- The code of a mixed format, as upstream's `matrix_decode`/`matrix_read_packed` take it. -/
def MixedFormat.code : MixedFormat → Nat
  | .fp8 => 0 | .bf8 => 1 | .fp6 => 2 | .bf6 => 3 | .fp4 => 4

/-- The format of a code; `none` for the reserved codes 5..7. -/
def MixedFormat.ofCode? : Nat → Option MixedFormat
  | 0 => some .fp8 | 1 => some .bf8 | 2 => some .fp6 | 3 => some .bf6 | 4 => some .fp4
  | _ => none

/-- The scale format of a block-scaled form (`controls[9:8]`, `controls[11:10]`): E8M0 (code 0),
unsigned E5M3 (1) or signed OCP E4M3 (2); code 3 is reserved.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:27-41 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:30-34 @ e74d2436 -/
inductive ScaleFormat where
  | e8m0
  | e5m3
  | e4m3
  deriving DecidableEq, Repr

/-- The scale format of a code; `none` for the reserved code 3. -/
def ScaleFormat.ofCode? : Nat → Option ScaleFormat
  | 0 => some .e8m0 | 1 => some .e5m3 | 2 => some .e4m3 | _ => none

/-- `gfx1250_decode_scale`: an E8M0 (raw 0 is `2^-127`), unsigned E5M3 or signed OCP E4M3 scale
byte; 255 is the quiet NaN `0x7fc00000` for E8M0 and E5M3.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:27-41 @ e74d2436 -/
def decodeScale (raw : Nat) : ScaleFormat → BitVec 32
  | .e4m3 => fp8ToF32 false (BitVec.ofNat 8 raw)
  | .e8m0 =>
    if raw = 255 then 0x7fc00000
    else if raw ≠ 0 then BitVec.ofNat 32 (raw <<< 23) else 0x00400000
  | .e5m3 =>
    if raw = 255 then 0x7fc00000
    else
      let exponent := raw >>> 3
      let fraction := raw &&& 7
      if exponent ≠ 0 then BitVec.ofNat 32 ((exponent + 112) <<< 23 ||| fraction <<< 20)
      else f32OfScaledNat fraction 17

/-- `gfx1250_scale`: the decoded scale of block `block` for lane `lane`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:42-45 @ e74d2436 -/
def mixedScale {r : Nat} (v : Vector (Vgpr 32) r) (lane block : Nat) (format : ScaleFormat) :
    BitVec 32 :=
  decodeScale ((gfx1250ScaleField lane block).bits v 8).toNat format

/-- `gfx1250_mixed_input`: logical element (`row`, `k`) of a mixed-format A row or B column of
format `format` (`matrix_read_packed` then `matrixDecode`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:11-26 @ e74d2436 -/
def mixedInput {r : Nat} (v : Vector (Vgpr 32) r) (format otherFormat : MixedFormat)
    (scaled : Bool) (row k : Nat) : BitVec 32 :=
  let loc := gfx1250MixedInput format.code otherFormat.code scaled row k
  matrixDecode (readPacked v (gfx1250MixedPiece row) loc.1 loc.2 (matrixFormatBits format.code))
    format.code

/-- The shape of a mixed-format form: `m` rows (16, or 32 for the FP4-only forms) and the scale
block (`0` unscaled, else 32 or 16 K per scale).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:12-16 @ e74d2436 -/
structure MixedShape where
  m : Nat
  block : Nat
  deriving DecidableEq, Repr

/-- The A and B format codes: FP4 (4) for the 32-row forms, else `controls[2:0]` and
`controls[5:3]` (possibly reserved).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:53 @ e74d2436 -/
def mixedFormatCodes (s : MixedShape) (controls : BitVec 64) : Nat × Nat :=
  if s.m = 32 then (4, 4) else (controls.toNat % 8, controls.toNat >>> 3 % 8)

/-- The decoded selectors of a validated mixed-format call: the A and B formats and, for the
block-scaled forms, the A and B scale formats.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:53 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:25-34 @ e74d2436 -/
structure MixedControls where
  a : MixedFormat
  b : MixedFormat
  scales : Option (ScaleFormat × ScaleFormat)

/-- The validation of `evaluate<M, Block>`: unknown controls and FP flags, reserved A/B formats
(16-row forms) and reserved scale formats are INVALID_FLAGS, then the exact modes
UNSUPPORTED_SEMANTICS; on success the decoded selectors.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:17-37 @ e74d2436 -/
def mixedPrologue (s : MixedShape) (flags controls : BitVec 64) : Except RjError MixedControls := do
  let flags := resolveCompatibility flags semLoose
  let allowed : BitVec 64 := (if s.m = 32 then 0xc0 else 0xff) ||| (if s.block ≠ 0 then 0x3f00 else 0)
  validate flags (controls &&& ~~~allowed) (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  let (ca, cb) := mixedFormatCodes s controls
  let (some fa, some fb) := (MixedFormat.ofCode? ca, MixedFormat.ofCode? cb)
    | throw .invalidFlags
  let ctl := controls.toNat
  let scales ← if s.block = 0 then pure none else
    match ScaleFormat.ofCode? (ctl >>> 8 % 4), ScaleFormat.ofCode? (ctl >>> 10 % 4) with
    | some sa, some sb => pure (some (sa, sb))
    | _, _ => throw .invalidFlags
  rejectExact flags
  return ⟨fa, fb, scales⟩

/-- The VGPRs of a mixed-format A (`a = true`) or B operand: 16-row pieces of 128 elements of the
format's width (16, 12 or 8 VGPRs), two pieces for the 32-row A.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:567-569,587-589 @ e74d2436 -/
def mixedRegs (s : MixedShape) (controls : BitVec 64) (a : Bool) : Nat :=
  let f := mixedFormatCodes s controls
  let bits := matrixFormatBits (if a then f.1 else f.2)
  (if a then s.m / 16 else 1) * (128 * bits / 32 / 2)

/-- C after `RJ_ARITH_WMMA_MIXED_ABS_C` then `RJ_ARITH_WMMA_MIXED_NEG_C`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:68-75 @ e74d2436 -/
def mixedInitial {r : Nat} (controls : BitVec 64) (c : Vector (Vgpr 32) r) (row col : Nat) :
    BitVec 32 :=
  let w := word c (gfx1250MixedOutput row col)
  let w := if controls &&& wmmaMixedAbsC != 0 then w &&& 0x7fffffff else w
  if controls &&& wmmaMixedNegC != 0 then w ^^^ 0x80000000 else w

/-- One element of the scaled reduction: per block, the `fmaf` dot from +0
(`gfx1250ScaledFmaOrder`), multiplied by the A then the B scale (two rounded products, in source
order), added to the running result (`gfx1250ScaledAddFirst`). `xe`/`ye` are the decoded inputs
(`fmaChainDec_eq`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:77-95 @ e74d2436 -/
def mixedScaledElem (block : Nat) (x y : Nat → BitVec 32) (xe ye : Nat → Option Exact)
    (aScale bScale : Nat → BitVec 32) (initial : BitVec 32) : BitVec 32 :=
  Nat.fold (128 / block) (fun blk _ result =>
    let sums := fmaChainDec gfx1250ScaledFmaOrder block (fun j => x (blk * block + j))
      (fun j => y (blk * block + j)) (fun j => xe (blk * block + j)) (fun j => ye (blk * block + j))
      0
    let scaled := Host.mul .f32 (Host.mul .f32 sums (aScale blk)) (bScale blk)
    if gfx1250ScaledAddFirst then Host.add .f32 scaled result else Host.add .f32 result scaled)
    initial

/-- `gfx1250_mixed_kernel<M, Block>` behind `evaluate<M, Block>`: A/B decoded once, C with the
mixed ABS/NEG controls, then the unscaled reduction (`gfx1250MixedAddOrder`) or the scaled one
(`mixedScaledElem`; scale rows from SCALE_ROW_A/B, `controls[12]`/`[13]`, and the scale formats
of `mixedPrologue`). D has `m / 2` VGPRs (`gfx1250MixedOutput`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:47-109 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1250_mixed.cpp:13-80 @ e74d2436 -/
def wmmaMixed {ar br cr sar sbr : Nat} (s : MixedShape) (flags controls : BitVec 64)
    (a : Vector (Vgpr 32) ar) (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr)
    (scaleA : Vector (Vgpr 32) sar) (scaleB : Vector (Vgpr 32) sbr) :
    Except RjError (Vector (Vgpr 32) (s.m / 2)) := do
  let mc ← mixedPrologue s flags controls
  let scaled := mc.scales.isSome
  let leftF row k := mixedInput a mc.a mc.b scaled row k
  let rightF col k := mixedInput b mc.b mc.a scaled col k
  let left := tabulate2 s.m 128 leftF
  let right := tabulate2 16 128 rightF
  let dec : BitVec 32 → Option Exact := if scaled then toExactF32 else exactProductFactor?
  let leftEF row k := dec (Tab2.get left leftF row k)
  let rightEF col k := dec (Tab2.get right rightF col k)
  let leftE := tabulate2 s.m 128 leftEF
  let rightE := tabulate2 16 128 rightEF
  let ctl := controls.toNat
  let aLane row := if s.m = 32 then row else row + 16 * (ctl >>> 12 % 2)
  let bLane col := col + 16 * (ctl >>> 13 % 2)
  return gather (s.m / 2) 32 gfx1250MixedOutputCoord fun p =>
    let x := Tab2.get left leftF p.1
    let y := Tab2.get right rightF p.2
    let xe := Tab2.get leftE leftEF p.1
    let ye := Tab2.get rightE rightEF p.2
    let initial := mixedInitial controls c p.1 p.2
    match mc.scales with
    | none => mulAddChainDec gfx1250MixedAddOrder 128 x y xe ye initial
    | some (sa, sb) =>
      mixedScaledElem s.block x y xe ye (fun blk => mixedScale scaleA (aLane p.1) blk sa)
        (fun blk => mixedScale scaleB (bLane p.2) blk sb) initial

/-! ## FP64 (gfx1251) -/

/-- `dense_f64_read`: the FP64 value of a register pair (low word at `w`, high word in the next
VGPR), ABS then NEG applied to its encoding.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:13-21 @ e74d2436 -/
def f64Read {r : Nat} (v : Vector (Vgpr 32) r) (w : Word) (negate absolute : Bool) : BitVec 64 :=
  let bits : BitVec 64 :=
    BitVec.ofNat 64 ((word v ⟨w.reg + 1, w.lane⟩).toNat <<< 32 ||| (word v w).toNat)
  let bits := if absolute then bits &&& 0x7fffffffffffffff else bits
  if negate then bits ^^^ 0x8000000000000000 else bits

/-- `rj_arith_v_wmma_f64_16x16x4_f64_w32` (`dense_f64_kernel<16, 1, 32>` at the baseline): the
prologue accepts NEG_LO_A, NEG_LO_B (negate A, B), NEG_C and ABS_C; element (`row`, `col`) is C
followed by four `fma` steps (`wmmaF64FmaOrder`), computed once and stored as a register pair.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_gfx1251_f64.cpp:14-44 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:23-159 @ e74d2436 -/
def wmmaF64 {ar br cr : Nat} (flags controls : BitVec 64) (a : Vector (Vgpr 32) ar)
    (b : Vector (Vgpr 32) br) (c : Vector (Vgpr 32) cr) : Except RjError (Vector (Vgpr 32) 16) := do
  loosePrologue flags controls (wmmaNegLoA ||| wmmaNegLoB ||| wmmaNegC ||| wmmaAbsC)
  let negA := controls &&& wmmaNegLoA != 0
  let negB := controls &&& wmmaNegLoB != 0
  let negC := controls &&& wmmaNegC != 0
  let absC := controls &&& wmmaAbsC != 0
  let elem row col : BitVec 64 :=
    fmaChain .f64 wmmaF64FmaOrder 4 (fun k => f64Read a (gfx1251F64Input row k) negA false)
      (fun k => f64Read b (gfx1251F64Input col k) negB false)
      (f64Read c (gfx1251F64Output row col) negC absC)
  let results := tabulate2 16 16 elem
  return gather 16 32 gfx1251F64OutputCoord fun p =>
    let v := Tab2.get results elem p.1 p.2.1
    if p.2.2 = 0 then v.setWidth 32 else (v >>> 32).setWidth 32

end RjArith.Amdgpu.Matrix
