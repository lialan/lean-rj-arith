-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.MfmaGfx942

/-!
# CDNA dense floating-point MFMA

The baseline (CPU level 0) kernels of the gfx908/gfx90a/gfx942/gfx950 dense MFMA entry points
with FP32 results:

* `f32`: FP32 and XF32 inputs (`mfma_f32.cpp` `evaluate`), the inherited `Default`, `Gfx908` and
  `Gfx90a` models, and the gfx942 XF32 exact modes (`Gfx942.denseExact`);
* `f32Gfx950`: the gfx950 FP32 forms (`evaluate_gfx950`): an exact per-step model in the exact
  modes, the inherited reduction otherwise;
* `half`: FP16/BF16 inputs (`mfma_half.cpp` `mfma`), with the gfx942 exact modes;
* `fp8`: FNUZ (gfx942, with exact modes) and OCP (gfx950) FP8/BF8 inputs (`mfma_fp8.cpp`);
* `f64`, `f64Gfx950`: FP64 (`mfma_f64.cpp`, `dense_f64_kernel<M, Batch, 64>`), with the gfx950
  exact per-step model.

Each kernel validates before reading an operand, decodes each input once into a table, computes
every output word from its own coordinates (`gather` with the output layout's inverse) and returns
`Out`: D and whether the loose (approximate) model produced it, which decides NaN freedom
(docs/SPEC.md §3). The loose reduction is upstream's `mfma_reduce_scalar` (`reduceScalar`).

Gap G4: the host `fmaf`/`fma` NaN choice reaches a compared result only on the bit-exact
compatibility (mode 7) calls of the gfx950 FP32 and FP64 forms (their inventory `nan_freedom` is
`unknown`), which run the loose reduction; those use the binary-observed rules `gfx950F32FmaOrder`
and `mfmaF64FmaOrder`. Every other loose call is NaN-free and uses the C++ source order
(`sourceOrder`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:1-472 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_half.cpp:1-519 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_fp8.cpp:1-195 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f64.cpp:1-257 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/reduction.h:1-74 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Mfma
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Matrix

/-! ## Prologue and results -/

/-- The common MFMA prologue: resolve Compatibility to Loose, then reject unknown `flags` bits,
controls outside `accepted` and FP flags other than the ignored guest controls (INVALID_FLAGS)
before any operand is read. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:42-46 @ e74d2436 -/
def prologue (flags controls accepted : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (controls &&& ~~~accepted) (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  return flags

/-- Reject resolved strict modes (`(flags & RJ_ARITH_SEMANTICS_MASK) >= BIT_EXACT_STRICT`) when
no exact model applies.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:68-70 @ e74d2436 -/
def rejectStrict (flags : BitVec 64) : Except RjError Unit :=
  if semStrict ≤ flags &&& semanticsMask then .error .unsupportedSemantics else .ok ()

/-- MODE.FP16_OVFL (`(flags & RJ_ARITH_FP16_OVFL) != 0`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:51 @ e74d2436 -/
def fp16OvflSet (flags : BitVec 64) : Bool := flags &&& fp16Ovfl != 0

/-- A kernel's result: the D operand and whether the loose (approximate) model produced it
(`false` for the exact integer and per-step models). -/
structure Out (r : Nat) where
  d : Vector (Vgpr 64) r
  loose : Bool

/-! ## The inherited reduction -/

/-- `MfmaF32Model`: the inherited FP32-accumulation policies.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/f32_model.h:7-9 @ e74d2436 -/
inductive Model where
  | default
  | gfx908
  | gfx90a
  deriving DecidableEq, Repr

/-- `ABlockLanes` of `mfma_reduce_scalar`: `M`-lane A broadcast blocks for gfx90a and for batched
`Default` shapes, the whole-wave split (`0`) otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/reduction.h:25-26 @ e74d2436 -/
def Model.aBlockLanes (model : Model) (s : MfmaShape) : Nat :=
  if model = .gfx90a ∨ (model = .default ∧ s.batch > 1) then s.m else 0

/-- `mfma_flush_f32`: a subnormal FP32 encoding becomes the zero of its sign.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/reduction.h:12-16 @ e74d2436 -/
def flushF32 (x : BitVec 32) : BitVec 32 := if x &&& 0x7f800000 != 0 then x else x &&& 0x80000000

/-- `__builtin_isinf` on an FP32 encoding. -/
def isInfF32 (x : BitVec 32) : Bool := x &&& 0x7fffffff == 0x7f800000

/-- `__builtin_isfinite` on an FP32 encoding. -/
def isFiniteF32 (x : BitVec 32) : Bool := x &&& 0x7f800000 != 0x7f800000

/-- `mfma_clamp_overflow` (FP16_OVFL on the `Default` model): an infinite result of a finite C
whose `n` selected A (`x`) and B (`y`) factors are all finite becomes the adjacent finite encoding
(the largest finite value of its sign).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:63-81 @ e74d2436 -/
def clampOverflow (n : Nat) (x y : Nat → BitVec 32) (result initial : BitVec 32) : BitVec 32 :=
  if !isInfF32 result || !isFiniteF32 initial then result
  else if loop n (fun k ok => ok && isFiniteF32 (x k) && isFiniteF32 (y k)) true then result - 1
  else result

/-- The C++ source argument order `fmaf(left[ai], right[bi], acc)` (the A factor first). Used on
every loose path whose results are NaN-free (docs/SPEC.md §3), where the compiled operand order cannot
change a compared result. -/
def sourceOrder : Nat → Nat → Nat → Nat → FmaOrder := fun _ _ _ _ => .ab

/-- `mfma_reduce_scalar<M, K, Batch, PerWord, Bf16, Model>`: output (`batch`, `row`, `col`) starts
from its C word (flushed on gfx90a with `flushIn`) and adds the K products of the decoded A and B
elements at their permuted flat indices (`mfmaPermuteInput` of `mfmaInputIndex` with the model's
`aBlockLanes` and the controls' CBSZ/ABID/BLGP): `fmaf` in `order` when `fused` (BF16, and
FP32/XF32 with one element per word), a rounded product then a rounded sum otherwise; then the
`Default` model's `clampOverflow` and the gfx90a output flush. `left`/`right` read a flat element
(`left[i]`); each is evaluated once per (batch, row or column, k).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/reduction.h:18-73 @ e74d2436 -/
def reduceScalar {cr : Nat} (s : MfmaShape) (perWord : Nat) (fused : Bool) (model : Model)
    (order : Nat → Nat → Nat → Nat → FmaOrder) (controls : BitVec 64) (left right : Nat → BitVec 32)
    (c : Vector (Vgpr 64) cr) (clamp flushIn flushOut : Bool) : Vector (Vgpr 64) s.outRegs :=
  let aBlockLanes := model.aBlockLanes s
  let xF batch row k :=
    left (mfmaPermuteInput perWord aBlockLanes (mfmaInputIndex s perWord row k batch) controls true)
  let yF batch col k :=
    right (mfmaPermuteInput perWord aBlockLanes (mfmaInputIndex s perWord col k batch) controls false)
  let xs := tabulate3 s.batch s.m s.k xF
  let ys := tabulate3 s.batch s.m s.k yF
  gather s.outRegs 64 (mfmaOutputCoord s) fun p =>
    let x := Tab3.get xs xF p.1 p.2.1
    let y := Tab3.get ys yF p.1 p.2.2
    let initial := word c (mfmaOutput s p.2.1 p.2.2 p.1)
    let acc := if model = .gfx90a ∧ flushIn then flushF32 initial else initial
    let acc :=
      if fused then loop s.k (fun k acc => (order p.1 p.2.1 p.2.2 k).step .f32 (x k) (y k) acc) acc
      else loop s.k (fun k acc => Host.add .f32 acc (Host.mul .f32 (x k) (y k))) acc
    let acc := if model = .default ∧ clamp then clampOverflow s.k x y acc initial else acc
    if model = .gfx90a ∧ flushOut then flushF32 acc else acc

/-! ## FP32 and XF32 -/

/-- `kMfmaXf32InputMask`: XF32 factors keep ten fraction bits.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/backends.h:85-86 @ e74d2436 -/
def xf32InputMask : BitVec 32 := 0xffffe000

/-- A staged FP32/XF32 factor of `evaluate_scalar`: flat element `i` (one word per element),
masked for XF32 and flushed on gfx90a with FLUSH_INPUT_DENORMALS.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:22-31 @ e74d2436 -/
def f32Input {r : Nat} (xf32 flush : Bool) (v : Vector (Vgpr 64) r) (i : Nat) : BitVec 32 :=
  let x := word v ⟨i / 64, i % 64⟩ &&& (if xf32 then xf32InputMask else 0xffffffff)
  if flush then flushF32 x else x

/-- `evaluate<M, K, Batch, Xf32, Gfx942, Model>` of the FP32/XF32 forms: the prologue accepts the
CBSZ/ABID/BLGP controls (`0x3ff`); the gfx942 XF32 forms with zero controls run
`Gfx942.denseExact` in the exact modes; otherwise strict modes are rejected and the inherited
reduction runs (`fmaf` chains; FP16_OVFL clamps on the FP32 `Default` model; gfx90a flushes per
the FLUSH flags).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:14-87 @ e74d2436 -/
def f32 {ar br cr : Nat} (s : MfmaShape) (xf32 gfx942 : Bool) (model : Model)
    (flags controls : BitVec 64) (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br)
    (c : Vector (Vgpr 64) cr) : Except RjError (Out s.outRegs) := do
  let flags ← prologue flags controls 0x3ff
  if gfx942 && isExact flags && controls == 0 then
    return ⟨Gfx942.denseExact .xf32 s (fp16OvflSet flags) a b c, false⟩
  rejectStrict flags
  let clamp := model == .default && !xf32 && fp16OvflSet flags
  let flushIn := flags &&& fpFlushInputDenormals != 0
  let flushOut := flags &&& fpFlushOutputDenormals != 0
  let flush := model == .gfx90a && flushIn
  return ⟨reduceScalar s 1 true model sourceOrder controls (f32Input xf32 flush a)
    (f32Input xf32 flush b) c clamp flushIn flushOut, true⟩

/-! ## gfx950 FP32 -/

/-- Binary-observed (gap G4): the compiled argument order of the gfx950 FP32 loose reduction's
`fmaf` at step `k` of output (`row`, `col`) for BLGP `blgp`: `evaluate_gfx950_loose_slow`'s inlined
calls (in unswitched, unrolled copies) behave as different factor orders, so with two NaN
factors libm (`Host.fma`, second argument first) returns A's NaN under `.ba` and B's under `.ab`.
The rule was observed by calling the pinned CPU-level-0 library in
mode 7 with NaN factors at one step and finite factors elsewhere, for every CBSZ, ABID and BLGP.
A step's choice reaches D unless a later step of the same output reads a NaN factor (libm returns
a NaN factor before a NaN accumulator, so earlier NaN steps do not hide it); the rule holds on all
4,374,528 such (output, step) pairs (1,411,072 pairs of 32×32×2 and 16×16×4 are hidden by a later
step; re-pin check `oracle/fma_order_mfma_gfx950/check.sh`): 32×32×1 A always; 16×16×1 A for
column 15 (BLGP 0..2) and columns 1..4 (BLGP 1, 2), else B; 4×4×1 A for rows 1 and 2 (BLGP 0..2),
else B; 32×32×2 and 16×16×4 A, except B at step 1 of 32×32×2 with BLGP 0 and at step 0 of
16×16×4 with BLGP 3.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:364-396 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/reduction.h:39-50 @ e74d2436 -/
def gfx950F32FmaOrder (s : MfmaShape) (blgp : Nat) (_batch row col k : Nat) : FmaOrder :=
  let aFirst :=
    if s.k = 1 then
      if s.m = 32 then true
      else if s.m = 16 then decide (blgp ≤ 2 ∧ (col = 15 ∨ (1 ≤ blgp ∧ 1 ≤ col ∧ col ≤ 4)))
      else decide (blgp ≤ 2 ∧ (row = 1 ∨ row = 2))
    else if s.m = 32 then !(blgp == 0 && k == 1)
    else !(blgp == 3 && k == 0)
  if aFirst then .ba else .ab

/-- `step_fma32_gfx950`: one exact gfx950 FP32 FMA step (optionally flushing subnormal inputs and
output to signed zero): `0 × ∞` gives the first NaN factor quieted or `0xffc00000`; then the first
NaN of A, B, C quieted; an infinite product (C of the opposite infinity gives `0xffc00000`); an
infinite C; else the correctly rounded `fmaf` of finite operands.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:269-323 @ e74d2436 -/
def stepFma32 (a b c : BitVec 32) (flush : Bool) : BitVec 32 :=
  let isSub (u : BitVec 32) := u &&& 0x7f800000 == 0 && u &&& 0x007fffff != 0
  let isNan (u : BitVec 32) := u &&& 0x7f800000 == 0x7f800000 && u &&& 0x007fffff != 0
  let isInf (u : BitVec 32) := u &&& 0x7fffffff == 0x7f800000
  let a := if flush && isSub a then a &&& 0x80000000 else a
  let b := if flush && isSub b then b &&& 0x80000000 else b
  let c := if flush && isSub c then c &&& 0x80000000 else c
  let za := a &&& 0x7fffffff == 0
  let zb := b &&& 0x7fffffff == 0
  if (isInf a && zb) || (za && isInf b) then
    if isNan a then a ||| 0x00400000 else if isNan b then b ||| 0x00400000 else 0xffc00000
  else if isNan a then a ||| 0x00400000
  else if isNan b then b ||| 0x00400000
  else if isNan c then c ||| 0x00400000
  else if isInf a || isInf b then
    let sign := (a ^^^ b) &&& 0x80000000
    if isInf c && c &&& 0x80000000 != sign then 0xffc00000 else sign ||| 0x7f800000
  else if isInf c then c
  else
    let out : BitVec 32 := Host.fma .f32 a b c
    if flush && isSub out then out &&& 0x80000000 else out

/-- `evaluate_gfx950_exact<M, K, Batch>`: output (`batch`, `row`, `col`) is C followed by `K`
`stepFma32` steps over `a[0]` at `gfx950F32ALane` and `b[0]` at `mfmaBLane` (upstream's
`b_lane_perm_gfx950` is `mfma_b_lane`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:325-362 @ e74d2436 -/
def gfx950F32Exact {ar br cr : Nat} (s : MfmaShape) (cbsz abid : Nat) (controls : BitVec 64)
    (flush : Bool) (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Vector (Vgpr 64) s.outRegs :=
  gather s.outRegs 64 (mfmaOutputCoord s) fun p =>
    let lane k i := p.1 * s.m + k * s.m * s.batch + i
    loop s.k (fun k acc =>
      stepFma32 (word a ⟨0, gfx950F32ALane s.m (lane k p.2.1) cbsz abid⟩)
        (word b ⟨0, mfmaBLane (lane k p.2.2) controls⟩) acc flush)
      (word c (mfmaOutput s p.2.1 p.2.2 p.1))

/-- `evaluate_gfx950<M, K, Batch>`: after the prologue (`0x3ff`), the exact modes with CBSZ ≤ 4 and
equal FLUSH_INPUT/FLUSH_OUTPUT run `gfx950F32Exact`; otherwise strict modes are rejected and the
loose model runs `mfma_reduce_scalar` (no clamp, no flush) on A permuted by `gfx950F32ALane` (CBSZ
1..4) with CBSZ/ABID cleared, in the binary-observed order `gfx950F32FmaOrder`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:364-437 @ e74d2436 -/
def f32Gfx950 {ar br cr : Nat} (s : MfmaShape) (flags controls : BitVec 64)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Except RjError (Out s.outRegs) := do
  let flags ← prologue flags controls 0x3ff
  let ctl := controls.toNat
  let cbsz := ctl % 8
  let abid := ctl >>> 3 % 16
  let blgp := ctl >>> 7 % 8
  let flushIn := flags &&& fpFlushInputDenormals != 0
  let flushOut := flags &&& fpFlushOutputDenormals != 0
  if isExact flags && decide (cbsz ≤ 4) && flushIn == flushOut then
    return ⟨gfx950F32Exact s cbsz abid controls flushIn a b c, false⟩
  rejectStrict flags
  let left (i : Nat) : BitVec 32 :=
    word a ⟨0, if 1 ≤ cbsz ∧ cbsz ≤ 4 then gfx950F32ALane s.m (i % 64) cbsz abid else i % 64⟩
  let right (i : Nat) : BitVec 32 := word b ⟨0, i % 64⟩
  return ⟨reduceScalar s 1 true .default (gfx950F32FmaOrder s blgp) (controls &&& ~~~0x7f) left
    right c false false false, true⟩

/-! ## FP16 and BF16 -/

/-- A staged FP16/BF16 factor of `mfma_half_scalar`: flat element `i` (two per word), on gfx90a
with a zero exponent flushed to the zero of its sign, widened to FP32.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_half.cpp:24-35 @ e74d2436 -/
def halfInput {r : Nat} (bf16 flush : Bool) (v : Vector (Vgpr 64) r) (i : Nat) : BitVec 32 :=
  let x := (Field.ofFlat 64 2 i).bits v 16
  let exponent : BitVec 16 := if bf16 then 0x7f80 else 0x7c00
  let x := if flush && x &&& exponent == 0 then x &&& 0x8000 else x
  if bf16 then bf16ToF32 x else f16ToF32 x

/-- `mfma<M, K, Batch, Bf16, Gfx942, Model>`: after the prologue (`instruction_flags`, `0x3ff`),
the gfx942 forms with zero instruction flags run `Gfx942.denseExact` in the exact modes;
otherwise strict modes are rejected; gfx942's loose path ignores FP16_OVFL, BF16 on the `Default`
model clamps with it, and gfx90a flushes inputs and outputs regardless of MODE. BF16 accumulates
with `fmaf`, FP16 with rounded products and sums.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_half.cpp:16-120 @ e74d2436 -/
def half {ar br cr : Nat} (s : MfmaShape) (bf16 gfx942 : Bool) (model : Model)
    (flags inst : BitVec 64) (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br)
    (c : Vector (Vgpr 64) cr) : Except RjError (Out s.outRegs) := do
  let flags ← prologue flags inst 0x3ff
  if gfx942 && isExact flags && inst == 0 then
    return ⟨Gfx942.denseExact (if bf16 then .bf16 else .f16) s (fp16OvflSet flags) a b c, false⟩
  rejectStrict flags
  let flags := if gfx942 then flags &&& ~~~fp16Ovfl else flags
  let clamp := model == .default && !gfx942 && bf16 && fp16OvflSet flags
  let flags :=
    if model = .gfx90a then flags ||| fpFlushInputDenormals ||| fpFlushOutputDenormals else flags
  let flush := model == .gfx90a
  return ⟨reduceScalar s 2 bf16 model sourceOrder inst (halfInput bf16 flush a)
    (halfInput bf16 flush b) c clamp (flags &&& fpFlushInputDenormals != 0)
    (flags &&& fpFlushOutputDenormals != 0), true⟩

/-! ## FP8 and BF8 -/

/-- A staged FP8/BF8 factor of `evaluate_scalar`: flat element `i` (four per word) widened by
`decodeFp8`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_fp8.cpp:21-25 @ e74d2436 -/
def fp8Input {r : Nat} (bf8 fnuz : Bool) (v : Vector (Vgpr 64) r) (i : Nat) : BitVec 32 :=
  decodeFp8 bf8 fnuz ((Field.ofFlat 64 4 i).bits v 8)

/-- The gfx942 model format of FNUZ FP8/BF8 factors.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_fp8.cpp:45-47 @ e74d2436 -/
def fp8Format (bf8A bf8B : Bool) : Gfx942.Format :=
  if bf8A then (if bf8B then .bf8Bf8 else .bf8Fp8) else (if bf8B then .fp8Bf8 else .fp8Fp8)

/-- `evaluate<M, K, Bf8A, Bf8B, Fnuz>` (one batch): after the prologue (`0x3ff`), the FNUZ (gfx942)
forms with zero controls run `Gfx942.denseExact` in the exact modes; otherwise strict modes are
rejected and the loose reduction adds rounded products.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_fp8.cpp:14-89 @ e74d2436 -/
def fp8 {ar br cr : Nat} (s : MfmaShape) (bf8A bf8B fnuz : Bool) (flags controls : BitVec 64)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Except RjError (Out s.outRegs) := do
  let flags ← prologue flags controls 0x3ff
  if fnuz && isExact flags && controls == 0 then
    return ⟨Gfx942.denseExact (fp8Format bf8A bf8B) s (fp16OvflSet flags) a b c, false⟩
  rejectStrict flags
  return ⟨reduceScalar s 4 false .default sourceOrder controls (fp8Input bf8A fnuz a)
    (fp8Input bf8B fnuz b) c false false false, true⟩

/-! ## FP64 -/

/-- Binary-observed (gap G4): the FP64 MFMA reductions (`dense_f64_kernel<M, Batch, 64>` in
`mfma_f64.cpp`, through `evaluate_gfx950` with and without the ABS controls) behave as
`fma(b, a, acc)` although the source reads `::fma(rows, columns, acc)`: two NaN factors give A's
(libm returns the second argument's NaN first). Observed by calling the pinned CPU-level-0 library
in mode 7 with NaN factors at each step, for all 64 control values of both gfx950 forms (81,920
outputs; re-pin check `oracle/fma_order_mfma_gfx950/check.sh`).
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:136-143 @ e74d2436 -/
def mfmaF64FmaOrder : FmaOrder := .ba

/-- `dense_f64_read` on a Wave64 operand: the FP64 value of the register pair whose low word is
at `w` (high word in the next VGPR), ABS then NEG applied to its encoding.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:13-21 @ e74d2436 -/
def f64Read {r : Nat} (v : Vector (Vgpr 64) r) (w : Word) (negate absolute : Bool) : BitVec 64 :=
  let bits : BitVec 64 :=
    BitVec.ofNat 64 ((word v ⟨w.reg + 1, w.lane⟩).toNat <<< 32 ||| (word v w).toNat)
  let bits := if absolute then bits &&& 0x7fffffffffffffff else bits
  if negate then bits ^^^ 0x8000000000000000 else bits

/-- The FP64 D operand from one FP64 value per (batch, row, column), computed once and stored as
register pairs (`mfmaF64Output`).
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:147-158 @ e74d2436 -/
def f64Store (s : MfmaShape) (elem : Nat → Nat → Nat → BitVec 64) :
    Vector (Vgpr 64) (2 * s.outRegs) :=
  let results := tabulate3 s.batch s.m s.m elem
  gather (2 * s.outRegs) 64 (fun w => (mfmaF64PairCoord s.m ⟨w.reg / 2, w.lane⟩, w.reg % 2))
    fun p =>
      let v := Tab3.get results elem p.1.1 p.1.2.1 p.1.2.2
      if p.2 = 0 then v.setWidth 32 else (v >>> 32).setWidth 32

/-- `dense_f64_kernel<M, Batch, 64>` at the baseline: element (`batch`, `row`, `col`) is C followed
by four `fma` steps (`mfmaF64FmaOrder`) over the register pairs at `mfmaSourceLane` (one pair per
lane); A, B and C are read with their NEG/ABS selections.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:23-159 @ e74d2436 -/
def denseF64 {ar br cr : Nat} (s : MfmaShape) (negA negB negC absA absB absC : Bool)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Vector (Vgpr 64) (2 * s.outRegs) :=
  f64Store s fun batch row col =>
    fmaChain .f64 mfmaF64FmaOrder 4 (fun k => f64Read a ⟨0, mfmaSourceLane s row k batch⟩ negA absA)
      (fun k => f64Read b ⟨0, mfmaSourceLane s col k batch⟩ negB absB)
      (f64Read c (mfmaF64Output s.m batch row col) negC absC)

/-- `evaluate<M, Batch>` of `V_MFMA_F64_*` (gfx90a/gfx942): controls `[2:0]` negate A, B, C; strict
modes are rejected; `denseF64`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f64.cpp:12-39 @ e74d2436 -/
def f64 {ar br cr : Nat} (s : MfmaShape) (flags controls : BitVec 64) (a : Vector (Vgpr 64) ar)
    (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) : Except RjError (Out (2 * s.outRegs)) := do
  let flags ← prologue flags controls 7
  rejectStrict flags
  let bit (m : BitVec 64) := controls &&& m != 0
  return ⟨denseF64 s (bit 1) (bit 2) (bit 4) false false (bit 8) a b c, true⟩

/-- `step_fma64_gfx950`: one exact gfx950 FP64 FMA step (as `stepFma32` without flushing).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f64.cpp:58-96 @ e74d2436 -/
def stepFma64 (a b c : BitVec 64) : BitVec 64 :=
  let isNan (u : BitVec 64) :=
    u &&& 0x7ff0000000000000 == 0x7ff0000000000000 && u &&& 0x000fffffffffffff != 0
  let isInf (u : BitVec 64) := u &&& 0x7fffffffffffffff == 0x7ff0000000000000
  let quiet : BitVec 64 := 0x0008000000000000
  let za := a &&& 0x7fffffffffffffff == 0
  let zb := b &&& 0x7fffffffffffffff == 0
  if (isInf a && zb) || (za && isInf b) then
    if isNan a then a ||| quiet else if isNan b then b ||| quiet else 0xfff8000000000000
  else if isNan a then a ||| quiet
  else if isNan b then b ||| quiet
  else if isNan c then c ||| quiet
  else if isInf a || isInf b then
    let sign := (a ^^^ b) &&& 0x8000000000000000
    if isInf c && c &&& 0x8000000000000000 != sign then 0xfff8000000000000
    else sign ||| 0x7ff0000000000000
  else if isInf c then c
  else Host.fma .f64 a b c

/-- `evaluate_gfx950<M, Batch>` of the gfx950 FP64 forms: controls `[2:0]` negate and `[5:3]` take
the absolute value of A, B, C (ABS first); mode 3 is UNSUPPORTED_FP_STATUS; calls with NEG or with
ABS other than at most C (`abs ≤ 4`) are not qualified and rejected in strict mode; the qualified
exact calls run four `stepFma64` steps per output, the others `denseF64` with ABS applied to the
high words.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f64.cpp:98-242 @ e74d2436 -/
def f64Gfx950 {ar br cr : Nat} (s : MfmaShape) (flags controls : BitVec 64)
    (a : Vector (Vgpr 64) ar) (b : Vector (Vgpr 64) br) (c : Vector (Vgpr 64) cr) :
    Except RjError (Out (2 * s.outRegs)) := do
  let flags ← prologue flags controls 0x3f
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let neg := controls.toNat % 8
  let absMask := controls.toNat >>> 3 % 8
  let qualified := neg == 0 && decide (absMask ≤ 4)
  if !qualified && decide (semStrict ≤ flags &&& semanticsMask) then throw .unsupportedSemantics
  let negA := neg % 2 == 1
  let negB := neg / 2 % 2 == 1
  let negC := neg / 4 == 1
  let absA := absMask % 2 == 1
  let absB := absMask / 2 % 2 == 1
  let absC := absMask / 4 == 1
  if !isExact flags || !qualified then
    return ⟨denseF64 s negA negB negC absA absB absC a b c, true⟩
  return ⟨f64Store s fun batch row col =>
    loop 4 (fun k acc =>
      stepFma64 (f64Read a ⟨0, mfmaSourceLane s row k batch⟩ negA absA)
        (f64Read b ⟨0, mfmaSourceLane s col k batch⟩ negB absB) acc)
      (f64Read c (mfmaF64Output s.m batch row col) negC absC), false⟩

/-! ## Checks -/

/-- `stepFma32`: `1 * 1 + 1 = 2`, `∞ * 0` is the default NaN, a NaN B wins over a NaN C, opposite
infinities give the default NaN, and with flushing a subnormal input is zero. -/
theorem stepFma32_examples :
    stepFma32 0x3f800000 0x3f800000 0x3f800000 false = 0x40000000 ∧
    stepFma32 0x7f800000 0x00000000 0x3f800000 false = 0xffc00000 ∧
    stepFma32 0x3f800000 0x7f800001 0x7fc00002 false = 0x7fc00001 ∧
    stepFma32 0x7f800000 0x3f800000 0xff800000 false = 0xffc00000 ∧
    stepFma32 0x00000001 0x3f800000 0x00000000 true = 0x00000000 := by
  decide +kernel

/-- The observed NaN rules: gfx950 16×16×4 FP32 at step 0 with BLGP 3 returns B's NaN, and the
FP64 reduction A's. -/
theorem fmaOrder_examples :
    (gfx950F32FmaOrder ⟨16, 4, 1⟩ 3 0 0 0 0).step .f32 0x7fc00001 0x7fc00002 0 = 0x7fc00002 ∧
    (gfx950F32FmaOrder ⟨16, 4, 1⟩ 0 0 0 0 0).step .f32 0x7fc00001 0x7fc00002 0 = 0x7fc00001 ∧
    mfmaF64FmaOrder.step .f64 0x7ff8000000000001 0x7ff8000000000002 0 = 0x7ff8000000000001 := by
  decide +kernel

end RjArith.Amdgpu.Matrix.Mfma
