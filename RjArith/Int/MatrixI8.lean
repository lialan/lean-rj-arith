-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Flags
import RjArith.Matrix.Layout
import RjArith.Int.Dot

/-!
# Integer matrices

The integer matrix multiply-accumulate kernels, on the shared layouts of `RjArith.Matrix`:

* dense signed-byte MFMA on gfx908/gfx90a/gfx942/gfx950 and the gfx1250 IU8 WMMA
  (`src/mfma/matrix_i8.cpp`, `src/mfma/integer.h`): `matrixI8Kernel` is
  `matrix_i8_kernel<M, K, Batch, Wmma, ABlockLanes>`, `mfmaI8` the entry template `evaluate`;
* sparse signed-byte SMFMAC on gfx942/gfx950 and the gfx1250 IU8 SWMMAC
  (`src/mfma/sparse_matrix_i8.cpp`, `src/mfma/sparse_integer.h`): `sparseI8Kernel` is
  `sparse_matrix_i8_kernel<M, K, Wmma>`, `smfmacI8` the entry template `evaluate`;
* gfx12 IU8/IU4 SWMMAC in Wave32 and Wave64 (`src/wmma/swmmac_integer.cpp`,
  `src/wmma/swmmac_integer_impl.h`): `swmmacKernel` is the scalar body of `swmmac<Bits, K,
  WaveSize>` with `swmmac_integer_prepare`, `swmmacI32` the entry prologue.

All of them ignore EXEC, read whole multi-VGPR operands and write every D word. They are written
per output word (`RjArith.Matrix.gather` over the inverse of the output layout), which equals
upstream's loops over logical elements because the layouts are bijections
(`RjArith.Matrix.Bijection`). Each output element is stated as a dot product over the logical
matrices `A` and `B` (`MatrixI8.aElem`, `MatrixI8.bElem`):

* `D[i][j] = C[i][j] + Σ_k A[i][k] * B[k][j]` modulo 2^32 without saturation
  (`matrixI8Elem_wrap`, `matrixI8Kernel_wrap`; for whole calls `mfmaI8_gfx908_32x32x8_wrap` and
  `mfmaI8_wmma_wrap`, with the operand placement of `mfmaI8_gfx908_32x32x8_placement`);
* `D[i][j] = sat32 (C[i][j] + Σ_k …)` when saturating once (`matrixI8Elem_sat`), and per 16-element
  K pass on gfx950 (`matrixI8Elem_perPass`);
* sparse forms: `sparseI8Kernel_word` with `sparseI8Elem_wrap` (old D plus the selected pair
  products) and the layout bijections `SparseI8.bijection_16`/`_32`/`_wmma`; gfx12 SWMMAC:
  `swmmacKernel_word` with `swmmacElem_wrap` (old D plus every selected product of both stages,
  modulo 2^32) on `swmmacDest_bijection_32`/`_64`; for whole calls `smfmacI8_16x16x64_wrap` and
  `swmmacI32_iu8_w32_wrap` (`swmmacI32_ok`).

The integer index paths are the shared layout helpers: `MatrixI8.index_eq_permuteInput`
(`matrix_i8_index` is `mfmaInputIndex` then `mfmaPermuteInput`), `SparseI8.pair_selected_wmma`
(the gfx1250 IU8 selectors are `gfx1250SparseSelected`) and `smfmacIndexShift_integer`.

Accumulation wraps or saturates as upstream: dense MFMA saturates under FP16_OVFL (gfx908/gfx90a
ignore it; gfx950 single-batch forms with K > 16 saturate after every 16-element pass); SMFMAC
under FP16_OVFL (gfx950 forms with K > 32 after every 32-element pass); gfx1250 WMMA/SWMMAC under
CLAMP once; gfx12 SWMMAC under CLAMP after each of its two stages. Every semantics mode gives the
same integer result.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:15-56,88-92,330-337 @ e74d2436
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:16-30,86-125 @ e74d2436
-/
namespace RjArith.Int
open RjArith.Matrix

/-! ## Elements and accumulation -/

/-- A byte as a modulo-2^32 integer: sign-extended (`(byte ^ 0x80) - 0x80`, `signExtend_xor_sub`)
or zero-extended.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:34 @ e74d2436 -/
def extend8 (x : BitVec 8) (signed : Bool) : BitVec 32 :=
  if signed then x.signExtend 32 else x.setWidth 32

/-- `matrix_i8_decode`, one element: flat byte `i` of an operand of `n` lanes (byte `i % 4` of
word (`i / (4 n)`, `i / 4 % n`)), extended per `signed`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:14-37 @ e74d2436 -/
def matrixI8Decode {n r : Nat} (v : Vector (Vgpr n) r) (i : Nat) (signed : Bool) : BitVec 32 :=
  extend8 ((Field.ofFlat n 4 i).bits v 8) signed

/-- The wrapping dot product of `count` reduction elements from `start`: `Σ x k * y k` in
`uint32_t` (`sum += row[k] * columns[k][col]`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:104-110 @ e74d2436 -/
def dotWrap (count start : Nat) (x y : Nat → BitVec 32) : BitVec 32 :=
  (List.range count).foldl (fun acc k => acc + x (start + k) * y (start + k)) 0

/-- Signed 32-bit saturating addition through a 64-bit sum
(`wide > 0x7fffffff ? 0x7fffffff : wide < -0x80000000 ? 0x80000000 : uint32_t(wide)`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:146-150,162-165 @ e74d2436 -/
def addSat (x y : BitVec 32) : BitVec 32 :=
  let wide : Int := x.toInt + y.toInt
  if wide > 0x7fffffff then 0x7fffffff
  else if wide < -0x80000000 then 0x80000000
  else BitVec.ofInt 32 wide

/-- `addSat` is the saturating clamp of the exact sum. -/
theorem addSat_eq_clampInt (x y : BitVec 32) :
    addSat x y = BitVec.ofInt 32 (clampInt (x.toInt + y.toInt) (-2147483648) 2147483647) := by
  unfold addSat clampInt
  by_cases h1 : x.toInt + y.toInt < -2147483648
  · have h2 : ¬x.toInt + y.toInt > 0x7fffffff := by omega
    simp only [h1, h2, ite_true, ite_false]
    rfl
  · by_cases h2 : x.toInt + y.toInt > 0x7fffffff
    · simp only [h1, h2, ite_true, ite_false]
      rfl
    · simp only [h1, h2, ite_false]

/-! ## Dense byte matrices: MFMA and gfx1250 WMMA -/

/-- The kernel template arguments of `matrix_i8_kernel<M, K, Batch, Wmma, ABlockLanes>`: the shape,
the gfx1250 Wave32 WMMA layout (instead of the CDNA Wave64 MFMA layout) and the A broadcast group
width.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:114-117 @ e74d2436 -/
structure MatrixI8 where
  shape : MfmaShape
  wmma : Bool
  aBlockLanes : Nat := 0
  deriving DecidableEq, Repr

namespace MatrixI8

/-- `matrix_i8_index<M, K, Batch, Wmma, ABlockLanes>(index, k, batch, controls, a)`: the flat byte
index of A[`index`][`k`] (`a`) or B[`k`][`index`] of block `batch`. gfx1250: 16-element K blocks
alternating between lanes `index` and `index + 16` (`gfx1250Input 4 16`). CDNA: the MFMA input
lane, moved by CBSZ/ABID (A) or BLGP (B), and the byte's position in the lane.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:39-53 @ e74d2436 -/
def index (cfg : MatrixI8) (index k batch : Nat) (controls : BitVec 64) (a : Bool) : Nat :=
  if cfg.wmma then gfx1250Input 4 16 index k
  else
    let lane := mfmaSourceLane cfg.shape index k batch
    let lane := if a then mfmaALane lane controls cfg.aBlockLanes else mfmaBLane lane controls
    flatIndex 64 4 lane (mfmaSourceLocal cfg.shape k)

/-- `matrix_i8_output<M, Batch, Wmma>(row, col, batch)`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:55-62 @ e74d2436 -/
def output (cfg : MatrixI8) (row col batch : Nat) : Word :=
  if cfg.wmma then gfx1250Output row col else mfmaOutput cfg.shape row col batch

/-- `output` on (batch, row, column) triples. -/
def outputAt (cfg : MatrixI8) (x : Nat × Nat × Nat) : Word := cfg.output x.2.1 x.2.2 x.1

/-- The inverse of `output` (`gfx1250OutputCoord`, `mfmaOutputCoord`). -/
def coord (cfg : MatrixI8) (w : Word) : Nat × Nat × Nat :=
  if cfg.wmma then (0, gfx1250OutputCoord w) else mfmaOutputCoord cfg.shape w

/-- Signed A factors: always on CDNA, SIGNED_A on gfx1250.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:122 @ e74d2436 -/
def signedA (cfg : MatrixI8) (controls : BitVec 64) : Bool :=
  !cfg.wmma || controls &&& wmmaSignedA != 0

/-- Signed B factors: always on CDNA, SIGNED_B on gfx1250.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:123 @ e74d2436 -/
def signedB (cfg : MatrixI8) (controls : BitVec 64) : Bool :=
  !cfg.wmma || controls &&& wmmaSignedB != 0

/-- The logical A: element (`row`, `k`) of block `batch` (`rows[i][k]`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:122,129-130 @ e74d2436 -/
def aElem {n r : Nat} (cfg : MatrixI8) (controls : BitVec 64) (a : Vector (Vgpr n) r)
    (batch row k : Nat) : BitVec 32 :=
  matrixI8Decode a (cfg.index row k batch controls true) (cfg.signedA controls)

/-- The logical B: element (`k`, `col`) of block `batch` (`columns[k][i]`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:123,131-132 @ e74d2436 -/
def bElem {n r : Nat} (cfg : MatrixI8) (controls : BitVec 64) (b : Vector (Vgpr n) r)
    (batch k col : Nat) : BitVec 32 :=
  matrixI8Decode b (cfg.index col k batch controls false) (cfg.signedB controls)

end MatrixI8

/-- One output element (`batch`, `row`, `col`) of `matrix_i8_kernel` from the logical A (`rows`)
and B (`cols`) and C: the wrapping dot product plus C, saturated once when `clamp`, or (CDNA,
K > 16, `clampPerPass`) C plus one saturated 16-element K pass at a time.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:135-169 @ e74d2436 -/
def matrixI8Elem {n r : Nat} (cfg : MatrixI8) (clamp clampPerPass : Bool)
    (rows cols : Nat → Nat → Nat → BitVec 32) (c : Vector (Vgpr n) r) (batch row col : Nat) :
    BitVec 32 :=
  let initial := word c (cfg.output row col batch)
  let part (count start : Nat) := dotWrap count start (rows batch row) (fun k => cols batch k col)
  if !cfg.wmma && decide (cfg.shape.k > 16) && clamp && clampPerPass then
    (List.range (cfg.shape.k / 16)).foldl (fun acc pass => addSat acc (part 16 (16 * pass))) initial
  else
    let sum := part cfg.shape.k 0
    if clamp then addSat sum initial else sum + initial

/-- `matrix_i8_kernel<M, K, Batch, Wmma, ABlockLanes>`: decode A and B once (`rows`, `cols`), then
every C/D word gets `matrixI8Elem` of the element stored there. All results are computed from the
inputs before D is formed (upstream defers its stores for aliased sources).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:114-181 @ e74d2436 -/
def matrixI8Kernel {n ar br cr : Nat} (cfg : MatrixI8) (controls : BitVec 64)
    (clamp clampPerPass : Bool) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (c : Vector (Vgpr n) cr) : Vector (Vgpr n) cr :=
  let s := cfg.shape
  let rows := tabulate3 s.batch s.m s.k (cfg.aElem controls a)
  let cols := tabulate3 s.batch s.k s.m (cfg.bElem controls b)
  gather cr n cfg.coord fun x =>
    matrixI8Elem cfg clamp clampPerPass (Tab3.get rows (cfg.aElem controls a))
      (Tab3.get cols (cfg.bElem controls b)) c x.1 x.2.1 x.2.2

/-- The template arguments of the dense entry template `evaluate<M, K, Batch, Wmma, ABlockLanes,
AllowSaturation, Gfx950>`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:14-17 @ e74d2436 -/
structure MfmaI8 where
  shape : MfmaShape
  wmma : Bool := false
  aBlockLanes : Nat := 0
  allowSaturation : Bool := true
  gfx950 : Bool := false
  deriving DecidableEq, Repr

/-- The CDNA targets of the signed-byte MFMA bindings (`matrix_i8.cpp`). Integer only: the FP MFMA
bindings have lane rules of their own (gfx950 FP32 broadcasts A within `M`-lane blocks even on
single-batch shapes, falls back to `lane % 16` when the group is wider than the blocks and honours
CBSZ/ABID/BLGP, `mfma_f32.cpp:242-254,399-413`), so this table must not be used for them.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:66-210 @ e74d2436 -/
inductive MfmaI8Target where
  | gfx908
  | gfx90a
  | gfx942
  | gfx950
  deriving DecidableEq, Repr

/-- The `evaluate` template arguments of the signed-byte MFMA binding of a shape on a CDNA target:
gfx908 keeps the inherited full-wave A broadcast on every shape and ignores FP16_OVFL; gfx90a
broadcasts A within adjacent `M`-lane blocks on every shape and ignores FP16_OVFL; gfx942 (the
shared unsuffixed entries) broadcasts within `M`-lane blocks on batched shapes and over the full
wave on single-batch shapes, and saturates the final sum under FP16_OVFL; gfx950 runs batched
shapes through those shared entries, while its single-batch entries (`_gfx950` and the gfx950-only
16x16x64/32x32x32) ignore CBSZ/ABID/BLGP and saturate per 16-element K pass. The mirrors are
generated from this table, and the generated `mfmaI8_bindings` checks it against the template
arguments of every entry.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:66-127,136-210 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:88-92,330-336 @ e74d2436 -/
def MfmaI8.binding : MfmaI8Target → MfmaShape → MfmaI8
  | .gfx908, s => { shape := s, allowSaturation := false }
  | .gfx90a, s => { shape := s, aBlockLanes := s.m, allowSaturation := false }
  | .gfx942, s => { shape := s, aBlockLanes := if s.batch > 1 then s.m else 0 }
  | .gfx950, s =>
    if s.batch > 1 then { shape := s, aBlockLanes := s.m } else { shape := s, gfx950 := true }

/-- The `controls` bits a dense entry accepts: CBSZ/ABID/BLGP (`0x3ff`), or SIGNED_A/B and CLAMP
on gfx1250.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:21-22 @ e74d2436 -/
def MfmaI8.allowed (cfg : MfmaI8) : BitVec 64 :=
  if cfg.wmma then wmmaSignedA ||| wmmaSignedB ||| wmmaClamp else 0x3ff

/-- Dense `evaluate`: resolve Compatibility to strict with FP status (all modes 0..3 run the same
exact arithmetic); reject unknown `flags` bits except the ignored matrix FP controls and
DX10_CLAMP_OFF, and unknown `controls`; saturate under CLAMP (gfx1250) or FP16_OVFL (CDNA) unless
the target ignores it; gfx950 single-batch forms drop CBSZ/ABID/BLGP and saturate per 16-element
pass when K > 16. EXEC and D's old contents are not used.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/matrix_i8.cpp:14-63 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx1250_integer_dispatch.h:11-39 @ e74d2436 -/
def mfmaI8 {n ar br cr : Nat} (cfg : MfmaI8) (flags controls : BitVec 64)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr) :
    Except RjError (Vector (Vgpr n) cr) := do
  let flags := resolveCompatibility flags semStrictWithFpStatus
  validate flags (controls &&& ~~~cfg.allowed) (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  let clamp := cfg.allowSaturation &&
    (if cfg.wmma then controls &&& wmmaClamp != 0 else flags &&& fp16Ovfl != 0)
  let kernel : MatrixI8 := ⟨cfg.shape, cfg.wmma, cfg.aBlockLanes⟩
  if cfg.wmma then return matrixI8Kernel kernel controls clamp false a b c
  let effective := if cfg.gfx950 && cfg.shape.batch == 1 then 0 else controls
  let clampPerPass := cfg.gfx950 && clamp && decide (cfg.shape.k > 16)
  return matrixI8Kernel kernel effective clamp clampPerPass a b c

/-! ### Element statements -/

/-- Without saturation an element is C plus the wrapping dot product of its A row and B column. -/
theorem matrixI8Elem_wrap {n r : Nat} (cfg : MatrixI8) (clampPerPass : Bool)
    (rows cols : Nat → Nat → Nat → BitVec 32) (c : Vector (Vgpr n) r) (batch row col : Nat) :
    matrixI8Elem cfg false clampPerPass rows cols c batch row col =
      word c (cfg.output row col batch) +
        dotWrap cfg.shape.k 0 (rows batch row) (fun k => cols batch k col) := by
  simp only [matrixI8Elem, Bool.and_false, Bool.false_eq_true, ite_false]
  exact BitVec.add_comm _ _

/-- Saturating once, an element is the int32 saturation of C plus the dot product. -/
theorem matrixI8Elem_sat {n r : Nat} (cfg : MatrixI8) (rows cols : Nat → Nat → Nat → BitVec 32)
    (c : Vector (Vgpr n) r) (batch row col : Nat) :
    matrixI8Elem cfg true false rows cols c batch row col =
      addSat (dotWrap cfg.shape.k 0 (rows batch row) (fun k => cols batch k col))
        (word c (cfg.output row col batch)) := by
  simp [matrixI8Elem]

/-- Saturating per pass (gfx950, K > 16), an element folds the 16-element K passes into C one
saturating addition at a time. -/
theorem matrixI8Elem_perPass {n r : Nat} (cfg : MatrixI8) (rows cols : Nat → Nat → Nat → BitVec 32)
    (c : Vector (Vgpr n) r) (batch row col : Nat) (hw : cfg.wmma = false) (hk : cfg.shape.k > 16) :
    matrixI8Elem cfg true true rows cols c batch row col =
      (List.range (cfg.shape.k / 16)).foldl (fun acc pass =>
        addSat acc (dotWrap 16 (16 * pass) (rows batch row) (fun k => cols batch k col)))
        (word c (cfg.output row col batch)) := by
  simp [matrixI8Elem, hw, hk]

/-- Every output word of the kernel is `matrixI8Elem` of its logical element over the logical A and
B, for any output layout that is a bijection onto C/D. -/
theorem matrixI8Kernel_word {n ar br cr : Nat} {inRange : Nat × Nat × Nat → Prop} (cfg : MatrixI8)
    (h : Bijection cr n inRange cfg.outputAt cfg.coord) (controls : BitVec 64)
    (clamp clampPerPass : Bool) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (c : Vector (Vgpr n) cr) (x : Nat × Nat × Nat) (hx : inRange x) :
    word (matrixI8Kernel cfg controls clamp clampPerPass a b c) (cfg.outputAt x) =
      matrixI8Elem cfg clamp clampPerPass (cfg.aElem controls a) (cfg.bElem controls b) c
        x.1 x.2.1 x.2.2 := by
  unfold matrixI8Kernel
  simp only [Tab3.get_tabulate]
  exact word_gather h _ x hx

/-- Without saturation every output element of a dense integer matrix kernel is
`D[i][j] = C[i][j] + Σ_k A[i][k] * B[k][j]` modulo 2^32, at the element's own C/D word. -/
theorem matrixI8Kernel_wrap {n ar br cr : Nat} {inRange : Nat × Nat × Nat → Prop} (cfg : MatrixI8)
    (h : Bijection cr n inRange cfg.outputAt cfg.coord) (controls : BitVec 64) (clampPerPass : Bool)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr)
    (batch row col : Nat) (hx : inRange (batch, row, col)) :
    word (matrixI8Kernel cfg controls false clampPerPass a b c) (cfg.output row col batch) =
      word c (cfg.output row col batch) +
        dotWrap cfg.shape.k 0 (cfg.aElem controls a batch row) (fun k => cfg.bElem controls b batch k col) := by
  have := matrixI8Kernel_word cfg h controls false clampPerPass a b c (batch, row, col) hx
  rw [matrixI8Elem_wrap] at this
  exact this

/-- The CDNA output layout of a `MatrixI8` kernel is the shape's MFMA output layout. -/
theorem MatrixI8.bijection_mfma (cfg : MatrixI8) (hw : cfg.wmma = false)
    (h : cfg.shape.OutputBijection) :
    Bijection cfg.shape.outRegs 64 cfg.shape.InRange cfg.outputAt cfg.coord := by
  have e1 : cfg.outputAt = mfmaOutputAt cfg.shape := by
    funext x; simp [MatrixI8.outputAt, MatrixI8.output, hw, mfmaOutputAt]
  have e2 : cfg.coord = mfmaOutputCoord cfg.shape := by
    funext w; simp [MatrixI8.coord, hw]
  rw [e1, e2]
  exact h

/-- The gfx1250 output layout of a `MatrixI8` kernel, on batch 0. -/
theorem MatrixI8.bijection_wmma (cfg : MatrixI8) (hw : cfg.wmma = true) :
    Bijection 8 32 (fun x => x.1 = 0 ∧ Tile16 x.2) cfg.outputAt cfg.coord := by
  have b := gfx1250Output_bijection
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro ⟨z, i, j⟩ ⟨_, hx⟩
    simpa [MatrixI8.outputAt, MatrixI8.output, hw, gfx1250OutputAt] using b.loc_lt (i, j) hx
  · intro ⟨z, i, j⟩ ⟨hz, hx⟩
    have := b.coord_loc (i, j) hx
    simp only at hz
    simp only [MatrixI8.outputAt, MatrixI8.output, MatrixI8.coord, hw, ite_true, hz]
    simp only [gfx1250OutputAt] at this
    rw [this]
  · intro w hr hl
    exact ⟨by simp [MatrixI8.coord, hw], by simpa [MatrixI8.coord, hw] using b.coord_lt w hr hl⟩
  · intro w hr hl
    have := b.loc_coord w hr hl
    simpa [MatrixI8.outputAt, MatrixI8.output, MatrixI8.coord, hw, gfx1250OutputAt] using this

/-- `V_MFMA_I32_32X32X8_I8` on gfx908 (wrapping, FP16_OVFL ignored): every successful call gives
`D[i][j] = C[i][j] + Σ_{k<8} A[i][k] * B[k][j]` modulo 2^32, with A and B the sign-extended
bytes that CBSZ/ABID/BLGP select. -/
theorem mfmaI8_gfx908_32x32x8_wrap (flags controls : BitVec 64) (a b : Vector (Vgpr 64) 1)
    (c d : Vector (Vgpr 64) 16)
    (h : mfmaI8 { shape := ⟨32, 8, 1⟩, allowSaturation := false } flags controls a b c = .ok d)
    (i j : Nat) (hi : i < 32) (hj : j < 32) :
    word d (mfmaOutput ⟨32, 8, 1⟩ i j 0) =
      word c (mfmaOutput ⟨32, 8, 1⟩ i j 0) +
        dotWrap 8 0 (MatrixI8.aElem ⟨⟨32, 8, 1⟩, false, 0⟩ controls a 0 i)
          (fun k => MatrixI8.bElem ⟨⟨32, 8, 1⟩, false, 0⟩ controls b 0 k j) := by
  simp only [mfmaI8] at h
  cases hv : validate (resolveCompatibility flags semStrictWithFpStatus)
      (controls &&& ~~~MfmaI8.allowed { shape := ⟨32, 8, 1⟩, allowSaturation := false })
      (matrixIgnoredFpFlags ||| fpDx10ClampOff) with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
    simp [hv, bind, Except.bind, pure, Except.pure] at h
    subst h
    have hb := MatrixI8.bijection_mfma ⟨⟨32, 8, 1⟩, false, 0⟩ rfl (mfmaOutput_bijection_32_1 8)
    exact matrixI8Kernel_wrap (inRange := MfmaShape.InRange ⟨32, 8, 1⟩) _ hb controls false a b c
      0 i j ⟨Nat.zero_lt_one, hi, hj⟩

/-- `V_WMMA_I32_16X16X64_IU8` (gfx1250) without CLAMP: every successful call gives
`D[i][j] = C[i][j] + Σ_{k<64} A[i][k] * B[k][j]` modulo 2^32, with A and B the bytes extended per
SIGNED_A and SIGNED_B. -/
theorem mfmaI8_wmma_wrap (flags controls : BitVec 64) (a b c d : Vector (Vgpr 32) 8)
    (hc : controls &&& wmmaClamp = 0)
    (h : mfmaI8 { shape := ⟨16, 64, 1⟩, wmma := true } flags controls a b c = .ok d)
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    word d (gfx1250Output i j) =
      word c (gfx1250Output i j) +
        dotWrap 64 0 (MatrixI8.aElem ⟨⟨16, 64, 1⟩, true, 0⟩ controls a 0 i)
          (fun k => MatrixI8.bElem ⟨⟨16, 64, 1⟩, true, 0⟩ controls b 0 k j) := by
  simp only [mfmaI8] at h
  cases hv : validate (resolveCompatibility flags semStrictWithFpStatus)
      (controls &&& ~~~MfmaI8.allowed { shape := ⟨16, 64, 1⟩, wmma := true })
      (matrixIgnoredFpFlags ||| fpDx10ClampOff) with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
    simp [hv, hc, bind, Except.bind, pure, Except.pure] at h
    subst h
    have hb := MatrixI8.bijection_wmma ⟨⟨16, 64, 1⟩, true, 0⟩ rfl
    exact matrixI8Kernel_wrap (inRange := fun x => x.1 = 0 ∧ Tile16 x.2) _ hb controls false a b c
      0 i j ⟨rfl, hi, hj⟩

/-! ## Sparse byte matrices: SMFMAC and gfx1250 SWMMAC -/

/-- The kernel template arguments of `sparse_matrix_i8_kernel<M, K, Wmma>`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:44-48 @ e74d2436 -/
structure SparseI8 where
  m : Nat
  k : Nat
  wmma : Bool
  deriving DecidableEq, Repr

namespace SparseI8

/-- `sparse_matrix_b_index<M, Wmma>(col, k)`: the flat byte index of dense B[`k`][`col`]
(gfx1250: 32-element K blocks; CDNA: `smfmacDenseLoc .cdna4Fp8`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:30-42 @ e74d2436 -/
def bIndex (cfg : SparseI8) (col k : Nat) : Nat :=
  if cfg.wmma then gfx1250Input 4 32 col k
  else
    let loc := smfmacDenseLoc .cdna4Fp8 cfg.m k col
    flatIndex 64 4 loc.1 loc.2

/-- The compressed-A layout of the CDNA forms (`smfmac_byte_location<M, K>`): compact
(`M * K < 2048`) or wide.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:14-28 @ e74d2436 -/
def layout (cfg : SparseI8) : SmfmacLayout :=
  if cfg.m * cfg.k = 2048 then .cdna4Fp8 else .cdna3Fp8

/-- The logical dense B: element (`k`, `col`) (`by_k[k][col]`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:51-67 @ e74d2436 -/
def bElem {n r : Nat} (cfg : SparseI8) (controls : BitVec 64) (b : Vector (Vgpr n) r)
    (k col : Nat) : BitVec 32 :=
  matrixI8Decode b (cfg.bIndex col k) (!cfg.wmma || controls &&& wmmaSignedB != 0)

/-- The compressed A pair of 4-group `group` of row `row` and its two selected dense K: the
metadata nibble (gfx1250: index VGPR `group % 16 / 8`, lane `row + 16 * (group / 16)`; CDNA: the
selector nibble of `smfmacSparseLoc` after the ABID metadata shift), the two A bytes, extended,
and `k0 = 4 group + sel[1:0]`, `k1 = 4 group + sel[3:2]`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:147-161 @ e74d2436 -/
def pair {n ar ir : Nat} (cfg : SparseI8) (controls : BitVec 64) (a : Vector (Vgpr n) ar)
    (index : Vector (Vgpr n) ir) (row group : Nat) : BitVec 32 × BitVec 32 × Nat × Nat :=
  let signed := !cfg.wmma || controls &&& wmmaSignedA != 0
  let (selectors, ai) :=
    if cfg.wmma then
      let lane := row + 16 * (group / 16)
      ((word index ⟨group % 16 / 8, lane⟩ >>> (4 * (group % 8))).toNat % 16,
        gfx1250Input 4 16 row (2 * group))
    else
      let loc := smfmacSparseLoc cfg.layout cfg.m cfg.k row group 0
      let shift := smfmacIntegerIndexShift cfg.m cfg.k controls
      ((word index ⟨0, loc.lane⟩ >>> (shift + 4 * loc.nibble)).toNat % 16,
        flatIndex 64 4 loc.lane loc.element)
  let bits := (Field.ofFlat n 4 ai).read a
  (extend8 (bits.setWidth 8) signed, extend8 ((bits >>> 8).setWidth 8) signed,
    4 * group + selectors % 4, 4 * group + selectors / 4)

/-- The 4-group of step `step` of 32-element pass `pass` (the gfx950 per-pass order).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:83-85 @ e74d2436 -/
def passGroup (cfg : SparseI8) (pass step : Nat) : Nat :=
  if cfg.m = 32 then 8 * pass + step
  else 16 * (pass / 2) + 4 * (pass % 2) + 8 * (step / 4) + step % 4

/-- `matrix_i8_output<M, 1, Wmma>(row, col, 0)`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:194 @ e74d2436 -/
def output (cfg : SparseI8) (row col : Nat) : Word :=
  if cfg.wmma then gfx1250Output row col else mfmaOutput ⟨cfg.m, cfg.k, 1⟩ row col 0

/-- The inverse of `output`. -/
def coord (cfg : SparseI8) (w : Word) : Nat × Nat :=
  if cfg.wmma then gfx1250OutputCoord w
  else let x := mfmaOutputCoord ⟨cfg.m, cfg.k, 1⟩ w; (x.2.1, x.2.2)

end SparseI8

/-- One output element (`row`, `col`) of `sparse_matrix_i8_kernel`: the wrapping sum over the
`K / 4` groups of `a0 * B[k0][col] + a1 * B[k1][col]`, plus the old D, saturated once when `clamp`;
or (CDNA, `clampPerPass`) the old D plus one saturated 8-group pass at a time.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:68-205 @ e74d2436 -/
def sparseI8Elem {n r : Nat} (cfg : SparseI8) (clamp clampPerPass : Bool)
    (pairs : Nat → Nat → BitVec 32 × BitVec 32 × Nat × Nat) (byK : Nat → Nat → BitVec 32)
    (d : Vector (Vgpr n) r) (row col : Nat) : BitVec 32 :=
  let initial := word d (cfg.output row col)
  let term (group : Nat) :=
    let p := pairs row group
    p.1 * byK p.2.2.1 col + p.2.1 * byK p.2.2.2 col
  if !cfg.wmma && clamp && clampPerPass then
    (List.range (cfg.k / 32)).foldl (fun acc pass =>
      addSat acc ((List.range 8).foldl (fun s step => s + term (cfg.passGroup pass step)) 0))
      initial
  else
    let accum := (List.range (cfg.k / 4)).foldl (fun s group => s + term group) 0
    if clamp then addSat accum initial else accum + initial

/-- `sparse_matrix_i8_kernel<M, K, Wmma>`: D is the tied accumulator; every D word gets
`sparseI8Elem` of its element, all computed from the old D, A, B and index.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:44-212 @ e74d2436 -/
def sparseI8Kernel {n dr ar br ir : Nat} (cfg : SparseI8) (controls : BitVec 64)
    (clamp clampPerPass : Bool) (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar)
    (b : Vector (Vgpr n) br) (index : Vector (Vgpr n) ir) : Vector (Vgpr n) dr :=
  let byK := tabulate2 cfg.k cfg.m (cfg.bElem controls b)
  let pairs := tabulate2 cfg.m (cfg.k / 4) (cfg.pair controls a index)
  gather dr n (fun w => cfg.coord w) fun x =>
    sparseI8Elem cfg clamp clampPerPass (Tab2.get pairs (cfg.pair controls a index))
      (Tab2.get byK (cfg.bElem controls b)) d x.1 x.2

/-- The template arguments of the sparse entry template `evaluate<M, K, Wmma, Gfx950>`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_matrix_i8.cpp:14-17 @ e74d2436 -/
structure SmfmacI8 where
  m : Nat
  k : Nat
  wmma : Bool := false
  gfx950 : Bool := false
  deriving DecidableEq, Repr

/-- The `controls` bits a sparse entry accepts: CBSZ/ABID (`0x7f`), or SIGNED_A/B, CLAMP and
INDEX_KEY_1 on gfx1250.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_matrix_i8.cpp:20-22 @ e74d2436 -/
def SmfmacI8.allowed (cfg : SmfmacI8) : BitVec 64 :=
  if cfg.wmma then wmmaSignedA ||| wmmaSignedB ||| wmmaClamp ||| swmmacIndexKey1 else 0x7f

/-- Sparse `evaluate`: resolve Compatibility to strict with FP status; saturate under CLAMP
(gfx1250) or FP16_OVFL (CDNA; gfx950 forms with K > 32 per 32-element pass); reject unknown `flags`
bits except the ignored matrix FP controls and DX10_CLAMP_OFF, and unknown `controls`; gfx1250
INDEX_KEY_1 selects the high metadata halfwords (both index VGPRs shifted right by 16). EXEC is
ignored.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_matrix_i8.cpp:14-72 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/gfx1250_integer_dispatch.h:11-39 @ e74d2436 -/
def smfmacI8 {n dr ar br ir : Nat} (cfg : SmfmacI8) (flags controls : BitVec 64)
    (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) : Except RjError (Vector (Vgpr n) dr) := do
  let flags := resolveCompatibility flags semStrictWithFpStatus
  let clamp := if cfg.wmma then controls &&& wmmaClamp != 0 else flags &&& fp16Ovfl != 0
  let clampPerPass := cfg.gfx950 && clamp && decide (cfg.k > 32)
  validate flags (controls &&& ~~~cfg.allowed) (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  let index := if cfg.wmma && controls &&& swmmacIndexKey1 != 0 then
      Vector.ofFn fun r : Fin ir =>
        if r.val < 2 then index[r].map (fun x : BitVec 32 => x >>> 16) else index[r]
    else index
  let kernel : SparseI8 := ⟨cfg.m, cfg.k, cfg.wmma⟩
  return sparseI8Kernel kernel controls clamp (!cfg.wmma && clampPerPass) d a b index

/-! ## gfx12 SWMMAC (IU8, IU4; Wave32 and Wave64) -/

/-- `extend(x, sign)` of `swmmac_integer_prepare`: a `bits`-bit field as a signed or unsigned
integer.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer_impl.h:22-25 @ e74d2436 -/
def swmmacExtend {bits : Nat} (x : BitVec bits) (signed : Bool) : Int :=
  if signed then x.toInt else x.toNat

/-- The gfx12 SWMMAC kernel shape: factor width (8 or 4), dense K (32 or 64) and wave size.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer.cpp:20-22 @ e74d2436 -/
structure Swmmac where
  bits : Nat
  k : Nat
  waveSize : Nat
  deriving DecidableEq, Repr

namespace Swmmac

/-- Compressed A element `ck` of row `row` (`input.a[row][ck]`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer_impl.h:28-35 @ e74d2436 -/
def aElem {n r : Nat} (cfg : Swmmac) (mode : BitVec 64) (a : Vector (Vgpr n) r) (row ck : Nat) : Int :=
  let signed := mode &&& wmmaSignedA != 0
  if cfg.bits = 8 then swmmacExtend ((swmmacAField 8 cfg.waveSize row ck).bits a 8) signed
  else swmmacExtend ((swmmac4AField cfg.k cfg.waveSize row ck).bits a 4) signed

/-- The dense K that compressed element `ck` of row `row` selects (`input.selected[row][ck]`); the
metadata set is chosen by INDEX_KEY (`key`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer_impl.h:26,32,36-39 @ e74d2436 -/
def selected {n r : Nat} (cfg : Swmmac) (key : Nat) (index : Vector (Vgpr n) r) (row ck : Nat) : Nat :=
  if cfg.bits = 8 then swmmacSelectedK 8 cfg.waveSize index row ck key
  else
    let field := swmmac4AField cfg.k cfg.waveSize row ck
    let position := swmmac4Position cfg.k cfg.waveSize ck
    let slot := swmmac4IndexSlot cfg.k cfg.waveSize ck
    4 * (position / 2) + (word index ⟨0, field.lane⟩ >>> (key + 2 * slot)).toNat % 4

/-- Dense B element (`k`, `col`) (`input.b[k][col]`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer_impl.h:44-55 @ e74d2436 -/
def bElem {n r : Nat} (cfg : Swmmac) (mode : BitVec 64) (b : Vector (Vgpr n) r) (k col : Nat) : Int :=
  let signed := mode &&& wmmaSignedB != 0
  if cfg.bits = 8 then swmmacExtend ((swmmacBField 8 cfg.waveSize col k).bits b 8) signed
  else swmmacExtend ((swmmac4BField cfg.k cfg.waveSize col k).bits b 4) signed

end Swmmac

/-- One output element (`row`, `col`) of `swmmac<Bits, K, WaveSize>`: the signed old D, then two
stages of `K / 4` products `A[row][ck] * B[selected][col]` (`ck = wmmaGfx12IntegerStageK stage l`),
each followed by int32 saturation under CLAMP; the low 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer.cpp:47-63 @ e74d2436 -/
def swmmacElem {n r : Nat} (cfg : Swmmac) (clamp : Bool) (aVals : Nat → Nat → Int)
    (sel : Nat → Nat → Nat) (bVals : Nat → Nat → Int) (d : Vector (Vgpr n) r) (row col : Nat) :
    BitVec 32 :=
  let acc : Int := (word d (swmmacDest cfg.waveSize row col)).toInt
  let acc := (List.range 2).foldl (fun acc stage =>
    let acc := (List.range (cfg.k / 4)).foldl (fun acc l =>
      let ck := wmmaGfx12IntegerStageK stage l
      acc + aVals row ck * bVals (sel row ck) col) acc
    if clamp then clampInt acc (-2147483648) 2147483647 else acc) acc
  BitVec.ofInt 32 acc

/-- The scalar body of `swmmac<Bits, K, WaveSize>` with `swmmac_integer_prepare`: decode A, the
selected K and B once, then every D word (eight 32-lane sections; Wave64 section `s` is VGPR
`s % 4`, lanes from `32 (s / 4)`) gets `swmmacElem` of its element.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer.cpp:28-70 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer_impl.h:18-62 @ e74d2436 -/
def swmmacKernel {n dr ar br ir : Nat} (cfg : Swmmac) (mode : BitVec 64) (d : Vector (Vgpr n) dr)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (index : Vector (Vgpr n) ir) :
    Vector (Vgpr n) dr :=
  let key := SwmmacIndex.shift cfg.bits cfg.k cfg.waveSize mode
  let aVals := tabulate2 16 (cfg.k / 2) (cfg.aElem mode a)
  let sel := tabulate2 16 (cfg.k / 2) (cfg.selected key index)
  let bVals := tabulate2 cfg.k 16 (cfg.bElem mode b)
  gather dr n (swmmacDestCoord cfg.waveSize) fun x =>
    swmmacElem cfg (mode &&& wmmaClamp != 0) (Tab2.get aVals (cfg.aElem mode a))
      (Tab2.get sel (cfg.selected key index)) (Tab2.get bVals (cfg.bElem mode b)) d x.1 x.2

/-- The gfx12 integer SWMMAC entry prologue and `swmmac<Bits, K, WaveSize>`: resolve
Compatibility to strict, reject reserved semantics and any `instruction_flags` bit above 31, then
unknown `flags` bits (FP16_OVFL is accepted and ignored) and instruction flags other than
SIGNED_A/B, CLAMP and the form's INDEX_KEY bits. EXEC is ignored.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer.cpp:20-27,78-89 @ e74d2436 -/
def swmmacI32 {n dr ar br ir : Nat} (cfg : Swmmac) (flags inst : BitVec 64)
    (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) : Except RjError (Vector (Vgpr n) dr) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if inst >>> 32 != 0 then throw .invalidFlags
  let known := wmmaSignedA ||| wmmaSignedB ||| wmmaClamp ||| SwmmacIndex.mask cfg.bits cfg.k cfg.waveSize
  validate flags (inst &&& ~~~known)
  return swmmacKernel cfg inst d a b index

/-! ### Sparse and gfx12 SWMMAC element statements -/

/-- Every D word of the sparse kernel is `sparseI8Elem` of its element over the decoded pairs and
dense B, for an output layout that is a bijection onto D. -/
theorem sparseI8Kernel_word {n dr ar br ir : Nat} (cfg : SparseI8)
    (h : Bijection dr n (fun x => x.1 < cfg.m ∧ x.2 < cfg.m) (fun x => cfg.output x.1 x.2) cfg.coord)
    (controls : BitVec 64) (clamp clampPerPass : Bool) (d : Vector (Vgpr n) dr)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (index : Vector (Vgpr n) ir) (row col : Nat)
    (hx : row < cfg.m ∧ col < cfg.m) :
    word (sparseI8Kernel cfg controls clamp clampPerPass d a b index) (cfg.output row col) =
      sparseI8Elem cfg clamp clampPerPass (cfg.pair controls a index) (cfg.bElem controls b) d
        row col := by
  unfold sparseI8Kernel
  simp only [Tab2.get_tabulate]
  exact word_gather h _ (row, col) hx

/-- Without saturation a sparse element is the old D plus the wrapping sum over the `K / 4`
groups of `a0 * B[k0][col] + a1 * B[k1][col]`. -/
theorem sparseI8Elem_wrap {n r : Nat} (cfg : SparseI8) (clampPerPass : Bool)
    (pairs : Nat → Nat → BitVec 32 × BitVec 32 × Nat × Nat) (byK : Nat → Nat → BitVec 32)
    (d : Vector (Vgpr n) r) (row col : Nat) :
    sparseI8Elem cfg false clampPerPass pairs byK d row col =
      word d (cfg.output row col) + (List.range (cfg.k / 4)).foldl (fun s group =>
        s + ((pairs row group).1 * byK (pairs row group).2.2.1 col +
          (pairs row group).2.1 * byK (pairs row group).2.2.2 col)) 0 := by
  simp only [sparseI8Elem, Bool.and_false, Bool.false_eq_true, ite_false]
  exact BitVec.add_comm _ _

/-- The CDNA sparse output layouts (`M` 16 and 32, any `K`) and the gfx1250 one are bijections. -/
theorem SparseI8.bijection_16 (k : Nat) :
    Bijection 4 64 (fun x => x.1 < 16 ∧ x.2 < 16) (fun x => SparseI8.output ⟨16, k, false⟩ x.1 x.2)
      (SparseI8.coord ⟨16, k, false⟩) :=
  (Bijection.ofPairs (by decide +kernel) (by decide +kernel) :
    Bijection 4 64 (fun x => x.1 < 16 ∧ x.2 < 16) (fun x => SparseI8.output ⟨16, 0, false⟩ x.1 x.2)
      (SparseI8.coord ⟨16, 0, false⟩))

theorem SparseI8.bijection_32 (k : Nat) :
    Bijection 16 64 (fun x => x.1 < 32 ∧ x.2 < 32) (fun x => SparseI8.output ⟨32, k, false⟩ x.1 x.2)
      (SparseI8.coord ⟨32, k, false⟩) :=
  (Bijection.ofPairs (by decide +kernel) (by decide +kernel) :
    Bijection 16 64 (fun x => x.1 < 32 ∧ x.2 < 32) (fun x => SparseI8.output ⟨32, 0, false⟩ x.1 x.2)
      (SparseI8.coord ⟨32, 0, false⟩))

theorem SparseI8.bijection_wmma (k : Nat) :
    Bijection 8 32 (fun x => x.1 < 16 ∧ x.2 < 16) (fun x => SparseI8.output ⟨16, k, true⟩ x.1 x.2)
      (SparseI8.coord ⟨16, k, true⟩) :=
  (Bijection.ofPairs (by decide +kernel) (by decide +kernel) :
    Bijection 8 32 (fun x => x.1 < 16 ∧ x.2 < 16) (fun x => SparseI8.output ⟨16, 0, true⟩ x.1 x.2)
      (SparseI8.coord ⟨16, 0, true⟩))

/-- Every D word of the gfx12 SWMMAC kernel is `swmmacElem` of its element over the decoded A,
metadata selection and B. -/
theorem swmmacKernel_word {n dr ar br ir : Nat} (cfg : Swmmac)
    (h : Bijection dr n Tile16 (swmmacDestAt cfg.waveSize) (swmmacDestCoord cfg.waveSize))
    (mode : BitVec 64) (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) (row col : Nat) (hx : row < 16 ∧ col < 16) :
    word (swmmacKernel cfg mode d a b index) (swmmacDest cfg.waveSize row col) =
      swmmacElem cfg (mode &&& wmmaClamp != 0) (cfg.aElem mode a)
        (cfg.selected (SwmmacIndex.shift cfg.bits cfg.k cfg.waveSize mode) index)
        (cfg.bElem mode b) d row col := by
  unfold swmmacKernel
  simp only [Tab2.get_tabulate]
  exact word_gather h _ (row, col) hx

private theorem ofInt_foldl_add (l : List Nat) (g : Nat → Int) (init : Int) :
    BitVec.ofInt 32 (l.foldl (fun acc x => acc + g x) init) =
      l.foldl (fun acc x => acc + BitVec.ofInt 32 (g x)) (BitVec.ofInt 32 init) := by
  induction l generalizing init with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [ih, BitVec.ofInt_add]

private theorem ofInt_foldl_stages (stages : List Nat) (inner : List Nat) (g : Nat → Nat → Int)
    (init : Int) :
    BitVec.ofInt 32 (stages.foldl (fun acc s => inner.foldl (fun acc x => acc + g s x) acc) init) =
      stages.foldl (fun acc s => inner.foldl (fun acc x => acc + BitVec.ofInt 32 (g s x)) acc)
        (BitVec.ofInt 32 init) := by
  induction stages generalizing init with
  | nil => rfl
  | cons s ss ih =>
    simp only [List.foldl_cons]
    rw [ih, ofInt_foldl_add]

/-- Without CLAMP a gfx12 SWMMAC element wraps: the old D plus every selected product of the two
stages, modulo 2^32. -/
theorem swmmacElem_wrap {n r : Nat} (cfg : Swmmac) (aVals : Nat → Nat → Int) (sel : Nat → Nat → Nat)
    (bVals : Nat → Nat → Int) (d : Vector (Vgpr n) r) (row col : Nat) :
    swmmacElem cfg false aVals sel bVals d row col =
      (List.range 2).foldl (fun acc stage => (List.range (cfg.k / 4)).foldl (fun acc l =>
        acc + BitVec.ofInt 32 (aVals row (wmmaGfx12IntegerStageK stage l)) *
          BitVec.ofInt 32 (bVals (sel row (wmmaGfx12IntegerStageK stage l)) col)) acc)
        (word d (swmmacDest cfg.waveSize row col)) := by
  simp only [swmmacElem, Bool.false_eq_true, ite_false]
  rw [ofInt_foldl_stages, BitVec.ofInt_toInt]
  simp only [BitVec.ofInt_mul]

/-! ### The integer paths through the shared layout helpers

The vector-tested integer kernels transcribe `matrix_i8_index` and the gfx1250 SWMMAC selector
reads; these lemmas show they are the shared helpers that FP units reuse. -/

/-- On CDNA, `matrix_i8_index` is `mfma_input_index` followed by `mfma_permute_input` (with four
bytes per word), for every element whose unpermuted source lane is in the wave. -/
theorem MatrixI8.index_eq_permuteInput (cfg : MatrixI8) (hw : cfg.wmma = false)
    (index k batch : Nat) (controls : BitVec 64) (a : Bool)
    (hl : mfmaSourceLane cfg.shape index k batch < 64) :
    cfg.index index k batch controls a =
      mfmaPermuteInput 4 cfg.aBlockLanes (mfmaInputIndex cfg.shape 4 index k batch) controls a := by
  simp only [MatrixI8.index, hw, Bool.false_eq_true, ite_false, mfmaPermuteInput, mfmaInputIndex]
  generalize mfmaSourceLane cfg.shape index k batch = lane at hl ⊢
  generalize mfmaSourceLocal cfg.shape k = e
  have hlane : flatIndex 64 4 lane e / 4 % 64 = lane := by
    unfold flatIndex
    omega
  rw [hlane]
  generalize (if a = true then mfmaALane lane controls cfg.aBlockLanes else mfmaBLane lane controls) = m
  unfold flatIndex
  omega

private theorem shift_two_mod (w : BitVec 32) (s : Nat) :
    ((w >>> s).toNat % 16) / 4 = (w >>> (s + 2)).toNat % 4 := by
  simp only [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  rw [Nat.pow_add, ← Nat.div_div_eq_div_mul]
  generalize w.toNat / 2 ^ s = x
  show x % 16 / 4 = x / 4 % 4
  omega

/-- The gfx1250 IU8 SWMMAC selectors: the two dense K of 4-group `group` are the selections of
compressed positions `2 group` and `2 group + 1` (`gfx1250SparseSelected` with `K / 4 = 32` entries
per lane group, as the FP SWMMAC reads them). -/
theorem SparseI8.pair_selected_wmma {ar ir : Nat} (cfg : SparseI8) (hw : cfg.wmma = true)
    (controls : BitVec 64) (a : Vector (Vgpr 32) ar) (index : Vector (Vgpr 32) ir) (row group : Nat) :
    (cfg.pair controls a index row group).2.2.1 = gfx1250SparseSelected index 32 row (2 * group) ∧
    (cfg.pair controls a index row group).2.2.2 = gfx1250SparseSelected index 32 row (2 * group + 1) := by
  simp only [SparseI8.pair, hw, ite_true, gfx1250SparseSelected]
  have e1 : 2 * group / 2 = group := by omega
  have e2 : (2 * group + 1) / 2 = group := by omega
  have e3 : 2 * group / 32 = group / 16 := by omega
  have e4 : (2 * group + 1) / 32 = group / 16 := by omega
  have e5 : 2 * group % 32 / 16 = group % 16 / 8 := by omega
  have e6 : (2 * group + 1) % 32 / 16 = group % 16 / 8 := by omega
  have e7 : 2 * (2 * group % 32 % 16) = 4 * (group % 8) := by omega
  have e8 : 2 * ((2 * group + 1) % 32 % 16) = 4 * (group % 8) + 2 := by omega
  rw [e1, e2, e3, e4, e5, e6, e7, e8, shift_two_mod]
  refine ⟨?_, rfl⟩
  rw [Nat.mod_mod_of_dvd _ (by decide : 4 ∣ 16)]

/-! ### Input placement and whole-call statements -/

/-- Where the logical A and B of `V_MFMA_I32_32X32X8_I8` (gfx908) come from with no lane controls
(`controls = 0`): A[i][k] is the sign-extended byte `k % 4` of the A VGPR at lane
`32 (k / 4) + i`, and B[k][j] the byte `k % 4` of the B VGPR at lane `32 (k / 4) + j`. -/
theorem mfmaI8_gfx908_32x32x8_placement (a b : Vector (Vgpr 64) 1) (i k : Nat) (hi : i < 32)
    (hk : k < 8) :
    MatrixI8.aElem ⟨⟨32, 8, 1⟩, false, 0⟩ 0 a 0 i k =
      ((word a ⟨0, 32 * (k / 4) + i⟩ >>> (8 * (k % 4))).setWidth 8).signExtend 32 ∧
    MatrixI8.bElem ⟨⟨32, 8, 1⟩, false, 0⟩ 0 b 0 k i =
      ((word b ⟨0, 32 * (k / 4) + i⟩ >>> (8 * (k % 4))).setWidth 8).signExtend 32 := by
  have hlane : mfmaSourceLane ⟨32, 8, 1⟩ i k 0 = 32 * (k / 4) + i := by
    simp only [mfmaSourceLane, MfmaShape.perLane]
    omega
  have hloc : mfmaSourceLocal ⟨32, 8, 1⟩ k = k % 4 := by
    simp only [mfmaSourceLocal, MfmaShape.perLane]
  have ha : mfmaALane (32 * (k / 4) + i) 0 0 = 32 * (k / 4) + i := by
    simp [mfmaALane, mfmaASourceLane]
  have hb : mfmaBLane (32 * (k / 4) + i) 0 = 32 * (k / 4) + i := by
    simp [mfmaBLane]
  have hf := Field.ofFlat_flatIndex 64 4 (32 * (k / 4) + i) (k % 4) (by omega) (by decide)
  have h0 : k % 4 / 4 = 0 := by omega
  have h1 : k % 4 % 4 = k % 4 := by omega
  simp only [MatrixI8.aElem, MatrixI8.bElem, MatrixI8.index, MatrixI8.signedA, MatrixI8.signedB,
    matrixI8Decode, extend8, Bool.false_eq_true, ite_false, ite_true, Bool.not_false,
    Bool.true_or, hlane, hloc, ha, hb, hf, h0, h1, Field.bits, Field.read, Field.word]
  constructor <;> first | trivial | rfl

private theorem resolve_fp16Ovfl (flags : BitVec 64) :
    resolveCompatibility flags semStrictWithFpStatus &&& fp16Ovfl = flags &&& fp16Ovfl := by
  unfold resolveCompatibility semanticsMask semCompatibility semStrictWithFpStatus fp16Ovfl
  split <;> bv_decide

/-- `V_SMFMAC_I32_16X16X64_I8` (unsuffixed) without FP16_OVFL: every successful call gives
`D[i][j] = D_old[i][j] + Σ_g (a0 * B[k0][j] + a1 * B[k1][j])` modulo 2^32 over the 16 compressed
4-groups `g` of row `i` (`SparseI8.pair`: the two A bytes and the two dense K their 2:4 metadata
selects). -/
theorem smfmacI8_16x16x64_wrap (flags controls : BitVec 64) (d d' : Vector (Vgpr 64) 4)
    (a : Vector (Vgpr 64) 2) (b : Vector (Vgpr 64) 4) (index : Vector (Vgpr 64) 1)
    (ho : flags &&& fp16Ovfl = 0)
    (h : smfmacI8 { m := 16, k := 64 } flags controls d a b index = .ok d')
    (i j : Nat) (hi : i < 16) (hj : j < 16) :
    word d' (SparseI8.output ⟨16, 64, false⟩ i j) =
      word d (SparseI8.output ⟨16, 64, false⟩ i j) + (List.range 16).foldl (fun s g =>
        let p := SparseI8.pair ⟨16, 64, false⟩ controls a index i g
        s + (p.1 * SparseI8.bElem ⟨16, 64, false⟩ controls b p.2.2.1 j +
          p.2.1 * SparseI8.bElem ⟨16, 64, false⟩ controls b p.2.2.2 j)) 0 := by
  have hr := resolve_fp16Ovfl flags
  rw [ho] at hr
  simp only [smfmacI8] at h
  cases hv : validate (resolveCompatibility flags semStrictWithFpStatus)
      (controls &&& ~~~SmfmacI8.allowed { m := 16, k := 64 })
      (matrixIgnoredFpFlags ||| fpDx10ClampOff) with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
    simp [hv, hr, bind, Except.bind, pure, Except.pure] at h
    subst h
    rw [sparseI8Kernel_word ⟨16, 64, false⟩ (SparseI8.bijection_16 64) controls false false d a b
      index i j ⟨hi, hj⟩, sparseI8Elem_wrap]
    rfl

/-- A successful gfx12 integer SWMMAC call is its kernel on the instruction flags. -/
theorem swmmacI32_ok {n dr ar br ir : Nat} (cfg : Swmmac) (flags inst : BitVec 64)
    (d d' : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) (h : swmmacI32 cfg flags inst d a b index = .ok d') :
    d' = swmmacKernel cfg inst d a b index := by
  simp only [swmmacI32] at h
  cases h1 : validateSemantics (resolveCompatibility flags semStrict) with
  | error e => rw [h1] at h; cases h
  | ok u =>
    rw [h1] at h
    by_cases h2 : (inst >>> 32 != 0) = true
    · simp only [h2, ite_true, bind, Except.bind] at h
      cases h
    · simp only [h2, Bool.false_eq_true, ite_false, bind, Except.bind] at h
      cases h3 : validate (resolveCompatibility flags semStrict)
          (inst &&& ~~~(wmmaSignedA ||| wmmaSignedB ||| wmmaClamp |||
            SwmmacIndex.mask cfg.bits cfg.k cfg.waveSize)) with
      | error e => rw [h3] at h; cases h
      | ok v =>
        rw [h3] at h
        cases h
        rfl

/-- `V_SWMMAC_I32_16X16X32_IU8` (gfx12, Wave32) without CLAMP: every successful call gives
`D[i][j] = D_old[i][j] + Σ A[i][ck] * B[selected][j]` modulo 2^32 over the 16 compressed positions
(in the two stage orders), with A and B extended per SIGNED_A and SIGNED_B and the dense K chosen by
the metadata set that INDEX_KEY selects. -/
theorem swmmacI32_iu8_w32_wrap (flags inst : BitVec 64) (d d' : Vector (Vgpr 32) 8)
    (a : Vector (Vgpr 32) 2) (b : Vector (Vgpr 32) 4) (index : Vector (Vgpr 32) 1)
    (hc : inst &&& wmmaClamp = 0)
    (h : swmmacI32 ⟨8, 32, 32⟩ flags inst d a b index = .ok d') (i j : Nat) (hi : i < 16)
    (hj : j < 16) :
    word d' (swmmacDest 32 i j) =
      (List.range 2).foldl (fun acc stage => (List.range 8).foldl (fun acc l =>
        let ck := wmmaGfx12IntegerStageK stage l
        acc + BitVec.ofInt 32 (Swmmac.aElem ⟨8, 32, 32⟩ inst a i ck) *
          BitVec.ofInt 32 (Swmmac.bElem ⟨8, 32, 32⟩ inst b
            (Swmmac.selected ⟨8, 32, 32⟩ (SwmmacIndex.shift 8 32 32 inst) index i ck) j)) acc)
        (word d (swmmacDest 32 i j)) := by
  rw [swmmacI32_ok _ _ _ _ _ _ _ _ h, swmmacKernel_word ⟨8, 32, 32⟩ swmmacDest_bijection_32 inst
    d a b index i j ⟨hi, hj⟩]
  simp only [hc, bne_self_eq_false]
  exact swmmacElem_wrap _ _ _ _ _ _ _

end RjArith.Int
