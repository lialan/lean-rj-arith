-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Core.Wave

/-!
# Matrix register layouts

Where the elements of matrix operands live in VGPRs, for the families below. A layout maps a
logical coordinate (batch, row, column, reduction index `k`, compressed position) to a word of a
multi-VGPR operand (`Word`) or to a packed field of such a word (`Field`); it does not depend on
the element format, and kernels read elements with `Field.bits` and decode them themselves.

A layout fixes where an element is, never the order in which a kernel combines elements:
accumulation order and grouping (the gfx942-exact even/odd grouping, the order of
`sparse_float_row`, the two CLAMP stages of gfx12 integer SWMMAC) belong to the kernels.
`wmmaGfx12W32K` and `wmmaGfx12IntegerStageK` only name the K coordinate of a kernel's step.

Covered:

* Operand addressing: `Word`, `Field`, `word` (and the FP64 pair read `f64Read`), `Field.read`,
  `Field.bits`, `flatIndex`/`Field.ofFlat` (the flattened
  `(local / PerWord * Lanes + lane) * PerWord + local % PerWord` index of the upstream decoders,
  elements of at most 32 bits inside one word), and `gather` with
  `Bijection` (an output layout with its inverse, so that a kernel defined per output word equals
  upstream's store loop over logical elements; `word_gather`); `tabulate2`/`tabulate3`.
* CDNA dense MFMA (Wave64, `src/mfma/layout.h`): `MfmaShape`, `mfmaOutput` and its inverse
  `mfmaOutputCoord`, `mfmaInputIndex`, the A broadcast of `rj_arith_mfma_a_source_lane`
  (`mfmaASourceLane`, `mfmaALane`), the BLGP B permutation of `mfma_b_lane` (`mfmaBLane`) and
  `mfmaPermuteInput`. Which broadcast group width and controls a target uses is decided by each
  binding (the signed-byte table is `RjArith.Int.MfmaI8.binding`).
* CDNA sparse SMFMAC (Wave64, `src/mfma/sparse_layout.h`, `src/mfma/sparse_integer.h`):
  `SmfmacLayout`, `smfmacSparseLoc`, `smfmacDenseLoc`, `smfmacIndexShift`.
* gfx1250 WMMA/SWMMAC (Wave32): `gfx1250Input` (`swmmac1250_input_index`), `gfx1250Output`,
  `gfx1250PackedOutput`, `gfx1250SparseSelected`.
* gfx11/gfx12 WMMA (`src/wmma/layout.h`): `wmmaHalfInput`, `wmmaHalfOutput`, `wmmaGfx12W32K`,
  `wmmaGfx12PackedLocal`, `wmmaGfx12IntegerStageK`.
* gfx12 SWMMAC (`src/wmma/sparse_layout.h`): `SwmmacIndex`, `swmmacAField`, `swmmacIndexSlot`,
  `swmmacSelectedK`, `swmmacBField`, `swmmac4Position`, `swmmac4IndexSlot`, `swmmac4AField`,
  `swmmac4BField`, and the destination layout `swmmacDest` (equal to `wmmaHalfOutput`,
  `swmmacDest_eq_wmmaHalfOutput`).

* gfx1250/gfx1251 FP WMMA: the packed 16-bit output words (`gfx1250PackedOutputPair`), the
  32-row mixed-format output (`gfx1250MixedOutput`), the FP32 4-K and FP64 inputs
  (`gfx1250F32Input`, `gfx1251F64Input`), the FP64 register-pair output (`gfx1251F64Output`), the
  mixed-format element addressing (`matrixFormatBits`, `gfx1250MixedInput`, `gfx1250MixedPiece`,
  `readPacked`) and the scale bytes (`gfx1250ScaleField`). Element decoding is in
  `RjArith.Amdgpu.Matrix`.

* CDNA FP MFMA (Wave64): the gfx950 FP32 A lane rule (`gfx950F32ALane`, equal to
  `mfmaASourceLane` with `M`-lane blocks where the group fits; its B rule `b_lane_perm_gfx950` is
  `mfmaBLane`), the FP64 register-pair output (`mfmaF64Output`, `mfmaF64PairAt`/
  `mfmaF64PairCoord`; FP64 inputs are one register pair at `mfmaSourceLane`), and the
  mixed-format FP8/FP6/FP4 inputs (`mfmaMixedInput`). `mfma_clamp_overflow` and element decoding
  are in the kernels (`RjArith.Amdgpu.Matrix.Mfma`).

Everything is `Nat` arithmetic on indices, total for all arguments. The `Bijection` lemmas state,
for each output shape in use, that the output layout is a bijection onto the operand words; each
is checked by `decide +kernel` over all words and elements of that shape
(`Bijection.ofTriples`, `Bijection.ofPairs`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:59-73 @ e74d2436
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:81-84,275-280 @ e74d2436
-/
namespace RjArith.Matrix

/-! ## Matrix controls -/

/-- `RJ_ARITH_MFMA_CBSZ_MASK`: CBSZ, the A broadcast block size, in `controls[2:0]`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:61-62 @ e74d2436 -/
def mfmaCbszMask : BitVec 64 := 7

/-- `RJ_ARITH_MFMA_ABID_SHIFT`: ABID, the A broadcast source block, in `controls[6:3]`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:63 @ e74d2436 -/
def mfmaAbidShift : Nat := 3

/-- `RJ_ARITH_MFMA_BLGP_SHIFT`: BLGP, the B lane permutation, in `controls[9:7]`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:64 @ e74d2436 -/
def mfmaBlgpShift : Nat := 7

/-- `RJ_ARITH_WMMA_SIGNED_A`: signed A factors of integer WMMA/SWMMAC.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:275-278 @ e74d2436 -/
def wmmaSignedA : BitVec 64 := 0x1

/-- `RJ_ARITH_WMMA_SIGNED_B`: signed B factors of integer WMMA/SWMMAC.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:279 @ e74d2436 -/
def wmmaSignedB : BitVec 64 := 0x2

/-- `RJ_ARITH_WMMA_CLAMP`: signed saturation of integer WMMA/SWMMAC accumulation.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:280 @ e74d2436 -/
def wmmaClamp : BitVec 64 := 0x40

/-- `RJ_ARITH_SWMMAC_INDEX_KEY_1`: the first sparse metadata selector bit.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:81-83 @ e74d2436 -/
def swmmacIndexKey1 : BitVec 64 := 0x80

/-- `RJ_ARITH_SWMMAC_INDEX_KEY_2`: the second selector bit (Wave64 forms with four index sets).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:84 @ e74d2436 -/
def swmmacIndexKey2 : BitVec 64 := 0x100

/-- `kMatrixIgnoredFpFlags`: guest FP controls that the fixed matrix models accept and ignore
(input/output denormal flushing, IEEE mode, rounding); FP16_OVFL is accepted separately by
`validate`.
Upstream: emulation/rocjitsu/lib/arith/src/common/internal.h:13-18 @ e74d2436 -/
def matrixIgnoredFpFlags : BitVec 64 :=
  fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask

/-! ## Operand words and packed fields -/

/-- A 32-bit word of a multi-VGPR operand: VGPR `reg`, lane `lane` (`MfmaWord`; also a
`WmmaRegisterSection`, whose lane is the first lane of a section).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:12-15 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:12-16 @ e74d2436 -/
structure Word where
  reg : Nat
  lane : Nat
  deriving DecidableEq, Repr

/-- Word `w` of an operand of `r` VGPRs of `n` lanes, zero outside it (upstream `v[reg][lane]`).
Total, so layouts need no bounds proofs; `Bijection.loc_lt` and the shape lemmas show the words a
kernel reads are inside its operands.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:37-38 @ e74d2436 -/
def word {n r : Nat} (v : Vector (Vgpr n) r) (w : Word) : BitVec 32 :=
  if h : w.reg < r then v[w.reg].lane w.lane else 0

/-- `dense_f64_read`: the FP64 value of a register pair (low word at `w`, high word in the next
VGPR), ABS then NEG applied to its encoding.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:13-21 @ e74d2436 -/
def f64Read {n r : Nat} (v : Vector (Vgpr n) r) (w : Word) (negate absolute : Bool) : BitVec 64 :=
  let bits : BitVec 64 :=
    BitVec.ofNat 64 ((word v ⟨w.reg + 1, w.lane⟩).toNat <<< 32 ||| (word v w).toNat)
  let bits := if absolute then bits &&& 0x7fffffffffffffff else bits
  if negate then bits ^^^ 0x8000000000000000 else bits

/-- A packed field: the bits of word (`reg`, `lane`) from bit `shift` up (`SparseField`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:33-39 @ e74d2436 -/
structure Field where
  reg : Nat
  lane : Nat
  shift : Nat
  deriving DecidableEq, Repr

/-- The word holding a field.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:36 @ e74d2436 -/
def Field.word (f : Field) : Word := ⟨f.reg, f.lane⟩

/-- `SparseField::read`: the field and every bit above it (`v[reg][lane] >> shift`); callers
narrow it.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:37-38 @ e74d2436 -/
def Field.read {n r : Nat} (f : Field) (v : Vector (Vgpr n) r) : BitVec 32 :=
  Matrix.word v f.word >>> f.shift

/-- The `width`-bit element at a field (`read(v) & ((1 << width) - 1)`, `uint8_t(read(v))`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:79-83 @ e74d2436 -/
def Field.bits {n r : Nat} (f : Field) (v : Vector (Vgpr n) r) (width : Nat) : BitVec width :=
  (f.read v).setWidth width

/-- The flat index of element `elem` of lane `lane` in an operand of `lanes` lanes with `perWord`
elements per 32-bit word: element `elem` of a lane lives in VGPR `elem / perWord`, position
`elem % perWord` of the word. Every upstream decoder flattens operands this way
(`(local / PerWord * 64 + lane) * PerWord + local % PerWord`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:31 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:45,51 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:41 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:16 @ e74d2436 -/
def flatIndex (lanes perWord lane elem : Nat) : Nat :=
  (elem / perWord * lanes + lane) * perWord + elem % perWord

/-- The field of flat element `i` of an operand of `lanes` lanes with `perWord` elements of
`32 / perWord` bits per word (`p[i / (PerWord * Lanes)][i / PerWord % Lanes] >>
(32 / PerWord * (i % PerWord))`, e.g. `matrix_i8_decode` with `PerWord = 4`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:32-35 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:56-58,158 @ e74d2436 -/
def Field.ofFlat (lanes perWord i : Nat) : Field :=
  ⟨i / (perWord * lanes), i / perWord % lanes, 32 / perWord * (i % perWord)⟩

/-- A flat index decodes back to its VGPR, lane and position. -/
theorem Field.ofFlat_flatIndex (lanes perWord lane elem : Nat) (hl : lane < lanes)
    (hp : 0 < perWord) :
    Field.ofFlat lanes perWord (flatIndex lanes perWord lane elem) =
      ⟨elem / perWord, lane, 32 / perWord * (elem % perWord)⟩ := by
  unfold Field.ofFlat flatIndex
  generalize elem / perWord = q
  have hr : elem % perWord < perWord := Nat.mod_lt _ hp
  generalize elem % perWord = r at hr ⊢
  have hl0 : 0 < lanes := Nat.lt_of_le_of_lt (Nat.zero_le _) hl
  have h1 : ((q * lanes + lane) * perWord + r) / perWord = q * lanes + lane := by
    rw [Nat.mul_comm _ perWord, Nat.mul_add_div hp, Nat.div_eq_of_lt hr, Nat.add_zero]
  have h2 : ((q * lanes + lane) * perWord + r) % perWord = r := by
    rw [Nat.mul_comm _ perWord, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
  rw [← Nat.div_div_eq_div_mul, h1, h2, Nat.mul_comm q lanes, Nat.mul_add_div hl0,
    Nat.div_eq_of_lt hl, Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt hl]

/-! ## Output layouts as bijections -/

/-- An output layout: `loc` places the logical elements `x` with `inRange x` on the words of a
`regs`-VGPR, `lanes`-lane operand, one to one and onto, with inverse `coord`. Upstream kernels
store every logical element at `loc x`; for a bijection that is the same as computing every
output word `w` from the element `coord w` (`gather`, `word_gather`), which is how the Lean kernels
are written. -/
structure Bijection {α : Type} (regs lanes : Nat) (inRange : α → Prop) (loc : α → Word)
    (coord : Word → α) : Prop where
  loc_lt : ∀ x, inRange x → (loc x).reg < regs ∧ (loc x).lane < lanes
  coord_loc : ∀ x, inRange x → coord (loc x) = x
  coord_lt : ∀ w : Word, w.reg < regs → w.lane < lanes → inRange (coord w)
  loc_coord : ∀ w : Word, w.reg < regs → w.lane < lanes → loc (coord w) = w

/-- The operand whose word `w` is `f (coord w)`: an upstream loop that stores element `x` at
`loc x` for every logical element, in gather form (equal to it for a `Bijection`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:172-180 @ e74d2436 -/
def gather {α : Type} (regs lanes : Nat) (coord : Word → α) (f : α → BitVec 32) :
    Vector (Vgpr lanes) regs :=
  Vector.ofFn fun r => Vector.ofFn fun l => f (coord ⟨r.val, l.val⟩)

theorem word_gather {α : Type} {regs lanes : Nat} {inRange : α → Prop} {loc : α → Word}
    {coord : Word → α} (h : Bijection regs lanes inRange loc coord) (f : α → BitVec 32) (x : α)
    (hx : inRange x) : word (gather regs lanes coord f) (loc x) = f x := by
  obtain ⟨hr, hl⟩ := h.loc_lt x hx
  have hc := h.coord_loc x hx
  simp only [word, gather, hr, dite_true, Vector.getElem_ofFn, Vgpr.lane, hl]
  rw [show (⟨(loc x).reg, (loc x).lane⟩ : Word) = loc x from rfl, hc]

/-- Every word of a gathered operand is computed from its own coordinates. -/
theorem word_gather_coord {α : Type} {regs lanes : Nat} (coord : Word → α) (f : α → BitVec 32)
    (w : Word) (hr : w.reg < regs) (hl : w.lane < lanes) :
    word (gather regs lanes coord f) w = f (coord w) := by
  simp [word, gather, hr, Vgpr.lane, hl]

/-- A layout of (batch, row, column)-style triples is a `Bijection` when both directions check out
on the finite ranges; for concrete shapes both premises are closed decidable statements
(`decide +kernel`). -/
theorem Bijection.ofTriples {regs lanes a b c : Nat} {loc : Nat × Nat × Nat → Word}
    {coord : Word → Nat × Nat × Nat}
    (h1 : ∀ x < a, ∀ y < b, ∀ z < c, coord (loc (x, y, z)) = (x, y, z) ∧
      (loc (x, y, z)).reg < regs ∧ (loc (x, y, z)).lane < lanes)
    (h2 : ∀ r < regs, ∀ l < lanes, ((coord ⟨r, l⟩).1 < a ∧ (coord ⟨r, l⟩).2.1 < b ∧
      (coord ⟨r, l⟩).2.2 < c) ∧ loc (coord ⟨r, l⟩) = ⟨r, l⟩) :
    Bijection regs lanes (fun x => x.1 < a ∧ x.2.1 < b ∧ x.2.2 < c) loc coord where
  loc_lt := fun ⟨x, y, z⟩ ⟨hx, hy, hz⟩ => (h1 x hx y hy z hz).2
  coord_loc := fun ⟨x, y, z⟩ ⟨hx, hy, hz⟩ => (h1 x hx y hy z hz).1
  coord_lt := fun ⟨r, l⟩ hr hl => (h2 r hr l hl).1
  loc_coord := fun ⟨r, l⟩ hr hl => (h2 r hr l hl).2

/-- `Bijection.ofTriples` for (row, column) pairs. -/
theorem Bijection.ofPairs {regs lanes a b : Nat} {loc : Nat × Nat → Word}
    {coord : Word → Nat × Nat}
    (h1 : ∀ x < a, ∀ y < b, coord (loc (x, y)) = (x, y) ∧
      (loc (x, y)).reg < regs ∧ (loc (x, y)).lane < lanes)
    (h2 : ∀ r < regs, ∀ l < lanes, ((coord ⟨r, l⟩).1 < a ∧ (coord ⟨r, l⟩).2 < b) ∧
      loc (coord ⟨r, l⟩) = ⟨r, l⟩) :
    Bijection regs lanes (fun x => x.1 < a ∧ x.2 < b) loc coord where
  loc_lt := fun ⟨x, y⟩ ⟨hx, hy⟩ => (h1 x hx y hy).2
  coord_loc := fun ⟨x, y⟩ ⟨hx, hy⟩ => (h1 x hx y hy).1
  coord_lt := fun ⟨r, l⟩ hr hl => (h2 r hr l hl).1
  loc_coord := fun ⟨r, l⟩ hr hl => (h2 r hr l hl).2

/-! ## Tabulated operands

Upstream kernels decode each operand once into arrays (`matrix_i8_decode`, `by_k`,
`SwmmacIntegerInputs`) and reduce over them. `tabulate2`/`tabulate3` build such a table from a
function of two or three indices, and `Tab2.get`/`Tab3.get` read it back, falling back to the
function outside the table; reading a table of `f` is `f` (`Tab2.get_tabulate`,
`Tab3.get_tabulate`), so proofs rewrite tables away while compiled kernels evaluate each table
once per call (a table is data bound by `let`, not a closure the compiler could re-evaluate). -/

/-- `f` on `[0, a) × [0, b)` as a table.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:121-134 @ e74d2436 -/
def tabulate2 {α : Type} (a b : Nat) (f : Nat → Nat → α) : Vector (Vector α b) a :=
  Vector.ofFn fun x => Vector.ofFn fun y => f x.val y.val

/-- Entry (`x`, `y`) of a table of `f`, and `f x y` outside it.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:129-132 @ e74d2436 -/
def Tab2.get {α : Type} {a b : Nat} (t : Vector (Vector α b) a) (f : Nat → Nat → α) (x y : Nat) : α :=
  if h : x < a ∧ y < b then t[x][y] else f x y

theorem Tab2.get_tabulate {α : Type} (a b : Nat) (f : Nat → Nat → α) :
    Tab2.get (tabulate2 a b f) f = f := by
  funext x y
  simp only [Tab2.get, tabulate2]
  split <;> simp

/-- `f` on `[0, a) × [0, b) × [0, c)` as a table.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:121-134 @ e74d2436 -/
def tabulate3 {α : Type} (a b c : Nat) (f : Nat → Nat → Nat → α) :
    Vector (Vector (Vector α c) b) a :=
  Vector.ofFn fun x => Vector.ofFn fun y => Vector.ofFn fun z => f x.val y.val z.val

/-- Entry (`x`, `y`, `z`) of a table of `f`, and `f x y z` outside it.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:129-132 @ e74d2436 -/
def Tab3.get {α : Type} {a b c : Nat} (t : Vector (Vector (Vector α c) b) a)
    (f : Nat → Nat → Nat → α) (x y z : Nat) : α :=
  if h : x < a ∧ y < b ∧ z < c then t[x][y][z] else f x y z

theorem Tab3.get_tabulate {α : Type} (a b c : Nat) (f : Nat → Nat → Nat → α) :
    Tab3.get (tabulate3 a b c f) f = f := by
  funext x y z
  simp only [Tab3.get, tabulate3]
  split <;> simp

/-! ## CDNA dense MFMA (Wave64) -/

/-- A dense MFMA shape, the template arguments `M`, `K`, `Batch`: `batch` independent
`m`×`m` output blocks with reduction depth `k`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:17-32 @ e74d2436 -/
structure MfmaShape where
  m : Nat
  k : Nat
  batch : Nat
  deriving DecidableEq, Repr

namespace MfmaShape

/-- `multirows = 64 / M`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:19 @ e74d2436 -/
def multirows (s : MfmaShape) : Nat := 64 / s.m

/-- `blocks_per_reg = (64 + M * M / 4 - 1) / (M * M / 4)`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:20 @ e74d2436 -/
def blocksPerReg (s : MfmaShape) : Nat := (64 + s.m * s.m / 4 - 1) / (s.m * s.m / 4)

/-- `per_lane = K / (64 / (M * Batch))`: reduction elements per source lane.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:28 @ e74d2436 -/
def perLane (s : MfmaShape) : Nat := s.k / (64 / (s.m * s.batch))

/-- C/D VGPRs: `M * M * Batch / 64`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:330 @ e74d2436 -/
def outRegs (s : MfmaShape) : Nat := s.m * s.m * s.batch / 64

/-- In-range logical output coordinates (batch, row, column). -/
def InRange (s : MfmaShape) (x : Nat × Nat × Nat) : Prop :=
  x.1 < s.batch ∧ x.2.1 < s.m ∧ x.2.2 < s.m

end MfmaShape

/-- `mfma_output<M, Batch>(row, col, batch)`: the C/D word of an output element, batched small
matrices sharing each VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:17-23 @ e74d2436 -/
def mfmaOutput (s : MfmaShape) (row col batch : Nat) : Word :=
  ⟨batch * (s.m * s.m / 64) + row / (4 * s.multirows) * 4 + row % 4,
   batch % s.blocksPerReg * s.m + row / 4 % s.multirows * s.blocksPerReg * s.m + col⟩

/-- `mfmaOutput` on (batch, row, column) triples, the logical order of `MfmaShape.InRange`. -/
def mfmaOutputAt (s : MfmaShape) (x : Nat × Nat × Nat) : Word := mfmaOutput s x.2.1 x.2.2 x.1

/-- The inverse of `mfmaOutput` (Lean-only, characterised by `mfmaOutput_bijection`): the
(batch, row, column) stored in a C/D word. Shapes with at least 16 rows hold one block row group
per VGPR group (`blocks_per_reg = 1`); `M = 4` packs the `Batch` blocks side by side in each VGPR
(`M * M / 64 = 0`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:17-23 @ e74d2436 -/
def mfmaOutputCoord (s : MfmaShape) (w : Word) : Nat × Nat × Nat :=
  let regsPerBatch := s.m * s.m / 64
  let t := w.lane / s.m
  let batch := if regsPerBatch = 0 then t % s.blocksPerReg else w.reg / regsPerBatch
  let r := if regsPerBatch = 0 then w.reg else w.reg % regsPerBatch
  (batch, r / 4 * (4 * s.multirows) + t / s.blocksPerReg % s.multirows * 4 + r % 4,
    w.lane % s.m)

/-- The dense MFMA output layout of a shape is a bijection onto its `outRegs` Wave64 VGPRs. -/
def MfmaShape.OutputBijection (s : MfmaShape) : Prop :=
  Bijection s.outRegs 64 s.InRange (mfmaOutputAt s) (mfmaOutputCoord s)

/-! The output layouts of the signed-byte MFMA shapes (the layout does not depend on `k`; each
lemma is checked for `k = 0` by `decide +kernel` over all words and elements). -/

theorem mfmaOutput_bijection_32_2 (k : Nat) : MfmaShape.OutputBijection ⟨32, k, 2⟩ :=
  (Bijection.ofTriples (by decide +kernel) (by decide +kernel) :
    MfmaShape.OutputBijection ⟨32, 0, 2⟩)
theorem mfmaOutput_bijection_16_4 (k : Nat) : MfmaShape.OutputBijection ⟨16, k, 4⟩ :=
  (Bijection.ofTriples (by decide +kernel) (by decide +kernel) :
    MfmaShape.OutputBijection ⟨16, 0, 4⟩)
theorem mfmaOutput_bijection_4_16 (k : Nat) : MfmaShape.OutputBijection ⟨4, k, 16⟩ :=
  (Bijection.ofTriples (by decide +kernel) (by decide +kernel) :
    MfmaShape.OutputBijection ⟨4, 0, 16⟩)
theorem mfmaOutput_bijection_32_1 (k : Nat) : MfmaShape.OutputBijection ⟨32, k, 1⟩ :=
  (Bijection.ofTriples (by decide +kernel) (by decide +kernel) :
    MfmaShape.OutputBijection ⟨32, 0, 1⟩)
theorem mfmaOutput_bijection_16_1 (k : Nat) : MfmaShape.OutputBijection ⟨16, k, 1⟩ :=
  (Bijection.ofTriples (by decide +kernel) (by decide +kernel) :
    MfmaShape.OutputBijection ⟨16, 0, 1⟩)

/-- The source lane of element (`index`, `k`, `batch`) of a dense A or B operand before lane
controls (`index` is A's row or B's column).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:30 @ e74d2436 -/
def mfmaSourceLane (s : MfmaShape) (index k batch : Nat) : Nat :=
  batch * s.m + k / s.perLane * s.m * s.batch + index

/-- The position of reduction element `k` inside its source lane.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:29 @ e74d2436 -/
def mfmaSourceLocal (s : MfmaShape) (k : Nat) : Nat := k % s.perLane

/-- `mfma_input_index<M, K, Batch, PerWord>`: the flat index of a dense A/B element before lane
controls.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:25-32 @ e74d2436 -/
def mfmaInputIndex (s : MfmaShape) (perWord index k batch : Nat) : Nat :=
  flatIndex 64 perWord (mfmaSourceLane s index k batch) (mfmaSourceLocal s k)

/-- `rj_arith_mfma_a_source_lane`: the A source lane of a Wave64 lane under CBSZ (`2^cbsz` blocks
of `width` lanes per broadcast group) and ABID (the block every lane of the group reads). The
group width is `matrixBlockLanes`, or the full wave split into `2^cbsz` blocks when it is 0;
reserved CBSZ values (above 4) and groups wider than the wave leave the lane unchanged.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_mfma.h:66-86 @ e74d2436 -/
def mfmaASourceLane (lane cbsz abid matrixBlockLanes : Nat) : Nat :=
  if cbsz = 0 ∨ cbsz > 4 then lane
  else
    let blocks := 2 ^ cbsz
    let width := if matrixBlockLanes = 0 then 64 / blocks else matrixBlockLanes
    if width > 64 / blocks then lane
    else
      let groupSize := width * blocks
      lane / groupSize * groupSize + abid % blocks * width + lane % width

/-- `mfma_a_lane`: `mfmaASourceLane` with CBSZ = `controls[2:0]`, ABID = `controls[6:3]`.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:34-38 @ e74d2436 -/
def mfmaALane (lane : Nat) (controls : BitVec 64) (matrixBlockLanes : Nat) : Nat :=
  mfmaASourceLane lane (controls.toNat % 8) (controls.toNat >>> mfmaAbidShift % 16) matrixBlockLanes

/-- `mfma_b_lane`: the eight BLGP B lane permutations (`controls[9:7]`), inside Wave64: 0 keeps
the lane, 1 and 2 broadcast the low or high half wave, 3 rotates by 16 lanes, 4..7 broadcast one
16-lane quarter.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:40-53 @ e74d2436 -/
def mfmaBLane (lane : Nat) (controls : BitVec 64) : Nat :=
  let blgp := controls.toNat >>> mfmaBlgpShift % 8
  if blgp = 0 then lane
  else if blgp ≤ 2 then lane % 32 + (blgp - 1) * 32
  else if blgp = 3 then (lane + 16) % 64
  else lane % 16 + (blgp - 4) * 16

/-- `mfma_permute_input<PerWord, ABlockLanes>`: move a flat A (`a`) or B element index to the lane
its lane controls select, keeping its position inside the word (`index + PerWord * (mapped -
lane)`; `index ≥ PerWord * lane`, so the `Nat` form below is exact).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/layout.h:55-61 @ e74d2436 -/
def mfmaPermuteInput (perWord aBlockLanes index : Nat) (controls : BitVec 64) (a : Bool) : Nat :=
  let lane := index / perWord % 64
  let mapped := if a then mfmaALane lane controls aBlockLanes else mfmaBLane lane controls
  index - perWord * lane + perWord * mapped

/-! ## CDNA sparse SMFMAC (Wave64) -/

/-- `SmfmacLayout`: the four inherited compressed-A layouts (CDNA3/CDNA4, 16-bit or 8-bit
elements).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_layout.h:10 @ e74d2436 -/
inductive SmfmacLayout where
  | cdna3F16
  | cdna4F16
  | cdna3Fp8
  | cdna4Fp8
  deriving DecidableEq, Repr

/-- `SmfmacSparseLoc`: the lane of a compressed A element and its 2:4 selector, the selector's
nibble in the index word, and the element's position in the lane.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_layout.h:12-16 @ e74d2436 -/
structure SparseLoc where
  lane : Nat
  nibble : Nat
  element : Nat
  deriving DecidableEq, Repr

/-- `smfmac_sparse_loc<Layout, M, K>(row, q, s)`: compressed A element `s` (0 or 1) of 4-group `q`
of row `row`. The 8-bit integer forms use `cdna3Fp8` (compact, `M * K < 2048`) and `cdna4Fp8`
(wide, `M` 16 or 32), which `smfmac_byte_location` repeats verbatim.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_layout.h:23-47 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:14-28 @ e74d2436 -/
def smfmacSparseLoc (layout : SmfmacLayout) (m k row q s : Nat) : SparseLoc :=
  match layout with
  | .cdna3F16 | .cdna4F16 =>
    let groupsPerLane := if layout = .cdna3F16 then 2 else 4
    ⟨q / groupsPerLane * m + row, q % groupsPerLane, (2 * q + s) % (2 * groupsPerLane)⟩
  | .cdna3Fp8 =>
    let halfGroups := k / 8
    ⟨q % halfGroups / 2 * m + row, 2 * (q / halfGroups) + q % 2,
      4 * (q / halfGroups) + (2 * q + s) % 4⟩
  | .cdna4Fp8 =>
    if m = 16 then
      ⟨(2 * (q / 16) + q / 4 % 2) * m + row, 2 * (q / 8 % 2) + 4 * (q % 4 / 2) + q % 2,
        4 * (2 * (q / 2 % 2) + q / 8 % 2) + (2 * q + s) % 4⟩
    else
      ⟨q / 8 * m + row, q % 2 + 2 * (q / 4 % 2) + 4 * (q / 2 % 2),
        4 * (2 * (q / 2 % 2) + q / 4 % 2) + (2 * q + s) % 4⟩

/-- `smfmac_dense_loc<Layout, N>(k, col)`: the (lane, element) of dense B element (`k`, `col`).
The 8-bit integer forms use the CDNA4 rule (`sparse_matrix_b_index<M, false>`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_layout.h:49-63 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:37-39 @ e74d2436 -/
def smfmacDenseLoc (layout : SmfmacLayout) (n k col : Nat) : Nat × Nat :=
  if layout = .cdna3F16 then
    if n = 16 then (k / 8 * 16 + col, k % 8)
    else (16 * (col / 16 + 2 * (k / 8)) + col % 16, k % 8)
  else if n = 16 then (16 * (k % 32 / 8) + col, 8 * (k / 32) + k % 8)
  else (32 * (k % 16 / 8) + col, 8 * (k / 16) + k % 8)

/-- The metadata bit offset selected by ABID when CBSZ[1:0] = 0: a set of `setBits` bits
(`M * K / 64`: 8 for compact F16/BF16, 16 for wide F16/BF16 and compact 8-bit forms, 32 for wide
8-bit forms, which ignore ABID) chosen by the low `log2 (32 / setBits)` ABID bits; the first set
otherwise. The integer kernels' `(M * K < 2048 && (controls & 3) == 0) ? 16 * (ABID & 1) : 0`
is this rule (`smfmacIndexShift_integer`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/smfmac_float.cpp:55-58 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:87,154 @ e74d2436 -/
def smfmacIndexShift (setBits : Nat) (controls : BitVec 64) : Nat :=
  if controls.toNat % 4 = 0 then
    setBits * (controls.toNat >>> mfmaAbidShift &&& (32 / setBits - 1))
  else 0

/-- The integer SMFMAC metadata shift (`M * K` is 1024 for the compact and 2048 for the wide
signed-byte forms).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:87,154 @ e74d2436 -/
def smfmacIntegerIndexShift (m k : Nat) (controls : BitVec 64) : Nat :=
  if m * k < 2048 ∧ controls.toNat % 4 = 0 then 16 * (controls.toNat >>> mfmaAbidShift % 2)
  else 0

theorem smfmacIndexShift_integer (controls : BitVec 64) :
    (smfmacIntegerIndexShift 16 64 controls = smfmacIndexShift (16 * 64 / 64) controls) ∧
    (smfmacIntegerIndexShift 32 32 controls = smfmacIndexShift (32 * 32 / 64) controls) ∧
    (smfmacIntegerIndexShift 16 128 controls = smfmacIndexShift (16 * 128 / 64) controls) ∧
    (smfmacIntegerIndexShift 32 64 controls = smfmacIndexShift (32 * 64 / 64) controls) := by
  simp only [smfmacIntegerIndexShift, smfmacIndexShift]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> by_cases h : controls.toNat % 4 = 0 <;> simp [h, Nat.and_one_is_mod]

/-! ## gfx1250 WMMA and SWMMAC (Wave32) -/

/-- `swmmac1250_input_index<Bits, Block>(index, k)`: the flat index of input element `k` of row
(A) or column (B) `index` in an eight-VGPR or wider gfx1250 operand with `perWord` elements per
word. Consecutive blocks of `block` reduction elements alternate between lanes `index` and
`index + 16`. Dense 8-bit WMMA uses `block = 16` (`matrix_i8_index<…, true>`), dense 16-bit WMMA
`block = 8` (`gfx1250_half_index`), sparse B `block = K / 4` and sparse compressed A `K / 8`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:12-17 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:42-46 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:14-18 @ e74d2436 -/
def gfx1250Input (perWord block index k : Nat) : Nat :=
  flatIndex 32 perWord (index + 16 * (k / block % 2)) (k / (2 * block) * block + k % block)

/-- The 32-bit C/D word of output element (`row`, `col`) of a gfx1250 16×16 tile: VGPR
`row % 8`, lanes 0..15 for rows 0..7 and 16..31 for rows 8..15 (`matrix_i8_output<…, true>`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/integer.h:55-62 @ e74d2436 -/
def gfx1250Output (row col : Nat) : Word := ⟨row % 8, col + 16 * (row / 8)⟩

/-- `gfx1250Output` on (row, column) pairs. -/
def gfx1250OutputAt (x : Nat × Nat) : Word := gfx1250Output x.1 x.2

/-- The inverse of `gfx1250Output` (Lean-only, `gfx1250Output_bijection`). -/
def gfx1250OutputCoord (w : Word) : Nat × Nat := (w.reg + 8 * (w.lane / 16), w.lane % 16)

/-- In-range coordinates of a 16×16 tile. -/
def Tile16 (x : Nat × Nat) : Prop := x.1 < 16 ∧ x.2 < 16

theorem gfx1250Output_bijection : Bijection 8 32 Tile16 gfx1250OutputAt gfx1250OutputCoord :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

/-- The packed 16-bit C/D field of output element (`row`, `col`): rows `2r` and `2r + 1` share a
word, the even row in the low half.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:33-40 @ e74d2436 -/
def gfx1250PackedOutput (row col : Nat) : Field := ⟨row % 8 / 2, col + 16 * (row / 8), 16 * (row % 2)⟩

/-- The dense B row selected by the 2:4 metadata for compressed position `t` of row `row` of a
gfx1250 SWMMAC, with `entries` (`K / 4`) two-bit selectors per lane group: lane
`row + 16 * (t / entries)`, selector `t % entries` at bit `2 * (t % 16)` of index VGPR
`t % entries / 16`. The 8-bit integer kernel reads the two selectors of a pair as one nibble.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_sparse_float.h:59-63 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/sparse_integer.h:148-151 @ e74d2436 -/
def gfx1250SparseSelected {r : Nat} (index : Vector (Vgpr 32) r) (entries row t : Nat) : Nat :=
  let lane := row + 16 * (t / entries)
  let slot := t % entries
  4 * (t / 2) + (word index ⟨slot / 16, lane⟩ >>> (2 * (slot % 16))).toNat % 4

/-- The packed 16-bit C/D word of row pair `g` (rows `2g`, `2g + 1`) and column `col`: VGPR `g % 4`,
lanes 16..31 for pairs 4..7 (`gfx1250PackedOutputPair_field`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:68-92 @ e74d2436 -/
def gfx1250PackedOutputPair (g col : Nat) : Word := ⟨g % 4, col + 16 * (g / 4)⟩

/-- `gfx1250PackedOutputPair` on (row pair, column) pairs. -/
def gfx1250PackedOutputPairAt (x : Nat × Nat) : Word := gfx1250PackedOutputPair x.1 x.2

/-- The inverse of `gfx1250PackedOutputPair` (Lean-only): upstream's packed store loop computes
the even row `2 * reg + 8 * (lane / 16)` and column `lane % 16` of each word.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_half.h:68-70 @ e74d2436 -/
def gfx1250PackedOutputPairCoord (w : Word) : Nat × Nat := (w.reg + 4 * (w.lane / 16), w.lane % 16)

theorem gfx1250PackedOutputPair_bijection :
    Bijection 4 32 (fun x => x.1 < 8 ∧ x.2 < 16) gfx1250PackedOutputPairAt
      gfx1250PackedOutputPairCoord :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

/-- Row `2g + h` of a packed output lives in the word of pair `g`, half `h`. -/
theorem gfx1250PackedOutputPair_field (g h col : Nat) (hh : h < 2) :
    gfx1250PackedOutput (2 * g + h) col =
      ⟨(gfx1250PackedOutputPair g col).reg, (gfx1250PackedOutputPair g col).lane, 16 * h⟩ := by
  simp only [gfx1250PackedOutput, gfx1250PackedOutputPair, Field.mk.injEq]
  omega

/-- The C/D word of output element (`row`, `col`) of a gfx1250 mixed-format WMMA with `M` 16 or
32 rows: rows 16..31 of the 32-row FP4 forms continue in VGPRs 8..15 (`8 * (row / 16) + row % 8`,
lane `col + 16 * (row % 16 / 8)`); for 16 rows it is `gfx1250Output`
(`gfx1250MixedOutput_eq_gfx1250Output`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:68,106 @ e74d2436 -/
def gfx1250MixedOutput (row col : Nat) : Word := ⟨8 * (row / 16) + row % 8, col + 16 * (row % 16 / 8)⟩

/-- `gfx1250MixedOutput` on (row, column) pairs. -/
def gfx1250MixedOutputAt (x : Nat × Nat) : Word := gfx1250MixedOutput x.1 x.2

/-- The inverse of `gfx1250MixedOutput` (Lean-only, `gfx1250MixedOutput_bijection`). -/
def gfx1250MixedOutputCoord (w : Word) : Nat × Nat :=
  (16 * (w.reg / 8) + w.reg % 8 + 8 * (w.lane / 16), w.lane % 16)

theorem gfx1250MixedOutput_bijection :
    Bijection 16 32 (fun x => x.1 < 32 ∧ x.2 < 16) gfx1250MixedOutputAt gfx1250MixedOutputCoord :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

theorem gfx1250MixedOutput_eq_gfx1250Output (row col : Nat) (h : row < 16) :
    gfx1250MixedOutput row col = gfx1250Output row col := by
  simp only [gfx1250MixedOutput, gfx1250Output, Word.mk.injEq]
  omega

/-- The FP32 A/B word of element `k` (in [0, 4)) of row (A) or column (B) `index` of
`V_WMMA_F32_16X16X4_F32`: two adjacent K elements occupy two VGPRs, the next pair the upper half
wave.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_f32.h:25-30 @ e74d2436 -/
def gfx1250F32Input (index k : Nat) : Word := ⟨k % 2, index + 16 * (k / 2)⟩

/-- The low word of FP64 A/B element `k` (in [0, 4)) of row (A) or column (B) `index` of
`V_WMMA_F64_16X16X4_F64`; the high word is in the next VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:97-103 @ e74d2436 -/
def gfx1251F64Input (index k : Nat) : Word := ⟨2 * (k % 2), index + 16 * (k / 2)⟩

/-- The low C/D word of FP64 output element (`row`, `col`) of `V_WMMA_F64_16X16X4_F64`: VGPR pair
`2 * (row % 8)`, lane `col + 16 * (row / 8)`; the high word is in the next VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:79-93 @ e74d2436 -/
def gfx1251F64Output (row col : Nat) : Word := ⟨2 * (row % 8), col + 16 * (row / 8)⟩

/-- The word of half `h` (0 low, 1 high) of FP64 output element (`row`, `col`), on
(row, column, half) triples. -/
def gfx1251F64OutputAt (x : Nat × Nat × Nat) : Word :=
  ⟨(gfx1251F64Output x.1 x.2.1).reg + x.2.2, (gfx1251F64Output x.1 x.2.1).lane⟩

/-- The inverse of `gfx1251F64OutputAt` (Lean-only, `gfx1251F64Output_bijection`). -/
def gfx1251F64OutputCoord (w : Word) : Nat × Nat × Nat :=
  (w.reg / 2 + 8 * (w.lane / 16), w.lane % 16, w.reg % 2)

theorem gfx1251F64Output_bijection :
    Bijection 16 32 (fun x => x.1 < 16 ∧ x.2.1 < 16 ∧ x.2.2 < 2) gfx1251F64OutputAt
      gfx1251F64OutputCoord :=
  Bijection.ofTriples (by decide +kernel) (by decide +kernel)

/-- `matrix_format_bits`: the storage width of a mixed-format selector (0 FP8, 1 BF8: 8 bits;
2 FP6, 3 BF6: 6 bits; 4 FP4: 4 bits).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:11-12 @ e74d2436 -/
def matrixFormatBits (format : Nat) : Nat := if format < 2 then 8 else if format < 4 then 6 else 4

/-- `gfx1250_mixed_input`: the (lane, element) of logical element (`row`, `k`) of a gfx1250
mixed-format A row or B column whose format is `format`, given the other operand's format: 8-bit
elements alternate lane halves every 16 K, 6/4-bit elements every 32 K when the call is scaled or
the other operand is 8-bit, and every 4 K otherwise. Row `row` of the 32-row FP4 A operand is in
the 8-VGPR piece `row / 16` (`gfx1250MixedPiece`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:11-26 @ e74d2436 -/
def gfx1250MixedInput (format otherFormat : Nat) (scaled : Bool) (row k : Nat) : Nat × Nat :=
  if matrixFormatBits format = 8 then (row % 16 + 16 * (k / 16 % 2), k / 32 * 16 + k % 16)
  else if scaled || decide (otherFormat < 2) then (row % 16 + 16 * (k / 32 % 2), k / 64 * 32 + k % 32)
  else (row % 16 + 16 * (k / 4 % 2), k / 8 * 4 + k % 4)

/-- The first VGPR of the 8-VGPR piece of a mixed-format operand that holds row `row`
(`input + (row / 16) * 8`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:24-25 @ e74d2436 -/
def gfx1250MixedPiece (row : Nat) : Nat := row / 16 * 8

/-- `matrix_read_packed` addressing: the `bits`-bit element `element` of lane `lane` in VGPRs
`base`, `base + 1`, …, packed from bit 0 of VGPR `base` up; a 6-bit element may straddle two
VGPRs (`value |= input[bit / 32 + 1][lane] << (32 - bit % 32)`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed_formats.h:31-38 @ e74d2436 -/
def readPacked {n r : Nat} (v : Vector (Vgpr n) r) (base lane element bits : Nat) : Nat :=
  let bit := element * bits
  let lo := (word v ⟨base + bit / 32, lane⟩).toNat >>> (bit % 32)
  let value :=
    if bit % 32 + bits > 32 then
      lo ||| ((word v ⟨base + bit / 32 + 1, lane⟩).toNat <<< (32 - bit % 32)) % 2 ^ 32
    else lo
  value % 2 ^ bits

/-- The scale byte of block `block` for lane `lane` of a gfx1250 scaled WMMA scale operand (four
blocks per VGPR: `input[block / 4][lane] >> (8 * (block % 4))`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/gfx1250_mixed.h:43-45 @ e74d2436 -/
def gfx1250ScaleField (lane block : Nat) : Field := ⟨block / 4, lane, 8 * (block % 4)⟩

/-! ## gfx11/gfx12 WMMA (`src/wmma/layout.h`) -/

/-- `wmma_half_input<Lanes, Rdna3>(k)`: the section (VGPR, first lane) holding K pair `k / 2` of
a packed A/B row or column; gfx11 replicates the inputs in every 16-lane group, so lane 0 suffices.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:18-24 @ e74d2436 -/
def wmmaHalfInput (lanes : Nat) (rdna3 : Bool) (k : Nat) : Word :=
  let registers := 256 / lanes
  if rdna3 then ⟨k / 2, 0⟩ else ⟨k % registers / 2, 16 * (k / registers)⟩

/-- `wmma_half_output<Lanes, Rdna3>(row)`: the section (VGPR, first lane) of output row `row`;
column `col` is at lane `lane + col`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:26-35 @ e74d2436 -/
def wmmaHalfOutput (lanes : Nat) (rdna3 : Bool) (row : Nat) : Word :=
  let groups := lanes / 16
  if rdna3 then ⟨row / groups, 16 * (row % groups)⟩
  else ⟨row % (256 / lanes), 16 * (row / 8) + (if lanes = 64 then 32 * (row / 4 % 2) else 0)⟩

/-- `wmma_gfx12_w32_k(step)`: gfx12 Wave32's physical K of accumulation step `step` in [0, 16)
(DOT4 blocks visit K = 0, 8, 4, 12).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:37-41 @ e74d2436 -/
def wmmaGfx12W32K (step : Nat) : Nat :=
  step &&& 3 ||| (step &&& 4) <<< 1 ||| (step &&& 8) >>> 1

/-- `wmma_gfx12_packed_local(k)`: the element of a gfx12 packed 4/8-bit K coordinate in its lane.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:43-44 @ e74d2436 -/
def wmmaGfx12PackedLocal (k : Nat) : Nat := k % 8 + 8 * (k / 16)

/-- `wmma_gfx12_integer_stage_k(stage, local)`: product `local` of CLAMP stage `stage`, as a dense
K or a sparse compressed position (stage 0: 0..7, 16..23, …; stage 1: 8..15, 24..31, …).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/layout.h:46-49 @ e74d2436 -/
def wmmaGfx12IntegerStageK (stage elem : Nat) : Nat := 16 * (elem / 8) + 8 * stage + elem % 8

/-! ## gfx12 SWMMAC (`src/wmma/sparse_layout.h`) -/

/-- `SwmmacIndex<Bits, K, WaveSize>::bank_bits`: metadata bits per index set (two bits per
compressed A element of a lane): 8 for Wave64 8/16-bit forms (four sets), 32 for Wave32 K = 64
(the whole word), else 16.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:14-21 @ e74d2436 -/
def SwmmacIndex.bankBits (bits k waveSize : Nat) : Nat :=
  if waveSize = 64 ∧ bits ≠ 4 then 8 else if waveSize = 32 ∧ k = 64 then 32 else 16

/-- `SwmmacIndex::mask`: the accepted INDEX_KEY bits (none when one set fills the word, KEY_2
only with four sets).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:22-23 @ e74d2436 -/
def SwmmacIndex.mask (bits k waveSize : Nat) : BitVec 64 :=
  let bankBits := SwmmacIndex.bankBits bits k waveSize
  (if bankBits < 32 then swmmacIndexKey1 else 0) ||| (if bankBits = 8 then swmmacIndexKey2 else 0)

/-- `SwmmacIndex::shift`: the bit offset of the index set that INDEX_KEY selects.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:25-30 @ e74d2436 -/
def SwmmacIndex.shift (bits k waveSize : Nat) (inst : BitVec 64) : Nat :=
  let selector := (if inst &&& swmmacIndexKey1 != 0 then 1 else 0) +
    (if inst &&& swmmacIndexKey2 != 0 then 2 else 0)
  selector * SwmmacIndex.bankBits bits k waveSize

/-- `swmmac_a_field<Bits, WaveSize>(row, ck)`: compressed A element `ck` in [0, 16) of row `row`
(8- or 16-bit elements).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:41-51 @ e74d2436 -/
def swmmacAField (bits waveSize row ck : Nat) : Field :=
  if bits = 16 then
    ⟨if waveSize = 64 then ck % 4 / 2 else 2 * (ck / 8) + ck / 2 % 2,
      row + 16 * (if waveSize = 64 then ck / 4 else ck / 4 % 2), 16 * (ck % 2)⟩
  else
    ⟨ck % (if waveSize = 64 then 4 else 8) / 4,
      row + 16 * (ck / 8) + (if waveSize = 64 then 32 * (ck / 4 % 2) else 0), 8 * (ck % 4)⟩

/-- `swmmac_index_slot<Bits, WaveSize>(ck)`: the two-bit selector slot of compressed element `ck`
in its metadata bank.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:53-56 @ e74d2436 -/
def swmmacIndexSlot (bits waveSize ck : Nat) : Nat :=
  if waveSize = 64 then ck % 4 else if bits = 16 then ck % 4 + 4 * (ck / 8) else ck % 8

/-- `swmmac_selected_k<Bits, WaveSize>(index, row, ck, key)`: the dense B coordinate that
compressed element `ck` of row `row` selects: `4 * (ck / 2)` plus its two-bit selector, read from
the index word of the element's lane at bit `key + 2 * slot`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:58-65 @ e74d2436 -/
def swmmacSelectedK {n r : Nat} (bits waveSize : Nat) (index : Vector (Vgpr n) r)
    (row ck key : Nat) : Nat :=
  let field := swmmacAField bits waveSize row ck
  let slot := swmmacIndexSlot bits waveSize ck
  4 * (ck / 2) + (word index ⟨0, field.lane⟩ >>> (key + 2 * slot)).toNat % 4

/-- `swmmac_b_field<Bits, WaveSize>(col, k)`: dense B element (`k` in [0, 32), `col`), 8- or 16-bit.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:67-77 @ e74d2436 -/
def swmmacBField (bits waveSize col k : Nat) : Field :=
  if bits = 16 then
    let lane := col + 16 * (if waveSize = 64 then k / 8 else k / 8 % 2)
    let slot := if waveSize = 64 then k % 8 else 8 * (k / 16) + k % 8
    ⟨slot / 2, lane, 16 * (slot % 2)⟩
  else
    let lane := col + 16 * (k / 16) + (if waveSize = 64 then 32 * (k / 8 % 2) else 0)
    ⟨k % (if waveSize = 64 then 8 else 16) / 4, lane, 8 * (k % 4)⟩

/-- `swmmac4_position<K, WaveSize>(ck)`: Wave64 K = 64 orders the two compressed halves by
accumulation stage; otherwise the identity.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:85-88 @ e74d2436 -/
def swmmac4Position (k waveSize ck : Nat) : Nat :=
  if waveSize = 64 ∧ k = 64 then 16 * (ck / 8 % 2) + 8 * (ck / 16) + ck % 8 else ck

/-- `swmmac4_index_slot<K, WaveSize>(ck)`: the selector slot of a 4-bit compressed element.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:90-92 @ e74d2436 -/
def swmmac4IndexSlot (k waveSize ck : Nat) : Nat :=
  if waveSize = 64 then swmmac4Position k waveSize ck % 8 else 8 * (ck / 16) + ck % 8

/-- `swmmac4_a_field<K, WaveSize>(row, ck)`: compressed 4-bit A element `ck` of row `row`.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:94-102 @ e74d2436 -/
def swmmac4AField (k waveSize row ck : Nat) : Field :=
  let block := swmmac4Position k waveSize ck / 8
  let lane := row + 16 * (if waveSize = 32 then ck / 8 % 2
    else if k = 32 then block else 2 * (block % 2) + block / 2)
  let elem := swmmac4IndexSlot k waveSize ck
  ⟨elem / 8, lane, 4 * (elem % 8)⟩

/-- `swmmac4_b_field<K, WaveSize>(col, k)`: dense 4-bit B element (`k`, `col`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/sparse_layout.h:104-109 @ e74d2436 -/
def swmmac4BField (kSize waveSize col k : Nat) : Field :=
  let block := k / (kSize / 4)
  let lane := col + (if waveSize = 32 then 16 * (k / 16 % 2) else 32 * (block % 2) + 16 * (block / 2))
  let elem := if waveSize = 32 then 16 * (k / 32) + k % 16 else k % (kSize / 4)
  ⟨elem / 8, lane, 4 * (elem % 8)⟩

/-- The D word of output element (`row`, `col`) of a gfx12 integer SWMMAC: upstream stores row
`row` in 32-lane section `row % 8` at lane `col + 16 * (row / 8)`, and Wave64 section `s` is
VGPR `s % 4`, lanes from `32 * (s / 4)` (`dest[reg] = d[reg % 4] + 32 * (reg / 4)`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_integer.cpp:28-32,62 @ e74d2436 -/
def swmmacDest (waveSize row col : Nat) : Word :=
  let sec := row % 8
  let lane := col + 16 * (row / 8)
  if waveSize = 64 then ⟨sec % 4, lane + 32 * (sec / 4)⟩ else ⟨sec, lane⟩

/-- `swmmacDest` on (row, column) pairs. -/
def swmmacDestAt (waveSize : Nat) (x : Nat × Nat) : Word := swmmacDest waveSize x.1 x.2

/-- The inverse of `swmmacDest` (Lean-only, `swmmacDest_bijection_32`/`_64`). -/
def swmmacDestCoord (waveSize : Nat) (w : Word) : Nat × Nat :=
  if waveSize = 64 then (w.reg + 4 * (w.lane / 32 % 2) + 8 * (w.lane % 32 / 16), w.lane % 16)
  else (w.reg + 8 * (w.lane / 16), w.lane % 16)

/-- The SWMMAC destination is the gfx12 32-bit WMMA output layout. -/
theorem swmmacDest_eq_wmmaHalfOutput (waveSize row col : Nat) (hw : waveSize = 32 ∨ waveSize = 64) :
    swmmacDest waveSize row col =
      ⟨(wmmaHalfOutput waveSize false row).reg, (wmmaHalfOutput waveSize false row).lane + col⟩ := by
  rcases hw with rfl | rfl <;>
  · simp [swmmacDest, wmmaHalfOutput]
    omega

theorem swmmacDest_bijection_32 :
    Bijection 8 32 Tile16 (swmmacDestAt 32) (swmmacDestCoord 32) :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

theorem swmmacDest_bijection_64 :
    Bijection 4 64 Tile16 (swmmacDestAt 64) (swmmacDestCoord 64) :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

/-! ## CDNA floating-point MFMA (Wave64)

The layouts of the FP MFMA forms that the signed-byte forms do not use: the gfx950 FP32 A lane
rule, the FP64 register-pair output, and the mixed-format FP8/FP6/FP4 inputs. -/

/-- `a_lane_f32_gfx950(lane, M, cbsz, abid)`: the A source lane of the gfx950 FP32 MFMA. CBSZ in
1..4 broadcasts block `ABID % 2^CBSZ` of each group of `2^CBSZ` `M`-lane blocks (upstream's
`(block & ~(group - 1)) | (abid & (group - 1))`, written with `/` and `%` on the power of two
`group`); a group wider than the wave's `64 / M` blocks reads `lane % 16`; other CBSZ values keep
the lane. Where the group fits it is `mfmaASourceLane` with `M`-lane blocks
(`gfx950F32ALane_eq_mfmaASourceLane`).
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f32.cpp:242-254 @ e74d2436 -/
def gfx950F32ALane (m lane cbsz abid : Nat) : Nat :=
  if cbsz = 0 ∨ cbsz > 4 then lane
  else
    let group := 2 ^ cbsz
    if group > 64 / m then lane % 16
    else (lane / m / group * group + abid % group) * m + lane % m

/-- For the FP32 row counts 4, 16 and 32, every lane, CBSZ in 1..4 with `2^CBSZ ≤ 64 / M` and
every ABID, the gfx950 rule is the shared broadcast rule with `M`-lane blocks. -/
theorem gfx950F32ALane_eq_mfmaASourceLane :
    ∀ m ∈ [4, 16, 32], ∀ lane < 64, ∀ cbsz < 5, ∀ abid < 16, 1 ≤ cbsz → 2 ^ cbsz ≤ 64 / m →
      gfx950F32ALane m lane cbsz abid = mfmaASourceLane lane cbsz abid m := by
  decide +kernel

/-- The low C/D word of FP64 output element (`row`, `col`) of batch `batch` of a Wave64 FP64 MFMA
(`M` 16 with one batch, or `M` 4 with four): VGPR pair `2 * (batch * (M * M / 64) + row / (64 /
M))`, lane `batch % batchGroups * M + row % (64 / M) * batchGroups * M + col`, where
`batchGroups = (64 + M * M - 1) / (M * M)`; the high word is in the next VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/common/dense_f64.h:79-93 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mfma_f64.cpp:155-157,180-182 @ e74d2436 -/
def mfmaF64Output (m batch row col : Nat) : Word :=
  let batchGroups := (64 + m * m - 1) / (m * m)
  ⟨2 * (batch * (m * m / 64) + row / (64 / m)),
   batch % batchGroups * m + row % (64 / m) * batchGroups * m + col⟩

/-- `mfmaF64Output` as a register-pair word (VGPR pair index, lane) on (batch, row, column)
triples. -/
def mfmaF64PairAt (m : Nat) (x : Nat × Nat × Nat) : Word :=
  ⟨(mfmaF64Output m x.1 x.2.1 x.2.2).reg / 2, (mfmaF64Output m x.1 x.2.1 x.2.2).lane⟩

/-- The inverse of `mfmaF64PairAt` (Lean-only, `mfmaF64Pair_bijection_16_1`,
`mfmaF64Pair_bijection_4_4`): the (batch, row, column) stored in VGPR pair `w.reg`, lane
`w.lane`. -/
def mfmaF64PairCoord (m : Nat) (w : Word) : Nat × Nat × Nat :=
  let batchGroups := (64 + m * m - 1) / (m * m)
  let pairsPerBatch := m * m / 64
  let t := w.lane / m
  let batch := if pairsPerBatch = 0 then t % batchGroups else w.reg / pairsPerBatch
  let r := if pairsPerBatch = 0 then w.reg else w.reg % pairsPerBatch
  (batch, r * (64 / m) + t / batchGroups % (64 / m), w.lane % m)

/-- `V_MFMA_F64_16X16X4_F64`: one 16×16 FP64 block in four VGPR pairs. -/
theorem mfmaF64Pair_bijection_16_1 :
    Bijection 4 64 (fun x => x.1 < 1 ∧ x.2.1 < 16 ∧ x.2.2 < 16) (mfmaF64PairAt 16)
      (mfmaF64PairCoord 16) :=
  Bijection.ofTriples (by decide +kernel) (by decide +kernel)

/-- `V_MFMA_F64_4X4X4_4B_F64`: four 4×4 FP64 blocks in one VGPR pair. -/
theorem mfmaF64Pair_bijection_4_4 :
    Bijection 1 64 (fun x => x.1 < 4 ∧ x.2.1 < 4 ∧ x.2.2 < 4) (mfmaF64PairAt 4)
      (mfmaF64PairCoord 4) :=
  Bijection.ofTriples (by decide +kernel) (by decide +kernel)

/-- `mfma_decode_mixed<M, K>` addressing: the (lane, element) of logical element (`row`, `k`) of a
gfx950 mixed-format A row or B column of format `format`, for `M` rows and reduction depth `K`
(`64 / M` lanes per row, `K / (64 / M)` elements per lane): 8-bit elements with more than 16 per
lane are chunked by 16 across the row's lanes, other elements are contiguous in one lane. The
element is read with `readPacked` from VGPR 0.
Upstream: emulation/rocjitsu/lib/arith/src/mfma/mixed.h:17-34 @ e74d2436 -/
def mfmaMixedInput (m kSize format row k : Nat) : Nat × Nat :=
  let lanesPerRow := 64 / m
  let perLane := kSize / lanesPerRow
  if matrixFormatBits format = 8 ∧ perLane > 16 then
    (k / 16 % lanesPerRow * m + row, k / (16 * lanesPerRow) * 16 + k % 16)
  else (k / perLane * m + row, k % perLane)

end RjArith.Matrix
