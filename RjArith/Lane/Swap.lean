-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Lane.Common

/-!
# Swaps (`V_SWAP_B32`, `V_SWAP_B16`, `V_SWAPREL_B32`, `V_PERMLANE16/32_SWAP_B32`)

Exchanges between two read/write VGPRs (`src/register/swap.cpp`). Both operands are outputs whose
old values are inputs; the kernels return the new `(d, a)` pair computed from the old pair, which
is upstream's contract ("both operands use their original values").

- `swap`: `swap<Lanes>`, active lanes exchange whole words (an involution, `swap_swap`);
- `swapHalf`: `swap_half<Lanes>`, active lanes exchange the HIGH_D half of D and the HIGH_A half
  of A, keeping the other halves;
- `swapRows`: `swap_rows<Lanes, Stride>`, A's lower row of each row pair exchanges with D's upper
  row, each destination with its own EXEC bit (`swapRows16_lane`); `V_PERMLANE32_SWAP` on Wave32
  has no row pair and is a no-op after validation (`swapRows_noPair`);
- `swapRelative`: `swap_relative<Lanes>`, `swap` on the M0-relative registers of two register
  files, or nothing when either index is out of range.

Aliasing: upstream allows `d` and `a` to be the same VGPR (section `SwapAlias`). `swap` then
exchanges each word with itself: both outputs and the shared VGPR keep the old words.
`swapRows` reads both words of a lane pair before writing either, and A writes only lower rows,
D only upper rows, so the shared VGPR holds A's output in the lower rows and D's in the upper rows
(`SwapAlias.swapRowsShared_eq_merge`, `SwapAlias.swapRowsShared_pair`). `swapHalf` writes D before
A; with D and A the same VGPR the second write reads the first one's result (`swapHalfAliased`),
which exchanges the two halves when HIGH_A and HIGH_D differ and leaves the word unchanged when
they agree (`swapHalfAliased_exchange`, `swapHalfAliased_same`; the whole VGPR:
`SwapAlias.swapHalfShared_eq_merge`, `SwapAlias.swapHalfShared_exchange`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:40-58,225-239,315-330 @ e74d2436
-/
namespace RjArith.Lane

/-- `swap<Lanes>`: bits 32..63 of the controls are `INVALID_FLAGS`, every low control bit is
unsupported, an empty EXEC changes nothing, and active lanes exchange the words of D and A.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:16-53 @ e74d2436 -/
def swap {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a : Vgpr n) :
    Except RjError (Vgpr n × Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 then return (d, a)
  return (Vgpr.mapExec exec d fun i => a[i], Vgpr.mapExec exec a fun i => d[i])

/-- `swap_half` on one lane, D and A in separate storage: the new D word (HIGH_D half replaced by
A's HIGH_A half) and the new A word (HIGH_A half replaced by D's old HIGH_D half).
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:101-111 @ e74d2436 -/
def swapHalfWords (mode : BitVec 64) (d a : BitVec 32) : BitVec 32 × BitVec 32 :=
  let sa : BitVec 32 := if mode &&& aluHighA != 0 then 16 else 0
  let sd : BitVec 32 := if mode &&& aluHighD != 0 then 16 else 0
  let oldD := (d >>> sd) &&& 0xffff
  let oldA := (a >>> sa) &&& 0xffff
  ((d &&& ~~~((0xffff : BitVec 32) <<< sd)) ||| (oldA <<< sd),
    (a &&& ~~~((0xffff : BitVec 32) <<< sa)) ||| (oldD <<< sa))

/-- `swap_half` on one lane when D and A are the same VGPR (whole-register aliasing): D is written
first, and the A write starts from that result.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:101-111 @ e74d2436 -/
def swapHalfAliased (mode : BitVec 64) (x : BitVec 32) : BitVec 32 :=
  let sa : BitVec 32 := if mode &&& aluHighA != 0 then 16 else 0
  let oldD := (x >>> (if mode &&& aluHighD != 0 then (16 : BitVec 32) else 0)) &&& 0xffff
  let x1 := (swapHalfWords mode x x).1
  (x1 &&& ~~~((0xffff : BitVec 32) <<< sa)) ||| (oldD <<< sa)

/-- `swap_half<Lanes>`: controls other than HIGH_A and HIGH_D are `INVALID_FLAGS` (checked before
`flags`), an empty EXEC changes nothing, and active lanes exchange the selected halves
(`swapHalfWords`).
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:75-114 @ e74d2436 -/
def swapHalf {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a : Vgpr n) :
    Except RjError (Vgpr n × Vgpr n) := do
  if mode &&& ~~~(aluHighA ||| aluHighD) != 0 then throw .invalidFlags
  validate flags 0
  if exec == 0 then return (d, a)
  return (Vgpr.mapExec exec d fun i => (swapHalfWords mode d[i] a[i]).1,
    Vgpr.mapExec exec a fun i => (swapHalfWords mode d[i] a[i]).2)

/-- `swap_rows<Lanes, Stride>`: validate as `swap` (EXEC 0); nothing happens for an empty EXEC
or a wave without a row pair (`n ≤ stride`); otherwise, for every pair of a lower row (row index
`lane / stride` even) and the upper row above it, a lower-row lane `l` active in EXEC takes A from
D's lane `l + stride`, and an upper-row lane `h` active in EXEC takes D from A's lane
`h - stride`. Inactive source lanes are read too. For the instantiated shapes (`n` a multiple of
`2 * stride`) this is upstream's loop over row pairs.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:116-155 @ e74d2436 -/
def swapRows {n : Nat} (stride : Nat) (flags mode : BitVec 64) (exec : BitVec n) (d a : Vgpr n) :
    Except RjError (Vgpr n × Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 || n ≤ stride then return (d, a)
  let lower (l : Nat) : Bool := l / stride % 2 == 0 && l + stride < n
  let upper (l : Nat) : Bool := l / stride % 2 == 1
  return (Vector.ofFn fun i => if upper i.val && exec.getLsbD i then a.lane (i.val - stride) else d[i],
    Vector.ofFn fun i => if lower i.val && exec.getLsbD i then d.lane (i.val + stride) else a[i])

/-- Operand indices of `V_SWAPREL_B32`: `M0[9:0]` offsets `a_base`, `M0[25:16]` offsets `d_base`
(other bits ignored), with widened (non-wrapping) sums. `none` when either offset exceeds 255 or
either index is outside its allocation; otherwise `(dst, src)`.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:65-69 @ e74d2436 -/
def swapRelIndices (dCount aCount dBase aBase m0 : BitVec 32) : Option (Nat × Nat) :=
  let srcOffset := (m0 &&& 1023).toNat
  let dstOffset := ((m0 >>> 16) &&& 1023).toNat
  let src := aBase.toNat + srcOffset
  let dst := dBase.toNat + dstOffset
  if srcOffset > 255 || dstOffset > 255 || src ≥ aCount.toNat || dst ≥ dCount.toNat then none
  else some (dst, src)

/-- `swap_relative<Lanes>` on register-file views `d` and `a` (VGPR 0 first; upstream's views
hold `d_count` and `a_count` VGPRs, a view may be any prefix holding the accessed registers):
validate as `swap` before forming any index; nothing is written for an empty EXEC or out-of-range
indices (`swapRelIndices`); otherwise `swap` exchanges `d[dst]` and `a[src]` in active lanes.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:55-73 @ e74d2436 -/
def swapRelative {n rd ra : Nat} (flags mode : BitVec 64) (exec : BitVec n)
    (dCount aCount dBase aBase m0 : BitVec 32) (d : Vector (Vgpr n) rd) (a : Vector (Vgpr n) ra) :
    Except RjError (Vector (Vgpr n) rd × Vector (Vgpr n) ra) := do
  noDppValidate flags mode
  match swapRelIndices dCount aCount dBase aBase m0 with
  | some (dst, src) =>
    if exec == 0 then return (d, a)
    let (x, y) ← swap flags mode exec (regAt d dst) (regAt a src)
    return (setReg d dst x, setReg a src y)
  | none => return (d, a)

/-! ## Lemmas -/

/-- With valid controls, `swap` exchanges the words of D and A in the lanes active in EXEC. -/
theorem swap_ok {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a : Vgpr n)
    (hv : noDppValidate flags mode = .ok ()) :
    swap flags mode exec d a =
      .ok (Vgpr.mapExec exec d fun i => a[i], Vgpr.mapExec exec a fun i => d[i]) := by
  simp only [swap, hv, ok_bind]
  by_cases he : exec = 0
  · subst he
    simp only [beq_self_eq_true, ↓reduceIte, Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq, ↓reduceIte]
    rfl

/-- `swap` is an involution: swapping the result again restores the operands. -/
theorem swap_swap {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a d' a' : Vgpr n)
    (h : swap flags mode exec d a = .ok (d', a')) : swap flags mode exec d' a' = .ok (d, a) := by
  obtain ⟨⟨⟩, hv⟩ := ok_of_bind (by unfold swap at h; exact h)
  rw [swap_ok _ _ _ _ _ hv] at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj h)
  rw [swap_ok _ _ _ _ _ hv]
  congr 2 <;> apply Vector.ext <;> intro i hi <;> by_cases hx : exec[i] <;>
    simp [Vgpr.mapExec, hx]

/-- On an active lane `swap` exchanges the words; inactive lanes keep both. -/
theorem swap_lane {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d a d' a' : Vgpr n)
    (h : swap flags mode exec d a = .ok (d', a')) (i : Fin n) :
    (d'[i], a'[i]) = if exec[i.val] then (a[i], d[i]) else (d[i], a[i]) := by
  obtain ⟨⟨⟩, hv⟩ := ok_of_bind (by unfold swap at h; exact h)
  rw [swap_ok _ _ _ _ _ hv] at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj h)
  by_cases hx : exec[i.val] <;> simp [Vgpr.mapExec, hx]

/-- In separate storage, `swap_half` exchanges the selected halves and keeps the others. -/
theorem swapHalfWords_spec (ha hd : Bool) (d a : BitVec 32) :
    let mode := (if ha then aluHighA else 0) ||| (if hd then aluHighD else 0)
    let half (x : BitVec 32) (hi : Bool) : BitVec 32 := (x >>> (if hi then 16 else 0)) &&& 0xffff
    half (swapHalfWords mode d a).1 hd = half a ha ∧ half (swapHalfWords mode d a).2 ha = half d hd ∧
      half (swapHalfWords mode d a).1 (!hd) = half d (!hd) ∧
      half (swapHalfWords mode d a).2 (!ha) = half a (!ha) := by
  cases ha <;> cases hd <;> simp only [swapHalfWords, aluHighA, aluHighD] <;> bv_decide

/-- Aliased `swap_half` with HIGH_A and HIGH_D on different halves exchanges the two halves of
the shared word. -/
theorem swapHalfAliased_exchange (x : BitVec 32) :
    swapHalfAliased aluHighD x = (x <<< 16) ||| (x >>> 16) ∧
      swapHalfAliased aluHighA x = (x <<< 16) ||| (x >>> 16) := by
  simp only [swapHalfAliased, swapHalfWords, aluHighA, aluHighD]
  bv_decide

/-- Aliased `swap_half` with HIGH_A and HIGH_D on the same half leaves the shared word unchanged. -/
theorem swapHalfAliased_same (x : BitVec 32) :
    swapHalfAliased 0 x = x ∧ swapHalfAliased (aluHighA ||| aluHighD) x = x := by
  simp only [swapHalfAliased, swapHalfWords, aluHighA, aluHighD]
  bv_decide

/-- A Wave32 `V_PERMLANE32_SWAP` has no row pair: after validation it changes nothing. -/
theorem swapRows_noPair (flags mode : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32)
    (h : noDppValidate flags mode = .ok ()) : swapRows 32 flags mode exec d a = .ok (d, a) := by
  simp only [swapRows, h, ok_bind, Nat.le_refl, decide_true, Bool.or_true, ↓reduceIte]
  rfl

/-- `V_PERMLANE16_SWAP` on Wave32: lane `i` of A's lower row takes D's lane `i + 16` when lane
`i` is active, lane `i + 16` of D's upper row takes A's lane `i` when lane `i + 16` is active
(each destination with its own EXEC bit, sources read regardless of EXEC), and D's lower row and
A's upper row are kept. -/
theorem swapRows16_lane (flags mode : BitVec 64) (exec : BitVec 32) (d a d' a' : Vgpr 32)
    (h : swapRows 16 flags mode exec d a = .ok (d', a')) (i : Fin 16) :
    a'[i.val] = (if exec.getLsbD i.val then d[i.val + 16] else a[i.val]) ∧
    d'[i.val + 16] = (if exec.getLsbD (i.val + 16) then a[i.val] else d[i.val + 16]) ∧
    a'[i.val + 16] = a[i.val + 16] ∧ d'[i.val] = d[i.val] := by
  obtain ⟨⟨⟩, hv⟩ := ok_of_bind (by unfold swapRows at h; exact h)
  have h0 : i.val / 16 = 0 := by omega
  have h1 : (i.val + 16) / 16 = 1 := by omega
  have h3 : i.val + 16 < 32 := by omega
  have h4 : i.val < 32 := by omega
  by_cases he : exec = 0
  · subst he
    simp only [swapRows, hv, ok_bind, beq_self_eq_true, Bool.true_or, ↓reduceIte, pure_eq_ok] at h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj h)
    simp
  · have hc : (exec == 0 || decide (32 ≤ 16)) = false := by simpa using he
    simp only [swapRows, hv, ok_bind, hc, Bool.false_eq_true, ↓reduceIte, pure_eq_ok] at h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (ok_inj h)
    refine ⟨?_, ?_, ?_, ?_⟩ <;> simp [Vgpr.lane, h0, h1, h3, h4]

/-! ## Aliased calls: D and A the same VGPR

`v_swap_b16 v1.l, v1.h` and `v_permlane16_swap v1, v1` pass one VGPR as both D and A, which
upstream supports (`Supports exchanging two halves of the same VGPR`, `may alias`). The shared
VGPR then ends neither as the separate-storage D output nor as the A output:
`oracle/alias/alias_check.py` found these 5 configurations (`d=a` of `V_SWAP_B16` and
`V_PERMLANE16/32_SWAP`) to differ from that prediction and to equal the composition of the two
writes. `swapHalfShared` and `swapRowsShared` model the call on the one shared VGPR, and
`swapHalfShared_eq_merge` and `swapRowsShared_eq_merge` are the alias rules: the shared VGPR in
terms of the separate-storage outputs `(d', a')` of the same call on `(r, r)` (`mergeHalves`:
A's selected half from `a'`, the rest from `d'`; `mergeRows`: lower rows from `a'`, upper rows
from `d'`). The baseline loops and the x86-64-v3/v4 kernels agree on these results (the vector
`swap_half` kernels test `d == a` and continue from D's result; the vector `swap_rows` kernels
load each pair before storing).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_register.h:40-43,315-318 @ e74d2436
-/
namespace SwapAlias

/-- The bits of a lane word that the A write of `swap_half` replaces: A's selected half
(`HIGH_A`). -/
def halfMaskA (mode : BitVec 64) : BitVec 32 :=
  if mode &&& aluHighA != 0 then 0xffff0000 else 0x0000ffff

/-- The shared VGPR of an aliased `swap_half` from the separate-storage outputs `d'` and `a'`:
A's selected half from `a'`, the rest of each word from `d'`. -/
def mergeHalves {n : Nat} (mode : BitVec 64) (d' a' : Vgpr n) : Vgpr n :=
  Vector.ofFn fun i => (d'[i] &&& ~~~(halfMaskA mode)) ||| (a'[i] &&& halfMaskA mode)

/-- The shared VGPR of an aliased `swap_rows` from the separate-storage outputs `d'` and `a'`:
lanes of the lower row of each row pair (row index `lane / stride` even) from `a'`, the other
lanes from `d'`. -/
def mergeRows {n : Nat} (stride : Nat) (d' a' : Vgpr n) : Vgpr n :=
  Vector.ofFn fun i => if i.val / stride % 2 = 0 then a'[i] else d'[i]

/-- `swap_half<Lanes>` with D and A the same VGPR `r`: the validation of `swapHalf`; an empty
EXEC changes nothing; in each active lane upstream reads both halves of the word, writes D's
half, then writes A's half into the word holding D's write (`swapHalfAliased`); inactive lanes
keep `r`. On an error `r` is unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:75-114 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/register/x86_64/move_x86_64_v3.cpp:70-94 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/register/x86_64/move_x86_64_v4.cpp:66-88 @ e74d2436 -/
def swapHalfShared {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (r : Vgpr n) :
    Except RjError (Vgpr n) := do
  if mode &&& ~~~(aluHighA ||| aluHighD) != 0 then throw .invalidFlags
  validate flags 0
  if exec == 0 then return r
  return Vgpr.mapExec exec r fun i => swapHalfAliased mode r[i]

/-- `swap_rows<Lanes, Stride>` with D and A the same VGPR `r`: the validation of `swapRows`;
nothing happens for an empty EXEC or a wave without a row pair; each row pair `(low, high =
low + stride)` reads `old_a = r[low]` and `old_d = r[high]` before writing `r[low] := old_d`
(EXEC bit `low`) and `r[high] := old_a` (EXEC bit `high`). The pairs are disjoint, so a
lower-row lane active in EXEC takes the lane `stride` above it, an upper-row lane active in EXEC
the lane `stride` below it, and every other lane keeps `r`. On an error `r` is unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/register/swap.cpp:116-155 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/register/x86_64/permlane_x86_64_v3.cpp:15-31 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/register/x86_64/permlane_x86_64_v4.cpp:15-28 @ e74d2436 -/
def swapRowsShared {n : Nat} (stride : Nat) (flags mode : BitVec 64) (exec : BitVec n)
    (r : Vgpr n) : Except RjError (Vgpr n) := do
  noDppValidate flags mode
  if exec == 0 || n ≤ stride then return r
  let lower (l : Nat) : Bool := l / stride % 2 == 0 && l + stride < n
  let upper (l : Nat) : Bool := l / stride % 2 == 1
  return Vector.ofFn fun i =>
    if upper i.val && exec.getLsbD i then r.lane (i.val - stride)
    else if lower i.val && exec.getLsbD i then r.lane (i.val + stride) else r[i]

/-! ### Alias rules -/

/-- One lane of an aliased `swap_half`: D's write, then A's half replaced again, is the
separate-storage D word with A's selected half taken from the separate-storage A word. -/
theorem swapHalfAliased_merge (mode : BitVec 64) (x : BitVec 32) :
    swapHalfAliased mode x =
      ((swapHalfWords mode x x).1 &&& ~~~(halfMaskA mode)) |||
        ((swapHalfWords mode x x).2 &&& halfMaskA mode) := by
  simp only [swapHalfAliased, swapHalfWords, halfMaskA]
  by_cases ha : (mode &&& aluHighA != 0) = true <;>
    by_cases hd : (mode &&& aluHighD != 0) = true <;>
    simp only [ha, hd, ↓reduceIte, Bool.false_eq_true] <;> bv_decide

/-- **Alias rule of `V_SWAP_B16`.** With D and A the same VGPR `r`, the call fails exactly when
the separate-storage call on `(r, r)` fails (with the same error), and otherwise leaves in `r`
the separate-storage outputs `(d', a')` merged by `mergeHalves`: in every lane A's selected
half (HIGH_A) of `a'` and the rest of `d'` (inactive lanes: `r`, where `d'` and `a'` agree). -/
theorem swapHalfShared_eq_merge {n : Nat} (flags mode : BitVec 64) (exec : BitVec n)
    (r : Vgpr n) :
    swapHalfShared flags mode exec r =
      (fun p => mergeHalves mode p.1 p.2) <$> swapHalf flags mode exec r r := by
  have keep : ∀ x : BitVec 32, (x &&& ~~~(halfMaskA mode)) ||| (x &&& halfMaskA mode) = x := by
    intro x
    generalize halfMaskA mode = m
    bv_decide
  unfold swapHalfShared swapHalf
  by_cases hm : (mode &&& ~~~(aluHighA ||| aluHighD) != 0) = true
  · simp only [hm, ↓reduceIte]
    rfl
  · simp only [hm, Bool.false_eq_true, ↓reduceIte]
    cases validate flags 0 with
    | error e => rfl
    | ok u =>
      by_cases he : exec = 0
      · subst he
        show Except.ok r = Except.ok (mergeHalves mode r r)
        congr 1
        apply Vector.ext
        intro i hi
        simp [mergeHalves, keep]
      · have hb : (exec == 0) = false := by simpa using he
        simp only [hb, Bool.false_eq_true, ↓reduceIte]
        show Except.ok _ = Except.ok _
        congr 1
        apply Vector.ext
        intro i hi
        by_cases hx : exec[i]
        · simp [mergeHalves, Vgpr.mapExec, hx, swapHalfAliased_merge]
        · simp [mergeHalves, Vgpr.mapExec, hx, keep]

/-- **Alias rule of `V_PERMLANE16_SWAP` and `V_PERMLANE32_SWAP`.** With D and A the same VGPR
`r`, the call fails exactly when the separate-storage call on `(r, r)` fails (with the same
error), and otherwise leaves in `r` the separate-storage outputs `(d', a')` merged by
`mergeRows`: the lower row of each row pair from `a'` (A's half of the exchange), the upper row
from `d'`. -/
theorem swapRowsShared_eq_merge {n : Nat} (stride : Nat) (flags mode : BitVec 64)
    (exec : BitVec n) (r : Vgpr n) :
    swapRowsShared stride flags mode exec r =
      (fun p => mergeRows stride p.1 p.2) <$> swapRows stride flags mode exec r r := by
  unfold swapRowsShared swapRows
  cases noDppValidate flags mode with
  | error e => rfl
  | ok u =>
    by_cases hc : (exec == 0 || decide (n ≤ stride)) = true
    · simp only [hc, ↓reduceIte]
      show Except.ok r = Except.ok (mergeRows stride r r)
      congr 1
      apply Vector.ext
      intro i hi
      simp [mergeRows]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte]
      show Except.ok _ = Except.ok _
      congr 1
      apply Vector.ext
      intro i hi
      by_cases hl : i / stride % 2 = 0
      · simp [mergeRows, hl]
      · have hu : i / stride % 2 = 1 := by omega
        simp [mergeRows, hu]

/-- The aliased `swap_half` on success: active lanes hold `swapHalfAliased` of their word,
inactive lanes keep it. -/
theorem swapHalfShared_ok {n : Nat} {flags mode : BitVec 64} {exec : BitVec n} {r r' : Vgpr n}
    (h : swapHalfShared flags mode exec r = .ok r') :
    r' = Vgpr.mapExec exec r fun i => swapHalfAliased mode r[i] := by
  unfold swapHalfShared at h
  by_cases hm : (mode &&& ~~~(aluHighA ||| aluHighD) != 0) = true
  · simp only [hm, ↓reduceIte] at h
    obtain ⟨y, hy⟩ := ok_of_bind h
    cases hy
  · simp only [hm, Bool.false_eq_true, ↓reduceIte] at h
    obtain ⟨⟨⟩, hv⟩ := ok_of_bind h
    rw [hv, ok_bind] at h
    by_cases he : exec = 0
    · subst he
      simp only [beq_self_eq_true, ↓reduceIte, pure_eq_ok] at h
      rw [← ok_inj h, Vgpr.mapExec_zero]
    · have hb : (exec == 0) = false := by simpa using he
      simp only [hb, Bool.false_eq_true, ↓reduceIte, pure_eq_ok] at h
      exact (ok_inj h).symm

/-- **`v_swap_b16 v1.l, v1.h`** (HIGH_A and HIGH_D on different halves of one VGPR): every active
lane exchanges the two halves of its word, inactive lanes keep it. -/
theorem swapHalfShared_exchange {n : Nat} {flags mode : BitVec 64} {exec : BitVec n}
    {r r' : Vgpr n} (h : swapHalfShared flags mode exec r = .ok r')
    (hm : mode = aluHighA ∨ mode = aluHighD) (i : Fin n) :
    r'[i] = if exec[i.val] then (r[i] <<< 16) ||| (r[i] >>> 16) else r[i] := by
  rw [swapHalfShared_ok h]
  by_cases hx : exec[i.val]
  · rcases hm with rfl | rfl
    · simp only [Vgpr.mapExec, Fin.getElem_fin, Vector.getElem_ofFn, hx, ↓reduceIte]
      exact (swapHalfAliased_exchange _).2
    · simp only [Vgpr.mapExec, Fin.getElem_fin, Vector.getElem_ofFn, hx, ↓reduceIte]
      exact (swapHalfAliased_exchange _).1
  · simp [Vgpr.mapExec, hx]

/-- HIGH_A and HIGH_D on the same half of one VGPR: the aliased call leaves the VGPR
unchanged. -/
theorem swapHalfShared_same {n : Nat} {flags mode : BitVec 64} {exec : BitVec n}
    {r r' : Vgpr n} (h : swapHalfShared flags mode exec r = .ok r')
    (hm : mode = 0 ∨ mode = aluHighA ||| aluHighD) : r' = r := by
  have keep : ∀ x, swapHalfAliased mode x = x := by
    intro x
    rcases hm with rfl | rfl
    · exact (swapHalfAliased_same x).1
    · exact (swapHalfAliased_same x).2
  rw [swapHalfShared_ok h]
  apply Vector.ext
  intro i hi
  simp [Vgpr.mapExec, keep]

/-- **`v_permlane16_swap v1, v1`, `v_permlane32_swap v1, v1`**: for a lane `l` of a lower row
whose pair lane `l + stride` exists, the aliased call moves lane `l + stride` into lane `l` when
lane `l` is active, and lane `l` into lane `l + stride` when that lane is active (both read
before either write); an inactive lane keeps its word. -/
theorem swapRowsShared_pair {n : Nat} {stride : Nat} {flags mode : BitVec 64} {exec : BitVec n}
    {r r' : Vgpr n} (h : swapRowsShared stride flags mode exec r = .ok r') (l : Nat)
    (hs : 0 < stride) (hl : l / stride % 2 = 0) (hp : l + stride < n) :
    r'.lane l = (if exec.getLsbD l then r.lane (l + stride) else r.lane l) ∧
    r'.lane (l + stride) =
      (if exec.getLsbD (l + stride) then r.lane l else r.lane (l + stride)) := by
  unfold swapRowsShared at h
  obtain ⟨⟨⟩, hv⟩ := ok_of_bind h
  rw [hv, ok_bind] at h
  have hl1 : (l + stride) / stride % 2 = 1 := by
    rw [Nat.add_div_right _ hs]
    omega
  have hlt : l < n := by omega
  by_cases hc : (exec == 0 || decide (n ≤ stride)) = true
  · simp only [hc, ↓reduceIte, pure_eq_ok] at h
    have hz : exec = 0 := by
      simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hc
      rcases hc with hc | hc
      · exact hc
      · omega
    subst hz
    rw [← ok_inj h]
    simp
  · simp only [hc, Bool.false_eq_true, ↓reduceIte, pure_eq_ok] at h
    rw [← ok_inj h]
    simp [Vgpr.lane, hl, hl1, hp, hlt]

end SwapAlias

end RjArith.Lane
