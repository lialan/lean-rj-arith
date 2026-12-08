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

Aliasing: upstream allows `d` and `a` to be the same VGPR. `swap` and `swapRows` read both words
of a lane (pair) before writing either, so an aliased call gives the functional result restricted
to the shared register. `swapHalf` writes D before A; with D and A the same VGPR the second write
reads the first one's result (`swapHalfAliased`), which exchanges the two halves when HIGH_A and
HIGH_D differ and leaves the word unchanged when they agree (`swapHalfAliased_exchange`,
`swapHalfAliased_same`).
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

end RjArith.Lane
