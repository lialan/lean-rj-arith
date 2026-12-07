-- SPDX-License-Identifier: MIT
/-!
# Compiled `BitVec` arithmetic without `2 ^ n`

Lean compiles `BitVec n` to its `Nat` value, and the core definitions of `BitVec.ofNat`, `~~~`,
`-`, `+`, `*`, `<<<`, `setWidth` and `allOnes` compute `2 ^ n` at run time, which allocates a
big number for `n ≥ 32` (about 50 ns per operation). This module gives the compiler equivalent
definitions that read `2 ^ n` from a table for `n ≤ 64`, through `@[csimp]` theorems: each states
that the core function or instance *equals* the faster one, and the compiler substitutes it in
code compiled after this module (executables such as `rjtest`). Nothing changes for the logic:
definitions, `decide`, `bv_decide` and proofs see the core definitions; there is no
`implemented_by`, `extern` or axiom.
-/
namespace RjArith.BitVecRuntime

/-- `2 ^ i` for `i ≤ 64`, computed once. -/
def pow2Table : Array Nat := Array.ofFn (n := 65) fun i => 2 ^ i.val

/-- `2 ^ n`, from the table when `n ≤ 64`. -/
def pow2 (n : Nat) : Nat := if h : n < pow2Table.size then pow2Table[n] else 2 ^ n

theorem pow2_eq (n : Nat) : pow2 n = 2 ^ n := by
  unfold pow2
  split
  · simp [pow2Table]
  · rfl

theorem lt_pow2 (n i : Nat) : i % pow2 n < 2 ^ n := by
  rw [pow2_eq]; exact Nat.mod_lt _ (Nat.two_pow_pos n)

def ofNat (n i : Nat) : BitVec n := BitVec.ofNatLT (i % pow2 n) (lt_pow2 n i)

theorem ofNat_eq (n i : Nat) : ofNat n i = BitVec.ofNat n i := by
  apply BitVec.eq_of_toNat_eq
  simp [ofNat, pow2_eq]

@[csimp] theorem ofNat_csimp : @BitVec.ofNat = @ofNat := by
  funext n i; exact (ofNat_eq n i).symm

def allOnes (n : Nat) : BitVec n :=
  BitVec.ofNatLT (pow2 n - 1) (by rw [pow2_eq]; have := Nat.two_pow_pos n; omega)

@[csimp] theorem allOnes_csimp : @BitVec.allOnes = @allOnes := by
  funext n
  apply BitVec.eq_of_toNat_eq
  simp [allOnes, pow2_eq, BitVec.toNat_allOnes]

def not {n : Nat} (x : BitVec n) : BitVec n :=
  BitVec.ofNatLT (pow2 n - 1 - x.toNat) (by rw [pow2_eq]; have := Nat.two_pow_pos n; omega)

theorem not_eq {n : Nat} (x : BitVec n) : not x = BitVec.not x := by
  apply BitVec.eq_of_toNat_eq
  simp [not, pow2_eq]

@[csimp] theorem not_csimp : @BitVec.not = @not := by
  funext n x; exact (not_eq x).symm

def add {n : Nat} (x y : BitVec n) : BitVec n := ofNat n (x.toNat + y.toNat)

@[csimp] theorem add_csimp : @BitVec.add = @add := by
  funext n x y; simp only [add, ofNat_eq]; rfl

def sub {n : Nat} (x y : BitVec n) : BitVec n := ofNat n ((pow2 n - y.toNat) + x.toNat)

@[csimp] theorem sub_csimp : @BitVec.sub = @sub := by
  funext n x y; simp only [sub, ofNat_eq, pow2_eq]; rfl

def neg {n : Nat} (x : BitVec n) : BitVec n := ofNat n (pow2 n - x.toNat)

@[csimp] theorem neg_csimp : @BitVec.neg = @neg := by
  funext n x; simp only [neg, ofNat_eq, pow2_eq]; rfl

def mul {n : Nat} (x y : BitVec n) : BitVec n := ofNat n (x.toNat * y.toNat)

@[csimp] theorem mul_csimp : @BitVec.mul = @mul := by
  funext n x y; simp only [mul, ofNat_eq]; rfl

def shiftLeft {n : Nat} (x : BitVec n) (s : Nat) : BitVec n := ofNat n (x.toNat <<< s)

@[csimp] theorem shiftLeft_csimp : @BitVec.shiftLeft = @shiftLeft := by
  funext n x s; simp only [shiftLeft, ofNat_eq]; rfl

def setWidth {w : Nat} (v : Nat) (x : BitVec w) : BitVec v := ofNat v x.toNat

@[csimp] theorem setWidth_csimp : @BitVec.setWidth = @setWidth := by
  funext w v x
  apply BitVec.eq_of_toNat_eq
  simp [setWidth, ofNat_eq, BitVec.toNat_setWidth]

def extractLsb' {n : Nat} (start len : Nat) (x : BitVec n) : BitVec len :=
  ofNat len (x.toNat >>> start)

@[csimp] theorem extractLsb'_csimp : @BitVec.extractLsb' = @extractLsb' := by
  funext n start len x; simp only [extractLsb', ofNat_eq]; rfl

/-! The operators elaborate to instances; replace the instances too. -/

@[instance_reducible] def instComplement {w : Nat} : Complement (BitVec w) := ⟨not⟩
@[instance_reducible] def instAdd {n : Nat} : Add (BitVec n) := ⟨add⟩
@[instance_reducible] def instSub {n : Nat} : Sub (BitVec n) := ⟨sub⟩
@[instance_reducible] def instNeg {n : Nat} : Neg (BitVec n) := ⟨neg⟩
@[instance_reducible] def instMul {n : Nat} : Mul (BitVec n) := ⟨mul⟩
@[instance_reducible] def instHShiftLeftNat {w : Nat} : HShiftLeft (BitVec w) Nat (BitVec w) :=
  ⟨shiftLeft⟩
@[instance_reducible] def instHShiftLeft {m n : Nat} : HShiftLeft (BitVec m) (BitVec n) (BitVec m) :=
  ⟨fun x y => shiftLeft x y.toNat⟩

@[csimp] theorem instComplement_csimp : @BitVec.instComplement = @instComplement := by
  funext w; simp only [instComplement, BitVec.instComplement, ← not_csimp]

@[csimp] theorem instAdd_csimp : @BitVec.instAdd = @instAdd := by
  funext n; simp only [instAdd, BitVec.instAdd, ← add_csimp]

@[csimp] theorem instSub_csimp : @BitVec.instSub = @instSub := by
  funext n; simp only [instSub, BitVec.instSub, ← sub_csimp]

@[csimp] theorem instNeg_csimp : @BitVec.instNeg = @instNeg := by
  funext n; simp only [instNeg, BitVec.instNeg, ← neg_csimp]

@[csimp] theorem instMul_csimp : @BitVec.instMul = @instMul := by
  funext n; simp only [instMul, BitVec.instMul, ← mul_csimp]

@[csimp] theorem instHShiftLeftNat_csimp : @BitVec.instHShiftLeftNat = @instHShiftLeftNat := by
  funext w; simp only [instHShiftLeftNat, BitVec.instHShiftLeftNat, ← shiftLeft_csimp]

@[csimp] theorem instHShiftLeft_csimp : @BitVec.instHShiftLeft = @instHShiftLeft := by
  funext m n; simp only [instHShiftLeft, BitVec.instHShiftLeft, ← shiftLeft_csimp]; rfl

end RjArith.BitVecRuntime
