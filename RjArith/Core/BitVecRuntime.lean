-- SPDX-License-Identifier: MIT
/-!
# Compiled `BitVec` arithmetic without `2 ^ n`

Lean compiles `BitVec n` to its `Nat` value, and the core definitions of `BitVec.ofNat`, `~~~`,
`-`, `+`, `*`, `<<<`, `setWidth`, `extractLsb'`, `allOnes` and the signed views `toInt`, `ofInt`
(`IntCast`), `signExtend`, `slt`, `sle` and `sshiftRight` compute `2 ^ n` at run time, which allocates a
big number for `n ≥ 32` (about 50 ns per operation). This module gives the compiler equivalent
definitions that read `2 ^ n` from a table for `n ≤ 1024`, through `@[csimp]` theorems: each states
that the core function or instance *equals* the faster one, and the compiler substitutes it in
code compiled after this module (executables such as `rjtest`). `BitVec` literals and `Nat`
powers `b ^ e` (`2 ^ e` from the table, else a shift) are replaced too. `RjArith.Core.Wave` and
`RjArith.Core.Basic` import this module, so the float layer from `RjArith.Float.Format` on is
compiled with these replacements. Nothing changes for the logic: definitions, `decide`,
`bv_decide` and proofs see the core definitions; there is no `implemented_by`, `extern` or axiom.
-/
namespace RjArith.BitVecRuntime

/-- `2 ^ i` for `i < m`. -/
def pow2TableOf (m : Nat) : Array Nat := Array.ofFn (n := m) fun i => 2 ^ i.val

theorem size_pow2TableOf (m : Nat) : (pow2TableOf m).size = m := by simp [pow2TableOf]

theorem getElem_pow2TableOf (m i : Nat) (h : i < (pow2TableOf m).size) :
    (pow2TableOf m)[i] = 2 ^ i := by
  simp [pow2TableOf]

/-- Entries of `pow2Table`. Irreducible, so that no elaboration or proof step evaluates the
table. -/
@[irreducible] def pow2TableSize : Nat := 1025

/-- `2 ^ i` for `i ≤ 1024`, computed once (about 64 KiB): the rounding shifts of exact sums and
the 128-bit division models stay below it, so no lookup allocates. -/
def pow2Table : Array Nat := pow2TableOf pow2TableSize

/-- `2 ^ n`, from the table when `n ≤ 1024`, else a shift. -/
def pow2 (n : Nat) : Nat :=
  if h : n < pow2TableSize then pow2Table[n]'(by rw [pow2Table, size_pow2TableOf]; exact h)
  else 1 <<< n

theorem pow2_eq (n : Nat) : pow2 n = 2 ^ n := by
  unfold pow2
  split
  · exact getElem_pow2TableOf _ n _
  · exact Nat.one_shiftLeft n

theorem lt_pow2 (n i : Nat) : i % pow2 n < 2 ^ n := by
  rw [pow2_eq]; exact Nat.mod_lt _ (Nat.two_pow_pos n)

/-- `n <<< k` as the product `n * pow2 k` for `k < 64`. The runtime's `Nat.shiftLeft` builds a GMP
number on every call (about 1100 instructions); the product stays a scalar when it fits. -/
@[inline] def natShiftLeft (n k : Nat) : Nat := if k < 64 then n * pow2 k else Nat.shiftLeft n k

theorem natShiftLeft_eq (n k : Nat) : natShiftLeft n k = n <<< k := by
  unfold natShiftLeft
  split
  · rw [pow2_eq, Nat.shiftLeft_eq]
  · rfl

/-- `<<<` on `Nat` elaborates to this instance, which the compiler inlines to `Nat.shiftLeft`
before a `@[csimp]` on that could apply; the instance is replaced instead. -/
@[instance_reducible] def instNatShiftLeft : ShiftLeft Nat := ⟨natShiftLeft⟩

@[csimp] theorem instShiftLeftNat_csimp : @Nat.instShiftLeft = @instNatShiftLeft := by
  show ShiftLeft.mk Nat.shiftLeft = ShiftLeft.mk natShiftLeft
  congr; funext n k; exact (natShiftLeft_eq n k).symm

/-- `i` itself when it fits (no division; a `% 2^63` or `% 2^64` would go through GMP). -/
def ofNat (n i : Nat) : BitVec n :=
  if h : i < pow2 n then BitVec.ofNatLT i (pow2_eq n ▸ h)
  else BitVec.ofNatLT (i % pow2 n) (lt_pow2 n i)

theorem ofNat_eq (n i : Nat) : ofNat n i = BitVec.ofNat n i := by
  apply BitVec.eq_of_toNat_eq
  unfold ofNat
  split
  · rename_i h; rw [pow2_eq] at h; simp [Nat.mod_eq_of_lt h]
  · simp [pow2_eq]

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

/-- `BitVec.cons` (`laneMask`'s step) through `ofNat`: the core definition appends with a `Nat`
shift compiled in the core library, where `instShiftLeftNat_csimp` cannot reach. -/
def cons {n : Nat} (msb : Bool) (lsbs : BitVec n) : BitVec (n + 1) :=
  ofNat (n + 1) (msb.toNat <<< n ||| lsbs.toNat)

@[csimp] theorem cons_csimp : @BitVec.cons = @cons := by
  funext n msb lsbs
  apply BitVec.eq_of_toNat_eq
  rw [cons, ofNat_eq, BitVec.toNat_ofNat, ← BitVec.toNat_cons]
  exact (Nat.mod_eq_of_lt (BitVec.isLt _)).symm

def extractLsb' {n : Nat} (start len : Nat) (x : BitVec n) : BitVec len :=
  ofNat len (x.toNat >>> start)

@[csimp] theorem extractLsb'_csimp : @BitVec.extractLsb' = @extractLsb' := by
  funext n start len x; simp only [extractLsb', ofNat_eq]; rfl

/-! Signed views (for the signed integer families). -/

def toInt {n : Nat} (x : BitVec n) : Int :=
  if 2 * x.toNat < pow2 n then x.toNat else (x.toNat : Int) - (pow2 n : Nat)

@[csimp] theorem toInt_csimp : @BitVec.toInt = @toInt := by
  funext n x; simp only [toInt, BitVec.toInt, pow2_eq]

def ofInt (n : Nat) (i : Int) : BitVec n :=
  BitVec.ofNatLT (i % Int.ofNat (pow2 n)).toNat (by rw [pow2_eq]; exact (BitVec.ofInt n i).isLt)

@[csimp] theorem ofInt_csimp : @BitVec.ofInt = @ofInt := by
  funext n i
  apply BitVec.eq_of_toNat_eq
  simp only [ofInt, BitVec.ofInt, BitVec.toNat_ofNatLT, pow2_eq]

def signExtend {w : Nat} (v : Nat) (x : BitVec w) : BitVec v := ofInt v (toInt x)

@[csimp] theorem signExtend_csimp : @BitVec.signExtend = @signExtend := by
  funext w v x; simp only [signExtend, BitVec.signExtend, ofInt_csimp, toInt_csimp]

def slt {n : Nat} (x y : BitVec n) : Bool := toInt x < toInt y

@[csimp] theorem slt_csimp : @BitVec.slt = @slt := by
  funext n x y; simp only [slt, BitVec.slt, toInt_csimp]

def sle {n : Nat} (x y : BitVec n) : Bool := toInt x ≤ toInt y

@[csimp] theorem sle_csimp : @BitVec.sle = @sle := by
  funext n x y; simp only [sle, BitVec.sle, toInt_csimp]

def sshiftRight {n : Nat} (x : BitVec n) (s : Nat) : BitVec n := ofInt n (toInt x >>> s)

@[csimp] theorem sshiftRight_csimp : @BitVec.sshiftRight = @sshiftRight := by
  funext n x s; simp only [sshiftRight, BitVec.sshiftRight, ofInt_csimp, toInt_csimp]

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

@[instance_reducible] def instIntCast {w : Nat} : IntCast (BitVec w) := ⟨ofInt w⟩

@[csimp] theorem instIntCast_csimp : @BitVec.instIntCast = @instIntCast := by
  funext w; simp only [instIntCast, BitVec.instIntCast, ← ofInt_csimp]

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

/-! `BitVec` literals of a width known only at run time (`(0 : BitVec f.width)`) and every `Nat`
power `b ^ e`: the compiler inlines the core instances into the core `BitVec.ofNat` and
`Nat.pow` before any `@[csimp]` on those can apply, so the instances themselves are replaced.
`2 ^ e` then reads the table (`pow2`); other bases keep `Nat.pow`. -/

@[instance_reducible] def instOfNat {n i : Nat} : OfNat (BitVec n) i := ⟨ofNat n i⟩

@[csimp] theorem instOfNat_csimp : @BitVec.instOfNat = @instOfNat := by
  funext n i; simp only [instOfNat, BitVec.instOfNat, ← ofNat_csimp]

/-- `b ^ e`, with `2 ^ e` from `pow2` (inlined, so a literal base `2` folds the test away). -/
@[inline] def natPow (b e : Nat) : Nat := if b = 2 then pow2 e else Nat.pow b e

theorem natPow_eq (b e : Nat) : natPow b e = b ^ e := by
  unfold natPow
  split
  · subst_vars; exact pow2_eq e
  · rfl

@[instance_reducible] def instNatPow : NatPow Nat := ⟨natPow⟩

@[csimp] theorem instNatPowNat_csimp : @instNatPowNat = @instNatPow := by
  show NatPow.mk Nat.pow = NatPow.mk natPow
  congr; funext b e; exact (natPow_eq b e).symm

end RjArith.BitVecRuntime
