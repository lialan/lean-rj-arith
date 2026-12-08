-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.Accumulate

/-!
Checks the decode-once multiply-add step `MulAddOrder.stepDec` of the gfx1250 FP WMMA kernels
(`RjArith/Amdgpu/Matrix/Accumulate.lean`) against `MulAddOrder.step` in compiled code. The equality
is proved (`MulAddOrder.stepDec_eq`, `mulAddChainDec_eq`): with factors decoded by
`exactProductFactor?` it rounds the exact `acc + x * y` once, which is `MulAddOrder.step`'s rounded
product then rounded sum because the product is exact in binary32; this check is a smoke test of
the compiled kernels.
Every step below compares the two for both product operand orders and both sum orders:

* every FP16, FP8/BF8, FP6 and FP4 value widened to FP32 against random factors of every pool;
* every BF16 value (all exponents, subnormals, infinities and NaNs; `exactProductFactor?` sends
  the ones outside `2^-24 ≤ |x| < 2^16` to the reference step) against random factors;
* boundary factors (`2^-24`, `2^16` and their neighbours, 11 and 12 significant bits, FP32
  subnormals, the largest finite value, zeros, infinities, NaNs) against each other;
* accumulators: random encodings, specials, and the exact negated product and its neighbours
  (cancellation to a signed zero and to tiny sums);
* random FP32 encodings;

and whole `mulAddChainDec` chains (32 steps) against `mulAddChain`. The fused fast paths are
proved (`fmaChainDec_eq`, `nanFmaChainDec_eq`, `toExactF32_eq`) and not checked here.

Usage: lake exe check_wmma1250_fastpath (compiled; run by scripts/ci.sh). Exit status 1 on any
mismatch.
-/
namespace RjArithTest.Wmma1250FastPath
open RjArith RjArith.Float RjArith.Amdgpu.Matrix
open RjArith.Float.Half (bf16ToF32 f16ToF32 fp8ToF32)

/-- xorshift64. -/
def next (s : UInt64) : UInt64 :=
  let s := s ^^^ (s <<< 13)
  let s := s ^^^ (s >>> 7)
  s ^^^ (s <<< 17)

def f32 (n : Nat) : BitVec 32 := BitVec.ofNat 32 n

/-- Every FP16, FP8, BF8, FP6 (both) and FP4 encoding widened to FP32. -/
def narrowPool : Array (BitVec 32) := Id.run do
  let mut out : Array (BitVec 32) := #[]
  for i in [0:65536] do out := out.push (f16ToF32 (BitVec.ofNat 16 i))
  for i in [0:256] do out := out.push (fp8ToF32 false (BitVec.ofNat 8 i))
  for i in [0:256] do out := out.push (fp8ToF32 true (BitVec.ofNat 8 i))
  for i in [0:64] do out := out.push (matrixDecode i 2)
  for i in [0:64] do out := out.push (matrixDecode i 3)
  for i in [0:16] do out := out.push (matrixDecode i 4)
  return out

/-- Every BF16 encoding widened to FP32. -/
def bf16Pool : Array (BitVec 32) := Id.run do
  let mut out : Array (BitVec 32) := #[]
  for i in [0:65536] do out := out.push (bf16ToF32 (BitVec.ofNat 16 i))
  return out

/-- Boundary factors and accumulators (both signs). -/
def boundary : Array (BitVec 32) :=
  let pos : List Nat := [0, 1, 0x7fffff, 0x800000, 0x800001, 0x33000000, 0x337fffff, 0x33800000,
    0x33800001, 0x33802000, 0x33801000, 0x3f800000, 0x3fc00000, 0x3f801000, 0x3f802000,
    0x3ffff000, 0x3fffe000, 0x477fe000, 0x477ff000, 0x477fffff, 0x47800000, 0x47802000,
    0x4f800000, 0x5f800000, 0x7f000000, 0x7f7fffff, 0x7f800000, 0x7fc00000, 0x7fa00001,
    0x7fc00123, 0x00400000, 0x0c000000, 0x20000000, 0x2f800000, 0x3e800000, 0x40200000]
  (pos.map f32 ++ pos.map (fun n => f32 (n + 0x80000000))).toArray

/-- Pick an element of a nonempty pool. -/
def pick (pool : Array (BitVec 32)) (s : UInt64) : BitVec 32 :=
  pool[(s.toNat % pool.size)]!

structure Tally where
  steps : Nat := 0
  fast : Nat := 0
  mismatches : Nat := 0
  shown : Array String := #[]

def orders : List MulAddOrder :=
  [⟨false, fun k => k % 2 == 0⟩, ⟨true, fun k => k % 2 == 0⟩]

/-- Compare one step for both product orders and both sum orders (`k` 0 and 1). -/
def checkStep (t : Tally) (x y acc : BitVec 32) : Tally := Id.run do
  let a := exactProductFactor? x
  let b := exactProductFactor? y
  let fastHit := a.isSome && b.isSome && (toExactF32 acc).isSome
  let mut t := { t with fast := t.fast + (if fastHit then 4 else 0) }
  for o in orders do
    for k in [0:2] do
      let got := o.stepDec k x y a b acc
      let want : BitVec 32 := o.step .f32 k x y acc
      t := { t with steps := t.steps + 1 }
      if got != want then
        t := { t with mismatches := t.mismatches + 1 }
        if t.shown.size < 10 then
          t := { t with shown := t.shown.push s!"mulBFirst {o.mulBFirst} k {k}: x {x.toHex} y {y.toHex} acc {acc.toHex}: fast {got.toHex}, reference {want.toHex}" }
  return t

/-- Accumulators around the exact negated product of `x * y` (cancellation). -/
def cancelAccs (x y : BitVec 32) : List (BitVec 32) :=
  let p : BitVec 32 := Host.mul .f32 x y
  let n := p ^^^ 0x80000000
  [n, n + 1, n - 1, p]

def main : IO UInt32 := do
  let narrow := narrowPool
  let bf16 := bf16Pool
  let all := narrow ++ bf16 ++ boundary
  let mut s : UInt64 := 0x9e3779b97f4a7c15
  let mut t : Tally := {}
  -- Every narrow value against random factors of every pool and random accumulators.
  for x in narrow do
    for _ in [0:2] do
      s := next s
      let y := pick all s
      s := next s
      let acc := if s % 4 == 0 then pick boundary (s >>> 8) else f32 (s >>> 16).toNat
      t := checkStep t x y acc
  -- Every BF16 value against random factors.
  for x in bf16 do
    s := next s
    let y := pick all s
    s := next s
    t := checkStep t x y (f32 (s >>> 20).toNat)
  -- Boundary factors against each other and boundary accumulators.
  for x in boundary do
    for y in boundary do
      for i in [0:boundary.size / 2] do
        t := checkStep t x y boundary[2 * i + (x.toNat + y.toNat) % 2]!
  -- Cancellation against random narrow factors.
  for _ in [0:50000] do
    s := next s
    let x := pick narrow s
    s := next s
    let y := pick narrow s
    for acc in cancelAccs x y do
      t := checkStep t x y acc
  -- Random FP32 encodings.
  for _ in [0:100000] do
    s := next s
    let x := f32 (s >>> 32).toNat
    let y := f32 (s &&& 0xffffffff).toNat
    s := next s
    t := checkStep t x y (f32 (s >>> 16).toNat)
  -- Whole chains.
  let mut chains := 0
  for _ in [0:2000] do
    s := next s
    let pool := if s % 3 == 0 then all else narrow
    let mut xs : Array (BitVec 32) := #[]
    let mut ys : Array (BitVec 32) := #[]
    for _ in [0:32] do
      s := next s
      xs := xs.push (pick pool s)
      s := next s
      ys := ys.push (pick pool s)
    s := next s
    let init := f32 (s >>> 16).toNat
    let x k := xs[k]!
    let y k := ys[k]!
    for o in orders do
      let got := mulAddChainDec o 32 x y (fun k => exactProductFactor? (x k))
        (fun k => exactProductFactor? (y k)) init
      let want : BitVec 32 := mulAddChain .f32 o 32 x y init
      chains := chains + 1
      if got != want then
        t := { t with mismatches := t.mismatches + 1 }
        if t.shown.size < 10 then
          t := { t with shown := t.shown.push s!"chain mulBFirst {o.mulBFirst}: init {init.toHex}: fast {got.toHex}, reference {want.toHex}" }
  for line in t.shown do IO.eprintln line
  IO.println s!"check_wmma1250_fastpath: {t.steps} steps ({t.fast} on the fast path), {chains} chains, {t.mismatches} mismatches"
  return if t.mismatches == 0 then 0 else 1

end RjArithTest.Wmma1250FastPath

def main : IO UInt32 := RjArithTest.Wmma1250FastPath.main
