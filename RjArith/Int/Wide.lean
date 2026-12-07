-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Wave

/-!
# Shared helpers of the integer wide-op kernels

Integer helpers of `src/common/bits.h` (`extend_integer`, `clamp`, `minimum`) and the
multi-VGPR plumbing of the 64-bit, MAD64 and SAD templates: a lane's 64-bit value from a
low/high VGPR pair, the EXEC lifting of per-lane results that span several VGPRs (staged, then
written VGPR by VGPR, as upstream does), and the Wave32 halves of a multi-VGPR Wave64 operand.
They live in `RjArith.Int.Wide` so that other units' helpers of the same upstream functions
cannot collide with them.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:31-64 @ e74d2436
-/
namespace RjArith.Int.Wide

/-- `extend_integer<Bits, Signed>`: the low `bits` bits of a word as a signed or unsigned 64-bit
integer (`int64_t`, two's complement). Upstream computes the signed case as
`int64_t(value ^ sign) - sign` (at most 16 bits) or `int64_t(value) - (value & sign ? 1 << Bits
: 0)`; both are this sign extension (`extendInteger_signExtend`).
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:49-64 @ e74d2436 -/
def extendInteger (bits : Nat) (signed : Bool) (x : BitVec 32) : BitVec 64 :=
  let v : BitVec 64 := (x &&& (BitVec.allOnes 32 >>> (32 - bits))).setWidth 64
  if signed then
    let sign : BitVec 64 := 1 <<< (bits - 1)
    (v ^^^ sign) - sign
  else v

/-- `clamp(value, low, high)` on `int64_t`: `value < low ? low : high < value ? high : value`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:37-40 @ e74d2436 -/
def sclamp (value low high : BitVec 64) : BitVec 64 :=
  if value.slt low then low else if high.slt value then high else value

/-- `minimum(a, b)` on an unsigned type: `b < a ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:34-35 @ e74d2436 -/
def umin {w : Nat} (a b : BitVec w) : BitVec w := if b < a then b else a

/-- `int64_t(INT32_MIN)`, the signed saturation bound of MUL and MAD.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:62-63 @ e74d2436 -/
def int32Min : BitVec 64 := 0xffffffff80000000

/-- `int64_t(INT32_MAX)`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:62-63 @ e74d2436 -/
def int32Max : BitVec 64 := 0x7fffffff

/-- `UINT32_MAX` as a 64-bit value, the unsigned saturation bound of MUL, MAD and SAD.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:62-63 @ e74d2436 -/
def uint32Max : BitVec 64 := 0xffffffff

/-- Lane `i` of a low/high VGPR pair as one 64-bit value: `v[0][i] | uint64_t(v[1][i]) << 32`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:64 @ e74d2436 -/
def lane64 (v : Vector (Vgpr 32) 2) (i : Fin 32) : BitVec 64 := v[1][i] ++ v[0][i]

/-- Lane `i` of VGPR `r` of a multi-VGPR operand; 0 past its last VGPR (a total accessor for
operands whose VGPR count depends on the operation).
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:114-121 @ e74d2436 -/
def regAt {k : Nat} (v : Vector (Vgpr 32) k) (r : Nat) (i : Fin 32) : BitVec 32 :=
  if h : r < k then v[r][i] else 0

/-- Lane `i` of VGPRs `r` (low) and `r + 1` (high) as one 64-bit value (`regAt` words).
Upstream: emulation/rocjitsu/lib/arith/src/integer/packed_u64_impl.h:114-121 @ e74d2436 -/
def pairAt {k : Nat} (v : Vector (Vgpr 32) k) (r : Nat) (i : Fin 32) : BitVec 64 :=
  regAt v (r + 1) i ++ regAt v r i

/-- The two VGPR words of a 64-bit lane result, low word first (`uint32_t(result >> 32 * reg)`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:73-79 @ e74d2436 -/
def words64 (x : BitVec 64) : Vector (BitVec 32) 2 := #v[x.extractLsb' 0 32, x.extractLsb' 32 32]

/-- The EXEC lifting of a per-lane result of `k` words: every lane's words are computed first
(the staged `result` arrays), then VGPR by VGPR the active lanes are written and the inactive
lanes keep the old destination word.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:62-79 @ e74d2436 -/
def mapExecRegs {n k : Nat} (exec : BitVec n) (old : Vector (Vgpr n) k)
    (f : Fin n → Vector (BitVec 32) k) : Vector (Vgpr n) k :=
  let staged : Vector (Vector (BitVec 32) k) n := Vector.ofFn f
  Vector.ofFn fun r => Vgpr.mapExec exec old[r] fun i => staged[i][r]

/-- `mapExecRegs` of a 64-bit lane result in a low/high VGPR pair.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:73-79 @ e74d2436 -/
def mapExec64 {n : Nat} (exec : BitVec n) (old : Vector (Vgpr n) 2) (f : Fin n → BitVec 64) :
    Vector (Vgpr n) 2 :=
  mapExecRegs exec old fun i => words64 (f i)

/-- Half `h` (lanes `32h .. 32h + 31`) of every VGPR of a Wave64 operand (`p[reg] + half * 32`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:93-103 @ e74d2436 -/
def halves {k : Nat} (v : Vector (Vgpr 64) k) (h : Nat) : Vector (Vgpr 32) k := v.map (·.half h)

/-- A Wave64 operand of `k` VGPRs from its low and high Wave32 halves (each half writes
`p[reg] + half * 32`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer64.cpp:93-106 @ e74d2436 -/
def ofHalves {k : Nat} (lo hi : Vector (Vgpr 32) k) : Vector (Vgpr 64) k :=
  Vector.zipWith Vgpr.ofHalves lo hi

/-! ## Lemmas -/

theorem extendInteger_signExtend_16 (x : BitVec 32) :
    extendInteger 16 true x = (x.setWidth 16).signExtend 64 := by
  simp only [extendInteger]
  bv_decide

theorem extendInteger_signExtend_24 (x : BitVec 32) :
    extendInteger 24 true x = (x.setWidth 24).signExtend 64 := by
  simp only [extendInteger]
  bv_decide

theorem extendInteger_signExtend_32 (x : BitVec 32) :
    extendInteger 32 true x = x.signExtend 64 := by
  simp only [extendInteger]
  bv_decide

theorem extendInteger_zeroExtend (bits : Nat) (x : BitVec 32) :
    extendInteger bits false x = (x &&& (BitVec.allOnes 32 >>> (32 - bits))).setWidth 64 := rfl

theorem and_zero {w : Nat} (x : BitVec w) : x &&& 0 = 0 := by simp

/-- With an empty EXEC nothing changes. -/
theorem mapExecRegs_zero {n k : Nat} (old : Vector (Vgpr n) k) (f : Fin n → Vector (BitVec 32) k) :
    mapExecRegs 0 old f = old := by
  apply Vector.ext
  intro r hr
  simp only [mapExecRegs, Vector.getElem_ofFn]
  exact Vgpr.mapExec_zero _ _

theorem mapExec64_zero {n : Nat} (old : Vector (Vgpr n) 2) (f : Fin n → BitVec 64) :
    mapExec64 0 old f = old := mapExecRegs_zero old _

theorem lane64_words64 (x : BitVec 64) : (words64 x)[1] ++ (words64 x)[0] = x := by
  simp only [words64, Vector.getElem_mk, List.getElem_toArray, List.getElem_cons_succ,
    List.getElem_cons_zero]
  bv_decide

end RjArith.Int.Wide
