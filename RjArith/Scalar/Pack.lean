-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar packing and selection (`scalar_pack.cpp`)

Halfword packs (`S_PACK_{LL,LH,HL,HH}_B32_B16`, integer bit moves; the halves are never
interpreted as FP), bit replication, SCC selection and the quad-mask operations
(`S_QUADMASK_*`, `S_WQM_*`, SCC `d != 0`). These entry points also accept the input and output
denormal-flush controls in `flags` (they have no effect).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:1-263 @ e74d2436
-/
namespace RjArith.Scalar

/-- The `flags` bits `scalar_pack.cpp` accepts besides CPU level, semantics and FP16_OVFL:
`RJ_ARITH_FP_FLUSH_INPUT_DENORMALS | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:18-21 @ e74d2436 -/
def packFpFlags : BitVec 64 := fpFlushInputDenormals ||| fpFlushOutputDenormals

/-- `S_PACK_LL_B32_B16`: low half of `a`, low half of `b` above it.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:44-59 @ e74d2436 -/
def packLL (a b : BitVec 32) : BitVec 32 := ((a >>> 0) &&& 65535) ||| ((b >>> 0) <<< 16)

/-- `S_PACK_LH_B32_B16`: low half of `a`, high half of `b` above it.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:63-78 @ e74d2436 -/
def packLH (a b : BitVec 32) : BitVec 32 := ((a >>> 0) &&& 65535) ||| ((b >>> 16) <<< 16)

/-- `S_PACK_HL_B32_B16`: high half of `a`, low half of `b` above it.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:82-97 @ e74d2436 -/
def packHL (a b : BitVec 32) : BitVec 32 := ((a >>> 16) &&& 65535) ||| ((b >>> 0) <<< 16)

/-- `S_PACK_HH_B32_B16`: high half of `a`, high half of `b` above it.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:101-116 @ e74d2436 -/
def packHH (a b : BitVec 32) : BitVec 32 := ((a >>> 16) &&& 65535) ||| ((b >>> 16) <<< 16)

/-- `S_BITREPLICATE_B64_B32`: every bit of `a` doubled (bit `i` to bits `2i` and `2i + 1`), by
spreading the bits apart and OR-ing the result with itself shifted by one.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:120-141 @ e74d2436 -/
def bitreplicate (a : BitVec 32) : BitVec 64 :=
  let x : BitVec 64 := a.setWidth 64
  let x := (x ||| (x <<< 16)) &&& 0x0000ffff0000ffff
  let x := (x ||| (x <<< 8)) &&& 0x00ff00ff00ff00ff
  let x := (x ||| (x <<< 4)) &&& 0x0f0f0f0f0f0f0f0f
  let x := (x ||| (x <<< 2)) &&& 0x3333333333333333
  let x := (x ||| (x <<< 1)) &&& 0x5555555555555555
  x ||| (x <<< 1)

/-- `S_CSELECT_B32`/`S_CSELECT_B64`: `a` when bit 0 of `input_scc` is set, else `b`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:145-179 @ e74d2436 -/
def cselect {w : Nat} (a b : BitVec w) (sccIn : BitVec 32) : BitVec w :=
  if sccIn &&& 1 != 0 then a else b

/-- `quad<T, Compress>`: OR each group of four bits into its lowest bit; then either spread each
group's bit over the group (`a * 15`, WQM) or compress the group bits into consecutive low bits
(QUADMASK). `w` is 32 or 64; the 64-bit form has the extra compression step.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:24-38 @ e74d2436 -/
def quad (compress : Bool) {w : Nat} (a : BitVec w) : BitVec w :=
  let a := a ||| (a >>> 1)
  let a := a ||| (a >>> 2)
  let a := a &&& BitVec.ofNat w 0x1111111111111111
  if !compress then a * 15 else
    let a := (a ||| (a >>> 3)) &&& BitVec.ofNat w 0x0303030303030303
    let a := (a ||| (a >>> 6)) &&& BitVec.ofNat w 0x000f000f000f000f
    let a := (a ||| (a >>> 12)) &&& BitVec.ofNat w 0x000000ff000000ff
    if w == 64 then (a ||| (a >>> 24)) &&& 65535 else a

/-- `S_QUADMASK_B32`/`S_QUADMASK_B64`: bit `k` is set when quad `k` of `a` has a set bit; SCC is
`d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:183-221 @ e74d2436 -/
def quadmask {w : Nat} (a : BitVec w) : BitVec w × BitVec 32 := withScc (quad true a)

/-- `S_WQM_B32`/`S_WQM_B64`: every quad of `a` with a set bit becomes all ones; SCC is `d != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_pack.cpp:225-263 @ e74d2436 -/
def wqm {w : Nat} (a : BitVec w) : BitVec w × BitVec 32 := withScc (quad false a)

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- Bit `i` of `S_WQM_B32` is set exactly when the quad holding bit `i` has a set bit. -/
theorem wqm32_bit (a i : BitVec 32) (hi : i < 32) :
    ((wqm a).1 >>> i) &&& 1 = if (a >>> (i &&& ~~~3)) &&& 0xf != 0 then 1 else 0 := by
  simp only [wqm, quad, withScc, Bool.not_false]
  bv_decide

/-- Bit `k` of `S_QUADMASK_B32` is set exactly when quad `k` has a set bit; bits 8.. are clear.
-/
theorem quadmask32_bit (a k : BitVec 32) (hk : k < 8) :
    ((quadmask a).1 >>> k) &&& 1 = (if (a >>> (k <<< 2)) &&& 0xf != 0 then 1 else 0) ∧
      (quadmask a).1 >>> 8 = 0 := by
  simp only [quadmask, quad, withScc, Bool.not_true]
  bv_decide

/-- Bit `k` of `S_QUADMASK_B64` is set exactly when quad `k` has a set bit; bits 16.. are clear.
-/
theorem quadmask64_bit (a : BitVec 64) (k : BitVec 64) (hk : k < 16) :
    ((quadmask a).1 >>> k) &&& 1 = (if (a >>> (k <<< 2)) &&& 0xf != 0 then 1 else 0) ∧
      (quadmask a).1 >>> 16 = 0 := by
  simp only [quadmask, quad, withScc, Bool.not_true]
  bv_decide

/-- WQM is idempotent and keeps every set bit. -/
theorem wqm_idem (a : BitVec 64) : (wqm (wqm a).1).1 = (wqm a).1 ∧ a &&& ~~~(wqm a).1 = 0 := by
  simp only [wqm, quad, withScc, Bool.not_false]
  bv_decide

/-- Bit `i` of `S_BITREPLICATE_B64_B32` is bit `i / 2` of `a`. -/
theorem bitreplicate_bit (a : BitVec 32) (i : BitVec 64) (hi : i < 64) :
    (bitreplicate a >>> i) &&& 1 = ((a.setWidth 64) >>> (i >>> 1)) &&& 1 := by
  simp only [bitreplicate]
  bv_decide

/-- The packs select halfwords: `S_PACK_LL` is the concatenation of the low halves. -/
theorem pack_eq (a b : BitVec 32) :
    packLL a b = b.setWidth 16 ++ a.setWidth 16 ∧
      packHH a b = (b >>> 16).setWidth 16 ++ (a >>> 16).setWidth 16 ∧
      packLH a b = (b >>> 16).setWidth 16 ++ a.setWidth 16 ∧
      packHL a b = b.setWidth 16 ++ (a >>> 16).setWidth 16 := by
  simp only [packLL, packHH, packLH, packHL]
  bv_decide

end RjArith.Scalar
