-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Bit counts

`V_CLZ_I32_U32`, `V_CTZ_I32_B32`, `V_CLS_I32`, `V_BCNT_U32_B32`, `V_MBCNT_LO_U32_B32` and
`V_MBCNT_HI_U32_B32` from `src/integer/bit_count.cpp` at CPU level 0. `bitCountLane` is
`evaluate<Op>` (one lane; MBCNT masks A with the lanes below the lane's own index),
`bitCount` the Wave32 template `bit_count<Op, 32>` and `bitCountWave64` the Wave64 template
`bit_count<Op, 64>`, which runs all 64 lanes at once and has its own DPP flow (both halves are
routed before the counting kernel runs on the physical lanes 0..63).

The counting helpers of `common/bits.h`, shared with the scalar counts (`RjArith.Scalar`):
`bitPopulation`/`bitPopulation64` are the SWAR `bit_population` (`bitPopulation_eq_cpop`),
`bitCountZero` is `bit_count_zero` (a zero word gives `0xffffffff`) over
`BitVec.clz`/`BitVec.ctz`, the semantics of `__builtin_clzll`/`__builtin_ctzll` on nonzero words.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1038-1079 @ e74d2436
-/
namespace RjArith.Int

/-- `rocjitsu::arith::BitCount`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.h:15 @ e74d2436 -/
inductive BitCountOp where
  | leading
  | trailing
  | sign
  | population
  | maskedLow
  | maskedHigh
  deriving DecidableEq, Repr

/-- The operation reads source B (the accumulator of BCNT and MBCNT); otherwise `bit_count`
uses zero, as upstream does with its null `bp`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:97-102 @ e74d2436 -/
def BitCountOp.readsB : BitCountOp → Bool
  | .population | .maskedLow | .maskedHigh => true
  | _ => false

/-- `bit_population<uint32_t>`: the SWAR population count of `common/bits.h`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:66-77 @ e74d2436 -/
def bitPopulation (x : BitVec 32) : BitVec 32 :=
  let x := x - ((x >>> 1) &&& 0x55555555)
  let x := (x &&& 0x33333333) + ((x >>> 2) &&& 0x33333333)
  let x := (x + (x >>> 4)) &&& 0x0f0f0f0f
  let x := x + (x >>> 8)
  let x := x + (x >>> 16)
  x &&& 63

/-- `bit_population<uint64_t>`: SWAR population count with the extra `x += x >> 32` step,
`uint32_t(x) & 127`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:67-77 @ e74d2436 -/
def bitPopulation64 (x : BitVec 64) : BitVec 32 :=
  let x := x - ((x >>> 1) &&& 0x5555555555555555)
  let x := (x &&& 0x3333333333333333) + ((x >>> 2) &&& 0x3333333333333333)
  let x := (x + (x >>> 4)) &&& 0x0f0f0f0f0f0f0f0f
  let x := x + (x >>> 8)
  let x := x + (x >>> 16)
  let x := x + (x >>> 32)
  x.setWidth 32 &&& 127

/-- `bit_count_zero<Trailing>`: `UINT32_MAX` for a zero word, else the number of trailing
(`__builtin_ctzll`) or leading (`countl_zero`, i.e. `__builtin_clzll` less the bits above the
word) zero bits of the `w`-bit word. The compiler builtins are modelled by `BitVec.ctz` and
`BitVec.clz`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:18-24,79-85 @ e74d2436 -/
def bitCountZero (trailing : Bool) {w : Nat} (a : BitVec w) : BitVec 32 :=
  if a == 0 then 0xffffffff else (if trailing then a.ctz else a.clz).setWidth 32

/-- `prefix_masks[w]`: the low `w` bits set, for widths 0 through 32 (`prefixMask_table` checks
the 33 upstream table words).
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:18-26 @ e74d2436 -/
def prefixMask (w : Nat) : BitVec 32 :=
  if w < 32 then (1 <<< w) - 1 else 0xffffffff

/-- `evaluate<Op>`: one lane. CLS counts the leading zeros of A with its sign mask XORed in;
MBCNT_LO counts the bits of A below `lane` (all of A from lane 32 up), MBCNT_HI the bits of A
below `lane - 32` (none below lane 32); BCNT and MBCNT add the accumulator B.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:28-44 @ e74d2436 -/
def bitCountLane (op : BitCountOp) (a b : BitVec 32) (lane : Nat) : BitVec 32 :=
  match op with
  | .leading => bitCountZero false a
  | .trailing => bitCountZero true a
  | .sign => bitCountZero false (a ^^^ ((0 : BitVec 32) - (a >>> 31)))
  | .population => bitPopulation a + b
  | .maskedLow => bitPopulation (a &&& prefixMask (if lane < 32 then lane else 32)) + b
  | .maskedHigh => bitPopulation (a &&& prefixMask (if lane < 32 then 0 else lane - 32)) + b

/-- The counting kernel of `bit_count<Op, Lanes>` without DPP: the low 32 bits of `mode` may
hold only CLAMP (ignored); an empty EXEC changes nothing; active lanes get `bitCountLane` at
their physical lane index.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:91-127 @ e74d2436 -/
def bitCountBody {n : Nat} (op : BitCountOp) (flags mode : BitVec 64) (exec : BitVec n)
    (d a b : Vgpr n) : Except RjError (Vgpr n) := do
  validate flags (mode &&& ~~~aluClamp)
  if exec == 0 then return d
  return Vgpr.mapExec exec d fun i => bitCountLane op a[i] (if op.readsB then b[i] else 0) i.val

/-- `bit_count<Op, 32>` on one Wave32: DPP routes A (`Dpp.dispatch`) and the counting kernel
(`bitCountBody`) runs on the routed source; the lane index of MBCNT stays the physical lane.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:46-57,91-128 @ e74d2436 -/
def bitCount (op : BitCountOp) (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => bitCountBody op flags mode exec d a b

/-- `bit_count<Op, 64>`: without DPP the counting kernel runs on all 64 lanes. With any of
`instruction_flags` bits 32..63: no DPP8/DPP16 bit or an invalid descriptor is `INVALID_FLAGS`;
the kernel validates the low 32 bits with EXEC 0; an empty EXEC changes nothing; otherwise both
halves of A are routed first (DPP8 with the full controls, DPP16 with the half's own two rows,
which also filters that half's EXEC) and the kernel runs once on the routed source and the
filtered EXEC, at the physical lanes 0..63. Unlike `execute_dpp` there is no early return for a
zero DPP16 row or bank mask (the filtered EXEC is then empty).
Upstream: emulation/rocjitsu/lib/arith/src/integer/bit_count.cpp:46-128 @ e74d2436 -/
def bitCountWave64 (op : BitCountOp) (flags mode exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  if mode >>> 32 != 0 then do
    if mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then throw .invalidFlags
    let low := mode &&& 0xffffffff
    let _ ← bitCountBody op flags low 0 d a b
    if exec == 0 then return d
    let route (h : Nat) : Vgpr 32 × BitVec 32 :=
      let e := execHalf exec h
      if mode &&& dpp8 != 0 then (Dpp.dpp8Source e mode (a.half h), e)
      else Dpp.dpp16Source e (Dpp.halfWaveFlags mode h) (a.half h)
    let lo := route 0
    let hi := route 1
    bitCountBody op flags low (hi.2 ++ lo.2) d (Vgpr.ofHalves lo.1 hi.1) b
  else bitCountBody op flags mode exec d a b

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The 33 words of upstream's `prefix_masks` table. -/
theorem prefixMask_table :
    (List.range 33).map prefixMask =
      [0x0, 0x1, 0x3, 0x7, 0xf, 0x1f, 0x3f, 0x7f, 0xff, 0x1ff, 0x3ff, 0x7ff, 0xfff, 0x1fff,
       0x3fff, 0x7fff, 0xffff, 0x1ffff, 0x3ffff, 0x7ffff, 0xfffff, 0x1fffff, 0x3fffff, 0x7fffff,
       0xffffff, 0x1ffffff, 0x3ffffff, 0x7ffffff, 0xfffffff, 0x1fffffff, 0x3fffffff, 0x7fffffff,
       0xffffffff] := by
  decide

/-- The SWAR population count is `BitVec.cpop`. -/
theorem bitPopulation_eq_cpop (x : BitVec 32) : bitPopulation x = x.cpop := by
  simp only [bitPopulation]
  bv_decide

/-- A word and its complement have 32 set bits together. -/
theorem bitPopulation_add_not (x : BitVec 32) : bitPopulation x + bitPopulation (~~~x) = 32 := by
  simp only [bitPopulation]
  bv_decide

/-- CLZ of a nonzero word `x` is the position of its highest set bit, counted from bit 31:
`x >>> (31 - clz x) = 1`; zero gives `0xffffffff` (-1). -/
theorem clz_spec (x : BitVec 32) :
    (x ≠ 0 → x >>> (31 - bitCountLane .leading x 0 0) = 1) ∧
      bitCountLane .leading 0 0 0 = 0xffffffff := by
  simp only [bitCountLane, bitCountZero]
  bv_decide

/-- CTZ of a nonzero word `x` is the position of its lowest set bit:
`x <<< (31 - ctz x) = 0x80000000`; it is CLZ of the bit-reversed word. -/
theorem ctz_spec (x : BitVec 32) :
    (x ≠ 0 → x <<< (31 - bitCountLane .trailing x 0 0) = 0x80000000) ∧
      bitCountLane .trailing x 0 0 = bitCountLane .leading x.reverse 0 0 := by
  simp only [bitCountLane, bitCountZero]
  bv_decide

/-- CLS is CLZ of the word XOR its arithmetic sign mask: one more than the number of redundant
sign bits for values other than 0 and -1, which give `0xffffffff`. -/
theorem cls_spec (x : BitVec 32) :
    bitCountLane .sign x 0 0 = bitCountLane .leading (x ^^^ x.sshiftRight 31) 0 0 ∧
      bitCountLane .sign 0xffffffff 0 0 = 0xffffffff := by
  simp only [bitCountLane, bitCountZero]
  bv_decide

/-- MBCNT_LO at lane `i < 32` counts the bits of A below `i`; at lane 0 it is B, and from lane 32
up it is BCNT. MBCNT_HI below lane 32 is B. -/
theorem mbcnt_spec (a b : BitVec 32) :
    bitCountLane .maskedLow a b 0 = b ∧ bitCountLane .maskedLow a b 40 = bitCountLane .population a b 0 ∧
      bitCountLane .maskedHigh a b 31 = b ∧
      bitCountLane .maskedHigh a b 33 = (a &&& 1) + b := by
  simp only [bitCountLane, prefixMask, bitPopulation]
  bv_decide

end RjArith.Int
