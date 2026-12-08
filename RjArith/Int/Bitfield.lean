-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Bitfields

`V_BFE_U32`, `V_BFE_I32`, `V_BFI_B32`, `V_BFM_B32`, `V_BFREV_B32`, `V_ALIGNBIT_B32`,
`V_ALIGNBYTE_B32`, `V_PERM_B32` and the uniform-selector `V_PERM_B32` helpers from
`src/integer/bitfield.cpp` at CPU level 0. `bitfieldLane` is `evaluate<Op>` (one lane),
`bitfield` the Wave32 template `bitfield<Op>` (DPP routing of A, HIGH_C for the align forms,
EXEC), `bitfieldWave64` the Wave64 template `bitfield_wave64<Op>`, and `permUniform`/
`permUniformWave64` the `perm_b32_uniform<Lanes>` helper (element arrays instead of VGPR lists,
one selector for every lane).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:44-65,932-967,1115-1132 @ e74d2436
-/
namespace RjArith.Int

/-- `rocjitsu::arith::Bitfield`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.h:14-24 @ e74d2436 -/
inductive BitfieldOp where
  | extractUnsigned
  | extractSigned
  | alignBit
  | alignByte
  | permute
  | insert
  | mask
  | reverse
  deriving DecidableEq, Repr

/-- The align forms, which accept HIGH_C (the count in C's high half).
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:82-84 @ e74d2436 -/
def BitfieldOp.isAlign : BitfieldOp → Bool
  | .alignBit | .alignByte => true
  | _ => false

/-- The operation reads B (all but BFREV); otherwise upstream's null `bp` reads as zero.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:91-94 @ e74d2436 -/
def BitfieldOp.readsB : BitfieldOp → Bool
  | .reverse => false
  | _ => true

/-- The operation reads C (all but BFREV and BFM); otherwise upstream's null `cp` reads as zero.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:95-97 @ e74d2436 -/
def BitfieldOp.readsC : BitfieldOp → Bool
  | .reverse | .mask => false
  | _ => true

/-- `bit_reverse<uint32_t>`: swap adjacent bits, pairs, nibbles, bytes, then halves
(`bitReverse_eq_reverse`: this is `BitVec.reverse`).
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:87-104 @ e74d2436 -/
def bitReverse (x : BitVec 32) : BitVec 32 :=
  let x := ((x >>> 1) &&& 0x55555555) ||| ((x &&& 0x55555555) <<< 1)
  let x := ((x >>> 2) &&& 0x33333333) ||| ((x &&& 0x33333333) <<< 2)
  let x := ((x >>> 4) &&& 0x0f0f0f0f) ||| ((x &&& 0x0f0f0f0f) <<< 4)
  let x := ((x >>> 8) &&& 0x00ff00ff) ||| ((x &&& 0x00ff00ff) <<< 8)
  (x >>> 16) ||| (x <<< 16)

/-- `bit_reverse<uint64_t>`: the same swaps, then the halfword pairs and the words.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:88-104 @ e74d2436 -/
def bitReverse64 (x : BitVec 64) : BitVec 64 :=
  let m1 : BitVec 64 := 0x5555555555555555
  let m2 : BitVec 64 := 0x3333333333333333
  let m4 : BitVec 64 := 0x0f0f0f0f0f0f0f0f
  let m8 : BitVec 64 := 0x00ff00ff00ff00ff
  let x := ((x >>> 1) &&& m1) ||| ((x &&& m1) <<< 1)
  let x := ((x >>> 2) &&& m2) ||| ((x &&& m2) <<< 2)
  let x := ((x >>> 4) &&& m4) ||| ((x &&& m4) <<< 4)
  let x := ((x >>> 8) &&& m8) ||| ((x &&& m8) <<< 8)
  let m16 : BitVec 64 := 0x0000ffff0000ffff
  let x := ((x >>> 16) &&& m16) ||| ((x &&& m16) <<< 16)
  (x >>> 32) ||| (x <<< 32)

/-- One byte of `V_PERM_B32`: selectors 0..7 pick a byte of `source = A:B` (B low), 8..11 fill
with the sign bit of halfword `selector - 8` (bit `16 (selector - 8) + 15`), 12 gives `0x00`,
13..255 give `0xff`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:45-56 @ e74d2436 -/
def permByte (source : BitVec 64) (selector : BitVec 8) : BitVec 8 :=
  if selector < 8 then (source >>> (selector.setWidth 64 * 8)).setWidth 8
  else if selector < 12 then
    if (source >>> ((selector - 8).setWidth 64 * 16 + 15)) &&& 1 != 0 then 0xff else 0
  else if selector == 12 then 0 else 0xff

/-- `V_PERM_B32` on one lane: byte `k` of the result is `permByte (A:B)` of byte `k` of C.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:41-58 @ e74d2436 -/
def perm (a b c : BitVec 32) : BitVec 32 :=
  let source := a ++ b
  permByte source (c.extractLsb' 24 8) ++ permByte source (c.extractLsb' 16 8) ++
    permByte source (c.extractLsb' 8 8) ++ permByte source (c.extractLsb' 0 8)

/-- `evaluate<Op>`: one lane.
- BFE: offset `B & 31`, width `C & 31`; the signed form sign-extends A before extracting (fields
  crossing bit 31 take copies of A's sign bit, the inherited model) and then the field;
- ALIGNBIT/ALIGNBYTE: the low word of `(A:B) >> shift`, shift `C & 31` or `(C & 3) * 8`;
- BFI: `(A & B) | (~A & C)`; BFM: `((1 << (A & 31)) - 1) << (B & 31)`; BFREV: `bitReverse`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:19-68 @ e74d2436 -/
def bitfieldLane (op : BitfieldOp) (a b c : BitVec 32) : BitVec 32 :=
  match op with
  | .extractUnsigned => (a >>> (b &&& 31)) &&& (((1 : BitVec 32) <<< (c &&& 31)) - 1)
  | .extractSigned =>
    let width := c &&& 31
    let fieldMask := ((1 : BitVec 32) <<< width) - 1
    let sign := 0 - (a >>> 31)
    let field := (((a ^^^ sign) >>> (b &&& 31)) ^^^ sign) &&& fieldMask
    let signBit := ((1 : BitVec 32) <<< width) >>> 1
    (field ^^^ signBit) - signBit
  | .alignBit => ((a ++ b) >>> (c &&& 31).setWidth 64).setWidth 32
  | .alignByte => ((a ++ b) >>> ((c &&& 3) * 8).setWidth 64).setWidth 32
  | .permute => perm a b c
  | .insert => (a &&& b) ||| (~~~a &&& c)
  | .mask => (((1 : BitVec 32) <<< (a &&& 31)) - 1) <<< (b &&& 31)
  | .reverse => bitReverse a

/-- `bitfield<Op>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of `mode` may
hold CLAMP (ignored) and, for the align forms, HIGH_C (the count is C's high half); an empty EXEC
changes nothing; active lanes get `bitfieldLane`. Sources the operation does not read are zero.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:70-144 @ e74d2436 -/
def bitfield (op : BitfieldOp) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~(aluClamp ||| (if op.isAlign then aluHighC else 0)))
    if exec == 0 then return d
    let sc : Nat := if op.isAlign && mode &&& aluHighC != 0 then 16 else 0
    return Vgpr.mapExec exec d fun i =>
      bitfieldLane op a[i] (if op.readsB then b[i] else 0) (if op.readsC then c[i] >>> sc else 0)

/-- `bitfield_wave64<Op>`: validate all controls with EXEC 0, keep the destination for an empty
EXEC, then run `bitfield` on the low and the high 32 lanes, each half with its own two DPP16 rows
(`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:146-181 @ e74d2436 -/
def bitfieldWave64 (op : BitfieldOp) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => bitfield op flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The full-EXEC fast path of `perm_b32_uniform`: selector `0x07060302` packs the high halves
(`(A & 0xffff0000) | (B >> 16)`), selector `0x05040100` the low halves (`(A << 16) | (B & 0xffff)`);
`permPackHalves_eq_perm` shows it equals `perm` for both selectors.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:210-218 @ e74d2436 -/
def permPackHalves (high : Bool) (a b : BitVec 32) : BitVec 32 :=
  if high then (a &&& 0xffff0000) ||| (b >>> 16) else (a <<< 16) ||| (b &&& 0xffff)

/-- The common part of `perm_b32_uniform<Lanes>`: resolve Compatibility to strict and validate
`flags` with no instruction bits; an empty EXEC changes nothing; a full EXEC with one of the two
half-packing selectors writes every lane by `permPackHalves`; otherwise `general` runs the PERM
template with `instruction_flags` 0 and the selector in every lane of C. Returns the resolved
flags for `general`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:183-232 @ e74d2436 -/
def permUniformWith {n : Nat} (flags : BitVec 64) (exec : BitVec n) (d a b : Vgpr n)
    (selector : BitVec 32) (general : BitVec 64 → Vgpr n → Except RjError (Vgpr n)) :
    Except RjError (Vgpr n) := do
  let flags := resolveCompatibility flags semStrict
  validate flags 0
  if exec == 0 then return d
  let high := selector == 0x07060302
  if exec == BitVec.allOnes n && (high || selector == 0x05040100) then
    return Vector.ofFn fun i => permPackHalves high a[i] b[i]
  general flags (Vector.replicate n selector)

/-- `perm_b32_uniform<32>`: `permUniformWith` around the Wave32 PERM template.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:183-232,427-430 @ e74d2436 -/
def permUniform (flags : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) (selector : BitVec 32) :
    Except RjError (Vgpr 32) :=
  permUniformWith flags exec d a b selector fun flags c => bitfield .permute flags 0 exec d a b c

/-- `perm_b32_uniform<64>`: `permUniformWith` around the Wave64 PERM template.
Upstream: emulation/rocjitsu/lib/arith/src/integer/bitfield.cpp:183-232,432-435 @ e74d2436 -/
def permUniformWave64 (flags : BitVec 64) (exec : BitVec 64) (d a b : Vgpr 64)
    (selector : BitVec 32) : Except RjError (Vgpr 64) :=
  permUniformWith flags exec d a b selector fun flags c =>
    bitfieldWave64 .permute flags 0 exec d a b c

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- The SWAR bit reversal is `BitVec.reverse`, and an involution. -/
theorem bitReverse_eq_reverse (x : BitVec 32) :
    bitReverse x = x.reverse ∧ bitReverse (bitReverse x) = x := by
  simp only [bitReverse]
  bv_decide

/-- Only the low five bits of BFE's offset and width matter; a zero width gives zero. -/
theorem bfe_mask (a b c : BitVec 32) :
    bitfieldLane .extractUnsigned a (b &&& 31) (c &&& 31) = bitfieldLane .extractUnsigned a b c ∧
      bitfieldLane .extractSigned a (b &&& 31) (c &&& 31) = bitfieldLane .extractSigned a b c ∧
      bitfieldLane .extractUnsigned a b 0 = 0 ∧ bitfieldLane .extractSigned a b 0 = 0 := by
  simp only [bitfieldLane]
  bv_decide

/-- Unsigned BFE is the shifted source masked by BFM of the width. -/
theorem bfe_u32_eq_bfm (a b c : BitVec 32) :
    bitfieldLane .extractUnsigned a b c = (a >>> (b &&& 31)) &&& bitfieldLane .mask c 0 0 := by
  simp only [bitfieldLane]
  bv_decide

/-- A field inside the word (`offset + width ≤ 32`, width nonzero) extracts as the usual
shift pair: unsigned `(a << (32 - o - w)) >> (32 - w)`, signed with an arithmetic right shift. -/
theorem bfe_shift_pair (a b c : BitVec 32) (hw : c &&& 31 ≠ 0)
    (hfit : (b &&& 31) + (c &&& 31) ≤ 32) :
    bitfieldLane .extractUnsigned a b c =
        (a <<< (32 - (b &&& 31) - (c &&& 31))) >>> (32 - (c &&& 31)) ∧
      bitfieldLane .extractSigned a b c =
        (a <<< (32 - (b &&& 31) - (c &&& 31))).sshiftRight' (32 - (c &&& 31)) := by
  simp only [bitfieldLane]
  bv_decide

/-- Signed BFE of the low byte or halfword is sign extension. -/
theorem bfe_i32_sext (a : BitVec 32) :
    bitfieldLane .extractSigned a 0 8 = (a.setWidth 8).signExtend 32 ∧
      bitfieldLane .extractSigned a 16 16 = (a.extractLsb' 16 16).signExtend 32 := by
  simp only [bitfieldLane]
  bv_decide

/-- The inherited signed BFE: a field crossing bit 31 reads copies of A's sign bit above it
(`a.sshiftRight' offset`, then the low `width` bits sign-extended). -/
theorem bfe_i32_crossing (a b c : BitVec 32) (hw : c &&& 31 ≠ 0) :
    bitfieldLane .extractSigned a b c =
      ((a.sshiftRight' (b &&& 31)) <<< (32 - (c &&& 31))).sshiftRight' (32 - (c &&& 31)) := by
  simp only [bitfieldLane]
  bv_decide

/-- BFI is a bitwise select; with a BFM mask it inserts `w` bits of B at offset `o` into C, and
it equals the XOR form `c ^ ((b ^ c) & m)` that combines produce. -/
theorem bfi_spec (m b c w o : BitVec 32) :
    bitfieldLane .insert m b c = c ^^^ ((b ^^^ c) &&& m) ∧ bitfieldLane .insert m b b = b ∧
      bitfieldLane .insert (bitfieldLane .mask w o 0) b c =
        (b &&& ((((1 : BitVec 32) <<< (w &&& 31)) - 1) <<< (o &&& 31))) |||
          (c &&& ~~~((((1 : BitVec 32) <<< (w &&& 31)) - 1) <<< (o &&& 31))) := by
  simp only [bitfieldLane]
  bv_decide

/-- BFM of a zero width is zero, and only the low five bits of both counts matter. -/
theorem bfm_spec (a b : BitVec 32) :
    bitfieldLane .mask 0 b 0 = 0 ∧
      bitfieldLane .mask (a &&& 31) (b &&& 31) 0 = bitfieldLane .mask a b 0 := by
  simp only [bitfieldLane]
  bv_decide

/-- ALIGNBIT with a zero shift is B; with A = B it is a rotate right by `C & 31`; it is the
funnel `(b >> n) | (a << (32 - n))`; only `C & 31` matters; ALIGNBYTE is ALIGNBIT by
`(C & 3) * 8`. -/
theorem alignbit_spec (a b c : BitVec 32) :
    bitfieldLane .alignBit a b 0 = b ∧ bitfieldLane .alignBit a b 32 = b ∧
      bitfieldLane .alignBit a a c = (a >>> (c &&& 31)) ||| (a <<< (32 - (c &&& 31))) ∧
      bitfieldLane .alignBit a b c = (b >>> (c &&& 31)) ||| (a <<< (32 - (c &&& 31))) ∧
      bitfieldLane .alignBit a b (c &&& 31) = bitfieldLane .alignBit a b c ∧
      bitfieldLane .alignByte a b c = bitfieldLane .alignBit a b ((c &&& 3) * 8) := by
  simp only [bitfieldLane]
  bv_decide

/-- PERM selectors: `0x07060504` is A, `0x03020100` is B, `0x00010203` byte-swaps B,
`0x0c0c0c0c` is zero and `0x0d0d0d0d` all ones. -/
theorem perm_selectors (a b : BitVec 32) :
    perm a b 0x07060504 = a ∧ perm a b 0x03020100 = b ∧
      perm a b 0x00010203 =
        (b.extractLsb' 0 8 ++ b.extractLsb' 8 8 ++ b.extractLsb' 16 8 ++ b.extractLsb' 24 8) ∧
      perm a b 0x0c0c0c0c = 0 ∧ perm a b 0x0d0d0d0d = 0xffffffff := by
  simp only [perm, permByte]
  bv_decide

/-- The fast path of `perm_b32_uniform` agrees with `perm` for its two selectors. -/
theorem permPackHalves_eq_perm (a b : BitVec 32) :
    permPackHalves true a b = perm a b 0x07060302 ∧
      permPackHalves false a b = perm a b 0x05040100 := by
  simp only [permPackHalves, perm, permByte]
  bv_decide

end RjArith.Int
