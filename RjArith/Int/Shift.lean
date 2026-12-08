-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Shifts

The reversed-operand shifts `V_LSHLREV_B32/B64`, `V_LSHRREV_B32/B64`, `V_ASHRREV_I32/I64` (A is
the count, B the value) from `src/integer/shift.cpp`, and the saturating byte packs
`V_ASHR_PK_U8_I32`/`V_ASHR_PK_I8_I32` from `src/integer/byte_shift.cpp`, at CPU level 0.

- `shiftLane32`/`shiftLane64` are one lane of `shift<Bits, Op>`: the count is `A & (Bits - 1)`;
  arithmetic shifts complement negative values around a logical shift, as upstream does
  (`shiftLane32_ashr`, `shiftLane64_ashr`: this is `sshiftRight`);
- `shift32` is the Wave32 template `shift<32, Op>` (DPP routes the count A), `shift64` is
  `shift<64, Op>` (two-VGPR value and destination; any DPP bit is `INVALID_FLAGS`), and
  `shift32Wave64`/`shift64Wave64` the Wave64 template `shift_wave64<Bits, Op>`;
- `ashrPkLane` is one lane of `pack<Signed>`, `ashrPk` its Wave32 template and `ashrPkWave64`
  `pack_wave64<Signed>`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:258-275,908-931,1136-1151 @ e74d2436
-/
namespace RjArith.Int

/-- `rocjitsu::arith::Shift`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.h:14 @ e74d2436 -/
inductive ShiftOp where
  | left
  | logicalRight
  | arithmeticRight
  deriving DecidableEq, Repr

/-- One lane of `shift<32, Op>`: shift `value` by `count & 31`. The arithmetic shift complements
a negative value around a logical shift (`((value ^ sign) >> count) ^ sign`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:61-85 @ e74d2436 -/
def shiftLane32 (op : ShiftOp) (count value : BitVec 32) : BitVec 32 :=
  let n := count &&& 31
  match op with
  | .left => value <<< n
  | .logicalRight => value >>> n
  | .arithmeticRight =>
    let sign : BitVec 32 := if value >>> 31 != 0 then 0xffffffff else 0
    ((value ^^^ sign) >>> n) ^^^ sign

/-- One lane of `shift<64, Op>`: shift the 64-bit `value` (B's VGPR 1 high, VGPR 0 low) by
`count & 63`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:61-85 @ e74d2436 -/
def shiftLane64 (op : ShiftOp) (count : BitVec 32) (value : BitVec 64) : BitVec 64 :=
  let n : BitVec 64 := (count &&& 63).setWidth 64
  match op with
  | .left => value <<< n
  | .logicalRight => value >>> n
  | .arithmeticRight =>
    let sign : BitVec 64 := if value >>> 63 != 0 then 0xffffffffffffffff else 0
    ((value ^^^ sign) >>> n) ^^^ sign

/-- `shift<32, Op>` on one Wave32: DPP routes the count A (`Dpp.dispatch`); the low 32 bits of
`mode` may hold only CLAMP (ignored); an empty EXEC changes nothing; active lanes get
`shiftLane32` of their count and value.
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:18-94 @ e74d2436 -/
def shift32 (op : ShiftOp) (flags mode : BitVec 64) (exec : BitVec 32) (d a b : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~aluClamp)
    if exec == 0 then return d
    return Vgpr.mapExec exec d fun i => shiftLane32 op a[i] b[i]

/-- `shift<64, Op>` on one Wave32 (and the identical check of the 64-bit entry points before
it): any of `instruction_flags` bits 32..63 (DPP) is `INVALID_FLAGS`; then CLAMP only; an empty
EXEC changes nothing; active lanes get `shiftLane64` of the count A and the two-VGPR value B,
written to the two VGPRs of D (low word to VGPR 0).
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:18-94,176-179 @ e74d2436 -/
def shift64 (op : ShiftOp) (flags mode : BitVec 64) (exec : BitVec 32) (d : Vector (Vgpr 32) 2)
    (a : Vgpr 32) (b : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  if mode >>> 32 != 0 then throw .invalidFlags
  validate flags (mode &&& ~~~aluClamp)
  if exec == 0 then return d
  let r (i : Fin 32) : BitVec 64 := shiftLane64 op a[i] (b[1][i] ++ b[0][i])
  return #v[Vgpr.mapExec exec d[0] fun i => (r i).extractLsb' 0 32,
    Vgpr.mapExec exec d[1] fun i => (r i).extractLsb' 32 32]

/-- `shift_wave64<32, Op>`: validate all controls with EXEC 0, keep the destination for an empty
EXEC, then run `shift32` on the low and the high 32 lanes, each half with its own two DPP16 rows
(`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:96-127 @ e74d2436 -/
def shift32Wave64 (op : ShiftOp) (flags mode exec : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => shift32 op flags mode exec (d.half h) (a.half h) (b.half h))
    Vgpr.ofHalves

/-- The Wave64 64-bit shifts: the entry point rejects DPP bits, then `shift_wave64<64, Op>` runs
`shift64` on the two halves of every VGPR (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/shift.cpp:96-127,257-260 @ e74d2436 -/
def shift64Wave64 (op : ShiftOp) (flags mode exec : BitVec 64) (d : Vector (Vgpr 64) 2)
    (a : Vgpr 64) (b : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) := do
  if mode >>> 32 != 0 then throw .invalidFlags
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      shift64 op flags mode exec (d.map (·.half h)) (a.half h) (b.map (·.half h)))
    (fun lo hi => Vector.ofFn fun r => Vgpr.ofHalves lo[r] hi[r])

/-! ## Saturating byte packs (`byte_shift.cpp`) -/

/-- `rocjitsu::arith::clamp` on signed 32-bit values: `low` below it, `high` above it.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:37-40 @ e74d2436 -/
def clampSigned (x low high : BitVec 32) : BitVec 32 :=
  if x.slt low then low else if high.slt x then high else x

/-- One lane of `pack<Signed>`: shift A and B arithmetically by `C & 31`, saturate each to a
signed (`[-128, 127]`) or unsigned (`[0, 255]`) byte, and pack them (A's byte low).
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:52-57 @ e74d2436 -/
def ashrPkLane (signed : Bool) (a b c : BitVec 32) : BitVec 16 :=
  let n := c &&& 31
  let low : BitVec 32 := if signed then 0xffffff80 else 0
  let high : BitVec 32 := if signed then 127 else 255
  let sat (v : BitVec 32) : BitVec 8 := (clampSigned (v.sshiftRight' n) low high).setWidth 8
  sat b ++ sat a

/-- `pack<Signed>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of `mode` may
hold HIGH_D and CLAMP (ignored); an empty EXEC changes nothing; active lanes write the packed
bytes to the HIGH_D-selected half of D and keep the other half.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:19-66 @ e74d2436 -/
def ashrPk (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~(aluHighD ||| aluClamp))
    if exec == 0 then return d
    let sd : Nat := if mode &&& aluHighD != 0 then 16 else 0
    let keep := ~~~((0xffff : BitVec 32) <<< sd)
    return Vgpr.mapExec exec d fun i =>
      (d[i] &&& keep) ||| ((ashrPkLane signed a[i] b[i] c[i]).setWidth 32 <<< sd)

/-- `pack_wave64<Signed>`: the Wave64 template (`Dpp.wave64Halves`) around `ashrPk`.
Upstream: emulation/rocjitsu/lib/arith/src/integer/byte_shift.cpp:68-97 @ e74d2436 -/
def ashrPkWave64 (signed : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      ashrPk signed flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-! ## Lane lemmas (all inputs, by `bv_decide`) -/

/-- Only the low five bits of the count matter: masking it, or adding 32, changes nothing. -/
theorem shiftLane32_count_mask (op : ShiftOp) (a b : BitVec 32) :
    shiftLane32 op (a &&& 31) b = shiftLane32 op a b ∧
      shiftLane32 op (a + 32) b = shiftLane32 op a b := by
  cases op <;> simp only [shiftLane32] <;> bv_decide

/-- The three 32-bit shifts are `<<<`, `>>>` and `sshiftRight'` by `A & 31`. -/
theorem shiftLane32_eq (a b : BitVec 32) :
    shiftLane32 .left a b = b <<< (a &&& 31) ∧ shiftLane32 .logicalRight a b = b >>> (a &&& 31) ∧
      shiftLane32 .arithmeticRight a b = b.sshiftRight' (a &&& 31) := by
  simp only [shiftLane32]
  bv_decide

/-- The arithmetic right shift by 31 is the sign mask. -/
theorem shiftLane32_ashr_31 (b : BitVec 32) :
    shiftLane32 .arithmeticRight 31 b = (if b.getLsbD 31 then 0xffffffff else 0) := by
  simp only [shiftLane32]
  bv_decide

/-- Only the low six bits of the 64-bit count matter. -/
theorem shiftLane64_count_mask (op : ShiftOp) (a : BitVec 32) (v : BitVec 64) :
    shiftLane64 op (a &&& 63) v = shiftLane64 op a v ∧
      shiftLane64 op (a + 64) v = shiftLane64 op a v := by
  cases op <;> simp only [shiftLane64] <;> bv_decide

/-- The three 64-bit shifts are `<<<`, `>>>` and `sshiftRight'` by `A & 63`. -/
theorem shiftLane64_eq (a : BitVec 32) (v : BitVec 64) :
    shiftLane64 .left a v = v <<< (a &&& 63).setWidth 64 ∧
      shiftLane64 .logicalRight a v = v >>> (a &&& 63).setWidth 64 ∧
      shiftLane64 .arithmeticRight a v = v.sshiftRight' ((a &&& 63).setWidth 64) := by
  simp only [shiftLane64]
  bv_decide

/-- A 64-bit left shift by less than 32 is the funnel of the two words: high word
`(hi << n) | (lo >> (32 - n))` (zero contribution for `n = 0`), low word `lo << n`. -/
theorem shiftLane64_left_words (a hi lo : BitVec 32) (h : a &&& 63 < 32) :
    (shiftLane64 .left a (hi ++ lo)).extractLsb' 0 32 = lo <<< (a &&& 31) ∧
      (shiftLane64 .left a (hi ++ lo)).extractLsb' 32 32 =
        (hi <<< (a &&& 31)) ||| (lo >>> (32 - (a &&& 31))) := by
  simp only [shiftLane64]
  bv_decide

/-- The unsigned byte pack of in-range values shifted by zero is the identity on the two low
bytes; the signed pack saturates to `[-128, 127]`. -/
theorem ashrPkLane_identity (a b : BitVec 32) (ha : a < 256) (hb : b < 256) :
    ashrPkLane false a b 0 = (b.setWidth 8 ++ a.setWidth 8) := by
  simp only [ashrPkLane, clampSigned]
  bv_decide

/-- Each signed packed byte, read as a signed byte, is the shifted source clamped to the byte
range. -/
theorem ashrPkLane_signed_low (a b c : BitVec 32) :
    ((ashrPkLane true a b c).extractLsb' 0 8).signExtend 32 =
      clampSigned (a.sshiftRight' (c &&& 31)) 0xffffff80 127 := by
  simp only [ashrPkLane, clampSigned]
  bv_decide

end RjArith.Int
