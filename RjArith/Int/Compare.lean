-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# Integer compares

`V_CMP_{LT,EQ,LE,GT,NE,GE}_{I,U}{16,32,64}` and the `V_CMPX` forms, Wave32 and Wave64, from
`src/compare/integer_compare.cpp` and the shared predicate helpers of `src/compare/predicate.h`,
at CPU level 0:

- `ComparePredicate` is upstream's `ComparePredicate` (all sixteen ISA predicate codes; the
  floating-point compares use the same enumeration) and `integerCompareResult` is
  `integer_compare_result`, the predicate's mask from the `less` and `equal` masks;
- `Int.Width` is the `Bits` template parameter; `laneOperand`, `laneValue` and `laneCompare` are
  one iteration of the baseline loop (`av`, `bv`, `av < bv`, `av == bv`) and `compareLanes` is
  the whole loop with its `& exec_mask`;
- `compareWave32` is `compare_wave32<Bits, Signed, Predicate>`: the DPP checks, validation, the
  empty-EXEC result 0, DPP8/DPP16 routing of A (`Dpp.route`, with its filtered EXEC), then the
  loop; `compareWave32Body` is the function for controls without DPP bits (the recursive call
  after routing);
- `compareWave64` is `compare_wave64`: validation with EXEC 0, the 64-bit single-lane shortcut
  (`compareSingleLane`), then `Dpp.wave64Halves` with `combine lo hi = hi ++ lo`.

**CMPX.** Upstream's `V_CMPX` entry points are the `V_CMP` entry points: same template, same
arguments. `d` receives the replacement EXEC mask, which the VM writes to EXEC; rj-arith writes
only `d`. `compareWave32_le_exec` and `compareWave64_le_exec` state that the mask never holds a
lane outside EXEC.

**Lemmas** (`bv_decide` for the per-lane and mask facts): each lane compares the selected operands
with `BitVec.slt`, `BitVec.ult` and `==` (`laneCompare_b16`, `laneCompare_b32`,
`laneCompare_b64`); EQ and NE do not depend on signedness, for lanes, masks and the Wave32 and
Wave64 kernels (`compareWave32_eq_signed`, `compareWave64_eq_signed`); NE, GE and GT are the EXEC
complements of EQ, LT and LE, LE is LT or EQ (`compareLanes_complement`); GT on `(a, b)` is LT on
`(b, a)` (`compareLanes_greater_swap`); signed order is unsigned order with flipped sign bits
(`slt_iff_ult_flip`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1276-1284 @ e74d2436
-/
namespace RjArith

/-- ISA predicate order: `false`, LT, EQ, LE, GT, NE (LG), GE, O, then the unordered forms 8..15,
each the complement of predicate `15 - p`. Integer compares use LT..GE (codes 1..6).
Upstream: emulation/rocjitsu/lib/arith/src/compare/predicate.h:12-30 @ e74d2436 -/
inductive ComparePredicate where
  | false
  | less
  | equal
  | lessEqual
  | greater
  | notEqual
  | greaterEqual
  | ordered
  | unordered
  | notGreaterEqual
  | notLessGreater
  | notGreater
  | notLessEqual
  | notEqualUnordered
  | notLess
  | true
  deriving DecidableEq, Repr

/-- The enumerator's value, `CompareFalse = 0` to `CompareTrue = 15`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/predicate.h:13-30 @ e74d2436 -/
def ComparePredicate.code : ComparePredicate → Nat
  | .false => 0
  | .less => 1
  | .equal => 2
  | .lessEqual => 3
  | .greater => 4
  | .notEqual => 5
  | .greaterEqual => 6
  | .ordered => 7
  | .unordered => 8
  | .notGreaterEqual => 9
  | .notLessGreater => 10
  | .notGreater => 11
  | .notLessEqual => 12
  | .notEqualUnordered => 13
  | .notLess => 14
  | .true => 15

/-- `integer_compare_result<Predicate, Mask>`: the predicate's mask from the `less` and `equal`
masks, bit by bit. Every predicate other than LT, EQ, LE, GT and NE yields `~less` (GE). The
Boolean overload (`bool` operands, bit 0 of a 32-bit mask) is the instance at one-bit masks
widened to 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/compare/predicate.h:36-59 @ e74d2436 -/
def integerCompareResult {w : Nat} (p : ComparePredicate) (less equal : BitVec w) : BitVec w :=
  match p with
  | .less => less
  | .equal => equal
  | .lessEqual => less ||| equal
  | .greater => ~~~(less ||| equal)
  | .notEqual => ~~~equal
  | _ => ~~~less

namespace Int

/-- Operand width of an integer compare, the `Bits` template parameter (16, 32 or 64).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:23 @ e74d2436 -/
inductive Width where
  | b16
  | b32
  | b64
  deriving DecidableEq, Repr

/-- `Bits`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:23 @ e74d2436 -/
def Width.bits : Width → Nat
  | .b16 => 16
  | .b32 => 32
  | .b64 => 64

/-- VGPRs per operand: one for 16 and 32 bits, a low/high pair for 64 bits (`words`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:171 @ e74d2436 -/
def Width.words : Width → Nat
  | .b64 => 2
  | _ => 1

theorem Width.words_pos (w : Width) : 0 < w.words := by
  cases w <;> decide

/-- Instruction bits accepted besides DPP (`known`): HIGH_A and HIGH_B for 16 bits, none
otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:34 @ e74d2436 -/
def Width.known : Width → BitVec 64
  | .b16 => aluHighA ||| aluHighB
  | _ => 0

/-- Bit `Bits - 1`, which signed compares flip (`1ULL << (Bits - 1)`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:90-93 @ e74d2436 -/
def Width.signBit : Width → BitVec 64
  | .b16 => 0x8000
  | .b32 => 0x80000000
  | .b64 => 0x8000000000000000

/-- One lane's operand as the baseline loop's `uint64_t`: the half of a 16-bit operand that
`high` (HIGH_A/HIGH_B) selects, the word of a 32-bit operand, `low | high << 32` of a 64-bit
operand. `v` holds the lane's word of each VGPR of the operand, VGPR 0 first.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:81-89 @ e74d2436 -/
def laneOperand : (w : Width) → Bool → Vector (BitVec 32) w.words → BitVec 64
  | .b16, high, v =>
    (if high then (v[0]'(by decide)).setWidth 64 >>> 16 else (v[0]'(by decide)).setWidth 64) &&&
      65535
  | .b32, _, v => (v[0]'(by decide)).setWidth 64
  | .b64, _, v => (v[0]'(by decide)).setWidth 64 ||| (v[1]'(by decide)).setWidth 64 <<< 32

/-- `av`/`bv` of the baseline loop: the lane's operand, with bit `Bits - 1` flipped for signed
compares, so that unsigned order on the result is the operand's signed order.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:81-93 @ e74d2436 -/
def laneValue (w : Width) (signed high : Bool) (v : Vector (BitVec 32) w.words) : BitVec 64 :=
  let x := laneOperand w high v
  if signed then x ^^^ w.signBit else x

/-- One iteration of the baseline loop: `(av < bv, av == bv)` for the lane words `a` and `b`;
HIGH_A and HIGH_B of `mode` select the 16-bit halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:80-96 @ e74d2436 -/
def laneCompare (w : Width) (signed : Bool) (mode : BitVec 64) (a b : Vector (BitVec 32) w.words) :
    Bool × Bool :=
  let av := laneValue w signed (mode &&& aluHighA != 0) a
  let bv := laneValue w signed (mode &&& aluHighB != 0) b
  (av.ult bv, av == bv)

/-- The baseline loop over the 32 lanes of a Wave32 and its EXEC mask: the `less` and `equal`
masks of every lane (active or not), the predicate's mask (`integerCompareResult`), `& exec`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:74-97 @ e74d2436 -/
def compareLanes (w : Width) (signed : Bool) (p : ComparePredicate) (mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) : BitVec 32 :=
  let lane (i : Fin 32) : Bool × Bool :=
    laneCompare w signed mode (a.map fun v => v[i]) (b.map fun v => v[i])
  integerCompareResult p (laneMask fun i => (lane i).1) (laneMask fun i => (lane i).2) &&& exec

/-- `compare_wave32` for controls without DPP bits (`mode >> 32 == 0`), as the top-level call
and as the recursive call after DPP routing: validate the low 32 bits of `mode` (all bits other
than HIGH_A/HIGH_B for 16 bits are rejected), an empty EXEC gives 0, otherwise the baseline loop.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:34-41,74-98 @ e74d2436 -/
def compareWave32Body (w : Width) (signed : Bool) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32) := do
  validate flags ((mode &&& 0xffffffff) &&& ~~~w.known)
  if exec == 0 then return 0
  return compareLanes w signed p mode exec a b

/-- `compare_wave32<Bits, Signed, Predicate>`: the lane mask `d` of one Wave32. With any of
`mode` bits 32..63 set: 64-bit compares reject DPP, other compares need a DPP8 or DPP16 bit and
a valid descriptor (`INVALID_FLAGS` otherwise); then the low 32 bits of `mode` are validated, an
empty EXEC gives 0, and DPP8/DPP16 route A (`Dpp.route`: DPP16 filters EXEC; filtered bits are 0)
before the loop runs with the low 32 bits of `mode` (`compareWave32Body`). B stays in its lane.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:21-99 @ e74d2436 -/
def compareWave32 (w : Width) (signed : Bool) (p : ComparePredicate) (flags mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) : Except RjError (BitVec 32) :=
  if mode >>> 32 == 0 then compareWave32Body w signed p flags mode exec a b
  else do
    if w == .b64 then throw .invalidFlags
    if mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then throw .invalidFlags
    validate flags ((mode &&& 0xffffffff) &&& ~~~w.known)
    if exec == 0 then return 0
    let (source, exec) := Dpp.route exec mode (a[0]'w.words_pos)
    compareWave32Body w signed p flags (mode &&& 0xffffffff) exec (a.set 0 source w.words_pos) b

/-- `__builtin_ctzll` of a nonzero mask: the index of its lowest set bit (64 for 0, which the
caller excludes).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:115 @ e74d2436 -/
def lowestLane (x : BitVec 64) : Nat :=
  ((List.range 64).find? fun i => x.getLsbD i).getD 64

/-- `compare_wave64`'s single-lane shortcut (64-bit compares, EXEC with exactly one bit): compare
the operands of the EXEC lane (`integer_compare_result` on Booleans, bit 0) and return EXEC when
the predicate holds, else 0.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:113-127 @ e74d2436 -/
def compareSingleLane (w : Width) (signed : Bool) (p : ComparePredicate) (exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : BitVec 64 :=
  let lane := lowestLane exec
  let x := laneValue w signed false (a.map fun v => v.lane lane)
  let y := laneValue w signed false (b.map fun v => v.lane lane)
  let r : BitVec 32 :=
    integerCompareResult p ((BitVec.ofBool (x.ult y)).setWidth 32) ((BitVec.ofBool (x == y)).setWidth 32)
  if r &&& 1 != 0 then exec else 0

/-- `compare_wave64<Bits, Signed, Predicate>`: validate all controls with one EXEC-0 Wave32 run;
for 64-bit compares with exactly one EXEC bit, the single-lane shortcut; otherwise
`Dpp.wave64Halves` (an empty EXEC gives 0; the low then the high half run `compareWave32` with
their own two DPP16 rows and EXEC half; `d = hi ++ lo`). Upstream skips a half whose EXEC half is
0, which leaves its mask 0; the template runs it with EXEC 0, which gives the same 0 because the
half's controls validate like the full controls (`compareWave32_halfWaveFlags_empty`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:101-189 @ e74d2436 -/
def compareWave64 (w : Width) (signed : Bool) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64) :=
  let run (h : Nat) (mode : BitVec 64) (exec : BitVec 32) : Except RjError (BitVec 32) :=
    compareWave32 w signed p flags mode exec (a.map fun v => v.half h) (b.map fun v => v.half h)
  if w == .b64 && exec != 0 && exec &&& (exec - 1) == 0 then do
    let _ ← run 0 mode 0
    return compareSingleLane w signed p exec a b
  else Dpp.wave64Halves exec mode 0 run fun lo hi => hi ++ lo

end Int
end RjArith
