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
  one iteration of the baseline loop (`av`, `bv`, `av < bv`, `av == bv`) on the lane's words
  (`laneWord`), and `compareLanes` is the whole loop with its `& exec_mask`;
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
(`slt_iff_ult_flip`). Wave64 halves with an empty EXEC give 0 whenever the full controls validate
(`compareWave32_half_empty`), so `Dpp.wave64Halves` agrees with upstream's skipped halves.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h:1276-1284 @ e74d2436
-/
namespace RjArith

/-- ISA predicate order: F (`alwaysFalse`), LT, EQ, LE, GT, NE (LG), GE, O, then the unordered
forms 8..15 (U ... T, `alwaysTrue`), each the complement of predicate `15 - p`. Integer compares
use LT..GE (codes 1..6). `CompareFalse`/`CompareTrue` are `alwaysFalse`/`alwaysTrue`, so that
`.false`/`.true` keep meaning the `Bool` literals.
Upstream: emulation/rocjitsu/lib/arith/src/compare/predicate.h:12-30 @ e74d2436 -/
inductive ComparePredicate where
  | alwaysFalse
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
  | alwaysTrue
  deriving DecidableEq, Repr

/-- The enumerator's value, `CompareFalse = 0` to `CompareTrue = 15`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/predicate.h:13-30 @ e74d2436 -/
def ComparePredicate.code : ComparePredicate → Nat
  | .alwaysFalse => 0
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
  | .alwaysTrue => 15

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

/-- Word `r` of lane `i` of a multi-VGPR operand (`a[r][lane]`), 0 past the last VGPR or lane.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:81,87-88 @ e74d2436 -/
def laneWord {n k : Nat} (a : Vector (Vgpr n) k) (r i : Nat) : BitVec 32 :=
  if h : r < k then a[r].lane i else 0

/-- One lane's operand as the baseline loop's `uint64_t`, from the lane's words `lo` (VGPR 0) and
`hi` (VGPR 1, read only for 64 bits): the half of a 16-bit operand that `high` (HIGH_A/HIGH_B)
selects, the word of a 32-bit operand, `lo | hi << 32` of a 64-bit operand.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:81-89 @ e74d2436 -/
def laneOperand (w : Width) (high : Bool) (lo hi : BitVec 32) : BitVec 64 :=
  match w with
  | .b16 => (if high then lo.setWidth 64 >>> 16 else lo.setWidth 64) &&& 65535
  | .b32 => lo.setWidth 64
  | .b64 => lo.setWidth 64 ||| hi.setWidth 64 <<< 32

/-- `av`/`bv` of the baseline loop: the lane's operand, with bit `Bits - 1` flipped for signed
compares, so that unsigned order on the result is the operand's signed order.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:81-93 @ e74d2436 -/
def laneValue (w : Width) (signed high : Bool) (lo hi : BitVec 32) : BitVec 64 :=
  let x := laneOperand w high lo hi
  if signed then x ^^^ w.signBit else x

/-- One iteration of the baseline loop: `(av < bv, av == bv)` for the lane words of A (`a0`,
`a1`) and B (`b0`, `b1`); HIGH_A and HIGH_B of `mode` select the 16-bit halves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:80-96 @ e74d2436 -/
def laneCompare (w : Width) (signed : Bool) (mode : BitVec 64) (a0 a1 b0 b1 : BitVec 32) :
    Bool × Bool :=
  let av := laneValue w signed (mode &&& aluHighA != 0) a0 a1
  let bv := laneValue w signed (mode &&& aluHighB != 0) b0 b1
  (av.ult bv, av == bv)

/-- The baseline loop over the 32 lanes of a Wave32 and its EXEC mask: the `less` and `equal`
masks of every lane (active or not), the predicate's mask (`integerCompareResult`), `& exec`.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:74-97 @ e74d2436 -/
def compareLanes (w : Width) (signed : Bool) (p : ComparePredicate) (mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) : BitVec 32 :=
  let lane (i : Fin 32) : Bool × Bool :=
    laneCompare w signed mode (laneWord a 0 i) (laneWord a 1 i) (laneWord b 0 i) (laneWord b 1 i)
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
  else if w == .b64 then .error .invalidFlags
  else if mode &&& (dpp8 ||| dpp16) == 0 || !Dpp.valid mode then .error .invalidFlags
  else do
    validate flags ((mode &&& 0xffffffff) &&& ~~~w.known)
    if exec == 0 then return 0
    let routed := Dpp.route exec mode (a[0]'w.words_pos)
    compareWave32Body w signed p flags (mode &&& 0xffffffff) routed.2
      (a.set 0 routed.1 w.words_pos) b

/-- `__builtin_ctzll` of a nonzero mask: the index of its lowest set bit (64 for 0, which the
caller excludes).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:115 @ e74d2436 -/
def lowestLane (x : BitVec 64) : Nat :=
  ((List.range 64).find? fun i => x.getLsbD i).getD 64

/-- `compare_wave64`'s single-lane shortcut, which upstream has only for 64-bit compares (EXEC with
exactly one bit): compare the 64-bit operands of the EXEC lane (`a[0]` low, `a[1]` high words;
`integer_compare_result` on Booleans, bit 0) and return EXEC when the predicate holds, else 0.
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:113-127 @ e74d2436 -/
def compareSingleLane (signed : Bool) (p : ComparePredicate) (exec : BitVec 64) {k : Nat}
    (a b : Vector (Vgpr 64) k) : BitVec 64 :=
  let lane := lowestLane exec
  let x := laneValue .b64 signed false (laneWord a 0 lane) (laneWord a 1 lane)
  let y := laneValue .b64 signed false (laneWord b 0 lane) (laneWord b 1 lane)
  let r : BitVec 32 :=
    integerCompareResult p ((BitVec.ofBool (x.ult y)).setWidth 32)
      ((BitVec.ofBool (x == y)).setWidth 32)
  if r &&& 1 != 0 then exec else 0

/-- `compare_wave64<Bits, Signed, Predicate>`: validate all controls with one EXEC-0 Wave32 run;
for 64-bit compares with exactly one EXEC bit, the single-lane shortcut; otherwise
`Dpp.wave64Halves` (an empty EXEC gives 0; the low then the high half run `compareWave32` with
their own two DPP16 rows and EXEC half; `d = hi ++ lo`). Upstream skips a half whose EXEC half is
0, which leaves its mask 0; the template runs it with EXEC 0, which gives the same 0 because the
half's controls validate like the full controls (`compareWave32_half_empty`).
Upstream: emulation/rocjitsu/lib/arith/src/compare/integer_compare.cpp:101-189 @ e74d2436 -/
def compareWave64 (w : Width) (signed : Bool) (p : ComparePredicate) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) : Except RjError (BitVec 64) :=
  let run (h : Nat) (mode : BitVec 64) (exec : BitVec 32) : Except RjError (BitVec 32) :=
    compareWave32 w signed p flags mode exec (a.map fun v => v.half h) (b.map fun v => v.half h)
  if w == .b64 && exec != 0 && exec &&& (exec - 1) == 0 then do
    let _ ← run 0 mode 0
    return compareSingleLane signed p exec a b
  else Dpp.wave64Halves exec mode 0 run fun lo hi => hi ++ lo


/-! ## Lane facts (`bv_decide`)

What each lane computes, stated on the selected operands; the prover rewrites a lane of a mask
with these. -/

/-- Signed order is unsigned order with flipped sign bits (the encoding the baseline loop uses),
at each operand width. -/
theorem slt_iff_ult_flip (a16 b16 : BitVec 16) (a32 b32 : BitVec 32) (a64 b64 : BitVec 64) :
    a16.slt b16 = (a16 ^^^ 0x8000).ult (b16 ^^^ 0x8000) ∧
      a32.slt b32 = (a32 ^^^ 0x80000000).ult (b32 ^^^ 0x80000000) ∧
      a64.slt b64 = (a64 ^^^ 0x8000000000000000).ult (b64 ^^^ 0x8000000000000000) := by
  bv_decide

/-- 16-bit lanes compare the halves HIGH_A and HIGH_B select. -/
theorem laneCompare_b16 (signed : Bool) (mode : BitVec 64) (a0 a1 b0 b1 : BitVec 32) :
    laneCompare .b16 signed mode a0 a1 b0 b1 =
      let x := if mode &&& aluHighA != 0 then a0.extractLsb' 16 16 else a0.extractLsb' 0 16
      let y := if mode &&& aluHighB != 0 then b0.extractLsb' 16 16 else b0.extractLsb' 0 16
      (if signed then x.slt y else x.ult y, x == y) := by
  simp only [laneCompare, laneValue, laneOperand, Width.signBit]
  generalize (mode &&& aluHighA != 0) = ha
  generalize (mode &&& aluHighB != 0) = hb
  cases signed <;> cases ha <;> cases hb <;> simp only [Prod.mk.injEq] <;> constructor <;> bv_decide

/-- 32-bit lanes compare the words. -/
theorem laneCompare_b32 (signed : Bool) (mode : BitVec 64) (a0 a1 b0 b1 : BitVec 32) :
    laneCompare .b32 signed mode a0 a1 b0 b1 =
      (if signed then a0.slt b0 else a0.ult b0, a0 == b0) := by
  simp only [laneCompare, laneValue, laneOperand, Width.signBit]
  cases signed <;> simp only [Prod.mk.injEq] <;> constructor <;> bv_decide

/-- 64-bit lanes compare `hi ++ lo` of the VGPR pairs. -/
theorem laneCompare_b64 (signed : Bool) (mode : BitVec 64) (a0 a1 b0 b1 : BitVec 32) :
    laneCompare .b64 signed mode a0 a1 b0 b1 =
      let x := a1 ++ a0
      let y := b1 ++ b0
      (if signed then x.slt y else x.ult y, x == y) := by
  simp only [laneCompare, laneValue, laneOperand, Width.signBit]
  cases signed <;> simp only [Prod.mk.injEq] <;> constructor <;> bv_decide

private theorem beq_xor_xor (x y s : BitVec 64) : (x ^^^ s == y ^^^ s) = (x == y) := by
  bv_decide

/-- Equality does not depend on signedness. -/
theorem laneCompare_eq_signed (w : Width) (mode : BitVec 64) (a0 a1 b0 b1 : BitVec 32) :
    (laneCompare w true mode a0 a1 b0 b1).2 = (laneCompare w false mode a0 a1 b0 b1).2 := by
  simp [laneCompare, laneValue, beq_xor_xor]

/-- Swapping the operands (and HIGH_A with HIGH_B) turns LT into GT and keeps EQ. -/
theorem laneCompare_swap (w : Width) (signed : Bool) (mode mode' : BitVec 64)
    (a0 a1 b0 b1 : BitVec 32)
    (hA : (mode' &&& aluHighA != 0) = (mode &&& aluHighB != 0))
    (hB : (mode' &&& aluHighB != 0) = (mode &&& aluHighA != 0)) :
    (laneCompare w signed mode' b0 b1 a0 a1).1 =
        (!(laneCompare w signed mode a0 a1 b0 b1).1 &&
          !(laneCompare w signed mode a0 a1 b0 b1).2) ∧
      (laneCompare w signed mode' b0 b1 a0 a1).2 = (laneCompare w signed mode a0 a1 b0 b1).2 := by
  simp only [laneCompare, hA, hB]
  generalize laneValue w signed (mode &&& aluHighA != 0) a0 a1 = x
  generalize laneValue w signed (mode &&& aluHighB != 0) b0 b1 = y
  constructor <;> bv_decide

/-! ## Mask facts -/

private theorem laneMask_nor {n : Nat} (p q : Fin n → Bool) :
    laneMask (fun i => !p i && !q i) = ~~~(laneMask p ||| laneMask q) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp [getElem_laneMask, hi]

private theorem mask_algebra (l e exec : BitVec 32) :
    ~~~e &&& exec = exec &&& ~~~(e &&& exec) ∧ ~~~l &&& exec = exec &&& ~~~(l &&& exec) ∧
      ~~~(l ||| e) &&& exec = exec &&& ~~~((l ||| e) &&& exec) ∧
      (l ||| e) &&& exec = l &&& exec ||| e &&& exec := by
  bv_decide

/-- Within EXEC, NE, GE and GT are the complements of EQ, LT and LE, and LE is LT or EQ: the
`s_andn2`/`s_xor` with EXEC and `s_or` identities of compare combines. -/
theorem compareLanes_complement (w : Width) (signed : Bool) (mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) :
    compareLanes w signed .notEqual mode exec a b =
        exec &&& ~~~compareLanes w signed .equal mode exec a b ∧
      compareLanes w signed .greaterEqual mode exec a b =
        exec &&& ~~~compareLanes w signed .less mode exec a b ∧
      compareLanes w signed .greater mode exec a b =
        exec &&& ~~~compareLanes w signed .lessEqual mode exec a b ∧
      compareLanes w signed .lessEqual mode exec a b =
        compareLanes w signed .less mode exec a b |||
          compareLanes w signed .equal mode exec a b := by
  simp only [compareLanes, integerCompareResult]
  exact mask_algebra _ _ _

/-- GT on `(a, b)` is LT on `(b, a)` (with HIGH_A and HIGH_B exchanged in `mode'`). -/
theorem compareLanes_greater_swap (w : Width) (signed : Bool) (mode mode' : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words)
    (hA : (mode' &&& aluHighA != 0) = (mode &&& aluHighB != 0))
    (hB : (mode' &&& aluHighB != 0) = (mode &&& aluHighA != 0)) :
    compareLanes w signed .greater mode exec a b = compareLanes w signed .less mode' exec b a := by
  simp only [compareLanes, integerCompareResult,
    (laneCompare_swap w signed mode mode' _ _ _ _ hA hB).1, laneMask_nor]

/-- EQ and NE masks do not depend on signedness. -/
theorem compareLanes_eq_signed (w : Width) (p : ComparePredicate)
    (hp : p = .equal ∨ p = .notEqual) (mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) :
    compareLanes w true p mode exec a b = compareLanes w false p mode exec a b := by
  rcases hp with rfl | rfl <;> simp only [compareLanes, integerCompareResult, laneCompare_eq_signed]

/-- The mask never holds a lane outside EXEC. -/
theorem compareLanes_le_exec (w : Width) (signed : Bool) (p : ComparePredicate) (mode : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) :
    compareLanes w signed p mode exec a b &&& ~~~exec = 0 := by
  simp only [compareLanes]
  generalize integerCompareResult p _ _ = x
  bv_decide

/-! ## Kernel facts -/

/-- The EQ and NE kernels do not depend on signedness (`V_CMP_EQ_I32` is `V_CMP_EQ_U32`, for all
controls, DPP included). -/
theorem compareWave32_eq_signed (w : Width) (p : ComparePredicate)
    (hp : p = .equal ∨ p = .notEqual) (flags mode : BitVec 64) (exec : BitVec 32)
    (a b : Vector (Vgpr 32) w.words) :
    compareWave32 w true p flags mode exec a b = compareWave32 w false p flags mode exec a b := by
  simp only [compareWave32, compareWave32Body, compareLanes_eq_signed w p hp]

theorem compareSingleLane_eq_signed (p : ComparePredicate) (hp : p = .equal ∨ p = .notEqual)
    (exec : BitVec 64) {k : Nat} (a b : Vector (Vgpr 64) k) :
    compareSingleLane true p exec a b = compareSingleLane false p exec a b := by
  rcases hp with rfl | rfl <;>
    simp [compareSingleLane, integerCompareResult, laneValue, beq_xor_xor]

/-- The Wave64 EQ and NE kernels do not depend on signedness. -/
theorem compareWave64_eq_signed (w : Width) (p : ComparePredicate)
    (hp : p = .equal ∨ p = .notEqual) (flags mode exec : BitVec 64)
    (a b : Vector (Vgpr 64) w.words) :
    compareWave64 w true p flags mode exec a b = compareWave64 w false p flags mode exec a b := by
  simp only [compareWave64, compareWave32_eq_signed w p hp, compareSingleLane_eq_signed p hp]

private theorem bind_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {r : β}
    (h : (x >>= f) = .ok r) : ∃ y, x = .ok y ∧ f y = .ok r := by
  cases x with
  | error e => cases h
  | ok y => exact ⟨y, rfl, h⟩

theorem compareWave32Body_le_exec (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (r : BitVec 32)
    (h : compareWave32Body w signed p flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  obtain ⟨_, _, h⟩ := bind_eq_ok h
  split at h
  · cases h
    simp
  · cases h
    exact compareLanes_le_exec ..

/-- DPP routing never adds lanes to EXEC. -/
private theorem route_exec_le (exec : BitVec 32) (inst : BitVec 64) (a : Vgpr 32) :
    (Dpp.route exec inst a).2 &&& ~~~exec = 0 := by
  unfold Dpp.route
  split
  · simp
  · exact Dpp.dpp16Source_exec_le exec inst a

/-- CMPX: the replacement EXEC is a subset of EXEC (and so is every CMP mask). -/
theorem compareWave32_le_exec (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (r : BitVec 32)
    (h : compareWave32 w signed p flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold compareWave32 at h
  split at h
  · exact compareWave32Body_le_exec _ _ _ _ _ _ _ _ _ h
  split at h
  · cases h
  split at h
  · cases h
  obtain ⟨_, _, h⟩ := bind_eq_ok h
  split at h
  · cases h
    simp
  · have hb := compareWave32Body_le_exec _ _ _ _ _ _ _ _ _ h
    have hr := route_exec_le exec mode (a[0]'w.words_pos)
    generalize (Dpp.route exec mode (a[0]'w.words_pos)).2 = e at hb hr
    bv_decide

theorem compareSingleLane_le_exec (signed : Bool) (p : ComparePredicate) (exec : BitVec 64)
    {k : Nat} (a b : Vector (Vgpr 64) k) :
    compareSingleLane signed p exec a b &&& ~~~exec = 0 := by
  simp only [compareSingleLane]
  split <;> simp

/-- CMPX, Wave64: the replacement EXEC is a subset of EXEC. -/
theorem compareWave64_le_exec (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (r : BitVec 64)
    (h : compareWave64 w signed p flags mode exec a b = .ok r) : r &&& ~~~exec = 0 := by
  unfold compareWave64 at h
  split at h
  · obtain ⟨_, _, h⟩ := bind_eq_ok h
    cases h
    exact compareSingleLane_le_exec ..
  · unfold Dpp.wave64Halves at h
    obtain ⟨_, _, h⟩ := bind_eq_ok h
    split at h
    · cases h
      simp
    · obtain ⟨lo, hlo, h⟩ := bind_eq_ok h
      obtain ⟨hi, hhi, h⟩ := bind_eq_ok h
      cases h
      have l := compareWave32_le_exec _ _ _ _ _ _ _ _ _ hlo
      have k := compareWave32_le_exec _ _ _ _ _ _ _ _ _ hhi
      simp only [execHalf] at l k
      bv_decide

/-! ## Wave64 halves with an empty EXEC

`compare_wave64` skips a half whose EXEC half is 0 (its mask stays 0); `Dpp.wave64Halves` runs it
with EXEC 0. The two agree: with EXEC 0 the kernel reads no operand and gives 0, and a half's
controls (`Dpp.halfWaveFlags`, which only rewrites the DPP16 row mask) validate exactly like the
full controls. -/

/-- With EXEC 0 the Wave32 kernel reads no operand. -/
theorem compareWave32_exec_zero (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode : BitVec 64) (a b a' b' : Vector (Vgpr 32) w.words) :
    compareWave32 w signed p flags mode 0 a b = compareWave32 w signed p flags mode 0 a' b' := by
  simp [compareWave32, compareWave32Body]

/-- `Dpp.halfWaveFlags` keeps everything but the DPP16 row mask, where it puts two bits. -/
private theorem halfWaveFlags_rows (mode : BitVec 64) (h : Nat)
    (hd : (mode &&& dpp16 == 0) = false) :
    ∃ z : BitVec 64, z &&& ~~~3 = 0 ∧
      Dpp.halfWaveFlags mode h = (mode &&& ~~~dppRowMask) ||| (z <<< dppRowShift) := by
  refine ⟨((mode &&& dppRowMask) >>> dppRowShift >>> (h * 2)) &&& 3, ?_, ?_⟩
  · generalize (mode &&& dppRowMask) >>> dppRowShift >>> (h * 2) = x
    bv_decide
  · simp only [Dpp.halfWaveFlags, hd, Bool.false_eq_true, ↓reduceIte]

/-- With EXEC 0 the kernel gives the same result for a half's controls as for the full controls. -/
theorem compareWave32_halfWaveFlags (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode : BitVec 64) (h : Nat) (a b : Vector (Vgpr 32) w.words) :
    compareWave32 w signed p flags (Dpp.halfWaveFlags mode h) 0 a b =
      compareWave32 w signed p flags mode 0 a b := by
  cases hd : (mode &&& dpp16 == 0)
  · obtain ⟨z, hz, hm⟩ := halfWaveFlags_rows mode h hd
    rw [hm]
    simp only [dpp16] at hd
    have e1 : ((mode &&& ~~~dppRowMask ||| z <<< dppRowShift) >>> 32 == 0) =
        (mode >>> 32 == 0) := by
      simp only [dppRowMask, dppRowShift]
      bv_decide
    have e2 : (mode &&& ~~~dppRowMask ||| z <<< dppRowShift) &&& 0xffffffff =
        mode &&& 0xffffffff := by
      simp only [dppRowMask, dppRowShift]
      bv_decide
    have e3 : ((mode &&& ~~~dppRowMask ||| z <<< dppRowShift) &&& (dpp8 ||| dpp16) == 0) =
        (mode &&& (dpp8 ||| dpp16) == 0) := by
      simp only [dppRowMask, dppRowShift, dpp8, dpp16]
      bv_decide
    have e4 : Dpp.valid (mode &&& ~~~dppRowMask ||| z <<< dppRowShift) = Dpp.valid mode := by
      simp only [Dpp.valid, Dpp.validCtrl, dppCtrl, dppCtrlShift, dppRowMask, dppRowShift, dpp8,
        dpp16, dppFi, dpp8SelectMask, dppBoundCtrl, dppCtrlMask, dppBankMask]
      bv_decide
    simp only [compareWave32, compareWave32Body, e1, e2, e3, e4, beq_self_eq_true, ↓reduceIte]
  · simp only [Dpp.halfWaveFlags, hd, ↓reduceIte]

/-- If the full controls validate, a half with an empty EXEC gives the mask 0 (what upstream's
skipped half leaves). -/
theorem compareWave32_half_empty (w : Width) (signed : Bool) (p : ComparePredicate)
    (flags mode : BitVec 64) (h : Nat) (a b a' b' : Vector (Vgpr 32) w.words) (r : BitVec 32)
    (hv : compareWave32 w signed p flags mode 0 a b = .ok r) :
    compareWave32 w signed p flags (Dpp.halfWaveFlags mode h) 0 a' b' = .ok 0 := by
  have hr := compareWave32_le_exec _ _ _ _ _ _ _ _ _ hv
  have : r = 0 := by bv_decide
  rw [compareWave32_halfWaveFlags, compareWave32_exec_zero _ _ _ _ _ a' b' a b, hv, this]

end Int
end RjArith
