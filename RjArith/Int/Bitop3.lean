-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp

/-!
# BITOP3

`V_BITOP3_B32`/`V_BITOP3_B16`: a programmable three-input truth table applied to every bit.
`truthTable` is the per-lane kernel (`truth_table`), `bitop3` the Wave32 template
(`bitop3<Half>`) with DPP routing of A, True16 half selection and EXEC; the Wave64 template is
`RjArith.Int.bitop3Wave64`.
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1236-1256 @ e74d2436
-/
namespace RjArith.Int

/-- `RJ_ARITH_BITOP3_TABLE_MASK`: the truth table occupies `instruction_flags[7:0]`.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:1236-1240 @ e74d2436 -/
def bitop3TableMask : BitVec 64 := 0xff

/-- The eight table bits of `truth_table`, each widened to all zeros or all ones
(`bit(i) = 0U - ((table >> i) & 1U)`). `bitop3` computes them once per call.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:385 @ e74d2436 -/
def tableWords (table : BitVec 8) : Vector (BitVec 32) 8 :=
  Vector.ofFn fun i => 0 - ((table.setWidth 32 >>> i.val) &&& 1)

/-- `truth_table` on precomputed table words: a tree of bitwise selections
`choose(mask, yes, no) = (mask & yes) | (~mask & no)` on A, then B, then C. Each source is
complemented once (`na`, `nb`, `nc`), not once per selection.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:380-388 @ e74d2436 -/
def truthTableWords (t : Vector (BitVec 32) 8) (a b c : BitVec 32) : BitVec 32 :=
  let na := ~~~a
  let nb := ~~~b
  let nc := ~~~c
  let choose (mask notMask yes no : BitVec 32) : BitVec 32 := (mask &&& yes) ||| (notMask &&& no)
  choose a na (choose b nb (choose c nc t[7] t[6]) (choose c nc t[5] t[4]))
    (choose b nb (choose c nc t[3] t[2]) (choose c nc t[1] t[0]))

/-- `truth_table`: bit `i` of the result is `table[(a_i << 2) | (b_i << 1) | c_i]`, computed as
upstream does, by a tree of bitwise selections on the eight table bits (each widened to all
zeros or all ones). Bit-blastable for symbolic tables (`truthTable_minterms`).
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:380-388 @ e74d2436 -/
def truthTable (a b c : BitVec 32) (table : BitVec 8) : BitVec 32 :=
  truthTableWords (tableWords table) a b c

/-- `bitop3<Half>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits of `mode` are
validated against the table, CLAMP (ignored) and, for B16, the HIGH_A/B/C/D half selectors; an
empty EXEC changes nothing; active lanes get the truth table of their (half-selected) sources.
B16 writes the selected destination half and keeps the other half of the old destination word.
Upstream: emulation/rocjitsu/lib/arith/src/integer/boolean.cpp:390-439 @ e74d2436 -/
def bitop3 (half : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let known := bitop3TableMask ||| aluClamp |||
      (if half then aluHighA ||| aluHighB ||| aluHighC ||| aluHighD else 0)
    validate flags (mode &&& ~~~known)
    if exec == 0 then return d
    let shift (sel : BitVec 64) : Nat := if half && mode &&& sel != 0 then 16 else 0
    let sa := shift aluHighA
    let sb := shift aluHighB
    let sc := shift aluHighC
    let sd := shift aluHighD
    let t := tableWords (mode.setWidth 8)
    let keep := ~~~((0xffff : BitVec 32) <<< sd)
    return Vgpr.mapExec exec d fun i =>
      let r := truthTableWords t (a[i] >>> sa) (b[i] >>> sb) (c[i] >>> sc)
      if half then (d[i] &&& keep) ||| ((r &&& 0xffff) <<< sd) else r

/-! ## Truth-table lemmas (all inputs, by `bv_decide`) -/

/-- The header contract: bit `i` of the result is table bit `(a_i << 2) | (b_i << 1) | c_i`,
written as an OR of minterms, for every table and all 2^96 inputs. -/
theorem truthTable_minterms (a b c : BitVec 32) (t : BitVec 8) :
    truthTable a b c t =
      (if t.getLsbD 0 then ~~~a &&& ~~~b &&& ~~~c else 0) |||
      (if t.getLsbD 1 then ~~~a &&& ~~~b &&& c else 0) |||
      (if t.getLsbD 2 then ~~~a &&& b &&& ~~~c else 0) |||
      (if t.getLsbD 3 then ~~~a &&& b &&& c else 0) |||
      (if t.getLsbD 4 then a &&& ~~~b &&& ~~~c else 0) |||
      (if t.getLsbD 5 then a &&& ~~~b &&& c else 0) |||
      (if t.getLsbD 6 then a &&& b &&& ~~~c else 0) |||
      (if t.getLsbD 7 then a &&& b &&& c else 0) := by
  simp only [truthTable, truthTableWords, tableWords, Vector.getElem_ofFn]
  bv_decide

/-- The usual source-selector tables. -/
theorem truthTable_selects (a b c : BitVec 32) :
    truthTable a b c 0xf0 = a ∧ truthTable a b c 0xcc = b ∧ truthTable a b c 0xaa = c := by
  simp only [truthTable, truthTableWords, tableWords, Vector.getElem_ofFn]
  bv_decide

/-- A combine-style identity, proved for all 2^96 inputs. -/
theorem truthTable_xor3 (a b c : BitVec 32) : truthTable a b c 0x96 = a ^^^ b ^^^ c := by
  simp only [truthTable, truthTableWords, tableWords, Vector.getElem_ofFn]
  bv_decide

/-- Swapping `b` and `c` swaps table bits 1<->2 and 5<->6, for every table
(2^8 * 2^96 cases). -/
theorem truthTable_swap_bc (t : BitVec 8) (a b c : BitVec 32) :
    truthTable a b c t =
      truthTable a c b ((t &&& 0x99) ||| ((t &&& 0x22) <<< 1) ||| ((t &&& 0x44) >>> 1)) := by
  simp only [truthTable, truthTableWords, tableWords, Vector.getElem_ofFn]
  bv_decide

/-- B16 keeps the unselected destination half: with HIGH_D clear the high half of every written
word is the old high half, with HIGH_D set the low half is the old low half. -/
theorem bitop3_b16_keeps_half (old r : BitVec 32) :
    ((old &&& ~~~((0xffff : BitVec 32) <<< 0)) ||| ((r &&& 0xffff) <<< 0)) >>> 16 = old >>> 16 ∧
    ((old &&& ~~~((0xffff : BitVec 32) <<< 16)) ||| ((r &&& 0xffff) <<< 16)) &&& 0xffff =
      old &&& 0xffff := by
  bv_decide

/-! ## Structural lemmas -/

/-- Without DPP and with valid controls, B32 is the EXEC lifting of the truth table. -/
theorem bitop3_b32_lift (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (hdpp : mode >>> 32 = 0)
    (hv : validate flags (mode &&& ~~~(bitop3TableMask ||| aluClamp ||| 0)) = .ok ()) :
    bitop3 false flags mode exec d a b c =
      .ok (Vgpr.mapExec exec d fun i => truthTable a[i] b[i] c[i] (mode.setWidth 8)) := by
  unfold bitop3
  rw [Dpp.dispatch_noDpp _ _ _ _ hdpp]
  simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and, BitVec.ushiftRight_zero, truthTable]
  rw [hv]
  by_cases he : exec = 0
  · subst he
    rw [Vgpr.mapExec_zero]
    rfl
  · simp only [he, beq_iff_eq]
    rfl

end RjArith.Int
