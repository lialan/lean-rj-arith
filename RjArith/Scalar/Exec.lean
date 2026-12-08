-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# EXEC boolean updates (`scalar_exec.cpp`)

`S_<op>_SAVEEXEC_B32/B64` replace EXEC by a boolean combination of the incoming EXEC
(`exec_mask`) and `a`, write the incoming EXEC to `d` (`WREXEC`: the new EXEC) and set SCC to
`new EXEC != 0`. They execute for an empty EXEC too. `NOT0` complements `a`, `NOT1` the incoming
EXEC; the CDNA spellings `ANDN1`/`ANDN2`/`ORN1`/`ORN2` forward to `AND_NOT0`/`AND_NOT1`/`OR_NOT0`/
`OR_NOT1`. Each kernel returns the three results; upstream writes them in the order `d`, `exec`,
`scc` (`ExecResult`), and skips `exec` when its pointer is null (`execOuts`: the mirror then
returns no `exec` output).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:1-362 @ e74d2436
-/
namespace RjArith.Scalar

/-- The results of an EXEC update, in upstream write order: `d`, the new EXEC, SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:25-30 @ e74d2436 -/
structure ExecResult (w : Nat) where
  d : BitVec w
  exec : BitVec w
  scc : BitVec 32
  deriving DecidableEq, Repr

/-- `store_exec` after validation: `d = result`, EXEC = `newExec`, SCC = `newExec != 0`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:18-32 @ e74d2436 -/
def storeExec {w : Nat} (result newExec : BitVec w) : ExecResult w :=
  ⟨result, newExec, scc (newExec != 0)⟩

/-- `S_AND_SAVEEXEC_*`: EXEC = `exec & a`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:38-46,184-192 @ e74d2436 -/
def andSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (exec &&& a)

/-- `S_OR_SAVEEXEC_*`: EXEC = `exec | a`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:50-58,196-204 @ e74d2436 -/
def orSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (exec ||| a)

/-- `S_XOR_SAVEEXEC_*`: EXEC = `exec ^ a`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:62-70,208-216 @ e74d2436 -/
def xorSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (exec ^^^ a)

/-- `S_NAND_SAVEEXEC_*`: EXEC = `~(exec & a)`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:74-82,220-228 @ e74d2436 -/
def nandSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (~~~(exec &&& a))

/-- `S_NOR_SAVEEXEC_*`: EXEC = `~(exec | a)`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:86-94,232-240 @ e74d2436 -/
def norSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (~~~(exec ||| a))

/-- `S_XNOR_SAVEEXEC_*`: EXEC = `~(exec ^ a)`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:98-106,244-252 @ e74d2436 -/
def xnorSaveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (~~~(exec ^^^ a))

/-- `S_AND_NOT0_SAVEEXEC_*` (and `S_ANDN1_SAVEEXEC_B64`): EXEC = `exec & ~a`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:110-119,256-265 @ e74d2436 -/
def andNot0Saveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (exec &&& ~~~a)

/-- `S_OR_NOT0_SAVEEXEC_*` (and `S_ORN1_SAVEEXEC_B64`): EXEC = `exec | ~a`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:123-131,269-277 @ e74d2436 -/
def orNot0Saveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (exec ||| ~~~a)

/-- `S_AND_NOT1_SAVEEXEC_*` (and `S_ANDN2_SAVEEXEC_B64`): EXEC = `a & ~exec`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:135-144,281-290 @ e74d2436 -/
def andNot1Saveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (a &&& ~~~exec)

/-- `S_OR_NOT1_SAVEEXEC_*` (and `S_ORN2_SAVEEXEC_B64`): EXEC = `a | ~exec`, `d` = old EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:148-156,294-302 @ e74d2436 -/
def orNot1Saveexec {w : Nat} (a exec : BitVec w) : ExecResult w := storeExec exec (a ||| ~~~exec)

/-- `S_AND_NOT0_WREXEC_*` (and `S_ANDN1_WREXEC_B64`): EXEC = `exec & ~a`, `d` = new EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:160-168,306-314 @ e74d2436 -/
def andNot0Wrexec {w : Nat} (a exec : BitVec w) : ExecResult w :=
  let n := exec &&& ~~~a
  storeExec n n

/-- `S_AND_NOT1_WREXEC_*` (and `S_ANDN2_WREXEC_B64`): EXEC = `a & ~exec`, `d` = new EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:172-180,318-326 @ e74d2436 -/
def andNot1Wrexec {w : Nat} (a exec : BitVec w) : ExecResult w :=
  let n := a &&& ~~~exec
  storeExec n n

/-- The outputs of an EXEC update in write order: `d`, the new EXEC unless the `exec` pointer is
null (`if (exec) *exec = new_exec`), SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_exec.cpp:25-30 @ e74d2436 -/
def execOuts {w : Nat} (execNull : Bool) (r : ExecResult w) : List (Output 0) :=
  .mask "d" r.d :: ((if execNull then [] else [.mask "exec" r.exec]) ++ [.mask "scc" r.scc])

theorem execOuts_exact {w : Nat} (execNull : Bool) (r : ExecResult w) :
    ∀ o ∈ execOuts execNull r, o.Exact := by
  cases execNull <;>
    simp only [execOuts, List.forall_mem_cons, List.cons_append, List.nil_append,
      List.not_mem_nil, mask_exact, true_and, false_implies, implies_true, ite_true, ite_false,
      Bool.false_eq_true]

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- SAVEEXEC saves the incoming EXEC, WREXEC writes the new one; both set SCC from the new EXEC.
-/
theorem saveexec_d (a exec : BitVec 64) :
    (andSaveexec a exec).d = exec ∧ (andNot1Wrexec a exec).d = (andNot1Wrexec a exec).exec := by
  simp [andSaveexec, andNot1Wrexec, storeExec]

/-- `S_AND_SAVEEXEC` then restoring EXEC from `d` with `S_OR` of the remaining lanes: the
classic if/else masking. The else mask `S_ANDN2(saved, new)` and the then mask partition the
saved EXEC. -/
theorem saveexec_partition (a exec : BitVec 32) :
    let r := andSaveexec a exec
    r.exec &&& (r.d &&& ~~~r.exec) = 0 ∧ (r.exec ||| (r.d &&& ~~~r.exec)) = exec := by
  simp only [andSaveexec, storeExec]
  bv_decide

/-- `S_XOR_SAVEEXEC` with the saved mask restores EXEC: applying it twice with the same `a`
returns the original EXEC. -/
theorem xorSaveexec_twice (a exec : BitVec 32) :
    (xorSaveexec a (xorSaveexec a exec).exec).exec = exec := by
  simp only [xorSaveexec, storeExec]
  bv_decide

end RjArith.Scalar
