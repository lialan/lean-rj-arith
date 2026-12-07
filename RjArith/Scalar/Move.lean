-- SPDX-License-Identifier: MIT
import RjArith.Scalar.Basic

/-!
# Scalar moves (`scalar_move.cpp`)

Moves, conditional moves on SCC bit 0 (the destination is unchanged otherwise), the
sign-extended 16-bit immediate moves and the program-counter exports. Nothing writes SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:1-124 @ e74d2436
-/
namespace RjArith.Scalar

/-- `move` after validation: write `a` to `d` when `write`, else keep the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:17-28 @ e74d2436 -/
def move {w : Nat} (d a : BitVec w) (write : Bool) : BitVec w := if write then a else d

/-- `S_MOV_B32`/`S_MOV_B64`: `move` with `write = true`, i.e. `d = a`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:39-55 @ e74d2436 -/
def mov {w : Nat} (a : BitVec w) : BitVec w := a

/-- `S_CMOV_B32`/`S_CMOV_B64`: `d = a` when bit 0 of `input_scc` is set, else the old `d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:59-77 @ e74d2436 -/
def cmov {w : Nat} (d a : BitVec w) (sccIn : BitVec 32) : BitVec w :=
  move d a (sccIn &&& 1 != 0)

/-- `S_MOVK_I32`: the sign-extended immediate.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:81-88 @ e74d2436 -/
def movkI32 (imm : BitVec 16) : BitVec 32 := signedImmediate imm

/-- `S_CMOVK_I32`: the sign-extended immediate when bit 0 of `input_scc` is set, else the old
`d`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:92-99 @ e74d2436 -/
def cmovkI32 (d : BitVec 32) (imm : BitVec 16) (sccIn : BitVec 32) : BitVec 32 :=
  cmov d (signedImmediate imm) sccIn

/-- `S_GETPC_B64` (gfx11): the next instruction address `pc + 4`, cut to 48 bits and
sign-extended from bit 47.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:103-110 @ e74d2436 -/
def getpcB64 (pc : BitVec 64) : BitVec 64 :=
  let next := (pc + 4) &&& 0x0000ffffffffffff
  (next ^^^ ((1 : BitVec 64) <<< 47)) - ((1 : BitVec 64) <<< 47)

/-- `S_GETPC_B64` (gfx12): `pc + 4` cut to 48 bits, zero-extended.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:114-117 @ e74d2436 -/
def getpcB64Gfx12 (pc : BitVec 64) : BitVec 64 := (pc + 4) &&& 0x0000ffffffffffff

/-- `S_GET_PC_I64` (gfx1250): `pc + 4` cut to 57 bits and sign-extended from bit 56.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_move.cpp:121-124 @ e74d2436 -/
def getPcI64 (pc : BitVec 64) : BitVec 64 :=
  let next := (pc + 4) &&& 0x01ffffffffffffff
  (next ^^^ ((1 : BitVec 64) <<< 56)) - ((1 : BitVec 64) <<< 56)

/-! ## Lemmas (all inputs, by `bv_decide`) -/

/-- The PC exports are sign or zero extensions of the low 48 or 57 bits of `pc + 4`. -/
theorem getpc_eq (pc : BitVec 64) :
    getpcB64 pc = ((pc + 4).setWidth 48).signExtend 64 ∧
      getpcB64Gfx12 pc = ((pc + 4).setWidth 48).setWidth 64 ∧
      getPcI64 pc = ((pc + 4).setWidth 57).signExtend 64 := by
  simp only [getpcB64, getpcB64Gfx12, getPcI64]
  bv_decide

/-- `S_CMOVK_I32` with SCC set is `S_MOVK_I32`; with SCC clear it keeps `d`. -/
theorem cmovk_eq (d : BitVec 32) (imm : BitVec 16) (s : BitVec 32) :
    cmovkI32 d imm s = if s &&& 1 != 0 then movkI32 imm else d := by
  simp only [cmovkI32, cmov, move, movkI32]

end RjArith.Scalar
