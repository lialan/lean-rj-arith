-- SPDX-License-Identifier: MIT
import Std.Tactic.BVDecide
import RjArith.Core.Dpp
import RjArith.Int.Wide

/-!
# Narrow integer multiply-add

`V_MAD_U32_U16`, `V_MAD_I32_I16` (16-bit factors, HIGH_A/HIGH_B select the high halves) and
`V_MAD_U32_U24`, `V_MAD_I32_I24`. `integerMadLane` is one lane of `mad<Bits, Signed>`,
`integerMad` the Wave32 template (DPP routes A through `execute_dpp`), `integerMadWave64` the
Wave64 template `mad_wave64` (`Dpp.wave64Halves`).
Upstream contract: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_integer.h:328-349 @ e74d2436
-/
namespace RjArith.Int

open Wide ArithBits in
/-- One lane of `mad<Bits, Signed>`: the `int64_t` value `ext(a >> sa) * ext(b >> sb) + ext(c)`
(`extend_integer`, with 32 bits for `c`); CLAMP saturates it to the signed or unsigned 32-bit
range; the result is its low word.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:54-66 @ e74d2436 -/
def integerMadLane (bits : Nat) (signed clamp : Bool) (sa sb : Nat) (a b c : BitVec 32) :
    BitVec 32 :=
  let value := extendInteger bits signed (a >>> sa) * extendInteger bits signed (b >>> sb) +
    extendInteger 32 signed c
  let value :=
    if clamp then
      sclamp value (if signed then int32Min else 0) (if signed then int32Max else uint32Max)
    else value
  value.extractLsb' 0 32

/-- `mad<Bits, Signed>` on one Wave32: DPP routes A (`Dpp.dispatch`); the low 32 bits are
validated with CLAMP and, for 16-bit factors, HIGH_A/HIGH_B accepted; an empty EXEC changes
nothing; active lanes get `integerMadLane`, HIGH_A/HIGH_B shifting the 16-bit sources by 16.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:22-73 @ e74d2436 -/
def integerMad (bits : Nat) (signed : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) :=
  Dpp.dispatch exec mode a fun mode exec a => do
    let known : BitVec 64 := aluClamp ||| (if bits == 16 then aluHighA ||| aluHighB else 0)
    validate flags (mode &&& ~~~known)
    if exec == 0 then return d
    let sa : Nat := if bits == 16 && mode &&& aluHighA != 0 then 16 else 0
    let sb : Nat := if bits == 16 && mode &&& aluHighB != 0 then 16 else 0
    let clamp := mode &&& aluClamp != 0
    return Vgpr.mapExec exec d fun i => integerMadLane bits signed clamp sa sb a[i] b[i] c[i]

/-- `mad_wave64<Bits, Signed>`: validate all controls with EXEC 0, keep `d` for an empty EXEC,
then run `integerMad` on both halves, each with its own two DPP16 rows.
Upstream: emulation/rocjitsu/lib/arith/src/integer/integer_mad.cpp:77-105 @ e74d2436 -/
def integerMadWave64 (bits : Nat) (signed : Bool) (flags mode exec : BitVec 64)
    (d a b c : Vgpr 64) : Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec => integerMad bits signed flags mode exec (d.half h) (a.half h) (b.half h)
      (c.half h))
    Vgpr.ofHalves

/-! ## Lane facts -/

/-- Without CLAMP, `V_MAD_U32_U16` is the wrapping `zext(a[15:0]) * zext(b[15:0]) + c`. -/
theorem integerMadLane_u16 (a b c : BitVec 32) :
    integerMadLane 16 false false 0 0 a b c = (a &&& 0xffff) * (b &&& 0xffff) + c := by
  simp only [integerMadLane, Wide.extendInteger]
  bv_decide

end RjArith.Int
