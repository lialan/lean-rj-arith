-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary

/-!
# Lit multiply

`V_MULLIT_F32` (`graphics/mullit.cpp`): `A * B` with a special-value fixup controlled by B and C.
Two models:

- the exact (hardware) model, `exact_mullit`: modified and flushed sources, the fixup predicates
  substitute the factors (`0xff7fffff * 1` when B is `-FLT_MAX`, `-∞` or a NaN, or C is `+0`,
  negative or a NaN; `+0 * 1` for a zero factor), then the public FP32 MUL entry of the target
  (`rj_arith_v_mul_f32_w32` on RDNA3, `rj_arith_v_mul_f32_w32_gfx12` otherwise) in strict
  semantics with only OMOD and CLAMP (`RjArith.Amdgpu.Fp.binaryPolicy .mul`);
- the loose model, `scalar<Rdna3>`: the same predicates on host `float`s (`!(z > 0)`), the host
  product, host OMOD (gfx12 flushes a tiny product first; a tiny scaled result becomes `+0` on
  RDNA3 and a signed zero otherwise) and host CLAMP, with guest input/output flushing around it
  (`compute_flushed`).

The unsuffixed and `_gfx12` entries resolve Compatibility to strict and run the exact model in
the exact modes; the gfx1250, gfx10 and gfx1150 entries are loose-only, and Compatibility runs
the exact model. The status word is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:1-370 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-- One lane of the loose model (`scalar<Rdna3>`), on sources that the caller has flushed.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:19-62 @ e74d2436 -/
def mullitLooseLane (rdna3 : Bool) (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) :
    BitVec 32 :=
  let x := aluInputBits a mode
  let y := aluInputBits b (mode >>> 1)
  let z := aluInputBits c (mode >>> 2)
  let value : BitVec 32 :=
    if y == 0xff7fffff || y == 0xff800000 || Format.f32.isNaN y || !Host.gt .f32 z 0 then
      0xff7fffff
    else if Host.eq .f32 x 0 || Host.eq .f32 y 0 then 0
    else Host.mulF32 x y
  let value :=
    if omodField mode = 0 then value
    else
      let value := if !rdna3 && value &&& 0x7f800000 == 0 then 0 else value
      let value := scaleOmod value mode
      if value &&& 0x7f800000 == 0 then (if rdna3 then 0 else value &&& 0x80000000) else value
  if mode &&& aluClamp != 0 && !(rdna3 && g.dx10ClampOff && Format.f32.isNaN value) then
    if !Host.gt .f32 value 0 then 0
    else if Host.gt .f32 value 0x3f800000 then 0x3f800000
    else value
  else value

/-- The loose model on one Wave32 (`compute` or `compute_flushed`): guest input flushing of the
raw sources (keeping the sign), `mullitLooseLane`, guest output flushing; active lanes written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:64-115 @ e74d2436 -/
def mullitLoose (rdna3 : Bool) (g : GuestFp) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Vgpr 32 :=
  let input (x : BitVec 32) : BitVec 32 := if g.flushIn then flushDenormF32 x else x
  Vgpr.mapExec exec d fun i =>
    let r := mullitLooseLane rdna3 g mode (input a[i]) (input b[i]) (input c[i])
    if g.flushOut then flushDenormF32 r else r

/-- The factors that the exact model multiplies (`exact_mullit`'s fixup): sources with ABS, NEG
and guest input flushing; `(0xff7fffff, 1)` when B is `-FLT_MAX`, `-∞` or a NaN, or C is `+0`,
negative or a NaN (raw comparisons); `(+0, 1)` when either factor is a zero.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:123-145 @ e74d2436 -/
def mullitFactors (g : GuestFp) (mode : BitVec 64) (a b c : BitVec 32) : BitVec 32 × BitVec 32 :=
  let x := aluInputBits a mode g.flushIn
  let y := aluInputBits b (mode >>> 1) g.flushIn
  let z := aluInputBits c (mode >>> 2) g.flushIn
  if y == 0xff7fffff || y == 0xff800000 || y &&& 0x7fffffff > 0x7f800000 || z == 0 ||
      z ≥ 0x7f800001 then (0xff7fffff, 0x3f800000)
  else if x &&& 0x7fffffff == 0 || y &&& 0x7fffffff == 0 then (0, 0x3f800000)
  else (x, y)

/-- Forcing strict semantics keeps the guest controls, so the exact model hands the caller's
decoded controls to the MUL policy. -/
theorem mullitStrict_ofFlags (flags : BitVec 64) :
    GuestFp.ofFlags ((flags &&& ~~~semanticsMask) ||| semStrict) = GuestFp.ofFlags flags := by
  apply GuestFp.ofFlags_congr
  unfold semanticsMask semStrict
  bv_decide

/-- The exact model (`exact_mullit<Rdna3>`): `mullitFactors` per lane, then the target's public
FP32 MUL entry with strict semantics, EXEC and only the OMOD and CLAMP controls; its status is
discarded. `g` is the decoded guest controls of `flags`, which the strict flags keep
(`mullitStrict_ofFlags`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:117-152 @ e74d2436 -/
def mullitExact (rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec 32)
    (mode : BitVec 64) (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  let factors := Vector.ofFn fun i : Fin 32 => mullitFactors g mode a[i] b[i] c[i]
  let r ← Fp.binaryPolicyG .mul (if rdna3 then .gfx11 else .gfx12)
    ((flags &&& ~~~semanticsMask) ||| semStrict) g exec (mode &&& (aluOmodMask ||| aluClamp)) d
    (factors.map (·.1)) (factors.map (·.2))
  return r.d

/-- `run<Rdna3>`: FP-status semantics are rejected first; DPP routes A (`Dpp.dispatch`); the
low nine modifier bits and the guest controls (DX10_CLAMP_OFF on RDNA3 only) are accepted; RDNA3
drops OMOD unless output denormals are flushed outside IEEE mode; an empty EXEC changes nothing;
then the exact model when `exact`, else the loose model.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:154-195 @ e74d2436 -/
def mullit (rdna3 exact : Bool) (flags mode : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  if reportsFpStatus flags then throw .unsupportedFpStatus
  let g := GuestFp.ofFlags flags
  Dpp.dispatch exec mode a fun mode exec a => do
    validate flags (mode &&& ~~~0x1ff)
      (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
        (if rdna3 then fpDx10ClampOff else 0))
    let mode := if rdna3 then rdna3OutputModifiers g mode else mode
    if exec == 0 then return d
    if exact then mullitExact rdna3 flags g exec mode d a b c
    else return mullitLoose rdna3 g exec mode d a b c

/-- `run_wave64<Rdna3>`: validate with EXEC 0, keep D for an empty EXEC, then each 32-lane half
with its own two DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:197-227 @ e74d2436 -/
def mullitWave64 (rdna3 exact : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) :=
  Dpp.wave64Halves exec mode d
    (fun h mode exec =>
      mullit rdna3 exact flags mode exec (d.half h) (a.half h) (b.half h) (c.half h))
    Vgpr.ofHalves

/-- The public entries. `lenient` (gfx1250, gfx10, gfx1150): Compatibility runs the exact model
after `loose_only` (which resolves it to Loose and rejects strict requests); otherwise
Compatibility resolves to strict and the exact modes run the exact model.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:234-244 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:293-302 @ e74d2436 -/
def mullitEntry (rdna3 lenient : Bool) (flags mode : BitVec 64) (exec : BitVec 32)
    (d a b c : Vgpr 32) : Except RjError (Vgpr 32) := do
  if lenient then
    let compatibility := flags &&& semanticsMask == semCompatibility
    let flags ← looseOnly flags true
    mullit rdna3 compatibility flags mode exec d a b c
  else
    let flags ← resolveAndValidate flags semStrict
    mullit rdna3 (isExact flags) flags mode exec d a b c

/-- The public Wave64 entries: as `mullitEntry`, then `mullitWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:249-259 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:306-316 @ e74d2436 -/
def mullitEntryWave64 (rdna3 lenient : Bool) (flags mode exec : BitVec 64) (d a b c : Vgpr 64) :
    Except RjError (Vgpr 64) := do
  if lenient then
    let compatibility := flags &&& semanticsMask == semCompatibility
    let flags ← looseOnly flags true
    mullitWave64 rdna3 compatibility flags mode exec d a b c
  else
    let flags ← resolveAndValidate flags semStrict
    mullitWave64 rdna3 (isExact flags) flags mode exec d a b c

/-! ## Examples -/

/-- The fixup predicates of both models, a zero factor, host OMOD with the tiny-result rules. -/
theorem mullit_examples :
    mullitFactors (.ofFlags 0) 0 0x40000000 0x40400000 0x3f800000 = (0x40000000, 0x40400000) ∧
    mullitFactors (.ofFlags 0) 0 0x40000000 0x40400000 0x80000000 = (0xff7fffff, 0x3f800000) ∧
    mullitFactors (.ofFlags 0) 0 0x40000000 0x40400000 0x00000000 = (0xff7fffff, 0x3f800000) ∧
    mullitFactors (.ofFlags 0) 0 0x80000000 0x40400000 0x3f800000 = (0, 0x3f800000) ∧
    mullitLooseLane true (.ofFlags 0) 0 0x40000000 0x40400000 0x3f800000 = 0x40c00000 ∧
    mullitLooseLane true (.ofFlags 0) 0 0x40000000 0x40400000 0x80000000 = 0xff7fffff ∧
    mullitLooseLane true (.ofFlags 0) 0 0x40000000 0x40400000 0x00000001 = 0x40c00000 ∧
    mullitLooseLane true (.ofFlags 0) aluOmodHalf 0x00800000 0x3f800000 0x3f800000 = 0 ∧
    mullitLooseLane false (.ofFlags 0) aluOmodHalf 0x80800000 0x3f800000 0x3f800000 =
      0x80000000 ∧
    mullitLooseLane true (.ofFlags 0) aluClamp 0x40000000 0x40400000 0x3f800000 = 0x3f800000 := by
  decide +kernel

end RjArith.Amdgpu.Graphics
