-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.FmaFamily

/-!
# FP FMA, division-helper and mixed-precision mirrors

Entry-point mirrors of `src/fp/fma.cpp` (FP32 FMA, FMA_DX9_ZERO, FMAC, FMAC_DX9_ZERO, FMAMK,
FMAAK), `src/fp/separately_rounded_mad.cpp` (MAD, MAD_LEGACY), the mixed-precision FMA/MAD files
(`mixed_fma.cpp`, `mixed_mad.cpp`, `mixed_bf16.cpp`, `mixed_fma_gfx908.cpp`) and the division
helpers (`div_scale.cpp`, `div_fmas.cpp`, `div_fixup.cpp`). The kernels are in
`RjArith.Amdgpu.Fp` (`FmaFamily`, `Mixed`, `Div`).

Every mirror returns `d` with the entry's element format (`inventory/db/semantic_mapping.jsonl`
`nan_layout`) and its other outputs: the status word (`trapsts`, `excp_flag_user` or `fp_status`,
ORed with the call's causes; unchanged where the entry never reports), DIV_SCALE's `condition`.
NaN freedom follows each entry's per-mode `nan_freedom` (docs/SPEC.md §3): the written elements
of `d` are free in the modes the inventory marks loose (mode 0 everywhere; mode 1 or 7 where the
entry resolves them to its loose model) and, for the `per-call` entries, in mode 1 exactly when
strict semantics would reject the call; everything else is exact.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

/-- NaN freedom of a VGPR result: the written elements (`elems`) of the written lanes are free
when `loose` holds (a NaN-free call), else nothing is free.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def fmaDivFree {n : Nat} (loose : Bool) (written : BitVec n) (elems : Nat → Bool := fun _ => true) :
    Freedom n :=
  if loose then Freedom.written written elems else Freedom.exact

/-- Whether a call runs the loose model under semantics field `flags` (mode 0). -/
def looseMode (flags : BitVec 64) : Bool := flags &&& semanticsMask == semLoose

/-- An FP32 `d` (one VGPR) with its freedom. -/
def f32D {n : Nat} (free : Freedom n) (d : Vgpr n) : Output n :=
  .vgprs { name := "d", layout := ⟨.f32, 1⟩, rep := #v[d], free }

/-! ## FP32 FMA family (`fma.cpp`) and separately rounded MAD -/

/-- An FP32 result whose status words are never written: `d` free on the written lanes of a
loose call, each status word unchanged. -/
def fmaOut {n : Nat} (flags : BitVec 64) (written : BitVec n) (d : Vgpr n)
    (status : List (String × BitVec 32)) : MirrorOut :=
  ⟨n, f32D (fmaDivFree (looseMode flags) written) d :: status.map fun (name, old) => .status name old⟩

/-- Read the (never written) status words of an entry. -/
def readStatus (f : Frame) (names : List String) : Except RjError (List (String × BitVec 32)) :=
  names.mapM fun s => do return (s, ← f.word s 32)

/-- Mirror template of the Wave32 three-source FMA entries (`d`, `a`, `b`, `c`): `run` is the
kernel; `d` is free on the lanes the call writes (`Fp.dppWritten`) in loose mode.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:131-155 @ e74d2436 -/
def fmaMirror32 (status : List String)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 32
  let d ← run f.flags exec inst (← f.vgpr "d" 32) a (← f.vgpr "b" 32) (← f.vgpr "c" 32)
  return fmaOut f.flags (Fp.dppWritten exec inst a) d old

/-- Mirror template of the Wave64 three-source FMA entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:258-281 @ e74d2436 -/
def fmaMirror64 (status : List String)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 64
  let d ← run f.flags exec inst (← f.vgpr "d" 64) a (← f.vgpr "b" 64) (← f.vgpr "c" 64)
  return fmaOut f.flags (Fp.dppWrittenWave64 exec inst a) d old

/-- Mirror template of the Wave32 FMAC entries (`d`, `a`, `b`; C is `d`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:330-342 @ e74d2436 -/
def fmacMirror32 (status : List String)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 32
  let d ← run f.flags exec inst (← f.vgpr "d" 32) a (← f.vgpr "b" 32)
  return fmaOut f.flags (Fp.dppWritten exec inst a) d old

/-- Mirror template of the Wave64 FMAC entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:392-404 @ e74d2436 -/
def fmacMirror64 (status : List String)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 64
  let d ← run f.flags exec inst (← f.vgpr "d" 64) a (← f.vgpr "b" 64)
  return fmaOut f.flags (Fp.dppWrittenWave64 exec inst a) d old

/-- Mirror template of the Wave32 literal FMA entries (`d`, `a`, `literal`, `b`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:200-256 @ e74d2436 -/
def literalMirror32 (status : String) (mk : Bool) (t : Fp32Target) : Mirror := fun f => do
  let old ← readStatus f [status]
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← Fp.literalFmaEntry mk t f.flags exec inst (← f.vgpr "d" 32) (← f.vgpr "a" 32)
    (← f.vgpr "b" 32) (← f.word "literal" 32)
  return fmaOut f.flags exec d old

/-- Mirror template of the Wave64 literal FMA entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:283-306 @ e74d2436 -/
def literalMirror64 (status : String) (mk : Bool) (t : Fp32Target) : Mirror := fun f => do
  let old ← readStatus f [status]
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← Fp.literalFmaEntryWave64 mk t f.flags exec inst (← f.vgpr "d" 64) (← f.vgpr "a" 64)
    (← f.vgpr "b" 64) (← f.word "literal" 32)
  return fmaOut f.flags exec d old

/-- `V_FMA_F32`, gfx12, Wave32: `Fp.fmaEntry .gfx12`; `excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:310-318 @ e74d2436 -/
def rj_arith_v_fma_f32_w32_gfx12 : Mirror := fmaMirror32 ["excp_flag_user"] (Fp.fmaEntry .gfx12)

/-- `V_FMA_DX9_ZERO_F32`, gfx12, Wave32: `Fp.fmaDx9Entry .gfx12`; no status operand.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:320-328 @ e74d2436 -/
def rj_arith_v_fma_dx9_zero_f32_w32_gfx12 : Mirror := fmaMirror32 [] (Fp.fmaDx9Entry .gfx12)

/-- `V_FMAC_F32`, gfx12, Wave32: `Fp.fmacEntry .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:330-342 @ e74d2436 -/
def rj_arith_v_fmac_f32_w32_gfx12 : Mirror := fmacMirror32 ["excp_flag_user"] (Fp.fmacEntry .gfx12)

/-- `V_FMAMK_F32`, gfx12, Wave32: `Fp.literalFmaEntry` with the literal as multiplier.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:344-356 @ e74d2436 -/
def rj_arith_v_fmamk_f32_w32_gfx12 : Mirror := literalMirror32 "excp_flag_user" true .gfx12

/-- `V_FMAAK_F32`, gfx12, Wave32: `Fp.literalFmaEntry` with the literal as addend.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:358-370 @ e74d2436 -/
def rj_arith_v_fmaak_f32_w32_gfx12 : Mirror := literalMirror32 "excp_flag_user" false .gfx12

/-- `V_FMA_F32`, gfx12, Wave64: `Fp.fmaEntryWave64 .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:372-380 @ e74d2436 -/
def rj_arith_v_fma_f32_w64_gfx12 : Mirror :=
  fmaMirror64 ["excp_flag_user"] (Fp.fmaEntryWave64 .gfx12 false)

/-- `V_FMA_DX9_ZERO_F32`, gfx12, Wave64: `Fp.fmaEntryWave64 .gfx12` with the DX9 rule.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:382-390 @ e74d2436 -/
def rj_arith_v_fma_dx9_zero_f32_w64_gfx12 : Mirror := fmaMirror64 [] (Fp.fmaEntryWave64 .gfx12 true)

/-- `V_FMAC_F32`, gfx12, Wave64: `Fp.fmacEntryWave64 .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:392-404 @ e74d2436 -/
def rj_arith_v_fmac_f32_w64_gfx12 : Mirror :=
  fmacMirror64 ["excp_flag_user"] (Fp.fmacEntryWave64 .gfx12)

/-- `V_FMAMK_F32`, gfx12, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:406-418 @ e74d2436 -/
def rj_arith_v_fmamk_f32_w64_gfx12 : Mirror := literalMirror64 "excp_flag_user" true .gfx12

/-- `V_FMAAK_F32`, gfx12, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:420-432 @ e74d2436 -/
def rj_arith_v_fmaak_f32_w64_gfx12 : Mirror := literalMirror64 "excp_flag_user" false .gfx12

/-- `V_FMA_F32`, gfx11, Wave32: `Fp.fmaEntry .gfx11`; `trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:434-441 @ e74d2436 -/
def rj_arith_v_fma_f32_w32 : Mirror := fmaMirror32 ["trapsts"] (Fp.fmaEntry .gfx11)

/-- `V_FMA_F32`, gfx11, Wave64: `Fp.fmaEntryWave64 .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:443-450 @ e74d2436 -/
def rj_arith_v_fma_f32_w64 : Mirror := fmaMirror64 ["trapsts"] (Fp.fmaEntryWave64 .gfx11 false)

/-- `V_FMAC_F32`, gfx11, Wave32: `Fp.fmacEntry .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:452-463 @ e74d2436 -/
def rj_arith_v_fmac_f32_w32 : Mirror := fmacMirror32 ["trapsts"] (Fp.fmacEntry .gfx11)

/-- `V_FMAC_F32`, gfx11, Wave64: `Fp.fmacEntryWave64 .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:465-476 @ e74d2436 -/
def rj_arith_v_fmac_f32_w64 : Mirror := fmacMirror64 ["trapsts"] (Fp.fmacEntryWave64 .gfx11)

/-- `V_FMA_DX9_ZERO_F32`, gfx11, Wave32: `Fp.fmaDx9Entry .gfx11`; no status operand.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:478-485 @ e74d2436 -/
def rj_arith_v_fma_dx9_zero_f32_w32 : Mirror := fmaMirror32 [] (Fp.fmaDx9Entry .gfx11)

/-- `V_FMA_DX9_ZERO_F32`, gfx11, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:487-494 @ e74d2436 -/
def rj_arith_v_fma_dx9_zero_f32_w64 : Mirror := fmaMirror64 [] (Fp.fmaEntryWave64 .gfx11 true)

/-- `V_FMAC_DX9_ZERO_F32`, gfx11, Wave32: `Fp.fmacDx9Entry`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:496-508 @ e74d2436 -/
def rj_arith_v_fmac_dx9_zero_f32_w32 : Mirror := fmacMirror32 [] Fp.fmacDx9Entry

/-- `V_FMAC_DX9_ZERO_F32`, gfx11, Wave64: `Fp.fmacDx9EntryWave64`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:510-522 @ e74d2436 -/
def rj_arith_v_fmac_dx9_zero_f32_w64 : Mirror := fmacMirror64 [] Fp.fmacDx9EntryWave64

/-- `V_FMAMK_F32`, gfx11, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:524-535 @ e74d2436 -/
def rj_arith_v_fmamk_f32_w32 : Mirror := literalMirror32 "trapsts" true .gfx11

/-- `V_FMAAK_F32`, gfx11, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:537-548 @ e74d2436 -/
def rj_arith_v_fmaak_f32_w32 : Mirror := literalMirror32 "trapsts" false .gfx11

/-- `V_FMAMK_F32`, gfx11, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:550-561 @ e74d2436 -/
def rj_arith_v_fmamk_f32_w64 : Mirror := literalMirror64 "trapsts" true .gfx11

/-- `V_FMAAK_F32`, gfx11, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:563-574 @ e74d2436 -/
def rj_arith_v_fmaak_f32_w64 : Mirror := literalMirror64 "trapsts" false .gfx11

/-- Mirror template of the separately rounded MAD entries (`d`, `a`, `b`, `c`; the unnamed
status pointer `excp_flag_user` is never written).
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:233-289 @ e74d2436 -/
def madMirror (n : Nat)
    (run : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Vgpr n)) : Mirror := fun f => do
  let old ← readStatus f ["excp_flag_user"]
  let exec ← f.exec n
  let d ← run f.flags exec (← f.instructionFlags) (← f.vgpr "d" n) (← f.vgpr "a" n)
    (← f.vgpr "b" n) (← f.vgpr "c" n)
  return fmaOut f.flags exec d old

/-- `V_MAD_F32`, Wave32: `Fp.madRun false`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:233-238 @ e74d2436 -/
def rj_arith_v_mad_f32_w32 : Mirror := madMirror 32 (Fp.madRun false)

/-- `V_MAD_F32`, Wave64: `Fp.madRun false`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:240-245 @ e74d2436 -/
def rj_arith_v_mad_f32_w64 : Mirror := madMirror 64 (Fp.madRun false)

/-- `V_MAD_LEGACY_F32`, Wave32: `Fp.madRun true`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:247-252 @ e74d2436 -/
def rj_arith_v_mad_legacy_f32_w32 : Mirror := madMirror 32 (Fp.madRun true)

/-- `V_MAD_LEGACY_F32`, Wave64: `Fp.madRun true`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:254-259 @ e74d2436 -/
def rj_arith_v_mad_legacy_f32_w64 : Mirror := madMirror 64 (Fp.madRun true)

/-- `V_MAD_F32`, gfx1010, Wave32: `Fp.madRunGfx1010 false`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:261-266 @ e74d2436 -/
def rj_arith_v_mad_f32_w32_gfx1010 : Mirror := madMirror 32 (Fp.madRunGfx1010 false)

/-- `V_MAD_F32`, gfx1010, Wave64: `Fp.madRunGfx1010 false`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:268-273 @ e74d2436 -/
def rj_arith_v_mad_f32_w64_gfx1010 : Mirror := madMirror 64 (Fp.madRunGfx1010 false)

/-- `V_MAD_LEGACY_F32`, gfx1010, Wave32: `Fp.madRunGfx1010 true`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:275-281 @ e74d2436 -/
def rj_arith_v_mad_legacy_f32_w32_gfx1010 : Mirror := madMirror 32 (Fp.madRunGfx1010 true)

/-- `V_MAD_LEGACY_F32`, gfx1010, Wave64: `Fp.madRunGfx1010 true`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:283-289 @ e74d2436 -/
def rj_arith_v_mad_legacy_f32_w64_gfx1010 : Mirror := madMirror 64 (Fp.madRunGfx1010 true)

namespace FpFmaDiv

/-- The registry of the FP FMA, division-helper and mixed-precision entries.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_fp.h:52-91 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_fma_f32_w32_gfx12,
    rj_arith_v_fma_dx9_zero_f32_w32_gfx12,
    rj_arith_v_fmac_f32_w32_gfx12,
    rj_arith_v_fmamk_f32_w32_gfx12,
    rj_arith_v_fmaak_f32_w32_gfx12,
    rj_arith_v_fma_f32_w64_gfx12,
    rj_arith_v_fma_dx9_zero_f32_w64_gfx12,
    rj_arith_v_fmac_f32_w64_gfx12,
    rj_arith_v_fmamk_f32_w64_gfx12,
    rj_arith_v_fmaak_f32_w64_gfx12,
    rj_arith_v_fma_f32_w32,
    rj_arith_v_fma_f32_w64,
    rj_arith_v_fmac_f32_w32,
    rj_arith_v_fmac_f32_w64,
    rj_arith_v_fma_dx9_zero_f32_w32,
    rj_arith_v_fma_dx9_zero_f32_w64,
    rj_arith_v_fmac_dx9_zero_f32_w32,
    rj_arith_v_fmac_dx9_zero_f32_w64,
    rj_arith_v_fmamk_f32_w32,
    rj_arith_v_fmaak_f32_w32,
    rj_arith_v_fmamk_f32_w64,
    rj_arith_v_fmaak_f32_w64,
    rj_arith_v_mad_f32_w32,
    rj_arith_v_mad_f32_w64,
    rj_arith_v_mad_legacy_f32_w32,
    rj_arith_v_mad_legacy_f32_w64,
    rj_arith_v_mad_f32_w32_gfx1010,
    rj_arith_v_mad_f32_w64_gfx1010,
    rj_arith_v_mad_legacy_f32_w32_gfx1010,
    rj_arith_v_mad_legacy_f32_w64_gfx1010]

end FpFmaDiv

end RjArith.Api
