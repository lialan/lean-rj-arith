-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Mixed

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

/-! ## Mixed-precision FMA and MAD -/

/-- Whether the semantics field of `flags` is `s`. -/
def semIs (flags s : BitVec 64) : Bool := flags &&& semanticsMask == s

/-- A mixed FMA/MAD result: `d` with element format `fmt` (FP32, or FP16/BF16 halves of which
`dst` writes one), free on the written elements of the written lanes of a loose call; status
words unchanged. -/
def mixedOut {n : Nat} (fmt : ElemFormat) (dst : Fp.MixedDst) (loose : Bool) (written : BitVec n)
    (d : Vgpr n) (status : List (String × BitVec 32)) : MirrorOut :=
  let o : OutOperand n :=
    { name := "d", layout := ⟨fmt, 1⟩, rep := #v[d], free := fmaDivFree loose written dst.written }
  ⟨n, .vgprs o :: status.map fun (name, old) => .status name old⟩

/-- Mirror template of the Wave32 mixed entries (`d`, `a`, `b`, `c`): `loose flags inst` tells
whether the call runs the loose model; DPP routes A (`Fp.dppWritten`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:23-152 @ e74d2436 -/
def mixedMirror32 (fmt : ElemFormat) (dst : Fp.MixedDst) (status : String)
    (loose : BitVec 64 → BitVec 64 → Bool)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f [status]
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 32
  let d ← run f.flags exec inst (← f.vgpr "d" 32) a (← f.vgpr "b" 32) (← f.vgpr "c" 32)
  return mixedOut fmt dst (loose f.flags inst) (Fp.dppWritten exec inst a) d old

/-- Mirror template of the Wave64 mixed entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:154-179 @ e74d2436 -/
def mixedMirror64 (fmt : ElemFormat) (dst : Fp.MixedDst) (status : String)
    (loose : BitVec 64 → BitVec 64 → Bool)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f [status]
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let a ← f.vgpr "a" 64
  let d ← run f.flags exec inst (← f.vgpr "d" 64) a (← f.vgpr "b" 64) (← f.vgpr "c" 64)
  return mixedOut fmt dst (loose f.flags inst) (Fp.dppWrittenWave64 exec inst a) d old

/-- Mode 0 only: the entries resolving Compatibility to an exact mode or to best-effort's exact
path. -/
def looseOnly0 (flags _inst : BitVec 64) : Bool := semIs flags semLoose

/-- Modes 0 and 1: entries whose best-effort mode runs the loose model. -/
def looseModes01 (flags _inst : BitVec 64) : Bool := semIs flags semLoose || semIs flags semBestEffort

/-- `V_FMA_MIX_F32`, gfx12, Wave32: `Fp.mixedFmaEntry .float .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:183-195 @ e74d2436 -/
def rj_arith_v_fma_mix_f32_w32_gfx12 : Mirror :=
  mixedMirror32 .f32 .float "excp_flag_user" looseOnly0 (Fp.mixedFmaEntry .float .gfx12)

/-- `V_FMA_MIXLO_F16`, gfx12, Wave32: `Fp.mixedFmaEntry .low .gfx12` (mode 3 computes without
writing status).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:197-210 @ e74d2436 -/
def rj_arith_v_fma_mixlo_f16_w32_gfx12 : Mirror :=
  mixedMirror32 .f16 .low "excp_flag_user" looseOnly0 (Fp.mixedFmaEntry .low .gfx12)

/-- `V_FMA_MIXHI_F16`, gfx12, Wave32: `Fp.mixedFmaEntry .high .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:212-225 @ e74d2436 -/
def rj_arith_v_fma_mixhi_f16_w32_gfx12 : Mirror :=
  mixedMirror32 .f16 .high "excp_flag_user" looseOnly0 (Fp.mixedFmaEntry .high .gfx12)

/-- `V_FMA_MIX_F32`, gfx12, Wave64: `Fp.mixedFmaEntryWave64 .float .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:227-239 @ e74d2436 -/
def rj_arith_v_fma_mix_f32_w64_gfx12 : Mirror :=
  mixedMirror64 .f32 .float "excp_flag_user" looseOnly0 (Fp.mixedFmaEntryWave64 .float .gfx12)

/-- `V_FMA_MIXLO_F16`, gfx12, Wave64: `Fp.mixedFmaEntryWave64 .low .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:241-255 @ e74d2436 -/
def rj_arith_v_fma_mixlo_f16_w64_gfx12 : Mirror :=
  mixedMirror64 .f16 .low "excp_flag_user" looseOnly0 (Fp.mixedFmaEntryWave64 .low .gfx12)

/-- `V_FMA_MIXHI_F16`, gfx12, Wave64: `Fp.mixedFmaEntryWave64 .high .gfx12`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:257-270 @ e74d2436 -/
def rj_arith_v_fma_mixhi_f16_w64_gfx12 : Mirror :=
  mixedMirror64 .f16 .high "excp_flag_user" looseOnly0 (Fp.mixedFmaEntryWave64 .high .gfx12)

/-- `V_FMA_MIX_F32`, gfx11, Wave32: `Fp.mixedFmaEntry .float .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:272-284 @ e74d2436 -/
def rj_arith_v_fma_mix_f32_w32 : Mirror :=
  mixedMirror32 .f32 .float "trapsts" looseOnly0 (Fp.mixedFmaEntry .float .gfx11)

/-- `V_FMA_MIXLO_F16`, gfx11, Wave32: `Fp.mixedFmaEntry .low .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:286-298 @ e74d2436 -/
def rj_arith_v_fma_mixlo_f16_w32 : Mirror :=
  mixedMirror32 .f16 .low "trapsts" looseOnly0 (Fp.mixedFmaEntry .low .gfx11)

/-- `V_FMA_MIXHI_F16`, gfx11, Wave32: `Fp.mixedFmaEntry .high .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:300-312 @ e74d2436 -/
def rj_arith_v_fma_mixhi_f16_w32 : Mirror :=
  mixedMirror32 .f16 .high "trapsts" looseOnly0 (Fp.mixedFmaEntry .high .gfx11)

/-- `V_FMA_MIX_F32`, gfx11, Wave64: `Fp.mixedFmaEntryWave64 .float .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:314-326 @ e74d2436 -/
def rj_arith_v_fma_mix_f32_w64 : Mirror :=
  mixedMirror64 .f32 .float "trapsts" looseOnly0 (Fp.mixedFmaEntryWave64 .float .gfx11)

/-- `V_FMA_MIXLO_F16`, gfx11, Wave64: `Fp.mixedFmaEntryWave64 .low .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:328-340 @ e74d2436 -/
def rj_arith_v_fma_mixlo_f16_w64 : Mirror :=
  mixedMirror64 .f16 .low "trapsts" looseOnly0 (Fp.mixedFmaEntryWave64 .low .gfx11)

/-- `V_FMA_MIXHI_F16`, gfx11, Wave64: `Fp.mixedFmaEntryWave64 .high .gfx11`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:342-354 @ e74d2436 -/
def rj_arith_v_fma_mixhi_f16_w64 : Mirror :=
  mixedMirror64 .f16 .high "trapsts" looseOnly0 (Fp.mixedFmaEntryWave64 .high .gfx11)

/-- `V_MAD_MIX_F32`, Wave32: `Fp.mixedMadRun .float` (loose in modes 0 and 1).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:107-113 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w32 : Mirror :=
  mixedMirror32 .f32 .float "trapsts" looseModes01 (Fp.mixedMadRun .float)

/-- `V_MAD_MIX_F32`, Wave64: `Fp.mixedMadRun .float`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:115-121 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w64 : Mirror :=
  mixedMirror64 .f32 .float "trapsts" looseModes01 (Fp.mixedMadRun .float)

/-- `V_MAD_MIXLO_F16`, Wave32: `Fp.mixedMadRun .low`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:123-129 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w32 : Mirror :=
  mixedMirror32 .f16 .low "trapsts" looseModes01 (Fp.mixedMadRun .low)

/-- `V_MAD_MIXLO_F16`, Wave64: `Fp.mixedMadRun .low`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:131-137 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w64 : Mirror :=
  mixedMirror64 .f16 .low "trapsts" looseModes01 (Fp.mixedMadRun .low)

/-- `V_MAD_MIXHI_F16`, Wave32: `Fp.mixedMadRun .high`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:139-145 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w32 : Mirror :=
  mixedMirror32 .f16 .high "trapsts" looseModes01 (Fp.mixedMadRun .high)

/-- `V_MAD_MIXHI_F16`, Wave64: `Fp.mixedMadRun .high`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:147-153 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w64 : Mirror :=
  mixedMirror64 .f16 .high "trapsts" looseModes01 (Fp.mixedMadRun .high)

/-- `V_MAD_MIX_F32`, gfx950, Wave32: `Fp.mixedMadGfx950` over the gfx11 FMA_MIX entry; loose when
the call runs the MAD model in mode 0 or 1 (`Fp.mixedMadGfx950Loose`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:198-204 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w32_gfx950 : Mirror :=
  mixedMirror32 .f32 .float "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .float (Fp.mixedFmaEntry .float .gfx11))

/-- `V_MAD_MIX_F32`, gfx950, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:206-212 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w64_gfx950 : Mirror :=
  mixedMirror64 .f32 .float "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .float (Fp.mixedFmaEntryWave64 .float .gfx11))

/-- `V_MAD_MIXLO_F16`, gfx950, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:214-220 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w32_gfx950 : Mirror :=
  mixedMirror32 .f16 .low "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .low (Fp.mixedFmaEntry .low .gfx11))

/-- `V_MAD_MIXLO_F16`, gfx950, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:222-228 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w64_gfx950 : Mirror :=
  mixedMirror64 .f16 .low "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .low (Fp.mixedFmaEntryWave64 .low .gfx11))

/-- `V_MAD_MIXHI_F16`, gfx950, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:230-236 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w32_gfx950 : Mirror :=
  mixedMirror32 .f16 .high "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .high (Fp.mixedFmaEntry .high .gfx11))

/-- `V_MAD_MIXHI_F16`, gfx950, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_mad.cpp:238-244 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w64_gfx950 : Mirror :=
  mixedMirror64 .f16 .high "trapsts" Fp.mixedMadGfx950Loose
    (Fp.mixedMadGfx950 .high (Fp.mixedFmaEntryWave64 .high .gfx11))

/-- `V_MAD_MIX_F32`, gfx908, Wave32: `Fp.mixedFmaGfx908 .float` (best-effort and Compatibility
run the exact FP32 step).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:96-103 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w32_gfx908 : Mirror :=
  mixedMirror32 .f32 .float "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .float)

/-- `V_MAD_MIX_F32`, gfx908, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:105-112 @ e74d2436 -/
def rj_arith_v_mad_mix_f32_w64_gfx908 : Mirror :=
  mixedMirror64 .f32 .float "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .float)

/-- `V_MAD_MIXLO_F16`, gfx908, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:114-121 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w32_gfx908 : Mirror :=
  mixedMirror32 .f16 .low "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .low)

/-- `V_MAD_MIXLO_F16`, gfx908, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:123-130 @ e74d2436 -/
def rj_arith_v_mad_mixlo_f16_w64_gfx908 : Mirror :=
  mixedMirror64 .f16 .low "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .low)

/-- `V_MAD_MIXHI_F16`, gfx908, Wave32.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:132-139 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w32_gfx908 : Mirror :=
  mixedMirror32 .f16 .high "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .high)

/-- `V_MAD_MIXHI_F16`, gfx908, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma_gfx908.cpp:141-148 @ e74d2436 -/
def rj_arith_v_mad_mixhi_f16_w64_gfx908 : Mirror :=
  mixedMirror64 .f16 .high "trapsts" looseOnly0 (Fp.mixedFmaGfx908 .high)

/-- `V_FMA_MIX_F32_BF16`, gfx1250, Wave32: `Fp.mixedBf16 .float`; loose in modes 0, 1 and
Compatibility (all host `fmaf`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:171-177 @ e74d2436 -/
def rj_arith_v_fma_mix_f32_bf16_w32 : Mirror :=
  mixedMirror32 .f32 .float "excp_flag_user"
    (fun flags inst => looseModes01 flags inst || semIs flags semCompatibility)
    (Fp.mixedBf16 .float)

/-- `V_FMA_MIXLO_BF16`, gfx1250, Wave32: `Fp.mixedBf16 .low`; loose in modes 0 and 1
(Compatibility rounds finite results through its own exact model).
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:179-186 @ e74d2436 -/
def rj_arith_v_fma_mixlo_bf16_w32 : Mirror :=
  mixedMirror32 .bf16 .low "excp_flag_user" looseModes01 (Fp.mixedBf16 .low)

/-- `V_FMA_MIXHI_BF16`, gfx1250, Wave32: `Fp.mixedBf16 .high`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:188-195 @ e74d2436 -/
def rj_arith_v_fma_mixhi_bf16_w32 : Mirror :=
  mixedMirror32 .bf16 .high "excp_flag_user" looseModes01 (Fp.mixedBf16 .high)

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
    rj_arith_v_mad_legacy_f32_w64_gfx1010,
    rj_arith_v_fma_mix_f32_w32_gfx12,
    rj_arith_v_fma_mixlo_f16_w32_gfx12,
    rj_arith_v_fma_mixhi_f16_w32_gfx12,
    rj_arith_v_fma_mix_f32_w64_gfx12,
    rj_arith_v_fma_mixlo_f16_w64_gfx12,
    rj_arith_v_fma_mixhi_f16_w64_gfx12,
    rj_arith_v_fma_mix_f32_w32,
    rj_arith_v_fma_mixlo_f16_w32,
    rj_arith_v_fma_mixhi_f16_w32,
    rj_arith_v_fma_mix_f32_w64,
    rj_arith_v_fma_mixlo_f16_w64,
    rj_arith_v_fma_mixhi_f16_w64,
    rj_arith_v_mad_mix_f32_w32,
    rj_arith_v_mad_mix_f32_w64,
    rj_arith_v_mad_mixlo_f16_w32,
    rj_arith_v_mad_mixlo_f16_w64,
    rj_arith_v_mad_mixhi_f16_w32,
    rj_arith_v_mad_mixhi_f16_w64,
    rj_arith_v_mad_mix_f32_w32_gfx950,
    rj_arith_v_mad_mix_f32_w64_gfx950,
    rj_arith_v_mad_mixlo_f16_w32_gfx950,
    rj_arith_v_mad_mixlo_f16_w64_gfx950,
    rj_arith_v_mad_mixhi_f16_w32_gfx950,
    rj_arith_v_mad_mixhi_f16_w64_gfx950,
    rj_arith_v_mad_mix_f32_w32_gfx908,
    rj_arith_v_mad_mix_f32_w64_gfx908,
    rj_arith_v_mad_mixlo_f16_w32_gfx908,
    rj_arith_v_mad_mixlo_f16_w64_gfx908,
    rj_arith_v_mad_mixhi_f16_w32_gfx908,
    rj_arith_v_mad_mixhi_f16_w64_gfx908,
    rj_arith_v_fma_mix_f32_bf16_w32,
    rj_arith_v_fma_mixlo_bf16_w32,
    rj_arith_v_fma_mixhi_bf16_w32]

end FpFmaDiv

end RjArith.Api
