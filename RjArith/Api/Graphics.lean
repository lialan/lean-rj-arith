-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Graphics.Cube
import RjArith.Amdgpu.Graphics.Mullit
import RjArith.Amdgpu.Graphics.Interp

/-!
# Graphics mirrors

Entry-point mirrors of `src/graphics` (declared in `rj_arith_graphics.h`): the cube-map
operations (`cube.cpp`), lit multiply (`mullit.cpp`) and parameter interpolation
(`interp32.cpp`, `interp16.cpp`, `interp_gfx10.cpp`). The kernels are in
`RjArith.Amdgpu.Graphics`.

NaN freedom (docs/SPEC.md §3, `inventory/db/semantic_mapping.jsonl` `nan_freedom`): the written
lanes of a binary32 destination are free on calls that run a loose model (`looseCall`): mode 0,
and mode 1 of the loose-only entries (their strict mode is rejected, so every mode-1 call
qualifies). Every other call is bit-exact: the exact modes and Compatibility run integer or
exact models (Compatibility of the loose-only MULLIT entries runs the exact model, not the
loose one). The unqualified gfx10 `P1`/`P2` interpolation entries are free in mode 0 only: the
inventory records their mode 1 and Compatibility as `unknown` (`closure-differs`). A binary16
destination half (`V_INTERP_P2_F16_F32`, gfx10 `V_INTERP_P2_F16`) frees only the half HIGH_D
selects; the other half is preserved and exact.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace Graphics

/-- Whether a call runs a loose model: mode 0, or mode 1 of a `lenient` (loose-only) entry.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def looseCall (flags : BitVec 64) (lenient : Bool := false) : Bool :=
  let s := flags &&& semanticsMask
  s == semLoose || (lenient && s == semBestEffort)

/-- A binary32 destination of `n` lanes, its written lanes free when `free`.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def f32Out {n : Nat} (name : String) (free : Bool) (exec : BitVec n) (d : Vgpr n) : Output n :=
  .vgprs { name, layout := ⟨.f32, 1⟩, rep := #v[d],
           free := if free then Freedom.written exec fun _ => true else Freedom.exact }

/-- The result of a three-source entry with one binary32 destination `d`. -/
def vop3Out {n : Nat} (flags : BitVec 64) (exec : BitVec n) (d : Vgpr n) : MirrorOut :=
  ⟨n, [f32Out "d" (looseCall flags) exec d]⟩

/-- A three-source graphics kernel of `n` lanes: flags, instruction flags, EXEC, D, A, B, C. -/
abbrev Kernel3 (n : Nat) :=
  BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Vgpr n → Vgpr n → Except RjError (Vgpr n)

/-- The mirror of a cube entry of `n` lanes.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:187-197 @ e74d2436 -/
def cubeMirror (n : Nat) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n)
    (← f.vgpr "c" n)
  return vop3Out f.flags exec d

/-- The result of a MULLIT entry: `d` (free on loose calls) and the unchanged status word.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:147-151 @ e74d2436 -/
def mullitOut {n : Nat} (statusName : String) (lenient : Bool) (flags : BitVec 64)
    (old : BitVec 32) (exec : BitVec n) (d : Vgpr n) : MirrorOut :=
  ⟨n, [f32Out "d" (looseCall flags lenient) exec d, .status statusName old]⟩

/-- The mirror of a MULLIT entry of `n` lanes with status word `statusName`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:234-244 @ e74d2436 -/
def mullitMirror (n : Nat) (statusName : String) (lenient : Bool) (k : Kernel3 n) : Mirror :=
  fun f => do
    let status ← f.word statusName 32
    let exec ← f.exec n
    let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n)
      (← f.vgpr "b" n) (← f.vgpr "c" n)
    return mullitOut statusName lenient f.flags status exec d

/-- A binary16 destination of `n` lanes whose half `high` (element 1) or low (element 0) is
written; that element of active lanes is free when `free`.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def f16HalfOut {n : Nat} (name : String) (free high : Bool) (exec : BitVec n) (d : Vgpr n) :
    Output n :=
  .vgprs { name, layout := ⟨.f16, 1⟩, rep := #v[d],
           free := if free then Freedom.written exec fun e => e == if high then 1 else 0
             else Freedom.exact }

/-- The result of an interpolation entry: binary32 `d`, or (`halfOut`) the binary16 half of `d`
that HIGH_D of the instruction flags selects; free on loose calls. -/
def interpOut {n : Nat} (halfOut : Bool) (flags inst : BitVec 64) (exec : BitVec n) (d : Vgpr n) :
    MirrorOut :=
  if halfOut then ⟨n, [f16HalfOut "d" (looseCall flags) (inst &&& aluHighD != 0) exec d]⟩
  else vop3Out flags exec d

/-- The mirror of an interpolation entry of `n` lanes (`halfOut`: a binary16 destination half).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:108-120 @ e74d2436 -/
def interpMirror (n : Nat) (halfOut : Bool) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let d ← k f.flags inst exec (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n) (← f.vgpr "c" n)
  return interpOut halfOut f.flags inst exec d

/-- The mirror of a gfx10 `V_INTERP_MOV_F32` entry of `n` lanes: B and C (absent from the frame)
are never read, so the kernel gets zero registers for them.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:331-337 @ e74d2436 -/
def interpMovMirror (n : Nat) (k : Kernel3 n) : Mirror := fun f => do
  let exec ← f.exec n
  let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n)
    (Vector.replicate n 0) (Vector.replicate n 0)
  return vop3Out f.flags exec d

/-! ## Cube-map operations (`cube.cpp`) -/

/-- `V_CUBEID_F32`: the cube face id, gfx12, Wave32 (`cubeEntry .id false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:189-197 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w32_gfx12 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .id false)

/-- `V_CUBESC_F32`: the S coordinate, gfx12, Wave32 (`cubeEntry .sc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:201-209 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w32_gfx12 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .sc false)

/-- `V_CUBETC_F32`: the T coordinate, gfx12, Wave32 (`cubeEntry .tc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:213-221 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w32_gfx12 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .tc false)

/-- `V_CUBEMA_F32`: twice the major axis, gfx12, Wave32 (`cubeEntry .ma false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:225-233 @ e74d2436 -/
def rj_arith_v_cubema_f32_w32_gfx12 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .ma false)

/-- `V_CUBEID_F32`: the cube face id, gfx12, Wave64 (`cubeEntryWave64 .id false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:237-245 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w64_gfx12 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .id false)

/-- `V_CUBESC_F32`: the S coordinate, gfx12, Wave64 (`cubeEntryWave64 .sc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:249-257 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w64_gfx12 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .sc false)

/-- `V_CUBETC_F32`: the T coordinate, gfx12, Wave64 (`cubeEntryWave64 .tc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:261-269 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w64_gfx12 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .tc false)

/-- `V_CUBEMA_F32`: twice the major axis, gfx12, Wave64 (`cubeEntryWave64 .ma false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:273-281 @ e74d2436 -/
def rj_arith_v_cubema_f32_w64_gfx12 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .ma false)

/-- `V_CUBEID_F32`: the cube face id, gfx11, Wave32 (`cubeEntry .id true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:285-293 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w32 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .id true)

/-- `V_CUBESC_F32`: the S coordinate, gfx11, Wave32 (`cubeEntry .sc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:310-318 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w32 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .sc true)

/-- `V_CUBETC_F32`: the T coordinate, gfx11, Wave32 (`cubeEntry .tc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:335-343 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w32 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .tc true)

/-- `V_CUBEMA_F32`: twice the major axis, gfx11, Wave32 (`cubeEntry .ma true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:360-368 @ e74d2436 -/
def rj_arith_v_cubema_f32_w32 : Mirror := cubeMirror 32 (Amdgpu.Graphics.cubeEntry .ma true)

/-- `V_CUBEID_F32`: the cube face id, gfx11, Wave64 (`cubeEntryWave64 .id true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:297-306 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w64 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .id true)

/-- `V_CUBESC_F32`: the S coordinate, gfx11, Wave64 (`cubeEntryWave64 .sc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:322-331 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w64 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .sc true)

/-- `V_CUBETC_F32`: the T coordinate, gfx11, Wave64 (`cubeEntryWave64 .tc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:347-356 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w64 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .tc true)

/-- `V_CUBEMA_F32`: twice the major axis, gfx11, Wave64 (`cubeEntryWave64 .ma true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:372-381 @ e74d2436 -/
def rj_arith_v_cubema_f32_w64 : Mirror := cubeMirror 64 (Amdgpu.Graphics.cubeEntryWave64 .ma true)

/-! ## Lit multiply (`mullit.cpp`) -/

/-- `V_MULLIT_F32`, gfx11, Wave32 (`mullitEntry true false`): Compatibility resolves to strict;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:234-244 @ e74d2436 -/
def rj_arith_v_mullit_f32_w32 : Mirror := mullitMirror 32 "trapsts" false (Amdgpu.Graphics.mullitEntry true false)

/-- `V_MULLIT_F32`, gfx11, Wave64 (`mullitEntryWave64 true false`): Compatibility resolves to strict;
`trapsts` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:249-259 @ e74d2436 -/
def rj_arith_v_mullit_f32_w64 : Mirror := mullitMirror 64 "trapsts" false (Amdgpu.Graphics.mullitEntryWave64 true false)

/-- `V_MULLIT_F32`, gfx12, Wave32 (`mullitEntry false false`): Compatibility resolves to strict;
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:264-274 @ e74d2436 -/
def rj_arith_v_mullit_f32_w32_gfx12 : Mirror := mullitMirror 32 "excp_flag_user" false (Amdgpu.Graphics.mullitEntry false false)

/-- `V_MULLIT_F32`, gfx12, Wave64 (`mullitEntryWave64 false false`): Compatibility resolves to strict;
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:279-289 @ e74d2436 -/
def rj_arith_v_mullit_f32_w64_gfx12 : Mirror := mullitMirror 64 "excp_flag_user" false (Amdgpu.Graphics.mullitEntryWave64 false false)

/-- `V_MULLIT_F32`, gfx1250, Wave32 (`mullitEntry false true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:293-302 @ e74d2436 -/
def rj_arith_v_mullit_f32_w32_gfx1250 : Mirror := mullitMirror 32 "excp_flag_user" true (Amdgpu.Graphics.mullitEntry false true)

/-- `V_MULLIT_F32`, gfx1250, Wave64 (`mullitEntryWave64 false true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:306-316 @ e74d2436 -/
def rj_arith_v_mullit_f32_w64_gfx1250 : Mirror := mullitMirror 64 "excp_flag_user" true (Amdgpu.Graphics.mullitEntryWave64 false true)

/-- `V_MULLIT_F32`, gfx10, Wave32 (`mullitEntry true true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:320-329 @ e74d2436 -/
def rj_arith_v_mullit_f32_w32_gfx10 : Mirror := mullitMirror 32 "excp_flag_user" true (Amdgpu.Graphics.mullitEntry true true)

/-- `V_MULLIT_F32`, gfx10, Wave64 (`mullitEntryWave64 true true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:333-343 @ e74d2436 -/
def rj_arith_v_mullit_f32_w64_gfx10 : Mirror := mullitMirror 64 "excp_flag_user" true (Amdgpu.Graphics.mullitEntryWave64 true true)

/-- `V_MULLIT_F32`, gfx1150, Wave32 (`mullitEntry true true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:347-356 @ e74d2436 -/
def rj_arith_v_mullit_f32_w32_gfx1150 : Mirror := mullitMirror 32 "excp_flag_user" true (Amdgpu.Graphics.mullitEntry true true)

/-- `V_MULLIT_F32`, gfx1150, Wave64 (`mullitEntryWave64 true true`): loose-only (Compatibility runs the exact model);
`excp_flag_user` is never written.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/mullit.cpp:360-370 @ e74d2436 -/
def rj_arith_v_mullit_f32_w64_gfx1150 : Mirror := mullitMirror 64 "excp_flag_user" true (Amdgpu.Graphics.mullitEntryWave64 true true)

/-! ## Parameter interpolation (`interp32.cpp`, `interp16.cpp`, `interp_gfx10.cpp`) -/

/-- `V_INTERP_P10_F32`, RDNA3/RDNA4, Wave32 (`interp32Entry false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:108-120 @ e74d2436 -/
def rj_arith_v_interp_p10_f32_w32 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interp32Entry false)

/-- `V_INTERP_P2_F32`, RDNA3/RDNA4, Wave32 (`interp32Entry true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:123-135 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w32 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interp32Entry true)

/-- `V_INTERP_P10_F32`, RDNA3/RDNA4, Wave64 (`interp32EntryWave64 false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:138-150 @ e74d2436 -/
def rj_arith_v_interp_p10_f32_w64 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interp32EntryWave64 false)

/-- `V_INTERP_P2_F32`, RDNA3/RDNA4, Wave64 (`interp32EntryWave64 true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp32.cpp:153-165 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w64 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interp32EntryWave64 true)

/-- `V_INTERP_P10_F16_F32`, RDNA3/RDNA4, Wave32 (`interp16Entry false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:217-230 @ e74d2436 -/
def rj_arith_v_interp_p10_f16_f32_w32 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interp16Entry false false)

/-- `V_INTERP_P2_F16_F32`, RDNA3/RDNA4, Wave32 (`interp16Entry true false`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:233-245 @ e74d2436 -/
def rj_arith_v_interp_p2_f16_f32_w32 : Mirror :=
  interpMirror 32 true (Amdgpu.Graphics.interp16Entry true false)

/-- `V_INTERP_P10_RTZ_F16_F32`, RDNA3/RDNA4, Wave32 (`interp16Entry false true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:248-261 @ e74d2436 -/
def rj_arith_v_interp_p10_rtz_f16_f32_w32 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interp16Entry false true)

/-- `V_INTERP_P2_RTZ_F16_F32`, RDNA3/RDNA4, Wave32 (`interp16Entry true true`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:264-277 @ e74d2436 -/
def rj_arith_v_interp_p2_rtz_f16_f32_w32 : Mirror :=
  interpMirror 32 true (Amdgpu.Graphics.interp16Entry true true)

/-- `V_INTERP_P10_F16_F32`, RDNA3/RDNA4, Wave64 (`interp16EntryWave64 false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:280-293 @ e74d2436 -/
def rj_arith_v_interp_p10_f16_f32_w64 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interp16EntryWave64 false false)

/-- `V_INTERP_P2_F16_F32`, RDNA3/RDNA4, Wave64 (`interp16EntryWave64 true false`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:296-308 @ e74d2436 -/
def rj_arith_v_interp_p2_f16_f32_w64 : Mirror :=
  interpMirror 64 true (Amdgpu.Graphics.interp16EntryWave64 true false)

/-- `V_INTERP_P10_RTZ_F16_F32`, RDNA3/RDNA4, Wave64 (`interp16EntryWave64 false true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:311-324 @ e74d2436 -/
def rj_arith_v_interp_p10_rtz_f16_f32_w64 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interp16EntryWave64 false true)

/-- `V_INTERP_P2_RTZ_F16_F32`, RDNA3/RDNA4, Wave64 (`interp16EntryWave64 true true`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp16.cpp:327-340 @ e74d2436 -/
def rj_arith_v_interp_p2_rtz_f16_f32_w64 : Mirror :=
  interpMirror 64 true (Amdgpu.Graphics.interp16EntryWave64 true true)

/-- `V_INTERP_MOV_F32`, gfx10, Wave32 (`interpGfx10Entry .mov true false`): binary32 `d`; B and C are not read.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:331-337 @ e74d2436 -/
def rj_arith_v_interp_mov_f32_w32_gfx10 : Mirror :=
  interpMovMirror 32 (Amdgpu.Graphics.interpGfx10Entry .mov true false)

/-- `V_INTERP_MOV_F32`, gfx10, Wave64 (`interpGfx10EntryWave64 .mov true false`): binary32 `d`; B and C are not read.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:339-345 @ e74d2436 -/
def rj_arith_v_interp_mov_f32_w64_gfx10 : Mirror :=
  interpMovMirror 64 (Amdgpu.Graphics.interpGfx10EntryWave64 .mov true false)

/-- `V_INTERP_P1_F32`, gfx10 unqualified (loose-only), Wave32 (`interpGfx10Entry .p1 false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:347-353 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w32_gfx10 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p1 false false)

/-- `V_INTERP_P1_F32`, gfx10 unqualified (loose-only), Wave64 (`interpGfx10EntryWave64 .p1 false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:355-361 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w64_gfx10 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p1 false false)

/-- `V_INTERP_P2_F32`, gfx10 unqualified (loose-only), Wave32 (`interpGfx10Entry .p2 false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:363-369 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w32_gfx10 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p2 false false)

/-- `V_INTERP_P2_F32`, gfx10 unqualified (loose-only), Wave64 (`interpGfx10EntryWave64 .p2 false false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:371-377 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w64_gfx10 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p2 false false)

/-- `V_INTERP_P1_F32`, gfx1010 (unfused), Wave32 (`interpGfx10Entry .p1 true true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:379-385 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w32_gfx1010 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p1 true true)

/-- `V_INTERP_P1_F32`, gfx1010 (unfused), Wave64 (`interpGfx10EntryWave64 .p1 true true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:387-393 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w64_gfx1010 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p1 true true)

/-- `V_INTERP_P2_F32`, gfx1010 (unfused), Wave32 (`interpGfx10Entry .p2 true true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:395-401 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w32_gfx1010 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p2 true true)

/-- `V_INTERP_P2_F32`, gfx1010 (unfused), Wave64 (`interpGfx10EntryWave64 .p2 true true`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:403-409 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w64_gfx1010 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p2 true true)

/-- `V_INTERP_P1_F32`, gfx1030, Wave32 (`interpGfx10Entry .p1 true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:411-417 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w32_gfx1030 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p1 true false)

/-- `V_INTERP_P1_F32`, gfx1030, Wave64 (`interpGfx10EntryWave64 .p1 true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:419-425 @ e74d2436 -/
def rj_arith_v_interp_p1_f32_w64_gfx1030 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p1 true false)

/-- `V_INTERP_P2_F32`, gfx1030, Wave32 (`interpGfx10Entry .p2 true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:427-433 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w32_gfx1030 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p2 true false)

/-- `V_INTERP_P2_F32`, gfx1030, Wave64 (`interpGfx10EntryWave64 .p2 true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:435-441 @ e74d2436 -/
def rj_arith_v_interp_p2_f32_w64_gfx1030 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p2 true false)

/-- `V_INTERP_P1LL_F16`, gfx10, Wave32 (`interpGfx10Entry .p1ll true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:443-449 @ e74d2436 -/
def rj_arith_v_interp_p1ll_f16_w32_gfx10 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p1ll true false)

/-- `V_INTERP_P1LL_F16`, gfx10, Wave64 (`interpGfx10EntryWave64 .p1ll true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:451-457 @ e74d2436 -/
def rj_arith_v_interp_p1ll_f16_w64_gfx10 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p1ll true false)

/-- `V_INTERP_P1LV_F16`, gfx10, Wave32 (`interpGfx10Entry .p1lv true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:459-465 @ e74d2436 -/
def rj_arith_v_interp_p1lv_f16_w32_gfx10 : Mirror :=
  interpMirror 32 false (Amdgpu.Graphics.interpGfx10Entry .p1lv true false)

/-- `V_INTERP_P1LV_F16`, gfx10, Wave64 (`interpGfx10EntryWave64 .p1lv true false`): binary32 `d`.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:467-473 @ e74d2436 -/
def rj_arith_v_interp_p1lv_f16_w64_gfx10 : Mirror :=
  interpMirror 64 false (Amdgpu.Graphics.interpGfx10EntryWave64 .p1lv true false)

/-- `V_INTERP_P2_F16`, gfx10, Wave32 (`interpGfx10Entry .p2Half true false`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:475-481 @ e74d2436 -/
def rj_arith_v_interp_p2_f16_w32_gfx10 : Mirror :=
  interpMirror 32 true (Amdgpu.Graphics.interpGfx10Entry .p2Half true false)

/-- `V_INTERP_P2_F16`, gfx10, Wave64 (`interpGfx10EntryWave64 .p2Half true false`): the binary16 half of `d` that HIGH_D selects.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/interp_gfx10.cpp:483-489 @ e74d2436 -/
def rj_arith_v_interp_p2_f16_w64_gfx10 : Mirror :=
  interpMirror 64 true (Amdgpu.Graphics.interpGfx10EntryWave64 .p2Half true false)

/-! ## Frame equations -/

theorem rj_arith_v_cubeid_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubeid_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .id false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubesc_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubesc_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .sc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubetc_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubetc_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .tc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubema_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubema_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .ma false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubeid_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubeid_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .id false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubesc_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubesc_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .sc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubetc_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubetc_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .tc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubema_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubema_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .ma false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubeid_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubeid_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .id true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w32, cubeMirror]

theorem rj_arith_v_cubesc_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubesc_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .sc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w32, cubeMirror]

theorem rj_arith_v_cubetc_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubetc_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .tc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w32, cubeMirror]

theorem rj_arith_v_cubema_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubema_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntry .ma true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w32, cubeMirror]

theorem rj_arith_v_cubeid_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubeid_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .id true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w64, cubeMirror]

theorem rj_arith_v_cubesc_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubesc_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .sc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w64, cubeMirror]

theorem rj_arith_v_cubetc_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubetc_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .tc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w64, cubeMirror]

theorem rj_arith_v_cubema_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubema_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      vop3Out flags exec <$> Amdgpu.Graphics.cubeEntryWave64 .ma true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w64, cubeMirror]

theorem rj_arith_v_mullit_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("trapsts", .ofWord status)]) =
      mullitOut "trapsts" false flags status exec <$>
        Amdgpu.Graphics.mullitEntry true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w32, mullitMirror]

theorem rj_arith_v_mullit_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("trapsts", .ofWord status)]) =
      mullitOut "trapsts" false flags status exec <$>
        Amdgpu.Graphics.mullitEntryWave64 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w64, mullitMirror]

theorem rj_arith_v_mullit_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" false flags status exec <$>
        Amdgpu.Graphics.mullitEntry false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w32_gfx12, mullitMirror]

theorem rj_arith_v_mullit_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" false flags status exec <$>
        Amdgpu.Graphics.mullitEntryWave64 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w64_gfx12, mullitMirror]

theorem rj_arith_v_mullit_f32_w32_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w32_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntry false true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w32_gfx1250, mullitMirror]

theorem rj_arith_v_mullit_f32_w64_gfx1250_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w64_gfx1250 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntryWave64 false true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w64_gfx1250, mullitMirror]

theorem rj_arith_v_mullit_f32_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntry true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w32_gfx10, mullitMirror]

theorem rj_arith_v_mullit_f32_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntryWave64 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w64_gfx10, mullitMirror]

theorem rj_arith_v_mullit_f32_w32_gfx1150_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w32_gfx1150 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntry true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w32_gfx1150, mullitMirror]

theorem rj_arith_v_mullit_f32_w64_gfx1150_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64)
    (status : BitVec 32) :
    rj_arith_v_mullit_f32_w64_gfx1150 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c),
        ("excp_flag_user", .ofWord status)]) =
      mullitOut "excp_flag_user" true flags status exec <$>
        Amdgpu.Graphics.mullitEntryWave64 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_mullit_f32_w64_gfx1150, mullitMirror]

theorem rj_arith_v_interp_p10_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p10_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp32Entry false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_f32_w32, interpMirror]

theorem rj_arith_v_interp_p2_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp32Entry true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w32, interpMirror]

theorem rj_arith_v_interp_p10_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p10_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp32EntryWave64 false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_f32_w64, interpMirror]

theorem rj_arith_v_interp_p2_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp32EntryWave64 true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w64, interpMirror]

theorem rj_arith_v_interp_p10_f16_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p10_f16_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp16Entry false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_f16_f32_w32, interpMirror]

theorem rj_arith_v_interp_p2_f16_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f16_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interp16Entry true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f16_f32_w32, interpMirror]

theorem rj_arith_v_interp_p10_rtz_f16_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p10_rtz_f16_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp16Entry false true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_rtz_f16_f32_w32, interpMirror]

theorem rj_arith_v_interp_p2_rtz_f16_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_rtz_f16_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interp16Entry true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_rtz_f16_f32_w32, interpMirror]

theorem rj_arith_v_interp_p10_f16_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p10_f16_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp16EntryWave64 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_f16_f32_w64, interpMirror]

theorem rj_arith_v_interp_p2_f16_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f16_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interp16EntryWave64 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f16_f32_w64, interpMirror]

theorem rj_arith_v_interp_p10_rtz_f16_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p10_rtz_f16_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interp16EntryWave64 false true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p10_rtz_f16_f32_w64, interpMirror]

theorem rj_arith_v_interp_p2_rtz_f16_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_rtz_f16_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interp16EntryWave64 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_rtz_f16_f32_w64, interpMirror]

theorem rj_arith_v_interp_mov_f32_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vgpr 32) :
    rj_arith_v_interp_mov_f32_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      vop3Out flags exec <$>
        Amdgpu.Graphics.interpGfx10Entry .mov true false flags inst exec d a (Vector.replicate 32 0) (Vector.replicate 32 0) := by
  frame_simp [rj_arith_v_interp_mov_f32_w32_gfx10, interpMovMirror]

theorem rj_arith_v_interp_mov_f32_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a : Vgpr 64) :
    rj_arith_v_interp_mov_f32_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a)]) =
      vop3Out flags exec <$>
        Amdgpu.Graphics.interpGfx10EntryWave64 .mov true false flags inst exec d a (Vector.replicate 64 0) (Vector.replicate 64 0) := by
  frame_simp [rj_arith_v_interp_mov_f32_w64_gfx10, interpMovMirror]

theorem rj_arith_v_interp_p1_f32_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p1_f32_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p1 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w32_gfx10, interpMirror]

theorem rj_arith_v_interp_p1_f32_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p1_f32_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p1 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w64_gfx10, interpMirror]

theorem rj_arith_v_interp_p2_f32_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f32_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p2 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w32_gfx10, interpMirror]

theorem rj_arith_v_interp_p2_f32_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f32_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p2 false false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w64_gfx10, interpMirror]

theorem rj_arith_v_interp_p1_f32_w32_gfx1010_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p1_f32_w32_gfx1010 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p1 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w32_gfx1010, interpMirror]

theorem rj_arith_v_interp_p1_f32_w64_gfx1010_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p1_f32_w64_gfx1010 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p1 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w64_gfx1010, interpMirror]

theorem rj_arith_v_interp_p2_f32_w32_gfx1010_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f32_w32_gfx1010 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p2 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w32_gfx1010, interpMirror]

theorem rj_arith_v_interp_p2_f32_w64_gfx1010_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f32_w64_gfx1010 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p2 true true flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w64_gfx1010, interpMirror]

theorem rj_arith_v_interp_p1_f32_w32_gfx1030_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p1_f32_w32_gfx1030 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p1 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w32_gfx1030, interpMirror]

theorem rj_arith_v_interp_p1_f32_w64_gfx1030_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p1_f32_w64_gfx1030 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p1 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1_f32_w64_gfx1030, interpMirror]

theorem rj_arith_v_interp_p2_f32_w32_gfx1030_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f32_w32_gfx1030 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p2 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w32_gfx1030, interpMirror]

theorem rj_arith_v_interp_p2_f32_w64_gfx1030_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f32_w64_gfx1030 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p2 true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f32_w64_gfx1030, interpMirror]

theorem rj_arith_v_interp_p1ll_f16_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p1ll_f16_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p1ll true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1ll_f16_w32_gfx10, interpMirror]

theorem rj_arith_v_interp_p1ll_f16_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p1ll_f16_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p1ll true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1ll_f16_w64_gfx10, interpMirror]

theorem rj_arith_v_interp_p1lv_f16_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p1lv_f16_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p1lv true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1lv_f16_w32_gfx10, interpMirror]

theorem rj_arith_v_interp_p1lv_f16_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p1lv_f16_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut false flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p1lv true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p1lv_f16_w64_gfx10, interpMirror]

theorem rj_arith_v_interp_p2_f16_w32_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_interp_p2_f16_w32_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interpGfx10Entry .p2Half true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f16_w32_gfx10, interpMirror]

theorem rj_arith_v_interp_p2_f16_w64_gfx10_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_interp_p2_f16_w64_gfx10 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      interpOut true flags inst exec <$> Amdgpu.Graphics.interpGfx10EntryWave64 .p2Half true false flags inst exec d a b c := by
  frame_simp [rj_arith_v_interp_p2_f16_w64_gfx10, interpMirror]

/-- The graphics registry: every in-scope `src/graphics` entry point.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:1-431 @ e74d2436 -/
def registry : List (String × Mirror) :=
  mirrors% [rj_arith_v_cubeid_f32_w32_gfx12,
    rj_arith_v_cubesc_f32_w32_gfx12,
    rj_arith_v_cubetc_f32_w32_gfx12,
    rj_arith_v_cubema_f32_w32_gfx12,
    rj_arith_v_cubeid_f32_w64_gfx12,
    rj_arith_v_cubesc_f32_w64_gfx12,
    rj_arith_v_cubetc_f32_w64_gfx12,
    rj_arith_v_cubema_f32_w64_gfx12,
    rj_arith_v_cubeid_f32_w32,
    rj_arith_v_cubesc_f32_w32,
    rj_arith_v_cubetc_f32_w32,
    rj_arith_v_cubema_f32_w32,
    rj_arith_v_cubeid_f32_w64,
    rj_arith_v_cubesc_f32_w64,
    rj_arith_v_cubetc_f32_w64,
    rj_arith_v_cubema_f32_w64,
    rj_arith_v_mullit_f32_w32,
    rj_arith_v_mullit_f32_w64,
    rj_arith_v_mullit_f32_w32_gfx12,
    rj_arith_v_mullit_f32_w64_gfx12,
    rj_arith_v_mullit_f32_w32_gfx1250,
    rj_arith_v_mullit_f32_w64_gfx1250,
    rj_arith_v_mullit_f32_w32_gfx10,
    rj_arith_v_mullit_f32_w64_gfx10,
    rj_arith_v_mullit_f32_w32_gfx1150,
    rj_arith_v_mullit_f32_w64_gfx1150,
    rj_arith_v_interp_p10_f32_w32,
    rj_arith_v_interp_p2_f32_w32,
    rj_arith_v_interp_p10_f32_w64,
    rj_arith_v_interp_p2_f32_w64,
    rj_arith_v_interp_p10_f16_f32_w32,
    rj_arith_v_interp_p2_f16_f32_w32,
    rj_arith_v_interp_p10_rtz_f16_f32_w32,
    rj_arith_v_interp_p2_rtz_f16_f32_w32,
    rj_arith_v_interp_p10_f16_f32_w64,
    rj_arith_v_interp_p2_f16_f32_w64,
    rj_arith_v_interp_p10_rtz_f16_f32_w64,
    rj_arith_v_interp_p2_rtz_f16_f32_w64,
    rj_arith_v_interp_mov_f32_w32_gfx10,
    rj_arith_v_interp_mov_f32_w64_gfx10,
    rj_arith_v_interp_p1_f32_w32_gfx10,
    rj_arith_v_interp_p1_f32_w64_gfx10,
    rj_arith_v_interp_p2_f32_w32_gfx10,
    rj_arith_v_interp_p2_f32_w64_gfx10,
    rj_arith_v_interp_p1_f32_w32_gfx1010,
    rj_arith_v_interp_p1_f32_w64_gfx1010,
    rj_arith_v_interp_p2_f32_w32_gfx1010,
    rj_arith_v_interp_p2_f32_w64_gfx1010,
    rj_arith_v_interp_p1_f32_w32_gfx1030,
    rj_arith_v_interp_p1_f32_w64_gfx1030,
    rj_arith_v_interp_p2_f32_w32_gfx1030,
    rj_arith_v_interp_p2_f32_w64_gfx1030,
    rj_arith_v_interp_p1ll_f16_w32_gfx10,
    rj_arith_v_interp_p1ll_f16_w64_gfx10,
    rj_arith_v_interp_p1lv_f16_w32_gfx10,
    rj_arith_v_interp_p1lv_f16_w64_gfx10,
    rj_arith_v_interp_p2_f16_w32_gfx10,
    rj_arith_v_interp_p2_f16_w64_gfx10]

end Graphics

end RjArith.Api
