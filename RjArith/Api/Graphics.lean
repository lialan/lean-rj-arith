-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Graphics.Cube
import RjArith.Amdgpu.Graphics.Mullit

/-!
# Graphics mirrors

Entry-point mirrors of `src/graphics` (declared in `rj_arith_graphics.h`): the cube-map
operations (`cube.cpp`) and lit multiply (`mullit.cpp`). The kernels are in
`RjArith.Amdgpu.Graphics`.

NaN freedom (docs/SPEC.md §3, `inventory/db/semantic_mapping.jsonl` `nan_freedom`): the written
lanes of a binary32 destination are free on calls that run a loose model (`looseCall`): mode 0,
and mode 1 of the loose-only entries (their strict mode is rejected, so every mode-1 call
qualifies). Every other call is bit-exact: the exact modes and Compatibility run integer or
exact models (Compatibility of the loose-only MULLIT entries runs the exact model, not the
loose one).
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
    rj_arith_v_mullit_f32_w64_gfx1150]

end Graphics

end RjArith.Api
