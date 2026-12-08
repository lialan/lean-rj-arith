-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Graphics.Cube

/-!
# Graphics mirrors

Entry-point mirrors of `src/graphics` (declared in `rj_arith_graphics.h`): the cube-map
operations (`cube.cpp`). The kernels are in `RjArith.Amdgpu.Graphics`.

NaN freedom (docs/SPEC.md §3, `inventory/db/semantic_mapping.jsonl` `nan_freedom`): in mode 0
the written lanes of a binary32 destination are free; every other mode is bit-exact unless a
section says otherwise.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace Graphics

/-- A binary32 destination `d` of `n` lanes: the written lanes are free in mode 0 (the loose
model), exact otherwise.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def graphicsF32Out {n : Nat} (flags : BitVec 64) (exec : BitVec n) (d : Vgpr n) : MirrorOut :=
  let free : Freedom n :=
    if flags &&& semanticsMask == semLoose then Freedom.written exec fun _ => true
    else Freedom.exact
  ⟨n, [.vgprs { name := "d", layout := ⟨.f32, 1⟩, rep := #v[d], free }]⟩

/-- The mirror of a three-source graphics entry of `n` lanes with one binary32 destination.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:187-197 @ e74d2436 -/
def cubeMirror (n : Nat)
    (k : BitVec 64 → BitVec 64 → BitVec n → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Vgpr n)) : Mirror := fun f => do
  let exec ← f.exec n
  let d ← k f.flags (← f.instructionFlags) exec (← f.vgpr "d" n) (← f.vgpr "a" n) (← f.vgpr "b" n)
    (← f.vgpr "c" n)
  return graphicsF32Out f.flags exec d

/-! ## Cube-map operations (`cube.cpp`) -/

/-- `V_CUBEID_F32`: the cube face id, gfx12, Wave32 (`cubeEntry .id false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:189-197 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w32_gfx12 : Mirror := cubeMirror 32 (Graphics.cubeEntry .id false)

/-- `V_CUBESC_F32`: the S coordinate, gfx12, Wave32 (`cubeEntry .sc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:201-209 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w32_gfx12 : Mirror := cubeMirror 32 (Graphics.cubeEntry .sc false)

/-- `V_CUBETC_F32`: the T coordinate, gfx12, Wave32 (`cubeEntry .tc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:213-221 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w32_gfx12 : Mirror := cubeMirror 32 (Graphics.cubeEntry .tc false)

/-- `V_CUBEMA_F32`: twice the major axis, gfx12, Wave32 (`cubeEntry .ma false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:225-233 @ e74d2436 -/
def rj_arith_v_cubema_f32_w32_gfx12 : Mirror := cubeMirror 32 (Graphics.cubeEntry .ma false)

/-- `V_CUBEID_F32`: the cube face id, gfx12, Wave64 (`cubeEntryWave64 .id false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:237-245 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w64_gfx12 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .id false)

/-- `V_CUBESC_F32`: the S coordinate, gfx12, Wave64 (`cubeEntryWave64 .sc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:249-257 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w64_gfx12 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .sc false)

/-- `V_CUBETC_F32`: the T coordinate, gfx12, Wave64 (`cubeEntryWave64 .tc false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:261-269 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w64_gfx12 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .tc false)

/-- `V_CUBEMA_F32`: twice the major axis, gfx12, Wave64 (`cubeEntryWave64 .ma false`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:273-281 @ e74d2436 -/
def rj_arith_v_cubema_f32_w64_gfx12 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .ma false)

/-- `V_CUBEID_F32`: the cube face id, gfx11, Wave32 (`cubeEntry .id true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:285-293 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w32 : Mirror := cubeMirror 32 (Graphics.cubeEntry .id true)

/-- `V_CUBESC_F32`: the S coordinate, gfx11, Wave32 (`cubeEntry .sc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:310-318 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w32 : Mirror := cubeMirror 32 (Graphics.cubeEntry .sc true)

/-- `V_CUBETC_F32`: the T coordinate, gfx11, Wave32 (`cubeEntry .tc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:335-343 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w32 : Mirror := cubeMirror 32 (Graphics.cubeEntry .tc true)

/-- `V_CUBEMA_F32`: twice the major axis, gfx11, Wave32 (`cubeEntry .ma true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:360-368 @ e74d2436 -/
def rj_arith_v_cubema_f32_w32 : Mirror := cubeMirror 32 (Graphics.cubeEntry .ma true)

/-- `V_CUBEID_F32`: the cube face id, gfx11, Wave64 (`cubeEntryWave64 .id true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:297-306 @ e74d2436 -/
def rj_arith_v_cubeid_f32_w64 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .id true)

/-- `V_CUBESC_F32`: the S coordinate, gfx11, Wave64 (`cubeEntryWave64 .sc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:322-331 @ e74d2436 -/
def rj_arith_v_cubesc_f32_w64 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .sc true)

/-- `V_CUBETC_F32`: the T coordinate, gfx11, Wave64 (`cubeEntryWave64 .tc true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:347-356 @ e74d2436 -/
def rj_arith_v_cubetc_f32_w64 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .tc true)

/-- `V_CUBEMA_F32`: twice the major axis, gfx11, Wave64 (`cubeEntryWave64 .ma true`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/cube.cpp:372-381 @ e74d2436 -/
def rj_arith_v_cubema_f32_w64 : Mirror := cubeMirror 64 (Graphics.cubeEntryWave64 .ma true)

/-! ## Frame equations -/

theorem rj_arith_v_cubeid_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubeid_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .id false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubesc_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubesc_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .sc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubetc_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubetc_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .tc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubema_f32_w32_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubema_f32_w32_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .ma false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w32_gfx12, cubeMirror]

theorem rj_arith_v_cubeid_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubeid_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .id false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubesc_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubesc_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .sc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubetc_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubetc_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .tc false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubema_f32_w64_gfx12_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubema_f32_w64_gfx12 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .ma false flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w64_gfx12, cubeMirror]

theorem rj_arith_v_cubeid_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubeid_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .id true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w32, cubeMirror]

theorem rj_arith_v_cubesc_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubesc_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .sc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w32, cubeMirror]

theorem rj_arith_v_cubetc_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubetc_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .tc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w32, cubeMirror]

theorem rj_arith_v_cubema_f32_w32_eq (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vgpr 32) :
    rj_arith_v_cubema_f32_w32 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntry .ma true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w32, cubeMirror]

theorem rj_arith_v_cubeid_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubeid_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .id true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubeid_f32_w64, cubeMirror]

theorem rj_arith_v_cubesc_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubesc_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .sc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubesc_f32_w64, cubeMirror]

theorem rj_arith_v_cubetc_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubetc_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .tc true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubetc_f32_w64, cubeMirror]

theorem rj_arith_v_cubema_f32_w64_eq (flags inst : BitVec 64) (exec : BitVec 64) (d a b c : Vgpr 64) :
    rj_arith_v_cubema_f32_w64 (.complete flags (some inst) (some exec.toNat)
      [("d", .ofVgpr d), ("a", .ofVgpr a), ("b", .ofVgpr b), ("c", .ofVgpr c)]) =
      graphicsF32Out flags exec <$> Graphics.cubeEntryWave64 .ma true flags inst exec d a b c := by
  frame_simp [rj_arith_v_cubema_f32_w64, cubeMirror]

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
    rj_arith_v_cubema_f32_w64]

end Graphics

end RjArith.Api
