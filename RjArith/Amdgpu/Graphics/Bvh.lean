-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Graphics.Rounding

/-!
# IMAGE_BVH_INTERSECT_RAY

The intersection arithmetic of `IMAGE_BVH_INTERSECT_RAY`/`IMAGE_BVH64_INTERSECT_RAY` on already
fetched nodes (`bvh.cpp`, `bvh_kernel.h`, the scalar CPU level 0 path): per active lane with a
successful fetch, a box node (FP16 or FP32 bounds) gives four child pointers, culled and sorted by
the resource controls; a triangle node gives the hit distance as a numerator/denominator pair and
the primitive ID and hit flag, or barycentric weights. Fetching, address validation and pointer
widths belong to the caller.

Box slabs use host `float` arithmetic (round to nearest even); the triangle unit rounds each
FP32 step toward zero (`graphics_rounding`, `RjArith.Amdgpu.Graphics.addF32` and friends).

`nodes` is one `node_stride`-byte record per lane (byte offset `lane * node_stride`, little
endian); a lane reads 128 bytes of a Box32 node and 64 bytes of any other intersected node.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh.cpp:1-76 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:1-328 @ e74d2436
-/
namespace RjArith.Amdgpu.Graphics
open RjArith.Float

/-! ## Records -/

/-- `rj_arith_bvh_ray`: one lane's ray (binary32 bits) and node tag.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:55-59 @ e74d2436 -/
structure BvhRay where
  origin : Vector (BitVec 32) 3
  direction : Vector (BitVec 32) 3
  inverse : Vector (BitVec 32) 3
  extent : BitVec 32
  flags : BitVec 32
  nodeType : BitVec 32
  deriving DecidableEq, Repr

/-- The ray of a lane upstream does not read. -/
def BvhRay.zero : BvhRay := ⟨#v[0, 0, 0], #v[0, 0, 0], #v[0, 0, 0], 0, 0, 0⟩

/-- `rj_arith_bvh_controls`: the decoded resource fields.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_graphics.h:61-63 @ e74d2436 -/
structure BvhControls where
  grow : BitVec 32
  sort : BitVec 32
  sortEnabled : BitVec 32
  barycentrics : BitVec 32
  pointerFlags : BitVec 32
  deriving DecidableEq, Repr

/-! ## Ray flags and culling -/

/-- RTIP2 ray flags (`RayFlag`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:46-57 @ e74d2436 -/
def bvhForceOpaque : BitVec 32 := 1
/-- See `bvhForceOpaque`. -/
def bvhForceNonOpaque : BitVec 32 := 2
/-- See `bvhForceOpaque`. -/
def bvhDoubleSided : BitVec 32 := 4
/-- See `bvhForceOpaque`. -/
def bvhFlip : BitVec 32 := 8
/-- See `bvhForceOpaque`. -/
def bvhCullBack : BitVec 32 := 16
/-- See `bvhForceOpaque`. -/
def bvhCullFront : BitVec 32 := 32
/-- See `bvhForceOpaque`. -/
def bvhCullOpaque : BitVec 32 := 64
/-- See `bvhForceOpaque`. -/
def bvhCullNonOpaque : BitVec 32 := 128
/-- See `bvhForceOpaque`. -/
def bvhSkipTriangles : BitVec 32 := 256
/-- See `bvhForceOpaque`. -/
def bvhSkipProcedural : BitVec 32 := 512

/-- The invalid node pointer (`kInvalidNode`). -/
def bvhInvalidNode : BitVec 32 := 0xffffffff

/-- `discards_all_opacities`: both opacity culls, or a forced opacity that is also culled.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:61-66 @ e74d2436 -/
def discardsAllOpacities (flags : BitVec 32) : Bool :=
  let force := flags &&& (bvhForceOpaque ||| bvhForceNonOpaque)
  let cull := flags &&& (bvhCullOpaque ||| bvhCullNonOpaque)
  cull == (bvhCullOpaque ||| bvhCullNonOpaque) ||
    (force == bvhForceOpaque && cull &&& bvhCullOpaque != 0) ||
    (force == bvhForceNonOpaque && cull &&& bvhCullNonOpaque != 0)

/-- `culled_child`: opacity and primitive-type culling of a child box.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:69-76 @ e74d2436 -/
def culledChild (flags pointer metadata : BitVec 32) : Bool :=
  let force := flags &&& (bvhForceOpaque ||| bvhForceNonOpaque)
  let type := pointer &&& 7
  (metadata &&& 1 != 0 && force != bvhForceNonOpaque && flags &&& bvhCullOpaque != 0) ||
    (metadata &&& 2 != 0 && force != bvhForceOpaque && flags &&& bvhCullNonOpaque != 0) ||
    ((metadata &&& 4 != 0 || type ≤ 3) && flags &&& bvhSkipTriangles != 0) ||
    ((metadata &&& 8 != 0 || type == 7) && flags &&& bvhSkipProcedural != 0)

/-! ## Boxes -/

/-- `maximum` on `float`: `a < b ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:32 @ e74d2436 -/
def maxF32 (a b : BitVec 32) : BitVec 32 := if Host.lt .f32 a b then b else a

/-- `minimum` on `float`: `b < a ? b : a`.
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:35 @ e74d2436 -/
def minF32 (a b : BitVec 32) : BitVec 32 := if Host.lt .f32 b a then b else a

/-- The slab loop of `box` for one child from `near`, `far` over the remaining axes: an
unordered bound pair, or an infinite inverse direction with the origin outside the slab, misses
(`(+∞, -∞)`); otherwise the host `(bound - origin) * inverse` distances narrow the interval.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:105-125 @ e74d2436 -/
def boxSlabs (ray : BvhRay) (bound : Nat → BitVec 32) :
    List (Fin 3) → BitVec 32 → BitVec 32 → BitVec 32 × BitVec 32
  | [], near, far => (near, far)
  | axis :: rest, near, far =>
    let lo := bound axis.val
    let hi := bound (axis.val + 3)
    let origin := ray.origin[axis]
    let inverse := ray.inverse[axis]
    if !Host.le .f32 lo hi then (0x7f800000, 0xff800000)
    else if Format.f32.isInf inverse then
      if !(Host.le .f32 lo origin && Host.le .f32 origin hi) then (0x7f800000, 0xff800000)
      else boxSlabs ray bound rest near far
    else
      let lower := Host.mulF32 (Host.subF32 lo origin) inverse
      let upper := Host.mulF32 (Host.subF32 hi origin) inverse
      boxSlabs ray bound rest (maxF32 near (minF32 lower upper)) (minF32 far (maxF32 lower upper))

/-- `box`: for each child not invalid and not culled (`culledChild`, FP32 boxes with their
metadata byte), the slab interval clipped to `[0, extent]` with `grow` ulps of slack keeps the
child with its sort key (`first - last`, `near + far` or `first`); then, when sorting is
enabled, GPURT's five-comparator network (missed children last, ties keep order).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:79-151 @ e74d2436 -/
def bvhBox (node : Vector (BitVec 32) 32) (resource : BvhControls) (ray : BvhRay) :
    Vector (BitVec 32) 4 :=
  let half := ray.nodeType == 4
  let child (c : Fin 4) : BitVec 32 × BitVec 32 :=
    let metadata : BitVec 32 := if half then 0 else node[28] >>> (8 * c.val)
    if node[c.val] == bvhInvalidNode || culledChild ray.flags node[c.val] metadata then
      (bvhInvalidNode, 0)
    else
      let bound (k : Nat) : BitVec 32 :=
        let index := 6 * c.val + k
        if half then
          RjArith.Float.Half.f16ToF32
            ((node.getD (4 + index / 2) 0 >>> ((index % 2) * 16)).setWidth 16)
        else node.getD (4 + index) 0
      let (near, far) := boxSlabs ray bound [0, 1, 2] 0xff800000 0x7f800000
      let first := maxF32 0 near
      let last := minF32 ray.extent far
      let slack := Host.addF32 0x3f800000
        (Host.mulF32 (Host.roundRne .f32 ⟨false, resource.grow.toNat, 0⟩) 0x33800000)
      if Host.le .f32 first (Host.mulF32 last slack) then
        (node[c.val], if resource.sort == 1 then Host.subF32 first last
          else if resource.sort == 2 then Host.addF32 near far else first)
      else (bvhInvalidNode, 0)
  let entries := Vector.ofFn child
  if resource.sortEnabled == 0 then entries.map (·.1)
  else
    let order (v : Vector (BitVec 32 × BitVec 32) 4) (i j : Fin 4) :
        Vector (BitVec 32 × BitVec 32) 4 :=
      if v[i].1 == bvhInvalidNode || (v[j].1 != bvhInvalidNode && Host.lt .f32 v[j].2 v[i].2) then
        (v.set i v[j]).set j v[i]
      else v
    let v := order entries 0 2
    let v := order v 1 3
    let v := order v 0 1
    let v := order v 2 3
    let v := order v 1 2
    v.map (·.1)

/-! ## Triangles -/

/-- RRA's vertex selection of a triangle tag (`vertices`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:157 @ e74d2436 -/
def bvhTriangleVertices (tag : Nat) : List Nat :=
  [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]].getD tag []

/-- `triangle`: vertices projected into ray space along the dominant direction axis (ties to the
lower axis), each FP32 step rounded toward zero; edge functions, numerator and denominator;
coverage by FP32 edge signs with the top-left rule on zero edges; opacity, face culling and
winding by the ray flags and, in pointer-flag mode, the triangle's control byte; then either the
barycentric words (non-hits get an infinite numerator; NaNs of the other words canonical) or the
distance pair, primitive ID and hit flag (non-hits `(+∞, 1.0, ID, 0)`).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:154-300 @ e74d2436 -/
def bvhTriangle (node : Vector (BitVec 32) 32) (resource : BvhControls) (ray : BvhRay) :
    Vector (BitVec 32) 4 :=
  let tag := ray.nodeType.toNat
  let vertex (k : Nat) : Vector (BitVec 32) 3 :=
    let offset := 3 * (bvhTriangleVertices tag).getD k 0
    #v[node.getD offset 0, node.getD (offset + 1) 0, node.getD (offset + 2) 0]
  let dir := ray.direction
  let abs (x : BitVec 32) := Host.fabs .f32 x
  let dominant : Fin 3 :=
    let d1 : Fin 3 := if Host.gt .f32 (abs dir[1]) (abs dir[0]) then 1 else 0
    if Host.gt .f32 (abs dir[2]) (abs dir[d1]) then 2 else d1
  let add := addF32 .towardZero
  let sub := subF32 .towardZero
  let mul := mulF32 .towardZero
  let firstAxis : Fin 3 := ⟨(dominant.val + 1) % 3, Nat.mod_lt _ (by decide)⟩
  let secondAxis : Fin 3 := ⟨(dominant.val + 2) % 3, Nat.mod_lt _ (by decide)⟩
  let project (p : Vector (BitVec 32) 3) : Vector (BitVec 32) 3 :=
    let depth := sub p[dominant] ray.origin[dominant]
    #v[sub (mul (sub p[firstAxis] ray.origin[firstAxis]) dir[dominant]) (mul depth dir[firstAxis]),
      sub (mul (sub p[secondAxis] ray.origin[secondAxis]) dir[dominant]) (mul depth dir[secondAxis]),
      depth]
  let projected : Vector (Vector (BitVec 32) 3) 3 := #v[project (vertex 0), project (vertex 1),
    project (vertex 2)]
  let edge (k : Fin 3) : BitVec 32 :=
    let first := projected[(k.val + 2) % 3]'(Nat.mod_lt _ (by decide))
    let second := projected[(k.val + 1) % 3]'(Nat.mod_lt _ (by decide))
    sub (mul first[0] second[1]) (mul first[1] second[0])
  let bary : Vector (BitVec 32) 3 := Vector.ofFn fun k => mul (edge k) dir[dominant]
  let distances : Vector (BitVec 32) 3 := Vector.ofFn fun k => mul (edge k) projected[k][2]
  let numerator := add (add distances[0] distances[1]) distances[2]
  let denominator := add (add bary[0] bary[1]) bary[2]
  let negative := Host.lt .f32 denominator 0
  let coversEdge (k : Fin 3) : Bool :=
    let e := bary[k]
    if Host.ne .f32 e 0 then (if negative then Host.lt .f32 e 0 else Host.gt .f32 e 0)
    else
      let first := projected[(k.val + 1) % 3]'(Nat.mod_lt _ (by decide))
      let second := projected[(k.val + 2) % 3]'(Nat.mod_lt _ (by decide))
      if Host.ne .f32 first[1] second[1] then
        (if negative then Host.lt .f32 second[1] first[1] else Host.gt .f32 second[1] first[1])
      else
        let decreasingX := negative != Host.lt .f32 dir[dominant] 0
        if decreasingX then Host.lt .f32 second[0] first[0] else Host.gt .f32 second[0] first[0]
  let intersect := Host.ne .f32 denominator 0 &&
    Host.ge .f32 (Host.divF32 numerator denominator) 0 && coversEdge 0 && coversEdge 1 &&
    coversEdge 2
  let control := (node[15] >>> (8 * tag)) &&& 255
  let force := ray.flags &&& (bvhForceOpaque ||| bvhForceNonOpaque)
  let isOpaque := force == bvhForceOpaque || (control &&& 128 != 0 && force != bvhForceNonOpaque)
  let pointerFlags := resource.pointerFlags != 0
  let doubleSided := ray.flags &&& bvhDoubleSided != 0 || (pointerFlags && control &&& 16 != 0)
  let triangleFlip := pointerFlags && control &&& 32 != 0
  let flip := (ray.flags &&& bvhFlip != 0) != triangleFlip
  let orient (v : BitVec 32) : BitVec 32 :=
    let v := if Host.eq .f32 v 0 then 0 else v
    if flip then v ^^^ 0x80000000 else v
  let bary := bary.map orient
  let numerator := orient numerator
  let denominator := orient denominator
  let cullFace := !doubleSided &&
    ray.flags &&& (if Host.ge .f32 denominator 0 then bvhCullFront else bvhCullBack) != 0
  let culled := cullFace || ray.flags &&& (if isOpaque then bvhCullOpaque else bvhCullNonOpaque) != 0
  let hit := intersect && !culled
  if resource.barycentrics != 0 then
    let numerator :=
      if hit then numerator
      else if Format.f32.isNaN denominator then 0x7f800000
      else (denominator &&& 0x80000000) ||| 0x7f800000
    let weights : Vector (BitVec 32) 4 := #v[bary[0], bary[1], bary[2], bary[0]]
    let encode (v : BitVec 32) : BitVec 32 := if Format.f32.isNaN v then 0xffc00000 else v
    #v[numerator, encode denominator, encode (weights.getD (control &&& 3).toNat 0),
      encode (weights.getD ((control >>> 2) &&& 3).toNat 0)]
  else
    let id := if pointerFlags then control else node[15] + BitVec.ofNat 32 tag
    if hit then #v[numerator, denominator, id, 1] else #v[0x7f800000, 0x3f800000, id, 0]

/-! ## Execution -/

/-- The node bytes a lane with a successful fetch reads: 128 for an intersected Box32 node, 64 for
an intersected triangle or Box16 node, 0 for tags 6 and 7, rays whose flags discard every
opacity, and triangles under SKIP_TRIANGLES.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:310-321 @ e74d2436 -/
def bvhNodeBytes (ray : BvhRay) : Nat :=
  let tag := ray.nodeType.toNat
  if tag ≤ 5 && !discardsAllOpacities ray.flags &&
      !(tag ≤ 3 && ray.flags &&& bvhSkipTriangles != 0) then
    if tag == 5 then 128 else 64
  else 0

/-- One lane of `bvh::execute`: four invalid words unless the fetch succeeded and the node is
intersected (`bvhNodeBytes`), then `bvhTriangle` (tags 0..3) or `bvhBox` (tags 4, 5).
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh_kernel.h:303-327 @ e74d2436 -/
def bvhLane (fetched : Bool) (ray : BvhRay) (node : Vector (BitVec 32) 32)
    (controls : BvhControls) : Vector (BitVec 32) 4 :=
  if fetched && bvhNodeBytes ray != 0 then
    if ray.nodeType.toNat ≤ 3 then bvhTriangle node controls ray else bvhBox node controls ray
  else #v[bvhInvalidNode, bvhInvalidNode, bvhInvalidNode, bvhInvalidNode]

/-- Whether word `e` of a lane's result is a binary32 value: the distance pair of an intersected
triangle, and all four words with barycentrics (child pointers, primitive IDs and hit flags are
integers). -/
def bvhFloatWord (fetched : Bool) (ray : BvhRay) (controls : BvhControls) (e : Nat) : Bool :=
  fetched && bvhNodeBytes ray != 0 && ray.nodeType.toNat ≤ 3 &&
    (e < 2 || controls.barycentrics != 0)

/-- `execute<Lanes>` at CPU level 0: loose-only (Compatibility runs Loose; exact modes are
unsupported), no instruction controls; an empty EXEC changes nothing; out-of-range resource
controls are invalid; then `bvhLane` for each lane with `fetch & exec` (`rays lane` and
`nodes lane` are read only there) and the four result words written to the active lanes of D.
Upstream: emulation/rocjitsu/lib/arith/src/graphics/bvh.cpp:13-57 @ e74d2436 -/
def bvhIntersect {n : Nat} (flags mode : BitVec 64) (exec : BitVec n) (d : Vector (Vgpr n) 4)
    (fetch : BitVec n) (rays : Nat → BvhRay) (nodes : Nat → Vector (BitVec 32) 32)
    (controls : BvhControls) : Except RjError (Vector (Vgpr n) 4) := do
  let flags ← looseOnly flags false
  validate flags mode
  if exec == 0 then return d
  if controls.grow.toNat > 255 || controls.sort.toNat > 3 || controls.sortEnabled.toNat > 1 ||
      controls.barycentrics.toNat > 1 || controls.pointerFlags.toNat > 1 then
    throw .invalidFlags
  let fetch := fetch &&& exec
  let results : Vector (Vector (BitVec 32) 4) n := Vector.ofFn fun i =>
    bvhLane fetch[i.val] (rays i.val) (nodes i.val) controls
  return Vector.ofFn fun r : Fin 4 => Vgpr.mapExec exec d[r] fun i => results[i][r]

/-! ## Examples -/

/-- Opacity discards and child culling. -/
theorem bvhCulling_examples :
    discardsAllOpacities 0xc0 = true ∧
    discardsAllOpacities 0x41 = true ∧
    discardsAllOpacities 0x43 = false ∧
    culledChild 0x100 0x2 0 = true ∧
    culledChild 0x200 0x5 8 = true ∧
    culledChild 0x200 0x5 0 = false := by
  decide +kernel

end RjArith.Amdgpu.Graphics
