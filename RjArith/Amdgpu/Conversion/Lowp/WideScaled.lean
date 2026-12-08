-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Conversion.Lowp.Scaled

/-!
# Wide scaled conversions (gfx950 PK32/2XPK16, gfx1250 PK8/PK16)

The kernels of `src/conversion/wide_scaled_narrow.cpp` and `src/conversion/wide_scaled_widen.cpp`
at CPU level 0, for any wave size:

- `narrow` is `convert<Lanes, Src, Dst, Stochastic, Gfx1250>` of the wide narrowing: 32 (gfx950)
  or 8/16 (gfx1250) FP32/FP16/BF16 elements per lane are decoded and scaled as by the single
  forms (`Scaled.scaleElem`; gfx1250's exponent 255 substitutes `+qNaN`), encoded by
  `scaledNarrowEncode` (gfx950 rules except on gfx1250) and packed contiguously into FP4/FP6/FP8
  fields of the destination registers; stochastic forms advance the seed after every element
  (`nextSeed`). gfx950 interleaves the elements of the FP32 RNE form between A and B;
- `widen` is `convert<Lanes, Src, Dst, ByteScale>` of the wide widening: the packed FP4/FP6/BF6/
  FP8/BF8 fields of A are decoded exactly (`WSource.decode`), multiplied on the host by the scale
  `2^(e - 127)` (gfx950: B's FP32 exponent; gfx1250: the CVT_BYTE-selected E8M0 byte of B) and
  rounded to FP32, FP16 or BF16 (`Scaled.encodeScaledWiden`, gfx1250 saturating under
  FP16_OVFL); exponent 255 writes `-qNaN` (gfx950) or `+qNaN` (gfx1250) to every element.

gfx1250 forms resolve Compatibility to Loose and reject the exact modes 2 and 3; gfx950 forms
resolve to strict. No instruction controls are accepted except the gfx1250 widening's scale byte.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:1-143 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:1-118 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.Lowp.WideScaled
open RjArith RjArith.Float RjArith.Float.Narrow RjArith.Amdgpu.Conversion.Lowp.Scaled

/-- Field width of a narrowing destination.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:56-58 @ e74d2436 -/
def destBits : Dest → Nat
  | .fp4 => 4
  | .fp6 | .bf6 => 6
  | .fp8 | .bf8 => 8

/-- Elements per lane: 32 on gfx950, 16 FP6/BF6 or 8 others on gfx1250.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:59 @ e74d2436 -/
def elements (bits : Nat) (gfx1250 : Bool) : Nat :=
  if gfx1250 then (if bits == 6 then 16 else 8) else 32

/-- Pack `values` (each below `2^bits`) contiguously from bit 0 into `r` words.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:125-129 @ e74d2436 -/
def pack (r bits : Nat) (values : List (BitVec 32)) : Vector (BitVec 32) r :=
  let acc := (values.zipIdx.foldl fun acc (v, e) => acc ||| (v.toNat <<< (e * bits))) 0
  Vector.ofFn fun k => BitVec.ofNat 32 (acc >>> (32 * k.val))

/-- The bits of a lane's `r` source words, word 0 lowest. -/
def laneNat (words : Nat → BitVec 32) (r : Nat) : Nat :=
  (List.range r).foldl (fun acc k => acc ||| ((words k).toNat <<< (32 * k))) 0

/-- Field `e` of `bits` bits of a lane's packed source (fields may span two words).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:88-95 @ e74d2436 -/
def field (packed : Nat) (bits e : Nat) : BitVec 32 :=
  BitVec.ofNat 32 ((packed >>> (e * bits)) % 2 ^ bits)

/-! ## Narrowing -/

/-- Source element `e` of a lane: FP32 forms read A[e] (stochastic and gfx1250) or alternate
A[e/2] and B[e/2] (gfx950 RNE); FP16/BF16 forms read half `e % 2` of A[e/2].
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:106-117 @ e74d2436 -/
def sourceElem (src : Source) (stochastic gfx1250 : Bool) (a b : Nat → BitVec 32) (e : Nat) :
    BitVec 32 :=
  if src == .f32 then
    if stochastic || gfx1250 then a e else if e % 2 == 1 then b (e / 2) else a (e / 2)
  else a (e / 2) >>> ((e % 2) * 16)

/-- One lane of the wide narrowing loop: every element scaled (`scaleElem`, gfx1250's exponent
255 giving `0x7fc00000`), encoded with the running seed (advanced by `nextSeed` after each
element of stochastic forms) and packed into `r` words.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:95-134 @ e74d2436 -/
def narrowLane (r : Nat) (src : Source) (dst : Dest) (stochastic gfx1250 saturate flushInput : Bool)
    (a b : Nat → BitVec 32) (seed scale : BitVec 32) : Vector (BitVec 32) r :=
  let exponent := scaleExponent scale
  let step (st : List (BitVec 32) × BitVec 32) (e : Nat) : List (BitVec 32) × BitVec 32 :=
    let raw := sourceElem src stochastic gfx1250 a b e
    let scaled :=
      if gfx1250 && exponent == 255 then 0x7fc00000 else scaleElem src flushInput exponent raw
    let value := scaledNarrowEncode dst (!gfx1250) (rounding stochastic st.2) scaled saturate
      (sigMask src)
    (value :: st.1, if stochastic then nextSeed st.2 else st.2)
  let values := ((List.range (elements (destBits dst) gfx1250)).foldl step ([], seed)).1.reverse
  pack r (destBits dst) values

/-- `convert<Lanes, Src, Dst, Stochastic, Gfx1250>` of `wide_scaled_narrow.cpp` on `n` lanes:
Compatibility resolves to Loose (gfx1250) or strict; validate (no instruction controls; FLUSH_INPUT
except for gfx1250 FP16/BF16 sources); gfx1250 rejects the exact modes; an empty EXEC changes
nothing; then every active lane gets `narrowLane` with seed B (stochastic) and scale C
(stochastic, and gfx950 FP32 RNE) or B. `ra`/`rb` are the register counts of A and B.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_narrow.cpp:40-142 @ e74d2436 -/
def narrow {n ra rb : Nat} (r : Nat) (src : Source) (dst : Dest) (stochastic gfx1250 : Bool)
    (flags : BitVec 64) (exec : BitVec n) (mode : BitVec 64) (d : Vector (Vgpr n) r)
    (a : Vector (Vgpr n) ra) (b : Vector (Vgpr n) rb) (c : Vgpr n) :
    Except RjError (Result n r) := do
  let flags := resolveCompatibility flags (if gfx1250 then semLoose else semStrict)
  validate flags mode (if !gfx1250 || src == .f32 then fpFlushInputDenormals else 0)
  if gfx1250 && semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  let saturate := g.fp16Ovfl
  let flushInput := g.flushIn
  let lanes := Vector.ofFn fun lane : Fin n =>
    let scale := if stochastic || (!gfx1250 && src == .f32) then c[lane] else regLane b 0 lane
    let seed := if stochastic then regLane b 0 lane else 0
    narrowLane r src dst stochastic gfx1250 saturate flushInput (regLane a · lane)
      (regLane b · lane) seed scale
  return ⟨Vector.ofFn fun k => Vgpr.mapExec exec d[k] fun lane => lanes[lane][k], exec⟩

/-! ## Widening -/

/-- One lane of the wide widening loop: the scale exponent (`scaleShift` selects B's FP32
exponent or an E8M0 byte), then every field of A decoded exactly, multiplied by the scale on the
host and encoded (`encodeScaledWiden`); exponent 255 gives `nanBits` for every element before
encoding. FP32 results fill one word each, FP16/BF16 pairs one word (even element low).
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:81-108 @ e74d2436 -/
def widenLane (r : Nat) (src : WSource) (dst : WDest) (byteScale saturate flushOutput : Bool)
    (scaleShift ra : Nat) (a : Nat → BitVec 32) (b : BitVec 32) : Vector (BitVec 32) r :=
  let exponent := ((b >>> scaleShift) &&& 255).toNat
  let nanBits : BitVec 32 := if byteScale then 0x7fc00000 else 0xffc00000
  let packed := laneNat a ra
  let value (e : Nat) : BitVec 32 :=
    let v := if exponent == 255 then nanBits
      else Host.mulF32 (src.decode (field packed src.bits e)) (widenScale exponent)
    encodeScaledWiden dst v saturate flushOutput
  Vector.ofFn fun k =>
    if dst == .f32 then value k.val else value (2 * k.val) ||| (value (2 * k.val + 1) <<< 16)

/-- `convert<Lanes, Src, Dst, ByteScale>` of `wide_scaled_widen.cpp` on `n` lanes: Compatibility
resolves to Loose (gfx1250 byte scale) or strict; validate (CVT_BYTE for gfx1250, FLUSH_OUTPUT
for gfx950); gfx1250 rejects the exact modes; an empty EXEC changes nothing; then every active
lane gets `widenLane` (FP16_OVFL saturation on gfx1250 only). `r` is the destination's VGPR count
(one per FP32 element, one per FP16/BF16 pair) and `ra` A's.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:38-117 @ e74d2436 -/
def widen {n ra : Nat} (r : Nat) (src : WSource) (dst : WDest) (byteScale : Bool)
    (flags : BitVec 64) (exec : BitVec n) (mode : BitVec 64) (d : Vector (Vgpr n) r)
    (a : Vector (Vgpr n) ra) (b : Vgpr n) : Except RjError (Result n r) := do
  let flags := resolveCompatibility flags (if byteScale then semLoose else semStrict)
  validate flags (mode &&& ~~~(if byteScale then cvtByte3 else 0))
    (if byteScale then 0 else fpFlushOutputDenormals)
  if byteScale && semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let scaleShift := if byteScale then 8 * cvtByte mode else 23
  if exec == 0 then return .unchanged d
  let g := GuestFp.ofFlags flags
  let saturate := byteScale && g.fp16Ovfl
  let flushOutput := !byteScale && g.flushOut
  let lanes := Vector.ofFn fun lane : Fin n =>
    widenLane r src dst byteScale saturate flushOutput scaleShift ra (regLane a · lane) b[lane]
  return ⟨Vector.ofFn fun k => Vgpr.mapExec exec d[k] fun lane => lanes[lane][k], exec⟩

/-! ## Examples -/

/-- Packing FP6 fields across a word boundary; a gfx1250 FP8 PK8 narrowing of 1.0, 2.0, ...
with scale 1; FP6 field 5 (bits 30..35) spans two words; the exponent-255 NaN of gfx1250; FP4
widening of `0x7` to FP16 with scale 2^-1 (3.0 = `0x4200`). -/
theorem wide_examples :
    pack 2 6 [0x3f, 0, 0, 0, 0, 0x3f] = #v[(0xc000003f : BitVec 32), 0xf] ∧
    narrowLane 2 .f32 .fp8 false true false false (fun e => if e < 2 then 0x3f800000 else 0)
      (fun _ => 0) 0 0x3f800000 = #v[(0x3838 : BitVec 32), 0] ∧
    field (laneNat (fun k => if k == 0 then 0xc0000000 else 0xf) 2) 6 5 = 0x3f ∧
    widenLane 1 .fp6 .bf16 true false false 0 1 (fun _ => 0) 0xff = #v[(0x7fc07fc0 : BitVec 32)] ∧
    widenLane 1 .fp4 .f16 true false false 0 1 (fun _ => 0x7) 0x7e = #v[(0x00004200 : BitVec 32)]
    := by
  decide +kernel

end RjArith.Amdgpu.Conversion.Lowp.WideScaled
