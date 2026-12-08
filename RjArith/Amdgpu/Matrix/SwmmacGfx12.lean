-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Matrix.WmmaGfx12

/-!
# gfx12 floating-point SWMMAC

The baseline (CPU level 0) kernels of the sparse gfx12 floating-point SWMMAC entry points,
16×16×32 with 2:4 sparse A, Wave32 and Wave64:

* `swmmac16`: FP16/BF16 inputs with FP32 or packed 16-bit results (`swmmac16.cpp`,
  `swmmac<Bf16, WaveSize, Packed>`);
* `swmmac8`: OCP FP8/BF8 inputs with FP32 results (`swmmac8.cpp`, `swmmac<Bf8A, Bf8B,
  WaveSize>`).

D is the tied accumulator, read through 32-lane sections (Wave64 stores four FP32 or two packed
sections per VGPR). Compressed A element `ck` of a row selects dense B row `swmmacSelectedK` from
the index VGPR (INDEX_KEY picks the metadata set). The exact modes (best effort, strict, strict
with FP status; Compatibility resolves to strict) run the integer dot models in compressed K
order: four `gfx12DotBits` DOT4 steps (packed accumulators narrowed after each) or two
`fp8DotBits` DOT8 steps. Loose (mode 0, NaN-free per docs/SPEC.md §3) runs the shared
`swmmac_float_accumulate` `fmaf` chain over the sixteen compressed positions in source order
(`fmaChain .f32 .ab`; the binary passes B first, which only a NaN-observable call could tell
apart, `RjArith.Amdgpu.Dot` module doc), then packs (BF16 truncates, FP16 rounds with
`float_to_f16`, FP16_OVFL saturating).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:20-284 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac8.cpp:18-262 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_float.cpp:16-32 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Rdna
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Dot
open RjArith.Float.Half (fp8ToF32)

/-- The D VGPRs of a gfx12 SWMMAC form: 8 (Wave32) or 4 (Wave64) FP32 VGPRs, half as many packed.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:107-113 @ e74d2436 -/
def swmmacRegs (lanes : Nat) (packed : Bool) : Nat := gfx12Regs lanes packed

/-- The shared SWMMAC entry prologue: resolve Compatibility to strict, reject reserved semantics,
then any `instruction_flags` bit above 31 (INVALID_FLAGS). Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:160-166 @ e74d2436 -/
def swmmacPrologue (flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- `swmmac<Bf16, WaveSize, Packed>` of `swmmac16.cpp` after the entry prologue: the six WMMA sign
bits and the form's INDEX_KEY bits, and the ignored matrix FP controls, are accepted. Element
(`row`, `col`) starts from D (packed: the row's half; `packedField`) with ABS then NEG. Compressed
A element `ck` is negated by NEG_LO_A/NEG_HI_A and the selected B element by NEG_LO_B/NEG_HI_B,
both by the pair position `ck % 2`. The exact modes chain four `gfx12DotBits` DOT4 steps over
`ck = 4 stage + i` (packed: widened each step, FP16_OVFL); Loose widens A (negated), D (ABS/NEG on
the widened encoding) and B, flips B's sign by pair position and chains sixteen `fmaf` steps,
then packs.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:24-150 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac_float_impl.h:19-89 @ e74d2436 -/
def swmmac16 {n dr ar br ir : Nat} (bf16 packed : Bool) (flags inst : BitVec 64)
    (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) : Except RjError (Vector (Vgpr n) (swmmacRegs n packed)) := do
  let flags ← swmmacPrologue flags inst
  validate flags (inst &&& ~~~(wmmaInstructionFlags ||| SwmmacIndex.mask 16 32 n))
    matrixIgnoredFpFlags
  let key := SwmmacIndex.shift 16 32 n inst
  let negLoA := inst &&& wmmaNegLoA != 0
  let negHiA := inst &&& wmmaNegHiA != 0
  let negLoB := inst &&& wmmaNegLoB != 0
  let negHiB := inst &&& wmmaNegHiB != 0
  let aF (row ck : Nat) : Nat :=
    (flipSign16 ((swmmacAField 16 n row ck).bits a 16) (if ck % 2 = 0 then negLoA else negHiA)).toNat
  let selF (row ck : Nat) : Nat := swmmacSelectedK 16 n index row ck key
  let bF (k col : Nat) : Nat := ((swmmacBField 16 n col k).bits b 16).toNat
  let aT := tabulate2 16 16 aF
  let selT := tabulate2 16 16 selF
  let bT := tabulate2 32 16 bF
  let exact := isExact flags
  let ovfl := flags &&& fp16Ovfl != 0
  let elem (row col : Nat) : Nat :=
    let x := Tab2.get aT aF row
    let sel := Tab2.get selT selF row
    let y (ck : Nat) : Nat := Tab2.get bT bF (sel ck) col
    let old : Nat :=
      if packed then ((packedField n row col).bits d 16).toNat else (word d (swmmacDest n row col)).toNat
    if exact then
      let yNeg (ck : Nat) : Nat :=
        (flipSign16 (BitVec.ofNat 16 (y ck)) (if ck % 2 = 0 then negLoB else negHiB)).toNat
      Nat.fold 4 (fun stage _ acc =>
          let cks := (List.range 4).map (4 * stage + ·)
          let acc := if packed then (widen16 bf16 (BitVec.ofNat 16 acc)).toNat else acc
          gfx12DotBits bf16 packed (cks.map x) (cks.map yNeg) acc ovfl)
        (if packed then accumulator16 old inst else (accumulator (BitVec.ofNat 32 old) inst).toNat)
    else
      let initial := accumulator
        (if packed then widen16 bf16 (BitVec.ofNat 16 old) else BitVec.ofNat 32 old) inst
      let flip (ck : Nat) : BitVec 32 :=
        if (if ck % 2 = 0 then negLoB else negHiB) then 0x80000000 else 0
      let r := fmaChain .f32 .ab 16 (fun ck => widen16 bf16 (BitVec.ofNat 16 (x ck)))
        (fun ck => widen16 bf16 (BitVec.ofNat 16 (y ck)) ^^^ flip ck) initial
      if packed then narrowLoose bf16 r ovfl else r.toNat
  if packed then
    return gather (swmmacRegs n packed) n id fun w =>
      let lo := packedCoord n w 0
      let hi := packedCoord n w 1
      packWord (elem lo.1 lo.2) (elem hi.1 hi.2)
  else
    return gather (swmmacRegs n packed) n (swmmacDestCoord n) fun p => BitVec.ofNat 32 (elem p.1 p.2)

/-- `swmmac<Bf8A, Bf8B, WaveSize>` of `swmmac8.cpp` after the entry prologue: only the form's
INDEX_KEY bits and the ignored matrix FP controls are accepted (no sign controls). Element
(`row`, `col`) starts from D's word; the exact modes chain two `fp8DotBits` DOT8 steps over the
compressed positions `8 stage + i` and their selected B elements; Loose widens A, B and chains
sixteen `fmaf` steps (no B sign flip).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac8.cpp:23-124 @ e74d2436 -/
def swmmac8 {n dr ar br ir : Nat} (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (index : Vector (Vgpr n) ir) : Except RjError (Vector (Vgpr n) (swmmacRegs n false)) := do
  let flags ← swmmacPrologue flags inst
  validate flags (inst &&& ~~~(SwmmacIndex.mask 8 32 n)) matrixIgnoredFpFlags
  let key := SwmmacIndex.shift 8 32 n inst
  let aF (row ck : Nat) : Nat := ((swmmacAField 8 n row ck).bits a 8).toNat
  let selF (row ck : Nat) : Nat := swmmacSelectedK 8 n index row ck key
  let bF (k col : Nat) : Nat := ((swmmacBField 8 n col k).bits b 8).toNat
  let aT := tabulate2 16 16 aF
  let selT := tabulate2 16 16 selF
  let bT := tabulate2 32 16 bF
  let exact := isExact flags
  return gather (swmmacRegs n false) n (swmmacDestCoord n) fun p =>
    let x := Tab2.get aT aF p.1
    let sel := Tab2.get selT selF p.1
    let y (ck : Nat) : Nat := Tab2.get bT bF (sel ck) p.2
    let initial := word d (swmmacDest n p.1 p.2)
    if exact then
      BitVec.ofNat 32 <| Nat.fold 2 (fun stage _ acc =>
          let cks := (List.range 8).map (8 * stage + ·)
          fp8DotBits bf8A bf8B (cks.map x) (cks.map y) acc)
        initial.toNat
    else
      fmaChain .f32 .ab 16 (fun ck => fp8ToF32 bf8A (BitVec.ofNat 8 (x ck)))
        (fun ck => fp8ToF32 bf8B (BitVec.ofNat 8 (y ck))) initial

end RjArith.Amdgpu.Matrix.Rdna
