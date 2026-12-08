-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Dot.Fp
import RjArith.Amdgpu.Matrix.Wmma1250

/-!
# gfx11 and gfx12 WMMA

The baseline (CPU level 0) kernels of the dense gfx11 (RDNA3) and gfx12 (RDNA4) WMMA entry
points, Wave32 and Wave64, all 16×16×16 (16×16×32 for the gfx12 INT4 K = 32 forms):

* `wmmaGfx11Half`: gfx11 FP16/BF16 inputs with FP32 results or packed 16-bit results in the D
  half that HIGH_C_D selects (`wmma_replicated.cpp`, `wmma<Bf16, Lanes, Packed>`): inputs are
  replicated per 16-lane group, output rows interleave across groups;
* `wmmaGfx11Int`: gfx11 IU8/IU4 (`integer_wmma<Bits, Lanes>`), saturating per pair (IU8) or
  quartet (IU4) of products under CLAMP;
* `wmmaGfx12Half`: gfx12 FP16/BF16 inputs with FP32 or packed 16-bit results (`wmma.cpp`,
  `wmma_scalar<Bf16, WaveSize, Packed>`);
* `wmmaGfx12Fp8`, `wmmaGfx12Int`: gfx12 OCP FP8/BF8 with FP32 results and IU8/IU4
  (`wmma_fp8_integer.cpp`, `floating`, `integer`; Wave64 through `Wave32Views`).

Every entry resolves Compatibility to strict. The exact modes (best effort, strict, strict with
FP status) run the integer dot models of `RjArith.Amdgpu.Dot`: gfx11 eight DOT2 steps
(`gfx11Dot2Bits`), gfx12 four DOT4 steps (`gfx12DotBits`; Wave32 visits the K blocks 0, 8, 4, 12)
or two FP8 DOT8 steps (`fp8DotBits`), packed results narrowing after every step. Loose (mode 0)
runs the host `fmaf` chain over K (`fmaChain .f32 .ab`) and is NaN-free (docs/SPEC.md §3), so the
factor order of the compiled `fmaf` calls is not observable; the chains use source order. The
binary's orders differ per form (gfx12 FP16/BF16 B first, gfx11 FP16 and gfx12 FP8 A first,
gfx11 BF16 varying with k; `RjArith.Amdgpu.Dot` module doc). Integer forms give the same
result in every mode. Inputs are decoded once into tables and each output word is computed from
its own coordinates (`gather` over the inverse output layout).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:19-251 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:18-343 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:17-415 @ e74d2436
-/
namespace RjArith.Amdgpu.Matrix.Rdna
open RjArith RjArith.Float RjArith.Matrix RjArith.Amdgpu.Dot
open RjArith.Float.Half (fp8ToF32 floatToF16)

/-! ## Controls and layouts -/

/-- `RJ_ARITH_WMMA_HIGH_C_D`: the gfx11 packed forms read C from, and write D to, the high halves.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_wmma.h:273 @ e74d2436 -/
def wmmaHighCD : BitVec 64 := 0x100

/-- The 32-lane section and section lane of word `w` of a gfx12 C/D operand that stores `count`
sections per Wave64 VGPR (`dest[s] = d[s % count] + 32 * (s / count)`; Wave32: the word itself).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:109-113 @ e74d2436 -/
def sectionOf (waveSize count : Nat) (w : Word) : Nat × Nat :=
  if waveSize = 64 then (w.reg + count * (w.lane / 32), w.lane % 32) else (w.reg, w.lane)

/-- The packed 16-bit gfx12 C/D element (`row`, `col`): half `row % 2` of section `row % 8 / 2`
at lane `col + 16 * (row / 8)` (`c[reg / 2][lane] >> 16 * (reg % 2)`, `reg = row % 8`); Wave64
stores two sections per VGPR.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:45-49 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/wmma/swmmac16.cpp:32-33 @ e74d2436 -/
def packedField (waveSize row col : Nat) : Field :=
  let s := row % 8 / 2
  let lane := col + 16 * (row / 8)
  if waveSize = 64 then ⟨s % 2, lane + 32 * (s / 2), 16 * (row % 2)⟩ else ⟨s, lane, 16 * (row % 2)⟩

/-- The element (`row`, `col`) in half `h` of packed D word `w` (the inverse of `packedField`,
`packedField_inverse_32`/`_64`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:93-97 @ e74d2436 -/
def packedCoord (waveSize : Nat) (w : Word) (h : Nat) : Nat × Nat :=
  let s := sectionOf waveSize 2 w
  (2 * s.1 + h + 8 * (s.2 / 16), s.2 % 16)

/-- A packed D word from its low and high 16-bit elements. -/
def packWord (lo hi : Nat) : BitVec 32 := BitVec.ofNat 32 (lo % 0x10000 ||| (hi % 0x10000) <<< 16)

/-- The gfx11 output word of element (`row`, `col`): VGPR `row / groups`, lane
`16 * (row % groups) + col` (`groups = lanes / 16`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:27,32 @ e74d2436 -/
def gfx11Output (lanes row col : Nat) : Word := ⟨row / (lanes / 16), 16 * (row % (lanes / 16)) + col⟩

/-- `gfx11Output` on (row, column) pairs. -/
def gfx11OutputAt (lanes : Nat) (x : Nat × Nat) : Word := gfx11Output lanes x.1 x.2

/-- The inverse of `gfx11Output` (`gfx11Output_bijection_32`/`_64`). -/
def gfx11OutputCoord (lanes : Nat) (w : Word) : Nat × Nat :=
  (w.reg * (lanes / 16) + w.lane / 16, w.lane % 16)

/-- ABS_C then NEG_C on a packed 16-bit C element.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:51-56 @ e74d2436 -/
def accumulator16 (x : Nat) (inst : BitVec 64) : Nat :=
  let x := if inst &&& wmmaAbsC != 0 then x &&& 0x7fff else x
  if inst &&& wmmaNegC != 0 then x ^^^ 0x8000 else x

/-- The packed narrowing of the Loose 16-bit forms: BF16 truncates (the high half), FP16 rounds
with `float_to_f16` (FP16_OVFL saturates finite overflow).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:93-95 @ e74d2436 -/
def narrowLoose (bf16 : Bool) (x : BitVec 32) (ovfl : Bool) : Nat :=
  if bf16 then (x >>> 16).toNat else (floatToF16 x ovfl).toNat

/-! ## gfx11 FP16/BF16 (`wmma_replicated.cpp`) -/

/-- `wmma<Bf16, Lanes, Packed>` with resolved flags: the controls are the six WMMA sign bits
(plus HIGH_C_D for packed results), the FP flags the ignored matrix controls and DX10_CLAMP_OFF.
Element (`row`, `col`) of group `g = row % groups` reads A pair `j` from `a[j][16 g + row]` and B
pair `j` from `b[j][16 g + col]` (NEG_LO/NEG_HI flip bits 15 and 31), C from its output word
(packed: the HIGH_C_D half) with ABS then NEG; the exact modes chain eight `gfx11Dot2Bits` steps
(packed: widening the 16-bit accumulator each step, FP16_OVFL), Loose sixteen `fmaf` steps in K
order. Packed results replace the selected half of the old D word.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:20-140 @ e74d2436 -/
def wmmaGfx11Half {n dr ar br cr : Nat} (bf16 packed : Bool) (flags inst : BitVec 64)
    (d : Vector (Vgpr n) dr) (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br)
    (c : Vector (Vgpr n) cr) : Except RjError (Vector (Vgpr n) (256 / n)) := do
  validate flags (inst &&& ~~~(wmmaInstructionFlags ||| (if packed then wmmaHighCD else 0)))
    (matrixIgnoredFpFlags ||| fpDx10ClampOff)
  let groups := n / 16
  let shift := if inst &&& wmmaHighCD != 0 then 16 else 0
  let negA : BitVec 32 := (if inst &&& wmmaNegLoA != 0 then 0x8000 else 0) |||
    (if inst &&& wmmaNegHiA != 0 then 0x80000000 else 0)
  let negB : BitVec 32 := (if inst &&& wmmaNegLoB != 0 then 0x8000 else 0) |||
    (if inst &&& wmmaNegHiB != 0 then 0x80000000 else 0)
  let aF (row j : Nat) : BitVec 32 := word a ⟨j, 16 * (row % groups) + row⟩ ^^^ negA
  let bF (g col j : Nat) : BitVec 32 := word b ⟨j, 16 * g + col⟩ ^^^ negB
  let aT := tabulate2 16 8 aF
  let bT := tabulate3 groups 16 8 bF
  let exact := isExact flags
  let ovfl := flags &&& fp16Ovfl != 0
  let elem (row col : Nat) : BitVec 32 :=
    let x := Tab2.get aT aF row
    let y := Tab3.get bT bF (row % groups) col
    let old := word c (gfx11Output n row col)
    let initial := if packed then accumulator16 ((old >>> shift).toNat % 0x10000) inst
      else (accumulator old inst).toNat
    let result : Nat :=
      if exact then
        Nat.fold 8 (fun j _ acc =>
          let av := (x j).toNat
          let bv := (y j).toNat
          if packed then
            gfx11Dot2Bits bf16 true (av % 0x10000) (bv % 0x10000) (av >>> 16) (bv >>> 16)
              (widen16 bf16 (BitVec.ofNat 16 acc)).toNat ovfl % 0x10000
          else gfx11Dot2Bits bf16 false (av % 0x10000) (bv % 0x10000) (av >>> 16) (bv >>> 16) acc)
          initial
      else
        let loose := fmaChain .f32 .ab 16
          (fun k => widen16 bf16 (half16 (x (k / 2)) (16 * (k % 2))))
          (fun k => widen16 bf16 (half16 (y (k / 2)) (16 * (k % 2))))
          (if packed then widen16 bf16 (BitVec.ofNat 16 initial) else BitVec.ofNat 32 initial)
        if packed then narrowLoose bf16 loose ovfl else loose.toNat
    if packed then
      (word d (gfx11Output n row col) &&& ~~~((0xffff : BitVec 32) <<< shift)) |||
        BitVec.ofNat 32 result <<< shift
    else BitVec.ofNat 32 result
  return gather (256 / n) n (gfx11OutputCoord n) fun p => elem p.1 p.2

/-! ## gfx11 IU8/IU4 (`wmma_replicated.cpp`) -/

/-- The unsigned `bits`-wide factor `k` at lane `lane` of a gfx11 integer A/B operand
(`(v[k / PerReg][lane] >> Bits * (k % PerReg)) & mask`, `PerReg = 32 / Bits`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:149,157-158 @ e74d2436 -/
def gfx11IntField {n r : Nat} (bits : Nat) (v : Vector (Vgpr n) r) (lane k : Nat) : Nat :=
  (word v ⟨k / (32 / bits), lane⟩ >>> (bits * (k % (32 / bits)))).toNat % 2 ^ bits

/-- `integer_wmma<Bits, Lanes>`: any control but SIGNED_A/B and CLAMP is INVALID_FLAGS, then no FP
flag is accepted. Element (`row`, `col`) of group `g = row % groups` sums the sixteen products of
the `bits`-wide factors `k` of `a[k / perReg][16 g + row]` and `b[k / perReg][16 g + col]`
(sign-extended per SIGNED_A/B) onto the sign-extended C; under CLAMP the sum saturates to int32
after every pair (IU8) or quartet (IU4) of products. The low 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_replicated.cpp:142-223 @ e74d2436 -/
def wmmaGfx11Int {n ar br cr : Nat} (bits : Nat) (flags inst : BitVec 64)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr) :
    Except RjError (Vector (Vgpr n) (256 / n)) := do
  if inst &&& ~~~(wmmaSignedA ||| wmmaSignedB ||| wmmaClamp) != 0 then throw .invalidFlags
  validate flags 0
  let groups := n / 16
  let factor (v : Nat) (signed : Bool) : Int :=
    if signed && v >>> (bits - 1) % 2 == 1 then (v : Int) - 2 ^ bits else v
  let aF (row k : Nat) : Int :=
    factor (gfx11IntField bits a (16 * (row % groups) + row) k) (inst &&& wmmaSignedA != 0)
  let bF (g col k : Nat) : Int := factor (gfx11IntField bits b (16 * g + col) k) (inst &&& wmmaSignedB != 0)
  let aT := tabulate2 16 16 aF
  let bT := tabulate3 groups 16 16 bF
  let clamp := inst &&& wmmaClamp != 0
  let clampGroup := if bits = 8 then 2 else 4
  return gather (256 / n) n (gfx11OutputCoord n) fun p =>
    let x := Tab2.get aT aF p.1
    let y := Tab3.get bT bF (p.1 % groups) p.2
    BitVec.ofInt 32 <| Nat.fold 16 (fun k _ acc =>
        let acc := acc + x k * y k
        if clamp && (k + 1) % clampGroup == 0 then Int.clampInt acc (-2147483648) 2147483647 else acc)
      (word c (gfx11Output n p.1 p.2)).toInt

/-! ## gfx12 FP16/BF16 (`wmma.cpp`) -/

/-- `read_bits(v, index, k, operand)`: the 16-bit factor `k` of row/column `index` in the
`wmma_half_input` section of K pair `k / 2`, with NEG_LO (even `k`) or NEG_HI (odd `k`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:33-42 @ e74d2436 -/
def halfFactor {n r : Nat} (v : Vector (Vgpr n) r) (negLo negHi : Bool) (index k : Nat) : Nat :=
  let s := wmmaHalfInput n false k
  (flipSign16 ((⟨s.reg, s.lane + index, 16 * (k % 2)⟩ : Field).bits v 16)
    (if k % 2 = 0 then negLo else negHi)).toNat

/-- The FP32 or packed C/D VGPR count of a gfx12 FP16/BF16 form: `256 / lanes` FP32 words, half
as many packed words.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:28-30 @ e74d2436 -/
def gfx12Regs (lanes : Nat) (packed : Bool) : Nat := if packed then 128 / lanes else 256 / lanes

/-- `wmma<Bf16, WaveSize, Packed>` with resolved flags and `wmma_scalar`: the six WMMA sign bits
and the ignored matrix FP controls are accepted. Element (`row`, `col`) starts from C (packed: the
row's half) with ABS then NEG; the exact modes run four `gfx12DotBits` DOT4 steps over K blocks
(Wave32: physical K `wmmaGfx12W32K` of the logical K, Wave64: logical order), widening packed
accumulators each step (FP16_OVFL); Loose chains sixteen `fmaf` from the (widened) C in K order,
or for packed Wave32 in `wmmaGfx12W32K` order, then narrows packed results (`narrowLoose`).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:22-165 @ e74d2436 -/
def wmmaGfx12Half {n ar br cr : Nat} (bf16 packed : Bool) (flags inst : BitVec 64)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr) :
    Except RjError (Vector (Vgpr n) (gfx12Regs n packed)) := do
  validate flags (inst &&& ~~~wmmaInstructionFlags) matrixIgnoredFpFlags
  let aF := halfFactor a (inst &&& wmmaNegLoA != 0) (inst &&& wmmaNegHiA != 0)
  let bF := halfFactor b (inst &&& wmmaNegLoB != 0) (inst &&& wmmaNegHiB != 0)
  let aT := tabulate2 16 16 aF
  let bT := tabulate2 16 16 bF
  let exact := isExact flags
  let ovfl := flags &&& fp16Ovfl != 0
  let physical (k : Nat) : Nat := if n = 32 then wmmaGfx12W32K k else k
  let elem (row col : Nat) : Nat :=
    let x := Tab2.get aT aF row
    let y := Tab2.get bT bF col
    let initial :=
      if packed then accumulator16 ((packedField n row col).bits c 16).toNat inst
      else (accumulator (word c (swmmacDest n row col)) inst).toNat
    if exact then
      Nat.fold 4 (fun step _ acc =>
          let ks := (List.range 4).map fun j => physical (4 * step + j)
          let acc := if packed then (widen16 bf16 (BitVec.ofNat 16 acc)).toNat else acc
          gfx12DotBits bf16 packed (ks.map x) (ks.map y) acc ovfl)
        initial
    else
      let kOf (step : Nat) : Nat := if packed then physical step else step
      let r := fmaChain .f32 .ab 16 (fun s => widen16 bf16 (BitVec.ofNat 16 (x (kOf s))))
        (fun s => widen16 bf16 (BitVec.ofNat 16 (y (kOf s))))
        (if packed then widen16 bf16 (BitVec.ofNat 16 initial) else BitVec.ofNat 32 initial)
      if packed then narrowLoose bf16 r ovfl else r.toNat
  if packed then
    return gather (gfx12Regs n packed) n id fun w =>
      let lo := packedCoord n w 0
      let hi := packedCoord n w 1
      packWord (elem lo.1 lo.2) (elem hi.1 hi.2)
  else return gather (gfx12Regs n packed) n (swmmacDestCoord n) fun p => BitVec.ofNat 32 (elem p.1 p.2)

/-! ## gfx12 FP8/BF8 and IU8/IU4 (`wmma_fp8_integer.cpp`) -/

/-- `element<Bits, K>(v, index, k)`: the unsigned `bits`-wide factor `k` of row/column `index`
(`wmma_gfx12_packed_local`; eight K per 16-lane block), through `Wave32Views` on Wave64 (A/B
VGPR `r` is lanes `32 r ..` of VGPR 0).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:21-46 @ e74d2436 -/
def gfx12Element {n r : Nat} (bits : Nat) (v : Vector (Vgpr n) r) (index k : Nat) : Nat :=
  let elem := wmmaGfx12PackedLocal k
  let lane := index + 16 * (k / 8 % 2)
  let reg := elem * bits / 32
  let w : Word := if n = 64 then ⟨0, lane + 32 * reg⟩ else ⟨reg, lane⟩
  (word v w >>> (elem * bits % 32)).toNat % 2 ^ bits

/-- `floating<Bf8A, Bf8B>`/`floating_wave64` with resolved flags: NEG_C and ABS_C are accepted and
ignored, A/B sign controls rejected, the ignored matrix FP controls accepted. Element (`row`,
`col`) starts from C's word; the exact modes run two `fp8DotBits` DOT8 steps (K 0..7, 8..15),
Loose sixteen `fmaf` steps in K order.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:58-172 @ e74d2436 -/
def wmmaGfx12Fp8 {n ar br cr : Nat} (bf8A bf8B : Bool) (flags inst : BitVec 64)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr) :
    Except RjError (Vector (Vgpr n) (256 / n)) := do
  validate flags (inst &&& ~~~(wmmaNegC ||| wmmaAbsC)) matrixIgnoredFpFlags
  let aF := gfx12Element 8 a
  let bF := gfx12Element 8 b
  let aT := tabulate2 16 16 aF
  let bT := tabulate2 16 16 bF
  let exact := isExact flags
  return gather (256 / n) n (swmmacDestCoord n) fun p =>
    let x := Tab2.get aT aF p.1
    let y := Tab2.get bT bF p.2
    let initial := word c (swmmacDest n p.1 p.2)
    if exact then
      BitVec.ofNat 32 <| Nat.fold 2 (fun stage _ acc =>
          let ks := (List.range 8).map (8 * stage + ·)
          fp8DotBits bf8A bf8B (ks.map x) (ks.map y) acc)
        initial.toNat
    else
      fmaChain .f32 .ab 16 (fun k => fp8ToF32 bf8A (BitVec.ofNat 8 (x k)))
        (fun k => fp8ToF32 bf8B (BitVec.ofNat 8 (y k))) initial

/-- `integer<Bits, K>`/`integer_wave64` with resolved flags and `integer_scalar`: SIGNED_A/B and
CLAMP accepted, no FP flag. Element (`row`, `col`) adds the `K` products of the (signed per
SIGNED_A/B) factors onto the sign-extended C: in K order, or under CLAMP in two stages
(`wmmaGfx12IntegerStageK`: K blocks 0 and 2, then 1 and 3) each followed by int32 saturation. The
low 32 bits.
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma_fp8_integer.cpp:174-268 @ e74d2436 -/
def wmmaGfx12Int {n ar br cr : Nat} (bits kSize : Nat) (flags inst : BitVec 64)
    (a : Vector (Vgpr n) ar) (b : Vector (Vgpr n) br) (c : Vector (Vgpr n) cr) :
    Except RjError (Vector (Vgpr n) (256 / n)) := do
  validate flags (inst &&& ~~~(wmmaSignedA ||| wmmaSignedB ||| wmmaClamp))
  let extend (v : Nat) (signed : Bool) : Int :=
    if signed && v >>> (bits - 1) % 2 == 1 then (v : Int) - 2 ^ bits else v
  let aF (row k : Nat) : Int := extend (gfx12Element bits a row k) (inst &&& wmmaSignedA != 0)
  let bF (col k : Nat) : Int := extend (gfx12Element bits b col k) (inst &&& wmmaSignedB != 0)
  let aT := tabulate2 16 kSize aF
  let bT := tabulate2 16 kSize bF
  let clamp := inst &&& wmmaClamp != 0
  let stages := if clamp then 2 else 1
  return gather (256 / n) n (swmmacDestCoord n) fun p =>
    let x := Tab2.get aT aF p.1
    let y := Tab2.get bT bF p.2
    BitVec.ofInt 32 <| Nat.fold stages (fun stage _ acc =>
        let acc := Nat.fold (kSize / stages) (fun l _ acc =>
          let k := if clamp then wmmaGfx12IntegerStageK stage l else l
          acc + x k * y k) acc
        if clamp then Int.clampInt acc (-2147483648) 2147483647 else acc)
      (word c (swmmacDest n p.1 p.2)).toInt

/-! ## Entry prologue -/

/-- Every gfx11/gfx12 WMMA entry resolves Compatibility to strict before its template (whose
`validate` rejects the reserved modes).
Upstream: emulation/rocjitsu/lib/arith/src/wmma/wmma.cpp:175-176 @ e74d2436 -/
def strictFlags (flags : BitVec 64) : BitVec 64 := resolveCompatibility flags semStrict

/-! ## Layout checks -/

/-- The gfx11 output layout is a bijection onto the 8 (Wave32) or 4 (Wave64) D VGPRs. -/
theorem gfx11Output_bijection_32 :
    Bijection 8 32 Tile16 (gfx11OutputAt 32) (gfx11OutputCoord 32) :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

theorem gfx11Output_bijection_64 :
    Bijection 4 64 Tile16 (gfx11OutputAt 64) (gfx11OutputCoord 64) :=
  Bijection.ofPairs (by decide +kernel) (by decide +kernel)

/-- `packedCoord` inverts `packedField` on the packed words: every half of every packed D word
(4 VGPRs on Wave32, 2 on Wave64) is the field of the element `packedCoord` names, and that element
is in the 16×16 tile. -/
theorem packedField_inverse_32 : ∀ r < 4, ∀ l < 32, ∀ h < 2,
    (packedCoord 32 ⟨r, l⟩ h).1 < 16 ∧ (packedCoord 32 ⟨r, l⟩ h).2 < 16 ∧
      packedField 32 (packedCoord 32 ⟨r, l⟩ h).1 (packedCoord 32 ⟨r, l⟩ h).2 = ⟨r, l, 16 * h⟩ := by
  decide +kernel

theorem packedField_inverse_64 : ∀ r < 2, ∀ l < 64, ∀ h < 2,
    (packedCoord 64 ⟨r, l⟩ h).1 < 16 ∧ (packedCoord 64 ⟨r, l⟩ h).2 < 16 ∧
      packedField 64 (packedCoord 64 ⟨r, l⟩ h).1 (packedCoord 64 ⟨r, l⟩ h).2 = ⟨r, l, 16 * h⟩ := by
  decide +kernel

/-- `packWord` puts the low element in bits 0..15 and the high element in bits 16..31. -/
theorem packWord_halves :
    packWord 0x1234 0xabcd = 0xabcd1234 ∧ packWord 0x1ffff 0x2fffe = 0xfffeffff := by
  decide

/-- The gfx12 Wave32 DOT4 blocks visit K 0..3, 8..11, 4..7, 12..15. -/
theorem wmmaGfx12W32K_blocks :
    (List.range 16).map wmmaGfx12W32K = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15] := by
  decide

end RjArith.Amdgpu.Matrix.Rdna
