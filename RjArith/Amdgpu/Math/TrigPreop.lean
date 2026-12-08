-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Modifiers

/-!
# TRIG_PREOP: pieces of 2/π

`V_TRIG_PREOP_F64` returns 53 bits of the binary expansion of 2/π, selected by the exponent of
operand A and the low five bits of operand B, scaled as an FP64 value (the Payne-Hanek range
reduction constants).

- `twoOverPiBits` is the 1224-bit prefix `⌊2/π · 2^1224⌋` that both upstream tables encode
  (51 chunks of 24 bits). It is the copied chunk table (`twoOverPiChunks`, compared with both
  upstream copies by `tools/check_lean_tables.py`) and is proved equal (`twoOverPiBits_eq`, by
  kernel evaluation) to the value computed from Machin's formula
  `π = 16·atan(1/5) - 4·atan(1/239)` with directed integer rounding (`twoOverPiFloor`).
- `preopSegment valid shift` is the 53-bit window at bit `shift` of the `valid`-bit prefix, zero
  past the prefix; `preopEncode` is the FP64 encoding of `segment · 2^scale` with truncated
  subnormals. RDNA (`trig_preop.cpp`, a 1184-bit table) and CDNA (`cdna_trig_preop.cpp`, 1201
  bits computed per lane) share them.
- `rdnaPreop` is `run<Rdna3>` (OMOD after a subnormal flush, output flushing, CLAMP);
  `cdnaPreop` is `run<Lanes, Gfx1250>` (OMOD by `division_scale_bits` in the guest rounding).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:1-255 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:1-152 @ e74d2436
-/
namespace RjArith.Amdgpu.Math
open RjArith.Float

/-! ## The constant 2/π -/

/-- The 24-bit chunks of the 2/π expansion (`chunks`, identical in both upstream files), most
significant first.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:21-27 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:17-25 @ e74d2436 -/
def twoOverPiChunks : List Nat := [
  0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041, 0xFE5163,
  0xABDEBB, 0xC561B7, 0x246E3A, 0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129,
  0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C, 0x7026B4, 0x5F7E41, 0x3991D6, 0x398353, 0x39F49C,
  0x845F8B, 0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D, 0x367ECF,
  0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5, 0xF17B3D, 0x0739F7, 0x8A5292,
  0xEA6BFB, 0x5FB11F, 0x8D5D08, 0x560330, 0x46FC7B, 0x6BABF0]

/-- The chunks as one 1224-bit integer: bit `i` (from the most significant end) is bit
`23 - i % 24` of chunk `i / 24`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:32-35 @ e74d2436 -/
def twoOverPiBits : Nat := twoOverPiChunks.foldl (fun acc c => acc * 2 ^ 24 + c) 0

/-- Bounds `(lo, hi)` with `lo ≤ 2^p · atan(1/n) ≤ hi`, from `terms` terms of the alternating
series `Σ (-1)^k / ((2k+1) n^(2k+1))`: each term rounded down and up, and the first omitted
term's magnitude (rounded up) bounding the remainder on both sides. -/
def machinAtanInvBounds (n p terms : Nat) : Int × Int :=
  let rec go : Nat → Nat → Int → Int → Int × Int
    | 0, _, lo, hi => (lo, hi)
    | fuel + 1, k, lo, hi =>
      let den := (2 * k + 1) * n ^ (2 * k + 1)
      let down : Int := (2 ^ p / den : Nat)
      let up : Int := ((2 ^ p + den - 1) / den : Nat)
      if k % 2 == 0 then go fuel (k + 1) (lo + down) (hi + up)
      else go fuel (k + 1) (lo - up) (hi - down)
  let (lo, hi) := go terms 0 0 0
  let den := (2 * terms + 1) * n ^ (2 * terms + 1)
  let tail : Int := ((2 ^ p + den - 1) / den : Nat)
  (lo - tail, hi + tail)

/-- Bounds on `2^p · π` from Machin's formula `π = 16·atan(1/5) - 4·atan(1/239)`. -/
def machinPiBounds (p : Nat) : Int × Int :=
  let (lo5, hi5) := machinAtanInvBounds 5 p (p / 4 + 2)
  let (lo239, hi239) := machinAtanInvBounds 239 p (p / 15 + 2)
  (16 * lo5 - 4 * hi239, 16 * hi5 - 4 * lo239)

/-- Bounds on `⌊2/π · 2^bits⌋` from `machinPiBounds p`: `⌊2^(bits+1+p) / hi⌋ ≤ ⌊2/π · 2^bits⌋ ≤
⌊2^(bits+1+p) / lo⌋`. Equal bounds determine the floor. -/
def twoOverPiFloorBounds (bits p : Nat) : Nat × Nat :=
  let (lo, hi) := machinPiBounds p
  (2 ^ (bits + 1 + p) / hi.toNat, 2 ^ (bits + 1 + p) / lo.toNat)

/-- `⌊2/π · 2^1224⌋`, computed with 1300 guard bits. -/
def twoOverPiFloor : Nat := (twoOverPiFloorBounds 1224 1300).1

/-- The bounds agree, so `twoOverPiFloor` is `⌊2/π · 2^1224⌋`. -/
theorem twoOverPiFloorBounds_eq :
    (twoOverPiFloorBounds 1224 1300).1 = (twoOverPiFloorBounds 1224 1300).2 := by
  decide +kernel

/-- The upstream chunks are exactly the first 1224 bits of 2/π. -/
theorem twoOverPiBits_eq : twoOverPiBits = twoOverPiFloor := by
  decide +kernel

/-! ## Pieces -/

/-- The 53 bits at bit `shift` (from the most significant end) of the `valid`-bit prefix of
2/π, zero-padded past the prefix; zero when `shift ≥ valid`. `valid` is 1184 for RDNA's table
(`make_table<1184>`, bits past `ValidBits` read as zero) and 1201 for CDNA (`segment`, which
clears the bits past 1201).
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:29-35 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:27-44 @ e74d2436 -/
def preopSegment (valid shift : Nat) : Nat :=
  if valid ≤ shift then 0
  else (twoOverPiBits / 2 ^ (1224 - valid) * 2 ^ 53 / 2 ^ (valid - shift)) % 2 ^ 53

/-- The FP64 encoding of `value · 2^scale` for a nonzero `value < 2^53`, truncating tiny values
to a subnormal (or zero); zero encodes as `+0`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:36-54 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:46-58 @ e74d2436 -/
def preopEncode (value : Nat) (scale : Int) : BitVec 64 :=
  if value = 0 then 0
  else
    let leading := value.log2
    let exponent : Int := leading + scale
    if -1022 ≤ exponent then
      BitVec.ofNat 64 ((exponent + 1023).toNat * 2 ^ 52 + value * 2 ^ (52 - leading) % 2 ^ 52)
    else
      let adjustment := scale + 1074
      if 0 ≤ adjustment then BitVec.ofNat 64 (value * 2 ^ adjustment.toNat)
      else if -64 < adjustment then BitVec.ofNat 64 (value / 2 ^ (-adjustment).toNat)
      else 0

/-- The piece selected by the high word of A and the selector B: `shift = 53·(B & 31) +
max(e - 1077, 0)` for the biased exponent `e` of A, scaled by `2^(-53 - shift)` and by `2^128`
when `e ≥ 1968`. -/
def preopPiece (valid : Nat) (aHigh b : BitVec 32) : BitVec 64 :=
  let exponent := ((aHigh >>> 20) &&& 2047).toNat
  let shift := 53 * (b &&& 31).toNat + (exponent - 1077)
  preopEncode (preopSegment valid shift) (-53 - (shift : Int) + if 1968 ≤ exponent then 128 else 0)

/-! ## RDNA (`trig_preop.cpp`) -/

/-- One lane of `run<Rdna3>`: the table piece (`table[bank·1185 + min(shift, 1184)]`, zero at
1184); OMOD flushes a subnormal piece, then adds `omod` (or `-1` for halving) to the exponent,
flushing a result that becomes subnormal; output flushing; CLAMP caps at one.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:118-141 @ e74d2436 -/
def rdnaPreopValue (flushOut : Bool) (mode : BitVec 64) (aHigh b : BitVec 32) : BitVec 64 :=
  let value := preopPiece 1184 aHigh b
  let omod := omodField mode
  let value :=
    if omod ≠ 0 then
      if value >>> 52 == 0 then 0
      else
        let scaled := value + BitVec.ofInt 64 ((if omod = 3 then -1 else (omod : Int)) * 2 ^ 52)
        if scaled >>> 52 == 0 then 0 else scaled
    else value
  let value := if flushOut && value >>> 52 == 0 then 0 else value
  if mode &&& aluClamp != 0 && value > 0x3ff0000000000000 then 0x3ff0000000000000 else value

/-- `run<Rdna3>` (and `run_wave64<Rdna3>` for `n = 64`, whose halves apply the same lane
function after the same validation): FP-status semantics are rejected, DPP bits are invalid,
the gfx11 OMOD gate (no output flushing, or IEEE mode) precedes validation (A modifiers, OMOD,
CLAMP; flushing and IEEE), an empty EXEC changes nothing, then `rdnaPreopValue` on the active
lanes, low word to `d[0]` and high word to `d[1]`. Only the high word of A is read. Raw `flags`
serve validation and the semantics mode; the guest controls come from `g`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:72-177 @ e74d2436 -/
def rdnaPreop {n : Nat} (rdna3 : Bool) (flags : BitVec 64) (g : GuestFp) (exec : BitVec n)
    (mode : BitVec 64) (d : Vector (Vgpr n) 2) (aHigh b : Vgpr n) :
    Except RjError (Vector (Vgpr n) 2) := do
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if mode >>> 32 != 0 then throw .invalidFlags
  let known := aluAbsA ||| aluNegA ||| aluOmod2 ||| aluOmod4 ||| aluClamp
  let mode := if rdna3 && (!g.flushOut || g.ieee) then mode &&& ~~~aluOmodMask else mode
  validate flags (mode &&& ~~~known)
    (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode)
  if exec == 0 then return d
  let value (i : Fin n) := rdnaPreopValue g.flushOut mode aHigh[i] b[i]
  return #v[Vgpr.mapExec exec d[0] fun i => (value i).setWidth 32,
    Vgpr.mapExec exec d[1] fun i => (value i >>> 32).setWidth 32]

/-- The prologue of the RDNA entries: Compatibility resolves to strict; gfx950 (`gfx950`) also
drops the guest rounding and DX10_CLAMP_OFF and uses the gfx11 rules; the guest controls are
decoded once here.
Upstream: emulation/rocjitsu/lib/arith/src/math/trig_preop.cpp:184-255 @ e74d2436 -/
def rdnaPreopEntry {n : Nat} (rdna3 gfx950 : Bool) (flags inst : BitVec 64) (exec : BitVec n)
    (d : Vector (Vgpr n) 2) (aHigh b : Vgpr n) : Except RjError (Vector (Vgpr n) 2) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  let flags := if gfx950 then flags &&& ~~~(fpRoundMask ||| fpDx10ClampOff) else flags
  rdnaPreop (rdna3 || gfx950) flags (.ofFlags flags) exec inst d aHigh b

/-! ## CDNA (`cdna_trig_preop.cpp`) -/

/-- One lane of `run<Lanes, Gfx1250>`: the 1201-bit piece; OMOD (`omod`, already gated) scales
it with `division_scale_bits` in the guest rounding and flushes results below the smallest
normal; CLAMP caps at one.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:101-119 @ e74d2436 -/
def cdnaPreopValue (omod : Nat) (rounding : RoundingMode) (clamp : Bool) (aHigh b : BitVec 32) :
    BitVec 64 :=
  let value := preopPiece 1201 aHigh b
  let value :=
    if omod ≠ 0 then
      let scaled := divisionScaleBits .f64 value (if omod = 3 then -1 else (omod : Int)) rounding
      if scaled < 0x10000000000000 then 0 else scaled
    else value
  if clamp && value > 0x3ff0000000000000 then 0x3ff0000000000000 else value

/-- `run<Lanes, Gfx1250>` (Wave32 or one Wave64 pass): Compatibility resolves to loose,
validation (A modifiers, OMOD, CLAMP; guest rounding, IEEE, flushing, DX10_CLAMP_OFF), strict
semantics rejected, an empty EXEC changes nothing; OMOD applies on gfx1250, elsewhere only with
output flushing outside IEEE mode; then `cdnaPreopValue` on the active lanes. Only the high word
of A is read.
Upstream: emulation/rocjitsu/lib/arith/src/math/cdna_trig_preop.cpp:60-152 @ e74d2436 -/
def cdnaPreop {n : Nat} (gfx1250 : Bool) (flags : BitVec 64) (exec : BitVec n) (mode : BitVec 64)
    (d : Vector (Vgpr n) 2) (aHigh b : Vgpr n) : Except RjError (Vector (Vgpr n) 2) := do
  let flags := resolveCompatibility flags semLoose
  validate flags (mode &&& ~~~(aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp))
    (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
      fpDx10ClampOff)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return d
  let g := GuestFp.ofFlags flags
  let omod := if !gfx1250 && (!g.flushOut || g.ieee) then 0 else omodField mode
  let clamp := mode &&& aluClamp != 0
  let value (i : Fin n) := cdnaPreopValue omod g.rounding clamp aHigh[i] b[i]
  return #v[Vgpr.mapExec exec d[0] fun i => (value i).setWidth 32,
    Vgpr.mapExec exec d[1] fun i => (value i >>> 32).setWidth 32]

/-! ## Checks -/

/-- The first two pieces (2/π truncated, then the next 53 bits), a bank-1 piece, and a piece at
shift 1190 that only the 1201-bit CDNA table holds. -/
example : preopPiece 1184 0 0 = 0x3fe45f306dc9c882 ∧ preopPiece 1184 0 1 = 0x3c94a7f09d5f47d4 ∧
    preopPiece 1184 0x7b000000 0 = 0x10374f463f669e5f ∧
    preopPiece 1184 0x7d200000 5 = 0 ∧ preopPiece 1201 0x7d200000 5 = 0x1ec := by
  decide +kernel

end RjArith.Amdgpu.Math
