-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fma
import RjArith.Amdgpu.Fp.HalfFma

/-!
# Packed BF16 and packed FP32 arithmetic

The kernels of `src/fp/packed_bf16.cpp` (gfx1250 packed BF16 FMA, ADD, MUL, MIN_NUM and MAX_NUM)
and `src/fp/packed_f32.cpp` (packed FP32 FMA, ADD and MUL for gfx942, gfx950 and gfx1250), at CPU
level 0.

- Packed BF16 widens each selected half to FP32 and calls an FP32 kernel per result half: the
  FP32 MIN_NUM/MAX_NUM entry (`binaryPolicy`), or the mixed BF16 FMA entry
  `rj_arith_v_fma_mixlo_bf16_w32` (`src/fp/mixed_bf16.cpp`), which this unit translates locally
  as `mixloBf16` (`mixedBf16Value` with its BF16 narrowing): host `fmaf` in loose modes and for
  special operands, an exact round-to-odd FP64 intermediate narrowed in the guest mode in
  Compatibility. FP16_OVFL saturation and `PK_CLAMP` follow.
- Packed FP32 selects whole FP32 words of two-VGPR operands and calls the FP32 FMA, ADD and MUL
  entry kernels (`fmaEntry`, `binaryEntry`, `binaryPolicy`) once per result word and 32-lane
  block, then flushes ADD/MUL outputs.

Packed BF16 kernels return a `BinaryResult` (no causes); packed FP32 kernels return both
destination VGPRs.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:1-180 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:16-186 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:1-277 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float

/-! ## Mixed BF16 FMA (local translation of `mixed_bf16.cpp`) -/

/-- Narrow FP32 bits to BF16 with nearest-even rounding (`float_to_bf16`): a NaN keeps its top
bits with the quiet bit set; finite values round on the integer encoding (overflow reaches
infinity).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:80-86 @ e74d2436 -/
def floatToBf16 (bits : BitVec 32) : BitVec 16 :=
  if bits &&& 0x7fffffff > 0x7f800000 then ((bits >>> 16) ||| 0x40).setWidth 16
  else ((bits + 0x7fff + ((bits >>> 16) &&& 1)) >>> 16).setWidth 16

/-- Round finite FP64 bits to BF16 in the guest rounding mode (`narrow` of `mixed_bf16.cpp`):
integer rounding of the FP64 significand; values below `2^-134` give a signed zero (or the
smallest subnormal rounding away from zero); overflow gives infinity, or the largest finite value
when rounding toward zero.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:29-55 @ e74d2436 -/
def bf16Narrow (bits : BitVec 64) (rm : RoundingMode) : BitVec 16 :=
  let exponent := ((bits >>> 52) &&& 2047).toNat
  let neg := bits.getLsbD 63
  let sign : Nat := if neg then 0x8000 else 0
  let directed := rm != .nearestEven
  let away := rm.awayFromZero neg
  let overflow : Nat := if directed && !away then 0x7f7f else 0x7f80
  BitVec.ofNat 16 <|
    if exponent < 889 then
      sign + (if away && bits &&& 0x7fffffffffffffff != 0 then 1 else 0)
    else if exponent > 1150 then sign + overflow
    else
      let shift := if exponent < 897 then 942 - exponent else 45
      let significand := (bits &&& 0x000fffffffffffff).toNat + 2 ^ 52
      let rounded :=
        significand / 2 ^ shift + (if exponent ≥ 897 then (exponent - 897) * 128 else 0)
      let remainder := significand % 2 ^ shift
      let halfway := 2 ^ (shift - 1)
      let up := if directed then away && remainder ≠ 0
        else remainder > halfway || (remainder = halfway && rounded % 2 = 1)
      let rounded := rounded + if up then 1 else 0
      sign + if rounded ≥ 0x7f80 then overflow else rounded

/-- One lane of mixed BF16 FMA into a BF16 half (`mixed_bf16_value` with a BF16 destination), on
decoded FP32 sources. Loose semantics or a non-finite source: host `fmaf`, CLAMP to [0, 1] (NaN to
`+0`), a NaN keeps its top bits (a lost payload sets bit 0), finite values `float_to_bf16`.
Compatibility: the exact `a * b + c` as upstream's compensated FP64 intermediate (TwoSum residual
jammed into an even sum: the value rounded to odd at 53 bits; exact zeros keep matching signs and
cancel to `+0`, or `-0` toward −∞), CLAMP on that value, then `bf16Narrow`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:120-169 @ e74d2436 -/
def mixedBf16Value (compatibility : Bool) (rm : RoundingMode) (clamp : Bool) (a b c : BitVec 32) :
    BitVec 16 :=
  let special := a &&& 0x7fffffff ≥ 0x7f800000 || b &&& 0x7fffffff ≥ 0x7f800000 ||
    c &&& 0x7fffffff ≥ 0x7f800000
  if special || !compatibility then
    let value := Host.fma .f32 a b c
    let value : BitVec 32 :=
      if !clamp then value
      else if !Host.gt .f32 value 0 then 0
      else if Host.gt .f32 value 0x3f800000 then 0x3f800000
      else value
    if value &&& 0x7fffffff > 0x7f800000 then
      ((value >>> 16) ||| (if value &&& 0xffff != 0 then 1 else 0)).setWidth 16
    else floatToBf16 value
  else
    let x := Exact.fma rm (Format.f32.finiteValue a) (Format.f32.finiteValue b)
      (Format.f32.finiteValue c)
    let bits := (round .f64 {} (Exact.roundOdd 53 x)).bits
    if clamp && Host.le .f64 bits 0 then 0
    else if clamp && Host.gt .f64 bits f64One then 0x3f80
    else bf16Narrow bits rm

/-- The source decoding of mixed BF16 FMA (`input`): a BF16 source (`MIX_BF16_A`) is the half
`ALU_HIGH_A` selects, widened; then ABS and NEG. No flushing.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:18-27 @ e74d2436 -/
def mixedBf16Input (raw : BitVec 32) (mode : BitVec 64) : BitVec 32 :=
  let raw := if mode &&& mixBf16A != 0 then
      (raw >>> (if mode &&& aluHighA != 0 then 16 else 0)) <<< 16
    else raw
  let raw := if mode &&& aluAbsA != 0 then raw &&& 0x7fffffff else raw
  raw ^^^ (if mode &&& aluNegA != 0 then 0x80000000 else 0)

/-- `rj_arith_v_fma_mixlo_bf16_w32` (mixed BF16 FMA into the low BF16 half): resolve
Compatibility to loose for validation (mixed modifiers, guest flushing, IEEE and rounding), refuse
strict semantics, restore the requested semantics; DPP routes A; an empty EXEC changes nothing;
active lanes get `mixedBf16Value` in the low half.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:57-116 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_bf16.cpp:179-186 @ e74d2436 -/
def mixloBf16 (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64) (d a b c : Vgpr 32) :
    Except RjError (Vgpr 32) := do
  let semantics := flags &&& semanticsMask
  let resolved := resolveCompatibility flags semLoose
  let known := aluNegA ||| aluNegB ||| aluNegC ||| aluAbsA ||| aluAbsB ||| aluAbsC ||| aluClamp |||
    aluHighA ||| aluHighB ||| aluHighC ||| mixBf16A ||| mixBf16B ||| mixBf16C
  validate resolved ((mode &&& 0xffffffff) &&& ~~~known) kFmaGuestFpFlags
  if semBestEffort < resolved &&& semanticsMask then throw .unsupportedSemantics
  let flags := (resolved &&& ~~~semanticsMask) ||| semantics
  Dpp.dispatch exec mode a fun mode exec a => do
    if exec == 0 then return d
    let g := GuestFp.ofFlags flags
    let compatibility := flags &&& semanticsMask == semCompatibility
    return Vgpr.mapExec exec d fun i =>
      writeHalf d[i] false
        (mixedBf16Value compatibility g.rounding (mode &&& aluClamp != 0)
          (mixedBf16Input a[i] mode) (mixedBf16Input b[i] (mode >>> 1))
          (mixedBf16Input c[i] (mode >>> 2)))

/-! ## Packed BF16 (`packed_bf16.cpp`) -/

/-- The packed BF16 operations. -/
inductive PackedBf16Op where
  | add
  | mul
  | fma
  | min
  | max
  deriving DecidableEq, Repr

/-- One selected half widened to FP32 with packed negation (`operand`); `mode` holds the
operand's half selector and NEG at operand A's positions.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:17-21 @ e74d2436 -/
def packedBf16Operand (word : BitVec 32) (mode : BitVec 64) : BitVec 32 :=
  ((word >>> (if mode &&& aluHighA != 0 then 16 else 0)) <<< 16) ^^^
    (if mode &&& aluNegA != 0 then 0x80000000 else 0)

/-- The packed BF16 template `run<Op>` on one Wave32: Compatibility resolves to loose (and is
remembered), validation (packed modifiers, C only for FMA; guest flushing, IEEE and rounding),
strict semantics refused, an empty EXEC changes nothing; guest rounding, flushing and FP16_OVFL
are dropped from the numeric controls. Per result half: the selected FP32-widened sources (ADD as
`a * 1 + b`, MUL with a zero addend of the product's sign), the FP32 MIN_NUM/MAX_NUM entry (BF16
from the high half) or `mixloBf16` (in Compatibility when the call was Compatibility); FP16_OVFL
saturates an overflow of finite sources (not for selections); `PK_CLAMP` clamps to [0, 1] with
negatives and NaNs to `+0`. Active lanes get both halves.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:23-139 @ e74d2436 -/
def packedBf16 (op : PackedBf16Op) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b c : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  let cFlags := pkNegLoC ||| pkNegHiC ||| pkLoCHigh ||| pkHiCLow
  let all := pkNegLoA ||| pkNegLoB ||| cFlags ||| pkNegHiA ||| pkNegHiB ||| pkClamp |||
    pkLoAHigh ||| pkLoBHigh ||| pkHiALow ||| pkHiBLow
  let known := if op == .fma then all else all &&& ~~~cFlags
  validate flags (mode &&& ~~~known) kFmaGuestFpFlags
  if semBestEffort < flags &&& semanticsMask then throw .unsupportedSemantics
  if exec == 0 then return .unchanged d
  let selection := op == .min || op == .max
  let saturate := !selection && flags &&& fp16Ovfl != 0
  let flags := flags &&& ~~~(fpRoundMask ||| fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    fp16Ovfl)
  let half (high : Bool) : Except RjError (Vector (BitVec 16) 32) := do
    let selected := packedHalfInstructionFlags (mode &&& 0xffffffff) high
    let x : Vgpr 32 := Vector.ofFn fun i => packedBf16Operand a[i] selected
    let y : Vgpr 32 := Vector.ofFn fun i => packedBf16Operand b[i] (selected >>> 1)
    let (y, z) : Vgpr 32 × Vgpr 32 := match op with
      | .fma => (y, Vector.ofFn fun i => packedBf16Operand c[i] (selected >>> 2))
      | .add => (Vector.replicate 32 0x3f800000, y)
      | .min | .max => (y, zeroVgpr32)
      | .mul => (y, Vector.ofFn fun i => (x[i] ^^^ y[i]) &&& 0x80000000)
    let result : Vgpr 32 ← if selection then do
        let r ← binaryPolicy (if op == .min then .minNum else .maxNum) .gfx12 flags exec 0
          zeroVgpr32 x y
        pure (r.d.map fun v : BitVec 32 => v >>> 16)
      else
        mixloBf16 (if compatibility then flags ||| semCompatibility else flags) exec 0 zeroVgpr32
          x y z
    let finite (v : BitVec 32) : Bool := v &&& 0x7fffffff < 0x7f800000
    return Vector.ofFn fun i =>
      let value := result[i].setWidth 16
      let value :=
        if saturate && value &&& 0x7fff == 0x7f80 && finite x[i] && finite y[i] && finite z[i] then
          (value &&& 0x8000) ||| 0x7f7f
        else value
      if mode &&& pkClamp != 0 then
        if value &&& 0x8000 != 0 || value > 0x7f80 then 0
        else if value > 0x3f80 then 0x3f80
        else value
      else value
  let lo ← half false
  let hi ← half true
  return ⟨Vgpr.mapExec exec d fun i => hi[i] ++ lo[i], exec, 0⟩

/-- The two-source packed BF16 entries (ADD, MUL, MIN_NUM, MAX_NUM): `packedBf16` without C.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_bf16.cpp:150-180 @ e74d2436 -/
def packedBf16Binary (op : PackedBf16Op) (flags : BitVec 64) (exec : BitVec 32) (mode : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  packedBf16 op flags exec mode d a b d

/-! ## Packed FP32 (`packed_f32.cpp`) -/

/-- The packed FP32 operations. -/
inductive PackedF32Op where
  | add
  | mul
  | fma
  deriving DecidableEq, Repr

/-- The prologue of `packed_arithmetic<Lanes, OldCdna, Op, Gfx950>`: Compatibility resolves to
strict (gfx950) or loose (remembered), validation (packed modifiers, C only for FMA; guest
flushing, IEEE, rounding, and DX10_CLAMP_OFF on the old CDNA targets), FP-status semantics refused
(gfx950) or strict semantics refused. Returns the numeric controls the per-word calls get (outside
gfx950: strict for a Compatibility call, else loose; ADD/MUL move output flushing after the call
and force IEEE mode outside gfx950) and whether outputs are flushed afterwards.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:56-97 @ e74d2436 -/
def packedF32Prologue (op : PackedF32Op) (oldCdna gfx950 : Bool) (flags mode : BitVec 64) :
    Except RjError (BitVec 64 × Bool) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags (if gfx950 then semStrict else semLoose)
  let guest := kFmaGuestFpFlags ||| if oldCdna then fpDx10ClampOff else 0
  let all := pkNegLoA ||| pkNegLoB ||| pkNegLoC ||| pkNegHiA ||| pkNegHiB ||| pkNegHiC |||
    pkClamp ||| pkLoAHigh ||| pkLoBHigh ||| pkLoCHigh ||| pkHiALow ||| pkHiBLow ||| pkHiCLow
  let cModifiers := pkNegLoC ||| pkNegHiC ||| pkLoCHigh ||| pkHiCLow
  let known := if op == .fma then all else all &&& ~~~cModifiers
  validate flags (mode &&& ~~~known) guest
  if gfx950 then
    if reportsFpStatus flags then throw .unsupportedFpStatus
  else if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let flags := if gfx950 then flags
    else (flags &&& ~~~semanticsMask) ||| if compatibility then semStrict else semLoose
  let flushOutput := flags &&& fpFlushOutputDenormals != 0
  let flags := if op == .fma then flags
    else (flags &&& ~~~fpFlushOutputDenormals) ||| if gfx950 then 0 else fpIeeeMode
  return (flags, flushOutput)

/-- One result word of one 32-lane block: the FP32 entry kernel the target calls (old CDNA: the
gfx11 FMA, the gfx11 ADD entry, the gfx11 MUL policy; gfx1250: the gfx12 forms) on the selected
source words, with the word's NEG and CLAMP modes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:98-139 @ e74d2436 -/
def packedF32Call (op : PackedF32Op) (oldCdna : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (arithmetic : BitVec 64) (x y z : Vgpr 32) : Except RjError (Vgpr 32) :=
  match op with
  | .fma => fmaEntry (if oldCdna then .gfx11 else .gfx12) flags exec arithmetic zeroVgpr32 x y z
  | .add =>
    if oldCdna then (·.d) <$> binaryEntry .add .gfx11 true flags arithmetic exec zeroVgpr32 x y
    else (·.d) <$> binaryPolicy .add .gfx12 flags exec arithmetic zeroVgpr32 x y
  | .mul => (·.d) <$> binaryPolicy .mul (if oldCdna then .gfx11 else .gfx12) flags exec arithmetic
      zeroVgpr32 x y

/-- The source selectors of result word `word` (`selected`): bit 0 picks A's VGPR, bit 1 B's,
bit 2 C's; the high word inverts `PK_HI_*_LOW`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:100 @ e74d2436 -/
def packedF32Selected (mode : BitVec 64) (word : Nat) : BitVec 64 :=
  if word = 1 then ~~~(mode >>> 10) &&& 7 else (mode >>> 7) &&& 7

/-- The NEG and CLAMP modes of result word `word` (`packed_half_instruction_flags` without the
half selectors).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:101-103 @ e74d2436 -/
def packedF32Arithmetic (mode : BitVec 64) (word : Nat) : BitVec 64 :=
  packedHalfInstructionFlags (mode &&& 0xffffffff) (word == 1) &&&
    ~~~(aluHighA ||| aluHighB ||| aluHighC)

/-- Result word `word` of one 32-lane block (`a`, `b`, `c` the block's two-VGPR operands).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:104-139 @ e74d2436 -/
def packedF32Word (op : PackedF32Op) (oldCdna : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (word : Nat) (a b c : Vector (Vgpr 32) 2) : Except RjError (Vgpr 32) :=
  let selected := packedF32Selected mode word
  let pick (v : Vector (Vgpr 32) 2) (bit : Nat) : Vgpr 32 :=
    if selected.getLsbD bit then v[1] else v[0]
  packedF32Call op oldCdna flags exec (packedF32Arithmetic mode word) (pick a 0) (pick b 1)
    (pick c 2)

/-- Publication of one word: active lanes get the result, ADD/MUL flushing a subnormal result to
the zero of its sign when the guest flushes outputs.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:141-154 @ e74d2436 -/
def packedF32Publish (op : PackedF32Op) (flushOutput : Bool) (exec : BitVec 32)
    (d result : Vgpr 32) : Vgpr 32 :=
  Vgpr.mapExec exec d fun i =>
    let v := result[i]
    if op != .fma && flushOutput && v &&& 0x7f800000 == 0 then v &&& 0x80000000 else v

/-- `packed_arithmetic<32, OldCdna, Op, Gfx950>`: the prologue, an empty EXEC changes nothing,
both result words (each an FP32 entry call), then publication.
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:56-156 @ e74d2436 -/
def packedF32 (op : PackedF32Op) (oldCdna gfx950 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b c : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  let (flags, flushOutput) ← packedF32Prologue op oldCdna gfx950 flags mode
  if exec == 0 then return d
  let w0 ← packedF32Word op oldCdna flags exec mode 0 a b c
  let w1 ← packedF32Word op oldCdna flags exec mode 1 a b c
  return #v[packedF32Publish op flushOutput exec d[0] w0,
    packedF32Publish op flushOutput exec d[1] w1]

/-- `packed_arithmetic<64, OldCdna, Op, Gfx950>`: as `packedF32`, each result word computed per
32-lane block with a nonempty EXEC (word 0's blocks first).
Upstream: emulation/rocjitsu/lib/arith/src/fp/packed_f32.cpp:56-156 @ e74d2436 -/
def packedF32Wave64 (op : PackedF32Op) (oldCdna gfx950 : Bool) (flags exec mode : BitVec 64)
    (d a b c : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) := do
  let (flags, flushOutput) ← packedF32Prologue op oldCdna gfx950 flags mode
  if exec == 0 then return d
  let block (v : Vector (Vgpr 64) 2) (k : Nat) : Vector (Vgpr 32) 2 :=
    #v[v[0].half k, v[1].half k]
  let wordBlock (word k : Nat) : Except RjError (Vgpr 32) :=
    let e := execHalf exec k
    if e == 0 then pure zeroVgpr32
    else packedF32Word op oldCdna flags e mode word (block a k) (block b k) (block c k)
  let w00 ← wordBlock 0 0
  let w01 ← wordBlock 0 1
  let w10 ← wordBlock 1 0
  let w11 ← wordBlock 1 1
  let publish (old : Vgpr 64) (lo hi : Vgpr 32) : Vgpr 64 :=
    Vgpr.ofHalves (packedF32Publish op flushOutput (execHalf exec 0) (old.half 0) lo)
      (packedF32Publish op flushOutput (execHalf exec 1) (old.half 1) hi)
  return #v[publish d[0] w00 w01, publish d[1] w10 w11]

/-! ## Examples -/

/-- BF16 narrowing and the mixed BF16 value: ties to even, NaN payloads, the Compatibility clamp
and directed overflow. -/
theorem packedBf16_examples :
    floatToBf16 0x3f808000 = 0x3f80 ∧ floatToBf16 0x3f818000 = 0x3f82 ∧
    floatToBf16 0x7f800001 = 0x7fc0 ∧
    bf16Narrow 0x3ff0100000000000 .nearestEven = 0x3f80 ∧
    bf16Narrow 0x3ff0100000000001 .nearestEven = 0x3f81 ∧
    bf16Narrow 0x47f0000000000000 .towardZero = 0x7f7f ∧
    mixedBf16Value true .nearestEven false 0x3f800000 0x3f800000 0x3f800000 = 0x4000 ∧
    mixedBf16Value true .nearestEven true 0x3f800000 0x40000000 0x00000000 = 0x3f80 ∧
    mixedBf16Value true .towardNeg false 0x3f800000 0x3f800000 0xbf800000 = 0x8000 := by
  decide +kernel

end RjArith.Amdgpu.Fp
