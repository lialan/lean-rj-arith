-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags
import RjArith.Float.Host

/-!
# Encodings and results shared by the low-precision conversions

The FP32/FP16/BF16 and FP8/BF8/FP6/FP4 encoding conversions of `common/float_encoding.h` that the
low-precision conversion kernels (`RjArith.Amdgpu.Conversion.Lowp.Fp8`, `.Scaled`,
`.WideScaled`) use, in specification form on the Float layer:

- widening is exact: a finite source value is decoded (`Format.decode`) and rounded to the wider
  format (`round`, which is exact there, `widenFinite`); infinities and NaNs get upstream's
  encodings (`toF32`: `fp8_to_float`, the FP4/FP6 tables and the E5M3 path; `f16ToF32`:
  `f16_to_float`, whose NaN keeps its payload unquieted);
- narrowing to FP16 is `round .f16` to nearest even with upstream's overflow choice
  (`floatToF16Bits`: `float_to_f16`, NaN payload truncated and kept nonzero, unquieted); narrowing
  to BF16 is upstream's integer code, translated bit for bit (`floatToBf16`: `float_to_bf16`
  rounds the bit pattern to nearest even and quiets NaNs keeping sign and top payload bits).

The FP8/BF8/FP6/FP4 *narrowing* procedures are bit-level translations in `RjArith.Float.Narrow`.
This module also holds the result type of the conversion kernels (`Out`: destination VGPRs and
the lanes written, for NaN freedom) and the EXEC-masked write of per-lane results (`writeExec`).
The helpers and the kernels live under `RjArith.Amdgpu.Conversion.Lowp`, not in the parent
namespace of the basic conversions: Lean resolves a name of an enclosing namespace before one of
an opened namespace, so a parent definition of the same name would capture these.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:18-125 @ e74d2436
-/
namespace RjArith.Amdgpu.Conversion.Lowp
open RjArith RjArith.Float

/-- `RJ_ARITH_CVT_BYTE_3`: the byte-select field (bits 16..17) of single-byte conversions
(`RJ_ARITH_CVT_BYTE_0..3`).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_conversion.h:673-676 @ e74d2436 -/
def cvtByte3 : BitVec 64 := 0x30000

/-- The selected byte, `(mode >> 16) & 3`.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:50 @ e74d2436 -/
def cvtByte (mode : BitVec 64) : Nat := ((mode >>> 16) &&& 3).toNat

/-- The unsigned E5M3 scale format of the gfx1250 FP8 conversions under CLAMP: 5 exponent and 3
fraction bits, bias 15, subnormals, `0xff` the only NaN, no infinity.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:71-78 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_narrow_impl.h:25-36 @ e74d2436 -/
def e5m3 : Format :=
  { signed := false, expBits := 5, manBits := 3, bias := 15, specials := .nanAllOnes }

/-- Decode the low `f.width` bits of `x` in format `f` (the `code & mask` / `uint8_t(code)` of the
upstream decoders). -/
def decodeAt (f : Format) {w : Nat} (x : BitVec w) : Value :=
  f.decode (BitVec.ofNat f.width x.toNat)

/-- Exact widening of a finite value: every value of the narrow formats is an FP32 (or FP16 for
the 8-bit sources) value, so rounding does not change it. -/
def widenFinite (dst : Format) (x : Exact) : BitVec dst.width := (round dst {} x).bits

/-- A narrow encoding (the low `f.width` bits of `x`) widened to FP32: finite values exactly,
infinities as infinities, every NaN as the quiet NaN of its sign (`sign | 0x7fc00000`). This is
`fp8_to_float<Bf8, Fnuz>` for the OCP and FNUZ FP8/BF8 formats (FNUZ `0x80` gives `0xffc00000`),
the FP4 E2M1 and FP6/BF6 decoders of the scaled conversions (finite formats) and the E5M3 path of
`Fp8WidenPolicy::E5M3`.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:88-125 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/conversion/wide_scaled_widen.cpp:21-36 @ e74d2436 -/
def toF32 (f : Format) {w : Nat} (x : BitVec w) : BitVec 32 :=
  match decodeAt f x with
  | .nan neg _ _ => Format.f32.nanBits neg
  | .inf neg => Format.f32.infBits neg
  | .finite v => widenFinite .f32 v

/-- `f16_to_float`: FP16 bits widened to FP32; finite values exactly, a NaN keeps its sign and
payload (shifted into place) without being quieted.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:21-41 @ e74d2436 -/
def f16ToF32 (h : BitVec 16) : BitVec 32 :=
  match Format.f16.decode h with
  | .nan neg _ payload => Format.f32.encode neg (0x7f800000 + payload * 2 ^ 13)
  | .inf neg => Format.f32.infBits neg
  | .finite v => widenFinite .f32 v

/-- `float_to_f16(value, saturate)`: FP32 bits to FP16 rounded to nearest even with gradual
underflow; finite overflow gives infinity, or the largest finite value when `saturate`
(FP16_OVFL); infinities stay infinite; a NaN keeps its sign and the top 10 payload bits, forced
nonzero, without being quieted.
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:43-77 @ e74d2436 -/
def floatToF16Bits (x : BitVec 32) (saturate : Bool) : BitVec 16 :=
  match Format.f32.decode x with
  | .nan neg _ payload =>
    let p := payload / 2 ^ 13
    Format.f16.encode neg (0x7c00 + if p == 0 then 1 else p)
  | .inf neg => Format.f16.infBits neg
  | .finite v => (round .f16 { overflow := if saturate then .saturate else .ieee } v).bits

/-- `float_to_bf16`, integer code on the FP32 bits: a NaN keeps its top half with the quiet bit
(`0x40`) set; anything else adds `0x7fff` plus the lowest kept bit and keeps the top half, which
rounds to nearest even (a carry out of the largest finite values gives the infinity).
Upstream: emulation/rocjitsu/lib/arith/src/common/float_encoding.h:79-86 @ e74d2436 -/
def floatToBf16 (x : BitVec 32) : BitVec 16 :=
  if x &&& 0x7fffffff > 0x7f800000 then ((x >>> 16) ||| 0x40).setWidth 16
  else ((x + 0x7fff + ((x >>> 16) &&& 1)) >>> 16).setWidth 16

/-! ## Results and EXEC -/

/-- The result of a conversion kernel: the `r` destination VGPRs and the lanes written (for NaN
freedom of loose-model calls, docs/SPEC.md §3). -/
structure Out (n r : Nat) where
  d : Vector (Vgpr n) r
  written : BitVec n

/-- An unchanged destination: nothing written. -/
def Out.unchanged {n r : Nat} (d : Vector (Vgpr n) r) : Out n r := ⟨d, 0⟩

/-- A Wave64 result from its two Wave32 halves (low half first). -/
def Out.ofHalves {r : Nat} (lo hi : Out 32 r) : Out 64 r :=
  ⟨Vector.ofFn fun k => Vgpr.ofHalves lo.d[k] hi.d[k], hi.written ++ lo.written⟩

/-- Lanes `32h .. 32h + 31` of every VGPR of a Wave64 operand. -/
def halves {r : Nat} (v : Vector (Vgpr 64) r) (h : Nat) : Vector (Vgpr 32) r :=
  v.map (·.half h)

/-- Register `k` of a multi-VGPR operand at a lane, zero past the last register (total, for the
format-dependent register counts of the wide conversions). -/
def regLane {n r : Nat} (v : Vector (Vgpr n) r) (k : Nat) (lane : Fin n) : BitVec 32 :=
  if h : k < r then v[k][lane] else 0

/-- Write per-lane results under EXEC: register `k` of an active lane is `(f lane)[k]`, inactive
lanes keep `old` (upstream stages every result before storing, so outputs may alias inputs). The
per-lane results are computed once per lane and then distributed over the registers.
Upstream: emulation/rocjitsu/lib/arith/src/conversion/fp8_conversion.cpp:111-117 @ e74d2436 -/
def writeExec {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r)
    (f : Fin n → Vector (BitVec 32) r) : Vector (Vgpr n) r :=
  let lanes : Vector (Vector (BitVec 32) r) n :=
    Vector.ofFn fun i => if exec.getLsbD i.val then f i else Vector.ofFn fun k => old[k][i]
  Vector.ofFn fun k => Vector.ofFn fun i => lanes[i][k]

/-- Active lanes of `writeExec` hold the per-lane result. -/
theorem writeExec_active {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r)
    (f : Fin n → Vector (BitVec 32) r) (k : Fin r) (i : Fin n) (h : exec.getLsbD i.val = true) :
    (writeExec exec old f)[k][i] = (f i)[k] := by
  simp [writeExec, h]

/-- Inactive lanes of `writeExec` keep the old destination. -/
theorem writeExec_inactive {n r : Nat} (exec : BitVec n) (old : Vector (Vgpr n) r)
    (f : Fin n → Vector (BitVec 32) r) (k : Fin r) (i : Fin n) (h : exec.getLsbD i.val = false) :
    (writeExec exec old f)[k][i] = old[k][i] := by
  have h' : exec[i.val]'i.isLt = false := by rw [← BitVec.getLsbD_eq_getElem]; exact h
  simp [writeExec, h']

/-! ## Examples -/

/-- FP8/BF8 widening (OCP E4M3 448 and NaN, BF8 infinity and NaN, FNUZ NaN and largest value,
E5M3 smallest subnormal and NaN), FP4/FP6 decoding (6.0, −0), `f16_to_float` keeps a signaling
NaN, `float_to_f16` ties to even, saturates and keeps the NaN payload nonzero, `float_to_bf16`
ties to even (subnormals included), overflows to infinity, keeps infinities and quiets NaNs of
either sign. -/
theorem encoding_examples :
    toF32 .fp8E4M3 (0x7e : BitVec 8) = 0x43e00000 ∧ toF32 .fp8E4M3 (0xff : BitVec 8) = 0xffc00000 ∧
    toF32 .bf8E5M2 (0x7c : BitVec 8) = 0x7f800000 ∧ toF32 .bf8E5M2 (0x7d : BitVec 8) = 0x7fc00000 ∧
    toF32 .fp8E4M3Fnuz (0x80 : BitVec 8) = 0xffc00000 ∧
    toF32 .fp8E4M3Fnuz (0x7f : BitVec 8) = 0x43700000 ∧
    toF32 e5m3 (0x01 : BitVec 8) = 0x37000000 ∧ toF32 e5m3 (0xff : BitVec 8) = 0x7fc00000 ∧
    toF32 .fp4E2M1 (0x7 : BitVec 4) = 0x40c00000 ∧ toF32 .fp6E2M3 (0x20 : BitVec 6) = 0x80000000 ∧
    f16ToF32 0x7c01 = 0x7f802000 ∧ f16ToF32 0x0001 = 0x33800000 ∧
    floatToF16Bits 0x3f801000 false = 0x3c00 ∧ floatToF16Bits 0x3f803000 false = 0x3c02 ∧
    floatToF16Bits 0x47800000 false = 0x7c00 ∧ floatToF16Bits 0x47800000 true = 0x7bff ∧
    floatToF16Bits 0x7f800000 true = 0x7c00 ∧ floatToF16Bits 0xff800001 false = 0xfc01 ∧
    floatToF16Bits 0x33000000 false = 0x0000 ∧ floatToF16Bits 0x33000001 false = 0x0001 ∧
    floatToBf16 0x3f808000 = 0x3f80 ∧ floatToBf16 0x3f818000 = 0x3f82 ∧
    floatToBf16 0x7f800001 = 0x7fc0 ∧ floatToBf16 0xff812345 = 0xffc1 ∧
    floatToBf16 0x7f7fffff = 0x7f80 ∧ floatToBf16 0xff800000 = 0xff80 ∧
    floatToBf16 0x00018000 = 0x0002 ∧ floatToBf16 0x80008000 = 0x8000 := by
  decide +kernel

end RjArith.Amdgpu.Conversion.Lowp
