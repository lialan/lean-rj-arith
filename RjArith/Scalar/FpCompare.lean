-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Compare.Float
import RjArith.Scalar.FpCommon

/-!
# Scalar comparisons (`src/scalar/scalar_compare.cpp`)

The SCC-producing comparisons of the SALU: integer compares (`S_CMP_*_{I32,U32,U64}`,
`S_CMPK_*`), bit tests (`S_BITCMP{0,1}_B{32,64}`), and the FP16/FP32 compares
(`S_CMP_*_F{16,32}`, unsuffixed and `_gfx1250`). SCC is the 32-bit word 0 or 1 that upstream
stores; errors return before any output is written.

All forms accept the guest flush controls in `flags` (`validate(flags, mode,
FLUSH_INPUT_DENORMALS | FLUSH_OUTPUT_DENORMALS)`) and no `instruction_flags` bit. Integer and
bit tests resolve Compatibility to strict and run the same model in every mode. The unsuffixed
FP compares resolve Compatibility to strict-with-FP-status: input flushing applies, FP32 orders
through host `float` comparison (`Host.lt`/`Host.eq`), FP16 through an integer key, and mode 3
ORs `float_compare_exceptions` (computed on the raw words, before flushing) into the status
word. The gfx1250 forms resolve Compatibility to loose, reject strict modes, and ignore input
flushing in Compatibility.

The predicate logic, the status classifier, input flushing and the FP16 order key are the
vector FP compare helpers (`RjArith.floatCompareResult`, `Amdgpu.Compare.floatCompareExceptions`,
`Amdgpu.Compare.flushInput`, `Amdgpu.Compare.orderKey`), applied to one-bit masks and to the
operand word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:17-122 @ e74d2436
-/
namespace RjArith.Scalar.FpCompare
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar.FpCommon

/-- The `flags` controls every comparison accepts: input and output flushing. -/
def compareFpFlags : BitVec 64 := fpFlushInputDenormals ||| fpFlushOutputDenormals

/-- The compare width of an FP16 or FP32 scalar operand. -/
def width (half : Bool) : Int.Width := if half then .b16 else .b32

/-- `float_compare_exceptions<Bits>(a, b, flush)` (`signaling = false`) of two scalar words
(`Amdgpu.Compare.floatCompareExceptions`; bits above the format are ignored).
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:15-36 @ e74d2436 -/
def compareExceptions (half : Bool) (a b : BitVec 32) (flush : Bool) : BitVec 32 :=
  Amdgpu.Compare.floatCompareExceptions (width half) (a.setWidth 64) (b.setWidth 64) flush

/-- `integer<Signed, Predicate, T>` after validation: signed operands flip their sign bits, then
the predicate of `a < b` and `a == b` (unsigned) is SCC.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:28-40 @ e74d2436 -/
def integerScc {w : Nat} (signed : Bool) (p : ComparePredicate) (a b : BitVec w) : BitVec 32 :=
  let flip : BitVec w := if signed then BitVec.ofNat w (2 ^ (w - 1)) else 0
  let a := a ^^^ flip
  let b := b ^^^ flip
  (integerCompareResult p (BitVec.ofBool (a < b)) (BitVec.ofBool (a == b))).setWidth 32

/-- `bit<BitValue, T>` after validation: SCC is whether bit `b mod width` of `a` equals
`bitValue`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:42-50 @ e74d2436 -/
def bitScc {w : Nat} (bitValue : Bool) (a : BitVec w) (b : BitVec 32) : BitVec 32 :=
  scc (((a >>> (b &&& BitVec.ofNat 32 (w - 1)).toNat) &&& 1 == 1) == bitValue)

/-- The integer and bit-test entries (`S_CMP_*_{I32,U32,U64}`, `S_BITCMP*`, and through them
`S_CMPK_*`): resolve Compatibility to strict, reject reserved modes, then any high
`instruction_flags` word, then `validate` with the flush controls; every mode runs the same
model (`body`).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:19-23 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:124-136 @ e74d2436 -/
def integerEntry (flags inst : BitVec 64) (body : BitVec 32) : Except RjError (BitVec 32) := do
  Scalar.prologue flags inst compareFpFlags
  return body

/-- `floating<Bits, Predicate>(flags, mode, scc, a, b, excp_flag_user)` with the guest controls
`g` of `flags` decoded by the caller: validate; in mode 3
OR `floatCompareExceptions` of the raw words into the status; cut FP16 operands to 16 bits and
apply input flushing (`Amdgpu.Compare.flushInput`); ordered when neither is a NaN; FP32
compares as host `float`, FP16 by the integer key `x ^ ((-(x >> 15) & 0x7fff) | 0x8000)` after
mapping both zeros to `+0` (`Amdgpu.Compare.orderKey`); SCC is `floatCompareResult` at one-bit
masks. Returns SCC and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:52-100 @ e74d2436 -/
def floatingG (half : Bool) (p : ComparePredicate) (flags : BitVec 64) (g : GuestFp)
    (inst : BitVec 64) (a b status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) := do
  validate flags inst compareFpFlags
  let status := if reportsFpStatus flags then status ||| compareExceptions half a b g.flushIn
    else status
  let w := width half
  let x := Amdgpu.Compare.flushInput w g.flushIn ((fpWord half a).setWidth 64)
  let y := Amdgpu.Compare.flushInput w g.flushIn ((fpWord half b).setWidth 64)
  let ordered := x &&& Amdgpu.Compare.magnitude w ≤ Amdgpu.Compare.infinity w &&
    y &&& Amdgpu.Compare.magnitude w ≤ Amdgpu.Compare.infinity w
  let (less, equal) :=
    if half then
      let kx := Amdgpu.Compare.orderKey w x
      let ky := Amdgpu.Compare.orderKey w y
      (decide (kx < ky), kx == ky)
    else
      let (x, y) := (x.setWidth 32, y.setWidth 32)
      (Host.lt .f32 x y, Host.eq .f32 x y)
  let result := RjArith.floatCompareResult p (BitVec.ofBool less) (BitVec.ofBool equal)
    (BitVec.ofBool ordered)
  return (result.setWidth 32, status)

/-- `floatingG` with the guest controls decoded from `flags`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:52-100 @ e74d2436 -/
def floating (half : Bool) (p : ComparePredicate) (flags inst : BitVec 64)
    (a b status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) :=
  floatingG half p flags (GuestFp.ofFlags flags) inst a b status

/-- The unsuffixed FP compare entries (`rj_arith_s_cmp_<p>_f{16,32}`): resolve Compatibility to
strict-with-FP-status, reject reserved modes and a high `instruction_flags` word, then
`floating`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:386-398 @ e74d2436 -/
def floatingEntry (half : Bool) (p : ComparePredicate) (flags inst : BitVec 64)
    (a b status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrictWithFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  floating half p flags inst a b status

/-- `floating_gfx1250<Bits, Predicate>`: resolve Compatibility to loose, `validate` (the whole
64-bit `instruction_flags`), reject strict modes, drop input flushing in Compatibility (in `g`,
not `flags`), then `floatingG` without modifiers (no status: the resolved mode is at most 1).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:102-120 @ e74d2436 -/
def floatingGfx1250 (half : Bool) (p : ComparePredicate) (flags inst : BitVec 64)
    (a b status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags inst compareFpFlags
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let g := GuestFp.ofFlags flags
  let g := if compatibility then { g with flushIn := false } else g
  floatingG half p flags g 0 a b status

/-! ## Examples -/

theorem floating_examples :
    (floating true .less 0x30000 0 0x8000 0x0000 0).toOption = some (0, 0) ∧
    (floating true .less 0x30000 0 0xbc00 0x0001 0).toOption = some (1, exceptionInputDenorm) ∧
    (floating true .equal 0x130000 0 0x8001 0x0000 0).toOption = some (1, 0) ∧
    (floating false .unordered 0x30000 0 0x7f800001 0 0).toOption = some (1, exceptionInvalid) ∧
    (floating false .greater 0 0 0xbf800000 0xff800000 0).toOption = some (1, 0) ∧
    (floating true .lessEqual 0 0 0xfc00 0x7c00 0).toOption = some (1, 0) := by
  decide +kernel

end RjArith.Scalar.FpCompare
