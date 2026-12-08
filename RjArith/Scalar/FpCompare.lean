-- SPDX-License-Identifier: MIT
import RjArith.Int.Compare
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

`floatCompareResult` and `floatCompareExceptions` translate the shared vector-compare helpers
of `compare/float_compare_impl.h` for this unit (the vector FP compare unit may reuse them).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:17-122 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:15-59 @ e74d2436
-/
namespace RjArith.Scalar.FpCompare
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar

/-- The `flags` controls every comparison accepts: input and output flushing. -/
def compareFpFlags : BitVec 64 := fpFlushInputDenormals ||| fpFlushOutputDenormals

/-- The ordered predicate that an unordered predicate (codes 8..15) complements
(`CompareTrue - Predicate`); ordered predicates map to themselves.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:43 @ e74d2436 -/
def basePredicate : ComparePredicate → ComparePredicate
  | .unordered => .ordered
  | .notGreaterEqual => .greaterEqual
  | .notLessGreater => .notEqual
  | .notGreater => .greater
  | .notLessEqual => .lessEqual
  | .notEqualUnordered => .equal
  | .notLess => .less
  | .alwaysTrue => .alwaysFalse
  | p => p

/-- `float_compare_result<Predicate>(less, equal, ordered)` at bit 0: predicates 8..15
complement their ordered counterpart, so NaNs satisfy them; ORDERED is `ordered`; the others
are `integer_compare_result` restricted to ordered operands.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:38-59 @ e74d2436 -/
def floatCompareResult (p : ComparePredicate) (less equal ordered : Bool) : Bool :=
  let base := basePredicate p
  let holds := if base == .ordered then ordered
    else (integerCompareResult base (BitVec.ofBool less) (BitVec.ofBool equal)) == 1 && ordered
  if 8 ≤ p.code then !holds else holds

/-- `float_compare_exceptions<Bits>(a, b, flush)` (`signaling = false`): with a NaN or infinite
operand, INVALID when either is a signaling NaN, else nothing; otherwise INPUT_DENORM for a
nonzero subnormal operand unless `flush`. Bits above the format are ignored.
Upstream: emulation/rocjitsu/lib/arith/src/compare/float_compare_impl.h:15-36 @ e74d2436 -/
def floatCompareExceptions (half : Bool) (a b : BitVec 32) (flush : Bool) : BitVec 32 :=
  let a := a &&& fpMag half
  let b := b &&& fpMag half
  let inf := fpInf half
  let signaling (x : BitVec 32) := x > inf && x &&& fpQuiet half == 0
  if a ≥ inf || b ≥ inf then (if signaling a || signaling b then exceptionInvalid else 0)
  else if !flush && ((a != 0 && a &&& inf == 0) || (b != 0 && b &&& inf == 0)) then
    exceptionInputDenorm
  else 0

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

/-- `floating<Bits, Predicate>(flags, mode, scc, a, b, excp_flag_user)`: validate; in mode 3
OR `floatCompareExceptions` of the raw words into the status; cut FP16 operands to 16 bits and
apply input flushing; ordered when neither is a NaN; FP32 compares as host `float`, FP16 by the
integer key `x ^ ((-(x >> 15) & 0x7fff) | 0x8000)` after mapping both zeros to `+0`. Returns
SCC and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:52-100 @ e74d2436 -/
def floating (half : Bool) (p : ComparePredicate) (flags inst : BitVec 64) (a b status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  validate flags inst compareFpFlags
  let g := GuestFp.ofFlags flags
  let status := if reportsFpStatus flags then status ||| floatCompareExceptions half a b g.flushIn
    else status
  let a := fpWord half a
  let b := fpWord half b
  let a := if g.flushIn then flushInput half a else a
  let b := if g.flushIn then flushInput half b else b
  let ordered := a &&& fpMag half ≤ fpInf half && b &&& fpMag half ≤ fpInf half
  let (less, equal) :=
    if half then
      let key (x : BitVec 32) : BitVec 32 :=
        let x := if x &&& 0x7fff == 0 then 0 else x
        x ^^^ ((if x >>> 15 != 0 then 0x7fff else 0) ||| 0x8000)
      (decide (key a < key b), key a == key b)
    else (Host.lt .f32 a b, Host.eq .f32 a b)
  return (scc (floatCompareResult p less equal ordered), status)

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
64-bit `instruction_flags`), reject strict modes, drop input flushing in Compatibility, then
`floating` without modifiers (no status: the resolved mode is at most 1).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_compare.cpp:102-120 @ e74d2436 -/
def floatingGfx1250 (half : Bool) (p : ComparePredicate) (flags inst : BitVec 64)
    (a b status : BitVec 32) : Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags inst compareFpFlags
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let flags := if compatibility then flags &&& ~~~fpFlushInputDenormals else flags
  floating half p flags 0 a b status

/-! ## Examples -/

theorem floatCompareResult_examples :
    floatCompareResult .less true false true = true ∧
    floatCompareResult .less false false false = false ∧
    floatCompareResult .notGreaterEqual false false false = true ∧
    floatCompareResult .notEqualUnordered false true true = false ∧
    floatCompareResult .notEqual false false false = false ∧
    floatCompareResult .ordered false false true = true ∧
    floatCompareResult .unordered false false false = true := by
  decide

theorem floating_examples :
    (floating true .less 0x30000 0 0x8000 0x0000 0).toOption = some (0, 0) ∧
    (floating true .less 0x30000 0 0xbc00 0x0001 0).toOption = some (1, exceptionInputDenorm) ∧
    (floating true .equal 0x130000 0 0x8001 0x0000 0).toOption = some (1, 0) ∧
    (floating false .unordered 0x30000 0 0x7f800001 0 0).toOption = some (1, exceptionInvalid) ∧
    (floating false .greater 0 0 0xbf800000 0xff800000 0).toOption = some (1, 0) ∧
    (floating true .lessEqual 0 0 0xfc00 0x7c00 0).toOption = some (1, 0) := by
  decide +kernel

end RjArith.Scalar.FpCompare
