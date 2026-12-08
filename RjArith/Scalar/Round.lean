-- SPDX-License-Identifier: MIT
import RjArith.Scalar.FpCommon

/-!
# Scalar integral rounding (`src/scalar/scalar_round.cpp`)

`S_CEIL`, `S_FLOOR`, `S_TRUNC` and `S_RNDNE` on FP16 and FP32 scalar words: the integer model
`round_integral_bits` (exact in every mode, independent of host FP state), with three entry
policies:

- unsuffixed: Compatibility resolves to strict-with-FP-status; mode 3 ORs the input
  classification (INVALID for a signaling NaN, else INPUT_DENORM for a preserved subnormal)
  into `excp_flag_user`;
- gfx1250: Compatibility resolves to loose without input flushing, strict modes are rejected,
  no status;
- gfx1150: mode 3 is UNSUPPORTED_FP_STATUS, Compatibility resolves to strict and ORs
  `scalar_input_causes` into `fp_status`; IEEE mode is accepted and, when clear, NaNs pass
  through unquieted.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_round.cpp:18-95 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/common/round_integral.h:15-64 @ e74d2436
-/
namespace RjArith.Scalar.Round
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Scalar

/-- The integral rounding direction (`IntegralRound`).
Upstream: emulation/rocjitsu/lib/arith/src/common/round_integral.h:15 @ e74d2436 -/
inductive Op where
  | ceil
  | floor
  | trunc
  | nearest
  deriving DecidableEq, Repr

/-- `round_integral_bits<Op, Half>(a, flush)`: round FP16 (low half of the word) or FP32 bits to
an integral value. Input flushing keeps the sign of a zero-exponent input; NaNs are quieted,
infinities and values of magnitude at least `2^fraction` returned unchanged; magnitudes below 1
give `±0` or `±1` (ceil of a positive, floor of a negative nonzero, nearest above one half);
otherwise the fraction bits below the unit are dropped and the unit added per direction (nearest
breaks ties to even). The sign is always kept (`-0.5` rounds to `-0`).
Upstream: emulation/rocjitsu/lib/arith/src/common/round_integral.h:17-64 @ e74d2436 -/
def roundIntegralBits (op : Op) (half : Bool) (a : BitVec 32) (flushInput : Bool) : BitVec 32 :=
  let fraction : Nat := if half then 10 else 23
  let bias : Nat := if half then 15 else 127
  let a := fpWord half a
  let a := if flushInput then Scalar.flushInput half a else a
  let magnitude := a &&& fpMag half
  let sign := a &&& fpSign half
  let exponent := (magnitude >>> fraction).toNat
  if magnitude ≥ fpInf half then
    a ||| (if magnitude > fpInf half then fpQuiet half else 0)
  else if bias + fraction ≤ exponent then a
  else if exponent < bias then
    let up := match op with
      | .ceil => sign == 0 && magnitude != 0
      | .floor => sign != 0 && magnitude != 0
      | .trunc => false
      | .nearest => magnitude > BitVec.ofNat 32 ((bias - 1) * 2 ^ fraction)
    sign ||| (if up then BitVec.ofNat 32 (bias * 2 ^ fraction) else 0)
  else
    let unit : BitVec 32 := BitVec.ofNat 32 (2 ^ (bias + fraction - exponent))
    let tail := magnitude &&& (unit - 1)
    let rounded := magnitude &&& ~~~(unit - 1)
    let up := match op with
      | .ceil => sign == 0 && tail != 0
      | .floor => sign != 0 && tail != 0
      | .trunc => false
      | .nearest => tail > unit >>> 1 || (tail == unit >>> 1 && rounded &&& unit != 0)
    sign ||| (rounded + if up then unit else 0)

/-- `run<Op, Half>(flags, mode, d, a, excp_flag_user)`: validate (the flush controls are the
only accepted `flags` controls, no `instruction_flags` bit); in mode 3 OR INVALID for a
signaling NaN or else INPUT_DENORM for a nonzero subnormal kept by the guest into the status;
`roundIntegralBits` with the guest's input flushing. Returns `d` and the status word.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_round.cpp:22-47 @ e74d2436 -/
def run (op : Op) (half : Bool) (flags inst : BitVec 64) (a status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  let g := GuestFp.ofFlags flags
  let a := fpWord half a
  let status :=
    if reportsFpStatus flags then
      let magnitude := a &&& fpMag half
      if magnitude > fpInf half && magnitude &&& fpQuiet half == 0 then status ||| exceptionInvalid
      else if !g.flushIn && magnitude != 0 && magnitude &&& fpInf half == 0 then
        status ||| exceptionInputDenorm
      else status
    else status
  return (roundIntegralBits op half a g.flushIn, status)

/-- The unsuffixed entries (`rj_arith_s_{ceil,floor,trunc,rndne}_f{16,32}`): resolve
Compatibility to strict-with-FP-status, reject reserved modes and a high `instruction_flags`
word, then `run`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_round.cpp:97-111 @ e74d2436 -/
def entry (op : Op) (half : Bool) (flags inst : BitVec 64) (a status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let flags ← resolveAndValidate flags semStrictWithFpStatus
  if inst >>> 32 != 0 then throw .invalidFlags
  run op half flags inst a status

/-- `run_gfx1250<Op, Half>`: resolve Compatibility to loose, validate the whole 64-bit
`instruction_flags`, reject strict modes, drop input flushing in Compatibility, then `run`
without modifiers (the status is never written: the resolved mode is at most 1).
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_round.cpp:49-66 @ e74d2436 -/
def entryGfx1250 (op : Op) (half : Bool) (flags inst : BitVec 64) (a status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semLoose
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals)
  if semStrict ≤ flags &&& semanticsMask then throw .unsupportedSemantics
  let flags := if compatibility then flags &&& ~~~fpFlushInputDenormals else flags
  run op half flags 0 a status

/-- `prepare_gfx1150_scalar`: mode 3 is UNSUPPORTED_FP_STATUS; Compatibility resolves to strict;
reserved modes are INVALID_FLAGS. Returns the resolved flags.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/gfx1150_policy.h:12-19 @ e74d2436 -/
def prepareGfx1150 (flags : BitVec 64) : Except RjError (BitVec 64) := do
  if flags &&& semanticsMask == semStrictWithFpStatus then throw .unsupportedFpStatus
  resolveAndValidate flags semStrict

/-- `run_gfx1150<Op, Half>`: `prepareGfx1150`, validate (flush controls and IEEE mode, the whole
64-bit `instruction_flags`); a NaN outside IEEE mode is returned unchanged, otherwise
`roundIntegralBits`; Compatibility ORs `scalar_input_causes` of the input into `fp_status`.
Upstream: emulation/rocjitsu/lib/arith/src/scalar/scalar_round.cpp:68-93 @ e74d2436 -/
def entryGfx1150 (op : Op) (half : Bool) (flags inst : BitVec 64) (a status : BitVec 32) :
    Except RjError (BitVec 32 × BitVec 32) := do
  let compatibility := flags &&& semanticsMask == semCompatibility
  let flags ← prepareGfx1150 flags
  validate flags inst (fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode)
  let g := GuestFp.ofFlags flags
  let a := fpWord half a
  let d := if isNaNBits half a && !g.ieee then a else roundIntegralBits op half a g.flushIn
  let status := if compatibility then status ||| scalarInputCauses half a g else status
  return (d, status)

/-! ## Examples -/

theorem roundIntegralBits_examples :
    roundIntegralBits .ceil false 0x3f000000 false = 0x3f800000 ∧
    roundIntegralBits .floor false 0xbf000000 false = 0xbf800000 ∧
    roundIntegralBits .trunc false 0xbfc00000 false = 0xbf800000 ∧
    roundIntegralBits .nearest false 0x3fc00000 false = 0x40000000 ∧
    roundIntegralBits .nearest false 0x40200000 false = 0x40000000 ∧
    roundIntegralBits .nearest false 0xbf000000 false = 0x80000000 ∧
    roundIntegralBits .ceil false 0x00000001 false = 0x3f800000 ∧
    roundIntegralBits .ceil false 0x00000001 true = 0 ∧
    roundIntegralBits .floor false 0x7f800001 false = 0x7fc00001 ∧
    roundIntegralBits .ceil true 0x3c01 false = 0x4000 ∧
    roundIntegralBits .nearest true 0x3800 false = 0 ∧
    roundIntegralBits .floor true 0xfc01 false = 0xfe01 := by
  decide +kernel

end RjArith.Scalar.Round
