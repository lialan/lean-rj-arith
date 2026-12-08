-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Fma

/-!
# FP32 binary arithmetic and selection

The kernels of `src/fp/binary.cpp`: FP32 ADD, SUB, SUBREV, MUL and MUL_DX9_ZERO, and the binary
selections MIN_NUM/MAX_NUM, MINIMUM/MAXIMUM and legacy MIN/MAX, for gfx11 (`rdna3`), gfx12,
gfx1250 and the CDNA3/4 legacy selections, Wave32 and Wave64, at CPU level 0.

- `binary` is the `binary<Op, Rdna3>` template: FP-status qualification, DPP routing of A,
  validation, the RDNA3 OMOD gate, then the exact model in exact modes (`binaryExact`, through
  the FP32 FMA entry of `RjArith.Amdgpu.Fp.Fma`; `multiplyDx9Exact`; `subtractExact`) or the
  scalar loop (`looseLane`: host `float` arithmetic, or the selections, which are exact in every
  mode).
- `binaryPolicy` is `binary_policy<Op, Rdna3, Gfx1250>`: gfx1250 qualification, Compatibility
  resolution and the Compatibility FP-status causes (`compatibilityBinaryCauses`), classified
  from the routed sources before the destination is written.
- The status classifiers translate `fp/mul_exceptions.h` (the shared hardware V_MUL_F32
  classifier, whose integer path is `RjArith.Float.roundingCauses`) and
  `fp/compatibility_binary_status.h` (inherited gfx12 ADD/SUB causes with their TwoSum
  overflow test, and the native-nearest RDNA3/gfx1250 MUL classifier), with host `float` and
  `double` operations modelled by `RjArith.Float.Host`.

Kernels return a `BinaryResult`: the destination, the lanes written (for NaN freedom of loose
calls) and the exception causes to OR into the status word.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:1-407 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp
open RjArith.Float

/-- The FP32 binary operations (`rocjitsu::arith::Binary`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.h:13-27 @ e74d2436 -/
inductive BinaryOp where
  | add
  | sub
  | subrev
  | mul
  | mulDx9Zero
  | minNum
  | maxNum
  | minimum
  | maximum
  | minLegacy
  | minLegacyCdna
  | maxLegacyCdna
  | maxLegacy
  deriving DecidableEq, Repr

/-- Operations that compute a result rather than select an operand (`is_arithmetic`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary_impl.h:12-16 @ e74d2436 -/
def BinaryOp.isArithmetic : BinaryOp → Bool
  | .add | .sub | .subrev | .mul | .mulDx9Zero => true
  | _ => false

/-- The NaN rule and direction of a selection (`minmax<Maximum, PropagateNaN>`,
`minmax_legacy<Maximum, FirstNaN>`); `none` for arithmetic.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:241-261 @ e74d2436 -/
def BinaryOp.selection? : BinaryOp → Option (SelectionNaN × Bool)
  | .minNum => some (.number, false)
  | .maxNum => some (.number, true)
  | .minimum => some (.propagate, false)
  | .maximum => some (.propagate, true)
  | .minLegacy => some (.legacy true, false)
  | .maxLegacy => some (.legacy true, true)
  | .minLegacyCdna => some (.legacy false, false)
  | .maxLegacyCdna => some (.legacy false, true)
  | _ => none

/-- A kernel result: the destination VGPR, the lanes the call wrote, and the exception causes
the call ORs into its status word. -/
structure BinaryResult (n : Nat) where
  d : Vgpr n
  written : BitVec n
  causes : BitVec 32

/-- An unchanged destination: nothing written, no causes. -/
def BinaryResult.unchanged {n : Nat} (d : Vgpr n) : BinaryResult n := ⟨d, 0, 0⟩

/-- Wave64 result from two Wave32 halves (low half first); causes are ORed. -/
def BinaryResult.ofHalves (lo hi : BinaryResult 32) : BinaryResult 64 :=
  ⟨Vgpr.ofHalves lo.d hi.d, hi.written ++ lo.written, lo.causes ||| hi.causes⟩

/-- Transform the destination (SDWA output processing). -/
def BinaryResult.mapD {n : Nat} (g : Vgpr n → Vgpr n) (r : BinaryResult n) : BinaryResult n :=
  { r with d := g r.d }

/-! ## Selection -/

/-- Whether FP32 bits are a NaN. -/
def isNaNF32 (x : BitVec 32) : Bool := x &&& 0x7fffffff > 0x7f800000

/-- `minmax<Maximum, PropagateNaN>` on FP32: the NaN rule (`number` or `propagate`), then equal
values (`-0` and `+0` included) select by bits (`a & b` for maximum, `a | b` for minimum), else the
smaller or larger value.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:19-41 @ e74d2436 -/
def minmax (maximum propagateNaN : Bool) (x y : BitVec 32) : BitVec 32 :=
  let an := isNaNF32 x
  let bn := isNaNF32 y
  let ordered :=
    if Host.eq .f32 x y then (if maximum then x &&& y else x ||| y)
    else if (if maximum then Host.gt .f32 x y else Host.lt .f32 x y) then x else y
  if propagateNaN then (if an || bn then (if an then x else y) ||| 0x400000 else ordered)
  else if an then (if bn then x ||| 0x400000 else y)
  else if bn then x
  else ordered

/-- `minmax_legacy<Maximum, FirstNaN>` on FP32: in IEEE mode a signaling NaN wins, A before B,
quieted; two NaNs select A (`firstNaN`) or B unchanged; otherwise `minmax` with the number rule.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:43-63 @ e74d2436 -/
def minmaxLegacy (maximum firstNaN : Bool) (x y : BitVec 32) (ieee : Bool) : BitVec 32 :=
  let an := isNaNF32 x
  let bn := isNaNF32 y
  if ieee && an && x &&& 0x400000 == 0 then x ||| 0x400000
  else if ieee && bn && y &&& 0x400000 == 0 then y ||| 0x400000
  else if an && bn then (if firstNaN then x else y)
  else minmax maximum false x y

/-- A binary selection by NaN rule and direction. -/
def select (nan : SelectionNaN) (maximum : Bool) (x y : BitVec 32) (ieee : Bool) : BitVec 32 :=
  match nan with
  | .number => minmax maximum false x y
  | .propagate => minmax maximum true x y
  | .legacy firstNaN => minmaxLegacy maximum firstNaN x y ieee

/-! ## Status classifiers -/

/-- The shared V_MUL_F32 status classifier (`mul_exceptions_f32`), fitted to gfx1201 captures:
CLAMP suppresses every cause; normal operands whose nearest product lies well inside the normal
range can only be inexact (without OMOD); a NaN operand gives INVALID when signaling and nothing
else; input denormals report only when preserved; 0 × ∞ is INVALID; otherwise the causes of
rounding the exact product in the guest mode (`roundingCauses`, unbounded-exponent tininess),
of which an output modifier keeps only OVERFLOW, raised also when scaling by 2 or 4 overflows.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mul_exceptions.h:20-85 @ e74d2436 -/
def mulExceptionsF32 (a b : BitVec 32) (flags modifiers : BitVec 64) : BitVec 32 :=
  if modifiers &&& aluClamp != 0 then 0
  else
    let a := aluInputBits a modifiers
    let b := aluInputBits b (modifiers >>> 1)
    let ma := a &&& 0x7fffffff
    let mb := b &&& 0x7fffffff
    -- Normal operands: the FP64 product is exact; its nearest FP32 value decides.
    let fast : Option (BitVec 32) :=
      if (ma >>> 23) - 1 < 254 && (mb >>> 23) - 1 < 254 then
        let product := Host.mulF64 (Host.f32ToF64 a) (Host.f32ToF64 b)
        let nearest := Host.f64ToF32 product
        if ((nearest >>> 23) &&& 255) - 2 < 250 then
          some (if modifiers &&& aluOmodMask != 0 || Host.eq .f64 (Host.f32ToF64 nearest) product
            then 0 else exceptionInexact)
        else none
      else none
    match fast with
    | some r => r
    | none =>
      let signaling :=
        (ma > 0x7f800000 && ma &&& 0x400000 == 0) || (mb > 0x7f800000 && mb &&& 0x400000 == 0)
      if ma > 0x7f800000 || mb > 0x7f800000 then (if signaling then exceptionInvalid else 0)
      else
        let flush := flags &&& fpFlushInputDenormals != 0
        let causes : BitVec 32 :=
          if !flush && ((ma != 0 && ma < 0x800000) || (mb != 0 && mb < 0x800000)) then
            exceptionInputDenorm
          else 0
        let ma := if flush && ma < 0x800000 then 0 else ma
        let mb := if flush && mb < 0x800000 then 0 else mb
        if (ma == 0 && mb == 0x7f800000) || (mb == 0 && ma == 0x7f800000) then
          causes ||| exceptionInvalid
        else if ma ≥ 0x7f800000 || mb ≥ 0x7f800000 || ma == 0 || mb == 0 then causes
        else
          -- The signed product decides the direction of guest directed rounding.
          let a := (a &&& 0x80000000) ||| ma
          let b := (b &&& 0x80000000) ||| mb
          let rm := guestRounding flags
          let exact := Exact.mul (Format.f32.finiteValue a) (Format.f32.finiteValue b)
          let opts : RoundOpts :=
            { mode := rm, tininess := .unboundedExponent,
              flushOutput := flags &&& fpFlushOutputDenormals != 0 }
          let result := (round .f32 opts exact).bits
          let status := (roundingCauses .f32 rm exact result).causes
          let omod := omodField modifiers
          let status :=
            if omod ≠ 0 then
              let s := status &&& exceptionOverflow
              if s == 0 && omod ≠ 3 then
                -- Scaling by 2 or 4 adds to the exponent of the unbounded-exponent rounding.
                (roundingCauses .f32 rm (exact.scale omod) 0).causes &&& exceptionOverflow
              else s
            else status
          causes ||| status

/-- Input causes of one unmodified gfx12 source, before input flushing
(`binary_input_causes_f32`): INVALID for a signaling NaN, else INPUT_DENORM for a preserved
subnormal.
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_binary_status.h:20-28 @ e74d2436 -/
def binaryInputCausesF32 (bits : BitVec 32) (flags : BitVec 64) : BitVec 32 :=
  let mag := bits &&& 0x7fffffff
  if mag > 0x7f800000 && mag &&& 0x400000 == 0 then exceptionInvalid
  else if flags &&& fpFlushInputDenormals == 0 && mag != 0 && mag < 0x800000 then
    exceptionInputDenorm
  else 0

/-- Inherited gfx12 ADD/SUB/SUBREV causes, and the input causes of the selections
(`gfx12_binary_causes`): input causes of both sources; for effective subtraction INVALID for
∞ − ∞; for effective addition of finite operands of which one reaches 2^127, OVERFLOW (with
INEXACT unless OMOD) when the sum, made round-to-odd from a host-double TwoSum, crosses the
guest rounding's overflow threshold.
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_binary_status.h:30-71 @ e74d2436 -/
def gfx12BinaryCauses (op : BinaryOp) (flags modifiers : BitVec 64) (a b : BitVec 32) :
    BitVec 32 :=
  let causes := binaryInputCausesF32 a flags ||| binaryInputCausesF32 b flags
  if !(op == .add || op == .sub || op == .subrev) then causes
  else
    let a := aluInputBits a 0 flags
    let b := aluInputBits b 0 flags
    let ma := a &&& 0x7fffffff
    let mb := b &&& 0x7fffffff
    let a := aluInputBits a modifiers
    let b := aluInputBits b (modifiers >>> 1)
    let b := if op == .sub then b ^^^ 0x80000000 else b
    let a := if op == .subrev then a ^^^ 0x80000000 else a
    if (a ^^^ b) &&& 0x80000000 != 0 then
      causes ||| (if ma == 0x7f800000 && mb == 0x7f800000 then exceptionInvalid else 0)
    else if ma ≥ 0x7f800000 || mb ≥ 0x7f800000 || (if ma > mb then ma else mb) < 0x7f000000 then
      causes
    else
      -- The legacy model keeps the addition residual when choosing the side of an overflow
      -- boundary. FP32 operands cannot overflow or underflow FP64.
      let x := Host.f32ToF64 a
      let y := Host.f32ToF64 b
      let sum := Host.addF64 x y
      let part := Host.subF64 sum x
      let residual := Host.addF64 (Host.subF64 x (Host.subF64 sum part)) (Host.subF64 y part)
      let bits :=
        if Host.ne .f64 residual 0 && sum &&& 1 == 0 then
          (if Host.gt .f64 sum 0 == Host.gt .f64 residual 0 then sum + 1 else sum - 1)
        else sum
      let mag := Host.fabs .f64 bits
      let rounding := roundingField flags
      let outward := rounding = (if Host.lt .f64 bits 0 then 2 else 1)
      let overflow :=
        if rounding = 0 then Host.ge .f64 mag 0x47effffff0000000
        else if outward then Host.gt .f64 mag 0x47efffffe0000000
        else Host.ge .f64 mag 0x47f0000000000000
      if overflow then
        causes ||| exceptionOverflow |||
          (if modifiers &&& aluOmodMask != 0 then 0 else exceptionInexact)
      else causes

/-- The inherited native-nearest MUL classifier of RDNA3 and gfx1250
(`compatibility_mul_causes`): INPUT_DENORM for subnormal operands; OVERFLOW when finite operands
give an infinite host product `(x * y) * scale`; unless gfx1250 with OMOD, UNDERFLOW when a
nonzero exact `double` product lands below the FP32 normal range and INEXACT when it differs from
the host `float` product.
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_binary_status.h:73-104 @ e74d2436 -/
def compatibilityMulCauses (a b : BitVec 32) (omod : Nat) (gfx12 : Bool) : BitVec 32 :=
  let ma := a &&& 0x7fffffff
  let mb := b &&& 0x7fffffff
  let scale : BitVec 32 :=
    if omod = 1 then 0x40000000 else if omod = 2 then 0x40800000 else if omod = 3 then 0x3f000000
    else 0x3f800000
  let exact := Host.mulF64 (Host.mulF64 (Host.f32ToF64 a) (Host.f32ToF64 b)) (Host.f32ToF64 scale)
  let result := Host.mulF32 (Host.mulF32 a b) scale
  let mag := result &&& 0x7fffffff
  let causes : BitVec 32 :=
    if (ma != 0 && ma < 0x800000) || (mb != 0 && mb < 0x800000) then exceptionInputDenorm else 0
  let causes :=
    if ma < 0x7f800000 && mb < 0x7f800000 && mag == 0x7f800000 then causes ||| exceptionOverflow
    else causes
  if !(gfx12 && omod ≠ 0) then
    let causes := if Host.ne .f64 exact 0 && mag < 0x800000 then causes ||| exceptionUnderflow
      else causes
    if Host.isFinite .f64 exact && Host.ne .f64 (Host.f32ToF64 result) exact then
      causes ||| exceptionInexact
    else causes
  else causes

/-- Compatibility causes of the participating lanes, read before any destination write
(`compatibility_binary_causes`): RDNA3/gfx1250 MUL `compatibilityMulCauses` on EXEC lanes; gfx12
MUL `mulExceptionsF32` on EXEC lanes, INVALID only where the lane is written; gfx12 ADD/SUB and
selections `gfx12BinaryCauses` on written lanes; nothing otherwise.
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_binary_status.h:106-137 @ e74d2436 -/
def compatibilityBinaryCauses (op : BinaryOp) (rdna3 gfx1250 : Bool) (flags : BitVec 64)
    (exec writeMask : BitVec 32) (modifiers : BitVec 64) (a b : Vgpr 32) : BitVec 32 :=
  (List.finRange 32).foldl (init := 0) fun causes (i : Fin 32) =>
    if !exec.getLsbD i.val then causes
    else if op == .mul && (rdna3 || gfx1250) then
      causes ||| compatibilityMulCauses (aluInputBits a[i] modifiers)
        (aluInputBits b[i] (modifiers >>> 1)) (omodField modifiers) gfx1250
    else if op == .mul then
      let lane := mulExceptionsF32 a[i] b[i] flags modifiers
      causes ||| (if writeMask.getLsbD i.val then lane else lane &&& ~~~exceptionInvalid)
    else if !rdna3 && !gfx1250 && writeMask.getLsbD i.val then
      causes ||| gfx12BinaryCauses op flags modifiers a[i] b[i]
    else causes

/-! ## The `binary` template -/

/-- FP-status reporting is qualified only for gfx1201 default arithmetic, without guest
rounding, flushing, OMOD or CLAMP (`mul_status_supported`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:24-30 @ e74d2436 -/
def mulStatusSupported (rdna3 : Bool) (flags inst : BitVec 64) : Bool :=
  !rdna3 && flags &&& (fpRoundMask ||| fpFlushInputDenormals ||| fpFlushOutputDenormals) == 0 &&
    inst &&& (aluOmodMask ||| aluClamp) == 0

/-- `binary_exact<Multiply, Rdna3>`: ADD is `FMA(A, 1.0, B)` with B's modifiers moved to C; MUL
is `FMA(A, B, Z)` with Z the zero of the modified product's sign, plus the MUL causes of the
active lanes when the semantics report FP status. The FMA runs without FP status.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:32-75 @ e74d2436 -/
def binaryExact (multiply rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  if multiply then
    let negate : BitVec 32 := (if inst &&& aluNegA != 0 then 0x80000000 else 0) ^^^
      (if inst &&& aluNegB != 0 then 0x80000000 else 0)
    let extra : Vgpr 32 := Vector.ofFn fun i =>
      ((if inst &&& aluAbsA != 0 then 0 else a[i]) ^^^ (if inst &&& aluAbsB != 0 then 0 else b[i]) ^^^
        negate) &&& 0x80000000
    let causes : BitVec 32 :=
      if reportsFpStatus flags then
        (List.finRange 32).foldl (init := 0) fun c (i : Fin 32) =>
          if exec.getLsbD i.val then c ||| mulExceptionsF32 a[i] b[i] flags inst else c
      else 0
    let d ← fmaEntry rdna3 (withoutFpStatus flags) exec inst d a b extra
    return ⟨d, exec, if reportsFpStatus flags then causes else 0⟩
  else
    let bModifiers := aluAbsB ||| aluNegB
    let inst := (inst &&& ~~~bModifiers) ||| ((inst &&& bModifiers) <<< 1)
    let d ← fmaEntry rdna3 (withoutFpStatus flags) exec inst d a (Vector.replicate 32 0x3f800000) b
    return ⟨d, exec, 0⟩

/-- `multiply_dx9_exact<Rdna3>`: apply ABS, NEG and input flushing to both sources; a zero
source makes the product `+0 * 1`; then the exact MUL with only OMOD and CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:77-107 @ e74d2436 -/
def multiplyDx9Exact (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  let prep (v : BitVec 32) (k : Nat) : BitVec 32 :=
    let v := if inst &&& (aluAbsA <<< k) != 0 then v &&& 0x7fffffff else v
    let v := if inst &&& (aluNegA <<< k) != 0 then v ^^^ 0x80000000 else v
    if flags &&& fpFlushInputDenormals != 0 && v &&& 0x7f800000 == 0 then v &&& 0x80000000 else v
  let pair (i : Fin 32) : BitVec 32 × BitVec 32 :=
    let x := prep a[i] 0
    let y := prep b[i] 1
    if x &&& 0x7fffffff == 0 || y &&& 0x7fffffff == 0 then (0, 0x3f800000) else (x, y)
  binaryExact true rdna3 flags exec (inst &&& (aluOmodHalf ||| aluClamp)) d
    (Vector.ofFn fun i => (pair i).1) (Vector.ofFn fun i => (pair i).2)

/-- `subtract_exact<Reverse, Rdna3>`: negate B (SUB) or A (SUBREV) through NEG, then the exact
ADD; NaN priority stays A then B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:109-116 @ e74d2436 -/
def subtractExact (reverse rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) :=
  binaryExact false rdna3 flags exec (inst ^^^ if reverse then aluNegA else aluNegB) d a b

/-- One lane of the scalar loop of `binary` (CPU level 0): ABS/NEG and input flushing, the host
`float` operation or the selection, bitwise OMOD with the guest rounding, CLAMP (a NaN is kept
under DX10_CLAMP_OFF), and output flushing of arithmetic results.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:217-274 @ e74d2436 -/
def looseLane (op : BinaryOp) (flags inst : BitVec 64) (a b : BitVec 32) : BitVec 32 :=
  let x := aluInputBits a inst
  let y := aluInputBits b (inst >>> 1)
  let flushIn := flags &&& fpFlushInputDenormals != 0
  let x := if flushIn then flushDenormF32 x else x
  let y := if flushIn then flushDenormF32 y else y
  let value := match op.selection? with
    | some (nan, maximum) => select nan maximum x y (flags &&& fpIeeeMode != 0)
    | none => match op with
      | .add => Host.addF32 x y
      | .sub => Host.subF32 x y
      | .subrev => Host.subF32 y x
      | .mulDx9Zero => if Host.eq .f32 x 0 || Host.eq .f32 y 0 then 0 else Host.mulF32 x y
      | _ => Host.mulF32 x y
  let value := scaleOmodF32Bits value (omodField inst) (roundingField flags)
  let preserveNaN := flags &&& fpDx10ClampOff != 0 && isNaNF32 value
  let value := aluOutput value (inst &&& ~~~(aluOmodHalf ||| if preserveNaN then aluClamp else 0))
  if op.isArithmetic && flags &&& fpFlushOutputDenormals != 0 then flushDenormF32 value else value

/-- The body of `binary` after DPP routing: validation (operand A and B modifiers, OMOD, CLAMP;
guest flushing, IEEE, rounding, and DX10_CLAMP_OFF on RDNA3), selections reject FP-status
semantics, the RDNA3 OMOD gate, an empty EXEC changes nothing, then the exact models in exact
modes, else the scalar loop.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:136-281 @ e74d2436 -/
def binaryBody (op : BinaryOp) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (inst : BitVec 64) (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let known := aluNegA ||| aluNegB ||| aluAbsA ||| aluAbsB ||| aluOmodHalf ||| aluClamp
  let fpFlags := fpFlushInputDenormals ||| fpFlushOutputDenormals ||| fpIeeeMode ||| fpRoundMask |||
    if rdna3 then fpDx10ClampOff else 0
  validate flags (inst &&& ~~~known) fpFlags
  if !op.isArithmetic && semStrict < flags &&& semanticsMask then throw .unsupportedSemantics
  let inst := if rdna3 then rdna3OutputModifiers flags inst else inst
  if exec == 0 then return .unchanged d
  if isExact flags then
    match op with
    | .add => return (← binaryExact false rdna3 flags exec inst d a b)
    | .mul => return (← binaryExact true rdna3 flags exec inst d a b)
    | .mulDx9Zero => return (← multiplyDx9Exact rdna3 flags exec inst d a b)
    | .sub => return (← subtractExact false rdna3 flags exec inst d a b)
    | .subrev => return (← subtractExact true rdna3 flags exec inst d a b)
    | _ => pure ()
  return ⟨Vgpr.mapExec exec d fun i => looseLane op flags inst a[i] b[i], exec, 0⟩

/-- `binary<Op, Rdna3>` on one Wave32: reject FP-status semantics outside the qualified MUL
domain, route A through DPP (`execute_dpp` reruns `binary` on the routed source with the routed
EXEC), then `binaryBody`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:118-135 @ e74d2436 -/
def binary (op : BinaryOp) (rdna3 : Bool) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let statusCheck (inst : BitVec 64) : Except RjError Unit :=
    if reportsFpStatus flags && !mulStatusSupported rdna3 flags inst then
      throw .unsupportedFpStatus
    else pure ()
  statusCheck inst
  Dpp.dispatch exec inst a fun inst exec a => do
    statusCheck inst
    binaryBody op rdna3 flags exec inst d a b

/-- `binary_wave64<Op, Rdna3>`: validate the whole controls with EXEC 0, keep D for an empty
EXEC, then run the low and the high half with their own DPP16 rows (`Dpp.wave64Halves`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:283-307 @ e74d2436 -/
def binaryWave64 (op : BinaryOp) (rdna3 : Bool) (flags exec inst : BitVec 64) (d a b : Vgpr 64) :
    Except RjError (BinaryResult 64) :=
  Dpp.wave64Halves exec inst (.unchanged d)
    (fun h inst exec => binary op rdna3 flags exec inst (d.half h) (a.half h) (b.half h))
    BinaryResult.ofHalves

/-! ## `binary_policy` -/

/-- `binary_policy<Op, Rdna3, Gfx1250>` after its RDNA3 MUL SDWA wrapper (`binaryPolicy`):
gfx1250 rejects strict and FP-status semantics; Compatibility (MUL only on gfx1250) resolves to
strict; only MUL reports FP status; outside Compatibility, or with an empty EXEC, it is
`binary`; in Compatibility the controls are validated first, A is routed (DPP16 filters the
written lanes), the causes of the participating lanes are classified from the routed sources,
and `binary` runs on the routed source with the written lanes as EXEC.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:327-375 @ e74d2436 -/
def binaryPolicyCore (op : BinaryOp) (rdna3 gfx1250 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b : Vgpr 32) (allowed : BitVec 32) :
    Except RjError (BinaryResult 32) := do
  if gfx1250 then
    if flags &&& semanticsMask == semStrict then throw .unsupportedSemantics
    if reportsFpStatus flags then throw .unsupportedFpStatus
  let compatibility := (!gfx1250 || op == .mul) && flags &&& semanticsMask == semCompatibility
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if op != .mul && reportsFpStatus flags then throw .unsupportedFpStatus
  if !compatibility || exec == 0 then return (← binary op rdna3 flags exec mode d a b)
  let _ ← binary op rdna3 flags 0 mode d a b
  let (source, writeMask) :=
    if mode >>> 32 != 0 then
      if mode &&& dpp8 != 0 then (Dpp.dpp8Source exec mode a, exec &&& allowed)
      else
        let (s, m) := Dpp.dpp16Source exec mode a
        (s, exec &&& allowed &&& m)
    else (a, exec &&& allowed)
  let modifiers := if rdna3 then rdna3OutputModifiers flags (mode &&& 0xffffffff)
    else mode &&& 0xffffffff
  let causes := compatibilityBinaryCauses op rdna3 gfx1250 flags exec writeMask modifiers source b
  let r ← binary op rdna3 flags writeMask (mode &&& 0xffffffff) d source b
  return { r with causes := r.causes ||| causes }

/-- `binary_policy<Op, Rdna3, Gfx1250>` on one Wave32: RDNA3 MUL defers SDWA output processing
(`withSdwaOutput`, F32 guest-mode scaling on `exec & allowed`), then `binaryPolicyCore`.
`allowed` is the VM's publication mask (all lanes for the public entries).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:309-326 @ e74d2436 -/
def binaryPolicy (op : BinaryOp) (rdna3 gfx1250 : Bool) (flags : BitVec 64) (exec : BitVec 32)
    (mode : BitVec 64) (d a b : Vgpr 32) (allowed : BitVec 32 := BitVec.allOnes 32) :
    Except RjError (BinaryResult 32) :=
  if rdna3 && op == .mul && mode &&& aluSdwa != 0 then
    withSdwaOutput .f32Mode flags (exec &&& allowed) mode
      (fun core => binaryPolicyCore op rdna3 gfx1250 flags exec core d a b allowed) BinaryResult.mapD
  else binaryPolicyCore op rdna3 gfx1250 flags exec mode d a b allowed

/-- `binary_policy_wave64<Op, Rdna3, Gfx1250>`: validate with EXEC 0, keep D for an empty EXEC,
run both halves (their own DPP16 rows and publication masks) accumulating causes, and report
the causes in Compatibility (MUL only on gfx1250) or with FP-status semantics.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:377-406 @ e74d2436 -/
def binaryPolicyWave64 (op : BinaryOp) (rdna3 gfx1250 : Bool) (flags exec mode : BitVec 64)
    (d a b : Vgpr 64) (allowed : BitVec 64 := BitVec.allOnes 64) :
    Except RjError (BinaryResult 64) := do
  let r ← Dpp.wave64Halves exec mode (.unchanged d)
    (fun h mode exec => binaryPolicy op rdna3 gfx1250 flags exec mode (d.half h) (a.half h)
      (b.half h) (execHalf allowed h))
    BinaryResult.ofHalves
  let compatibility := (!gfx1250 || op == .mul) && flags &&& semanticsMask == semCompatibility
  return { r with causes := if compatibility || reportsFpStatus flags then r.causes else 0 }

/-! ## Entry prologues -/

/-- The prologue of the FP32 binary entries outside `binary_policy`: resolve Compatibility to
strict, reject reserved semantics, then reject FP-status reporting.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:413-422 @ e74d2436 -/
def strictPrologue (flags : BitVec 64) : Except RjError (BitVec 64) := do
  let flags := resolveCompatibility flags semStrict
  validateSemantics flags
  if reportsFpStatus flags then throw .unsupportedFpStatus
  return flags

/-- A Wave32 entry outside `binary_policy`: `strictPrologue`, then `binary`, behind
`withSdwaOutput` (F32 guest-mode scaling) when `sdwa` (the unsuffixed gfx11 ADD/SUB/SUBREV,
legacy MIN/MAX and the gfx942 legacy MIN/MAX).
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:413-427 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:560-572 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:929-941 @ e74d2436 -/
def binaryEntry (op : BinaryOp) (rdna3 sdwa : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vgpr 32) : Except RjError (BinaryResult 32) := do
  let flags ← strictPrologue flags
  if sdwa then
    withSdwaOutput .f32Mode flags exec inst (fun core => binary op rdna3 flags exec core d a b)
      BinaryResult.mapD
  else binary op rdna3 flags exec inst d a b

/-- A Wave64 entry outside `binary_policy`: `strictPrologue`, then `binaryWave64`, behind
`withSdwaOutput` when `sdwa`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:634-649 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:784-796 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:944-957 @ e74d2436 -/
def binaryEntryWave64 (op : BinaryOp) (rdna3 sdwa : Bool) (flags inst exec : BitVec 64)
    (d a b : Vgpr 64) : Except RjError (BinaryResult 64) := do
  let flags ← strictPrologue flags
  if sdwa then
    withSdwaOutput .f32Mode flags exec inst (fun core => binaryWave64 op rdna3 flags exec core d a b)
      BinaryResult.mapD
  else binaryWave64 op rdna3 flags exec inst d a b

/-! ## Examples -/

/-- Selections: number rule, propagation, legacy two-NaN choice and IEEE signaling priority,
signed zeros. -/
theorem select_examples :
    minmax false false 0x7fc00001 0x3f800000 = 0x3f800000 ∧
    minmax false false 0x7f800001 0x7fc00002 = 0x7fc00001 ∧
    minmax true true 0x3f800000 0x7f800003 = 0x7fc00003 ∧
    minmax true false 0x80000000 0x00000000 = 0x00000000 ∧
    minmax false false 0x80000000 0x00000000 = 0x80000000 ∧
    minmax false false 0xbf800000 0x3f800000 = 0xbf800000 ∧
    minmaxLegacy false true 0x7fc00001 0x7fc00002 false = 0x7fc00001 ∧
    minmaxLegacy false false 0x7fc00001 0x7fc00002 false = 0x7fc00002 ∧
    minmaxLegacy false true 0x3f800000 0x7f800002 true = 0x7fc00002 ∧
    minmaxLegacy false true 0x3f800000 0x7f800002 false = 0x3f800000 := by
  decide +kernel

/-- MUL classifier: inexact products, overflow with and without OMOD, input denormals,
signaling NaNs, CLAMP. -/
theorem mulExceptionsF32_examples :
    mulExceptionsF32 0x3f800001 0x3f800001 0 0 = exceptionInexact ∧
    mulExceptionsF32 0x3f800000 0x40000000 0 0 = 0 ∧
    mulExceptionsF32 0x7f000000 0x40000000 0 0 = exceptionOverflow ||| exceptionInexact ∧
    mulExceptionsF32 0x7e800000 0x40000000 0 aluOmod4 = exceptionOverflow ∧
    mulExceptionsF32 0x00000001 0x3f000000 0 0 =
      exceptionInputDenorm ||| exceptionUnderflow ||| exceptionInexact ∧
    mulExceptionsF32 0x00000001 0x3f000000 fpFlushInputDenormals 0 = 0 ∧
    mulExceptionsF32 0x7f800001 0x3f800000 0 0 = exceptionInvalid ∧
    mulExceptionsF32 0x00000000 0x7f800000 0 0 = exceptionInvalid ∧
    mulExceptionsF32 0x7f000000 0x40000000 0 aluClamp = 0 := by
  decide +kernel

/-- gfx12 ADD causes: overflow at the nearest-even threshold, toward zero only past 2^128;
∞ − ∞ is INVALID; preserved subnormals are INPUT_DENORM. -/
theorem gfx12BinaryCauses_examples :
    gfx12BinaryCauses .add 0 0 0x7f7fffff 0x73000000 = exceptionOverflow ||| exceptionInexact ∧
    gfx12BinaryCauses .add 0 0 0x7f7fffff 0x72ffffff = 0 ∧
    gfx12BinaryCauses .add fpRoundZero 0 0x7f7fffff 0x73000000 = 0 ∧
    gfx12BinaryCauses .sub 0 0 0x7f800000 0x7f800000 = exceptionInvalid ∧
    gfx12BinaryCauses .add 0 0 0x00000001 0x3f800000 = exceptionInputDenorm ∧
    gfx12BinaryCauses .minNum 0 0 0x7f800001 0x3f800000 = exceptionInvalid := by
  decide +kernel

end RjArith.Amdgpu.Fp
