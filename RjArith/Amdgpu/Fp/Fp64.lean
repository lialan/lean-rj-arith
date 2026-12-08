-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary
import RjArith.Amdgpu.Fp.Fp64Trans

/-!
# FP64 arithmetic, rounding and selection

The kernels of `src/fp/fp64.cpp` at CPU level 0: FP64 ADD, MUL, FMA and FMAC (also with a
64-bit literal), TRUNC/CEIL/RNDNE/FLOOR, FRACT, FREXP_MANT, SQRT/RCP/RSQ and the legacy,
number-preferring and NaN-propagating MIN/MAX selections, for gfx908, gfx10, gfx11, gfx12,
gfx942/gfx950 and gfx1250, Wave32 and Wave64. An FP64 lane is a low/high VGPR pair.

- `fp64` is the `fp64<Op, Rdna3, Cdna, AcceptExact, NativeMath, LegacyRound, LegacyNative>`
  template (`Cfg` holds the flags): validation, then in exact modes the TRANS-unit model of
  RCP/RSQ/SQRT (`exactTrans`, `RjArith.Amdgpu.Fp.Fp64Trans`), else the scalar loop (`lane`).
- In `lane`, finite ADD/MUL/FMA in a directed rounding mode take upstream's 128-bit integer FMA
  (`fma_finite_f64`), which is one correct rounding of the exact `a * b + c` (`fmaFinite`:
  `RjArith.Float.Exact.fma` and `RjArith.Float.round`); everything else that upstream computes
  with host `double` arithmetic (`x + y`, `x * y`, `fma`, `sqrt`, `1.0 / x`, `x - floor(x)`,
  the native-math OMOD multiply and the CLAMP comparisons) goes through `RjArith.Float.Host`
  (correctly rounded, x86 SSE NaN rule); `trunc`, `ceil`, `floor` and `frexp` are exact
  (`roundIntegral`, `frexpMant`).
- `fp64Wave64`, `cdnaUnary`, `gfx908Unary`, `fmacGfx942`, `fmacGfx1250`, `literalFma`,
  `fmaGfx10` and `gfx950Trans` are the other templates and the entry points that are not a
  plain prologue plus `fp64`; `entry` and `entryWave64` are that prologue.

Format-generic primitives defined here because the Float layer has none yet (shared-primitive
candidates, flagged in the unit report): `roundIntegral` (C `trunc`/`ceil`/`floor`),
`frexpMant` (the mantissa of C `frexp`), `minmaxBits` and `minmaxLegacyBits` (`minmax_impl.h`
on any IEEE format).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1-2409 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:1-171 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:1-180 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.F64
open RjArith RjArith.Float

/-! ## Format-generic primitives -/

/-- C `trunc` (`towardZero`), `ceil` (`towardPos`) and `floor` (`towardNeg`) on IEEE bits: the
integral value in that direction, exact; zeros (also a result that rounds to zero) keep the
source sign, infinities are unchanged and NaNs are quieted. -/
def roundIntegral (f : Format) (mode : RoundingMode) (x : BitVec f.width) : BitVec f.width :=
  if f.isNaN x then f.quiet x
  else if f.isInf x || f.isZero x then x
  else
    let v := f.finiteValue x
    let (m, _) := roundMag mode v.neg v.sig v.exp 0
    if m = 0 then f.zeroBits v.neg else (round f {} ⟨v.neg, m, 0⟩).bits

/-- The mantissa of C `frexp` on a finite nonzero IEEE value: the value of the same sign and
significand with magnitude in [0.5, 1), exact (subnormals are normalized). -/
def frexpMant (f : Format) (x : BitVec f.width) : BitVec f.width :=
  let v := f.finiteValue x
  (round f {} ⟨v.neg, v.sig, -(bitLen v.sig : Int)⟩).bits

/-- `minmax<Maximum, PropagateNaN>` on IEEE bits of format `f` (`-0` below `+0`): the
number-preferring rule returns the number beside one NaN and the quieted A for two NaNs; the
propagating rule returns the first NaN quieted; equal values select by bits (`a & b` for
maximum, `a | b` for minimum); otherwise the host comparison.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:19-41 @ e74d2436 -/
def minmaxBits (f : Format) (maximum propagateNaN : Bool) (x y : BitVec f.width) :
    BitVec f.width :=
  let an := f.isNaN x
  let bn := f.isNaN y
  let ordered :=
    if Host.eq f x y then (if maximum then x &&& y else x ||| y)
    else if (if maximum then Host.gt f x y else Host.lt f x y) then x else y
  if propagateNaN then (if an || bn then f.quiet (if an then x else y) else ordered)
  else if an then (if bn then f.quiet x else y)
  else if bn then x
  else ordered

/-- `minmax_legacy<Maximum, FirstNaN>` on IEEE bits of format `f`: in IEEE mode a signaling NaN
wins, A before B, quieted; two NaNs select A (`firstNaN`) or B unchanged; otherwise the
number-preferring `minmaxBits`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax_impl.h:43-63 @ e74d2436 -/
def minmaxLegacyBits (f : Format) (maximum firstNaN : Bool) (x y : BitVec f.width) (ieee : Bool) :
    BitVec f.width :=
  let an := f.isNaN x
  let bn := f.isNaN y
  if ieee && an && f.isSignaling x then f.quiet x
  else if ieee && bn && f.isSignaling y then f.quiet y
  else if an && bn then (if firstNaN then x else y)
  else minmaxBits f maximum false x y

/-! ## Encodings -/

/-- The sign bit. -/
def signBit : BitVec 64 := 0x8000000000000000
/-- Everything but the sign bit. -/
def magMask : BitVec 64 := 0x7fffffffffffffff
/-- `+∞`, also the exponent field mask. -/
def infinity : BitVec 64 := 0x7ff0000000000000
/-- The quiet bit of a NaN. -/
def quietBit : BitVec 64 := 0x0008000000000000
/-- The smallest normal magnitude. -/
def minNormal : BitVec 64 := 0x0010000000000000
/-- The fraction field. -/
def fractionMask : BitVec 64 := 0x000fffffffffffff
/-- `1.0`. -/
def one : BitVec 64 := 0x3ff0000000000000
/-- The architectural default NaN. -/
def defaultNaN : BitVec 64 := 0xfff8000000000000

/-- Whether FP64 bits are a NaN. -/
def isNaN (x : BitVec 64) : Bool := x &&& magMask > infinity

/-- Whether the exponent field is not all ones (a finite value). -/
def isFinite (x : BitVec 64) : Bool := x &&& infinity != infinity

/-! ## `fp64_round.h` -/

/-- `A * B + C` of finite FP64 encodings with one rounding in `mode` (`fma_finite_f64`): upstream
sums the 106-bit product and the addend in 128 bits with sticky bits standing for the discarded
low-order bits (`fma_sum_f64`) and rounds once (`fma_round_ieee`), which is the correct rounding
of the exact sum; an exact zero sum of opposite signs is `-0` only toward −∞.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:64-153 @ e74d2436 -/
def fmaFinite (a b c : BitVec 64) (mode : RoundingMode) : BitVec 64 :=
  (round .f64 { mode } (Exact.fma mode (Format.f64.finiteValue a) (Format.f64.finiteValue b)
    (Format.f64.finiteValue c))).bits

/-- Whether finite `A * B + C` is tiny after rounding (`fma_tiny_f64`): an exact zero, or the
sum rounded to 53 bits in `mode` with an unbounded exponent range lies below the smallest
normal (upstream scales by 2^64 to round in the normal range).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:155-167 @ e74d2436 -/
def fmaTiny (a b c : BitVec 64) (mode : RoundingMode) : Bool :=
  let sum := Exact.fma mode (Format.f64.finiteValue a) (Format.f64.finiteValue b)
    (Format.f64.finiteValue c)
  sum.sig == 0 || (sum.roundPrec mode 53).1.cmpAbs Format.f64.minNormal == .lt

/-- A rounded `A * B + C` equal to the smallest normal becomes the zero of its sign when the sum
is tiny after rounding (`fma_flush_tiny_f64`); other results are unchanged.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_round.h:169-178 @ e74d2436 -/
def fmaFlushTiny (result a b c : BitVec 64) (mode : RoundingMode) : BitVec 64 :=
  if result &&& magMask == minNormal && fmaTiny a b c mode then result &&& signBit else result

/-! ## `fp64_impl.h` -/

/-- The FP64 operations (`rocjitsu::arith::Fp64`). -/
inductive Op where
  | add
  | mul
  | fma
  | minLegacyCdna
  | maxLegacyCdna
  | minLegacy
  | maxLegacy
  | minNum
  | maxNum
  | minimum
  | maximum
  | trunc
  | ceil
  | rndne
  | floor
  | fract
  | frexpMant
  | sqrt
  | rcp
  | rsq
  deriving DecidableEq, Repr

/-- The selections, which keep a selected subnormal (`is_selection`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:14-19 @ e74d2436 -/
def Op.isSelection : Op → Bool
  | .minLegacyCdna | .maxLegacyCdna | .minLegacy | .maxLegacy | .minNum | .maxNum | .minimum
  | .maximum => true
  | _ => false

/-- The number of sources (`fp64_sources`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:21-40 @ e74d2436 -/
def Op.sources : Op → Nat
  | .add | .mul | .minLegacyCdna | .maxLegacyCdna | .minLegacy | .maxLegacy | .minNum | .maxNum
  | .minimum | .maximum => 2
  | .fma => 3
  | _ => 1

/-- A subnormal becomes the zero of its sign (`fp64_flush_denorm`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:42-48 @ e74d2436 -/
def flushDenorm (x : BitVec 64) : BitVec 64 :=
  if x &&& magMask < minNormal then x &&& signBit else x

/-- ADD/MUL (`fma := false`) and FMA NaN priority (`fp64_nan_priority<Fma>`): the first NaN
source in operand order, quieted when `quietSnan`; FMA's `0 × ∞` before the addend's NaN gives
the default NaN, as does any other NaN result.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:50-79 @ e74d2436 -/
def nanPriority (fma : Bool) (value x y z : BitVec 64) (quietSnan : Bool) : BitVec 64 :=
  let quiet := if quietSnan then quietBit else 0
  let xm := x &&& magMask
  let ym := y &&& magMask
  if xm > infinity then x ||| quiet
  else if ym > infinity then y ||| quiet
  else if fma && ((xm == 0 && ym == infinity) || (xm == infinity && ym == 0)) then defaultNaN
  else if fma && z &&& magMask > infinity then z ||| quiet
  else if value &&& magMask > infinity then defaultNaN
  else value

/-- Round to an integral value, ties to even, keeping signed zero and quieting NaNs
(`fp64_rndne`): magnitudes below 1 give 0 or 1.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:81-102 @ e74d2436 -/
def rndne (x : BitVec 64) : BitVec 64 :=
  let mag := x &&& magMask
  let sign := x &&& signBit
  if mag ≥ infinity then x ||| (if mag > infinity then quietBit else 0)
  else
    let exponent := (mag >>> 52).toNat
    if exponent ≥ 1075 then x
    else if exponent < 1023 then sign ||| (if mag > 0x3fe0000000000000 then one else 0)
    else
      let unit : BitVec 64 := 1 <<< (1075 - exponent)
      let fraction := mag &&& (unit - 1)
      let rounded := mag &&& ~~~(unit - 1)
      let up := fraction > unit >>> 1 || (fraction == unit >>> 1 && rounded &&& unit != 0)
      sign ||| (if up then rounded + unit else rounded)

/-- One source with operand A's ABS then NEG positions of `mode` (`fp64_input`; callers shift
B's and C's modifiers down).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:104-114 @ e74d2436 -/
def input (bits mode : BitVec 64) : BitVec 64 :=
  let bits := if mode &&& aluAbsA != 0 then bits &&& magMask else bits
  if mode &&& aluNegA != 0 then bits ^^^ signBit else bits

/-- The host CLAMP of the FP64 outputs, `!(v > 0) ? 0 : v > 1 ? 1 : v` (NaNs and zeros of
either sign give `+0`). -/
def hostClamp (value : BitVec 64) : BitVec 64 :=
  if !Host.gt .f64 value 0 then 0 else if Host.gt .f64 value one then one else value

/-- The OMOD factor of field `omod`: 1, 2, 4 or 0.5. -/
def omodScale (omod : Nat) : BitVec 64 :=
  match omod with
  | 1 => 0x4000000000000000
  | 2 => 0x4010000000000000
  | 3 => 0x3fe0000000000000
  | _ => one

/-- The legacy CDNA native-math output stage (`fp64_native_math_output`): OMOD multiplies in the
host's nearest mode and makes a zero or subnormal product `+0`; then the host CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:116-131 @ e74d2436 -/
def nativeMathOutput (value mode : BitVec 64) : BitVec 64 :=
  let omod := omodField mode
  let value :=
    if omod ≠ 0 then
      let v : BitVec 64 := Host.mul .f64 value (omodScale omod)
      if v &&& infinity == 0 then 0 else v
    else value
  if mode &&& aluClamp != 0 then hostClamp value else value

/-- FP64 OMOD and CLAMP (`fp64_output`): exponent steps, with a zero or subnormal giving `+0`, a
result scaled below the normal range a signed zero and one scaled past it the guest overflow;
CDNA FMA (`cdnaFma`) instead rounds the scaling of a small magnitude in the guest mode
(`fma_finite_f64`) and makes every zero or subnormal OMOD result `+0`; then the host CLAMP.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64_impl.h:133-169 @ e74d2436 -/
def output (value inst : BitVec 64) (mode : RoundingMode) (cdnaFma : Bool) : BitVec 64 :=
  let mag := value &&& magMask
  let sign := value &&& signBit
  let omod := omodField inst
  let raw :=
    if cdnaFma && omod ≠ 0 && mag < (if omod = 3 then 0x0020000000000000 else minNormal) then
      fmaFinite value (omodScale omod) sign mode
    else if omod ≠ 0 && mag < infinity then
      let field := (mag >>> 52).toNat
      if field = 0 then 0
      else
        let exponent : Int := (field : Int) + (if omod = 3 then -1 else (omod : Int))
        if exponent ≤ 0 then sign
        else if exponent ≥ 2047 then
          sign ||| (if mode.overflowsToInf (sign != 0) then infinity else 0x7fefffffffffffff)
        else sign ||| (BitVec.ofNat 64 exponent.toNat <<< 52) ||| (value &&& fractionMask)
    else value
  let raw := if cdnaFma && omod ≠ 0 && raw &&& infinity == 0 then 0 else raw
  if inst &&& aluClamp != 0 then hostClamp raw else raw

/-! ## `fp64` -/

/-- The template flags of `fp64` (all `false` by default):

- `rdna3`: gfx11 rules (DX10_CLAMP_OFF accepted, OMOD only with output flushing outside IEEE
  mode, signaling NaNs kept outside IEEE mode);
- `cdna`: CDNA rules (no tiny-product flush, FMA OMOD rounding, `-0` canonicalization);
- `acceptExact`: strict semantics accepted for arithmetic;
- `nativeMath`: the inherited CDNA host-double RCP/RSQ/SQRT core instead of the TRANS model;
- `legacyRound`: older integral rounding (always quieting NaNs);
- `legacyNative`: older native math (no input or output flushing). -/
structure Cfg where
  rdna3 : Bool := false
  cdna : Bool := false
  acceptExact : Bool := false
  nativeMath : Bool := false
  legacyRound : Bool := false
  legacyNative : Bool := false
  deriving DecidableEq, Repr

/-- FRACT in the scalar loop: `x - floor(x)` (in a directed mode, finite `x` takes
`fma_finite_f64(x, 1.0, -floor(x))`), the default NaN for an infinity, `+0` for a zero result,
capped below 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:282-301 @ e74d2436 -/
def fract (x : BitVec 64) (mode : RoundingMode) : BitVec 64 :=
  let fl : BitVec 64 := roundIntegral .f64 .towardNeg x
  let value := if mode != .nearestEven && isFinite x then fmaFinite x one (fl ^^^ signBit) mode
    else Host.sub .f64 x fl
  let value := if x &&& magMask == infinity then defaultNaN else value
  let value := if Host.eq .f64 value 0 then 0 else value
  if Host.gt .f64 value 0x3fefffffffffffff then 0x3fefffffffffffff else value

/-- The scalar loop of `fp64<...>` for one lane: source modifiers and input flushing, the
operation, the tiny-product flush (non-CDNA MUL/FMA with output flushing or OMOD), the NaN
results of integral rounding, FRACT and native math, then output modifiers and output flushing
(selections keep a selected subnormal). `g` is the guest policy after the template's flag
clearing; `inst` holds the effective OMOD.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:176-356 @ e74d2436 -/
def lane (op : Op) (cfg : Cfg) (g : GuestFp) (quietSnan : Bool) (inst : BitVec 64)
    (a b c : BitVec 64) : BitVec 64 :=
  let x := input a inst
  let y := if op.sources ≥ 2 then input b (inst >>> 1) else 0
  let z := if op.sources = 3 then input c (inst >>> 2) else 0
  let x := if g.flushIn then flushDenorm x else x
  let y := if g.flushIn then flushDenorm y else y
  let z := if g.flushIn then flushDenorm z else z
  let mode := g.rounding
  let directed := mode != .nearestEven
  let quiet := if quietSnan then quietBit else 0
  let value : BitVec 64 :=
    match op with
    | .add =>
      nanPriority false
        (if directed && isFinite x && isFinite y then fmaFinite x one y mode
         else Host.add .f64 x y) x y 0 quietSnan
    | .mul =>
      nanPriority false
        (if directed && isFinite x && isFinite y then fmaFinite x y ((x ^^^ y) &&& signBit) mode
         else Host.mul .f64 x y) x y 0 quietSnan
    | .fma =>
      nanPriority true
        (if directed && isFinite x && isFinite y && isFinite z then fmaFinite x y z mode
         else Host.fma .f64 x y z) x y z quietSnan
    | .minLegacyCdna => minmaxLegacyBits .f64 false false x y g.ieee
    | .maxLegacyCdna => minmaxLegacyBits .f64 true false x y g.ieee
    | .minLegacy => minmaxLegacyBits .f64 false true x y g.ieee
    | .maxLegacy => minmaxLegacyBits .f64 true true x y g.ieee
    | .minNum => minmaxBits .f64 false false x y
    | .maxNum => minmaxBits .f64 true false x y
    | .minimum => minmaxBits .f64 false true x y
    | .maximum => minmaxBits .f64 true true x y
    | .frexpMant =>
      let mag := x &&& magMask
      let x := if mag > infinity && quietSnan then x ||| quietBit else x
      if mag == 0 || mag ≥ infinity then x else frexpMant .f64 x
    | .trunc => roundIntegral .f64 .towardZero x
    | .ceil => roundIntegral .f64 .towardPos x
    | .rndne => rndne x
    | .floor => roundIntegral .f64 .towardNeg x
    | .sqrt => Host.sqrt .f64 x
    | .rcp => Host.div .f64 one x
    | .rsq => Host.div .f64 one (Host.sqrt .f64 x)
    | .fract => fract x mode
  let value :=
    if !cfg.cdna && (op == .mul || op == .fma) && (g.flushOut || inst &&& aluOmodMask != 0) then
      fmaFlushTiny value x y z mode
    else value
  let integral := op == .trunc || op == .ceil || op == .floor || op == .rndne || op == .fract
  let value := if integral && isNaN x then x ||| quiet else value
  let value :=
    if cfg.nativeMath then
      let value :=
        if (op == .sqrt || op == .rsq) && Host.lt .f64 x 0 then 0x7ff8000000000000 else value
      if isNaN x then x ||| quiet else value
    else value
  let preserveNaN := g.dx10ClampOff && isNaN value
  if op.isSelection then selectionOutput .f64 value inst g
  else
    let outputMode := if preserveNaN then inst &&& ~~~aluClamp else inst
    let value :=
      if cfg.nativeMath then nativeMathOutput value outputMode
      else
        let value := if cfg.cdna && op == .fma && g.flushOut then flushDenorm value else value
        output value outputMode mode (cfg.cdna && op == .fma)
    if g.flushOut then flushDenorm value else value

/-- Lane `i` of an FP64 operand (low word in VGPR 0). -/
def laneF64 (v : Vector (Vgpr 32) 2) (i : Fin 32) : BitVec 64 := v[1][i] ++ v[0][i]

/-- Write FP64 lane results under EXEC; inactive lanes keep `d` (both words of every lane are
staged before any write upstream). -/
def writeF64 (exec : BitVec 32) (d : Vector (Vgpr 32) 2) (r : Vector (BitVec 64) 32) :
    Vector (Vgpr 32) 2 :=
  #v[Vgpr.mapExec exec d[0] fun i => r[i].extractLsb' 0 32,
    Vgpr.mapExec exec d[1] fun i => r[i].extractLsb' 32 32]

/-- An unused source (upstream passes null pointers and reads `0.0`). -/
def noSource : Vector (Vgpr 32) 2 := Vector.replicate 2 (Vector.replicate 32 0)

/-- Exact RCP/RSQ/SQRT through the TRANS-unit model (`fp64_exact<Op>`): validation (A's ABS/NEG,
OMOD and CLAMP; DX10_CLAMP_OFF only on RDNA3), no FP status, then `Fp64Trans.exactValue` on every
active lane; gfx11 applies its OMOD gate and keeps signaling NaNs outside IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:23-73 @ e74d2436 -/
def exactTrans (op : Fp64Trans.Op) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (rdna3 : Bool) (d a : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  let known := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp
  validate flags (inst &&& ~~~known) (fpRoundMask ||| fpIeeeMode ||| fpFlushInputDenormals |||
    fpFlushOutputDenormals ||| if rdna3 then fpDx10ClampOff else 0)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if exec == 0 then return d
  let g := GuestFp.ofFlags flags
  let inst := if rdna3 then rdna3OutputModifiers g inst else inst
  let quietSnan := !rdna3 || g.ieee
  let r : Vector (BitVec 64) 32 := Vector.ofFn fun i =>
    Fp64Trans.exactValue op g.flushIn g.flushOut g.dx10ClampOff inst (laneF64 a i) quietSnan
  return writeF64 exec d r

/-- The TRANS-model operation of RCP, RSQ and SQRT. -/
def Op.trans? : Op → Option Fp64Trans.Op
  | .rcp => some .rcp
  | .rsq => some .rsq
  | .sqrt => some .sqrt
  | _ => none

/-- `fp64<Op, ...>` on one Wave32 (`instruction_flags` is a `uint32_t`): outside native math,
exact RCP/RSQ/SQRT take `exactTrans`; otherwise validate (each source's ABS/NEG, OMOD, CLAMP; the
guest FP controls, DX10_CLAMP_OFF only on RDNA3), reject FP status, reject strict arithmetic
unless `acceptExact`, apply the RDNA3 OMOD gate, clear the controls the template ignores
(legacy native math: input and output flushing; native math other than RCP: output flushing;
RCP: rounding), keep D for an empty EXEC and run `lane` on every active lane.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:75-366 @ e74d2436 -/
def fp64 (op : Op) (cfg : Cfg) (flags : BitVec 64) (exec : BitVec 32) (inst : BitVec 64)
    (d a b c : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  let inst := inst &&& 0xffffffff
  if let some t := op.trans? then
    if !cfg.nativeMath && isExact flags then return (← exactTrans t flags exec inst cfg.rdna3 d a)
  let known := aluAbsA ||| aluNegA ||| aluOmodMask ||| aluClamp |||
    (if op.sources ≥ 2 then aluAbsB ||| aluNegB else 0) |||
    (if op.sources = 3 then aluAbsC ||| aluNegC else 0)
  validate flags (inst &&& ~~~known) (fpFlushInputDenormals ||| fpFlushOutputDenormals |||
    fpIeeeMode ||| fpRoundMask ||| if cfg.rdna3 then fpDx10ClampOff else 0)
  if reportsFpStatus flags then throw .unsupportedFpStatus
  if !cfg.acceptExact && !op.isSelection && flags &&& semanticsMask == semStrict then
    throw .unsupportedSemantics
  let g := GuestFp.ofFlags flags
  let inst := if cfg.rdna3 then rdna3OutputModifiers g inst else inst
  let quietSnan := cfg.legacyRound || cfg.cdna || !cfg.rdna3 || g.ieee
  let g := if cfg.legacyNative then { g with flushIn := false, flushOut := false } else g
  let g := if cfg.nativeMath && op != .rcp then { g with flushOut := false } else g
  let g := if op == .rcp then { g with rounding := .nearestEven } else g
  if exec == 0 then return d
  let r : Vector (BitVec 64) 32 := Vector.ofFn fun i =>
    lane op cfg g quietSnan inst (laneF64 a i) (laneF64 b i) (laneF64 c i)
  return writeF64 exec d r

/-- Lanes `32h .. 32h + 31` of a Wave64 FP64 operand. -/
def halfF64 (v : Vector (Vgpr 64) 2) (h : Nat) : Vector (Vgpr 32) 2 := v.map (·.half h)

/-- A Wave64 FP64 operand from its Wave32 halves. -/
def ofHalvesF64 (lo hi : Vector (Vgpr 32) 2) : Vector (Vgpr 64) 2 :=
  #v[Vgpr.ofHalves lo[0] hi[0], Vgpr.ofHalves lo[1] hi[1]]

/-- `fp64_wave64<Op, ...>`: validate with EXEC 0, keep D for an empty EXEC, then the low and the
high half.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:368-402 @ e74d2436 -/
def fp64Wave64 (op : Op) (cfg : Cfg) (flags exec inst : BitVec 64)
    (d a b c : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) := do
  let run (h : Nat) (exec : BitVec 32) :=
    fp64 op cfg flags exec inst (halfF64 d h) (halfF64 a h) (halfF64 b h) (halfF64 c h)
  let _ ← run 0 0
  if exec == 0 then return d
  let lo ← run 0 (execHalf exec 0)
  let hi ← run 1 (execHalf exec 1)
  return ofHalvesF64 lo hi

/-! ## Entry points -/

/-- The prologue of the plain entry points: resolve Compatibility to `target`, reject reserved
semantics, reject instruction flags above bit 31.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:426-438 @ e74d2436 -/
def prologue (target flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  let flags ← resolveAndValidate flags target
  if inst >>> 32 != 0 then throw .invalidFlags
  return flags

/-- A plain Wave32 entry point: `prologue target`, then `fp64 op cfg` (unused sources are
`noSource`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:426-438 @ e74d2436 -/
def entry (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) := do
  fp64 op cfg (← prologue target flags inst) exec inst d a b c

/-- A plain Wave64 entry point: `prologue target`, then `fp64Wave64 op cfg`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:747-759 @ e74d2436 -/
def entryWave64 (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst exec : BitVec 64)
    (d a b c : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) := do
  fp64Wave64 op cfg (← prologue target flags inst) exec inst d a b c

/-- A Wave64 operand that no source reads. -/
def noSourceWave64 : Vector (Vgpr 64) 2 := Vector.replicate 2 (Vector.replicate 64 0)

/-- A plain Wave32 entry point with the one source A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1070-1082 @ e74d2436 -/
def entry1 (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) :=
  entry target op cfg flags inst exec d a noSource noSource

/-- A plain Wave32 entry point with the sources A and B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:426-438 @ e74d2436 -/
def entry2 (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) : Except RjError (Vector (Vgpr 32) 2) :=
  entry target op cfg flags inst exec d a b noSource

/-- A plain Wave64 entry point with the one source A.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1085-1097 @ e74d2436 -/
def entry1Wave64 (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst exec : BitVec 64)
    (d a : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) :=
  entryWave64 target op cfg flags inst exec d a noSourceWave64 noSourceWave64

/-- A plain Wave64 entry point with the sources A and B.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:747-759 @ e74d2436 -/
def entry2Wave64 (target : BitVec 64) (op : Op) (cfg : Cfg) (flags inst exec : BitVec 64)
    (d a b : Vector (Vgpr 64) 2) : Except RjError (Vector (Vgpr 64) 2) :=
  entryWave64 target op cfg flags inst exec d a b noSourceWave64

/-- `cdna_unary<Op, true>` (gfx942 integral rounding, FRACT and FREXP_MANT): resolve
Compatibility to strict, then the plain prologue and `fp64<Op, Rdna3, Cdna, AcceptExact>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:404-421 @ e74d2436 -/
def cdnaUnary (op : Op) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) :=
  entry semStrict op { rdna3 := true, cdna := true, acceptExact := true } flags inst exec d a
    noSource noSource

/-- `cdna_unary<Op, true>` on Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:404-421 @ e74d2436 -/
def cdnaUnaryWave64 (op : Op) (flags inst exec : BitVec 64) (d a : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2) :=
  entryWave64 semStrict op { rdna3 := true, cdna := true, acceptExact := true } flags inst exec d
    a noSourceWave64 noSourceWave64

/-- The prologue of gfx908 FREXP_MANT and FRACT: resolve Compatibility to loose, reject reserved
semantics and flags above bit 31, then reject both strict modes before any other validation.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2246-2262 @ e74d2436 -/
def gfx908Prologue (flags inst : BitVec 64) : Except RjError (BitVec 64) := do
  let flags ← prologue semLoose flags inst
  let s := flags &&& semanticsMask
  if s == semStrict || s == semStrictWithFpStatus then throw .unsupportedSemantics
  return flags

/-- gfx908 FREXP_MANT and FRACT, Wave32: `gfx908Prologue`, then
`fp64<Op, Rdna3, ..., LegacyRound>`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2246-2262 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2284-2300 @ e74d2436 -/
def gfx908Unary (op : Op) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) := do
  fp64 op { rdna3 := true, legacyRound := true } (← gfx908Prologue flags inst) exec inst d a
    noSource noSource

/-- gfx908 FREXP_MANT and FRACT, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2265-2281 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2303-2319 @ e74d2436 -/
def gfx908UnaryWave64 (op : Op) (flags inst exec : BitVec 64) (d a : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2) := do
  fp64Wave64 op { rdna3 := true, legacyRound := true } (← gfx908Prologue flags inst) exec inst d a
    noSourceWave64 noSourceWave64

/-- The CDNA FMA template flags (gfx942 FMA and FMAC). -/
def gfx942Fma : Cfg := { rdna3 := true, cdna := true, acceptExact := true }

/-- `V_FMAC_F64`, gfx942/gfx950, Wave32: `D = A * B + D`. ABS_C/NEG_C are invalid; the controls
are validated through the gfx942 FMA entry with EXEC 0; then strict resolution and the CDNA FMA
with the old D as the accumulator.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1340-1359 @ e74d2436 -/
def fmacGfx942 (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) := do
  if inst &&& (aluAbsC ||| aluNegC) != 0 then throw .invalidFlags
  let _ ← entry semStrict .fma gfx942Fma flags inst 0 d a b d
  if exec == 0 then return d
  fp64 .fma gfx942Fma (resolveCompatibility flags semStrict) exec inst d a b d

/-- `V_FMAC_F64`, gfx942/gfx950, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1362-1381 @ e74d2436 -/
def fmacGfx942Wave64 (flags inst exec : BitVec 64) (d a b : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2) := do
  if inst &&& (aluAbsC ||| aluNegC) != 0 then throw .invalidFlags
  let _ ← entryWave64 semStrict .fma gfx942Fma flags inst 0 d a b d
  if exec == 0 then return d
  fp64Wave64 .fma gfx942Fma (resolveCompatibility flags semStrict) exec inst d a b d

/-- `V_FMAC_F64`, gfx1250, Wave32: ABS_C/NEG_C are invalid; the controls are validated through the
gfx12 FMA entry with EXEC 0; then best-effort resolution and the inherited CDNA FMA
(`fp64<Fma, false, true>`, which rejects strict) with the old D as the accumulator.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1398-1416 @ e74d2436 -/
def fmacGfx1250 (flags inst : BitVec 64) (exec : BitVec 32) (d a b : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) := do
  if inst &&& (aluAbsC ||| aluNegC) != 0 then throw .invalidFlags
  let _ ← entry semStrict .fma { acceptExact := true } flags inst 0 d a b d
  if exec == 0 then return d
  fp64 .fma { cdna := true } (resolveCompatibility flags semBestEffort) exec inst d a b d

/-- `V_FMAMK_F64` (`multiply`: `D = A * K + B`) and `V_FMAAK_F64` (`D = A * B + K`), gfx1250,
Wave32 (`literal_fma64`): any instruction flag is invalid; the controls are validated through the
gfx1250 FMA entry with EXEC 0; then that entry with the literal `K` in every lane.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1418-1442 @ e74d2436 -/
def literalFma (multiply : Bool) (flags inst : BitVec 64) (exec : BitVec 32)
    (d a b : Vector (Vgpr 32) 2) (literal : BitVec 64) : Except RjError (Vector (Vgpr 32) 2) := do
  if inst != 0 then throw .invalidFlags
  let gfx1250 := entry semBestEffort .fma { cdna := true } flags 0
  let _ ← gfx1250 0 d a b b
  if exec == 0 then return d
  let uniform : Vector (Vgpr 32) 2 :=
    #v[Vector.replicate 32 (literal.extractLsb' 0 32), Vector.replicate 32 (literal.extractLsb' 32 32)]
  if multiply then gfx1250 exec d a uniform b else gfx1250 exec d a b uniform

/-- The RDNA3 FMA template flags (gfx11 FMA, reused by gfx10). -/
def gfx11Fma : Cfg := { rdna3 := true, acceptExact := true }

/-- `V_FMA_F64`, gfx10, Wave32: `loose_only` (Compatibility resolves to loose, strict rejected,
strict with FP status passes) checks the call, then the gfx11 entry runs on the original flags.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2102-2111 @ e74d2436 -/
def fmaGfx10 (flags inst : BitVec 64) (exec : BitVec 32) (d a b c : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) := do
  let _ ← looseOnly flags true
  entry semStrict .fma gfx11Fma flags inst exec d a b c

/-- `V_FMA_F64`, gfx10, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:2114-2123 @ e74d2436 -/
def fmaGfx10Wave64 (flags inst exec : BitVec 64) (d a b c : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2) := do
  let _ ← looseOnly flags true
  entryWave64 semStrict .fma gfx11Fma flags inst exec d a b c

/-- OMOD is in effect for a gfx950 TRANS call (`active_omod`): an OMOD field with output flushing
outside IEEE mode.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1599-1601 @ e74d2436 -/
def activeOmod (flags inst : BitVec 64) : Bool :=
  let g := GuestFp.ofFlags flags
  inst &&& aluOmodMask != 0 && g.flushOut && !g.ieee

/-- The semantics adjustment of the gfx950 TRANS entry points (`gfx950_trans_f64`): an active
OMOD (OMOD with output flushing outside IEEE mode) is unsupported in strict (after `validate`,
the call with EXEC 0 (`check`), succeeds) and falls back to loose in best effort. -/
def gfx950TransFlags (flags inst : BitVec 64) (check : BitVec 64 → Except RjError Unit) :
    Except RjError (BitVec 64) := do
  let semantics := flags &&& semanticsMask
  if activeOmod flags inst && semantics == semStrict then
    check flags
    throw .unsupportedSemantics
  return if activeOmod flags inst && semantics == semBestEffort then
    (flags &&& ~~~semanticsMask) ||| semLoose
  else flags

/-- The gfx11 RCP/RSQ/SQRT template flags (the unsuffixed entries). -/
def gfx11Trans : Cfg := { rdna3 := true }

/-- `V_RCP_F64`, `V_RSQ_F64` and `V_SQRT_F64`, gfx950, Wave32: `gfx950TransFlags`, then the
unsuffixed (gfx11) entry.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1596-1615 @ e74d2436 -/
def gfx950Trans (op : Op) (flags inst : BitVec 64) (exec : BitVec 32) (d a : Vector (Vgpr 32) 2) :
    Except RjError (Vector (Vgpr 32) 2) := do
  let call (flags : BitVec 64) (exec : BitVec 32) :=
    entry semStrict op gfx11Trans flags inst exec d a noSource noSource
  call (← gfx950TransFlags flags inst fun flags => do let _ ← call flags 0; pure ()) exec

/-- `V_RCP_F64`, `V_RSQ_F64` and `V_SQRT_F64`, gfx950, Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1596-1615 @ e74d2436 -/
def gfx950TransWave64 (op : Op) (flags inst exec : BitVec 64) (d a : Vector (Vgpr 64) 2) :
    Except RjError (Vector (Vgpr 64) 2) := do
  let call (flags exec : BitVec 64) :=
    entryWave64 semStrict op gfx11Trans flags inst exec d a noSourceWave64 noSourceWave64
  call (← gfx950TransFlags flags inst fun flags => do let _ ← call flags 0; pure ()) exec

/-- The flags of the same call in strict semantics: the mode-1 `per-call` NaN-freedom test reruns
the call with them (docs/SPEC.md §3).
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def strictFlags (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- Whether a call failed. -/
def fails {α : Type} : Except RjError α → Bool
  | .ok _ => false
  | .error _ => true

/-! ## Lemmas -/

/-- Inactive lanes keep both words of D. -/
theorem writeF64_inactive (exec : BitVec 32) (d : Vector (Vgpr 32) 2) (r : Vector (BitVec 64) 32)
    (k : Fin 2) (i : Fin 32) (h : exec[i.val] = false) : (writeF64 exec d r)[k][i] = d[k][i] := by
  rcases k with ⟨_ | _ | _, hk⟩ <;> first | omega | simp [writeF64, Vgpr.mapExec, h]

/-- With an empty EXEC a successful exact TRANS call leaves D unchanged. -/
theorem exactTrans_exec_zero (op : Fp64Trans.Op) (flags inst : BitVec 64) (rdna3 : Bool)
    (d a r : Vector (Vgpr 32) 2) (h : exactTrans op flags 0 inst rdna3 d a = .ok r) : r = d := by
  simp only [exactTrans] at h
  revert h
  cases validate flags _ _ <;> simp [bind, Except.bind, pure, Except.pure] <;> split <;> simp_all

/-- With an empty EXEC a successful `fp64` call (validation only) leaves D unchanged. -/
theorem fp64_exec_zero (op : Op) (cfg : Cfg) (flags inst : BitVec 64)
    (d a b c r : Vector (Vgpr 32) 2) (h : fp64 op cfg flags 0 inst d a b c = .ok r) : r = d := by
  unfold fp64 at h
  cases ht : op.trans? <;> simp only [ht] at h <;> revert h <;>
    simp [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] <;>
    intro h <;> repeat' (first | split at h | simp_all)
  exact exactTrans_exec_zero _ _ _ _ _ _ _ h

/-- With an empty EXEC a successful `fp64Wave64` call leaves D unchanged. -/
theorem fp64Wave64_exec_zero (op : Op) (cfg : Cfg) (flags inst : BitVec 64)
    (d a b c r : Vector (Vgpr 64) 2) (h : fp64Wave64 op cfg flags 0 inst d a b c = .ok r) :
    r = d := by
  unfold fp64Wave64 at h
  revert h
  simp only [bind, Except.bind, pure, Except.pure]
  split <;> simp_all

/-! ### Per-call NaN freedom of the gfx950 TRANS entries

`strictFlags` changes only the semantics field, so on a best-effort call the TRANS path sees the
same controls: the guest FP controls, `validate`, the prologue and the exact model agree. -/

theorem strictFlags_semantics (flags : BitVec 64) : strictFlags flags &&& semanticsMask = semStrict := by
  unfold strictFlags semanticsMask semStrict; bv_decide

theorem guestFp_strictFlags (flags : BitVec 64) :
    GuestFp.ofFlags (strictFlags flags) = GuestFp.ofFlags flags :=
  GuestFp.ofFlags_congr (by unfold strictFlags semanticsMask semStrict; bv_decide)

theorem activeOmod_strictFlags (flags inst : BitVec 64) :
    activeOmod (strictFlags flags) inst = activeOmod flags inst := by
  simp only [activeOmod, guestFp_strictFlags]

theorem validate_strictFlags (flags u s : BitVec 64) (hm : flags &&& semanticsMask = semBestEffort) :
    validate (strictFlags flags) u s = validate flags u s := by
  have h1 : (strictFlags flags &&& ~~~(cpuLevelMask ||| semanticsMask ||| fp16Ovfl ||| s) != 0) =
      (flags &&& ~~~(cpuLevelMask ||| semanticsMask ||| fp16Ovfl ||| s) != 0) := by
    unfold strictFlags semanticsMask semStrict cpuLevelMask fp16Ovfl; bv_decide
  have h2 : strictFlags flags &&& cpuLevelMask = flags &&& cpuLevelMask := by
    unfold strictFlags semanticsMask semStrict cpuLevelMask; bv_decide
  have h3 : (semStrictWithFpStatus < strictFlags flags &&& semanticsMask) = False := by
    rw [strictFlags_semantics]; decide
  have h4 : (semStrictWithFpStatus < flags &&& semanticsMask) = False := by
    rw [hm]; decide
  unfold validate
  simp only [h1, h2, h3, h4]

theorem exactTrans_strictFlags (op : Fp64Trans.Op) (flags : BitVec 64)
    (hm : flags &&& semanticsMask = semBestEffort) (exec : BitVec 32) (inst : BitVec 64)
    (rdna3 : Bool) (d a : Vector (Vgpr 32) 2) :
    exactTrans op (strictFlags flags) exec inst rdna3 d a = exactTrans op flags exec inst rdna3 d a := by
  unfold exactTrans
  simp only [validate_strictFlags _ _ _ hm, guestFp_strictFlags, reportsFpStatus,
    strictFlags_semantics, hm]
  rfl

/-- On a TRANS operation outside native math, `fp64` at strict flags is `fp64` at best effort. -/
theorem fp64_strictFlags (op : Op) (t : Fp64Trans.Op) (hop : op.trans? = some t) (cfg : Cfg)
    (hn : cfg.nativeMath = false) (flags : BitVec 64) (hm : flags &&& semanticsMask = semBestEffort)
    (exec : BitVec 32) (inst : BitVec 64) (d a b c : Vector (Vgpr 32) 2) :
    fp64 op cfg (strictFlags flags) exec inst d a b c = fp64 op cfg flags exec inst d a b c := by
  have hx : isExact (strictFlags flags) = true := by
    simp only [isExact, strictFlags_semantics]; decide
  have hx' : isExact flags = true := by
    simp only [isExact, hm]; decide
  unfold fp64
  simp only [hop, hn, hx, hx', exactTrans_strictFlags _ _ hm, Bool.not_false, Bool.and_self,
    ↓reduceIte]

theorem prologue_exact (target flags inst : BitVec 64)
    (hm : flags &&& semanticsMask = semBestEffort ∨ flags &&& semanticsMask = semStrict) :
    prologue target flags inst =
      if inst >>> 32 != 0 then .error .invalidFlags else .ok flags := by
  have hc : (flags &&& semanticsMask == semCompatibility) = false := by
    rcases hm with hm | hm <;> rw [hm] <;> decide
  have hv : (semStrictWithFpStatus < flags &&& semanticsMask) = False := by
    rcases hm with hm | hm <;> rw [hm] <;> decide
  simp only [prologue, resolveAndValidate, resolveCompatibility, hc, validateSemantics, hv,
    Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure, throw, throwThe,
    MonadExceptOf.throw]

theorem entry_strictFlags (target : BitVec 64) (op : Op) (t : Fp64Trans.Op)
    (hop : op.trans? = some t) (cfg : Cfg) (hn : cfg.nativeMath = false) (flags : BitVec 64)
    (hm : flags &&& semanticsMask = semBestEffort) (inst : BitVec 64) (exec : BitVec 32)
    (d a b c : Vector (Vgpr 32) 2) :
    entry target op cfg (strictFlags flags) inst exec d a b c =
      entry target op cfg flags inst exec d a b c := by
  simp only [entry, prologue_exact _ _ _ (.inr (strictFlags_semantics flags)),
    prologue_exact _ _ _ (.inl hm)]
  split
  · rfl
  · simp only [bind, Except.bind]
    exact fp64_strictFlags op t hop cfg hn flags hm exec inst d a b c

theorem entryWave64_strictFlags (target : BitVec 64) (op : Op) (t : Fp64Trans.Op)
    (hop : op.trans? = some t) (cfg : Cfg) (hn : cfg.nativeMath = false) (flags : BitVec 64)
    (hm : flags &&& semanticsMask = semBestEffort) (inst exec : BitVec 64)
    (d a b c : Vector (Vgpr 64) 2) :
    entryWave64 target op cfg (strictFlags flags) inst exec d a b c =
      entryWave64 target op cfg flags inst exec d a b c := by
  simp only [entryWave64, prologue_exact _ _ _ (.inr (strictFlags_semantics flags)),
    prologue_exact _ _ _ (.inl hm)]
  split
  · rfl
  · simp only [bind, Except.bind, fp64Wave64, fp64_strictFlags op t hop cfg hn flags hm]

theorem gfx950TransFlags_inactive (flags inst : BitVec 64) (check : BitVec 64 → Except RjError Unit)
    (h : activeOmod flags inst = false) : gfx950TransFlags flags inst check = .ok flags := by
  simp only [gfx950TransFlags, h]
  rfl

theorem gfx950TransFlags_strict_bind {α : Type} (flags inst : BitVec 64)
    (check : BitVec 64 → Except RjError Unit) (k : BitVec 64 → Except RjError α)
    (h : activeOmod flags inst = true) (hs : flags &&& semanticsMask = semStrict) :
    fails (gfx950TransFlags flags inst check >>= k) = true := by
  simp only [gfx950TransFlags, h, hs]
  cases check flags <;> rfl

/-- Mode 1 of the gfx950 RCP/RSQ/SQRT entries (Wave32) is `per-call` exactly through OMOD: when a
best-effort call succeeds, the same call in strict semantics fails exactly when OMOD is in effect
(`activeOmod`; upstream reruns mode 1 as Loose there and rejects mode 2).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1596-1615 @ e74d2436 -/
theorem gfx950Trans_strict_fails (op : Op) (t : Fp64Trans.Op) (hop : op.trans? = some t)
    (flags inst : BitVec 64) (exec : BitVec 32) (d a r : Vector (Vgpr 32) 2)
    (hm : flags &&& semanticsMask = semBestEffort) (h : gfx950Trans op flags inst exec d a = .ok r) :
    fails (gfx950Trans op (strictFlags flags) inst exec d a) = activeOmod flags inst := by
  cases ho : activeOmod flags inst
  · have hs : activeOmod (strictFlags flags) inst = false := by
      rw [activeOmod_strictFlags, ho]
    simp only [gfx950Trans, gfx950TransFlags_inactive _ _ _ ho,
      gfx950TransFlags_inactive _ _ _ hs, bind, Except.bind] at h ⊢
    rw [entry_strictFlags _ op t hop _ rfl flags hm, h]
    rfl
  · exact gfx950TransFlags_strict_bind _ _ _ _ (by rw [activeOmod_strictFlags, ho])
      (strictFlags_semantics flags)

/-- `gfx950Trans_strict_fails` for Wave64.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fp64.cpp:1596-1615 @ e74d2436 -/
theorem gfx950TransWave64_strict_fails (op : Op) (t : Fp64Trans.Op) (hop : op.trans? = some t)
    (flags inst exec : BitVec 64) (d a r : Vector (Vgpr 64) 2)
    (hm : flags &&& semanticsMask = semBestEffort)
    (h : gfx950TransWave64 op flags inst exec d a = .ok r) :
    fails (gfx950TransWave64 op (strictFlags flags) inst exec d a) = activeOmod flags inst := by
  cases ho : activeOmod flags inst
  · have hs : activeOmod (strictFlags flags) inst = false := by
      rw [activeOmod_strictFlags, ho]
    simp only [gfx950TransWave64, gfx950TransFlags_inactive _ _ _ ho,
      gfx950TransFlags_inactive _ _ _ hs, bind, Except.bind] at h ⊢
    rw [entryWave64_strictFlags _ op t hop _ rfl flags hm, h]
    rfl
  · exact gfx950TransFlags_strict_bind _ _ _ _ (by rw [activeOmod_strictFlags, ho])
      (strictFlags_semantics flags)

/-! ## Examples -/

/-- Host-path and directed rounding: `1 + 2^-53` rounds to 1 to nearest and up to `1 + 2^-52`
toward +∞; integral rounding keeps signed zeros; FRACT caps below 1. -/
theorem lane_examples :
    lane .add {} (GuestFp.ofFlags 0) true 0 one 0x3ca0000000000000 0 = one ∧
    lane .add {} (GuestFp.ofFlags fpRoundUp) true 0 one 0x3ca0000000000000 0 =
      0x3ff0000000000001 ∧
    lane .trunc {} (GuestFp.ofFlags 0) true 0 0xbfe0000000000000 0 0 = signBit ∧
    lane .floor {} (GuestFp.ofFlags 0) true 0 0xbfe0000000000000 0 0 = 0xbff0000000000000 ∧
    lane .ceil {} (GuestFp.ofFlags 0) true 0 0x3fe0000000000001 0 0 = one ∧
    lane .rndne {} (GuestFp.ofFlags 0) true 0 0x4004000000000000 0 0 = 0x4000000000000000 ∧
    lane .fract {} (GuestFp.ofFlags 0) true 0 0xbc90000000000000 0 0 = 0x3fefffffffffffff ∧
    lane .frexpMant {} (GuestFp.ofFlags 0) true 0 0x0000000000000001 0 0 = 0x3fe0000000000000 ∧
    lane .fma {} (GuestFp.ofFlags 0) true 0 0 infinity 0x7ff8000000000001 = defaultNaN ∧
    lane .minNum {} (GuestFp.ofFlags 0) true 0 signBit 0 0 = signBit := by
  decide +kernel

/-- `fma_finite_f64` zero signs and overflow: an exact cancellation is `+0` except toward −∞;
toward zero an overflow saturates. -/
theorem fmaFinite_examples :
    fmaFinite one one 0xbff0000000000000 .nearestEven = 0 ∧
    fmaFinite one 0xbff0000000000000 one .towardNeg = signBit ∧
    fmaFinite 0x7fefffffffffffff 0x4000000000000000 0 .towardZero = 0x7fefffffffffffff ∧
    fmaFinite 0x7fefffffffffffff 0x4000000000000000 0 .towardPos = infinity := by
  decide +kernel

end RjArith.Amdgpu.Fp.F64
