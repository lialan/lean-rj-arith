-- SPDX-License-Identifier: MIT
import RjArith.Float.RoundEq

/-!
# Host IEEE operations

Models of the C++ `float`/`double` operations that rj-arith's loose and compatibility paths
execute on the x86-64 host at CPU level 0 (SSE2, `-ffp-contract=off`) in the default floating-point
environment the library contract requires (round to nearest even, denormals preserved, exceptions
masked). Values are correctly rounded (IEEE 754) and the NaN results follow the x86 SSE rule
(Intel SDM Vol. 1, Table 4-7):

- an operation with a NaN operand returns a quiet copy of the first NaN operand in source operand
  order (the instruction's first source, i.e. `x` of `x op y` as compiled), else of the second;
- an invalid operation without NaN operands (∞ − ∞, 0 × ∞, ∞ / ∞, 0 / 0, √ of a negative)
  returns the default NaN ("QNaN floating-point indefinite"): sign set, quiet bit only
  (`0xffc00000`, `0xfff8000000000000`);
- conversions keep the sign and the payload's top bits and quiet the NaN (`cvtss2sd`,
  `cvtsd2ss`).

The operand order of a commutative operation is the compiler's choice (gap G4); where a NaN can
reach a bit-exact output through these models, the rule must be checked against the pinned binary.
On NaN-free calls (docs/SPEC.md §3) the NaN chosen is irrelevant. `fma` models glibc 2.35's
`fmaf`/`fma` (the C++ `__builtin_fmaf`/`fma` at the x86-64 baseline) as the oracle host executes
it: a correctly rounded value, NaNs as the x86 FMA instructions choose them. glibc selects that
implementation at run time (CPU features and `GLIBC_TUNABLES`), so `fma`'s NaN results are part of
the reference host (docs/SPEC.md §3, `inventory/upstream.lock.json` `host.libm_dispatch`;
`oracle/host_ieee` refuses to run on another path).

Every operation is generic over IEEE formats (`Format.specials = .ieee`); `f32`/`f64` instances
are the C++ `float`/`double`. The cited upstream lines are representative uses: the scalar loop of
`binary.cpp`, the TwoSum of the inherited status classifier, the loose FMA, and the build flag
that keeps `x * y + z` unfused.
Spec: docs/SPEC.md §5.2 (host floating point), §10 G4
Upstream: emulation/rocjitsu/lib/arith/src/fp/binary.cpp:217-240 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/compatibility_binary_status.h:56-59 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:111 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/CMakeLists.txt:173 @ e74d2436
-/
namespace RjArith.Float.Host

/-- The x86 SSE NaN rule: the first NaN operand, quieted. -/
def sse (f : Format) : NaNRule f := { quiet := true }

/-- The x86 default NaN of a format: sign set, all-ones exponent, quiet bit only. -/
def defaultNaN (f : Format) : BitVec f.width := f.nanBits true

/-- Round to nearest even with gradual underflow and overflow to infinity. -/
def roundRne (f : Format) (x : Exact) : BitVec f.width := (round f {} x).bits

/-- `x + y`. -/
def add (f : Format) (x y : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x, y] with
  | some r => r
  | none =>
    match f.decode x, f.decode y with
    | .inf s, .inf t => if s == t then x else defaultNaN f
    | .inf _, _ => x
    | _, .inf _ => y
    | .finite a, .finite b => roundRne f (a.add .nearestEven b)
    | _, _ => defaultNaN f

/-- `add` as compiled (`add_csimp`): the sum through `Exact.addR`. -/
def addImpl (f : Format) (x y : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x, y] with
  | some r => r
  | none =>
    match f.decode x, f.decode y with
    | .inf s, .inf t => if s == t then x else defaultNaN f
    | .inf _, _ => x
    | _, .inf _ => y
    | .finite a, .finite b => roundRne f (a.addR (f.manBits + 1) .nearestEven b)
    | _, _ => defaultNaN f

@[csimp] theorem add_csimp : @add = @addImpl := by
  funext f x y
  simp only [add, addImpl, roundRne, round_add_addR]

/-- `x - y` (a NaN `y` is returned quieted, not negated). -/
def sub (f : Format) (x y : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x, y] with
  | some r => r
  | none => add f x (f.negBits y)

/-- `x * y`. -/
def mul (f : Format) (x y : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x, y] with
  | some r => r
  | none =>
    match f.decode x, f.decode y with
    | .inf s, .inf t => f.infBits (s != t)
    | .inf s, .finite b => if b.sig = 0 then defaultNaN f else f.infBits (s != b.neg)
    | .finite a, .inf t => if a.sig = 0 then defaultNaN f else f.infBits (a.neg != t)
    | .finite a, .finite b => roundRne f (a.mul b)
    | _, _ => defaultNaN f

/-- `x / y`. -/
def div (f : Format) (x y : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x, y] with
  | some r => r
  | none =>
    match f.decode x, f.decode y with
    | .inf _, .inf _ => defaultNaN f
    | .inf s, .finite b => f.infBits (s != b.neg)
    | .finite a, .inf t => f.zeroBits (a.neg != t)
    | .finite a, .finite b =>
      if b.sig = 0 then (if a.sig = 0 then defaultNaN f else f.infBits (a.neg != b.neg))
      else roundRne f (a.div b (f.manBits + 1))
    | _, _ => defaultNaN f

/-- `sqrt(x)`. -/
def sqrt (f : Format) (x : BitVec f.width) : BitVec f.width :=
  match (sse f).select [x] with
  | some r => r
  | none =>
    match f.decode x with
    | .inf s => if s then defaultNaN f else x
    | .finite a =>
      if a.sig = 0 then x
      else if a.neg then defaultNaN f
      else roundRne f (a.sqrt (f.manBits + 1))
    | _ => defaultNaN f

/-- `fma(x, y, z)` (C `fmaf`/`fma`, glibc 2.35 on the oracle host, whose
`__fmaf_ifunc`/`__fma_ifunc` select the fma3 path `__fmaf_fma3`/`__fma_fma3`, one FMA instruction,
whenever FMA is usable: the CPU `fma` bit alone, no AVX2 check): the correctly rounded
`x * y + z`; a NaN operand gives a quiet copy of the first NaN of `y`, `x`, `z` (glibc's
`__fmaf_fma3` computes `vfmadd213ss`, whose first NaN source is `y`); otherwise an invalid product
(0 × ∞) or ∞ − ∞ gives the default NaN. The NaN choice is checked on the oracle host by
`oracle/host_ieee` (CI replays a fixed case set, including both multiplicands NaN):
`fmaf(qNaN 1, qNaN 2, qNaN 3)` gives `0x7fc00002`, `fmaf(qNaN 1, 2, qNaN 3)` gives `0x7fc00001`. glibc's software
path, selected when FMA is not usable (and FMA4 neither) or with
`GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA`, chooses differently: software `fmaf` evaluates in
`double` and can return another NaN operand (`fmaf(1, qNaN 0x7fc00009, sNaN 0x7f800005)` gives
`0x7fc00005`, not `0x7fc00009`; `fmaf(sNaN, 1, qNaN)` swaps likewise) while still returning a NaN
addend for 0 × ∞ + qNaN; software `fma` returns the default NaN for 0 × ∞ + qNaN. Values agree
on every path (correctly rounded). -/
def fma (f : Format) (x y z : BitVec f.width) : BitVec f.width :=
  match (sse f).select [y, x, z] with
  | some r => r
  | none =>
    let invalidProduct := (f.isInf x && f.isZero y) || (f.isZero x && f.isInf y)
    if invalidProduct then defaultNaN f
    else
      let pInf := f.isInf x || f.isInf y
      let pNeg := f.neg x != f.neg y
      if pInf then
        (if f.isInf z && f.neg z != pNeg then defaultNaN f else f.infBits pNeg)
      else if f.isInf z then z
      else
        match f.toExact? x, f.toExact? y, f.toExact? z with
        | some a, some b, some c => roundRne f (Exact.fma .nearestEven a b c)
        | _, _, _ => defaultNaN f

/-- `fma` as compiled (`fma_csimp`): the sum through `Exact.addR`. -/
def fmaImpl (f : Format) (x y z : BitVec f.width) : BitVec f.width :=
  match (sse f).select [y, x, z] with
  | some r => r
  | none =>
    let invalidProduct := (f.isInf x && f.isZero y) || (f.isZero x && f.isInf y)
    if invalidProduct then defaultNaN f
    else
      let pInf := f.isInf x || f.isInf y
      let pNeg := f.neg x != f.neg y
      if pInf then
        (if f.isInf z && f.neg z != pNeg then defaultNaN f else f.infBits pNeg)
      else if f.isInf z then z
      else
        match f.toExact? x, f.toExact? y, f.toExact? z with
        | some a, some b, some c => roundRne f (Exact.addR (f.manBits + 1) .nearestEven (a.mul b) c)
        | _, _, _ => defaultNaN f

@[csimp] theorem fma_csimp : @fma = @fmaImpl := by
  funext f x y z
  simp only [fma, fmaImpl, roundRne, round_fma_addR]

/-- `ldexpf(x, e)`/`ldexp(x, e)` (`__builtin_ldexpf`/`__builtin_ldexp`, glibc `scalbnf`/`scalbn`
on the oracle host): a NaN gives its quiet copy (glibc returns `x + x`), infinities and zeros are
unchanged, and a finite `x` gives `x * 2^e` correctly rounded to nearest even with gradual
underflow and overflow to infinity. `e` is clamped to `±4 * (bias + manBits)`: beyond that every
nonzero finite `x` already overflows or rounds to zero, so the clamp changes no result and keeps
the arithmetic small. Checked on the oracle host by `oracle/host_ieee` (`ldexp32`, `ldexp64`).
Upstream: emulation/rocjitsu/lib/arith/src/common/math.h:11-13 @ e74d2436 -/
def ldexp (f : Format) (x : BitVec f.width) (e : Int) : BitVec f.width :=
  match (sse f).select [x] with
  | some r => r
  | none =>
    match f.decode x with
    | .finite a =>
      if a.sig = 0 then x
      else
        let bound : Int := 4 * (f.bias + f.manBits : Nat)
        roundRne f (a.scale (max (-bound) (min bound e)))
    | _ => x

/-- Format conversion (`float` ↔ `double`, `cvtss2sd`/`cvtsd2ss`): values rounded to nearest
even; NaNs quieted, keeping the sign and the payload's top bits. -/
def convert (src dst : Format) (x : BitVec src.width) : BitVec dst.width :=
  match src.decode x with
  | .nan neg _ payload =>
    let p := if src.manBits ≤ dst.manBits then payload <<< (dst.manBits - src.manBits)
      else payload >>> (src.manBits - dst.manBits)
    dst.encode neg (dst.expAllOnes * dst.hidden + (p ||| dst.quietMask))
  | .inf neg => dst.infBits neg
  | .finite a => roundRne dst a

/-- IEEE comparison: `none` when either operand is a NaN (unordered); zeros of either sign are
equal. -/
def compare? (f : Format) (x y : BitVec f.width) : Option Ordering :=
  match f.decode x, f.decode y with
  | .nan .., _ | _, .nan .. => none
  | .inf s, .inf t => some (if s == t then .eq else if s then .lt else .gt)
  | .inf s, _ => some (if s then .lt else .gt)
  | _, .inf t => some (if t then .gt else .lt)
  | .finite a, .finite b => some (a.cmp b)

/-- `x == y`. -/
def eq (f : Format) (x y : BitVec f.width) : Bool := compare? f x y == some .eq
/-- `x != y` (true when either is a NaN). -/
def ne (f : Format) (x y : BitVec f.width) : Bool := !eq f x y
/-- `x < y`. -/
def lt (f : Format) (x y : BitVec f.width) : Bool := compare? f x y == some .lt
/-- `x <= y`. -/
def le (f : Format) (x y : BitVec f.width) : Bool := compare? f x y == some .lt || eq f x y
/-- `x > y`. -/
def gt (f : Format) (x y : BitVec f.width) : Bool := lt f y x
/-- `x >= y`. -/
def ge (f : Format) (x y : BitVec f.width) : Bool := le f y x

/-- `std::isfinite(x)`. -/
def isFinite (f : Format) (x : BitVec f.width) : Bool := f.isFinite x

/-- `std::fabs(x)`: clear the sign bit (NaNs included). -/
def fabs (f : Format) (x : BitVec f.width) : BitVec f.width := f.absBits x

/-! ## `float` and `double` -/

/-- `float + float`. -/ def addF32 (x y : BitVec 32) : BitVec 32 := add .f32 x y
/-- `float - float`. -/ def subF32 (x y : BitVec 32) : BitVec 32 := sub .f32 x y
/-- `float * float`. -/ def mulF32 (x y : BitVec 32) : BitVec 32 := mul .f32 x y
/-- `float / float`. -/ def divF32 (x y : BitVec 32) : BitVec 32 := div .f32 x y
/-- `double + double`. -/ def addF64 (x y : BitVec 64) : BitVec 64 := add .f64 x y
/-- `double - double`. -/ def subF64 (x y : BitVec 64) : BitVec 64 := sub .f64 x y
/-- `double * double`. -/ def mulF64 (x y : BitVec 64) : BitVec 64 := mul .f64 x y
/-- `double(float)`. -/ def f32ToF64 (x : BitVec 32) : BitVec 64 := convert .f32 .f64 x
/-- `float(double)`. -/ def f64ToF32 (x : BitVec 64) : BitVec 32 := convert .f64 .f32 x

/-! ## Examples -/

theorem arith_examples :
    addF32 0x3f800000 0x3f800000 = 0x40000000 ∧
    subF32 0x3f800000 0x3f800000 = 0x00000000 ∧
    addF32 0x80000000 0x80000000 = 0x80000000 ∧
    addF32 0x7f7fffff 0x7f7fffff = 0x7f800000 ∧
    addF32 0x00000001 0x80000001 = 0x00000000 ∧
    mulF32 0x00800000 0x3f000000 = 0x00400000 ∧
    mulF32 0x3fc00000 0x00000001 = 0x00000002 ∧
    divF32 0x3f800000 0x40400000 = 0x3eaaaaab ∧
    divF32 0xbf800000 0x00000000 = 0xff800000 ∧
    sqrt .f32 0x40800000 = 0x40000000 ∧
    sqrt .f32 0x40000000 = 0x3fb504f3 ∧
    sqrt .f32 0x80000000 = 0x80000000 ∧
    fma .f32 0x3f800001 0x3f800001 0xbf800000 = 0x34800000 := by
  decide +kernel

/-- NaN results: the first NaN operand, quieted; invalid operations give the default NaN. -/
theorem nan_examples :
    addF32 0x7f800001 0x3f800000 = 0x7fc00001 ∧
    addF32 0x3f800000 0xff800002 = 0xffc00002 ∧
    addF32 0x7fc00003 0xffc00004 = 0x7fc00003 ∧
    subF32 0x3f800000 0x7f800005 = 0x7fc00005 ∧
    addF32 0x7f800000 0xff800000 = 0xffc00000 ∧
    mulF32 0x00000000 0xff800000 = 0xffc00000 ∧
    divF32 0x00000000 0x80000000 = 0xffc00000 ∧
    sqrt .f32 0xbf800000 = 0xffc00000 ∧
    fma .f32 0x00000000 0x7f800000 0x7fc00009 = 0x7fc00009 ∧
    fma .f32 0x00000000 0x7f800000 0x3f800000 = 0xffc00000 ∧
    fma .f32 0x3f800000 0x3f800000 0x7f800009 = 0x7fc00009 := by
  decide +kernel

/-- `ldexp`: exact scaling, subnormal results rounded once (ties to even), overflow, zeros and
infinities unchanged, NaNs quieted, exponents far outside the range. -/
theorem ldexp_examples :
    ldexp .f32 0x3f800000 1 = 0x40000000 ∧
    ldexp .f32 0x00000001 149 = 0x3f800000 ∧
    ldexp .f32 0x3fc00000 (-149) = 0x00000002 ∧
    ldexp .f32 0x3fc00000 (-150) = 0x00000001 ∧
    ldexp .f32 0x3f800000 (-150) = 0x00000000 ∧
    ldexp .f32 0xbf800000 (-150) = 0x80000000 ∧
    ldexp .f32 0x7f7fffff 1 = 0x7f800000 ∧
    ldexp .f32 0x80000000 100 = 0x80000000 ∧
    ldexp .f32 0xff800000 (-100) = 0xff800000 ∧
    ldexp .f32 0x7f800001 3 = 0x7fc00001 ∧
    ldexp .f32 0x00000001 2147483647 = 0x7f800000 ∧
    ldexp .f32 0x7f7fffff (-2147483648) = 0x00000000 ∧
    ldexp .f64 0x3ff0000000000000 (-1074) = 0x0000000000000001 ∧
    ldexp .f64 0x3ff0000000000000 (-1075) = 0x0000000000000000 ∧
    ldexp .f64 0xfff0000000000001 0 = 0xfff8000000000001 := by
  decide +kernel

theorem convert_examples :
    f32ToF64 0x3f800000 = 0x3ff0000000000000 ∧
    f32ToF64 0x00000001 = 0x36a0000000000000 ∧
    f32ToF64 0x7f800001 = 0x7ff8000020000000 ∧
    f64ToF32 0x3ff0000010000000 = 0x3f800000 ∧
    f64ToF32 0x3ff0000010000001 = 0x3f800001 ∧
    f64ToF32 0x47efffffefffffff = 0x7f7fffff ∧
    f64ToF32 0x47effffff0000000 = 0x7f800000 ∧
    f64ToF32 0x7ff0000020000001 = 0x7fc00001 ∧
    f64ToF32 0x0000000000000001 = 0x00000000 := by
  decide +kernel

theorem compare_examples :
    eq .f32 0x00000000 0x80000000 = true ∧ lt .f32 0xff800000 0x80000001 = true ∧
    lt .f32 0x7fc00000 0x3f800000 = false ∧ ne .f32 0x7fc00000 0x7fc00000 = true ∧
    gt .f32 0x7f800000 0x7f7fffff = true ∧ le .f32 0x3f800000 0x3f800000 = true := by
  decide +kernel

end RjArith.Float.Host
