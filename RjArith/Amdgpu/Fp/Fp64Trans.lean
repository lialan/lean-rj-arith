-- SPDX-License-Identifier: MIT
import RjArith.Core.Flags

/-!
# FP64 TRANS-unit reciprocal, reciprocal square root and square root

The exact FP64 `V_RCP_F64`, `V_RSQ_F64` and `V_SQRT_F64` model that the FP64 family runs in exact
modes (`fp64_exact` in `src/fp/fp64.cpp`): `math/trans_f64_model.h` (an empirical fixed-point
piecewise cubic over the FP32 coefficient ROM, fitted to gfx1201/gfx1100 captures) and the source
and output modifiers of `math/unary_f64_exact.h`. Everything is integer arithmetic on the encoding;
guest rounding never affects the result.

The three coefficient tables are copied verbatim from `math/{rcp,rsq,sqrt}_model.h` (rows as
separate definitions; `tools/check_lean_tables.py` compares them with the pinned source). The FP32
TRANS models of those headers use the same tables; they are defined here because this unit needs
them first (shared-primitive note in the unit report).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:1-201 @ e74d2436
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:1-67 @ e74d2436
-/
namespace RjArith.Amdgpu.Fp.Fp64Trans

/-! ## Coefficient tables -/

/-- RCP constant coefficients (`rcp_coefficients[0]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:26-31 @ e74d2436 -/
def rcpC0 : Vector Nat 32 := #v[
  67108864, 65075262, 63161283, 61356675, 59652323, 58040098, 56512727, 55063683,
  53687091, 52377649, 51130563, 49941480, 48806446, 47721858, 46684427, 45691141,
  44739242, 43826196, 42949672, 42107522, 41297762, 40518559, 39768215, 39045157,
  38347922, 37675151, 37025580, 36398027, 35791394, 35204649, 34636833, 34087042]

/-- RCP linear coefficients (`rcp_coefficients[1]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:33-39 @ e74d2436 -/
def rcpC1 : Vector Nat 32 := #v[
  2097138, 1971966, 1857674, 1753039, 1657001, 1568644, 1487171, 1411884,
  1342172, 1277499, 1217390, 1161426, 1109234, 1060483, 1014876, 972149,
  932065, 894410, 858991, 825636, 794186, 764500, 736447, 709911,
  684783, 660966, 638371, 616915, 596522, 577124, 558658, 541063]

/-- RCP quadratic and cubic coefficients, `quadratic | (cubic << 16)` (`rcp_coefficients[2]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rcp_model.h:40-54 @ e74d2436 -/
def rcpC2 : Vector Nat 32 := #v[
  65462 ||| (1925 <<< 16), 59693 ||| (1705 <<< 16), 54582 ||| (1516 <<< 16),
  50039 ||| (1352 <<< 16), 45986 ||| (1210 <<< 16), 42359 ||| (1086 <<< 16),
  39104 ||| (977 <<< 16), 36174 ||| (882 <<< 16), 33529 ||| (798 <<< 16),
  31136 ||| (724 <<< 16), 28966 ||| (658 <<< 16), 26992 ||| (599 <<< 16),
  25194 ||| (547 <<< 16), 23552 ||| (501 <<< 16), 22050 ||| (459 <<< 16),
  20673 ||| (421 <<< 16), 19408 ||| (388 <<< 16), 18244 ||| (357 <<< 16),
  17171 ||| (330 <<< 16), 16181 ||| (305 <<< 16), 15266 ||| (282 <<< 16),
  14418 ||| (262 <<< 16), 13632 ||| (243 <<< 16), 12902 ||| (226 <<< 16),
  12223 ||| (210 <<< 16), 11591 ||| (196 <<< 16), 11002 ||| (183 <<< 16),
  10452 ||| (171 <<< 16), 9938 ||| (160 <<< 16), 9458 ||| (150 <<< 16),
  9007 ||| (140 <<< 16), 8585 ||| (131 <<< 16)]

/-- RSQ constant coefficients, even then odd exponent parity (`rsq::coefficients[0]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:27-38 @ e74d2436 -/
def rsqC0 : Vector Nat 64 := #v[
  67108864, 66084241, 65105161, 64168347, 63270843, 62409975, 61583317, 60788660,
  60023992, 59287474, 58577418, 57892279, 57230631, 56591163, 55972661, 55374006,
  54794158, 54232151, 53687091, 53158141, 52644524, 52145512, 51660427, 51188632,
  50729532, 50282567, 49847212, 49422973, 49009384, 48606008, 48212431, 47828262,
  47453132, 46728614, 46036300, 45373873, 44739242, 44130517, 43545981, 42984073,
  42443372, 41922574, 41420490, 40936023, 40468167, 40015995, 39578648, 39155335,
  38745320, 38347922, 37962506, 37588482, 37225300, 36872445, 36529438, 36195829,
  35871196, 35555144, 35247302, 34947319, 34654868, 34369638, 34091337, 33819688]

/-- RSQ linear coefficients (`rsq::coefficients[1]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:39-48 @ e74d2436 -/
def rsqC1 : Vector Nat 64 := #v[
  1048572, 1001273, 957426, 916688, 878759, 843376, 810305, 779340, 750298, 723016,
  697349, 673165, 650347, 628789, 608397, 589084, 570771, 553388, 536870, 521157,
  506196, 491938, 478336, 465350, 452941, 441074, 429717, 418838, 408411, 398409,
  388809, 379589, 741452, 708007, 677002, 648196, 621376, 596356, 572972, 551076,
  530541, 511250, 493100, 475999, 459864, 444621, 430202, 416545, 403596, 391304,
  379624, 368514, 357935, 347852, 338235, 329052, 320278, 311887, 303855, 296163,
  288790, 281718, 274930, 268410]

/-- RSQ quadratic and cubic coefficients, `quadratic | (cubic << 16)` (`rsq::coefficients[2]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/rsq_model.h:49-67 @ e74d2436 -/
def rsqC2 : Vector Nat 64 := #v[
  24555 ||| (606 <<< 16), 22738 ||| (545 <<< 16), 21104 ||| (491 <<< 16), 19629 ||| (445 <<< 16),
  18295 ||| (403 <<< 16), 17084 ||| (367 <<< 16), 15983 ||| (335 <<< 16), 14978 ||| (306 <<< 16),
  14060 ||| (280 <<< 16), 13219 ||| (257 <<< 16), 12446 ||| (237 <<< 16), 11735 ||| (218 <<< 16),
  11080 ||| (201 <<< 16), 10475 ||| (186 <<< 16), 9915 ||| (173 <<< 16), 9396 ||| (160 <<< 16),
  8914 ||| (149 <<< 16), 8467 ||| (139 <<< 16), 8050 ||| (129 <<< 16), 7661 ||| (121 <<< 16),
  7298 ||| (113 <<< 16), 6959 ||| (105 <<< 16), 6641 ||| (99 <<< 16), 6343 ||| (93 <<< 16),
  6064 ||| (87 <<< 16), 5802 ||| (82 <<< 16), 5555 ||| (77 <<< 16), 5322 ||| (73 <<< 16),
  5103 ||| (68 <<< 16), 4897 ||| (65 <<< 16), 4702 ||| (61 <<< 16), 4517 ||| (58 <<< 16),
  17363 ||| (428 <<< 16), 16078 ||| (385 <<< 16), 14922 ||| (347 <<< 16), 13880 ||| (314 <<< 16),
  12936 ||| (285 <<< 16), 12080 ||| (259 <<< 16), 11301 ||| (236 <<< 16), 10591 ||| (216 <<< 16),
  9942 ||| (198 <<< 16), 9347 ||| (182 <<< 16), 8801 ||| (167 <<< 16), 8298 ||| (154 <<< 16),
  7835 ||| (142 <<< 16), 7407 ||| (132 <<< 16), 7011 ||| (122 <<< 16), 6644 ||| (113 <<< 16),
  6303 ||| (105 <<< 16), 5987 ||| (98 <<< 16), 5692 ||| (91 <<< 16), 5417 ||| (85 <<< 16),
  5160 ||| (80 <<< 16), 4920 ||| (74 <<< 16), 4696 ||| (70 <<< 16), 4485 ||| (65 <<< 16),
  4288 ||| (61 <<< 16), 4102 ||| (58 <<< 16), 3928 ||| (54 <<< 16), 3763 ||| (51 <<< 16),
  3609 ||| (48 <<< 16), 3462 ||| (45 <<< 16), 3325 ||| (43 <<< 16), 3194 ||| (41 <<< 16)]

/-- SQRT constant coefficients, even then odd exponent parity (`sqrt::coefficients[0]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:34-40 @ e74d2436 -/
def sqrtC0 : Vector Nat 32 := #v[
  0, 1032684, 2035417, 3010662, 3960563, 4886999, 5791627, 6675918,
  7541186, 8388608, 9219243, 10034053, 10833909, 11619604, 12391866, 13151360,
  13898700, 15359137, 16777216, 18156420, 19499783, 20809961, 22089298, 23339875,
  24563549, 25761984, 26936680, 28088995, 29220162, 30331303, 31423446, 32497533]

/-- SQRT linear coefficients (`sqrt::coefficients[1]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:41-47 @ e74d2436 -/
def sqrtC1 : Vector Nat 32 := #v[
  2097143, 2034529, 1977208, 1924474, 1875745, 1830541, 1788454, 1749143,
  1712315, 1677719, 1645139, 1614387, 1585296, 1557724, 1531542, 1506637,
  2965809, 2877259, 2796194, 2721617, 2652705, 2588776, 2529256, 2473662,
  2421579, 2372654, 2326579, 2283088, 2241948, 2202954, 2165927, 2130707]

/-- SQRT quadratic and cubic coefficients, `quadratic | (cubic << 16)` (`sqrt::coefficients[2]`).
Upstream: emulation/rocjitsu/lib/arith/src/math/sqrt_model.h:48-59 @ e74d2436 -/
def sqrtC2 : Vector Nat 32 := #v[
  32722 ||| (474 <<< 16), 29882 ||| (409 <<< 16), 27431 ||| (356 <<< 16), 25297 ||| (312 <<< 16),
  23425 ||| (275 <<< 16), 21774 ||| (244 <<< 16), 20308 ||| (218 <<< 16), 18999 ||| (195 <<< 16),
  17825 ||| (176 <<< 16), 16767 ||| (159 <<< 16), 15810 ||| (145 <<< 16), 14940 ||| (132 <<< 16),
  14147 ||| (120 <<< 16), 13422 ||| (110 <<< 16), 12757 ||| (102 <<< 16), 12145 ||| (94 <<< 16),
  46276 ||| (670 <<< 16), 42260 ||| (578 <<< 16), 38793 ||| (503 <<< 16), 35775 ||| (441 <<< 16),
  33129 ||| (389 <<< 16), 30793 ||| (346 <<< 16), 28720 ||| (308 <<< 16), 26869 ||| (277 <<< 16),
  25208 ||| (249 <<< 16), 23712 ||| (225 <<< 16), 22358 ||| (205 <<< 16), 21129 ||| (186 <<< 16),
  20008 ||| (171 <<< 16), 18982 ||| (156 <<< 16), 18042 ||| (144 <<< 16), 17176 ||| (133 <<< 16)]

/-- Entry `i` of a table of `2^k` entries; a `k`-bit index is always in range. -/
def tab {k : Nat} (v : Vector Nat (2 ^ k)) (i : BitVec k) : Nat := v[i.toNat]'i.isLt

/-! ## `trans_f64_model.h` -/

/-- The sign bit (`kSign`). -/
def kSign : BitVec 64 := 0x8000000000000000
/-- The positive infinity (`kInfinity`). -/
def kInfinity : BitVec 64 := 0x7ff0000000000000
/-- The quiet bit (`kQuiet`). -/
def kQuiet : BitVec 64 := 0x0008000000000000
/-- The smallest normal magnitude (`kMinNormal`). -/
def kMinNormal : BitVec 64 := 0x0010000000000000
/-- The fraction field (`kFraction`). -/
def kFraction : BitVec 64 := 0x000fffffffffffff

/-- `x / 2^shift` rounded to nearest, ties to even (`round_shift`, `shift ≥ 1`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:42-47 @ e74d2436 -/
def roundShift (x shift : Nat) : Nat :=
  let q := x >>> shift
  let r := x % 2 ^ shift
  let half := 2 ^ (shift - 1)
  q + (if r > half || (r == half && q % 2 == 1) then 1 else 0)

/-- The second- and third-order terms of the datapaths (`higher_order`): `f` is the 24-bit offset
into the segment; the square keeps the top 17 bits of `f`, the cubic coefficient multiplies the top
20 bits plus one rounded at `cubicShift`, and the product rounds one bit higher once it reaches
2^47. The inner difference never wraps (`inner_positive`, `innerPositive_tables`).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:49-61 @ e74d2436 -/
def higherOrder (packed f quadraticShift cubicShift : Nat) : Nat :=
  let quadratic := packed &&& 0xffff
  let cubic := packed >>> 16
  let top := f >>> 7
  let square := (top * top) >>> 10
  let inner := (quadratic <<< quadraticShift) - roundShift (cubic * ((f >>> 4) + 1)) cubicShift
  let product := inner * square
  if product ≥ 2 ^ 47 then roundShift product 24 * 2 else roundShift product 23

/-- `inner_positive`: the quadratic term exceeds the largest cubic term in every segment.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:63-77 @ e74d2436 -/
def innerPositive {k : Nat} (packed : Vector Nat k) (quadraticShift cubicShift : Nat) : Bool :=
  packed.toList.all fun p =>
    roundShift ((p >>> 16) <<< 20) cubicShift < (p &&& 0xffff) <<< quadraticShift

/-- The upstream `static_assert`s: `higherOrder`'s natural subtraction is the C++ unsigned one. -/
theorem innerPositive_tables :
    innerPositive rcpC2 8 12 = true ∧ innerPositive rsqC2 9 11 = true ∧
    innerPositive sqrtC2 8 11 = true := by
  decide +kernel

/-- `1 / (1 + m29 / 2^29) * 2^35` for `m29 ≠ 0` (`rcp_datapath`), modulo 2^64: the top 5 bits
select the segment, the low 24 are the offset into it.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:79-90 @ e74d2436 -/
def rcpDatapath (m29 : BitVec 29) : BitVec 64 :=
  let segment := m29.extractLsb' 24 5
  let f := (m29.extractLsb' 0 24).toNat
  let linearProduct := tab rcpC1 segment * f
  let linear : Nat := if linearProduct ≥ 2 ^ 44 then roundShift linearProduct 21
    else (linearProduct + 0x17ffff) >>> 21
  let constant : Nat := tab rcpC0 segment * 512 + (if segment ≠ 0 then 256 else 0)
  BitVec.ofInt 64 ((constant : Int) - linear * 64 + higherOrder (tab rcpC2 segment) f 8 12)

/-- `1 / sqrt((1 + m29 / 2^29) * 2^parity) * 2^36` (`rsq_datapath`), modulo 2^64; the table
index is `parity * 32 + segment`; the last segment's linear term does not see offset bits 4 and 5.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:92-104 @ e74d2436 -/
def rsqDatapath (parity : BitVec 1) (m29 : BitVec 29) : BitVec 64 :=
  let segment := m29.extractLsb' 24 5
  let index := parity ++ segment
  let f := (m29.extractLsb' 0 24).toNat
  let linearInput := if segment = 31 then f &&& 0xffffcf else f
  let linearProduct := tab rsqC1 index * linearInput
  let linear : Nat :=
    (linearProduct + (if linearProduct ≥ 2 ^ 43 then 0x17ffff else 0x1bffff)) >>> 21
  let constant : Nat := tab rsqC0 index * 1024 + (if segment ≠ 0 then 512 else 0)
  BitVec.ofInt 64 ((constant : Int) - linear * 128 + higherOrder (tab rsqC2 index) f 9 11)

/-- `sqrt((1 + m28 / 2^28) * 2^parity) * 2^35` (`sqrt_datapath`), modulo 2^64; the table index
is `parity * 16 + segment`.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:106-119 @ e74d2436 -/
def sqrtDatapath (parity : BitVec 1) (m28 : BitVec 28) : BitVec 64 :=
  let segment := m28.extractLsb' 24 4
  let index := parity ++ segment
  let f := (m28.extractLsb' 0 24).toNat
  let linearProduct := tab sqrtC1 index * f
  let linear : Nat := if linearProduct ≥ 2 ^ 45 then roundShift linearProduct 22
    else (linearProduct + 2 ^ 20) >>> 22
  let constant : Nat := 2 ^ 35 + tab sqrtC0 index * 1024 + (if segment ≠ 15 then 512 else 0)
  BitVec.ofInt 64 ((constant : Int) + linear * 128 - higherOrder (tab sqrtC2 index) f 8 11)

/-- `(2^52 + fraction52) * 2^(exponent - 52)` as an encoding (`encode`): infinity above the
normal range, the fields in it, and below it the significand shifted right (truncated).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:121-131 @ e74d2436 -/
def encode (exponent : Int) (fraction52 : BitVec 64) : BitVec 64 :=
  if exponent > 1023 then kInfinity
  else if exponent ≥ -1022 then (BitVec.ofInt 64 (exponent + 1023) <<< 52) ||| fraction52
  else (kMinNormal ||| fraction52) >>> (-1022 - exponent).toNat

/-- Leading zeros of a 64-bit word (`countl_zero`; 64 for zero).
Upstream: emulation/rocjitsu/lib/arith/src/common/bits.h:19-24 @ e74d2436 -/
def countlZero (x : BitVec 64) : Nat := if x = 0 then 64 else 63 - x.toNat.log2

/-- The three operations of the TRANS model. -/
inductive Op where
  | rcp
  | rsq
  | sqrt
  deriving DecidableEq, Repr

/-- One finite, nonzero, positive source after input flushing (`trans_f64_magnitude<Op>`):
normalize a subnormal, handle the power-of-two neighbours, run the datapath and encode.
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:133-169 @ e74d2436 -/
def magnitude (op : Op) (mag : BitVec 64) : BitVec 64 :=
  let exponent0 : Int := ((mag >>> 52).toNat : Int) - 1023
  let fraction0 := mag &&& kFraction
  let (exponent, fraction) : Int × BitVec 64 :=
    if exponent0 = -1023 then
      let shift := countlZero fraction0 - 11
      (-1022 - (shift : Int), (fraction0 <<< shift) &&& kFraction)
    else (exponent0, fraction0)
  match op with
  | .rcp =>
    let m29 := fraction.extractLsb' 23 29
    if fraction = 0 then encode (-exponent) 0
    else if fraction = kFraction then encode (-exponent - 1) 0 + 1
    else if m29 = 0 then (if -exponent > 1023 then kInfinity else encode (-exponent) 0 - 1)
    else encode (-exponent - 1) ((rcpDatapath m29 - (1 <<< 34 : BitVec 64)) <<< 18)
  | .rsq =>
    let parity := (exponent % 2).toNat
    let half := (exponent - parity) / 2
    let m29 := fraction.extractLsb' 23 29
    if parity == 0 && m29 == 0 then encode (-half) 0 - (if fraction ≠ 0 then 1 else 0)
    else encode (-half - 1) ((rsqDatapath (.ofNat 1 parity) m29 - (1 <<< 35 : BitVec 64)) <<< 17)
  | .sqrt =>
    let parity := (exponent % 2).toNat
    let half := (exponent - parity) / 2
    encode half ((sqrtDatapath (.ofNat 1 parity) (fraction.extractLsb' 24 28) -
      (1 <<< 35 : BitVec 64)) <<< 17)

/-- RCP, RSQ or SQRT of a source with ABS/NEG and input flushing applied (`trans_f64_bits<Op>`):
NaNs keep sign and payload (quieted when `quietNaN`); a negative RSQ/SQRT source gives `-NaN`;
zeros give signed infinity (RCP, RSQ) or themselves (SQRT); infinities give zero (RCP keeps the
sign, RSQ `+0`) or `+∞` (SQRT).
Upstream: emulation/rocjitsu/lib/arith/src/math/trans_f64_model.h:171-199 @ e74d2436 -/
def bits (op : Op) (x : BitVec 64) (quietNaN : Bool) : BitVec 64 :=
  let sign := x &&& kSign
  let mag := x &&& ~~~kSign
  if mag > kInfinity then (if quietNaN then x ||| kQuiet else x)
  else
    let special : Option (BitVec 64) :=
      match op with
      | .rcp =>
        if mag = 0 then some (sign ||| kInfinity)
        else if mag = kInfinity then some sign
        else none
      | _ =>
        if mag = 0 then some (if op = .rsq then sign ||| kInfinity else x)
        else if sign ≠ 0 then some (kSign ||| kInfinity ||| kQuiet)
        else if mag = kInfinity then some (if op = .rsq then 0 else kInfinity)
        else none
    match special with
    | some r => r
    | none => sign ||| magnitude op mag

/-! ## `unary_f64_exact.h` -/

/-- Output flushing, OMOD and CLAMP of a TRANS-unit result (`trans_f64_exact_output`): OMOD on a
finite result zeroes a zero or subnormal (`+0`), halves by an exponent step (the smallest normal
becomes a signed zero) and doubles or quadruples to infinity on overflow (no guest rounding);
CLAMP (unless DX10_CLAMP_OFF keeps a NaN) maps negatives and NaNs to `+0` and caps at 1.0.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:18-46 @ e74d2436 -/
def exactOutput (flushOut dx10ClampOff : Bool) (mode : BitVec 64) (value : BitVec 64) :
    BitVec 64 :=
  let value := if flushOut && (value &&& ~~~kSign) < kMinNormal then value &&& kSign else value
  let omod := ((mode >>> 6) &&& 3).toNat
  let mag := value &&& ~~~kSign
  let value :=
    if omod ≠ 0 && mag < kInfinity then
      let exponent := (mag >>> 52).toNat
      if exponent = 0 then 0
      else if omod = 3 && exponent = 1 then value &&& kSign
      else if omod ≠ 3 && exponent + omod ≥ 2047 then (value &&& kSign) ||| kInfinity
      else if omod = 3 then value - kMinNormal
      else value + (BitVec.ofNat 64 omod <<< 52)
    else value
  if mode &&& aluClamp ≠ 0 && (!dx10ClampOff || (value &&& ~~~kSign) ≤ kInfinity) then
    (if value &&& kSign ≠ 0 || (value &&& ~~~kSign) > kInfinity then 0
     else if value > 0x3ff0000000000000 then 0x3ff0000000000000 else value)
  else value

/-- One raw source through the TRANS model with A's ABS and NEG, input flushing and the output
modifiers (`trans_f64_exact_value<Op>`); `mode` holds the effective OMOD.
Upstream: emulation/rocjitsu/lib/arith/src/math/unary_f64_exact.h:48-65 @ e74d2436 -/
def exactValue (op : Op) (flushIn flushOut dx10ClampOff : Bool) (mode : BitVec 64)
    (input : BitVec 64) (quietNaN : Bool) : BitVec 64 :=
  let input := if mode &&& aluAbsA ≠ 0 then input &&& ~~~kSign else input
  let input := if mode &&& aluNegA ≠ 0 then input ^^^ kSign else input
  let input := if flushIn && (input &&& ~~~kSign) < kMinNormal then input &&& kSign else input
  exactOutput flushOut dx10ClampOff mode (bits op input quietNaN)

/-! ## Examples -/

/-- Powers of two are exact; neighbours of powers of two; special operands. -/
theorem bits_examples :
    bits .rcp 0x4000000000000000 true = 0x3fe0000000000000 ∧
    bits .rsq 0x3ff0000000000000 true = 0x3ff0000000000000 ∧
    bits .rsq 0x4010000000000000 true = 0x3fe0000000000000 ∧
    bits .rcp 0x8000000000000000 true = 0xfff0000000000000 ∧
    bits .rsq 0xbff0000000000000 true = 0xfff8000000000000 ∧
    bits .sqrt 0x8000000000000000 true = 0x8000000000000000 ∧
    bits .rcp 0x7ff4000000000001 true = 0x7ffc000000000001 ∧
    bits .rcp 0x7ff4000000000001 false = 0x7ff4000000000001 ∧
    bits .rsq 0x7ff0000000000000 true = 0 := by
  decide +kernel

end RjArith.Amdgpu.Fp.Fp64Trans
