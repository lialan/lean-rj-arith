-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Fp.Binary
import RjArith.Float.Narrow
/-!
Replays the FP helper reference cases of `oracle/fp_helpers/gen.cpp` through their Lean
translations and counts mismatches (exit 1 when any). Usage, from the repository root after
`lake build`: `lake env lean --run oracle/fp_helpers/check.lean FILE`.
-/
open RjArith RjArith.Float RjArith.Amdgpu RjArith.Amdgpu.Fp

def hex (s : String) : Nat :=
  s.foldl (fun n c =>
    n * 16 + (if c.isDigit then c.toNat - '0'.toNat else c.toLower.toNat - 'a'.toNat + 10)) 0

def b32 (s : String) : BitVec 32 := BitVec.ofNat 32 (hex s)
def b64 (s : String) : BitVec 64 := BitVec.ofNat 64 (hex s)
def flag (s : String) : Bool := s == "1"
def int (s : String) : Int := if s.startsWith "-" then -((s.drop 1).toNat! : Int) else s.toNat!

def pol (omod clamp nanZero rm ovfl : String) : OutputPolicy :=
  { omod := omod.toNat!, clamp := flag clamp, clampNaNToZero := flag nanZero,
    roundMode := .ofField rm.toNat!, fp16Ovfl := flag ovfl }

def guest (s : String) : GuestFp := .ofFlags (b64 s)
def target (r3 : String) : Fp32Target := if flag r3 then .gfx11 else .gfx12

def fmtOf (w : String) : Format := if w == "16" then .f16 else if w == "32" then .f32 else .f64

/-- The Lean value of a case, and the expected value. -/
def eval (f : List String) : Option (Nat × Nat) :=
  match f with
  | ["fmav", a, b, c, fl, r3, r] =>
    some ((fmaValueF32 (b32 a) (b32 b) (b32 c) (guest fl) (target r3)).toNat, hex r)
  | ["fmai", a, b, c, fl, m, r3, dx9, r] =>
    some ((fmaInstructionValue (b32 a) (b32 b) (b32 c) (guest fl) (b64 m) (target r3) (flag dx9)).toNat,
      hex r)
  | ["narrow", x, fl, rm, r] =>
    let opts : RoundOpts :=
      { mode := .ofField rm.toNat!, tininess := .unboundedExponent, flushOutput := flag fl }
    some ((round .f32 opts (Format.f64.finiteValue (b64 x))).bits.toNat, hex r)
  | ["causes", half, x, res, rm, r] =>
    let v := Format.f64.finiteValue (b64 x)
    let st := if flag half then roundingCauses .f16 (.ofField rm.toNat!) v (BitVec.ofNat 16 (hex res))
      else roundingCauses .f32 (.ofField rm.toNat!) v (b32 res)
    some (st.causes.toNat, hex r)
  | ["mulx", a, b, fl, m, r] => some ((mulExceptionsF32 (b32 a) (b32 b) (guest fl) (b64 m)).toNat, hex r)
  | ["g12", op, a, b, fl, m, r] =>
    let o : BinaryOp := match op with
      | "0" => .add | "1" => .sub | "2" => .subrev | _ => .minNum
    some ((gfx12BinaryCauses o (guest fl) (b64 m) (b32 a) (b32 b)).toNat, hex r)
  | ["cmul", a, b, omod, g, r] =>
    some ((compatibilityMulCauses (b32 a) (b32 b) omod.toNat! (flag g)).toNat, hex r)
  | ["sel", k, a, b, ieee, r] =>
    let x := b32 a
    let y := b32 b
    let v := match k with
      | "0" => minmax false false x y | "1" => minmax true false x y
      | "2" => minmax false true x y | "3" => minmax true true x y
      | "4" => minmaxLegacy false true x y (flag ieee) | "5" => minmaxLegacy true true x y (flag ieee)
      | "6" => minmaxLegacy false false x y (flag ieee) | _ => minmaxLegacy true false x y (flag ieee)
    some (v.toNat, hex r)
  | ["alu", k, x, m, fl, r] =>
    let x := b32 x
    let m := b64 m
    let g := guest fl
    let v := match k with
      | "0" => aluInputBits x m g.flushIn | "1" => clampF32Bits x (m &&& 1 != 0)
      | "2" => scaleOmodF32Bits x (omodField m) g.rounding
      | "3" => scaleOmodF32 x m | "4" => aluOutput x m | "5" => aluOutputF32 x m
      | _ => aluOutputF16 (m &&& 1 != 0) x m
    some (v.toNat, hex r)
  | ["fout", w, k, x, m, fl, extra, r] =>
    -- extra: float_output's overflow code (FP16: the code itself; FP32/FP64: 1 for infinity,
    -- 0 for the largest finite value) or division_scale_bits' adjustment.
    let fmt := fmtOf w
    let xv : BitVec fmt.width := BitVec.ofNat _ (hex x)
    let m := b64 m
    let g := guest fl
    let inf := fmt.expAllOnes * fmt.hidden
    let v := match k with
      | "0" => floatOutput fmt xv m (if w == "16" then extra.toNat! else if extra == "1" then inf else inf - 1)
      | "1" => selectionOutput fmt xv m g
      | _ => divisionScaleBits fmt xv (int extra) g.rounding
    some (v.toNat, hex r)
  | ["nfin", fmt, st, g, raw, seed, mask, r] =>
    let (e, f) := match fmt with | "0" => (2, 1) | "1" => (2, 3) | _ => (3, 2)
    let rr : Narrow.Rounding := if flag st then .stochastic (b32 seed) else .nearestEven
    some ((Narrow.narrowFinite e f (flag g) rr (b32 raw) (b32 mask)).toNat, hex r)
  | ["nfp8", b8, st, sat, pol, fl, raw, seed, r] =>
    let rr : Narrow.Rounding := if flag st then .stochastic (b32 seed) else .nearestEven
    let p : Narrow.Fp8Policy := match pol with
      | "0" => .gfx12 | "1" => .gfx950 | "2" => .fnuz | "3" => .ocp | _ => .e5m3
    some ((Narrow.narrowFp8 (flag b8) rr (b32 raw) (flag sat) p (flag fl)).toNat, hex r)
  | ["senc", dst, st, g, sat, raw, seed, mask, r] =>
    let rr : Narrow.Rounding := if flag st then .stochastic (b32 seed) else .nearestEven
    let d : Narrow.Dest := match dst with
      | "0" => .fp8 | "1" => .bf8 | "2" => .fp4 | "3" => .fp6 | _ => .bf6
    some ((Narrow.scaledNarrowEncode d (flag g) rr (b32 raw) (flag sat) (b32 mask)).toNat, hex r)
  | ["nseed", seed, r] => some ((Narrow.nextSeed (b32 seed)).toNat, hex r)
  | _ => none

/-- Every case, including the output-modifier policies. -/
def evalMore (f : List String) : Option (Nat × Nat) :=
  match f with
  | ["sdwa", k, x, mode, omod, clamp, nanZero, rm, ovfl, r] =>
    let p := pol omod clamp nanZero rm ovfl
    let out : SdwaOutput := match k with | "0" => .f32Mode | "1" => .f32Nearest | _ => .f16
    some ((sdwaScaleWord out (b32 x) (b64 mode) p).toNat, hex r)
  | ["om64", x, omod, clamp, nanZero, rm, ovfl, r] =>
    let p := pol omod clamp nanZero rm ovfl
    some ((p.apply .f64 (b64 x)).toNat, hex r)
  | _ => eval f

def main (args : List String) : IO UInt32 := do
  let text ← IO.FS.readFile args[0]!
  let mut n := 0
  let mut bad := 0
  for line in text.splitOn "\n" do
    if line.isEmpty then continue
    n := n + 1
    match evalMore (line.splitOn " ") with
    | some (got, want) =>
      if got != want then
        bad := bad + 1
        if bad ≤ 30 then IO.println s!"{line} lean {hexNat got}"
    | none =>
      bad := bad + 1
      if bad ≤ 30 then IO.println s!"unparsed: {line}"
  IO.println s!"fp_helpers: {n} cases, {bad} mismatches"
  return if bad == 0 then 0 else 1
