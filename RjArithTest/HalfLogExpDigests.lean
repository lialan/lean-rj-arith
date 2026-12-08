-- SPDX-License-Identifier: MIT
import RjArith.Amdgpu.Math.HalfUnary

/-!
Checks the FP16 LOG and EXP models (`RjArith.Amdgpu.Math.halfUnaryEntry`, gap G2: correctly
rounded `log2`/`exp2`) against the FNV-1a digests of raw FP16 hardware captures over all 65,536
input encodings in upstream `MathHalfLogExp.CapturedDigests`, for every denormal mode and
FP16_OVFL setting, LOG and EXP, and the signaling (`rj_arith_v_*_f16_w32`, IEEE off) and quiet
(`rj_arith_v_*_f16_w32_gfx12`, IEEE on) NaN policies: 32 digests. Each call is BIT_EXACT_STRICT
with full EXEC, lane `i` of call `k` holding input `32 * k + i`; the digest folds the low 16 bits
of every lane's result.
Upstream: emulation/rocjitsu/lib/arith/tests/math/log_exp_test.cpp:182-259 @ e74d2436

Usage: lake exe check_half_log_exp_digests (compiled; run by scripts/ci.sh)
-/
namespace RjArithTest.HalfLogExpDigests
open RjArith RjArith.Amdgpu.Math

/-- `(denorm_mode, overflow, digests)`; digests in the order LOG signaling, LOG quiet, EXP
signaling, EXP quiet.
Upstream: emulation/rocjitsu/lib/arith/tests/math/log_exp_test.cpp:188-223 @ e74d2436 -/
def captured : List (Nat × Bool × List UInt64) :=
  [(0, false, [0x7ec126a2efb7cc29, 0x7b139780c1becc29, 0xc64da58f553026d8, 0xa9b68cfe7b8372d8]),
   (0, true, [0xf5160d9ac46aec29, 0x3999dfce791d6c29, 0x689733bef391b6d8, 0xbdc5546b38d182d8]),
   (1, false, [0x1a7dc0df37544143, 0xab561022e31ba143, 0xc64da58f553026d8, 0xa9b68cfe7b8372d8]),
   (1, true, [0x07029e1e69dff32b, 0xab21f15c2191eb2b, 0x689733bef391b6d8, 0xbdc5546b38d182d8]),
   (2, false, [0x7ec126a2efb7cc29, 0x7b139780c1becc29, 0x590d5c6485394589, 0x7a49d8175530c589]),
   (2, true, [0xf5160d9ac46aec29, 0x3999dfce791d6c29, 0x610235de125ed589, 0x36d64dcb7d64d589]),
   (3, false, [0x1a7dc0df37544143, 0xab561022e31ba143, 0x590d5c6485394589, 0x7a49d8175530c589]),
   (3, true, [0x07029e1e69dff32b, 0xab21f15c2191eb2b, 0x610235de125ed589, 0x36d64dcb7d64d589])]

/-- Flags of one sample: BIT_EXACT_STRICT, IEEE for the quiet policy, FP16_OVFL, input flushing
unless denorm mode bit 0, output flushing unless bit 1.
Upstream: emulation/rocjitsu/lib/arith/tests/math/log_exp_test.cpp:233-237 @ e74d2436 -/
def sampleFlags (denormMode : Nat) (overflow quiet : Bool) : BitVec 64 :=
  0x20000 ||| (if quiet then 1 <<< 22 else 0) ||| (if overflow then 1 <<< 19 else 0) |||
    (if denormMode % 2 = 1 then 0 else 1 <<< 20) |||
    (if denormMode / 2 % 2 = 1 then 0 else 1 <<< 21)

/-- FNV-1a digest of the low halves of all 65,536 results.
Upstream: emulation/rocjitsu/lib/arith/tests/math/log_exp_test.cpp:238-255 @ e74d2436 -/
def digestOf (op : UnaryOp) (quiet : Bool) (flags : BitVec 64) : Except RjError UInt64 := do
  let mut digest : UInt64 := 14695981039346656037
  for k in [0:2048] do
    let a : Vgpr 32 := Vector.ofFn fun i => BitVec.ofNat 32 (k * 32 + i.val)
    let d : Vgpr 32 := Vector.replicate 32 0
    let r ← halfUnaryEntry (.rdna (!quiet)) op flags 0 (BitVec.allOnes 32) d a
    for i in [0:32] do
      digest := (digest ^^^ (r.d.toArray.getD i 0 &&& 0xffff).toNat.toUInt64) * 1099511628211
  return digest

end RjArithTest.HalfLogExpDigests

open RjArith RjArith.Amdgpu.Math RjArithTest.HalfLogExpDigests in
/-- Every digest, evaluated in parallel (one task per sample, policy and operation). -/
def main : IO UInt32 := do
  let jobs := captured.flatMap fun (denormMode, overflow, digests) =>
    [(UnaryOp.log, false, digests[0]!), (.log, true, digests[1]!), (.exp, false, digests[2]!),
      (.exp, true, digests[3]!)].map fun (op, quiet, want) =>
      (s!"{repr op} quiet={quiet} denorm={denormMode} overflow={overflow}", want,
        Task.spawn fun _ => digestOf op quiet (sampleFlags denormMode overflow quiet))
  let mut failures := 0
  for (label, want, job) in jobs do
    match job.get with
    | .ok got =>
      unless got == want do
        IO.eprintln s!"{label}: digest {hexNat got.toNat}, expected {hexNat want.toNat}"
        failures := failures + 1
    | .error e =>
      IO.eprintln s!"{label}: {repr e}"
      failures := failures + 1
  IO.println s!"check_half_log_exp_digests: {jobs.length - failures}/{jobs.length} digests match"
  return if failures = 0 && jobs.length = 32 then 0 else 1
