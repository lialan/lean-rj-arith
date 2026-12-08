#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/FpFmaDiv.lean: the mirrors of the FP32 FMA family, the separately rounded
MAD, the mixed-precision FMA/MAD and the division helpers (FP Wave 1 unit "FMA, division helpers,
mixed precision").

The entries are every entry of inventory/db/semantic_mapping.jsonl defined in src/fp/fma.cpp,
separately_rounded_mad.cpp, mixed_fma.cpp, mixed_mad.cpp, mixed_fma_gfx908.cpp, mixed_bf16.cpp,
div_scale.cpp, div_fmas.cpp or div_fixup.cpp. Per entry the generator takes from the inventory the
NaN freedom of each mode (`modes[m].nan_freedom`), the element format and register count of `d`
(`operands.outputs[d].nan_layout`, `write_extent`), the status output (`trapsts`,
`excp_flag_user` or `fp_status`; DIV_SCALE's other output is `condition`), the
mnemonic and the wave width; from the pinned upstream source the definition's line range (from
`defined_at` to the closing brace); and the kernel from the entry name (operation, format, wave,
target suffix). It emits one mirror per entry and the family registry.

NaN freedom (docs/SPEC.md §3): mode 0 must be `loose`; mode 1 `loose`, `per-call`, `none`,
`unknown` or absent; modes 2 and 3 `none` or absent; mode 7 `loose`, `none`, `unknown` or absent.
`unknown` (the inventory could not decide) and absent are bit-exact, the conservative choice.
`per-call` frees the written elements exactly when the same call with strict semantics (mode 2) is
rejected. Any other value is an error. MODE1_OVERRIDES replaces the inventory's mode-1 value for
the entries listed there (each cited; an override whose inventory row changed is an error).

Usage: fp_fma_div_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/FpFmaDiv.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root of the output file (default: this repository; the inventory is
           always read from this repository)
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'FpFmaDiv.lean')
PREFIX = 'emulation/rocjitsu/'
SRC = 'emulation/rocjitsu/lib/arith/src/fp/'
FILES = ['fma.cpp', 'separately_rounded_mad.cpp', 'mixed_fma.cpp', 'mixed_mad.cpp',
         'mixed_fma_gfx908.cpp', 'mixed_bf16.cpp', 'div_scale.cpp', 'div_fmas.cpp',
         'div_fixup.cpp']

# Accepted inventory `nan_freedom` values per mode (None: absent).
ACCEPTED = {'0': {'loose'},
            '1': {'loose', 'per-call', 'none', 'unknown', None},
            '2': {'none', None},
            '3': {'none', None},
            '7': {'loose', 'none', 'unknown', None}}

# Mode-1 overrides of the inventory: entry -> (inventory value it replaces, new value, reason).
# The gfx950 forms run the loose model in best-effort exactly when strict semantics reject the
# call, which the inventory does not record (absent: bit-exact) or records for every call (`loose`).
_GFX950_FMAS = ('`run_gfx950` (DIV_FMAS): an active OMOD (flushed outputs, IEEE clear) is '
                'unsupported in strict and runs best-effort as loose; '
                f'{SRC}div_fmas.cpp:503-512')
_GFX950_FIXUP_HALF = ('`gfx950_fixup_f16`: an active OMOD is unsupported in strict and runs '
                      f'best-effort as loose; {SRC}div_fixup.cpp:645-663')
_GFX950_FIXUP_WIDE = ('`run_gfx950_wide`: an active OMOD is unsupported in strict and runs '
                      f'best-effort as loose; {SRC}div_fixup.cpp:684-694')
_GFX950_MAD = ('`run_gfx950(mad, fma)`: an unqualified guest mode is unsupported in strict and '
               'runs the MAD (loose) entry in best-effort; a qualified one runs the FMA entry; '
               f'{SRC}mixed_mad.cpp:179-190')
MODE1_OVERRIDES = {}
for _f in ('f32', 'f64'):
    for _w in ('32', '64'):
        MODE1_OVERRIDES[f'rj_arith_v_div_fmas_{_f}_w{_w}_gfx950'] = (None, 'per-call', _GFX950_FMAS)
        MODE1_OVERRIDES[f'rj_arith_v_div_fixup_{_f}_w{_w}_gfx950'] = \
            (None, 'per-call', _GFX950_FIXUP_WIDE)
for _f in ('f16', 'legacy_f16'):
    for _w in ('32', '64'):
        MODE1_OVERRIDES[f'rj_arith_v_div_fixup_{_f}_w{_w}_gfx950'] = \
            (None, 'per-call', _GFX950_FIXUP_HALF)
for _op in ('mix_f32', 'mixlo_f16', 'mixhi_f16'):
    for _w in ('32', '64'):
        MODE1_OVERRIDES[f'rj_arith_v_mad_{_op}_w{_w}_gfx950'] = ('loose', 'per-call', _GFX950_MAD)

STATUS = ('trapsts', 'excp_flag_user', 'fp_status')


class GenError(Exception):
    pass


def freedom(entry, modes):
    """The loose and per-call mode lists of an entry."""
    for m in modes:
        if m not in ACCEPTED:
            raise GenError(f'{entry}: unexpected mode {m}')
    nf = {m: modes.get(m, {}).get('nan_freedom') for m in ACCEPTED}
    if entry in MODE1_OVERRIDES:
        old, new, _ = MODE1_OVERRIDES[entry]
        if nf['1'] != old:
            raise GenError(f'{entry}: mode-1 override expects inventory value {old!r}, '
                           f'found {nf["1"]!r}')
        nf['1'] = new
    for m, v in nf.items():
        if v not in ACCEPTED[m]:
            raise GenError(f'{entry}: unexpected mode {m} NaN freedom {v!r}')
    loose = sorted(int(m) for m, v in nf.items() if v == 'loose')
    per_call = sorted(int(m) for m, v in nf.items() if v == 'per-call')
    return loose, per_call


def load_entries(rj):
    """The in-scope entries: file, definition span, NaN-freedom modes, `d` layout, status outputs,
    mnemonic and wave width."""
    out = {}
    sources = {}
    with open(os.path.join(ROOT, 'inventory', 'db', 'semantic_mapping.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            path, _, at = r.get('defined_at', '').rpartition(':')
            if not path.startswith(SRC) or path[len(SRC):] not in FILES:
                continue
            fn = path[len(SRC):]
            if fn not in sources:
                with open(os.path.join(rj, path[len(PREFIX):])) as src:
                    sources[fn] = src.read().split('\n')
            lines = sources[fn]
            s = int(at)
            if not re.search(r'\b' + r['entry'] + r'\(', lines[s - 1]):
                raise GenError(f'{r["entry"]}: {path}:{s} does not define it')
            k = s - 1
            while k < len(lines) and lines[k] != '}':
                k += 1
            if k == len(lines):
                raise GenError(f'{r["entry"]}: no closing brace after {path}:{s}')
            loose, per_call = freedom(r['entry'], r['modes'])
            outs = r['operands']['outputs']
            d = [o for o in outs if o['name'] == 'd']
            if len(d) != 1 or d[0]['role'] != 'vgpr_out':
                raise GenError(f'{r["entry"]}: expected one VGPR output d')
            status = [o['name'] for o in outs if o['name'] in STATUS]
            other = [o['name'] for o in outs if o['name'] not in STATUS and o['name'] != 'd']
            if len(status) > 1 or other not in ([], ['condition']) or \
                    (other == ['condition']) != (fn == 'div_scale.cpp'):
                raise GenError(f'{r["entry"]}: unexpected outputs {status + other}')
            out[r['entry']] = {
                'file': fn, 'span': [s, k + 1], 'loose': loose, 'perCall': per_call,
                'fmt': d[0]['nan_layout']['format'], 'regs': d[0]['write_extent'][0],
                'status': status, 'mnemonic': r['mnemonic'], 'wave': r['wave']}
    for fn in FILES:
        if not any(e['file'] == fn for e in out.values()):
            raise GenError(f'no inventory entry is defined in {SRC}{fn}')
    return out


HEADER = '''-- SPDX-License-Identifier: MIT
-- Generated by tools/gen/fp_fma_div_mirrors.py; do not edit (check with --check).
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Mixed
import RjArith.Amdgpu.Fp.Div

/-!
# FP FMA, division-helper and mixed-precision mirrors

Entry-point mirrors (declared in `rj_arith_fp.h`) of
- `src/fp/fma.cpp`: FP32 FMA, FMA_DX9_ZERO, FMAC, FMAC_DX9_ZERO, FMAMK and FMAAK (gfx11, gfx12);
- `src/fp/separately_rounded_mad.cpp`: MAD and MAD_LEGACY (and their gfx1010 forms);
- `src/fp/mixed_fma.cpp`, `mixed_mad.cpp`, `mixed_fma_gfx908.cpp`, `mixed_bf16.cpp`: the
  mixed-precision FMA_MIX/MAD_MIX forms (gfx11, gfx12, gfx908, gfx950, gfx1250 BF16);
- `src/fp/div_scale.cpp`, `div_fmas.cpp`, `div_fixup.cpp`: the division helpers (gfx11, gfx12,
  gfx942, gfx950, gfx1250).

Each in Wave32 and, where upstream has one, Wave64. The kernels are in the unit namespaces
`RjArith.Amdgpu.Fp.FmaFamily`, `RjArith.Amdgpu.Fp.Mixed` and `RjArith.Amdgpu.Fp.Div` (modules of the
same names) and the shared `RjArith.Amdgpu.Fp.fmaEntry`.

Every mirror returns `d` with the entry's element format (`inventory/db/semantic_mapping.jsonl`
`nan_layout`) and its other outputs: the status word (`trapsts`, `excp_flag_user` or `fp_status`,
ORed with the call's causes; unchanged where the entry never reports), DIV_SCALE's `condition`.
NaN freedom follows the inventory (`modes[m].nan_freedom`, docs/SPEC.md §3; `unknown` is exact):
the written elements of `d` are free in the entry's loose modes and, in its per-call modes, when
strict semantics (mode 2) reject the same call; every other call is bit-exact. The gfx950 DIV_FMAS,
DIV_FIXUP and MAD_MIX forms are per-call in mode 1 by the generator's cited `MODE1_OVERRIDES`.

Generated by `tools/gen/fp_fma_div_mirrors.py` from the inventory and the upstream sources.
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace FpFmaDiv

/-- Whether a call is NaN-free (docs/SPEC.md §3): its requested mode is one of the entry's `loose`
modes, or one of its `perCall` modes and strict semantics would reject the call (`strictRejects`,
which reruns the entry with `strictFlags`: the best-effort fallback).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-30 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def nanFree (loose perCall : List Nat) (flags : BitVec 64) (strictRejects : Unit → Bool) : Bool :=
  let mode := semanticsField flags
  loose.contains mode || (perCall.contains mode && strictRejects ())

/-- `flags` with its semantics replaced by bit-exact strict (mode 2).
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-30 @ e74d2436 -/
def strictFlags (flags : BitVec 64) : BitVec 64 := (flags &&& ~~~semanticsMask) ||| semStrict

/-- NaN freedom of a VGPR result: the written elements (`elems`) of the written lanes are free
when `free` holds (a NaN-free call), else nothing is free.
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:17-30 @ e74d2436
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)" -/
def writtenFree {n : Nat} (free : Bool) (written : BitVec n)
    (elems : Nat → Bool := fun _ => true) : Freedom n :=
  if free then Freedom.written written elems else Freedom.exact

/-- The `d` output: `r` VGPRs of element format `fmt` with freedom `free`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:74-80 @ e74d2436 -/
def dOut {n r : Nat} (fmt : ElemFormat) (free : Freedom n) (d : Vector (Vgpr n) r) : Output n :=
  .vgprs { name := "d", layout := ⟨fmt, r⟩, rep := d, free }

/-- Read the status words `names` of an entry that never writes them.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:436-441 @ e74d2436 -/
def readStatus (f : Frame) (names : List String) : Except RjError (List (String × BitVec 32)) :=
  names.mapM fun s => do return (s, ← f.word s 32)

/-- `d` followed by the unchanged status words.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:436-441 @ e74d2436 -/
def withStatus {n : Nat} (d : Output n) (status : List (String × BitVec 32)) : MirrorOut :=
  ⟨n, d :: status.map fun (name, old) => .status name old⟩

/-! ## Templates -/

/-- Mirror template of the Wave32 three-source FMA entries (`d`, `a`, `b`, `c`, never written
status words `status`): `d` is free on the lanes the call writes (`Fp.FmaFamily.dppWritten`) when
the call is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:131-155 @ e74d2436 -/
def fmaMirror32 (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 32
  let a ← f.vgpr "a" 32
  let b ← f.vgpr "b" 32
  let c ← f.vgpr "c" 32
  let r ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return withStatus (dOut .f32 (writtenFree free (Fp.FmaFamily.dppWritten exec inst a)) #v[r]) old

/-- Mirror template of the Wave64 three-source FMA entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:258-281 @ e74d2436 -/
def fmaMirror64 (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 64
  let a ← f.vgpr "a" 64
  let b ← f.vgpr "b" 64
  let c ← f.vgpr "c" 64
  let r ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return withStatus
    (dOut .f32 (writtenFree free (Fp.FmaFamily.dppWrittenWave64 exec inst a)) #v[r]) old

/-- Mirror template of the Wave32 FMAC entries (`d`, `a`, `b`; C is `d`).
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:330-342 @ e74d2436 -/
def fmacMirror32 (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 32
  let a ← f.vgpr "a" 32
  let b ← f.vgpr "b" 32
  let r ← run f.flags exec inst d a b
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b matches .error _
  return withStatus (dOut .f32 (writtenFree free (Fp.FmaFamily.dppWritten exec inst a)) #v[r]) old

/-- Mirror template of the Wave64 FMAC entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:392-404 @ e74d2436 -/
def fmacMirror64 (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 64
  let a ← f.vgpr "a" 64
  let b ← f.vgpr "b" 64
  let r ← run f.flags exec inst d a b
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b matches .error _
  return withStatus
    (dOut .f32 (writtenFree free (Fp.FmaFamily.dppWrittenWave64 exec inst a)) #v[r]) old

/-- Mirror template of the literal FMA entries on `n` lanes (`d`, `a`, `b`, the 32-bit `literal`;
no DPP): `d` is free on the EXEC lanes when the call is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/fp/fma.cpp:200-256 @ e74d2436 -/
def literalMirror (n : Nat) (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → BitVec 32 →
      Except RjError (Vgpr n)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let k ← f.word "literal" 32
  let r ← run f.flags exec inst d a b k
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b k matches .error _
  return withStatus (dOut .f32 (writtenFree free exec) #v[r]) old

/-- Mirror template of the separately rounded MAD entries on `n` lanes (`d`, `a`, `b`, `c`; no
DPP): `d` is free on the EXEC lanes when the call is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/fp/separately_rounded_mad.cpp:233-289 @ e74d2436 -/
def madMirror (n : Nat) (status : List String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec n → BitVec 64 → Vgpr n → Vgpr n → Vgpr n → Vgpr n →
      Except RjError (Vgpr n)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec n
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" n
  let a ← f.vgpr "a" n
  let b ← f.vgpr "b" n
  let c ← f.vgpr "c" n
  let r ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return withStatus (dOut .f32 (writtenFree free exec) #v[r]) old

/-- Mirror template of the Wave32 mixed entries (`d`, `a`, `b`, `c`): `d` with element format
`fmt` (FP32, or FP16/BF16 halves of which `dst` writes one), free on the written elements of the
lanes the call writes (DPP routes A, `Fp.FmaFamily.dppWritten`) when the call is NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:23-152 @ e74d2436 -/
def mixedMirror32 (fmt : ElemFormat) (dst : Fp.Mixed.MixedDst) (status : List String)
    (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vgpr 32 → Vgpr 32 → Vgpr 32 → Vgpr 32 →
      Except RjError (Vgpr 32)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 32
  let a ← f.vgpr "a" 32
  let b ← f.vgpr "b" 32
  let c ← f.vgpr "c" 32
  let r ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return withStatus
    (dOut fmt (writtenFree free (Fp.FmaFamily.dppWritten exec inst a) dst.written) #v[r]) old

/-- Mirror template of the Wave64 mixed entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/mixed_fma.cpp:154-179 @ e74d2436 -/
def mixedMirror64 (fmt : ElemFormat) (dst : Fp.Mixed.MixedDst) (status : List String)
    (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 → Vgpr 64 →
      Except RjError (Vgpr 64)) : Mirror := fun f => do
  let old ← readStatus f status
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgpr "d" 64
  let a ← f.vgpr "a" 64
  let b ← f.vgpr "b" 64
  let c ← f.vgpr "c" 64
  let r ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return withStatus
    (dOut fmt (writtenFree free (Fp.FmaFamily.dppWrittenWave64 exec inst a) dst.written) #v[r]) old

/-- Mirror template of the Wave32 DIV_SCALE entries (`d`, `condition`, `a`, `b`, `c`): `d` with
the EXEC lanes free when the call is NaN-free, and the condition mask.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:17-83 @ e74d2436 -/
def divScaleMirror32 (fmt : ElemFormat) (r : Nat) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
      Vector (Vgpr 32) r → Vector (Vgpr 32) r → Except RjError (Vector (Vgpr 32) r × BitVec 32)) :
    Mirror := fun f => do
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 32 r
  let a ← f.vgprs "a" 32 r
  let b ← f.vgprs "b" 32 r
  let c ← f.vgprs "c" 32 r
  let (out, condition) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return ⟨32, [dOut fmt (writtenFree free exec) out, Output.mask "condition" condition]⟩

/-- Mirror template of the Wave64 DIV_SCALE entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_scale.cpp:85-119 @ e74d2436 -/
def divScaleMirror64 (fmt : ElemFormat) (r : Nat) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vector (Vgpr 64) r → Vector (Vgpr 64) r →
      Vector (Vgpr 64) r → Vector (Vgpr 64) r → Except RjError (Vector (Vgpr 64) r × BitVec 64)) :
    Mirror := fun f => do
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 64 r
  let a ← f.vgprs "a" 64 r
  let b ← f.vgprs "b" 64 r
  let c ← f.vgprs "c" 64 r
  let (out, condition) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return ⟨64, [dOut fmt (writtenFree free exec) out, Output.mask "condition" condition]⟩

/-- Mirror template of the Wave32 DIV_FMAS entries (`d`, `a`, `b`, `c`, `condition`, status):
`d` with the EXEC lanes free when the call is NaN-free, and the status word ORed with the causes.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:90-167 @ e74d2436 -/
def fmasMirror32 (fmt : ElemFormat) (r : Nat) (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
      Vector (Vgpr 32) r → Vector (Vgpr 32) r → BitVec 32 →
      Except RjError (Vector (Vgpr 32) r × BitVec 32)) : Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 32 r
  let a ← f.vgprs "a" 32 r
  let b ← f.vgprs "b" 32 r
  let c ← f.vgprs "c" 32 r
  let condition ← f.word "condition" 32
  let (out, causes) ← run f.flags exec inst d a b c condition
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c condition matches .error _
  return ⟨32, [dOut fmt (writtenFree free exec) out, .status status (old ||| causes)]⟩

/-- Mirror template of the Wave64 DIV_FMAS entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fmas.cpp:169-206 @ e74d2436 -/
def fmasMirror64 (fmt : ElemFormat) (r : Nat) (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vector (Vgpr 64) r → Vector (Vgpr 64) r →
      Vector (Vgpr 64) r → Vector (Vgpr 64) r → BitVec 64 →
      Except RjError (Vector (Vgpr 64) r × BitVec 32)) : Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 64 r
  let a ← f.vgprs "a" 64 r
  let b ← f.vgprs "b" 64 r
  let c ← f.vgprs "c" 64 r
  let condition ← f.word "condition" 64
  let (out, causes) ← run f.flags exec inst d a b c condition
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c condition matches .error _
  return ⟨64, [dOut fmt (writtenFree free exec) out, .status status (old ||| causes)]⟩

/-- Mirror template of the Wave32 FP32/FP64 DIV_FIXUP entries (`d`, `a`, `b`, `c`, status).
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:83-222 @ e74d2436 -/
def fixupMirror32 (fmt : ElemFormat) (r : Nat) (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) r → Vector (Vgpr 32) r →
      Vector (Vgpr 32) r → Vector (Vgpr 32) r → Except RjError (Vector (Vgpr 32) r × BitVec 32)) :
    Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 32 r
  let a ← f.vgprs "a" 32 r
  let b ← f.vgprs "b" 32 r
  let c ← f.vgprs "c" 32 r
  let (out, causes) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return ⟨32, [dOut fmt (writtenFree free exec) out, .status status (old ||| causes)]⟩

/-- Mirror template of the Wave64 FP32/FP64 DIV_FIXUP entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:224-276 @ e74d2436 -/
def fixupMirror64 (fmt : ElemFormat) (r : Nat) (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vector (Vgpr 64) r → Vector (Vgpr 64) r →
      Vector (Vgpr 64) r → Vector (Vgpr 64) r → Except RjError (Vector (Vgpr 64) r × BitVec 32)) :
    Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 64 r
  let a ← f.vgprs "a" 64 r
  let b ← f.vgprs "b" 64 r
  let c ← f.vgprs "c" 64 r
  let (out, causes) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  return ⟨64, [dOut fmt (writtenFree free exec) out, .status status (old ||| causes)]⟩

/-- The FP16 half a DIV_FIXUP writes: element 1 with HIGH_D, else element 0.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:209-211 @ e74d2436 -/
def fixupHalfWritten (inst : BitVec 64) (e : Nat) : Bool :=
  e == (if inst &&& aluHighD != 0 then 1 else 0)

/-- Mirror template of the Wave32 FP16 DIV_FIXUP entries: DPP routes A
(`Fp.FmaFamily.dppWritten`); only the HIGH_D half of the written lanes is free when the call is
NaN-free.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:83-222 @ e74d2436 -/
def fixupHalfMirror32 (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 32 → BitVec 64 → Vector (Vgpr 32) 1 → Vector (Vgpr 32) 1 →
      Vector (Vgpr 32) 1 → Vector (Vgpr 32) 1 → Except RjError (Vector (Vgpr 32) 1 × BitVec 32)) :
    Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 32
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 32 1
  let a ← f.vgprs "a" 32 1
  let b ← f.vgprs "b" 32 1
  let c ← f.vgprs "c" 32 1
  let (out, causes) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  let fr := writtenFree free (Fp.FmaFamily.dppWritten exec inst a[0]) (fixupHalfWritten inst)
  return ⟨32, [dOut .f16 fr out, .status status (old ||| causes)]⟩

/-- Mirror template of the Wave64 FP16 DIV_FIXUP entries.
Upstream: emulation/rocjitsu/lib/arith/src/fp/div_fixup.cpp:224-276 @ e74d2436 -/
def fixupHalfMirror64 (status : String) (loose perCall : List Nat)
    (run : BitVec 64 → BitVec 64 → BitVec 64 → Vector (Vgpr 64) 1 → Vector (Vgpr 64) 1 →
      Vector (Vgpr 64) 1 → Vector (Vgpr 64) 1 → Except RjError (Vector (Vgpr 64) 1 × BitVec 32)) :
    Mirror := fun f => do
  let old ← f.word status 32
  let exec ← f.exec 64
  let inst ← f.instructionFlags
  let d ← f.vgprs "d" 64 1
  let a ← f.vgprs "a" 64 1
  let b ← f.vgprs "b" 64 1
  let c ← f.vgprs "c" 64 1
  let (out, causes) ← run f.flags exec inst d a b c
  let free := nanFree loose perCall f.flags fun _ =>
    run (strictFlags f.flags) exec inst d a b c matches .error _
  let fr := writtenFree free (Fp.FmaFamily.dppWrittenWave64 exec inst a[0]) (fixupHalfWritten inst)
  return ⟨64, [dOut .f16 fr out, .status status (old ||| causes)]⟩

end FpFmaDiv

open FpFmaDiv

'''


def parse(name):
    m = re.fullmatch(r'rj_arith_v_(\w+?)_w(32|64)(?:_(gfx\w+))?', name)
    if not m:
        raise GenError('unparsable entry name ' + name)
    return m.group(1), m.group(2) == '64', m.group(3) or ''


def rdna_target(suffix, name):
    if suffix == '':
        return '.gfx11'
    if suffix == 'gfx12':
        return '.gfx12'
    raise GenError(f'{name}: unexpected target {suffix}')


def status_list(info):
    return '[' + ', '.join(f'"{s}"' for s in info['status']) + ']'


def one_status(name, info):
    if len(info['status']) != 1:
        raise GenError(f'{name}: expected one status output')
    return f'"{info["status"][0]}"'


def fma_kernel(name, info):
    op, w64, suffix = parse(name)
    t = rdna_target(suffix, name)
    st = status_list(info)
    if op in ('fma_f32', 'fma_dx9_zero_f32'):
        dx9 = op == 'fma_dx9_zero_f32'
        if w64:
            k = f'Fp.FmaFamily.fmaEntryWave64 {t} {"true" if dx9 else "false"}'
        elif dx9:
            k = f'Fp.FmaFamily.fmaDx9Entry {t}'
        else:
            k = f'Fp.fmaEntry {t}'
        return f'fmaMirror{"64" if w64 else "32"} {st}', k
    if op == 'fmac_f32':
        return f'fmacMirror{"64" if w64 else "32"} {st}', \
            f'Fp.FmaFamily.fmacEntry{"Wave64" if w64 else ""} {t}'
    if op == 'fmac_dx9_zero_f32' and suffix == '':
        return f'fmacMirror{"64" if w64 else "32"} {st}', \
            f'Fp.FmaFamily.fmacDx9Entry{"Wave64" if w64 else ""}'
    if op in ('fmamk_f32', 'fmaak_f32'):
        mk = 'true' if op == 'fmamk_f32' else 'false'
        return f'literalMirror {64 if w64 else 32} {st}', \
            f'Fp.FmaFamily.literalFmaEntry{"Wave64" if w64 else ""} {mk} {t}'
    raise GenError('unmapped ' + name)


def mad_kernel(name, info):
    op, w64, suffix = parse(name)
    legacy = {'mad_f32': 'false', 'mad_legacy_f32': 'true'}.get(op)
    if legacy is None or suffix not in ('', 'gfx1010'):
        raise GenError('unmapped ' + name)
    run = 'madRunGfx1010' if suffix == 'gfx1010' else 'madRun'
    return f'madMirror {64 if w64 else 32} {status_list(info)}', f'Fp.FmaFamily.{run} {legacy}'


MIXED_DST = {'mix_f32': '.float', 'mixlo_f16': '.low', 'mixhi_f16': '.high',
             'mix_f32_bf16': '.float', 'mixlo_bf16': '.low', 'mixhi_bf16': '.high'}


def mixed_kernel(name, info):
    op, w64, suffix = parse(name)
    m = re.fullmatch(r'(fma|mad)_(\w+)', op)
    if not m or m.group(2) not in MIXED_DST:
        raise GenError('unmapped ' + name)
    form, dst = m.group(1), MIXED_DST[m.group(2)]
    W = 'Wave64' if w64 else ''
    f = info['file']
    if f == 'mixed_fma.cpp' and form == 'fma':
        k = f'Fp.Mixed.mixedFmaEntry{W} {dst} {rdna_target(suffix, name)}'
    elif f == 'mixed_mad.cpp' and form == 'mad' and suffix == '':
        k = f'Fp.Mixed.mixedMadRun {dst}'
    elif f == 'mixed_mad.cpp' and form == 'mad' and suffix == 'gfx950':
        k = f'Fp.Mixed.mixedMadGfx950 {dst} (Fp.Mixed.mixedFmaEntry{W} {dst} .gfx11)'
    elif f == 'mixed_fma_gfx908.cpp' and form == 'mad' and suffix == 'gfx908':
        k = f'Fp.Mixed.mixedFmaGfx908 {dst}'
    elif f == 'mixed_bf16.cpp' and form == 'fma' and not w64 and suffix == '':
        k = f'Fp.Mixed.mixedBf16 {dst}'
    else:
        raise GenError('unmapped ' + name)
    return (f'mixedMirror{"64" if w64 else "32"} .{info["fmt"]} {dst} {status_list(info)}', k)


def div_kernel(name, info):
    op, w64, suffix = parse(name)
    W = 'Wave64' if w64 else ''
    w = '64' if w64 else '32'
    fmt, regs = info['fmt'], info['regs']
    m = re.fullmatch(r'div_(scale|fmas|fixup)_(legacy_)?(f16|f32|f64)', op)
    if not m or m.group(3) != fmt or (m.group(2) and (m.group(1) != 'fixup' or fmt != 'f16')):
        raise GenError('unmapped ' + name)
    kind = m.group(1)
    if kind == 'scale':
        if suffix in ('', 'gfx12'):
            k = f'Fp.Div.divScaleEntry{W} .{fmt} {"true" if suffix == "" else "false"}'
        elif suffix == 'gfx942':
            k = f'Fp.Div.divScaleCdnaEntry{W} .{fmt}'
        elif suffix == 'gfx950':
            k = f'Fp.Div.divScaleGfx950Entry{W} .{fmt}'
        else:
            raise GenError('unmapped ' + name)
        return f'divScaleMirror{w} .{fmt} {regs}', k
    if kind == 'fmas':
        native = 'Fp.Div.divNativeF32' if fmt == 'f32' else 'Fp.Div.divNativeF64'
        if suffix in ('', 'gfx12'):
            rd = 'true' if suffix == '' else 'false'
            k = f'Fp.Div.divFmasEntry{W} .{fmt} {rd} ({native} {rd})'
        elif suffix in ('gfx942', 'gfx1250'):
            rd = 'true' if suffix == 'gfx942' else 'false'
            k = f'Fp.Div.divFmasCdnaEntry{W} .{fmt} {rd} ({native} {rd})'
        elif suffix == 'gfx950':
            k = f'Fp.Div.divFmasGfx950Entry{W} .{fmt} ({native} true)'
        else:
            raise GenError('unmapped ' + name)
        return f'fmasMirror{w} .{fmt} {regs} {one_status(name, info)}', k
    legacy = bool(m.group(2))
    if fmt == 'f16':
        if suffix == 'gfx950':
            k = f'Fp.Div.fixupGfx950HalfEntry{W}'
        elif suffix == 'gfx12' and not legacy:
            k = 'Fp.Div.fixupGfx12Half'
            if w64:
                k = f'Fp.Div.fixupGfx12Wave64 true {k}'
        elif suffix == '' and not legacy:
            k = 'Fp.Div.fixupGfx11Half'
            if w64:
                k = f'Fp.Div.fixupWave64 {k}'
        elif suffix in ('gfx942', 'gfx1250') or (suffix == '' and legacy):
            k = f'Fp.Div.fixupCdna .f16 {"false" if suffix == "gfx1250" else "true"}'
            if w64:
                k = f'Fp.Div.fixupWave64 ({k})'
        else:
            raise GenError('unmapped ' + name)
        return f'fixupHalfMirror{w} {one_status(name, info)}', k
    if suffix == 'gfx12':
        k = f'Fp.Div.fixupGfx12Wide .{fmt}'
        if w64:
            k = f'Fp.Div.fixupGfx12Wave64 false ({k})'
    else:
        if suffix == '':
            k = f'Fp.Div.fixupGfx11Wide .{fmt}'
        elif suffix in ('gfx942', 'gfx1250'):
            k = f'Fp.Div.fixupCdna .{fmt} {"false" if suffix == "gfx1250" else "true"}'
        elif suffix == 'gfx950':
            k = f'Fp.Div.fixupGfx950Wide .{fmt}'
        else:
            raise GenError('unmapped ' + name)
        if w64:
            k = f'Fp.Div.fixupWave64 ({k})'
    return f'fixupMirror{w} .{fmt} {regs} {one_status(name, info)}', k


KERNELS = {'fma.cpp': fma_kernel, 'separately_rounded_mad.cpp': mad_kernel,
           'mixed_fma.cpp': mixed_kernel, 'mixed_mad.cpp': mixed_kernel,
           'mixed_fma_gfx908.cpp': mixed_kernel, 'mixed_bf16.cpp': mixed_kernel,
           'div_scale.cpp': div_kernel, 'div_fmas.cpp': div_kernel, 'div_fixup.cpp': div_kernel}


def target(name, info):
    suffix = parse(name)[2]
    if suffix:
        return suffix
    if info['file'] == 'mixed_bf16.cpp':
        return 'gfx1250'
    if info['file'] in ('separately_rounded_mad.cpp', 'mixed_mad.cpp') or 'legacy' in name:
        return None
    return 'gfx11'


def lean_list(xs):
    return '[' + ', '.join(str(x) for x in xs) + ']'


def wrap_call(head, args, kernel):
    """`head args (kernel)` as one line, or the kernel on its own (possibly split) line."""
    arg = f'({kernel})' if ' ' in kernel else kernel
    one = f'  {head} {args} {arg}'
    if len(one) <= 100:
        return one
    line2 = f'    {arg}'
    if len(line2) <= 100:
        return f'  {head} {args}\n{line2}'
    fn, rest = kernel.split(' ', 1)
    return f'  {head} {args}\n    ({fn}\n      {rest})'


def emit(name, info):
    builder, kernel = KERNELS[info['file']](name, info)
    head, _, rest = builder.partition(' ')
    args = f'{rest} {lean_list(info["loose"])} {lean_list(info["perCall"])}'.strip()
    rules = []
    if info['loose']:
        ms = info['loose']
        rules.append(('loose in mode ' if len(ms) == 1 else 'loose in modes ') +
                     ', '.join(map(str, ms)))
    if info['perCall']:
        rules.append('per call in mode ' + ', '.join(map(str, info['perCall'])))
    tgt = target(name, info)
    where = f', {tgt}' if tgt else ''
    text = textwrap.fill(f'/-- `{info["mnemonic"].upper()}`{where}, Wave{info["wave"]}: '
                         f'`{kernel}`; NaN-free: {"; ".join(rules)}.', 100,
                         break_on_hyphens=False, break_long_words=False)
    s, e = info['span']
    doc = text + f'\nUpstream: {SRC}{info["file"]}:{s}-{e} @ e74d2436 -/'
    return doc + f'\ndef {name} : Mirror :=\n' + wrap_call(head, args, kernel) + '\n'


def generate(rj):
    entries = load_entries(rj)
    order = sorted(entries, key=lambda n: (FILES.index(entries[n]['file']), entries[n]['span'][0]))
    parts = [HEADER, '\n'.join(emit(n, entries[n]) for n in order)]
    spans = []
    for fn in FILES:
        ss = [entries[n]['span'] for n in order if entries[n]['file'] == fn]
        spans.append(f'Upstream: {SRC}{fn}:{min(s for s, _ in ss)}-{max(e for _, e in ss)} '
                     '@ e74d2436')
    parts.append('\nnamespace FpFmaDiv\n\n'
                 '/-- Every FP FMA, division-helper and mixed-precision mirror, by upstream name.\n'
                 + '\n'.join(spans) + ' -/\n'
                 'def registry : List (String × Mirror) := mirrors% [\n')
    parts.append(',\n'.join('    ' + n for n in order) + ']\n\nend FpFmaDiv\n\nend RjArith.Api\n')
    return ''.join(parts), len(order)


def usage(msg):
    print(f'fp_fma_div_mirrors: {msg}', file=sys.stderr)
    print(__doc__.split('Usage: ', 1)[1].split('Exit status')[0], file=sys.stderr)
    sys.exit(2)


def main(argv):
    check, root, pos = False, ROOT, []
    i = 0
    while i < len(argv):
        if argv[i] == '--check':
            check = True
        elif argv[i] == '--root':
            if i + 1 >= len(argv):
                usage('--root needs a directory')
            root = argv[i + 1]
            i += 1
        elif argv[i].startswith('-'):
            usage(f'unknown option {argv[i]}')
        else:
            pos.append(argv[i])
        i += 1
    if len(pos) != 1:
        usage('expected RJ_DIR')
    rj = pos[0]
    if not os.path.isdir(os.path.join(rj, 'lib', 'arith')):
        usage(f'{rj} is not emulation/rocjitsu of a rocm-systems checkout')
    try:
        text, count = generate(rj)
    except (OSError, KeyError, AttributeError, IndexError, GenError) as e:
        print(f'fp_fma_div_mirrors: {e!r}', file=sys.stderr)
        sys.exit(2)
    target_path = os.path.join(root, OUT)
    if check:
        if not os.path.exists(target_path):
            print(f'fp_fma_div_mirrors: {OUT} is missing', file=sys.stderr)
            sys.exit(1)
        with open(target_path) as f:
            old = f.read()
        if old != text:
            sys.stdout.writelines(difflib.unified_diff(
                old.splitlines(True), text.splitlines(True), f'a/{OUT}', f'b/{OUT}'))
            print(f'fp_fma_div_mirrors: {OUT} differs from the generator output', file=sys.stderr)
            sys.exit(1)
        print(f'fp_fma_div_mirrors: {OUT} is up to date ({count} mirrors)')
        return
    with open(target_path, 'w') as f:
        f.write(text)
    print(f'fp_fma_div_mirrors: wrote {count} mirrors to {OUT}')


if __name__ == '__main__':
    main(sys.argv[1:])
