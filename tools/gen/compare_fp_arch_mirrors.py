#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/CompareFpArch.lean, the 672 mirrors of the architecture-specific floating
compares, from the pinned upstream sources emulation/rocjitsu/lib/arith/src/compare/
float_compare_{gfx1150,gfx950,gfx10,gfx908,half_gfx10}.cpp.

Every entry point there is one of four bodies, which the generator checks word for word (after
whitespace normalisation) before taking its template arguments:
  gfx10, half_gfx10, gfx908
      return rocjitsu::arith::compare_with_signaling_clamp[<true>](flags, ..., trapsts,
                                                                    NUMERIC, UNORDERED);
  gfx1150
      return compare_gfx1150<Bits, Lanes, UNORDERED, CLASSIFY>(flags, ..., trapsts, NUMERIC);
  gfx950 (relational)
      return compare_relational_gfx950(flags, ..., trapsts, NUMERIC_gfx12);
  gfx950 (F, T)
      return compare_constant_gfx950<Bits, Lanes>(flags, ..., trapsts, NUMERIC);
NUMERIC must be the entry's own unsuffixed comparator (`_gfx12` for gfx950 relational forms),
UNORDERED and CLASSIFY the unsuffixed `v_cmp_u` and `v_cmp_class` of the same width and wave;
`<true>` (`Constant`) and the gfx950 constant template must hold exactly for F and T (gfx908 never
uses `<true>`). Entry names must agree with the arguments (wave, width, predicate, file), and the
inventory (REPO/inventory/db/semantic_mapping.jsonl) must give every entry the outputs `d` and
`trapsts` with `nan_layout.format` "int" (the mirrors write exact integer words) and exactly the
modes 0, 1, 2, 3 and 7 with the `nan_freedom` of NAN_FREEDOM (a missing or extra mode or any
other value is an error). The generator writes one mirror per entry (a `CompareFpArch` builder at
the template arguments, cited with the entry's definition lines), the per-entry `_eq` theorems
and the registry, in source order (gfx1150, gfx950, gfx10, gfx908, half_gfx10). The pinned short
commit comes from inventory/upstream.lock.json.

Usage: compare_fp_arch_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/CompareFpArch.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository); the inventory is read from it
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or upstream
errors.
"""
import difflib
import json
import os
import re
import sys
import textwrap

DIR = 'emulation/rocjitsu/lib/arith/src/compare'
GFX1150_SRC = f'{DIR}/float_compare_gfx1150.cpp'
GFX950_SRC = f'{DIR}/float_compare_gfx950.cpp'
GFX10_SRC = f'{DIR}/float_compare_gfx10.cpp'
GFX908_SRC = f'{DIR}/float_compare_gfx908.cpp'
HALF_SRC = f'{DIR}/float_compare_half_gfx10.cpp'
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h'
OUT = os.path.join('RjArith', 'Api', 'CompareFpArch.lean')
# Per source: entry count, architecture suffix, widths, wave sizes.
SOURCES = {GFX1150_SRC: (192, 'gfx1150', ('16', '32', '64'), ('32', '64')),
           GFX950_SRC: (192, 'gfx950', ('16', '32', '64'), ('32', '64')),
           GFX10_SRC: (128, 'gfx10', ('32', '64'), ('32', '64')),
           GFX908_SRC: (96, 'gfx908', ('16', '32', '64'), ('64',)),
           HALF_SRC: (64, 'gfx10', ('16',), ('32', '64'))}
ENTRIES = sum(v[0] for v in SOURCES.values())

# Mnemonic predicate -> (Lean constructor, what the mask holds, as the unsuffixed entries say).
PRED = {'f': ('alwaysFalse', 'false'), 'lt': ('less', 'a < b'), 'eq': ('equal', 'a == b'),
        'le': ('lessEqual', 'a <= b'), 'gt': ('greater', 'a > b'),
        'lg': ('notEqual', 'ordered and a != b'), 'ge': ('greaterEqual', 'a >= b'),
        'o': ('ordered', 'both operands ordered'), 'u': ('unordered', 'either operand NaN'),
        'nge': ('notGreaterEqual', 'not (a >= b)'),
        'nlg': ('notLessGreater', 'unordered or a == b'), 'ngt': ('notGreater', 'not (a > b)'),
        'nle': ('notLessEqual', 'not (a <= b)'),
        'neq': ('notEqualUnordered', 'unordered or a != b'), 'nlt': ('notLess', 'not (a < b)'),
        't': ('alwaysTrue', 'true')}
WIDTH = {'16': '.b16', '32': '.b32', '64': '.b64'}
NAME = re.compile(r'rj_arith_v_(cmpx?)_([a-z]+)_f(16|32|64)_w(32|64)_(gfx1150|gfx950|gfx10|gfx908)$')
ARGS = 'flags, exec_mask, instruction_flags, d, a, b, trapsts'
# The inventory `nan_freedom` of each semantics mode (None: absent). The outputs are exact integer
# words (masks, status words), so no mode frees anything: mode 0 `loose` frees no integer word, and
# a missing or extra mode or any other value is an inventory change to review.
NAN_FREEDOM = {'0': ('loose',), '1': ('none', None), '2': ('none', None), '3': ('none', None),
               '7': ('none', None)}

# Everything before the per-entry mirrors. @...@ placeholders are filled in by generate().
HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Api.CompareFp
import RjArith.Amdgpu.Compare.Arch

/-!
Entry-point mirrors of the architecture-specific floating compares (`rj_arith_compare.h`): the
@ENTRIES@ V_CMP/V_CMPX entry points (sixteen predicates including F and T) of
`float_compare_gfx1150.cpp` and `float_compare_gfx950.cpp` (F16/F32/F64), `float_compare_gfx10.cpp`
(F32/F64) and `float_compare_half_gfx10.cpp` (F16), Wave32 and Wave64, and
`float_compare_gfx908.cpp` (F16/F32/F64, Wave64). Each entry's body is one adapter template call,
so each mirror is a `CompareFpArch` builder at the template arguments (`_eq` theorems below); the
kernels are in `RjArith.Amdgpu.Compare` (`Arch.lean`).

`d` is one exact integer word in every mode (lane masks carry no NaN freedom), and so is
`trapsts`, which receives ORed causes: gfx908/gfx10 INVALID in Compatibility with CLAMP (gfx10 F/T
also in strict with FP status), gfx1150 INVALID in Compatibility with `DX10_CLAMP_OFF`, gfx950
the strict-with-FP-status causes (Compatibility resolves to that mode) with `DX10_CLAMP_OFF`. The
CMPX entry points are the CMP entry points; their `d` is the replacement EXEC mask, which the VM
writes to EXEC.

Generated by `tools/gen/compare_fp_arch_mirrors.py` from the five sources; regenerate instead of
editing (`--check` compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith

namespace CompareFpArch

/-- A gfx908/gfx10 Wave32 compare at `(Bits, Predicate)`, `constant` for the gfx10 F/T forms
(`compare_with_signaling_clamp<true>`): `signalingClampWave32`, whose causes are ORed into
`trapsts`.
Upstream: @GFX10_SRC@:@S32@ @ @SHA@ -/
def signalingMirrorWave32 (constant : Bool) (w : Int.Width) (p : ComparePredicate) : Mirror :=
  fun f => do
    let s ← f.word "trapsts" 32
    let r ← Amdgpu.Compare.signalingClampWave32 constant w p f.flags (← f.instructionFlags)
      (← f.exec 32) (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
    return CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)

/-- A gfx908/gfx10 Wave64 compare at `(Bits, Predicate)`: `signalingClampWave64`, whose causes are
ORed into `trapsts`.
Upstream: @GFX908_SRC@:@S64@ @ @SHA@ -/
def signalingMirrorWave64 (constant : Bool) (w : Int.Width) (p : ComparePredicate) : Mirror :=
  fun f => do
    let s ← f.word "trapsts" 32
    let r ← Amdgpu.Compare.signalingClampWave64 constant w p f.flags (← f.instructionFlags)
      (← f.exec 64) (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
    return CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)

/-- A gfx1150 Wave32 compare at `(Bits, Predicate)`: `compareGfx1150Wave32`, whose causes are ORed
into `trapsts`.
Upstream: @GFX1150_SRC@:@G32@ @ @SHA@ -/
def gfx1150MirrorWave32 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.compareGfx1150Wave32 w p f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
  return CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)

/-- A gfx1150 Wave64 compare at `(Bits, Predicate)`: `compareGfx1150Wave64`, whose causes are ORed
into `trapsts`.
Upstream: @GFX1150_SRC@:@G64@ @ @SHA@ -/
def gfx1150MirrorWave64 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.compareGfx1150Wave64 w p f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
  return CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)

/-- A gfx950 Wave32 relational compare at `(Bits, Predicate)`: `compareGfx950Wave32`, whose causes
are ORed into `trapsts`.
Upstream: @GFX950_SRC@:@R32@ @ @SHA@ -/
def gfx950MirrorWave32 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.compareGfx950Wave32 w p f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
  return CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)

/-- A gfx950 Wave64 relational compare at `(Bits, Predicate)`: `compareGfx950Wave64`, whose causes
are ORed into `trapsts`.
Upstream: @GFX950_SRC@:@R64@ @ @SHA@ -/
def gfx950MirrorWave64 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.compareGfx950Wave64 w p f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
  return CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)

/-- A gfx950 Wave32 F (`value = false`) or T compare at `Bits`: `constantGfx950Wave32`, whose
causes are ORed into `trapsts`.
Upstream: @GFX950_SRC@:@K32@ @ @SHA@ -/
def gfx950ConstantMirrorWave32 (value : Bool) (w : Int.Width) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.constantGfx950Wave32 value w f.flags (← f.instructionFlags)
    (← f.exec 32) (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
  return CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)

/-- A gfx950 Wave64 F or T compare at `Bits`: `constantGfx950Wave64`, whose causes are ORed into
`trapsts`.
Upstream: @GFX950_SRC@:@K64@ @ @SHA@ -/
def gfx950ConstantMirrorWave64 (value : Bool) (w : Int.Width) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let r ← Amdgpu.Compare.constantGfx950Wave64 value w f.flags (← f.instructionFlags)
    (← f.exec 64) (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
  return CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)

/-! On complete frames each builder is the kernel, its causes ORed into `trapsts`. -/

theorem signalingMirrorWave32_eq (constant : Bool) (w : Int.Width) (p : ComparePredicate)
    (flags inst : BitVec 64) (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    signalingMirrorWave32 constant w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.signalingClampWave32 constant w p flags inst exec a b := by
  frame_simp [signalingMirrorWave32]

theorem signalingMirrorWave64_eq (constant : Bool) (w : Int.Width) (p : ComparePredicate)
    (flags inst : BitVec 64) (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    signalingMirrorWave64 constant w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.signalingClampWave64 constant w p flags inst exec a b := by
  frame_simp [signalingMirrorWave64]

theorem gfx1150MirrorWave32_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    gfx1150MirrorWave32 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.compareGfx1150Wave32 w p flags inst exec a b := by
  frame_simp [gfx1150MirrorWave32]

theorem gfx1150MirrorWave64_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    gfx1150MirrorWave64 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.compareGfx1150Wave64 w p flags inst exec a b := by
  frame_simp [gfx1150MirrorWave64]

theorem gfx950MirrorWave32_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    gfx950MirrorWave32 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.compareGfx950Wave32 w p flags inst exec a b := by
  frame_simp [gfx950MirrorWave32]

theorem gfx950MirrorWave64_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    gfx950MirrorWave64 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.compareGfx950Wave64 w p flags inst exec a b := by
  frame_simp [gfx950MirrorWave64]

theorem gfx950ConstantMirrorWave32_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    gfx950ConstantMirrorWave32 value w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 32 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.constantGfx950Wave32 value w flags inst exec a b := by
  frame_simp [gfx950ConstantMirrorWave32]

theorem gfx950ConstantMirrorWave64_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    gfx950ConstantMirrorWave64 value w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun r => CompareFp.statusOut 64 r.1 "trapsts" (s ||| r.2)) <$>
        Amdgpu.Compare.constantGfx950Wave64 value w flags inst exec a b := by
  frame_simp [gfx950ConstantMirrorWave64]

end CompareFpArch
'''


def fail(msg):
    print(f'compare_fp_arch_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def norm(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text.replace('( ', '(').replace(' )', ')')


def read(rj, src):
    path = os.path.join(rj, src[len('emulation/rocjitsu/'):])
    try:
        with open(path) as f:
            return f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')


def definitions(rj, src):
    """(name, first line, last line, signature, body) per entry definition."""
    lines = read(rj, src)
    out = []
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: no closing brace after {src}:{i + 1}')
        text = norm(' '.join(lines[i:j + 1]))
        sig, sep, body = text.partition(') { ')
        if not sep:
            fail(f'{m.group(1)}: unexpected signature at {src}:{i + 1}')
        out.append((m.group(1), i + 1, j + 1, sig + ')', '{ ' + body))
    if len(out) != SOURCES[src][0]:
        fail(f'expected {SOURCES[src][0]} entry points in {src}, found {len(out)}')
    return out


def parse(rj):
    """Per entry: (name, src, first, last, kind, (cmp, pred, bits, wave, arch)), in source order.
    kind: 'signal', 'signal-const' (`<true>`), 'gfx1150', 'gfx950', 'gfx950-const'."""
    entries = []
    for src, (_, arch, widths, waves) in SOURCES.items():
        for name, s, e, sig, body in definitions(rj, src):
            n = NAME.match(name)
            if not n or n.group(5) != arch or n.group(2) not in PRED:
                fail(f'{name} ({src}:{s}): not a {arch} floating compare name')
            cmp_, pred, bits, wave = n.group(1), n.group(2), n.group(3), n.group(4)
            if bits not in widths or wave not in waves:
                fail(f'{name} ({src}:{s}): width or wave outside {src}')
            if ('uint64_t exec_mask' if wave == '64' else 'uint32_t exec_mask') not in sig:
                fail(f'{name} ({src}:{s}): name disagrees with its EXEC type')
            unsuffixed = name[:-len('_' + arch)]
            unordered = f'rj_arith_v_cmp_u_f{bits}_w{wave}'
            constant = pred in ('f', 't')
            kind = None
            if src == GFX1150_SRC:
                m = re.fullmatch(r'\{ return compare_gfx1150<(16|32|64), (32|64), (rj_arith_\w+), '
                                 r'(rj_arith_\w+)>\(' + re.escape(ARGS) + r', (rj_arith_\w+)\); \}',
                                 body)
                if m:
                    kind = 'gfx1150'
                    ok = m.groups() == (bits, wave, unordered,
                                        f'rj_arith_v_cmp_class_f{bits}_w{wave}', unsuffixed)
            elif src == GFX950_SRC:
                m = re.fullmatch(r'\{ return compare_relational_gfx950\(' + re.escape(ARGS) +
                                 r', (rj_arith_\w+)\); \}', body)
                if m:
                    kind = 'gfx950'
                    ok = not constant and m.group(1) == unsuffixed + '_gfx12'
                m = m or re.fullmatch(r'\{ return compare_constant_gfx950<(16|32|64), (32|64)>\(' +
                                      re.escape(ARGS) + r', (rj_arith_\w+)\); \}', body)
                if m and kind is None:
                    kind = 'gfx950-const'
                    ok = constant and m.groups() == (bits, wave, unsuffixed)
            else:
                m = re.fullmatch(r'\{ return rocjitsu::arith::compare_with_signaling_clamp(<true>)?'
                                 r'\(' + re.escape(ARGS) + r', (rj_arith_\w+), (rj_arith_\w+)\); \}',
                                 body)
                if m:
                    kind = 'signal-const' if m.group(1) else 'signal'
                    # gfx10 F/T are `Constant`; gfx908 keeps the default for every predicate.
                    ok = (bool(m.group(1)) == (constant and src != GFX908_SRC)
                          and m.group(2) == unsuffixed and m.group(3) == unordered)
            if kind is None:
                fail(f'{name}: unexpected definition at {src}:{s}')
            if not ok:
                fail(f'{name} ({src}:{s}): name disagrees with its body')
            entries.append((name, src, s, e, kind, (cmp_, pred, bits, wave, arch)))
    return entries


def ranges(rj, names):
    """Comma-separated `first-last` ranges of rj_arith_compare.h covering the declarations of
    `names`, split where a declaration of another entry intervenes."""
    lines = read(rj, HEADER_SRC)
    spans, i = [], 0
    while i < len(lines):
        m = re.match(r'int (rj_arith_\w+)\(', lines[i])
        if not m:
            i += 1
            continue
        j = i
        while j < len(lines) and not lines[j].rstrip().endswith(';'):
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: unterminated declaration at {HEADER_SRC}:{i + 1}')
        spans.append((m.group(1), i + 1, j + 1))
        i = j + 1
    wanted = set(names)
    declared = {n for n, _, _ in spans}
    missing = sorted(wanted - declared)
    if missing:
        fail(f'not declared in {HEADER_SRC}: {", ".join(missing[:3])}')
    out, cur = [], None
    for n, s, e in spans:
        if n in wanted:
            cur = [s, e] if cur is None else [cur[0], e]
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return ','.join(f'{s}-{e}' for s, e in out)


def nan_freedom(name, row):
    """Check the `nan_freedom` of every semantics mode of an inventory row against NAN_FREEDOM."""
    modes = row.get('modes')
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        fail(f'{name}: inventory modes {sorted(modes) if isinstance(modes, dict) else modes!r}, '
             f'expected {sorted(NAN_FREEDOM)}')
    for m, allowed in NAN_FREEDOM.items():
        v = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or v not in allowed:
            fail(f'{name}: mode {m} nan_freedom {v!r}, expected one of '
                 f'{", ".join("absent" if a is None else a for a in allowed)} (the mirrors '
                 'write exact integer words)')


def check_inventory(repo, names):
    """The inventory (inventory/db/semantic_mapping.jsonl) must give every entry exactly the
    outputs `d` and `trapsts`, both with `nan_layout.format` "int", and the NaN freedom of
    NAN_FREEDOM: the mirrors return them as exact integer words (no NaN freedom)."""
    path = os.path.join(repo, 'inventory', 'db', 'semantic_mapping.jsonl')
    wanted, rows = set(names), {}
    try:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('entry') in wanted:
                    rows[r['entry']] = r
    except (OSError, ValueError) as e:
        fail(f'cannot read {path}: {e}')
    for name in names:
        if name not in rows:
            fail(f'{name}: missing from {path}')
        nan_freedom(name, rows[name])
        outs = {o.get('name'): o for o in rows[name].get('operands', {}).get('outputs', [])}
        if set(outs) != {'d', 'trapsts'}:
            fail(f'{name}: inventory outputs {sorted(outs)} are not d and trapsts')
        for o in ('d', 'trapsts'):
            fmt = (outs[o].get('nan_layout') or {}).get('format')
            if fmt != 'int':
                fail(f'{name}: inventory nan_layout of {o} is {fmt!r}, not "int" '
                     '(the mirrors write exact integer words)')


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def builder(kind, args):
    _, pred, bits, wave, _ = args
    ctor = PRED[pred][0]
    if kind in ('signal', 'signal-const'):
        return (f'CompareFpArch.signalingMirrorWave{wave} {str(kind == "signal-const").lower()} '
                f'{WIDTH[bits]} .{ctor}')
    if kind == 'gfx1150':
        return f'CompareFpArch.gfx1150MirrorWave{wave} {WIDTH[bits]} .{ctor}'
    if kind == 'gfx950':
        return f'CompareFpArch.gfx950MirrorWave{wave} {WIDTH[bits]} .{ctor}'
    return (f'CompareFpArch.gfx950ConstantMirrorWave{wave} {str(pred == "t").lower()} '
            f'{WIDTH[bits]}')


def doc(name, kind, args):
    cmp_, pred, bits, wave, arch = args
    mnem = f'V_{cmp_.upper()}_{pred.upper()}_F{bits}'
    res = 'the replacement EXEC' if cmp_ == 'cmpx' else 'the condition mask'
    head = f'`{mnem}`, {arch}, Wave{wave}: {res} for {PRED[pred][1]}'
    if kind == 'signal':
        tail = ('INVALID into `trapsts` for a participating NaN in Compatibility with CLAMP, '
                'strict-with-status rejected')
    elif kind == 'signal-const':
        tail = ('INVALID into `trapsts` for a participating NaN with CLAMP in Compatibility and in '
                'strict-with-status')
    elif kind == 'gfx1150':
        tail = ('INVALID into `trapsts` in Compatibility with `DX10_CLAMP_OFF` (any NaN with CLAMP, '
                'else signaling NaNs), strict-with-status rejected')
    else:
        tail = ('strict-with-status causes into `trapsts` with `DX10_CLAMP_OFF`, Compatibility '
                'resolved to strict-with-status')
    if bits == '64':
        tail += ', DPP rejected'
    elif pred in ('f', 't'):
        # The F/T mask is 0 or EXEC after DPP16 filtering; the status checks (the unordered
        # compare, the signaling-NaN CLASS tests, the gfx950 cause loop) read A after DPP routing.
        check = 'NaN and denormal' if kind == 'gfx950-const' else 'NaN'
        tail += (', DPP16 filters EXEC' if pred == 't' else '') + \
            f', DPP8/DPP16 route A for the {check} check of the status path'
    else:
        tail += ', DPP8/DPP16 route A'
    return textwrap.fill(f'/-- {head}; {tail}.', 100, break_on_hyphens=False)


def generate(rj, entries, sha):
    def first(kind, wave, src=None):
        return next(f'{s}-{e}' for _, sr, s, e, k, a in entries
                    if k == kind and a[3] == wave and (src is None or sr == src))
    text = HEADER
    for key, val in {'@ENTRIES@': str(ENTRIES), '@GFX10_SRC@': GFX10_SRC,
                     '@GFX908_SRC@': GFX908_SRC, '@GFX1150_SRC@': GFX1150_SRC,
                     '@GFX950_SRC@': GFX950_SRC,
                     '@S32@': first('signal', '32', GFX10_SRC),
                     '@S64@': first('signal', '64', GFX908_SRC),
                     '@G32@': first('gfx1150', '32'), '@G64@': first('gfx1150', '64'),
                     '@R32@': first('gfx950', '32'), '@R64@': first('gfx950', '64'),
                     '@K32@': first('gfx950-const', '32'), '@K64@': first('gfx950-const', '64'),
                     '@SHA@': sha}.items():
        text = text.replace(key, val)
    out = [text]
    w = out.append
    for name, src, s, e, kind, args in entries:
        w(doc(name, kind, args))
        w(f'Upstream: {src}:{s}-{e} @ {sha} -/')
        line = f'def {name} : Mirror := {builder(kind, args)}'
        w(line if len(line) <= 100 else f'def {name} : Mirror :=\n  {builder(kind, args)}')
        w('')
    w('/-! Each mirror is its template instance (combine with the builders\' `_eq` theorems). -/')
    w('')
    for name, _, _, _, kind, args in entries:
        w(f'theorem {name}_eq :')
        line = f'    {name} = {builder(kind, args)} := rfl'
        w(line if len(line) <= 100 else f'    {name} =\n      {builder(kind, args)} := rfl')
    names = [x[0] for x in entries]
    w('')
    w('namespace CompareFpArch')
    w('')
    w(f'/-- The architecture-specific floating-compare registry: the {ENTRIES} entry points of')
    w('`float_compare_gfx1150.cpp`, `float_compare_gfx950.cpp`, `float_compare_gfx10.cpp`,')
    w('`float_compare_gfx908.cpp` and `float_compare_half_gfx10.cpp`.')
    w(f'Upstream: {HEADER_SRC}:{ranges(rj, names)} @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('  mirrors% [' + ',\n    '.join(', '.join(names[i:i + 2]) for i in range(0, len(names), 2))
      + ']')
    w('')
    w('end CompareFpArch')
    w('')
    w('end RjArith.Api')
    return '\n'.join(out) + '\n'


def main(argv):
    args = argv[1:]
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    check = '--check' in args
    if check:
        args.remove('--check')
    if '--root' in args:
        i = args.index('--root')
        if i + 1 >= len(args):
            fail('--root needs a directory')
        repo = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1 or args[0].startswith('-'):
        print(__doc__, file=sys.stderr)
        return 2
    rj = args[0]
    entries = parse(rj)
    check_inventory(repo, [e[0] for e in entries])
    text = generate(rj, entries, pinned(repo))
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'compare_fp_arch_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'compare_fp_arch_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'compare_fp_arch_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'compare_fp_arch_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
