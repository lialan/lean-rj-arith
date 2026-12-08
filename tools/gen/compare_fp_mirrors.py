#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/CompareFp.lean, the 432 mirrors of the floating-point compares, class tests
and constant compares, from the pinned upstream sources
emulation/rocjitsu/lib/arith/src/compare/{float_compare,class,constant_compare}.cpp.

Every entry point there is one of six bodies, which the generator checks word for word (after
whitespace normalisation) before taking its template arguments:
  float_compare.cpp  `_gfx12`:    return compare_wave{32,64}<Bits, Predicate>(flags, ...);
                     unsuffixed:  resolve_compatibility(STRICT), validate_semantics, reject
                                  reports_fp_status, then the `_gfx12` entry of the same name
  class.cpp          unsuffixed:  the same prologue, then classify_wave{32,64}<Bits>(...)
                     `_gfx12`:    return classify_wave{32,64}<Bits>(...);
  constant_compare.cpp            resolve_compatibility(STRICT), validate_semantics, then
                                  compare(flags, ..., value, bits[, true, trapsts])
It writes one mirror per entry (a `CompareFp` builder at the template arguments, cited with the
entry's definition lines), the per-entry `_eq` theorems and the registry, in source order (float,
class, constant). Entry names must agree with the arguments (wave, width, predicate, value,
integer or floating). The pinned short commit comes from inventory/upstream.lock.json.

The mirrors write exact integer words in every semantics mode, so each entry's row of
inventory/db/semantic_mapping.jsonl must have exactly the modes 0, 1, 2, 3 and 7 with the
`nan_freedom` of NAN_FREEDOM; a missing or extra mode or any other value is an error.

Usage: compare_fp_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/CompareFp.lean instead of writing it;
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
FLOAT_SRC = f'{DIR}/float_compare.cpp'
CLASS_SRC = f'{DIR}/class.cpp'
CONST_SRC = f'{DIR}/constant_compare.cpp'
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_compare.h'
OUT = os.path.join('RjArith', 'Api', 'CompareFp.lean')
COUNTS = {FLOAT_SRC: 336, CLASS_SRC: 24, CONST_SRC: 72}
ENTRIES = sum(COUNTS.values())

# Mnemonic predicate -> (upstream enumerator, Lean constructor).
PRED = {'lt': ('CompareLess', 'less'), 'eq': ('CompareEqual', 'equal'),
        'le': ('CompareLessEqual', 'lessEqual'), 'gt': ('CompareGreater', 'greater'),
        'lg': ('CompareNotEqual', 'notEqual'), 'ge': ('CompareGreaterEqual', 'greaterEqual'),
        'o': ('CompareOrdered', 'ordered'), 'u': ('CompareUnordered', 'unordered'),
        'nge': ('CompareNotGreaterEqual', 'notGreaterEqual'),
        'nlg': ('CompareNotLessGreater', 'notLessGreater'),
        'ngt': ('CompareNotGreater', 'notGreater'), 'nle': ('CompareNotLessEqual', 'notLessEqual'),
        'neq': ('CompareNotEqualUnordered', 'notEqualUnordered'),
        'nlt': ('CompareNotLess', 'notLess')}
WIDTH = {'16': '.b16', '32': '.b32', '64': '.b64'}
NAME = re.compile(r'rj_arith_v_(cmpx?)_([a-z]+)_([fiu])(16|32|64)_w(32|64)(_gfx12)?$')

PROLOGUE = ('flags = rocjitsu::arith::resolve_compatibility(flags, '
            'RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT); if (int error = '
            'rocjitsu::arith::validate_semantics(flags)) { return error; } ')
NO_STATUS = ('if (rocjitsu::arith::reports_fp_status(flags)) { return '
             'RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; } ')
# The inventory `nan_freedom` of each semantics mode (None: absent). The outputs are exact integer
# words (masks, status words), so no mode frees anything: mode 0 `loose` frees no integer word, and
# a missing or extra mode or any other value is an inventory change to review.
NAN_FREEDOM = {'0': ('loose',), '1': ('none', None), '2': ('none', None), '3': ('none', None),
               '7': ('none', None)}

# Everything before the per-entry mirrors. @...@ placeholders are filled in by generate().
HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Api.CompareInt
import RjArith.Amdgpu.Compare.Float
import RjArith.Amdgpu.Compare.Class
import RjArith.Amdgpu.Compare.Constant

/-!
Entry-point mirrors of the floating-point compares, the class tests and the constant compares
(`rj_arith_compare.h`): the @ENTRIES@ entry points of `float_compare.cpp` (V_CMP/V_CMPX with the
fourteen ordered and unordered predicates, F16/F32/F64, gfx12 `excp_flag_user` and unsuffixed
RDNA3 `trapsts` forms), `class.cpp` (V_CMP[X]_CLASS) and `constant_compare.cpp` (V_CMP[X]_F/T
of every integer and floating type), Wave32 and Wave64. Each entry's body is one template call,
so each mirror is a `CompareFp` builder at the template arguments (`_eq` theorems below); the
kernels are in `RjArith.Amdgpu.Compare`.

`d` is one exact integer word in every mode (loose and best-effort run the same exact code; the
outputs are lane masks, so no NaN freedom applies), and so is the status word: the gfx12 forms OR
the causes of strict-with-status (mode 3) and of Compatibility with CLAMP into `excp_flag_user`;
the unsuffixed and constant floating forms never write `trapsts`. The CMPX entry points are the
CMP entry points; their `d` is the replacement EXEC mask, which the VM writes to EXEC.

Generated by `tools/gen/compare_fp_mirrors.py` from the three sources; regenerate instead of
editing (`--check` compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith

namespace CompareFp

/-- The result of a compare that has a status word: the exact lane mask `d` and the whole status
register `status` after the call (its pre-call value ORed with the call's causes).
Upstream: @HEADER_SRC@:17-41 @ @SHA@ -/
def statusOut (lanes : Nat) (d : BitVec lanes) (status : String) (s : BitVec 32) : MirrorOut :=
  ⟨lanes, [Output.mask "d" d, .status status s]⟩

/-- A gfx12 Wave32 floating compare at template arguments `(Bits, Predicate)`: `compare_wave32`,
whose causes are ORed into `excp_flag_user`.
Upstream: @FLOAT_SRC@:@G32@ @ @SHA@ -/
def mirrorGfx12Wave32 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "excp_flag_user" 32
  let r ← Amdgpu.Compare.compareWave32 w p f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
  return statusOut 32 r.1 "excp_flag_user" (s ||| r.2)

/-- A gfx12 Wave64 floating compare at template arguments `(Bits, Predicate)`: `compare_wave64`,
whose causes are ORed into `excp_flag_user`.
Upstream: @FLOAT_SRC@:@G64@ @ @SHA@ -/
def mirrorGfx12Wave64 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "excp_flag_user" 32
  let r ← Amdgpu.Compare.compareWave64 w p f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
  return statusOut 64 r.1 "excp_flag_user" (s ||| r.2)

/-- An unsuffixed Wave32 floating compare at `(Bits, Predicate)`: `compareEntryWave32` (the gfx12
body after the RDNA3 prologue); `trapsts` is unchanged.
Upstream: @FLOAT_SRC@:@U32@ @ @SHA@ -/
def mirrorWave32 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let d ← Amdgpu.Compare.compareEntryWave32 w p f.flags (← f.instructionFlags) (← f.exec 32)
    (← f.vgprs "a" 32 w.words) (← f.vgprs "b" 32 w.words)
  return statusOut 32 d "trapsts" s

/-- An unsuffixed Wave64 floating compare at `(Bits, Predicate)`: `compareEntryWave64`;
`trapsts` is unchanged.
Upstream: @FLOAT_SRC@:@U64@ @ @SHA@ -/
def mirrorWave64 (w : Int.Width) (p : ComparePredicate) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let d ← Amdgpu.Compare.compareEntryWave64 w p f.flags (← f.instructionFlags) (← f.exec 64)
    (← f.vgprs "a" 64 w.words) (← f.vgprs "b" 64 w.words)
  return statusOut 64 d "trapsts" s

/-- An unsuffixed Wave32 class test at `Bits`: `classEntryWave32`. A is one VGPR (FP16/FP32) or a
low/high pair (FP64), B one VGPR of class masks.
Upstream: @CLASS_SRC@:@C32@ @ @SHA@ -/
def classMirrorWave32 (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 32 <$> do
    Amdgpu.Compare.classEntryWave32 w f.flags (← f.instructionFlags) (← f.exec 32)
      (← f.vgprs "a" 32 w.words) (← f.vgpr "b" 32)

/-- An unsuffixed Wave64 class test at `Bits`: `classEntryWave64`.
Upstream: @CLASS_SRC@:@C64@ @ @SHA@ -/
def classMirrorWave64 (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 64 <$> do
    Amdgpu.Compare.classEntryWave64 w f.flags (← f.instructionFlags) (← f.exec 64)
      (← f.vgprs "a" 64 w.words) (← f.vgpr "b" 64)

/-- A gfx12 Wave32 class test at `Bits`: `classify_wave32` itself.
Upstream: @CLASS_SRC@:@D32@ @ @SHA@ -/
def classMirrorGfx12Wave32 (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 32 <$> do
    Amdgpu.Compare.classifyWave32 w f.flags (← f.instructionFlags) (← f.exec 32)
      (← f.vgprs "a" 32 w.words) (← f.vgpr "b" 32)

/-- A gfx12 Wave64 class test at `Bits`: `classify_wave64` itself.
Upstream: @CLASS_SRC@:@D64@ @ @SHA@ -/
def classMirrorGfx12Wave64 (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 64 <$> do
    Amdgpu.Compare.classifyWave64 w f.flags (← f.instructionFlags) (← f.exec 64)
      (← f.vgprs "a" 64 w.words) (← f.vgpr "b" 64)

/-- A Wave32 integer constant compare (F: `value = false`, T: `true`) at `bits`:
`constantEntryWave32` without the floating controls; A and B are not read.
Upstream: @CONST_SRC@:@I32@ @ @SHA@ -/
def constantMirrorWave32 (value : Bool) (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 32 <$> do
    Amdgpu.Compare.constantEntryWave32 value w false f.flags (← f.instructionFlags)
      (← f.exec 32)

/-- A Wave64 integer constant compare at `bits`: `constantEntryWave64`; A and B are not read.
Upstream: @CONST_SRC@:@I64@ @ @SHA@ -/
def constantMirrorWave64 (value : Bool) (w : Int.Width) : Mirror := fun f =>
  CompareInt.maskOut 64 <$> do
    Amdgpu.Compare.constantEntryWave64 value w false f.flags (← f.instructionFlags)
      (← f.exec 64)

/-- A Wave32 floating constant compare at `bits`: `constantEntryWave32` with the floating controls;
A and B are not read and `trapsts` is unchanged.
Upstream: @CONST_SRC@:@F32@ @ @SHA@ -/
def constantFpMirrorWave32 (value : Bool) (w : Int.Width) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let d ← Amdgpu.Compare.constantEntryWave32 value w true f.flags (← f.instructionFlags)
    (← f.exec 32)
  return statusOut 32 d "trapsts" s

/-- A Wave64 floating constant compare at `bits`: `constantEntryWave64` with the floating
controls; `trapsts` is unchanged.
Upstream: @CONST_SRC@:@F64@ @ @SHA@ -/
def constantFpMirrorWave64 (value : Bool) (w : Int.Width) : Mirror := fun f => do
  let s ← f.word "trapsts" 32
  let d ← Amdgpu.Compare.constantEntryWave64 value w true f.flags (← f.instructionFlags)
    (← f.exec 64)
  return statusOut 64 d "trapsts" s

/-! On complete frames each builder is the entry prologue followed by the kernel. Constant
compares read no operand besides `trapsts` (floating forms), so their equations hold for any
operand list (records carry empty `a` and `b`). -/

theorem mirrorGfx12Wave32_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    mirrorGfx12Wave32 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("excp_flag_user", .ofWord s)]) =
      (fun r => statusOut 32 r.1 "excp_flag_user" (s ||| r.2)) <$>
        Amdgpu.Compare.compareWave32 w p flags inst exec a b := by
  frame_simp [mirrorGfx12Wave32]

theorem mirrorGfx12Wave64_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    mirrorGfx12Wave64 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("excp_flag_user", .ofWord s)]) =
      (fun r => statusOut 64 r.1 "excp_flag_user" (s ||| r.2)) <$>
        Amdgpu.Compare.compareWave64 w p flags inst exec a b := by
  frame_simp [mirrorGfx12Wave64]

theorem mirrorWave32_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 32) (a b : Vector (Vgpr 32) w.words) (s : BitVec 32) :
    mirrorWave32 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun d => statusOut 32 d "trapsts" s) <$>
        Amdgpu.Compare.compareEntryWave32 w p flags inst exec a b := by
  frame_simp [mirrorWave32]

theorem mirrorWave64_eq (w : Int.Width) (p : ComparePredicate) (flags inst : BitVec 64)
    (exec : BitVec 64) (a b : Vector (Vgpr 64) w.words) (s : BitVec 32) :
    mirrorWave64 w p (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgprs b), ("trapsts", .ofWord s)]) =
      (fun d => statusOut 64 d "trapsts" s) <$>
        Amdgpu.Compare.compareEntryWave64 w p flags inst exec a b := by
  frame_simp [mirrorWave64]

theorem classMirrorWave32_eq (w : Int.Width) (flags inst : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) :
    classMirrorWave32 w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgpr b)]) =
      CompareInt.maskOut 32 <$> Amdgpu.Compare.classEntryWave32 w flags inst exec a b := by
  frame_simp [classMirrorWave32]

theorem classMirrorWave64_eq (w : Int.Width) (flags inst : BitVec 64) (exec : BitVec 64)
    (a : Vector (Vgpr 64) w.words) (b : Vgpr 64) :
    classMirrorWave64 w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgpr b)]) =
      CompareInt.maskOut 64 <$> Amdgpu.Compare.classEntryWave64 w flags inst exec a b := by
  frame_simp [classMirrorWave64]

theorem classMirrorGfx12Wave32_eq (w : Int.Width) (flags inst : BitVec 64) (exec : BitVec 32)
    (a : Vector (Vgpr 32) w.words) (b : Vgpr 32) :
    classMirrorGfx12Wave32 w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgpr b)]) =
      CompareInt.maskOut 32 <$> Amdgpu.Compare.classifyWave32 w flags inst exec a b := by
  frame_simp [classMirrorGfx12Wave32]

theorem classMirrorGfx12Wave64_eq (w : Int.Width) (flags inst : BitVec 64) (exec : BitVec 64)
    (a : Vector (Vgpr 64) w.words) (b : Vgpr 64) :
    classMirrorGfx12Wave64 w (.complete flags (some inst) (some exec.toNat)
        [("a", .ofVgprs a), ("b", .ofVgpr b)]) =
      CompareInt.maskOut 64 <$> Amdgpu.Compare.classifyWave64 w flags inst exec a b := by
  frame_simp [classMirrorGfx12Wave64]

theorem constantMirrorWave32_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 32) (ops : List (String × Operand)) :
    constantMirrorWave32 value w (.complete flags (some inst) (some exec.toNat) ops) =
      CompareInt.maskOut 32 <$>
        Amdgpu.Compare.constantEntryWave32 value w false flags inst exec := by
  frame_simp [constantMirrorWave32]

theorem constantMirrorWave64_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 64) (ops : List (String × Operand)) :
    constantMirrorWave64 value w (.complete flags (some inst) (some exec.toNat) ops) =
      CompareInt.maskOut 64 <$>
        Amdgpu.Compare.constantEntryWave64 value w false flags inst exec := by
  frame_simp [constantMirrorWave64]

theorem constantFpMirrorWave32_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 32) (ops : List (String × Operand)) (s : BitVec 32)
    (hs : ops.lookup "trapsts" = some (.ofWord s)) :
    constantFpMirrorWave32 value w (.complete flags (some inst) (some exec.toNat) ops) =
      (fun d => statusOut 32 d "trapsts" s) <$>
        Amdgpu.Compare.constantEntryWave32 value w true flags inst exec := by
  frame_simp [constantFpMirrorWave32, hs]

theorem constantFpMirrorWave64_eq (value : Bool) (w : Int.Width) (flags inst : BitVec 64)
    (exec : BitVec 64) (ops : List (String × Operand)) (s : BitVec 32)
    (hs : ops.lookup "trapsts" = some (.ofWord s)) :
    constantFpMirrorWave64 value w (.complete flags (some inst) (some exec.toNat) ops) =
      (fun d => statusOut 64 d "trapsts" s) <$>
        Amdgpu.Compare.constantEntryWave64 value w true flags inst exec := by
  frame_simp [constantFpMirrorWave64, hs]

/-- Every output of a status-word result is exact: the mask and the status register. -/
theorem statusOut_exact (lanes : Nat) (d : BitVec lanes) (status : String) (s : BitVec 32) :
    ∀ o ∈ (statusOut lanes d status s).outs, o.Exact := by
  intro o ho
  simp only [statusOut] at ho
  cases ho with
  | head => intro _; rfl
  | tail _ h =>
    cases h with
    | head => trivial
    | tail _ h => cases h

end CompareFp
'''


def fail(msg):
    print(f'compare_fp_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def norm(text):
    text = re.sub(r'\s+', ' ', text).strip()
    return text.replace('( ', '(').replace(' )', ')')


def definitions(rj, src):
    """(name, first line, last line, comment, signature, body) per entry definition."""
    path = os.path.join(rj, src[len('emulation/rocjitsu/'):])
    try:
        with open(path) as f:
            lines = f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')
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
        k = i
        while k > 0 and lines[k - 1].startswith('//'):
            k -= 1
        comment = ' '.join(x[2:].strip() for x in lines[k:i])
        text = norm(' '.join(lines[i:j + 1]))
        sig, sep, body = text.partition(') { ')
        if not sep:
            fail(f'{m.group(1)}: unexpected signature at {src}:{i + 1}')
        out.append((m.group(1), i + 1, j + 1, comment, sig + ')', '{ ' + body))
    if len(out) != COUNTS[src]:
        fail(f'expected {COUNTS[src]} entry points in {src}, found {len(out)}')
    return out


def check_name(name, src, line, kind, wave, bits, pred=None, value=None, floating=True,
               gfx12=False):
    n = NAME.match(name)
    ok = (n is not None and n.group(5) == wave and n.group(4) == bits
          and (n.group(6) is not None) == gfx12 and (n.group(3) == 'f') == floating)
    if ok and kind == 'float':
        ok = n.group(2) in PRED and PRED[n.group(2)][0] == pred
    elif ok and kind == 'class':
        ok = n.group(2) == 'class'
    elif ok and kind == 'constant':
        ok = n.group(2) == ('t' if value == 'true' else 'f')
    if not ok:
        fail(f'{name} ({src}:{line}): name disagrees with its body')
    return n


def parse(rj):
    """Per entry: (name, src, first, last, kind, args, comment), in source order."""
    entries = []
    gfx12 = {}
    for name, s, e, comment, sig, body in definitions(rj, FLOAT_SRC):
        m = re.fullmatch(r'\{ return compare_wave(32|64)<(16|32|64), rocjitsu::arith::(\w+)>'
                         r'\(flags, exec_mask, instruction_flags, d, a, b, excp_flag_user\); \}',
                         body)
        if m:
            wave, bits, pred = m.groups()
            check_name(name, FLOAT_SRC, s, 'float', wave, bits, pred, gfx12=True)
            gfx12[name] = (wave, bits, pred)
            entries.append((name, FLOAT_SRC, s, e, 'gfx12', (wave, bits, pred), comment))
            continue
        m = re.fullmatch(r'\{ ' + re.escape(PROLOGUE + NO_STATUS) +
                         r'return (rj_arith_\w+)\(flags, exec_mask, mode, d, a, b, nullptr\); \}',
                         body)
        if not m or m.group(1) != name + '_gfx12' or m.group(1) not in gfx12:
            fail(f'{name}: unexpected definition at {FLOAT_SRC}:{s}')
        wave, bits, pred = gfx12[m.group(1)]
        check_name(name, FLOAT_SRC, s, 'float', wave, bits, pred)
        entries.append((name, FLOAT_SRC, s, e, 'rdna3', (wave, bits, pred), comment))
    for name, s, e, comment, sig, body in definitions(rj, CLASS_SRC):
        call = (r'return classify_wave(32|64)<(16|32|64)>'
                r'\(flags, exec_mask, instruction_flags, d, a, b\); \}')
        m = re.fullmatch(r'\{ ' + re.escape(PROLOGUE + NO_STATUS) + call, body)
        kind = 'class'
        if not m:
            m = re.fullmatch(r'\{ ' + call, body)
            kind = 'class12'
        if not m:
            fail(f'{name}: unexpected definition at {CLASS_SRC}:{s}')
        wave, bits = m.groups()
        check_name(name, CLASS_SRC, s, 'class', wave, bits, gfx12=kind == 'class12')
        entries.append((name, CLASS_SRC, s, e, kind, (wave, bits), comment))
    for name, s, e, comment, sig, body in definitions(rj, CONST_SRC):
        m = re.fullmatch(r'\{ ' + re.escape(PROLOGUE) +
                         r'return compare\(flags, exec_mask, instruction_flags, d, (true|false), '
                         r'(16|32|64)(, true, trapsts)?\); \}', body)
        if not m:
            fail(f'{name}: unexpected definition at {CONST_SRC}:{s}')
        value, bits, fp = m.groups()
        wave = '64' if 'uint64_t exec_mask' in sig else '32'
        check_name(name, CONST_SRC, s, 'constant', wave, bits, value=value, floating=bool(fp))
        entries.append((name, CONST_SRC, s, e, 'fconst' if fp else 'iconst', (wave, bits, value),
                        comment))
    return entries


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


def check_inventory(repo, entries):
    """Every entry has an inventory row whose NaN freedom the mirrors model."""
    path = os.path.join(repo, 'inventory', 'db', 'semantic_mapping.jsonl')
    wanted, rows = {e[0] for e in entries}, {}
    try:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get('entry') in wanted:
                    rows[r['entry']] = r
    except (OSError, ValueError) as e:
        fail(f'cannot read {path}: {e}')
    for e in entries:
        if e[0] not in rows:
            fail(f'{e[0]}: missing from {path}')
        nan_freedom(e[0], rows[e[0]])


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def builder(kind, args):
    if kind in ('gfx12', 'rdna3'):
        wave, bits, pred = args
        name = 'mirrorGfx12Wave' if kind == 'gfx12' else 'mirrorWave'
        ctor = next(c for u, c in PRED.values() if u == pred)
        return f'CompareFp.{name}{wave} {WIDTH[bits]} .{ctor}'
    if kind in ('class', 'class12'):
        wave, bits = args
        name = 'classMirrorGfx12Wave' if kind == 'class12' else 'classMirrorWave'
        return f'CompareFp.{name}{wave} {WIDTH[bits]}'
    wave, bits, value = args
    name = 'constantFpMirrorWave' if kind == 'fconst' else 'constantMirrorWave'
    return f'CompareFp.{name}{wave} {value} {WIDTH[bits]}'


def doc(name, kind, args, comment):
    n = NAME.match(name)
    cmp_, pred, ty, bits, wave = n.group(1), n.group(2), n.group(3), n.group(4), n.group(5)
    mnem = f'V_{cmp_.upper()}_{pred.upper()}_{ty.upper()}{bits}'
    res = 'the replacement EXEC' if cmp_ == 'cmpx' else 'the condition mask'
    if kind == 'class12':
        # `Classify raw encodings; gfx12 CLASS does not report FP status.`
        if not comment.startswith('Classify raw encodings'):
            fail(f'{name}: unexpected comment {comment!r}')
        what = 'of A values whose FP class is selected by B'
    else:
        what = re.match(r'Write the Wave(?:32|64) mask ((?:for|of) .*?)[;.]', comment)
        if not what:
            fail(f'{name}: unexpected comment {comment!r}')
        what = what.group(1)
    if kind in ('gfx12', 'class12'):
        arch = 'gfx12'
    elif kind == 'rdna3':
        arch = 'RDNA3'
    else:
        arch = None
    head = f'`{mnem}`' + (f', {arch}' if arch else '') + f', Wave{wave}: {res} {what}'
    if kind == 'gfx12':
        tail = 'FP status (mode 3, Compatibility with CLAMP) into `excp_flag_user`'
    elif kind == 'rdna3':
        tail = '`trapsts` unused, strict-with-status rejected'
    elif kind == 'class':
        tail = 'strict-with-status rejected'
    elif kind == 'class12':
        tail = 'no FP status'
    elif kind == 'fconst':
        tail = 'operands unread, `trapsts` unused, strict-with-status rejected'
    else:
        tail = 'operands unread'
    if kind in ('iconst', 'fconst'):
        tail += ', DPP rejected' if bits == '64' else ', DPP16 filters EXEC'
    elif bits == '64':
        tail += ', DPP rejected'
    else:
        tail += ', DPP8/DPP16 route A'
    return textwrap.fill(f'/-- {head}; {tail}.', 100, break_on_hyphens=False)


def generate(entries, sha):
    def first(kind, wave):
        return next(f'{s}-{e}' for _, _, s, e, k, a, _ in entries if k == kind and a[0] == wave)
    text = HEADER
    for key, val in {'@ENTRIES@': str(ENTRIES), '@HEADER_SRC@': HEADER_SRC,
                     '@FLOAT_SRC@': FLOAT_SRC, '@CLASS_SRC@': CLASS_SRC, '@CONST_SRC@': CONST_SRC,
                     '@G32@': first('gfx12', '32'), '@G64@': first('gfx12', '64'),
                     '@U32@': first('rdna3', '32'), '@U64@': first('rdna3', '64'),
                     '@C32@': first('class', '32'), '@C64@': first('class', '64'),
                     '@D32@': first('class12', '32'), '@D64@': first('class12', '64'),
                     '@I32@': first('iconst', '32'), '@I64@': first('iconst', '64'),
                     '@F32@': first('fconst', '32'), '@F64@': first('fconst', '64'),
                     '@SHA@': sha}.items():
        text = text.replace(key, val)
    out = [text]
    w = out.append
    for name, src, s, e, kind, args, comment in entries:
        w(doc(name, kind, args, comment))
        w(f'Upstream: {src}:{s}-{e} @ {sha} -/')
        line = f'def {name} : Mirror := {builder(kind, args)}'
        w(line if len(line) <= 100 else f'def {name} : Mirror :=\n  {builder(kind, args)}')
        w('')
    w('/-! Each mirror is its template instance (combine with the builders\' `_eq` theorems). -/')
    w('')
    for name, _, _, _, kind, args, _ in entries:
        w(f'theorem {name}_eq :')
        line = f'    {name} = {builder(kind, args)} := rfl'
        w(line if len(line) <= 100 else f'    {name} =\n      {builder(kind, args)} := rfl')
    names = [x[0] for x in entries]
    w('')
    w('namespace CompareFp')
    w('')
    w(f'/-- The floating-compare registry: the {ENTRIES} entry points of `float_compare.cpp`,')
    w('`class.cpp` and `constant_compare.cpp`.')
    w(f'Upstream: {HEADER_SRC}:17-1274,1574-1662 @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('  mirrors% [' + ',\n    '.join(', '.join(names[i:i + 2]) for i in range(0, len(names), 2))
      + ']')
    w('')
    w('end CompareFp')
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
    entries = parse(args[0])
    check_inventory(repo, entries)
    text = generate(entries, pinned(repo))
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'compare_fp_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'compare_fp_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'compare_fp_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'compare_fp_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
