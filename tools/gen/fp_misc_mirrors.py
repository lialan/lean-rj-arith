#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/FpMisc.lean, the 152 FP selection, exponent and legacy-multiply mirrors,
from the pinned upstream sources and the inventory.

Sources: emulation/rocjitsu/lib/arith/src/fp/{minmax,half_minmax,ldexp,frexp_exp,half_exponent,
legacy_mul,gfx1150_fp32,gfx908_fp32}.cpp. Every `int rj_arith_*(` definition there is one entry
point. The generator matches the whole body of each definition (white space normalised, `//`
comments dropped) against the shapes it knows: the prologue and guards, then the template or
kernel it calls with its template arguments, or a forward to another entry of the same file. It
maps the shape to the Lean kernel of RjArith.Amdgpu.Fp (Select, Exponent, Legacy) and fails on any
definition it does not recognize, including a known call after other statements. The
definition's lines are its `Upstream:` citation; the declaration lines in rj_arith_fp.h (inventory
`declared_at`) form the registry citation.

NaN freedom comes from inventory/db/semantic_mapping.jsonl (docs/SPEC.md §3): mode 0 frees the
written floating-point elements; mode 1 frees them for `loose` entries, for `per-call` entries
when strict semantics would reject the call (`strict-controls`: an instruction-control bit of the
recorded mask and flags mask, which must have no `nan_freedom_control_exceptions`; `strict-data`:
a NaN source half of the gfx1250 packed MINIMUM3/MAXIMUM3); mode 7 frees them for `loose` entries.
`per-call` by `strict-combinations` (strict rejects only some control combinations, e.g. gfx950
MINIMUM3/MAXIMUM3 under an active OMOD, minmax.cpp:786), `unknown` (mode 1 or 7) and an absent
value are exact; modes 2 and 3 must be `none` or absent; any other value, and a missing or extra
mode, is an error (see `mode_rules`). The pinned short commit comes from
inventory/upstream.lock.json.

Usage: fp_misc_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate and compare with REPO/RjArith/Api/FpMisc.lean instead of writing it;
           print a unified diff and exit 1 when they differ (or the file is missing)
  --root   repository root (default: this repository)
Exit status: 0 written or identical, 1 --check found a difference, 2 usage, inventory or
upstream errors.
"""
import difflib
import json
import os
import re
import sys

SRC_DIR = 'emulation/rocjitsu/lib/arith/src/fp'
HEADER_SRC = 'emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_fp.h'
FILES = ['minmax', 'half_minmax', 'ldexp', 'frexp_exp', 'half_exponent', 'legacy_mul',
         'gfx1150_fp32', 'gfx908_fp32']
OUT = os.path.join('RjArith', 'Api', 'FpMisc.lean')
ENTRIES = 152
STATUS = ('trapsts', 'excp_flag_user', 'fp_status')
MODES = ['0', '1', '2', '3', '7']
# The statements before an entry's final return, white space normalised.
PROLOGUE = ('flags = resolve_compatibility(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT); '
            'if (int error = validate_semantics(flags)) { return error; }')
STRICT_PROLOGUE = (PROLOGUE + ' if (reports_fp_status(flags)) { '
                   'return RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS; }')
RAW_STRICT = '(flags & RJ_ARITH_SEMANTICS_MASK) == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT'
RAW_REJECT = f'if ({RAW_STRICT}) {{ return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS; }}'
OMOD_REJECT = (f'if ({RAW_STRICT} && (rdna3_output_modifiers(flags, mode) & '
               'RJ_ARITH_ALU_OMOD_MASK)) { return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS; }')
DPP_INVALID = 'if (instruction_flags >> 32) { return RJ_ARITH_ERROR_INVALID_FLAGS; }'
MODE2 = f'const bool requested_mode2 = {RAW_STRICT};'
MODE2_DPP = ('if (requested_mode2 && (instruction_flags >> 32)) { '
             'return RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS; }')

HEADER = '''-- SPDX-License-Identifier: MIT
import RjArith.Core.Frame
import RjArith.Amdgpu.Fp.Select
import RjArith.Amdgpu.Fp.Exponent
import RjArith.Amdgpu.Fp.Legacy

/-!
# FP selection, exponent and legacy-multiply mirrors

Entry-point mirrors (declared in `rj_arith_fp.h`) of `src/fp/minmax.cpp`, `half_minmax.cpp`,
`ldexp.cpp`, `frexp_exp.cpp`, `half_exponent.cpp`, `legacy_mul.cpp`, `gfx1150_fp32.cpp` and
`gfx908_fp32.cpp`: FP32/FP16 MIN3/MAX3/MED3, MINMAX/MAXMIN, MINIMUM3/MAXIMUM3 and the packed FP16
forms; LDEXP and FREXP_EXP; V_MUL_LEGACY_F32 and the gfx1250 V_MUL_DX9_ZERO_F32; the gfx1150 and
gfx908 FP32 arithmetic with their inherited Compatibility status. The kernels are in
`RjArith.Amdgpu.Fp` (`Select`, `Exponent`, `Legacy`).

Every mirror returns `d` and its status word (`trapsts`, `excp_flag_user` or `fp_status`) ORed
with the causes the call reports (only the gfx1150 and gfx908 entries report causes; the others
leave the status word unchanged).
NaN freedom follows `inventory/db/semantic_mapping.jsonl` (`nan_freedom`, docs/SPEC.md §3): the
written floating-point elements of a NaN-free call are free (`nanFree`); integer outputs (FREXP_EXP)
are always exact. An `unknown` inventory value (mode 1 or 7) counts as exact.

Generated by `tools/gen/fp_misc_mirrors.py` from the upstream sources and the inventory;
regenerate instead of editing (`--check` compares this file with the generator's output).
-/
namespace RjArith.Api
open RjArith RjArith.Amdgpu

namespace FpMisc

/-- Whether a call is NaN-free (docs/SPEC.md §3): mode 0 always; mode 1 when `mode1` (the entry
runs the loose model, or strict semantics would reject this call); mode 7 when `mode7` (the
entry's Compatibility runs the loose model). Bit-exact modes 2 and 3 never.
Spec: docs/SPEC.md §3 "NaN freedom (decision 6)"
Upstream: emulation/rocjitsu/lib/arith/include/rj_arith/detail/rj_arith_common.h:16-29 @ @SHA@ -/
def nanFree (flags : BitVec 64) (mode1 mode7 : Bool) : Bool :=
  let semantics := flags &&& semanticsMask
  semantics == semLoose || (semantics == semBestEffort && mode1) ||
    (semantics == semCompatibility && mode7)

/-- Every element of a lane (FP32 and FP64 results, both halves of packed FP16): the active lanes
take the whole result word.
Upstream: emulation/rocjitsu/lib/arith/src/fp/minmax.cpp:93 @ @SHA@
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:209-213 @ @SHA@ -/
def allElems : Nat → Bool := fun _ => true

/-- The FP16 element an `ALU_HIGH_D` result writes: the high half when set, else the low half.
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_minmax.cpp:108 @ @SHA@
Upstream: emulation/rocjitsu/lib/arith/src/fp/half_exponent.cpp:176,229-233 @ @SHA@ -/
def halfElems (inst : BitVec 64) : Nat → Bool :=
  fun e => e == if inst &&& aluHighD != 0 then 1 else 0

/-- The result of a one-VGPR entry: `d` in format `fmt`, whose written elements `elems` of the
written lanes are free when `free`, and the status word `statusName` (`old` ORed with the
reported causes).
Upstream: emulation/rocjitsu/lib/arith/src/fp/gfx1150_fp32.cpp:146-152 @ @SHA@ -/
def out1 {n : Nat} (fmt : ElemFormat) (free : Bool) (elems : Nat → Bool)
    (statusName : String) (old : BitVec 32) (r : Fp.BinaryResult n) : MirrorOut :=
  let d : OutOperand n :=
    { name := "d", layout := ⟨fmt, 1⟩, rep := #v[r.d],
      free := if free then Freedom.written r.written elems else Freedom.exact }
  ⟨n, [.vgprs d, .status statusName (old ||| r.causes)]⟩

/-- The result of an FP64 LDEXP entry: `d` in two VGPRs (one binary64 element per lane), free in
the written lanes when `free`, and the unchanged status word `old`.
Upstream: emulation/rocjitsu/lib/arith/src/fp/ldexp.cpp:129-135 @ @SHA@ -/
def out2 {n : Nat} (free : Bool) (statusName : String) (old : BitVec 32)
    (r : Fp.PairResult n) : MirrorOut :=
  let d : OutOperand n :=
    { name := "d", layout := ⟨.f64, 2⟩, rep := r.d,
      free := if free then Freedom.written r.written allElems else Freedom.exact }
  ⟨n, [.vgprs d, .status statusName old]⟩

/-! The NaN-freedom rule per semantics mode: each mirror passes its inventory rules as `mode1`
and `mode7`, so a call is NaN-free exactly as docs/SPEC.md §3 states for its mode. -/

/-- Mode 0 (loose): every call is NaN-free. -/
theorem nanFree_loose (flags : BitVec 64) (mode1 mode7 : Bool)
    (h : flags &&& semanticsMask = semLoose) : nanFree flags mode1 mode7 = true := by
  simp [nanFree, h]

/-- Mode 1 (best effort): NaN-free exactly when the entry's mode-1 rule holds for the call. -/
theorem nanFree_bestEffort (flags : BitVec 64) (mode1 mode7 : Bool)
    (h : flags &&& semanticsMask = semBestEffort) : nanFree flags mode1 mode7 = mode1 := by
  cases mode1 <;> cases mode7 <;> simp only [nanFree, h] <;> decide

/-- Mode 7 (Compatibility): NaN-free exactly when the entry's Compatibility runs the loose model;
an entry whose mode-7 rule is not `loose` is exact. -/
theorem nanFree_compatibility (flags : BitVec 64) (mode1 mode7 : Bool)
    (h : flags &&& semanticsMask = semCompatibility) : nanFree flags mode1 mode7 = mode7 := by
  cases mode1 <;> cases mode7 <;> simp only [nanFree, h] <;> decide

/-- Bit-exact modes 2 and 3 (and the reserved modes) are never NaN-free, whatever the entry's
rules. -/
theorem nanFree_other (flags : BitVec 64) (mode1 mode7 : Bool)
    (h0 : flags &&& semanticsMask ≠ semLoose) (h1 : flags &&& semanticsMask ≠ semBestEffort)
    (h7 : flags &&& semanticsMask ≠ semCompatibility) : nanFree flags mode1 mode7 = false := by
  simp [nanFree, h0, h1, h7]

end FpMisc
'''


def fail(msg):
    print(f'fp_misc_mirrors: {msg}', file=sys.stderr)
    sys.exit(2)


def read_lines(path):
    try:
        with open(path) as f:
            return f.read().split('\n')
    except OSError as e:
        fail(f'cannot read {path}: {e}')


def parse_file(rj, stem):
    """name -> (first line, last line, normalized body, parameter names) per definition."""
    path = os.path.join(rj, 'lib', 'arith', 'src', 'fp', stem + '.cpp')
    lines = read_lines(path)
    defs = {}
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        if j == len(lines):
            fail(f'{m.group(1)}: no closing brace after {SRC_DIR}/{stem}.cpp:{i + 1}')
        text = ' '.join(re.sub(r'//.*', '', x).strip() for x in lines[i:j + 1])
        sig, _, body = text.partition('{')
        body = re.sub(r'\s+', ' ', body.replace('rocjitsu::arith::', '')).strip()
        body = body.replace('( ', '(').replace(' )', ')')
        params = re.findall(r'(\w+)\s*(?:,|\))', sig)
        defs[m.group(1)] = (i + 1, j + 1, body, params)
    return defs


def lower(s):
    return s[0].lower() + s[1:]


# Operand shapes: (operand reads, kernel argument names).
SHAPES = {
    'ter': ['d', 'a', 'b', 'c'],
    'bin': ['d', 'a', 'b'],
    'un': ['d', 'a'],
    'ldexp64': ['d', 'a', 'b'],
    'frexp64': ['d', 'a'],
    'compat': ['d', 'a', 'b'],
    'compatFma': ['d', 'a', 'b', 'c'],
}


def classify(stem, name, body, params, defs):
    """(Lean kernel call template, shape, output format, extra) for one definition.
    Templates use {flags} {inst} {exec} {d} {a} {b} {c}; the format is f32, f16, f16pk, f64 or
    int; `extra` names special freedom rules. Each shape is a full match of the body: the final
    return (`pre` is everything before it) and the exact statements that precede it."""
    w64 = '_w64' in name
    wave = '64' if w64 else '32'
    status = params[-1]

    def unexpected(what):
        fail(f'{name}: {what} in {SRC_DIR}/{stem}.cpp: {body}')

    def want(m, prefix):
        if m.group('pre') != prefix:
            unexpected(f'unexpected statements before the return (expected {prefix!r})')

    fwd = re.fullmatch(r'return (rj_arith_v_\w+)\(flags, exec_mask, (?:mode|instruction_flags), '
                       r'd, a, b(?:, c)?, trapsts\); \}', body)
    if fwd:
        target = fwd.group(1)
        if target not in defs or target == name:
            fail(f'{name}: forwards to unknown {target}')
        return classify(stem, target, defs[target][2], defs[target][3], defs)
    if stem in ('minmax', 'half_minmax'):
        f16 = stem == 'half_minmax'
        m = re.fullmatch(r'(?P<pre>.*?)return minmax3(_wave64)?<Minmax3::(\w+)(, true)?>\(flags, '
                         r'exec_mask, mode, d, a, b, c\); \}', body)
        if m:
            if bool(m.group(2)) != w64:
                unexpected('wave width disagrees with the minmax3 call')
            op = lower(m.group(3))
            suffix = 'Wave64' if w64 else ''
            if m.group(4):
                if f16:
                    unexpected('legacy-output FP16 minmax3')
                want(m, f'{OMOD_REJECT} {STRICT_PROLOGUE} ')
                return (f'Fp.minimum3EntryGfx950{suffix} .{op} {{flags}} {{inst}} {{exec}} {{d}} '
                        '{a} {b} {c}', 'ter', 'f32', None)
            want(m, f'{STRICT_PROLOGUE} ')
            kernel = f'Fp.minmax3EntryF{"16" if f16 else "32"}{suffix}'
            return (f'{kernel} .{op} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}} {{c}}', 'ter',
                    'f16' if f16 else 'f32', None)
        m = re.fullmatch(r'return packed_selection<(32|64), (true|false), (true|false)'
                         r'(, /\*Gfx950=\*/true)?>\(flags, exec_mask, mode, d, a, b, c\); \}', body)
        if m and f16:
            if m.group(1) != wave:
                unexpected('wave width disagrees with the packed_selection call')
            gfx950 = 'true' if m.group(4) else 'false'
            suffix = 'Wave64' if w64 else ''
            extra = 'packedNaN' if m.group(3) == 'true' and gfx950 == 'false' else None
            return (f'Fp.packedSelection{suffix} {m.group(2)} {m.group(3)} {gfx950} {{flags}} '
                    '{inst} {exec} {d} {a} {b} {c}', 'ter', 'f16pk', extra)
    if stem == 'ldexp':
        # gfx950 FP32: the w32 entry validates the call, then the wave's entry runs it.
        m = re.fullmatch(r'(?P<pre>.*?)return rj_arith_v_ldexp_f32_w(32|64)\(flags, exec_mask, '
                         r'instruction_flags, d, a, b, trapsts\); \}', body)
        if m:
            if m.group(2) != wave:
                unexpected('wave width disagrees with the forward')
            want(m, f'{MODE2} if (int error = rj_arith_v_ldexp_f32_w32(flags, 0, '
                    'instruction_flags, nullptr, nullptr, nullptr, trapsts)) { return error; } '
                    f'{MODE2_DPP} ')
            suffix = 'Wave64' if w64 else ''
            return (f'Fp.ldexpF32Gfx950{suffix} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}}',
                    'bin', 'f32', None)
        m = re.fullmatch(r'(?P<pre>.*?)return ldexp(_wave64)?<(true|false)((?:, true)*)>\('
                         r'(flags|requested_flags), exec_mask, instruction_flags, d, a, b'
                         r'(?:, (\w+))?\); \}', body)
        if m:
            if bool(m.group(2)) != w64:
                unexpected('wave width disagrees with the ldexp call')
            target = {'': '.gfx12', ', true': '.rdna3', ', true, true': '.gfx942'}.get(m.group(4))
            if target is None:
                unexpected('unexpected ldexp template arguments')
            fp64 = m.group(3) == 'true'
            # The wave64 kernels take the status operand; the gfx942 wave64 one the flags as
            # requested (before resolving Compatibility).
            if m.group(6) != (status if w64 else None):
                unexpected('unexpected ldexp status operand')
            if m.group(5) != ('requested_flags' if w64 and target == '.gfx942' else 'flags'):
                unexpected('unexpected ldexp flags operand')
            if target == '.gfx942':
                kept = ' const uint64_t requested_flags = flags;' if w64 else ''
                want(m, f'{RAW_REJECT}{kept} {STRICT_PROLOGUE} {DPP_INVALID} ')
            elif w64:
                want(m, f'{PROLOGUE} ')
            elif fp64:
                want(m, f'{STRICT_PROLOGUE} {DPP_INVALID} ')
            else:
                want(m, f'{STRICT_PROLOGUE} if (instruction_flags >> 32) {{ return execute_dpp('
                        'flags, exec_mask, instruction_flags, a, [&](uint32_t exec_mask, const '
                        'uint32_t *const *source) { return '
                        f'ldexp<false{m.group(4)}>(flags, exec_mask, uint32_t(instruction_flags), '
                        'd, source, b); }); } ')
            suffix = 'Wave64Entry' if w64 else 'Entry'
            kernel = f'Fp.ldexpF{"64" if fp64 else "32"}{suffix} {target}'
            return (f'{kernel} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}}',
                    'ldexp64' if fp64 else 'bin', 'f64' if fp64 else 'f32', None)
    if stem == 'frexp_exp':
        # Pre-gfx12: DX10_CLAMP cleared, then the gfx12 entry.
        m = re.fullmatch(r'(?P<pre>.*?)return rj_arith_v_frexp_exp_i32_f(32|64)_w(32|64)_gfx12\('
                         r'flags & ~RJ_ARITH_FP_DX10_CLAMP_OFF, exec_mask, instruction_flags, '
                         r'd, a, (\w+)\); \}', body)
        if m:
            if m.group(3) != wave or f'_f{m.group(2)}_' not in name:
                unexpected('forward disagrees with the entry')
            fp64 = m.group(2) == '64'
            want(m, f'{PROLOGUE if fp64 else STRICT_PROLOGUE} ')
            if m.group(4) != (status if fp64 else 'nullptr'):
                unexpected('unexpected status operand of the forward')
            suffix = 'Wave64Entry' if w64 else 'Entry'
            return (f'Fp.frexpF{m.group(2)}{suffix} false {{flags}} {{inst}} {{exec}} {{d}} {{a}}',
                    'frexp64' if fp64 else 'un', 'int', None)
        m = re.fullmatch(r'(?P<pre>.*?)return frexp_exp_wave64<(true|false)(, true)?>\(flags, '
                         r'exec_mask, instruction_flags, d, a, (\w+)\); \}', body)
        if m and w64:
            want(m, f'{PROLOGUE} ')
            if m.group(4) != status:
                unexpected('unexpected frexp_exp_wave64 status operand')
            fp64 = m.group(2) == 'true'
            gfx12 = 'true' if fp64 or m.group(3) else 'false'
            return (f'Fp.frexpF{"64" if fp64 else "32"}Wave64Entry {gfx12} {{flags}} {{inst}} '
                    '{exec} {d} {a}', 'frexp64' if fp64 else 'un', 'int', None)
        m = re.fullmatch(r'(?P<pre>.*?)return frexp_exp<(true|false)>\(flags, exec_mask, '
                         r'instruction_flags, d, a\); \}', body)
        if m and not w64:
            fp64 = m.group(2) == 'true'
            dpp = (DPP_INVALID if fp64 else 'if (instruction_flags >> 32) { return '
                   'frexp_exp_f32_dpp(flags, exec_mask, instruction_flags, d, a); }')
            want(m, f'{STRICT_PROLOGUE} {dpp} ')
            return (f'Fp.frexpF{"64" if fp64 else "32"}Entry true {{flags}} {{inst}} {{exec}} '
                    '{d} {a}', 'frexp64' if fp64 else 'un', 'int', None)
    if stem == 'half_exponent':
        if body.startswith(MODE2 + ' '):
            m = re.fullmatch(r'(?P<pre>.*?)return half_exponent(_wave64)?<true>\(flags, exec_mask, '
                             r'instruction_flags, d, a, b, true\); \}', body)
            if not m or bool(m.group(2)) != w64:
                unexpected('unexpected gfx950 FP16 LDEXP definition')
            want(m, f'{MODE2} {STRICT_PROLOGUE} if (int error = half_exponent<true>(flags, 0, '
                    'instruction_flags, nullptr, nullptr, nullptr, true)) { return error; } '
                    f'{MODE2_DPP} ')
            suffix = 'Wave64' if w64 else ''
            return (f'Fp.ldexpF16Gfx950{suffix} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}}',
                    'bin', 'f16', None)
        m = re.fullmatch(r'(?P<pre>.*?)return rj_arith_v_frexp_exp_i16_f16_w(32|64)_gfx12\('
                         r'flags & ~RJ_ARITH_FP_DX10_CLAMP_OFF, exec_mask, instruction_flags, '
                         r'd, a, (\w+)\); \}', body)
        if m:
            if m.group(2) != wave:
                unexpected('forward disagrees with the entry')
            want(m, f'{PROLOGUE} ')
            if m.group(3) != status:
                unexpected('unexpected status operand of the forward')
            suffix = 'Wave64Entry' if w64 else 'Entry'
            return (f'Fp.frexpF16{suffix} false {{flags}} {{inst}} {{exec}} {{d}} {{a}}', 'un', 'int',
                    None)
        m = re.fullmatch(r'(?P<pre>.*?)return half_exponent(_wave64)?<(true|false)>\(flags, '
                         r'exec_mask, instruction_flags, d, a, (b|nullptr)((?:, true)*)\); \}',
                         body)
        if m:
            if bool(m.group(2)) != w64:
                unexpected('wave width disagrees with the half_exponent call')
            suffix = 'Wave64Entry' if w64 else 'Entry'
            if m.group(3) == 'false':
                if m.group(4) != 'nullptr' or m.group(5):
                    unexpected('unexpected FP16 FREXP_EXP definition')
                want(m, f'{STRICT_PROLOGUE} ')
                return (f'Fp.frexpF16{suffix} true {{flags}} {{inst}} {{exec}} {{d}} {{a}}', 'un',
                        'int', None)
            target = {'': '.gfx12', ', true': '.rdna3', ', true, true': '.gfx942'}.get(m.group(5))
            if m.group(4) != 'b' or target is None:
                unexpected('unexpected FP16 LDEXP definition')
            want(m, f'{RAW_REJECT} {STRICT_PROLOGUE} ' if target == '.gfx942'
                 else f'{STRICT_PROLOGUE} ')
            return (f'Fp.ldexpF16{suffix} {target} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}}',
                    'bin', 'f16', None)
    if stem == 'legacy_mul':
        m = re.fullmatch(r'return (run|wave64)<(true|false)>\(flags, exec_mask, instruction_flags, '
                         r'd, a, b\); \}', body)
        if m:
            if (m.group(1) == 'wave64') != w64:
                unexpected('wave width disagrees with the legacy multiply')
            kernel = 'Fp.legacyMulWave64' if w64 else 'Fp.legacyMulRun'
            return (f'{kernel} {m.group(2)} {{flags}} {{exec}} {{inst}} {{d}} {{a}} {{b}}', 'bin',
                    'f32', None)
        m = re.fullmatch(r'return run_gfx950\(rj_arith_v_mul_dx9_zero_f32_w(32|64), flags, '
                         r'exec_mask, instruction_flags, d, a, b, trapsts\); \}', body)
        if m:
            if m.group(1) != wave:
                unexpected('wave width disagrees with the gfx950 legacy multiply')
            suffix = 'Wave64' if w64 else ''
            return (f'Fp.mulLegacyGfx950{suffix} {{flags}} {{inst}} {{exec}} {{d}} {{a}} {{b}}',
                    'bin', 'f32', None)
    if stem in ('gfx1150_fp32', 'gfx908_fp32'):
        target = '.gfx1150' if stem == 'gfx1150_fp32' else '.gfx908'
        if stem == 'gfx1150_fp32':
            m = re.fullmatch(r'(?P<pre>.*?)return run(32|64)<Operation::(\w+)>\(flags, exec_mask, '
                             r'instruction_flags, d, a, b, (nullptr|c), trapsts'
                             r'(?P<wm>, write_mask)?\); \}', body)
            op = lower(m.group(3)) if m else None
            if m and (m.group(4) == 'c') != (op == 'fma'):
                unexpected('the C operand disagrees with the operation')
        else:
            m = re.fullmatch(r'(?P<pre>.*?)return run(32|64)<(true|false)>\(flags, exec_mask, '
                             r'instruction_flags, d, a, b, trapsts(?P<wm>, write_mask)?\); \}',
                             body)
            op = ('mul' if m.group(3) == 'true' else 'add') if m else None
        if m:
            if m.group(2) != wave or bool(m.group('wm')) == w64:
                unexpected('wave width disagrees with the kernel call')
            want(m, '' if w64 else 'uint32_t write_mask = 0; ')
            kernel = 'Fp.compatRunWave64' if w64 else 'Fp.compatRun'
            if op == 'fma':
                return (f'{kernel} {target} .fma {{flags}} {{exec}} {{inst}} {{d}} {{a}} {{b}} {{c}}',
                        'compatFma', 'f32', None)
            lanes = 64 if w64 else 32
            return (f'{kernel} {target} .{op} {{flags}} {{exec}} {{inst}} {{d}} {{a}} {{b}} '
                    f'(Vector.replicate {lanes} 0)', 'compat', 'f32', None)
    fail(f'{name}: unrecognized definition in {SRC_DIR}/{stem}.cpp: {body[:160]}')


def mode_rules(rec, extra):
    """Lean expressions for (mode 1, mode 7) freedom of one entry; `{flags}` stands for the
    call's flags (`f.flags` in a mirror, `flags` in its `_eq` theorem).

    Accepted `nan_freedom` values: mode 0 `loose`; mode 1 `loose`, `per-call` (rules
    `strict-controls` without control exceptions, `strict-data`, `strict-combinations`), `none`,
    `unknown` or absent; modes 2 and 3 `none` or absent (bit-exact modes are never NaN-free);
    mode 7 `loose`, `none`, `unknown` or absent. `unknown` (the inventory could not decide),
    `strict-combinations` (no mask states which calls strict rejects) and absent are exact, the
    conservative choice: the mirror then accepts only the representative NaN. Any other value is
    an error, and so is a mode set other than 0, 1, 2, 3 and 7."""
    modes = rec['modes']
    entry = rec['entry']
    if not isinstance(modes, dict) or sorted(modes) != MODES or not all(
            isinstance(v, dict) for v in modes.values()):
        fail(f'{entry}: inventory modes {sorted(modes) if isinstance(modes, dict) else modes!r}, '
             f'expected {", ".join(MODES)}')
    if modes.get('0', {}).get('nan_freedom') != 'loose':
        fail(f'{entry}: mode 0 is not loose')
    for mode in ('2', '3'):
        value = modes.get(mode, {}).get('nan_freedom')
        if value not in (None, 'none'):
            fail(f'{entry}: unexpected mode {mode} NaN freedom {value}')
    m1 = modes.get('1', {})
    if m1.get('nan_freedom') == 'loose':
        mode1 = 'true'
    elif m1.get('nan_freedom') == 'per-call':
        rule = m1.get('nan_freedom_rule')
        if rule == 'strict-controls':
            if m1.get('nan_freedom_control_exceptions'):
                fail(f'{entry}: the strict-controls mask has control exceptions')
            inst_mask, flags_mask = (int(x, 16) for x in m1['nan_freedom_controls'])
            parts = []
            if inst_mask:
                parts.append(f'inst &&& {inst_mask:#x} != 0')
            if flags_mask:
                # `{flags}`: `f.flags` in a mirror, the bound `flags` in its `_eq` theorem.
                parts.append(f'{{flags}} &&& {flags_mask:#x} != 0')
            if not parts:
                fail(f'{entry}: empty strict-controls mask')
            mode1 = ' || '.join(parts)
        elif rule == 'strict-data' and extra == 'packedNaN':
            mode1 = 'exec != 0 && Fp.packedHasNaN exec inst a b c'
        elif rule == 'strict-combinations':
            mode1 = 'false'
        else:
            fail(f'{entry}: unsupported per-call rule {rule}')
    elif m1.get('nan_freedom') in (None, 'none', 'unknown'):
        mode1 = 'false'
    else:
        fail(f'{entry}: unexpected mode 1 NaN freedom {m1.get("nan_freedom")}')
    m7 = modes.get('7', {}).get('nan_freedom')
    if m7 not in (None, 'none', 'unknown', 'loose'):
        fail(f'{entry}: unexpected mode 7 NaN freedom {m7}')
    return mode1, 'true' if m7 == 'loose' else 'false'


def target_name(name, status):
    for suffix in ('gfx12', 'gfx942', 'gfx950', 'gfx1150', 'gfx908', 'gfx1250'):
        if name.endswith('_' + suffix):
            return suffix
    return {'trapsts': 'gfx11', 'excp_flag_user': 'gfx12', 'fp_status': 'gfx1250'}[status]


def build(rj, repo):
    mapping = {}
    path = os.path.join(repo, 'inventory', 'db', 'semantic_mapping.jsonl')
    try:
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                mapping[rec['entry']] = rec
    except (OSError, ValueError) as e:
        fail(f'cannot read {path}: {e}')
    entries = []
    for stem in FILES:
        defs = parse_file(rj, stem)
        for name, (first, last, body, params) in defs.items():
            rec = mapping.get(name)
            if rec is None:
                fail(f'{name}: not in the inventory')
            defined = f'{SRC_DIR}/{stem}.cpp:{first}'
            if rec.get('defined_at') != defined:
                fail(f'{name}: inventory defined_at {rec.get("defined_at")} != {defined}')
            call, shape, fmt, extra = classify(stem, name, body, params, defs)
            status = params[-1] if params[-1] in STATUS else None
            if status is None:
                fail(f'{name}: no status parameter')
            mode1, mode7 = mode_rules(rec, extra)
            decl = re.fullmatch(re.escape(HEADER_SRC) + r':(\d+)', rec.get('declared_at') or '')
            if not decl:
                fail(f'{name}: declaration outside {HEADER_SRC}')
            # The records name the operands after the header declaration, which the inventory
            # signature carries (the definitions may name the parameter differently).
            sig = rec['signature']['params']
            control = sig[2][1] if len(sig) > 2 else None
            if control not in ('instruction_flags', 'mode'):
                fail(f'{name}: unknown control parameter {control}')
            entries.append(dict(name=name, stem=stem, first=first, last=last, call=call,
                                shape=shape, fmt=fmt, status=status, mode1=mode1, mode7=mode7,
                                control=control,
                                mnemonic=rec['mnemonic'], decl=int(decl.group(1))))
    if len(entries) != ENTRIES:
        fail(f'expected {ENTRIES} entry points, found {len(entries)}')
    return entries


def declaration_ranges(rj, entries):
    """Merged line ranges of the entries' declarations in rj_arith_fp.h."""
    lines = read_lines(os.path.join(rj, 'lib', 'arith', 'include', 'rj_arith', 'detail',
                                    'rj_arith_fp.h'))
    spans = []
    for e in entries:
        i = e['decl'] - 1
        if not re.match(r'\s*int ' + re.escape(e['name']) + r'\(', lines[i]):
            fail(f'{e["name"]}: no declaration at {HEADER_SRC}:{e["decl"]}')
        j = i
        while ';' not in lines[j]:
            j += 1
        spans.append((i + 1, j + 1))
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + 8:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return ','.join(f'{a}-{b}' for a, b in merged)


def pinned(repo):
    lock = os.path.join(repo, 'inventory', 'upstream.lock.json')
    try:
        with open(lock) as f:
            return json.load(f)['rocm_systems']['commit'][:8]
    except (OSError, KeyError, ValueError) as e:
        fail(f'cannot read the pinned commit from {lock}: {e}')


def operand_reads(e, lanes):
    """Mirror `let` lines and `_eq` frame operands for one entry."""
    reads, frame = [], []
    for op in SHAPES[e['shape']]:
        pair = (e['shape'] == 'ldexp64' and op in 'da') or (e['shape'] == 'frexp64' and op == 'a')
        if pair:
            reads.append(f'  let {op} ← f.vgprs "{op}" {lanes} 2')
            frame.append(f'("{op}", .ofVgprs {op})')
        else:
            reads.append(f'  let {op} ← f.vgpr "{op}" {lanes}')
            frame.append(f'("{op}", .ofVgpr {op})')
    return reads, frame


def out_fn(e, flags):
    """The output function applied to the kernel result (`<$>` form)."""
    mode1 = e['mode1'].replace('{flags}', flags)
    mode1 = mode1 if ' ' not in mode1 else f'({mode1})'
    free = f'(FpMisc.nanFree {flags} {mode1} {e["mode7"]})'
    status = f'"{e["status"]}" status'
    if e['fmt'] == 'f64':
        return f'FpMisc.out2 {free} "{e["status"]}" status'
    if e['fmt'] == 'int':
        return f'FpMisc.out1 .int false FpMisc.allElems {status}'
    if e['fmt'] == 'f16':
        return f'FpMisc.out1 .f16 {free} (FpMisc.halfElems inst) {status}'
    fmt = '.f16' if e['fmt'] == 'f16pk' else '.f32'
    return f'FpMisc.out1 {fmt} {free} FpMisc.allElems {status}'


def describe(e):
    mnem = e['mnemonic'].upper() or e['name']
    wave = 'Wave64' if '_w64' in e['name'] else 'Wave32'
    target = target_name(e['name'], e['status'])
    kernel = e['call'].split(' {')[0]
    if e['stem'] in ('gfx1150_fp32', 'gfx908_fp32'):
        status = f'`{e["status"]}` ORed with the Compatibility causes'
    else:
        status = f'`{e["status"]}` is never written'
    return f'`{mnem}`, {target}, {wave}: `{kernel}`; {status}.'


WIDTH = 100


def top_level_split(text):
    """Split `text` at the spaces outside parentheses, brackets and string literals."""
    parts, depth, quoted, start = [], 0, False, 0
    for i, ch in enumerate(text):
        if ch == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif ch == ' ' and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [x for x in parts if x]


def fill(first, words, cont, sep=' ', end=''):
    """Greedy fill of `words` after the prefix `first`, continuation lines start with `cont`;
    `end` is appended to the last word."""
    lines, line = [], first
    for i, word in enumerate(words):
        word = word + (end if i == len(words) - 1 else '')
        piece = word if line in (first, cont) else sep + word
        if line not in (first, cont) and len(line) + len(piece) > WIDTH:
            lines.append(line.rstrip() if sep == ' ' else line + sep.rstrip())
            line = cont + word
        else:
            line += piece
    lines.append(line)
    return lines


def term(first, text, cont, end=''):
    """`first` + the Lean term `text`, wrapped at top-level spaces."""
    return fill(first, top_level_split(text), cont, end=end)


def doc(first, text, last):
    """A docstring paragraph wrapped at word boundaries."""
    return fill(first, (text + last).split(' '), '')


def generate(rj, repo):
    entries = build(rj, repo)
    sha = pinned(repo)
    decls = declaration_ranges(rj, entries)
    out = [HEADER.replace('@SHA@', sha)]
    w = out.append
    for e in entries:
        lanes = 64 if '_w64' in e['name'] else 32
        reads, _ = operand_reads(e, lanes)
        call = e['call'].format(flags='f.flags', inst='inst', exec='exec', d='d', a='a', b='b',
                                c='c')
        out.extend(doc('/-- ', describe(e), ''))
        w(f'Upstream: {SRC_DIR}/{e["stem"]}.cpp:{e["first"]}-{e["last"]} @ {sha} -/')
        w(f'def {e["name"]} : Mirror := fun f => do')
        w(f'  let status ← f.word "{e["status"]}" 32')
        if e['control'] == 'mode':
            w('  let inst ← f.word "mode" 64')
        else:
            w('  let inst ← f.instructionFlags')
        w(f'  let exec ← f.exec {lanes}')
        out.extend(reads)
        out.extend(term('  let r ← ', call, '      '))
        out.extend(term('  return ', f'{out_fn(e, "f.flags")} r', '    '))
        w('')
    w('/-! On a complete frame each mirror is its kernel (`_eq`). -/')
    w('')
    for e in entries:
        lanes = 64 if '_w64' in e['name'] else 32
        _, frame = operand_reads(e, lanes)
        binders = []
        for op in SHAPES[e['shape']]:
            pair = (e['shape'] == 'ldexp64' and op in 'da') or (e['shape'] == 'frexp64' and op == 'a')
            binders.append(f'({op} : Vector (Vgpr {lanes}) 2)' if pair else f'({op} : Vgpr {lanes})')
        frame.append(f'("{e["status"]}", .ofWord status)')
        call = e['call'].format(flags='flags', inst='inst', exec='exec', d='d', a='a', b='b',
                                c='c')
        w(f'theorem {e["name"]}_eq (flags inst : BitVec 64) (exec : BitVec {lanes})')
        out.extend(fill('    ', binders + ['(status : BitVec 32)'], '    ', end=' :'))
        if e['control'] == 'mode':
            frame.insert(0, '("mode", .ofWord inst)')
            w(f'    {e["name"]} (.complete flags none (some exec.toNat)')
        else:
            w(f'    {e["name"]} (.complete flags (some inst) (some exec.toNat)')
        out.extend(fill('      [', frame, '       ', sep=', ', end=']) ='))
        out.extend(term('      ', out_fn(e, 'flags'), '        ', end=' <$>'))
        out.extend(term('        ', call, '          ', end=' := by'))
        w(f'  frame_simp [{e["name"]}]')
        w('')
    names = [e['name'] for e in entries]
    w('namespace FpMisc')
    w('')
    out.extend(doc('/-- ', 'The FP selection, exponent and legacy-multiply registry: every '
                   'entry point of `' + '`, `'.join(s + '.cpp' for s in FILES) + '`.', ''))
    w(f'Upstream: {HEADER_SRC}:{decls} @ {sha} -/')
    w('def registry : List (String × Mirror) :=')
    w('  mirrors% [' + ',\n    '.join(names) + ']')
    w('')
    w('end FpMisc')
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
    text = generate(args[0], repo)
    out = os.path.join(repo, OUT)
    if not check:
        with open(out, 'w') as f:
            f.write(text)
        print(f'fp_misc_mirrors: {ENTRIES} entries -> {out}')
        return 0
    try:
        with open(out) as f:
            old = f.read()
    except OSError:
        old = None
    if old == text:
        print(f'fp_misc_mirrors: {OUT} is up to date ({ENTRIES} entries)')
        return 0
    if old is None:
        print(f'fp_misc_mirrors: {out} is missing')
    else:
        sys.stdout.writelines(difflib.unified_diff(
            old.splitlines(True), text.splitlines(True),
            f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'fp_misc_mirrors: {OUT} differs from the generated file')
    return 1


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # fail closed: exit status 1 only means that --check found a difference
        fail(f'{type(e).__name__}: {e}')
