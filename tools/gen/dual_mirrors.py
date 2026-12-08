#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate RjArith/Api/Dual.lean: the mirrors of the dual-issue (VOPD) entry points.

Each of the 58 entry points of src/dual/{dual.cpp, dual_gfx1150.cpp, dual_gfx1250.cpp} evaluates
one decoded VOPD slot by calling an ordinary Wave32 entry point, behind one of three prologues;
two bodies add a computation of their own. The mirrors call the ordinary entry's mirror through
the builders of RjArith/Api/DualMirror.lean, so they are generated from the upstream bodies:

- every body must match one of five shapes exactly (after removing comments and normalising
  white space), else the generator fails: `rdna` (dual.cpp: resolve Compatibility to strict,
  validate, probe on nonzero instruction_flags, forward), `mulGfx12` (the gfx12 MUL body with
  its Compatibility classifier), `gfx1150` (reject nonzero instruction_flags, forward, with an
  optional broadcast literal), `mulDx9ZeroGfx1150` (the gfx1150 MUL_DX9_ZERO body with its
  output flush) and `gfx1250` (the `execute` template with its allowed-modifier mask, with an
  optional zero C); the `execute` template itself must match too;
- the forwarded call's arguments give the operand bindings (`Arg`): an operand of the dual call
  under another name of the ordinary entry is an alias (FMAC/DOT2ACC pass `d` as the
  accumulator), or an output when the ordinary entry writes it (the gfx1150 MUL_DX9_ZERO slot's
  `trapsts` as `excp_flag_user`), the staged literal array a broadcast, the staged zero array
  zeros; the ordinary entry's parameters (inventory/db/entry_points.jsonl) say whether it takes
  `instruction_flags` or a `mode` value parameter, and every dual parameter must be passed on;
- each mirror has an `_eq` theorem: on any frame, the ordinary entry's mirror on that frame (with
  the resolved flags); for entries with bindings or `mode` controls, on a complete frame of the
  slot's operands, the ordinary entry's mirror on the complete frame of the forwarded operands;
- each `Upstream:` citation is the line range of the entry's definition in the pinned upstream
  source, found by name; the entry set must equal the inventory's: every arithmetic entry of
  inventory/db/semantic_mapping.jsonl defined in one of those files, at the line found upstream;
- a mirror inherits the NaN freedom of the ordinary entry's mirror, so the entry's inventory
  `nan_freedom` must be one this generator expects (NAN_FREEDOM: exactly the modes 0, 1, 2, 3
  and 7; mode 0 `loose`; mode 1 `loose`, `unknown`, `none` or absent; modes 2 and 3 exact; mode 7
  exact in dual.cpp, `loose`, `unknown`, `none` or absent in the PASS_THROUGH files), mode 1 must
  be `loose` exactly when the ordinary entry's is, and so must mode 7 in the PASS_THROUGH files;
  anything else is an error;
- the module that defines each ordinary entry's mirror (`def <entry> : Mirror` in
  RjArith/Api/*.lean) is imported; a missing one is an error unless the entry is in DEFERRED,
  whose entries wait for a translation unit that has not landed and are left unregistered
  (named in the module docstring). An entry in DEFERRED whose target now exists is an error
  too: remove it from DEFERRED to register it.

Usage: dual_mirrors.py RJ_DIR [--check] [--root REPO]
  RJ_DIR   emulation/rocjitsu of the pinned rocm-systems checkout ($RJ)
  --check  regenerate in memory and compare with the committed file instead of writing it;
           print a unified diff and exit 1 when they differ
  --root   repository root (default: this repository)
Exit status: 0 written or identical, 1 different (--check), 2 usage or input errors (any
unreadable or malformed input).
"""
import argparse
import difflib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join('RjArith', 'Api', 'Dual.lean')
SRC = 'emulation/rocjitsu/lib/arith/src/dual/'
FILES = ['dual.cpp', 'dual_gfx1150.cpp', 'dual_gfx1250.cpp']
SLOT = {'dual.cpp': 'RDNA VOPDXY', 'dual_gfx1150.cpp': 'gfx1150 VOPDXY',
        'dual_gfx1250.cpp': 'gfx1250 VOPD3'}

# Entries whose ordinary entry point is translated by a unit that has not landed on main: the
# branch each waits on. Remove an entry once its target's mirror exists.
DEFERRED = {
}

# The `nan_freedom` values each mode of a dual entry may have (None: absent). The dual.cpp bodies
# resolve Compatibility to strict, so mode 7 is exact there; the PASS_THROUGH bodies pass `flags`
# to the ordinary entry unchanged, so mode 7 is the ordinary entry's (checked in `nan_freedom`).
# Per-call freedom would need the ordinary entry's rule and a review of the builders.
NAN_FREEDOM = {'0': ('loose',), '1': ('loose', 'unknown', 'none', None), '2': ('none', None),
               '3': ('none', None), '7': ('loose', 'unknown', 'none', None)}
PASS_THROUGH = ('dual_gfx1150.cpp', 'dual_gfx1250.cpp')

# Upstream mask names of the gfx1250 `execute` calls and their Lean constants.
MASKS = {'RJ_ARITH_ALU_NEG_A': 'aluNegA', 'RJ_ARITH_ALU_NEG_B': 'aluNegB',
         'RJ_ARITH_ALU_NEG_C': 'aluNegC', 'RJ_ARITH_BITOP3_TABLE_MASK': 'Int.bitop3TableMask'}

IDENT = r'rj_arith_\w+'
ARGS = r'[^;()]*'
RDNA = re.compile(
    r'flags = rocjitsu::arith::resolve_compatibility\(flags, RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT\);'
    r' if \(int error = rocjitsu::arith::validate_semantics\(flags\)\) \{ return error; \}'
    r' if \(instruction_flags\) \{ int error = (?P<t1>' + IDENT + r')\(flags, 0, 0, (?P<a1>' + ARGS
    + r')\); return error \? error : RJ_ARITH_ERROR_INVALID_FLAGS; \}'
    r' return (?P<t2>' + IDENT + r')\(flags, exec_mask, 0, (?P<a2>' + ARGS + r')\);')
GFX1150 = re.compile(
    r'if \(instruction_flags\) \{ return RJ_ARITH_ERROR_INVALID_FLAGS; \}'
    r'(?P<stage> uint32_t literals\[32\]; for \(auto &value : literals\) \{ value = (?P<lit>\w+);'
    r' \} const uint32_t \*source = literals;)?'
    r' return (?P<t>' + IDENT + r')\(flags, exec_mask, 0, (?P<a>' + ARGS + r')\);')
GFX1250 = re.compile(
    r'(?P<stage>const uint32_t zero\[32\] = \{\}; const uint32_t \*c = zero; )?'
    r'return execute<(?P<t>' + IDENT + r')>\(flags, exec_mask, instruction_flags,'
    r' (?P<allowed>[A-Z0-9_ |]+), (?P<a>' + ARGS + r')\);')

# The two computing bodies and the gfx1250 `execute` template, normalised (`normalise`).
MUL_GFX12 = (
    'using namespace rocjitsu::arith; const bool compatibility = (flags & RJ_ARITH_SEMANTICS_MASK)'
    ' == RJ_ARITH_SEMANTICS_COMPATIBILITY; flags = resolve_compatibility(flags,'
    ' RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT); if (int error = validate_semantics(flags)) { return'
    ' error; } if (instruction_flags) { int error = rj_arith_v_mul_f32_w32_gfx12(flags, 0, 0, d,'
    ' a, b, excp_flag_user); return error ? error : RJ_ARITH_ERROR_INVALID_FLAGS; } if'
    ' (!compatibility || !exec_mask) { return rj_arith_v_mul_f32_w32_gfx12(flags, exec_mask, 0,'
    ' d, a, b, excp_flag_user); } uint32_t results[32]; uint32_t *output = results; if (int error'
    ' = rj_arith_v_mul_f32_w32_gfx12(flags, exec_mask, 0, &output, a, b, nullptr)) { return'
    ' error; } uint32_t causes = 0; for (int lane = 0; lane < 32; ++lane) { if (exec_mask & (1U'
    ' << lane)) { const uint32_t zero = (a[0][lane] ^ b[0][lane]) & 0x80000000U; causes |='
    ' compatibility_fma_causes<false>(flags, a[0][lane], b[0][lane], zero, results[lane]); } }'
    ' for (int lane = 0; lane < 32; ++lane) { if (exec_mask & (1U << lane)) { d[0][lane] ='
    ' results[lane]; } } *excp_flag_user |= causes; return RJ_ARITH_SUCCESS;')
DX9_GFX1150 = (
    'if (instruction_flags) { return RJ_ARITH_ERROR_INVALID_FLAGS; } const uint64_t semantics ='
    ' flags & RJ_ARITH_SEMANTICS_MASK; if (semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT ||'
    ' semantics == RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) { return'
    ' RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS; } if (semantics == RJ_ARITH_SEMANTICS_LOOSE ||'
    ' !(flags & RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS)) { return'
    ' rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx12(flags, exec_mask, 0, d, a, b, trapsts); }'
    ' uint32_t results[32]{}; uint32_t *output = results; if (int error ='
    ' rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx12(flags & ~RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,'
    ' exec_mask, 0, &output, a, b, trapsts)) { return error; } if (!exec_mask) { return'
    ' RJ_ARITH_SUCCESS; } for (int lane = 0; lane < 32; ++lane) { if (exec_mask & (1U << lane))'
    ' { const uint32_t value = results[lane]; d[0][lane] = (value & 0x7f800000U) ? value : value'
    ' & 0x80000000U; } } return RJ_ARITH_SUCCESS;')
# Inline bodies: (builder, normalised body, ordinary entry point, its C arguments after the
# controls; the builder takes bindings only when `takes_args`).
INLINE = {'rj_arith_v_dual_mul_f32_w32_gfx12': (
              'mulGfx12', MUL_GFX12, 'rj_arith_v_mul_f32_w32_gfx12',
              ['d', 'a', 'b', 'excp_flag_user'], False),
          'rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx1150': (
              'mulDx9ZeroGfx1150', DX9_GFX1150, 'rj_arith_v_dual_mul_dx9_zero_f32_w32_gfx12',
              ['d', 'a', 'b', 'trapsts'], True)}
INLINE_BUILDERS = ('mulGfx12', 'mulDx9ZeroGfx1150')
EXECUTE = (
    'template <auto Function, typename... Args> int execute(uint64_t flags, uint32_t exec_mask,'
    ' uint64_t modifiers, uint64_t allowed_modifiers, Args... args) { if (modifiers &'
    ' ~allowed_modifiers) { const int error = Function(flags, 0, 0, args...); return error ?'
    ' error : RJ_ARITH_ERROR_INVALID_FLAGS; } return Function(flags, exec_mask, modifiers,'
    ' args...); }')


class Error(Exception):
    pass


def normalise(text):
    """Remove `//` comments, collapse white space, and drop spaces inside parentheses."""
    text = re.sub(r'//[^\n]*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.replace('( ', '(').replace(' )', ')')


def read(rj, fname):
    path = os.path.join(rj, 'lib', 'arith', 'src', 'dual', fname)
    try:
        return path, open(path).read().split('\n')
    except OSError as err:
        raise Error(f'cannot read {path}: {err}')


def definitions(rj, fname):
    """{entry: (first line, last line, normalised body)} of the `int rj_arith_*(` definitions of
    an upstream file: from the line naming the function to its closing brace in column 0; the
    body is the text between the opening brace of the signature and that brace."""
    path, lines = read(rj, fname)
    out = {}
    for i, line in enumerate(lines):
        m = re.match(r'int (rj_arith_\w+)\(', line)
        if not m:
            continue
        j = i
        while j < len(lines) and not lines[j].startswith('}'):
            j += 1
        if j == len(lines):
            raise Error(f'{path}:{i + 1}: no closing brace for {m.group(1)}')
        text = '\n'.join(lines[i:j])
        brace = text.find(') {')
        if brace < 0:
            raise Error(f'{path}:{i + 1}: no body for {m.group(1)}')
        out[m.group(1)] = (i + 1, j + 1, normalise(text[brace + 3:]))
    return out


def check_execute(rj):
    """The gfx1250 `execute` template must be the one `gfx1250` translates."""
    path, lines = read(rj, 'dual_gfx1250.cpp')
    text = '\n'.join(lines)
    start = text.find('template <auto Function')
    end = text.find('\n}', start)
    if start < 0 or end < 0:
        raise Error(f'{path}: no execute template')
    found = normalise(text[start:end + 2])
    if found != EXECUTE:
        raise Error(f'{path}: the execute template changed: {found}')
    first = text[:start].count('\n') + 1
    return first, first + text[start:end + 2].count('\n')


def jsonl(path):
    try:
        return [json.loads(line) for line in open(path) if line.strip()]
    except (OSError, ValueError) as err:
        raise Error(f'cannot read {path}: {err}')


def mirror_modules(root):
    """{mirror name: module} of the `def rj_arith_* : Mirror` definitions in RjArith/Api."""
    api = os.path.join(root, 'RjArith', 'Api')
    out = {}
    try:
        names = sorted(os.listdir(api))
    except OSError as err:
        raise Error(f'cannot list {api}: {err}')
    for name in names:
        if not name.endswith('.lean') or name == 'Dual.lean':
            continue
        module = 'RjArith.Api.' + name[:-len('.lean')]
        path = os.path.join(api, name)
        try:
            lines = open(path).read().split('\n')
        except (OSError, ValueError) as err:
            raise Error(f'cannot read {path}: {err}')
        for line in lines:
            m = re.match(r'def (rj_arith_\w+) : Mirror\b', line)
            if m:
                out[m.group(1)] = module
    return out


def load(root, rj):
    """The entries in upstream order with their file, line range, shape and bindings, the
    `execute` line range, the parameters of every entry, and the pinned commit. A malformed
    inventory row (a missing field, a parameter list of the wrong shape) is an input error."""
    try:
        return load_rows(root, rj)
    except (KeyError, IndexError, TypeError, AttributeError) as err:
        raise Error(f'malformed inventory: {type(err).__name__}: {err}') from None


def load_rows(root, rj):
    db = os.path.join(root, 'inventory', 'db')
    try:
        sha = json.load(open(os.path.join(root, 'inventory', 'upstream.lock.json')))
        sha = sha['rocm_systems']['commit'][:8]
    except (OSError, ValueError, KeyError) as err:
        raise Error(f'cannot read the pinned commit: {err}')
    defs = {}
    for f in FILES:
        for name, d in definitions(rj, f).items():
            defs[name] = (f,) + d
    mapping, rows = {}, {}
    for row in jsonl(os.path.join(db, 'semantic_mapping.jsonl')):
        rows[row['entry']] = row
        at = row['defined_at']
        if row.get('category') == 'arithmetic' and any(f'src/dual/{f}:' in at for f in FILES):
            mapping[row['entry']] = row
    missing = sorted(set(defs) - set(mapping))
    extra = sorted(set(mapping) - set(defs))
    if missing or extra:
        raise Error(f'inventory and upstream differ: missing {missing}, extra {extra}')
    for name, row in mapping.items():
        f, first = defs[name][0], defs[name][1]
        if row['defined_at'] != f'{SRC}{f}:{first}':
            raise Error(f'{name}: inventory defined_at {row["defined_at"]}, '
                        f'upstream {SRC}{f}:{first}')
    unknown = sorted(set(DEFERRED) - set(defs))
    if unknown:
        raise Error(f'DEFERRED names entries that do not exist: {unknown}')
    params = {row['entry']: row for row in jsonl(os.path.join(db, 'entry_points.jsonl'))}
    entries = []
    for f in FILES:
        for name in sorted((n for n in defs if defs[n][0] == f), key=lambda n: defs[n][1]):
            if name not in params:
                raise Error(f'{name}: not in entry_points.jsonl')
            _, first, last, body = defs[name]
            e = dict(name=name, file=f, range=(first, last), mnemonic=params[name]['mnemonic'])
            e.update(shape(name, f, body))
            if e['target'] not in params:
                raise Error(f'{name}: forwards to {e["target"]}, which is not in '
                            'entry_points.jsonl')
            e['ctl'], e['args'] = bindings(name, params[name]['params'],
                                           params[e['target']]['params'], e)
            e['params'] = [(ctype, p, role) for ctype, p, role in params[name]['params'][3:]]
            if e['target'] not in rows:
                raise Error(f'{name}: forwards to {e["target"]}, which is not in '
                            'semantic_mapping.jsonl')
            nan_freedom(name, mapping[name], rows[e['target']], f)
            entries.append(e)
    return entries, check_execute(rj), sha


def nan_freedom(name, row, target, f):
    """Check the inventory NaN freedom of a dual entry (defined in `f`) against NAN_FREEDOM and,
    in mode 1 and in a PASS_THROUGH file mode 7, the ordinary entry's (the mirror is that entry's
    mirror)."""
    modes = row['modes']
    if not isinstance(modes, dict) or sorted(modes) != sorted(NAN_FREEDOM):
        raise Error(f'{name}: inventory modes '
                    f'{sorted(modes) if isinstance(modes, dict) else modes!r}, expected '
                    f'{", ".join(sorted(NAN_FREEDOM))}')
    for m, allowed in NAN_FREEDOM.items():
        value = modes[m].get('nan_freedom') if isinstance(modes[m], dict) else modes[m]
        if not isinstance(modes[m], dict) or value not in allowed:
            raise Error(f'{name}: mode {m} nan_freedom {value!r}, expected one of '
                        f'{", ".join(str(a) for a in allowed)}')
    if f not in PASS_THROUGH and modes['7'].get('nan_freedom') == 'loose':
        raise Error(f"{name}: mode 7 nan_freedom 'loose', but {f} resolves Compatibility to "
                    'strict')
    for m in ('1', '7') if f in PASS_THROUGH else ('1',):
        theirs = target['modes'][m].get('nan_freedom')
        if (modes[m].get('nan_freedom') == 'loose') != (theirs == 'loose'):
            raise Error(f'{name}: mode {m} nan_freedom {modes[m].get("nan_freedom")!r}, but '
                        f'{target["entry"]} (whose mirror it runs) has {theirs!r}')


def shape(name, f, body):
    """The builder, the ordinary entry point it forwards to, the C argument expressions and any
    staged literal or zero array or allowed-modifier mask of one body."""
    if name in INLINE:
        builder, expected, target, exprs, takes_args = INLINE[name]
        if body != expected:
            raise Error(f'{name}: the inline body changed: {body}')
        return dict(builder=builder, target=target, exprs=exprs, takes_args=takes_args)
    if f == 'dual.cpp':
        m = RDNA.fullmatch(body)
        if not m or m.group('t1') != m.group('t2') or m.group('a1') != m.group('a2'):
            raise Error(f'{name}: not the dual.cpp forwarding shape: {body}')
        return dict(builder='rdna', target=m.group('t1'), exprs=m.group('a1').split(', '))
    if f == 'dual_gfx1150.cpp':
        m = GFX1150.fullmatch(body)
        if not m:
            raise Error(f'{name}: not the dual_gfx1150.cpp forwarding shape: {body}')
        return dict(builder='gfx1150', target=m.group('t'), exprs=m.group('a').split(', '),
                    literal=m.group('lit'))
    m = GFX1250.fullmatch(body)
    if not m:
        raise Error(f'{name}: not the dual_gfx1250.cpp execute shape: {body}')
    names = [x.strip() for x in m.group('allowed').split('|')]
    if names == ['0']:
        allowed = '0'
    elif len(names) == 1 and names[0] in MASKS:
        allowed = MASKS[names[0]]
    else:
        if any(x not in MASKS for x in names):
            raise Error(f'{name}: unknown modifier mask {m.group("allowed")}')
        allowed = '(' + ' ||| '.join(MASKS[x] for x in names) + ')'
    return dict(builder='gfx1250', target=m.group('t'), exprs=m.group('a').split(', '),
                zero=bool(m.group('stage')), allowed=allowed)


def vgpr(role):
    return role in ('vgpr_in', 'vgpr_out')


OUTPUT_ROLES = ('vgpr_out', 'status_out')


def bindings(name, dual_params, target_params, e):
    """(controls, [(operand, kind, source)]) of a forwarded call, checked against both parameter
    lists: each argument is the dual operand of the same name (no binding), another dual operand
    of the same kind (`alias`, or `output` when the ordinary entry writes it), the staged literal
    array (`broadcast`) or the staged zero array (`zeros`)."""
    def head(ps, who):
        if [p[1] for p in ps[:2]] != ['flags', 'exec_mask']:
            raise Error(f'{name}: {who} does not start with flags, exec_mask')
        third = (ps[2][1], ps[2][2])
        if third == ('instruction_flags', 'instruction_flags'):
            return 'inst'
        if third == ('mode', 'scalar_in'):
            return 'mode'
        raise Error(f'{name}: {who} takes its controls as {third}')
    if head(dual_params, 'the entry') != 'inst':
        raise Error(f'{name}: a dual entry must take instruction_flags')
    ctl = head(target_params, e['target'])
    own = {p[1]: p[2] for p in dual_params[3:]}
    theirs = target_params[3:]
    if len(theirs) != len(e['exprs']):
        raise Error(f'{name}: {len(e["exprs"])} arguments for the {len(theirs)} operands of '
                    f'{e["target"]}')
    args, used = [], set()
    for (_, p, role), x in zip(theirs, e['exprs']):
        if x == '&source' and e.get('literal'):
            if own.get(e['literal']) != 'scalar_in' or not vgpr(role):
                raise Error(f'{name}: literal {e["literal"]} cannot fill {p}')
            args.append((p, 'broadcast', e['literal']))
            used.add(e['literal'])
        elif x == '&c' and e.get('zero'):
            if not vgpr(role):
                raise Error(f'{name}: the zero array cannot fill {p}')
            args.append((p, 'zeros', None))
        elif x in own:
            if not (own[x] == role or (vgpr(own[x]) and role == 'vgpr_in')):
                raise Error(f'{name}: {x} ({own[x]}) cannot be {p} ({role}) of {e["target"]}')
            if x != p:
                args.append((p, 'output' if role in OUTPUT_ROLES else 'alias', x))
            used.add(x)
        else:
            raise Error(f'{name}: unexpected argument {x!r} for {p} of {e["target"]}')
    unused = sorted(set(own) - used)
    if unused:
        raise Error(f'{name}: operands {unused} are not passed to {e["target"]}')
    if e['builder'] in INLINE_BUILDERS and ctl != 'inst':
        raise Error(f'{name}: {e["target"]} must take instruction_flags')
    if e['builder'] == 'mulGfx12' and args:
        raise Error(f'{name}: mulGfx12 forwards every operand by name, not {args}')
    return ctl, args


def lean_arg(kind, src):
    return '.zeros' if kind == 'zeros' else f'.{kind} "{src}"'


def lean_args(args):
    return '[' + ', '.join(f'("{p}", {lean_arg(k, x)})' for p, k, x in args) + ']'


def describe(e):
    """The docstring sentence of an entry."""
    t = f'`{e["target"]}`'
    notes = []
    for p, k, x in e['args']:
        if k == 'alias':
            notes.append(f'`{p}` is `{x}`')
        elif k == 'output':
            notes.append(f'`{p}` is `{x}`, written back under that name')
        elif k == 'broadcast':
            notes.append(f'`{p}` is `{x}` in every lane')
        else:
            notes.append(f'`{p}` is zero')
    if e['ctl'] == 'mode':
        notes.append('the controls are its `mode`')
    with_ = f' ({", ".join(notes)})' if notes else ''
    b = e['builder']
    if b == 'rdna':
        return f'Compatibility resolves to strict; {t}{with_} with zero controls.'
    if b == 'gfx1150':
        return f'nonzero controls are `INVALID_FLAGS`; {t}{with_} with zero controls.'
    if b == 'gfx1250':
        if e['allowed'] == '0':
            return f'nonzero controls are rejected (no modifiers are encoded); {t}{with_}.'
        return f'controls outside `{e["allowed"]}` are rejected; {t}{with_}.'
    if b == 'mulGfx12':
        return (f'Compatibility resolves to strict; {t}, and in Compatibility the inherited FMA '
                'causes of the staged result (`mulGfx12`).')
    return (f'strict modes are unsupported; {t}{with_}, with output flushing after rounding '
            '(`mulDx9ZeroGfx1150`).')


def wrap(text, first, rest, width=100):
    """Wrap words to `width` columns: the first line after `first`, the others after `rest`; a
    `{ ... }` group (a structure update, whose fields are layout-sensitive) and a `("p", arg)`
    binding are never split."""
    text = re.sub(r'\{[^{}]*\}|\("[^()]*\)', lambda m: m.group(0).replace(' ', '\x00'), text)
    lines, cur = [], first
    for word in text.split(' '):
        if cur.strip() and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = rest + word
        else:
            cur = cur + (' ' if cur.strip() and not cur.endswith(' ') else '') + word
    lines.append(cur)
    return [line.replace('\x00', ' ') for line in lines]


WIDTHS = {'uint32_t': 32, 'uint64_t': 64}


def pack(first, items, last, rest, sep=',', width=100):
    """`first`, the items separated by `sep` and `last`, broken only between items: continuation
    lines start with `rest`."""
    if not items:
        return [first + last]
    lines, cur = [], first
    for i, item in enumerate(items):
        tok = item + (sep if i < len(items) - 1 else last)
        glue = '' if not cur.strip() or cur.endswith(('[', '(')) else ' '
        if (len(cur) + len(glue) + len(tok) > width and cur.strip()
                and not cur.endswith(('[', '('))):
            lines.append(cur)
            cur = rest + tok
        else:
            cur += glue + tok
    lines.append(cur)
    return lines


def complete_theorem(e):
    """The `_eq` theorem of an entry with bindings or `mode` controls, on a complete frame of its
    operands: the ordinary entry's mirror on the complete frame of the forwarded operands
    (`forward_complete`), with outputs bound by `Arg.output` renamed back."""
    n, t, b, ctl, args = e['name'], e['target'], e['builder'], e['ctl'], e['args']
    D = 'Amdgpu.Dual'
    ops, words, others = {}, [], []
    for ctype, p, role in e['params']:
        if role == 'scalar_in':
            if ctype not in WIDTHS:
                raise Error(f'{n}: no width for the {ctype} operand {p}')
            words.append((p, WIDTHS[ctype]))
            ops[p] = f'.ofWord {p}'
        else:
            others.append(p)
            ops[p] = p
    binders = [f'({" ".join(others)} : Operand)'] + [f'({p} : BitVec {w})' for p, w in words]
    flags, inst = 'flags', '0'
    if b == 'rdna':
        hyps = ['(hv : validateSemantics (resolveCompatibility flags semStrict) = .ok ())']
        flags = '(resolveCompatibility flags semStrict)'
        step = f'{D}.rdna_eq _ _ _ (.complete flags (some 0) exec _) rfl hv'
    elif b == 'gfx1150':
        hyps = []
        step = f'{D}.gfx1150_eq _ _ _ _ rfl'
    elif b == 'gfx1250' and e['allowed'] == '0':
        hyps = []
        step = f'{D}.gfx1250_eq _ _ _ _ _ 0 rfl (by decide)'
    elif b == 'gfx1250':
        hyps = [f'(inst : BitVec 64) (ha : inst &&& ~~~{e["allowed"]} = 0)']
        inst = 'inst'
        step = f'{D}.gfx1250_eq _ _ _ _ _ inst rfl ha'
    else:
        hyps = ['(hs : flags &&& semanticsMask ≠ semStrict ∧',
                '  flags &&& semanticsMask ≠ semStrictWithFpStatus)',
                '(hf : flags &&& fpFlushOutputDenormals = 0)']
        step = f'{D}.mulDx9ZeroGfx1150_eq _ _ _ rfl hs hf'
    bound = []
    for p, k, x in args:
        if k in ('alias', 'output'):
            bound.append((p, ops[x], x, k == 'output'))
        elif k == 'broadcast':
            bound.append((p, f'.ofVgpr (Vector.replicate 32 {x})', p, False))
        else:
            bound.append((p, '.ofVgpr (Vector.replicate 32 (0 : BitVec 32))', p, False))
    backs = [f'("{p}", "{x}")' for p, _, x, back in bound if back]
    fwd = [f'("{p}", {op})' for p, op, _, _ in bound]
    fwd += [f'("{p}", {ops[p]})' for _, p, _ in e['params'] if p not in {b[0] for b in bound}]
    bound = [f'⟨"{p}", some {op if " " not in op else f"({op})"}, "{x}", '
             f'{"true" if back else "false"}⟩' for p, op, x, back in bound]
    inst_lean = f'(some {inst})'
    if ctl == 'mode':
        fwd.insert(0, f'("mode", .ofWord {"(0 : BitVec 64)" if inst == "0" else inst})')
        inst_lean = 'none'
    own = [f'("{p}", {ops[p]})' for _, p, _ in e['params']]
    out = []
    if b == 'mulDx9ZeroGfx1150':
        out += ['/-- Without output flushing, outside the strict modes: the forwarding path',
                f'(`{D}.mulDx9ZeroGfx1150_eq`). -/']
    out.append(f'theorem {n}_eq (flags : BitVec 64) (exec : Option Nat)')
    out += pack('    ', binders, '', '    ', sep='')
    out += [f'    {h}' for h in hyps]
    out[-1] += ' :'
    out += [f'    {n}', f'        (.complete flags (some {inst}) exec']
    out += pack('          [', own, ']) =', '           ')
    if backs:
        out += pack(f'      {D}.renameOut [', backs, '] <$>', '        ')
        out += [f'        {t}', f'          (.complete {flags} {inst_lean} exec']
        out += pack('            [', fwd, ']) := by', '             ')
    else:
        out += [f'      {t}', f'        (.complete {flags} {inst_lean} exec']
        out += pack('          [', fwd, ']) := by', '           ')
    out += [f'  rw [{n},', f'    {step},', f'    {D}.forward_complete']
    out += pack('      (bound := [', bound, '])', '        ')
    out += [f'      (hb := by frame_simp [{D}.bindArgs, pure, Except.pure])]',
            f'  frame_simp [{D}.forwardedOps, {D}.backs, {D}.renameOut_nil_fun]']
    return out


def theorem(e):
    """The `_eq` theorem of an entry: its success path is the ordinary entry's mirror (on any
    frame when it forwards every operand by name with `instruction_flags` controls, else on a
    complete frame, `complete_theorem`)."""
    n, t, b, ctl, args = e['name'], e['target'], e['builder'], e['ctl'], e['args']
    plain = not args and ctl == 'inst'
    D = 'Amdgpu.Dual'
    if b == 'mulDx9ZeroGfx1150' or (b in ('rdna', 'gfx1150', 'gfx1250') and not plain):
        return complete_theorem(e)
    if b == 'rdna':
        hyps = ['(h : f.instructionFlags? = some 0)',
                '(hv : validateSemantics (resolveCompatibility f.flags semStrict) = .ok ())']
        rhs = f'{t} {{ f with flags := resolveCompatibility f.flags semStrict }}'
        proof = (f'({D}.rdna_eq {t} .{ctl} {lean_args(args)} f h hv).trans '
                 f'({D}.forward_nil_self {t} _ f 0 h)')
    elif b == 'gfx1150':
        hyps = ['(h : f.instructionFlags? = some 0)']
        rhs = f'{t} f'
        proof = (f'({D}.gfx1150_eq {t} .{ctl} {lean_args(args)} f h).trans '
                 f'({D}.forward_nil_self {t} _ f 0 h)')
    elif b == 'gfx1250':
        hyps = ['(inst : BitVec 64) (h : f.instructionFlags? = some inst)',
                f'(ha : inst &&& ~~~{e["allowed"]} = 0)']
        rhs = f'{t} f'
        proof = (f'({D}.gfx1250_eq {t} .{ctl} {lean_args(args)} {e["allowed"]} f inst h '
                 f'ha).trans ({D}.forward_nil_self {t} _ f inst h)')
    else:
        hyps = ['(h : f.instructionFlags? = some 0)',
                '(hc : f.flags &&& semanticsMask ≠ semCompatibility)',
                '(hv : validateSemantics (resolveCompatibility f.flags semStrict) = .ok ())']
        rhs = (f'f.exec 32 >>= fun _ => {t} '
               '{ f with flags := resolveCompatibility f.flags semStrict }')
        proof = f'{D}.mulGfx12_eq {t} f h hc hv'
    out = []
    if b == 'mulGfx12':
        out.append(f'/-- Outside Compatibility: the forwarding path (`{D}.mulGfx12_eq`). -/')
    out.append(f'theorem {n}_eq (f : Frame)')
    for h in hyps:
        out.append(f'    {h}')
    out[-1] += ' :'
    out.append(f'    {n} f =')
    out.extend(wrap(f'{rhs} :=', '      ', '        '))
    if ').trans (' in proof:
        a, b = proof.split(').trans (', 1)
        out.extend(wrap(f'{a}).trans', '  ', '    '))
        out.extend(wrap(f'({b}', '    ', '      '))
    else:
        out.extend(wrap(proof, '  ', '    '))
    return out


def render(entries, execute, sha, modules):
    live = [e for e in entries if e['name'] not in DEFERRED]
    deferred = [e for e in entries if e['name'] in DEFERRED]
    imports = sorted({modules[e['target']] for e in live if e['target'] in modules})
    out = []
    w = out.append
    w('-- SPDX-License-Identifier: MIT')
    w('-- Generated by tools/gen/dual_mirrors.py; do not edit.')
    w('import RjArith.Api.DualMirror')
    for m in imports:
        w(f'import {m}')
    w('')
    w('/-!')
    w('# Dual-issue (VOPD) mirrors')
    w('')
    w('Entry-point mirrors of `src/dual/dual.cpp` (RDNA3/RDNA4 VOPDXY), `dual_gfx1150.cpp` and')
    w('`dual_gfx1250.cpp` (CDNA5 VOPD3), declared in `rj_arith_dual.h`. Each evaluates one slot by')
    w('calling the ordinary Wave32 entry point\'s mirror through a builder of')
    w('`RjArith/Api/DualMirror.lean` (`rdna`, `gfx1150`, `gfx1250`, `mulGfx12`,')
    w('`mulDx9ZeroGfx1150`); the `_eq` theorems state each success path as that mirror, on any')
    w('frame, or for slots that bind operands or pass `mode`, on a complete frame of the')
    w('slot\'s operands and the explicit forwarded operand list (`forward_complete`). Outputs,')
    w('status words and NaN freedom are the ordinary entry\'s for the flags it is called with')
    w('(the RDNA prologue resolves Compatibility to strict first, so mode 7 is bit-exact there).')
    if deferred:
        w('')
        w('Not registered yet (their ordinary entry point is translated in a unit that has not')
        w('landed; `DEFERRED` in the generator):')
        for e in deferred:
            out.extend(wrap(f'- `{e["name"]}` (`{e["target"]}`, {DEFERRED[e["name"]]})', '',
                            '  '))
    w('-/')
    w('namespace RjArith.Api')
    w('open RjArith')
    w('')
    for e in live:
        mnem = e['mnemonic'].upper()
        doc = f'`{mnem}`, {SLOT[e["file"]]} slot, Wave32: {describe(e)}'
        lines = wrap(doc, '/-- ', '')
        a, b = e['range']
        lines.append(f'Upstream: {SRC}{e["file"]}:{a}-{b} @ {sha}')
        if e['builder'] == 'gfx1250':
            lines.append(f'Upstream: {SRC}dual_gfx1250.cpp:{execute[0]}-{execute[1]} @ {sha}')
        lines[-1] += ' -/'
        out.extend(lines)
        w(f'def {e["name"]} : Mirror :=')
        t, ctl, args = e['target'], e['ctl'], lean_args(e['args'])
        if e['builder'] == 'gfx1250':
            body = f'Amdgpu.Dual.gfx1250 {t} .{ctl} {args} {e["allowed"]}'
        elif e['builder'] in ('rdna', 'gfx1150'):
            body = f'Amdgpu.Dual.{e["builder"]} {t} .{ctl} {args}'
        elif e['builder'] == 'mulDx9ZeroGfx1150':
            body = f'Amdgpu.Dual.{e["builder"]} {t} {args}'
        else:
            body = f'Amdgpu.Dual.{e["builder"]} {t}'
        out.extend(wrap(body, '  ', '    '))
        w('')
        out.extend(theorem(e))
        w('')
    w('namespace Dual')
    w('')
    w('/-- The dual-issue registry: the entry points of `src/dual/dual.cpp`, `dual_gfx1150.cpp`')
    w('and `dual_gfx1250.cpp` whose ordinary entry point is translated.')
    spans = {}
    for e in live:
        a, b = e['range']
        lo, hi = spans.get(e['file'], (a, b))
        spans[e['file']] = (min(lo, a), max(hi, b))
    cites = [f'Upstream: {SRC}{f}:{spans[f][0]}-{spans[f][1]} @ {sha}' for f in FILES if f in spans]
    cites[-1] += ' -/'
    out.extend(cites)
    w('def registry : List (String × Mirror) :=')
    names = [e['name'] for e in live]
    w(f'  mirrors% [{names[0]},')
    for n in names[1:-1]:
        w(f'    {n},')
    w(f'    {names[-1]}]')
    w('')
    w('end Dual')
    w('')
    w('end RjArith.Api')
    return '\n'.join(out) + '\n'


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('rj', metavar='RJ_DIR',
                    help='emulation/rocjitsu of the pinned rocm-systems checkout')
    ap.add_argument('--check', action='store_true', help='compare with the committed file')
    ap.add_argument('--root', default=ROOT, help='repository root')
    args = ap.parse_args(argv[1:])
    try:
        entries, execute, sha = load(args.root, args.rj)
        modules = mirror_modules(args.root)
        own = {e['name'] for e in entries}
        landed = [f'{e["name"]} ({e["target"]} in {modules[e["target"]]})' for e in entries
                  if e['name'] in DEFERRED and e['target'] in modules]
        if landed:
            raise Error('DEFERRED entries whose target now has a mirror (remove them from '
                        f'DEFERRED): {", ".join(landed)}')
        for e in entries:
            if e['name'] not in DEFERRED and e['target'] not in modules and e['target'] not in own:
                raise Error(f'{e["name"]}: no mirror of {e["target"]} in RjArith/Api '
                            '(add the entry to DEFERRED if its unit has not landed)')
        text = render(entries, execute, sha, modules)
    except Error as err:
        print(f'dual_mirrors: {err}', file=sys.stderr)
        return 2
    count = f'{len(entries) - len(DEFERRED)} entries, {len(DEFERRED)} deferred'
    path = os.path.join(args.root, OUT)
    if args.check:
        try:
            old = open(path).read()
        except OSError as err:
            print(f'dual_mirrors: {err}', file=sys.stderr)
            return 2
        if old == text:
            print(f'dual_mirrors: {OUT} is up to date ({count})')
            return 0
        sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), text.splitlines(True),
                                                   f'{OUT} (committed)', f'{OUT} (generated)'))
        print(f'dual_mirrors: {OUT} differs from the generated file', file=sys.stderr)
        return 1
    try:
        with open(path, 'w') as f:
            f.write(text)
    except OSError as err:
        print(f'dual_mirrors: {err}', file=sys.stderr)
        return 2
    print(f'dual_mirrors: wrote {OUT} ({count})')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv))
    except Exception as err:  # fail closed: exit 1 only means that --check found a difference
        print(f'dual_mirrors: {type(err).__name__}: {err}', file=sys.stderr)
        sys.exit(2)
