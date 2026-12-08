#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M4: definition site, body hash, forwarding shape and static Compatibility
resolution of every rj-arith public entry point.

Indexes every function definition (a name, a balanced parameter list, then `{`)
in the .cpp and .h files under ARITH_DIR/src, with comments and literal contents
masked, and writes one JSON object per record of ENTRY_POINTS_JSONL, in order.

  body_sha256        sha256 of the text strictly between the outer braces, with
                     comments removed and whitespace runs collapsed to one space.
  forwards_to        after a preamble of `flags = resolve_compatibility(...);`
                     and `if (int error = validate_semantics|loose_only(...)) {
                     return error; }` statements, a body that is exactly
                     `return NAME<ARGS>(ARGS);` (no lambda or block in the
                     arguments) forwards: kind `public` if NAME is a public
                     entry, `explicit-template` if the call spells a template
                     argument list, else `internal`. Any other body is `inline`.
                     A body that does not parse has kind null and a
                     parse-failure row. target_is_function_template is true or
                     false when every definition of NAME visible from the entry
                     (same file, else headers, else a unique other file) agrees
                     on a preceding `template`, "unknown" otherwise, and null
                     for inline bodies.
  compat_resolution  per entry, not per call site: the mode literal of the
                     resolve_compatibility call(s), or LOOSE for loose_only,
                     anywhere in the entry body. A body with neither that names
                     public entries (called or passed as callbacks) takes their
                     common resolution, recursively; compat_chain lists the
                     entries followed, depth-first. When such a body is not a
                     direct `return PUBLIC(...)`, compat_via_helper is true and
                     each non-public callee is searched, with the functions it
                     calls transitively, for resolve_compatibility/loose_only
                     calls: a callee that cannot be found, or that resolves to
                     anything but the chain's value, makes the resolution null.
                     A conditional mode argument, differing sites or differing
                     public callees also give null. A body with neither that
                     forwards to a non-public function (explicit-template or
                     internal) takes the forward target's leading resolution
                     (compat_source "forward-target", compat_via_helper true):
                     every visible definition of the target (same lookup as
                     target_is_function_template) runs `flags =
                     resolve_compatibility(flags, LITERAL);` or `if (int error =
                     loose_only(...)) { return error; }` as a top-level statement
                     before any control statement (if, for, while, switch,
                     return, ...; declarations and `validate*` preamble checks
                     may precede it), so the resolution holds on every path, and
                     all definitions agree; a target that is itself such a
                     forwarder is followed. E.g. every MFMA/SMFMAC `evaluate`
                     starts with resolve_compatibility(flags, LOOSE)
                     (mfma_f32.cpp:42). Provisional until the binary is probed.
                     Non-arithmetic entries (no semantics field) get no
                     resolution discrepancies.

Discrepancies go to discrepancies/M4.jsonl next to OUT_JSONL. Each row carries
explanation_key "M4:<cause>:<subject>", where the subject names the specific
helper (with its visible resolution), expression, entry or terminal causes.
Explanations are merged from discrepancies/M4.explanations.json, shaped
{key: {"text": ..., "expected_rows": N}}; a key whose matched row count is not N
adds an unexplained stale-explanation row.

Usage: resolve_impl.py ARITH_DIR ENTRY_POINTS_JSONL OUT_JSONL
  ARITH_DIR is emulation/rocjitsu/lib/arith.
"""
import bisect
import collections
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

PREFIX = 'emulation/rocjitsu/lib/arith/'
CALLISH = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
TRAILER = re.compile(r'\s*(?:(?:const|noexcept|override|final)\b\s*)*')
NUMBER = re.compile(r'\d(?:[eEpP][+-]|[\w.\'])*')
TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_]\w*'
                   r'|\.?\d(?:[eEpP][+-]|[\w.\'])*|::|->|\S')
IDENT = re.compile(r'[A-Za-z_]\w*$')
SEMANTICS = re.compile(r'RJ_ARITH_SEMANTICS_\w+$')
LOOSE = 'RJ_ARITH_SEMANTICS_LOOSE'
RESOLVERS = ('resolve_compatibility', 'loose_only')
OPENERS = {')': '(', ']': '[', '}': '{'}
NOT_CALLS = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'alignof', 'alignas', 'decltype',
             'static_assert', 'static_cast', 'reinterpret_cast', 'const_cast', 'dynamic_cast',
             'noexcept', 'constexpr', 'typeid', 'catch', 'throw', 'void', 'bool', 'char', 'short',
             'int', 'long', 'float', 'double', 'unsigned', 'signed', 'auto'}
BEFORE_CALL = {'return', 'else', 'case', 'throw', 'new', 'delete', 'co_return'}
# Statements that end the search for a leading (unconditional) resolution.
LEADING_STOP = {'if', 'for', 'while', 'do', 'switch', 'return', 'goto', 'case', 'default', 'else',
                'try', 'throw', 'break', 'continue', 'co_return', '{'}

# Survey statistics (tools/prototypes/entry_scan.py at the pin) that M4 re-derives.
SURVEY = {
    'definitions': 4067,
    'single_return_forwarders': 1955,
    'distinct_forward_targets': 217,
    'top_forward_targets': [['compare_with_signaling_clamp', 288], ['compare_gfx1150', 192],
                            ['compare_relational_gfx950', 168], ['evaluate', 147],
                            ['convert', 143]],
    'entries_calling_public': 1407,
    'gfx1250_entries': 290,
    'gfx1250_calling_public': 92,
    'distinct_internal_callees': 188,
}


def mask(text):
    """Blank comments in `code`; additionally blank literal contents in `masked`.
    Both keep every offset and newline of `text`. A literal ends at its closing
    quote or at the end of the line; a quote inside a number is a digit separator."""
    code, masked = list(text), list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith('//', i) or text.startswith('/*', i):
            if text[i + 1] == '/':
                j = text.find('\n', i)
                j = n if j < 0 else j
            else:
                j = text.find('*/', i + 2)
                j = n if j < 0 else j + 2
            for k in range(i, j):
                if text[k] != '\n':
                    code[k] = masked[k] = ' '
            i = j
        elif c.isdigit() and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == '_')):
            i = NUMBER.match(text, i).end()
        elif c in '"\'':
            j = i + 1
            while j < n and text[j] not in (c, '\n'):
                j += 2 if text[j] == '\\' else 1
            for k in range(i + 1, min(j, n)):
                if text[k] != '\n':
                    masked[k] = ' '
            i = j + 1 if j < n and text[j] == c else j
        else:
            i += 1
    return ''.join(code), ''.join(masked)


def pair(masked):
    """({open: close}, [offsets of unmatched brackets]) for (), [] and {}."""
    pairs, stack, bad = {}, [], []
    for m in re.finditer(r'[()\[\]{}]', masked):
        i, c = m.start(), m.group()
        if c in '([{':
            stack.append(i)
        elif stack and masked[stack[-1]] == OPENERS[c]:
            pairs[stack.pop()] = i
        else:
            bad.append(i)
    return pairs, sorted(bad + stack)


class Body:
    """Token view of one function body (preprocessor lines dropped)."""

    def __init__(self, code):
        self.text = '\n'.join('' if l.lstrip().startswith('#') else l for l in code.split('\n'))
        found = list(TOKEN.finditer(self.text))
        self.toks = [m.group() for m in found]
        self.spans = [m.span() for m in found]
        self.error, self._callees = None, None
        depth = []
        for t in self.toks:
            if t in ('(', '[', '{'):
                depth.append(t)
            elif t in OPENERS and (not depth or depth.pop() != OPENERS[t]):
                self.error = f'unbalanced `{t}` in body'
                break
        if depth and not self.error:
            self.error = f'unclosed `{depth[-1]}` in body'

    def tok(self, i):
        return self.toks[i] if 0 <= i < len(self.toks) else ''

    def close(self, i):
        depth = 0
        for j in range(i, len(self.toks)):
            if self.toks[j] in ('(', '[', '{'):
                depth += 1
            elif self.toks[j] in OPENERS:
                depth -= 1
                if depth == 0:
                    return j
        return None

    def template_close(self, i):
        depth, j = 0, i
        while j < len(self.toks):
            t = self.toks[j]
            if t in ('(', '['):
                j = self.close(j)
                if j is None:
                    return None
            elif t == '<':
                depth += 1
            elif t == '>':
                depth -= 1
                if depth == 0:
                    return j
            elif t in (';', '{', '}', ')', ']'):
                return None
            j += 1
        return None

    def text_of(self, lo, hi):
        return ' '.join(self.text[self.spans[lo][0]:self.spans[hi - 1][1]].split()) if hi > lo else ''

    def split(self, lo, hi, angles):
        """Texts of the top-level comma-separated items in toks[lo:hi]."""
        items, depth, start = [], 0, lo
        for j in range(lo, hi):
            t = self.toks[j]
            if t in ('(', '[', '{') or (angles and t == '<'):
                depth += 1
            elif t in OPENERS or (angles and t == '>'):
                depth -= 1
            elif t == ',' and depth == 0:
                items.append(self.text_of(start, j))
                start = j + 1
        if hi > lo:
            items.append(self.text_of(start, hi))
        return items

    def name_end(self, i):
        """Index of the last identifier of a (qualified) name starting at i, or None."""
        if self.tok(i) == '::':
            i += 1
        if not IDENT.match(self.tok(i)):
            return None
        while self.tok(i + 1) == '::' and IDENT.match(self.tok(i + 2)):
            i += 2
        return i

    def name_start(self, k):
        while self.tok(k - 1) == '::' and IDENT.match(self.tok(k - 2)):
            k -= 2
        return k - 1 if self.tok(k - 1) == '::' else k

    def call(self, k):
        """(template_args or None, lparen, rparen) if the identifier at k is called."""
        j, targs = k + 1, None
        if self.tok(j) == '<':
            c = self.template_close(j)
            if c is None:
                return None
            targs, j = self.split(j + 1, c, True), c + 1
        if self.tok(j) != '(':
            return None
        r = self.close(j)
        return None if r is None else (targs, j, r)

    def preamble_end(self):
        i = 0
        while True:
            t = self.toks[i:i + 5]
            if t[:2] == ['flags', '=']:
                k = self.name_end(i + 2)
                c = k is not None and self.toks[k] == 'resolve_compatibility' and self.call(k)
                if c and self.tok(c[2] + 1) == ';':
                    i = c[2] + 2
                    continue
            if t == ['if', '(', 'int', 'error', '=']:
                k = self.name_end(i + 5)
                c = k is not None and self.toks[k] in ('validate_semantics', 'loose_only') and \
                    self.call(k)
                if c and self.toks[c[2] + 1:c[2] + 7] == [')', '{', 'return', 'error', ';', '}']:
                    i = c[2] + 7
                    continue
            return i

    def forwarding(self, public):
        """(kind, name, template_args, preamble_len) of the forwarding return, or None.
        Sets self.error when `return NAME<` is not followed by a parsable argument list."""
        p = self.preamble_end()
        if self.tok(p) != 'return':
            return None
        k = self.name_end(p + 1)
        if k is not None and self.tok(k + 1) == '<' and self.template_close(k + 1) is None:
            self.error = f'template argument list after `return {self.toks[k]}<` does not parse'
            return None
        c = k is not None and self.call(k)
        if not c or c[2] + 2 != len(self.toks) or self.toks[c[2] + 1] != ';' or \
                '{' in self.toks[c[1]:c[2]]:
            return None
        name = self.toks[k]
        kind = 'public' if name in public else 'explicit-template' if c[0] is not None else 'internal'
        return kind, name, c[0] or [], p

    def callees(self, public):
        """Names called as free functions, unqualified, first-appearance order."""
        if self._callees is not None:
            return self._callees
        out = self._callees = []
        for k, t in enumerate(self.toks):
            if not IDENT.match(t) or self.tok(k + 1) == '::' or t in NOT_CALLS or \
                    t.endswith('_t') or t in public or not self.call(k):
                continue
            prev = self.tok(self.name_start(k) - 1)
            if prev in ('.', '->') or (IDENT.match(prev) and prev not in BEFORE_CALL):
                continue  # member call, or a declaration `T name(...)`
            if t not in out:
                out.append(t)
        return out

    def leading_resolution(self):
        """The mode literal of a resolve_compatibility/loose_only call that runs on every path:
        `flags = resolve_compatibility(flags, LITERAL);` or `if (int error = loose_only(...)) {
        return error; }` as a top-level statement before any control statement. Declarations,
        expression statements without a resolver and `if (int error = validate*(...)) { return
        error; }` checks may precede it. None otherwise (also for a non-literal mode)."""
        i, n = 0, len(self.toks)
        while i < n:
            if self.toks[i:i + 2] == ['flags', '=']:
                k = self.name_end(i + 2)
                c = k is not None and self.toks[k] == 'resolve_compatibility' and self.call(k)
                if c and self.tok(c[2] + 1) == ';':
                    args = self.split(c[1] + 1, c[2], False)
                    mode = args[1] if len(args) > 1 else ''
                    return mode if SEMANTICS.match(mode) else None
            if self.toks[i:i + 5] == ['if', '(', 'int', 'error', '=']:
                k = self.name_end(i + 5)
                c = k is not None and self.call(k)
                if c and self.toks[c[2] + 1:c[2] + 7] == [')', '{', 'return', 'error', ';', '}']:
                    if self.toks[k] == 'loose_only':
                        return LOOSE
                    if self.toks[k].startswith('validate'):
                        i = c[2] + 7
                        continue
                return None
            if self.toks[i] in LEADING_STOP:
                return None
            j = i
            while j < n and self.toks[j] != ';':
                if self.toks[j] in RESOLVERS:
                    return None
                if self.toks[j] in ('(', '[', '{'):
                    j = self.close(j)
                    if j is None:
                        return None
                j += 1
            i = j + 1
        return None

    def compat_sites(self):
        """[(source, mode)] for resolve_compatibility / loose_only calls in the body."""
        sites = []
        for k, t in enumerate(self.toks):
            if t in RESOLVERS and self.tok(k - 1) not in ('.', '->'):
                c = self.call(k)
                if c:
                    args = self.split(c[1] + 1, c[2], False)
                    sites.append((t, LOOSE if t == 'loose_only' else args[1] if len(args) > 1 else ''))
        return sites


class Function:
    def __init__(self, rel, line, is_template, code, error):
        self.rel, self.line, self.is_template, self.code, self.error = rel, line, is_template, code, error
        self._body = None

    @property
    def body(self):
        if self._body is None and self.code is not None:
            self._body = Body(self.code)
        return self._body


class Index:
    """Every function definition under ARITH_DIR/src, by file and by name."""

    def __init__(self, arith):
        self.files, self.errors = {}, []
        self.by_name = collections.defaultdict(list)
        for path in sorted((arith / 'src').rglob('*')):
            if path.suffix in ('.cpp', '.h'):
                self.scan(path.relative_to(arith).as_posix(), path.read_text())

    def scan(self, rel, text):
        code, masked = mask(text)
        starts = [0] + [m.end() for m in re.finditer('\n', masked)]
        pairs, bad = pair(masked)
        for pos in bad:
            self.errors.append((rel, bisect.bisect_right(starts, pos), f'unmatched `{masked[pos]}`'))
        funcs = collections.defaultdict(list)
        for m in CALLISH.finditer(masked):
            name = m.group(1)
            close = pairs.get(m.end() - 1)
            if name in NOT_CALLS or close is None:
                continue
            k = TRAILER.match(masked, close + 1).end()
            if k >= len(masked) or masked[k] != '{':
                continue
            end = pairs.get(k)
            line = bisect.bisect_right(starts, m.start())
            head = masked[max(masked.rfind(c, 0, m.start()) for c in ';{}') + 1:m.start()]
            funcs[name].append(Function(
                rel, line, bool(re.search(r'\btemplate\b', head)),
                None if end is None else code[k + 1:end],
                f'{PREFIX}{rel}:{line}: unbalanced body of {name}' if end is None else None))
        self.files[rel] = funcs
        for name in funcs:
            self.by_name[name].append(rel)

    def lookup(self, name, rel):
        """Definitions of name visible from rel: same file, else headers, else a unique file."""
        if name in self.files.get(rel, {}):
            return self.files[rel][name]
        where = self.by_name.get(name, [])
        headers = [f for r in where if r.endswith('.h') for f in self.files[r][name]]
        if headers:
            return headers
        return self.files[where[0]][name] if len(where) == 1 else []


def summary(modes, unseen=False):
    """Compact text for a set of resolution modes found in helpers."""
    if modes is None:
        return 'unseen'
    parts = sorted({m.replace('RJ_ARITH_SEMANTICS_', '') if SEMANTICS.match(m) else 'conditional'
                    for m in modes}) or ['none']
    return '+'.join(parts + (['unseen'] if unseen else []))


def main():
    arith, entries_path, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    entries = [json.loads(l) for l in open(entries_path)]
    declared = {e['entry']: e for e in entries}
    lock = json.load(open(pathlib.Path(out).parent.parent / 'upstream.lock.json'))
    commit = lock['rocm_systems']['commit']
    index = Index(arith)
    defs = {n: [f for r in rels for f in index.files[r][n]]
            for n, rels in index.by_name.items() if n.startswith('rj_arith_')}
    public = set(declared) | set(defs)
    disc = []  # (entry, cause, subject, detail)

    try:
        head = subprocess.run(['git', '-C', str(arith), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        head = f'unknown ({exc})'
    if head != commit:
        disc.append(('upstream:ARITH_DIR', 'upstream-mismatch', f'head={head}',
                     f'ARITH_DIR HEAD {head} differs from upstream.lock.json commit {commit}'))
    for rel, line, what in index.errors:
        disc.append((f'{PREFIX}{rel}:{line}', 'parse-failure', f'at={rel}:{line}',
                     f'{PREFIX}{rel}:{line}: {what}'))

    helper_cache = {}

    def helper_resolution(name, rel):
        if (name, rel) not in helper_cache:
            helper_cache[name, rel] = helper_modes(name, rel, set())
        return helper_cache[name, rel]

    def helper_modes(name, rel, seen):
        """Resolution modes reachable through name's visible definitions, or None if unseen."""
        found = index.lookup(name, rel)
        if not found or any(f.body is None or f.body.error for f in found):
            return None
        modes = set()
        for f in found:
            if id(f) in seen:
                continue
            seen.add(id(f))
            modes.update(m for _, m in f.body.compat_sites())
            for c in f.body.callees(public):
                if c not in RESOLVERS:
                    modes |= helper_modes(c, f.rel, seen) or set()
        return modes

    def where(name, rel):
        found = index.lookup(name, rel)
        return f'{found[0].rel}:{name}' if found else f'?:{name}'

    def target_resolution(name, rel, seen):
        """The leading resolution (Body.leading_resolution) shared by every visible definition
        of a non-public forward target, following targets that only forward; else None."""
        found = index.lookup(name, rel)
        if not found or any(f.body is None or f.body.error for f in found):
            return None
        modes = set()
        for f in found:
            if id(f) in seen:
                return None
            mode = f.body.leading_resolution()
            if mode is None:
                fw = f.body.forwarding(public)
                if fw and fw[0] in ('explicit-template', 'internal') and not f.body.error:
                    mode = target_resolution(fw[1], f.rel, seen | {id(f)})
            modes.add(mode)
        return modes.pop() if len(modes) == 1 else None

    info = {}
    for name, sites in defs.items():
        fn = sites[0]
        body = fn.body
        fw = body.forwarding(public) if body else None
        error = fn.error or (body.error and f'{PREFIX}{fn.rel}:{fn.line}: {body.error}')
        if error or not fw:
            forwards = {'kind': None if error else 'inline', 'name': None, 'template_args': [],
                        'target_is_function_template': None}
        else:
            found = index.lookup(fw[1], fn.rel)
            flags = {f.is_template for f in found}
            forwards = {'kind': fw[0], 'name': fw[1], 'template_args': fw[2],
                        'target_is_function_template': False if fw[0] == 'public' else
                        flags.pop() if len(flags) == 1 else 'unknown'}
        callees = body.callees(public) if body else []
        info[name] = {
            'fn': fn, 'error': error, 'forwards_to': forwards, 'callees': callees,
            'defined_at': f'{PREFIX}{fn.rel}:{fn.line}',
            'body_sha256': hashlib.sha256(' '.join(fn.code.split()).encode()).hexdigest()
            if fn.code is not None else None,
            'bare_return': bool(fw) and fw[3] == 0,
            'public_callees': list(dict.fromkeys(t for t in body.toks if t in public and t != name))
            if body else [],
            'sites': body.compat_sites() if body else [],
            'helpers': {c: helper_resolution(c, fn.rel) for c in callees
                        if c not in RESOLVERS and not c.startswith('__builtin_')},
        }

    Result = collections.namedtuple('Result', 'value source chain via problem ends')
    memo = {}

    def resolve(name, stack=()):
        """Static resolution of a defined entry; problem is (cause, subject, detail)."""
        if name in memo:
            return memo[name]
        r = info[name]
        modes = list(dict.fromkeys(m for _, m in r['sites']))
        subs = [p for p in r['public_callees'] if p in info and p not in stack]
        helpers = r['helpers']
        if r['error']:
            res = Result(None, 'none', [], False, ('parse-failure', f'entry={name}', r['error']), None)
        elif r['sites']:
            source = r['sites'][0][0]
            if len(modes) == 1 and SEMANTICS.match(modes[0]):
                res = Result(modes[0], source, [], False, None, None)
            elif len(modes) == 1:
                res = Result(None, source, [], False, ('conditional-resolution', f'expr={modes[0]}',
                                                       f'mode argument is `{modes[0]}`'), None)
            else:
                res = Result(None, source, [], False, ('mixed-resolution', f'entry={name}',
                             'body resolves to ' + ', '.join(f'`{m}`' for m in modes)), None)
        elif subs:
            got = [resolve(p, stack + (name,)) for p in subs]
            chain = list(dict.fromkeys(q for p, g in zip(subs, got) for q in [p] + g.chain))
            values = {g.value for g in got}
            value = values.pop() if len(values) == 1 else None
            via = any(g.via for g in got)
            ends = sorted({e for g in got for e in (
                [f'resolved={summary({g.value})}'] if g.value else
                g.ends if g.problem[0] == 'unresolved-chain' else [f'{g.problem[0]}:{g.problem[1]}'])})
            problem = None
            if r['forwards_to']['kind'] != 'public':
                via = True
                bad = {c: m for c, m in helpers.items() if m is None or (m and m != {value})}
                if bad:
                    subject = ';'.join(f'helper={where(c, r["fn"].rel)};resolves={summary(m)}'
                                       for c, m in sorted(bad.items()))
                    subject += f';chain={summary({value}) if value else "null"}'
                    problem = ('helper-resolution', subject,
                               'forwarded through non-public helper(s) that resolve or cannot be '
                               f'read ({subject})')
                    value = None
            if value is None and problem is None:
                problem = ('unresolved-chain', 'ends=' + '|'.join(ends), 'followed ' + ', '.join(
                    f'{p} ({g.value or "null"})' for p, g in zip(subs, got)))
            res = Result(value, 'forwarded', chain, via, problem, ends)
        else:
            fw = r['forwards_to']
            lead = (target_resolution(fw['name'], r['fn'].rel, frozenset())
                    if fw['kind'] in ('explicit-template', 'internal') else None)
            if lead:
                res = Result(lead, 'forward-target', [], True, None, None)
            else:
                unseen = any(m is None for m in helpers.values())
                seen_modes = set().union(*[m for m in helpers.values() if m])
                resolves = summary(seen_modes, unseen)
                if fw['name']:
                    subject = f'helper={where(fw["name"], r["fn"].rel)};resolves={resolves}'
                    how = f'forwards to {fw["kind"]} `{fw["name"]}`'
                else:
                    subject, how = f'inline={r["fn"].rel};resolves={resolves}', 'is inline'
                res = Result(None, 'none', [], False, ('no-resolution-in-body', subject,
                             f'no resolve_compatibility or loose_only in the body and no public '
                             f'entry referenced; body {how}; its callees resolve {resolves}'), None)
        memo[name] = res
        return res

    rows = []
    for e in entries:
        name = e['entry']
        r = info.get(name)
        if r is None:
            disc.append((name, 'no-definition', f'entry={name}',
                         'declared but no rj_arith_* definition under src/'))
            rows.append({'entry': name, 'upstream_commit': commit, 'defined_at': None,
                         'body_sha256': None, 'compat_resolution': None, 'compat_source': 'none',
                         'compat_chain': [], 'compat_via_helper': False,
                         'forwards_to': {'kind': None, 'name': None, 'template_args': [],
                                         'target_is_function_template': None},
                         'public_callees': [], 'callees': []})
            continue
        if len(defs[name]) > 1:
            disc.append((name, 'multiple-definitions', f'entry={name}', ', '.join(
                f'{f.rel}:{f.line}' for f in defs[name])))
        res = resolve(name)
        if res.problem and (e['category'] == 'arithmetic' or res.problem[0] == 'parse-failure'):
            disc.append((name,) + res.problem)
        rows.append({'entry': name, 'upstream_commit': commit, 'defined_at': r['defined_at'],
                     'body_sha256': r['body_sha256'], 'compat_resolution': res.value,
                     'compat_source': res.source, 'compat_chain': res.chain,
                     'compat_via_helper': res.via, 'forwards_to': r['forwards_to'],
                     'public_callees': r['public_callees'], 'callees': r['callees']})
    for name in sorted(set(defs) - set(declared)):
        disc.append((name, 'undeclared-definition', f'entry={name}', 'defined at ' + ', '.join(
            f'{f.rel}:{f.line}' for f in defs[name]) + ' but not in entry_points.jsonl'))

    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, separators=(',', ':')) + '\n')

    # Re-derive the survey statistics from the same data.
    bare = [info[n] for n in declared if n in info and info[n]['bare_return']]
    targets = collections.Counter(r['forwards_to']['name'] for r in bare)
    g1250 = [n for n in declared if n.endswith('_gfx1250') and n in info]
    got = {
        'definitions': sum(len(v) for v in defs.values()),
        'single_return_forwarders': len(bare),
        'distinct_forward_targets': len(targets),
        'top_forward_targets': [list(t) for t in targets.most_common(5)],
        'entries_calling_public': sum(1 for n in declared if n in info and info[n]['public_callees']),
        'gfx1250_entries': len(g1250),
        'gfx1250_calling_public': sum(1 for n in g1250 if info[n]['public_callees']),
        'distinct_internal_callees': len({c for n in declared if n in info for c in info[n]['callees']}),
    }
    for key, want in SURVEY.items():
        if got[key] != want:
            disc.append((f'survey:{key}', 'survey-statistic',
                         f'{key};survey={json.dumps(want)};m4={json.dumps(got[key])}',
                         f'survey {json.dumps(want)}, M4 {json.dumps(got[key])}'))

    disc_dir = os.path.join(os.path.dirname(out), 'discrepancies')
    os.makedirs(disc_dir, exist_ok=True)
    exp_path = os.path.join(disc_dir, 'M4.explanations.json')
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    out_rows = []
    for name, cause, subject, detail in disc:
        key = f'M4:{cause}:{subject}'
        out_rows.append({'method': 'M4', 'entry': name, 'issue': f'{cause}: {detail}',
                         'explanation_key': key, 'explanation': explanations.get(key, {}).get('text')})
    matched = collections.Counter(r['explanation_key'] for r in out_rows)
    for key, exp in sorted(explanations.items()):
        if matched[key] != exp.get('expected_rows'):
            out_rows.append({'method': 'M4', 'entry': key, 'issue': f'stale-explanation: expects '
                             f'{exp.get("expected_rows")} rows, matched {matched[key]}',
                             'explanation_key': None, 'explanation': None})
    with open(os.path.join(disc_dir, 'M4.jsonl'), 'w') as f:
        for r in out_rows:
            f.write(json.dumps(r) + '\n')

    kinds = collections.Counter(r['forwards_to']['kind'] for r in rows)
    templates = {r['forwards_to']['name'] for r in rows
                 if r['forwards_to']['kind'] == 'explicit-template'}
    compat = collections.Counter((r['compat_resolution'] or 'null').replace('RJ_ARITH_SEMANTICS_', '')
                                 for r in rows)
    unexplained = sum(1 for r in out_rows if not r['explanation'])
    print(f'{len(rows)} records; kinds {dict(kinds.most_common())}; {len(templates)} distinct '
          f'explicit templates; {got["entries_calling_public"]} entries call public entries; '
          f'{sum(r["compat_via_helper"] for r in rows)} via helper; compat '
          f'{dict(compat.most_common())}; {len(out_rows)} discrepancies, {unexplained} unexplained')


if __name__ == '__main__':
    main()
