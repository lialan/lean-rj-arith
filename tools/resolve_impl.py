#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""M4: definition site, body hash, forwarding shape and static Compatibility
resolution of every rj-arith public entry point.

Scans every .cpp and .h under ARITH_DIR/src for function definitions named
rj_arith_* (the name, a balanced parameter list, then `{`), brace-matches the
body with comments and string literals masked, and writes one JSON object per
record of ENTRY_POINTS_JSONL, in that file's order.

  body_sha256        sha256 of the text strictly between the outer braces, with
                     comments removed and whitespace runs collapsed to one space.
  forwards_to        after a preamble of `flags = resolve_compatibility(...);`
                     and `if (int error = validate_semantics|loose_only(...)) {
                     return error; }` statements, a body that is exactly
                     `return NAME<ARGS>(ARGS);` (no lambda or block in the
                     arguments) forwards: kind `public` if NAME is a public
                     entry, else `template` if it has an explicit template
                     argument list, else `internal`. Any other body is `inline`.
  compat_resolution  per entry, not per call site: the mode literal of the
                     resolve_compatibility call(s), or LOOSE for loose_only,
                     anywhere in the entry body. A body with neither that names
                     public entries (called or passed as callbacks) takes their
                     common resolution, recursively; compat_chain lists the
                     entries followed, depth-first. Internal helpers are not
                     read; a conditional mode argument, differing sites or
                     differing public callees give null. Provisional until the
                     binary is probed. Non-arithmetic entries (no semantics
                     field) get no unresolved-resolution discrepancy.

Discrepancies go to discrepancies/M4.jsonl next to OUT_JSONL. Explanations are
merged from discrepancies/M4.explanations.json, keyed "M4:<entry>" or, for rows
sharing a cause, "M4:<subject>" (the issue text before its first colon).

Usage: resolve_impl.py ARITH_DIR ENTRY_POINTS_JSONL OUT_JSONL
  ARITH_DIR is emulation/rocjitsu/lib/arith.
"""
import collections
import hashlib
import json
import os
import pathlib
import re
import sys

PREFIX = 'emulation/rocjitsu/lib/arith/'
NAME = re.compile(r'\brj_arith_\w+(?=\s*\()')
TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_]\w*'
                   r'|\.?\d(?:[eEpP][+-]|[\w.\'])*|::|->|\S')
IDENT = re.compile(r'[A-Za-z_]\w*$')
SEMANTICS = re.compile(r'RJ_ARITH_SEMANTICS_\w+$')
LOOSE = 'RJ_ARITH_SEMANTICS_LOOSE'
CLOSERS = {'(': ')', '[': ']', '{': '}'}
NOT_CALLS = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'alignof', 'alignas', 'decltype',
             'static_assert', 'static_cast', 'reinterpret_cast', 'const_cast', 'dynamic_cast',
             'noexcept', 'constexpr', 'typeid', 'catch', 'throw', 'void', 'bool', 'char', 'short',
             'int', 'long', 'float', 'double', 'unsigned', 'signed', 'auto'}
BEFORE_CALL = {'return', 'else', 'case', 'throw', 'new', 'delete', 'co_return'}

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
    Both keep every offset and newline of `text`."""
    code, masked = list(text), list(text)
    i, n = 0, len(text)
    while i < n:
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
        elif text[i] in '"\'':
            j = i + 1
            while j < n and text[j] != text[i]:
                j += 2 if text[j] == '\\' else 1
            for k in range(i + 1, min(j, n)):
                masked[k] = ' '
            i = j + 1
        else:
            i += 1
    return ''.join(code), ''.join(masked)


def match(text, i):
    """Index of the bracket closing text[i] (text has no comments or literals)."""
    depth = 0
    for j in range(i, len(text)):
        if text[j] in '([{':
            depth += 1
        elif text[j] in ')]}':
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f'unbalanced bracket at offset {i}')


def definitions(arith):
    """name -> [(relpath, line, body_code)] for every rj_arith_* definition under src/."""
    found = collections.defaultdict(list)
    for path in sorted((arith / 'src').rglob('*')):
        if path.suffix not in ('.cpp', '.h'):
            continue
        code, masked = mask(path.read_text())
        for m in NAME.finditer(masked):
            close = match(masked, masked.index('(', m.end()))
            k = close + 1
            while k < len(masked) and masked[k].isspace():
                k += 1
            if k == len(masked) or masked[k] != '{':
                continue
            line = masked.count('\n', 0, m.start()) + 1
            rel = path.relative_to(arith).as_posix()
            found[m.group()].append((rel, line, code[k + 1:match(masked, k)]))
    return found


class Body:
    """Token view of one entry body (preprocessor lines dropped)."""

    def __init__(self, code):
        self.text = '\n'.join('' if l.lstrip().startswith('#') else l for l in code.split('\n'))
        found = list(TOKEN.finditer(self.text))
        self.toks = [m.group() for m in found]
        self.spans = [m.span() for m in found]

    def tok(self, i):
        return self.toks[i] if 0 <= i < len(self.toks) else ''

    def close(self, i):
        depth = 0
        for j in range(i, len(self.toks)):
            if self.toks[j] in CLOSERS:
                depth += 1
            elif self.toks[j] in (')', ']', '}'):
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
            if t in CLOSERS or (angles and t == '<'):
                depth += 1
            elif t in (')', ']', '}') or (angles and t == '>'):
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
        """(kind, name, template_args, preamble_len) of the forwarding return, or None."""
        p = self.preamble_end()
        if self.tok(p) != 'return':
            return None
        k = self.name_end(p + 1)
        c = k is not None and self.call(k)
        if not c or c[2] + 2 != len(self.toks) or self.toks[c[2] + 1] != ';' or \
                '{' in self.toks[c[1]:c[2]]:
            return None
        name = self.toks[k]
        kind = 'public' if name in public else 'template' if c[0] is not None else 'internal'
        return kind, name, c[0] or [], p

    def callees(self, public):
        """Names called as free functions, unqualified, first-appearance order."""
        out = []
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

    def compat_sites(self):
        """[(source, mode)] for resolve_compatibility / loose_only calls in the body."""
        sites = []
        for k, t in enumerate(self.toks):
            if t in ('resolve_compatibility', 'loose_only') and self.tok(k - 1) not in ('.', '->'):
                c = self.call(k)
                if c:
                    args = self.split(c[1] + 1, c[2], False)
                    sites.append((t, LOOSE if t == 'loose_only' else args[1] if len(args) > 1 else ''))
        return sites


def main():
    arith, entries_path, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    entries = [json.loads(l) for l in open(entries_path)]
    declared = {e['entry']: e for e in entries}
    lock = json.load(open(pathlib.Path(out).parent.parent / 'upstream.lock.json'))
    commit = lock['rocm_systems']['commit']
    defs = definitions(arith)
    public = set(declared) | set(defs)
    disc = []

    info = {}
    for name, sites in defs.items():
        rel, line, code = sites[0]
        body = Body(code)
        fw = body.forwarding(public)
        csites = body.compat_sites()
        info[name] = {
            'defined_at': f'{PREFIX}{rel}:{line}',
            'body_sha256': hashlib.sha256(' '.join(code.split()).encode()).hexdigest(),
            'forwards_to': {'kind': fw[0], 'name': fw[1], 'template_args': fw[2]} if fw else
                           {'kind': 'inline', 'name': None, 'template_args': []},
            'bare_return': bool(fw) and fw[3] == 0,
            'public_callees': list(dict.fromkeys(t for t in body.toks if t in public and t != name)),
            'callees': body.callees(public),
            'sites': csites,
        }

    memo = {}

    def resolve(name, stack=()):
        """(resolution, source, chain, problem) for a defined entry."""
        if name in memo:
            return memo[name]
        r = info[name]
        modes = list(dict.fromkeys(m for _, m in r['sites']))
        subs = [p for p in r['public_callees'] if p in info and p not in stack]
        if r['sites']:
            source = r['sites'][0][0]
            if len(modes) == 1 and SEMANTICS.match(modes[0]):
                res = (modes[0], source, [], None)
            elif len(modes) == 1:
                res = (None, source, [], f'conditional-resolution: mode argument is `{modes[0]}`')
            else:
                res = (None, source, [], 'mixed-resolution: body resolves to '
                       + ', '.join(f'`{m}`' for m in modes))
        elif subs:
            got = [resolve(p, stack + (name,)) for p in subs]
            chain = list(dict.fromkeys(q for p, g in zip(subs, got) for q in [p] + g[2]))
            values = {g[0] for g in got}
            if len(values) == 1 and None not in values:
                res = (values.pop(), 'forwarded', chain, None)
            else:
                res = (None, 'forwarded', chain, 'unresolved-chain: followed '
                       + ', '.join(f'{p} ({g[0] or "null"})' for p, g in zip(subs, got)))
        else:
            fw = r['forwards_to']
            how = f'forwards to {fw["kind"]} `{fw["name"]}`' if fw['name'] else 'is inline'
            res = (None, 'none', [], 'no-resolution-in-body: no resolve_compatibility or '
                   f'loose_only in the body and no public entry referenced; body {how}')
        memo[name] = res
        return res

    rows = []
    for e in entries:
        name = e['entry']
        r = info.get(name)
        if r is None:
            disc.append((name, 'no-definition: declared but no rj_arith_* definition under src/'))
            rows.append({'entry': name, 'upstream_commit': commit, 'defined_at': None,
                         'body_sha256': None, 'compat_resolution': None, 'compat_source': 'none',
                         'compat_chain': [], 'forwards_to': {'kind': None, 'name': None,
                                                             'template_args': []},
                         'public_callees': [], 'callees': []})
            continue
        if len(defs[name]) > 1:
            disc.append((name, 'multiple-definitions: ' + ', '.join(
                f'{rel}:{line}' for rel, line, _ in defs[name])))
        resolution, source, chain, problem = resolve(name)
        if problem and e['category'] == 'arithmetic':
            disc.append((name, problem))
        rows.append({'entry': name, 'upstream_commit': commit, 'defined_at': r['defined_at'],
                     'body_sha256': r['body_sha256'], 'compat_resolution': resolution,
                     'compat_source': source, 'compat_chain': chain,
                     'forwards_to': r['forwards_to'], 'public_callees': r['public_callees'],
                     'callees': r['callees']})
    for name in sorted(set(defs) - set(declared)):
        disc.append((name, 'undeclared-definition: defined at '
                     + ', '.join(f'{rel}:{line}' for rel, line, _ in defs[name])
                     + ' but not in entry_points.jsonl'))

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
            disc.append((f'survey:{key}', f'survey-statistic: survey {json.dumps(want)}, '
                         f'M4 {json.dumps(got[key])}'))

    disc_dir = os.path.join(os.path.dirname(out), 'discrepancies')
    os.makedirs(disc_dir, exist_ok=True)
    exp_path = os.path.join(disc_dir, 'M4.explanations.json')
    explanations = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
    unexplained = 0
    with open(os.path.join(disc_dir, 'M4.jsonl'), 'w') as f:
        for name, issue in disc:
            text = explanations.get(f'M4:{name}') or explanations.get(f'M4:{issue.split(":")[0]}')
            unexplained += not text
            f.write(json.dumps({'method': 'M4', 'entry': name, 'issue': issue,
                                'explanation': text}) + '\n')

    kinds = collections.Counter(r['forwards_to']['kind'] for r in rows)
    templates = {r['forwards_to']['name'] for r in rows if r['forwards_to']['kind'] == 'template'}
    compat = collections.Counter((r['compat_resolution'] or 'null').replace('RJ_ARITH_SEMANTICS_', '')
                                 for r in rows)
    print(f'{len(rows)} records; kinds {dict(kinds.most_common())}; {len(templates)} distinct '
          f'templates; {got["entries_calling_public"]} entries call public entries; compat '
          f'{dict(compat.most_common())}; {len(disc)} discrepancies, {unexplained} unexplained')


if __name__ == '__main__':
    main()
