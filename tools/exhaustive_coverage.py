#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exhaustive-vector coverage of the exhaustive candidates, and the classification of a full run.

docs/implementation_roadmap.md: a batch is done only when, among others, "exhaustive vectors
pass where `exhaustive_candidate` is true" (inventory/db/semantic_mapping.jsonl
`verification.exhaustive_candidate`). oracle/exhaustive/manifest.json says which oracle harness
sweeps each candidate, and is the harness list of scripts/run_exhaustive_all.sh:
  harnesses   {NAME: {"source", "build", "entries"}}: a harness in the protocol of
              scripts/run_exhaustive.sh (`HARNESS list` prints its entries, one per line,
              `HARNESS ENTRY` the v1 records of one entry). `build` is the shell command that
              builds it into build/oracle/NAME, run from the repository root with RJ and BUILD
              set (as in scripts/ci.sh); `entries` is what `list` prints, in order.
  generators  {NAME: {"source", "reason"}}: other oracle generators that sweep 16-bit inputs
              but do not count as coverage (outside the protocol, or no candidate), and why.
  pending     [{"unit", "reason", "entries"}]: candidates without a Lean mirror (lean.status
              not-started) whose harness belongs to the in-flight unit `unit`.
  exempt      [{"reason", "entries"}]: candidates that no harness sweeps, and why.
Every candidate must be covered by at least one harness, or pending, or exempt, and by only one
of these; harness, pending and exempt entries are inventory entries; a harness entry has a Lean
mirror (lean.status other than not-started) and appears once in its harness; pending and exempt
entries are candidates, pending ones without a Lean mirror; every source exists.

Modes:
  (default)      check the manifest against the inventory (nothing is built) and print the
                 coverage of every candidate, then the totals.
  --check        also build every harness with its `build` command and require its `list`
                 output to equal its `entries`.
  --harnesses    print the harness names, one per line.
  --results DIR  classify a full replay (scripts/run_exhaustive_all.sh): DIR/NAME.out is the
                 output of scripts/run_exhaustive.sh over every entry of harness NAME, and
                 build/oracle/NAME the harness. Each entry with a failed or notTranslated record
                 is replayed once more, split by semantics mode (flags bits 16..18), to count its
                 notTranslated records in decided gaps as scripts/run_vectors.sh does: the
                 (entry, mode) pairs of the G1 and G3 rows of inventory/db/gaps.jsonl (docs/SPEC.md
                 section 11, decision 3) whose reference succeeded (out.rc 0). The status of an
                 entry is tools/lean_status.py's (passing; partial: every notTranslated record
                 decided; failing). Prints one line per harness and the failing entries; --report
                 FILE also writes the per-entry Markdown report (oracle/exhaustive/status.md).
                 Each NAME.out must end with the provenance line of run_exhaustive.sh
                 (tools/vector_provenance.py), and its runner, harness and inventory digests
                 must equal the current rjtest (the runner this tool runs), build/oracle/NAME
                 and the entry_points.jsonl rjtest reads: a harness whose results lack it or
                 differ (another build) is an error, and its entries are not classified.

Usage: exhaustive_coverage.py [--check | --harnesses | --results DIR [--jobs N] [--report FILE]
                              [--main REF]] [--root REPO]
  --root    repository root (default: this repository)
  --jobs N  entries replayed in parallel (default 8)
  --main    the main branch; the report records `git merge-base HEAD REF` (default main)
Exit status: 0 consistent (--results: no failing entry); 1 a coverage or `list` mismatch
(--results: also a failing entry); 2 usage, input, build, harness or runner errors.
Environment: RJ and BUILD (--check); RJTEST (--results: the runner command; default:
`lake build rjtest`, then .lake/build/bin/rjtest).
"""
import argparse
import concurrent.futures
import datetime
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import vector_provenance as vp  # noqa: E402
MANIFEST = 'oracle/exhaustive/manifest.json'
MAPPING = 'inventory/db/semantic_mapping.jsonl'
GAPS = 'inventory/db/gaps.jsonl'
REPORT = 'oracle/exhaustive/status.md'
DECIDED_GAPS = ('G1', 'G3')
NOT_STARTED = 'not-started'
NAME = re.compile(r'[A-Za-z0-9_]+\Z')
ENTRY_LINE = re.compile(r'(\S+) pass (\d+) fail (\d+) notTranslated (\d+)\Z')
RECORD_HEAD = re.compile(rb'\{"v":1,"entry":"([^"]*)","flags":"0x([0-9a-fA-F]+)"')
RECORD_RC = re.compile(rb'"out":\{"rc":(-?[0-9]+)')
LIST_CAP = 1 << 20     # bytes of `list` output accepted
LIST_TIMEOUT = 120     # seconds
COUNTS = ('pass', 'fail', 'notTranslated')


class Error(Exception):
    """An input, build, harness or runner error (exit status 2)."""


def say(msg):
    print(f'exhaustive_coverage: {msg}', file=sys.stderr)


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise Error(f'{path}: {e}') from None


def load_jsonl(path):
    rows = []
    try:
        with open(path) as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError as e:
                    raise Error(f'{path}:{n}: {e}') from None
                if not isinstance(row, dict):
                    raise Error(f'{path}:{n}: not a JSON object')
                rows.append((n, row))
    except OSError as e:
        raise Error(f'{path}: {e}') from None
    return rows


def inventory(root):
    """{entry: {"candidate": bool, "status": lean.status}} of semantic_mapping.jsonl."""
    path = os.path.join(root, MAPPING)
    entries = {}
    for n, r in load_jsonl(path):
        try:
            name, cand = r['entry'], r['verification']['exhaustive_candidate']
            status = r['lean']['status']
        except (KeyError, TypeError) as e:
            raise Error(f'{path}:{n}: no {e} (entry, verification.exhaustive_candidate and '
                        f'lean.status are required)') from None
        if not isinstance(name, str) or not isinstance(cand, bool) or not isinstance(status, str):
            raise Error(f'{path}:{n}: entry, exhaustive_candidate or lean.status of the wrong type')
        if name in entries:
            raise Error(f'{path}:{n}: {name} appears twice')
        entries[name] = {'candidate': cand, 'status': status}
    if not entries:
        raise Error(f'{path}: no entry')
    return entries


def decided_pairs(root):
    """{entry: {mode}}: the (entry, mode) pairs of the G1 and G3 rows of gaps.jsonl (rows
    without an entry describe the gap itself), as scripts/run_vectors.sh selects them."""
    path = os.path.join(root, GAPS)
    pairs = {}
    for n, g in load_jsonl(path):
        if g.get('gap') not in DECIDED_GAPS or 'entry' not in g:
            continue
        entry, mode = g['entry'], g.get('mode')
        if not isinstance(entry, str) or not isinstance(mode, int) or not 0 <= mode <= 7:
            raise Error(f'{path}:{n}: a {g["gap"]} row needs an entry name and a mode 0..7')
        pairs.setdefault(entry, set()).add(mode)
    return pairs


def string(where, value):
    if not isinstance(value, str) or not value.strip():
        raise Error(f'{where}: a non-empty string is required')
    return value


def names(where, value):
    if not isinstance(value, list) or not value or not all(
            isinstance(e, str) and e for e in value):
        raise Error(f'{where}: a non-empty list of entry names is required')
    return value


def keys(where, obj, required, optional=()):
    if not isinstance(obj, dict):
        raise Error(f'{where}: a JSON object is required')
    missing = [k for k in required if k not in obj]
    unknown = [k for k in obj if k not in required and k not in optional]
    if missing or unknown:
        raise Error(f'{where}: missing keys {missing}, unknown keys {unknown}')
    return obj


def load_manifest(root):
    """The manifest, its shape validated (a malformed manifest is an Error)."""
    path = os.path.join(root, MANIFEST)
    man = keys(MANIFEST, load_json(path), ('format', 'harnesses', 'generators', 'pending',
                                           'exempt'), ('description',))
    if man['format'] != 1 or isinstance(man['format'], bool):
        raise Error(f'{MANIFEST}: format {man["format"]!r}, expected 1')
    for kind in ('harnesses', 'generators'):
        if not isinstance(man[kind], dict):
            raise Error(f'{MANIFEST}: {kind} must be an object')
        for name, h in man[kind].items():
            where = f'{MANIFEST}: {kind}.{name}'
            if not NAME.match(name):
                raise Error(f'{where}: a name is letters, digits and underscores')
            if kind == 'harnesses':
                keys(where, h, ('source', 'build', 'entries'))
                string(where + '.build', h['build'])
                names(where + '.entries', h['entries'])
            else:
                keys(where, h, ('source', 'reason'))
                string(where + '.reason', h['reason'])
            string(where + '.source', h['source'])
    for kind, required in (('pending', ('unit', 'reason', 'entries')),
                           ('exempt', ('reason', 'entries'))):
        if not isinstance(man[kind], list):
            raise Error(f'{MANIFEST}: {kind} must be a list')
        for k, group in enumerate(man[kind]):
            where = f'{MANIFEST}: {kind}[{k}]'
            keys(where, group, required)
            for key in required[:-1]:
                string(f'{where}.{key}', group[key])
            names(where + '.entries', group['entries'])
    return man


def coverage(root, man, inv):
    """(problems, by_entry): the rule violations of the manifest against the inventory, and
    {candidate: ("harness", [names]) | ("pending", unit) | ("exempt", reason) | (None, None)}."""
    problems = []
    harnesses, pending, exempt = {}, {}, {}
    for kind in ('harnesses', 'generators'):
        for name, h in man[kind].items():
            if not os.path.isfile(os.path.join(root, h['source'])):
                problems.append(f'{kind}.{name}: source {h["source"]} does not exist')
    for name in set(man['harnesses']) & set(man['generators']):
        problems.append(f'{name} is both a harness and a generator')
    for name, h in man['harnesses'].items():
        if h['source'] not in h['build']:
            problems.append(f'harness {name}: the build command does not compile {h["source"]}')
        seen = set()
        for e in h['entries']:
            if e in seen:
                problems.append(f'harness {name}: {e} listed twice')
            seen.add(e)
            if e not in inv:
                problems.append(f'harness {name}: {e} is not an inventory entry')
            elif inv[e]['status'] == NOT_STARTED:
                problems.append(f'harness {name}: {e} has no Lean mirror (lean.status '
                                f'{NOT_STARTED}); list it as pending with its unit instead')
            harnesses.setdefault(e, []).append(name)
    for kind, table in (('pending', pending), ('exempt', exempt)):
        for group in man[kind]:
            for e in group['entries']:
                if e in pending or e in exempt:
                    problems.append(f'{kind}: {e} appears twice in pending and exempt')
                if e not in inv:
                    problems.append(f'{kind}: {e} is not an inventory entry')
                elif not inv[e]['candidate']:
                    problems.append(f'{kind}: {e} is not an exhaustive candidate')
                elif kind == 'pending' and inv[e]['status'] != NOT_STARTED:
                    problems.append(f'pending: {e} has a Lean mirror now (lean.status '
                                    f'{inv[e]["status"]}): give it a harness or an exemption')
                table[e] = group['unit'] if kind == 'pending' else group['reason']
    by_entry = {}
    for e, r in inv.items():
        if not r['candidate']:
            continue
        found = [(k, v) for k, v in (('harness', harnesses.get(e)), ('pending', pending.get(e)),
                                     ('exempt', exempt.get(e))) if v]
        if not found:
            problems.append(f'candidate {e} has no harness and is neither pending nor exempt')
            by_entry[e] = (None, None)
            continue
        if len(found) > 1:
            problems.append(f'candidate {e} is in more than one of '
                            f'{", ".join(k for k, _ in found)}')
        by_entry[e] = found[0]
    return problems, by_entry


def totals(by_entry, man):
    kinds = [k for k, _ in by_entry.values()]
    units = {}
    for k, v in by_entry.values():
        if k == 'pending':
            units[v] = units.get(v, 0) + 1
    unit_text = ', '.join(f'{u} {n}' for u, n in sorted(units.items()))
    return (f'{len(by_entry)} candidates: {kinds.count("harness")} covered by '
            f'{len(man["harnesses"])} harnesses, {kinds.count("pending")} pending'
            + (f' ({unit_text})' if unit_text else '') + f', {kinds.count("exempt")} exempt'
            + (f', {kinds.count(None)} uncovered' if None in kinds else ''))


def harness_env():
    env = dict(os.environ)
    for var in ('RJ', 'BUILD'):
        if not env.get(var):
            raise Error(f'set {var} as for scripts/ci.sh (the harness build commands use it)')
    return env


def build(root, name, h, env):
    """Build harness `name` with its manifest command; the path of build/oracle/NAME."""
    out = os.path.join(root, 'build', 'oracle', name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.lexists(out):
        os.remove(out)
    p = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + h['build']], cwd=root, env=env,
                       capture_output=True, text=True)
    if p.returncode:
        raise Error(f'harness {name}: the build command exited {p.returncode}:\n'
                    f'{(p.stdout + p.stderr)[-2000:]}')
    if not os.path.isfile(out) or not os.access(out, os.X_OK):
        raise Error(f'harness {name}: the build command wrote no executable build/oracle/{name}')
    return out


def harness_list(name, binary, root):
    """The lines `HARNESS list` prints (at most LIST_CAP bytes within LIST_TIMEOUT seconds)."""
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([binary, 'list'], cwd=root, stdout=subprocess.PIPE, stderr=err,
                             stdin=subprocess.DEVNULL)
        timeout = threading.Event()

        def kill():
            timeout.set()
            p.kill()
        timer = threading.Timer(LIST_TIMEOUT, kill)
        timer.start()
        try:
            data = p.stdout.read(LIST_CAP + 1)
            if len(data) > LIST_CAP:
                p.kill()
            p.stdout.close()
            rc = p.wait()
        finally:
            timer.cancel()
        err.seek(0)
        msg = err.read().decode(errors='replace').strip()[-1000:]
    if len(data) > LIST_CAP:
        raise Error(f'harness {name}: `list` printed more than {LIST_CAP} bytes (is it in the '
                    f'scripts/run_exhaustive.sh protocol?)')
    if timeout.is_set():
        raise Error(f'harness {name}: `list` did not finish within {LIST_TIMEOUT} s')
    if rc:
        raise Error(f'harness {name}: `list` exited {rc}: {msg}')
    try:
        return data.decode().splitlines()
    except UnicodeDecodeError:
        raise Error(f'harness {name}: `list` printed non-UTF-8 bytes') from None


def list_problems(name, listed, entries):
    if listed == entries:
        return []
    extra = [e for e in listed if e not in entries]
    missing = [e for e in entries if e not in listed]
    what = (f'lists {extra} not in the manifest' if extra else '') + \
        ('; ' if extra and missing else '') + \
        (f'does not list manifest entries {missing}' if missing else '')
    return [f'harness {name}: `list` ' + (what or 'prints the manifest entries in another order '
                                           'or with repeats')]


def check_lists(root, man, env):
    """Build every harness into build/oracle; the `list` problems."""
    problems = []
    for name, h in man['harnesses'].items():
        binary = build(root, name, h, env)
        problems += list_problems(name, harness_list(name, binary, root), h['entries'])
    return problems


def lean_status_module():
    path = os.path.join(TOOLS, 'lean_status.py')
    try:
        spec = importlib.util.spec_from_file_location('lean_status', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.status
    except (OSError, AttributeError, ImportError, SyntaxError) as e:
        raise Error(f'cannot load status() from {path}: {e}') from None


def runner(root, env):
    cmd = env.get('RJTEST')
    if cmd:
        return shlex.split(cmd)
    p = subprocess.run(['lake', 'build', 'rjtest'], cwd=root, stdout=sys.stderr, stderr=sys.stderr)
    if p.returncode:
        raise Error(f'lake build rjtest exited {p.returncode}')
    return [os.path.join(root, '.lake', 'build', 'bin', 'rjtest')]


def git(root, *args):
    p = subprocess.run(['git', '-C', root] + list(args), capture_output=True, text=True)
    if p.returncode:
        raise Error(f'git {" ".join(args)}: {p.stderr.strip()}')
    return p.stdout.strip()


def read_results(results, name):
    """({entry: counts}, provenance or None) of DIR/NAME.out, the output of
    scripts/run_exhaustive.sh."""
    path = os.path.join(results, f'{name}.out')
    try:
        with open(path) as f:
            text = f.read()
    except OSError as e:
        raise Error(f'harness {name}: {e}') from None
    counts, prov = {}, None
    for line in text.splitlines():
        m = ENTRY_LINE.match(line)
        if m:
            if m.group(1) in counts:
                raise Error(f'{path}: two results for {m.group(1)}')
            counts[m.group(1)] = dict(zip(COUNTS, map(int, m.groups()[1:])))
        elif line.startswith('provenance '):
            if prov is not None:
                raise Error(f'{path}: two provenance lines')
            try:
                prov = json.loads(line[len('provenance '):])
            except ValueError as e:
                raise Error(f'{path}: malformed provenance line: {e}') from None
            if not isinstance(prov, dict):
                raise Error(f'{path}: malformed provenance line')
    return counts, prov


def provenance_problem(path, name, prov, argv, binary, root):
    """Why the results of harness NAME do not describe the current runner, harness and inventory
    (None when they do)."""
    if prov is None:
        return (f'harness {name}: {path} has no provenance line (an older '
                f'scripts/run_exhaustive.sh): replay it again')
    if prov.get('format') != vp.EXHAUSTIVE_FORMAT:
        return f'harness {name}: {path}: provenance format {prov.get("format")!r}'
    if prov.get('runner') is None:
        return (f'harness {name}: the runner that replayed is not identified (RJTEST ran lake): '
                f'replay with RJTEST unset or naming the rjtest binary')
    try:
        if prov['runner'] != vp.runner_digest(argv):
            return f'harness {name}: replayed by another rjtest than {" ".join(argv)}'
        if not os.path.isfile(binary) or prov.get('harness_sha256') != vp.sha256_file(binary):
            return f'harness {name}: replayed with another harness than build/oracle/{name}'
        if prov.get('inventory_sha256') != vp.inventory_sha256(root):
            return f'harness {name}: replayed with another entry_points.jsonl'
    except OSError as e:
        return f'harness {name}: {e}'
    return None


def classify(line, entry, decided):
    """(semantics mode, in a decided gap) of a v1 record line of `entry`; `decided` is the set of
    its decided-gap modes. As scripts/run_vectors.sh: the mode is flags bits 16..18, and the
    record is in a decided gap when its mode is one and its reference succeeded (out.rc 0)."""
    m = RECORD_HEAD.match(line)
    if not m or m.group(1) != entry.encode():
        raise Error(f'not a v1 record of {entry}: {line[:200]!r}')
    mode = int(m.group(2), 16) >> 16 & 7
    rc = RECORD_RC.search(line)
    return mode, mode in decided and rc is not None and rc.group(1) == b'0'


def split_by_mode(root, name, binary, entry, decided, argv):
    """Replay the records of one entry split by (mode, decided): {(mode, decided): counts}, and
    the first failure line of each failing part."""
    parts, first = {}, {}
    with tempfile.TemporaryDirectory(prefix='exhaustive_coverage.') as work:
        files = {}
        with open(os.path.join(work, 'harness.log'), 'wb') as err:
            h = subprocess.Popen([binary, entry], cwd=root, stdout=subprocess.PIPE, stderr=err,
                                 stdin=subprocess.DEVNULL)
            try:
                for line in h.stdout:
                    try:
                        key = classify(line, entry, decided)
                    except Error as e:
                        raise Error(f'harness {name} {entry}: {e}') from None
                    if key not in files:
                        files[key] = open(os.path.join(work, f'part.{key[0]}.{int(key[1])}'), 'wb')
                    files[key].write(line)
            finally:
                for f in files.values():
                    f.close()
                if h.poll() is None:
                    h.kill()
                h.stdout.close()
                status = h.wait()
        if status:
            raise Error(f'harness {name} {entry}: exit status {status}')
        for key in sorted(files):
            path = os.path.join(work, f'part.{key[0]}.{int(key[1])}')
            with open(path, 'rb') as stdin:
                p = subprocess.run(argv + ['--per-entry', '-'], cwd=root, stdin=stdin,
                                   capture_output=True, text=True)
            if p.returncode not in (0, 1):
                raise Error(f'{entry}: runner exit status {p.returncode}: {p.stderr[-1000:]}')
            try:
                rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith('{')]
                if [r.get('entry') for r in rows] != [entry]:
                    raise ValueError('not one line of the entry')
                parts[key] = {k: int(rows[0][k]) for k in COUNTS}
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                raise Error(f'{entry}: runner per-entry lines {p.stdout[:500]!r}: {e}') from None
            fail = [l for l in p.stderr.splitlines() if l.startswith(('FAIL ', 'ERROR '))]
            if fail:
                first[key] = fail[0][:300]
    return parts, first


def classify_results(root, man, inv, results, jobs):
    """Classify a full replay; (rows, errors). A row: harness, entry, counts, decided, status,
    the per-mode notes and the first failure lines."""
    status_of = lean_status_module()
    argv = runner(root, dict(os.environ))
    pairs = decided_pairs(root)
    rows, errors = [], []
    for name, h in man['harnesses'].items():
        binary = os.path.join(root, 'build', 'oracle', name)
        try:
            counts, prov = read_results(results, name)
        except Error as e:
            errors.append(str(e))
            continue
        bad = provenance_problem(os.path.join(results, f'{name}.out'), name, prov, argv, binary,
                                 root)
        if bad:
            errors.append(f'{bad} (stale results; not classified)')
            continue
        missing = [e for e in h['entries'] if e not in counts]
        unknown = sorted(set(counts) - set(h['entries']))
        if missing or unknown:
            errors.append(f'harness {name}: no result for {missing}, results for unlisted '
                          f'entries {unknown}')
        todo = [e for e in h['entries'] if e in counts and
                (counts[e]['fail'] or counts[e]['notTranslated'])]
        if todo and not os.access(binary, os.X_OK):
            errors.append(f'harness {name}: no executable build/oracle/{name}')
            todo = []
        splits = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {e: pool.submit(split_by_mode, root, name, binary, e,
                                      pairs.get(e, set()), argv) for e in todo}
            for e, fut in futures.items():
                try:
                    splits[e] = fut.result()
                except Error as err:
                    errors.append(str(err))
        for e in h['entries']:
            if e not in counts or (e in todo and e not in splits):
                continue
            c = counts[e]
            parts, first = splits.get(e, ({}, {}))
            decided = sum(v['notTranslated'] for (m, d), v in parts.items() if d)
            if e in splits:
                total = {k: sum(v[k] for v in parts.values()) for k in COUNTS}
                if total != c:
                    errors.append(f'{name} {e}: the split replay counts {total} differ from '
                                  f'run_exhaustive.sh {c}')
            st = status_of(True, {'exhaustive': dict(c, notTranslatedDecided=decided)})
            modes = []
            for (m, d), v in sorted(parts.items()):
                bits = [f'{v["fail"]} fail' if v['fail'] else '',
                        f'{v["notTranslated"]} notTranslated' + (' decided' if d else '')
                        if v['notTranslated'] else '']
                bits = [b for b in bits if b]
                if bits:
                    modes.append(f'mode {m}: {", ".join(bits)}')
            rows.append({'harness': name, 'entry': e, 'candidate': inv[e]['candidate'], **c,
                         'decided': decided, 'status': st, 'modes': modes,
                         'first': [first[k] for k in sorted(first)]})
    return rows, errors


def harness_totals(rows):
    s = {k: sum(r[k] for r in rows) for k in COUNTS + ('decided',)}
    s['records'] = s['pass'] + s['fail'] + s['notTranslated']
    s['undecided'] = s['notTranslated'] - s['decided']
    s['failing'] = sum(1 for r in rows if r['status'] == 'failing')
    return s


def cell(text):
    return str(text).replace('|', '\\|').replace('\n', ' ')


def report(path, rows, errors, by_entry, man, meta):
    lines = [
        '# Exhaustive vector status', '',
        f'Generated by `scripts/run_exhaustive_all.sh --report` on {meta["date"]} at commit '
        f'`{meta["head"]}` (main `{meta["main"]}`, the merge base with `{meta["main_ref"]}`): '
        'every entry of every harness of oracle/exhaustive/manifest.json replayed through '
        'scripts/run_exhaustive.sh, then classified by `tools/exhaustive_coverage.py --results`. '
        'Status as tools/lean_status.py: `passing` '
        '(every record passed), `partial` (no failure; every notTranslated record in a decided '
        'gap: a G1/G3 (entry, mode) pair of inventory/db/gaps.jsonl with a successful reference), '
        '`failing` (a failed record, or a notTranslated record outside the decided gaps).', '']
    lines += ['## Totals', '',
              '| harness | entries | candidates | records | pass | fail | notTranslated | '
              'decided | undecided | failing entries |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    groups = [(name, [r for r in rows if r['harness'] == name]) for name in man['harnesses']]
    groups.append(('all', rows))
    for name, rs in groups:
        s = harness_totals(rs)
        lines.append(
            f'| {name} | {len(rs)} | {sum(1 for r in rs if r["candidate"])} | '
            f'{s["records"]:,} | {s["pass"]:,} | {s["fail"]:,} | {s["notTranslated"]:,} | '
            f'{s["decided"]:,} | {s["undecided"]:,} | {s["failing"]} |')
    replayed = {r['entry']: r['status'] for r in rows if r['candidate']}
    covered = [e for e, (k, _) in by_entry.items() if k == 'harness']
    by_status = {s: sum(1 for e in covered if replayed.get(e) == s)
                 for s in ('passing', 'partial', 'failing')}
    lines += ['', f'Exhaustive candidates: {totals(by_entry, man)}. Covered candidates: '
              + ', '.join(f'{n} {s}' for s, n in by_status.items())
              + f', {sum(1 for e in covered if e not in replayed)} not replayed.', '']
    if errors:
        lines += ['## Errors', ''] + [f'- {cell(e)}' for e in errors] + ['']
    failing = [r for r in rows if r['status'] == 'failing']
    lines += ['## Failing entries', '']
    if failing:
        lines += ['| entry | harness | fail | undecided notTranslated | by mode | first failure |',
                  '|---|---|---:|---:|---|---|']
        for r in failing:
            lines.append(f'| {r["entry"]} | {r["harness"]} | {r["fail"]:,} | '
                         f'{r["notTranslated"] - r["decided"]:,} | {cell("; ".join(r["modes"]))} | '
                         f'{cell(r["first"][0] if r["first"] else "")} |')
    else:
        lines.append('None.')
    lines += ['', '## Per entry', '',
              '| entry | candidate | harness | records | pass | fail | notTranslated | decided | '
              'status | by mode | date | main |',
              '|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|']
    for r in sorted(rows, key=lambda r: (r['entry'], r['harness'])):
        lines.append(
            f'| {r["entry"]} | {"yes" if r["candidate"] else "no"} | {r["harness"]} | '
            f'{r["pass"] + r["fail"] + r["notTranslated"]:,} | {r["pass"]:,} | {r["fail"]:,} | '
            f'{r["notTranslated"]:,} | {r["decided"]:,} | {r["status"]} | '
            f'{cell("; ".join(r["modes"]))} | {meta["date"]} | `{meta["main"]}` |')
    lines += ['', '## Candidates without a harness', '',
              '| entry | pending unit or exempt | reason |', '|---|---|---|']
    for kind in ('pending', 'exempt'):
        for group in man[kind]:
            for e in group['entries']:
                lines.append(f'| {e} | {group["unit"] if kind == "pending" else "exempt"} | '
                             f'{cell(group["reason"])} |')
    tmp = path + '.tmp'
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(tmp, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--harnesses', action='store_true')
    mode.add_argument('--results')
    ap.add_argument('--root', default=os.path.dirname(TOOLS))
    ap.add_argument('--jobs', type=int)
    ap.add_argument('--report')
    ap.add_argument('--main')
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if args.results is None and (args.jobs is not None or args.report or args.main):
        say('--jobs, --report and --main go with --results')
        return 2
    if args.jobs is not None and args.jobs < 1:
        say('--jobs needs a positive integer')
        return 2
    root = os.path.abspath(args.root)
    try:
        man = load_manifest(root)
        if args.harnesses:
            print('\n'.join(man['harnesses']))
            return 0
        inv = inventory(root)
        problems, by_entry = coverage(root, man, inv)
        if not args.check and args.results is None:
            for e, (kind, what) in by_entry.items():
                print(f'{e}\t{kind or "uncovered"}\t'
                      f'{" ".join(what) if kind == "harness" else (what or "")}')
        if args.check and not problems:
            problems += check_lists(root, man, harness_env())
        for p in problems:
            say(p)
        if problems:
            say(f'{len(problems)} problems; {totals(by_entry, man)}')
            return 1
        say(totals(by_entry, man))
        if args.results is None:
            return 0
        meta = None
        if args.report:
            ref = args.main or 'main'
            meta = {'main_ref': ref, 'date': datetime.date.today().isoformat(),
                    'head': git(root, 'rev-parse', '--short', 'HEAD'),
                    'main': git(root, 'rev-parse', '--short', git(root, 'merge-base', 'HEAD', ref))}
        rows, errors = classify_results(root, man, inv, args.results, args.jobs or 8)
        for name in man['harnesses']:
            s = harness_totals([r for r in rows if r['harness'] == name])
            print(f'{name}: records {s["records"]}, fail {s["fail"]}, notTranslated '
                  f'{s["notTranslated"]} (decided {s["decided"]}, undecided {s["undecided"]}), '
                  f'failing entries {s["failing"]}')
        failing = [r for r in rows if r['status'] == 'failing']
        for r in failing:
            print(f'failing: {r["harness"]} {r["entry"]}: {"; ".join(r["modes"])}')
        if args.report:
            report(args.report, rows, errors, by_entry, man, meta)
        for e in errors:
            say(e)
        s = harness_totals(rows)
        say(f'{len(rows)} entries classified: notTranslated {s["notTranslated"]} (decided '
            f'{s["decided"]}, undecided {s["undecided"]}), {len(failing)} failing, '
            f'{len(errors)} errors' + (f' -> {args.report}' if args.report else ''))
        return 2 if errors else 1 if failing else 0
    except Error as e:
        say(str(e))
        return 2


if __name__ == '__main__':
    sys.exit(main())
