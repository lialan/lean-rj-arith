# SPDX-License-Identifier: MIT
"""Shared fail-closed cases of the mirror generator tests (tools/tests/test_*mirrors*.py,
test_gen_integer_matrix.py): run a generator's `--check` against a doctored copy of the inventory
or of one pinned upstream source and require an input error (exit status 2, no traceback; exit 1
only means that `--check` found a difference), also under `python3 -O`, which drops `assert`.

Use from a test (run as `python3 -I`, so the test directory is not on sys.path):
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import gen_cli
  gen_cli.Generator(TOOL, OUT, rj).fail_closed(ENTRY, body=(SOURCE, OLD, NEW))
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAPPING = os.path.join('inventory', 'db', 'semantic_mapping.jsonl')
LOCK = os.path.join('inventory', 'upstream.lock.json')


def fail(msg):
    print(f'gen_cli: FAIL: {msg}', file=sys.stderr)
    sys.exit(1)


class Generator:
    """A generator (`tool`, writing the repository file `out`) run with RJ_DIR `rj`. `needs` are
    the repository files and directories its doctored roots copy besides the inventory mapping,
    the upstream lock and `out`."""

    def __init__(self, tool, out, rj, needs=()):
        self.tool, self.out, self.rj = tool, out, rj
        self.needs = [LOCK, out] + list(needs)
        self.name = os.path.basename(tool)

    def run(self, *args, rj=None, optimize=False):
        cmd = [sys.executable, '-I'] + (['-O'] if optimize else []) + [self.tool, rj or self.rj]
        p = subprocess.run(cmd + list(args), capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def root(self, tmp, edit=None, text=None):
        """A repository root under `tmp` with copies of `needs` and of the inventory mapping;
        `edit(entry, row)` may change (or, returning None, drop) the row of each entry, and
        `text(mapping)` may replace the mapping text."""
        root = os.path.join(tmp, 'repo')
        for rel in self.needs:
            src, dst = os.path.join(ROOT, rel), os.path.join(root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy(src, dst)
        with open(os.path.join(ROOT, MAPPING)) as f:
            mapping = f.read()
        if edit:
            out = []
            for line in mapping.splitlines(True):
                row = json.loads(line)
                row = edit(row['entry'], row)
                if row is not None:
                    out.append(json.dumps(row, ensure_ascii=False) + '\n')
            mapping = ''.join(out)
        if text:
            mapping = text(mapping)
        os.makedirs(os.path.dirname(os.path.join(root, MAPPING)), exist_ok=True)
        with open(os.path.join(root, MAPPING), 'w') as f:
            f.write(mapping)
        return root

    def upstream(self, tmp, source, old, new):
        """An RJ_DIR under `tmp` that is the pinned one except for `source` (relative to RJ_DIR),
        whose first `old` is `new`: every other file is a symlink into the pinned checkout."""
        with open(os.path.join(self.rj, source)) as f:
            text = f.read()
        if old not in text:
            fail(f'{source} has no {old!r}')
        rj = os.path.join(tmp, 'rocjitsu')
        here, there = rj, self.rj
        parts = source.split('/')
        for k, part in enumerate(parts):
            os.makedirs(here, exist_ok=True)
            for name in os.listdir(there):
                if name != part:
                    os.symlink(os.path.join(there, name), os.path.join(here, name))
            here, there = os.path.join(here, part), os.path.join(there, part)
        with open(here, 'w') as f:
            f.write(text.replace(old, new, 1))
        return rj

    def expect_error(self, what, rc, out, needle=None):
        if os.environ.get('GEN_CLI_VERBOSE'):
            print(f'{self.name}: {what}: exit {rc}: {out.strip().splitlines()[-1:]}')
        if rc != 2 or 'Traceback' in out or (needle and needle not in out):
            fail(f'{self.name}: {what}: expected an input error (exit 2'
                 f'{", naming " + repr(needle) if needle else ""}), got exit {rc}:\n{out}')

    def doctored(self, edit=None, text=None, upstream=None, optimize=False, missing=False):
        """(exit status, output) of `--check` of the committed output in a doctored root (and
        RJ_DIR); `missing` removes the mapping."""
        with tempfile.TemporaryDirectory() as tmp:
            root = self.root(tmp, edit, text)
            if missing:
                os.remove(os.path.join(root, MAPPING))
            rj = self.upstream(tmp, *upstream) if upstream else None
            return self.run('--check', '--root', root, rj=rj, optimize=optimize)

    def check(self, what, edit=None, text=None, upstream=None, optimize=False, needle=None):
        """`--check` of the committed output in a doctored root (and RJ_DIR) is an input error."""
        rc, out = self.doctored(edit, text, upstream, optimize)
        self.expect_error(what, rc, out, needle)

    def check_all(self, cases):
        """`check` of every case (what, keyword arguments of `doctored`, needle), run in
        parallel."""
        workers = min(8, os.cpu_count() or 1)
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            runs = [pool.submit(self.doctored, **kw) for _, kw, _ in cases]
            for (what, _, needle), run in zip(cases, runs):
                self.expect_error(what, *run.result(), needle)

    def fail_closed(self, entry, body=None, body_needle=None, drops=('modes',)):
        """The common cases: `entry`'s NaN freedom outside the allowed set (an unknown value, a
        wrong-case value, a loose strict mode, a missing mode, an extra mode; also under
        `python3 -O`), `entry`'s row without each field of `drops`, a malformed and a truncated
        mapping line, a missing mapping, and, with `body` = (source, old, new), an upstream body
        edited inside its definition (an error naming `body_needle`)."""
        def mode(m, value):
            def edit(name, row):
                if name == entry:
                    if value == '-':
                        del row['modes'][m]
                    else:
                        row['modes'].setdefault(m, {})['nan_freedom'] = value
                return row
            return edit

        def drop(field):
            def edit(name, row):
                if name == entry:
                    del row[field]
                return row
            return edit

        rc, out = self.run('--check')
        if rc != 0:
            fail(f'{self.name}: --check of the committed file: exit {rc}:\n{out}')
        cases = [
            ('mode 1 nan_freedom bogus', dict(edit=mode('1', 'bogus')), entry),
            ('mode 0 nan_freedom Loose', dict(edit=mode('0', 'Loose')), entry),
            ('mode 2 nan_freedom loose', dict(edit=mode('2', 'loose')), entry),
            ('mode 7 missing', dict(edit=mode('7', '-')), entry),
            ('extra mode 4', dict(edit=mode('4', 'none')), entry),
            ('mode 1 nan_freedom bogus under python3 -O',
             dict(edit=mode('1', 'bogus'), optimize=True), entry),
        ] + [(f'a row without {field}', dict(edit=drop(field)), None) for field in drops] + [
            ('a malformed mapping line',
             dict(text=lambda t: t.replace(f'"entry": "{entry}"', f'"entry" "{entry}"', 1)
                  .replace(f'"entry":"{entry}"', f'"entry" "{entry}"', 1)), None),
            ('a truncated mapping', dict(text=lambda t: t[:len(t) // 2]), None),
            ('a missing mapping', dict(missing=True), None),
        ]
        if body:
            cases.append(('an upstream body edited inside its definition', dict(upstream=body),
                          body_needle))
        self.check_all(cases)
