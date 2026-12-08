# SPDX-License-Identifier: MIT
"""Test of tools/check_lean_citations.py on a synthetic tree (citation resolution, the cited-text
manifest and `--update`), and on this repository when RJ is set (emulation/rocjitsu of the pinned
rocm-systems checkout).

Usage: test_check_lean_citations.py   (from anywhere)
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'check_lean_citations.py')
MANIFEST = os.path.join('inventory', 'upstream_citations.manifest.json')
X = 'emulation/rocjitsu/lib/x.h'


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


with tempfile.TemporaryDirectory() as tmp:
    rj = os.path.join(tmp, 'rocm-systems', 'emulation', 'rocjitsu')
    os.makedirs(os.path.join(rj, 'lib'))
    header = os.path.join(rj, 'lib', 'x.h')

    def upstream(text):
        with open(header, 'w') as f:
            f.write(text)

    upstream(''.join(f'line {i}\n' for i in range(1, 11)))
    repo = os.path.join(tmp, 'repo')
    os.makedirs(os.path.join(repo, 'RjArith', 'Core'))
    os.makedirs(os.path.join(repo, 'inventory'))
    lean = os.path.join(repo, 'RjArith', 'Core', 'A.lean')
    manifest = os.path.join(repo, MANIFEST)

    def write(*cites):
        with open(lean, 'w') as f:
            f.write(''.join(f'/-- doc\n{c} -/\ndef d{i} := 0\n' for i, c in enumerate(cites)))

    # Resolution.
    write(f'Upstream: {X}:9-11 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'outside 1-10' in out, out

    write('Upstream: emulation/rocjitsu/lib/missing.h:1 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'does not exist' in out, out

    write(f'Upstream: {X}:4-2 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'outside' in out, out

    write(f'Upstream: {X} @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'unparsable citation' in out, out

    write(f'Upstream: {X}:1 @ deadbeef')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'not the pinned commit' in out, out

    # --update refuses while a citation does not resolve.
    rc, out = run(rj, '--root', repo, '--update')
    assert rc == 1 and 'not written' in out and not os.path.exists(manifest), out

    # A missing manifest fails, with the update hint.
    write(f'Upstream: {X}:1-10 @ e74d2436', f'Upstream contract: {X}:3,5-7 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'is missing' in out and '--update' in out, out

    # --update writes the manifest; the check then passes.
    rc, out = run(rj, '--root', repo, '--update')
    assert rc == 0 and '3 cited ranges, 2 citations' in out, out
    data = json.load(open(manifest))
    assert sorted(data['ranges'][X]) == ['1-10', '3', '5-7'], data
    assert data['upstream_commit'] == 'e74d2436', data
    rc, out = run(rj, '--root', repo)
    assert rc == 0 and '2 citations, 3 cited ranges, 0 failures' in out, out
    good = open(manifest).read()

    # A white-space change of the cited text is not a change.
    upstream(''.join(f'  line   {i}\t\n' for i in range(1, 11)))
    rc, out = run(rj, '--root', repo)
    assert rc == 0, out

    # A changed cited line fails every range that contains it, naming the citing site.
    upstream(''.join(f'line {i}\n' if i != 6 else 'line six\n' for i in range(1, 11)))
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and out.count('the cited text changed') == 2, out
    assert f'{X}:5-7 (cited at RjArith/Core/A.lean:5)' in out and '--update' in out, out
    assert f'{X}:3 ' not in out, out
    upstream(''.join(f'line {i}\n' for i in range(1, 11)))

    # A new citation, and a moved one, need a manifest entry; the old range is then stale.
    write(f'Upstream: {X}:1-10 @ e74d2436', f'Upstream contract: {X}:3,5-8 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and f'{X}:5-8 (cited at RjArith/Core/A.lean:5) has no manifest entry' in out, \
        out
    assert f'{X}:5-7: stale manifest entry' in out and '--update' in out, out
    rc, out = run(rj, '--root', repo, '--update')
    assert rc == 0, out
    rc, out = run(rj, '--root', repo)
    assert rc == 0, out
    write(f'Upstream: {X}:1-10 @ e74d2436', f'Upstream contract: {X}:3,5-7 @ e74d2436')

    # A manifest with merge-conflict markers is unreadable; --update rewrites it.
    with open(manifest, 'w') as f:
        f.write('<<<<<<< ours\n' + good + '=======\n' + good + '>>>>>>> theirs\n')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'is unreadable' in out and '--update' in out, out
    rc, out = run(rj, '--root', repo, '--update')
    assert rc == 0 and open(manifest).read() == good, out

    # A malformed manifest and one written at another commit fail.
    with open(manifest, 'w') as f:
        json.dump({'upstream_commit': 'e74d2436', 'ranges': {X: ['1-10']}}, f)
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'is malformed' in out, out
    with open(manifest, 'w') as f:
        f.write(good.replace('"upstream_commit": "e74d2436"',
                             '"upstream_commit": "0123456789ab"'))
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'was written at rocm-systems 0123456789ab' in out, out

    # Usage errors.
    rc, out = run()
    assert rc == 2, out
    rc, out = run(rj, '--root')
    assert rc == 2, out

if os.environ.get('RJ'):
    rc, out = run(os.environ['RJ'])
    assert rc == 0, out
    print(f'test_check_lean_citations: ok ({out.strip().splitlines()[-1]})')
else:
    print('test_check_lean_citations: ok (synthetic tree; set RJ to check this repository)')
