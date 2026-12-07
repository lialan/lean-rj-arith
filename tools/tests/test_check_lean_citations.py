# SPDX-License-Identifier: MIT
"""Test of tools/check_lean_citations.py on a synthetic tree, and on this repository when RJ is
set (emulation/rocjitsu of the pinned rocm-systems checkout).

Usage: test_check_lean_citations.py   (from anywhere)
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, 'tools', 'check_lean_citations.py')


def run(*args):
    p = subprocess.run([sys.executable, '-I', TOOL, *args], capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


with tempfile.TemporaryDirectory() as tmp:
    rj = os.path.join(tmp, 'rocm-systems', 'emulation', 'rocjitsu')
    os.makedirs(os.path.join(rj, 'lib'))
    with open(os.path.join(rj, 'lib', 'x.h'), 'w') as f:
        f.write(''.join(f'line {i}\n' for i in range(1, 11)))
    repo = os.path.join(tmp, 'repo')
    os.makedirs(os.path.join(repo, 'RjArith', 'Core'))
    lean = os.path.join(repo, 'RjArith', 'Core', 'A.lean')

    def write(*cites):
        with open(lean, 'w') as f:
            f.write(''.join(f'/-- doc\n{c} -/\ndef d{i} := 0\n' for i, c in enumerate(cites)))

    write('Upstream: emulation/rocjitsu/lib/x.h:1-10 @ e74d2436',
          'Upstream contract: emulation/rocjitsu/lib/x.h:3,5-7 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 0 and '2 citations, 0 failures' in out, out

    write('Upstream: emulation/rocjitsu/lib/x.h:9-11 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'outside 1-10' in out, out

    write('Upstream: emulation/rocjitsu/lib/missing.h:1 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'does not exist' in out, out

    write('Upstream: emulation/rocjitsu/lib/x.h:4-2 @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'outside' in out, out

    write('Upstream: emulation/rocjitsu/lib/x.h @ e74d2436')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'unparsable citation' in out, out

    write('Upstream: emulation/rocjitsu/lib/x.h:1 @ deadbeef')
    rc, out = run(rj, '--root', repo)
    assert rc == 1 and 'not the pinned commit' in out, out

if os.environ.get('RJ'):
    rc, out = run(os.environ['RJ'])
    assert rc == 0, out
    print(f'test_check_lean_citations: ok ({out.strip().splitlines()[-1]})')
else:
    print('test_check_lean_citations: ok (synthetic tree; set RJ to check this repository)')
