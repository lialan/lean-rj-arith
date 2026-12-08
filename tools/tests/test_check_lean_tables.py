# SPDX-License-Identifier: MIT
"""Test of the literal parsing of tools/check_lean_tables.py: a minus sign directly after `[`, `{`,
`(`, `,` or at the start of the text belongs to its literal (decimal or hex); any other minus is an
operator of a copied expression, whose literals compare as written; Lean and C tables compare with
their signs.

Usage: test_check_lean_tables.py   (from anywhere)
"""
import importlib.util
import os
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    'check_lean_tables', os.path.join(ROOT, 'tools', 'check_lean_tables.py'))
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)

assert tables.ints('{-1, 2}') == [-1, 2]
assert tables.ints('(-3)') == [-3]
assert tables.ints('a - 4') == [4]
assert tables.ints('{-0x10, 0x7, - 0X1f}') == [-16, 7, -31]
assert tables.ints('-5, 6') == [-5, 6]
assert tables.ints('{1 -2}') == [1, 2]

with tempfile.TemporaryDirectory() as tmp:
    c = os.path.join(tmp, 't.h')
    with open(c, 'w') as f:
        f.write('static const int32_t t[2][2] = {{-1, 0x2U}, {3 - 1, -0x4}}; // -9\n')
    lean = os.path.join(tmp, 'T.lean')
    with open(lean, 'w') as f:
        f.write('def t : Vector Int 4 := #v[-1, 0x2, 3 - 1, -0x4]\n'
                'def u : Vector Int 4 := #v[1, 0x2, 3 - 1, -0x4]\n')
    assert tables.c_table(c, 't') == [-1, 2, 3, 1, -4]
    assert tables.lean_table(lean, 't') == tables.c_table(c, 't')
    assert tables.lean_table(lean, 'u') != tables.c_table(c, 't')

print('test_check_lean_tables: ok')
