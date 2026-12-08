# SPDX-License-Identifier: MIT
"""Test of tools/check_lean_tables.py: element evaluation (literals, suffixes, operators and each
language's precedence), comment stripping, C flattening, rows and scalar initializers, and
mutations of a copied table (an operator or literal changed) being caught. With RJ set (as in
scripts/ci.sh) the mutations are also applied to a real table of the repository.

Usage: test_check_lean_tables.py   (from anywhere)
"""
import importlib.util
import os
import shutil
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location(
    'check_lean_tables', os.path.join(ROOT, 'tools', 'check_lean_tables.py'))
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def raises(f, *args):
    try:
        f(*args)
    except ValueError:
        return True
    return False


E = tables.evaluate
# Literals, signs and suffixes.
assert E('-0x10', True) == -16 and E('- 0X1f', False) == -31 and E('7', True) == 7
assert E('65462U', False) == 65462 and E('0x1fULL', False) == 31 and raises(E, '5U', True)
# Operators and precedence: Lean shifts bind tighter than `+`, C shifts looser.
assert E('65462U | (1925U << 16)', False) == E('65462 ||| (1925 <<< 16)', True) == 126222262
assert E('1 + 2 <<< 3', True) == 17 and E('1 + 2 << 3', False) == 24
assert E('6 &&& 3 ||| 8', True) == 10 and E('6 & 3 | 8', False) == 10
assert E('6 ^^^ 3 &&& 1', True) == 7 and E('6 ^ 3 & 1', False) == 7
assert E('3 - 1 - 1', True) == 1 and E('2 * -3', False) == -6 and E('-(1 + 2) * 2', True) == -6
assert E('-16 >>> 2', True) == -4 and E('-17 >> 2', False) == -5
assert E('-17 >>> 2', True) == -4  # Lean: -(17 >>> 2)
for bad in ('a - 4', '1 +', '(1', '1)', '1 / 2', 'upper ? 1 : 2'):
    assert raises(E, bad, False), bad

with tempfile.TemporaryDirectory() as tmp:
    c = os.path.join(tmp, 't.h')
    with open(c, 'w') as f:
        f.write('static const int32_t t[2][2] = {{-1, 0x2U}, {3 - 1, /* 5, */ -0x4}}; // -9\n'
                'static const struct { int a, b; } s[] = {{1, 2}, {3, 4},};\n'
                'const uint32_t c1 = upper ? 12102221u : 12102203u;\n'
                'static const uint32_t p[2] = {65462U | (1925U << 16), 7};\n')
    lean = os.path.join(tmp, 'T.lean')
    with open(lean, 'w') as f:
        f.write('def t : Vector Int 4 := #v[-1, 0x2, -- 9\n  2, /- 5, /- nested -/ -/ -0x4]\n'
                'def u : Vector Int 4 := #v[1, 0x2, 3 - 1, -0x4]\n'
                'def p : Vector Nat 2 := #v[65462 ||| (1925 <<< 16), 7]\n')
    assert tables.c_table(c, 't') == [-1, 2, 2, -4]
    assert tables.c_table(c, 't[1]') == [2, -4]
    assert tables.c_table(c, 's') == [1, 2, 3, 4]
    assert tables.c_table(c, 'c1') == [12102221, 12102203]
    assert tables.lean_table(lean, 't') == tables.c_table(c, 't')
    assert tables.lean_table(lean, 'u') != tables.c_table(c, 't')
    assert raises(tables.c_table, c, 't[2]') and raises(tables.c_table, c, 'missing')

    # Mutations of the copied expression table are caught; value-preserving rewrites are not
    # mutations.
    ref = tables.c_table(c, 'p')
    good = ('65462 ||| (1925 <<< 16)', '65462 ||| 1925 <<< 16', '(1925 <<< 16) ||| 65462',
            '65462 + 1925 * 65536')
    bad = ('65462 ||| (1925 >>> 16)', '65462 &&& (1925 <<< 16)', '65462 ^^^ (1925 <<< 15)',
           '65463 ||| (1925 <<< 16)', '(65462 ||| 1925) <<< 16', '65462 ||| (1925 <<< 16) - 1')
    for expr in good + bad:
        with open(lean, 'w') as f:
            f.write(f'def p : Vector Nat 2 := #v[{expr}, 7]\n')
        assert (tables.lean_table(lean, 'p') == ref) == (expr in good), expr

# A real copied table: operator and literal mutations of one element are caught.
rj = os.environ.get('RJ')
if rj:
    lean_file, lean_name, c_file, c_name = next(
        x for x in tables.TABLES if x[1] == 'rcpCoefficients')
    with tempfile.TemporaryDirectory() as tmp:
        dest = os.path.join(tmp, lean_file)
        os.makedirs(os.path.dirname(dest))
        shutil.copy(os.path.join(ROOT, lean_file), dest)
        with open(dest) as f:
            text = f.read()
        assert tables.main(['check_lean_tables.py', rj, '--root', ROOT]) == 0
        start = text.index(f'def {lean_name} ')
        # (`|||` -> `^^^` or `+` keeps the value: the packed fields are disjoint.)
        for old, new in (('<<<', '>>>'), ('|||', '&&&'), (' 16)', ' 15)')):
            k = text.index(old, start)
            with open(dest, 'w') as f:
                f.write(text[:k] + new + text[k + len(old):])
            got = tables.lean_table(dest, lean_name)
            assert got != tables.c_table(os.path.join(rj, c_file), c_name), (old, new)

print('test_check_lean_tables: ok')
