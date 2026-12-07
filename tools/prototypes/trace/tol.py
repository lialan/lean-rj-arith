# SPDX-License-Identifier: MIT
import re, os, collections
root = os.path.expanduser("~/rj-arith-upstream/rocm-systems/emulation/rocjitsu/lib/arith/tests")
tol = re.compile(r"EXPECT_NEAR|ASSERT_NEAR|\batol\b|\brtol\b|expect_f32\(|max_error|tolerance|EXPECT_LE\(|EXPECT_LT\(|ASSERT_LE\(|ASSERT_LT\(")
inc = re.compile(r"#include \"([a-z_0-9/]+\.h)\"")
memo = {}
def uses_tol(rel, seen=None):
    seen = seen or set()
    if rel in seen: return False
    seen.add(rel)
    p = os.path.join(root, rel)
    if not os.path.exists(p): return False
    txt = open(p).read()
    if tol.search(txt): return True
    return any(uses_tol(h, seen) for h in inc.findall(txt))
b2s = dict(l.split() for l in open("bin2src.txt"))
exec(open("agg.py").read().split("print(\"=== extra\")")[0].replace("print(", "(lambda *a, **k: None)("))
cat = collections.Counter(); files = collections.defaultdict(set)
for k in gt:
    strict = k in gt_strict
    t = uses_tol(b2s[k[0]])
    c = ("strict-ok" if strict else "non-strict-only") + ("/tolerance-file" if t else "/exact-only-file")
    cat[c] += 1; files[c].add(b2s[k[0]])
for c in sorted(cat): print(c, cat[c], sorted(files[c]))
