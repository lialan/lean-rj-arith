# SPDX-License-Identifier: MIT
exec(open("agg.py").read().split("print(\"=== extra\")")[0].replace("print(", "(lambda *a, **k: None)("))
import collections
bins = [b for b in {r[0] for r in top} if "gfx1250" in b and ("wmma" in b or "swmmac" in b)]
ents = collections.defaultdict(lambda: collections.Counter())
for r in top:
    if r[0] in bins: ents[r[2]][(r[4], r[5])] += r[7]
ok = [e for e, c in ents.items() if c[(2, 0)] > 0]
rej = [e for e, c in ents.items() if c[(2, 1)] > 0 and c[(2, 0)] == 0]
print("binaries:", sorted(bins)); print("entries:", len(ents), "strict-ok:", len(ok), sorted(ok)); print("strict-rejected:", len(rej))
tc = {(r[0], r[1]) for r in top if r[0] in bins}
print("test cases:", len(tc))
