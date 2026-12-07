# SPDX-License-Identifier: MIT
import glob, collections, os
rows = []
for f in glob.glob("out/*/*.tsv"):
    binary = f.split("/")[1]
    for line in open(f):
        t, sym, lvl, sem, rc, nested, n = line.rstrip("\n").split("\t")
        rows.append((binary, t, sym, int(lvl), int(sem), int(rc), int(nested), int(n)))
syms = [s.strip() for s in open("syms.txt")]
top = [r for r in rows if r[6] == 0]
print("total outermost calls:", sum(r[7] for r in top), " nested calls:", sum(r[7] for r in rows if r[6]))
called = {r[2] for r in top}
print("entry points called (outermost):", len(called), "of", len(syms))
tests = collections.defaultdict(lambda: {"levels": set(), "calls": 0, "syms": set()})
for b, t, s, l, se, rc, ne, n in top:
    k = (b, t); tests[k]["levels"].add(l); tests[k]["calls"] += n; tests[k]["syms"].add(s)
print("test cases with >=1 outermost call:", len(tests))
dist = collections.Counter(tuple(sorted(v["levels"])) for v in tests.values())
for k, v in sorted(dist.items(), key=lambda x: -x[1]): print("  levels", k, ":", v)
calls = sorted(v["calls"] for v in tests.values())
print("calls/test: median", calls[len(calls)//2], "p90", calls[int(len(calls)*.9)], "max", calls[-1])
# entry points never called at baseline level
base_called = {r[2] for r in top if r[3] == 0}
print("entry points called at baseline level:", len(base_called))
sem_rc = collections.Counter((r[4], r[5]) for r in top for _ in [0])
c = collections.Counter()
for r in top: c[(r[4], r[5])] += r[7]
print("calls by (semantics, rc):", dict(sorted(c.items())))
# gfx1250
g = [s for s in syms if s.endswith("_gfx1250")]
gcalled = {s for s in called if s.endswith("_gfx1250")}
print("_gfx1250 entry points:", len(g), "called:", len(gcalled))
ok_strict = {r[2] for r in top if r[2].endswith("_gfx1250") and r[4] == 2 and r[5] == 0}
ok_strict3 = {r[2] for r in top if r[2].endswith("_gfx1250") and r[4] == 3 and r[5] == 0}
rej_strict = {r[2] for r in top if r[2].endswith("_gfx1250") and r[4] == 2 and r[5] == 1}
ok_compat = {r[2] for r in top if r[2].endswith("_gfx1250") and r[4] == 7 and r[5] == 0}
ok_loose = {r[2] for r in top if r[2].endswith("_gfx1250") and r[4] == 0 and r[5] == 0}
print("  succeed in strict(2):", len(ok_strict), " in strict+status(3):", len(ok_strict3), " rejected in strict(2) at least once:", len(rej_strict), " strict tried never-ok:", len({r[2] for r in top if r[2].endswith("_gfx1250") and r[4]==2} - ok_strict))
print("  succeed in compat:", len(ok_compat), " in loose:", len(ok_loose))
gt = {k: v for k, v in tests.items() if any(s.endswith("_gfx1250") for s in v["syms"])}
print("test cases calling _gfx1250 entries:", len(gt))
gt_strict = {k for k in gt if any(r[0]==k[0] and r[1]==k[1] and r[2].endswith("_gfx1250") and r[4] in (2,3) and r[5]==0 for r in top)}
print("  of which have a successful strict (mode 2/3) _gfx1250 call:", len(gt_strict))
print("  strict-ok _gfx1250 entry points:", " ".join(sorted(ok_strict))[:3000])
gfx_suites = {k for k in tests if "Gfx1250" in k[1] or "gfx1250" in k[0]}
uns = collections.Counter()
for k in gfx_suites:
    for s in tests[k]["syms"]:
        if not s.endswith("_gfx1250"): uns[s] += 1
print("unsuffixed entries called from Gfx1250-named tests/binaries:", len(uns), sorted(uns)[:60])
print("=== extra")
big = sorted(tests.items(), key=lambda kv: -kv[1]["calls"])[:6]
for k, v in big: print("  big:", k, v["calls"], sorted(v["syms"])[:3])
for k, v in tests.items():
    if 15 in v["levels"]: print("  level15:", k)
bo = collections.Counter(k[0] for k, v in tests.items() if v["levels"] == {0})
print("  baseline-only test cases by binary:", dict(bo))
never = sorted(set(syms) - called)
print("  never-called entry points:", len(never), never)
