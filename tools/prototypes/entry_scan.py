# SPDX-License-Identifier: MIT
import re, sys, os, collections
root = sys.argv[1]
defre = re.compile(r"^(?:int|uint64_t|void|uint32_t)\s+(rj_arith_[a-z0-9_]+)\s*\(", re.M)
pub = set()
bodies = {}
for dp, dn, fn in os.walk(os.path.join(root, "src")):
    for f in fn:
        if not f.endswith(".cpp"): continue
        p = os.path.join(dp, f); s = open(p).read()
        for m in defre.finditer(s):
            name = m.group(1)
            i = s.index("{", m.end())
            depth = 0; j = i
            while True:
                c = s[j]
                if c == "{": depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0: break
                j += 1
            body = s[i+1:j]
            body_nc = re.sub(r"//[^\n]*", "", body)
            bodies[name] = (os.path.relpath(p, root), body_nc)
            pub.add(name)
stats = collections.Counter(); callees_pub = collections.Counter(); first_callee = collections.Counter()
files = collections.Counter()
for name, (path, body) in bodies.items():
    files[path.split("/")[1]] += 1
    stmts = body.count(";")
    single = stmts <= 1 and body.strip().startswith("return")
    calls_pub = [c for c in re.findall(r"\b(rj_arith_[a-z0-9_]+)\b", body) if c in pub and c != name]
    stats["single_return_stmt" if single else "multi_stmt"] += 1
    if calls_pub: stats["references_other_public_entry"] += 1
    if single:
        m = re.search(r"return\s+([A-Za-z_:][A-Za-z0-9_:]*)", body)
        if m: first_callee[m.group(1).split("::")[-1]] += 1
    stats["lines<=5" if body.count("\n") <= 5 else "lines>5"] += 1
print("definitions:", len(bodies))
for k, v in sorted(stats.items()): print(k, v)
print("distinct first callees of single-return bodies:", len(first_callee))
print("top callees:", first_callee.most_common(25))
print("by family dir:", dict(files))

g = {n: v for n, v in bodies.items() if n.endswith("_gfx1250")}
fw = sum(1 for n,(p,b) in g.items() if any(c in pub and c != n for c in re.findall(r"\b(rj_arith_[a-z0-9_]+)\b", b)))
print("gfx1250 defs:", len(g), "forward to another public entry:", fw)
print("gfx1250 by file:", collections.Counter(p for p,_ in g.values()).most_common(40))
# callee identifiers (any) per entry, excluding public names
calls = collections.Counter()
for n,(p,b) in bodies.items():
    for c in set(re.findall(r"(?:rocjitsu::arith::)?\b([a-z_][a-z0-9_]*)\s*(?:<[^;(){}]*>)?\s*\(", b)):
        if c.startswith("rj_arith_") or c in ("if","for","return","while","switch","sizeof","static_cast","uint32_t","uint64_t","int","bool","uint16_t","uint8_t","float","double","reinterpret_cast"): continue
        calls[c] += 1
print("distinct non-public callees from entry bodies:", len(calls))
