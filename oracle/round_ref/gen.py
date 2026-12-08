# SPDX-License-Identifier: MIT
# Targeted rounding cases for RjArith.Float.round from the exact reference oracle/round_ref/fpref.py,
# one per line: "fmt neg sig exp mode tin flush sat needinx negrule tinyrule bits causes" (hex sig,
# bits and causes). Usage: python3 -I oracle/round_ref/gen.py N [SEED] > FILE, then
# lake env lean --run oracle/round_ref/check.lean FILE.
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fpref import *
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
N = int(sys.argv[1])
names = [k for k in FMTS] + ['e8m0'] * 4
modes = ['RNE', 'RU', 'RD', 'RZ', 'NU']
out = sys.stdout
for i in range(N):
  fn = random.choice(names); f = FMTS[fn]
  m = f['m']; em = emin(f); eM = emax(f)
  region = random.choice(['normal', 'normal', 'sub', 'sub', 'deep', 'over', 'maxf', 'minn', 'minn'])
  if region == 'sub' and not f['sub']: region = 'deep'
  if region == 'normal':
    e = random.choice([em, em + 1, eM - 1, eM, random.randint(em, eM)]); Q = e - m
    K = random.choice([1 << m, (2 << m) - 1, random.randint(1 << m, (2 << m) - 1)])
  elif region == 'sub':
    Q = em - m; K = random.choice([0, 1, (1 << m) - 1, random.randint(0, max(0, (1 << m) - 1))])
  elif region == 'minn':  # just below / at the smallest normal, at 24-bit-like precision
    Q = em - 1 - m; K = random.choice([(2 << m) - 1, (2 << m) - 2, (2 << m) - 1, random.randint(1 << m, (2 << m) - 1)])
  elif region == 'deep':
    Q = em - m - random.randint(1, 70); K = random.randint(0, (2 << m) - 1)
  elif region == 'over':
    Q = eM - m + random.randint(0, 3); K = random.randint(1 << m, (2 << m) - 1)
  else:
    Q = eM - m; Km = (maxmag(f) & ((1 << m) - 1)) + (1 << m); K = Km + random.choice([-1, 0, 0, 1])
  d = random.randint(1, 60)
  pat = random.choice(['exact', 'tie', 'tie', 'below', 'above', 'tiny', 'nearone', 'rand'])
  num = {'exact': 0, 'tie': 1 << (d - 1), 'below': (1 << (d - 1)) - 1, 'above': (1 << (d - 1)) + 1,
         'tiny': 1, 'nearone': (1 << d) - 1, 'rand': random.getrandbits(d)}[pat]
  sig = (K << d) + num; ex = Q - d
  r = random.randint(0, 4); sig <<= r; ex -= r
  neg = random.random() < (0.5 if f['signed'] else 0.2)
  mode = random.choice(modes); tin = random.choice(['before', 'unbounded', 'after'])
  flush = random.random() < 0.4; sat = random.random() < 0.3; ni = random.random() < 0.8
  if random.random() < 0.02: sig = 0
  nr = random.choice(['nan', 'magnitude', 'smallest']); tr = random.choice(['nan', 'smallest'])
  v = Fr(sig) * Fr(2) ** ex
  bits, causes = round_ref(f, neg, v, mode, tin, flush, sat, ni, nr, tr)
  out.write(f"{fn} {int(neg)} {sig:x} {ex} {mode} {tin} {int(flush)} {int(sat)} {int(ni)} {nr} {tr} "
            f"{bits:x} {causes:x}\n")
