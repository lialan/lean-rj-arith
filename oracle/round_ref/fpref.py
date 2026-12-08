# SPDX-License-Identifier: MIT
# Independent exact-arithmetic reference (Python Fractions) for RjArith.Float.round, written for
# the review of the Float layer and extended with the explicit rules for unsigned formats and
# formats without subnormals (RoundOpts.unsignedNegative, RoundOpts.noSubnormalTiny), and the
# Rounded.missingNaN outcome of a NaN rule on a format without a NaN (pseudo-cause MISSING).
# oracle/round_ref/gen.py draws cases from it; oracle/round_ref/check.lean replays them.
from fractions import Fraction as Fr

FMTS = {
  'f16': dict(signed=True, e=5, m=10, bias=15, sp='ieee', sub=True),
  'bf16': dict(signed=True, e=8, m=7, bias=127, sp='ieee', sub=True),
  'f32': dict(signed=True, e=8, m=23, bias=127, sp='ieee', sub=True),
  'f64': dict(signed=True, e=11, m=52, bias=1023, sp='ieee', sub=True),
  'tf32': dict(signed=True, e=8, m=10, bias=127, sp='ieee', sub=True),
  'fp8E4M3': dict(signed=True, e=4, m=3, bias=7, sp='nanAllOnes', sub=True),
  'bf8E5M2': dict(signed=True, e=5, m=2, bias=15, sp='ieee', sub=True),
  'fp8E4M3Fnuz': dict(signed=True, e=4, m=3, bias=8, sp='fnuz', sub=True),
  'bf8E5M2Fnuz': dict(signed=True, e=5, m=2, bias=16, sp='fnuz', sub=True),
  'fp6E2M3': dict(signed=True, e=2, m=3, bias=1, sp='none', sub=True),
  'fp6E3M2': dict(signed=True, e=3, m=2, bias=3, sp='none', sub=True),
  'fp4E2M1': dict(signed=True, e=2, m=1, bias=1, sp='none', sub=True),
  'e8m0': dict(signed=False, e=8, m=0, bias=127, sp='nanAllOnes', sub=False),
  # Test-only formats (no predefined Format): the unsigned and no-subnormal rules on formats
  # without a NaN (missingNaN), the unsigned E5M3 scale, an IEEE format without fraction bits.
  'uFnuz': dict(signed=False, e=4, m=3, bias=8, sp='fnuz', sub=True),
  'uE2M1': dict(signed=False, e=2, m=1, bias=1, sp='none', sub=True),
  'nsE2M1': dict(signed=True, e=2, m=1, bias=1, sp='none', sub=False),
  'uE5M3': dict(signed=False, e=5, m=3, bias=15, sp='nanAllOnes', sub=True),
  'ieeeE5M0': dict(signed=True, e=5, m=0, bias=15, sp='ieee', sub=True),
}

def emin(f): return (1 if f['sub'] else 0) - f['bias']
def magmask(f): return (1 << (f['e'] + f['m'])) - 1
def signmask(f): return (1 << (f['e'] + f['m'])) if f['signed'] else 0
def maxmag(f):
  if f['sp'] == 'ieee': return ((1 << f['e']) - 1) * (1 << f['m']) - 1
  if f['sp'] == 'nanAllOnes': return magmask(f) - 1
  return magmask(f)
def mag_value(f, mag):
  E, F = mag >> f['m'], mag & ((1 << f['m']) - 1)
  if f['sub'] and E == 0: return Fr(F) * Fr(2) ** (emin(f) - f['m'])
  return Fr((1 << f['m']) + F) * Fr(2) ** (E - f['bias'] - f['m'])
def maxval(f): return mag_value(f, maxmag(f))
def emax(f): return (maxmag(f) >> f['m']) - f['bias']
def has_negzero(f): return f['signed'] and f['sp'] != 'fnuz' and f['sub']
def zero_bits(f, neg): return signmask(f) if (neg and has_negzero(f)) else 0
def has_nan(f):
  if f['sp'] == 'ieee': return f['m'] != 0
  if f['sp'] == 'nanAllOnes': return True
  if f['sp'] == 'fnuz': return f['signed']
  return False
def nan_bits(f, neg):
  if not has_nan(f): return (signmask(f) if neg else 0) | maxmag(f)
  if f['sp'] == 'ieee': return (signmask(f) if neg else 0) | (((1 << f['e']) - 1) << f['m']) | (1 << (f['m'] - 1))
  if f['sp'] == 'nanAllOnes': return (signmask(f) if neg else 0) | magmask(f)
  if f['sp'] == 'fnuz': return signmask(f)
  return (signmask(f) if neg else 0) | maxmag(f)
def inf_bits(f, neg): return (signmask(f) if neg else 0) | (((1 << f['e']) - 1) << f['m'])

def ilog2(v):  # floor(log2 v), v > 0 Fraction
  e = v.numerator.bit_length() - v.denominator.bit_length()
  while Fr(2) ** e > v: e -= 1
  while Fr(2) ** (e + 1) <= v: e += 1
  return e

def rnd(v, Q, mode, neg):
  t = v / Fr(2) ** Q
  fl = t.numerator // t.denominator
  rem = t - fl
  if mode == 'RNE': up = rem > Fr(1, 2) or (rem == Fr(1, 2) and fl % 2 == 1)
  elif mode == 'NU': up = rem > Fr(1, 2) or (rem == Fr(1, 2) and not neg)
  elif mode == 'RU': up = rem > 0 and not neg
  elif mode == 'RD': up = rem > 0 and neg
  else: up = False
  return fl + (1 if up else 0)

INV, DEN, DIV0, OVF, UNF, INX = 1, 2, 4, 8, 16, 32
MISSING = 0x100  # not an RJ_ARITH bit: the Rounded.missingNaN outcome

def nan_rule(f, neg):
  """The NaN rules' result: the format's NaN with invalid, missingNaN without a NaN."""
  return nan_bits(f, neg), INV | (0 if has_nan(f) else MISSING)

def smallest_bits(f, neg):
  """The smallest-magnitude encoding: zero, or the smallest normal without subnormals."""
  return signmask(f) if neg else 0

def tiny_ref(f, neg, unf, rule):
  """A format without subnormals below its smallest normal (RoundOpts.noSubnormalTiny)."""
  if rule == 'nan': return nan_rule(f, neg)
  return smallest_bits(f, neg), INX | (UNF if unf else 0)

def round_ref(f, neg, v, mode, tin, flush, sat, need_inexact, neg_rule='nan', tiny_rule='nan'):
  """v >= 0 Fraction, neg its sign. Returns (bits, causes)."""
  if not f['signed'] and neg:
    if v == 0: neg = False
    elif neg_rule == 'nan': return nan_rule(f, False)
    elif neg_rule == 'smallest': return smallest_bits(f, False), INX
    else: neg = False
  if v == 0:
    if f['sub']: return zero_bits(f, neg), 0
    return tiny_ref(f, neg, tin != 'after', tiny_rule)
  m = f['m']; em = emin(f)
  e = ilog2(v)
  Qu = e - m
  ru = rnd(v, Qu, mode, neg) * Fr(2) ** Qu
  if ru > maxval(f):
    away = mode in ('RNE', 'NU') or (mode == 'RU' and not neg) or (mode == 'RD' and neg)
    if not sat and away:
      bits = inf_bits(f, neg) if f['sp'] == 'ieee' else nan_bits(f, neg)
    else:
      bits = (signmask(f) if neg else 0) | maxmag(f)
    return bits, OVF | INX
  Qd = max(Qu, em - m) if f['sub'] else Qu
  rd = rnd(v, Qd, mode, neg) * Fr(2) ** Qd
  tb, tu, td = v < Fr(2) ** em, ru < Fr(2) ** em, rd < Fr(2) ** em
  tiny = {'before': tb, 'unbounded': tu, 'after': td}[tin]
  if flush and tiny:
    if f['sub']: return zero_bits(f, neg), INX | UNF
    # No zero to flush to: the delivered smallest normal is not tiny under 'after' (Round.lean
    # tinyUnderflow), as without flushing.
    return tiny_ref(f, neg, tin != 'after', tiny_rule)
  if not f['sub'] and td:
    return tiny_ref(f, neg, tiny and tin != 'after', tiny_rule)
  inexact = rd != v
  causes = (INX if inexact else 0) | (UNF if tiny and (inexact or not need_inexact) else 0)
  if rd == 0: return zero_bits(f, neg), causes
  if f['sub'] and rd < Fr(2) ** em:
    mag = int(rd / Fr(2) ** (em - m))
  else:
    ee = ilog2(rd)
    mag = ((ee + f['bias']) << m) | (int(rd / Fr(2) ** (ee - m)) - (1 << m))
  return (signmask(f) if neg else 0) | mag, causes

from math import isqrt
def mode_up(mode, neg, fl, cmp_half, exact):
  # cmp_half: -1 below half, 0 at half, 1 above half (of the discarded fraction)
  if mode == 'RNE': return cmp_half > 0 or (cmp_half == 0 and fl % 2 == 1)
  if mode == 'NU': return cmp_half > 0 or (cmp_half == 0 and not neg)
  if mode == 'RU': return (not exact) and not neg
  if mode == 'RD': return (not exact) and neg
  return False

def rnd_frac(v, Q, mode, neg):
  t = v / Fr(2) ** Q
  fl = t.numerator // t.denominator
  rem = t - fl
  c = (rem > Fr(1, 2)) - (rem < Fr(1, 2))
  return fl + mode_up(mode, neg, fl, c, rem == 0), rem == 0

def rnd_sqrt(sig, exp, Q, mode, neg):
  k = max(0, -((exp - 2 * Q) // 2))
  sh = exp - 2 * Q + 2 * k
  M = sig << sh
  r = isqrt(M)
  fl = r >> k
  exact = r * r == M and (r & ((1 << k) - 1)) == 0
  lhs, rhs = 4 * M, (2 * fl + 1) ** 2 * 4 ** k
  c = (lhs > rhs) - (lhs < rhs)
  return fl + mode_up(mode, neg, fl, c, exact), exact

def round_gen(f, neg, e, rndQ, tiny_before, mode, tin, flush, sat, need_inexact):
  """Generic: e = floor(log2 |v|); rndQ(Q) -> (K, exact). Formats with subnormals only."""
  m = f['m']; em = emin(f)
  Qu = e - m
  Ku, _ = rndQ(Qu)
  ru = Fr(Ku) * Fr(2) ** Qu
  if ru > maxval(f):
    away = mode in ('RNE', 'NU') or (mode == 'RU' and not neg) or (mode == 'RD' and neg)
    if not sat and away:
      bits = inf_bits(f, neg) if f['sp'] == 'ieee' else nan_bits(f, neg)
    else:
      bits = (signmask(f) if neg else 0) | maxmag(f)
    return bits, OVF | INX
  Qd = max(Qu, em - m)
  Kd, ex = rndQ(Qd)
  rd = Fr(Kd) * Fr(2) ** Qd
  tiny = {'before': tiny_before, 'unbounded': ru < Fr(2) ** em, 'after': rd < Fr(2) ** em}[tin]
  if flush and tiny: return zero_bits(f, neg), INX | UNF
  inexact = not ex
  causes = (INX if inexact else 0) | (UNF if tiny and (inexact or not need_inexact) else 0)
  if rd == 0: return zero_bits(f, neg), causes
  if rd < Fr(2) ** em:
    mag = int(rd / Fr(2) ** (em - m))
  else:
    ee = ilog2(rd)
    mag = ((ee + f['bias']) << m) | (int(rd / Fr(2) ** (ee - m)) - (1 << m))
  return (signmask(f) if neg else 0) | mag, causes
