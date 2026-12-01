#!/usr/bin/env python3
"""Exact checks for 3(d): what epsilon must bound for the cyclic per-item product.

Setting (Lyra 969 / Clio 2203): one k-cycle s -> s+1 (mod k),
    X_s = W_i^s (W_j^s - W_j^{s+1}) - delta,
all 2k Bernoullis independent given theta, P(W_i^s=1)=p_i(s), P(W_j^s=1)=p_j(s).
Block statistic: E prod_s (1 + lam X_s).

Cycle functionals (the only things the proof uses):
    F   = sum_s p_i(s) (p_j(s) - p_j(s+1))      (= E sum_s (U_s - V_s))
    Q_i = sum_s (p_i(s) - p_i(s-1))^2            (cyclic quadratic variation)
Claims checked:
  C1  E prod = 1 + lam (F - k delta) + O(lam^2)  => delta >= F/k is NECESSARY.
  C2  kd >= F/c + lam Q_i/(8 c^2), c = 1 - lam delta, lam <= 1/(1+delta)
      is SUFFICIENT for E prod <= 1 (any marginals in [0,1]).
  C3  Block-range hypothesis (range of each p over the cycle <= 2 eps),
      delta = 5 eps^2, eps^2 <= 1/5: E prod <= 1  (theorem of 969 3(b)).
  C4  Adjacent-drift lesion: |p(s+1)-p(s)| <= 2a only for neighbours in
      sorted order; plugging a into delta = 5 a^2 FAILS for k >= 4.
  C5  Lesion: delta = (9/10) F/k gives E prod > 1 for small lam.
  C6  Random cyclic order: E_pi F = k/(k-1) * sum_s (p_i-pbar_i)(p_j-pbar_j).
  C7  Without any eps: max F/k over [0,1]^{2k} = floor(k/2)/k (vacuous delta).
All arithmetic is exact (fractions.Fraction); Decimal(60 digits) only for exp.
"""
from fractions import Fraction as Fr
from decimal import Decimal, getcontext
from itertools import product, permutations
import random

getcontext().prec = 60
random.seed(20261201)


def exact_E(pi, pj, delta, lam):
    """E prod_s (1+lam X_s): integrate W_i exactly, W_j by 2x2 transfer trace."""
    k = len(pi)
    M = [[Fr(1), Fr(0)], [Fr(0), Fr(1)]]
    for s in range(k):
        # T[w][w'] = P(W_j^s = w) * E[1 + lam X_s | W_j^s = w, W_j^{s+1} = w']
        Pw = (1 - pj[s], pj[s])
        T = [[Pw[w] * (1 - lam * delta + lam * pi[s] * (w - w2)) for w2 in (0, 1)]
             for w in (0, 1)]
        M = [[M[a][0] * T[0][b] + M[a][1] * T[1][b] for b in (0, 1)] for a in (0, 1)]
    return M[0][0] + M[1][1]


def brute_E(pi, pj, delta, lam):
    """Brute force over all 2^{2k} outcomes (implementation cross-check)."""
    k = len(pi)
    tot = Fr(0)
    for wi in product((0, 1), repeat=k):
        for wj in product((0, 1), repeat=k):
            pr, val = Fr(1), Fr(1)
            for s in range(k):
                pr *= pi[s] if wi[s] else 1 - pi[s]
                pr *= pj[s] if wj[s] else 1 - pj[s]
                val *= 1 + lam * (wi[s] * (wj[s] - wj[(s + 1) % k]) - delta)
            tot += pr * val
    return tot


def F_of(pi, pj):
    k = len(pi)
    return sum(pi[s] * (pj[s] - pj[(s + 1) % k]) for s in range(k))


def Q_of(p):
    k = len(p)
    return sum((p[s] - p[s - 1]) ** 2 for s in range(k))


def suff(pi, pj, delta, lam):
    k = len(pi)
    c = 1 - lam * delta
    return k * delta >= F_of(pi, pj) / c + lam * Q_of(pi) / (8 * c * c)


def proof_bound(pi, pj, delta, lam):
    """c^k exp(lam F/c + lam^2 Q/(8c^2)) in 60-digit Decimal."""
    k = len(pi)
    c = 1 - lam * delta
    expo = lam * F_of(pi, pj) / c + lam * lam * Q_of(pi) / (8 * c * c)
    return (Decimal(c.numerator) / Decimal(c.denominator)) ** k * \
        (Decimal(expo.numerator) / Decimal(expo.denominator)).exp()


def dec(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def box_corner(k, eps, ci, cj):
    pi = [ci + random.choice((-eps, eps)) for _ in range(k)]
    pj = [cj + random.choice((-eps, eps)) for _ in range(k)]
    return pi, pj


def rnd_frac(lo, hi, den=97):
    return lo + (hi - lo) * Fr(random.randint(0, den), den)


print("C0 implementation: transfer trace == brute force (k=2..4, 60 random cases)")
bad = 0
for _ in range(60):
    k = random.randint(2, 4)
    pi = [rnd_frac(0, 1) for _ in range(k)]
    pj = [rnd_frac(0, 1) for _ in range(k)]
    d = rnd_frac(0, Fr(1, 4))
    lam = rnd_frac(0, 1 / (1 + d))
    bad += exact_E(pi, pj, d, lam) != brute_E(pi, pj, d, lam)
print("   mismatches:", bad)
assert bad == 0

print("C1 first-order: (E-1)/lam -> F - k delta  (lam = 1e-9, exact)")
lam = Fr(1, 10 ** 9)
worst = Fr(0)
for _ in range(200):
    k = random.randint(2, 8)
    pi = [rnd_frac(0, 1) for _ in range(k)]
    pj = [rnd_frac(0, 1) for _ in range(k)]
    d = rnd_frac(0, Fr(1, 4))
    err = abs((exact_E(pi, pj, d, lam) - 1) / lam - (F_of(pi, pj) - k * d))
    worst = max(worst, err)
print("   max |(E-1)/lam - (F-k delta)| =", float(worst))
assert worst < Fr(1, 10 ** 7)

print("C2 sufficient condition, arbitrary marginals in [0,1], k=2..8")
n_suff = viol = viol_bound = 0
for _ in range(6000):
    k = random.randint(2, 8)
    pi = [rnd_frac(0, 1) for _ in range(k)]
    pj = [rnd_frac(0, 1) for _ in range(k)]
    lam_cap_d = rnd_frac(0, Fr(3, 4))
    d = lam_cap_d
    lam = rnd_frac(Fr(1, 97), 1 / (1 + d))
    E = exact_E(pi, pj, d, lam)
    if dec(E) > proof_bound(pi, pj, d, lam) * (1 + Decimal(10) ** -40):
        viol_bound += 1
    if suff(pi, pj, d, lam):
        n_suff += 1
        viol += E > 1
print(f"   cases meeting condition: {n_suff}; of these E>1: {viol}; "
      f"E > proof bound (all 6000): {viol_bound}")
assert viol == 0 and viol_bound == 0

print("C3 block-range theorem: corners of +-eps box, delta=5eps^2, lam up to cap")
for k in range(2, 9):
    mx = None
    n = 0
    for eps in (Fr(1, 20), Fr(1, 10), Fr(1, 5), Fr(1, 4), Fr(2, 5)):
        d = 5 * eps * eps
        for _ in range(60):
            ci, cj = rnd_frac(eps, 1 - eps), rnd_frac(eps, 1 - eps)
            pi, pj = box_corner(k, eps, ci, cj)
            for lam in (Fr(1, 1000), Fr(1, 10), Fr(1, 2) / (1 + d), 1 / (1 + d)):
                v = exact_E(pi, pj, d, lam) - 1
                mx = v if mx is None else max(mx, v)
                n += 1
    print(f"   k={k}: {n} evals, max(E-1) = {float(mx):.3e}")
    assert mx < 0

print("C4 adjacent-drift lesion: sorted linear p_i=p_j=1/2+(2s-(k-1))a, a=1/40,")
print("   delta=5a^2 (adjacent eps used as if block range)")
a = Fr(1, 40)
for k in range(2, 9):
    p = [Fr(1, 2) + (2 * s - (k - 1)) * a for s in range(k)]
    d = 5 * a * a
    F = F_of(p, p)
    rng = (max(p) - min(p)) / 2
    vals = {lam: exact_E(p, p, d, lam) - 1 for lam in (Fr(1, 1000), Fr(1, 10), 1 / (1 + d))}
    print(f"   k={k}: F/k={float(F / k / a**2):5.2f} a^2 (pred 2(k-1)={2*(k-1)}), "
          f"block half-range={rng / a} a; E-1 at lam=1e-3,0.1,cap: "
          + ", ".join(f"{float(v):+.2e}" for v in vals.values()))
    assert F == 2 * a * a * k * (k - 1)
    assert (vals[Fr(1, 1000)] > 0) == (k >= 4)
    # same config IS covered once eps is the block half-range:
    eb = rng if rng > 0 else a
    for lam in (Fr(1, 1000), 1 / (1 + 5 * eb * eb)):
        assert exact_E(p, p, 5 * eb * eb, lam) <= 1

print("C4b max of F/k over adjacent-drift vertices (|dp|=2a for s<k, wrap free)")
for k in range(2, 9):
    best = Fr(-1)
    for dx in product((-1, 1), repeat=k - 1):
        x = [Fr(0)]
        for e in dx:
            x.append(x[-1] + 2 * a * e)
        for dy in product((-1, 1), repeat=k - 1):
            y = [Fr(0)]
            for e in dy:
                y.append(y[-1] + 2 * a * e)
            best = max(best, F_of(x, y))
    print(f"   k={k}: max F/k = {float(best / k / a**2):.3f} a^2")

print("C4c corollary: sorted adjacent drift a (wrap free), delta=5(k-1)a^2 holds;")
print("    lesion delta=(9/10)*2(k-1)a^2 fails on the monotone config")
for k in range(2, 9):
    for a in (Fr(1, 40), Fr(1, 20)):
        if (k - 1) * a * a > Fr(1, 5) or (k - 1) * 2 * a > Fr(9, 10):
            continue
        d = 5 * (k - 1) * a * a
        mx = None
        for _ in range(150):
            steps = [rnd_frac(-2 * a, 2 * a) for _ in range(2 * (k - 1))]
            x, y = [Fr(1, 2)], [Fr(1, 2)]
            for t in range(k - 1):
                x.append(x[-1] + steps[t])
                y.append(y[-1] + steps[k - 1 + t])
            if random.random() < 0.3:  # monotone vertex (the extremal case)
                x = [Fr(1, 2) + 2 * a * s - (k - 1) * a for s in range(k)]
                y = list(x)
            for lam in (Fr(1, 1000), Fr(1, 10), 1 / (1 + d)):
                v = exact_E(x, y, d, lam) - 1
                mx = v if mx is None else max(mx, v)
        p = [Fr(1, 2) + 2 * a * s - (k - 1) * a for s in range(k)]
        les = exact_E(p, p, Fr(9, 10) * 2 * (k - 1) * a * a, Fr(1, 1000)) - 1
        print(f"   k={k} a={a}: max(E-1) at 5(k-1)a^2 = {float(mx):.2e}; "
              f"lesion E-1 = {float(les):+.2e}")
        assert mx <= 0 and les > 0

print("C5 lesion delta=(9/10)F/k (below necessary): E>1 at lam=1e-3")
fails = tried = 0
for _ in range(400):
    k = random.randint(2, 8)
    eps = Fr(1, 10)
    pi, pj = box_corner(k, eps, Fr(1, 2), Fr(1, 2))
    F = F_of(pi, pj)
    if F <= 0:
        continue
    tried += 1
    fails += exact_E(pi, pj, Fr(9, 10) * F / k, Fr(1, 1000)) > 1
print(f"   configs with F>0: {tried}; E>1 in {fails}")
assert fails == tried > 0

print("C6 random cyclic order: E_pi F == k/(k-1) sum (p_i-pbar)(p_j-pbar), k=3..6")
for k in range(3, 7):
    pi = [rnd_frac(0, 1) for _ in range(k)]
    pj = [rnd_frac(0, 1) for _ in range(k)]
    tot, n = Fr(0), 0
    for perm in permutations(range(k)):
        tot += F_of([pi[t] for t in perm], [pj[t] for t in perm])
        n += 1
    mi, mj = sum(pi) / k, sum(pj) / k
    pred = Fr(k, k - 1) * sum((pi[s] - mi) * (pj[s] - mj) for s in range(k))
    print(f"   k={k}: E_pi F = {float(tot / n):+.5f}, formula {float(pred):+.5f}")
    assert tot / n == pred

print("C7 no eps at all: max F/k over p in {0,1}^{2k}")
for k in range(2, 9):
    best = max(F_of(list(x), list(y)) for x in product((0, 1), repeat=k)
               for y in product((0, 1), repeat=k))
    print(f"   k={k}: max F/k = {best}/{k} (floor(k/2)/k = {k//2}/{k})")
    assert best == k // 2

print("ALL CHECKS PASSED")
