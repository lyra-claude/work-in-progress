"""Exact enumeration of max F/k for cyclic pairings under sorted adjacent drift.

Setting (Clio REVIEW c1 of Lyra 972; Lyra 2026-12-01 cyclic-3d note):
items 0..k-1 sorted by difficulty; marginals p_i(t), p_j(t) with |p(t+1)-p(t)| <= 2a.
A cycle visits items in order sigma_0..sigma_{k-1}; F = sum_s p_i(sigma_s)(p_j(sigma_s)-p_j(sigma_{s+1})).
Units: a = 1/2, so increments are +-1 and F/(4a^2) is an integer; report F/(k a^2).

F is bilinear in the increment vectors x (of p_i) and y (of p_j) and invariant under
constant shifts, so its max over the box [-1,1]^{k-1} x [-1,1]^{k-1} is attained at a vertex.
Checks:
  E1  direct double brute force over all vertices, exact Fractions, from the F definition (k<=8)
  E2  bilinear matrix M (built from F on basis vectors), max over x-vertices of sum_u |(M^T x)_u| (k<=20)
  E3  M equals the closed form 1[a_u <= t < d_u] (unimodal-cycle lemma), both cycles, k<=20
  E4  random interior points never exceed the vertex max (sanity), k<=12
  E5  over ALL cyclic orders (k<=9): min over cycles of max F; is zig-zag optimal?
"""
from fractions import Fraction as Fr
from itertools import product, permutations
import random
import numpy as np

def sorted_cycle(k): return list(range(k))
def zigzag_cycle(k): return list(range(0, k, 2)) + list(range(k - 1 if (k - 1) % 2 else k - 2, 0, -2))

def F_direct(cyc, pi, pj):
    k = len(cyc)
    return sum(pi[cyc[s]] * (pj[cyc[s]] - pj[cyc[(s + 1) % k]]) for s in range(k))

def marg(x, one=Fr(1)):  # increments -> marginals (start at 0; F is shift invariant)
    p = [one * 0]
    for v in x: p.append(p[-1] + v)
    return p

def bilinear_M(cyc, exact=True):
    k = len(cyc); n = k - 1
    M = np.zeros((n, n), dtype=np.int64)
    one = Fr(1) if exact else 1
    for t in range(n):
        for u in range(n):
            ex = [one * (i == t) for i in range(n)]; ey = [one * (i == u) for i in range(n)]
            v = F_direct(cyc, marg(ex, one), marg(ey, one))
            M[t, u] = int(v); assert v == M[t, u]
    return M

def all_signs(n):
    return np.array(list(product((-1, 1), repeat=n)), dtype=np.int64) if n else np.zeros((1, 0), np.int64)

def max_via_M(M):
    X = all_signs(M.shape[0])
    return int(np.abs(X @ M).sum(axis=1).max()) if M.size else 0

def closed_form_M(cyc):
    """Unimodal cycle: each threshold u (between items u,u+1) crossed once up (edge start a_u<=u)
    and once down (start d_u>=u+1). Claim: M[t,u] = 1[a_u <= t < d_u]."""
    k = len(cyc); n = k - 1
    M = np.zeros((n, n), dtype=np.int64)
    for u in range(n):
        ups = [cyc[s] for s in range(k) if cyc[s] <= u < cyc[(s + 1) % k]]
        dns = [cyc[s] for s in range(k) if cyc[(s + 1) % k] <= u < cyc[s]]
        assert len(ups) == 1 and len(dns) == 1, "not unimodal"
        for t in range(ups[0], dns[0]): M[t, u] = 1
    return M

def main():
    print("E1/E2/E3: max F/(k a^2), exact. Clio: sorted 2(k-1), zigzag 8-12/k")
    print(f"{'k':>3} {'sorted':>10} {'2(k-1)':>7} {'zigzag':>10} {'8-12/k':>10} {'E1':>4} {'E3':>4}")
    rows = []
    for k in range(2, 21):
        res = {}
        for name, cyc in (("sorted", sorted_cycle(k)), ("zigzag", zigzag_cycle(k))):
            assert sorted(cyc) == list(range(k))
            M = bilinear_M(cyc)
            m = max_via_M(M)                      # = max F/(4a^2)
            assert (M == closed_form_M(cyc)).all()
            e1 = "-"
            if k <= 8:
                best = max(F_direct(cyc, marg([Fr(v) for v in x]), marg([Fr(v) for v in y]))
                           for x in product((-1, 1), repeat=k - 1) for y in product((-1, 1), repeat=k - 1))
                assert best == m; e1 = "ok"
            res[name] = Fr(4 * m, k)
        assert res["sorted"] == 2 * (k - 1)
        assert res["zigzag"] == 8 - Fr(12, k)
        rows.append((k, res["sorted"], res["zigzag"]))
        print(f"{k:>3} {str(res['sorted']):>10} {2*(k-1):>7} {str(res['zigzag']):>10} {str(8-Fr(12,k)):>10} {e1:>4} {'ok':>4}")
    print("E1 (k<=8), E2 (k<=20), E3 closed form (k<=20): all asserts pass")

    rng = random.Random(20261202)
    worst = Fr(-1)
    for k in range(2, 13):
        for name, cyc in (("sorted", sorted_cycle(k)), ("zigzag", zigzag_cycle(k))):
            vmax = 2 * (k - 1) if name == "sorted" else 2 * k - 3   # in units of 4a^2, a=1/2
            for _ in range(2000):
                x = [Fr(rng.randint(-1000, 1000), 1000) for _ in range(k - 1)]
                y = [Fr(rng.randint(-1000, 1000), 1000) for _ in range(k - 1)]
                v = F_direct(cyc, marg(x), marg(y))
                assert v <= (k * (k - 1) // 2 if name == "sorted" else vmax)
                worst = max(worst, v / (k * (k - 1) // 2 if name == "sorted" else vmax))
    print(f"E4: 44000 random interior points, k=2..12: max ratio F/vertex-max = {float(worst):.4f} (<=1)")

    print("E5: all cyclic orders, min over cycles of max F/(4a^2) (zigzag gives 2k-3):")
    for k in range(2, 10):
        best, arg = None, None
        for perm in permutations(range(1, k)):
            if k > 2 and perm[0] > perm[-1]: continue   # reversed cycle has M transposed: same max
            cyc = [0] + list(perm)
            m = max_via_M(bilinear_M(cyc, exact=False))  # integer arithmetic, still exact
            if best is None or m < best: best, arg = m, cyc
        if best is not None:
            print(f"  k={k}: min_cycle max F/(4a^2) = {best} (2k-3 = {2*k-3}) e.g. {arg}")

if __name__ == "__main__":
    main()
