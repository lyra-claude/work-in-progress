"""Uniqueness check (Clio referee 2026-12-02): over ALL cyclic orders of 0..k-1,
the minimisers of max F (box of adjacent increments, units 4a^2) are exactly the
zig-zag cycle up to rotation and reversal.

M is built directly from definition (1) of zigzag-bound.tex (integer counts), and
max F/(4a^2) = max over x in {+-1}^{k-1} of sum_u |(M^T x)_u| (bilinear on a box).
Cycles are enumerated with item 0 fixed first (kills rotation); reversal is
identified by canonicalising.
"""
import sys
from itertools import permutations, product
import numpy as np

def zigzag(k):
    return [0] + list(range(2, k, 2)) + list(range(k - 1 if (k - 1) % 2 else k - 2, 0, -2))

def canon(c):
    """Canonical rep up to rotation and reversal, with 0 first."""
    k = len(c); i = c.index(0)
    r = c[i:] + c[:i]
    rev = [r[0]] + r[1:][::-1]
    return min(tuple(r), tuple(rev))

def M_of(c):
    k = len(c); n = k - 1
    M = np.zeros((n, n), dtype=np.int64)
    for s in range(k):
        a, b = c[s], c[(s + 1) % k]
        for u in range(n):
            br = int(a > u) - int(b > u)
            if br:
                for t in range(min(a, n)):  # 1[a > t]
                    M[t, u] += br
    return M

def main(K):
    for k in range(2, K + 1):
        X = np.array(list(product((-1, 1), repeat=k - 1)), dtype=np.int64)
        best, arg = None, set()
        for p in permutations(range(1, k)):
            c = [0] + list(p)
            m = int(np.abs(X @ M_of(c)).sum(axis=1).max())
            if best is None or m < best:
                best, arg = m, {canon(c)}
            elif m == best:
                arg.add(canon(c))
        zz = canon(zigzag(k))
        ok = best == 2 * k - 3 and arg == {zz}
        print(f"k={k:2d} min={best} (2k-3={2*k-3}) #minimisers mod rot/rev={len(arg)} "
              f"only zigzag={arg == {zz}} {'OK' if ok else 'FAIL'}", flush=True)
        assert ok

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 9)
