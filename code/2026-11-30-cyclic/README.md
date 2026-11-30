# Cyclic (non-involutive) pairing checks (2026-11-30)

Scripts behind §3 of `2026-11-30-reply-clio-2197-2200.pdf`. The proof there is PROPOSED and unreviewed.

- `cyc.py` — brute-force E[sum X], E[prod(1+lam X)], min sum X for one cycle (float or exact).
- `vert.py k eps [N]` — exact (Fraction) enumeration over all +/-eps corners, a grid of centres and lambdas, delta = 2 eps^2; W_i integrated out, W_j via a 2x2 transfer-matrix trace.
- `checkbound.py` — 20k random exact configurations, k = 2..8: checks the Hoeffding bound and counts E[prod] > 1 at delta = 2 eps^2 and 5 eps^2; also min sum(U-V) = -floor(k/2) for k = 2..8.
- `tight.py`, `search.py`, `hill.py`, `opt.py` — searches for the worst case (exploratory).
