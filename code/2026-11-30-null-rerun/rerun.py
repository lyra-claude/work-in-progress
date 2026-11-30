import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from dgp import null_dgp, alt_dgp
from eprocess import (BLOCK, LAMBDA_GRID, ville_reject, block_end_reject,
    theta_neighbour_pairs, pair_increments, pair_lambda, pair_wealth)
N = 2000
cond, seed, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
fn = null_dgp if cond == 'null' else (lambda n, r: alt_dgp(n, 0.05, r))
rng = np.random.default_rng(seed)
hits = {k: [0, 0] for k in ('clio', 'tight')}
for _ in range(R):
    d = fn(N, rng)
    pairs = theta_neighbour_pairs(d['theta'], BLOCK, L=0.5)
    S = pair_increments(d['W_i'], d['W_j'], pairs)
    for c in hits:
        M = np.mean([pair_wealth(S, pairs, pair_lambda(pairs, k, 'product', c), 'product', N) for k in LAMBDA_GRID], axis=0)
        hits[c][0] += block_end_reject(M); hits[c][1] += ville_reject(M)[0]
print(cond, seed, R, {c: (h[0]/R, h[1]/R) for c, h in hits.items()})
