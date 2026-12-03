"""EXPLORATORY (not preregistered): permutation nulls for Delta_agent. See DEVIATIONS.md 2026-12-03.
Reuses analyze.py functions; does not modify analyze.py / results.json. Matrix and Q3 fixed, no refit.
(A) permute agent_org labels across the 101 non-Multiple submissions (missing label '' is a label like any other).
(B) permute agent_org label *blocks* across model_key clusters: each cluster's tuple of agent labels moves
    as a whole to another cluster with the SAME number of submissions (clusters of a unique size stay put).
G3 (different model_org) and G1/G2 stay defined by the observed model_org/model_key.
"""
import csv, json
from collections import Counter, defaultdict
import numpy as np
import analyze as an
from analyze import ROOT, SEED, nondegenerate, fit_rasch, q3_matrix, pair_groups, two_sided_p
from labels import agent_key, model_key, org

NPERM = 1000
PERM_SEEDS = {"primary_rasch": SEED + 100, "sensitivity_rasch": SEED + 101}
REF = json.load(open(ROOT / "results.json"))

Zf = np.load(ROOT / "data/matrix.npz")
meta = list(csv.DictReader(open(ROOT / "data/metadata.csv")))
Y = Zf["Y"].astype(int)
O = np.array([org(r["submission"], r["model_org"]) for r in meta], dtype=object)
K = np.array([model_key(r["submission"], r["model_display"]) for r in meta], dtype=object)
A = np.array([agent_key(r["agent_org"]) for r in meta], dtype=object)
Rs = Y.sum(1)
has_org = np.array([bool(r["model_org"].strip()) for r in meta])
SETS = {"primary_rasch": has_org & (Rs >= 150), "sensitivity_rasch": has_org}


def dagent(Q, agents, orgs, keys, inpairs):
    g = pair_groups(orgs, keys, agents, inpairs)
    return float(Q[g["G3_same_agent"]].mean() - Q[g["G3_diff_agent"]].mean())


out = {"NPERM": NPERM, "note": "EXPLORATORY, conceived after seeing results; not preregistered"}
for label, m in SETS.items():
    Yf, o, k, a = Y[m], O[m], K[m], A[m]
    inp = k != "Multiple"
    keep = nondegenerate(Yf)
    Yk = Yf[:, keep].astype(float)
    fit = fit_rasch(Yk)
    Q = q3_matrix(Yk, fit["P"])
    obs = dagent(Q, a, o, k, inp)
    ref = REF[label]["observed"]["d_agent"]
    assert abs(obs - ref) <= 1e-4 * abs(ref), (label, obs, ref)   # >=4 sig figs
    g = pair_groups(o, k, a, inp)
    # concentration of same-agent G3 pairs
    ii, jj = g["G3_same_agent"]
    cnt = Counter(a[ii])
    n_same = len(ii)
    top3 = cnt.most_common(3)
    idx = np.flatnonzero(inp)
    # (A)
    rng = np.random.default_rng(PERM_SEEDS[label])
    pa = []
    for _ in range(NPERM):
        pa_ = a.copy()
        pa_[idx] = rng.permutation(a[idx])
        pa.append(dagent(Q, pa_, o, k, inp))
    # (B)
    clusters = sorted(set(k[idx]))
    members = {c: idx[k[idx] == c] for c in clusters}
    bysize = defaultdict(list)
    for c in clusters:
        bysize[len(members[c])].append(c)
    pb = []
    for _ in range(NPERM):
        pa_ = a.copy()
        for sz, cs in bysize.items():
            if len(cs) < 2:
                continue
            src = rng.permutation(len(cs))
            for c, s in zip(cs, src):
                pa_[members[c]] = a[members[cs[s]]]
        pb.append(dagent(Q, pa_, o, k, inp))
    out[label] = dict(
        perm_seed=PERM_SEEDS[label], observed_d_agent=obs, results_json_d_agent=ref,
        n_agent_org_values_nonmissing=len({x for x in a[inp] if x != ""}),
        n_submissions_missing_agent=int((a[inp] == "").sum()),
        n_G3_same_agent=n_same, n_G3_diff_agent=len(g["G3_diff_agent"][0]),
        same_agent_pairs_by_org=dict(cnt.most_common()),
        top3_same_agent=[(n, c, c / n_same) for n, c in top3],
        top3_share=sum(c for _, c in top3) / n_same,
        n_clusters=len(clusters), cluster_size_hist=dict(sorted(Counter(len(v) for v in members.values()).items())),
        n_clusters_movable=sum(len(cs) for cs in bysize.values() if len(cs) > 1),
        permA_submission=dict(null_mean=float(np.mean(pa)), null_sd=float(np.std(pa, ddof=1)),
                              p=two_sided_p(obs, pa), n_ge_obs_one_sided=int(np.sum(np.array(pa) >= obs))),
        permB_cluster_blocks=dict(null_mean=float(np.mean(pb)), null_sd=float(np.std(pb, ddof=1)),
                                  p=two_sided_p(obs, pb), n_ge_obs_one_sided=int(np.sum(np.array(pb) >= obs))),
    )
    print(label, json.dumps(out[label], indent=1))
(ROOT / "explore_agent_perm.json").write_text(json.dumps(out, indent=1))
