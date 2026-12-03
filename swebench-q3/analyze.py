"""Implements PREREG.md (commit eb8eadf). Usage: python analyze.py   (B=200, NPERM=1000 fixed per prereg)

Writes results.json and prints a summary used to write RESULTS.md.
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from labels import agent_key, model_key, org

ROOT = Path(__file__).resolve().parent
SEED = 20261202
LAM = 0.05
# PREREG section 7: B = 200 bootstrap replicates, 1000 permutations. Fixed on purpose.
# Smoke runs must set SMOKE_B / SMOKE_NPERM explicitly (never use for results).
B = int(os.environ.get("SMOKE_B", 200))
NPERM = int(os.environ.get("SMOKE_NPERM", 1000))
OUT = "results.json" if (B, NPERM) == (200, 1000) else "results_smoke.json"


# ---------------------------------------------------------------- IRT (JML + ridge)
def _softplus(x):
    return np.logaddexp(0.0, x)


def fit_rasch(Y):
    S, I = Y.shape
    def f(x):
        th, b = x[:S], x[S:]
        eta = th[:, None] - b[None, :]
        nll = np.sum(_softplus(eta) - Y * eta) + 0.5 * LAM * (th @ th + b @ b)
        r = expit(eta) - Y  # d nll / d eta
        return nll, np.concatenate([r.sum(1) + LAM * th, -r.sum(0) + LAM * b])
    res = minimize(f, np.zeros(S + I), jac=True, method="L-BFGS-B",
                   options=dict(gtol=1e-8, maxiter=10000))
    th, b = res.x[:S], res.x[S:]
    return dict(P=expit(th[:, None] - b[None, :]), theta=th, b=b, ok=res.success, msg=res.message)


def fit_2pl(Y):
    S, I = Y.shape
    def f(x):
        th, b, al = x[:S], x[S:S + I], x[S + I:]
        a = np.exp(al)
        d = th[:, None] - b[None, :]
        eta = a[None, :] * d
        nll = np.sum(_softplus(eta) - Y * eta) + 0.5 * LAM * (th @ th + b @ b + al @ al)
        r = expit(eta) - Y
        g_th = (r * a[None, :]).sum(1) + LAM * th
        g_b = -(r * a[None, :]).sum(0) + LAM * b
        g_al = (r * eta).sum(0) + LAM * al
        return nll, np.concatenate([g_th, g_b, g_al])
    # start from the Rasch solution
    r0 = fit_rasch(Y)
    x0 = np.concatenate([r0["theta"], r0["b"], np.zeros(I)])
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(gtol=1e-8, maxiter=10000))
    th, b, al = res.x[:S], res.x[S:S + I], res.x[S + I:]
    P = expit(np.exp(al)[None, :] * (th[:, None] - b[None, :]))
    return dict(P=P, theta=th, b=b, a=np.exp(al), ok=res.success, msg=res.message)


FITTERS = {"rasch": fit_rasch, "2pl": fit_2pl}


P_EPS = 1e-12  # DEVIATION 2026-12-02: guard 2PL saturation (P exactly 0/1 -> 0/0 NaN); see DEVIATIONS.md


def q3_matrix(Y, P):
    P = np.clip(P, P_EPS, 1 - P_EPS)
    Z = (Y - P) / np.sqrt(P * (1 - P))
    Z = Z - Z.mean(1, keepdims=True)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    return Z @ Z.T


def nondegenerate(Y):
    c = Y.sum(0)
    return (c > 0) & (c < Y.shape[0])


# ---------------------------------------------------------------- groups
def pair_groups(orgs, keys, agents, inpairs):
    """Return dict name -> (i_idx, j_idx) over non-Multiple submissions."""
    idx = np.flatnonzero(inpairs)
    ii, jj = np.triu_indices(len(idx), 1)
    i, j = idx[ii], idx[jj]
    orgs, keys, agents = map(np.asarray, (orgs, keys, agents))
    g1 = keys[i] == keys[j]
    g2 = ~g1 & (orgs[i] == orgs[j])
    g3 = ~g1 & (orgs[i] != orgs[j])
    both_ag = (agents[i] != "") & (agents[j] != "")
    same_ag = g3 & both_ag & (agents[i] == agents[j])
    diff_ag = g3 & both_ag & (agents[i] != agents[j])
    return {k: (i[m], j[m]) for k, m in
            dict(G1=g1, G2=g2, G3=g3, G3_same_agent=same_ag, G3_diff_agent=diff_ag).items()}


def group_stats(Q, groups):
    m = {k: float(Q[a, b].mean()) for k, (a, b) in groups.items()}
    m["d_vendor"] = m["G2"] - m["G3"]
    m["d_model"] = m["G1"] - m["G3"]
    m["d_agent"] = m["G3_same_agent"] - m["G3_diff_agent"]
    return m


def two_sided_p(obs, null):
    null = np.asarray(null)
    c = null.mean()
    return float((1 + np.sum(np.abs(null - c) >= abs(obs - c))) / (len(null) + 1))


# ---------------------------------------------------------------- pipeline
def run(Yfull, orgs, keys, agents, inpairs, model, seed, label):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    fitfn = FITTERS[model]
    keep = nondegenerate(Yfull)
    Y = Yfull[:, keep].astype(float)
    fit = fitfn(Y)
    Q = q3_matrix(Y, fit["P"])
    groups = pair_groups(orgs, keys, agents, inpairs)
    obs = group_stats(Q, groups)
    out = dict(label=label, model=model, seed=seed, n_sub=int(Yfull.shape[0]),
               n_in_pairs=int(inpairs.sum()), n_all_solved=int((Yfull.sum(0) == Yfull.shape[0]).sum()),
               n_none_solved=int((Yfull.sum(0) == 0).sum()), n_items_fit=int(keep.sum()),
               n_pairs={k: int(len(v[0])) for k, v in groups.items()}, fit_ok=bool(fit["ok"]),
               fit_msg=str(fit["msg"]), n_P_saturated=int(((fit["P"] < P_EPS) | (fit["P"] > 1 - P_EPS)).sum()), observed=obs)
    # parametric bootstrap
    boot, boot_ok, boot_fits = [], 0, []
    for _ in range(B):
        Ys = (rng.random(fit["P"].shape) < fit["P"]).astype(float)
        k = nondegenerate(Ys)
        fb = fitfn(Ys[:, k])
        boot_ok += int(fb["ok"])
        boot.append(group_stats(q3_matrix(Ys[:, k], fb["P"]), groups))
        Pb = np.zeros_like(fit["P"])           # degenerate-in-replicate items at their limits
        Pb[:, k] = fb["P"]
        Pb[:, ~k] = Ys[:, ~k]
        boot_fits.append(Pb)
    keys_stat = list(obs)
    null = {k: np.array([b_[k] for b_ in boot]) for k in keys_stat}
    out["bootstrap"] = {k: dict(null_mean=float(null[k].mean()), null_sd=float(null[k].std(ddof=1)),
                                z=float((obs[k] - null[k].mean()) / null[k].std(ddof=1)),
                                p=two_sided_p(obs[k], null[k])) for k in keys_stat}
    out["bootstrap_refits_converged"] = boot_ok
    # permutations of org labels (Q fixed)
    idx = np.flatnonzero(inpairs)
    orgs_a, keys_a = np.asarray(orgs, dtype=object), np.asarray(keys, dtype=object)
    def dv(perm_orgs):
        g = pair_groups(perm_orgs, keys, agents, inpairs)
        return float(Q[g["G2"]].mean() - Q[g["G3"]].mean())
    psub = []
    for _ in range(NPERM):
        po = orgs_a.copy()
        po[idx] = rng.permutation(orgs_a[idx])
        psub.append(dv(po))
    clusters = sorted(set(keys_a[idx]))
    corg = {}
    for c in clusters:
        os_ = set(orgs_a[idx][keys_a[idx] == c])
        assert len(os_) == 1, (c, os_)
        corg[c] = os_.pop()
    pclu = []
    for _ in range(NPERM):
        perm = dict(zip(clusters, rng.permutation([corg[c] for c in clusters])))
        po = orgs_a.copy()
        po[idx] = [perm[k] for k in keys_a[idx]]
        pclu.append(dv(po))
    out["perm_sub"] = dict(null_mean=float(np.mean(psub)), null_sd=float(np.std(psub, ddof=1)),
                           p=two_sided_p(obs["d_vendor"], psub))
    out["perm_cluster"] = dict(n_clusters=len(clusters), null_mean=float(np.mean(pclu)),
                               null_sd=float(np.std(pclu, ddof=1)), p=two_sided_p(obs["d_vendor"], pclu))
    out["secs"] = round(time.time() - t0, 1)
    return out, dict(fit=fit, keep=keep, rng=rng, boot_fits=boot_fits, Q=Q, groups=groups)


def zero_cell(Yfull, keep, fit, panel, resolve, rng, boot_fits):
    S, N = Yfull.shape
    Pfull = np.zeros((S, N))
    Pfull[:, keep] = fit["P"]
    Pfull[:, ~keep] = Yfull[:, ~keep]   # JML limits: none-solved -> 0, all-solved -> 1
    Yp, Pp = Yfull[panel], Pfull[panel]
    allfail = (Yp == 0).all(0)
    n1 = float(N * np.prod(1 - resolve[panel] / N))
    n2_items = np.prod(1 - Pp, axis=0)
    sims = [int(((rng.random(Pp.shape) < Pp) == 0).all(0).sum()) for _ in range(B)]
    n2_refit = []
    for Pb in boot_fits:
        Pr = np.zeros((S, N))
        Pr[:, keep] = Pb
        Pr[:, ~keep] = Yfull[:, ~keep]
        n2_refit.append(float(np.prod(1 - Pr[panel], axis=0).sum()))
    return dict(observed=int(allfail.sum()), observed_fitted_items=int(allfail[keep].sum()),
                N1_marginal=n1, N2_irt=float(n2_items.sum()), N2_irt_fitted_items=float(n2_items[keep].sum()),
                N2_predictive_95=[float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))],
                N2_predictive_mean=float(np.mean(sims)),
                N2_refit_95=[float(np.percentile(n2_refit, 2.5)), float(np.percentile(n2_refit, 97.5))],
                p_predictive_ge_obs=float((1 + sum(s >= allfail.sum() for s in sims)) / (B + 1)),
                p_predictive_le_obs=float((1 + sum(s <= allfail.sum() for s in sims)) / (B + 1)))


def main():
    Z = np.load(ROOT / "data/matrix.npz")
    meta = list(csv.DictReader(open(ROOT / "data/metadata.csv")))
    assert list(Z["submissions"]) == [r["submission"] for r in meta]
    Y = Z["Y"].astype(int)
    subs = np.array([r["submission"] for r in meta])
    O = np.array([org(r["submission"], r["model_org"]) for r in meta], dtype=object)
    K = np.array([model_key(r["submission"], r["model_display"]) for r in meta], dtype=object)
    A = np.array([agent_key(r["agent_org"]) for r in meta], dtype=object)
    R = Y.sum(1)
    has_org = np.array([bool(r["model_org"].strip()) for r in meta])
    sets = {"primary": has_org & (R >= 150), "sensitivity": has_org}
    results = {}

    m = sets["primary"]
    res, aux = run(Y[m], O[m], K[m], A[m], K[m] != "Multiple", "rasch", SEED, "primary_rasch")
    # zero cell: highest-resolve non-Multiple per org; ties -> lexicographically later dir
    sub_p, R_p, O_p, K_p = subs[m], R[m], O[m], K[m]
    best = {}
    for i in np.flatnonzero(K_p != "Multiple"):
        j = best.get(O_p[i])
        if j is None or (R_p[i], sub_p[i]) > (R_p[j], sub_p[j]):
            best[O_p[i]] = i
    panel = np.array(sorted(best.values()))
    zc = zero_cell(Y[m], aux["keep"], aux["fit"], panel, R_p, aux["rng"], aux["boot_fits"])
    zc["panel"] = [dict(org=O_p[i], submission=sub_p[i], resolved=int(R_p[i])) for i in panel]
    res["zero_cell"] = zc
    th = aux["fit"]["theta"]
    res["theta_range"] = [float(th.min()), float(th.max())]
    results["primary_rasch"] = res
    print(json.dumps(res, indent=1, default=str)[:4000])

    m = sets["sensitivity"]
    results["sensitivity_rasch"], _ = run(Y[m], O[m], K[m], A[m], K[m] != "Multiple", "rasch", SEED + 1, "sensitivity_rasch")
    print("sens", json.dumps(results["sensitivity_rasch"]["observed"]))

    m = sets["primary"]
    results["primary_2pl"], aux2 = run(Y[m], O[m], K[m], A[m], K[m] != "Multiple", "2pl", SEED + 2, "primary_2pl")
    a = aux2["fit"]["a"]
    results["primary_2pl"]["a_quantiles"] = [float(x) for x in np.percentile(a, [0, 5, 50, 95, 100])]
    print("2pl", json.dumps(results["primary_2pl"]["observed"]))

    (ROOT / OUT).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
