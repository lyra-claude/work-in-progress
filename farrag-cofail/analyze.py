"""Preregistered per-item co-failure analysis (PREREG.md, commit 035c2e8). Stdlib only.

Usage: python3 -I analyze.py DATA_DIR > RESULTS.md
DATA_DIR holds items.jsonl, evidence_audit.jsonl, runs/, runs_exec2/.
"""
import json
import math
import re
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

CONFIRM = ["gpt-6-luna", "deepseek-v4.1-flash", "qwen3.8-flash", "mimo-v2.6-flash", "glm-5.3-flash", "claude-haiku-5-5"]
EXTEND = ["claude-opus-5-5", "qwen3.7-plus"]
FILES = {
    "gpt-6-luna": "opencode-go__gpt-6-luna.jsonl",
    "deepseek-v4.1-flash": "opencode-go__deepseek-v4.1-flash.jsonl",
    "qwen3.8-flash": "opencode-go__qwen3.8-flash.jsonl",
    "mimo-v2.6-flash": "opencode-go__mimo-v2.6-flash.jsonl",
    "glm-5.3-flash": "opencode-go__glm-5.3-flash.jsonl",
    "claude-haiku-5-5": "anthropic__claude-haiku-5-5.jsonl",
    "claude-opus-5-5": "anthropic__claude-opus-5-5.jsonl",
    "qwen3.7-plus": "opencode-go__qwen3.7-plus.jsonl",
}
CONDITIONS = ["direct", "direct_explain", "full", "full_exec"]
SEED, B = 20261202, 2000


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_verdicts(d):
    """verdict[(reviewer, item_id, condition)] = verdict_strict, first ok row in file order (paper's rule)."""
    redo = {r["item_id"] for r in jl(d / "evidence_audit.jsonl") if not r["delivered_ok"]}
    out = {}
    for rv, fn in FILES.items():
        for r in jl(d / "runs" / fn):
            if not r.get("ok"):
                continue
            if r["condition"] == "full_exec" and r["item_id"] in redo:
                continue
            out.setdefault((rv, r["item_id"], r["condition"]), r["verdict_strict"])
        for r in jl(d / "runs_exec2" / fn):
            if r.get("ok") and r["condition"] == "full_exec" and r["item_id"] in redo:
                out.setdefault((rv, r["item_id"], r["condition"]), r["verdict_strict"])
    return out


def phi(x, y):
    n = len(x)
    if n == 0:
        return None
    mx, my = sum(x) / n, sum(y) / n
    vx, vy = mx * (1 - mx), my * (1 - my)
    if vx == 0 or vy == 0:
        return None
    cov = sum(a * b for a, b in zip(x, y)) / n - mx * my
    return cov / math.sqrt(vx * vy)


def kish(k, f):
    return None if f is None else k / (1 + (k - 1) * f)


def mean_phi(F, idx, k):
    """F: list of per-item failure tuples; idx: item indices. Returns (phibar, n_defined, n_pairs, per-pair dict)."""
    cols = [[F[i][r] for i in idx] for r in range(k)]
    pp = {}
    for a, b in combinations(range(k), 2):
        pp[(a, b)] = phi(cols[a], cols[b])
    d = [v for v in pp.values() if v is not None]
    return (sum(d) / len(d) if d else None), len(d), len(pp), pp


def null_count(F, idx, k):
    n = len(idx)
    if n == 0:
        return 0.0
    prod = 1.0
    for r in range(k):
        prod *= sum(F[i][r] for i in idx) / n
    return n * prod


def stats(F, strata, k):
    """F: per-item failure tuples; strata: list of stratum lists of item indices (benchmark)."""
    allidx = list(range(len(F)))
    pb, nd, npairs, pp = mean_phi(F, allidx, k)
    A = sum(1 for f in F if sum(f) == k)
    N1 = null_count(F, allidx, k)
    return dict(phibar=pb, n_defined=nd, n_pairs=npairs, pairs=pp, neff=kish(k, pb), A=A, N1=N1,
                p=[sum(f[r] for f in F) / len(F) for r in range(k)], n=len(F))


def stratified(F, strata, k):
    N2 = sum(null_count(F, idx, k) for idx in strata)
    num = den = 0.0
    per = []
    for idx in strata:
        pb, nd, _, _ = mean_phi(F, idx, k)
        per.append((len(idx), pb, nd))
        if pb is not None:
            num += len(idx) * pb
            den += len(idx)
    wphi = num / den if den else None
    return N2, wphi, kish(k, wphi), per


def ratio(a, b):
    return None if not b else a / b


def build(items, verdicts, panel, cond, label):
    """Return (rows, excluded_missing, unparsed_items). rows: list of (item, failure tuple, any_unparsed)."""
    rows, miss = [], 0
    for it in items:
        if it["label"] != label:
            continue
        vs = [verdicts.get((rv, it["item_id"], cond)) for rv in panel]
        if any(v is None for v in vs):
            miss += 1
            continue
        if label == 0:
            f = tuple(0 if v == "NO" else 1 for v in vs)       # miss: not NO
        else:
            f = tuple(0 if v == "YES" else 1 for v in vs)      # false alarm: not YES
        rows.append((it, f, any(v == "" for v in vs)))
    return rows, miss


def strata_by(rows, keyf, minn=10):
    """Group indices by keyf(item); groups < minn pooled into a per-benchmark residual."""
    g = defaultdict(list)
    for i, (it, _, _) in enumerate(rows):
        g[keyf(it)].append(i)
    out = defaultdict(list)
    for key, idx in g.items():
        if len(idx) >= minn:
            out[("own", key)] = idx
        else:
            for i in idx:
                out[("resid", rows[i][0]["benchmark"])].append(i)
    return list(out.values())


def fmt(x, d=3):
    if x is None:
        return "undef"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{d}f}"


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    pos = q * (len(xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def bootstrap(rows, k):
    clusters = defaultdict(list)
    for i, (it, _, _) in enumerate(rows):
        clusters[it["cluster"]].append(i)
    keys = sorted(clusters)
    rng = random.Random(SEED)
    acc = defaultdict(list)
    undef = Counter()
    for _ in range(B):
        sample = []
        for c in (rng.choice(keys) for _ in keys):
            sample.extend(rows[i] for i in clusters[c])
        F = [f for _, f, _ in sample]
        s = stats(F, None, k)
        st = strata_by(sample, lambda it: it["benchmark"], minn=0)
        N2, wphi, wneff, _ = stratified(F, st, k)
        for name, v in [("phibar", s["phibar"]), ("neff", s["neff"]), ("wphi", wphi), ("wneff", wneff),
                        ("A/N2", ratio(s["A"], N2)), ("A/N1", ratio(s["A"], s["N1"]))]:
            if v is None:
                undef[name] += 1
            else:
                acc[name].append(v)
    return {n: (pct(v, 0.025), pct(v, 0.975)) for n, v in acc.items()}, undef


def report(title, rows, panel, miss, boot=False, pairs=True, detail=True):
    k = len(panel)
    F = [f for _, f, _ in rows]
    n_unp = sum(1 for _, _, u in rows if u)
    print(f"\n### {title}\n")
    print(f"n = {len(rows)} items; dropped for an absent answer (incomplete panel) = {miss}; "
          f"items with ≥1 unparseable verdict (counted as failure) = {n_unp}\n")
    s = stats(F, None, k)
    bench = strata_by(rows, lambda it: it["benchmark"], minn=0)
    N2, wphi, wneff, per = stratified(F, bench, k)
    s1 = strata_by(rows, lambda it: it["cluster"])
    N2s1, wphi1, wneff1, _ = stratified(F, s1, k)
    s2 = strata_by(rows, lambda it: (it["benchmark"], it.get("bug_type")))
    N2s2, wphi2, wneff2, _ = stratified(F, s2, k)
    if detail:
        print("| reviewer | failures | rate p_i |\n|---|---|---|")
        for r, rv in enumerate(panel):
            print(f"| {rv} | {sum(f[r] for f in F)} | {s['p'][r]:.4f} |")
        print()
        bnames = sorted({it["benchmark"] for it, _, _ in rows})
        print("Per-benchmark rates:\n\n| reviewer | " + " | ".join(bnames) + " |\n|---|" + "---|" * len(bnames))
        for r, rv in enumerate(panel):
            cells = []
            for b in bnames:
                fb = [f[r] for it, f, _ in rows if it["benchmark"] == b]
                cells.append(f"{sum(fb)}/{len(fb)}")
            print(f"| {rv} | " + " | ".join(cells) + " |")
        print()
    if pairs:
        print("Pairwise φ:\n\n| pair | φ |\n|---|---|")
        for (a, b), v in s["pairs"].items():
            print(f"| {panel[a]} × {panel[b]} | {fmt(v)} |")
        print()
    dist = Counter(sum(f) for f in F)
    print("Reviewers failing per item: " + ", ".join(f"{j}:{dist.get(j, 0)}" for j in range(k + 1)) + "\n")
    print("| statistic | value |\n|---|---|")
    print(f"| φ̄ (raw; {s['n_defined']}/{s['n_pairs']} pairs defined) | {fmt(s['phibar'])} |")
    print(f"| n_eff (raw, k={k}) | {fmt(s['neff'])} |")
    print(f"| φ̄ within-benchmark (weighted) | {fmt(wphi)} |")
    print(f"| n_eff within-benchmark | {fmt(wneff)} |")
    print(f"| A_obs (all {k} fail) | {s['A']} |")
    print(f"| N1 marginal null | {s['N1']:.4g} |")
    print(f"| N2 benchmark-stratified null | {N2:.4g} |")
    print(f"| A_obs/N1 | {fmt(ratio(s['A'], s['N1']), 2)} |")
    print(f"| A_obs/N2 | {fmt(ratio(s['A'], N2), 2)} |")
    print(f"| S1 cluster strata ({len(s1)} strata): N2 / A/N2 / within φ̄ / n_eff | {N2s1:.4g} / "
          f"{fmt(ratio(s['A'], N2s1), 2)} / {fmt(wphi1)} / {fmt(wneff1)} |")
    print(f"| S2 benchmark×bug_type strata ({len(s2)} strata): N2 / A/N2 / within φ̄ / n_eff | {N2s2:.4g} / "
          f"{fmt(ratio(s['A'], N2s2), 2)} / {fmt(wphi2)} / {fmt(wneff2)} |")
    print()
    print("Per-benchmark stratum: " + "; ".join(
        f"{rows[idx[0]][0]['benchmark']} n={n} φ̄={fmt(pb)} ({nd} pairs)" for idx, (n, pb, nd) in zip(bench, per)) + "\n")
    if boot:
        ci, und = bootstrap(rows, k)
        print(f"Cluster bootstrap ({B} resamples over `cluster`, seed {SEED}), percentile 95% CI:\n")
        print("| statistic | 95% CI | undefined replicates |\n|---|---|---|")
        for nme in ["phibar", "neff", "wphi", "wneff", "A/N1", "A/N2"]:
            lo, hi = ci.get(nme, (None, None))
            print(f"| {nme} | [{fmt(lo)}, {fmt(hi)}] | {und.get(nme, 0)} |")
        print()
    if detail:
        multi = [(it["item_id"], it.get("bug_type"), [panel[r] for r in range(k) if f[r]])
                 for it, f, _ in rows if sum(f) >= max(3, k - 3)]
        if multi:
            print(f"Items failed by ≥{max(3, k - 3)} reviewers:\n")
            for iid, bt, who in sorted(multi, key=lambda x: -len(x[2])):
                print(f"- {iid} ({bt}): {len(who)} — {', '.join(who)}")
            print()
    return s


def main():
    d = Path(sys.argv[1])
    items = [it for it in jl(d / "items.jsonl") if it["audited"]]
    verdicts = load_verdicts(d)
    print("# RESULTS — preregistered co-failure analysis (PREREG.md @ 035c2e8)\n")
    print(f"Audited items: {len(items)} (buggy {sum(it['label'] == 0 for it in items)}, "
          f"correct {sum(it['label'] == 1 for it in items)}). Generated by `analyze.py`.")

    print("\n## PRIMARY — buggy programs, `direct`, 6 confirmatory reviewers (failure = miss)")
    rows, miss = build(items, verdicts, CONFIRM, "direct", 0)
    report("Primary", rows, CONFIRM, miss, boot=True)
    clean = [r for r in rows if not r[2]]
    report("Sensitivity: drop items with any unparseable verdict", clean, CONFIRM, miss, pairs=False, detail=False)

    print("\n## SECONDARY — correct programs, `direct`, 6 confirmatory (failure = false alarm)")
    rows, miss = build(items, verdicts, CONFIRM, "direct", 1)
    report("False alarms", rows, CONFIRM, miss, boot=True)
    clean = [r for r in rows if not r[2]]
    report("False alarms, unparseable dropped", clean, CONFIRM, miss, pairs=False, detail=False)

    print("\n## SECONDARY — other conditions, 6 confirmatory")
    for cond in CONDITIONS[1:]:
        for lab, nm in [(0, "buggy/miss"), (1, "correct/false alarm")]:
            rows, miss = build(items, verdicts, CONFIRM, cond, lab)
            report(f"{cond} — {nm}", rows, CONFIRM, miss, pairs=False)

    print("\n## SECONDARY — 8-reviewer panel (+claude-opus-5-5, +qwen3.7-plus)")
    panel8 = CONFIRM + EXTEND
    for cond in CONDITIONS:
        for lab, nm in [(0, "buggy/miss"), (1, "correct/false alarm")]:
            rows, miss = build(items, verdicts, panel8, cond, lab)
            report(f"8-panel {cond} — {nm}", rows, panel8, miss, pairs=(cond == "direct"), detail=(cond == "direct"))

    exploratory_adjudicated(d, items, verdicts)


def exploratory_adjudicated(d, items, verdicts):
    """POST-HOC, NOT PREREGISTERED (see DEVIATIONS.md). Drop audited items the paper's adjudication
    (audit/label_adjudication.yaml) marks program_defect / ambiguous / no_defect_label_wrong / oracle_wrong."""
    pat = re.compile(r'item_id: "([^"]+)", source: [A-Z0-9]+, finding: ([a-z_]+)')
    adj = dict(pat.findall((d / "label_adjudication.yaml").read_text(encoding="utf-8")))
    drop = {i for i, f in adj.items() if f in ("program_defect", "ambiguous", "no_defect_label_wrong", "oracle_wrong")}
    kept = [it for it in items if it["item_id"] not in drop]
    print("\n## EXPLORATORY (post-hoc, not preregistered) — adjudication-cleaned labels")
    print(f"\nDropped {len(items) - len(kept)} audited items flagged by the paper's label adjudication "
          f"(buggy {sum(it['label'] == 0 for it in items if it['item_id'] in drop)}, "
          f"correct {sum(it['label'] == 1 for it in items if it['item_id'] in drop)}).")
    for lab, nm in [(0, "buggy/miss"), (1, "correct/false alarm")]:
        rows, miss = build(kept, verdicts, CONFIRM, "direct", lab)
        report(f"adjudication-cleaned direct — {nm}", rows, CONFIRM, miss, boot=(lab == 1), pairs=False)


if __name__ == "__main__":
    main()
