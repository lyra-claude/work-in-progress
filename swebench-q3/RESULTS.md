# RESULTS — Residual co-failure on SWE-bench Verified after IRT conditioning

Source: `results.json` (B = 200 parametric bootstrap, 1,000 permutations per test). Preregistration: `PREREG.md`; departures: `DEVIATIONS.md`. All numbers below are copied from `results.json`.

## Summary

- Systems that share the same base model (different scaffold or submission) have residual correlation about 0.123 higher than cross-vendor pairs, after conditioning on a Rasch difficulty and ability model (primary arm: Δ_model = 0.1234, bootstrap z = 40). This holds in every arm and every null; it is smaller in the degenerate 2PL arm (0.068).
- Same-org, different-model pairs show a much smaller excess: Δ_vendor = 0.0062 in the primary arm (about 20 times smaller than Δ_model), 0.0108 in sensitivity Rasch, 0.0129 in 2PL.
- Δ_vendor is distinguishable from the parametric bootstrap null and the submission-level permutation in every arm. It is not distinguishable from the cluster permutation (org permuted over model_key clusters) in the Rasch arms (p = 0.53 primary, 0.15 sensitivity). The 2PL arm gives p = 0.002 there but its fit is degenerate.
- Zero cell (primary Rasch, 11-org panel): 47 items are missed by all 11. The marginal-independence null expects 0.0006. The IRT-implied count is 52.6 (95% predictive interval [45, 57]).
- Observational, solver co-failure (not judge co-failure); only differential residual dependence is identified.

Note: the bootstrap p-value has a floor of 1/201 = 0.00498 (no replicate as extreme), and the permutation p-value a floor of 1/1001 = 0.001 (permutation p = 0.000999 means none as extreme).

## Primary arm: Rasch (123 submissions, 101 in pairs, 466 fitted items)

Pairs: G1 = 182, G2 = 939, G3 = 3929. Fit converged; 200/200 bootstrap refits converged.

| contrast | observed | null mean | null SD | z | p (bootstrap) |
|---|---|---|---|---|---|
| Δ_model (G1 − G3) | 0.1234 | -0.00074 | 0.00308 | 40.3 | 0.0050 |
| Δ_vendor (G2 − G3) | 0.00623 | 0.00039 | 0.00162 | 3.61 | 0.0050 |
| Δ_agent (same − diff agent_org, within G3) | 0.0218 | 0.000005 | 0.00163 | 13.4 | 0.0050 |

Permutation tests of Δ_vendor (matrix fixed, no refit): P-sub (org permuted across the 101 submissions) null mean -0.00008, SD 0.00253, p = 0.0150. P-clu (org permuted across 50 model_key clusters) null mean 0.00019, SD 0.00921, p = 0.526.

## Sensitivity arm: Rasch (144 submissions, 122 in pairs, 473 fitted items)

Pairs: G1 = 205, G2 = 1352, G3 = 5824. 200/200 refits converged.

| contrast | observed | null mean | null SD | z | p (bootstrap) |
|---|---|---|---|---|---|
| Δ_model | 0.1282 | -0.00144 | 0.00313 | 41.4 | 0.0050 |
| Δ_vendor | 0.01075 | 0.00018 | 0.00123 | 8.58 | 0.0050 |
| Δ_agent | 0.0177 | 0.00040 | 0.00142 | 12.2 | 0.0050 |

P-sub: null mean 0.000002, SD 0.00207, p = 0.0010. P-clu (64 clusters): null mean 0.00033, SD 0.00745, p = 0.147.

## Sensitivity arm: 2PL (primary population; degenerate fit)

199/200 refits converged; 122 saturated cells; discrimination a ranges 0.105 to 801.8 (median 4.3). Treat as fragile (DEVIATIONS.md).

| contrast | observed | null mean | null SD | z | p (bootstrap) |
|---|---|---|---|---|---|
| Δ_model | 0.0684 | -0.00649 | 0.00314 | 23.8 | 0.0050 |
| Δ_vendor | 0.01287 | 0.00107 | 0.00140 | 8.39 | 0.0050 |
| Δ_agent | 0.0147 | -0.00042 | 0.00167 | 9.04 | 0.0050 |

P-sub: null mean 0.00002, SD 0.00179, p = 0.0010. P-clu (50 clusters): null mean 0.00007, SD 0.00388, p = 0.0020.

## Zero cell (primary Rasch only, as preregistered)

Panel: the highest-resolve non-Multiple submission from each of the 11 orgs (resolve counts 206 to 396).

| quantity | value |
|---|---|
| Observed, items missed by all 11 | 47 (20 among the 466 fitted items) |
| N1, marginal-independence null | 0.00057 |
| N2, IRT-implied | 52.6 (25.6 among fitted items) |
| N2 95% predictive interval | [45, 57] (mean 51.9) |
| N2 95% interval over bootstrap refits | [50.4, 55.5] |
| P(predicted ≥ observed) / P(predicted ≤ observed) | 0.935 / 0.104 |

The observed 47 sits at the low end of, but inside, the IRT-implied range. 27 of the 47 are the none-solved items, which contribute exactly 1 each under the JML limit.

## Interpretation

- **Same base model.** Δ_model ≈ 0.123 is large and robust in every arm and every null (bootstrap z about 40 in both Rasch arms; permutation-free, since the null is a model refit). In the degenerate 2PL arm it is smaller (0.068, z = 24) but still far outside the null.
- **Same vendor.** Δ_vendor ≈ 0.006 is about 20 times smaller than Δ_model. There is a small residual same-org excess beyond the IRT model (bootstrap p≈.005), but in the Rasch arms it does not survive permuting org labels across model clusters (p≈.53/.15), so we cannot attribute it to the vendor rather than to which models happen to share an org.
  - The prereg (§9) names the bootstrap p as the reporting rule but does not say which test governs when nulls disagree. We report both and do not pick one after seeing the results. The cluster permutation is the more conservative test because model_key clusters are dominated by a few families (Anthropic 60 of 123 submissions; Claude 3.5 Sonnet gives 91 of 182 G1 pairs).
  - The 2PL arm disagrees (cluster permutation p = 0.002). That disagreement is not decisive because the 2PL fit is degenerate (a from 0.105 to 801.8, 122 saturated cells, 1 of 200 refits not converged), and the cluster-permutation null SD there (0.0039) is less than half that of the Rasch arms (0.0092 and 0.0075). We do not hide it: it is the one arm where the vendor excess survives the stricter test, and we regard it as fragile rather than as refuting the Rasch result.
- **Same agent org.** Δ_agent ≈ 0.02 (z about 13 in the primary arm) is larger than Δ_vendor in the primary arm. It was a secondary contrast and was not tested with a permutation null; scaffold or submitter is confounded with time and era.
- **Zero cell.** In the 11-org panel, 47 items are missed by all, against 0.0006 expected under marginal independence. The IRT-implied count is 52.6, 95% predictive interval [45, 57]. The orders-of-magnitude gap to the marginal null is explained entirely by item difficulty. Nothing extra is needed to account for the 47.

## What this does NOT show

- **No causal claim.** Vendor is confounded with time, scaffold era, training data vintage and submitter (PREREG §0).
- **Only differential residual dependence is identified (PREREG §0).** A blind spot shared by all systems is absorbed into item difficulty and cannot be seen here. A small Δ_vendor does not mean there are no shared blind spots. The zero-cell agreement with the IRT-implied count says that shared difficulty accounts for the all-miss items, not that they are independent.
- **Not judge co-failure.** Units are SWE-bench submissions scored by hidden tests. These numbers must not be chained to, or placed on the same scale as, judge n_eff or Kish figures (e.g. Kohli's 2.18).
- The vendor attribution is not established in the Rasch arms (cluster p = 0.53 and 0.15), and the 2PL arm is too degenerate to settle it.
- JML Rasch with a ridge, not marginal ML; the bootstrap refits the same procedure, so JML bias is handled in the null, but model misspecification beyond Rasch/2PL is not examined.

## Exploratory (not preregistered): permutation tests for Δ_agent

Conceived on 2026-12-03 after seeing the results above; not part of the preregistered analysis. Details and the exact permutation schemes are in DEVIATIONS.md; code `explore_agent_perm.py`, numbers `explore_agent_perm.json`. Rasch arms only, 1000 permutations each, Q3 fixed. Observed Δ_agent reproduces results.json exactly.

| arm | Δ_agent | (A) submission-label perm: null mean / SD, p | (B) model_key-cluster block perm: null mean / SD, p |
|---|---|---|---|
| primary Rasch | 0.0218 | 0.00001 / 0.00282, p = 0.001 | 0.00250 / 0.00304, p = 0.001 |
| sensitivity Rasch | 0.0177 | -0.00008 / 0.00243, p = 0.001 | 0.00188 / 0.00239, p = 0.001 |

p = 0.001 is the floor (1/1001): no permutation reached the observed value in either scheme. The observed Δ_agent is about 7 SDs (A) and 6.4 SDs (B) above the null mean in the primary arm.

**Concentration.** There are 26 distinct non-missing agent_org values (17 of 101 primary submissions have none; 23 of 122 in sensitivity). Primary: 711 same-agent G3 pairs against 2104 different-agent pairs. 692 of the 711 (97.3%) carry the label "SWE-agent", 12 "OpenHands", 5 "Agentless", 1 each "Google" and "UIUC"; the top 3 labels hold 99.7%. Sensitivity: 1139 same, 2841 different, "SWE-agent" 1116 (98.0%), top 3 99.5%. So Δ_agent is effectively "pairs of SWE-agent submissions from different model vendors versus all other cross-vendor pairs"; it says almost nothing about agent scaffolds in general. The "SWE-agent" label covers 41 of the 101 primary submissions and may bundle heterogeneous submitters and eras, so the test cannot separate a shared scaffold from shared time period or submitter.

**Which harness (metadata only, added 2026-12-03).** agent_org is the submitter field, not the scaffold; the scaffold is metadata.yaml `tags.agent`. Splitting the 692 "SWE-agent" same-agent_org pairs by `tags.agent`: 532 are mini-SWE-agent × mini-SWE-agent (bash-only), 153 SWE-agent × mini-SWE-agent, 7 SWE-agent × SWE-agent. So Δ_agent is mostly a mini-SWE-agent signature: one bash-only harness, run by one submitter, in batches. That does not separate harness from submitter or evaluation batch. Outside the SWE-agent family there are only 25 same-scaffold cross-vendor pairs (OpenHands 24, Agentless 1), all already inside the computed Δ_agent. No new evaluation/verified submissions have been merged upstream since the frozen commit 40f164d5 (checked 2026-12-03), so a held-out test is not currently possible; see PREREG-agent-holdout.md (DRAFT).

**What the test does and does not show.** Under both schemes the same-agent excess is not explained by random relabelling, nor by block relabelling that preserves model_key cluster structure. Because the signal is carried by one label, scheme (B) with unique-size clusters fixed and few other labels to move is a weak check on cluster dependence; the null mean under (B) is shifted slightly positive (0.0025), which shows some clustering effect, but it is small relative to the observed 0.0218. Confounding with time, era, and submitter remains. This is a post hoc analysis and its p-values should not be read at the same evidential level as the preregistered ones.
