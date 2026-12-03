# PREREG ADDENDUM (DRAFT, NOT FROZEN): held-out test of the same-scaffold excess

**Status: DRAFT, 2026-12-03. Not frozen, not committed.** It becomes binding only
when committed with the word FROZEN in this header, before any outcome file of
the held-out submissions is downloaded.

## 0. What has already been seen (so what cannot be confirmatory)

- On the frozen 175 × 500 matrix (SWE-bench/experiments @ `40f164d5`), the full
  preregistered analysis was run (RESULTS.md). That includes Δ_agent (secondary,
  bootstrap only), and the EXPLORATORY permutation tests of Δ_agent (DEVIATIONS.md,
  `explore_agent_perm.json`): Δ_agent = 0.0218 primary / 0.0177 sensitivity,
  p = 0.001 (floor) under both permutation schemes.
- That Δ_agent averages over **every** same-agent_org G3 pair in the old data,
  including the non-SWE-agent ones (OpenHands, Agentless, Google, UIUC). So
  **any re-test on the old 175, on any subset of them, is not confirmatory.**
  This includes an "OpenHands-only" or "non-SWE-agent-only" Δ computed on the
  old data: those pairs were inside the statistic we have already seen.
- Metadata counts done for this draft (no outcomes): per-scaffold submission
  and pair counts below. Resolve counts were already seen under the main prereg.

### Metadata facts behind this addendum (old data, no outcomes)

Scaffold = `tags.agent` in metadata.yaml (agent_org is the *submitter* label,
and is not the scaffold). Primary set (101 non-Multiple):

- The 692 "SWE-agent" same-agent_org G3 pairs break down as 532 mini-SWE-agent ×
  mini-SWE-agent, 153 SWE-agent × mini-SWE-agent and 7 SWE-agent × SWE-agent.
  So the signal is mainly the **mini-SWE-agent (bash-only) harness**, with 36
  primary submissions. These runs are largely produced by one submitter in
  batches, so scaffold, submitter, harness version and run date are confounded.
- Non-SWE-agent-family scaffolds with ≥2 primary submissions: OpenHands 8,
  Tools 5, EPAM 4, Agentless-1.5 2, SWE-Fixer 2, Skywork-SWE-32B 2,
  Undisclosed 2, EntroPO+R2E 2, Sonar Foundation Agent 2. Most of them are
  single-vendor. Same-scaffold **cross-vendor** (G3) pairs outside the SWE-agent
  family: OpenHands 24 and Agentless-1.5 1. That is all.
- Same model_key under ≥2 scaffolds: 15 model_keys in primary, 170 same-model
  different-scaffold pairs (sensitivity 17 / 192; all 153 non-Multiple: 19 / 458).

## 1. Hypotheses (one-sided, direction fixed by the exploratory result)

- **H_A (scaffold excess outside SWE-agent).** Among G3 pairs (different
  model_org) whose two members are both non-SWE-agent-family:
  Δ_scaf = mean Q3(same scaffold_key) − mean Q3(different scaffold_key) > 0.
- **H_B (scaffold excess with the model held fixed).** Among G1 pairs (same
  model_key): Δ_scaf|model = mean Q3(same scaffold_key) − mean Q3(different
  scaffold_key) > 0. This is the cleanest contrast because vendor and model are
  held fixed. But it needs same-model **same-scaffold** pairs, for example reruns
  or reasoning-effort variants, which are rare.
- H_A and H_B are tested separately. Each one is reported whether or not the
  other one is feasible. Holm correction is applied across the two if both are
  tested.

## 2. Held-out data

- **Eligible:** submission directories under `evaluation/verified/` that are on
  the default branch of SWE-bench/experiments at the snapshot commit S, and are
  **not** present at `40f164d5`. "Merged" means merged by the maintainers. Open
  PRs are excluded: they are unvetted and not part of the curated leaderboard.
- **Snapshot S:** [TO FIX BEFORE FREEZE] the first default-branch commit on or
  after a calendar date chosen now (proposal: 2027-03-01), or later only by
  re-running §6's feasibility check on metadata alone. S is recorded by SHA.
- **Status at drafting (2026-12-03):** `main` HEAD **is** `40f164d5`
  (`compare` = identical; the GitHub API shows no commits touching
  `evaluation/verified` since 2026-09-03). **Zero new merged submissions.**
  There are 7 open PRs created after the cutoff that add a verified dir
  (#494, 498, 505, 507, 513, 515, 519). Each one is a distinct singleton
  scaffold, and most have self-named or undisclosed models. They are excluded
  anyway.
- Only metadata.yaml/yml of eligible dirs may be read before freeze. Per-instance
  outcome files (results/results.json, per_instance_details.json) are downloaded
  only after this document is committed as FROZEN.

## 3. Frozen labels and panel-selection rule

- Labels: `labels.py` exactly as frozen (model_org, model_key, Multiple
  exclusion). New aliases needed for new submissions are added **from metadata
  only, before outcomes are downloaded**, and committed with the freeze.
- **scaffold_key** = `tags.agent`, stripped and lowercased, with a trailing
  version token removed (regex `[\s_-]*v?\d+(\.\d+)*$`) and whitespace/hyphens
  collapsed. Plus an explicit alias table, fixed at freeze from metadata only.
  For the old data this merges, for example, Prometheus-v1.2/-v1.2.1,
  Lingxi-v1.5/Lingxi v1.5, AutoCodeRover-v2.0/-v2.1 and Agentless-1.5→agentless.
  Agentless Lite/Mini stay distinct. "Undisclosed" or an empty agent → missing,
  and such submissions are excluded from both contrasts.
- **SWE-agent family** (excluded from H_A, kept in the IRT fit): any scaffold_key
  containing `swe-agent` (SWE-agent, mini-SWE-agent, live-SWE-agent,
  CodeSweep - SWE-agent).
- **Population:** same as the main primary set: model_org present AND resolve
  ≥ 150/500 AND per-instance results present. Multiple-model submissions stay in
  the fit and are excluded from pairs.
- **Which pairs count as held-out:** [DECISION FOR REVIEW. Pick one before freeze.]
  - (i) **new × new only.** Cleanest, because no member's residuals were seen.
    Few pairs.
  - (ii) **≥1 new member** (new × new and new × old). Each such pair's Q3 was
    never computed, but the old member's residual vector was seen in aggregate.
    More pairs.
  - Proposal: (ii) primary, (i) reported as a sensitivity. Old × old pairs are
    never used for inference.

## 4. Model and statistic (identical to PREREG §5–§6)

- Rasch JML, ridge λ = 0.05, L-BFGS-B, gtol 1e-8, maxiter 10000. The fit is on
  the **combined** matrix (old 175 + eligible new) under the population rule.
  Items degenerate in the fitted set are dropped. Item difficulties may draw on
  old data. That does not leak Δ, because Δ is a between-pair contrast of
  residual correlations.
- z_si and Q3_st exactly as PREREG §6. Means are unweighted over pairs.
- 2PL: not run (degenerate in the main study, DEVIATIONS (c)).

## 5. Nulls (the same two as the main prereg and the exploratory test)

- **Parametric bootstrap, B = 200**: y* ~ Bernoulli(P̂) on the fitted design,
  refit identically, recompute Δ. Seed [fix at freeze, e.g. 20270301].
- **(A) submission-label permutation, 1,000 perms**: permute scaffold_key across
  the eligible submissions in the contrast. Missing stays out.
- **(B) model_key-cluster block permutation, 1,000 perms**: each model_key
  cluster's tuple of scaffold_keys moves as a block to another cluster of equal
  size, and unique-size clusters stay put, as in DEVIATIONS (B). For H_B, (B)
  is degenerate (model is held fixed), so H_B uses (A) restricted to permuting
  scaffold_key **within** model_key clusters.
- p-values are one-sided: p = (1 + #{T_perm ≥ T_obs})/(N + 1).

## 6. Feasibility gate (checked on metadata only, before outcomes are fetched)

A hypothesis is **tested** only if, among the held-out pairs (§3 choice):

- H_A: ≥ 30 same-scaffold G3 pairs, spread over ≥ 3 distinct non-SWE-agent
  scaffold_keys that each contribute ≥ 1 such pair, with no single scaffold_key
  contributing > 60% of them; and ≥ 100 different-scaffold G3 pairs.
- H_B: ≥ 10 same-model same-scaffold pairs from ≥ 3 distinct model_keys, and
  ≥ 30 same-model different-scaffold pairs.
- Both: the permutation scheme must admit ≥ 1,000 distinct relabellings, so the
  p floor is ≤ 0.001.

Rationale for 30: the exploratory null SD was about 0.003 with about 700 same
pairs. With 30 pairs and the same per-pair variance, the SD scales to about
0.003·√(700/30) ≈ 0.015. That gives roughly 50% power against an effect of
0.022 at α = 0.05 one-sided. This is a floor for "testable", not a promise of
power. [Reviewer: raise it if a cleaner power target is wanted.]

**Too few to test.** If a gate fails, RESULTS states "H_x: too few held-out
pairs to test (n_same = …, scaffolds = …)" and **stops**. That hypothesis is not
tested, the old data is not used as a substitute, and the threshold is not
lowered. The gate may be re-checked at a later snapshot S′ fixed in advance
(metadata only).

## 7. Decision rule

- **Supported**: Δ > 0 with one-sided p < 0.05 under **both** the bootstrap and
  the stricter of the two permutations (Holm across H_A/H_B).
- **Not supported**: either null gives p ≥ 0.05. Report as "no held-out evidence
  for a scaffold excess outside SWE-agent". This does not say there is none.
- **Mixed** (bootstrap passes, permutation fails): reported as not supported.
  The cluster-robust null governs. This removes the ambiguity in main PREREG §9.
- In all cases: observational. Scaffold is confounded with submitter, time and
  harness version. No causal claim. Solver co-failure, not judge co-failure.
  Never chain to judge n_eff/Kish figures.

## 8. Current verdict (2026-12-03)

Held-out test is **not feasible now**. There are 0 new merged submissions, so
0 held-out pairs for H_A and H_B. Do not freeze until an S exists that passes §6
on metadata.
