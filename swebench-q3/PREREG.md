# PREREG — Residual co-failure on SWE-bench Verified after IRT conditioning

Written 2026-12-02, **before** any IRT fit, residual, correlation, or joint-failure
statistic was computed. Up to this commit only the following were examined:
metadata fields, the resolve-count distribution, submissions per model_org /
model_display / agent_org, counts of all-solved / none-solved items per set,
pair counts per group, and the panel membership (selected by resolve count only).

## 0. Estimand — what this can and cannot say

- **Solver co-failure, not judge co-failure.** Units are SWE-bench submissions
  (model + scaffold) resolving GitHub issues, scored by hidden tests. This is
  NOT an LLM-judge agreement study. Numbers here must never be placed on the
  same scale as, chained to, or presented as the same estimand as judge
  n_eff / φ̄ / Kish figures (e.g. Kohli 2.18).
- **Only DIFFERENTIAL residual dependence is identified.** A blind spot shared
  by ALL systems is absorbed into item difficulty b_i and is unidentifiable
  here. Q3 contrasts measure within-group minus cross-group residual
  dependence beyond a common difficulty + ability model. A null result does not
  mean "no shared blind spots"; it means "no vendor-specific excess beyond what
  every system shares".
- **Observational.** Vendor is confounded with time, scaffold era, training
  data vintage, and submitter. No causal claim.
- Prior art: Liu et al., arXiv 2609.17394 (resolution-audit) analyse the same
  data under a marginal null, with no residual analysis.

## 1. Data (frozen)

- Source: github.com/SWE-bench/experiments @ `40f164d5b8f1d249bf95a6df8b74b577fd8e519d`
  (2026-09-03), sparse checkout of `evaluation/verified/*/`
  `results/results.json`, `metadata.yaml`, plus `per_instance_details.json`
  and `metadata.yml`. Reason for the extra two patterns: 41 mini-SWE-agent
  (bash-only) submissions ship `per_instance_details.json` instead of
  `results/results.json`, and 7 submissions use `metadata.yml`.
- 182 submission dirs; 7 have no per-instance results and are excluded
  (listed in `data/build_log.txt`). Matrix: **175 × 500**.
- Instance IDs: 500 IDs from HF `princeton-nlp/SWE-bench_Verified` (split
  `test`) via `datasets-server.huggingface.co/rows`, 5 pages of 100;
  `num_rows_total = 500`, 500 unique. No submission resolves an ID outside the set.
- `y_si = 1` iff instance i is in the submission's `resolved` list (results.json)
  or `resolved: true` (per_instance_details.json).
- Builder: `build_matrix.py`. Outputs `data/matrix.npz` and `data/metadata.csv`.

## 2. Labels (frozen in `labels.py`)

- `model_org` = vendor of the base pretrained weights. Aliases merged:
  `mistral→Mistral`, `deepseek→DeepSeek`, `Z-AI→Z.ai`. Corrections where
  metadata contradicts the base model: 4 Lingma SWE-GPT runs (`OpenAI→Qwen`,
  all below 150 so sensitivity only) and DeepSWE TTS(Bo16) (`OpenAI→Qwen`,
  Qwen3-32B finetune; in the primary set).
- `model_key` = model_display with formatting variants merged (see
  `labels.DISPLAY_ALIAS`). Two overrides: the June-2024 SWE-agent run is its
  own key `Claude 3.5 Sonnet (2024-06-20)` (its tags.model is a metadata
  error), and Skywork-SWE-32B/its TTS twin share key `Skywork-SWE-32B`.
  Fine-tunes keep their own key unless their display already names the base.
  GPT-4o versions (05-13 / 08-06) share one key, as do Kimi K2 0711/0905, and
  the three `GPT 5.2` runs (same scaffold, different reasoning effort).
- **`model_display == "Multiple"` submissions** (22 in primary, 22 in
  sensitivity) mix vendors, so their model_org is not a well-defined vendor.
  They are **kept in the IRT fit** (they are part of the population) but
  **excluded from all pair groups, contrasts, permutations, and the panel**.
- `agent_org` as given; empty = missing (excluded from the agent contrast only).
- `checked` is recorded but not used.

## 3. Populations

| set | rule | N submissions | non-Multiple (in pairs) |
|---|---|---|---|
| **Primary** | model_org present AND resolve ≥ 150/500 | **123** | **101** |
| Sensitivity | model_org present | 144 | 122 |

Primary model_org counts: Anthropic 60, OpenAI 22, Qwen 11, Google DeepMind 7,
Moonshot AI 6, Z.ai 5, Mistral 4, DeepSeek 3, Meta 2, Minimax 2, ByteDance 1.
Sensitivity includes one 0/500 submission (`20260226_mini-v2.0.0_gemini-3-pro-high`,
evidently a broken run); it stays in, per the population rule.

## 4. Items

- Primary: 7 instances solved by all 123, 27 solved by none → **466 fitted items**.
- Sensitivity: 0 all-solved, 27 none-solved → 473 fitted items.
- Degeneracy is determined within whichever set is being fitted.

## 5. Model

- **Primary: Rasch (1PL)**, P_si = σ(θ_s − b_i), systems = persons, instances =
  items. **Joint maximum likelihood with ridge penalty λ = 0.05**:
  minimize −loglik + (λ/2)(Σθ_s² + Σb_i²). Optimizer: scipy L-BFGS-B with
  analytic gradient, gtol 1e-8, maxiter 10000. No marginal-ML implementation
  is used (none vetted in this environment); the JML bias in Q3 is handled by
  the parametric bootstrap, which refits with the identical procedure.
- **Sensitivity: 2PL**, P_si = σ(a_i(θ_s − b_i)), a_i = exp(α_i), same JML,
  ridge λ = 0.05 on θ, b and α. Observed contrasts plus its own parametric
  bootstrap (B = 200).

## 6. Statistic

- z_si = (y_si − P̂_si)/sqrt(P̂_si(1 − P̂_si)) over fitted items.
- Q3_st = Pearson correlation of z_s· and z_t· across fitted items.
- Pairs among non-Multiple submissions; each unordered pair in exactly one group:
  - **G1**: same model_key (same base model, different submission/scaffold)
  - **G2**: same model_org, different model_key
  - **G3**: different model_org
  - Primary pair counts: **G1 = 182, G2 = 939, G3 = 3929**
    (sensitivity: 205 / 1352 / 5824).
  - Agent contrast, G3 pairs with both agent_org present: **same agent_org
    711, different 2104** (sensitivity 1139 / 2841).
- **Primary contrasts:** Δ_vendor = mean Q3(G2) − mean Q3(G3);
  Δ_model = mean Q3(G1) − mean Q3(G3).
- Secondary: Δ_agent = mean Q3(G3, same agent_org) − mean Q3(G3, diff agent_org).
- Means are unweighted over pairs. Note: Anthropic contributes 60/123 primary
  submissions and Claude 3.5 Sonnet alone gives 91 of the 182 G1 pairs, so pair
  means are dominated by a few clusters (hence the cluster permutation below).

## 7. Null and inference

- **Parametric bootstrap, B = 200, seed 20261202**
  (`np.random.default_rng(20261202)`). For each replicate: draw
  y* ~ Bernoulli(P̂) on the 123 × 466 fitted design; drop items degenerate in
  y*; refit with the identical procedure; recompute z, Q3, all group means
  and contrasts. Report per-group null mean and SD, and for each contrast
  z = (obs − null mean)/null SD and two-sided
  p = (1 + #{|T* − mean T*| ≥ |T_obs − mean T*|})/(B + 1).
- **Permutation (matrix and Q3 fixed, no refit), 1,000 permutations**, same
  rng stream continued after the bootstrap:
  - P-sub (as briefed): permute model_org labels across the 101 non-Multiple
    submissions; G1 stays defined by model_key; non-G1 pairs are split into
    G2/G3 by permuted org. Recompute Δ_vendor.
  - P-clu (cluster-robust): permute model_org labels across model_key
    clusters (all submissions of one model move together). Recompute Δ_vendor.
  - Two-sided p = (1 + #{|T_perm − mean T_perm| ≥ |T_obs − mean T_perm|})/(1001).
- Sensitivity population and 2PL each use the same pipeline, with seeds
  20261202 + 1 (sensitivity Rasch) and 20261202 + 2 (primary 2PL).

## 8. Zero cell

- **Panel**: the single highest-resolve non-Multiple submission from each
  model_org in the primary set (ties → lexicographically later submission
  dir). 11 members: Anthropic `20251215_livesweagent_claude-opus-4-5` (396;
  tied with sonar 396), ByteDance `20250928_trae_doubao_seed_code` (394),
  DeepSeek `20260217_mini-v2.0.0_deepseek-3-2-high` (350), Google DeepMind
  `20251120_livesweagent_gemini-3-pro-preview` (387), Meta
  `20250226_swerl_llama3_70b` (206), Minimax `20260217_mini-v2.0.0_minimax-2-5-high`
  (379), Mistral `20251209_mini-v1.17.2_devstral-small-2512` (282), Moonshot AI
  `20251014_Lingxi_kimi_k2` (356), OpenAI `20251015_Prometheus_v1.2.1_gpt5`
  (372), Qwen `20250805_openhands-Qwen3-Coder-480B-A35B-Instruct` (348),
  Z.ai `20260217_mini-v2.0.0_glm-5-high` (364).
- Observed: number of the 500 instances unresolved by all 11.
- **N1 (marginal null)** = 500 · Π_s (1 − p_s), p_s = resolve_s/500.
- **N2 (IRT-implied)** = Σ_i Π_s (1 − P̂_si) with P̂ from the primary Rasch fit.
  Degenerate items take their JML limits: the 27 none-solved items have
  b = +∞ ⇒ P̂ = 0 ⇒ contribute exactly 1 each; the 7 all-solved items have
  P̂ = 1 ⇒ contribute 0. Both the observed count and N2 are also reported
  restricted to the 466 fitted items.
- **Interval for N2**: parametric predictive interval — 200 draws of
  y* ~ Bernoulli(P̂) for the panel rows (continuing the seed stream), count
  all-fail items, report 2.5/97.5 percentiles; plus the bootstrap-refit
  variation of N2 (N2 recomputed from each of the B = 200 refits of §7,
  degenerate-in-replicate items at their limits) as 2.5/97.5 percentiles.

## 9. Reading rule

No direction is predicted. All numbers are reported. If Δ_vendor is not
distinguishable from the bootstrap null (two-sided p ≥ 0.05), RESULTS.md says
so plainly. Any departure from this document goes in DEVIATIONS.md with its reason.
