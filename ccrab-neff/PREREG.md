# PREREG (written before any statistic was computed)

Data inspected before this file (structure only): per-tool results_eval_<tool>/<instance>/result.json with
results[] = {comment_index, comment_text, test_passed}; summary.json; agent_resolution_combined/<instance>/result.json
with results[] = {comment_text, resolved, ...}. Result dirs hold MORE tests (~442-452/tool) than the 234 benchmark items,
so an item filter is required. Paper (arXiv 2603.23448v3): Table 5 overall pass rates Claude-Code 32.1, Codex 20.1,
Devin 24.8, PR-Agent 23.1 (=> 75, 47, 58, 54 of 234); union 97/234.

## (a) Items and matrix
Item = (instance_id, comment_text) where the agent_resolution record has resolved==True, restricted to instance_ids
present in any of the 4 tool eval dirs (this replicates the authors' filter_results_eval_by_resolved_comments.py).
Expected 234 items / 184 instances. Key by comment_text, not comment_index.
Tool cell: pass iff the tool's result.json for that instance has a results[] entry with the same comment_text and
test_passed is True. Missing instance file, missing entry, error, or test_passed not True => FAIL (failure=1), as the
authors' dummy-file convention does. Duplicate comment_text within an instance: abort and report.

## (b) Validity gate
Per-tool pass counts must equal 75/47/58/54 (+-1 item tolerance only for rounding of the printed %, i.e. the count
must round to the Table 5 percentage to 1 decimal) and union pass count must be exactly 97. Otherwise STOP, report
mismatch, do not analyse.

## (c) Estimands
- phi: Pearson on binary failure indicators, 6 pairs; phi_bar = mean of the 6.
- n_eff = k/(1+(k-1)*phi_bar), k=4.
- All-fail observed count vs marginal null 234*prod p_i (p_i = failure rate).
- Stratified null: strata = repository (repo field); repos with <5 items pooled into one "OTHER" stratum (primary).
  Expected = sum_s n_s * prod_i p_{i,s}. Sensitivity: unpooled repository strata (expected to be biased toward the
  observed value for singleton strata; reported only as sensitivity).
  Stratifier is NOT based on number of tools failing.
- Bootstrap: resample items with replacement, 2000 reps, numpy default_rng seed 20261201 (strata recomputed per
  replicate with pooling rule fixed from the full sample; replicates with undefined phi (zero-variance tool) are dropped
  and counted). Report 95% percentile CIs for phi_bar, n_eff, all-fail ratios (obs/null).
- Python version recorded in results.json.
Caveat to record in RESULTS.md: all tools' "pass" is mediated by the same revision agent (Claude Code, Sonnet-4.6),
a shared channel that may inflate co-failure. Not corrected.

# ADDENDUM (2026-12-01): sensitivity analyses, written BEFORE sensitivity.py was run
Script: scripts/sensitivity.py (reuses analyse.py's item construction and stats; no new data).
- S1. "Missing" = a tool has NO result.json for the instance (ev lacks (tool, instance_id)); entry-level misses within an existing file
  remain failures. Drop every instance where ANY of the 4 tools lacks the file, and all its items. Recompute fail rates, 6 phi, phi_bar,
  n_eff=4/(1+3 phi_bar), all-fail observed vs marginal null and vs repo-stratified null. Pooling rule unchanged (repos with <5 items
  pooled to OTHER), but counts are taken on the S1 subset; report number of strata. Item-level bootstrap CI (2000 reps, seed 20261201) also given.
  Validity gate (Table 5 counts) does not apply to the subset. If a tool has zero variance in the subset, report undefined.
- S2. Cluster bootstrap on full 234 and S1 subset: resample instances with replacement (2000 reps, rng default_rng(20261201), fresh per
  dataset), include all items of drawn instances (duplicates kept), pooling set fixed from the point-estimate sample, strata recomputed
  from the resampled items. Replicates with undefined phi dropped and counted. 95% percentile CIs for phi_bar, n_eff, ratio_marginal,
  ratio_strat; shown next to item-level CIs (same seed and reps). Narrower-than-item CIs are not expected; wider CIs are the interpretation of interest.
- S3 (descriptive only). Difficulty d_j = number of tools failing item j; report counts at 0..4 (full and S1). Excess between-item variance =
  Var_j(d_j/4) (ddof=0) - sum_i p_i(1-p_i)/16 (expected under independence with observed marginals). No test.
- Decision rule stated in advance: "n_eff~1.5 survives" iff S1 and both cluster CIs keep n_eff point estimates within 1.3-1.8 and
  cluster CI upper bounds below 2.0 (i.e. clearly <2); otherwise report as not surviving or weakened.
