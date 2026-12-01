# Results (see PREREG.md; script analyse.py; python 3.12.3, numpy 2.5.5, seed 20261201, 2000 reps, 0 dropped)

Validation PASSED: 234 items / 184 instances; pass counts claude-code 75, codex 47, devin 58, pr-agent 54 (match Table 5); union 97.

- Failure rates: claude-code 0.679, codex 0.799, devin 0.752, pr-agent 0.769.
- phi: cc|codex 0.570, cc|devin 0.603, cc|pr-agent 0.602, codex|devin 0.429, codex|pr-agent 0.561, devin|pr-agent 0.531.
- phi_bar 0.549 (95% CI 0.475-0.625); n_eff 1.51 (1.39-1.65).
- All-4-fail observed 137 (CI 122-152) = 234 - 97 by construction. Marginal null 73.5 (ratio 1.86, CI 1.60-2.20).
  Stratified null (repo, repos <5 items pooled into OTHER, 15 strata) 78.8 (ratio 1.74, CI 1.45-1.92).
  Sensitivity: unpooled repo strata (67 strata, many singletons) 98.3 (ratio 1.39) - biased toward 1 by construction.

Data problems / caveats
- Result dirs contain more tests than the 234 items; item filter (resolved==True in agent_resolution, keyed by comment_text) was needed and reproduced the authors' filter script exactly.
- codex has result files for only 164/184 instances and pr-agent 178/184; missing = failure (authors' convention, also "No tool findings found" errors). This mechanically counts tool non-output as co-failure-eligible failure.
- Shared-channel caveat (not fixed): every tool's "pass" is mediated by the same revision agent (Claude Code, Sonnet-4.6), a shared channel that could inflate co-failure.
- Stratification by repo adjusts only partially; item difficulty is not controlled.

## Sensitivity analyses (PREREG.md addendum; sensitivity.py -> sensitivity.json; seed 20261201, 2000 reps, 0 replicates dropped everywhere)
Full item-level numbers reproduce the original run. S1 = drop instances where any tool lacks a result file (all items of those instances).

| | Full 234 items / 184 inst | S1 205 items / 158 inst |
|---|---|---|
| fail rates cc/codex/devin/pr-agent | .679/.799/.752/.769 | .659/.771/.727/.751 |
| phi_bar | 0.549 | 0.553 |
| phi_bar item CI | 0.475-0.625 | 0.472-0.635 |
| phi_bar cluster CI | 0.464-0.630 | 0.462-0.642 |
| n_eff | 1.51 | 1.50 |
| n_eff item CI | 1.39-1.65 | 1.38-1.65 |
| n_eff cluster CI | 1.38-1.67 | 1.37-1.68 |
| all-4-fail obs | 137 | 114 |
| marginal null / ratio | 73.5 / 1.86 | 56.8 / 2.01 |
| ratio_marg item CI | 1.60-2.20 | 1.69-2.42 |
| ratio_marg cluster CI | 1.58-2.24 | 1.65-2.50 |
| repo-stratified null / ratio (strata) | 78.8 / 1.74 (15) | 60.7 / 1.88 (13) |
| ratio_strat item CI | 1.45-1.92 | 1.53-2.09 |
| ratio_strat cluster CI | 1.43-1.94 | 1.48-2.14 |

S1 six phi: 0.586, 0.597, 0.609, 0.421, 0.572, 0.534 (same pair order as above).

S3 (descriptive): tools failing per item, counts at 0/1/2/3/4: full 22/27/17/31/137; S1 22/26/15/28/114. Var of per-item failure fraction minus
variance under independence with observed marginals (excess between-item variance): full 0.1229-0.0464 = 0.0765; S1 0.1309-0.0492 = 0.0817.
The distribution is U-shaped (mass at 0 and 4).

Reading: dropping missing-file instances does not move phi_bar or n_eff (1.51 -> 1.50); the co-failure ratios go UP slightly (non-output
failures were not what drove co-failure). Cluster CIs are only marginally wider than item CIs (n_eff upper 1.67/1.68). Pre-stated rule
(point in 1.3-1.8, cluster upper bound <2.0) is met: "n_eff ~1.5" survives. Caveats unchanged: shared revision-agent channel, repo-only stratification.
