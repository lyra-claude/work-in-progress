# PREREG — per-item co-failure of LLM code reviewers on Farrag (arXiv 2611.39209)

Written 2026-12-02, before any tabulation of reviewer verdicts against labels. Committed before `analyze.py` exists.

## Data

Zenodo 10.5281/zenodo.24634753, `explain-and-fix-review-replication.zip` (18,415,327 bytes). Files used:
`analysis/items.jsonl` (1,355 programs; `label` 1 = canonical/correct, 0 = buggy; `audited`, `benchmark`, `cluster`,
`bug_type`), `analysis/evidence_audit.jsonl` (`delivered_ok`, needed only for the full_exec secondary condition),
`corpus/runs/*.jsonl`, `corpus/runs_exec2/*.jsonl`.

## What was seen before writing this

- File listings, field names, row counts; distinct values of `condition` {direct, direct_explain, full, full_exec},
  `ok` (always `true` — the README says "Failed requests are not included"), `verdict_strict` {YES, NO, ""},
  `benchmark` {humaneval, mbpp, quixbugs, java}; audited counts per benchmark × variant (buggy: humaneval 157,
  mbpp 251, quixbugs 40, java 164 = 612; correct: 143, 79, 38, 164 = 424; 287 clusters).
- Duplicate requests exist (two runners overlapped, CHANGES.md §7); the paper keeps the first ok row in file order
  (`analysis/answers.py`).
- **Disclosure:** while reading the paper for the baseline condition I saw its pooled aggregate: "False acceptance
  remained low across prompts, at 1.0% under Direct and 0.8% under Full." I have NOT seen any per-reviewer or
  per-item verdict-vs-label tabulation. Implication noted in advance: with miss rates near 1%, the all-6-miss count is
  likely to be very small or zero and N1/N2 tiny; ratios may be undefined or extremely noisy. This does not change
  any decision below.

## Bug provenance (apparatus caveat)

The paper (§2.4) says only: "The paired benchmarks of Jin and Chen derive from HumanEval (Chen et al. 2021), MBPP
(Austin et al. 2021) through a bug-aware corpus (Wang et al. 2024), QuixBugs (Lin et al. 2017; Ye et al. 2021) and
HumanEvalPack (Muennighoff et al. 2023)." It also refers to "the planted defect".

From the original repository (commit 642b2bf, `code/`):
- MBPP: `prepare_buggy_mbpp_dataset.py` — "Prepare a buggy-MBPP dataset with full buggy solutions reconstructed from
  Buggy-Aware-CodeLM. ... buggy_solution_full = buggy_prefix_body(from buggy_prompt) + canonical_solution_remainder";
  the injection methods are AST mutators (NumericValueChange, OperatorChange, VariableRenaming, KeywordRemoval,
  ConditionRemoval, BranchRemoval, WhileToIf). Programmatic mutation, not LLM-written.
- QuixBugs: `prepare_quixbugs_buggy_solutions.py` — "QuixBugs already provides mutate_code => we directly use it as
  buggy_solution (body-only). - bug_type and failure_symptoms are produced by LLM (GPT-4o)". The bug is the benchmark's;
  only the bug_type LABEL is LLM-generated.
- HumanEval (Python) and Java: HumanEvalPack/HumanEvalFix-style bugs (bug_type taxonomy matches HumanEvalFix,
  `released_id` "Python/N"); OctoPack describes these as manually written. Not re-verified here.

So: no evidence that the bugs themselves are LLM-generated. Caveats that matter for co-failure: MBPP bugs are
single-site mutations of a canonical prefix (a narrow, synthetic bug distribution); 277 non-compiling MBPP mutants
were excluded by the audit. All bugs are "planted" against a known canonical, so the all-miss zero cell is
oracle-confirmed (every audited buggy program fails its independent oracle) but is drawn from a synthetic-bug
population, not from naturally occurring review defects.

## Decisions

1. **Population.** Items with `audited == true`. Primary: BUGGY programs (`label == 0`); a reviewer FAILS (misses) if
   its `verdict_strict` is not `NO` (i.e. `YES` or unparseable — see 4). Secondary: CORRECT programs (`label == 1`);
   failure = false alarm = `verdict_strict == "NO"` (unparseable counts as failure in the primary-style rule, i.e.
   "not YES", with the same drop-sensitivity).
2. **Condition.** Primary: `direct` (the paper's "Direct" prompt: verdict only, "Answer only with YES or NO.").
   Secondary: `direct_explain`, `full`, `full_exec`. For `full_exec`, the paper's rule is followed: items with
   `delivered_ok == false` in `evidence_audit.jsonl` use the first ok answer from `corpus/runs_exec2/`; the original
   `corpus/runs` answer is not used for them.
3. **Panel.** Primary: the 6 confirmatory reviewers (gpt-6-luna, deepseek-v4.1-flash, qwen3.8-flash, mimo-v2.6-flash,
   glm-5.3-flash, claude-haiku-5-5). Secondary: 8 reviewers, adding claude-opus-5-5 and qwen3.7-plus. Vendor overlap in
   the 8-panel: qwen3.7-plus shares a vendor with qwen3.8-flash; claude-opus-5-5 shares a vendor with claude-haiku-5-5.
   k = 6 (primary), k = 8 (secondary). codex agent runs are not used.
4. **Missingness / duplicates.** One answer per (reviewer, item, condition): the first `ok` row in file order (paper's
   rule). `ok == false` rows: none exist; failed requests are absent from the files, so an ABSENT answer plays the
   role of ok=false → the item is dropped for all reviewers (complete panel only); count reported. Unparseable verdict
   (`verdict_strict == ""`) with an answer present → counts as a failure in the primary analysis; sensitivity analysis
   drops items with any unparseable verdict in the panel.
5. **Statistics** (per condition, per panel, per population):
   - p_i = per-reviewer failure rate.
   - φ_ij = Pearson correlation of the 0/1 failure indicators across items, for all k(k−1)/2 pairs. If a reviewer has
     zero variance (p_i ∈ {0,1}) φ is undefined for its pairs: such pairs are excluded from φ̄ and the count of
     undefined pairs is reported.
   - φ̄ = mean of defined pairwise φ; Kish n_eff = k / (1 + (k−1) φ̄) with k = panel size.
   - A_obs = number of items failed by all k reviewers.
   - N1 (marginal null) = Σ_items Π_i p_i = n · Π_i p_i.
   - N2 (stratified null) = Σ_strata n_s · Π_i p_{i,s}. Primary strata = `benchmark` (humaneval, mbpp, quixbugs, java;
     each has ≥ 40 buggy audited items). Sensitivity S1: task-cluster strata — clusters with ≥ 10 items in the analysed
     population are their own stratum; all smaller clusters are pooled into a residual stratum per benchmark.
     Sensitivity S2 (added here, prespecified): benchmark × bug_type strata, same ≥10 rule (cells < 10 pooled into a
     per-benchmark residual).
   - Report A_obs/N1 and A_obs/N2 (undefined if the denominator is 0).
   - Within-stratum φ̄: for each benchmark stratum, mean of the defined pairwise φ computed within that stratum;
     overall = item-count-weighted mean over strata that have ≥1 defined pair; its n_eff by the Kish formula.
   - Also reported descriptively: the distribution of the number of reviewers failing per item (0..k).
6. **Uncertainty.** Cluster bootstrap over `cluster` (resample clusters with replacement, all their items in the
   analysed population), 2,000 resamples, `random.Random(20261202)`. Percentile 95% intervals for φ̄, n_eff,
   within-stratum φ̄ and its n_eff, and A_obs/N2. Replicates where a statistic is undefined (e.g. N2 = 0, no
   defined pair) are excluded from that statistic's interval; their count is reported. Bootstrap for the primary
   analysis (direct, 6-panel, buggy) and for the false-alarm secondary under direct; other secondaries are point
   estimates only.
7. **Reading rule.** No hypothesis about magnitude or direction is asserted. All numbers are reported regardless of
   direction. The all-6-miss zero cell is meaningful only for bugs the oracle confirms (true by construction of the
   audited set: every audited buggy program fails its independent oracle). Bug-provenance caveat above applies to any
   generalisation. With rare failures, φ is dominated by a handful of items; per-item lists of multi-reviewer misses
   are reported so the reader can inspect them.

Any deviation from the above goes in `DEVIATIONS.md` with a reason.
