# DEVIATIONS from PREREG.md (commit 035c2e8)

1. **Post-hoc exploratory section added (not preregistered).** After the preregistered run showed 7 unanimous
   (all-6) false alarms on "correct" programs under `direct`, I checked them against the paper's own label
   adjudication (`audit/label_adjudication.yaml`, re-fetched from the same Zenodo zip and kept in `data/keep/`):
   6 of 7 are `program_defect` (the canonical program fails its written requirement on a valid input) and 1
   (humaneval/116) is `ambiguous` (printed examples contradict the prose). `analyze.py` therefore has an extra
   section, `exploratory_adjudicated`, which drops the 120 audited items (all correct programs) that the adjudication
   flags as program_defect / ambiguous / no_defect_label_wrong / oracle_wrong and re-runs the `direct` 6-panel
   analysis. It is labelled EXPLORATORY in RESULTS.md and none of the preregistered numbers change.
   Caveat on that section: the adjudication was itself triggered by reviewer rejections (A5: defects found from
   reviewers' fixes, "Rejected under the Full prompt by ..."), so dropping those items is outcome-dependent: it removes
   exactly the items reviewers agreed on, and biases the cleaned false-alarm φ̄ downward. Treat it as a bound in
   the other direction, not as a corrected estimate.

2. **Not a deviation, recorded for transparency:** the first run of `analyze.py` pooled small clusters into a residual
   stratum keyed by the benchmark of the cluster's *first* item; HumanEval clusters contain both humaneval and java
   items. Fixed before committing so that each item is pooled by its own benchmark, as PREREG §5 says. This changed
   only the S1 sensitivity (within φ̄ 0.140 → 0.190 in the primary).

3. numpy is not installed; the analysis is stdlib-only (allowed by the brief). Percentile CIs use linear
   interpolation between order statistics.
