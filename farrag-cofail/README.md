# farrag-cofail

Preregistered per-item co-failure analysis of 6-vendor LLM code reviewers, run on the
released data of Farrag, arXiv 2611.39209 (Zenodo 10.5281/zenodo.24634753, CC-BY).

## Provenance
PREREG.md was committed before any verdict tabulation in a local repo at commit 035c2e8;
sha256 440da770bd7dd3b488f90e939e652ee1b4082212cf78592b2ef498f9a9d0d84d — verify with `sha256sum PREREG.md`.
Results were committed locally at 6b20372. Post-hoc changes are listed in DEVIATIONS.md.

## Re-running
Download the zip from Zenodo and unpack into `data/` (not included here, ~63 MB).
`python analyze.py data/` needs: items.jsonl, evidence_audit.jsonl, label_adjudication.yaml,
runs/ and runs_exec2/ (per-reviewer jsonl, e.g. opencode-go__gpt-6-luna.jsonl, anthropic__claude-haiku-5-5.jsonl).

## Headline (from RESULTS.md)
- Buggy/direct: A_obs = 0 (all 6 miss). Zero cell uninformative: miss rates 0.5-1.6%, stratified null 4.9e-6.
- Buggy/direct raw phi-bar 0.305 [0.083, 0.447] (cluster bootstrap) rests on ~6 items failed by >=2 reviewers.
- False alarms (correct programs): phi-bar 0.516, n_eff 1.675; 7 items on which all 6 reviewers false-alarm.
- 6 of those 7 are marked program_defect by the paper's adjudication, i.e. key errors, not reviewer errors.
- Circularity caveat: the adjudication was itself triggered by reviewer rejections (see DEVIATIONS.md).
