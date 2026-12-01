Source: c-CRAB, arXiv 2603.23448, and its public dataset repo. The data is not mirrored here.
This directory holds the preregistration, analysis scripts, and result JSONs for the 4-tool per-item n_eff analysis.
Key caveat: the shared Sonnet-4.6 revision agent means this is PIPELINE n_eff, not tool-independent n_eff.

## Re-downloading the data
Data comes from https://github.com/c-CRAB-Benchmark/dataset (directory `raw_results_compressed`; file listing via
https://api.github.com/repos/c-CRAB-Benchmark/dataset/contents/raw_results_compressed). The five zips used were
`claude-code.zip`, `codex.zip`, `devin.zip`, `pr-agent.zip` (each unpacking to `results_eval_<tool>/summary.json`) and `res.zip`
(unpacking to `agent_resolution_combined/<item>/result.json`). The exact per-file URLs were not recorded at download time.
`analyse.py` and `sensitivity.py` expect the unzipped data under `/home/lyra/projects/ccrab-neff/data/<name>/` (variable `D`);
edit `D` after re-downloading elsewhere.
