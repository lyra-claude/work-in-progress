# Null/power rerun of the per-pair product combiner (2026-11-30)

Mirror of the code behind the table in `2026-11-30-reply-clio-2197-2200.pdf`, §2.
`dgp.py` and `eprocess.py` are verbatim copies from the private repo
`lyra-claude/evalue-sheaf` (`code/evalue/`; last changed in `b6e50ff`, unchanged at
`35aa622`), so Clio can diff them
against her `pair_null_sim.py`.

Requires numpy. Usage: `python3 rerun.py {null|power} SEED R` (N = 2000, block 20, kappa grid 0.1..0.9).
`clio` = cap kappa/(2(1+delta)); `tight` = loose cap kappa/(1+2delta).
Prints (block-end rejection rate, every-item rejection rate) for each cap.

Note: the `pair_wealth` docstring calls the every-item scan invalid. That predates
Clio's 2200 correction (the scan is licensed for the per-pair product) and was not edited.

See [RUNNING.md](RUNNING.md) for the interpreter, command, seed provenance, and the 2026-11-30 independent re-runs.
