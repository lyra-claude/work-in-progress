# Running the null/power rerun

- **Interpreter:** `/home/lyra/projects/chaosnli-neff/.venv/bin/python` (numpy 2.5.3). System `python3` lacks numpy.
- **Command:** `PYTHONDONTWRITEBYTECODE=1 <python> rerun.py {null|power} SEED R`, about 1 min per run at R=8000.
- **Provenance note:** the seeds behind the README's recorded table (loose-cap null 0.0311 block-end / 0.0368 every-item; Clio's cap 0.0269; power 0.711 / 0.780) were NOT recorded.

## Reproduction table (2026-11-30, independent re-runs)

Null, R=8000. Format is (block-end, every-item).

| Seed | Clio cap | Loose cap |
|---|---|---|
| 1 | (0.0285, 0.0306) | (0.0279, 0.0336) |
| 2 | (0.0254, 0.0279) | (0.0276, 0.0325) |
| 3 | (0.0275, 0.0303) | (0.0269, 0.0335) |

Power, gamma=.05, R=4000, block-end.

| Seed | Clio cap | Loose cap |
|---|---|---|
| 5 | 0.788 | 0.714 |
| 6 | 0.779 | 0.708 |

## Reading of the re-runs

Consistent with the recorded table within Monte Carlo SE of about 0.0018. The loose-cap null sits at the low end. Note also that the loose cap gives LOWER power than Clio's cap at gamma=.05 in both recorded and re-run numbers. A larger admissible lambda is not automatically more power.
