# Deviations from preregistration (eb8eadf)

## 2026-12-02 — numerical guard in q3_matrix (before any B=200 result was seen)
- **Found:** the 2PL fits separate perfectly on some items, so fitted P underflows to exactly 0.0 or 1.0 (118 cells primary, 217 sensitivity). Then (Y−P)/sqrt(P(1−P)) = 0/0 = NaN, and row normalisation spreads it, making the 2PL Q3 matrix ≥99.8% NaN. Every 2PL statistic would have been NaN. Rasch fits are unaffected (min P 2.2e-7, max 0.99979; zero NaN).
- **Change:** clip P to [1e-12, 1−1e-12] inside q3_matrix only. This leaves every Rasch value unchanged. For saturated 2PL cells, Y agrees with the prediction (MLE separation), so each such cell adds a residual of about 1e-6. Output now records `n_P_saturated` per run.
- **Status:** the 2PL arms remain sensitivity analyses. Their interpretation is now caveated: the 2PL fit is degenerate (a→∞) on the saturated items.
- The B=200 run started at 07:01 UTC (PID 47926) was killed at 07:3x UTC before producing results, then restarted with this guard.

## 2026-12-03 — notes added after the B=200 run (results.json, run_B200.log)
- **(a) Saturated-cell count, 118 vs 122: reconciled.** Both are right under different definitions. Refitting the primary 2PL gives 118 cells with P exactly 0.0 or 1.0 (the count in the entry above; the 217 there is the same exact-0/1 count for a 2PL fit on the 144-submission sensitivity population, which was not part of the final run). `results.json` `n_P_saturated = 122` counts cells with P < 1e-12 or P > 1 - 1e-12, i.e. every cell the clip touches. Under that clip definition the 144-submission 2PL fit would give 582. The file's number (122) is the one used here. The B=200 run contains no 2PL fit on the sensitivity population; "sensitivity" in results.json is Rasch only (n_P_saturated = 0).
- **(b) 2PL bootstrap convergence:** 199 of 200 refits converged in the primary 2PL arm (`bootstrap_refits_converged = 199`). Both Rasch arms: 200/200. The non-converged replicate was kept in the null (not dropped or replaced).
- **(c) 2PL fit is degenerate:** discrimination quantiles (0, 5, 50, 95, 100%) = 0.105, 0.843, 4.30, 9.90, 801.8. A max of about 802 and a median of 4.3 on the logit scale means many items are near-perfectly separated. The 2PL arm is therefore treated as fragile, in line with the 2026-12-02 caveat. Its Q3 residuals are less informative on the saturated items, which carry residuals of about 1e-6 after clipping.
- **(d) Zero cell** was computed in the primary Rasch arm only, as preregistered (§8 specifies the primary Rasch fit). Neither the sensitivity Rasch arm nor the 2PL arm has a `zero_cell` entry.
- **(e) Seeds:** sensitivity Rasch ran with seed 20261203 and 2PL with 20261204, matching PREREG §7 (+1, +2).
