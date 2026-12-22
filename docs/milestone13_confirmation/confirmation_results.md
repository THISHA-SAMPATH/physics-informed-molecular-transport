# Confirmation results (scored once, 2026-12-23)

Simulated data only. This is evidence about the method on tracks that follow the assumed models. It is not biological validation.

## Run and checks

* 108 confirmation cells and 16 extrapolation cells, 300 tracks each, seed 20261231; six Kaggle chunks, 2.2 to 3.2 h each.
* Every cell present once, 309,600 rows, 0 exceptions, 0 deferred cells. Each chunk recorded the hashes of all 61 frozen files and they match the bundle.
* Scored with the frozen `examples/m13_evaluate_criteria.py`. Files: `criteria.json`, `s1_failing_cells.csv`, `extrapolation_cells.csv`, `method_overall.csv`.

## Verdict

| Criterion | Result |
|---|---|
| S1 coverage per cell | **Passed** in all 6 class and sigma-mode combinations: 94.4% to 100% of eligible cells (limit 90%) |
| S2 better than the plain profile where it failed before | **Passed** in all 4 comparisons |
| S3 `not_identified` rate follows theory | **Not supported overall.** Confined: 5 of 6 tests pass. Brownian and directed: 0 of 8, because the rate is always 0 |
| S4 report failing cells | 6 of 206 eligible cell and mode combinations fail; 10 were not eligible |

S3 detail: the confined test that fails is kappa*dt with sigma known (rho 0.20, p = 0.12). With external sigma it passes narrowly (rho 0.28, p = 0.049).
Tests are not corrected for multiplicity.

S1 is a lenient criterion: a cell passes if its interval contains 0.95. At exact 95% coverage about 5 of 206 cells would fail by chance; 6 did, with coverage
0.913 to 0.923. Two directed conditions fail in both sigma modes, which use the same tracks and are not independent.

## Coverage of 95% intervals, all 108 cells

"Reported" adds one-sided intervals to the closed ones.

| Class | Method | Closed only | Reported | Closed intervals |
|---|---|---|---|---|
| Brownian | full, sigma known | 0.955 | 0.952 | 10,727 of 10,800 |
| Brownian | full, sigma external | 0.960 | 0.956 | 10,647 of 10,800 |
| Brownian | full, sigma free | 0.954 | 0.948 | 10,476 of 10,800 |
| Brownian | plain profile | 0.865 | 0.861 | 10,475 of 10,800 |
| Directed | full, sigma known | 0.949 | 0.944 | 10,496 of 10,800 |
| Directed | full, sigma external | 0.955 | 0.950 | 10,248 of 10,800 |
| Directed | full, sigma free | 0.956 | 0.949 | 9,741 of 10,800 |
| Directed | plain profile | 0.818 | 0.770 | 8,770 of 10,800 |
| Confined | full, sigma known | 0.950 | 0.931 | 8,220 of 10,800 |
| Confined | full, sigma external | 0.964 | 0.957 | 8,202 of 10,800 |
| Confined | full, sigma free | 0.963 | 0.961 | 8,055 of 10,800 |
| Confined | plain profile | 0.869 | 0.803 | 7,847 of 10,800 |

## S2 regimes

| Regime | Full, known | Full, external | Plain | Full, sigma free (secondary) |
|---|---|---|---|---|
| Confined, x = 2, kappa*dt = 0.6: closed | 0.977 | 0.994 | 0.318 | 0.918 [0.897, 0.936] |
| same: reported | 0.894 | 0.985 | 0.253 | 0.920 |
| Directed, n = 15: closed | 0.952 | 0.955 | 0.870 | 0.968 |
| same: reported | 0.937 | 0.943 | 0.706 | 0.944 |

The registered comparison gives the full method sigma and the plain profile none. The sigma-free column uses equal information. It was added after scoring and is
not part of S2. The advantage remains, but in the hard confined regime sigma-free coverage is **below 95%**. Only 36% to 42% of tracks there have a closed interval.

## Limits of the claim

* **Sigma must not be underestimated.** With external sigma at half its true value, reported coverage is 0.832 Brownian, 0.814 directed and 0.615 confined, and
  **0.124** in the hard confined regime. At twice the true value: 0.883, 0.882 and 0.902.
* **Confined, x = 10** (extrapolation): the method fails. At kappa*dt = 0.1, closed coverage is 0.878 (external) and 0.865 (known).
* **Confined, kappa*dt = 3** (extrapolation): almost no closed intervals (0 to 16 of 300). One-sided coverage is 0.98 to 1.00.
* **Other extrapolation cells** (n = 200, x = 10 for free motion, R = 1/4): closed coverage 0.927 to 0.987.
* The model class is given. Coverage under a wrongly chosen class was not tested.
* The confirmation values lie between the development values. This is interpolation, not a new domain.
* No Bayesian or HMM tool was run, so nothing is claimed about them. The bootstrap was compared on development data only.
