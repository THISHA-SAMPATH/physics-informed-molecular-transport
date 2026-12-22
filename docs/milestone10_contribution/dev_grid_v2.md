# Development grid v2: corrected engine (2026-12-22)

**Role: development data only.** The kappa-bound rule was chosen after seeing earlier runs on the same simulated tracks (same seeds). These
numbers therefore do not validate the method. Only the confirmation grid can do that.

## Run

360 cells, 100 tracks each, 8 methods (9 for blurred cells), 300,000 rows. Six Kaggle chunks, 1.5 to 2.8 h each.
Checks: every cell present once, no overlap between chunks, 0 exceptions, recorded source hashes equal to bundle v2. On the 360 tracks also run on
the laptop, all categories agree and the interval ends differ by at most 0.0013 in log D.

## Coverage of 95% intervals for log D

"Identified" counts closed intervals only. "Reported" adds one-sided intervals, so a method cannot gain by calling hard tracks open.

| Class | Method | Identified | Reported | Median width | Closed intervals |
|---|---|---|---|---|---|
| Brownian | full, sigma known | 0.954 | 0.951 | 1.00 | 7,821 of 8,000 |
| Brownian | full, sigma external | 0.957 | 0.954 | 1.04 | 7,700 of 8,000 |
| Brownian | plain profile | 0.850 | 0.851 | 1.15 | 7,459 of 8,000 |
| Directed | full, sigma known | 0.950 | 0.949 | 1.00 | 14,941 of 16,000 |
| Directed | full, sigma external | 0.956 | 0.954 | 1.03 | 14,481 of 16,000 |
| Directed | plain profile | 0.788 | 0.731 | 1.04 | 11,894 of 16,000 |
| Confined | full, sigma known | 0.950 | 0.935 | 1.08 | 7,712 of 12,000 |
| Confined | full, sigma external | 0.960 | 0.952 | 1.17 | 7,663 of 12,000 |
| Confined | plain profile | 0.874 | 0.756 | 1.31 | 7,150 of 12,000 |

The full methods are given sigma and the plain profile is not, so this is not an equal-information comparison. The fair one is the ablation
with sigma free, below. For Brownian and directed tracks, half of the cells are blurred, which the plain profile ignores.

## What each part does (reported coverage)

* **Sigma left free, everything else kept:** 0.947 Brownian, 0.949 directed, 0.948 confined. Coverage does not need sigma. Knowing sigma makes the
  intervals narrower (confined median width 1.69 to 1.08) and gives fewer `not_identified` confined tracks (0.319 to 0.106).
* **No REML:** directed falls from 0.949 to 0.898. Confined is unchanged (0.933 against 0.935), and Brownian is identical by construction.
* **No blur term** (blurred cells only): 0.717 Brownian, 0.705 directed.

## Where it is weak

* **Wrong sigma.** With the external sigma at half its true value, reported coverage is 0.836 Brownian, 0.823 directed and **0.605 confined**. At twice the
  true value it is 0.903, 0.898 and 0.917. Underestimating sigma is the dangerous direction.
* **Confined, x = 3, sigma known:** 0.929 identified, 0.890 reported. With external sigma: 0.952 and 0.946.
* **Many confined tracks have no closed interval:** 36% overall; about 65% at kappa*dt = 1 and about 76% at 10 frames.

## Preview of the success criteria (exploratory)

Cells here have 100 tracks, so the eligibility limit was lowered from 100 to 50 identified intervals. This is not the pre-registered test.

* S1: 94.7% to 100% of eligible cells pass in every class and sigma mode (limit 90%). 14 of 609 eligible cells fail. With about 100 tracks per cell,
  roughly 3% would fail by chance even at exact 95% coverage.
* S2: confined 0.952 (known) and 0.977 (external) against 0.615 for plain; directed 0.953 and 0.959 against 0.822.
* S3: supported for confined tracks. For Brownian and directed tracks the `not_identified` rate is always 0, so S3 will probably be scored **not supported**
  there. The criterion stays as registered.

No code or criterion was changed after seeing these results.

## Bootstrap baselines (complete, 2026-12-23)

54 cells without gaps or blur, first 40 tracks each (2,160 tracks), B = 200; all runs `ok`. Every method is scored on the same tracks, counting one-sided
intervals. The bootstrap uses plain ML with sigma free, so "full, sigma free" is the equal-information comparison.

| Class | Tracks | Percentile bootstrap | Basic bootstrap | Full, sigma free | Full, sigma known | Plain profile |
|---|---|---|---|---|---|---|
| Brownian | 360 | 0.925 | 0.900 | 0.958 | 0.956 | 0.958 |
| Directed | 720 | 0.660 | 0.706 | 0.967 | 0.951 | 0.825 |
| Confined | 1,080 | 0.931 | 0.662 | 0.961 | 0.937 | 0.688 |

* **Directed:** the percentile bootstrap fails on short tracks: 0.338 at 10 frames, 0.704 at 35, 0.938 at 120. All 245 misses lie below the true D, which fits
  the drift bias of ML that REML removes.
* **Confined:** the percentile bootstrap covers fairly well (0.931, Wilson 0.914 to 0.944), but often by returning very wide intervals: median width 16.5
  in log D at 10 frames, close to the whole allowed range (20.7). The full method reports such tracks as one-sided or not identified. At 120 frames the
  coverages are similar (0.944 against 0.963) and the widths are 1.44 against 1.21.
* **Brownian:** differences are small. Without gaps or blur, the plain profile does as well as the full method.
* Widths are not directly comparable where many tracks are not closed: the bootstrap width includes every track, the full method's only its closed intervals.

Some cells reuse conditions that shaped the method, so this is still development evidence. The bootstrap is not part of the confirmation run.
