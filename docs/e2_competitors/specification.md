# E2: does the profile interval beat competitors that get the same information? — specification

Status: **approved by the user and frozen 2026-12-23 (`code_freeze.json` in this folder), before any E2 data existed. Only a timing pilot with a different seed was run, and its coverage was not computed.**
Nothing in sections 2-5 may change. The frozen method is imported unchanged.

## 1. Question

In Milestone 13 the profile interval was compared with a Wald interval that did not know the noise level. Part of its advantage may have been information, not method.
Here every method gets the same track, the true motion class, the same likelihood, the same external noise measurement and the same parameter bounds.

## 2. Methods

| Name | Interval |
|---|---|
| `profile` | Frozen method: REML profile likelihood |
| `wald` | Estimate +- 1.96 SE on log D, same likelihood, at the same maximum. SE from the observed information with kappa and sigma as nuisance parameters; a nuisance parameter at its bound is held fixed. If the information matrix is not positive definite, or D is at a bound, it reports the full range |
| `bayes_et` | Bayesian 95% equal-tailed interval, numerical integration over kappa and sigma |
| `bayes_hpd` | Bayesian 95% highest-density interval (hull) |
| `bayes_et_w` | `bayes_et` with the D prior restricted to the window W of section 4 (prior sensitivity, no criterion) |
| `profile_ml` | Profile with ML instead of REML (ablation, no criterion) |

Priors: uniform in log D and log kappa over the frozen bounds; log sigma normal around the external value with SD 0.2, or uniform if sigma is free.
The REML likelihood is the likelihood after integrating the drift or the OU offset over a flat prior (for the offset, flat in the scaled quantity a|h(kappa)|).
These priors are a default choice. A Bayesian analysis with real prior knowledge of D could do better.

Code: `examples/e2_competitors.py`. Checks made on 14 example fits before this specification: the Wald SE agrees with the curvature of the profile, and halving all integration steps moves
the Bayesian end points by at most 0.02 in log D.

Not compared: bootstrap (compared on development data; much slower), MSD-based and covariance-based estimators (they do not use the same information), and
published software packages. The Wald method follows the general approach of Ling et al. (2022) but is not their software.

## 3. Tracks

The in-family tracks of E1: Brownian, directed (Pe 1, 3), confined (kappa dt 0.1, 0.6); n in {15, 45, 90}; x in {0.03, 0.3, 2}; 45 cells, 300 tracks each, 13,500 tracks.
Same simulator, including the randomly displaced external sigma and the stationary start. New seed 20270201, used once (pilot: 99990003).
Primary: external sigma. Secondary: sigma free, same tables, no criteria.

## 4. Measures

The methods abstain in different ways: the profile can say "not identified", and a Bayesian interval is always closed but can be very wide. Measures must therefore not depend on labels.

* **Coverage, all tracks:** share of all tracks whose interval contains the true D. An open end counts as reaching the bound. A failed computation counts as a miss.
* **Width:** length in log D after clipping to the window W = [1e-4, 1e2] um^2/s, so a useless interval costs the full 13.8 for every method.
* **Informative interval:** clipped width at most ln 10 (D known within a factor of 10 from end to end). Coverage among informative intervals shows whether confident answers can be trusted.

**Acceptable coverage.** A method is acceptable for a class if, both over all tracks and among informative intervals,
(i) the pooled coverage has a Wilson 95% lower limit above 0.93, and (ii) no cell with at least 100 intervals has a Wilson upper limit below 0.93.
This replaces the S1 rule, because E1 showed that a perfect method fails S1 for a class of 9 cells about a quarter of the time. The S1 result is still reported.

## 5. Criteria (fixed before the run; external sigma)

For each class, `profile` is compared with `wald`, `bayes_et` and `bayes_hpd` by the same symmetric rule:

1. Exactly one method is acceptable, and the paired difference in all-track coverage has a 95% interval that excludes 0 in its favour: that method is **better**.
2. Both are acceptable: the one with the smaller mean clipped width is **better** if the paired difference has a 95% interval that excludes 0 and the means differ by at least 5%.
3. Neither is acceptable: **neither acceptable**.
4. Otherwise: **no clear difference**.

The nine verdicts are reported as they come out, with no overall winner. The paper may say that the profile beats a competitor only for the classes where the verdict says so.
**If the Bayesian interval is as good or better, the paper must say so**, and the contribution is then the coverage study and the explicit statement of
when D is not determined, not the profile interval itself.

Also reported: per-cell coverage, the hard regime (confined, x = 2) separately, share of informative intervals, sides of the misses, computing time, and the effect of REML and of the D prior.

## 6. Limits known in advance

* Simulated tracks from the same models used for fitting, with the class known (E1 covers unknown class). No gaps, no blur.
* True D lies in [0.05, 1], far inside all bounds. Bayesian coverage depends on the prior and could be worse near a bound.
* Nine verdicts are made without a multiple-testing correction.

## 7. Pilot, cost and strictness of the criteria (2026-12-23)

`results/e2_smoke_v1/`: 45 cells, 1 track each, pilot seed; 540 rows, 0 failed computations. Coverage was not computed. About 37 CPU-hours for the full run (rough: one track per cell).

Probability that the pooled test (i) of section 4 is met, by true coverage:

| Intervals pooled | 0.93 | 0.94 | 0.945 | 0.95 |
|---|---|---|---|---|
| 1,500 | 0.02 | 0.32 | 0.64 | 0.89 |
| 2,700 (Brownian) | 0.03 | 0.55 | 0.90 | 0.99 |
| 5,400 (directed, confined) | 0.02 | 0.84 | 0.995 | 1.00 |

"Acceptable" therefore means "clearly above 0.93", not "exactly 0.95". A cell of 300 tracks with true coverage 0.95 trips rule (ii) with probability 0.0003; one with 0.90, about half the time.
