# E1: intervals for D when the motion type is wrong or unknown — specification

Status: **approved by the user and frozen 2026-12-23 (`code_freeze.json` in this folder), before any E1 data existed. Only a timing pilot with a different seed was run, and its coverage was not computed.**
Nothing in sections 2-6 may change. The frozen method (`docs/milestone13_confirmation/code_freeze.json`) is imported unchanged.

## 1. Question

All earlier results gave the method the true motion class. In practice it is unknown. E1 asks:

1. How badly do the intervals fail if the wrong class is used?
2. Do they still work if the class is chosen from the same track?
3. Does a cautious rule repair the failures, and what does it cost in usable answers?

## 2. How the three models are related

Brownian motion is directed motion with v = 0. Directed motion is the limit of the confined model as kappa -> 0 with a free offset a (kappa * a -> -v),
so the confined model contains both, up to the lower kappa bound of 1e-3 per second (kappa * T <= 0.005 here; a test checks this).

* Too simple a class (Brownian for directed or confined tracks, directed for confined tracks) is a wrong model.
* Too general a class (confined for Brownian tracks) is not wrong, only less informative.
* "Always use the confined model" is therefore a serious competitor to any selection rule and is included.

## 3. Rules compared (same tracks)

Each track is analysed once with each class: the frozen REML profile interval, plus the maximised **ML** log-likelihood l_M.
REML values are not used for comparison, because REML likelihoods of models with different mean terms are not comparable.

| Rule | Interval reported |
|---|---|
| `correct` | True class (reference; not available in practice; in-family tracks only) |
| `always_brownian`, `always_directed`, `always_confined` | That class for every track |
| `bic` | Class with the smallest -2 l_M + k_M ln(2m), m increments |
| `aicc` | Class with the smallest AICc, sample size 2m (secondary) |
| `union` | Hull of the intervals of every class that is not rejected |

* k_M: D and sigma, plus 2 (velocity) for directed, plus 3 (kappa and offset) for confined.
* `union` rejects class M if 2(l_confined - l_M) exceeds the 99% chi-square quantile: 11.345 (Brownian, 3 df) or 6.635 (directed, 1 df).
  Confined is always kept. If any kept interval is open at an end, the union is open there. If any is not computable, neither is the union.
* These chi-square references are **approximate**: kappa has no meaning when the truth is Brownian. How often the true class is kept is measured and reported.
* If the true class is kept with probability >= 1 - b and its interval has coverage 1 - a, the union covers with probability >= 1 - a - b (all intervals, open ends included).

## 4. Tracks

n in {15, 45, 90}; x = sigma^2/(D dt) in {0.03, 0.3, 2}; dt = 0.05 s; D log-uniform in [0.05, 1] um^2/s; no gaps, no blur; 300 tracks per cell; 72 cells; 21,600 tracks.
Zero-jump and zero-switch tracks are kept.

| Truth | Values | True D |
|---|---|---|
| Brownian | | D |
| Directed | Pe in {1, 3}; v = 2 Pe sqrt(D/T) | D |
| Confined (OU) | kappa dt in {0.1, 0.6} | D (short-time) |
| Switching drift | Brownian <-> directed, same D in both states, Pe = 3, switch probability 0.05 per frame | D |
| Switching D | Brownian, D <-> D/10, switch probability 0.05 per frame | none |
| CTRW | alpha = 0.7, minimum wait dt/2, jump variance set so that the nominal MSD at the end equals 4 D T | none |

Noise information: **primary** = external sigma with log-sd 0.2; **secondary** = sigma free (reported, no criteria).

Two deliberate differences from Milestone 13, both more realistic. `correct` is therefore the reference inside E1, not the Milestone 13 numbers.

* The external sigma is drawn as sigma * exp(0.2 z). Milestone 13 centred it exactly on the true sigma, although the method treats it as uncertain.
* Confined tracks start from the stationary distribution. Milestone 13 started them at the centre.

## 5. Criteria (fixed before the run; external sigma)

"Passes the coverage test" means the S1 rule of Milestone 13: in at least 90% of cells with >= 100 closed intervals, the Wilson 95% interval of
coverage contains 0.95 or lies above it. It is applied separately to each true class. A class with no eligible cell does not pass.

* **C0 (validity of the run):** `correct` passes for all three classes. If not, E1 is still reported, but failures of other rules cannot be blamed on the class alone.
* **C1 (wrong class is harmful):** supported for a pair if pooled coverage of closed intervals has a Wilson upper limit below 0.90. Pairs:
  Brownian used for directed Pe = 3; Brownian used for confined kappa dt = 0.6; directed used for confined kappa dt = 0.6.
* **C2:** `bic` passes the coverage test for all three classes.
* **C3:** `union` passes the coverage test for all three classes.
* **C4 (usefulness of `union`):** in every class its share of closed intervals is at least half that of `correct`.
* **C5 (switching drift):** the coverage test for `bic`, `always_confined` and `union`, reported separately. It does not affect C2 or C3.

Always reported next to these: coverage over closed plus one-sided intervals, category shares, median widths, failing cells, number of ineligible cells,
how often each class is selected or kept. For switching D and CTRW only the share of closed intervals is reported, because there is no true D.
A high share there is a **failure**: a confident answer to a question without one.

**Recommendation rule.** Among `bic`, `always_confined` and `union`, those that pass for all three classes are candidates, and the one with the largest share
of closed intervals (mean over the three classes) is recommended. If none passes, the paper states that the method needs the motion class to be known, and shows where.

## 6. Conduct

Seed 20270115, used once. The pilot uses seed 99990002. The runner refuses to run without a matching freeze file. The scorer was written before any E1 data.
Rules are applied by the scorer to stored per-class results, so all rules see identical fits.

## 7. Limits known in advance

* Simulated tracks only; no missing frames and no motion blur (the confined model does not support blur).
* The offered classes include the truth for in-family tracks. Coverage under selection says nothing about other kinds of motion.
* With 300 tracks the coverage test cannot detect a small shortfall: a cell with true coverage near 0.93 will often pass. Pooled coverage is shown for this reason.
* The method has no goodness-of-fit check. If it answers confidently on CTRW or switching tracks, adding one would be a new method version with new data.

## 8. Pilot and cost (2026-12-23)

`results/e1_smoke_v1/`: 72 cells, 1 track each, pilot seed. 432 rows, 0 exceptions, no missing likelihood. The largest violation of the nesting in section 2 was
0.0011 log-likelihood units. Coverage was not computed.
Cost with 4 laptop workers: 4.1, 4.4 and 11.0 s per track for n = 15, 45 and 90, so about 39 CPU-hours for the full run. The estimate rests on one track per cell and is rough.
