# Milestone 4 — Why bootstrap intervals for log D undercover on directed tracks

Status: diagnosis complete. Synthetic data only. No method change has been made.

## 1. The observation (Phase 3.3 B200)

On directed tracks, the coverage of the percentile parametric bootstrap interval (Phase 3.3's primary bootstrap interval) for log D was low
in every cell, including long, low-noise tracks:

* Low noise: 0.275, 0.51, 0.68, 0.76, 0.85 at 10, 20, 35, 60, 120 frames.
* **All 461 misses** had the true D *above* the interval.
* The basic bootstrap interval on the same replicates covered 0.95–0.975 from 20 frames up.
* Short, high-noise tracks also had D̂ at the lower bound 1e-6 (89% at 10 frames).

## 2. Diagnosis from the archive

Compared with Brownian tracks at the same lengths and noise:

* D̂ is biased low in both classes, more for directed (median log error at low noise, 35 frames:
  Brownian −0.10, directed −0.23).
* In the parametric bootstrap, the median of log D* sits below log D̂ by about the same amount
  (directed, 35 frames: −0.19). The bootstrap simulates from D̂ and refits, so it **reproduces the bias**.
* The percentile interval is centred near log D̂ + bias ≈ log D − 2 × |bias|. It therefore misses from
  above whenever the bias is comparable to the interval half-width.
* The basic interval, 2 log D̂ − (quantiles), subtracts the bias to first order. This is the standard
  explanation of percentile vs basic behaviour under estimator bias (e.g. Davison & Hinkley 1997, ch. 5;
  reference not re-verified in this session).

## 3. Sources of the bias: controlled experiment, part A

Script: `examples/m4_directed_bias.py`. Output: `results/m4_directed_bias_v1/`.

Design:

* Project simulator; D = 0.3 μm²/s, Δt = 0.05 s, Péclet 4 (v = 2 Pe √(D/T)), random direction, no gaps.
* n ∈ {10, 20, 35, 120}, reduced noise x ∈ {0.003, 0.1}, 300 tracks per cell, seed 20261223.
* Fit variants, each its own MLE; the "known" variants are oracles:
  * `full`: drift and σ free.
  * `sigma_known`: σ fixed at its true value.
  * `drift_known`: true drift subtracted, then a Brownian fit with σ free.
  * `both_known`: drift subtracted and σ fixed.
* Brownian tracks were fitted with `full` and `sigma_known` for comparison.

Mean log D error (±2 SE), x = 0.003:

| class | n | full | σ known | drift known | both known |
|---|---|---|---|---|---|
| Brownian | 10 | −0.56 ± 0.20 | −0.07 ± 0.04 | — | — |
| Brownian | 35 | −0.13 ± 0.03 | −0.01 ± 0.02 | — | — |
| Brownian | 120 | −0.07 ± 0.02 | −0.01 ± 0.01 | — | — |
| directed | 10 | −4.33 ± 0.66 | −0.17 ± 0.04 | −0.42 ± 0.14 | −0.04 ± 0.04 |
| directed | 20 | −0.89 ± 0.28 | −0.09 ± 0.03 | −0.26 ± 0.10 | −0.03 ± 0.03 |
| directed | 35 | −0.26 ± 0.04 | −0.06 ± 0.02 | −0.16 ± 0.03 | −0.03 ± 0.02 |
| directed | 120 | −0.08 ± 0.02 | −0.00 ± 0.01 | −0.06 ± 0.02 | 0.01 ± 0.01 |

x = 0.1 gives the same pattern (`part_a_summary.csv`).

Interpretation:

1. **σ ≥ 0 boundary trade-off.** With σ free, the noise variance σ² and the diffusive variance 2DΔt compete for the same
   total increment variance. They are separated only by the lag-1 covariance (−σ²), which is poorly estimated in short tracks.
   σ̂ exceeds the true σ in about half the fits (Brownian 0.46–0.52, directed 0.54–0.71). Whenever it does, that variance
   is taken from D. Fixing σ removes most of the bias in both classes.
2. **Drift degree of freedom.** With noise off, the directed MLE has the closed form
   D̂ = Σ|Δ_k − v̂Δt|² / (4mΔt), whose expectation is D(m − 1)/m: one degree of freedom per axis is spent on the drift.
   Tested exactly in `tests/test_m4_directed_bias.py`.
   The σ-known directed bias (−0.17, −0.09, −0.06 at 10, 20, 35 frames) matches log((m − 1)/m) plus the Jensen term of log χ².
3. **The two interact.** At 35 frames, the full bias (−0.26) is larger than the sum of the single-oracle effects.
   With a fitted drift, the residual increments have a slightly negative lag-1 correlation, the same sign as the
   localisation-noise signature. This pushes σ̂ upward more often (σ̂ > σ in 0.60–0.71 of directed short tracks,
   versus 0.46–0.52 Brownian).
   This explanation is consistent with the numbers but was not isolated by a separate experiment.
4. **At 10 frames (and 3–4% at 20)** 32–40% of directed fits put D̂ at the lower bound: drift plus noise explain the
   whole track. This is non-identifiability, the same as the 179 ill-conditioned at-bound tracks in Phase 3.3.

## 4. Interval methods: controlled experiment, part B

Directed tracks, drift and σ free, B = 200 parametric replicates, 60 tracks per cell, n ∈ {20, 35}, x ∈ {0.003, 0.1}.
The same tracks and replicates are used for all bootstrap methods. BC is the bias-corrected percentile interval
(Efron's z₀ correction, without acceleration).

| n | x | percentile | BC percentile | basic | profile (robust) |
|---|---|---|---|---|---|
| 20 | 0.003 | 0.60 (24 above) | 0.80 | 1.00, median width **12.6** | 0.87 |
| 20 | 0.1 | 0.55 (27 above) | 0.70 | 0.93, width **12.4** | 0.85 |
| 35 | 0.003 | 0.72 (17 above) | 0.82 | 0.98, width 1.27 | 0.83 |
| 35 | 0.1 | 0.70 (18 above) | 0.87 | 0.93, width 1.44 | 0.93 |

The Wilson 95% half-width at 60 tracks is about ±0.06 to ±0.12. The median bootstrap shift (median log D* − log D̂) is
−0.33 at 20 frames and −0.18 at 35, matching part A.

Findings:

* **Percentile:** undercovers by 0.23–0.40, and every miss has the true D above the interval. This reproduces Phase 3.3 under control.
* **Basic:** near nominal, but at 20 frames only because 82.5% of its upper ends exceed log D = 3, i.e. D > 20 μm²/s against a true 0.3.
  Replicates that hit the D lower bound reflect into absurd upper ends. Its coverage there is uninformative.
  At 35 frames it is both well-covering and informative.
* **BC percentile:** better than percentile, but still undercovers (0.70–0.87). Without the acceleration term
  (and with the D bound) it does not fully correct.
* **Profile:** 0.83–0.93. It also undercovers at 20 frames, with misses above (D underestimated). The profile likelihood
  inherits the same finite-sample bias, and the χ²₁ cutoff does not correct it.

## 5. Conclusion

The directed bootstrap undercoverage is a **finite-sample bias problem, compounded by the percentile method**. It is not
a simulator, numerical or coding error:

* D̂ is biased low by the σ ≥ 0 trade-off and by the drift degree of freedom, and the two interact.
* The parametric bootstrap reproduces the bias, and the percentile interval doubles it.
* At ≤ 20 frames, a non-identified fraction (D̂ at the bound) dominates.

**Consequence for reporting:** the percentile bootstrap should not be the primary interval for log D in this project.
Phase 3.3 used percentile as primary; its coverage numbers are correct as measured, but they evaluate a poor choice of interval.

## 6. Candidate remedies (not implemented; Milestone 10 decision)

* **REML (restricted likelihood):** integrates out the linear drift and removes the (m − 1)/m factor. This is a standard technique
  for linear mean parameters. It addresses source 2 only.
* **External σ** (as in Milestone 3) addresses source 1. It needs a sensitivity analysis for a misspecified σ.
* **Bias-corrected and accelerated (BCa) or studentised bootstrap, or a double (calibrated) bootstrap.** Costlier;
  they must be evaluated on held-out conditions.
* **Report the fraction of bootstrap replicates at the bound** and declare D not identified above a threshold, instead of
  publishing a basic interval of width 12.

## 7. Limitations

* One D (0.3), one Péclet (4), no gaps. In Phase 3.3 the Péclet number varied from 1 to 8.
* Part B: 60 tracks per cell, so cell coverages have ±0.06–0.12 uncertainty. Only 20 and 35 frames were tested.
* The interaction mechanism (finding 3) is an interpretation consistent with the numbers, not separately tested.
* The bootstrap literature reference is cited from standard knowledge and must be verified in the Milestone 5 literature review.

## 8. Reproduction (PowerShell, repository root)

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_m4_directed_bias.py
.\.venv\Scripts\python.exe examples\m4_directed_bias.py --out results\m4_directed_bias_check --tracks-b 60
```

Expected: 2 tests pass. The run takes about 27 min and should reproduce the CSVs in `results/m4_directed_bias_v1/` exactly (fixed seeds).
