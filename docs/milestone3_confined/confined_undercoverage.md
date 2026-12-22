# Milestone 3 — Why profile intervals for log D undercover on confined tracks

> **Correction (2026-12-22).** The profiler used for the tables below ended some intervals too early
> (`docs/milestone10_contribution/profiler_defect.md`). All 2,700 intervals were recomputed on the same tracks with the global
> search (`results/m3_confined_global_v1/`). Use the corrected table here. Sections 4 and 5 are kept as the original record.

### Corrected coverage (50 tracks per cell)

| x | κΔt | n | full | σ known | κ known |
|---|---|---|---|---|---|
| 0.03 | 0.03 | 10 / 35 / 120 | 0.92 / 0.98 / 0.98 | 0.92 / 0.96 / 0.96 | 0.74 / 0.94 / 0.94 |
| 0.03 | 0.3 | 10 / 35 / 120 | 0.92 / 0.98 / 0.96 | 0.88 / 1.00 / 0.96 | 0.84 / 0.96 / 0.98 |
| 0.03 | 1 | 10 / 35 / 120 | 0.98 / 0.98 / 0.96 | 0.98 / 0.92 / 0.98 | 0.98 / 0.98 / 1.00 |
| 3 | 0.03 | 10 / 35 / 120 | 0.68 / 0.86 / 0.98 | 0.90 / 0.94 / 0.96 | 0.80 / 0.98 / 0.96 |
| 3 | 0.3 | 10 / 35 / 120 | 0.64 / 0.58 / 0.72 | 0.96 / 0.92 / 0.98 | 0.96 / 0.88 / 0.92 |
| 3 | 1 | 10 / 35 / 120 | 0.56 / 0.16 / 0.08 | 0.98 / 0.86 / 0.92 | 0.98 / 0.92 / 0.88 |

Pooled, old → corrected: full 0.654 → 0.773 [0.745, 0.799]; κ known 0.868 → 0.924; σ known 0.944 → 0.943.

What changes:

* Part of the reported undercoverage was numerical. Finding 5 and the conclusion that it was "not a numerical failure" were too strong.
* The main conclusion stands. Undercoverage remains at high noise, almost always with the true D below the interval
  (184 below, 20 above, pooled), and fixing σ removes most of it.
* Counting ends set by the κ bound as open leaves 501 of 900 closed `full` intervals, with coverage 0.884. The rule was
  chosen after seeing data of this kind, so this is not a validation.

Status: diagnosis complete (pilot scale, 50 tracks per cell). Synthetic data only. No method change has been made.

## 1. The observation

Phase 3.3 (B200 run): the coverage of the 95% profile interval for log D on confined tracks was 0.751
(computed intervals), versus 0.93 for Brownian tracks. Undercoverage is concentrated at high
reduced noise x = σ²/(D Δt) ∈ [1, 10] and short tracks. In 275 of the 298 misses, the true D lies
**below** the interval: D is overestimated.

## 2. Models side by side (term by term)

Simulator (`simulate_confined_ou`, `apply_localization_noise`; benchmark v2):

* X₀ = a, the confinement centre; deterministic, the same for all tracks.
* X_{k+1} = a + e^{−κΔt}(X_k − a) + η_k, with η_k ~ N(0, (D/κ)(1 − e^{−2κΔt}) I₂). This is the exact OU transition.
* Y_k = X_k + ε_k, with ε_k ~ N(0, σ² I₂) i.i.d. and independent of X.
* κ = κT / T, where T = (n − 1)Δt and κT ~ logU(3, 30). D ~ logU(0.05, 1) μm²/s, Δt = 0.05 s, x ~ logU(range).

Likelihood (`ou_increment_moments`, `gaussian_loglik`):

* Observed increments ΔY_k = Y_k − Y_{k−1}, with times τ measured from the first observation.
* Cov(ΔY) = A C A^T + σ² B. Here C_{jk} = (D/κ) e^{−κ|τ_j−τ_k|}(1 − e^{−2κ min(τ_j,τ_k)}) is the OU
  position covariance given X₀, and B = A A^T is the covariance of differenced unit white noise.
* Mean: (X₀ − a)(e^{−κτ_k} − e^{−κτ_{k−1}}). The coefficient (X₀ − a) is profiled out by GLS, per axis.

Agreement:

* Every term matches: the same transition and the same additive noise model. Conditioning on X₀ is exact because the simulator starts at a fixed X₀.
* The likelihood does not use X₀ = a. Leaving it free costs one degree of freedom per axis but introduces no bias.
* Checked numerically: `tests/test_m3_confined_identifiability.py` compares the empirical increment covariance of 20,000 simulated tracks with the model, within 5 standard errors.
* Conclusion: a simulator–likelihood mismatch is ruled out.

## 3. Mechanism: aliasing between localisation noise and fast confinement

Let ρ = e^{−κΔt}.

* **ρ → 1 (κΔt ≪ 1):** OU increments are Brownian, with covariance 2DΔt I. Localisation noise has the
  structure σ²B, with negative lag-1 correlation. The two are separable, and D is identifiable as in the Brownian case.
* **ρ → 0 (κΔt ≫ 1):** after the first frame, positions are nearly independent with variance D/κ.
  The OU increment covariance → (D/κ)(B − e₁e₁^T): the same shape as localisation noise, except for
  the first increment. The likelihood then depends, to first order, only on σ² + D/κ, plus a weak
  signal from the first increment and from O(ρ) terms. Along this ridge D and κ can grow together
  (D/κ fixed) while σ shrinks.
* Both limits are verified numerically in `tests/test_m3_confined_identifiability.py`.

The aliasing is strongest when σ² is comparable to D/κ, i.e. when the static noise is as large as the confinement
plateau.

Archive evidence (Phase 3.3 high-noise confined tracks; truth regenerated from the archived seeds):

* On missed tracks the fitted σ collapses towards its lower bound: median log(σ̂/σ) = −8.75.
* D̂ and κ̂ are inflated together: median log errors +2.48 and +1.76; correlation of the log errors 0.88.
* Tracks whose interval covers the truth have nearly unbiased σ̂ (median −0.04).
* Coverage recovers with length (0.22, 0.12, 0.28, 0.65, 0.94 at 10, 20, 35, 60, 120 frames).

The benchmark ties κ to the track duration (κ = κT/T), so κΔt = κT/(n − 1). Short tracks therefore also have
large κΔt: in this benchmark, track length and the aliasing parameter are confounded. The controlled experiment below separates them.

## 4. Controlled experiment

Script: `examples/m3_confined_ablation.py`. Output: `results/m3_confined_pilot_v1/` (`tracks.csv`, `summary.csv`,
`config.json`, `provenance.json`, `run.log`).

Design:

* Tracks come from the project's own OU simulator and noise model. Fixed: D = 0.3 μm²/s, Δt = 0.05 s, no gaps, X₀ = a.
* Fully crossed factors: n ∈ {10, 35, 120} frames; x ∈ {0.03, 3}; κΔt ∈ {0.03, 0.3, 1}. 50 tracks per cell, seed 20261222.
* Three interval variants per track, each with its own restricted MLE, all using `profile_interval_robust`:
  * `full`: σ and κ free, as in Phase 3.3.
  * `sigma_known`: σ fixed at its true value.
  * `kappa_known`: κ fixed at its true value.
* The two "known" variants are diagnostic oracles, not proposed methods.
* Runtime: 31 min on the laptop. All 2,700 intervals were computed (status ok).

Coverage of the 95% profile interval for log D. In brackets: misses with the true D below the interval / above it.
With 50 tracks the Wilson 95% half-width is about ±0.06 near 0.95 and ±0.12 near 0.5.

| x | κΔt | n | full | σ known | κ known |
|---|---|---|---|---|---|
| 0.03 | 0.03 | 10 / 35 / 120 | 0.86 / 0.96 / 0.98 | 0.92 / 0.96 / 0.96 | 0.74 / 0.94 / 0.94 |
| 0.03 | 0.3 | 10 / 35 / 120 | 0.86 / 0.98 / 0.86 | 0.88 / 1.00 / 0.96 | 0.84 / 0.96 / 0.96 |
| 0.03 | 1 | 10 / 35 / 120 | 0.96 / 0.90 / 0.96 | 0.98 / 0.92 / 0.98 | 0.98 / 0.98 / 1.00 |
| 3 | 0.03 | 10 / 35 / 120 | **0.20** (38/2) / 0.74 (12/1) / 0.98 | 0.90 / 0.94 / 0.96 | 0.80 / 0.98 / 0.96 |
| 3 | 0.3 | 10 / 35 / 120 | **0.20** (40/0) / **0.24** (36/2) / 0.76 (11/1) | 0.96 / 0.92 / 0.98 | 0.88 / 0.88 / 0.92 |
| 3 | 1 | 10 / 35 / 120 | **0.08** (46/0) / **0.02** (46/3) / **0.24** (35/3) | 0.98 / 0.86 / 0.94 | 0.22 / 0.76 / 0.88 |

Pooled over cells: full 0.654, κ known 0.868, σ known 0.944.

Findings:

1. **Low noise (x = 0.03):** coverage is close to nominal in every cell. The model and the interval are sound when
   localisation noise is small relative to the diffusive step.
2. **High noise (x = 3):** coverage collapses, and almost every miss has the true D *below* the interval, as in Phase 3.3.
   At fixed length coverage falls with κΔt (n = 120: 0.98 → 0.76 → 0.24); at fixed κΔt it rises with n.
   Both factors matter. In the benchmark they are confounded through κ = κT/T.
3. **Fixing σ restores coverage** in every cell (0.86–0.98). Fixing κ helps much less where κΔt is large (0.22 at n = 10, κΔt = 1).
   The missing information is the separation of static noise from the confinement plateau.
4. With σ known, many short high-noise intervals become *open* (for example 47 of 50 at n = 10, κΔt = 0.3). D is then
   honestly reported as not bounded, instead of confidently overestimated.
5. **The misses are statistical, not numerical.** On all 900 high-noise `full` fits the maximised likelihood is
   at least the likelihood at the true parameters. On missed tracks the median gain is 3.76 log-likelihood units, the median fitted
   κ̂Δt is 2.5 (true values 0.03–1), and in 21% σ̂ reaches its lower bound. The fit chooses the aliased branch:
   it explains white localisation noise as fast confinement, which forces D̂ = κ̂ × plateau upward.
   This happens even when the true κΔt = 0.03 (n = 10): κ is a free parameter, so the aliased branch is available whatever the true κ.
6. The χ²₁ calibration of the profile likelihood ratio (Wilks) fails here. The parameter lies near a non-identified ridge,
   σ near its boundary of 0, and n is small, so standard asymptotics do not apply.
   This is a known limitation of likelihood-ratio intervals in boundary or weakly identified settings, not a coding error.

## 5. Conclusion

The Phase 3.3 confined undercoverage is explained by **aliasing between localisation noise and fast confinement in a
correctly specified model**. It is not a simulator–likelihood mismatch (section 2) and not a numerical failure (Milestone 2,
and finding 5). It is strongest for short tracks, large κΔt and large reduced noise.

What this does **not** show:

* Whether real SPT data are in this regime. That depends on experimental κΔt and localisation precision (Milestone 6–8).
* That any specific remedy works. The σ-known oracle shows that an independent noise estimate would help, but
  the effect of a noisy external σ estimate has not been measured.

## 6. Candidate remedies (not implemented; for Milestone 10 selection)

Each must be judged on held-out conditions, never by tuning to these cells.

* **External localisation precision.** Use σ from photon-count / PSF-fit uncertainty, which is routine in SPT, as a fixed
  value or an informative prior. The oracle gives the upper bound of this remedy. What remains to test is the sensitivity
  to misspecified σ, for example by ±20–50%.
* **Report identifiability instead of a number.** Flag tracks whose profile on (σ², D/κ) shows a ridge and report D as not
  identified. This agrees with the existing Fisher-identifiability policy.
* **Calibrated intervals.** Parametric-bootstrap calibration of the likelihood-ratio cutoff, or Bartlett-type corrections. Costly; needs validation.
* **Physical constraints** on κΔt or the plateau from independent knowledge, for example compartment size. Use only with a documented source.

## 7. Limitations of this investigation

* 50 tracks per cell: cell coverages carry about ±0.06–0.13 uncertainty. The qualitative pattern is large relative to that.
* One D value (0.3), no gaps, X₀ at the centre. Gaps and other D values are expected to behave the same way at
  equal reduced noise and κΔt, but this has not been tested.
* The archive-level evidence (section 3) used ground truth (κ, σ) regenerated from the archived seeds. The regenerated D was checked against the archived log D.
* The hypothesis in the script docstring was written before the run. Its prediction that coverage is near nominal when the true κΔt is small was wrong for short tracks (finding 5).

## 8. Reproduction (PowerShell, repository root)

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_m3_confined_identifiability.py
.\.venv\Scripts\python.exe examples\m3_confined_ablation.py --out results\m3_confined_pilot_check --lengths 10 35 120 --reduced-noise 0.03 3.0 --kappa-dt 0.03 0.3 1.0 --tracks-per-cell 50
```

Expected: 4 tests pass; the second command takes about 30 min and should reproduce `summary.csv` exactly (fixed seeds).
