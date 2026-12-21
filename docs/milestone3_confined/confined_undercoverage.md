# Milestone 3 — Why profile intervals for log D undercover on confined tracks

Status: in progress (draft). Synthetic data only.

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

(Pilot results are pending.)
