# Milestone 2 — Method specification: noise-aware mechanistic likelihood features (MLF)

Status: specification written **before** implementation (Milestone 2, Part D).

Implementation:
- `src/physics/gaussian_models.py`
- `src/physics/hmm_models.py`
- `src/physics/mechanistic_features.py`

## 1. Research problem

**Problem.** Classify a short, noisy 2-D trajectory into one of five
mechanisms (Brownian, directed, confined/OU, CTRW, diffusive↔directed
switching) so that the decision rests on *motion structure* rather than on
absolute spatial scale or trajectory length. Do so robustly under
- increased localization noise,
- fewer observations,
- missing frames,
- shifted parameter ranges.

**Why existing approaches in this repository are insufficient.** The Stage A
audit showed that the feature RF depends strongly on scale features: accuracy
drops from about 0.75 to 0.64 when they are removed. In v1, diffusion-coefficient
ranges differ by class: directed 0.03–0.25 µm²/s versus Brownian
0.10–0.60 µm²/s. A classifier can therefore learn "small D ⇒ directed", which
is not a property of the mechanism. Pure likelihood model selection (R4, R5,
R7 in the literature review) avoids this but is brittle when its models are
misspecified (CTRW here). No method in the repository models localization noise
explicitly.

**What MLF does differently.** For each trajectory, each mechanistic model
family is fitted by maximum likelihood under an explicit static
localization-noise observation model. The classifier receives only
**dimensionless** statistics:
- per-step log-likelihood ratios between models;
- dimensionless parameter groups.

Absolute scales (D, σ, v) are never given to the classifier. The physics enters
through the likelihood functions: they are derived from the stochastic
differential equations of each mechanism and from the observation model.

**Terminology.** This is a *mechanistic-likelihood hybrid*: mechanistic
likelihood statistics feed a learned classifier. It is **not** a
physics-informed neural network (no PDE residual loss) and **not**
physics-constrained learning.

## 2. Inputs, outputs, units

| Item | Definition | Units |
|---|---|---|
| Input | Observed positions **y**_k ∈ ℝ² at frames f_k and times t_k, k = 0…n−1, n ≥ 3. Frames may be non-consecutive (missing observations) | µm, s |
| Increments | **d**_k = **y**_{k+1} − **y**_k, Δ_k = t_{k+1} − t_k > 0, g_k = f_{k+1} − f_k ≥ 1, m = n − 1 | µm, s, frames |
| Output (features) | Dimensionless vector **z** (§6) | dimensionless |
| Output (classifier) | Class probabilities over the 5 mechanisms | — |
| Output (diagnostic) | Per-step posterior P(directed state) for switching | — |

No ground-truth field is read. Units are those recorded in the data (µm, s for
v1) and are never inferred.

## 3. Observation and noise model (all models)

**y**_k = **x**_k + **ε**_k, with **ε**_k ~ N(0, σ² I₂) i.i.d. and independent of
the motion. Axes are independent and identically parameterized (isotropy).
There is no motion blur; this matches the simulator, which adds
static Gaussian noise to every recorded position including the first.

## 4. Mechanistic models

### M1 — Brownian (exact Gaussian)

Per axis, the true increments are N(0, 2DΔ_k). Observed increments
d = A y, with A the m×n first-difference matrix, have

  Σ₁(D, σ) = diag(2DΔ_k) + σ² B,

where B = A Aᵀ is tridiagonal: 2 on the diagonal, −1 off the diagonal. This
negative lag-1 covariance is the signature of static localization noise. The
mean is 0. Parameters: θ = (D, σ). k = 2.

### M2 — Directed: drift plus diffusion (exact Gaussian)

Mean E[d_k] = v Δ_k per axis, with v ∈ ℝ² the drift velocity in µm/s. The
covariance is Σ₁. v is profiled out by generalized least squares for each
axis a:

  v̂_a = (Δᵀ Σ⁻¹ d_a) / (Δᵀ Σ⁻¹ Δ).

Parameters: θ = (D, σ), β = v. k = 4.

### M3 — Confined: Ornstein–Uhlenbeck (exact Gaussian)

dX = −κ(X − c) dt + √(2D) dW. Conditional on the true initial position x₀,
with τ_k = t_k − t₀:

  E[x_k] = c + e^{−κτ_k}(x₀ − c),
  Cov(x_j, x_k) = (D/κ) e^{−κ|τ_j−τ_k|} (1 − e^{−2κ min(τ_j, τ_k)}).

The factor is evaluated as `−expm1(−2κ min)`, so as κ → 0 it tends to
2D min(τ_j, τ_k), recovering M1.

Increments then have:
- mean a·h_k with h_k = e^{−κτ_{k+1}} − e^{−κτ_k} and a = x₀ − c per axis.
  The center c and x₀ enter only through a, which is profiled by GLS;
- covariance Σ₃ = A (C + σ² I) Aᵀ.

Parameters: θ = (D, κ, σ), β = a. k = 5. This is exactly the simulator's
transition law (`simulate_confined_ou` uses the same exact discretisation).

### M4 — Diffusive↔directed switching (approximate HMM)

Two hidden states per step: s_k ∈ {0: diffusive, 1: directed}. Emissions, per
axis, are independent:

  d_k | s_k ~ N(μ_{s} Δ_k, 2 D_{s} Δ_k + 2 σ̂²),  with μ₀ = 0, μ₁ = v ∈ ℝ².

A gap of g_k frames is assumed to stay in one state. Transitions use the
g_k-th power of the per-frame matrix P = [[1−p₀₁, p₀₁], [p₁₀, 1−p₁₀]]. The
initial distribution is uniform.

**Approximations, stated explicitly:**
1. The MA(1) noise correlation between consecutive increments is ignored; noise
   enters only as the variance term 2σ̂². σ̂ is a plug-in, taken from the M2
   fit.
2. A state is held constant within a multi-frame gap.

Parameters: D₀, D₁, v, p₀₁, p₁₀. k = 6, plus σ̂ which is not counted.
Likelihood: forward algorithm. Fit: L-BFGS-B on transformed parameters.
**State inference:** the forward–backward posterior P(s_k = 1 | d). This is
evaluated per step against ground truth, separately from whole-trajectory
classification.

### M5 — Intermittent immobile/mobile (approximate surrogate for CTRW)

States: immobile, d_k ~ N(0, 2σ̂²); mobile, d_k ~ N(0, q g_k + 2σ̂²) per axis
(q, in µm², is the per-frame mobile displacement variance per axis; written s²
below). Markov transitions as in M4. Parameters: q, p₀₁, p₁₀. k = 3.

### M1-iid — reference for the approximate HMMs

M1-iid is Brownian motion under the *same* i.i.d. emission approximation as
M4/M5: d_k ~ N(0, 2DΔ_k + 2σ̂²) per axis, with σ̂ plugged in. Parameters: D.
k = 1. It exists because comparing an approximate (i.i.d.) HMM likelihood
directly with the exact M1 likelihood is biased. During development a CTRW
track gave ℓ̂_{M5} < ℓ̂_{M1}, because the HMMs ignore the MA(1) noise
correlation, not because of model fit.

Nesting: M4 contains M1-iid exactly (D₀ = D₁, v = 0). M5 contains it only
approximately: the immobile variance is fixed and the initial state is
uniform, which can cost up to ln 2.

**Misspecification, stated explicitly.** The simulator's CTRW has Pareto
(heavy-tailed, renewal, non-Markov) waiting times and possibly several jumps
per frame. M5 uses geometric (Markov) dwell times. Consequences:
- M5 **does not estimate the waiting-time exponent α** and is not used to.
- The time-averaged-MSD exponent from `src/features` is also **not** an
  estimator of α; the Stage A audit measured ρ = 0.32 with it.
- M5 captures only "pauses with near-zero displacement up to localization
  noise".

## 5. Inference procedure

For each track and each model:
1. Start from deterministic, moment-based initial values (no random restarts):
   - D₀ = mean |d|²/(4Δ̄);
   - σ₀² from the negative lag-1 increment covariance (floored);
   - κ₀ ∈ {0.3/T, 3/T, 30/T}, where T = t_{n−1} − t₀;
   - HMM starts: two deterministic initialisations.
2. Maximize the log-likelihood with `scipy.optimize.minimize(method="L-BFGS-B")`
   over log-parameters, within bounds:

   | Parameter | Bounds |
   |---|---|
   | D | [1e−6, 1e3] µm²/s |
   | σ | [1e−5, 10] µm |
   | κ | [1e−3, 1e3] s⁻¹ |
   | p | [1e−4, 0.5] per frame (logit) |

3. Keep the best of the starts.
4. Compute BIC_M = −2ℓ̂_M + k_M ln(2m), where 2m is the number of scalar
   increments. For the HMMs (M ∈ {M4, M5}) an *effective* likelihood and
   parameter count are used, putting them on the exact-M1 scale:

   ℓ_eff,M = ℓ̂_{M1} + (ℓ̂_M − ℓ̂_{M1-iid}),  k_eff,M = k_{M1} + (k_M − k_{M1-iid}).

   This assumes the i.i.d. approximation biases M_HMM and M1-iid equally. That
   is an approximation and is not proven.
5. Safeguards:
   - If ℓ̂_{M4} < ℓ̂_{M1-iid}, M4 is set to the nested optimum and flagged as
     non-converged (`diag_all_converged`). This is exact nesting, so a lower
     value can only be an optimizer failure.
   - M5 is never clamped (it nests only approximately).
   - In M4 the velocity is optimised in units of u = √(2D_start/Δ̄). This makes
     the optimisation equivariant under spatial rescaling, because L-BFGS-B
     finite-difference steps are absolute. Without it the scale-invariance unit
     test failed (`mlf_dll_switching` differed by up to 0.02 under y → 3y).

**Noise-unaware ablation (NU).** The same pipeline with σ fixed at 1e−5 µm
(effectively 0) in every model, and σ̂ = 1e−5 in M4/M5. σ is then not a free
parameter, so k decreases by 1 for M1–M3.

**Complexity.** Gaussian models: O(m³) per likelihood evaluation (dense
Cholesky; m ≤ 59), roughly 10²–10³ evaluations per fit. HMMs: O(m) per
evaluation.

## 6. Features z (dimensionless only)

| Feature | Definition | Why it is dimensionless |
|---|---|---|
| `mlf_dll_directed`, `mlf_dll_confined` | (ℓ̂_M − ℓ̂_{M1}) / m | Log-likelihood differences on the same data; density units cancel |
| `mlf_dll_switching`, `mlf_dll_intermittent` | (ℓ̂_M − ℓ̂_{M1-iid}) / m | Same; compared under the same i.i.d. approximation |
| `mlf_dbic_best_minus_brownian` | (min_M BIC_M − BIC_{M1}) / m | Same |
| `mlf_noise_ratio` | log₁₀(σ̂² / (D̂ Δ̄)) from M1 | Reduced localization error (R1) |
| `mlf_peclet` | log₁₀(\|v̂\|² Δ̄ / (2D̂)) from M2 | Drift vs diffusion per step |
| `mlf_kappa_T` | log₁₀(κ̂ T) from M3 | Relaxation rate × observation window |
| `mlf_sw_directed_fraction` | Mean posterior P(s = 1) (M4) | Probability |
| `mlf_sw_transition_rate` | Expected transitions per step (M4) | Count ratio |
| `mlf_sw_peclet` | log₁₀(\|v̂₁\|² Δ̄ / (2D̂₁ + 2σ̂²/Δ̄)) (M4) | Ratio of variances |
| `mlf_sw_diffusivity_ratio` | log₁₀(D̂₁/D̂₀) (M4) | Ratio |
| `mlf_int_immobile_fraction` | Mean posterior P(immobile) (M5) | Probability |
| `mlf_int_variance_ratio` | log₁₀(s²/(2σ̂²)) (M5; s² is the per-frame mobile displacement variance per axis) | Ratio of variances |
| `mlf_num_increments` | m | A count |

All log₁₀ features are clipped to [−4, 4]. Near the parameter bounds (for
example σ̂ at 1e−5 µm when localization noise is weakly identifiable) the
unclipped value is determined by the bound, not by the data. During development
values reached −7.6.

`mlf_num_increments` is included so that the classifier can condition on the
amount of evidence. It is also a potential length shortcut; the shortcut probe
in the protocol tests this. Variant `MLF−len` excludes it.

**Scale invariance (testable property).** Under a joint spatial rescaling
y → λy, all fitted D, σ², s² scale by λ² and v by λ, and every ℓ̂_M shifts by
the same constant (−2m ln λ). So **z is invariant**, up to optimizer tolerance
and the lower bounds on σ and D. This is unit-tested.

Under a shift of D alone (σ fixed), z is *not* invariant: the noise ratio and
Péclet number genuinely change. That is the physically meaningful OOD
condition in the protocol.

## 7. Classifiers and pure mechanistic selection

- **MLF-RF / MLF-SVM:** the existing `ClassicalMotionBaseline` (median
  imputer, then RF with 200 trees and balanced class weights, or RBF-SVM with
  C = 1 and a scaler) on z. Hyperparameters are copied from the existing
  baselines and **not tuned**.
- **MECH-BIC (no learning):** argmin_M BIC_M, mapped as M1 → brownian,
  M2 → directed, M3 → confined, M4 → switching, M5 → subdiffusion_ctrw.

## 8. Assumptions

1. Static i.i.d. Gaussian localization noise, the same σ on both axes.
2. Isotropic motion with independent axes.
3. Parameters constant within a track (except the M4/M5 state).
4. Initial true position unknown (profiled); OU center unknown (profiled
   through a).
5. Frame times are known exactly.

## 9. Expected advantages (hypotheses, to be tested)

- **H1:** Under a spatial-scale ×2 shift, MLF-RF accuracy is approximately
  unchanged, while the full-feature RF degrades.
- **H2:** Under added localization noise, MLF (noise-aware) degrades less than
  the noise-unaware MLF ablation and the feature RF.
- **H3:** Under missing frames, M1–M3 remain exact. Feature-based methods that
  use per-step statistics may degrade.
- **H4:** In distribution, MLF-RF is at least as accurate as the scale-reduced
  feature RF (set B). It is not expected to beat the full-feature RF, which can
  exploit the D shortcut.

## 10. Likely failure modes

- CTRW misspecification. CTRW tracks with 0 jumps are pure localization
  noise, indistinguishable from M1 with D → 0 (an irreducible ambiguity).
- Switching tracks with 0–1 transitions or a dominant state are
  indistinguishable from directed or Brownian motion.
- Short tracks (m < 10): σ and D are poorly separable; optimizers may hit
  bounds.
- Approximations (1) and (2) of M4 at high noise.
- Optimizer local optima in M3/M4; mitigated, not eliminated, by the
  deterministic multi-start.

## 11. Falsification criteria and what counts as a negative result

| Hypothesis | Falsified if (95 % bootstrap CI over tracks, paired, identical splits) |
|---|---|
| H1 | The MLF-RF accuracy drop under scale ×2 is not smaller than the full-feature RF drop |
| H2 | The noise-aware MLF advantage over the noise-unaware ablation at added noise has a CI that includes 0 |
| H3 | Under 40 % missing frames, MLF-RF degrades as much as the scale-reduced feature RF |
| H4 | MLF-RF in-distribution accuracy is below the scale-reduced feature RF with the CI excluding 0 |

**A negative result** is any of: H1–H4 falsified; MLF performing no better than
MECH-BIC (the learned stage adds nothing); or MLF gains that vanish when
`mlf_num_increments` is removed (a length shortcut). Negative results are
reported, not hidden.
