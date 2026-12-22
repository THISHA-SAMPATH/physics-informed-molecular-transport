# Milestone 10 — Method specification: identifiability-aware, coverage-validated intervals for D

Status: **specification, approved direction (user choice A, 2026-12-21).** Written before any results of the method
exist. The success criteria in §7 are fixed here and must not be changed after the confirmation run.

## 1. Scientific role

Question: for a single SPT track, can we report an uncertainty interval for the diffusion coefficient D that
(i) achieves its nominal coverage in the regimes where D is identified, and (ii) states explicitly, from the
data alone, when D is not identified, instead of reporting a confident but wrong interval?

Why it is needed (project evidence):

* Profile intervals for confined tracks undercover at high noise because localisation noise and fast confinement alias (M3).
* Directed D̂ is biased low (σ boundary + drift dof), and the percentile bootstrap doubles the bias (M4).
* Blur makes c = σ² − 2DRΔt negative for fast molecules, so a σ ≥ 0 model is biased (M8, simulation).
* Real-data population estimates are selection-dominated (M8). The method is therefore claimed per track,
  *conditional on the selected track*, never as an unbiased population estimator.

What kind of contribution it is: statistical inference built on explicit mechanistic (physical) models.
It is **not** physics-informed deep learning, and must not be described as such. Each component is established in
the literature (R2, R3, R21–R27). The claimed contribution is the combination plus a systematic coverage validation,
pending a systematic literature search (M5 limitation).

## 2. Observation and motion models (per axis; x and y independent; units µm, s)

Observed increments Δ_k = Y_{k+1} − Y_k between kept frames, with time gaps δ_k = g_k Δt (g_k ≥ 1 frames).

| Model | Mean | Covariance |
|---|---|---|
| Brownian | 0 | diag(2Dδ) + c B |
| Directed | v δ | diag(2Dδ) + c B |
| Confined (OU, κ) | (X₀ − a) h(κ) | A C(D, κ) Aᵀ + σ² B |

* c = σ² − 2DRΔt.
* R is the motion-blur coefficient, known from the acquisition (R = τ/(6Δt) for a rectangular pulse τ).
* B is the differenced-white-noise matrix (2 on the diagonal, −1 off it).
* C is the OU position covariance given X₀; h(κ)_k = e^{−κτ_{k+1}} − e^{−κτ_k}.
* Blur for the OU model is **not supported** in v1: Berglund's result is for Brownian motion, and an OU blur derivation is not verified.

Variables and units:

| Symbol | Meaning | Unit |
|---|---|---|
| D | diffusion coefficient | µm² s⁻¹ |
| σ | static localisation noise SD per axis | µm |
| κ | OU relaxation rate | s⁻¹ |
| v | drift velocity | µm s⁻¹ |
| Δt | frame interval | s |
| R | blur coefficient | dimensionless, [0, 1/4] |

Assumptions:

* Gaussian increments.
* Constant parameters within a track.
* Isotropy.
* Independent axes.
* Static noise i.i.d. across frames.
* Same illumination profile in every frame.
* Model class known or selected beforehand. Model selection is out of scope for v1, and misclassification is evaluated separately.

## 3. Components

1. **REML for linear mean parameters.** For drift v (and the OU offset), use the restricted likelihood
   l_R = l_ML(β̂) − ½ log|HᵀΣ⁻¹H| + ½ log|HᵀH| (Harville form; Patterson & Thompson 1971, R27).
   For the directed model H = δ is fixed, and REML removes the (m − 1)/m bias exactly when σ is known.
   For the OU model H = h(κ) depends on κ, so REML there is **experimental**; it is kept only if the ablation supports it.
2. **σ information**, three modes:
   * (a) free, σ ∈ [σ_min, σ_max];
   * (b) known σ;
   * (c) external σ with uncertainty: add the penalty −½[(log σ − log σ_ext)/s]² (the external measurement treated as independent data).
   Mode (c) with misspecified σ_ext (×0.5, ×0.8, ×1.25, ×2) is part of the evaluation.
3. **Blur:** the covariance uses c = σ² − 2DRΔt with the acquisition's R. Brownian and directed models only.
4. **Robust profile likelihood** for ψ = log D: the path-consistent cached profiler (M2) with cutoff χ²₁(0.95)/2.
5. **Identifiability-aware output.** Each track gets one of:
   * `identified`: a closed interval inside the D bounds;
   * `bounded_one_side`: open at one bound; a one-sided bound is reported;
   * `not_identified`: open at both bounds, or flat;
   * `not_computable`.
   Point estimates are reported only for `identified`.

## 4. Competing methods (same tracks, same truth)

* Fisher/Wald interval on log D from the ML fit (σ free, no REML, no blur).
* Percentile and basic parametric bootstrap (M4 implementation, B = 200).
* Plain profile likelihood (σ free, no REML, no blur): the Phase 3.3 setting with the robust profiler.
* CVE point estimate (Vestergaard 2014, R3), as a point-estimate comparator only. No CVE interval is implemented,
  because its published variance formula was not verified.

## 5. Ablations

Full method minus one component at a time: −REML, −σ information (mode a instead of b/c), −blur (R = 0 when the truth has R > 0),
−robust profiler (original profiler), −identifiability reporting (treat open intervals as reported intervals).

## 6. Validation design

* **Development grid** (used to debug and to choose nothing else):
  * n ∈ {10, 20, 35, 60, 120};
  * x = σ²/(DΔt) ∈ {0.01, 0.1, 1, 3};
  * confined κΔt ∈ {0.03, 0.3, 1};
  * directed Pe ∈ {1, 4};
  * gaps ∈ {none, 20% missing};
  * R ∈ {0, 1/6}.
* **Confirmation grid** (run once, after the code is frozen): interleaved values n ∈ {15, 45, 90}, x ∈ {0.03, 0.3, 2},
  κΔt ∈ {0.1, 0.6}, Pe ∈ {2}, D drawn log-uniform in [0.05, 1], with new seeds. **Interpolation** only, labelled as such.
* **Extrapolation set** (reported separately): n = 200; x = 10; κΔt = 3; R = 0.25.
* Truth is used only for scoring. The estimator sees only observable increments, Δt, R and (in modes b/c) σ_ext.
* Real data, consistency only:
  * D2 vesicles: identifiability-category rates against track length;
  * Spot-On H2B: stability of σ under mode (a).

## 7. Pre-registered success criteria (confirmation grid)

* **S1:** coverage of `identified` intervals has a Wilson 95% CI that contains 0.95 or lies above it, in ≥ 90% of cells with
  ≥ 100 identified tracks. This is checked for each model class and σ mode (b) and (c with the correct σ_ext).
* **S2:** in the regimes where M3/M4 found failures (x ≥ 1 with κΔt ≥ 0.3 for confined; n ≤ 35 for directed), the full method
  has higher coverage than the plain profile, with a non-overlapping cell-pooled Wilson CI.
* **S3:** the `not_identified` rate increases with x and κΔt and decreases with n (Spearman, cell level), as theory predicts.
* **S4:** all failing cells are reported. If S1 fails, the claim is restricted to the regimes where it holds.

Not claimed in any case: biological validity, population-level D, or superiority over Bayesian/HMM tools that were not run.

## 8. Compute

About 0.2–1 s per profile. The development grid needs about 10⁵ profiles, i.e. hours on the laptop for one variant.
Plan: develop locally on small samples, then run the full development and confirmation grids on Google Colab (free tier),
with a cost and time estimate given before each run.

## 9. Amendment A1 (2026-12-22, before any confirmation-grid data exist)

Reason: defects found in the development run (`profiler_defect.md`). The success criteria S1-S4 are unchanged.

1. **Search (replaces §3.4).** The cached local profiler is replaced by a global search over (log D, log kappa, log sigma)
   (`src/uncertainty/global_profile.py`). The cutoff is unchanged. The interval is the hull of the likelihood region.
2. **Kappa-bound rule (extends §3.5).** If an interval end is reached only because kappa is at its upper bound, that end counts as open
   (`open_at_kappa_bound`) and is set to the D bound. Reason: as kappa grows the data constrain only D/kappa, so an upper end there
   comes from our bound and not from the data. More confined tracks will be `bounded_one_side` than before.
3. **Wald baseline (§4).** Uses the analytic Fisher information and the Phase 3.3 rules instead of finite differences. An interval wider than
   the allowed D range counts as `not_identified`.
4. **Ablations (§5).** "-robust profiler" is dropped, because the old profiler is defective. The v1 output documents its effect.
5. **Reporting.** Coverage over `identified` intervals is always shown with coverage over all reported intervals and the share of
   each category, so that labelling more tracks as open cannot pass for better coverage.

The rule in item 2 was prompted by development data. That is what the development grid is for; it can only be judged on
the confirmation grid.

## 10. Amendment A2 (2026-12-22, before any confirmation-grid data and before the v2 development results)

The success criteria S1-S4 are unchanged. This fills in details that §4-6 left open.

1. **Confirmation grid.** The values of §6, crossed with gaps {none, 20% missing} for every class and R {0, 1/6} for Brownian and directed
   tracks: 108 cells, 300 tracks each. Seed 20261231. A cell enters S1 only if it has at least 100 `identified` intervals, as §7 states.
   The number of excluded cells is reported.
2. **Extrapolation set.** 16 cells, one factor outside the range at a time, reported separately and never used for S1-S3.
3. **R = 0.25.** A rectangular shutter reaches at most R = 1/6. R = 1/4 is simulated as half of the light at the start and half at the end of
   the frame. A test checks its increment covariance against the model.
4. **Code freeze.** `examples/m12_confirmation_grid.py` refuses to run unless a freeze file matches the hash of every source file.
   The crash check used a different seed, and its output is not confirmation data.
5. **Bootstrap baselines.** Percentile and basic intervals (B = 200) on 54 development cells (no gaps, no blur, n in {10, 35, 120},
   x in {0.1, 1, 3}), first 40 tracks of each cell. This is a subset because of cost. They are compared with the other methods on the same tracks and pooled by class,
   since 40 tracks are too few for conclusions about single cells. The bootstrap is not part of the confirmation run.
6. **Scoring.** `examples/m13_evaluate_criteria.py` was written before any confirmation data. It fixes what §7 left open: S2 uses confined cells with
   x = 2 and kappa*dt = 0.6 and directed cells with n = 15, pooled; S3 needs the expected sign with one-sided p < 0.05, and a constant
   rate counts as not supported.
7. **Freeze scope (added 2026-12-22, after the v2 development results, before any confirmation data).** The freeze list was widened from 10 files to all of `src`,
   the runners and the scoring code (61 files). No method, criterion or grid value changed.
