# Feature Extraction and Statistical Baselines

This document defines the mathematical methods, trajectory-level features, physical assumptions, and evaluation protocol implemented in `src/features/` and `src/baselines/`.

All methods operate exclusively on observable trajectory coordinates (`track_id`, `frame`, `x`, `y`, and optional `time`). Ground-truth simulation labels and hidden parameters are never used as model inputs.

---

## 1. Mean Squared Displacement (`src/features/msd.py`)

### Time-Averaged MSD (TAMSD)
For a single trajectory with sorted discrete integer frames $f_0 < f_1 < \dots < f_{N-1}$ and 2D coordinates $\mathbf{r}(f_i) = (x_i, y_i)$, the time-averaged MSD at frame lag $m \ge 1$ is:

$$\text{MSD}(m) = \frac{1}{|\mathcal{P}(m)|} \sum_{(i, j) \in \mathcal{P}(m)} \|\mathbf{r}(f_j) - \mathbf{r}(f_i)\|^2$$

where $\mathcal{P}(m) = \{(i, j) : f_j - f_i = m\}$.

- **Frame gaps:** Missing frames are **not** interpolated; pairs only contribute when both endpoints are observed.
- **Physical time:** Lag times $\tau_m = m\,\Delta t$ are populated only when explicit `dt` or uniform `time` column metadata is available; otherwise `lag_time` remains `NaN`.
- **Pair counts:** Every lag reports `num_pairs = |\mathcal{P}(m)|`, sample standard deviation, and SEM across contributing pairs.

### Pair-Weighted Ensemble MSD (EMSD)
Across $M$ trajectories of potentially unequal lengths:

$$\text{EMSD}(m) = \frac{\sum_{p=1}^M \sum_{(i,j) \in \mathcal{P}_p(m)} \|\mathbf{r}_p(f_j) - \mathbf{r}_p(f_i)\|^2}{\sum_{p=1}^M |\mathcal{P}_p(m)|}$$

Every valid displacement pair receives equal weight rather than treating short and long tracks as equally informative.

### MSD Diagnostics
- Emits warnings when MSD contains zero or negative values, or fewer than 3 positive lag points.
- Log-log plots exclude non-positive lags with a warning and **do not** treat a straight line on a log-log plot as proof of a specific biological transport mechanism.

---

## 2. Diffusion Coefficient Estimation (`src/features/diffusion.py`)

For 2D isotropic Brownian motion, $\text{MSD}(\tau) = 4 D \tau$.

1. **MSD Linear-Fit Estimator (`estimate_diffusion_msd_linear`):**
   - Fits $\text{MSD}(\tau) = 4 D \tau + c$ (default `include_intercept=True`) over initial lags using weighted least squares (weighted by `num_pairs`) and reports $\hat{D} = \text{slope} / 4$, standard error, and 95% $t$-interval.
   - Including intercept $c \approx 4\sigma_{\text{loc}}^2$ separates static localization noise variance from diffusivity on noisy observations, whereas `include_intercept=False` enforces zero intercept for noiseless simulations.
2. **Consecutive Displacement Estimator (`estimate_diffusion_displacement`):**
   - Computes $\hat{D}_{\text{disp}} = \frac{1}{4 K \Delta t} \sum_{k=1}^K \|\Delta \mathbf{r}_k\|^2$ over consecutive steps ($\Delta f = 1$).
   - Does not subtract localization error and is therefore biased upward under localization noise.

**Restrictions & Assumptions:**
- Refuses to estimate $D$ if no valid physical time scale (`dt` or uniform `time`) is provided.
- Warns if unit strings (`coordinate_units`, `time_units`) are unspecified or if applied to non-Brownian regimes (confined, directed, anomalous, switching).
- Tracks explicitly whether input coordinates are `noisy_observations` or `noiseless_simulation`.

---

## 3. Anomalous Diffusion Analysis (`src/features/anomalous_diffusion.py`)

Fits the empirical power law $\text{MSD}(\tau) \approx K_\alpha \tau^\alpha$ via linear regression in log-log space:

$$\ln \text{MSD}(\tau) = \ln K_\alpha + \alpha \ln \tau$$

Reports $\alpha$, $K_\alpha$, standard error of $\alpha$, $R^2$, log-space RMSE, and time basis (`physical_time` vs `frame_index`). Emits explicit warnings for:
- Short tracks / fewer than `min_usable_lags` positive lags.
- Short-lag localization-noise dominance.
- Poor log-log linearity ($R^2 < 0.75$ or high residual error), indicating a single power law does not describe the MSD (e.g., confinement crossover or switching).

**Physical Distinction:** $\alpha$ measures empirical MSD scaling only; distinct mechanisms (such as CTRW vs. fractional Brownian motion) can produce identical $\alpha$ values while differing in ergodicity, aging, and step distributions.

---

## 4. Trajectory-Level Features (`src/features/trajectory_features.py`, `directionality.py`, `feature_extraction.py`)

| Feature | Definition & Units | Edge-Case Behavior |
| --- | --- | --- |
| `num_observations` | Observation count $N$ | Always $\ge 1$ |
| `frame_span`, `num_missing_frames` | $f_{N-1} - f_0 + 1$ and missing frame count | `0` missing for 1-obs track |
| `track_duration` | $t_{N-1} - t_0$ (physical time units) | `NaN` if $N < 2$ or no time scale |
| `path_length` | $\sum \|\Delta \mathbf{r}_i\|$ (coord units) | `0.0` if $N = 1$ |
| `net_displacement` | $\|\mathbf{r}_{N-1} - \mathbf{r}_0\|$ (coord units) | `0.0` if $N = 1$ |
| `mean_step_length`, `median_step_length`, `std_step_length` | Consecutive-frame ($\Delta f = 1$) step length stats (coord units) | `NaN` if $< 1$ consecutive pair (`std`: $< 2$ pairs) |
| `mean_squared_step_displacement` | Mean $\|\Delta \mathbf{r}_i\|^2$ over consecutive ($\Delta f = 1$) steps (coord$^2$) | `NaN` if $< 1$ consecutive pair |
| `radius_of_gyration` | $\sqrt{\frac{1}{N}\sum \|\mathbf{r}_k - \bar{\mathbf{r}}\|^2}$ (coord units) | `0.0` if $N = 1$ |
| `net_to_rg_ratio` | `net_displacement / radius_of_gyration` | `NaN` if $R_g = 0$ or $N < 2$ |
| `trajectory_efficiency` | `net_displacement / path_length` $\in [0, 1]$ | `NaN` if `path_length == 0` |
| `mean_speed` | `path_length / track_duration` | `NaN` if no physical time or duration $\le 0$ |
| `directional_persistence` | Mean $\cos\theta_i$ across contiguous non-zero steps | `NaN` if no valid adjacent pairs |
| `mean_turning_angle`, `std_turning_angle` | Mean and std of unsigned turning angle $\theta_i \in [0, \pi]$ | `NaN` if insufficient valid pairs |
| `displacement_autocorrelation_lag1` | Uncentered normalized $\langle \Delta \mathbf{r}_i \cdot \Delta \mathbf{r}_{i+1} \rangle$ over contiguous pairs | `NaN` if $< 2$ pairs or zero steps |
| `zero_step_fraction` | Fraction of consecutive ($\Delta f = 1$) steps with $\|\Delta \mathbf{r}_i\| = 0$ | `NaN` if $< 1$ consecutive pair |
| `anomalous_exponent_alpha`, `anomalous_k_alpha`, `anomalous_fit_r2`, `anomalous_fit_rmse_log` | Per-track log-log MSD fit metrics | `NaN` if $< 2$ positive lags |

Undefined features remain `NaN` rather than being replaced by arbitrary constants during extraction.

---

## 5. Statistical and ML Baselines (`src/baselines/`)

### Rule-Based Baseline (`rules.py`)
Assigns coarse approximate statistical labels (`brownian_like`, `directed_like`, `confined_like`, `anomalous_or_ambiguous`) using configurable `RuleThresholds` on `num_observations`, $\alpha$, log-log $R^2$, `trajectory_efficiency`, `directional_persistence`, and `zero_step_fraction`. These labels are approximate statistical summaries, not biological conclusions.

### Classical ML Baselines (`classical_ml.py`)
- **Models:** `RandomForestClassifier` and RBF-kernel `SVC` (`scikit-learn`).
- **Preprocessing Pipeline:** Median imputation (`SimpleImputer(strategy="median")`) and standardization (`StandardScaler`, used in SVM) fitted **strictly on training data**, after removing columns that are entirely `NaN` in the training fold.
- **Leakage Prevention:**
  - `FORBIDDEN_LEAKAGE_COLUMNS` explicitly blocks `track_id`, `motion_model`, simulation parameters, and true coordinates from entering `X`.
  - `split_trajectories_train_test` splits strictly by unique `track_id` (verified disjointness between train and test `track_id`s), with stratification across tracks when class counts allow.

### Evaluation Protocol (`evaluation.py`)
- Reports class-wise precision, recall, F1, support, macro-F1, balanced accuracy, accuracy, class distribution, and labeled confusion matrix.
- Supports both in-distribution trajectory-split evaluation and out-of-distribution evaluation under shifted physical parameter ranges (`evaluate_domain_shift_generalization`), without tuning hyperparameters on test sets.
