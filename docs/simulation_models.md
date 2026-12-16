# Synthetic Trajectory Simulation Models

This document specifies the mathematical models, parameter conventions, assumptions, and limitations implemented in `src/simulation/` for generating synthetic 2D single-particle tracking (SPT) trajectories.

All simulated datasets are **synthetic mathematical models** used for controlled benchmarking and methodology testing. They do **not** represent experimental biological observations or validate biological hypotheses.

---

## Coordinate, Time, and Initialization Conventions

- Trajectories are sampled on a uniform discrete frame grid $k \in \{0, 1, \dots, N-1\}$ with observation timestamps $t_k = k\,\Delta t$, where $\Delta t > 0$ is the configured frame interval (`dt`).
- Spatial positions $\mathbf{r}_k = (x_k, y_k)$ use generic length units $L$ and time units $T$ unless explicit `coordinate_units` and `time_units` metadata are specified by the user.
- **Deterministic initialization:** All five motion mechanisms initialize at the explicitly configured `initial_position` $\mathbf{r}_0 = (x_0, y_0)$ at $k = 0$ ($t = 0$). Stationary equilibrium initialization is **not** performed automatically (for example, confined OU starts at $\mathbf{r}_0$ rather than sampling $\mathcal{N}(\boldsymbol{\mu}, \frac{D}{\kappa} I_2)$, and CTRW starts as an ordinary renewal at $t = 0$ rather than an aged equilibrium renewal).
- True simulated trajectories $\mathbf{r}^{\text{true}}_k$ are stored separately from noisy observed coordinates $\mathbf{r}^{\text{obs}}_k$ and mechanism ground-truth labels.

---

## 1. Motion Mechanisms

### A. Brownian Diffusion (`brownian`)

**Model:** 2D isotropic memoryless random walk with zero drift.

At each step $\Delta t$, coordinate increments are drawn independently:
$$\Delta x_k \sim \mathcal{N}(0, 2 D \Delta t), \qquad \Delta y_k \sim \mathcal{N}(0, 2 D \Delta t)$$
$$\mathbf{r}_{k+1} = \mathbf{r}_k + (\Delta x_k, \Delta y_k)$$

- **Parameters:**
  - `diffusion_coefficient` ($D > 0$, units $L^2 / T$)
  - `dt` ($\Delta t > 0$, units $T$)
  - `num_observations` ($N \ge 1$)
  - `initial_position` ($\mathbf{r}_0 = (x_0, y_0)$, units $L$)
- **Theoretical ensemble MSD (2D):** $\langle \|\mathbf{r}(t) - \mathbf{r}(0)\|^2 \rangle = 4 D t$ (scaling exponent $\alpha = 1$).
- **Assumptions:** Homogeneous, unbounded medium; Gaussian uncorrelated increments; constant $D$.

---

### B. Directed Motion (`directed`)

**Model:** 2D Brownian diffusion superposed with constant deterministic drift velocity $\mathbf{v} = (v \cos\theta,\, v \sin\theta)$.

$$\Delta x_k = v \cos(\theta)\,\Delta t + \eta_{x,k}, \qquad \Delta y_k = v \sin(\theta)\,\Delta t + \eta_{y,k}$$
$$\eta_{x,k}, \eta_{y,k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 2 D \Delta t)$$

- **Parameters:**
  - `diffusion_coefficient` ($D \ge 0$, units $L^2 / T$)
  - `velocity` ($v \ge 0$, units $L / T$)
  - `direction_angle` ($\theta \in \mathbb{R}$, radians)
  - `dt`, `num_observations`, `initial_position`
- **Theoretical ensemble MSD (2D):** $\langle \|\mathbf{r}(t) - \mathbf{r}(0)\|^2 \rangle = 4 D t + (v t)^2$.
- **Assumptions:** Constant drift magnitude and orientation over the full observation window, additive with isotropic diffusion.

---

### C. Confined Diffusion — 2D Ornstein–Uhlenbeck Process (`confined`)

**Model:** 2D Ornstein–Uhlenbeck (OU) process representing diffusion in a harmonic restoring potential centered at $\boldsymbol{\mu} = (c_x, c_y)$:
$$d\mathbf{r}(t) = -\kappa \bigl(\mathbf{r}(t) - \boldsymbol{\mu}\bigr)\,dt + \sqrt{2 D}\,d\mathbf{W}(t)$$

Because the linear SDE has an exact Gaussian transition kernel, the simulator uses the exact discrete-time update (avoiding Euler–Maruyama time-step bias):
$$\mathbf{r}_{k+1} \mid \mathbf{r}_k \sim \mathcal{N}\!\left(\boldsymbol{\mu} + e^{-\kappa \Delta t}(\mathbf{r}_k - \boldsymbol{\mu}),\; \sigma_{\text{OU}}^2 I_2\right)$$
$$\sigma_{\text{OU}}^2 = \frac{D}{\kappa}\left(1 - e^{-2\kappa \Delta t}\right)$$

- **Parameters:**
  - `diffusion_coefficient` ($D > 0$, units $L^2 / T$)
  - `confinement_strength` ($\kappa > 0$, relaxation rate in units $T^{-1}$)
  - `confinement_center` ($\boldsymbol{\mu} = (c_x, c_y)$, units $L$)
  - `dt`, `num_observations`, `initial_position`
- **Characteristic Spatial Scale & Stationary Distribution:**
  - As $t \to \infty$, $\mathbf{r}(t)$ converges to $\mathcal{N}(\boldsymbol{\mu},\, \sigma_{\text{eq}}^2 I_2)$ with stationary variance per coordinate $\sigma_{\text{eq}}^2 = D / \kappa$.
  - The characteristic confinement length scale per axis is:
    $$\ell_c = \sqrt{\frac{D}{\kappa}}$$
  - Stronger confinement ($\kappa \uparrow$) or lower diffusivity ($D \downarrow$) shrinks the equilibrium spatial extent $\ell_c$, while $\kappa \to 0^+$ smoothly recovers free Brownian diffusion ($\sigma_{\text{OU}}^2 \to 2 D \Delta t$).
- **Assumptions:** Soft harmonic restoring force (not a hard reflecting geometric boundary); isotropic confinement strength along $x$ and $y$; deterministic initialization at `initial_position` (so when starting at $\mathbf{r}_0$, positional variance relaxes from $0$ as $\frac{D}{\kappa}(1 - e^{-2\kappa t})$ rather than starting in stationary equilibrium).

---

### D. Subdiffusion — Continuous-Time Random Walk (`subdiffusion_ctrw`)

**Explicit Mechanism:** This simulator implements a **Continuous-Time Random Walk (CTRW)** with heavy-tailed power-law waiting times and symmetric Gaussian spatial jumps. CTRW is **one specific physical mechanism** for subdiffusion and is **not** equivalent to all subdiffusive processes (for example, fractional Brownian motion or obstructed diffusion on a percolation cluster).

Between jumps, the particle remains stationary for a random waiting time $\tau$ drawn from a Pareto Type I distribution with survival function:
$$P(\tau > t) = \left(\frac{\tau_0}{t}\right)^{\alpha}, \qquad t \ge \tau_0, \qquad 0 < \alpha < 1$$
implemented via `tau = min_waiting_time * (1.0 + rng.pareto(alpha))`. At each jump time $T_m = \sum_{j=1}^m \tau_j$, the particle executes an instantaneous 2D displacement:
$$\Delta \mathbf{r}_m \sim \mathcal{N}(0, \sigma_{\text{jump}}^2 I_2)$$
The continuous-time position $\mathbf{r}(t) = \mathbf{r}_0 + \sum_{m: T_m \le t} \Delta \mathbf{r}_m$ is sampled at discrete frame times $t_k = k \Delta t$.

- **Parameters:**
  - `waiting_time_exponent` ($\alpha \in (0, 1)$, dimensionless)
  - `min_waiting_time` ($\tau_0 > 0$, units $T$)
  - `jump_scale` ($\sigma_{\text{jump}} > 0$, per-axis jump standard deviation in units $L$)
  - `dt`, `num_observations`, `initial_position`
- **Theoretical Scaling & Mathematical Assumptions:**
  - For $0 < \alpha < 1$, the mean waiting time $\mathbb{E}[\tau]$ diverges, producing subdiffusive ensemble MSD scaling $\langle \|\mathbf{r}(t) - \mathbf{r}(0)\|^2 \rangle \propto t^{\alpha}$.
  - Assumes instantaneous jumps, independence between waiting times and jump lengths, and finite jump variance ($2 \sigma_{\text{jump}}^2$).
- **CTRW-Specific Limitations:**
  - Exhibits **aging** (dependence on measurement start time) and **weak ergodicity breaking** (time-averaged MSD along single finite trajectories differs systematically from ensemble-averaged MSD and can exhibit linear apparent scaling punctuated by long immobilized periods).
  - Real biological crowding often involves viscoelastic memory (e.g., fBM) or geometric obstacles, which behave differently from pure CTRW trapping.

---

### E. State-Switching Motion (`switching`)

**Model:** Discrete-time Markov chain switching across $K \ge 2$ configured motion states (e.g., `"diffusive"` using `brownian` and `"directed"` using `directed`, or `"confined"`).

At frame $0$, initial state $S_0$ is drawn from `initial_probabilities` (uniform if unspecified). For each interval $k \to k+1$:
1. The spatial step $\mathbf{r}_{k+1} - \mathbf{r}_k$ is generated using the physical update rule and parameters of active state $S_k$.
2. The next state $S_{k+1}$ is sampled from row $S_k$ of the row-stochastic transition matrix $P$ ($P_{ij} = \mathbb{P}(S_{k+1} = j \mid S_k = i)$).

A continuous-time transition rate matrix $Q$ can be converted to $P(\Delta t) = \exp(Q \Delta t)$ via `transition_matrix_from_rates`.

- **Parameters:**
  - `states`: sequence of $\ge 2$ `SwitchingStateSpec` definitions (`name`, `motion_type`, state-specific parameters)
  - `transition_matrix`: $K \times K$ row-stochastic probability matrix
  - `initial_probabilities`: optional length-$K$ probability vector
  - `dt`, `num_observations`, `initial_position`
- **Ground Truth & State-Label Semantics:** `state_labels` has length $N$ (one label per observation frame $k \in \{0, \dots, N-1\}$) and follows an **outgoing-step convention**: `state_labels[k]` is the active motion state governing the displacement $\mathbf{r}_{k+1} - \mathbf{r}_k$ over $[t_k, t_{k+1})$ for $0 \le k \le N-2$. The final entry `state_labels[N-1]` is the terminal Markov state sampled after the last step at $t_{N-1}$ and does not govern an observed step within the $N$-frame window. All state labels, `transition_matrix`, and `state_definitions` are stored exclusively in ground-truth metadata.
- **Assumptions & Limitations:** Memoryless (Markovian) switching synchronized to discrete frame steps $\Delta t$; ignores intra-frame state transitions.

---

## 2. Measurement Model: Gaussian Localization Noise

Optional additive localization noise models finite spatial localization precision in microscopy and is **a measurement model, not a transport mechanism**:

$$\mathbf{r}^{\text{obs}}_k = \mathbf{r}^{\text{true}}_k + \boldsymbol{\varepsilon}_k, \qquad \boldsymbol{\varepsilon}_k \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\text{loc}}^2 I_2)$$

- Controlled by `localization_noise_std` ($\sigma_{\text{loc}} \ge 0$, units $L$).
- True noiseless positions $\mathbf{r}^{\text{true}}_k$ are preserved inside `TrackGroundTruth.true_positions` while `observed_trajectories` contains only $(\text{track\_id}, \text{frame}, x, y, \text{time})$.
- **Statistical Consequences:**
  - Observed coordinates satisfy $\text{Var}(\varepsilon_{k,x}) = \text{Var}(\varepsilon_{k,y}) = \sigma_{\text{loc}}^2$ independently across frames.
  - Because errors at different frames are independent, $\text{MSD}^{\text{obs}}(\tau) = \text{MSD}^{\text{true}}(\tau) + 4\sigma_{\text{loc}}^2$ at every lag $\tau \ge \Delta t$.
  - Consecutive step noise differences $\Delta\boldsymbol{\varepsilon}_k = \boldsymbol{\varepsilon}_{k+1} - \boldsymbol{\varepsilon}_k$ share $-\boldsymbol{\varepsilon}_{k+1}$, inducing an analytical lag-1 step autocorrelation of $-0.5$ when the underlying particle is stationary (such as during CTRW waiting intervals) and eliminating exact zero-length observed steps (`displacement == 0.0`).
- **Limitation:** Does not model camera exposure motion blur (dynamic error), anisotropic axial errors, heteroscedastic photon-count noise, or missed detections/blinking.

---

## 3. Comparison of Mechanisms

| Mechanism | Key Parameters | Typical Trajectory Signature | Ensemble MSD Growth | Ergodicity / Stationarity |
| --- | --- | --- | --- | --- |
| Brownian | $D$ | Unbiased isotropic random walk | $\propto t$ | Stationary increments |
| Directed | $D, v, \theta$ | Drift biased along $\theta$ with diffusion noise | $4Dt + v^2 t^2$ | Stationary increments |
| Confined (OU) | $D, \kappa, \boldsymbol{\mu}$ | Fluctuates within radius $\sim \sqrt{D/\kappa}$ around $\boldsymbol{\mu}$ | Saturates at $\frac{4D}{\kappa}$ (equilibrium) | Stationary equilibrium distribution |
| Subdiffusion (CTRW) | $\alpha, \tau_0, \sigma_{\text{jump}}$ | Discrete jumps separated by heavy-tailed pauses | $\propto t^{\alpha}$ ($0 < \alpha < 1$) | Non-stationary (aging, weak ergodicity breaking) |
| Switching | State specs, $P$ | Segments alternating between distinct regimes | Regime-dependent | Piecewise Markovian |

---

## 4. Limitations of Simulated Trajectories and Value of Synthetic Ground Truth

**General Limitations:**
- Idealized parametric physics omits cellular heterogeneity, obstacle geometry, hydrodynamic interactions, optical PSF/motion blur, and tracking linking errors.
- Synthetic trajectories therefore cannot establish biological validity.

**Why Synthetic Ground Truth Is Essential:**
- Experimental SPT datasets rarely possess exact known underlying mechanisms, true diffusion coefficients, or exact transition frame indices.
- Synthetic ground truth allows controlled evaluation of short-track limits, localization-noise sensitivity, parameter identifiability, and out-of-distribution generalization before testing on experimental data.
