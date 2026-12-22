# Milestone 2 — Profile-likelihood numerical failures: diagnosis and correction

> **Correction (2026-12-22).** The profile-likelihood intervals reported here came from a search that could end too early.
> Corrected coverages are in `docs/milestone10_contribution/profiler_defect.md` ("Recomputed results"): Brownian 0.942, directed 0.837,
> confined 0.861. The other interval methods are not affected by this defect. The text below is the original record.

Status: complete on synthetic data. The original implementation (`profile_interval` in
`src/evaluation/profile_bootstrap.py`, commit `d99bc75`) is unchanged; the corrected version is a
separate function, `profile_interval_robust` in `src/evaluation/profile_robust.py`.

## 1. Problem

In the Phase 3.3 B200 run, the profile interval for log D was not computed for 14 of 3,600 tracks:

* 11 with a failed **upper** end: 9 directed, at 35–120 frames, and 2 Brownian, at 60 frames. All
  have Fisher status "identified".
* 3 confined tracks with a failed **lower** end. All have 10 frames, gaps, and Fisher status "non_identifiable".

The profile log-likelihood is l_p(ψ) = max over θ of l(ψ, θ), where ψ = log D and θ is the nuisance vector.
For the Brownian and directed models θ = (log σ). For the confined model θ = (log κ, log σ). Linear mean
parameters (drift v, OU centre a) are profiled out in closed form by GLS. The 95% interval is
{ψ : l_p(ψ) ≥ l̂ − χ²₁,₀.₉₅ / 2}, with χ²₁,₀.₉₅ = 3.841.

## 2. Diagnosis

Tool: `examples/diagnose_profile_failures.py`. For each track it rebuilds the observed increments
and archived estimates exactly as the Phase 3.3 runner did, with the same seeds and checks. It then
reruns the committed algorithm with every profiler evaluation logged, and computes a memoryless
multi-start dense profile (81 grid points, 8 starts per point) as an independent reference.
Output: `results/milestone2_profile_diagnostics_v1/`.

### Reproduction

| Group | Tracks | Failure reproduced locally |
|---|---:|---:|
| Upper-end failures | 11 | 8 (13030047, 18020051, 20010059, 20020053, 20030003, 21020059, 21030047, 25000049) |
| Confined lower-end failures | 3 | 0: locally 2 are open at the bound and 1 crossed |

The local environment (Python 3.12.4, SciPy 1.18.1) differs from the run environment (Python
3.13.18, SciPy 1.16.3). On 60 control tracks the local rerun of the original algorithm matched the
historical intervals to within 3e-7. Only the path-sensitive tracks behave differently, which is
itself a symptom of the defect.

### Mechanism (directly observed on all 8 reproduced failures)

The original profiler optimises θ by L-BFGS-B from two starts: a **warm start carried from the
previous evaluation** and the fitted nuisance. Each failure follows the same sequence. Example for track 13030047 (directed, 35 frames):

1. Outward search at ψ = −0.957: the warm start reaches l = 4.025 and the fitted start only 2.668.
   The higher value (4.025) is above the cutoff 3.540. The memoryless dense profile gives 4.022 there.
2. Next step, ψ = −0.387: l = 1.164, below the cutoff. A valid bracket [−0.957, −0.387] has been found.
3. `brentq` evaluates both bracket ends again. The warm start now comes from ψ = −0.387, and both
   starts reach only the lower optimum, l = 2.668, below the cutoff. The sign change has gone,
   `brentq` raises `ValueError`, and the end is recorded as "failed".

In all 8 reproduced failures, the re-evaluated inner bracket end dropped by 0.17–1.36 log-likelihood units and fell below the cutoff,
while the dense reference agreed with the first, higher value to within 0.01. Above the estimate, the dense profile
decreases monotonically on every failed track, so nothing statistical prevents an interval there.

The earlier, unarchived investigation proposed this mechanism. It is now reproduced, logged and
saved (`profile_evaluations.csv`, one row per evaluation).

## 3. Correction

`CachedProfiler` stores, for every evaluated ψ, the best (l, θ) found. A repeated evaluation
returns the stored value. A new evaluation runs L-BFGS-B from the fitted nuisance and from the
stored optima at the nearest evaluated ψ below and above it, and keeps the best.

Why this is valid and not a weakening of checks:

* Every stored value is l(ψ, θ) at an admissible θ, so it is a lower bound on the true l_p(ψ).
  Keeping the best value found can only move the estimate towards the true profile.
* Bracket ends keep the values that established the bracket, so the sign change cannot disappear
  between the search and the root-finding. The code still checks the sign change explicitly before
  calling `brentq`, and records a reason whenever an end fails.
* The cutoff, step schedule, bounds and open-at-bound rule are identical to the original.

Remaining limitation: θ is still optimised locally. If every start misses the global optimum at
some ψ, l_p is underestimated there and the interval can be too narrow. `n_multimodal` counts
evaluations whose starts disagreed by more than 1e-3. Such disagreement can come from distinct
local optima or from early stopping on a flat surface; the diagnostic does not distinguish them.

## 4. Tests

`tests/test_profile_robust.py` (7 tests, 6 subtests), using two fixture tracks from the benchmark
(`tests/fixtures/profile_failure_13030047.json`, `..._20030003.json`; synthetic, 28 and 59 increments):

* The original profiler fails on 13030047 in this environment. On a SciPy build where it does not
  fail, the test skips rather than asserting a path-dependent behaviour.
* The robust profiler returns status ok on both fixtures. At each end, an independent memoryless
  multi-start profile is above the cutoff 0.02 inside the interval and below it 0.02 outside.
* For 13030047 the recovered upper end lies in the dense-grid bracket (−0.818, −0.735) and the interval contains the true log D.
* Repeated evaluations are cached and identical, and a stored value is never worse than optimising
  from the fitted nuisance alone.
* On simulated regular Brownian and directed tracks, both algorithms give the same interval to within 1e-4.

## 5. Before/after comparison

`examples/compare_profile_robust.py`. Output: `results/milestone2_profile_comparison_v1/`. It covers
the 14 failed tracks plus 60 controls: 4 tracks per class × length cell, drawn at random from successful
tracks with seed 20261221.

| Group | n | Historical ok | Original rerun locally ok | Robust ok | Robust covers true D |
|---|---:|---:|---:|---:|---:|
| Historical failures | 14 | 0 | 6 | 14 | 13 |
| Controls | 60 | 60 | 60 | 60 | 52 (identical to historical) |

* Controls: no status changes. Largest change at either end: 5.7e-4 in log D (one directed 120-frame track).
  Coverage on the controls is identical (52/60, the same tracks).
* The 3 confined tracks: the robust result is open at the lower bound for 5020031 and 5020037 and
  crossed for 3000021; all 3 cover the true D. **This corrects the earlier description of these as
  "genuinely non-identifiable failures".** Their Fisher information is singular for D, but the profile
  gives a legitimate, mostly open, confidence set. Their failure was numerical too.
* One recovered interval misses the truth: 21030047 (directed, 60 frames), with upper end −0.543 and true −0.315.
  A 95% interval is expected to miss about 1 in 20, so one miss in 14 is not evidence of a problem.
* Runtime: median 0.14–0.23 s per track for the original and 0.17–0.19 s for the robust version, with a median of 21 profile evaluations each.

## 6. Corrected Phase 3.3 profile coverage (versioned, separate from the historical results)

`examples/phase3_3_profile_corrected_coverage.py`. Output: `results/phase3_3_profile_corrected_v1/`.
Only the 14 tracks are replaced; the others keep their historical intervals, which the controls support.

| Class | Not computable (historical → corrected) | Coverage, computed (historical → corrected) |
|---|---|---|
| Brownian | 2 → 0 | 0.9316 → 0.9317 |
| Directed | 9 → 0 | 0.8338 → 0.8342 |
| Confined | 3 → 0 | 0.7510 → 0.7517 |

The fix removes a defect without changing any Phase 3.3 conclusion. In particular, **the confined
undercoverage (Milestone 3) is not caused by profile numerical failures.**

## 7. Reproduction (PowerShell, repository root)

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_profile_robust.py
.\.venv\Scripts\python.exe examples\diagnose_profile_failures.py --zip results\archive\m3_identifiability_run1\m3_identifiability_run1-20261217T131425Z-1-001.zip --run-dir D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200 --out results\milestone2_profile_diagnostics_check
.\.venv\Scripts\python.exe examples\compare_profile_robust.py --zip results\archive\m3_identifiability_run1\m3_identifiability_run1-20261217T131425Z-1-001.zip --run-dir D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200 --out results\milestone2_profile_comparison_check
```

Measured runtime on the 8 GB laptop: 84 s (diagnostics) and 72 s (comparison). The archive ZIP is git-ignored; its
SHA-256 (927237…) is in `results/archive/m3_identifiability_run1/SHA256SUMS`.

## 8. Not done / open

* The robust profiler is not yet used by any benchmark runner. Future experiments should call
  `profile_interval_robust`; the historical runner stays as it was.
* Distinguishing true multiple optima from early stopping in the nuisance optimisation was not
  investigated (8 of 60 controls show disagreement between starts, with no effect on their intervals).
