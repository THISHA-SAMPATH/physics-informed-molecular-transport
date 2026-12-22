# Profiler defect found during the Milestone 12 development run (2026-12-22)

Status: **fixed 2026-12-22** in `src/uncertainty/global_profile.py` (spec amendment A1). Affected results were recomputed in new folders
(see "Recomputed results"). The original outputs are kept.

## How it was found

Ten tracks of cell 251 were recomputed locally as a control for a repaired cell. The tracks were identical, but two profile
intervals differed from the Kaggle output by about 0.3 in log D, although both runs had the same maximum likelihood.

## Defect 1: the inner optimisation stalls (numerical)

At each trial log D the nuisance parameters (kappa, sigma) are re-optimised by L-BFGS-B from the fitted value and from
neighbouring solutions. Where the likelihood is flat it can stop at a poor point, so the profile is too low and the
search ends the interval too early.

Example: cell 251, track 7, `full_known`. Brute force over kappa gives [-1.69, 3.32]; the code gave [-1.33, 3.32]. The true value
is -1.356, so a covered track was scored as a miss.

An end point is flagged wrong if some feasible nuisance value there has a log-likelihood more than 0.02 above the cutoff.
That proves the point belongs inside the interval, given the maximum used.

Merged v1 output (random sample, maximum = the stored `l_hat`):

| Class | Method | Lower end wrong | Upper end wrong | n |
|---|---|---|---|---|
| confined | plain | 0.50 | 0.00 | 141 |
| confined | abl_sigmafree | 0.41 | 0.13 | 141 |
| confined | full_known | 0.01 | 0.12 | 141 |
| confined | full_ext | 0.00 | 0.14 | 141 |
| directed | plain | 0.31 | 0.00 | 58 |
| directed | abl_sigmafree | 0.21 | 0.00 | 58 |
| directed | full_known, full_ext | 0.00 | 0.00 | 58 |
| brownian | plain, abl_sigmafree | 0.33 | 0.00 | 18 |

Committed profilers on 58 fresh tracks (maximum = best of the fit and a grid over log D). `profile_interval` and
`profile_interval_robust` gave the same rates:

| Class | Lower end wrong | Coverage, code | Coverage, brute force | n |
|---|---|---|---|---|
| confined | 0.54 | 0.63 | 0.78 | 41 |
| directed | 0.21 | 0.71 | 0.71 | 14 |
| brownian | 0.33 | 1.00 | 1.00 | 3 |

These samples are small and do not replace a rerun. They suggest that part, but not all, of the reported confined undercoverage is
numerical. The kappa*dt = 0.3 cells were not in the merged chunks.

## Defect 2: "identified" can be produced by the kappa limit (conceptual)

At large kappa the data constrain only D/kappa, so the profile is flat in D and D has no upper limit. The search still
closes the interval, because kappa cannot exceed its bound of 1000 /s. In the sample, 28% of confined `full_known` upper ends have
kappa at that bound (58-92% at kappa*dt = 1). Those upper ends reflect our setting, not the data, and should not be labelled `identified`.

## Defect 3: Wald baseline

* A nearly singular information matrix could give a negative variance; this crashed cell 257 (fixed: `wald_se`).
* Fixed by using the analytic Fisher information. In v1, near-singular cases give finite-difference noise, with interval widths in the thousands that differ between
  machines and always cover the truth. Wald coverage in v1 is therefore not usable for confined tracks.

## Consequences

* `results/m12_dev_grid_v1/` is kept as a record but must not be used for coverage conclusions. It holds 359 of 360 cells (all six
  chunks; cell 257 crashed). The locally recomputed cell 257 was not merged.
* The Milestone 3 statement that the undercoverage is statistical and not numerical is only partly right. The check behind it
  (fitted likelihood >= likelihood at the truth) tests the fit, not the profile away from the fit. The aliasing mechanism itself stands.
* The Phase 3.3 profile coverages, the Milestone 2 corrected table and the Milestone 4 profile row need recomputing.

## Fix (approved by the user and implemented 2026-12-22, except the v2 grid rerun)

1. Inner optimisation: a nuisance grid plus local refinement at every trial log D, tested against brute force and for independence
   from the starting point.
2. A spec amendment, dated and before the confirmation grid: an end point with kappa at its bound counts as open.
3. Wald: analytic Fisher information, or `not_computable` above a condition-number limit.
4. Rerun the development grid as v2, and recompute the affected Phase 3.3 and Milestone 2-4 numbers in new directories.

## Recomputed results (same tracks, new intervals)

Coverage of the 95% profile interval for log D, all computable intervals:

| Source | Class | Old | Corrected | Closed only, kappa rule | Output |
|---|---|---|---|---|---|
| Phase 3.3 (1,200 per class) | Brownian | 0.932 | 0.942 | 0.946 (n = 1,107) | `results/phase3_3_profile_global_v1/` |
| Phase 3.3 | directed | 0.834 | 0.837 | 0.930 (n = 861) | same |
| Phase 3.3 | confined | 0.751 | 0.861 | 0.931 (n = 765) | same |
| Milestone 3 `full` (900) | confined | 0.654 | 0.773 | 0.884 (n = 501) | `results/m3_confined_global_v1/` |
| Milestone 4, 20 frames | directed | 0.858 | 0.850 | 0.941 | `results/m4_directed_global_v1/` |
| Milestone 4, 35 frames | directed | 0.883 | 0.883 | 0.883 | same |

* Confined, Phase 3.3, by noise (old → corrected): low 0.945 → 0.978, mid 0.895 → 0.965, high 0.412 → 0.640.
* About half of the confined shortfall in Phase 3.3 was numerical. The rest is at high noise.
* The kappa rule was chosen after seeing data of this kind. Only the confirmation grid can validate it.
* Milestone 4 used the engine before a later speed change. On 120 fits the two versions agreed within 6e-6 at the ends, with equal categories.
