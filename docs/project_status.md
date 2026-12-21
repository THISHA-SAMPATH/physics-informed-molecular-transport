# Project status

Project: Physics-Informed AI for Understanding Intracellular Molecular Transport.
Last updated: 2026-12-21. Synthetic benchmark only; no experimental data analysed yet.

## Current state

* Branch `main`, in sync with `origin/main` at `24e5329` (Phase 3.3 v2.1 and Milestone 2 code).
  History was rewritten by the user to remove attribution lines: `d99bc75` (benchmark source, was
  `20db374`) and `3fd58f0` (report v2, was `7f32c6e`), same trees. `CLAUDE.md` is untracked and stays outside research commits.
* Historical Phase 3.3 run at `D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200` is
  unmodified (summary files keep their original 2026-12-21 15:17 timestamps).
* Test suite (pytest, local Python 3.12.4, 2026-12-21 after Milestone 3): 263 passed, 1 skipped, 0 failed (35 subtests).

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Repository and research-state audit | Done 2026-12-21 |
| 1 | Finalise Phase 3.3 reporting | Done 2026-12-21 (`24e5329`) |
| 2 | Profile-likelihood numerical failures (14 tracks) | Done 2026-12-21; code in `24e5329`, final docs and a sampling fix uncommitted |
| 3 | Confined undercoverage investigation | Diagnosis done 2026-12-21 (pilot scale), uncommitted |
| 4 | Directed bootstrap uncertainty investigation | Not started |
| 5 | Literature review and research gap | Not started (earlier partial review: `docs/milestone2/01_literature_review_and_gap.md`) |
| 6 | Experimental dataset identification | Not started |
| 7–17 | Ingestion, real-data analysis, baselines, contribution, implementation, ablation, validation, interpretation, manuscript, repository package, UTRIP materials | Not started |

## Milestone 1 record (2026-12-21)

Completed:
* Audit of state against the master prompt. Discrepancies found: the reporting commit had
  already been made and pushed as `7f32c6e` (since rewritten locally as `3fd58f0`) (the prompt said it was pending). Test counts differ between runners: pytest gives
  252 passed and 1 skipped; the report commit message records 251 passed and 2 skipped.
* All report numbers recomputed by a separate script that does not use `interval_reporting.py`:
  category counts and coverage for all 12 class × method cells, the common subset and the confined
  noise breakdown agree exactly.
* Fisher at-bound claim verified from the archived identifiability run: all 179 directed at-bound tracks are
  "ill_conditioned", median SE(log D) 19,158.
* Figures revised (v2.1): sample sizes, low-count markers, units, Figure 5. Tables unchanged (byte-identical).
* `docs/experiment_registry.md` and this file created.

Files changed (uncommitted): `examples/report_phase3_3_intervals.py`,
`docs/phase3_3/phase3_3_interval_report_v2.md`, `docs/experiment_registry.md`, `docs/project_status.md`.
Generated (git-ignored): `results/phase3_3_report_v2_1/`.

## Outstanding scientific problems

1. Confined profile coverage 0.412 under high noise (0.10–0.24 at 10–35 frames); 275 of 298
   misses have the true D below the interval. Cause unknown.
2. Directed percentile bootstrap undercoverage; consistent with downward estimator bias plus bound
   effects, not yet tested directly.
3. Profile-likelihood failures: resolved in Milestone 2 (mechanism reproduced; robust profiler added).
4. Confined percentile bootstrap covers well on the common subset (0.944), which a simple bias
   argument does not predict. Unexplained.
5. Earlier classification results (CNN 0.533 accuracy; some classical baselines near 1.0) are unverified and
   possibly affected by shortcuts; not re-audited yet.

## Milestone 2 record (2026-12-21)

Report: `docs/milestone2_profile/profile_likelihood_fix.md`.

* 8 of the 11 upper-end failures reproduced locally. In all 8 the logged evaluations show the
  mechanism: `brentq` re-evaluated the inner bracket end from a different warm start, reached a lower local optimum below the cutoff, and the sign change was lost.
* The 3 confined "non-identifiable" failures were numerical as well; corrected, they give legitimate
  confidence sets (2 open at the bound, 1 closed), all covering the truth.
* New `profile_interval_robust` (path-consistent, cached evaluations). On the 14 tracks: 14/14 ok, 13 cover. On 60 controls:
  no status change, max end change 5.7e-4.
* Corrected Phase 3.3 profile coverage (versioned): not computable 14 → 0; coverage changes ≤ 0.0007.
  The confined undercoverage is not a numerical-failure artefact.

Committed in `24e5329`: `src/evaluation/profile_robust.py`, `tests/test_profile_robust.py`, both fixtures,
`examples/diagnose_profile_failures.py`, and a first version of `examples/compare_profile_robust.py`.
Uncommitted: the control-sampling fix in `examples/compare_profile_robust.py` (pandas 3 dropped the grouping columns
in `groupby().apply`; the first run crashed before writing results; the reported results come from the fixed version),
`examples/phase3_3_profile_corrected_coverage.py`, `docs/milestone2_profile/profile_likelihood_fix.md`, and updates to this file and the registry.
Outputs (git-ignored): `results/milestone2_profile_diagnostics_v1/`, `results/milestone2_profile_comparison_v1/`,
`results/phase3_3_profile_corrected_v1/`.

## Decisions needed from the user

* Approval to commit the remaining Milestone 2 files listed above (`CLAUDE.md` excluded).

## Milestone 3 record (2026-12-21)

Report: `docs/milestone3_confined/confined_undercoverage.md`.

* The simulator and the likelihood agree term by term; a Monte Carlo test confirms it. There is no model mismatch.
* Cause: aliasing between localisation noise and fast confinement. At high reduced noise the MLE explains white noise as fast
  OU (κ̂Δt about 2.5, σ̂ towards 0), which inflates D̂. Wilks calibration fails, and the true D lies below the interval.
* Pilot (`results/m3_confined_pilot_v1/`): coverage 0.02–0.98 at x = 3, near nominal at x = 0.03. Fixing σ (oracle)
  restores 0.86–0.98. Track length and κΔt both matter; they are confounded in the benchmark through κ = κT/T.
* Every fit's likelihood is at least that of the true parameters: the problem is statistical, not numerical.
* Remedies are listed but not implemented (Milestone 10 decision).

Committed in `faff151` (report then a theory-only draft). Uncommitted: the completed report, this file, and the registry.

## Next actions (Milestone 4: directed bootstrap uncertainty)

1. Re-read the Phase 3.3 directed bootstrap results: open-interval share, percentile vs basic behaviour, and the at-bound ill-conditioned tracks (179).
2. Determine whether bootstrap failures come from at-bound refits (D → 1e-6) in high-Péclet, short tracks.
3. Smallest controlled check, analogous to Milestone 3: crossed Péclet × n × x, comparing the bootstrap with the profile.

## Active processes

None started by Claude.
