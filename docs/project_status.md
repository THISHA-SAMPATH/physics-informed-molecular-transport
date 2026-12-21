# Project status

Project: Physics-Informed AI for Understanding Intracellular Molecular Transport.
Last updated: 2026-12-21. Synthetic benchmark only; no experimental data analysed yet.

## Current state

* Branch `main`. Local history: `d99bc75` (benchmark source) and `3fd58f0` (report v2). These are
  the user's rewrites of `20db374` and `7f32c6e` (same trees, attribution line removed from the
  messages). `origin/main` still has the original two commits, so local `main` is 2 ahead and 2 behind;
  publishing the rewrite needs a force-push, which is the user's decision. The v2.1 figure and report
  edits are in `stash@{0}`. `CLAUDE.md` is untracked and stays outside research commits.
* Historical Phase 3.3 run at `D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200` is
  unmodified (summary files keep their original 2026-12-21 15:17 timestamps).
* Test suite (pytest, local Python 3.12.4): 252 passed, 1 skipped, 0 failed.

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Repository and research-state audit | Done 2026-12-21 |
| 1 | Finalise Phase 3.3 reporting | Done pending commit of v2.1 figure revision and these status files |
| 2 | Profile-likelihood numerical failures (11 tracks) | Next |
| 3 | Confined undercoverage investigation | Not started |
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
3. 11 profile-likelihood upper-endpoint failures; warm-start/bracketing mechanism is a hypothesis
   (earlier replay evidence not archived).
4. Confined percentile bootstrap covers well on the common subset (0.944), which a simple bias
   argument does not predict. Unexplained.
5. Earlier classification results (CNN 0.533 accuracy; some classical baselines near 1.0) are unverified and
   possibly affected by shortcuts; not re-audited yet.

## Decisions needed from the user

* Approval to commit the Milestone 1 revision (4 files listed above; `CLAUDE.md` excluded).

## Next actions (Milestone 2)

1. Load the 11 failed tracks: regenerate their increments from the benchmark archive via the same path as the runner.
2. Reproduce one failure with the committed `profile_interval`; log every profiler evaluation
   (psi, nuisance start, optimum, log-likelihood) to test the warm-start hypothesis directly.
3. Write the regression test before changing code; add a corrected profiler alongside the original.
4. Compare with a dense-grid profile; rerun only the affected tracks plus controls, into a new versioned directory.

## Active processes

None started by Claude.
