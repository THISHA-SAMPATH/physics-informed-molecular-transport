# Project status

Project: Physics-Informed AI for Understanding Intracellular Molecular Transport.
Last updated: 2026-12-23.

**Now:** the main study is reliable comparison of groups of tracks. The confirmation run is done (`docs/group_comparison/results.md`): counting tracks misleads in 26 of 26 conditions, counting movies is safe, planning from other laboratories' data fails. The tool `sptcompare` implements the safe test. Next: short summary, talk preparation, paper. The sections below are the history of earlier work.

## Current state

* Branch `main`, in sync with `origin/main` at `24e5329` (Phase 3.3 v2.1 and Milestone 2 code).
  History was rewritten by the user to remove attribution lines: `d99bc75` (benchmark source, was
  `20db374`) and `3fd58f0` (report v2, was `7f32c6e`), same trees. `CLAUDE.md` is untracked and stays outside research commits.
* Historical Phase 3.3 run at `D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200` is
  unmodified (summary files keep their original 2026-12-21 15:17 timestamps).
* Test suite (pytest, local Python 3.12.4, 2026-12-21 after Milestone 12 Kaggle prep): 290 passed, 1 skipped, 0 failed (35 subtests).

## Milestones

| # | Milestone | Status |
|---|---|---|
| 0 | Repository and research-state audit | Done 2026-12-21 |
| 1 | Finalise Phase 3.3 reporting | Done 2026-12-21 (`24e5329`) |
| 2 | Profile-likelihood numerical failures (14 tracks) | Done 2026-12-21 (`24e5329`, `aa81b01`) |
| 3 | Confined undercoverage investigation | Diagnosis done 2026-12-21 (pilot scale); `faff151`, `e14a4d4` |
| 4 | Directed bootstrap uncertainty investigation | Diagnosis done 2026-12-21 (`5baec0b`) |
| 5 | Literature review and research gap | Done 2026-12-21 (targeted, not systematic): `docs/literature_review.md` (`5baec0b`) |
| 6 | Experimental dataset identification | Done 2026-12-21 (metadata only): `docs/dataset_inventory.md` (`5baec0b`) |
| 7 | Real-data ingestion | Done 2026-12-21 (Spot-On NLS + H2B, ExpA) (`42dae06`) |
| 8 | Real-data analysis | Done 2026-12-21 for Spot-On (negative result) (`42dae06`) |
| 9 | Fair baselines | Defined in the spec (§4); run with the development grid |
| 10 | Select the contribution | Done 2026-12-21: user chose A (identifiability-aware, coverage-validated D intervals); spec `docs/milestone10_contribution/method_specification.md` (`18107ef`) |
| 11 | Implementation | Core module, blur simulator, grid runner and summariser tested; smoke run done; Kaggle setup (`18107ef`) |
| 12 | Ablations | Done 2026-12-23 on the development grid, with bootstrap baselines: `docs/milestone10_contribution/dev_grid_v2.md` |
| 13 | Independent validation | Done 2026-12-23: S1 and S2 passed, S3 not supported overall; `docs/milestone13_confirmation/confirmation_results.md` |
| 14–16 | Interpretation, manuscript, repository package | Not started; experiments E1–E4 come first |
| 17 | UTRIP materials | Dropped by the user 2026-12-23 |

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

Files changed: `examples/report_phase3_3_intervals.py`,
`docs/phase3_3/phase3_3_interval_report_v2.md`, `docs/experiment_registry.md`, `docs/project_status.md` (committed in `24e5329`).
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
Committed in `aa81b01`: the control-sampling fix in `examples/compare_profile_robust.py` (pandas 3 dropped the grouping columns
in `groupby().apply`; the first run crashed before writing results; the reported results come from the fixed version),
`examples/phase3_3_profile_corrected_coverage.py`, `docs/milestone2_profile/profile_likelihood_fix.md`, and updates to this file and the registry.
Outputs (git-ignored): `results/milestone2_profile_diagnostics_v1/`, `results/milestone2_profile_comparison_v1/`,
`results/phase3_3_profile_corrected_v1/`.

## Decisions needed from the user

* Commit Milestone 4 and Milestone 5 files (`CLAUDE.md` excluded).
* The untracked file `h origin main` (stray `git log` output) is the user's to delete or keep.

## Milestone 3 record (2026-12-21)

Report: `docs/milestone3_confined/confined_undercoverage.md`.

* The simulator and the likelihood agree term by term; a Monte Carlo test confirms it. There is no model mismatch.
* Cause: aliasing between localisation noise and fast confinement. At high reduced noise the MLE explains white noise as fast
  OU (κ̂Δt about 2.5, σ̂ towards 0), which inflates D̂. Wilks calibration fails, and the true D lies below the interval.
* Pilot (`results/m3_confined_pilot_v1/`): coverage 0.02–0.98 at x = 3, near nominal at x = 0.03. Fixing σ (oracle)
  restores 0.86–0.98. Track length and κΔt both matter; they are confounded in the benchmark through κ = κT/T.
* Every fit's likelihood is at least that of the true parameters: the problem is statistical, not numerical.
* Remedies are listed but not implemented (Milestone 10 decision).

Committed in `faff151` (code, tests, draft) and `e14a4d4` (completed report).

## Milestone 4 record (2026-12-21)

Report: `docs/milestone4_directed/directed_bootstrap_bias.md`.

* The directed D-hat is biased low through (1) the sigma >= 0 trade-off, (2) the drift degree of freedom ((m-1)/m, tested
  exactly) and (3) their interaction. At <= 20 frames many fits are non-identified (D at the bound).
* The parametric bootstrap reproduces the bias; the percentile interval doubles it (coverage 0.55-0.72, all misses above).
  The basic interval covers, but is uninformative at 20 frames (median width ~12.5 in log D). BC percentile 0.70-0.87.
* Consequence: percentile should not be the primary log D interval. Remedies (REML, external sigma, BCa or calibrated
  bootstrap, at-bound reporting) are listed but not implemented.

Uncommitted: `examples/m4_directed_bias.py`, `tests/test_m4_directed_bias.py`,
`docs/milestone4_directed/directed_bootstrap_bias.md`, plus this file and the registry.

## Decision coming at Milestone 10

Milestones 2-4 show that the interval problems all come from identifiability and finite-sample bias in noise-aware
mechanistic likelihoods (sigma vs D, sigma vs fast confinement, drift dof). A candidate contribution is a
physics-based identifiability and calibration layer: REML or an external sigma, plus explicit non-identified reporting.
This needs the literature review (Milestone 5) before any decision.

## Milestone 5 record (2026-12-21)

Report: `docs/literature_review.md`, which extends `docs/milestone2/01_literature_review_and_gap.md`.

* 13 new references (R20–R32) with verification status: 8 V, 4 P, 1 U (never cite U).
* Full-text check: Calderon 2013 (noisy OU bias correction) and Hoze & Holcman 2015 (OU estimators with noise)
  report point bias only. Neither reports interval coverage or the noise/confinement aliasing ridge.
* M2–M4 findings are not new in kind (bias, REML, percentile failure, boundary LR are established).
* New candidate gap G5: identifiability-aware, coverage-validated intervals for D. It is the best-supported
  direction so far, but no novelty claim can be made without a systematic search.

## Milestone 6 record (2026-12-21)

Report: `docs/dataset_inventory.md`. No downloads.

* D1 Spot-On (Zenodo 834781, CC BY 4.0): nuclear-protein spaSPT; CSV in µm; ~100 Hz plus a frame-rate series. No
  localisation precision; unit of `t` to be checked.
* D2 vesicles (Zenodo 7905013, CC BY 4.0): HeLa vesicle transport at ~60 ms; TrackMate XML; 1.17 GB single file; algorithmic labels only.
* D3 peroxisomes (De Rossi et al. 2017): data availability not established; parked.

## Milestone 7 record (2026-12-21)

Report: `docs/milestone7_ingestion/spoton_ingestion.md`. Data are in `data/raw/spoton_834781/v1/` (md5-verified, git-ignored).

* Loader `src/data/spoton.py` with 4 tests; t = frame/100 Hz checked on all rows of 158 files.
* Median track length is 1; about 55k H2B and 17k NLS tracks have >= 10 points.
* **Motion-blur signature in NLS:** MSD(1) falls and the lag-1 covariance rises (and turns positive) as excitation lengthens;
  H2B is stable. The current likelihoods have no blur term and are misspecified for fast molecules.

## Milestone 8 record (2026-12-21)

Report: `docs/milestone8_realdata/spoton_blur_consistency.md`.

* Blur model verified from the Berglund 2010 full text (NIST copy). R = tau/(6 dt) for a pulse and the gapped-track
  generalisation were derived and tested. `src/physics/motion_blur.py`, 4 tests.
* **Negative result:** the blur-invariant CVE D for NLS still falls about 40% with excitation length; the implied noise grows.
  Blur does not explain the excitation dependence.
* Track-length selection changes NLS D about 3.5x (>= 3 vs >= 10 points). Population D on these data is selection-dominated.
* Spot-On nuclear data are a poor match to the 2D transport question; D2 (vesicles) is the better real-data test.

## Milestone 10–11 record (2026-12-21)

* Direction A chosen by the user. Specification with pre-registered success criteria S1–S4:
  `docs/milestone10_contribution/method_specification.md`.
* `src/uncertainty/identifiable_intervals.py`: REML (Harville form), sigma modes free / known / external, blur
  (Brownian and directed), path-consistent profiler, identifiability categories. `tests/test_identifiable_intervals.py`: 8 tests.
  * REML equals the error-contrast likelihood exactly.
  * It removes the drift bias (E[D_REML] = D with sigma known; REML/ML = m/(m-1)).
  * The plain spec reproduces `profile_interval_robust` to 1e-5.

## Milestone 11–12 smoke run (2026-12-21)

`docs/milestone10_contribution/dev_grid_smoke.md`: 360-cell runner, 7 methods on identical tracks, resumable shards.
The smoke run (2 tracks/cell, `results/m12_dev_grid_smoke_v1/`) is a pipeline check only; it reproduces the Milestone 3 confined pattern.
Cost: 7.8 CPU-s per track, 78 CPU-h for 100 tracks/cell (about 26 h on the laptop with 3 workers).

## Profile-interval defect: fixed 2026-12-22

`docs/milestone10_contribution/profiler_defect.md`. The engine is replaced, spec amendment A1 is written, and the Phase 3.3 and Milestone 3-4 intervals
are recomputed. Corrected Phase 3.3 coverage: Brownian 0.942, directed 0.837, confined 0.861.

## Next actions

1. Development grid **v2**: done 2026-12-22, `results/m12_dev_grid_v2/`, write-up `docs/milestone10_contribution/dev_grid_v2.md`.
2. Bootstrap baselines: done 2026-12-23, `results/m12_bootstrap_v1/`, compared in `docs/milestone10_contribution/dev_grid_v2.md`.
3. Confirmation grid: run once and scored 2026-12-23, `docs/milestone13_confirmation/confirmation_results.md`. S1 and S2 passed; S3 is not supported overall.
   The method and these scores are final: any later method change needs a new version and new confirmation data.
4. D2 download (1.17 GB): still pending approval.
5. Literature search 2026-12-23: `docs/literature_search/README.md`. **Coverage of D intervals was already reported for long tracks (Ling et al. 2022)**; the claim is narrowed to
   short tracks, confinement and explicit not-identified output.
6. E1 (wrong or unknown motion type): designed 2026-12-23, `docs/e1_motion_type/specification.md`; runner, scorer and 12 tests written, timing pilot done.
   Frozen, run once and scored 2026-12-23: `docs/e1_motion_type/results.md`. BIC selection fails; the union rule passes, mostly because it includes the confined model.
   Open weakness: confident answers on CTRW and D-switching tracks. 
7. E2 (equal-information competitors): designed 2026-12-23, `docs/e2_competitors/specification.md`; code, 10 tests and timing pilot done. Approved and frozen 2026-12-23. Run and scored once 2026-12-23: `docs/e2_competitors/results.md`.
   **The profile interval is not the best method overall**: Wald is better for directed and Bayes for confined motion when the noise is measured. With unknown noise (secondary) the profile does best. The paper's contribution is the coverage study, not the interval.
8. E5 (tracks from simulated video): designed 2026-12-23 at the user's request, `docs/e5_video/specification.md`; code, 9 tests and pilot done. Approved, frozen, run and scored once 2026-12-23: `docs/e5_video/results.md`.
   **The main criterion failed**: coverage 0.90 to 0.93 in sparse and 0.80 to 0.86 in crowded videos. No reliability claim from video. One recorded change after the freeze (empty video, D1).
   Cause found on new practice videos (exploratory): overlapping spots, `docs/e5_diagnosis/results.md`.
9. Real data (user decision 2026-12-23: before the paper): `docs/real_data/plan.md`. R1 and R2 data downloaded and checked (`structure.md`); rules approved 2026-12-23. Code (`examples/real_run.py`, `real_score.py`), tests and track cutting done. One rule changed before the freeze (20 ms wait after a trap jump, not 5 ms). The change was approved and the code frozen 2026-12-23 (`docs/real_data/code_freeze.json`); run started locally (`results/real_data_v1/`), stopped at the user's request after 30 of 320 pieces; the other 290 ran on Kaggle. **Scored once 2026-12-23: `docs/real_data/results.md`.**
   Known D (trapped bead): all methods pass at low noise, none at high noise (x = 2). Cells: consistent in yeast, too narrow in HeLa; D changes along tracks in all four groups. R3 and R4 not started.
   HeLa diagnosis (exploratory), `docs/real_diagnosis/results.md`: the motion does not fit the models (uneven step sizes and directional memory); removing both removes the excess. Exact mechanism only partly identified.
   **Main direction since 2026-12-23 (user decision): reliable comparison of groups**, `docs/group_comparison/gap.md`. Go; Scopus list screened; run done 2026-12-23. The warning (`docs/motion_warning/pilot.md`) is useful per movie or group, not per track.
   New code must stay outside `src`, because the freezes cover every file there.
   Later experiments: `docs/next_experiments_plan.md`. The user decided on 2026-12-23 not to apply to UTRIP, so Milestone 17 is dropped.

## Active processes

None started by Claude.
