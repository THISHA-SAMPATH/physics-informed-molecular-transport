# Experiment registry

One entry per significant experiment. Historical outputs are never overwritten; a new analysis
of old data gets a new entry and a new output directory. "Source commit" is the commit whose code
produced the outputs; where a run used uncommitted code, the recorded file hashes are given.

Entries before Phase 3.3 are listed in the backlog at the end and have not yet been registered in
full. Their details must be filled in from their own provenance files, not from memory.

---

## EXP-P33-B200 — Phase 3.3 interval validation of log D (historical run)

| Field | Value |
|---|---|
| Research question | Do Fisher, profile-likelihood and parametric-bootstrap (percentile, basic) 95% intervals for log D attain nominal coverage on short, noisy, gapped synthetic tracks with the true model known? |
| Hypothesis | Pre-registered expectation: coverage near 0.95 for long tracks, degrading for short tracks; no specific prediction per method was recorded |
| Dataset | Benchmark v2 held-out tracks, matched classes (Brownian, directed, confined); 3,600 tracks; regenerated from archive `m3_identifiability_run1` (sha256 fb6755e0… after resume, f34c2f1f… before) |
| Design | 5 lengths × 3 noise × 2 gaps × 4 replicates = 120 shards; oracle model; 200 bootstrap replicates per track |
| Seeds | Benchmark seeds from the archive (all 120 matched on replay); bootstrap seed = SeedSequence([20270333, track_id]) |
| Source | Uncommitted at run time (git_head null). Committed unchanged as `d99bc75` (originally pushed as `20db374`; same tree); recorded hashes: runner 5b8e0d87…, profile_bootstrap df91da78…, test file 5dbb34a4… (LF endings) |
| Environment | Colab, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, Linux x86_64; 13 sessions with identical source hashes |
| Output | `D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200` (read only). Original Drive ZIP `D:\Downloads\phase3_3_full_B200-20261221T093537Z-1-001.zip` |
| Metrics | Coverage, interval categories, misses by side, widths, boundary frequencies, failure counts |
| Interpretation | See `docs/phase3_3/phase3_3_interval_report_v2.md` |
| Limitations | Oracle model selection; synthetic only; worker count not independently verified (results do not depend on it); original ZIP SHA-256 not independently recovered |

## EXP-P33-REPORT-V2 — Interval-category reporting of EXP-P33-B200

| Field | Value |
|---|---|
| Research question | How do the four interval methods compare when coverage is reported together with interval informativeness? |
| Configuration | `ReportingPolicy()`: D bounds [1e-6, 1e3], bound tolerance 1e-3 in log D; uninformative = Fisher at bound (pre-existing policy) or log-width ≥ 20.72 (written after results were seen; affects 5 intervals) |
| Source commit | `3fd58f0` (originally pushed as `7f32c6e`; same tree) |
| Environment | Windows 11, Python 3.12.4, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 |
| Output | `results/phase3_3_report_v2/` (15 tables, 4 figures, provenance.json) |
| Verification | 64/64 numbers from the earlier investigation and the historical summary agree |
| Status | Superseded for figures by REPORT-V2.1; tables unchanged |

## EXP-P33-REPORT-V2.1 — Figure revision of the Phase 3.3 report

| Field | Value |
|---|---|
| Change | Figures only: sample sizes, hollow markers for points with n < 30 (display rule), units, bound-robust median panel, new Figure 5 (confined coverage by length × noise) |
| Source | `24e5329` |
| Output | `results/phase3_3_report_v2_1/` |
| Check | All 15 CSVs byte-identical to REPORT-V2; 64/64 verification; separate recomputation of category counts and coverages agrees exactly |

## EXP-M2-DIAG — Profile-likelihood failure diagnostics

| Field | Value |
|---|---|
| Research question | Why did 14 Phase 3.3 profile intervals fail, and is the cause numerical or statistical? |
| Hypothesis | Warm-start state makes profile values path-dependent; brentq re-evaluation loses the sign change |
| Dataset | The 14 non-computed tracks of EXP-P33-B200, rebuilt from the m3_identifiability_run1 archive (sha256 927237…) |
| Configuration | Committed `profile_interval`, instrumented; dense memoryless profile, 81 points × 8 starts (seed 0) |
| Source | `24e5329` (diagnostic script and profile code as committed) |
| Environment | Windows 11, Python 3.12.4, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2 |
| Output | `results/milestone2_profile_diagnostics_v1/` |
| Result | 8/11 upper failures reproduced; mechanism observed in all 8; 3 confined failures not reproduced |
| Limitations | Environment differs from the run (SciPy 1.16.3); 3 failures not reproducible locally |

## EXP-M2-COMPARE — Original vs robust profile interval

| Field | Value |
|---|---|
| Research question | Does the path-consistent profiler fix the failures without changing successful intervals? |
| Dataset | 14 failed tracks + 60 controls (4 per class × length, seed 20261221) |
| Source | `24e5329` plus the uncommitted control-sampling fix in `examples/compare_profile_robust.py` |
| Output | `results/milestone2_profile_comparison_v1/` |
| Result | Robust ok 14/14 (13 cover truth); controls: 0 status changes, max end change 5.7e-4 |

## EXP-M2-P33-CORRECTED — Phase 3.3 profile coverage with the 14 tracks recomputed

| Field | Value |
|---|---|
| Output | `results/phase3_3_profile_corrected_v1/` (historical results unchanged) |
| Result | Not computable 14 → 0; coverage changes ≤ 0.0007 per class |
| Limitation | Other 3,586 tracks keep historical intervals (supported by the 60-control comparison, not a full rerun) |

## EXP-M3-PILOT — Confined undercoverage: crossed n × x × κΔt pilot with oracle ablations

| Field | Value |
|---|---|
| Research question | Is the Phase 3.3 confined undercoverage caused by model mismatch, numerics, or σ/(D, κ) aliasing? |
| Hypothesis (pre-run) | Aliasing: coverage low when x and κΔt are both large; σ-known restores it |
| Data | Freshly simulated with the project OU simulator; D = 0.3, Δt = 0.05, no gaps; 18 cells × 50 tracks; seed 20261222 |
| Variants | full; sigma_known (oracle); kappa_known (oracle); all with `profile_interval_robust` |
| Source | `faff151` (`examples/m3_confined_ablation.py`, unchanged since the run) |
| Environment | Windows 11, Python 3.12.4, SciPy 1.18.1; 1,867 s |
| Output | `results/m3_confined_pilot_v1/` |
| Result | Pooled coverage full 0.654, κ known 0.868, σ known 0.944. High noise: 0.02–0.98, misses almost all below the interval. l̂ ≥ l(true) for all 900 high-noise fits. |
| Limitations | 50 per cell; one D; no gaps; the pre-run prediction was partly wrong (short tracks fail even at small true κΔt) |

## EXP-M4-DIRECTED — Directed D bias sources and interval methods

| Field | Value |
|---|---|
| Research question | Why does the percentile bootstrap undercover on directed tracks? |
| Hypothesis (pre-run) | D-hat biased low (sigma trade-off + drift dof); the bootstrap reproduces the bias; percentile doubles it |
| Data | Freshly simulated, project simulator; D = 0.3, dt = 0.05, Pe = 4, no gaps; seed 20261223 |
| Part A | n {10, 20, 35, 120} x {0.003, 0.1}, 300 tracks/cell; fit oracles full / sigma_known / drift_known / both_known |
| Part B | n {20, 35} x {0.003, 0.1}, 60 tracks/cell, B = 200; percentile, basic, BC percentile, robust profile |
| Source | `e14a4d4` + uncommitted `examples/m4_directed_bias.py` (hash recorded in provenance.json) |
| Environment | Windows 11, Python 3.12.4, SciPy 1.18.1; 1,601 s |
| Output | `results/m4_directed_bias_v1/` |
| Result | Bias removed only with both oracles; percentile 0.55-0.72 (all misses above); basic 0.93-1.00 but width ~12.5 at n = 20; BC 0.70-0.87; profile 0.83-0.93 |
| Limitations | One D, one Pe, no gaps; part B only n = 20 and 35 |

## EXP-M7-SPOTON-INGEST — Spot-On real data ingestion and descriptive summary

| Field | Value |
|---|---|
| Data | Zenodo 834781 (CC BY 4.0): CSV_U2OS_NLS_ExpA_PAJF549.zip (md5 c8dd3b262a169ce09e568da85d4d7311), CSV_U2OS_H2B_ExpA_PAJF549.zip (md5 7f15af17c880f5c87ee70a48c8f77585) |
| Location | `data/raw/spoton_834781/v1/` (git-ignored) |
| Source | uncommitted `src/data/spoton.py`, `examples/m7_spoton_ingest_summary.py` |
| Output | `results/m7_spoton_ingest_v1/` |
| Result | 158 files load; t = frame/100 Hz holds on every row. Median track length 1. NLS: MSD(1) and lag-1 covariance change systematically with excitation length (consistent with motion blur); H2B stable at sigma_lag1 of about 45-50 nm |
| Limitations | No ground truth; no blur model yet; MTT selection; real interval about 9.95 ms vs nominal 10 ms |

## EXP-M8-SPOTON-BLUR — Does motion blur explain the Spot-On excitation dependence?

| Field | Value |
|---|---|
| Hypothesis (pre-run) | Blur explains it: blur-invariant CVE D constant across excitation; implied sigma^2 non-negative and not growing |
| Data | Spot-On ExpA NLS (83 cells) + H2B (75 cells), as EXP-M7 |
| Method | Per-cell CVE / MSD1 D from consecutive increments of tracks >= 3 or >= 10 points; R = tau/(6 dt); cell-bootstrap CIs (seed 20261224); Spearman vs pulse |
| Source | uncommitted `src/physics/motion_blur.py`, `examples/m8_spoton_blur_consistency.py` |
| Output | `results/m8_spoton_blur_v1/` (544 s) |
| Result | **Hypothesis rejected.** NLS D_CVE 8.6 -> 5.1 (rho -0.81, p < 1e-4); implied sigma rises with pulse; >=10-point selection lowers D about 3.5x. H2B (>=10) no trend (p 0.45). |
| Limitations | Selection (defocalisation, detection) not modelled; Brownian assumption; one dye and frame rate |

## EXP-M11-METHOD — Identifiability-aware intervals: method implementation (no experiment yet)

| Field | Value |
|---|---|
| Specification | `docs/milestone10_contribution/method_specification.md` (criteria S1–S4 pre-registered 2026-12-21) |
| Source | uncommitted `src/uncertainty/identifiable_intervals.py`, `tests/test_identifiable_intervals.py` |
| Status | Unit-tested only; development grid not run; confirmation grid must run once, after code freeze |

## EXP-M12-SMOKE — Development-grid smoke run (pipeline and timing check, not a result)

| Field | Value |
|---|---|
| Design | 360 cells (spec §6), 2 tracks/cell, 7 methods on identical tracks; seeds SeedSequence([20261225, cell, track]) |
| Source | uncommitted `examples/m12_dev_grid.py`, `examples/m12_summarise.py`, `src/simulation/blurred.py`, `src/uncertainty/identifiable_intervals.py` |
| Output | `results/m12_dev_grid_smoke_v1/` (1,908 s wall, 3 workers; 1.56 CPU-h) |
| Use | Timing (7.8 CPU-s/track) and sanity checks only; no coverage conclusions (n = 2 per cell) |

## EXP-M12-DEV — Development grid, full (planned; Kaggle CPU)

| Field | Value |
|---|---|
| Design | 360 cells x 100 tracks; 9 methods (methods_version v2, incl. sigma_ext x0.5 / x2); seeds SeedSequence([20261225, cell, track]) |
| Compute | about 104 CPU-h; 6 chunks (`--chunk k/6`, `--max-hours 10`) on Kaggle CPU, run by the user |
| Code | `dist/m12_kaggle_bundle_v1/m12_bundle.zip` (manifest with SHA-256); notebook `kaggle/m12_dev_grid_kaggle.ipynb` |
| Output | `results/m12_dev_grid_v1/` once downloaded; summary via `examples/m12_summarise.py` |
| Role | Development only: may inform fixes; the pre-registered criteria S1-S4 are judged on the confirmation grid only |
| Progress | Chunk 1/6 done 2026-12-22: Kaggle version 2, 17,027 s, 4 CPUs, Python 3.13.18, numpy 2.1.3, scipy 1.16.3, pandas 2.3.3; code fingerprint 5ae9e395...; 60 cells, 48,000 rows, 0 exceptions, 0 deferred; copied to `results/m12_dev_grid_v1/` (original download `D:/Downloads/results.zip` kept) |
| Progress 2 | 2026-12-22: chunk 2/6 valid (60 cells, 52,000 rows); chunk 6/6 has 59 of 60 cells (cell 257 crashed in the Wald baseline). 179 cells merged |
| Progress 3 | 2026-12-22: chunks 3, 4 and 5 valid (60 cells each, 0 exceptions). 359 of 360 cells merged; cell 257 missing |
| **Validity** | **Not usable for coverage conclusions**: profiler defect, `docs/milestone10_contribution/profiler_defect.md`. Superseded by v2 (EXP-M12-DEV-V2) |
| Cross-environment check | Cell 46 rerun locally (Python 3.12.4, numpy 2.5.5, scipy 1.18.1): identical categories; interval ends within 2e-6 in log D; truth equal to 1e-16 |

## EXP-PROFILE-RECOMPUTE — Corrected profile intervals (2026-12-22)

| Field | Value |
|---|---|
| Script | `examples/recompute_profiles_v2.py --part phase33 / m3 / m4`; same tracks, regenerated from the recorded seeds |
| Output | `results/phase3_3_profile_global_v1/` (3,600 tracks, 2,755 s), `results/m3_confined_global_v1/` (2,700 intervals, 2,838 s), `results/m4_directed_global_v1/`; each has `provenance.json` |
| Result | Table in `docs/milestone10_contribution/profiler_defect.md`. Phase 3.3 confined 0.751 → 0.861; Milestone 3 `full` 0.654 → 0.773; Milestone 4 practically unchanged |

## EXP-M12-DEV-V2 — Development grid, corrected engine (complete, 2026-12-22)

| Field | Value |
|---|---|
| Design | Same 360 cells, seeds and 100 tracks per cell as v1; 9 methods, methods_version v3 (spec amendment A1) |
| Compute | 6 Kaggle chunks, 5,445 to 10,106 s each |
| Output | `results/m12_dev_grid_v2/`: 360 of 360 cells, 300,000 rows, 0 exceptions, source hashes equal to the bundle; `summary/` by `examples/m12_summarise.py` |
| Result | Reported coverage, sigma known / external / plain profile: Brownian 0.951 / 0.954 / 0.851; directed 0.949 / 0.954 / 0.731; confined 0.935 / 0.952 / 0.756. With sigma at half its true value: 0.836 / 0.823 / 0.605. Details in `docs/milestone10_contribution/dev_grid_v2.md` |
| Code | `dist/m12_kaggle_bundle_v2/m12_bundle.zip`, 59 files, fingerprint 0021314b5a057af89de09916dfff489ea9ac437a28ba9633d1fafca6403356f4 |
| Smoke run | `results/m12_dev_grid_v2_smoke/`: all 360 cells, 1 track each, 3,000 rows, 0 exceptions. Timing only |
| Role | Development only |

---

## EXP-M12-BOOT — Bootstrap baselines (complete, 2026-12-23)

| Field | Value |
|---|---|
| Design | 54 development cells (no gaps, no blur; n 10/35/120; x 0.1/1/3), first 40 tracks each, B = 200; same tracks as the grid |
| Code | `examples/m12_bootstrap_subset.py`; comparison with the grid by `examples/m12_compare_bootstrap.py` |
| Output | `results/m12_bootstrap_v1/`: 54 of 54 cells, 4,320 rows, all `ok`; 36,580 s with 5 workers, local; `comparison/` |
| Result | Coverage, percentile / basic: Brownian 0.925 / 0.900; directed 0.660 / 0.706; confined 0.931 / 0.662. Details in `docs/milestone10_contribution/dev_grid_v2.md` |

## EXP-M13-CONF — Confirmation grid (run and scored once, 2026-12-23)

| Field | Value |
|---|---|
| Design | 108 confirmation and 16 extrapolation cells, 300 tracks each, seed 20261231 (spec amendment A2) |
| Code | `examples/m12_confirmation_grid.py` (refuses to run without a matching code-freeze file); scoring `examples/m13_evaluate_criteria.py` |
| Crash check | `results/m13_confirmation_smoke/`: 124 cells, 1 track each, separate seed, 0 exceptions. Not confirmation data |
| Freeze | `docs/milestone13_confirmation/code_freeze.json`: SHA-256 of 61 files (all of `src`, the runners and the scoring code) |
| Kaggle | `dist/m13_kaggle_bundle_v1/m13_bundle.zip`, fingerprint 2ff448c8a443f303ec6723276259d9e93e472810a7a21e2f3ee990b348c2de90; notebook `kaggle/m13_confirmation_kaggle.ipynb`; instructions `kaggle/README_m13_kaggle.md` |
| Compute | 6 Kaggle chunks, 7,844 to 11,349 s each |
| Output | `results/m13_confirmation_v1/`: 124 of 124 cells, 309,600 rows, 0 exceptions; scores copied to `docs/milestone13_confirmation/` |
| Result | S1 passed, S2 passed, S3 not supported overall (confined 5 of 6 tests, Brownian and directed 0 of 8), S4: 6 failing cells of 206. `docs/milestone13_confirmation/confirmation_results.md` |

---

## EXP-E1 — Wrong or unknown motion type (run and scored once, 2026-12-23)

| Field | Value |
|---|---|
| Design | 72 cells, 300 tracks each, seed 20270115; criteria C0-C5 in `docs/e1_motion_type/specification.md` |
| Code | `examples/e1_motion_type.py`, scoring `examples/e1_score.py`, `tests/test_e1_motion_type.py` (12 tests) |
| Pilot | `results/e1_smoke_v1/`: 1 track per cell, separate seed, 0 exceptions. Not E1 data |
| Freeze | `docs/e1_motion_type/code_freeze.json` |
| Kaggle | `dist/e1_kaggle_bundle_v1/e1_bundle.zip`, fingerprint cdeb97821bfe013e6f3d28cabdaf73c0c0fa45b548965bd7219bc269b69eee1b; notebook `kaggle/e1_motion_type_kaggle.ipynb`; instructions `kaggle/README_e1_kaggle.md` |
| Compute | 6 Kaggle chunks, 2,981 to 8,238 s each |
| Output | `results/e1_motion_type_v1/`: 72 of 72 cells, 129,600 rows, 0 exceptions; scores copied to `docs/e1_motion_type/` |
| Result | C0, C1, C3, C4 met; C2 (BIC) and C5 (switching drift) not met. `docs/e1_motion_type/results.md` |

---

## EXP-E2 — Competitors with equal information (done 2026-12-23)

| Field | Value |
|---|---|
| Design | 45 cells, 300 tracks each, seed 20270201; criteria in `docs/e2_competitors/specification.md` |
| Code | `examples/e2_run.py`, `examples/e2_competitors.py`, scoring `examples/e2_score.py`, `tests/test_e2_competitors.py` (10 tests) |
| Pilot | `results/e2_smoke_v1/`: 1 track per cell, separate seed, no failed computations. Not E2 data |
| Freeze | `docs/e2_competitors/code_freeze.json` |
| Kaggle | `dist/e2_kaggle_bundle_v1/e2_bundle.zip`, fingerprint 8d4798102022dcbb9aa4c34fbc3b8ddd795295f1e20791853e5820d70ed36297; notebook `kaggle/e2_competitors_kaggle.ipynb`; instructions `kaggle/README_e2_kaggle.md` |
| Status | Run and scored once, `results/e2_competitors_v1/`; `docs/e2_competitors/results.md`. Of 9 verdicts: 3 rival better (Wald for directed, both Bayesian for confined), 2 profile better, 3 no clear difference, 1 neither acceptable |

---

## EXP-E5 — Intervals from simulated microscope video (done 2026-12-23, main criterion failed)

| Field | Value |
|---|---|
| Design | 20 cells, 60 videos each, seed 20270301; criteria V1-V5 in `docs/e5_video/specification.md` |
| Code | `examples/e5_video.py`, `examples/e5_run.py`, scoring `examples/e5_score.py`; tracker settings `examples/e5_tune_tracker.py`; 9 tests |
| Pilot | `results/e5_smoke_v1/`: 1 video per cell, separate seed. Not E5 data. Demo animation: `results/e5_demo_v1/` |
| Freeze | `docs/e5_video/code_freeze.json` |
| Change after the freeze | D1: cell 0 finished with `examples/e5_finish_empty_video.py` after a crash on a video without molecules; decided before scoring |
| Status | Run and scored once, `results/e5_video_v1/`; `docs/e5_video/results.md`. V1, V2 and V3 failed (0 of 10 groups acceptable), V4 damage in 3 of 10, V5 passed |

---

## EXP-E5D — Cause of the video failure (exploratory, 2026-12-23)

| Field | Value |
|---|---|
| Design | 300 new practice videos, seed 99990006, 6 position variants on the same tracks; `docs/e5_diagnosis/plan.md` |
| Code and output | `examples/e5_diagnose.py`, `results/e5_diagnosis_v1/` |
| Result | Overlapping spots (closer than about 0.5 um) explain most of the lost coverage; `docs/e5_diagnosis/results.md`. Confined motion not tested |

---

## EXP-REAL — Real-data tests R1 (trapped bead) and R2 (split tracks in cells) (frozen, run and scored once 2026-12-23)

| Field | Value |
|---|---|
| Data | Zenodo 10705766 (`SwitchingTrap.zip`, CC0) and 24546145 (CC BY 4.0), `docs/real_data/structure.md` |
| Design | R1: 1,620 tracks at 3 noise levels; R2: 2,920 tracks from 73 movies and 1,000 simulated control tracks; seed 20270401; `docs/real_data/specification.md` |
| Code | `examples/real_run.py`, `examples/real_score.py`, `tests/test_real_data.py` |
| Freeze | `docs/real_data/code_freeze.json` (code and prepared tracks) |
| Result | R1: all four methods pass as recorded and at x = 0.3, none at x = 2. R2: crossed halves consistent in yeast, too narrow in both HeLa groups; apparent D changes along tracks in all groups. `docs/real_data/results.md` |
| Status | Done. 30 of 320 pieces ran locally (`results/real_data_v1/`), 290 on Kaggle in six parts, `kaggle/README_real_kaggle.md`, fingerprint f1374b4ac6d08854b8a82a720e0148dbaf24c6eb30188a265ccb84d5f91b129f |

---

## EXP-REAL-DIAG — Cause of the HeLa result in R2 (exploratory, 2026-12-23)

| Field | Value |
|---|---|
| Data | The R2 tracks, altered versions of them, and 2,120 simulated HeLa-like tracks per mechanism; seed 99990008 |
| Code | `examples/real_diagnose_signs.py`, `real_diagnose_surrogates.py`, `real_diagnose_mechanisms.py`, `tests/test_real_diagnosis.py` |
| Output | `results/real_diagnosis_v1/` |
| Result | Uneven step sizes and directional memory together account for the excess (crossed rate 0.126 to 0.046 when removed); the simulated mechanisms reproduce about one third. `docs/real_diagnosis/results.md` |

---

## EXP-GROUP-CHECK — False differences between identical groups (exploratory, 2026-12-23)

| Field | Value |
|---|---|
| Data | GEM tracks (Zenodo 24546145), at least 10 points; Spot-On ExpA (Zenodo 834781), at least 5 points; seed 99990010 |
| Code | `examples/group_comparison_check.py` (prints the table; no output files) |
| Result | Tests that count tracks call identical groups different in 51 to 93% of splits, a test on pooled steps in 76 to 100%, tests on movie or cell means in 2 to 7%, over 14 conditions in two datasets. `docs/group_comparison/gap.md` |

---

## EXP-GROUP — Reliable comparison of groups (design approved 2026-12-23)

| Field | Value |
|---|---|
| Design | `docs/group_comparison/specification.md` (approved and frozen 2026-12-23, `freeze.json`) |
| Run | Once, 2026-12-23, seed 99990013, 67 s, `results/group_v1/` |
| Result | G1, G2, G5 pass in both sets; G3 fails in both; G4 passes in one: `docs/group_comparison/results.md` |
| Exploratory | `examples/group_own_pilot.py`, seed 99990014: planning from own movies |
| Practice run | `examples/group_methods_pilot.py`, development data only, seed 99990011 |
| Confirmation data | Zenodo 7063294; Zenodo 7417870, 18490732, 21185514 (the vesicle set was replaced before the freeze: its files are crops of 54 movies) |
| Code | `examples/group_study.py`, `examples/group_structure.py`, `tests/test_group_study.py`; rehearsed on development data |

---

## Backlog: earlier experiments not yet registered in full

Output directories present under `results/` (git-ignored): `milestone2_mlf_preliminary`,
`milestone2_mlf_preliminary_run2`, `milestone2_mlf_preliminary_run3`,
`phase3_1_conditional_reliability_audit`, `phase3_2_fisher_plugin_coupling`,
`phase3_3_interval_validation` (earlier smoke runs), `phase5_3_feature_ablation`,
`phase5_3_temporal_features`; archives in `results/archive/` (`m3_identifiability_run1`,
`milestone2_mlf_colab_run1`). The temporal-CNN Colab results (reported earlier as accuracy 0.533,
F1 0.521) have not been located in the repository; their provenance is unverified.
