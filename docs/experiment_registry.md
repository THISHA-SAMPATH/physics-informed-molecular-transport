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
| Source | `3fd58f0` plus the uncommitted figure changes to `examples/report_phase3_3_intervals.py` (to be committed; then record the commit here) |
| Output | `results/phase3_3_report_v2_1/` |
| Check | All 15 CSVs byte-identical to REPORT-V2; 64/64 verification; separate recomputation of category counts and coverages agrees exactly |

---

## Backlog: earlier experiments not yet registered in full

Output directories present under `results/` (git-ignored): `milestone2_mlf_preliminary`,
`milestone2_mlf_preliminary_run2`, `milestone2_mlf_preliminary_run3`,
`phase3_1_conditional_reliability_audit`, `phase3_2_fisher_plugin_coupling`,
`phase3_3_interval_validation` (earlier smoke runs), `phase5_3_feature_ablation`,
`phase5_3_temporal_features`; archives in `results/archive/` (`m3_identifiability_run1`,
`milestone2_mlf_colab_run1`). The temporal-CNN Colab results (reported earlier as accuracy 0.533,
F1 0.521) have not been located in the repository; their provenance is unverified.
