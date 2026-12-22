# Phase 3.3 — Interval validation of D estimates: statistical report (v2)

> **Correction (2026-12-22).** The profile-likelihood intervals reported here came from a search that could end too early.
> Corrected coverages are in `docs/milestone10_contribution/profiler_defect.md` ("Recomputed results"): Brownian 0.942, directed 0.837,
> confined 0.861. The other interval methods are not affected by this defect. The text below is the original record.

Status: final reporting of a completed synthetic experiment. No biological claim is made.
All numbers below are produced by `examples/report_phase3_3_intervals.py` from the saved
per-track results; the full tables and figures are in `results/phase3_3_report_v2_1/` (not tracked
by git, regenerate with the command in §9). Where a number in this text and a CSV disagree, the CSV
is authoritative.

Revision history: v2 (commit 7f32c6e) first version. v2.1 (this text) revised the figures only
(sample sizes, low-count markers, units, a new Figure 5) and added archive evidence on Fisher
conditioning (Finding B). Every table is byte-identical between `results/phase3_3_report_v2/` and
`results/phase3_3_report_v2_1/`. In addition, every class × method category count and coverage, the common-subset
coverages and the confined noise breakdown were recomputed by a separate script, written
independently of `interval_reporting.py`, with exact agreement.

Finding labels in this report (A: directed bootstrap, B: Fisher at bound, C: profile failures,
D: confined undercoverage) differ from the order used in some project notes; the content is the same.

## 1. What was run

| Item | Value |
|---|---|
| Benchmark | Benchmark v2, held-out tracks of the matched classes |
| Classes | Brownian, directed (drift + diffusion), confined (Ornstein–Uhlenbeck) |
| Design | 5 lengths (10, 20, 35, 60, 120 frames) × 3 noise levels (low, mid, high) × 2 gap conditions (none, gapped) × 4 replicates = 120 shards |
| Tracks | 3,600 (1,200 per class; 240 per class and length; 400 per class and noise level) |
| Model selection | Oracle: each track is fitted with its true model class |
| Parameter of interest | log D (natural log; D in the simulator's arbitrary length²/time units, no physical calibration) |
| Intervals (nominal 95%) | Fisher/Wald (expected information, plug-in), profile likelihood (χ²₁, 3.841), parametric bootstrap percentile (primary bootstrap interval), parametric bootstrap basic (comparison) |
| Bootstrap | 200 replicates per track, 720,000 in total; seed = SeedSequence([20270333, track_id]) |
| Fitter bounds on D | [1e-6, 1e3]; "at bound" means within 1e-3 in log D |

The design was fixed before the full run. The bootstrap open-end rule (§2) was fixed after the
smoke test and before the full run (documented in the runner).

## 2. Interval categories (new in v2)

Coverage alone does not compare interval methods: an interval that is open at a parameter
bound, or a finite interval wider than the whole admissible range, covers the truth almost
automatically. Every (track, method) interval is therefore put in exactly one category, and
coverage is always reported next to the category counts
(`src/evaluation/interval_reporting.py`):

| Category | Rule |
|---|---|
| informative closed | finite and not flagged by the rules below |
| uninformative closed | (a) Fisher interval whose D estimate is at a bound. This is the pre-existing policy of `src/reliability/identifiability.py` ("their SE is not interpreted"); (b) any finite interval with log-width ≥ log(1e3/1e-6) = 20.72, i.e. wider than the admissible D range |
| open or infinite | profile or bootstrap end at the D bound; infinite Wald interval (non-identifiable D) |
| not computable | profile root-finding failure; bootstrap with too few successful replicates or failed simulation |

Rule (b) is defined by the parameter space, not by the results, but it was written down after
the results had been seen. It affects only 5 intervals (4 Brownian and 1 confined, all Fisher). The factor-10 and factor-100 width limits in
`width_sensitivity_posthoc.csv` were chosen after inspecting results and are a sensitivity analysis only.

Denominators: *coverage (computed)* uses every interval except "not computable" and is
identical to the historical `coverage_all_defined` (checked exactly for all 12 class × method
cells). *Coverage (informative)* uses informative closed intervals only. Widths use informative
closed intervals only. The category counts always sum to the number of tracks; the code raises an
error otherwise, and on any unknown status value.

## 3. Main results

### 3.1 Coverage and interval categories, by class (n = 1,200 tracks per class)

| Class | Method | Informative closed | Uninformative closed | Open / infinite | Not computable | Coverage, computed [95% CI] | Coverage, informative [95% CI] |
|---|---|---:|---:|---:|---:|---|---|
| Brownian | Fisher | 1178 | 19 | 3 | 0 | 0.944 [0.930, 0.956] | 0.943 [0.928, 0.955] |
| Brownian | Profile | 1109 | 0 | 89 | 2 | 0.932 [0.916, 0.945] | 0.935 [0.919, 0.948] |
| Brownian | Boot. percentile | 997 | 0 | 203 | 0 | 0.878 [0.858, 0.895] | 0.905 [0.885, 0.921] |
| Brownian | Boot. basic | 997 | 0 | 203 | 0 | 0.912 [0.894, 0.926] | 0.925 [0.907, 0.940] |
| Directed | Fisher | 1007 | 179 | 14 | 0 | 0.927 [0.911, 0.940] | 0.913 [0.894, 0.929] |
| Directed | Profile | 882 | 0 | 309 | 9 | 0.834 [0.812, 0.854] | 0.930 [0.911, 0.945] |
| Directed | Boot. percentile | 632 | 0 | 568 | 0 | 0.616 [0.588, 0.643] | 0.807 [0.774, 0.836] |
| Directed | Boot. basic | 632 | 0 | 568 | 0 | 0.801 [0.777, 0.822] | 0.954 [0.935, 0.968] |
| Confined | Fisher | 1005 | 34 | 161 | 0 | 0.852 [0.830, 0.871] | 0.823 [0.798, 0.845] |
| Confined | Profile | 1141 | 0 | 56 | 3 | 0.751 [0.726, 0.775] | 0.751 [0.725, 0.775] |
| Confined | Boot. percentile | 689 | 0 | 511 | 0 | 0.948 [0.934, 0.959] | 0.916 [0.893, 0.934] |
| Confined | Boot. basic | 689 | 0 | 511 | 0 | 0.772 [0.748, 0.795] | 0.853 [0.825, 0.878] |

Wilson score intervals. Coverage values were computed from more digits than shown; the
Brownian percentile value 0.8775 rounds to 0.878.

The subsets differ between methods (and the informative subset is selected by the data), so the
"informative" column must not be read as a method ranking. The comparable view is §3.2.

### 3.2 Common informative-closed subset

Tracks for which all four methods gave an informative closed interval:

| Class | n tracks | Fisher | Profile | Boot. percentile | Boot. basic |
|---|---:|---|---|---|---|
| Brownian | 987 | 0.941 [0.925, 0.954] | 0.935 [0.918, 0.949] | 0.905 [0.885, 0.922] | 0.925 [0.907, 0.940] |
| Directed | 624 | 0.947 [0.927, 0.962] | 0.949 [0.929, 0.963] | 0.812 [0.780, 0.841] | 0.954 [0.934, 0.967] |
| Confined | 656 | 0.846 [0.816, 0.872] | 0.845 [0.815, 0.870] | 0.944 [0.923, 0.959] | 0.896 [0.871, 0.917] |

Selection caveat: this subset is conditioned on the data (it excludes the short, boundary-prone
tracks where the methods disagree most). It is roughly 52–82% of each class, mostly long tracks;
for example, no directed 10-frame track is in it (`common_informative_by_class_length.csv`).
Coverage on this subset says how the methods behave *where all of them produce a usable interval*,
not how they behave on the benchmark as a whole.

### 3.3 Figures (in `results/phase3_3_report_v2_1/`)

All error bars are 95% Wilson intervals for a binomial proportion; tracks are treated as
independent trials (each track has its own simulated parameters and noise).

* `fig1_coverage_by_length.png`: coverage by length, all computed intervals (top; 240 tracks per
  point minus not-computable) and informative closed only (bottom; count varies). Points from fewer
  than 30 intervals are drawn hollow with their n and are not joined to the line. This is a display rule
  only. Points with n = 0 (directed bootstrap at 10 frames) are absent.
* `fig2_interval_categories_by_length.png`: category composition per class, method and length (240 tracks per bar).
* `fig3_estimator_bias_and_boundaries.png`: median error of log D̂ for tracks with D̂ not at the bound
  (solid) and for all tracks (dashed; the directed 10-frame value, −11.05, is off scale and annotated);
  fraction of tracks with D̂ at the lower bound; fraction of bootstrap replicates with D* at the lower bound.
* `fig4_coverage_by_noise.png`: coverage by noise level, pooled over lengths and gaps (400 tracks per point).
* `fig5_confined_coverage_length_noise.png`: confined class, profile and Fisher coverage by length within
  each noise level (80 tracks per point). This is the main evidence for Finding D.

Interpretation of the figures: at 120 frames all methods for all classes are close to nominal. The
departures are short-track phenomena (Figures 1 and 3), plus one strong noise interaction in the confined class (Figure 5).

## 4. Findings

### Finding A — Directed motion: percentile bootstrap undercoverage from downward finite-sample bias

Evidence (`estimator_by_class_length.csv`, directed, 240 tracks per length):

| Frames | D̂ at lower bound | Median log D̂ − log D (all) | Same, D̂ not at bound | Percentile coverage | Basic coverage | Percentile coverage, D̂ not at bound | Basic coverage, D̂ not at bound |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 136 | −11.05 | −0.39 | 0.333 | 0.408 | 0.558 | 0.942 |
| 20 | 44 | −0.47 | −0.33 | 0.517 | 0.771 | 0.633 | 0.944 |
| 35 | 12 | −0.30 | −0.29 | 0.592 | 0.929 | 0.623 | 0.978 |
| 60 | 1 | −0.15 | −0.15 | 0.758 | 0.950 | 0.762 | 0.954 |
| 120 | 0 | −0.06 | −0.06 | 0.879 | 0.946 | 0.879 | 0.946 |

* All 461 percentile misses are on one side: the true D lies **above** the interval (0 misses below).
* The D estimator is biased downwards at short lengths even when D̂ is not at the bound
  (median error −0.39 in log D at 10 frames, i.e. D̂ ≈ 0.68 D in the median), and the bias shrinks with length.
* The bound makes it worse: 136 of 240 directed 10-frame tracks have D̂ at the lower bound (1e-6), and
  78% of all bootstrap replicates of directed 10-frame tracks also hit the bound (`bootstrap_boundaries_by_class_length.csv`).
  In the drift model, a short track's displacement can be explained almost entirely by the drift
  term, leaving little variance for diffusion.
* Mechanism consistent with the data (stated as a standard property of the two intervals, not
  established for this model by a separate experiment): when the estimator is biased low, parametric
  bootstrap replicates simulated from the fitted parameters are biased low *again* relative to D̂.
  The percentile interval takes the replicate quantiles as they are and therefore sits too low;
  the basic interval reflects them about D̂ (2·log D̂ − quantile), which cancels a constant
  location bias to first order. The data agree: on tracks with D̂ not at the bound, basic coverage
  is 0.94–0.98 while percentile coverage is 0.56–0.88 (104 such tracks at 10 frames, 196 at 20, 228 at 35).
* Basic does not fix the bound problem: at 10 frames its overall coverage is still 0.408, because
  reflecting quantiles that sit at the bound does not recover the missing information.

Scope: percentile was the pre-specified primary bootstrap interval. Changing the primary interval
after seeing these results would be a post-hoc choice; the basic interval is reported as the
pre-planned comparison, and any switch must be validated on new data.

### Finding B — Fisher intervals at the parameter bound are uninformative

* 179 directed tracks (also 15 Brownian, 33 confined) have D̂ at a bound. For the 179 directed
  tracks, the Fisher interval is finite but has log-width 2,821 to 713,851 (median 75,097).
* Evidence from the archived identifiability run (`results/archive/m3_identifiability_run1`, held-out
  tracks): all 179 directed at-bound tracks have Fisher matrix status "ill_conditioned" (condition
  number ≥ 2.2e8), with median SE(log D) 19,158. The same holds for the 15 Brownian at-bound tracks.
  For confined, 22 of the 33 are "singular" and 11 "ill_conditioned". The finite SE is a numerical
  by-product of a near-singular matrix, not a measure of uncertainty.
* The original identifiability module already says that SEs at a bound are not interpreted. The
  historical summary nevertheless counted these as closed intervals; v2 classes them as
  uninformative closed. The historical coverage number (0.927 for directed Fisher) is unchanged,
  because these intervals do cover the truth; what changes is that 179 of the 1,200 directed
  "successes" are now reported as non-informative.
* Directed Fisher coverage among informative closed intervals is 0.913 [0.894, 0.929].

### Finding C — Profile-likelihood failures: a numerical defect, distinct from non-identifiability

`profile_failures.csv` lists all 14 tracks where the profile interval was not computed:

* **11 numerical failures on the upper side** (2 Brownian at 60 frames; 9 directed at 35–120
  frames). All 11 have saved D status "identified", a crossed lower end and a failed upper end.
  None is a short or weakly identified track, so a genuine lack of information is unlikely.
* **3 confined lower-side failures** (10 frames, gapped, mid or high noise). All 3 have saved
  status "non_identifiable"; these are expected failures of a non-identified parameter, not a numerical defect.

Likely mechanism (from code inspection, `src/evaluation/profile_bootstrap.py`, `_Profiler` and
`profile_interval`): the profiler warm-starts the nuisance optimisation from the previous
evaluation (`self.warm`), so the profile value at a given D depends on the evaluation history.
When the outward search finds a sign change, `brentq` re-evaluates both bracket ends from a
different warm start. If the new nuisance optimum is worse, the sign change disappears, `brentq`
raises `ValueError`, and the end is recorded as failed.

Evidence strength: the earlier read-only investigation reported that 8 of the 11 cases were
replayed with direct diagnostic evidence of this mechanism and 3 did not reproduce on the local
Windows environment. The replay outputs from that investigation are **not archived in the
repository**, so this report cannot re-verify them. The mechanism is therefore a strongly
supported hypothesis, to be confirmed by the targeted regression test in Stage 2 before any
correction is applied.

Effect on results: the 11 tracks are already outside the "computed" denominator. Had they been
computed, directed profile coverage could move by at most 9/1,200 (0.75 percentage points) and
Brownian by at most 2/1,200. The failures are still a code defect and are reported, not hidden.

### Finding D — Confined motion: undercoverage, concentrated in high noise; cause not established

* Profile coverage 0.751 [0.726, 0.775]; 275 of the 298 misses have the true D **below** the
  interval, i.e. the interval sits too high.
* The D estimator is biased **upwards** at short lengths (median log error +1.80 at 10 frames,
  +0.38 at 20, +0.18 at 35, +0.08 at 60, +0.03 at 120).
* The undercoverage is concentrated in the **high-noise** condition. Profile coverage, confined:

  | Frames | low noise | mid noise | high noise |
  |---:|---:|---:|---:|
  | 10 | 0.912 | 0.987 | 0.192 |
  | 20 | 0.912 | 0.838 | 0.100 |
  | 35 | 0.975 | 0.888 | 0.238 |
  | 60 | 0.975 | 0.862 | 0.625 |
  | 120 | 0.950 | 0.900 | 0.900 |

  (80 tracks per cell; `by_class_length_noise.csv`.) By noise level: high 0.412, mid 0.895,
  low 0.945. Fisher shows the same direction (high-noise coverage 0.665). The gap condition makes
  almost no difference (gapped 0.759, none 0.743).
* Even on the common informative-closed subset, Fisher and profile coverage is 0.846 and 0.845,
  with misses again mostly below. The problem is therefore not an artefact of open intervals.
* The 0.948 percentile coverage is not evidence of good calibration: 511 of 1,200 percentile
  intervals are open at the lower bound; on the informative subset it is 0.916.
* Not yet explained: the percentile bootstrap covers well on the confined common subset (0.944),
  although a simple location-bias argument (as in Finding A, with the sign reversed) would predict
  it to cover badly. The bias is therefore probably not a constant shift. It may depend on the
  parameter values used to simulate the replicates.

What is not established: the mechanism. Candidate explanations to separate in Stage 3 include
D–σ trade-off under high localisation noise (noise variance absorbed into, or competing with, D);
a mismatch between how the simulator applies noise/confinement and how the OU likelihood models it;
D–κ correlation at short durations; bound effects on κ or σ; and optimiser behaviour. No cause is
claimed here.

### Finding E — Bootstrap execution

* 720,000 of 720,000 replicates returned a fit (0 failed); no track was "not computable" or
  "unreliable".
* **46 replicates did not converge** (optimiser flag), even though none failed; they are included in the
  bootstrap distributions. 46 out of 720,000 is too few to change any interval materially, but
  "all replicates converged" would be false.
* 80,359 replicates (11.2%) have D* at the lower bound. These are concentrated in short directed
  tracks (78% of replicates at 10 frames, 36% at 20 frames), which is why so many bootstrap intervals are open.

## 5. Stratification summary

* **Length:** all four methods approach nominal coverage at 120 frames for every class (0.88–0.95).
  Every short-track problem above shrinks with length.
* **Noise:** confined coverage depends strongly on noise (Finding D). For directed, Fisher is
  insensitive to noise (0.915–0.935), and the bootstrap undercoverage is present at every noise level.
* **Gaps:** gap condition has small effects (at most about 6 percentage points; directed percentile 0.587 gapped vs 0.645 none).

## 6. What this report does and does not support

Supports:
* Percentile parametric-bootstrap intervals for log D undercover for the drift model at short
  lengths, with all misses on the high side, consistent with downward estimator bias plus bound effects.
* Fisher intervals at a parameter bound must be reported as uninformative, as the existing policy says.
* 11 profile failures are numerical, not statistical; 3 are genuine non-identifiability.
* Confined intervals undercover, mainly under high localisation noise; the mechanism is unknown.

Does not support:
* Any ranking of interval methods in general. Results are specific to this simulator, these
  parameter ranges, oracle model selection and 95% nominal level.
* Any biological statement, and any statement about model-selection uncertainty (the oracle removes it).
* A novelty claim. Finite-sample bias of variance-type estimators and the percentile/basic
  bootstrap distinction are textbook topics; the literature review (Stage 4) must place these findings.

## 7. Sample-size notes

240 tracks per class × length cell gives a Wilson half-width of about ±0.03 at coverage 0.95
and ±0.05 at 0.75. Cells of 80 tracks (class × length × noise) have half-widths up to about ±0.11.
Informative-closed subsets at short lengths can be very small (directed bootstrap: 0 at 10 frames,
14 at 20 frames); estimates on them are reported but should not be interpreted.

## 8. Provenance and environment caveats

* **Source code of the run.** The 13 Colab sessions all recorded the same source hashes, and every
  session had `git_head = null`. The run used uncommitted changes on top of `255041c`. Those
  three files were committed unchanged as `20db374` (2026-12-21); the committed blob hashes equal the recorded hashes:
  `run_phase3_3_interval_validation.py` 5b8e0d87…, `profile_bootstrap.py` df91da78…,
  `test_profile_bootstrap.py` 5dbb34a4…. Note: the hashes are of LF-terminated files. On this Windows
  checkout, git may rewrite the working files with CRLF, which changes the file hash but not the code;
  verify with `git show 20db374:<path>` piped to a hash, not with the working file.
* **Run environment** (from `provenance_runs.jsonl`): Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3,
  pandas 2.2.3, Linux x86_64 (Colab). **Aggregation and this report:** Python 3.12.4, NumPy 2.5.5,
  SciPy 1.18.1, pandas 3.1.2, Windows 11. The report reads saved numbers only, so the environment
  difference affects aggregation code paths, not fitted values.
* **Resume.** The run was resumed after 44 shards from a re-zipped benchmark archive with a different
  archive hash (`fb6755e0…` vs `f34c2f1f…`); all 247 extracted file hashes matched
  (`resume_archive_equivalence.json`). A later independent check found all 120 seeds and 3,600 truth
  values matched and regenerated likelihoods agreed to about 2.4e-16. The original ZIP's own SHA-256 was not independently recovered.
* **Worker count** was not independently verified. Bootstrap seeds depend only on the root seed and
  the track identifier, so results do not depend on the worker count.
* **Integrity of inputs to this report:** the script re-checks the SHA-256 and row count of all 120
  main shard CSVs against their completion markers and refuses to run otherwise. Input hashes are
  listed in `results/phase3_3_report_v2_1/provenance.json`.
* **Test counts:** with pytest the full suite gave 252 passed, 1 skipped (2026-12-21). The commit
  message of 7f32c6e records 251 passed, 2 skipped from a separate run (apparently
  `python -m unittest discover`); the runners count skips differently. Neither run had failures.
* **Verification:** `verification_of_investigation_claims.csv` checks 64 numbers from the earlier
  investigation and the historical summary against the saved outputs: 64/64 agree.
* The historical run directory and its `summary_20261221T151754` were not modified.

## 9. Reproduction

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_interval_reporting.py
.\.venv\Scripts\python.exe examples\report_phase3_3_intervals.py --run-dir D:\Downloads\phase3_3_B200_extract\phase3_3_full_B200 --out results\phase3_3_report_v3_check
```

Expected: 14 tests pass; the script prints `verification: 64/64 claims agree`; every CSV and PNG in
the new directory is byte-identical to `results/phase3_3_report_v2_1/` (only `provenance.json` differs,
by its timestamps). Runtime under one minute on the 8 GB laptop (about 8 s measured).

## 10. Open items carried forward

1. Stage 2: regression test reproducing at least one of the 11 profile failures; corrected profiler
   alongside the original; compare with a dense-grid profile.
2. Stage 3: controlled experiment separating the candidate causes of confined high-noise undercoverage.
3. Whether a bias-corrected or boundary-aware interval is a genuine contribution depends on the literature review (Stage 4).
