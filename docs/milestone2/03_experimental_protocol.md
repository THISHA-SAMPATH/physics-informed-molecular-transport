# Milestone 2 — Experimental protocol (preliminary evaluation)

Script: `examples/run_milestone2_evaluation.py`. Output: `results/milestone2_mlf_preliminary/`.
The script refuses to run if that directory exists.

This protocol, and the hypothesis contrasts in section 6, were fixed **before**
the full run. The 30-track smoke run used for debugging went to the session
scratch directory, not to `results/`. Its numbers were not used to choose any
method, feature or hyperparameter.

## 1. Data

| Set | Source | Tracks | Role |
|---|---|---|---|
| v1 | `data/synthetic/randomized_reconstruction_20261216/` (read only) | 500 (100/class) | Training and held-out evaluation via cross-validation |
| `sim_id` | `src/evaluation/ood_benchmark.py`, base seed 20270101 | 500 (100/class) | Control for the simulated shifts (new generator, same ranges as v1) |
| `sim_spatial_scale_x2` | same seeds and base parameters; all lengths ×2 | 500 | Pure unit/scale shift |
| `sim_diffusion_x4` | same seeds and base parameters; all D ×4 (CTRW jump ×2); v and noise unchanged | 500 | Physical-regime shift (noise ratio and Péclet number change) |

**Generator caveat.** The v1 sampling procedure is unknown (provenance
"unknown"). The new generator samples log-uniformly within the *empirical*
per-class v1 bounds. That is a documented assumption, not a reconstruction.
Therefore:
- shifted sets are compared with `sim_id`, never with v1;
- `sim_id` vs v1 accuracy measures generator mismatch, not generalization.

Ranges and their scope:
- The base ranges equal the v1 ranges, so `sim_id` tests interpolation.
- `sim_spatial_scale_x2` and `sim_diffusion_x4` put D (and, for the scale
  shift, v and noise) outside the training range: extrapolation.

## 2. Splits

- `RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=20261216)` over
  v1 track IDs, stratified by class. That gives 20 folds, each with 400 train
  and 100 test tracks.
- Each track is tested once per repeat, four times in all.
- The splits are saved to `splits.json`, which is also the input for a Colab
  CNN run on identical folds.
- Training rows are sorted by `track_id`. This removes the RF row-order
  dependence found in the Stage A audit.
- Every learned method uses identical folds. On the simulated sets, every fold
  model predicts the whole set.

## 3. Methods

| Method | Features | Learning | Role |
|---|---|---|---|
| `reference_most_frequent`, `reference_stratified` | none | `DummyClassifier` | Chance reference |
| Rule-based (coarse, 4 categories) | 23 existing | none | Separate table; CTRW and switching both map to "ambiguous" |
| `RF_A_full`, `SVM_A_full` | 23 existing observable features | default baseline | Strong conventional baseline |
| `RF_B_scale_reduced`, `SVM_B_scale_reduced` | 11 Phase 5.3 scale-reduced features | default | Scale-free conventional baseline |
| `MECH_BIC` | — | none | Pure mechanistic model selection (argmin BIC) |
| `MECH_BIC_noise_unaware` | — | none | Same, with σ fixed at ≈0 |
| `RF_MLF`, `SVM_MLF` | 15 MLF | default | **Proposed** hybrid |
| `RF_MLF_no_length` | 14 MLF (no `mlf_num_increments`) | default | Length-shortcut ablation |
| `RF_MLF_noise_unaware` | 15 MLF from noise-unaware fits | default | **Physics-component ablation** (noise model removed) |
| `RF_A_full_plus_MLF` | 23 + 15 | default | Complementarity |
| `RF_probe_length_only` | `num_observations` | default | Shortcut probe |
| `RF_probe_scale_only` | 9 absolute-scale features | default | Shortcut probe |
| Temporal CNN | — | — | **Not run**: no local PyTorch (by policy) |

Hyperparameters:
- All classical learners use the existing baseline defaults: RF with 200 trees
  and balanced weights; RBF-SVM with C = 1, gamma "scale", balanced weights;
  median imputer; scaler for the SVM; model seed 42.
- **No hyperparameter tuning** is done for any method on any data. The MLF
  optimizer settings in `MechanisticFitConfig` were fixed in the method
  specification and were not changed after inspecting results.

Development notes:
- During implementation the smoke tests (subsets of v1 tracks) led to three
  model-correctness fixes: the M1-iid reference, the M5 clamp removal and the
  M4 velocity scaling.
- None of these was a choice among accuracy outcomes, and none used held-out
  results.
- They were, however, made after viewing v1 data, so v1 is not a pristine
  test set for the MLF design. The simulated sets were never inspected before
  the full run.

## 4. Evaluation conditions (one factor at a time)

All learned models are trained on **clean** v1 training folds only. The
perturbations are applied only to the held-out tracks.

| Condition | Change | Seed |
|---|---|---|
| `clean` | none | — |
| `noise_add_0.03um`, `noise_add_0.06um` | add N(0, σ_add²) per coordinate | `SeedSequence([20261217, code, track_id])` |
| `truncate_20obs`, `truncate_10obs` | keep the first N observations | — |
| `missing_p0.2`, `missing_p0.4` | drop interior observations i.i.d.; first and last kept; ≥ 3 kept; frames and times preserved | per track, as above |
| `sim_id`, `sim_spatial_scale_x2`, `sim_diffusion_x4` | simulated sets (section 1) | base seed 20270101 |

Notes:
- `truncate_20obs` and `truncate_10obs` lie **outside** the training length
  range (35–60). Added noise of 0.06 µm also exceeds the training noise
  maximum (0.04 µm).
- Missing frames never occur in v1 training data.
- These are therefore extrapolation conditions, by design.

## 5. Metrics

- **Per fold:** accuracy, balanced accuracy, macro-F1 and multiclass Brier
  score (probabilistic methods), reported as mean and SD over the 20 folds.
- **Confidence intervals:**
  - Each track's correctness is averaged over the 4 repeats.
  - A percentile bootstrap over tracks (2000 resamples, seed 0) gives the 95%
    CI of the mean.
  - Fold SDs are not independent (overlapping training sets), so the CI over
    tracks is the primary interval. It captures test-sample variability, not
    training-set variability.
- **Per class and confusion matrices:** pooled over all fold predictions.
- **Paired contrasts:** per-track differences between two methods (or two
  conditions), with a bootstrap CI over tracks. The same tracks are used for
  both terms.
- **Runtime:** feature extraction time per track (wall clock, 4 processes for
  MLF) and mean training time per fold.
- **Switching state inference** (diagnostic):
  - The per-step M4 posterior (>0.5 means directed) is compared with the
    ground-truth `state_labels` of v1 switching tracks.
  - Only increments spanning consecutive frames are scored. Label k governs
    step k → k+1.
  - Reference: a constant majority-state predictor.
  - Ground truth is used for scoring only.
- **Length subgroups:** clean accuracy for n ≤ 45 and n > 45 observations.

## 6. Hypotheses and pre-specified contrasts

A hypothesis is **supported** only if the 95% CI of the stated contrast
excludes 0 in the stated direction.

| ID | Contrast (file `paired_contrasts.csv`) | Supported if |
|---|---|---|
| H1 | (RF_A accuracy drop sim_id → scale_x2) − (RF_MLF drop) | > 0 |
| H2 | RF_MLF − RF_MLF_noise_unaware at `noise_add_0.06um` | > 0 |
| H3 | (RF_B drop clean → missing_p0.4) − (RF_MLF drop) | > 0 |
| H4 | RF_MLF − RF_B_scale_reduced at clean | ≥ 0 (non-inferiority: lower CI bound > −0.05) |

Negative-result criteria, fixed in advance:
- RF_MLF − MECH_BIC at clean has a CI that includes 0, i.e. the learned stage
  adds nothing.
- RF_MLF − RF_MLF_no_length is large and positive while RF_MLF_no_length
  performs no better than RF_B, i.e. MLF gains are a length shortcut.
- RF_MLF is no better than the noise-unaware ablation anywhere, i.e. the
  physical noise model contributes nothing measurable.

Multiplicity:
- Four primary hypotheses are tested with no multiplicity correction.
- The per-condition secondary contrasts (`RF_MLF − RF_A_full @ cond`) are
  exploratory and must be read as such.

## 7. What this protocol cannot establish

- **No biological validity:** all data are synthetic.
- **No generalization to other simulators:** the class definitions are fixed
  by this repository's simulator.
- **Limited power:** 500 tracks give a CI half-width of about ±0.04 on
  accuracy. Differences of a few percentage points are not resolvable.
- **No CNN comparison:** this is left for a Colab run on `splits.json`.
