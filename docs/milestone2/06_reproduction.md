# Milestone 2 — Reproduction instructions

Environment: Windows, PowerShell, Python 3.12 in the repository `.venv`
(numpy, pandas, scipy, scikit-learn; no PyTorch needed). Run from the
repository root.

## 1. Verify the input benchmark (read only)

```powershell
.\.venv\Scripts\python.exe scripts\randomized_benchmark.py verify --dataset data\synthetic\randomized_reconstruction_20261216
```

Success: every file hash matches `provenance.json`.

## 2. Run the tests

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m unittest tests.test_mechanistic_likelihood tests.test_evaluation_robustness
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Success:
- `OK` for both commands. The full suite skips the PyTorch CNN test.
- `test_mechanistic_likelihood` takes about 1–2 minutes, because it fits
  long simulated tracks.

## 3. Run the experiment

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe examples\run_milestone2_evaluation.py --n-jobs 4
```

- Output: `results\milestone2_mlf_preliminary\`. The script stops with an
  error if the directory already exists. To rerun, pass a new path with
  `--output`; never delete the original results.
- Runtime on the development laptop (8 GB RAM, 4 worker processes) is in
  `config.json` (`total_wall_time_s`).
- Smoke test (seconds to minutes, for checking the pipeline only):
  `--output <scratch dir> --max-v1-tracks-per-class 6 --sim-tracks-per-class 2`.

Determinism:
- All seeds are fixed and recorded in `config.json`.
- Per-track perturbation and simulation seeds do not depend on fold or process
  order.
- MLF extraction gives identical results with 1 or 2 processes (unit-tested).
- Bit-identical floating-point results across different BLAS or CPU builds are
  **not** guaranteed. L-BFGS-B optima can differ in the last digits, which can
  flip borderline BIC selections.

## 4. Output files

| File | Content |
|---|---|
| `config.json` | Seeds, CV design, conditions, method → feature columns, MLF fit config, package versions, git commit and working-tree status, runtimes |
| `splits.json` | 20 folds of train/test track IDs (use these for a Colab CNN run) |
| `features/<condition>.csv` | Existing features, MLF, noise-unaware MLF (`nu_` prefix) and diagnostics per track |
| `predictions.csv` | Every (method, condition, fold, track) prediction |
| `fold_metrics.csv` | Accuracy, balanced accuracy, macro-F1, Brier per fold |
| `summary.csv` | Means, fold SDs, track-bootstrap 95% CIs |
| `paired_contrasts.csv` | Pre-specified hypothesis contrasts and exploratory per-condition contrasts |
| `per_class_metrics_pooled.csv`, `confusion_matrices_pooled.csv` | Pooled over folds |
| `subgroup_length_clean.csv` | Accuracy by trajectory-length subgroup |
| `rule_based_coarse.csv` | Coarse four-category rule baseline |
| `switching_state_inference.csv` | Per-step state decoding of M4 vs ground truth |

## 5. CNN on identical splits (not run here)

- PyTorch is deliberately not installed locally.
- To compare the temporal CNN, upload the repository and `splits.json` to
  Google Colab. Train `src/deep_learning` on each fold's `train_track_ids` and
  evaluate on `test_track_ids` and on the perturbed conditions (regenerated
  with `src/evaluation/robustness.py`, using the same seeds).
- This has not been done. No CNN number in the Milestone 2 documents comes
  from these splits.
