# Temporal 1D CNN Baseline for SPT Motion Classification

This document describes the Phase 4 temporal deep-learning pipeline implemented in `src/deep_learning/` for classifying synthetic 2D single-particle tracking (SPT) trajectories across the five Phase 2 motion mechanisms.

---

## 1. Input Representation (`src/deep_learning/dataset.py`)

Observed trajectories (`track_id`, `frame`, `x`, `y`, and optional `time`) are converted into per-trajectory observable step sequences of shape `(C, T)`, where $T = N - 1$ for a trajectory of $N$ observations.

**Default Input Channels (`SequenceConfig`):**
1. `dx`: $x_{i+1} - x_i$ (observed step displacement in x)
2. `dy`: $y_{i+1} - y_i$ (observed step displacement in y)
3. `step_magnitude`: $\sqrt{\Delta x_i^2 + \Delta y_i^2}$
4. Optional `dt` (`include_time_delta=True`): $t_{i+1} - t_i$, included only when a valid `time` column is consistently present across all tracks.

**Leakage Guards:**
- `track_id`, `motion_model`, simulation parameters (`D`, `velocity`, `kappa`, `alpha`, etc.), and noiseless `true_positions` are strictly excluded from input sequences and explicitly checked against `FORBIDDEN_LEAKAGE_COLUMNS`.
- Targets use the five exact Phase 2 top-level mechanism labels:
  `brownian`, `directed`, `confined`, `subdiffusion_ctrw`, `switching`.

---

## 2. Masking and Variable-Length Handling

- **Frame gaps without interpolation:** If consecutive observations have `frame[i+1] - frame[i] != 1` (missed detection / blinking gap), the step is **not** interpolated; instead, `valid_mask[i]` is set to `False` and its channel entries are zeroed (or rejected if `handle_frame_gaps="reject"`).
- **Batch padding:** `pad_sequence_batch` zero-pads shorter sequences in a mini-batch to `(B, C, T_max)` alongside a boolean mask `(B, T_max)` (`True` only on valid consecutive steps).
- **Mask-aware model forward pass (`src/deep_learning/models.py`):**
  - Input tensors are multiplied by `mask` before convolutions and after each convolutional block.
  - Temporal aggregation concatenates **masked global average pooling** (dividing strictly by valid step count $\sum_t m_t$) and **masked global max pooling** (filling invalid positions with $-\infty$ before taking the maximum). Thus padded zeros and gap slots cannot dilute averages or dominate maxima.

---

## 3. Model Architecture (`TemporalCNN`)

Designed to remain compact for CPU training on Windows machines with 8 GB RAM:
1. Configurable 1D convolutional blocks (`conv_channels=(32, 64)`, `kernel_sizes=(3, 3)` with symmetric padding `k // 2`), optional `BatchNorm1d`, `ReLU`, and `Dropout` (`0.2`).
2. Mask-aware concatenation of `[masked_mean_pool, masked_max_pool]` producing a `2 * C_last` trajectory embedding.
3. Two-layer fully connected classification head (`Linear -> ReLU -> Dropout -> Linear`) outputting 5-class logits.

---

## 4. Train-Only Normalization (`SequenceScaler`)

- Statistics are computed **exclusively** over valid (`valid_mask == True`) time steps in the training partition.
- **Global channel scaling vs. per-track normalization:** By default (`center=False`), channels are scaled by their global training-set root-mean-square (`sqrt(mean(x^2))`), keeping zero displacements at `0.0`, preserving signed `dx`/`dy` directional symmetry, and retaining relative physical displacement-scale differences between slow confined/subdiffusive trajectories and fast diffusive/directed trajectories.
- **Physical interpretation note:** After scaling, displacement magnitudes are expressed in dimensionless units normalized to the training-set RMS step scale rather than raw coordinate units. Because scaling depends on the training population, out-of-distribution shifts in diffusivity $D$ or frame interval $\Delta t$ shift input magnitudes at test time.
- Channels with near-zero variance safely fall back to `scale = 1.0` with a warning.

---

## 5. Training and Evaluation Protocol

- **Track-level 3-way split (`split_sequences_train_val_test`):** Unique `track_id`s are partitioned into disjoint training, validation, and test sets (stratified when class counts allow). Observations from the same track never span multiple partitions.
- **Optimization (`train_temporal_cnn`):** Cross-entropy loss with Adam optimizer (`lr=1e-3`), CPU default (`device="cpu"`), optional CUDA only when explicitly available, validation-loss early stopping, and best-checkpoint restoration. The test set is never used for early stopping or hyperparameter tuning.
- **Metrics & Comparison (`src/deep_learning/evaluation.py`):** Reports accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1, and confusion matrix, plus direct comparison with Phase 3 Random Forest and SVM trained on `train_track_ids` and evaluated on the identical `test_track_ids`.
- **Artifact tracking (`save_experiment_artifacts`):** Saves config, seed, class mapping, scaler parameters, partition track IDs, training history, validation summary, test metrics, comparison table, and `best_model.pt`.

---

## 6. Dependency Installation (CPU-Only PyTorch on Windows)

PyTorch is not pre-installed in the project virtual environment. Do not install CUDA builds on Intel integrated graphics machines. To install CPU-only PyTorch into `.venv` when ready to run training:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 7. Known Scientific and Computational Limitations

- **CPU runtime & small-data scope:** Compact 1D CNNs train efficiently on CPU for hundreds of short trajectories, but large parameter sweeps may still take minutes without GPU acceleration.
- **Global scale sensitivity:** Global RMS scaling preserves relative speed differences in-distribution, meaning strong domain shifts in $\Delta t$ or $D$ can degrade generalization unless scale-invariant features or physics constraints are introduced.
- **No intra-track segmentation:** `TemporalCNN` produces a single trajectory-level label for `switching` trajectories rather than per-frame state segmentation.
- **Synthetic training data only:** No experimental intracellular trajectories are used, and no biological generalization is claimed.
