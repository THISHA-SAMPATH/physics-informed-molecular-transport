# Physics-Informed AI for Intracellular Molecular Transport Analysis

**Research-oriented computational project | Machine Learning | Biophysics | Single-Particle Tracking**

## Overview

This project investigates machine learning approaches for analysing intracellular molecular transport using single-particle tracking (SPT) trajectories.

The objective is to develop a reproducible computational framework for characterising molecular motion, estimating physical parameters and evaluating prediction reliability under noisy and unfamiliar observation conditions.

## Research Questions

- How reliably can different molecular motion patterns be identified from short trajectories?
- Can machine learning estimate meaningful physical parameters from noisy observations?
- Can physics-informed constraints improve generalisation?
- Can uncertainty estimation identify unreliable predictions under distribution shifts?

These questions are exploratory. Research gaps and novelty will be established through literature review and controlled experiments.

## Motion Models

- Free diffusion
- Directed motion
- Confined diffusion
- Subdiffusion
- State-switching motion (planned)

## Methodology

1. Trajectory data ingestion and quality control.
2. Synthetic trajectory generation.
3. Statistical and physical baselines.
4. Machine learning model development.
5. Physics-guided inference.
6. Uncertainty and robustness evaluation.
7. Benchmark comparison and visualisation.

## Technology

- **Currently used (Phase 1):** Python 3.12, NumPy, Pandas, SciPy, Matplotlib, JupyterLab.
- **Planned for later phases:** Scikit-learn, PyTorch.

## Input Data Format (Phase 1)

Trajectory ingestion currently supports **CSV files** containing 2D single-particle tracking (SPT) coordinates over discrete frames.

### Required CSV Columns

| Column | Type | Description |
| --- | --- | --- |
| `track_id` | integer or non-empty string | Identifier of a tracked particle |
| `frame` | integer | Discrete observation frame index |
| `x` | finite float | Particle x-coordinate (in unspecified coordinate units) |
| `y` | finite float | Particle y-coordinate (in unspecified coordinate units) |

### Optional CSV Columns

| Column | Type | Description |
| --- | --- | --- |
| `time` | finite float | Observation timestamp (non-decreasing within each track; unspecified time units) |

No coordinate units or frame intervals are assumed from CSV data alone. Physical quantities (such as diffusion coefficients) are not computed unless explicit physical scaling metadata is supplied.

## Usage: Trajectory Loader, Basic Analysis, and Plots

```python
from src.data import (
    load_trajectory_csv,
    plot_displacement_vs_frame,
    plot_multiple_tracks,
    plot_xy_trajectory,
    summarize_trajectories,
)

dataset = load_trajectory_csv("path/to/trajectories.csv")
print(dataset.report)

summary = summarize_trajectories(dataset)
print(summary.track_summary)
print(summary.overview)

plot_xy_trajectory(dataset, track_id=dataset.data["track_id"].iloc[0])
plot_multiple_tracks(dataset)
plot_displacement_vs_frame(dataset)
```

## Running Tests

Run the automated `unittest` suite from the repository root using the project virtual environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Repository Structure

- `data/` — datasets and synthetic trajectories
- `notebooks/` — exploratory research
- `src/` — reusable implementation
- `tests/` — validation and unit tests
- `configs/` — experiment configurations
- `results/` — generated experimental outputs

## Current Status

**Stage:** Phase 1 — SPT Trajectory Data Foundation completed.

Implemented in `src/data/` and `tests/`:
- CSV trajectory loader (`load_trajectory_csv`) and schema contract (`TrajectoryMetadata`, `TrajectoryDataset`)
- Structural and numeric validation (`validate_trajectory_dataframe`) with duplicate `(track_id, frame)` detection and per-track missing frame reporting
- Basic coordinate-unit analysis (`compute_frame_displacements`, `summarize_tracks`, `compute_track_length_statistics`, `summarize_trajectories`)
- Matplotlib visualizations (`plot_xy_trajectory`, `plot_multiple_tracks`, `plot_displacement_vs_frame`)
- Programmatic `unittest` suite covering loader, validation, analysis, and visualization

No experimental biological dataset is included, and no biological validation or novel scientific contribution is claimed at this stage.

## Known Limitations

- **No assumed physical scales:** Spatial displacements are reported in raw coordinate units; diffusion coefficients and physical velocities are not estimated without verified coordinate units and frame interval metadata.
- **2D coordinates only:** Current schema requires `(x, y)` and does not yet ingest 3D (`z`) trajectories or raw microscopy video.
- **Missing-frame handling:** Missing frames within tracks are detected and reflected in `delta_frame > 1`, but interpolation, blinking correction, and drift correction are not implemented.
- **No motion classification or ML models:** Motion-regime classification, physical baselines (MSD fitting), state switching, and physics-informed ML models are deferred to subsequent phases.

## Reproducibility

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Research Integrity

Simulation results will be distinguished from experimental biological validation. Comparisons will use appropriate established baselines, and limitations will be documented.

