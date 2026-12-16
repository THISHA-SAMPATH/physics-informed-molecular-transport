"""Single-trajectory kinematic and geometric feature computation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.features.directionality import compute_directionality_metrics


def compute_radius_of_gyration(positions: np.ndarray) -> float:
    """Compute the 2D radius of gyration around the trajectory centroid."""
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) == 0:
        return float("nan")
    if len(pos) == 1:
        return 0.0
    centroid = np.mean(pos, axis=0)
    sq_dists = np.sum((pos - centroid) ** 2, axis=1)
    return math.sqrt(float(np.mean(sq_dists)))


def compute_single_track_kinematic_features(
    *,
    track_id: Any,
    frames: np.ndarray,
    positions: np.ndarray,
    times: np.ndarray | None = None,
    dt: float | None = None,
) -> dict[str, Any]:
    """Compute interpretable single-track features without assuming missing scales.

    Undefined quantities (e.g., step statistics on a 1-observation track,
    turning angles on zero-displacement steps, or mean speed without physical
    time) are explicitly set to ``numpy.nan``.
    """
    frames_arr = np.asarray(frames, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)

    if len(frames_arr) != len(pos) or pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError("frames (N,) and positions (N, 2) must have matching shapes.")
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions must contain only finite coordinates.")
    if times is not None and (len(times) != len(pos) or not np.all(np.isfinite(times))):
        raise ValueError("times must match positions length and contain finite values.")
    if dt is not None and (not math.isfinite(dt) or dt <= 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")

    n_obs = int(len(pos))
    frame_span = int(frames_arr[-1] - frames_arr[0] + 1) if n_obs >= 1 else 0
    num_missing = int(frame_span - len(np.unique(frames_arr))) if n_obs >= 1 else 0

    if n_obs >= 2:
        if times is not None:
            track_duration = float(times[-1] - times[0])
        elif dt is not None:
            track_duration = float((frames_arr[-1] - frames_arr[0]) * dt)
        else:
            track_duration = float("nan")
    else:
        track_duration = float("nan")

    rg = compute_radius_of_gyration(pos)

    if n_obs < 2:
        return {
            "track_id": track_id,
            "num_observations": n_obs,
            "frame_span": frame_span,
            "num_missing_frames": num_missing,
            "track_duration": track_duration,
            "path_length": 0.0,
            "net_displacement": 0.0,
            "mean_step_length": float("nan"),
            "median_step_length": float("nan"),
            "std_step_length": float("nan"),
            "mean_squared_step_displacement": float("nan"),
            "radius_of_gyration": rg,
            "net_to_rg_ratio": float("nan"),
            "trajectory_efficiency": float("nan"),
            "mean_speed": float("nan"),
            "directional_persistence": float("nan"),
            "mean_turning_angle": float("nan"),
            "std_turning_angle": float("nan"),
            "displacement_autocorrelation_lag1": float("nan"),
            "zero_step_fraction": float("nan"),
        }

    step_vectors = np.diff(pos, axis=0)
    step_lengths = np.hypot(step_vectors[:, 0], step_vectors[:, 1])
    sq_steps = step_lengths * step_lengths
    path_length = float(np.sum(step_lengths))
    net_disp = float(np.hypot(pos[-1, 0] - pos[0, 0], pos[-1, 1] - pos[0, 1]))

    mean_step = float(np.mean(step_lengths))
    median_step = float(np.median(step_lengths))
    std_step = (
        float(np.std(step_lengths, ddof=1)) if len(step_lengths) >= 2 else float("nan")
    )
    mssd = float(np.mean(sq_steps))
    zero_step_fraction = float(np.mean(step_lengths == 0.0))

    if math.isfinite(track_duration) and track_duration > 0.0:
        mean_speed = float(path_length / track_duration)
    else:
        mean_speed = float("nan")

    net_to_rg = float(net_disp / rg) if rg > 0.0 else float("nan")

    dir_metrics = compute_directionality_metrics(frames_arr, pos)

    return {
        "track_id": track_id,
        "num_observations": n_obs,
        "frame_span": frame_span,
        "num_missing_frames": num_missing,
        "track_duration": track_duration,
        "path_length": path_length,
        "net_displacement": net_disp,
        "mean_step_length": mean_step,
        "median_step_length": median_step,
        "std_step_length": std_step,
        "mean_squared_step_displacement": mssd,
        "radius_of_gyration": rg,
        "net_to_rg_ratio": net_to_rg,
        "trajectory_efficiency": dir_metrics.trajectory_efficiency,
        "mean_speed": mean_speed,
        "directional_persistence": dir_metrics.directional_persistence,
        "mean_turning_angle": dir_metrics.mean_turning_angle,
        "std_turning_angle": dir_metrics.std_turning_angle,
        "displacement_autocorrelation_lag1": dir_metrics.displacement_autocorrelation_lag1,
        "zero_step_fraction": zero_step_fraction,
    }
