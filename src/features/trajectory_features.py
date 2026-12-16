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

    Step-level distribution metrics (``mean_step_length``, ``median_step_length``,
    ``std_step_length``, ``mean_squared_step_displacement``, and
    ``zero_step_fraction``) are computed strictly from consecutive observation
    pairs (``delta_frame == 1`` after sorting by ``frame``) so multi-frame gaps
    are never mixed with single-frame displacements.

    Undefined quantities (e.g., step statistics when no consecutive observation
    pairs exist, turning angles on zero-displacement steps, or mean speed
    without physical time) are explicitly set to ``numpy.nan``.
    """
    frames_arr = np.asarray(frames, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)

    if len(frames_arr) != len(pos) or pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError("frames (N,) and positions (N, 2) must have matching shapes.")
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions must contain only finite coordinates.")
    if times is not None:
        times_arr = np.asarray(times, dtype=np.float64)
        if len(times_arr) != len(pos) or not np.all(np.isfinite(times_arr)):
            raise ValueError(
                "times must match positions length and contain finite values."
            )
    else:
        times_arr = None
    if dt is not None and (not math.isfinite(dt) or dt <= 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")

    # Ensure deterministic frame ordering and reject duplicate frame indices.
    if len(frames_arr) >= 2:
        sort_order = np.argsort(frames_arr, kind="mergesort")
        frames_arr = frames_arr[sort_order]
        pos = pos[sort_order]
        if times_arr is not None:
            times_arr = times_arr[sort_order]
        if np.any(np.diff(frames_arr) <= 0):
            raise ValueError("frames must not contain duplicate frame indices.")

    n_obs = int(len(pos))
    frame_span = int(frames_arr[-1] - frames_arr[0] + 1) if n_obs >= 1 else 0
    num_missing = int(frame_span - len(np.unique(frames_arr))) if n_obs >= 1 else 0

    if n_obs >= 2:
        if times_arr is not None:
            track_duration = float(times_arr[-1] - times_arr[0])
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

    frame_diffs = np.diff(frames_arr)
    consec_mask = frame_diffs == 1

    step_vectors = np.diff(pos, axis=0)
    step_lengths = np.hypot(step_vectors[:, 0], step_vectors[:, 1])
    path_length = float(np.sum(step_lengths))
    net_disp = float(np.hypot(pos[-1, 0] - pos[0, 0], pos[-1, 1] - pos[0, 1]))

    consec_steps = step_lengths[consec_mask]
    n_consec = int(len(consec_steps))
    if n_consec > 0:
        consec_sq_steps = consec_steps * consec_steps
        mean_step = float(np.mean(consec_steps))
        median_step = float(np.median(consec_steps))
        std_step = (
            float(np.std(consec_steps, ddof=1)) if n_consec >= 2 else float("nan")
        )
        mssd = float(np.mean(consec_sq_steps))
        zero_step_fraction = float(np.mean(consec_steps == 0.0))
    else:
        mean_step = float("nan")
        median_step = float("nan")
        std_step = float("nan")
        mssd = float("nan")
        zero_step_fraction = float("nan")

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
