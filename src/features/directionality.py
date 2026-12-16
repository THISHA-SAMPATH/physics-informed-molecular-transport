"""Directional persistence, turning angles, efficiency, and autocorrelation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class DirectionalityMetrics:
    """Geometric and directional statistics for a single 2D trajectory."""

    trajectory_efficiency: float
    directional_persistence: float
    mean_turning_angle: float
    std_turning_angle: float
    displacement_autocorrelation_lag1: float
    num_valid_turning_angles: int
    num_adjacent_consecutive_pairs: int


def compute_trajectory_efficiency(
    positions: np.ndarray,
    path_length: float | None = None,
) -> float:
    """Compute net-to-total path length ratio in [0, 1], or NaN if undefined."""
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) < 2:
        return float("nan")

    if path_length is None:
        steps = np.diff(pos, axis=0)
        total_path = float(np.sum(np.hypot(steps[:, 0], steps[:, 1])))
    else:
        total_path = float(path_length)

    if total_path <= 0.0 or not math.isfinite(total_path):
        return float("nan")

    net_disp = float(np.hypot(pos[-1, 0] - pos[0, 0], pos[-1, 1] - pos[0, 1]))
    return min(max(net_disp / total_path, 0.0), 1.0)


def compute_directionality_metrics(
    frames: np.ndarray,
    positions: np.ndarray,
    *,
    min_autocorr_pairs: int = 2,
) -> DirectionalityMetrics:
    """Compute efficiency, persistence, turning angles, and lag-1 autocorrelation.

    Adjacent step pairs are restricted to contiguous consecutive frames
    (``frame[i+1] - frame[i] == 1`` and ``frame[i+2] - frame[i+1] == 1``) so
    missing-frame gaps are never treated as single-frame steps.
    """
    frames_arr = np.asarray(frames, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)
    if len(pos) < 2:
        return DirectionalityMetrics(
            trajectory_efficiency=float("nan"),
            directional_persistence=float("nan"),
            mean_turning_angle=float("nan"),
            std_turning_angle=float("nan"),
            displacement_autocorrelation_lag1=float("nan"),
            num_valid_turning_angles=0,
            num_adjacent_consecutive_pairs=0,
        )

    step_vectors = np.diff(pos, axis=0)
    step_lengths = np.hypot(step_vectors[:, 0], step_vectors[:, 1])
    path_length = float(np.sum(step_lengths))
    efficiency = compute_trajectory_efficiency(pos, path_length=path_length)

    if len(pos) < 3:
        return DirectionalityMetrics(
            trajectory_efficiency=efficiency,
            directional_persistence=float("nan"),
            mean_turning_angle=float("nan"),
            std_turning_angle=float("nan"),
            displacement_autocorrelation_lag1=float("nan"),
            num_valid_turning_angles=0,
            num_adjacent_consecutive_pairs=0,
        )

    frame_diffs = np.diff(frames_arr)
    adjacent_consecutive = (frame_diffs[:-1] == 1) & (frame_diffs[1:] == 1)
    n_adjacent = int(np.sum(adjacent_consecutive))

    # Turning angles and directional persistence require non-zero step vectors.
    valid_angle_mask = (
        adjacent_consecutive
        & (step_lengths[:-1] > 0.0)
        & (step_lengths[1:] > 0.0)
    )
    n_angles = int(np.sum(valid_angle_mask))
    if n_angles > 0:
        v1 = step_vectors[:-1][valid_angle_mask]
        v2 = step_vectors[1:][valid_angle_mask]
        norms1 = step_lengths[:-1][valid_angle_mask]
        norms2 = step_lengths[1:][valid_angle_mask]
        cosines = np.sum(v1 * v2, axis=1) / (norms1 * norms2)
        cosines = np.clip(cosines, -1.0, 1.0)
        angles = np.arccos(cosines)

        persistence = float(np.mean(cosines))
        mean_angle = float(np.mean(angles))
        std_angle = (
            float(np.std(angles, ddof=1)) if n_angles >= 2 else float("nan")
        )
    else:
        persistence = float("nan")
        mean_angle = float("nan")
        std_angle = float("nan")

    # Uncentered normalized lag-1 displacement autocorrelation over contiguous steps.
    if n_adjacent >= min_autocorr_pairs:
        u1 = step_vectors[:-1][adjacent_consecutive]
        u2 = step_vectors[1:][adjacent_consecutive]
        denom = math.sqrt(float(np.sum(u1 * u1) * np.sum(u2 * u2)))
        if denom > 0.0:
            autocorr = float(np.sum(u1 * u2) / denom)
            autocorr = min(max(autocorr, -1.0), 1.0)
        else:
            autocorr = float("nan")
    else:
        autocorr = float("nan")

    return DirectionalityMetrics(
        trajectory_efficiency=efficiency,
        directional_persistence=persistence,
        mean_turning_angle=mean_angle,
        std_turning_angle=std_angle,
        displacement_autocorrelation_lag1=autocorr,
        num_valid_turning_angles=n_angles,
        num_adjacent_consecutive_pairs=n_adjacent,
    )
