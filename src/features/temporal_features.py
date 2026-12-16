"""Experimental chronological temporal-window features for SPT trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe
from src.features.directionality import compute_directionality_metrics

LOCAL_WINDOW_FEATURE_NAMES: tuple[str, ...] = (
    "local_mean_step_length",
    "local_trajectory_efficiency",
    "local_directional_persistence",
    "local_mean_turning_angle",
    "local_std_turning_angle",
    "local_displacement_autocorrelation_lag1",
)

WINDOW_AGGREGATIONS: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "max",
    "half_diff",
)

TEMPORAL_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    f"{feat}_{agg}"
    for feat in LOCAL_WINDOW_FEATURE_NAMES
    for agg in WINDOW_AGGREGATIONS
)


@dataclass(frozen=True)
class TemporalWindowConfig:
    """Configuration for chronological trajectory windowing.

    Notes
    -----
    Trailing incomplete windows shorter than ``min_window_observations`` are
    excluded rather than padded or merged so local estimates remain comparable.
    ``local_std_turning_angle`` requires at least 2 valid adjacent turning-angle
    pairs inside a window, and ``local_displacement_autocorrelation_lag1``
    requires at least ``min_autocorr_pairs`` contiguous consecutive step pairs.
    """

    window_size: int = 10
    stride: int = 10
    min_window_observations: int = 5
    min_autocorr_pairs: int = 3

    def __post_init__(self) -> None:
        if self.window_size < 3:
            raise ValueError(f"window_size must be >= 3, got {self.window_size}.")
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}.")
        if self.min_window_observations < 3 or self.min_window_observations > self.window_size:
            raise ValueError(
                "min_window_observations must lie in [3, window_size]."
            )
        if self.min_autocorr_pairs < 2:
            raise ValueError(
                f"min_autocorr_pairs must be >= 2, got {self.min_autocorr_pairs}."
            )


def _compute_window_local_features(
    frames: np.ndarray,
    positions: np.ndarray,
    *,
    min_autocorr_pairs: int,
) -> dict[str, float]:
    """Compute local kinematics inside one chronological trajectory window.

    Missing frames are never interpolated: ``local_mean_step_length`` uses only
    consecutive pairs (``delta_frame == 1``), and directional/autocorrelation
    metrics use only contiguous consecutive step pairs.
    """
    frame_diffs = np.diff(frames)
    consec_mask = frame_diffs == 1
    step_vectors = np.diff(positions, axis=0)
    step_lengths = np.hypot(step_vectors[:, 0], step_vectors[:, 1])

    consec_steps = step_lengths[consec_mask]
    local_mean_step = (
        float(np.mean(consec_steps)) if len(consec_steps) > 0 else float("nan")
    )

    dir_metrics = compute_directionality_metrics(
        frames,
        positions,
        min_autocorr_pairs=min_autocorr_pairs,
    )

    return {
        "local_mean_step_length": local_mean_step,
        "local_trajectory_efficiency": dir_metrics.trajectory_efficiency,
        "local_directional_persistence": dir_metrics.directional_persistence,
        "local_mean_turning_angle": dir_metrics.mean_turning_angle,
        "local_std_turning_angle": dir_metrics.std_turning_angle,
        "local_displacement_autocorrelation_lag1": dir_metrics.displacement_autocorrelation_lag1,
    }


def _slice_chronological_windows(
    n_obs: int,
    config: TemporalWindowConfig,
) -> list[tuple[int, int]]:
    """Return ordered ``(start_idx, end_idx)`` slices for a track of length ``n_obs``."""
    if n_obs < config.min_window_observations:
        return []
    if n_obs <= config.window_size:
        return [(0, n_obs)]

    slices: list[tuple[int, int]] = []
    start = 0
    while start < n_obs:
        end = min(start + config.window_size, n_obs)
        if end - start >= config.min_window_observations:
            slices.append((start, end))
        if end == n_obs:
            break
        start += config.stride
    return slices


def compute_single_track_temporal_features(
    *,
    track_id: Any,
    frames: np.ndarray,
    positions: np.ndarray,
    config: TemporalWindowConfig | None = None,
) -> dict[str, Any]:
    """Compute chronological window-aggregated features for a single trajectory."""
    cfg = config or TemporalWindowConfig()
    frames_arr = np.asarray(frames, dtype=np.int64)
    pos = np.asarray(positions, dtype=np.float64)

    if len(frames_arr) != len(pos) or pos.ndim != 2 or pos.shape[1] != 2:
        raise ValueError("frames (N,) and positions (N, 2) must have matching shapes.")
    if not np.all(np.isfinite(pos)):
        raise ValueError("positions must contain only finite coordinates.")

    if len(frames_arr) >= 2:
        sort_order = np.argsort(frames_arr, kind="mergesort")
        frames_arr = frames_arr[sort_order]
        pos = pos[sort_order]
        if np.any(np.diff(frames_arr) <= 0):
            raise ValueError("frames must not contain duplicate frame indices.")

    row: dict[str, Any] = {"track_id": track_id}
    slices = _slice_chronological_windows(len(frames_arr), cfg)

    if not slices:
        for col in TEMPORAL_FEATURE_COLUMNS:
            row[col] = float("nan")
        return row

    window_records = [
        _compute_window_local_features(
            frames_arr[start:end],
            pos[start:end],
            min_autocorr_pairs=cfg.min_autocorr_pairs,
        )
        for start, end in slices
    ]

    n_windows = len(window_records)
    mid = n_windows // 2

    for feat_name in LOCAL_WINDOW_FEATURE_NAMES:
        vals = np.array([rec[feat_name] for rec in window_records], dtype=np.float64)
        finite_vals = vals[np.isfinite(vals)]

        if len(finite_vals) >= 1:
            row[f"{feat_name}_mean"] = float(np.mean(finite_vals))
            row[f"{feat_name}_min"] = float(np.min(finite_vals))
            row[f"{feat_name}_max"] = float(np.max(finite_vals))
        else:
            row[f"{feat_name}_mean"] = float("nan")
            row[f"{feat_name}_min"] = float("nan")
            row[f"{feat_name}_max"] = float("nan")

        row[f"{feat_name}_std"] = (
            float(np.std(finite_vals, ddof=1))
            if len(finite_vals) >= 2
            else float("nan")
        )

        if n_windows >= 2:
            first_half = vals[:mid]
            second_half = vals[mid:]
            first_valid = first_half[np.isfinite(first_half)]
            second_valid = second_half[np.isfinite(second_half)]
            if len(first_valid) >= 1 and len(second_valid) >= 1:
                half_diff = float(np.mean(second_valid) - np.mean(first_valid))
            else:
                half_diff = float("nan")
        else:
            half_diff = float("nan")

        row[f"{feat_name}_half_diff"] = (
            half_diff if math.isfinite(half_diff) else float("nan")
        )

    return row


def extract_temporal_window_features(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    config: TemporalWindowConfig | None = None,
) -> pd.DataFrame:
    """Extract chronological temporal-window features for all observable tracks."""
    cfg = config or TemporalWindowConfig()
    if isinstance(data, TrajectoryDataset):
        df = data.data
    else:
        df, _ = validate_trajectory_dataframe(data)

    rows = [
        compute_single_track_temporal_features(
            track_id=track_id,
            frames=group["frame"].to_numpy(dtype=np.int64),
            positions=group[["x", "y"]].to_numpy(dtype=np.float64),
            config=cfg,
        )
        for track_id, group in df.groupby("track_id", sort=False)
    ]
    return pd.DataFrame(rows, columns=["track_id", *TEMPORAL_FEATURE_COLUMNS])
