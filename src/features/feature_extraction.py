"""High-level trajectory feature extraction combining kinematics and MSD fits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe
from src.features.anomalous_diffusion import estimate_anomalous_diffusion
from src.features.msd import compute_time_averaged_msd
from src.features.trajectory_features import compute_single_track_kinematic_features

OBSERVABLE_FEATURE_COLUMNS: tuple[str, ...] = (
    "num_observations",
    "frame_span",
    "num_missing_frames",
    "track_duration",
    "path_length",
    "net_displacement",
    "mean_step_length",
    "median_step_length",
    "std_step_length",
    "mean_squared_step_displacement",
    "radius_of_gyration",
    "net_to_rg_ratio",
    "trajectory_efficiency",
    "mean_speed",
    "directional_persistence",
    "mean_turning_angle",
    "std_turning_angle",
    "displacement_autocorrelation_lag1",
    "zero_step_fraction",
    "anomalous_exponent_alpha",
    "anomalous_k_alpha",
    "anomalous_fit_r2",
    "anomalous_fit_rmse_log",
)


def extract_trajectory_features(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    dt: float | None = None,
    max_msd_lag: int | None = None,
    msd_lag_fraction: float = 0.5,
    min_usable_msd_lags: int = 3,
) -> pd.DataFrame:
    """Extract trajectory-level physical and geometric features for all tracks.

    Only observable trajectory columns (``track_id``, ``frame``, ``x``, ``y``,
    and optional ``time``) are read. Ground-truth labels and simulation
    parameters are never inspected or included.
    """
    if isinstance(data, TrajectoryDataset):
        df = data.data
        resolved_dt = dt if dt is not None else data.metadata.frame_interval
    else:
        df, _ = validate_trajectory_dataframe(data)
        resolved_dt = dt

    has_time = "time" in df.columns
    rows: list[dict[str, object]] = []

    for track_id, group in df.groupby("track_id", sort=False):
        frames = group["frame"].to_numpy(dtype=np.int64)
        positions = group[["x", "y"]].to_numpy(dtype=np.float64)
        times = (
            group["time"].to_numpy(dtype=np.float64) if has_time else None
        )

        row = compute_single_track_kinematic_features(
            track_id=track_id,
            frames=frames,
            positions=positions,
            times=times,
            dt=resolved_dt,
        )

        frame_span = int(row["frame_span"])
        if max_msd_lag is not None:
            effective_lag = max_msd_lag
        elif frame_span >= 4:
            effective_lag = max(3, int(frame_span * msd_lag_fraction))
        else:
            effective_lag = max(1, frame_span - 1)

        if len(frames) >= 2:
            msd_res = compute_time_averaged_msd(
                group,
                track_id=track_id,
                max_lag=effective_lag,
                dt=resolved_dt,
            )
            anom = estimate_anomalous_diffusion(
                msd_res,
                min_usable_lags=min_usable_msd_lags,
            )
            row["anomalous_exponent_alpha"] = anom.alpha
            row["anomalous_k_alpha"] = anom.k_alpha
            row["anomalous_fit_r2"] = anom.r_squared
            row["anomalous_fit_rmse_log"] = anom.rmse_log
        else:
            row["anomalous_exponent_alpha"] = float("nan")
            row["anomalous_k_alpha"] = float("nan")
            row["anomalous_fit_r2"] = float("nan")
            row["anomalous_fit_rmse_log"] = float("nan")

        rows.append(row)

    ordered_cols = ["track_id", *OBSERVABLE_FEATURE_COLUMNS]
    return pd.DataFrame(rows, columns=ordered_cols)
