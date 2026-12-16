"""Time-averaged and ensemble Mean Squared Displacement (MSD) calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import warnings

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe


@dataclass(frozen=True)
class MSDResult:
    """Container for time-averaged or ensemble-averaged MSD outputs."""

    lag_frames: np.ndarray
    lag_time: np.ndarray
    msd: np.ndarray
    msd_std: np.ndarray
    msd_sem: np.ndarray
    num_pairs: np.ndarray
    num_contributing_tracks: np.ndarray
    is_ensemble: bool
    has_physical_time: bool
    coordinate_units: str | None = None
    time_units: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dataframe(self) -> pd.DataFrame:
        """Convert MSD arrays into a structured pandas DataFrame."""
        return pd.DataFrame(
            {
                "lag_frames": self.lag_frames,
                "lag_time": self.lag_time,
                "msd": self.msd,
                "msd_std": self.msd_std,
                "msd_sem": self.msd_sem,
                "num_pairs": self.num_pairs,
                "num_contributing_tracks": self.num_contributing_tracks,
            }
        )


def _unwrap_validated(
    data: pd.DataFrame | TrajectoryDataset,
) -> tuple[pd.DataFrame, float | None, str | None, str | None]:
    """Extract validated trajectory DataFrame and metadata hints."""
    if isinstance(data, TrajectoryDataset):
        return (
            data.data,
            data.metadata.frame_interval,
            data.metadata.coordinate_units,
            data.metadata.time_units,
        )
    validated_df, _ = validate_trajectory_dataframe(data)
    return validated_df, None, None, None


def _resolve_dt_from_track(
    frames: np.ndarray,
    times: np.ndarray | None,
    dt: float | None,
) -> float | None:
    """Resolve frame interval dt without inventing an assumed physical scale."""
    if dt is not None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Frame interval 'dt' must be finite and > 0, got {dt!r}.")
        return float(dt)

    if times is not None and len(frames) >= 2:
        frame_diffs = np.diff(frames)
        time_diffs = np.diff(times)
        valid = frame_diffs > 0
        if np.any(valid):
            ratios = time_diffs[valid] / frame_diffs[valid]
            if np.all(ratios > 0) and np.allclose(ratios, ratios[0], rtol=1e-4, atol=1e-9):
                return float(np.median(ratios))
    return None


def _squared_displacements_for_lag(
    frames: np.ndarray,
    positions: np.ndarray,
    lag_frames: int,
) -> np.ndarray:
    """Return squared Euclidean displacements for exact frame lag without interpolation."""
    targets = frames + lag_frames
    indices = np.searchsorted(frames, targets)
    clipped = np.minimum(indices, len(frames) - 1)
    valid = (indices < len(frames)) & (frames[clipped] == targets)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64)

    disp = positions[indices[valid]] - positions[valid]
    return np.sum(disp * disp, axis=1)


def diagnose_msd(msd_result: MSDResult) -> tuple[str, ...]:
    """Inspect an MSDResult for zero, negative, or insufficient lag points."""
    diag_warnings: list[str] = list(msd_result.warnings)
    valid_mask = np.isfinite(msd_result.msd) & (msd_result.num_pairs > 0)
    valid_msd = msd_result.msd[valid_mask]

    if len(valid_msd) == 0:
        diag_warnings.append("MSD contains no valid lag points with displacement pairs.")
        return tuple(dict.fromkeys(diag_warnings))

    if np.any(valid_msd < 0.0):
        diag_warnings.append("MSD contains negative values, which are non-physical.")

    zero_count = int(np.sum(valid_msd == 0.0))
    if zero_count > 0:
        diag_warnings.append(
            f"MSD contains {zero_count} zero value(s); log-log scaling excludes non-positive lags."
        )

    positive_count = int(np.sum(valid_msd > 0.0))
    if positive_count < 3:
        diag_warnings.append(
            f"Only {positive_count} positive MSD lag point(s) available; insufficient for reliable scaling diagnostics."
        )

    return tuple(dict.fromkeys(diag_warnings))


def compute_time_averaged_msd(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    track_id: Any | None = None,
    max_lag: int | None = None,
    dt: float | None = None,
    coordinate_units: str | None = None,
    time_units: str | None = None,
) -> MSDResult:
    """Compute time-averaged MSD(tau) for a single trajectory respecting frame gaps.

    Missing frames are never interpolated; a pair ``(i, j)`` contributes to
    frame lag ``m`` only when ``frame[j] - frame[i] == m``.
    """
    df, meta_dt, meta_coord_units, meta_time_units = _unwrap_validated(data)
    resolved_coord_units = coordinate_units if coordinate_units is not None else meta_coord_units
    resolved_time_units = time_units if time_units is not None else meta_time_units

    unique_ids = list(df["track_id"].drop_duplicates())
    if track_id is None:
        if len(unique_ids) != 1:
            raise ValueError(
                "Dataset contains multiple tracks; specify 'track_id' for time-averaged MSD "
                "or call compute_ensemble_msd()."
            )
        selected_id = unique_ids[0]
    else:
        if track_id not in set(unique_ids):
            raise KeyError(f"Track identifier {track_id!r} not found in dataset.")
        selected_id = track_id

    track_df = df.loc[df["track_id"] == selected_id]
    frames = track_df["frame"].to_numpy(dtype=np.int64)
    positions = track_df[["x", "y"]].to_numpy(dtype=np.float64)
    times = (
        track_df["time"].to_numpy(dtype=np.float64)
        if "time" in track_df.columns
        else None
    )

    resolved_dt = _resolve_dt_from_track(frames, times, dt if dt is not None else meta_dt)
    frame_span_lag = int(frames[-1] - frames[0]) if len(frames) >= 2 else 0

    if max_lag is not None:
        if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 1:
            raise ValueError(f"max_lag must be an integer >= 1, got {max_lag!r}.")
        effective_max_lag = min(int(max_lag), frame_span_lag)
    else:
        effective_max_lag = frame_span_lag

    if effective_max_lag < 1:
        empty_result = MSDResult(
            lag_frames=np.empty(0, dtype=np.int64),
            lag_time=np.empty(0, dtype=np.float64),
            msd=np.empty(0, dtype=np.float64),
            msd_std=np.empty(0, dtype=np.float64),
            msd_sem=np.empty(0, dtype=np.float64),
            num_pairs=np.empty(0, dtype=np.int64),
            num_contributing_tracks=np.empty(0, dtype=np.int64),
            is_ensemble=False,
            has_physical_time=resolved_dt is not None,
            coordinate_units=resolved_coord_units,
            time_units=resolved_time_units,
            warnings=("Track has fewer than 2 observations; no lag displacements exist.",),
        )
        return empty_result

    lags = np.arange(1, effective_max_lag + 1, dtype=np.int64)
    lag_times = (
        lags.astype(np.float64) * resolved_dt
        if resolved_dt is not None
        else np.full(len(lags), np.nan, dtype=np.float64)
    )
    msd_vals = np.full(len(lags), np.nan, dtype=np.float64)
    msd_stds = np.full(len(lags), np.nan, dtype=np.float64)
    msd_sems = np.full(len(lags), np.nan, dtype=np.float64)
    pair_counts = np.zeros(len(lags), dtype=np.int64)
    track_counts = np.zeros(len(lags), dtype=np.int64)

    for idx, lag in enumerate(lags):
        sq_disp = _squared_displacements_for_lag(frames, positions, int(lag))
        n_pairs = len(sq_disp)
        pair_counts[idx] = n_pairs
        if n_pairs > 0:
            track_counts[idx] = 1
            msd_vals[idx] = float(np.mean(sq_disp))
            if n_pairs >= 2:
                std_val = float(np.std(sq_disp, ddof=1))
                msd_stds[idx] = std_val
                msd_sems[idx] = std_val / math.sqrt(n_pairs)

    result = MSDResult(
        lag_frames=lags,
        lag_time=lag_times,
        msd=msd_vals,
        msd_std=msd_stds,
        msd_sem=msd_sems,
        num_pairs=pair_counts,
        num_contributing_tracks=track_counts,
        is_ensemble=False,
        has_physical_time=resolved_dt is not None,
        coordinate_units=resolved_coord_units,
        time_units=resolved_time_units,
    )
    diag = diagnose_msd(result)
    return MSDResult(
        lag_frames=result.lag_frames,
        lag_time=result.lag_time,
        msd=result.msd,
        msd_std=result.msd_std,
        msd_sem=result.msd_sem,
        num_pairs=result.num_pairs,
        num_contributing_tracks=result.num_contributing_tracks,
        is_ensemble=result.is_ensemble,
        has_physical_time=result.has_physical_time,
        coordinate_units=result.coordinate_units,
        time_units=result.time_units,
        warnings=diag,
    )


def compute_ensemble_msd(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    max_lag: int | None = None,
    dt: float | None = None,
    coordinate_units: str | None = None,
    time_units: str | None = None,
) -> MSDResult:
    """Compute pair-weighted ensemble MSD across trajectories of potentially unequal length.

    Every valid displacement pair across all trajectories is weighted equally so
    longer tracks with more pairs are not equated with very short tracks.
    """
    df, meta_dt, meta_coord_units, meta_time_units = _unwrap_validated(data)
    resolved_coord_units = coordinate_units if coordinate_units is not None else meta_coord_units
    resolved_time_units = time_units if time_units is not None else meta_time_units

    has_time_col = "time" in df.columns
    track_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    detected_dts: list[float] = []
    max_span = 0

    for _, group in df.groupby("track_id", sort=False):
        frames = group["frame"].to_numpy(dtype=np.int64)
        positions = group[["x", "y"]].to_numpy(dtype=np.float64)
        times = group["time"].to_numpy(dtype=np.float64) if has_time_col else None
        track_arrays.append((frames, positions))
        if len(frames) >= 2:
            max_span = max(max_span, int(frames[-1] - frames[0]))
            if dt is None and meta_dt is None:
                inferred = _resolve_dt_from_track(frames, times, None)
                if inferred is not None:
                    detected_dts.append(inferred)

    if dt is not None or meta_dt is not None:
        resolved_dt = _resolve_dt_from_track(
            np.empty(0, dtype=np.int64), None, dt if dt is not None else meta_dt
        )
    elif detected_dts and np.allclose(detected_dts, detected_dts[0], rtol=1e-4, atol=1e-9):
        resolved_dt = float(np.median(detected_dts))
    else:
        resolved_dt = None

    if max_lag is not None:
        if isinstance(max_lag, bool) or not isinstance(max_lag, (int, np.integer)) or max_lag < 1:
            raise ValueError(f"max_lag must be an integer >= 1, got {max_lag!r}.")
        effective_max_lag = min(int(max_lag), max_span)
    else:
        effective_max_lag = max_span

    if effective_max_lag < 1:
        return MSDResult(
            lag_frames=np.empty(0, dtype=np.int64),
            lag_time=np.empty(0, dtype=np.float64),
            msd=np.empty(0, dtype=np.float64),
            msd_std=np.empty(0, dtype=np.float64),
            msd_sem=np.empty(0, dtype=np.float64),
            num_pairs=np.empty(0, dtype=np.int64),
            num_contributing_tracks=np.empty(0, dtype=np.int64),
            is_ensemble=True,
            has_physical_time=resolved_dt is not None,
            coordinate_units=resolved_coord_units,
            time_units=resolved_time_units,
            warnings=("No trajectories have >= 2 observations; ensemble MSD is empty.",),
        )

    lags = np.arange(1, effective_max_lag + 1, dtype=np.int64)
    lag_times = (
        lags.astype(np.float64) * resolved_dt
        if resolved_dt is not None
        else np.full(len(lags), np.nan, dtype=np.float64)
    )
    msd_vals = np.full(len(lags), np.nan, dtype=np.float64)
    msd_stds = np.full(len(lags), np.nan, dtype=np.float64)
    msd_sems = np.full(len(lags), np.nan, dtype=np.float64)
    pair_counts = np.zeros(len(lags), dtype=np.int64)
    track_counts = np.zeros(len(lags), dtype=np.int64)

    for idx, lag in enumerate(lags):
        pooled_sq: list[np.ndarray] = []
        n_tracks = 0
        for frames, positions in track_arrays:
            if len(frames) < 2 or int(frames[-1] - frames[0]) < lag:
                continue
            sq_disp = _squared_displacements_for_lag(frames, positions, int(lag))
            if len(sq_disp) > 0:
                pooled_sq.append(sq_disp)
                n_tracks += 1

        if pooled_sq:
            all_sq = np.concatenate(pooled_sq)
            n_pairs = len(all_sq)
            pair_counts[idx] = n_pairs
            track_counts[idx] = n_tracks
            msd_vals[idx] = float(np.mean(all_sq))
            if n_pairs >= 2:
                std_val = float(np.std(all_sq, ddof=1))
                msd_stds[idx] = std_val
                msd_sems[idx] = std_val / math.sqrt(n_pairs)

    result = MSDResult(
        lag_frames=lags,
        lag_time=lag_times,
        msd=msd_vals,
        msd_std=msd_stds,
        msd_sem=msd_sems,
        num_pairs=pair_counts,
        num_contributing_tracks=track_counts,
        is_ensemble=True,
        has_physical_time=resolved_dt is not None,
        coordinate_units=resolved_coord_units,
        time_units=resolved_time_units,
    )
    diag = diagnose_msd(result)
    return MSDResult(
        lag_frames=result.lag_frames,
        lag_time=result.lag_time,
        msd=result.msd,
        msd_std=result.msd_std,
        msd_sem=result.msd_sem,
        num_pairs=result.num_pairs,
        num_contributing_tracks=result.num_contributing_tracks,
        is_ensemble=result.is_ensemble,
        has_physical_time=result.has_physical_time,
        coordinate_units=result.coordinate_units,
        time_units=result.time_units,
        warnings=diag,
    )


def plot_msd(
    msd_result: MSDResult,
    *,
    log_log: bool = True,
    show_sem: bool = True,
    ax: Axes | None = None,
    label: str | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot linear or log-log MSD diagnostics without implying mechanism proof."""
    fig, target_ax = plt.subplots() if ax is None else (ax.figure, ax)

    x_vals = (
        msd_result.lag_time
        if msd_result.has_physical_time
        else msd_result.lag_frames.astype(np.float64)
    )
    y_vals = msd_result.msd
    y_err = msd_result.msd_sem

    valid = np.isfinite(x_vals) & np.isfinite(y_vals) & (msd_result.num_pairs > 0)
    if log_log:
        non_pos = valid & (y_vals <= 0.0)
        if np.any(non_pos):
            warnings.warn(
                f"Excluded {int(np.sum(non_pos))} non-positive MSD lag(s) from log-log plot.",
                RuntimeWarning,
                stacklevel=2,
            )
        valid = valid & (x_vals > 0.0) & (y_vals > 0.0)

    if not np.any(valid):
        target_ax.text(
            0.5,
            0.5,
            "No valid MSD points to plot.",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        plot_label = label or (
            "Ensemble MSD" if msd_result.is_ensemble else "Time-averaged MSD"
        )
        if show_sem and np.any(np.isfinite(y_err[valid])):
            err_vals = np.where(np.isfinite(y_err[valid]), y_err[valid], 0.0)
            if log_log:
                # Clip lower error bar so it remains strictly positive on log scale.
                err_vals = np.minimum(err_vals, 0.99 * y_vals[valid])
            target_ax.errorbar(
                x_vals[valid],
                y_vals[valid],
                yerr=err_vals,
                marker="o",
                linestyle="-",
                markersize=4.0,
                capsize=2.5,
                label=plot_label,
            )
        else:
            target_ax.plot(
                x_vals[valid],
                y_vals[valid],
                marker="o",
                linestyle="-",
                markersize=4.0,
                label=plot_label,
            )

        if log_log:
            target_ax.set_xscale("log")
            target_ax.set_yscale("log")

    time_unit = msd_result.time_units if msd_result.time_units else "time units"
    coord_unit = (
        msd_result.coordinate_units if msd_result.coordinate_units else "coordinate units"
    )
    x_label = (
        f"Lag time ({time_unit})"
        if msd_result.has_physical_time
        else "Lag (frames)"
    )
    target_ax.set_xlabel(x_label)
    target_ax.set_ylabel(f"MSD ({coord_unit}$^2$)")
    default_title = (
        "Log-Log MSD Diagnostic" if log_log else "Mean Squared Displacement"
    )
    target_ax.set_title(title or default_title)
    target_ax.grid(True, which="both", linestyle=":", alpha=0.4)
    if target_ax.get_legend_handles_labels()[1]:
        target_ax.legend()
    return fig, target_ax
