"""Basic coordinate-unit trajectory and displacement analysis for SPT data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe


@dataclass(frozen=True)
class TrackLengthStatistics:
    """Summary statistics of track lengths (observation counts and frame spans)."""

    num_tracks: int
    total_observations: int
    num_single_observation_tracks: int
    min_length: int
    max_length: int
    mean_length: float
    median_length: float
    std_length: float
    min_frame_span: int
    max_frame_span: int
    mean_frame_span: float


@dataclass(frozen=True)
class TrajectoryAnalysisSummary:
    """Container for Phase 1 coordinate-unit trajectory analysis outputs."""

    displacements: pd.DataFrame
    track_summary: pd.DataFrame
    length_statistics: TrackLengthStatistics
    overview: pd.DataFrame
    units_note: str


def _unwrap_dataframe(
    data: pd.DataFrame | TrajectoryDataset,
) -> pd.DataFrame:
    """Extract and validate a trajectory DataFrame from input."""
    if isinstance(data, TrajectoryDataset):
        return data.data
    validated_df, _ = validate_trajectory_dataframe(data)
    return validated_df


def compute_frame_displacements(
    data: pd.DataFrame | TrajectoryDataset,
) -> pd.DataFrame:
    """Compute frame-to-frame and Euclidean displacements per track.

    All spatial quantities (``dx``, ``dy``, ``displacement``) are expressed in
    the input's raw coordinate units. When frames are missing within a track,
    ``delta_frame > 1`` and ``is_consecutive_frame`` is ``False``; no physical
    diffusion coefficients or physical velocities are computed here.
    """
    df = _unwrap_dataframe(data)
    has_time = "time" in df.columns

    base_columns = [
        "track_id",
        "start_frame",
        "end_frame",
        "delta_frame",
        "is_consecutive_frame",
        "dx",
        "dy",
        "displacement",
    ]
    if has_time:
        base_columns.append("dt")

    records: list[dict[str, Any]] = []
    for track_id, group in df.groupby("track_id", sort=False):
        if len(group) < 2:
            continue

        frames = group["frame"].to_numpy(dtype=np.int64)
        xs = group["x"].to_numpy(dtype=np.float64)
        ys = group["y"].to_numpy(dtype=np.float64)
        times = group["time"].to_numpy(dtype=np.float64) if has_time else None

        delta_frames = np.diff(frames)
        dxs = np.diff(xs)
        dys = np.diff(ys)
        euclid = np.hypot(dxs, dys)
        dts = np.diff(times) if times is not None else None

        for idx in range(len(dxs)):
            row: dict[str, Any] = {
                "track_id": track_id,
                "start_frame": int(frames[idx]),
                "end_frame": int(frames[idx + 1]),
                "delta_frame": int(delta_frames[idx]),
                "is_consecutive_frame": bool(delta_frames[idx] == 1),
                "dx": float(dxs[idx]),
                "dy": float(dys[idx]),
                "displacement": float(euclid[idx]),
            }
            if dts is not None:
                row["dt"] = float(dts[idx])
            records.append(row)

    if not records:
        return pd.DataFrame(columns=base_columns)

    return pd.DataFrame.from_records(records, columns=base_columns)


def summarize_tracks(
    data: pd.DataFrame | TrajectoryDataset,
    displacements: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a per-track summary table in coordinate units."""
    df = _unwrap_dataframe(data)
    disp_df = (
        displacements
        if displacements is not None
        else compute_frame_displacements(df)
    )

    disp_by_track: dict[Any, pd.DataFrame] = {}
    if not disp_df.empty:
        for track_id, group in disp_df.groupby("track_id", sort=False):
            disp_by_track[track_id] = group

    rows: list[dict[str, Any]] = []
    for track_id, group in df.groupby("track_id", sort=False):
        frames = group["frame"].to_numpy(dtype=np.int64)
        xs = group["x"].to_numpy(dtype=np.float64)
        ys = group["y"].to_numpy(dtype=np.float64)

        num_obs = int(len(group))
        start_frame = int(frames[0])
        end_frame = int(frames[-1])
        frame_span = int(end_frame - start_frame + 1)
        unique_frame_count = int(len(np.unique(frames)))
        num_missing = int(frame_span - unique_frame_count)

        track_disp = disp_by_track.get(track_id)
        if track_disp is None or track_disp.empty:
            num_disp = 0
            num_consec = 0
            mean_disp = float("nan")
            std_disp = float("nan")
            min_disp = float("nan")
            max_disp = float("nan")
            total_path = 0.0
            net_disp = 0.0
            mean_consec_disp = float("nan")
        else:
            step_vals = track_disp["displacement"].to_numpy(dtype=np.float64)
            consec_mask = track_disp["is_consecutive_frame"].to_numpy(dtype=bool)
            consec_vals = step_vals[consec_mask]

            num_disp = int(len(step_vals))
            num_consec = int(len(consec_vals))
            mean_disp = float(np.mean(step_vals))
            std_disp = (
                float(np.std(step_vals, ddof=1)) if num_disp >= 2 else float("nan")
            )
            min_disp = float(np.min(step_vals))
            max_disp = float(np.max(step_vals))
            total_path = float(np.sum(step_vals))
            net_disp = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
            mean_consec_disp = (
                float(np.mean(consec_vals)) if num_consec > 0 else float("nan")
            )

        rows.append(
            {
                "track_id": track_id,
                "num_observations": num_obs,
                "num_displacements": num_disp,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "frame_span": frame_span,
                "num_missing_frames": num_missing,
                "num_consecutive_steps": num_consec,
                "mean_displacement": mean_disp,
                "std_displacement": std_disp,
                "min_displacement": min_disp,
                "max_displacement": max_disp,
                "total_path_length": total_path,
                "net_displacement": net_disp,
                "mean_consecutive_displacement": mean_consec_disp,
            }
        )

    return pd.DataFrame(rows)


def compute_track_length_statistics(
    track_summary: pd.DataFrame,
) -> TrackLengthStatistics:
    """Compute dataset-wide statistics over per-track observation counts and spans."""
    if track_summary.empty:
        raise ValueError("Cannot compute track length statistics on an empty summary.")

    lengths = track_summary["num_observations"].to_numpy(dtype=np.int64)
    spans = track_summary["frame_span"].to_numpy(dtype=np.int64)
    num_tracks = int(len(lengths))

    return TrackLengthStatistics(
        num_tracks=num_tracks,
        total_observations=int(np.sum(lengths)),
        num_single_observation_tracks=int(np.sum(lengths == 1)),
        min_length=int(np.min(lengths)),
        max_length=int(np.max(lengths)),
        mean_length=float(np.mean(lengths)),
        median_length=float(np.median(lengths)),
        std_length=float(np.std(lengths, ddof=1)) if num_tracks >= 2 else float("nan"),
        min_frame_span=int(np.min(spans)),
        max_frame_span=int(np.max(spans)),
        mean_frame_span=float(np.mean(spans)),
    )


def summarize_trajectories(
    data: pd.DataFrame | TrajectoryDataset,
) -> TrajectoryAnalysisSummary:
    """Run full Phase 1 basic analysis and build summary tables."""
    df = _unwrap_dataframe(data)
    displacements = compute_frame_displacements(df)
    track_summary = summarize_tracks(df, displacements=displacements)
    length_stats = compute_track_length_statistics(track_summary)

    total_missing = int(track_summary["num_missing_frames"].sum())
    mean_disp_all = (
        float(displacements["displacement"].mean())
        if not displacements.empty
        else float("nan")
    )
    consec_disps = (
        displacements.loc[displacements["is_consecutive_frame"], "displacement"]
        if not displacements.empty
        else pd.Series(dtype=np.float64)
    )
    mean_consec_all = (
        float(consec_disps.mean()) if not consec_disps.empty else float("nan")
    )

    overview_rows = [
        ("num_tracks", length_stats.num_tracks),
        ("total_observations", length_stats.total_observations),
        ("total_displacement_steps", int(len(displacements))),
        ("single_observation_tracks", length_stats.num_single_observation_tracks),
        ("total_missing_frames", total_missing),
        ("min_track_length_obs", length_stats.min_length),
        ("max_track_length_obs", length_stats.max_length),
        ("mean_track_length_obs", length_stats.mean_length),
        ("median_track_length_obs", length_stats.median_length),
        ("mean_step_displacement_coord_units", mean_disp_all),
        ("mean_consecutive_step_displacement_coord_units", mean_consec_all),
    ]
    overview = pd.DataFrame(overview_rows, columns=["metric", "value"])

    units_note = (
        "All spatial displacements and path lengths are expressed in raw "
        "coordinate units. No physical units, frame intervals, velocities, or "
        "diffusion coefficients are assumed or calculated."
    )

    return TrajectoryAnalysisSummary(
        displacements=displacements,
        track_summary=track_summary,
        length_statistics=length_stats,
        overview=overview,
        units_note=units_note,
    )
