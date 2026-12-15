"""Matplotlib visualizations for raw SPT trajectories and displacements."""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import pandas as pd

from src.data.analysis import compute_frame_displacements
from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe


def _resolve_axes(ax: Axes | None) -> tuple[Figure, Axes]:
    """Return existing (fig, ax) or create a new Matplotlib figure and axes."""
    if ax is None:
        fig, created_ax = plt.subplots()
        return fig, created_ax
    return ax.figure, ax


def _unwrap_validated_df(data: pd.DataFrame | TrajectoryDataset) -> pd.DataFrame:
    """Extract a validated trajectory DataFrame from input."""
    if isinstance(data, TrajectoryDataset):
        return data.data
    validated_df, _ = validate_trajectory_dataframe(data)
    return validated_df


def _format_coord_label(axis_name: str, coordinate_units: str | None) -> str:
    """Format an axis label without assuming unverified physical units."""
    unit_label = coordinate_units if coordinate_units else "coordinate units"
    return f"{axis_name} ({unit_label})"


def plot_xy_trajectory(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    track_id: Any | None = None,
    coordinate_units: str | None = None,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a single particle's observed (x, y) trajectory with markers and lines."""
    df = _unwrap_validated_df(data)
    if coordinate_units is None and isinstance(data, TrajectoryDataset):
        coordinate_units = data.metadata.coordinate_units

    unique_ids = list(df["track_id"].drop_duplicates())
    if track_id is None:
        if len(unique_ids) != 1:
            raise ValueError(
                "Dataset contains multiple tracks; specify 'track_id' or use "
                "plot_multiple_tracks()."
            )
        selected_id = unique_ids[0]
    else:
        selected_id = track_id
        if selected_id not in set(unique_ids):
            raise KeyError(f"Track identifier {selected_id!r} not found in dataset.")

    track_df = df.loc[df["track_id"] == selected_id]
    fig, target_ax = _resolve_axes(ax)

    xs = track_df["x"].to_numpy()
    ys = track_df["y"].to_numpy()

    target_ax.plot(
        xs,
        ys,
        marker="o",
        linestyle="-",
        linewidth=1.25,
        markersize=4.5,
        label=f"Track {selected_id} (n={len(track_df)})",
    )
    target_ax.scatter(
        [xs[0]],
        [ys[0]],
        marker="^",
        s=55,
        zorder=5,
        label="Start observation",
    )
    if len(track_df) > 1:
        target_ax.scatter(
            [xs[-1]],
            [ys[-1]],
            marker="s",
            s=45,
            zorder=5,
            label="End observation",
        )

    target_ax.set_xlabel(_format_coord_label("x", coordinate_units))
    target_ax.set_ylabel(_format_coord_label("y", coordinate_units))
    target_ax.set_title(title or f"SPT Trajectory (track_id={selected_id})")
    target_ax.set_aspect("equal", adjustable="datalim")
    target_ax.grid(True, linestyle=":", alpha=0.4)
    target_ax.legend()
    return fig, target_ax


def plot_multiple_tracks(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    track_ids: Sequence[Any] | None = None,
    coordinate_units: str | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    max_legend_tracks: int = 15,
) -> tuple[Figure, Axes]:
    """Plot multiple SPT trajectories with separate track identities."""
    df = _unwrap_validated_df(data)
    if coordinate_units is None and isinstance(data, TrajectoryDataset):
        coordinate_units = data.metadata.coordinate_units

    if track_ids is not None:
        selected_set = set(track_ids)
        plot_df = df.loc[df["track_id"].isin(selected_set)]
        if plot_df.empty:
            raise KeyError("None of the requested 'track_ids' were found in dataset.")
    else:
        plot_df = df

    fig, target_ax = _resolve_axes(ax)
    plotted_tracks = 0
    for tid, group in plot_df.groupby("track_id", sort=False):
        plotted_tracks += 1
        label = f"Track {tid}" if plotted_tracks <= max_legend_tracks else None
        target_ax.plot(
            group["x"].to_numpy(),
            group["y"].to_numpy(),
            marker="o",
            linestyle="-",
            linewidth=1.1,
            markersize=3.5,
            label=label,
        )

    target_ax.set_xlabel(_format_coord_label("x", coordinate_units))
    target_ax.set_ylabel(_format_coord_label("y", coordinate_units))
    target_ax.set_title(title or f"SPT Multi-Track Trajectories (n={plotted_tracks})")
    target_ax.set_aspect("equal", adjustable="datalim")
    target_ax.grid(True, linestyle=":", alpha=0.4)
    if target_ax.get_legend_handles_labels()[1]:
        target_ax.legend()
    return fig, target_ax


def plot_displacement_vs_frame(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    track_ids: Sequence[Any] | None = None,
    coordinate_units: str | None = None,
    ax: Axes | None = None,
    title: str | None = None,
    max_legend_tracks: int = 15,
) -> tuple[Figure, Axes]:
    """Plot observed Euclidean step displacements against end frame index."""
    if coordinate_units is None and isinstance(data, TrajectoryDataset):
        coordinate_units = data.metadata.coordinate_units

    displacement_cols = {"track_id", "end_frame", "displacement"}
    if isinstance(data, pd.DataFrame) and displacement_cols.issubset(data.columns):
        disp_df = data
    else:
        disp_df = compute_frame_displacements(data)

    if track_ids is not None and not disp_df.empty:
        disp_df = disp_df.loc[disp_df["track_id"].isin(set(track_ids))]

    fig, target_ax = _resolve_axes(ax)
    unit_label = coordinate_units if coordinate_units else "coordinate units"

    plotted_tracks = 0
    if disp_df.empty:
        target_ax.text(
            0.5,
            0.5,
            "No frame-to-frame displacements available\n(tracks contain single observations).",
            ha="center",
            va="center",
            transform=target_ax.transAxes,
        )
    else:
        for tid, group in disp_df.groupby("track_id", sort=False):
            plotted_tracks += 1
            label = f"Track {tid}" if plotted_tracks <= max_legend_tracks else None
            target_ax.plot(
                group["end_frame"].to_numpy(),
                group["displacement"].to_numpy(),
                marker="o",
                linestyle="-",
                linewidth=1.1,
                markersize=4.0,
                label=label,
            )

    target_ax.set_xlabel("End frame index")
    target_ax.set_ylabel(f"Step displacement ({unit_label})")
    target_ax.set_title(title or "Frame-to-Frame Euclidean Displacement")
    target_ax.grid(True, linestyle=":", alpha=0.4)
    if target_ax.get_legend_handles_labels()[1]:
        target_ax.legend()
    return fig, target_ax
