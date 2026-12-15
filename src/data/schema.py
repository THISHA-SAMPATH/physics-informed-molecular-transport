"""Canonical data format definitions and metadata contracts for SPT trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y")
OPTIONAL_COLUMNS: tuple[str, ...] = ("time",)


class TrajectoryValidationError(ValueError):
    """Raised when SPT trajectory input fails structural or numeric validation."""


@dataclass(frozen=True)
class TrajectoryMetadata:
    """Optional physical and provenance metadata for a trajectory dataset.

    Attributes are explicitly ``None`` by default because coordinate units and
    frame intervals are never assumed from raw CSV inputs alone.
    """

    coordinate_units: str | None = None
    time_units: str | None = None
    frame_interval: float | None = None
    source_path: str | None = None

    @property
    def has_physical_scale(self) -> bool:
        """Return True only when both spatial units and time scaling are known."""
        has_time_scale = (
            self.frame_interval is not None and self.frame_interval > 0
        ) or (self.time_units is not None)
        return self.coordinate_units is not None and has_time_scale


@dataclass(frozen=True)
class ValidationReport:
    """Summary of validation checks, counts, duplicates, and frame gaps."""

    num_observations: int
    num_tracks: int
    track_lengths: dict[Any, int]
    track_frame_spans: dict[Any, int]
    missing_frames_by_track: dict[Any, list[int]]
    duplicate_observations: list[tuple[Any, int]] = field(default_factory=list)
    has_time_column: bool = False
    warnings: tuple[str, ...] = ()

    @property
    def total_missing_frames(self) -> int:
        """Total count of missing frame indices summed across all tracks."""
        return sum(len(frames) for frames in self.missing_frames_by_track.values())

    @property
    def tracks_with_missing_frames(self) -> list[Any]:
        """Track identifiers that contain one or more missing frame indices."""
        return [
            track_id
            for track_id, frames in self.missing_frames_by_track.items()
            if frames
        ]


@dataclass(frozen=True)
class TrajectoryDataset:
    """Validated SPT trajectory table paired with its validation report."""

    data: pd.DataFrame
    report: ValidationReport
    metadata: TrajectoryMetadata = field(default_factory=TrajectoryMetadata)
