"""CSV loading interface for single-particle tracking (SPT) trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

import pandas as pd

from src.data.schema import (
    TrajectoryDataset,
    TrajectoryMetadata,
    TrajectoryValidationError,
)
from src.data.validation import validate_trajectory_dataframe


def load_trajectory_csv(
    source: str | Path | TextIO,
    *,
    allow_duplicates: bool = False,
    metadata: TrajectoryMetadata | None = None,
) -> TrajectoryDataset:
    """Load and validate an SPT trajectory CSV file or text stream.

    Parameters
    ----------
    source:
        Path to a CSV file or an open text-mode file-like object.
    allow_duplicates:
        Passed to :func:`validate_trajectory_dataframe`. By default ``False``,
        raising ``TrajectoryValidationError`` on duplicate ``(track_id, frame)``
        observations.
    metadata:
        Optional physical and provenance metadata. Units and frame intervals
        are never assumed if omitted.

    Returns
    -------
    TrajectoryDataset
        Validated trajectory DataFrame paired with its ``ValidationReport`` and
        ``TrajectoryMetadata``.
    """
    source_path: str | None = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Trajectory CSV file not found: {path}")
        if not path.is_file():
            raise TrajectoryValidationError(
                f"Trajectory source is not a regular file: {path}"
            )
        source_path = str(path)

    try:
        raw_df = pd.read_csv(source, skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise TrajectoryValidationError(
            "Trajectory CSV input is empty (no header or data)."
        ) from exc
    except pd.errors.ParserError as exc:
        raise TrajectoryValidationError(
            f"Failed to parse trajectory CSV: {exc}"
        ) from exc

    validated_df, report = validate_trajectory_dataframe(
        raw_df, allow_duplicates=allow_duplicates
    )

    if metadata is None:
        resolved_metadata = TrajectoryMetadata(source_path=source_path)
    elif metadata.source_path is None and source_path is not None:
        resolved_metadata = TrajectoryMetadata(
            coordinate_units=metadata.coordinate_units,
            time_units=metadata.time_units,
            frame_interval=metadata.frame_interval,
            source_path=source_path,
        )
    else:
        resolved_metadata = metadata

    return TrajectoryDataset(
        data=validated_df,
        report=report,
        metadata=resolved_metadata,
    )
