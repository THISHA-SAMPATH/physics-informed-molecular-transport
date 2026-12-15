"""Validation utilities for single-particle tracking (SPT) trajectory tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import (
    REQUIRED_COLUMNS,
    TrajectoryValidationError,
    ValidationReport,
)


def _format_row_preview(indices: pd.Index, limit: int = 5) -> str:
    """Format offending row indices concisely for error messages."""
    sample = list(indices[:limit])
    suffix = f" (and {len(indices) - limit} more)" if len(indices) > limit else ""
    return f"{sample}{suffix}"


def _validate_numeric_column(
    series: pd.Series,
    column_name: str,
    *,
    require_integer: bool = False,
) -> pd.Series:
    """Validate that a Series contains finite numeric (or integer) values."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise TrajectoryValidationError(
            f"Column '{column_name}' must be numeric, not boolean."
        )

    if pd.api.types.is_numeric_dtype(series.dtype):
        numeric = series.astype(np.float64)
    else:
        # Reject boolean-like strings or arbitrary text before/during numeric parsing.
        coerced = pd.to_numeric(series, errors="coerce")
        invalid_mask = coerced.isna() & series.notna()
        if invalid_mask.any():
            bad_rows = series.index[invalid_mask]
            raise TrajectoryValidationError(
                f"Column '{column_name}' contains {int(invalid_mask.sum())} "
                f"non-numeric value(s) at row(s) {_format_row_preview(bad_rows)}."
            )
        numeric = coerced.astype(np.float64)

    missing_mask = numeric.isna()
    if missing_mask.any():
        bad_rows = series.index[missing_mask]
        raise TrajectoryValidationError(
            f"Column '{column_name}' contains {int(missing_mask.sum())} "
            f"missing value(s) at row(s) {_format_row_preview(bad_rows)}."
        )

    values = numeric.to_numpy(dtype=np.float64)
    non_finite_mask = ~np.isfinite(values)
    if non_finite_mask.any():
        bad_rows = series.index[non_finite_mask]
        raise TrajectoryValidationError(
            f"Column '{column_name}' contains {int(non_finite_mask.sum())} "
            f"non-finite value(s) (NaN/inf) at row(s) {_format_row_preview(bad_rows)}."
        )

    if require_integer:
        non_int_mask = np.floor(values) != values
        if non_int_mask.any():
            bad_rows = series.index[non_int_mask]
            raise TrajectoryValidationError(
                f"Column '{column_name}' must contain integer values; found "
                f"{int(non_int_mask.sum())} non-integer value(s) at row(s) "
                f"{_format_row_preview(bad_rows)}."
            )
        return pd.Series(values.astype(np.int64), index=series.index, name=column_name)

    return pd.Series(values, index=series.index, name=column_name)


def _validate_track_ids(series: pd.Series) -> pd.Series:
    """Validate that track identifiers are present and non-empty."""
    if series.isna().any():
        bad_rows = series.index[series.isna()]
        raise TrajectoryValidationError(
            f"Column 'track_id' contains {int(series.isna().sum())} missing value(s) "
            f"at row(s) {_format_row_preview(bad_rows)}."
        )

    if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
        empty_mask = series.astype(str).str.strip().eq("")
        if empty_mask.any():
            bad_rows = series.index[empty_mask]
            raise TrajectoryValidationError(
                f"Column 'track_id' contains {int(empty_mask.sum())} empty identifier(s) "
                f"at row(s) {_format_row_preview(bad_rows)}."
            )

    return series


def detect_duplicate_observations(df: pd.DataFrame) -> list[tuple[Any, int]]:
    """Return sorted unique ``(track_id, frame)`` keys that appear more than once."""
    dup_mask = df.duplicated(subset=["track_id", "frame"], keep=False)
    if not dup_mask.any():
        return []

    dup_pairs = df.loc[dup_mask, ["track_id", "frame"]].drop_duplicates()
    return [
        (row.track_id, int(row.frame))
        for row in dup_pairs.itertuples(index=False)
    ]


def find_missing_frames(df: pd.DataFrame) -> dict[Any, list[int]]:
    """Identify missing integer frame indices between first and last frame per track."""
    missing_by_track: dict[Any, list[int]] = {}
    for track_id, group in df.groupby("track_id", sort=False):
        unique_frames = np.sort(group["frame"].unique())
        missing: list[int] = []
        for prev_frame, next_frame in zip(unique_frames[:-1], unique_frames[1:]):
            gap = int(next_frame - prev_frame)
            if gap > 1:
                missing.extend(range(int(prev_frame) + 1, int(next_frame)))
        missing_by_track[track_id] = missing
    return missing_by_track


def validate_trajectory_dataframe(
    df: pd.DataFrame,
    *,
    allow_duplicates: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate an SPT trajectory DataFrame and return a cleaned copy + report.

    Parameters
    ----------
    df:
        Input table containing ``track_id``, ``frame``, ``x``, ``y``, and
        optionally ``time``.
    allow_duplicates:
        If ``False`` (default), duplicate ``(track_id, frame)`` pairs raise
        ``TrajectoryValidationError``. If ``True``, duplicates are recorded in
        the returned ``ValidationReport`` with a warning.

    Returns
    -------
    tuple[pd.DataFrame, ValidationReport]
        Validated copy sorted within each track by ``frame``, and a report
        summarizing counts, track lengths, duplicates, and missing frames.
    """
    if not isinstance(df, pd.DataFrame):
        raise TrajectoryValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )

    if df.columns.duplicated().any():
        dup_cols = list(df.columns[df.columns.duplicated()].unique())
        raise TrajectoryValidationError(
            f"Input contains duplicate column name(s): {dup_cols}."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise TrajectoryValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}."
        )

    if df.empty:
        raise TrajectoryValidationError(
            "Trajectory input is empty (0 observations)."
        )

    validated = df.copy()
    validated["track_id"] = _validate_track_ids(validated["track_id"])
    validated["frame"] = _validate_numeric_column(
        validated["frame"], "frame", require_integer=True
    )
    validated["x"] = _validate_numeric_column(validated["x"], "x")
    validated["y"] = _validate_numeric_column(validated["y"], "y")

    has_time = "time" in validated.columns
    if has_time:
        validated["time"] = _validate_numeric_column(validated["time"], "time")

    # Sort deterministically by track appearance / track_id and frame.
    try:
        validated = validated.sort_values(
            by=["track_id", "frame"], kind="mergesort"
        ).reset_index(drop=True)
    except TypeError:
        # Fallback if track_id contains mixed incomparable Python types.
        validated = (
            validated.assign(_track_key=validated["track_id"].astype(str))
            .sort_values(by=["_track_key", "frame"], kind="mergesort")
            .drop(columns=["_track_key"])
            .reset_index(drop=True)
        )

    duplicates = detect_duplicate_observations(validated)
    if duplicates and not allow_duplicates:
        preview = duplicates[:5]
        suffix = f" (and {len(duplicates) - 5} more)" if len(duplicates) > 5 else ""
        raise TrajectoryValidationError(
            f"Detected duplicate (track_id, frame) observation(s): {preview}{suffix}."
        )

    if has_time:
        for track_id, group in validated.groupby("track_id", sort=False):
            if (group["time"].diff().dropna() < 0).any():
                raise TrajectoryValidationError(
                    f"Column 'time' decreases with increasing 'frame' in track "
                    f"{track_id!r}."
                )

    missing_by_track = find_missing_frames(validated)

    track_lengths: dict[Any, int] = {}
    track_frame_spans: dict[Any, int] = {}
    for track_id, group in validated.groupby("track_id", sort=False):
        track_lengths[track_id] = int(len(group))
        track_frame_spans[track_id] = int(
            group["frame"].max() - group["frame"].min() + 1
        )

    warnings_list: list[str] = []
    if duplicates:
        warnings_list.append(
            f"Found {len(duplicates)} duplicate (track_id, frame) key(s)."
        )
    total_missing = sum(len(frames) for frames in missing_by_track.values())
    if total_missing > 0:
        tracks_affected = sum(1 for frames in missing_by_track.values() if frames)
        warnings_list.append(
            f"Found {total_missing} missing frame index/indices across "
            f"{tracks_affected} track(s)."
        )

    report = ValidationReport(
        num_observations=int(len(validated)),
        num_tracks=int(len(track_lengths)),
        track_lengths=track_lengths,
        track_frame_spans=track_frame_spans,
        missing_frames_by_track=missing_by_track,
        duplicate_observations=duplicates,
        has_time_column=has_time,
        warnings=tuple(warnings_list),
    )
    return validated, report
