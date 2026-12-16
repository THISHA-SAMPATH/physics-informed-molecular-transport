"""Observable sequence construction, track-level splitting, and padding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.baselines.classical_ml import FORBIDDEN_LEAKAGE_COLUMNS
from src.data.schema import TrajectoryDataset
from src.data.validation import validate_trajectory_dataframe
from src.deep_learning.config import (
    CLASS_TO_INDEX,
    MOTION_CLASSES,
    SequenceConfig,
)
from src.simulation.ground_truth import TrackGroundTruth


@dataclass(frozen=True)
class TrajectorySequenceSample:
    """Observable step-feature sequence and validity mask for a single trajectory."""

    track_id: Any
    features: np.ndarray  # shape (C, T), float32
    valid_mask: np.ndarray  # shape (T,), bool
    label: str
    label_index: int


@dataclass(frozen=True)
class TrajectorySequenceDataset:
    """Collection of variable-length trajectory sequences with isolated metadata."""

    samples: tuple[TrajectorySequenceSample, ...]
    channel_names: tuple[str, ...]
    class_to_index: dict[str, int]

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def track_ids(self) -> tuple[Any, ...]:
        """Return ordered track identifiers (metadata, never model input)."""
        return tuple(sample.track_id for sample in self.samples)

    @property
    def labels(self) -> tuple[str, ...]:
        """Return ordered string target labels."""
        return tuple(sample.label for sample in self.samples)

    @property
    def label_indices(self) -> np.ndarray:
        """Return integer target labels."""
        return np.array([sample.label_index for sample in self.samples], dtype=np.int64)

    @property
    def lengths(self) -> np.ndarray:
        """Return raw sequence lengths T_i per trajectory."""
        return np.array([sample.features.shape[1] for sample in self.samples], dtype=np.int64)

    def subset_by_track_ids(self, track_ids: Sequence[Any]) -> TrajectorySequenceDataset:
        """Create a subset dataset containing only the specified track_ids."""
        wanted = set(track_ids)
        filtered = tuple(s for s in self.samples if s.track_id in wanted)
        return TrajectorySequenceDataset(
            samples=filtered,
            channel_names=self.channel_names,
            class_to_index=dict(self.class_to_index),
        )


@dataclass(frozen=True)
class SequenceSplits:
    """Disjoint train, validation, and test trajectory sequence partitions."""

    train: TrajectorySequenceDataset
    val: TrajectorySequenceDataset
    test: TrajectorySequenceDataset
    train_track_ids: tuple[Any, ...]
    val_track_ids: tuple[Any, ...]
    test_track_ids: tuple[Any, ...]
    was_stratified: bool


def resolve_labels_by_track(
    labels: Mapping[Any, str] | Sequence[TrackGroundTruth] | pd.DataFrame,
) -> dict[Any, str]:
    """Normalize target motion labels from ground truth or explicit track mapping.

    Target labels are validated against ``MOTION_CLASSES`` and kept separate
    from observable sequence inputs.
    """
    label_map: dict[Any, str] = {}

    if isinstance(labels, pd.DataFrame):
        if "track_id" not in labels.columns or "motion_model" not in labels.columns:
            raise ValueError(
                "DataFrame label source must contain 'track_id' and 'motion_model'."
            )
        for row in labels[["track_id", "motion_model"]].itertuples(index=False):
            tid = row.track_id
            lbl = str(row.motion_model)
            if tid in label_map and label_map[tid] != lbl:
                raise ValueError(
                    f"Track {tid!r} has conflicting target labels ({label_map[tid]!r} vs {lbl!r})."
                )
            label_map[tid] = lbl
    elif isinstance(labels, Mapping):
        for tid, lbl in labels.items():
            label_map[tid] = str(lbl)
    else:
        for item in labels:
            if not isinstance(item, TrackGroundTruth):
                raise TypeError(
                    "Sequence label source must contain TrackGroundTruth records."
                )
            if item.track_id in label_map and label_map[item.track_id] != item.motion_model:
                raise ValueError(
                    f"Track {item.track_id!r} has conflicting ground-truth labels."
                )
            label_map[item.track_id] = str(item.motion_model)

    invalid = {lbl for lbl in label_map.values() if lbl not in CLASS_TO_INDEX}
    if invalid:
        raise ValueError(
            f"Unsupported motion class label(s): {sorted(invalid)}. "
            f"Expected classes: {MOTION_CLASSES}."
        )
    return label_map


def build_trajectory_sequences(
    observed_data: pd.DataFrame | TrajectoryDataset,
    labels: Mapping[Any, str] | Sequence[TrackGroundTruth] | pd.DataFrame,
    *,
    config: SequenceConfig | None = None,
) -> TrajectorySequenceDataset:
    """Convert observed trajectories into variable-length step sequences.

    Only observable columns (``track_id``, ``frame``, ``x``, ``y``, and optional
    ``time``) are read. Ground-truth fields or simulation parameters are never
    included as input channels.
    """
    cfg = config or SequenceConfig()
    if isinstance(observed_data, TrajectoryDataset):
        df = observed_data.data
    else:
        df, _ = validate_trajectory_dataframe(observed_data)

    # Guard against accidental leakage columns inside observed_data.
    forbidden_present = [
        col
        for col in df.columns
        if col != "track_id" and col in FORBIDDEN_LEAKAGE_COLUMNS
    ]
    if forbidden_present:
        raise ValueError(
            f"Observed trajectory input contains forbidden ground-truth column(s): "
            f"{forbidden_present}."
        )

    if cfg.include_time_delta and "time" not in df.columns:
        raise ValueError(
            "SequenceConfig.include_time_delta=True requires a 'time' column in observed_data."
        )

    label_map = resolve_labels_by_track(labels)
    samples: list[TrajectorySequenceSample] = []

    for track_id, group in df.groupby("track_id", sort=False):
        if track_id not in label_map:
            raise ValueError(
                f"Track {track_id!r} has no target motion label in label source."
            )

        n_obs = len(group)
        if n_obs < cfg.min_sequence_steps + 1:
            raise ValueError(
                f"Track {track_id!r} has {n_obs} observation(s); at least "
                f"{cfg.min_sequence_steps + 1} observations are required for "
                f"{cfg.min_sequence_steps} displacement step(s)."
            )

        frames = group["frame"].to_numpy(dtype=np.int64)
        xs = group["x"].to_numpy(dtype=np.float64)
        ys = group["y"].to_numpy(dtype=np.float64)

        frame_diffs = np.diff(frames)
        has_gaps = bool(np.any(frame_diffs != 1))
        if has_gaps and cfg.handle_frame_gaps == "reject":
            raise ValueError(
                f"Track {track_id!r} contains missing frame gaps and "
                "handle_frame_gaps='reject'."
            )

        # Mask non-consecutive gap steps (delta_frame != 1) instead of interpolating.
        valid_mask = frame_diffs == 1
        dxs = np.where(valid_mask, np.diff(xs), 0.0)
        dys = np.where(valid_mask, np.diff(ys), 0.0)
        step_mag = np.where(valid_mask, np.hypot(dxs, dys), 0.0)

        channels = [dxs, dys, step_mag]
        if cfg.include_time_delta:
            times = group["time"].to_numpy(dtype=np.float64)
            dts = np.diff(times)
            if np.any(dts[valid_mask] <= 0.0):
                raise ValueError(
                    f"Track {track_id!r} has non-positive dt on consecutive steps."
                )
            channels.append(np.where(valid_mask, dts, 0.0))

        feat_matrix = np.vstack(channels).astype(np.float32)
        if not np.any(valid_mask):
            raise ValueError(
                f"Track {track_id!r} has zero valid consecutive steps."
            )

        lbl = label_map[track_id]
        samples.append(
            TrajectorySequenceSample(
                track_id=track_id,
                features=feat_matrix,
                valid_mask=valid_mask.astype(bool),
                label=lbl,
                label_index=CLASS_TO_INDEX[lbl],
            )
        )

    return TrajectorySequenceDataset(
        samples=tuple(samples),
        channel_names=cfg.channel_names,
        class_to_index=dict(CLASS_TO_INDEX),
    )


def split_sequences_train_val_test(
    dataset: TrajectorySequenceDataset,
    *,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 42,
    stratify: bool = True,
) -> SequenceSplits:
    """Split a TrajectorySequenceDataset into disjoint train, val, and test tracks."""
    if not np.isclose(train_fraction + val_fraction + test_fraction, 1.0, atol=1e-6):
        raise ValueError(
            "train_fraction + val_fraction + test_fraction must sum to 1.0."
        )
    if min(train_fraction, val_fraction, test_fraction) <= 0.0:
        raise ValueError("All split fractions must be > 0.0.")

    n_tracks = len(dataset)
    if n_tracks < 3:
        raise ValueError("Need at least 3 tracks for train/val/test splitting.")

    track_ids = np.array(dataset.track_ids, dtype=object)
    y_indices = dataset.label_indices
    class_counts = pd.Series(y_indices).value_counts()
    n_classes = len(class_counts)

    n_temp = int(round(n_tracks * (val_fraction + test_fraction)))
    n_train = n_tracks - n_temp
    n_val = int(round(n_temp * (val_fraction / (val_fraction + test_fraction))))
    n_test = n_temp - n_val

    can_stratify = (
        stratify
        and n_classes >= 2
        and int(class_counts.min()) >= 3
        and n_train >= n_classes
        and n_val >= n_classes
        and n_test >= n_classes
    )

    if stratify and not can_stratify:
        warnings.warn(
            "Stratified 3-way split skipped due to small per-class track counts.",
            RuntimeWarning,
            stacklevel=2,
        )

    train_ids, temp_ids, _, temp_y = train_test_split(
        track_ids,
        y_indices,
        test_size=val_fraction + test_fraction,
        random_state=random_state,
        stratify=y_indices if can_stratify else None,
    )

    rel_test = test_fraction / (val_fraction + test_fraction)
    temp_counts = pd.Series(temp_y).value_counts()
    can_stratify_temp = (
        can_stratify
        and len(temp_counts) == n_classes
        and int(temp_counts.min()) >= 2
        and len(temp_ids) >= 2 * n_classes
    )

    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=rel_test,
        random_state=random_state + 1,
        stratify=temp_y if can_stratify_temp else None,
    )

    train_set = set(train_ids.tolist())
    val_set = set(val_ids.tolist())
    test_set = set(test_ids.tolist())
    assert train_set.isdisjoint(val_set), "Track leakage between train and val!"
    assert train_set.isdisjoint(test_set), "Track leakage between train and test!"
    assert val_set.isdisjoint(test_set), "Track leakage between val and test!"

    return SequenceSplits(
        train=dataset.subset_by_track_ids(train_ids),
        val=dataset.subset_by_track_ids(val_ids),
        test=dataset.subset_by_track_ids(test_ids),
        train_track_ids=tuple(train_ids.tolist()),
        val_track_ids=tuple(val_ids.tolist()),
        test_track_ids=tuple(test_ids.tolist()),
        was_stratified=bool(can_stratify and can_stratify_temp),
    )


def pad_sequence_batch(
    samples: Sequence[TrajectorySequenceSample],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pad variable-length sequence samples to ``(B, C, T_max)`` with boolean mask.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(x_padded, mask_padded, y_labels, lengths)`` where ``x_padded`` has
        shape ``(B, C, T_max)`` (float32), ``mask_padded`` has shape
        ``(B, T_max)`` (bool), ``y_labels`` has shape ``(B,)`` (int64), and
        ``lengths`` has shape ``(B,)`` (int64).
    """
    if not samples:
        raise ValueError("Cannot pad an empty batch of samples.")

    batch_size = len(samples)
    num_channels = samples[0].features.shape[0]
    lengths = np.array([s.features.shape[1] for s in samples], dtype=np.int64)
    max_len = int(np.max(lengths))

    x_padded = np.zeros((batch_size, num_channels, max_len), dtype=np.float32)
    mask_padded = np.zeros((batch_size, max_len), dtype=bool)
    y_labels = np.empty(batch_size, dtype=np.int64)

    for idx, sample in enumerate(samples):
        seq_len = sample.features.shape[1]
        if sample.features.shape[0] != num_channels:
            raise ValueError("All samples in a batch must have equal channel count.")
        x_padded[idx, :, :seq_len] = sample.features
        mask_padded[idx, :seq_len] = sample.valid_mask
        # Enforce zero at any masked position (e.g. gap steps).
        x_padded[idx, :, :seq_len] *= sample.valid_mask[None, :].astype(np.float32)
        y_labels[idx] = sample.label_index

    return x_padded, mask_padded, y_labels, lengths
