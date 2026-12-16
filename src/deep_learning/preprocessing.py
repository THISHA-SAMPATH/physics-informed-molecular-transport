"""Train-only sequence normalization preserving padding masks and physical differences."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import warnings

import numpy as np

from src.deep_learning.dataset import (
    TrajectorySequenceDataset,
    TrajectorySequenceSample,
)


class SequenceScaler:
    """Global per-channel scaler fitted strictly on valid training steps.

    Scaling is computed across all valid (``valid_mask == True``) steps in the
    training partition rather than per-trajectory, preserving relative physical
    displacement magnitudes across fast and slow motion regimes.
    """

    def __init__(
        self,
        *,
        center: bool = False,
        eps: float = 1e-8,
    ) -> None:
        self.center = bool(center)
        self.eps = float(eps)

        self.channel_names_: tuple[str, ...] = ()
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.num_valid_steps_fitted_: int = 0
        self.warnings_: tuple[str, ...] = ()

    def fit(self, train_dataset: TrajectorySequenceDataset) -> SequenceScaler:
        """Estimate channel statistics solely from valid steps in ``train_dataset``."""
        if len(train_dataset) == 0:
            raise ValueError("Cannot fit SequenceScaler on an empty training dataset.")

        valid_slices = [
            sample.features[:, sample.valid_mask]
            for sample in train_dataset.samples
            if np.any(sample.valid_mask)
        ]
        if not valid_slices:
            raise ValueError(
                "Training dataset contains zero valid (unmasked) time steps."
            )

        stacked = np.concatenate(valid_slices, axis=1).astype(np.float64)  # (C, N_valid)
        n_channels, n_valid = stacked.shape

        means = np.mean(stacked, axis=1) if self.center else np.zeros(n_channels, dtype=np.float64)
        if self.center:
            raw_scale = np.std(stacked, axis=1)
        else:
            # Root-mean-square scale preserves zero origin (e.g. pauses and signed dx/dy).
            raw_scale = np.sqrt(np.mean(stacked * stacked, axis=1))

        warnings_list: list[str] = []
        safe_scale = raw_scale.copy()
        for ch_idx in range(n_channels):
            if not np.isfinite(safe_scale[ch_idx]) or safe_scale[ch_idx] < self.eps:
                ch_name = (
                    train_dataset.channel_names[ch_idx]
                    if ch_idx < len(train_dataset.channel_names)
                    else f"channel_{ch_idx}"
                )
                warnings_list.append(
                    f"Channel '{ch_name}' has near-zero variance/scale; using scale=1.0."
                )
                safe_scale[ch_idx] = 1.0

        if warnings_list:
            for msg in warnings_list:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        self.channel_names_ = train_dataset.channel_names
        self.mean_ = means.astype(np.float32)
        self.scale_ = safe_scale.astype(np.float32)
        self.num_valid_steps_fitted_ = int(n_valid)
        self.warnings_ = tuple(warnings_list)
        return self

    def transform(
        self,
        dataset: TrajectorySequenceDataset,
    ) -> TrajectorySequenceDataset:
        """Apply fitted training normalization while keeping masked positions at 0.0."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("SequenceScaler must be fitted before transform().")

        mean_col = self.mean_[:, None]
        scale_col = self.scale_[:, None]

        transformed_samples: list[TrajectorySequenceSample] = []
        for sample in dataset.samples:
            if sample.features.shape[0] != len(self.scale_):
                raise ValueError(
                    f"Channel mismatch: expected {len(self.scale_)}, "
                    f"got {sample.features.shape[0]}."
                )
            scaled = (sample.features - mean_col) / scale_col
            # Re-zero masked/gap positions so invalid entries never leak shifted values.
            scaled = np.where(sample.valid_mask[None, :], scaled, 0.0).astype(
                np.float32
            )
            transformed_samples.append(replace(sample, features=scaled))

        return TrajectorySequenceDataset(
            samples=tuple(transformed_samples),
            channel_names=dataset.channel_names,
            class_to_index=dict(dataset.class_to_index),
        )

    def fit_transform(
        self,
        train_dataset: TrajectorySequenceDataset,
    ) -> TrajectorySequenceDataset:
        """Fit on training data and return the transformed training dataset."""
        return self.fit(train_dataset).transform(train_dataset)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted normalization parameters for experiment tracking."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("SequenceScaler is not fitted yet.")
        return {
            "center": self.center,
            "eps": self.eps,
            "channel_names": list(self.channel_names_),
            "mean": [float(v) for v in self.mean_],
            "scale": [float(v) for v in self.scale_],
            "num_valid_steps_fitted": self.num_valid_steps_fitted_,
            "warnings": list(self.warnings_),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SequenceScaler:
        """Restore a fitted SequenceScaler from serialized parameters."""
        scaler = cls(center=bool(payload["center"]), eps=float(payload["eps"]))
        scaler.channel_names_ = tuple(payload["channel_names"])
        scaler.mean_ = np.asarray(payload["mean"], dtype=np.float32)
        scaler.scale_ = np.asarray(payload["scale"], dtype=np.float32)
        scaler.num_valid_steps_fitted_ = int(payload["num_valid_steps_fitted"])
        scaler.warnings_ = tuple(payload.get("warnings", ()))
        return scaler
