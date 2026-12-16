"""Ground-truth metadata representations isolated from observed trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrackGroundTruth:
    """Ground-truth mechanism, parameters, and true positions for one track.

    This structure is intentionally kept separate from observed trajectory
    tables to prevent ground-truth label or noiseless-coordinate leakage into
    downstream inference inputs.
    """

    track_id: int | str
    motion_model: str
    num_observations: int
    dt: float
    seed: int | None
    initial_position: tuple[float, float]
    localization_noise_std: float
    true_positions: np.ndarray
    coordinate_units: str | None = None
    time_units: str | None = None
    diffusion_coefficient: float | None = None
    velocity: float | None = None
    direction_angle: float | None = None
    confinement_strength: float | None = None
    confinement_center: tuple[float, float] | None = None
    characteristic_confinement_scale: float | None = None
    waiting_time_exponent: float | None = None
    min_waiting_time: float | None = None
    jump_scale: float | None = None
    subdiffusion_mechanism: str | None = None
    state_labels: tuple[str, ...] | None = None
    transition_matrix: tuple[tuple[float, ...], ...] | None = None
    state_definitions: dict[str, dict[str, Any]] | None = None
    realized_details: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a flat, tabular dictionary of per-track ground truth metadata."""
        return {
            "track_id": self.track_id,
            "motion_model": self.motion_model,
            "num_observations": self.num_observations,
            "dt": self.dt,
            "seed": self.seed,
            "initial_x": float(self.initial_position[0]),
            "initial_y": float(self.initial_position[1]),
            "localization_noise_std": self.localization_noise_std,
            "coordinate_units": self.coordinate_units,
            "time_units": self.time_units,
            "diffusion_coefficient": self.diffusion_coefficient,
            "velocity": self.velocity,
            "direction_angle": self.direction_angle,
            "confinement_strength": self.confinement_strength,
            "confinement_center_x": (
                float(self.confinement_center[0])
                if self.confinement_center is not None
                else None
            ),
            "confinement_center_y": (
                float(self.confinement_center[1])
                if self.confinement_center is not None
                else None
            ),
            "characteristic_confinement_scale": self.characteristic_confinement_scale,
            "waiting_time_exponent": self.waiting_time_exponent,
            "min_waiting_time": self.min_waiting_time,
            "jump_scale": self.jump_scale,
            "subdiffusion_mechanism": self.subdiffusion_mechanism,
            "num_switching_states": (
                len(self.state_definitions)
                if self.state_definitions is not None
                else None
            ),
            "has_state_labels": self.state_labels is not None,
        }

    def to_json_dict(self, *, include_true_positions: bool = False) -> dict[str, Any]:
        """Serialize full ground-truth metadata (including switching states) to JSON."""
        payload: dict[str, Any] = {
            "track_id": self.track_id,
            "motion_model": self.motion_model,
            "num_observations": self.num_observations,
            "dt": self.dt,
            "seed": self.seed,
            "initial_position": list(self.initial_position),
            "localization_noise_std": self.localization_noise_std,
            "coordinate_units": self.coordinate_units,
            "time_units": self.time_units,
            "diffusion_coefficient": self.diffusion_coefficient,
            "velocity": self.velocity,
            "direction_angle": self.direction_angle,
            "confinement_strength": self.confinement_strength,
            "confinement_center": (
                list(self.confinement_center)
                if self.confinement_center is not None
                else None
            ),
            "characteristic_confinement_scale": self.characteristic_confinement_scale,
            "waiting_time_exponent": self.waiting_time_exponent,
            "min_waiting_time": self.min_waiting_time,
            "jump_scale": self.jump_scale,
            "subdiffusion_mechanism": self.subdiffusion_mechanism,
            "state_definitions": self.state_definitions,
            "transition_matrix": (
                [list(row) for row in self.transition_matrix]
                if self.transition_matrix is not None
                else None
            ),
            "state_labels": list(self.state_labels) if self.state_labels is not None else None,
            "realized_details": self.realized_details,
        }
        if include_true_positions:
            payload["true_positions"] = np.asarray(
                self.true_positions, dtype=np.float64
            ).tolist()
        return payload


def ground_truth_to_dataframe(records: Sequence[TrackGroundTruth]) -> pd.DataFrame:
    """Convert a sequence of ``TrackGroundTruth`` records into a summary DataFrame."""
    if not records:
        return pd.DataFrame()
    return pd.DataFrame([record.to_summary_dict() for record in records])


def ground_truth_to_true_positions_dataframe(
    records: Sequence[TrackGroundTruth],
) -> pd.DataFrame:
    """Build a separate table of noiseless true coordinates and per-frame states."""
    frames_list: list[pd.DataFrame] = []
    for record in records:
        n_obs = record.num_observations
        positions = np.asarray(record.true_positions, dtype=np.float64)
        frame_idx = np.arange(n_obs, dtype=np.int64)
        data: dict[str, Any] = {
            "track_id": [record.track_id] * n_obs,
            "frame": frame_idx,
            "time": frame_idx * float(record.dt),
            "x_true": positions[:, 0],
            "y_true": positions[:, 1],
            "motion_model": [record.motion_model] * n_obs,
        }
        if record.state_labels is not None:
            data["state_label"] = list(record.state_labels)
        else:
            data["state_label"] = [None] * n_obs
        frames_list.append(pd.DataFrame(data))

    if not frames_list:
        return pd.DataFrame(
            columns=[
                "track_id",
                "frame",
                "time",
                "x_true",
                "y_true",
                "motion_model",
                "state_label",
            ]
        )
    return pd.concat(frames_list, ignore_index=True)


def save_ground_truth_json(
    records: Sequence[TrackGroundTruth],
    path: str | Path,
    *,
    include_true_positions: bool = False,
) -> Path:
    """Write ground-truth records to a JSON file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_tracks": len(records),
        "tracks": [
            record.to_json_dict(include_true_positions=include_true_positions)
            for record in records
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
