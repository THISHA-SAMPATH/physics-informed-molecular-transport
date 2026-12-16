"""High-level synthetic SPT trajectory simulation and Phase 1 integration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.schema import TrajectoryDataset, TrajectoryMetadata
from src.data.validation import validate_trajectory_dataframe
from src.simulation.config import (
    MOTION_BROWNIAN,
    MOTION_CONFINED,
    MOTION_DIRECTED,
    MOTION_SUBDIFFUSION_CTRW,
    MOTION_SWITCHING,
    SimulationConfig,
    SimulationConfigError,
)
from src.simulation.ground_truth import (
    TrackGroundTruth,
    ground_truth_to_dataframe,
    ground_truth_to_true_positions_dataframe,
    save_ground_truth_json,
)
from src.simulation.models import (
    apply_localization_noise,
    simulate_brownian,
    simulate_confined_ou,
    simulate_directed,
    simulate_subdiffusion_ctrw,
    simulate_switching,
)


@dataclass(frozen=True)
class SimulationResult:
    """Output bundle separating observed SPT trajectories from ground truth.

    Attributes
    ----------
    observed_trajectories:
        DataFrame with columns ``track_id``, ``frame``, ``x``, ``y``, ``time``.
        Contains only observable columns (no ground-truth labels or noiseless
        positions) and is compatible with Phase 1 validation and analysis.
    ground_truth:
        Tuple of per-track ``TrackGroundTruth`` records stored separately from
        ``observed_trajectories``.
    dataset:
        Phase 1 ``TrajectoryDataset`` produced by validating
        ``observed_trajectories``.
    """

    observed_trajectories: pd.DataFrame
    ground_truth: tuple[TrackGroundTruth, ...]
    dataset: TrajectoryDataset

    def ground_truth_dataframe(self) -> pd.DataFrame:
        """Return a flat per-track summary DataFrame of ground-truth metadata."""
        return ground_truth_to_dataframe(self.ground_truth)

    def true_positions_dataframe(self) -> pd.DataFrame:
        """Return a separate DataFrame with noiseless true positions and state labels."""
        return ground_truth_to_true_positions_dataframe(self.ground_truth)

    def export_observed_csv(self, path: str | Path) -> Path:
        """Export observed trajectories (without ground truth) to CSV."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.observed_trajectories.to_csv(output_path, index=False)
        return output_path

    def export(
        self,
        output_dir: str | Path,
        *,
        trajectories_filename: str = "trajectories.csv",
        ground_truth_json_filename: str = "ground_truth.json",
        ground_truth_csv_filename: str = "ground_truth_summary.csv",
        include_true_positions_in_json: bool = False,
        save_true_positions_csv: bool = False,
        true_positions_filename: str = "true_positions.csv",
    ) -> dict[str, Path]:
        """Save observed trajectories and separated ground-truth files to a folder."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        written: dict[str, Path] = {}
        written["trajectories_csv"] = self.export_observed_csv(
            out_dir / trajectories_filename
        )
        written["ground_truth_json"] = save_ground_truth_json(
            self.ground_truth,
            out_dir / ground_truth_json_filename,
            include_true_positions=include_true_positions_in_json,
        )
        gt_csv_path = out_dir / ground_truth_csv_filename
        self.ground_truth_dataframe().to_csv(gt_csv_path, index=False)
        written["ground_truth_csv"] = gt_csv_path

        if save_true_positions_csv:
            true_csv_path = out_dir / true_positions_filename
            self.true_positions_dataframe().to_csv(true_csv_path, index=False)
            written["true_positions_csv"] = true_csv_path

        return written


def _serialize_state_definitions(config: SimulationConfig) -> dict[str, dict[str, Any]]:
    """Convert switching state specs into JSON-serializable dictionaries."""
    definitions: dict[str, dict[str, Any]] = {}
    for state in config.params.states:
        state_entry: dict[str, Any] = {"motion_type": state.motion_type}
        if state.motion_type == MOTION_BROWNIAN:
            state_entry["diffusion_coefficient"] = state.params.diffusion_coefficient
        elif state.motion_type == MOTION_DIRECTED:
            state_entry["diffusion_coefficient"] = state.params.diffusion_coefficient
            state_entry["velocity"] = state.params.velocity
            state_entry["direction_angle"] = state.params.direction_angle
        elif state.motion_type == MOTION_CONFINED:
            state_entry["diffusion_coefficient"] = state.params.diffusion_coefficient
            state_entry["confinement_strength"] = state.params.confinement_strength
            state_entry["confinement_center"] = list(state.params.confinement_center)
            state_entry["characteristic_confinement_scale"] = (
                state.params.characteristic_scale
            )
        definitions[state.name] = state_entry
    return definitions


def _simulate_single_track_internal(
    config: SimulationConfig,
    *,
    track_id: int | str,
    initial_position: tuple[float, float],
    track_seed: int | None,
) -> tuple[pd.DataFrame, TrackGroundTruth]:
    """Generate one observed DataFrame and its separated TrackGroundTruth."""
    rng = np.random.default_rng(track_seed)
    n_obs = config.num_observations
    dt = config.dt

    diffusion_coeff: float | None = None
    velocity: float | None = None
    direction_angle: float | None = None
    confinement_strength: float | None = None
    confinement_center: tuple[float, float] | None = None
    characteristic_scale: float | None = None
    waiting_time_exponent: float | None = None
    min_waiting_time: float | None = None
    jump_scale: float | None = None
    subdiffusion_mechanism: str | None = None
    state_labels: tuple[str, ...] | None = None
    transition_matrix: tuple[tuple[float, ...], ...] | None = None
    state_definitions: dict[str, dict[str, Any]] | None = None
    realized_details: dict[str, Any] = {}

    if config.motion_model == MOTION_BROWNIAN:
        diffusion_coeff = config.params.diffusion_coefficient
        true_positions = simulate_brownian(
            num_observations=n_obs,
            dt=dt,
            diffusion_coefficient=diffusion_coeff,
            initial_position=initial_position,
            rng=rng,
        )
    elif config.motion_model == MOTION_DIRECTED:
        diffusion_coeff = config.params.diffusion_coefficient
        velocity = config.params.velocity
        direction_angle = config.params.direction_angle
        true_positions = simulate_directed(
            num_observations=n_obs,
            dt=dt,
            diffusion_coefficient=diffusion_coeff,
            velocity=velocity,
            direction_angle=direction_angle,
            initial_position=initial_position,
            rng=rng,
        )
    elif config.motion_model == MOTION_CONFINED:
        diffusion_coeff = config.params.diffusion_coefficient
        confinement_strength = config.params.confinement_strength
        confinement_center = config.params.confinement_center
        characteristic_scale = config.params.characteristic_scale
        true_positions = simulate_confined_ou(
            num_observations=n_obs,
            dt=dt,
            diffusion_coefficient=diffusion_coeff,
            confinement_strength=confinement_strength,
            confinement_center=confinement_center,
            initial_position=initial_position,
            rng=rng,
        )
    elif config.motion_model == MOTION_SUBDIFFUSION_CTRW:
        waiting_time_exponent = config.params.waiting_time_exponent
        min_waiting_time = config.params.min_waiting_time
        jump_scale = config.params.jump_scale
        subdiffusion_mechanism = "CTRW"
        true_positions, num_jumps = simulate_subdiffusion_ctrw(
            num_observations=n_obs,
            dt=dt,
            waiting_time_exponent=waiting_time_exponent,
            min_waiting_time=min_waiting_time,
            jump_scale=jump_scale,
            initial_position=initial_position,
            rng=rng,
        )
        realized_details["num_jumps"] = int(num_jumps)
    elif config.motion_model == MOTION_SWITCHING:
        true_positions, state_labels = simulate_switching(
            num_observations=n_obs,
            dt=dt,
            switching_params=config.params,
            initial_position=initial_position,
            rng=rng,
        )
        transition_matrix = config.params.transition_matrix
        state_definitions = _serialize_state_definitions(config)
    else:
        raise SimulationConfigError(f"Unsupported motion_model: {config.motion_model!r}")

    observed_positions = apply_localization_noise(
        true_positions,
        config.localization_noise_std,
        rng,
    )

    frames = np.arange(n_obs, dtype=np.int64)
    times = frames.astype(np.float64) * dt
    observed_df = pd.DataFrame(
        {
            "track_id": [track_id] * n_obs,
            "frame": frames,
            "x": observed_positions[:, 0],
            "y": observed_positions[:, 1],
            "time": times,
        }
    )

    ground_truth = TrackGroundTruth(
        track_id=track_id,
        motion_model=config.motion_model,
        num_observations=n_obs,
        dt=dt,
        seed=track_seed,
        initial_position=initial_position,
        localization_noise_std=config.localization_noise_std,
        true_positions=true_positions,
        coordinate_units=config.coordinate_units,
        time_units=config.time_units,
        diffusion_coefficient=diffusion_coeff,
        velocity=velocity,
        direction_angle=direction_angle,
        confinement_strength=confinement_strength,
        confinement_center=confinement_center,
        characteristic_confinement_scale=characteristic_scale,
        waiting_time_exponent=waiting_time_exponent,
        min_waiting_time=min_waiting_time,
        jump_scale=jump_scale,
        subdiffusion_mechanism=subdiffusion_mechanism,
        state_labels=state_labels,
        transition_matrix=transition_matrix,
        state_definitions=state_definitions,
        realized_details=realized_details,
    )
    return observed_df, ground_truth


def _resolve_track_seeds(
    master_seed: int | None,
    count: int,
) -> list[int | None]:
    """Derive deterministic per-track integer seeds from a master seed."""
    if master_seed is None:
        return [None] * count
    if count == 1:
        return [int(master_seed)]
    seed_rng = np.random.default_rng(int(master_seed))
    return [int(val) for val in seed_rng.integers(0, 2**63 - 1, size=count)]


def _build_validated_result(
    track_frames: Sequence[pd.DataFrame],
    ground_truth_records: Sequence[TrackGroundTruth],
    *,
    coordinate_units: str | None,
    time_units: str | None,
    frame_interval: float | None,
) -> SimulationResult:
    """Concatenate observed tracks and validate with the Phase 1 pipeline."""
    observed_df = pd.concat(track_frames, ignore_index=True)
    validated_df, report = validate_trajectory_dataframe(observed_df)
    metadata = TrajectoryMetadata(
        coordinate_units=coordinate_units,
        time_units=time_units,
        frame_interval=frame_interval,
        source_path=None,
    )
    dataset = TrajectoryDataset(
        data=validated_df,
        report=report,
        metadata=metadata,
    )
    return SimulationResult(
        observed_trajectories=validated_df,
        ground_truth=tuple(ground_truth_records),
        dataset=dataset,
    )


def simulate_trajectory(
    config: SimulationConfig,
    *,
    track_id: int | str | None = None,
) -> SimulationResult:
    """Simulate a single synthetic trajectory from ``config``."""
    resolved_id: int | str = config.start_track_id if track_id is None else track_id
    observed_df, gt = _simulate_single_track_internal(
        config,
        track_id=resolved_id,
        initial_position=config.get_initial_position(0),
        track_seed=config.seed,
    )
    return _build_validated_result(
        [observed_df],
        [gt],
        coordinate_units=config.coordinate_units,
        time_units=config.time_units,
        frame_interval=config.dt,
    )


def simulate_trajectories(config: SimulationConfig) -> SimulationResult:
    """Simulate ``config.num_trajectories`` synthetic trajectories."""
    track_seeds = _resolve_track_seeds(config.seed, config.num_trajectories)
    track_frames: list[pd.DataFrame] = []
    ground_truth_records: list[TrackGroundTruth] = []

    for idx in range(config.num_trajectories):
        tid = config.start_track_id + idx
        obs_df, gt = _simulate_single_track_internal(
            config,
            track_id=tid,
            initial_position=config.get_initial_position(idx),
            track_seed=track_seeds[idx],
        )
        track_frames.append(obs_df)
        ground_truth_records.append(gt)

    return _build_validated_result(
        track_frames,
        ground_truth_records,
        coordinate_units=config.coordinate_units,
        time_units=config.time_units,
        frame_interval=config.dt,
    )


def simulate_mixed_dataset(
    configs: Sequence[SimulationConfig],
    *,
    start_track_id: int = 1,
) -> SimulationResult:
    """Simulate and combine trajectories from multiple mechanism configurations."""
    if not configs:
        raise SimulationConfigError(
            "configs must contain at least one SimulationConfig."
        )

    track_frames: list[pd.DataFrame] = []
    ground_truth_records: list[TrackGroundTruth] = []
    next_track_id = int(start_track_id)

    for cfg in configs:
        track_seeds = _resolve_track_seeds(cfg.seed, cfg.num_trajectories)
        for idx in range(cfg.num_trajectories):
            obs_df, gt = _simulate_single_track_internal(
                cfg,
                track_id=next_track_id,
                initial_position=cfg.get_initial_position(idx),
                track_seed=track_seeds[idx],
            )
            track_frames.append(obs_df)
            ground_truth_records.append(gt)
            next_track_id += 1

    coord_units_set = {cfg.coordinate_units for cfg in configs}
    time_units_set = {cfg.time_units for cfg in configs}
    dt_set = {cfg.dt for cfg in configs}

    return _build_validated_result(
        track_frames,
        ground_truth_records,
        coordinate_units=next(iter(coord_units_set)) if len(coord_units_set) == 1 else None,
        time_units=next(iter(time_units_set)) if len(time_units_set) == 1 else None,
        frame_interval=next(iter(dt_set)) if len(dt_set) == 1 else None,
    )
