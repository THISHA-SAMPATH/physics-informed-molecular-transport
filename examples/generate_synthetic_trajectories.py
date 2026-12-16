"""Example script generating a small multi-mechanism synthetic SPT dataset.

This script uses fixed random seeds and saves observed trajectories separately
from ground-truth metadata. Generated trajectories are purely synthetic and do
not represent biological observations.
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is importable when executed directly as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import summarize_trajectories
from src.simulation import (
    BrownianParams,
    ConfinedParams,
    CTRWSubdiffusionParams,
    DirectedParams,
    MOTION_BROWNIAN,
    MOTION_CONFINED,
    MOTION_DIRECTED,
    MOTION_SUBDIFFUSION_CTRW,
    MOTION_SWITCHING,
    SimulationConfig,
    SwitchingParams,
    SwitchingStateSpec,
    simulate_mixed_dataset,
)


def main() -> None:
    dt = 0.05
    num_observations = 50
    tracks_per_model = 3
    noise_std = 0.02

    switching_params = SwitchingParams(
        states=(
            SwitchingStateSpec(
                name="diffusive",
                motion_type=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.25),
            ),
            SwitchingStateSpec(
                name="directed",
                motion_type=MOTION_DIRECTED,
                params=DirectedParams(
                    diffusion_coefficient=0.05,
                    velocity=1.5,
                    direction_angle=0.5,
                ),
            ),
        ),
        transition_matrix=((0.92, 0.08), (0.12, 0.88)),
        initial_probabilities=(0.5, 0.5),
    )

    configs = [
        SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.3),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=101,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_DIRECTED,
            params=DirectedParams(
                diffusion_coefficient=0.1,
                velocity=1.2,
                direction_angle=0.75,
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=202,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_CONFINED,
            params=ConfinedParams(
                diffusion_coefficient=0.4,
                confinement_strength=3.0,
                confinement_center=(0.0, 0.0),
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=303,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_SUBDIFFUSION_CTRW,
            params=CTRWSubdiffusionParams(
                waiting_time_exponent=0.6,
                min_waiting_time=0.05,
                jump_scale=0.12,
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=404,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_SWITCHING,
            params=switching_params,
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=505,
            coordinate_units="um",
            time_units="s",
        ),
    ]

    result = simulate_mixed_dataset(configs)
    output_dir = REPO_ROOT / "data" / "synthetic" / "example_batch"
    written_paths = result.export(
        output_dir,
        save_true_positions_csv=True,
    )

    phase1_summary = summarize_trajectories(result.dataset)
    gt_df = result.ground_truth_dataframe()

    print("Synthetic SPT Dataset Generation Summary")
    print("----------------------------------------")
    print(f"Total tracks generated: {result.dataset.report.num_tracks}")
    print(f"Total observations:     {result.dataset.report.num_observations}")
    print("Tracks per motion model:")
    for model_name, count in gt_df["motion_model"].value_counts().items():
        print(f"  - {model_name}: {count}")
    print("\nPhase 1 overview (coordinate units):")
    print(phase1_summary.overview.to_string(index=False))
    print("\nSaved files:")
    for key, path in written_paths.items():
        print(f"  - {key}: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
