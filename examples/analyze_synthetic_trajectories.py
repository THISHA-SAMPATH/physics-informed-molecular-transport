"""End-to-end Phase 3 example: synthetic feature extraction and baseline evaluation.

Generates reproducible synthetic SPT trajectories (Phase 2), computes MSD and
physical parameter estimates, runs trajectory-split and parameter-shifted
classification baselines (Rule-Based, Random Forest, SVM), and saves outputs to
``results/phase3_baseline_analysis/``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baselines import (
    build_comparison_table,
    evaluate_domain_shift_generalization,
    run_trajectory_split_benchmark,
)
from src.features import (
    compute_ensemble_msd,
    estimate_anomalous_diffusion,
    estimate_diffusion_displacement,
    estimate_diffusion_msd_linear,
    extract_trajectory_features,
    plot_msd,
)
from src.simulation import (
    BrownianParams,
    CTRWSubdiffusionParams,
    ConfinedParams,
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


def _build_dataset_configs(
    *,
    tracks_per_model: int,
    num_observations: int,
    dt: float,
    noise_std: float,
    d_scale: float,
    v_scale: float,
    seed_offset: int,
) -> list[SimulationConfig]:
    switching_params = SwitchingParams(
        states=(
            SwitchingStateSpec(
                name="diffusive",
                motion_type=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.25 * d_scale),
            ),
            SwitchingStateSpec(
                name="directed",
                motion_type=MOTION_DIRECTED,
                params=DirectedParams(
                    diffusion_coefficient=0.05 * d_scale,
                    velocity=1.4 * v_scale,
                    direction_angle=0.5,
                ),
            ),
        ),
        transition_matrix=((0.90, 0.10), (0.15, 0.85)),
        initial_probabilities=(0.5, 0.5),
    )

    return [
        SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.30 * d_scale),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=100 + seed_offset,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_DIRECTED,
            params=DirectedParams(
                diffusion_coefficient=0.08 * d_scale,
                velocity=1.2 * v_scale,
                direction_angle=0.75,
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=200 + seed_offset,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_CONFINED,
            params=ConfinedParams(
                diffusion_coefficient=0.35 * d_scale,
                confinement_strength=3.5,
                confinement_center=(0.0, 0.0),
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=300 + seed_offset,
            coordinate_units="um",
            time_units="s",
        ),
        SimulationConfig(
            motion_model=MOTION_SUBDIFFUSION_CTRW,
            params=CTRWSubdiffusionParams(
                waiting_time_exponent=0.60,
                min_waiting_time=0.05,
                jump_scale=0.12 * d_scale,
            ),
            num_trajectories=tracks_per_model,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=400 + seed_offset,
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
            seed=500 + seed_offset,
            coordinate_units="um",
            time_units="s",
        ),
    ]


def main() -> None:
    output_dir = REPO_ROOT / "results" / "phase3_baseline_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    dt = 0.05
    in_dist_configs = _build_dataset_configs(
        tracks_per_model=24,
        num_observations=50,
        dt=dt,
        noise_std=0.02,
        d_scale=1.0,
        v_scale=1.0,
        seed_offset=0,
    )
    in_dist_sim = simulate_mixed_dataset(in_dist_configs, start_track_id=1)

    features_df = extract_trajectory_features(in_dist_sim.dataset)
    gt_df = in_dist_sim.ground_truth_dataframe()
    labels = gt_df["motion_model"]

    # Ensemble MSD and physical parameter estimation on Brownian subset.
    brownian_ids = gt_df.loc[gt_df["motion_model"] == MOTION_BROWNIAN, "track_id"]
    brownian_df = in_dist_sim.observed_trajectories.loc[
        in_dist_sim.observed_trajectories["track_id"].isin(brownian_ids)
    ]
    brownian_msd = compute_ensemble_msd(
        brownian_df, dt=dt, coordinate_units="um", time_units="s"
    )
    d_msd = estimate_diffusion_msd_linear(
        brownian_msd,
        include_intercept=True,
        observation_basis="noisy_observations",
    )
    d_disp = estimate_diffusion_displacement(
        brownian_df,
        dt=dt,
        coordinate_units="um",
        time_units="s",
        observation_basis="noisy_observations",
    )
    anom_brownian = estimate_anomalous_diffusion(brownian_msd)

    # Save log-log ensemble MSD comparison plot across mechanisms.
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, group_gt in gt_df.groupby("motion_model", sort=False):
        sub_df = in_dist_sim.observed_trajectories.loc[
            in_dist_sim.observed_trajectories["track_id"].isin(group_gt["track_id"])
        ]
        ens_msd = compute_ensemble_msd(
            sub_df, max_lag=20, dt=dt, coordinate_units="um", time_units="s"
        )
        plot_msd(ens_msd, log_log=True, show_sem=False, ax=ax, label=model_name)
    ax.set_title("Ensemble Log-Log MSD by Simulated Motion Mechanism")
    fig.tight_layout()
    msd_plot_path = output_dir / "ensemble_msd_loglog.png"
    fig.savefig(msd_plot_path, dpi=150)
    plt.close(fig)

    # Trajectory-level train/test split benchmark.
    benchmark = run_trajectory_split_benchmark(
        features_df,
        labels,
        track_ids=features_df["track_id"],
        test_size=0.25,
        random_state=42,
    )

    # Parameter-shifted (shorter, noisier, rescaled) evaluation set.
    shifted_configs = _build_dataset_configs(
        tracks_per_model=10,
        num_observations=30,
        dt=dt,
        noise_std=0.04,
        d_scale=1.6,
        v_scale=0.8,
        seed_offset=1000,
    )
    shifted_sim = simulate_mixed_dataset(shifted_configs, start_track_id=10000)
    shifted_features = extract_trajectory_features(shifted_sim.dataset)
    shifted_labels = shifted_sim.ground_truth_dataframe()["motion_model"]

    shifted_evals = evaluate_domain_shift_generalization(
        benchmark.trained_models,
        shifted_features,
        shifted_labels,
        train_track_ids=benchmark.split.train_track_ids,
        shifted_track_ids=shifted_features["track_id"],
    )
    shifted_comparison = build_comparison_table(shifted_evals)

    # Save tables to results directory.
    features_path = output_dir / "trajectory_features.csv"
    in_dist_cmp_path = output_dir / "in_distribution_comparison.csv"
    shifted_cmp_path = output_dir / "shifted_parameter_comparison.csv"
    features_df.to_csv(features_path, index=False)
    benchmark.comparison_table.to_csv(in_dist_cmp_path, index=False)
    shifted_comparison.to_csv(shifted_cmp_path, index=False)

    print("Phase 3 Synthetic Analysis & Baseline Benchmark")
    print("==============================================")
    print(f"In-distribution tracks: {len(features_df)} (train={len(benchmark.split.X_train)}, test={len(benchmark.split.X_test)})")
    print(
        f"Brownian ensemble D (MSD linear fit w/ intercept): "
        f"{d_msd.diffusion_coefficient:.4f} +/- {d_msd.standard_error:.4f} um^2/s "
        f"(true=0.3000, alpha={anom_brownian.alpha:.3f})"
    )
    print(
        f"Brownian ensemble D (consecutive displacement):    "
        f"{d_disp.diffusion_coefficient:.4f} +/- {d_disp.standard_error:.4f} um^2/s"
    )
    print("\nIn-distribution trajectory-split baseline comparison:")
    print(benchmark.comparison_table.to_string(index=False))
    print("\nParameter-shifted generalization comparison (shorter & noisier):")
    print(shifted_comparison.to_string(index=False))
    print(f"\nSaved outputs in: {output_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
