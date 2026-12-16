"""Example CPU-friendly Temporal CNN training and baseline comparison script.

Uses the Phase 2 simulator to generate a compact synthetic SPT dataset across
all five motion classes, enforces trajectory-level 3-way splits and train-only
normalization, trains the 1D Temporal CNN when PyTorch is available, compares
against Phase 3 Random Forest and SVM on the exact same test tracks, and saves
artifacts to ``results/temporal_cnn_baseline/``.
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

from src.deep_learning import (
    PYTORCH_CPU_INSTALL_CMD,
    SequenceConfig,
    SequenceScaler,
    TORCH_AVAILABLE,
    TemporalCNNConfig,
    TrainingConfig,
    build_temporal_cnn,
    build_trajectory_sequences,
    compare_cnn_with_classical_baselines,
    count_trainable_parameters,
    evaluate_temporal_cnn,
    resolve_labels_by_track,
    save_experiment_artifacts,
    split_sequences_train_val_test,
    train_temporal_cnn,
)
from src.features import extract_trajectory_features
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


def _generate_compact_dataset() -> tuple[object, dict[object, str]]:
    """Create a small fixed-length 5-class synthetic dataset for CPU execution."""
    dt = 0.05
    noise_std = 0.02
    num_observations = 45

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
                    velocity=1.4,
                    direction_angle=0.5,
                ),
            ),
        ),
        transition_matrix=((0.90, 0.10), (0.15, 0.85)),
        initial_probabilities=(0.5, 0.5),
    )

    configs = [
        SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.30),
            num_trajectories=20,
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
                diffusion_coefficient=0.08,
                velocity=1.2,
                direction_angle=0.75,
            ),
            num_trajectories=20,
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
                diffusion_coefficient=0.35,
                confinement_strength=3.5,
                confinement_center=(0.0, 0.0),
            ),
            num_trajectories=20,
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
                waiting_time_exponent=0.60,
                min_waiting_time=0.05,
                jump_scale=0.12,
            ),
            num_trajectories=20,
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
            num_trajectories=20,
            num_observations=num_observations,
            dt=dt,
            localization_noise_std=noise_std,
            seed=505,
            coordinate_units="um",
            time_units="s",
        ),
    ]
    sim_res = simulate_mixed_dataset(configs, start_track_id=1)
    labels_by_track = resolve_labels_by_track(sim_res.ground_truth)
    return sim_res, labels_by_track


def _save_training_curves(
    history: list[dict[str, float]],
    output_path: Path,
) -> None:
    """Plot training and validation loss/accuracy curves."""
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(epochs, train_loss, marker="o", markersize=3.5, label="Train loss")
    ax.plot(epochs, val_loss, marker="s", markersize=3.5, label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Temporal CNN Training and Validation Loss")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    sim_res, labels_by_track = _generate_compact_dataset()

    expected_observations = 45
    invalid_tracks = {
        tid: length
        for tid, length in sim_res.dataset.report.track_lengths.items()
        if length != expected_observations
    }
    if invalid_tracks:
        raise ValueError(
            f"All generated tracks must have exactly {expected_observations} "
            f"observations to avoid length shortcuts; found {invalid_tracks}."
        )

    seq_cfg = SequenceConfig(include_time_delta=False, handle_frame_gaps="mask")
    seq_dataset = build_trajectory_sequences(
        sim_res.dataset,
        labels_by_track,
        config=seq_cfg,
    )
    splits = split_sequences_train_val_test(
        seq_dataset,
        train_fraction=0.70,
        val_fraction=0.15,
        test_fraction=0.15,
        random_state=42,
        stratify=True,
    )

    scaler = SequenceScaler(center=False)
    train_scaled = scaler.fit_transform(splits.train)
    val_scaled = scaler.transform(splits.val)
    test_scaled = scaler.transform(splits.test)

    print("Prepared trajectory-level partitions:")
    print(f"  Train tracks: {len(train_scaled)}")
    print(f"  Val tracks:   {len(val_scaled)}")
    print(f"  Test tracks:  {len(test_scaled)}")

    if not TORCH_AVAILABLE:
        print("\nPyTorch is not installed in the active virtual environment.")
        print("Install CPU-only PyTorch on Windows using:")
        print(f"  {PYTORCH_CPU_INSTALL_CMD}")
        return

    model_cfg = TemporalCNNConfig(
        in_channels=seq_cfg.num_channels,
        conv_channels=(32, 64),
        kernel_sizes=(3, 3),
        dropout=0.2,
        use_batch_norm=True,
        hidden_dim=64,
    )
    train_cfg = TrainingConfig(
        learning_rate=1e-3,
        batch_size=16,
        max_epochs=40,
        early_stopping_patience=8,
        seed=42,
        device="cpu",
    )

    experiment_dir = REPO_ROOT / "results" / "temporal_cnn_baseline"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    model = build_temporal_cnn(model_cfg)
    print(f"TemporalCNN trainable parameters: {count_trainable_parameters(model)}")

    train_result = train_temporal_cnn(
        model,
        train_scaled,
        val_scaled,
        config=train_cfg,
        checkpoint_path=experiment_dir / "best_model.pt",
    )

    cnn_eval = evaluate_temporal_cnn(
        train_result.model,
        test_scaled,
        batch_size=32,
        device=train_result.device_used,
    )

    features_df = extract_trajectory_features(sim_res.dataset)
    _, comparison_table = compare_cnn_with_classical_baselines(
        cnn_eval,
        features_df,
        labels_by_track,
        splits,
        random_state=train_cfg.seed,
    )

    _save_training_curves(
        train_result.history,
        experiment_dir / "training_curves.png",
    )
    save_experiment_artifacts(
        experiment_dir,
        sequence_config=seq_cfg,
        model_config=model_cfg,
        training_config=train_cfg,
        scaler=scaler,
        splits=splits,
        history=train_result.history,
        best_epoch=train_result.best_epoch,
        best_val_loss=train_result.best_val_loss,
        best_val_accuracy=train_result.best_val_accuracy,
        test_evaluation=cnn_eval,
        best_state_dict=train_result.best_state_dict,
        comparison_table=comparison_table,
    )

    print(
        f"\nBest validation epoch: {train_result.best_epoch} "
        f"(val_loss={train_result.best_val_loss:.4f}, "
        f"val_acc={train_result.best_val_accuracy:.3f})"
    )
    print("\nHeld-out test set comparison (identical test tracks):")
    print(comparison_table.to_string(index=False))
    print(f"\nSaved experiment artifacts to: {experiment_dir.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
