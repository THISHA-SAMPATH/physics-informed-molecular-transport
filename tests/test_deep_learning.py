"""Focused unit tests for Phase 4 sequence preparation, preprocessing, and Temporal CNN."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.baselines.evaluation import evaluate_classification_predictions
from src.deep_learning import (
    CLASS_TO_INDEX,
    MOTION_CLASSES,
    SequenceConfig,
    SequenceScaler,
    TORCH_AVAILABLE,
    TemporalCNNConfig,
    TrainingConfig,
    build_temporal_cnn,
    build_trajectory_sequences,
    evaluate_temporal_cnn,
    pad_sequence_batch,
    require_torch,
    save_experiment_artifacts,
    split_sequences_train_val_test,
    train_temporal_cnn,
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


def _make_five_class_fixture(tracks_per_class: int = 4) -> tuple[object, dict]:
    """Create a small deterministic 5-class synthetic dataset for unit tests."""
    switching_params = SwitchingParams(
        states=(
            SwitchingStateSpec(
                name="diffusive",
                motion_type=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.2),
            ),
            SwitchingStateSpec(
                name="directed",
                motion_type=MOTION_DIRECTED,
                params=DirectedParams(
                    diffusion_coefficient=0.05, velocity=1.5, direction_angle=0.0
                ),
            ),
        ),
        transition_matrix=((0.85, 0.15), (0.15, 0.85)),
    )
    configs = [
        SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.3),
            num_trajectories=tracks_per_class,
            num_observations=12,
            dt=0.1,
            seed=1,
        ),
        SimulationConfig(
            motion_model=MOTION_DIRECTED,
            params=DirectedParams(diffusion_coefficient=0.05, velocity=1.2),
            num_trajectories=tracks_per_class,
            num_observations=15,
            dt=0.1,
            seed=2,
        ),
        SimulationConfig(
            motion_model=MOTION_CONFINED,
            params=ConfinedParams(
                diffusion_coefficient=0.3, confinement_strength=3.0
            ),
            num_trajectories=tracks_per_class,
            num_observations=18,
            dt=0.1,
            seed=3,
        ),
        SimulationConfig(
            motion_model=MOTION_SUBDIFFUSION_CTRW,
            params=CTRWSubdiffusionParams(
                waiting_time_exponent=0.6,
                min_waiting_time=0.05,
                jump_scale=0.1,
            ),
            num_trajectories=tracks_per_class,
            num_observations=14,
            dt=0.1,
            seed=4,
        ),
        SimulationConfig(
            motion_model=MOTION_SWITCHING,
            params=switching_params,
            num_trajectories=tracks_per_class,
            num_observations=16,
            dt=0.1,
            seed=5,
        ),
    ]
    sim = simulate_mixed_dataset(configs)
    labels = {gt.track_id: gt.motion_model for gt in sim.ground_truth}
    return sim, labels


class TestSequenceDatasetAndMasking(unittest.TestCase):
    """Tests for sequence construction, unequal lengths, gaps, and label checks."""

    def test_sequence_channels_and_gap_masking_without_interpolation(self) -> None:
        # Track 1 has missing frame 2 -> frames [0, 1, 3, 4] => 3 steps, step 1 masked.
        # Track 2 has 5 contiguous frames => 4 valid steps.
        df = pd.DataFrame(
            {
                "track_id": [1, 1, 1, 1, 2, 2, 2, 2, 2],
                "frame": [0, 1, 3, 4, 0, 1, 2, 3, 4],
                "x": [0.0, 3.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                "y": [0.0, 4.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "time": [0.0, 0.1, 0.3, 0.4, 0.0, 0.1, 0.2, 0.3, 0.4],
            }
        )
        labels = {1: "brownian", 2: "directed"}
        ds = build_trajectory_sequences(
            df,
            labels,
            config=SequenceConfig(include_time_delta=True, handle_frame_gaps="mask"),
        )
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.channel_names, ("dx", "dy", "step_magnitude", "dt"))

        s1, s2 = ds.samples[0], ds.samples[1]
        self.assertEqual(s1.features.shape, (4, 3))
        self.assertEqual(s2.features.shape, (4, 4))
        self.assertEqual(s1.valid_mask.tolist(), [True, False, True])
        self.assertEqual(s2.valid_mask.tolist(), [True, True, True, True])
        # Gap step at index 1 must be zeroed, never interpolated.
        np.testing.assert_allclose(s1.features[:, 1], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(s1.features[:, 0], [3.0, 4.0, 5.0, 0.1], atol=1e-6)

        x_pad, mask_pad, y_pad, lengths = pad_sequence_batch(ds.samples)
        self.assertEqual(x_pad.shape, (2, 4, 4))
        self.assertEqual(mask_pad.shape, (2, 4))
        self.assertEqual(lengths.tolist(), [3, 4])
        self.assertEqual(y_pad.tolist(), [CLASS_TO_INDEX["brownian"], CLASS_TO_INDEX["directed"]])
        self.assertFalse(bool(mask_pad[0, 3]))
        np.testing.assert_allclose(x_pad[0, :, 3], 0.0)

    def test_label_validation_and_leakage_guards(self) -> None:
        df = pd.DataFrame(
            {
                "track_id": [1, 1, 1],
                "frame": [0, 1, 2],
                "x": [0.0, 1.0, 2.0],
                "y": [0.0, 0.0, 0.0],
            }
        )
        with self.assertRaises(ValueError):
            build_trajectory_sequences(df, {1: "unknown_class"})

        with self.assertRaises(ValueError):
            build_trajectory_sequences(df, {})

        leaked_df = df.assign(diffusion_coefficient=0.5)
        with self.assertRaises(ValueError):
            build_trajectory_sequences(leaked_df, {1: "brownian"})


class TestSplittingPreprocessingAndArtifacts(unittest.TestCase):
    """Tests for 3-way track splitting, train-only normalization, and artifact saving."""

    def test_three_way_track_split_disjoint_and_stratified(self) -> None:
        sim, labels = _make_five_class_fixture(tracks_per_class=6)
        ds = build_trajectory_sequences(sim.dataset, labels)
        splits = split_sequences_train_val_test(
            ds,
            train_fraction=0.6,
            val_fraction=0.2,
            test_fraction=0.2,
            random_state=42,
            stratify=True,
        )

        train_ids = set(splits.train_track_ids)
        val_ids = set(splits.val_track_ids)
        test_ids = set(splits.test_track_ids)

        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))
        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), len(ds))
        self.assertEqual(set(splits.train.labels), set(MOTION_CLASSES))

    def test_train_only_scaler_and_zero_variance_handling(self) -> None:
        sim, labels = _make_five_class_fixture(tracks_per_class=4)
        ds = build_trajectory_sequences(sim.dataset, labels)
        splits = split_sequences_train_val_test(
            ds, train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, random_state=7
        )

        # Inflate test values dramatically to verify scaler.fit ignores test data.
        inflated_test = ds.subset_by_track_ids(splits.test_track_ids)
        for sample in inflated_test.samples:
            sample.features[:] *= 1000.0

        scaler = SequenceScaler(center=False)
        scaler.fit(splits.train)
        expected_rms = np.sqrt(
            np.mean(
                np.concatenate(
                    [s.features[:, s.valid_mask] for s in splits.train.samples], axis=1
                )
                ** 2,
                axis=1,
            )
        )
        np.testing.assert_allclose(scaler.scale_, expected_rms, rtol=1e-5)

        restored = SequenceScaler.from_dict(scaler.to_dict())
        np.testing.assert_allclose(restored.scale_, scaler.scale_)

        # Zero-variance channel fallback
        zero_df = pd.DataFrame(
            {
                "track_id": [1, 1, 1, 2, 2, 2],
                "frame": [0, 1, 2, 0, 1, 2],
                "x": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
                "y": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        zero_ds = build_trajectory_sequences(zero_df, {1: "directed", 2: "directed"})
        zero_scaler = SequenceScaler(center=False)
        with self.assertWarns(RuntimeWarning):
            zero_scaler.fit(zero_ds)
        self.assertAlmostEqual(float(zero_scaler.scale_[1]), 1.0)

    def test_experiment_artifact_saving_interface(self) -> None:
        sim, labels = _make_five_class_fixture(tracks_per_class=4)
        seq_cfg = SequenceConfig()
        ds = build_trajectory_sequences(sim.dataset, labels, config=seq_cfg)
        splits = split_sequences_train_val_test(
            ds, train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, random_state=11
        )
        scaler = SequenceScaler().fit(splits.train)
        dummy_eval = evaluate_classification_predictions(
            splits.test.labels,
            splits.test.labels,
            model_name="temporal_cnn",
            labels=MOTION_CLASSES,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            saved = save_experiment_artifacts(
                Path(tmpdir),
                sequence_config=seq_cfg,
                model_config=TemporalCNNConfig(),
                training_config=TrainingConfig(),
                scaler=scaler,
                splits=splits,
                history=[
                    {
                        "epoch": 1.0,
                        "train_loss": 1.5,
                        "train_accuracy": 0.4,
                        "val_loss": 1.4,
                        "val_accuracy": 0.45,
                    }
                ],
                best_epoch=1,
                best_val_loss=1.4,
                best_val_accuracy=0.45,
                test_evaluation=dummy_eval,
                best_state_dict=None,
            )
            self.assertTrue(saved["config_json"].exists())
            self.assertTrue(saved["partitions_json"].exists())
            part_data = json.loads(saved["partitions_json"].read_text(encoding="utf-8"))
            self.assertEqual(
                set(part_data["train_track_ids"]), set(splits.train_track_ids)
            )


class TestPyTorchAvailabilityAndModel(unittest.TestCase):
    """Tests for PyTorch TemporalCNN forward pass, training, and dependency guard."""

    def test_require_torch_message_when_absent(self) -> None:
        if TORCH_AVAILABLE:
            self.skipTest("PyTorch is installed; skipping missing-dependency error check.")
        with self.assertRaises(ImportError) as ctx:
            require_torch()
        self.assertIn("torch", str(ctx.exception).lower())

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is not installed in .venv")
    def test_temporal_cnn_forward_padding_invariance_and_training(self) -> None:
        import torch

        model_cfg = TemporalCNNConfig(
            in_channels=3,
            conv_channels=(16, 32),
            kernel_sizes=(3, 3),
            dropout=0.0,
            use_batch_norm=False,
            hidden_dim=16,
        )
        model = build_temporal_cnn(model_cfg)
        model.eval()

        # Verify padded suffix does not affect logits when masked out.
        x_short = torch.randn(2, 3, 6)
        mask_short = torch.ones(2, 6, dtype=torch.bool)
        x_long = torch.cat([x_short, torch.full((2, 3, 5), 999.0)], dim=2)
        mask_long = torch.cat(
            [mask_short, torch.zeros(2, 5, dtype=torch.bool)], dim=1
        )
        with torch.no_grad():
            out_short = model(x_short, mask_short)
            out_long = model(x_long, mask_long)
        self.assertEqual(tuple(out_short.shape), (2, len(MOTION_CLASSES)))
        torch.testing.assert_close(out_short, out_long, atol=1e-5, rtol=1e-5)

        sim, labels = _make_five_class_fixture(tracks_per_class=4)
        ds = build_trajectory_sequences(sim.dataset, labels)
        splits = split_sequences_train_val_test(
            ds, train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, random_state=42
        )
        scaler = SequenceScaler()
        train_ds = scaler.fit_transform(splits.train)
        val_ds = scaler.transform(splits.val)
        test_ds = scaler.transform(splits.test)

        res = train_temporal_cnn(
            build_temporal_cnn(model_cfg),
            train_ds,
            val_ds,
            config=TrainingConfig(max_epochs=2, batch_size=4, seed=42, device="cpu"),
        )
        ev = evaluate_temporal_cnn(res.model, test_ds)
        self.assertEqual(ev.num_samples, len(test_ds))


if __name__ == "__main__":
    unittest.main()
