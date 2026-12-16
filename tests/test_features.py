"""Focused unit tests for Phase 3 MSD, diffusion, anomalous scaling, and features."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.data import TrajectoryMetadata, TrajectoryValidationError, validate_trajectory_dataframe
from src.data.schema import TrajectoryDataset
from src.features import (
    DiffusionEstimationError,
    compute_ensemble_msd,
    compute_single_track_kinematic_features,
    compute_time_averaged_msd,
    estimate_anomalous_diffusion,
    estimate_diffusion_displacement,
    estimate_diffusion_msd_linear,
    extract_trajectory_features,
)
from src.features.msd import MSDResult
from src.simulation import (
    BrownianParams,
    DirectedParams,
    MOTION_BROWNIAN,
    MOTION_DIRECTED,
    SimulationConfig,
    simulate_trajectories,
)


class TestMSDAndPairCounting(unittest.TestCase):
    """Analytical MSD correctness, gap handling, and unequal-length ensemble tests."""

    def test_analytic_tamsd_constant_velocity_and_pair_counts(self) -> None:
        # Particle moves along x by +1.0 per frame: x = [0, 1, 2, 3, 4], y = 0.
        df = pd.DataFrame(
            {
                "track_id": [1] * 5,
                "frame": [0, 1, 2, 3, 4],
                "x": [0.0, 1.0, 2.0, 3.0, 4.0],
                "y": [0.0] * 5,
            }
        )
        msd_res = compute_time_averaged_msd(df, dt=0.5)

        np.testing.assert_array_equal(msd_res.lag_frames, [1, 2, 3, 4])
        np.testing.assert_allclose(msd_res.lag_time, [0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(msd_res.msd, [1.0, 4.0, 9.0, 16.0])
        np.testing.assert_array_equal(msd_res.num_pairs, [4, 3, 2, 1])

    def test_tamsd_respects_missing_frames_without_interpolation(self) -> None:
        # Frames [0, 1, 3, 4] (frame 2 missing).
        df = pd.DataFrame(
            {
                "track_id": [1, 1, 1, 1],
                "frame": [0, 1, 3, 4],
                "x": [0.0, 1.0, 5.0, 6.0],
                "y": [0.0, 0.0, 0.0, 0.0],
            }
        )
        msd_res = compute_time_averaged_msd(df)

        # Lag 1 pairs: (0->1: dx=1) and (3->4: dx=1) => num_pairs=2, MSD=1.0
        # Lag 2 pairs: (1->3: dx=4) => num_pairs=1, MSD=16.0
        # Lag 3 pairs: (0->3: dx=5) and (1->4: dx=5) => num_pairs=2, MSD=25.0
        # Lag 4 pairs: (0->4: dx=6) => num_pairs=1, MSD=36.0
        np.testing.assert_array_equal(msd_res.num_pairs, [2, 1, 2, 1])
        np.testing.assert_allclose(msd_res.msd, [1.0, 16.0, 25.0, 36.0])
        self.assertFalse(msd_res.has_physical_time)
        self.assertTrue(np.all(np.isnan(msd_res.lag_time)))

    def test_unequal_length_ensemble_msd_pair_weighted(self) -> None:
        # Track 1: 4 frames (3 lag-1 pairs, each step=1.0 -> sq=1.0)
        # Track 2: 2 frames (1 lag-1 pair, step=3.0 -> sq=9.0)
        # Pair-weighted lag-1 EMSD = (3*1.0 + 1*9.0) / 4 = 3.0 (NOT unweighted (1+9)/2 = 5.0).
        df = pd.DataFrame(
            {
                "track_id": [1, 1, 1, 1, 2, 2],
                "frame": [0, 1, 2, 3, 0, 1],
                "x": [0.0, 1.0, 2.0, 3.0, 0.0, 3.0],
                "y": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        )
        ens_msd = compute_ensemble_msd(df, dt=1.0)
        self.assertEqual(int(ens_msd.num_pairs[0]), 4)
        self.assertEqual(int(ens_msd.num_contributing_tracks[0]), 2)
        self.assertAlmostEqual(float(ens_msd.msd[0]), 3.0)
        self.assertEqual(int(ens_msd.num_pairs[2]), 1)
        self.assertEqual(int(ens_msd.num_contributing_tracks[2]), 1)


class TestDiffusionAndAnomalousEstimators(unittest.TestCase):
    """Tests for 2D diffusion estimators and anomalous exponent recovery."""

    def test_diffusion_msd_linear_fit_recovers_exact_synthetic_msd(self) -> None:
        # Exact MSD(tau) = 4 * D * tau + 4 * sigma_loc^2 with D=0.6, sigma_loc=0.1
        d_true = 0.6
        sigma_loc = 0.1
        dt = 0.1
        lags = np.arange(1, 11, dtype=np.int64)
        taus = lags * dt
        msd_vals = 4.0 * d_true * taus + 4.0 * (sigma_loc ** 2)

        synthetic_msd = MSDResult(
            lag_frames=lags,
            lag_time=taus,
            msd=msd_vals,
            msd_std=np.full(len(lags), np.nan),
            msd_sem=np.full(len(lags), np.nan),
            num_pairs=np.full(len(lags), 100, dtype=np.int64),
            num_contributing_tracks=np.full(len(lags), 10, dtype=np.int64),
            is_ensemble=True,
            has_physical_time=True,
            coordinate_units="um",
            time_units="s",
        )
        est = estimate_diffusion_msd_linear(
            synthetic_msd,
            max_fit_lags=5,
            include_intercept=True,
            observation_basis="noisy_observations",
        )
        self.assertAlmostEqual(est.diffusion_coefficient, d_true, places=6)
        self.assertAlmostEqual(float(est.intercept), 4.0 * (sigma_loc ** 2), places=6)
        self.assertEqual(est.observation_basis, "noisy_observations")

    def test_diffusion_requires_physical_time_and_warns_non_brownian(self) -> None:
        df = pd.DataFrame(
            {"track_id": [1, 1, 1], "frame": [0, 1, 2], "x": [0.0, 1.0, 2.0], "y": [0.0, 0.0, 0.0]}
        )
        msd_no_time = compute_time_averaged_msd(df)
        with self.assertRaises(DiffusionEstimationError):
            estimate_diffusion_msd_linear(msd_no_time)

        with self.assertRaises(DiffusionEstimationError):
            estimate_diffusion_displacement(df)

        est = estimate_diffusion_displacement(
            df,
            dt=0.5,
            assumed_regime="confined",
            observation_basis="noiseless_simulation",
        )
        self.assertTrue(any("confined" in w.lower() for w in est.warnings))
        self.assertTrue(any("unspecified" in w.lower() for w in est.warnings))

    def test_anomalous_exponent_recovery_on_controlled_ensembles(self) -> None:
        brownian_sim = simulate_trajectories(
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.5),
                num_trajectories=80,
                num_observations=40,
                dt=0.1,
                seed=7,
            )
        )
        b_msd = compute_ensemble_msd(brownian_sim.dataset, max_lag=15)
        b_anom = estimate_anomalous_diffusion(b_msd)
        self.assertAlmostEqual(b_anom.alpha, 1.0, delta=0.15)

        directed_sim = simulate_trajectories(
            SimulationConfig(
                motion_model=MOTION_DIRECTED,
                params=DirectedParams(
                    diffusion_coefficient=0.05, velocity=2.0, direction_angle=0.0
                ),
                num_trajectories=60,
                num_observations=40,
                dt=0.1,
                seed=8,
            )
        )
        d_msd = compute_ensemble_msd(directed_sim.dataset, max_lag=15)
        d_anom = estimate_anomalous_diffusion(d_msd)
        self.assertGreater(d_anom.alpha, 1.5)


class TestTrajectoryFeatureEdgeCases(unittest.TestCase):
    """Edge-case behavior for 1-obs, 2-obs, immobile, gapped, and invalid tracks."""

    def test_edge_case_tracks_explicit_nan_and_no_crash(self) -> None:
        df = pd.DataFrame(
            {
                "track_id": [1, 2, 2, 3, 3, 3, 4, 4, 4],
                "frame": [0, 0, 1, 0, 1, 2, 0, 1, 3],
                "x": [1.0, 0.0, 3.0, 2.0, 2.0, 2.0, 0.0, 1.0, 3.0],
                "y": [1.0, 0.0, 4.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0],
            }
        )
        # Validate without dt / time column first.
        feats = extract_trajectory_features(df).set_index("track_id")

        # Track 1: single observation
        self.assertEqual(int(feats.loc[1, "num_observations"]), 1)
        self.assertEqual(float(feats.loc[1, "path_length"]), 0.0)
        self.assertEqual(float(feats.loc[1, "radius_of_gyration"]), 0.0)
        self.assertTrue(math.isnan(float(feats.loc[1, "mean_step_length"])))
        self.assertTrue(math.isnan(float(feats.loc[1, "trajectory_efficiency"])))
        self.assertTrue(math.isnan(float(feats.loc[1, "mean_speed"])))

        # Track 2: two observations (3-4-5 triangle -> step=5.0)
        self.assertEqual(int(feats.loc[2, "num_observations"]), 2)
        self.assertAlmostEqual(float(feats.loc[2, "mean_step_length"]), 5.0)
        self.assertAlmostEqual(float(feats.loc[2, "trajectory_efficiency"]), 1.0)
        self.assertTrue(math.isnan(float(feats.loc[2, "std_step_length"])))
        self.assertTrue(math.isnan(float(feats.loc[2, "directional_persistence"])))

        # Track 3: zero-displacement immobile track
        self.assertEqual(float(feats.loc[3, "path_length"]), 0.0)
        self.assertAlmostEqual(float(feats.loc[3, "zero_step_fraction"]), 1.0)
        self.assertTrue(math.isnan(float(feats.loc[3, "trajectory_efficiency"])))
        self.assertTrue(math.isnan(float(feats.loc[3, "anomalous_exponent_alpha"])))

        # Track 4: missing frame index (frame 2 absent -> num_missing_frames=1)
        # Frames [0, 1, 3] have one consecutive pair (0->1: step=1.0) and one gap (1->3: step=2.0).
        self.assertEqual(int(feats.loc[4, "num_missing_frames"]), 1)
        self.assertEqual(int(feats.loc[4, "frame_span"]), 4)
        self.assertAlmostEqual(float(feats.loc[4, "mean_step_length"]), 1.0)
        self.assertAlmostEqual(float(feats.loc[4, "median_step_length"]), 1.0)
        self.assertAlmostEqual(float(feats.loc[4, "mean_squared_step_displacement"]), 1.0)
        self.assertTrue(math.isnan(float(feats.loc[4, "std_step_length"])))
        self.assertTrue(math.isnan(float(feats.loc[4, "track_duration"])))
        self.assertTrue(math.isnan(float(feats.loc[4, "mean_speed"])))

    def test_missing_frame_safe_kinematic_features_cases(self) -> None:
        # 1) Fully consecutive frames [0, 1, 2, 3]: steps 1.0, 3.0, 0.0
        consec_row = compute_single_track_kinematic_features(
            track_id="consec",
            frames=np.array([0, 1, 2, 3]),
            positions=np.array(
                [[0.0, 0.0], [1.0, 0.0], [1.0, 3.0], [1.0, 3.0]]
            ),
        )
        self.assertAlmostEqual(consec_row["mean_step_length"], 4.0 / 3.0)
        self.assertAlmostEqual(consec_row["median_step_length"], 1.0)
        self.assertAlmostEqual(
            consec_row["std_step_length"],
            float(np.std([1.0, 3.0, 0.0], ddof=1)),
        )
        self.assertAlmostEqual(
            consec_row["mean_squared_step_displacement"], (1.0 + 9.0 + 0.0) / 3.0
        )
        self.assertAlmostEqual(consec_row["zero_step_fraction"], 1.0 / 3.0)

        # 2) Track with frames [0, 1, 3, 4] (also given unsorted to test sorting):
        #    0->1 step = 1.0 (consecutive)
        #    1->3 step = 100.0 (gap, delta_frame=2 -> MUST be excluded)
        #    3->4 step = 0.0 (consecutive)
        gapped_row = compute_single_track_kinematic_features(
            track_id="gapped",
            frames=np.array([3, 0, 4, 1]),
            positions=np.array(
                [[101.0, 0.0], [0.0, 0.0], [101.0, 0.0], [1.0, 0.0]]
            ),
        )
        self.assertEqual(gapped_row["num_missing_frames"], 1)
        self.assertAlmostEqual(gapped_row["mean_step_length"], 0.5)
        self.assertAlmostEqual(gapped_row["median_step_length"], 0.5)
        self.assertAlmostEqual(
            gapped_row["std_step_length"], float(np.std([1.0, 0.0], ddof=1))
        )
        self.assertAlmostEqual(gapped_row["mean_squared_step_displacement"], 0.5)
        self.assertAlmostEqual(gapped_row["zero_step_fraction"], 0.5)

        # 3) Track with frames [0, 2, 5] (zero consecutive pairs -> explicit NaN)
        no_consec_row = compute_single_track_kinematic_features(
            track_id="no_consec",
            frames=np.array([0, 2, 5]),
            positions=np.array([[0.0, 0.0], [2.0, 0.0], [5.0, 0.0]]),
        )
        self.assertEqual(no_consec_row["num_observations"], 3)
        self.assertEqual(no_consec_row["num_missing_frames"], 3)
        self.assertAlmostEqual(no_consec_row["path_length"], 5.0)
        self.assertAlmostEqual(no_consec_row["net_displacement"], 5.0)
        for col in (
            "mean_step_length",
            "median_step_length",
            "std_step_length",
            "mean_squared_step_displacement",
            "zero_step_fraction",
        ):
            self.assertTrue(
                math.isnan(no_consec_row[col]),
                msg=f"Expected NaN for {col} when no consecutive pairs exist.",
            )

        # 4) Single-observation track -> explicit NaN for step-level metrics
        single_row = compute_single_track_kinematic_features(
            track_id="single",
            frames=np.array([7]),
            positions=np.array([[2.5, -1.5]]),
        )
        self.assertEqual(single_row["num_observations"], 1)
        self.assertEqual(single_row["path_length"], 0.0)
        for col in (
            "mean_step_length",
            "median_step_length",
            "std_step_length",
            "mean_squared_step_displacement",
            "zero_step_fraction",
        ):
            self.assertTrue(math.isnan(single_row[col]))

    def test_non_finite_input_rejected_and_metadata_dt_used(self) -> None:
        bad_df = pd.DataFrame(
            {"track_id": [1, 1], "frame": [0, 1], "x": [0.0, np.nan], "y": [0.0, 1.0]}
        )
        with self.assertRaises(TrajectoryValidationError):
            extract_trajectory_features(bad_df)

        good_df = pd.DataFrame(
            {"track_id": [1, 1], "frame": [0, 1], "x": [0.0, 3.0], "y": [0.0, 4.0]}
        )
        validated, report = validate_trajectory_dataframe(good_df)
        dataset = TrajectoryDataset(
            data=validated,
            report=report,
            metadata=TrajectoryMetadata(
                coordinate_units="um", time_units="s", frame_interval=0.5
            ),
        )
        feats = extract_trajectory_features(dataset)
        self.assertAlmostEqual(float(feats.loc[0, "track_duration"]), 0.5)
        self.assertAlmostEqual(float(feats.loc[0, "mean_speed"]), 10.0)


if __name__ == "__main__":
    unittest.main()
