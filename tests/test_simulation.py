"""Focused unit tests for the Phase 2 synthetic SPT trajectory simulator.

These tests cover configuration validation, deterministic reproducibility,
Phase 1 schema compatibility, ground-truth separation, localization noise, and
basic physical scaling properties.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.data import REQUIRED_COLUMNS, load_trajectory_csv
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
    SimulationConfigError,
    SwitchingParams,
    SwitchingStateSpec,
    simulate_mixed_dataset,
    simulate_trajectories,
    simulate_trajectory,
    transition_matrix_from_rates,
)


class TestSimulationConfigValidation(unittest.TestCase):
    """Tests for parameter validation and error handling."""

    def test_invalid_scalar_parameters_raise(self) -> None:
        valid_params = BrownianParams(diffusion_coefficient=0.5)

        with self.assertRaises(SimulationConfigError):
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=valid_params,
                num_observations=0,
                dt=0.1,
            )

        with self.assertRaises(SimulationConfigError):
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=valid_params,
                num_observations=10,
                dt=-0.05,
            )

        with self.assertRaises(SimulationConfigError):
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=valid_params,
                num_observations=10,
                dt=0.1,
                localization_noise_std=-0.1,
            )

        with self.assertRaises(SimulationConfigError):
            SimulationConfig(
                motion_model=MOTION_BROWNIAN,
                params=DirectedParams(diffusion_coefficient=0.1, velocity=1.0),
                num_observations=10,
                dt=0.1,
            )

    def test_invalid_model_specific_parameters_raise(self) -> None:
        with self.assertRaises(SimulationConfigError):
            BrownianParams(diffusion_coefficient=0.0)

        with self.assertRaises(SimulationConfigError):
            ConfinedParams(diffusion_coefficient=0.5, confinement_strength=0.0)

        with self.assertRaises(SimulationConfigError):
            CTRWSubdiffusionParams(
                waiting_time_exponent=1.0,
                min_waiting_time=0.05,
                jump_scale=0.1,
            )

        with self.assertRaises(SimulationConfigError):
            CTRWSubdiffusionParams(
                waiting_time_exponent=0.5,
                min_waiting_time=0.0,
                jump_scale=0.1,
            )

        # Invalid switching transition matrix (row does not sum to 1)
        states = (
            SwitchingStateSpec(
                name="diffusive",
                motion_type=MOTION_BROWNIAN,
                params=BrownianParams(diffusion_coefficient=0.2),
            ),
            SwitchingStateSpec(
                name="directed",
                motion_type=MOTION_DIRECTED,
                params=DirectedParams(diffusion_coefficient=0.1, velocity=1.0),
            ),
        )
        with self.assertRaises(SimulationConfigError):
            SwitchingParams(
                states=states,
                transition_matrix=((0.5, 0.2), (0.1, 0.9)),
            )

    def test_transition_matrix_from_rates_valid_and_invalid(self) -> None:
        prob_matrix = transition_matrix_from_rates(
            [[0.0, 2.0], [1.0, 0.0]],
            dt=0.1,
        )
        self.assertEqual(len(prob_matrix), 2)
        for row in prob_matrix:
            self.assertAlmostEqual(sum(row), 1.0, places=7)

        with self.assertRaises(SimulationConfigError):
            transition_matrix_from_rates([[0.0, -1.0], [1.0, 0.0]], dt=0.1)


class TestSimulationReproducibilityAndSchema(unittest.TestCase):
    """Tests for RNG reproducibility, schema integration, and ground truth."""

    def test_brownian_reproducibility_and_per_track_seed(self) -> None:
        cfg = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.4),
            num_trajectories=3,
            num_observations=25,
            dt=0.1,
            localization_noise_std=0.03,
            seed=12345,
            coordinate_units="um",
            time_units="s",
        )
        res_a = simulate_trajectories(cfg)
        res_b = simulate_trajectories(cfg)

        np.testing.assert_allclose(
            res_a.observed_trajectories[["x", "y"]].to_numpy(),
            res_b.observed_trajectories[["x", "y"]].to_numpy(),
        )
        np.testing.assert_allclose(
            res_a.ground_truth[1].true_positions,
            res_b.ground_truth[1].true_positions,
        )

        # Re-simulating track 2 in isolation with its recorded seed matches.
        track2_gt = res_a.ground_truth[1]
        single_cfg = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.4),
            num_trajectories=1,
            num_observations=25,
            dt=0.1,
            localization_noise_std=0.03,
            seed=track2_gt.seed,
        )
        single_res = simulate_trajectory(single_cfg, track_id=track2_gt.track_id)
        np.testing.assert_allclose(
            single_res.ground_truth[0].true_positions,
            track2_gt.true_positions,
        )

    def test_schema_compatibility_and_ground_truth_separation(self) -> None:
        switching_params = SwitchingParams(
            states=(
                SwitchingStateSpec(
                    name="diffusive",
                    motion_type=MOTION_BROWNIAN,
                    params=BrownianParams(diffusion_coefficient=0.3),
                ),
                SwitchingStateSpec(
                    name="directed",
                    motion_type=MOTION_DIRECTED,
                    params=DirectedParams(
                        diffusion_coefficient=0.05,
                        velocity=2.0,
                        direction_angle=0.25,
                    ),
                ),
            ),
            transition_matrix=((0.85, 0.15), (0.2, 0.8)),
        )
        cfg = SimulationConfig(
            motion_model=MOTION_SWITCHING,
            params=switching_params,
            num_trajectories=2,
            num_observations=30,
            dt=0.05,
            localization_noise_std=0.05,
            seed=77,
        )
        result = simulate_trajectories(cfg)

        # Observed table contains strictly Phase 1 columns without leaked labels.
        self.assertEqual(
            list(result.observed_trajectories.columns),
            [*REQUIRED_COLUMNS, "time"],
        )
        self.assertEqual(result.dataset.report.num_tracks, 2)
        self.assertEqual(result.dataset.report.num_observations, 60)

        # Exported CSV loads cleanly through Phase 1 loader, separate from ground truth.
        with tempfile.TemporaryDirectory() as tmpdir:
            written = result.export(Path(tmpdir))
            loaded = load_trajectory_csv(written["trajectories_csv"])
            self.assertEqual(loaded.report.num_tracks, 2)
            self.assertEqual(loaded.report.num_observations, 60)

            gt_payload = json.loads(
                written["ground_truth_json"].read_text(encoding="utf-8")
            )
            self.assertEqual(gt_payload["num_tracks"], 2)
            self.assertEqual(
                len(gt_payload["tracks"][0]["state_labels"]),
                30,
            )

    def test_localization_noise_separation(self) -> None:
        cfg_noiseless = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.5),
            num_observations=20,
            dt=0.1,
            localization_noise_std=0.0,
            seed=99,
        )
        res_noiseless = simulate_trajectory(cfg_noiseless)
        np.testing.assert_allclose(
            res_noiseless.observed_trajectories[["x", "y"]].to_numpy(),
            res_noiseless.ground_truth[0].true_positions,
        )

        cfg_noisy = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=0.5),
            num_observations=20,
            dt=0.1,
            localization_noise_std=0.1,
            seed=99,
        )
        res_noisy = simulate_trajectory(cfg_noisy)
        self.assertFalse(
            np.allclose(
                res_noisy.observed_trajectories[["x", "y"]].to_numpy(),
                res_noisy.ground_truth[0].true_positions,
            )
        )


class TestSimulationPhysicalBehavior(unittest.TestCase):
    """Basic statistical/physical consistency checks for all five mechanisms."""

    def test_brownian_step_variance_matches_2Ddt(self) -> None:
        d_coeff = 0.75
        dt = 0.05
        cfg = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=d_coeff),
            num_trajectories=250,
            num_observations=41,
            dt=dt,
            seed=11,
        )
        res = simulate_trajectories(cfg)
        steps = np.concatenate(
            [np.diff(gt.true_positions, axis=0) for gt in res.ground_truth],
            axis=0,
        )
        expected_var = 2.0 * d_coeff * dt
        empirical_var_x = float(np.var(steps[:, 0], ddof=1))
        empirical_var_y = float(np.var(steps[:, 1], ddof=1))
        self.assertAlmostEqual(empirical_var_x, expected_var, delta=0.12 * expected_var)
        self.assertAlmostEqual(empirical_var_y, expected_var, delta=0.12 * expected_var)

    def test_directed_drift_matches_expected_displacement(self) -> None:
        velocity = 2.5
        angle = math.pi / 4.0
        dt = 0.1
        n_obs = 51
        total_time = (n_obs - 1) * dt
        cfg = SimulationConfig(
            motion_model=MOTION_DIRECTED,
            params=DirectedParams(
                diffusion_coefficient=0.05,
                velocity=velocity,
                direction_angle=angle,
            ),
            num_trajectories=200,
            num_observations=n_obs,
            dt=dt,
            seed=22,
        )
        res = simulate_trajectories(cfg)
        final_positions = np.array(
            [gt.true_positions[-1] for gt in res.ground_truth]
        )
        mean_final = np.mean(final_positions, axis=0)
        expected_final = np.array(
            [
                velocity * math.cos(angle) * total_time,
                velocity * math.sin(angle) * total_time,
            ]
        )
        np.testing.assert_allclose(mean_final, expected_final, atol=0.35)

    def test_confined_ou_stationary_scale(self) -> None:
        d_coeff = 0.5
        kappa = 4.0
        center = (2.0, -1.0)
        cfg = SimulationConfig(
            motion_model=MOTION_CONFINED,
            params=ConfinedParams(
                diffusion_coefficient=d_coeff,
                confinement_strength=kappa,
                confinement_center=center,
            ),
            num_trajectories=200,
            num_observations=60,
            dt=0.1,
            initial_position=center,
            seed=33,
        )
        res = simulate_trajectories(cfg)
        late_positions = np.concatenate(
            [gt.true_positions[30:] for gt in res.ground_truth],
            axis=0,
        )
        expected_var = d_coeff / kappa
        np.testing.assert_allclose(np.mean(late_positions, axis=0), center, atol=0.1)
        self.assertAlmostEqual(
            float(np.var(late_positions[:, 0])), expected_var, delta=0.03
        )

    def test_ctrw_subdiffusion_pauses_and_mechanism_label(self) -> None:
        cfg = SimulationConfig(
            motion_model=MOTION_SUBDIFFUSION_CTRW,
            params=CTRWSubdiffusionParams(
                waiting_time_exponent=0.5,
                min_waiting_time=0.25,
                jump_scale=0.15,
            ),
            num_trajectories=10,
            num_observations=40,
            dt=0.05,
            seed=44,
        )
        res = simulate_trajectories(cfg)
        gt = res.ground_truth[0]
        self.assertEqual(gt.subdiffusion_mechanism, "CTRW")
        self.assertIn("num_jumps", gt.realized_details)
        # Because min_waiting_time (0.25) > dt (0.05), zero-step pauses must occur.
        step_norms = np.linalg.norm(np.diff(gt.true_positions, axis=0), axis=1)
        self.assertTrue(np.any(step_norms == 0.0))

    def test_switching_deterministic_transitions_and_mixed_dataset(self) -> None:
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
                        diffusion_coefficient=0.0,
                        velocity=3.0,
                        direction_angle=0.0,
                    ),
                ),
            ),
            transition_matrix=((0.0, 1.0), (0.0, 1.0)),
            initial_probabilities=(1.0, 0.0),
        )
        cfg = SimulationConfig(
            motion_model=MOTION_SWITCHING,
            params=switching_params,
            num_trajectories=1,
            num_observations=5,
            dt=0.1,
            seed=55,
        )
        res = simulate_trajectory(cfg)
        gt = res.ground_truth[0]
        self.assertEqual(
            gt.state_labels,
            ("diffusive", "directed", "directed", "directed", "directed"),
        )
        # Steps 1->2, 2->3, 3->4 occur in pure deterministic directed state (dx = 0.3).
        dx_steps = np.diff(gt.true_positions[:, 0])
        np.testing.assert_allclose(dx_steps[1:], [0.3, 0.3, 0.3])

        mixed = simulate_mixed_dataset(
            [
                SimulationConfig(
                    motion_model=MOTION_BROWNIAN,
                    params=BrownianParams(diffusion_coefficient=0.2),
                    num_trajectories=2,
                    num_observations=10,
                    dt=0.1,
                    seed=1,
                ),
                cfg,
            ]
        )
        self.assertEqual(mixed.dataset.report.num_tracks, 3)


if __name__ == "__main__":
    unittest.main()
