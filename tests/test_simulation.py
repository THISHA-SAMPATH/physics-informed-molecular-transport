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
from src.features import compute_ensemble_msd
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
    apply_localization_noise,
    simulate_brownian,
    simulate_confined_ou,
    simulate_directed,
    simulate_mixed_dataset,
    simulate_subdiffusion_ctrw,
    simulate_switching,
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


class TestMathematicalValidation(unittest.TestCase):
    """Rigorous statistical and mathematical validation of all 5 motion models."""

    def test_brownian_component_and_radial_second_moments_and_dt_invariance(self) -> None:
        d_coeff = 0.65
        dt_coarse = 0.1
        n_tracks = 400
        n_obs = 51  # 50 steps -> 20,000 independent 2D steps; T = 5.0 s
        cfg = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=d_coeff),
            num_trajectories=n_tracks,
            num_observations=n_obs,
            dt=dt_coarse,
            seed=1001,
        )
        res = simulate_trajectories(cfg)
        steps = np.concatenate(
            [np.diff(gt.true_positions, axis=0) for gt in res.ground_truth],
            axis=0,
        )
        n_steps = len(steps)

        expected_axis_var = 2.0 * d_coeff * dt_coarse
        expected_r2 = 4.0 * d_coeff * dt_coarse
        mean_dx = float(np.mean(steps[:, 0]))
        mean_dy = float(np.mean(steps[:, 1]))
        mean_dx2 = float(np.mean(steps[:, 0] ** 2))
        mean_dy2 = float(np.mean(steps[:, 1] ** 2))
        mean_dr2 = float(np.mean(np.sum(steps ** 2, axis=1)))

        # Statistically justified 5-sigma tolerances:
        # SE(mean_dx) = sqrt(2*D*dt / N); SE(dx^2) = 2*D*dt * sqrt(2/N); SE(dr^2) = 4*D*dt / sqrt(N)
        se_mean = math.sqrt(expected_axis_var / n_steps)
        se_axis2 = expected_axis_var * math.sqrt(2.0 / n_steps)
        se_r2 = expected_r2 / math.sqrt(n_steps)
        self.assertAlmostEqual(mean_dx, 0.0, delta=5.0 * se_mean)
        self.assertAlmostEqual(mean_dy, 0.0, delta=5.0 * se_mean)
        self.assertAlmostEqual(mean_dx2, expected_axis_var, delta=5.0 * se_axis2)
        self.assertAlmostEqual(mean_dy2, expected_axis_var, delta=5.0 * se_axis2)
        self.assertAlmostEqual(mean_dr2, expected_r2, delta=5.0 * se_r2)

        # Verify time-step refinement invariance over fixed horizon T = 1.0 s:
        # Compare independent coarse (dt=0.1, 11 obs) and fine (dt=0.025, 41 obs)
        # ensembles of 1500 trajectories each against E[||r(T)-r(0)||^2] = 4*D*T.
        total_t = 1.0
        n_ensemble = 1500
        rng_coarse = np.random.default_rng(1002)
        rng_fine = np.random.default_rng(1003)

        final_r2_coarse = np.empty(n_ensemble, dtype=np.float64)
        final_r2_fine = np.empty(n_ensemble, dtype=np.float64)
        for i in range(n_ensemble):
            pos_coarse = simulate_brownian(
                num_observations=11,
                dt=0.1,
                diffusion_coefficient=d_coeff,
                initial_position=(0.0, 0.0),
                rng=rng_coarse,
            )
            diff_coarse = pos_coarse[-1] - pos_coarse[0]
            final_r2_coarse[i] = float(diff_coarse[0] ** 2 + diff_coarse[1] ** 2)

            pos_fine = simulate_brownian(
                num_observations=41,
                dt=0.025,
                diffusion_coefficient=d_coeff,
                initial_position=(0.0, 0.0),
                rng=rng_fine,
            )
            diff_fine = pos_fine[-1] - pos_fine[0]
            final_r2_fine[i] = float(diff_fine[0] ** 2 + diff_fine[1] ** 2)

        expected_total_r2 = 4.0 * d_coeff * total_t
        se_total_r2 = expected_total_r2 / math.sqrt(n_ensemble)
        mean_coarse = float(np.mean(final_r2_coarse))
        mean_fine = float(np.mean(final_r2_fine))

        self.assertAlmostEqual(mean_coarse, expected_total_r2, delta=5.0 * se_total_r2)
        self.assertAlmostEqual(mean_fine, expected_total_r2, delta=5.0 * se_total_r2)
        self.assertAlmostEqual(
            mean_coarse, mean_fine, delta=5.0 * math.sqrt(2.0) * se_total_r2
        )

    def test_directed_drift_scaling_angle_and_diffusion_variance(self) -> None:
        d_coeff = 0.25
        velocity = 1.8
        angle = 2.0 * math.pi / 3.0  # 120 deg -> negative cos, positive sin
        dt = 0.05
        n_tracks = 350
        n_obs = 41
        cfg = SimulationConfig(
            motion_model=MOTION_DIRECTED,
            params=DirectedParams(
                diffusion_coefficient=d_coeff,
                velocity=velocity,
                direction_angle=angle,
            ),
            num_trajectories=n_tracks,
            num_observations=n_obs,
            dt=dt,
            seed=2001,
        )
        res = simulate_trajectories(cfg)
        steps = np.concatenate(
            [np.diff(gt.true_positions, axis=0) for gt in res.ground_truth],
            axis=0,
        )
        n_steps = len(steps)

        expected_step = np.array(
            [velocity * math.cos(angle) * dt, velocity * math.sin(angle) * dt]
        )
        expected_axis_var = 2.0 * d_coeff * dt
        se_mean = math.sqrt(expected_axis_var / n_steps)
        se_var = expected_axis_var * math.sqrt(2.0 / n_steps)

        mean_step = np.mean(steps, axis=0)
        self.assertAlmostEqual(float(mean_step[0]), float(expected_step[0]), delta=5.0 * se_mean)
        self.assertAlmostEqual(float(mean_step[1]), float(expected_step[1]), delta=5.0 * se_mean)
        self.assertAlmostEqual(
            float(np.var(steps[:, 0], ddof=1)), expected_axis_var, delta=5.0 * se_var
        )
        self.assertAlmostEqual(
            float(np.var(steps[:, 1], ddof=1)), expected_axis_var, delta=5.0 * se_var
        )

        # Verify total drift magnitude scales linearly with v*t and ensemble MSD matches 4Dt + (vt)^2.
        ens_msd = compute_ensemble_msd(res.dataset, max_lag=10)
        taus = ens_msd.lag_time
        expected_msd = 4.0 * d_coeff * taus + (velocity * taus) ** 2
        np.testing.assert_allclose(ens_msd.msd, expected_msd, rtol=0.08)

        # Zero-diffusion pure drift edge case must be exact.
        pure_pos = simulate_directed(
            num_observations=5,
            dt=0.1,
            diffusion_coefficient=0.0,
            velocity=2.0,
            direction_angle=angle,
            initial_position=(1.0, -2.0),
            rng=np.random.default_rng(1),
        )
        expected_end = np.array(
            [1.0 + 2.0 * math.cos(angle) * 0.4, -2.0 + 2.0 * math.sin(angle) * 0.4]
        )
        np.testing.assert_allclose(pure_pos[-1], expected_end, atol=1e-12)

    def test_confined_ou_exact_transition_variance_and_relaxation(self) -> None:
        d_coeff = 0.5
        kappa = 3.0
        dt = 0.1
        center = (2.0, -1.5)
        initial_pos = (5.0, 2.5)  # Deliberately off-center deterministic start
        n_tracks = 1500
        n_obs = 25

        rng = np.random.default_rng(3001)
        all_pos = np.empty((n_tracks, n_obs, 2), dtype=np.float64)
        for i in range(n_tracks):
            all_pos[i] = simulate_confined_ou(
                num_observations=n_obs,
                dt=dt,
                diffusion_coefficient=d_coeff,
                confinement_strength=kappa,
                confinement_center=center,
                initial_position=initial_pos,
                rng=rng,
            )

        decay = math.exp(-kappa * dt)
        expected_eps_var = (d_coeff / kappa) * (-math.expm1(-2.0 * kappa * dt))
        center_arr = np.asarray(center)

        # Verify exact discrete transition residuals r_{t+dt} - mu - e^{-kappa*dt}(r_t - mu)
        dev_curr = all_pos[:, :-1, :] - center_arr
        dev_next = all_pos[:, 1:, :] - center_arr
        eps = dev_next - decay * dev_curr
        eps_flat = eps.reshape(-1, 2)
        n_eps = len(eps_flat)

        se_eps_mean = math.sqrt(expected_eps_var / n_eps)
        se_eps_var = expected_eps_var * math.sqrt(2.0 / n_eps)
        self.assertAlmostEqual(float(np.mean(eps_flat[:, 0])), 0.0, delta=5.0 * se_eps_mean)
        self.assertAlmostEqual(float(np.mean(eps_flat[:, 1])), 0.0, delta=5.0 * se_eps_mean)
        self.assertAlmostEqual(
            float(np.var(eps_flat[:, 0], ddof=1)), expected_eps_var, delta=5.0 * se_eps_var
        )
        self.assertAlmostEqual(
            float(np.var(eps_flat[:, 1], ddof=1)), expected_eps_var, delta=5.0 * se_eps_var
        )

        # Verify exponential mean relaxation and deterministic-init variance growth over time.
        for frame_idx in (1, 3, 10, 24):
            t_val = frame_idx * dt
            expected_mean = center_arr + math.exp(-kappa * t_val) * (
                np.asarray(initial_pos) - center_arr
            )
            expected_var_t = (d_coeff / kappa) * (-math.expm1(-2.0 * kappa * t_val))
            sample_mean = np.mean(all_pos[:, frame_idx, :], axis=0)
            sample_var_x = float(np.var(all_pos[:, frame_idx, 0], ddof=1))

            se_mean_t = math.sqrt(expected_var_t / n_tracks)
            se_var_t = expected_var_t * math.sqrt(2.0 / n_tracks)
            self.assertAlmostEqual(
                float(sample_mean[0]), float(expected_mean[0]), delta=5.0 * se_mean_t
            )
            self.assertAlmostEqual(
                float(sample_mean[1]), float(expected_mean[1]), delta=5.0 * se_mean_t
            )
            self.assertAlmostEqual(sample_var_x, expected_var_t, delta=5.0 * se_var_t)

    def test_ctrw_pareto_survival_subframe_jumps_and_moment_identity(self) -> None:
        # 1) Verify zero-jump probability matches Pareto survival P(tau_1 > T) = (tau_0 / T)^alpha
        alpha = 0.65
        tau_0 = 0.2
        dt = 0.1
        n_obs = 11  # T_max = 1.0 s -> exact P(num_jumps == 0) = (0.2 / 1.0)^0.65
        t_max = (n_obs - 1) * dt
        expected_p_zero = (tau_0 / t_max) ** alpha

        n_trials = 2500
        rng = np.random.default_rng(4001)
        zero_jump_count = 0
        has_exact_stationary_step = False
        for _ in range(n_trials):
            pos, n_jumps = simulate_subdiffusion_ctrw(
                num_observations=n_obs,
                dt=dt,
                waiting_time_exponent=alpha,
                min_waiting_time=tau_0,
                jump_scale=0.15,
                initial_position=(0.0, 0.0),
                rng=rng,
            )
            if n_jumps == 0:
                zero_jump_count += 1
                np.testing.assert_allclose(pos, 0.0)
            else:
                step_norms = np.linalg.norm(np.diff(pos, axis=0), axis=1)
                if np.any(step_norms == 0.0):
                    has_exact_stationary_step = True

        empirical_p_zero = zero_jump_count / n_trials
        se_p_zero = math.sqrt(expected_p_zero * (1.0 - expected_p_zero) / n_trials)
        self.assertAlmostEqual(empirical_p_zero, expected_p_zero, delta=5.0 * se_p_zero)
        self.assertTrue(has_exact_stationary_step)

        # 2) Verify sub-frame multiple jumps (tau_0 << dt) and Wald-like second moment:
        #    E[||r(T) - r(0)||^2] = 2 * jump_scale^2 * E[num_jumps]
        jump_scale = 0.12
        rng_sub = np.random.default_rng(4002)
        n_sub = 2000
        sq_disps = np.empty(n_sub, dtype=np.float64)
        jump_counts = np.empty(n_sub, dtype=np.int64)
        for i in range(n_sub):
            pos, nj = simulate_subdiffusion_ctrw(
                num_observations=5,
                dt=0.5,
                waiting_time_exponent=0.7,
                min_waiting_time=0.05,
                jump_scale=jump_scale,
                initial_position=(1.0, -1.0),
                rng=rng_sub,
            )
            d = pos[-1] - pos[0]
            sq_disps[i] = float(d[0] ** 2 + d[1] ** 2)
            jump_counts[i] = nj

        self.assertGreater(float(np.mean(jump_counts)), 4.0)
        expected_msd_end = 2.0 * (jump_scale ** 2) * float(np.mean(jump_counts))
        se_msd_end = float(np.std(sq_disps, ddof=1) / math.sqrt(n_sub))
        self.assertAlmostEqual(
            float(np.mean(sq_disps)), expected_msd_end, delta=5.0 * se_msd_end
        )

        # 3) Single-observation edge case
        pos_one, nj_one = simulate_subdiffusion_ctrw(
            num_observations=1,
            dt=0.1,
            waiting_time_exponent=0.6,
            min_waiting_time=0.05,
            jump_scale=0.1,
            initial_position=(2.0, 3.0),
            rng=np.random.default_rng(1),
        )
        self.assertEqual(pos_one.shape, (1, 2))
        self.assertEqual(nj_one, 0)
        np.testing.assert_allclose(pos_one[0], [2.0, 3.0])

    def test_switching_markov_frequencies_ctmc_conversion_and_step_alignment(self) -> None:
        # 1) Verify CTMC rate conversion matches exact 2-state analytical solution.
        lam, mu, dt = 2.0, 1.0, 0.1
        p_from_rates = transition_matrix_from_rates([[0.0, lam], [mu, 0.0]], dt=dt)
        factor = -math.expm1(-(lam + mu) * dt) / (lam + mu)
        self.assertAlmostEqual(p_from_rates[0][1], lam * factor, places=10)
        self.assertAlmostEqual(p_from_rates[1][0], mu * factor, places=10)
        for row in p_from_rates:
            self.assertAlmostEqual(sum(row), 1.0, places=12)

        # 2) Verify empirical transition frequencies and 3-state (incl. confined) alignment.
        p_mat = ((0.80, 0.20, 0.00), (0.10, 0.70, 0.20), (0.25, 0.00, 0.75))
        switching_params = SwitchingParams(
            states=(
                SwitchingStateSpec(
                    name="diffusive",
                    motion_type=MOTION_BROWNIAN,
                    params=BrownianParams(diffusion_coefficient=0.4),
                ),
                SwitchingStateSpec(
                    name="directed",
                    motion_type=MOTION_DIRECTED,
                    params=DirectedParams(
                        diffusion_coefficient=0.0, velocity=2.0, direction_angle=0.0
                    ),
                ),
                SwitchingStateSpec(
                    name="confined",
                    motion_type=MOTION_CONFINED,
                    params=ConfinedParams(
                        diffusion_coefficient=0.2,
                        confinement_strength=5.0,
                        confinement_center=(0.0, 0.0),
                    ),
                ),
            ),
            transition_matrix=p_mat,
            initial_probabilities=(1.0, 0.0, 0.0),
        )
        rng = np.random.default_rng(5001)
        pos, labels = simulate_switching(
            num_observations=6000,
            dt=dt,
            switching_params=switching_params,
            initial_position=(0.0, 0.0),
            rng=rng,
        )
        self.assertEqual(len(labels), 6000)

        name_to_idx = {"diffusive": 0, "directed": 1, "confined": 2}
        counts = np.zeros((3, 3), dtype=np.int64)
        for a, b in zip(labels[:-1], labels[1:]):
            counts[name_to_idx[a], name_to_idx[b]] += 1

        for i in range(3):
            row_total = int(counts[i].sum())
            self.assertGreater(row_total, 500)
            for j in range(3):
                p_ij = p_mat[i][j]
                emp_p = counts[i, j] / row_total
                if p_ij == 0.0:
                    self.assertEqual(counts[i, j], 0)
                else:
                    se_p = math.sqrt(p_ij * (1.0 - p_ij) / row_total)
                    self.assertAlmostEqual(emp_p, p_ij, delta=5.0 * se_p)

        # Outgoing-step alignment check: label[k] governs displacement pos[k+1] - pos[k].
        steps = np.diff(pos, axis=0)
        directed_mask = np.array([lbl == "directed" for lbl in labels[:-1]])
        directed_steps = steps[directed_mask]
        np.testing.assert_allclose(directed_steps[:, 0], 2.0 * dt, atol=1e-12)
        np.testing.assert_allclose(directed_steps[:, 1], 0.0, atol=1e-12)

        diffusive_mask = np.array([lbl == "diffusive" for lbl in labels[:-1]])
        diff_steps = steps[diffusive_mask]
        expected_diff_var = 2.0 * 0.4 * dt
        se_diff_var = expected_diff_var * math.sqrt(2.0 / len(diff_steps))
        self.assertAlmostEqual(
            float(np.var(diff_steps[:, 0], ddof=1)),
            expected_diff_var,
            delta=5.0 * se_diff_var,
        )

    def test_localization_noise_variance_msd_offset_and_schema_isolation(self) -> None:
        sigma_loc = 0.05
        d_coeff = 0.4
        dt = 0.05
        cfg = SimulationConfig(
            motion_model=MOTION_BROWNIAN,
            params=BrownianParams(diffusion_coefficient=d_coeff),
            num_trajectories=200,
            num_observations=31,
            dt=dt,
            localization_noise_std=sigma_loc,
            seed=6001,
        )
        res = simulate_trajectories(cfg)

        # Observed table must contain strictly observable Phase 1 columns.
        self.assertEqual(
            list(res.observed_trajectories.columns),
            [*REQUIRED_COLUMNS, "time"],
        )

        # Verify empirical per-coordinate error variance matches sigma_loc^2.
        obs_xy = res.observed_trajectories[["x", "y"]].to_numpy()
        true_xy = np.vstack([gt.true_positions for gt in res.ground_truth])
        errors = obs_xy - true_xy
        self.assertFalse(np.allclose(obs_xy, true_xy))

        n_err = len(errors)
        expected_var = sigma_loc ** 2
        se_mean = sigma_loc / math.sqrt(n_err)
        se_var = expected_var * math.sqrt(2.0 / n_err)
        self.assertAlmostEqual(float(np.mean(errors[:, 0])), 0.0, delta=5.0 * se_mean)
        self.assertAlmostEqual(float(np.mean(errors[:, 1])), 0.0, delta=5.0 * se_mean)
        self.assertAlmostEqual(
            float(np.var(errors[:, 0], ddof=1)), expected_var, delta=5.0 * se_var
        )
        self.assertAlmostEqual(
            float(np.var(errors[:, 1], ddof=1)), expected_var, delta=5.0 * se_var
        )

        # Verify lag-1 ensemble MSD increases by 4 * sigma_loc^2 relative to noiseless true MSD.
        ens_obs = compute_ensemble_msd(res.dataset, max_lag=5)
        true_df = res.observed_trajectories.copy()
        true_df[["x", "y"]] = true_xy
        ens_true = compute_ensemble_msd(true_df, max_lag=5)
        msd_diff = ens_obs.msd - ens_true.msd
        np.testing.assert_allclose(msd_diff, 4.0 * expected_var, atol=0.002)

        # Zero-noise apply_localization_noise must return exact copy.
        unchanged = apply_localization_noise(
            true_xy[:10], 0.0, np.random.default_rng(1)
        )
        np.testing.assert_array_equal(unchanged, true_xy[:10])


if __name__ == "__main__":
    unittest.main()
