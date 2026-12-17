"""Mathematical and sanity tests for src/physics (mechanistic likelihood features)."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    MechanisticInputError,
    brownian_covariance,
    fit_brownian,
    fit_confined,
    fit_directed,
    gaussian_loglik,
    increments_from_track,
    noise_matrix,
    ou_increment_moments,
    ou_position_covariance,
)
from src.physics.hmm_models import _two_state_power, forward_backward, switching_log_emission
from src.physics.mechanistic_features import (
    MLF_FEATURE_COLUMNS,
    extract_mechanistic_features,
    features_from_fits,
    fit_track,
)
from src.simulation import (
    BrownianParams,
    ConfinedParams,
    DirectedParams,
    SimulationConfig,
    SwitchingParams,
    SwitchingStateSpec,
    simulate_trajectory,
)

DT = 0.05


def _sim(model: str, params, n: int, noise: float, seed: int) -> tuple[pd.DataFrame, tuple | None]:
    cfg = SimulationConfig(model, params, n, DT, localization_noise_std=noise, seed=seed,
                           coordinate_units="um", time_units="s")
    res = simulate_trajectory(cfg, track_id=1)
    return res.observed_trajectories, res.ground_truth[0].state_labels


def _inc(df: pd.DataFrame):
    return increments_from_track(df.frame.values, df.x.values, df.y.values, df.time.values)


def _difference_matrix(n: int) -> np.ndarray:
    a = np.zeros((n - 1, n))
    a[np.arange(n - 1), np.arange(n - 1)] = -1.0
    a[np.arange(n - 1), np.arange(1, n)] = 1.0
    return a


class TestCovarianceAlgebra(unittest.TestCase):
    def test_noise_matrix_is_difference_gram(self) -> None:
        a = _difference_matrix(7)
        np.testing.assert_array_equal(noise_matrix(6), a @ a.T)

    def test_brownian_covariance_matches_position_covariance_with_gaps(self) -> None:
        frames = np.array([0, 1, 3, 4, 7, 8])
        tau = frames * DT
        inc = increments_from_track(frames, np.zeros(6), np.zeros(6), tau)
        d, s = 0.3, 0.04
        tj, tk = np.meshgrid(tau, tau, indexing="ij")
        pos_cov = 2 * d * np.minimum(tj, tk) + s * s * np.eye(6)
        a = _difference_matrix(6)
        np.testing.assert_allclose(brownian_covariance(inc, d, s), a @ pos_cov @ a.T, atol=1e-14)

    def test_ou_covariance_limits(self) -> None:
        tau = np.arange(8) * DT
        tj, tk = np.meshgrid(tau, tau, indexing="ij")
        np.testing.assert_allclose(ou_position_covariance(tau, 0.3, 1e-9), 2 * 0.3 * np.minimum(tj, tk), rtol=1e-6, atol=1e-12)
        kappa, d = 4.0, 0.3
        one_step = ou_position_covariance(np.array([0.0, DT]), d, kappa)[1, 1]
        self.assertAlmostEqual(one_step, (d / kappa) * (-math.expm1(-2 * kappa * DT)), places=15)
        long_tau = np.array([0.0, 100.0])
        self.assertAlmostEqual(ou_position_covariance(long_tau, d, kappa)[1, 1], d / kappa, places=12)

    def test_ou_increment_moments_equal_differenced_positions(self) -> None:
        frames = np.array([0, 1, 2, 5, 6])
        tau = frames * DT
        inc = increments_from_track(frames, np.zeros(5), np.zeros(5), tau)
        cov, h = ou_increment_moments(inc, 0.2, 3.0, 0.03)
        a = _difference_matrix(5)
        expected = a @ (ou_position_covariance(tau, 0.2, 3.0) + 0.03**2 * np.eye(5)) @ a.T
        np.testing.assert_allclose(cov, expected, atol=1e-14)
        np.testing.assert_allclose(h.ravel(), a @ np.exp(-3.0 * tau), atol=1e-15)

    def test_gaussian_loglik_matches_scipy_and_gls(self) -> None:
        rng = np.random.default_rng(0)
        m = 9
        q = rng.normal(size=(m, m))
        cov = q @ q.T + m * np.eye(m)
        xs, ys = rng.normal(size=m), rng.normal(size=m)
        ll, _ = gaussian_loglik(cov, (xs, ys))
        ref = multivariate_normal(np.zeros(m), cov).logpdf(xs) + multivariate_normal(np.zeros(m), cov).logpdf(ys)
        self.assertAlmostEqual(ll, ref, places=9)
        design = rng.normal(size=(m, 1))
        ll_p, betas = gaussian_loglik(cov, (xs,), design)
        ci = np.linalg.inv(cov)
        beta = float(((design.T @ ci @ xs) / (design.T @ ci @ design)).item())
        self.assertAlmostEqual(float(betas[0][0]), beta, places=10)
        self.assertAlmostEqual(ll_p, multivariate_normal(design.ravel() * beta, cov).logpdf(xs), places=9)
        self.assertEqual(gaussian_loglik(-np.eye(3), (np.zeros(3),))[0], -math.inf)


class TestParameterRecovery(unittest.TestCase):
    """Long tracks with known ground truth (sanity, not a precision benchmark)."""

    def test_brownian_recovers_d_and_sigma(self) -> None:
        df, _ = _sim("brownian", BrownianParams(0.3), 600, 0.05, 1)
        fit = fit_brownian(_inc(df), MechanisticFitConfig())
        self.assertAlmostEqual(fit.params["D"], 0.3, delta=0.06)
        self.assertAlmostEqual(fit.params["sigma"], 0.05, delta=0.015)

    def test_directed_recovers_velocity(self) -> None:
        df, _ = _sim("directed", DirectedParams(0.1, 1.0, 0.7), 500, 0.03, 2)
        fit = fit_directed(_inc(df), MechanisticFitConfig())
        vx, vy = fit.params["v"]
        self.assertAlmostEqual(vx, math.cos(0.7), delta=0.25)
        self.assertAlmostEqual(vy, math.sin(0.7), delta=0.25)

    def test_confined_recovers_kappa(self) -> None:
        df, _ = _sim("confined", ConfinedParams(0.3, 4.0, (0.0, 0.0)), 600, 0.02, 3)
        fit = fit_confined(_inc(df), MechanisticFitConfig())
        self.assertAlmostEqual(fit.params["kappa"], 4.0, delta=1.5)
        self.assertAlmostEqual(fit.params["D"], 0.3, delta=0.08)

    def test_noise_unaware_fixes_sigma(self) -> None:
        df, _ = _sim("brownian", BrownianParams(0.3), 200, 0.05, 4)
        cfg = MechanisticFitConfig(noise_aware=False)
        fit = fit_brownian(_inc(df), cfg)
        self.assertEqual(fit.params["sigma"], cfg.sigma_bounds[0])
        self.assertEqual(fit.n_params, 1)

    def test_bic_selects_generating_model_on_long_tracks(self) -> None:
        cases = [
            ("brownian", BrownianParams(0.3), "brownian"),
            ("directed", DirectedParams(0.1, 1.0, 0.3), "directed"),
            ("confined", ConfinedParams(0.3, 5.0, (0.0, 0.0)), "confined"),
        ]
        for model, params, expected in cases:
            df, _ = _sim(model, params, 400, 0.02, 7)
            tf = fit_track(1, df.frame.values, df.x.values, df.y.values, df.time.values)
            self.assertEqual(tf.bic_prediction(), expected, msg=model)


class TestHiddenMarkov(unittest.TestCase):
    def test_matrix_power_closed_form(self) -> None:
        p = np.array([[0.9, 0.1], [0.3, 0.7]])
        for g in (1, 2, 5, 17):
            np.testing.assert_allclose(np.array(_two_state_power(0.1, 0.3, g)).reshape(2, 2), np.linalg.matrix_power(p, g), atol=1e-14)

    def test_forward_backward_matches_brute_force(self) -> None:
        rng = np.random.default_rng(5)
        m = 6
        log_em = rng.normal(size=(m, 2))
        gaps = np.array([1, 2, 1, 3, 1, 1])
        p01, p10 = 0.2, 0.35
        total, post1 = 0.0, np.zeros(m)
        for path in itertools.product((0, 1), repeat=m):
            w = 0.5 * math.exp(log_em[0, path[0]])
            for k in range(1, m):
                t = np.array(_two_state_power(p01, p10, int(gaps[k - 1]))).reshape(2, 2)
                w *= t[path[k - 1], path[k]] * math.exp(log_em[k, path[k]])
            total += w
            post1 += w * np.array(path)
        fb = forward_backward(log_em, gaps, p01, p10)
        self.assertAlmostEqual(fb.loglik, math.log(total), places=10)
        np.testing.assert_allclose(fb.posterior_state1, post1 / total, atol=1e-10)

    def test_switching_state_decoding_on_long_track(self) -> None:
        params = SwitchingParams(
            (SwitchingStateSpec("diffusive", "brownian", BrownianParams(0.2)),
             SwitchingStateSpec("directed", "directed", DirectedParams(0.05, 1.5, 0.4))),
            ((0.95, 0.05), (0.05, 0.95)), None)
        df, labels = _sim("switching", params, 600, 0.02, 11)
        tf = fit_track(1, df.frame.values, df.x.values, df.y.values, df.time.values)
        pred = tf.switching_posterior > 0.5
        truth = np.array([lab == "directed" for lab in labels[:-1]])  # label k governs step k -> k+1
        self.assertGreater(float(np.mean(pred == truth)), 0.85)

    def test_emission_shapes(self) -> None:
        df, _ = _sim("brownian", BrownianParams(0.3), 20, 0.02, 1)
        self.assertEqual(switching_log_emission(_inc(df), 0.1, 0.2, (0.0, 0.0), 0.02).shape, (19, 2))


class TestFeatures(unittest.TestCase):
    def setUp(self) -> None:
        frames = []
        specs = [
            ("brownian", BrownianParams(0.3)),
            ("directed", DirectedParams(0.08, 1.0, 1.0)),
            ("confined", ConfinedParams(0.3, 4.0, (0.0, 0.0))),
        ]
        for i, (model, params) in enumerate(specs):
            df, _ = _sim(model, params, 45, 0.025, 20 + i)
            frames.append(df.assign(track_id=i + 1))
        self.obs = pd.concat(frames, ignore_index=True)

    def test_spatial_scale_invariance(self) -> None:
        base = extract_mechanistic_features(self.obs)
        scaled = extract_mechanistic_features(self.obs.assign(x=self.obs.x * 3.0, y=self.obs.y * 3.0))
        for col in MLF_FEATURE_COLUMNS:
            np.testing.assert_allclose(scaled[col], base[col], atol=2e-3, err_msg=col)

    def test_no_ground_truth_used_and_deterministic(self) -> None:
        leaky = self.obs.assign(motion_model="brownian", diffusion_coefficient=9.9)
        a = extract_mechanistic_features(self.obs)
        b = extract_mechanistic_features(leaky, n_jobs=2)
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse({"motion_model", "diffusion_coefficient"} & set(a.columns))

    def test_features_dimensionless_and_finite(self) -> None:
        feats = extract_mechanistic_features(self.obs)
        self.assertTrue(np.all(np.isfinite(feats[list(MLF_FEATURE_COLUMNS)].to_numpy(dtype=float))))
        self.assertTrue(all(c.startswith(("mlf_", "diag_", "track_id")) for c in feats.columns))

    def test_missing_frames_supported(self) -> None:
        g = self.obs[self.obs.track_id == 1]
        g = g[~g.frame.isin([3, 4, 10, 20, 21, 22])]
        row = features_from_fits(fit_track(1, g.frame.values, g.x.values, g.y.values, g.time.values))
        self.assertEqual(row["mlf_num_increments"], len(g) - 1)
        self.assertTrue(math.isfinite(row["mlf_dll_directed"]))


class TestInputValidation(unittest.TestCase):
    def test_invalid_tracks_rejected(self) -> None:
        with self.assertRaises(MechanisticInputError):
            increments_from_track([0, 1], [0, 1], [0, 1], [0, 0.05])
        with self.assertRaises(MechanisticInputError):
            increments_from_track([0, 2, 1], [0, 1, 2], [0, 1, 2], [0, 0.1, 0.05])
        with self.assertRaises(MechanisticInputError):
            increments_from_track([0, 1, 2], [0, math.nan, 2], [0, 1, 2], [0, 0.05, 0.1])
        with self.assertRaises(MechanisticInputError):
            extract_mechanistic_features(pd.DataFrame({"track_id": [1], "frame": [0], "x": [0.0], "y": [0.0]}))

    def test_short_track_reported_not_raised(self) -> None:
        df = pd.DataFrame({"track_id": [1, 1], "frame": [0, 1], "x": [0.0, 0.1], "y": [0.0, 0.1], "time": [0.0, 0.05]})
        out = extract_mechanistic_features(df)
        self.assertIn("diag_error", out.columns)
        self.assertTrue(math.isnan(out.loc[0, "mlf_dll_directed"]))

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            MechanisticFitConfig(d_bounds=(1.0, 0.5))
        with self.assertRaises(ValueError):
            MechanisticFitConfig(p_bounds=(1e-4, 0.9))


if __name__ == "__main__":
    unittest.main()
