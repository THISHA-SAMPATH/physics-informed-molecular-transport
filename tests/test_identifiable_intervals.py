"""Tests for the identifiability-aware interval method (Milestone 11)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

import numpy as np

from src.evaluation.profile_robust import profile_interval_robust
from src.physics.gaussian_models import (MechanisticFitConfig, TrackIncrements, brownian_covariance, fit_brownian,
                                         fit_directed, gaussian_loglik, increments_from_track)
from src.simulation.models import apply_localization_noise, simulate_directed
from src.uncertainty.identifiable_intervals import (IntervalSpec, TrackLikelihood, categorise, fit,
                                                    gaussian_loglik_reml, profile_identifiable)

DT = 0.05
FIX = Path(__file__).parent / "fixtures"


def _track(n, d, sigma, v, rng):
    pos = simulate_directed(num_observations=n, dt=DT, diffusion_coefficient=d, velocity=v, direction_angle=0.4,
                            initial_position=(0.0, 0.0), rng=rng)
    obs = apply_localization_noise(pos, sigma, rng) if sigma > 0 else pos
    f = np.arange(n)
    return increments_from_track(f, obs[:, 0], obs[:, 1], f * DT)


def _fixture(name):
    d = json.loads((FIX / name).read_text())
    i = d["increments"]
    inc = TrackIncrements(dx=np.array(i["dx"]), dy=np.array(i["dy"]), delta=np.array(i["delta"]),
                          gaps=np.array(i["gaps"]), tau=np.array(i["tau"]))
    return inc, d


class TestRemlLikelihood(unittest.TestCase):
    def test_ml_branch_equals_project_likelihood(self) -> None:
        inc = _track(20, 0.3, 0.02, 1.0, np.random.default_rng(1))
        cov = brownian_covariance(inc, 0.3, 0.02)
        design = inc.delta.reshape(-1, 1)
        ref = gaussian_loglik(cov, (inc.dx, inc.dy), design)[0]
        self.assertAlmostEqual(gaussian_loglik_reml(cov, (inc.dx, inc.dy), design, reml=False), ref, places=9)
        self.assertAlmostEqual(gaussian_loglik_reml(cov, (inc.dx, inc.dy), None, reml=True),
                               gaussian_loglik(cov, (inc.dx, inc.dy))[0], places=9)

    def test_reml_equals_likelihood_of_error_contrasts(self) -> None:
        """REML = density of the m-1 contrasts orthogonal to the design (up to the Harville constant)."""
        inc = _track(8, 0.3, 0.05, 2.0, np.random.default_rng(2))
        cov = brownian_covariance(inc, 0.3, 0.05)
        h = inc.delta.reshape(-1, 1)
        q, _ = np.linalg.qr(np.hstack([h, np.eye(inc.m)[:, : inc.m - 1]]))
        k = q[:, 1:]  # orthonormal basis of the complement of span(h)
        direct = 0.0
        for y in (inc.dx, inc.dy):
            z, s = k.T @ y, k.T @ cov @ k
            sign, ld = np.linalg.slogdet(s)
            direct += -0.5 * ((inc.m - 1) * math.log(2 * math.pi) + ld + float(z @ np.linalg.solve(s, z)))
        self.assertAlmostEqual(gaussian_loglik_reml(cov, (inc.dx, inc.dy), h, reml=True), direct, places=7)


class TestRemlRemovesDriftBias(unittest.TestCase):
    def test_known_sigma_directed_reml_unbiased_ml_biased(self) -> None:
        rng = np.random.default_rng(3)
        n, d, reps = 11, 0.3, 1500
        m = n - 1
        ml, reml = [], []
        for _ in range(reps):
            inc = _track(n, d, 0.0, 1.5, rng)
            resid = np.concatenate([inc.dx - inc.dx.mean(), inc.dy - inc.dy.mean()])
            ml.append(float(resid @ resid) / (4 * m * DT))
            spec = IntervalSpec("directed", reml=True, sigma_mode="known", sigma_ext=1e-5)
            reml.append(math.exp(fit(inc, spec)[0]))
        ml, reml = np.asarray(ml), np.asarray(reml)
        se = reml.std(ddof=1) / math.sqrt(reps)
        self.assertLess(abs(reml.mean() - d), 4 * se)
        self.assertAlmostEqual(float(np.mean(reml / ml)), m / (m - 1), places=3)


class TestEquivalenceWithRobustProfiler(unittest.TestCase):
    def test_plain_spec_reproduces_profile_interval_robust(self) -> None:
        for name, model in (("profile_failure_13030047.json", "directed"), ("profile_failure_20030003.json", "brownian")):
            inc, d = _fixture(name)
            params = d["params"]
            ref = profile_interval_robust(inc, model, params, MechanisticFitConfig())
            spec = IntervalSpec(model, reml=False, sigma_mode="free")
            out = profile_identifiable(inc, spec, psi_hat=math.log(params["D"]),
                                       nuis_hat=np.array([math.log(params["sigma"])]))
            self.assertEqual((out.lower_status, out.upper_status), (ref.lower_status, ref.upper_status))
            self.assertAlmostEqual(out.lower, ref.lower, delta=1e-5)
            self.assertAlmostEqual(out.upper, ref.upper, delta=1e-5)


class TestSpecAndCategories(unittest.TestCase):
    def test_categories(self) -> None:
        self.assertEqual(categorise("crossed", "crossed"), "identified")
        self.assertEqual(categorise("open_at_bound", "crossed"), "bounded_one_side")
        self.assertEqual(categorise("open_at_bound", "open_at_bound"), "not_identified")
        self.assertEqual(categorise("failed", "crossed"), "not_computable")

    def test_spec_validation(self) -> None:
        with self.assertRaises(ValueError):
            IntervalSpec("directed", sigma_mode="known")
        with self.assertRaises(NotImplementedError):
            IntervalSpec("confined", blur_r=0.1, frame_interval=0.01)
        with self.assertRaises(ValueError):
            IntervalSpec("brownian", blur_r=0.1)

    def test_ground_truth_free_and_external_sigma_penalty(self) -> None:
        inc = _track(30, 0.3, 0.03, 0.0, np.random.default_rng(4))
        a = TrackLikelihood(inc, IntervalSpec("brownian", reml=False, sigma_mode="free"))
        b = TrackLikelihood(inc, IntervalSpec("brownian", reml=False, sigma_mode="external", sigma_ext=0.03))
        th = np.array([math.log(0.03)])
        self.assertAlmostEqual(a(math.log(0.3), th), b(math.log(0.3), th), places=10)  # zero penalty at sigma_ext
        th2 = np.array([math.log(0.06)])
        self.assertLess(b(math.log(0.3), th2), a(math.log(0.3), th2))

    def test_fit_matches_project_fitters_without_reml(self) -> None:
        inc = _track(40, 0.3, 0.03, 1.0, np.random.default_rng(5))
        for model, f in (("brownian", fit_brownian), ("directed", fit_directed)):
            psi, l, _ = fit(inc, IntervalSpec(model, reml=False))
            ref = f(inc, MechanisticFitConfig())
            self.assertGreaterEqual(l, ref.loglik - 1e-6)
            self.assertAlmostEqual(psi, math.log(ref.params["D"]), delta=2e-3)


if __name__ == "__main__":
    unittest.main()
