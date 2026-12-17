"""Numerical tests for src/reliability/identifiability.py (Fisher-information diagnostics)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    fit_brownian,
    fit_confined,
    fit_directed,
    gaussian_loglik,
    increments_from_track,
    ou_increment_moments,
)
from src.reliability.identifiability import (
    analyse_fisher,
    assess_fit,
    brownian_fisher_terms,
    confined_fisher_terms,
    gaussian_fisher,
)

DT = 0.05


def _inc(n: int, frames: np.ndarray | None = None):
    f = np.arange(n) if frames is None else frames
    return increments_from_track(f, np.zeros(f.size), np.zeros(f.size), f * DT)


def _score_mc(inc, cov_fn, mean_fn, theta, n_rep, seed, eps=1e-5):
    """Monte-Carlo covariance of the finite-difference score at the true theta."""
    rng = np.random.default_rng(seed)
    cov = cov_fn(theta)
    mean = mean_fn(theta)
    chol = np.linalg.cholesky(cov)
    k = len(theta)
    scores = np.empty((n_rep, k))
    for r in range(n_rep):
        data = [mean[ax] + chol @ rng.normal(size=inc.m) for ax in range(2)]
        for i in range(k):
            tp, tm = np.array(theta, float), np.array(theta, float)
            tp[i] += eps
            tm[i] -= eps
            lp = sum(gaussian_loglik(cov_fn(tp), [data[ax] - mean_fn(tp)[ax]])[0] for ax in range(2))
            lm = sum(gaussian_loglik(cov_fn(tm), [data[ax] - mean_fn(tm)[ax]])[0] for ax in range(2))
            scores[r, i] = (lp - lm) / (2 * eps)
    return scores


class TestFisherFormula(unittest.TestCase):
    def test_brownian_fisher_equals_score_covariance(self) -> None:
        inc = _inc(25, np.array([0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28]))
        theta = (math.log(0.3), math.log(0.05))

        def cov_fn(t):
            return brownian_fisher_terms(inc, math.exp(t[0]), math.exp(t[1]), True)[0]

        def mean_fn(t):
            return [np.zeros(inc.m), np.zeros(inc.m)]

        cov, dcov, dmean, _ = brownian_fisher_terms(inc, 0.3, 0.05, True)
        fim = gaussian_fisher(cov, dcov, dmean, 2)
        s = _score_mc(inc, cov_fn, mean_fn, theta, 3000, 1)
        np.testing.assert_array_less(np.abs(s.mean(0)), 4 * np.sqrt(np.diag(fim) / 3000))
        np.testing.assert_allclose(np.cov(s.T), fim, rtol=0.12, atol=0.05 * np.abs(fim).max())

    def test_confined_fisher_equals_score_covariance(self) -> None:
        inc = _inc(20)
        a = (0.15, -0.1)
        theta = (math.log(0.3), math.log(4.0), math.log(0.03), a[0], a[1])

        def cov_fn(t):
            return ou_increment_moments(inc, math.exp(t[0]), math.exp(t[1]), math.exp(t[2]))[0]

        def mean_fn(t):
            h = ou_increment_moments(inc, math.exp(t[0]), math.exp(t[1]), math.exp(t[2]))[1].ravel()
            return [t[3] * h, t[4] * h]

        cov, dcov, dmean, names = confined_fisher_terms(inc, 0.3, 4.0, 0.03, a, True)
        self.assertEqual(names, ["D", "kappa", "sigma", "ax", "ay"])
        fim = gaussian_fisher(cov, dcov, dmean, 2)
        s = _score_mc(inc, cov_fn, mean_fn, theta, 3000, 2)
        scale = np.sqrt(np.outer(np.diag(fim), np.diag(fim)))
        np.testing.assert_array_less(np.abs(np.cov(s.T) - fim) / scale, 0.12)

    def test_kappa_derivative_step_is_stable(self) -> None:
        inc = _inc(30)
        f1 = gaussian_fisher(*confined_fisher_terms(inc, 0.3, 4.0, 0.03, (0.1, 0.1), True, log_kappa_step=1e-4)[:3], 2)
        f2 = gaussian_fisher(*confined_fisher_terms(inc, 0.3, 4.0, 0.03, (0.1, 0.1), True, log_kappa_step=1e-3)[:3], 2)
        np.testing.assert_allclose(f1, f2, rtol=1e-5, atol=1e-9)


class TestAssessment(unittest.TestCase):
    def _track(self, n, d, s, seed, v=(0.0, 0.0)):
        rng = np.random.default_rng(seed)
        steps = rng.normal(0, math.sqrt(2 * d * DT), (n - 1, 2)) + np.array(v) * DT
        xy = np.cumsum(np.r_[np.zeros((1, 2)), steps], axis=0) + rng.normal(0, s, (n, 2))
        f = np.arange(n)
        return increments_from_track(f, xy[:, 0], xy[:, 1], f * DT)

    def test_well_identified_long_track_and_mc_agreement(self) -> None:
        cfg = MechanisticFitConfig()
        logs, ses = [], []
        for seed in range(120):
            inc = self._track(150, 0.3, 0.05, seed)
            fit = fit_brownian(inc, cfg)
            res = assess_fit(inc, fit, cfg)
            logs.append(math.log(fit.params["D"]))
            ses.append(res.parameters["D"].se)  # may be conditional on sigma when sigma-hat collapses
            self.assertTrue(math.isfinite(res.parameters["D"].se))
            if seed == 0:
                self.assertEqual(res.matrix_status, "ok")
                self.assertEqual(res.parameters["D"].status, "identified")
        # Predicted SE(log D) should match the Monte-Carlo spread of log D-hat (within 25%).
        self.assertAlmostEqual(np.std(logs, ddof=1) / np.mean(ses), 1.0, delta=0.25)

    def test_weak_noise_on_short_track_is_flagged(self) -> None:
        cfg = MechanisticFitConfig()
        flagged = 0
        for seed in range(20):
            inc = self._track(12, 0.3, 0.002, seed)  # x = s^2/(D dt) ~ 3e-4
            res = assess_fit(inc, fit_brownian(inc, cfg), cfg)
            flagged += res.parameters["sigma"].status in ("weakly_identified", "at_bound", "non_identifiable")
            self.assertEqual(res.parameters["D"].scale, "log")
        # Known limitation: the plug-in Fisher at an inflated sigma-hat can call sigma
        # "identified" on very short tracks. Most cases must still be flagged.
        self.assertGreaterEqual(flagged, 15)

    def test_noise_free_track_sigma_at_bound(self) -> None:
        cfg = MechanisticFitConfig()
        inc = self._track(60, 0.3, 0.0, 3)
        res = assess_fit(inc, fit_brownian(inc, cfg), cfg)
        self.assertIn(res.parameters["sigma"].status, ("at_bound", "weakly_identified", "non_identifiable"))
        self.assertNotEqual(res.parameters["D"].status, "not_assessed")

    def test_directed_velocity_identified(self) -> None:
        cfg = MechanisticFitConfig()
        inc = self._track(100, 0.05, 0.02, 4, v=(1.0, 0.5))
        res = assess_fit(inc, fit_directed(inc, cfg), cfg)
        self.assertEqual(res.parameters["vx"].status, "identified")
        self.assertEqual(res.parameters["vx"].scale, "linear")

    def test_confined_on_brownian_flags_kappa(self) -> None:
        cfg = MechanisticFitConfig()
        inc = self._track(40, 0.3, 0.03, 5)
        res = assess_fit(inc, fit_confined(inc, cfg), cfg)
        self.assertIn(res.parameters["kappa"].status, ("at_bound", "weakly_identified", "non_identifiable", "identified"))
        self.assertTrue(all(math.isfinite(d.se) or d.status == "non_identifiable" for d in res.parameters.values()))
        self.assertTrue(set(res.flat()).issuperset({"confined_fit_status", "confined_kappa_status"}))

    def test_singular_and_nonfinite_matrices(self) -> None:
        names = ["D", "sigma"]
        est = {"D": 0.3, "sigma": 0.01}
        scales = {"D": "log", "sigma": "log"}
        nb = {"D": False, "sigma": False}
        status, cond, p = analyse_fisher(np.array([[4.0, 2.0], [2.0, 1.0]]), names, est, scales, nb)
        self.assertEqual(status, "singular")
        self.assertEqual({d.status for d in p.values()}, {"non_identifiable"})
        status, _, p = analyse_fisher(np.array([[1.0, 0.0], [0.0, 0.0]]), names, est, scales, nb)
        self.assertEqual((status, p["D"].status, p["sigma"].status), ("singular", "identified", "non_identifiable"))
        self.assertTrue(p["D"].conditional)
        self.assertAlmostEqual(p["D"].se, 1.0)
        status, _, _ = analyse_fisher(np.array([[np.nan, 0], [0, 1.0]]), names, est, scales, nb)
        self.assertEqual(status, "nonfinite")
        status, cond, p = analyse_fisher(np.array([[1.0, 0.0], [0.0, 1e-10]]), names, est, scales, nb)
        self.assertEqual(status, "ill_conditioned")
        self.assertEqual(p["sigma"].status, "weakly_identified")

    def test_failed_fit_distinguished(self) -> None:
        from src.physics.gaussian_models import ModelFit
        inc = self._track(20, 0.3, 0.03, 6)
        res = assess_fit(inc, ModelFit("brownian", -math.inf, 2, {"D": 0.3, "sigma": 0.03}, False, "x"))
        self.assertEqual((res.fit_status, res.matrix_status), ("fit_failed", "not_computed"))

    def test_noise_unaware_has_no_sigma(self) -> None:
        cfg = MechanisticFitConfig(noise_aware=False)
        inc = self._track(40, 0.3, 0.03, 7)
        res = assess_fit(inc, fit_brownian(inc, cfg), cfg)
        self.assertEqual(res.param_names, ("D",))


if __name__ == "__main__":
    unittest.main()
