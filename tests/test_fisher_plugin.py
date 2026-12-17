"""Mathematical tests for src/evaluation/fisher_plugin.py (Phase 3.2)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.fisher_plugin import evaluate_fisher_at, substitute_d
from src.physics.gaussian_models import (
    MechanisticFitConfig,
    brownian_covariance,
    fit_brownian,
    fit_confined,
    fit_directed,
    increments_from_track,
)
from src.reliability.identifiability import assess_fit, brownian_fisher_terms, gaussian_fisher

DT = 0.05
CFG = MechanisticFitConfig()


def _inc(n=40, frames=None, seed=0, d=0.3, s=0.03, v=(0.0, 0.0)):
    f = np.arange(n) if frames is None else np.asarray(frames)
    rng = np.random.default_rng(seed)
    t = f * DT
    steps = rng.normal(0, 1, (len(f) - 1, 2)) * np.sqrt(2 * d * np.diff(t))[:, None] + np.outer(np.diff(t), v)
    xy = np.cumsum(np.r_[np.zeros((1, 2)), steps], 0) + rng.normal(0, s, (len(f), 2))
    return increments_from_track(f, xy[:, 0], xy[:, 1], t)


class TestFisherPlugin(unittest.TestCase):
    def test_reproduces_assess_fit_at_fitted_point(self) -> None:
        for fitter, model, seed in ((fit_brownian, "brownian", 1), (fit_directed, "directed", 2), (fit_confined, "confined", 3)):
            inc = _inc(seed=seed)
            fit = fitter(inc, CFG)
            ref = assess_fit(inc, fit, CFG).parameters["D"]
            pt = evaluate_fisher_at(inc, model, dict(fit.params), "fitted")
            self.assertEqual(pt.se_log_d, ref.se)  # exact: same code path
            self.assertEqual((pt.d_status, pt.d_conditional), (ref.status, ref.conditional))

    def test_oracle_d_changes_only_d(self) -> None:
        p = {"D": 0.2, "kappa": 3.0, "sigma": 0.04, "a": (0.1, -0.2)}
        q = substitute_d(p, 0.5)
        self.assertEqual(q["D"], 0.5)
        self.assertEqual({k: v for k, v in q.items() if k != "D"}, {k: v for k, v in p.items() if k != "D"})
        self.assertEqual(p["D"], 0.2)  # input not mutated

    def test_noise_free_limit_is_one_over_sqrt_m(self) -> None:
        # sigma at its lower bound: sigma is non-identifiable; D SE is conditional on sigma
        # and equals 1/sqrt(m) (2 axes x 1/2 tr(I_m) = m) whatever D is.
        inc = _inc(n=31)
        for d in (0.05, 0.3, 2.0):
            pt = evaluate_fisher_at(inc, "brownian", {"D": d, "sigma": 1e-5}, "x")
            self.assertTrue(pt.d_conditional)
            self.assertAlmostEqual(pt.se_log_d, 1 / math.sqrt(30), places=6)

    def test_scale_invariance_and_monotonicity_in_d(self) -> None:
        # SE(log D) depends on (D, sigma) only through sigma^2/D; at fixed sigma it decreases with D.
        inc = _inc(frames=[0, 1, 2, 4, 5, 6, 9, 10, 11, 12, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24])
        a = evaluate_fisher_at(inc, "brownian", {"D": 0.3, "sigma": 0.05}, "x").se_log_d
        b = evaluate_fisher_at(inc, "brownian", {"D": 1.2, "sigma": 0.1}, "x").se_log_d
        self.assertAlmostEqual(a, b, places=10)
        ses = [evaluate_fisher_at(inc, "brownian", {"D": d, "sigma": 0.05}, "x").se_log_d for d in (0.02, 0.1, 0.5, 2.0)]
        self.assertTrue(all(x > y for x, y in zip(ses, ses[1:])))

    def test_directed_d_se_equals_brownian(self) -> None:
        inc = _inc(seed=4)
        b = evaluate_fisher_at(inc, "brownian", {"D": 0.3, "sigma": 0.04}, "x").se_log_d
        for v in ((0.0, 0.0), (2.0, -1.0)):
            d = evaluate_fisher_at(inc, "directed", {"D": 0.3, "sigma": 0.04, "v": v}, "x").se_log_d
            self.assertAlmostEqual(d, b, places=10)

    def test_fisher_matrix_psd_at_mixed_points(self) -> None:
        inc = _inc(seed=5)
        for d, s in ((0.05, 0.2), (1.0, 0.001), (0.3, 0.03)):
            cov, dcov, dmean, _ = brownian_fisher_terms(inc, d, s, True)
            fim = gaussian_fisher(cov, dcov, dmean, 2)
            self.assertTrue(np.allclose(fim, fim.T))
            self.assertGreaterEqual(np.linalg.eigvalsh(fim).min(), -1e-9 * np.abs(fim).max())

    def test_invalid_and_outside_bounds_not_clipped(self) -> None:
        inc = _inc()
        self.assertEqual(evaluate_fisher_at(inc, "brownian", {"D": math.nan, "sigma": 0.1}, "x").status, "invalid_parameters")
        self.assertEqual(evaluate_fisher_at(inc, "brownian", {"D": -1.0, "sigma": 0.1}, "x").status, "invalid_parameters")
        out = evaluate_fisher_at(inc, "brownian", {"D": 5e3, "sigma": 0.1}, "x")
        self.assertEqual(out.status, "outside_bounds")
        self.assertTrue(math.isnan(out.se_log_d))
        with self.assertRaises(ValueError):
            evaluate_fisher_at(inc, "confined", {"D": 0.3, "sigma": 0.1}, "x")
        # A bound value produced by exp(log(bound)) is accepted unchanged (rounding only).
        s_bound = math.exp(math.log(CFG.sigma_bounds[0]))
        pt = evaluate_fisher_at(inc, "brownian", {"D": 0.3, "sigma": s_bound * (1 - 1e-15)}, "x")
        self.assertEqual(pt.status, "ok")
        self.assertEqual(pt.params["sigma"], s_bound * (1 - 1e-15))
        self.assertEqual(evaluate_fisher_at(inc, "brownian", {"D": 0.3, "sigma": 0.99e-5}, "x").status, "outside_bounds")

    def test_singular_gives_non_identifiable_not_failure(self) -> None:
        # Confined with kappa at its lower bound on a short Brownian track: matrix may be singular,
        # but the status must be an identifiability label, never a fit failure.
        inc = _inc(n=12, seed=6)
        pt = evaluate_fisher_at(inc, "confined", {"D": 0.3, "kappa": 1e-3, "sigma": 1e-5, "a": (0.0, 0.0)}, "x")
        self.assertEqual(pt.status, "ok")
        self.assertIn(pt.matrix_status, ("ok", "ill_conditioned", "singular"))
        self.assertIn(pt.d_status, ("identified", "weakly_identified", "non_identifiable", "at_bound", "not_assessed"))

    def test_deterministic(self) -> None:
        inc = _inc(seed=7)
        p = {"D": 0.3, "kappa": 4.0, "sigma": 0.02, "a": (0.05, 0.0)}
        a = evaluate_fisher_at(inc, "confined", p, "x")
        b = evaluate_fisher_at(inc, "confined", p, "x")
        self.assertEqual(a.se_log_d, b.se_log_d)

    def test_log_d_transform_matches_finite_difference_of_loglik(self) -> None:
        # Observed information of log D at a long track's MLE approximates expected information.
        inc = _inc(n=400, seed=8, d=0.3, s=0.03)
        fit = fit_brownian(inc, CFG)
        from src.physics.gaussian_models import gaussian_loglik

        def ll(ld, ls):
            return gaussian_loglik(brownian_covariance(inc, math.exp(ld), math.exp(ls)), (inc.dx, inc.dy))[0]
        ld, ls, h = math.log(fit.params["D"]), math.log(fit.params["sigma"]), 1e-3
        hdd = (ll(ld + h, ls) - 2 * ll(ld, ls) + ll(ld - h, ls)) / h**2
        hss = (ll(ld, ls + h) - 2 * ll(ld, ls) + ll(ld, ls - h)) / h**2
        hds = (ll(ld + h, ls + h) - ll(ld + h, ls - h) - ll(ld - h, ls + h) + ll(ld - h, ls - h)) / (4 * h * h)
        obs = -np.array([[hdd, hds], [hds, hss]])
        se_obs = math.sqrt(np.linalg.inv(obs)[0, 0])
        se_exp = evaluate_fisher_at(inc, "brownian", dict(fit.params), "x").se_log_d
        self.assertAlmostEqual(se_obs / se_exp, 1.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
