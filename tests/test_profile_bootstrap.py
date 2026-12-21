"""Tests for src/evaluation/profile_bootstrap.py (Phase 3.3)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.profile_bootstrap import (
    CHI2_1_95,
    loglik,
    model_moments,
    nuisance_of,
    parametric_bootstrap,
    profile_interval,
    simulate_increments,
)
from src.physics.gaussian_models import (
    MechanisticFitConfig,
    TrackIncrements,
    fit_brownian,
    fit_confined,
    fit_directed,
    increments_from_track,
)
from src.reliability.identifiability import assess_fit

DT = 0.05
CFG = MechanisticFitConfig()


def _inc(n=60, seed=0, d=0.3, s=0.03, v=(0.0, 0.0), frames=None):
    f = np.arange(n) if frames is None else np.asarray(frames)
    rng = np.random.default_rng(seed)
    t = f * DT
    steps = rng.normal(0, 1, (len(f) - 1, 2)) * np.sqrt(2 * d * np.diff(t))[:, None] + np.outer(np.diff(t), v)
    xy = np.cumsum(np.r_[np.zeros((1, 2)), steps], 0) + rng.normal(0, s, (len(f), 2))
    return increments_from_track(f, xy[:, 0], xy[:, 1], t)


class TestProfile(unittest.TestCase):
    def test_loglik_matches_fit(self) -> None:
        for fitter, model in ((fit_brownian, "brownian"), (fit_directed, "directed"), (fit_confined, "confined")):
            inc = _inc(seed=1)
            fit = fitter(inc, CFG)
            ll = loglik(inc, model, math.log(fit.params["D"]), nuisance_of(model, fit.params))
            self.assertAlmostEqual(ll, fit.loglik, places=8, msg=model)

    def test_profile_at_mle_and_threshold(self) -> None:
        inc = _inc(n=80, seed=2)
        fit = fit_brownian(inc, CFG)
        pr = profile_interval(inc, "brownian", dict(fit.params))
        self.assertEqual(pr.status, "ok")
        self.assertFalse(pr.fit_suboptimal)
        self.assertAlmostEqual(pr.l_hat, fit.loglik, places=6)
        self.assertLess(pr.lower, math.log(fit.params["D"]))
        self.assertGreater(pr.upper, math.log(fit.params["D"]))
        # At each end the profile drop equals chi2/2.
        from src.evaluation.profile_bootstrap import _Profiler
        prof = _Profiler(inc, "brownian", nuisance_of("brownian", fit.params), CFG)
        for end in (pr.lower, pr.upper):
            self.assertAlmostEqual(2 * (pr.l_hat - prof(end)), CHI2_1_95, delta=1e-3)

    def test_long_track_profile_close_to_wald(self) -> None:
        inc = _inc(n=400, seed=3)
        fit = fit_brownian(inc, CFG)
        se = assess_fit(inc, fit, CFG).parameters["D"].se
        pr = profile_interval(inc, "brownian", dict(fit.params))
        self.assertAlmostEqual((pr.upper - pr.lower) / (2 * 1.959964 * se), 1.0, delta=0.1)

    def test_profile_coverage_monte_carlo(self) -> None:
        covered, n = 0, 120
        for seed in range(n):
            inc = _inc(n=60, seed=100 + seed, d=0.3, s=0.05)
            fit = fit_brownian(inc, CFG)
            pr = profile_interval(inc, "brownian", dict(fit.params))
            covered += pr.lower <= math.log(0.3) <= pr.upper
        self.assertGreaterEqual(covered / n, 0.88)  # nominal 0.95; binomial sd ~0.02

    def test_open_at_bound_is_not_failure(self) -> None:
        # D-hat at its lower bound: the lower end is open at the bound (very wide), not "failed".
        rng = np.random.default_rng(4)
        f = np.arange(15)
        xy = rng.normal(0, 0.1, (15, 2))
        inc = increments_from_track(f, xy[:, 0], xy[:, 1], f * DT)
        fit = fit_brownian(inc, CFG)
        params = {"D": CFG.d_bounds[0], "sigma": fit.params["sigma"]}
        pr = profile_interval(inc, "brownian", params)
        self.assertEqual(pr.lower_status, "open_at_bound")
        self.assertAlmostEqual(pr.lower, math.log(CFG.d_bounds[0]))
        self.assertIn(pr.upper_status, ("crossed", "open_at_bound"))
        self.assertNotEqual(pr.status, "failed")
        # A pure-noise track whose D-hat is interior gives a very wide but closed interval.
        wide = profile_interval(inc, "brownian", dict(fit.params))
        self.assertEqual((wide.lower_status, wide.upper_status), ("crossed", "crossed"))
        self.assertGreater(wide.upper - wide.lower, 3.0)

    def test_confined_and_directed_profiles_run(self) -> None:
        inc = _inc(n=40, seed=5, v=(1.0, 0.0))
        for fitter, model in ((fit_directed, "directed"), (fit_confined, "confined")):
            fit = fitter(inc, CFG)
            pr = profile_interval(inc, model, dict(fit.params))
            self.assertIn(pr.status, ("ok", "failed"))
            self.assertGreaterEqual(pr.l_hat, fit.loglik - 1e-8)


class TestBootstrap(unittest.TestCase):
    def test_simulated_moments(self) -> None:
        inc = _inc(n=12, frames=[0, 1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14])
        p = {"D": 0.3, "kappa": 5.0, "sigma": 0.04, "a": (0.2, -0.1)}
        cov, mean = model_moments(inc, "confined", p)
        rng = np.random.default_rng(6)
        sims = np.array([simulate_increments(inc, "confined", p, rng).dx for _ in range(20000)])
        np.testing.assert_allclose(sims.mean(0), mean[0], atol=4 * np.sqrt(np.diag(cov) / 20000).max())
        np.testing.assert_allclose(np.cov(sims.T), cov, atol=0.05 * np.abs(cov).max())

    def test_deterministic_and_records_everything(self) -> None:
        inc = _inc(n=30, seed=7)
        fit = fit_brownian(inc, CFG)
        a, la = parametric_bootstrap(inc, "brownian", dict(fit.params), 40, seed=11)
        b, lb = parametric_bootstrap(inc, "brownian", dict(fit.params), 40, seed=11)
        np.testing.assert_array_equal(la, lb)
        self.assertEqual(a.n_success + a.n_failed, 40)
        self.assertEqual(a.status, "ok")
        self.assertLess(a.lower, a.upper)

    def test_failures_are_counted_not_dropped(self) -> None:
        inc = _inc(n=30, seed=8)
        fit = fit_brownian(inc, CFG)
        calls = {"n": 0}

        def flaky(sim, cfg):
            calls["n"] += 1
            if calls["n"] % 4 == 0:
                raise RuntimeError("injected")
            return fit_brownian(sim, cfg)

        r, logd = parametric_bootstrap(inc, "brownian", dict(fit.params), 40, seed=1, fitter=flaky)
        self.assertEqual(r.n_failed, 10)
        self.assertEqual(int(np.isnan(logd).sum()), 10)
        self.assertEqual(len(r.replicate_outcome), 40)
        self.assertEqual(r.replicate_outcome.count("exception"), 10)
        self.assertEqual([o == "ok" for o in r.replicate_outcome], list(np.isfinite(logd)))
        self.assertEqual(r.status, "unreliable_failures")  # 25% > 10%
        self.assertTrue(r.failure_messages)

    def test_simulation_failure_records_every_replicate(self) -> None:
        # Force the covariance Cholesky to fail; the fitter must never be called.
        from unittest import mock
        import src.evaluation.profile_bootstrap as pb

        inc = _inc(n=30, seed=12)
        fit = fit_brownian(inc, CFG)

        def never(sim, cfg):
            raise AssertionError("fitter must not run when simulation is impossible")

        with mock.patch.object(pb.np.linalg, "cholesky", side_effect=np.linalg.LinAlgError("forced")):
            r, logd = parametric_bootstrap(inc, "brownian", dict(fit.params), 200, seed=3, fitter=never)
        self.assertEqual(r.status, "simulation_failed")
        self.assertEqual((r.n_requested, r.n_success, r.n_failed), (200, 0, 200))
        self.assertEqual(r.replicate_outcome, ["simulation_failed"] * 200)
        self.assertEqual(len(r.replicate_log_sigma), 200)
        self.assertTrue(all(math.isnan(x) for x in r.replicate_log_sigma))  # no fabricated estimates
        self.assertEqual(r.replicate_converged, [False] * 200)
        self.assertEqual(logd.shape, (200,))
        self.assertTrue(np.isnan(logd).all())
        for v in (r.lower, r.upper, r.basic_lower, r.basic_upper, r.median_log_d):
            self.assertTrue(math.isnan(v))
        self.assertIn("forced", r.failure_messages[0])

        # The runner's replicate table builds without a length mismatch and keeps all 200 rows.
        sys.path.insert(0, str(REPO_ROOT / "examples"))
        from run_phase3_3_interval_validation import replicate_frame

        frame = replicate_frame(5, r, logd)
        self.assertEqual(len(frame), 200)
        self.assertEqual(list(frame.columns), ["track_id", "replicate", "outcome", "log_D_star", "log_sigma_star", "converged"])
        self.assertTrue((frame.outcome == "simulation_failed").all())
        self.assertTrue(frame.log_D_star.isna().all())
        self.assertEqual(frame.replicate.tolist(), list(range(200)))

    def test_successful_replicates_aligned_and_runner_frame(self) -> None:
        # Existing success path: unchanged outcomes, lists aligned with n_requested, counts reconcile.
        inc = _inc(n=30, seed=7)
        fit = fit_brownian(inc, CFG)
        r, logd = parametric_bootstrap(inc, "brownian", dict(fit.params), 40, seed=11)
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.n_success + r.n_failed, r.n_requested)
        self.assertEqual(len(r.replicate_outcome), 40)
        self.assertEqual([o == "ok" for o in r.replicate_outcome], list(np.isfinite(logd)))
        sys.path.insert(0, str(REPO_ROOT / "examples"))
        from run_phase3_3_interval_validation import replicate_frame

        frame = replicate_frame(9, r, logd)
        np.testing.assert_array_equal(frame.log_D_star.to_numpy(), logd)
        r.replicate_converged.pop()  # misalignment must be refused, never silently padded
        with self.assertRaises(RuntimeError):
            replicate_frame(9, r, logd)

    def test_not_computable_below_minimum(self) -> None:
        inc = _inc(n=30, seed=9)
        fit = fit_brownian(inc, CFG)
        r, _ = parametric_bootstrap(inc, "brownian", dict(fit.params), 10, seed=1)
        self.assertEqual(r.status, "not_computable")
        self.assertTrue(math.isnan(r.lower))

    def test_bootstrap_spread_matches_fisher_when_sigma_identified(self) -> None:
        inc = _inc(n=300, seed=10, s=0.08)
        fit = fit_brownian(inc, CFG)
        d = assess_fit(inc, fit, CFG).parameters["D"]
        self.assertFalse(d.conditional)
        _, logd = parametric_bootstrap(inc, "brownian", dict(fit.params), 300, seed=2)
        self.assertAlmostEqual(np.nanstd(logd) / d.se, 1.0, delta=0.15)

    def test_conditional_fisher_se_understates_bootstrap_spread(self) -> None:
        # sigma-hat collapses (low noise): the Fisher SE is conditional on sigma and ignores its uncertainty.
        inc = _inc(n=300, seed=10, s=0.03)
        fit = fit_brownian(inc, CFG)
        d = assess_fit(inc, fit, CFG).parameters["D"]
        self.assertTrue(d.conditional)
        r, logd = parametric_bootstrap(inc, "brownian", dict(fit.params), 300, seed=2)
        self.assertGreater(np.nanstd(logd) / d.se, 1.2)
        self.assertGreater(r.n_sigma_at_lower_bound, 0)

if __name__ == "__main__":
    unittest.main()
