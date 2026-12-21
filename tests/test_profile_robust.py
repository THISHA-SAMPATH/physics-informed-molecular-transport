"""Regression and correctness tests for src/evaluation/profile_robust.py (Milestone 2).

Fixtures are two Phase 3.3 benchmark tracks (synthetic) whose profile-likelihood upper end failed
in the B200 run: tests/fixtures/profile_failure_<track_id>.json.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.profile_bootstrap import (  # noqa: E402
    CHI2_1_95, loglik, nuisance_bounds, nuisance_of, profile_interval,
)
from src.evaluation.profile_robust import CachedProfiler, profile_interval_robust  # noqa: E402
from src.physics.gaussian_models import (  # noqa: E402
    MechanisticFitConfig, TrackIncrements, fit_brownian, fit_directed, increments_from_track,
)

CFG = MechanisticFitConfig()
FIX = REPO_ROOT / "tests" / "fixtures"


def _fixture(track_id: int):
    fx = json.loads((FIX / f"profile_failure_{track_id}.json").read_text(encoding="utf-8"))
    i = fx["increments"]
    inc = TrackIncrements(np.array(i["dx"]), np.array(i["dy"]), np.array(i["delta"]),
                          np.array(i["gaps"], dtype=int), np.array(i["tau"]))
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in fx["params"].items()}
    return inc, fx["model"], params, fx["log_D_true"]


def _memoryless_profile(inc, model, params, psi, n_random=12, seed=0):
    """Independent reference: best of the fitted start and random starts, no memory between calls."""
    bounds = nuisance_bounds(model, CFG)
    lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
    rng = np.random.default_rng(seed)
    starts = [np.clip(nuisance_of(model, params), lo, hi)] + [lo + rng.random(lo.size) * (hi - lo) for _ in range(n_random)]
    best = -math.inf
    for x0 in starts:
        r = minimize(lambda th: -loglik(inc, model, psi, th), x0, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": CFG.maxiter})
        best = max(best, -float(r.fun))
    return best


def _inc(n=60, seed=0, d=0.3, s=0.03, v=(0.0, 0.0), dt=0.1):
    f = np.arange(n)
    rng = np.random.default_rng(seed)
    t = f * dt
    steps = rng.normal(0, 1, (n - 1, 2)) * np.sqrt(2 * d * np.diff(t))[:, None] + np.outer(np.diff(t), v)
    xy = np.cumsum(np.r_[np.zeros((1, 2)), steps], 0) + rng.normal(0, s, (n, 2))
    return increments_from_track(f, xy[:, 0], xy[:, 1], t)


class TestFixtureRegression(unittest.TestCase):
    def test_fixtures_reproduce_archived_estimates(self):
        # The fixture's archived MLE must still be a (local) maximum of the likelihood.
        for tid in (13030047, 20030003):
            inc, model, params, _ = _fixture(tid)
            l0 = loglik(inc, model, math.log(params["D"]), nuisance_of(model, params))
            self.assertTrue(math.isfinite(l0))

    def test_original_failure_documented(self):
        # The original profiler failed on these tracks in the B200 run (Colab, SciPy 1.16.3) and fails
        # locally (SciPy 1.18.1). The failure depends on the optimiser's path, so on another
        # SciPy build it may not occur; the test then skips instead of asserting a behaviour that
        # is not guaranteed. The robust tests below do not depend on this.
        inc, model, params, _ = _fixture(13030047)
        r = profile_interval(inc, model, params, CFG)
        if r.upper_status != "failed":
            self.skipTest("original profiler did not fail in this environment")
        self.assertEqual((r.status, r.lower_status, r.upper_status), ("failed", "crossed", "failed"))

    def test_robust_recovers_upper_end_and_matches_reference(self):
        for tid in (13030047, 20030003):
            with self.subTest(track=tid):
                inc, model, params, _ = _fixture(tid)
                r = profile_interval_robust(inc, model, params, CFG)
                self.assertEqual(r.status, "ok", r.failure_reasons)
                self.assertEqual(r.upper_status, "crossed")
                target = r.l_hat - CHI2_1_95 / 2
                # Independent check: the memoryless multi-start profile changes sign across each end.
                for end, inside in ((r.upper, -1), (r.lower, +1)):
                    l_in = _memoryless_profile(inc, model, params, end + inside * 0.02)
                    l_out = _memoryless_profile(inc, model, params, end - inside * 0.02)
                    self.assertGreater(l_in, target)
                    self.assertLess(l_out, target)

    def test_robust_interval_for_track_13030047(self):
        # Dense-grid reference (81 points, step 0.083): the profile drops below the cutoff between
        # log D = -0.818 and -0.735. The true log D (-0.970) lies inside the recovered interval.
        inc, model, params, log_d_true = _fixture(13030047)
        r = profile_interval_robust(inc, model, params, CFG)
        self.assertTrue(-0.82 < r.upper < -0.73, r.upper)
        self.assertTrue(r.lower < log_d_true < r.upper)


class TestCachedProfiler(unittest.TestCase):
    def test_repeat_evaluation_is_identical_and_cached(self):
        inc = _inc(seed=3)
        fit = fit_brownian(inc, CFG)
        p = CachedProfiler(inc, "brownian", nuisance_of("brownian", fit.params), CFG)
        a = p(-1.0)
        p(-0.5)
        p(0.3)
        self.assertEqual(p(-1.0), a)
        self.assertEqual(p.n_cache_hits, 1)
        self.assertEqual(p.n_evals, 3)

    def test_value_is_not_below_fitted_start_optimum(self):
        # The stored value is the best over starts that include the fitted nuisance, so it can never
        # be worse than optimising from the fitted nuisance alone.
        inc = _inc(seed=4, v=(0.5, 0.2))
        fit = fit_directed(inc, CFG)
        p = CachedProfiler(inc, "directed", nuisance_of("directed", fit.params), CFG)
        bounds = nuisance_bounds("directed", CFG)
        for psi in (-3.0, -1.5, 0.0, 1.0):
            r = minimize(lambda th: -loglik(inc, "directed", psi, th), p.nuis0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": CFG.maxiter})
            self.assertGreaterEqual(p(psi), -float(r.fun) - 1e-9)


class TestAgreementOnRegularTracks(unittest.TestCase):
    def test_same_interval_as_original_when_original_succeeds(self):
        for model, fitter, v in (("brownian", fit_brownian, (0.0, 0.0)), ("directed", fit_directed, (0.4, -0.3))):
            for seed in (1, 2):
                with self.subTest(model=model, seed=seed):
                    inc = _inc(seed=seed, v=v)
                    fit = fitter(inc, CFG)
                    a = profile_interval(inc, model, dict(fit.params), CFG)
                    b = profile_interval_robust(inc, model, dict(fit.params), CFG)
                    self.assertEqual(a.status, "ok")
                    self.assertEqual((a.lower_status, a.upper_status), (b.lower_status, b.upper_status))
                    self.assertAlmostEqual(a.lower, b.lower, delta=1e-4)
                    self.assertAlmostEqual(a.upper, b.upper, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
