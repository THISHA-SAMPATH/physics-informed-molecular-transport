"""Tests for the global-search profile intervals (fix for docs/milestone10_contribution/profiler_defect.md).

The checks use the independent dense-matrix likelihood ``TrackLikelihood``, not the fast spectral one.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.optimize import minimize

from src.evaluation.profile_bootstrap import CHI2_1_95
from src.physics.gaussian_models import increments_from_track
from src.simulation.models import apply_localization_noise, simulate_confined_ou, simulate_directed
from src.uncertainty.global_profile import GlobalProfile, TrackSpectra, categorise, profile_global
from src.uncertainty.identifiable_intervals import IntervalSpec, TrackLikelihood

DT = 0.05


def _track(model, n, x, seed, kdt=0.3, gaps=False):
    rng = np.random.default_rng(seed)
    d = 0.3
    if model == "confined":
        pos = simulate_confined_ou(num_observations=n, dt=DT, diffusion_coefficient=d, confinement_strength=kdt / DT,
                                   confinement_center=(0.0, 0.0), initial_position=(0.0, 0.0), rng=rng)
    else:
        pos = simulate_directed(num_observations=n, dt=DT, diffusion_coefficient=d, direction_angle=0.4,
                                velocity=2.0 if model == "directed" else 0.0, initial_position=(0.0, 0.0), rng=rng)
    sigma = math.sqrt(x * d * DT)
    obs = apply_localization_noise(pos, sigma, rng)
    keep = np.ones(n, bool)
    if gaps:
        keep[1:-1] = rng.random(n - 2) > 0.2
    f = np.flatnonzero(keep)
    return increments_from_track(f, obs[f, 0], obs[f, 1], f * DT), sigma


def _specs(model, sigma, blur=False):
    b = {"blur_r": 1 / 6, "frame_interval": DT} if blur else {}
    return [IntervalSpec(model, reml=False), IntervalSpec(model, reml=True, **b),
            IntervalSpec(model, sigma_mode="known", sigma_ext=sigma, **b),
            IntervalSpec(model, sigma_mode="external", sigma_ext=2 * sigma, **b)]


CASES = [("brownian", 10, 1.0, 1, 0.3, True), ("directed", 20, 0.01, 2, 0.3, False), ("directed", 35, 3.0, 3, 0.3, True),
         ("confined", 10, 0.1, 4, 1.0, True), ("confined", 20, 3.0, 5, 0.3, False), ("confined", 35, 0.01, 6, 0.03, True)]


def _brute(tl, psi, rng, starts=6):
    """Independent multi-start maximisation of the dense likelihood at fixed psi."""
    if not tl.bounds:
        return tl(psi, np.array([]))
    lo, hi = np.array(tl.bounds).T
    pts = lo + (hi - lo) * rng.random((150, lo.size))
    vals = np.array([tl(psi, p) for p in pts])
    best = float(vals.max())
    for j in np.argsort(-vals)[:starts]:
        r = minimize(lambda t: -max(tl(psi, t), -1e9), pts[j], method="Nelder-Mead", bounds=tl.bounds,
                     options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 200})
        best = max(best, -float(r.fun))
    return best


class TestGlobalProfile(unittest.TestCase):
    def test_reported_value_is_attained_in_the_dense_likelihood(self) -> None:
        for model, n, x, seed, kdt, gaps in CASES:
            inc, sigma = _track(model, n, x, seed, kdt, gaps)
            sp = TrackSpectra(inc)
            for spec in _specs(model, sigma, blur=model != "confined"):
                tl, gp = TrackLikelihood(inc, spec), GlobalProfile(inc, spec, sp)
                for psi in (-3.0, -1.2, 0.7):
                    v, lk, ls = gp.evaluate(psi)
                    nuis = ([lk] if model == "confined" else []) + ([ls] if spec.sigma_mode != "known" else [])
                    self.assertAlmostEqual(v, tl(psi, np.array(nuis)), delta=1e-6 * max(1.0, abs(v)))

    def test_independent_search_never_beats_the_profile(self) -> None:
        rng = np.random.default_rng(0)
        for model, n, x, seed, kdt, gaps in CASES:
            inc, sigma = _track(model, n, x, seed, kdt, gaps)
            sp = TrackSpectra(inc)
            for spec in _specs(model, sigma):
                tl, gp = TrackLikelihood(inc, spec), GlobalProfile(inc, spec, sp)
                for psi in (-2.5, 0.2, 2.0):
                    self.assertLess(_brute(tl, psi, rng), gp(psi) + 2e-3, (model, n, spec.sigma_mode, spec.reml, psi))

    def test_interval_is_the_likelihood_region(self) -> None:
        for model, n, x, seed, kdt, gaps in CASES:
            inc, sigma = _track(model, n, x, seed, kdt, gaps)
            sp = TrackSpectra(inc)
            for spec in _specs(model, sigma):
                r = profile_global(inc, spec, sp, kappa_rule=False)
                gp = GlobalProfile(inc, spec, sp)
                target = r.l_hat - CHI2_1_95 / 2
                for end, status, sign in ((r.lower, r.lower_status, -1), (r.upper, r.upper_status, 1)):
                    if status == "crossed":
                        self.assertAlmostEqual(gp(end), target, delta=1e-3)
                        for step in (0.05, 0.4, 1.1, 2.3):
                            self.assertLess(gp(end + sign * step), target)
                self.assertLessEqual(max(gp(p) for p in np.linspace(-8, 6, 37)), r.l_hat + 1e-4)

    def test_known_failure_cell_251_track_7(self) -> None:
        """The old search gave a lower end of -1.33 here and missed the truth (-1.356); brute force gives -1.69."""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
        import m12_dev_grid as g
        inc, d, sigma = g.simulate(g.grid()[251], np.random.default_rng(np.random.SeedSequence([g.ROOT_SEED, 251, 7])))
        spec = IntervalSpec("confined", reml=True, sigma_mode="known", sigma_ext=sigma)
        r = profile_global(inc, spec, kappa_rule=False)
        self.assertAlmostEqual(r.lower, -1.6957, delta=0.01)
        self.assertAlmostEqual(r.upper, 3.3194, delta=0.01)
        self.assertLess(r.lower, math.log(d))
        k = profile_global(inc, spec)
        self.assertEqual((k.lower_status, k.upper_status, k.category), ("crossed", "open_at_kappa_bound", "bounded_one_side"))

    def test_kappa_rule_matches_a_wider_kappa_bound(self) -> None:
        """An end point is called open exactly when raising the kappa bound moves it."""
        from dataclasses import replace
        for seed, n, kdt in ((4, 10, 1.0), (7, 60, 0.3), (8, 35, 1.0), (9, 35, 0.03), (10, 20, 0.3)):
            inc, sigma = _track("confined", n, 0.1, seed, kdt)
            spec = IntervalSpec("confined", sigma_mode="known", sigma_ext=sigma)
            wide = replace(spec, cfg=replace(spec.cfg, kappa_bounds=(1e-3, 1e4), d_bounds=(1e-6, 1e5)))
            moved = profile_global(inc, wide, kappa_rule=False).upper - profile_global(inc, spec, kappa_rule=False).upper
            self.assertEqual(moved > 0.05, profile_global(inc, spec).upper_status == "open_at_kappa_bound", (seed, moved))

    def test_categories(self) -> None:
        self.assertEqual(categorise("crossed", "crossed"), "identified")
        self.assertEqual(categorise("crossed", "open_at_kappa_bound"), "bounded_one_side")
        self.assertEqual(categorise("open_at_bound", "open_at_kappa_bound"), "not_identified")

    def test_spectra_of_another_track_are_rejected(self) -> None:
        a, _ = _track("brownian", 10, 0.1, 1)
        b, _ = _track("brownian", 10, 0.1, 2)
        with self.assertRaises(ValueError):
            GlobalProfile(a, IntervalSpec("brownian"), TrackSpectra(b))


if __name__ == "__main__":
    unittest.main()
