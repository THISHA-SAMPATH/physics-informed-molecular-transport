"""Milestone 3: simulator-likelihood agreement and the sigma/(D, kappa) aliasing limit for confined motion.

1. Monte Carlo: increments produced by the project's own OU simulator plus localisation noise have the
   covariance that ``ou_increment_moments`` assigns them (no simulator-likelihood mismatch).
2. Aliasing: when kappa * dt is large the OU positions after the first frame are nearly independent
   with variance D / kappa, so the noise-free OU increment covariance approaches (D/kappa)(B - e1 e1^T),
   where B is the covariance of differenced unit white noise. Localisation noise contributes sigma^2 B.
   Apart from the first increment, sigma^2 and D/kappa then enter the likelihood only through their sum.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.physics.gaussian_models import increments_from_track, noise_matrix, ou_increment_moments
from src.simulation.models import apply_localization_noise, simulate_confined_ou

DT = 0.05


class TestConfinedSimulatorLikelihoodAgreement(unittest.TestCase):
    def test_monte_carlo_increment_covariance_matches_model(self) -> None:
        n, d, kappa, sigma, reps = 6, 0.3, 10.0, 0.08, 20000
        rng = np.random.default_rng(20261222)
        incs = np.empty((reps, n - 1))
        for r in range(reps):
            pos = simulate_confined_ou(num_observations=n, dt=DT, diffusion_coefficient=d, confinement_strength=kappa,
                                       confinement_center=(0.0, 0.0), initial_position=(0.0, 0.0), rng=rng)
            obs = apply_localization_noise(pos, sigma, rng)
            incs[r] = np.diff(obs[:, 0])
        frames = np.arange(n)
        inc = increments_from_track(frames, np.zeros(n), np.zeros(n), frames * DT)
        cov, _ = ou_increment_moments(inc, d, kappa, sigma)
        emp = np.cov(incs, rowvar=False)
        se = np.sqrt((np.outer(np.diag(cov), np.diag(cov)) + cov**2) / reps)
        self.assertLess(float(np.max(np.abs(emp - cov) / se)), 5.0)
        self.assertLess(float(np.max(np.abs(incs.mean(axis=0)) / np.sqrt(np.diag(cov) / reps))), 5.0)


class TestAliasingLimit(unittest.TestCase):
    def _inc(self, n: int):
        frames = np.arange(n)
        return increments_from_track(frames, np.zeros(n), np.zeros(n), frames * DT)

    def test_large_kappa_dt_ou_covariance_is_white_noise_shaped(self) -> None:
        inc = self._inc(12)
        d = 0.3
        for kdt in (5.0, 10.0):
            kappa = kdt / DT
            cov, _ = ou_increment_moments(inc, d, kappa, 0.0)
            e1 = np.zeros((inc.m, inc.m))
            e1[0, 0] = 1.0
            target = (d / kappa) * (noise_matrix(inc.m) - e1)
            self.assertLess(float(np.max(np.abs(cov - target))) / (d / kappa), 3.0 * math.exp(-kdt))

    def test_small_kappa_dt_ou_is_brownian_shaped(self) -> None:
        inc = self._inc(12)
        d, kappa = 0.3, 0.01 / DT
        cov, _ = ou_increment_moments(inc, d, kappa, 0.0)
        target = np.diag(2.0 * d * inc.delta)
        self.assertLess(float(np.max(np.abs(cov - target))) / (2 * d * DT), 0.05)

    def test_sigma_and_plateau_trade_off_at_large_kappa_dt(self) -> None:
        """Two parameter sets with equal sigma^2 + D/kappa give nearly identical covariances except at (0,0)."""
        inc = self._inc(20)
        kdt = 8.0
        kappa = kdt / DT
        d1, s1 = 0.3, math.sqrt(0.5 * 0.3 / kappa)
        plateau_total = s1**2 + d1 / kappa
        d2, s2 = 0.9 * plateau_total * kappa, math.sqrt(0.1 * plateau_total)
        c1, _ = ou_increment_moments(inc, d1, kappa, s1)
        c2, _ = ou_increment_moments(inc, d2, kappa, s2)
        diff = np.abs(c1 - c2)
        diff[0, 0] = 0.0
        self.assertLess(float(diff.max()) / plateau_total, 1e-3)
        self.assertGreater(abs(c1[0, 0] - c2[0, 0]) / plateau_total, 0.1)


if __name__ == "__main__":
    unittest.main()
