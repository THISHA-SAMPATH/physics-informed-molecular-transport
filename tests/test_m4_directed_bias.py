"""Milestone 4: the drift degree of freedom biases the directed MLE of D downwards by the factor (m-1)/m.

With localisation noise switched off (``noise_aware=False``, sigma fixed at its 1e-5 lower bound), regular
frames and m increments per axis, the directed model's MLE is

    v_hat = mean increment / dt,   D_hat = sum_k |Delta_k - v_hat dt|^2 / (4 m dt),

and E[D_hat] = D (m - 1) / m because one degree of freedom per axis is spent on the drift.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.physics.gaussian_models import MechanisticFitConfig, fit_directed, increments_from_track
from src.simulation.models import simulate_directed

DT = 0.05
D = 0.3


def _track(n: int, rng: np.random.Generator):
    pos = simulate_directed(num_observations=n, dt=DT, diffusion_coefficient=D, velocity=2.0, direction_angle=0.7,
                            initial_position=(0.0, 0.0), rng=rng)
    frames = np.arange(n)
    return increments_from_track(frames, pos[:, 0], pos[:, 1], frames * DT)


class TestDirectedDriftBias(unittest.TestCase):
    def test_noise_free_directed_mle_equals_closed_form(self) -> None:
        cfg = MechanisticFitConfig(noise_aware=False)
        rng = np.random.default_rng(1)
        for n in (6, 20, 60):
            inc = _track(n, rng)
            m = inc.m
            resid = np.concatenate([inc.dx - inc.dx.mean(), inc.dy - inc.dy.mean()])
            closed = float(resid @ resid) / (4 * m * DT)
            fit = fit_directed(inc, cfg)
            self.assertAlmostEqual(math.log(fit.params["D"]), math.log(closed), delta=1e-4)

    def test_expected_bias_factor_is_m_minus_1_over_m(self) -> None:
        rng = np.random.default_rng(2)
        n, reps = 11, 4000
        m = n - 1
        vals = []
        for _ in range(reps):
            inc = _track(n, rng)
            resid = np.concatenate([inc.dx - inc.dx.mean(), inc.dy - inc.dy.mean()])
            vals.append(float(resid @ resid) / (4 * m * DT))
        vals = np.asarray(vals)
        se = vals.std(ddof=1) / math.sqrt(reps)
        self.assertLess(abs(vals.mean() - D * (m - 1) / m), 4 * se)
        self.assertGreater(abs(vals.mean() - D), 4 * se)


if __name__ == "__main__":
    unittest.main()
