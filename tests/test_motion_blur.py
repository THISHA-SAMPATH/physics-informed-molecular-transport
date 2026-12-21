"""Tests for the motion-blur-aware Brownian model against a sub-frame-integrated simulation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.physics.gaussian_models import MechanisticFitConfig, fit_brownian, increments_from_track
from src.physics.motion_blur import (blur_coefficient_numeric, blur_coefficient_rect_pulse, brownian_blur_covariance,
                                     cve_moments, fit_brownian_blur)

DT = 0.01
SUB = 200  # sub-steps per frame


def blurred_track(n: int, d: float, sigma: float, pulse: float, rng: np.random.Generator, start: float = 0.0) -> np.ndarray:
    """1-D positions averaged over a rectangular pulse [start, start+pulse) in each frame, plus noise."""
    h = DT / SUB
    steps = rng.normal(0.0, math.sqrt(2 * d * h), size=n * SUB)
    x = np.concatenate([[0.0], np.cumsum(steps)])[:-1].reshape(n, SUB)  # position at the start of each sub-step
    t = (np.arange(SUB) + 0.5) * h
    w = (t >= start) & (t < start + pulse)
    xm = x[:, w].mean(axis=1) if w.any() else x[:, 0]
    return xm + rng.normal(0.0, sigma, size=n)


class TestBlurCoefficient(unittest.TestCase):
    def test_uniform_and_pulse_values(self) -> None:
        self.assertAlmostEqual(blur_coefficient_rect_pulse(DT, DT), 1 / 6)
        self.assertAlmostEqual(blur_coefficient_rect_pulse(0.0, DT), 0.0)
        self.assertAlmostEqual(blur_coefficient_numeric(np.ones(10000), DT), 1 / 6, places=6)
        s = np.zeros(10000)
        s[3000:5000] = 1.0  # pulse of 0.2 dt, anywhere in the frame
        self.assertAlmostEqual(blur_coefficient_numeric(s, DT), 0.2 / 6, places=6)
        s2 = np.zeros(10000)
        s2[0] = s2[-1] = 1.0  # double pulse at the frame edges: maximum R = 1/4
        self.assertAlmostEqual(blur_coefficient_numeric(s2, DT), 0.25, places=3)
        with self.assertRaises(ValueError):
            blur_coefficient_rect_pulse(2 * DT, DT)


class TestBlurCovariance(unittest.TestCase):
    def _mc(self, pulse: float, keep: np.ndarray, reps: int = 6000):
        d, sigma, n = 2.0, 0.02, len(keep)
        rng = np.random.default_rng(7)
        frames = np.flatnonzero(keep)
        inc = increments_from_track(frames, np.zeros(len(frames)), np.zeros(len(frames)), frames * DT)
        samples = np.array([np.diff(blurred_track(n, d, sigma, pulse, rng, start=0.002)[frames]) for _ in range(reps)])
        model = brownian_blur_covariance(inc, d, sigma, blur_coefficient_rect_pulse(pulse, DT), DT)
        emp = np.cov(samples, rowvar=False)
        se = np.sqrt((np.outer(np.diag(model), np.diag(model)) + model**2) / reps)
        return emp, model, se

    def test_regular_frames_match_berglund_eq8(self) -> None:
        emp, model, se = self._mc(0.007, np.ones(6, dtype=bool))
        # discretisation error of the sub-step average is O(dt/SUB); allow it on top of 5 SE
        self.assertLess(float(np.max(np.abs(emp - model) - 5 * se)), 2 * 2.0 * DT / SUB)
        r = 0.007 / (6 * DT)
        self.assertAlmostEqual(model[0, 1], 2 * 2.0 * r * DT - 0.02**2)
        self.assertEqual(model[0, 2], 0.0)

    def test_gapped_frames(self) -> None:
        keep = np.array([1, 1, 0, 1, 1, 0, 0, 1], dtype=bool)
        emp, model, se = self._mc(0.004, keep)
        self.assertLess(float(np.max(np.abs(emp - model) - 5 * se)), 2 * 2.0 * DT / SUB)


class TestBlurEstimation(unittest.TestCase):
    def test_cve_unbiased_and_noblur_mle_biased_when_blur_dominates(self) -> None:
        d, sigma, n, tracks = 3.0, 0.005, 40, 300
        rng = np.random.default_rng(11)
        r = 1 / 6
        cve, blur_d, noblur_d = [], [], []
        frames = np.arange(n)
        for _ in range(tracks):
            x = blurred_track(n, d, sigma, DT, rng)
            y = blurred_track(n, d, sigma, DT, rng)
            inc = increments_from_track(frames, x, y, frames * DT)
            cve.append(cve_moments(inc.dx, inc.dy, DT)[0])
            blur_d.append(fit_brownian_blur(inc, r, DT).params["D"])
            noblur_d.append(fit_brownian(inc, MechanisticFitConfig()).params["D"])
        cve, blur_d, noblur_d = map(np.asarray, (cve, blur_d, noblur_d))
        self.assertLess(abs(cve.mean() / d - 1), 0.05)
        self.assertLess(abs(np.median(blur_d) / d - 1), 0.08)
        # with blur dominating (2 D R dt >> sigma^2), the no-blur fit pins sigma near 0 and underestimates D
        self.assertLess(np.median(noblur_d) / d, 0.9)


if __name__ == "__main__":
    unittest.main()


class TestBlurredSimulatorModule(unittest.TestCase):
    def test_module_simulator_matches_blur_covariance_and_drift_mean(self) -> None:
        from src.simulation.blurred import simulate_blurred_drift_diffusion
        d, sigma, v, n, reps, pulse = 1.0, 0.03, 5.0, 5, 6000, DT
        rng = np.random.default_rng(21)
        frames = np.arange(n)
        inc = increments_from_track(frames, np.zeros(n), np.zeros(n), frames * DT)
        xs = np.array([np.diff(simulate_blurred_drift_diffusion(n=n, dt=DT, d=d, velocity=v, angle=0.0, sigma=sigma,
                                                                pulse=pulse, rng=rng, substeps=200)[:, 0])
                       for _ in range(reps)])
        model = brownian_blur_covariance(inc, d, sigma, 1 / 6, DT)
        se = np.sqrt((np.outer(np.diag(model), np.diag(model)) + model**2) / reps)
        self.assertLess(float(np.max(np.abs(np.cov(xs, rowvar=False) - model) - 5 * se)), 2 * d * DT / 200 * 2)
        self.assertLess(float(np.max(np.abs(xs.mean(axis=0) - v * DT) / np.sqrt(np.diag(model) / reps))), 5.0)

    def test_simulator_rejects_bad_window(self) -> None:
        from src.simulation.blurred import simulate_blurred_drift_diffusion
        with self.assertRaises(ValueError):
            simulate_blurred_drift_diffusion(n=3, dt=DT, d=1.0, velocity=0.0, angle=0.0, sigma=0.0, pulse=DT,
                                             start=0.005, rng=np.random.default_rng(0))
