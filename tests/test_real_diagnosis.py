import unittest

import numpy as np

from examples.real_diagnose_mechanisms import KINDS, simulate
from examples.real_diagnose_surrogates import alter


def track(seed=0, n=60):
    """Bursts common to x and y, in random directions."""
    rng = np.random.default_rng(seed)
    return np.cumsum(np.sqrt(rng.gamma(0.5, 2.0, n)) * rng.normal(size=(2, n)), axis=1)


class Alterations(unittest.TestCase):
    def setUp(self):
        self.xy = track()
        self.len = np.hypot(*np.diff(self.xy, axis=1))

    def lengths(self, version):
        return np.hypot(*np.diff(alter(self.xy, version, np.random.default_rng(1)), axis=1))

    def test_rotation_and_random_directions_keep_step_lengths(self):
        for v in ("rotated", "directions"):
            np.testing.assert_allclose(self.lengths(v), self.len, atol=1e-9)

    def test_shuffling_keeps_the_set_of_lengths(self):
        np.testing.assert_allclose(np.sort(self.lengths("shuffled")), np.sort(self.len), atol=1e-9)

    def test_evening_keeps_ranks(self):
        for v in ("evened", "evened+directions"):
            new = self.lengths(v)
            np.testing.assert_array_equal(np.argsort(new), np.argsort(self.len))

    def test_evening_gives_gaussian_tails_on_average(self):
        def fourth(xy):
            z = np.diff(xy, axis=1)
            return (z ** 4).mean() / (z ** 2).mean() ** 2
        for v in ("evened", "evened+directions"):
            old, new = np.mean([(fourth(track(i)), fourth(alter(track(i), v, np.random.default_rng(i)))) for i in range(200)], axis=0)
            self.assertGreater(old, 5)
            self.assertAlmostEqual(new, 3.0, delta=0.25)


class Mechanisms(unittest.TestCase):
    def test_step_variance_is_kept_on_average(self):
        xy = np.cumsum(np.random.default_rng(2).normal(size=(2, 60)), axis=1)
        target = (np.diff(xy) ** 2).mean()
        for kind in KINDS:
            v = np.mean([(np.diff(simulate(xy, kind, np.random.default_rng(i))) ** 2).mean() for i in range(1500)])
            self.assertAlmostEqual(v / target, 1.0, delta=0.08, msg=kind)


if __name__ == "__main__":
    unittest.main()
