import math
import unittest

import numpy as np

from examples import m12_bootstrap_subset as b
from examples import m12_dev_grid as dev


class TestBootstrapSubset(unittest.TestCase):
    def test_subset_is_the_fixed_54_cells(self):
        s = b.subset()
        self.assertEqual(len(s), 54)
        self.assertEqual({c["gaps"] for c in s}, {"none"})
        self.assertEqual({c["blur_r"] for c in s}, {0.0})

    def test_same_track_as_grid_and_reproducible(self):
        cell = next(c for c in b.subset() if c["class"] == "directed" and c["n_frames"] == 10)
        r1, r2 = b.run_track(cell, 3, 25), b.run_track(cell, 3, 25)
        _, d, sigma = dev.simulate(cell, np.random.default_rng(np.random.SeedSequence([dev.ROOT_SEED, cell["cell"], 3])))
        self.assertAlmostEqual(r1[0]["log_D_true"], math.log(d), places=12)
        self.assertAlmostEqual(r1[0]["sigma_true"], sigma, places=12)
        for a, c in zip(r1, r2):
            self.assertEqual((a["lower"], a["upper"]), (c["lower"], c["upper"]))

    def test_basic_interval_mirrors_percentile(self):
        cell = next(c for c in b.subset() if c["class"] == "brownian" and c["n_frames"] == 35)
        p, q = b.run_track(cell, 0, 25)
        self.assertEqual((p["method"], q["method"]), ("boot_percentile", "boot_basic"))
        self.assertAlmostEqual(q["lower"], 2 * p["log_d_hat"] - p["upper"], places=10)
        self.assertAlmostEqual(q["upper"], 2 * p["log_d_hat"] - p["lower"], places=10)


if __name__ == "__main__":
    unittest.main()
