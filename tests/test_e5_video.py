import math
import unittest

import numpy as np

from examples import e5_video as v

CAM = v.Camera()


class TestVideo(unittest.TestCase):
    def spots(self, photons, k=1500, seed=0):
        """Patches with one spot at a known random sub-pixel position."""
        rng = np.random.default_rng(seed)
        s = CAM.psf / CAM.pixel
        xy = rng.uniform(-0.5, 0.5, size=(k, 2))
        p = np.column_stack([xy, np.full(k, photons), np.full(k, CAM.background), np.full(k, s)])
        mu, _ = v._model(p, np.arange(9) - 4.0)
        return rng.poisson(mu) + rng.normal(0, CAM.read_noise, mu.shape), xy

    def test_model_derivatives(self):
        p = np.array([[0.2, -0.3, 500.0, 5.0, 1.2]])
        c = np.arange(9) - 4.0
        _, g = v._model(p, c)
        for i, h in enumerate((1e-5, 1e-5, 1e-3, 1e-4, 1e-5)):
            q = np.zeros((1, 5))
            q[0, i] = h
            num = (v._model(p + q, c)[0] - v._model(p - q, c)[0]) / (2 * h)
            np.testing.assert_allclose(g[:, i], num, atol=1e-5)

    def test_fit_is_unbiased_and_reports_its_true_error(self):
        for photons in (300.0, 1000.0):
            patches, xy = self.spots(photons)
            p, sd = v.fit_spots(patches, CAM)
            err = p[:, :2] - xy
            self.assertLess(abs(err.mean()), 4 * err.std() / math.sqrt(err.size))
            self.assertAlmostEqual(err.std() / math.sqrt(np.mean(sd**2)), 1.0, delta=0.08)

    def test_brownian_displacement_and_blur(self):
        # Displacement variance of exposure-averaged positions is 2 D dt (1 - 2 R) with R = exposure / 6
        for exposure in (0.2, 1.0):
            _, t = v.simulate_video(motion="brownian", d=0.2, density=60, photons=10, exposure=exposure, frames=60, life=1e9,
                                    rng=np.random.default_rng(1))
            step = np.concatenate([np.diff(t["x"], axis=1).ravel(), np.diff(t["y"], axis=1).ravel()])
            self.assertAlmostEqual(np.nanvar(step) / (2 * 0.2 * CAM.dt * (1 - 2 * exposure / 6)), 1.0, delta=0.05)

    def test_link_simple_gap_and_far_jump(self):
        tr = v.Tracker(min_length=2)
        loc = {"frame": np.array([0, 0, 1, 1, 3, 4]), "x": np.array([0.0, 5.0, 0.1, 5.1, 0.2, 9.0]), "y": np.zeros(6)}
        self.assertEqual(sorted(t.tolist() for t in v.link(loc, tr)), [[0, 2, 4], [1, 3]])

    def test_empty_video_gives_few_false_spots_and_no_tracks(self):
        im, _ = v.simulate_video(motion="brownian", d=0.1, density=0, photons=100, exposure=1.0, frames=40, rng=np.random.default_rng(2))
        loc = v.localise(im, CAM, v.Tracker())
        self.assertLess(loc["frame"].size / 40, 0.5)
        self.assertEqual(v.link(loc, v.Tracker()), [])

    def test_sparse_bright_video_is_tracked(self):
        im, t = v.simulate_video(motion="brownian", d=0.05, density=4, photons=1000, exposure=0.2, frames=50, rng=np.random.default_rng(3))
        loc, tr = v.localise(im, CAM, v.Tracker()), v.Tracker()
        owner = v.match_truth(loc, t)
        self.assertGreater((owner >= 0).mean(), 0.97)
        for track in v.link(loc, tr):
            self.assertGreater(np.unique(owner[track], return_counts=True)[1].max() / track.size, 0.9)


if __name__ == "__main__":
    unittest.main()
