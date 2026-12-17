"""Tests for src/reliability/quality.py (observable quality diagnostics)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reliability.quality import extract_quality, track_quality

DT = 0.05


def _brownian(n: int, d: float, s: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true = np.cumsum(np.r_[np.zeros((1, 2)), rng.normal(0, math.sqrt(2 * d * DT), (n - 1, 2))], axis=0)
    return true + rng.normal(0, s, (n, 2)), np.arange(n)


class TestQuality(unittest.TestCase):
    def test_normal_track_fields(self) -> None:
        xy, f = _brownian(50, 0.3, 0.03, 1)
        q = track_quality(f, xy[:, 0], xy[:, 1], f * DT)
        self.assertEqual(q["track_status"], "ok")
        self.assertEqual((q["n_observations"], q["n_increments"], q["max_gap_frames"]), (50, 49, 1))
        self.assertAlmostEqual(q["duration"], 49 * DT)
        self.assertEqual(q["gap_fraction"], 0.0)
        self.assertAlmostEqual(q["sampling_irregularity"], 0.0, places=9)
        self.assertEqual(q["cve_status"], "ok")

    def test_cve_estimator_is_unbiased_monte_carlo(self) -> None:
        # Pooled moments over many tracks must recover D and sigma^2 (derivation check).
        d, s = 0.2, 0.04
        sq = cov = 0.0
        n_tracks, n = 400, 60
        for seed in range(n_tracks):
            xy, f = _brownian(n, d, s, seed)
            q = track_quality(f, xy[:, 0], xy[:, 1], f * DT)
            sq += q["cve_D"]
            cov += q["cve_sigma2"]
        self.assertAlmostEqual(sq / n_tracks, d, delta=0.05 * d)  # ~5 Monte-Carlo SE
        self.assertAlmostEqual(cov / n_tracks, s * s, delta=0.25 * s * s)  # ~3.5 Monte-Carlo SE

    def test_gapped_track_uses_only_single_frame_pairs(self) -> None:
        xy, f = _brownian(80, 0.3, 0.03, 2)
        keep = np.ones(80, bool)
        keep[[5, 6, 20, 41, 42, 43, 60]] = False
        q = track_quality(f[keep], xy[keep, 0], xy[keep, 1], f[keep] * DT)
        self.assertEqual(q["n_missing_frames"], 7)
        self.assertAlmostEqual(q["gap_fraction"], 7 / 80)
        self.assertEqual(q["max_gap_frames"], 4)
        self.assertLess(q["cve_n_increments"], q["n_increments"])
        self.assertIn(q["cve_status"], ("ok", "nonpositive_estimate"))

    def test_short_track_reports_insufficient(self) -> None:
        xy, f = _brownian(6, 0.3, 0.03, 3)
        q = track_quality(f, xy[:, 0], xy[:, 1], f * DT)
        self.assertEqual(q["cve_status"], "insufficient_data")
        self.assertTrue(math.isnan(q["cve_D"]) and math.isnan(q["cve_reduced_noise"]))
        one = track_quality([0], [0.0], [0.0], [0.0])
        self.assertEqual(one["track_status"], "insufficient_observations")

    def test_immobile_track_is_not_fabricated(self) -> None:
        f = np.arange(30)
        q = track_quality(f, np.zeros(30), np.zeros(30), f * DT)
        self.assertEqual(q["step_kurtosis_status"], "zero_motion")
        self.assertEqual(q["cve_status"], "nonpositive_estimate")
        self.assertTrue(math.isnan(q["cve_reduced_noise"]))

    def test_irregular_sampling_unsupported(self) -> None:
        xy, f = _brownian(40, 0.3, 0.03, 4)
        t = f * DT
        t[10:] += 0.013  # one irregular interval
        q = track_quality(f, xy[:, 0], xy[:, 1], t)
        self.assertEqual(q["cve_status"], "unsupported_irregular_sampling")
        self.assertGreater(q["sampling_irregularity"], 0)

    def test_degenerate_inputs(self) -> None:
        self.assertEqual(track_quality([0, 1, 1], [0, 1, 2], [0, 1, 2], [0, .05, .05])["track_status"], "invalid_unordered")
        self.assertEqual(track_quality([0, 1, 2], [0, np.nan, 2], [0, 1, 2], [0, .05, .1])["track_status"], "invalid_nonfinite")
        self.assertEqual(track_quality([0, 1], [0, 1, 2], [0, 1], [0, .05])["track_status"], "invalid_length_mismatch")

    def test_dataframe_reads_only_observables(self) -> None:
        xy, f = _brownian(30, 0.3, 0.03, 5)
        df = pd.DataFrame({"track_id": 7, "frame": f, "x": xy[:, 0], "y": xy[:, 1], "time": f * DT,
                           "motion_model": "brownian", "diffusion_coefficient": 99.0})
        a = extract_quality(df)
        b = extract_quality(df.drop(columns=["motion_model", "diffusion_coefficient"]))
        pd.testing.assert_frame_equal(a, b)
        with self.assertRaises(ValueError):
            extract_quality(df.drop(columns=["time"]))

    def test_scale_behaviour(self) -> None:
        xy, f = _brownian(200, 0.1, 0.08, 6)  # high noise so the estimate is positive
        a = track_quality(f, xy[:, 0], xy[:, 1], f * DT)
        self.assertEqual(a["cve_status"], "ok")
        b = track_quality(f, 3 * xy[:, 0], 3 * xy[:, 1], f * DT)
        self.assertAlmostEqual(b["cve_reduced_noise"], a["cve_reduced_noise"], places=9)
        self.assertAlmostEqual(b["step_kurtosis"], a["step_kurtosis"], places=9)
        self.assertAlmostEqual(b["cve_D"], 9 * a["cve_D"], places=9)


if __name__ == "__main__":
    unittest.main()
