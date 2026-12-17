"""Tests for src/evaluation/conditional_reliability.py."""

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

from src.evaluation.conditional_reliability import (
    ScaleModel,
    assert_observable,
    build_observable_features,
    conformal_multiplier,
    spearman,
    stratified_bootstrap_indices,
    within_group_mean_rho,
)


class TestConditionalReliability(unittest.TestCase):
    def test_scale_model_recovers_heteroscedastic_scale(self) -> None:
        rng = np.random.default_rng(0)
        x = pd.DataFrame({"a": rng.normal(size=20000), "b": rng.normal(size=20000)})
        log_s = -1.0 + 0.5 * x.a  # b is irrelevant
        e = np.exp(log_s) * rng.standard_normal(len(x))
        m = ScaleModel(("a", "b"), ridge=0.0).fit(x, e)
        pred = np.log(m.predict_scale(x))
        self.assertTrue(m.converged_)
        self.assertLess(np.max(np.abs(pred - log_s)), 0.08)

    def test_scale_model_imputes_with_calibration_median(self) -> None:
        x = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan]})
        m = ScaleModel(("a",)).fit(x.iloc[:3], np.array([0.1, 0.2, 0.3]))
        self.assertEqual(m.medians_["a"], 2.0)
        self.assertTrue(np.all(np.isfinite(m.predict_scale(x))))

    def test_conformal_multiplier_coverage(self) -> None:
        rng = np.random.default_rng(1)
        s = np.exp(rng.normal(size=4000))
        e = 1.7 * s * rng.standard_normal(4000)
        k = conformal_multiplier(np.abs(e[:2000]), s[:2000])
        cov = np.mean(np.abs(e[2000:]) <= k * s[2000:])
        self.assertAlmostEqual(cov, 0.95, delta=0.015)
        self.assertAlmostEqual(k, 1.7 * 1.96, delta=0.25)
        self.assertEqual(conformal_multiplier(np.ones(5), np.ones(5)), math.inf)

    def test_leakage_guard(self) -> None:
        for bad in ("truth_D", "condition", "split", "track_id", "replicate"):
            with self.assertRaises(ValueError):
                assert_observable([bad])
        raw = pd.DataFrame({"q_n_observations": [10], "q_gap_fraction": [0.0], "q_max_gap_frames": [1],
                            "q_step_kurtosis": [3.0], "q_cve_status": ["ok"], "q_cve_reduced_noise": [0.1],
                            "brownian_D_se": [0.2], "truth_D": [99.0], "condition": ["c"]})
        f = build_observable_features(raw, "brownian")
        raw2 = raw.assign(truth_D=-1.0, condition="other")
        pd.testing.assert_frame_equal(f, build_observable_features(raw2, "brownian"))
        self.assertTrue(math.isnan(build_observable_features(raw.assign(brownian_D_se=np.inf), "brownian").log_fisher_se[0]))

    def test_within_group_and_bootstrap(self) -> None:
        # Pooled rank correlation can be strong while within-group correlation is zero.
        rng = np.random.default_rng(2)
        g = np.repeat([0, 1, 2], 200)
        score = g + 0.01 * rng.normal(size=600)
        target = g + rng.normal(scale=0.1, size=600)
        df = pd.DataFrame({"g": g, "s": score, "t": target})
        self.assertGreater(spearman(df.s, df.t), 0.8)
        self.assertLess(abs(within_group_mean_rho(df, "s", "t", "g")), 0.1)
        idx = stratified_bootstrap_indices(g, rng)
        self.assertEqual(np.bincount(g[idx]).tolist(), [200, 200, 200])


if __name__ == "__main__":
    unittest.main()
