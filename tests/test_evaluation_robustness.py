"""Tests for single-factor perturbations, metrics, and the OOD evaluation generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.ood_benchmark import (
    SHIFT_PRESETS,
    V1_EMPIRICAL_BOUNDS,
    generate_evaluation_set,
)
from src.evaluation.robustness import (
    add_localization_noise,
    bootstrap_mean_ci,
    classification_metrics,
    drop_observations,
    multiclass_brier,
    truncate_tracks,
)

V1_PROVENANCE = REPO_ROOT / "data" / "synthetic" / "randomized_reconstruction_20261216" / "provenance.json"


def _obs(n_tracks: int = 3, n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for tid in range(1, n_tracks + 1):
        xy = np.cumsum(rng.normal(size=(n, 2)), axis=0)
        rows.append(pd.DataFrame({"track_id": tid, "frame": np.arange(n), "x": xy[:, 0], "y": xy[:, 1],
                                  "time": np.arange(n) * 0.05}))
    return pd.concat(rows, ignore_index=True)


class TestPerturbations(unittest.TestCase):
    def test_added_noise_changes_only_coordinates_and_is_deterministic(self) -> None:
        obs = _obs(2, 4000)
        a = add_localization_noise(obs, 0.05, base_seed=1, condition_code=7)
        b = add_localization_noise(obs, 0.05, base_seed=1, condition_code=7)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(a[["track_id", "frame", "time"]], obs[["track_id", "frame", "time"]])
        added = np.concatenate([a.x - obs.x, a.y - obs.y])
        self.assertAlmostEqual(float(np.std(added)), 0.05, delta=0.002)
        c = add_localization_noise(obs, 0.05, base_seed=1, condition_code=8)
        self.assertFalse(np.allclose(a.x, c.x))

    def test_noise_for_a_track_does_not_depend_on_other_tracks(self) -> None:
        obs = _obs(3)
        full = add_localization_noise(obs, 0.1, base_seed=3, condition_code=1)
        alone = add_localization_noise(obs[obs.track_id == 2], 0.1, base_seed=3, condition_code=1)
        np.testing.assert_array_equal(full[full.track_id == 2].x.to_numpy(), alone.x.to_numpy())

    def test_truncation(self) -> None:
        out = truncate_tracks(_obs(3, 40), 10)
        self.assertEqual(out.groupby("track_id").size().tolist(), [10, 10, 10])
        self.assertEqual(out.groupby("track_id").frame.max().tolist(), [9, 9, 9])
        with self.assertRaises(ValueError):
            truncate_tracks(_obs(), 2)

    def test_drop_observations(self) -> None:
        obs = _obs(3, 50)
        out = drop_observations(obs, 0.4, base_seed=2, condition_code=5)
        pd.testing.assert_frame_equal(out, drop_observations(obs, 0.4, base_seed=2, condition_code=5))
        for _, g in out.groupby("track_id"):
            self.assertEqual(g.frame.iloc[0], 0)
            self.assertEqual(g.frame.iloc[-1], 49)
            self.assertGreaterEqual(len(g), 3)
            self.assertTrue(np.all(np.diff(g.frame) >= 1))
            np.testing.assert_allclose(g.time.to_numpy(), g.frame.to_numpy() * 0.05)
        self.assertLess(len(out), len(obs))
        pd.testing.assert_frame_equal(drop_observations(obs, 0.0, base_seed=2, condition_code=5), obs)
        almost_all = drop_observations(obs, 0.999, base_seed=2, condition_code=5)
        self.assertTrue((almost_all.groupby("track_id").size() >= 3).all())


class TestMetrics(unittest.TestCase):
    def test_classification_metrics(self) -> None:
        labels = ["a", "b", "c"]
        res = classification_metrics(["a", "a", "b", "c"], ["a", "b", "b", "a"], labels)
        self.assertAlmostEqual(res.accuracy, 0.5)
        self.assertAlmostEqual(res.balanced_accuracy, (0.5 + 1.0 + 0.0) / 3)
        self.assertEqual(int(res.confusion.loc["a", "b"]), 1)
        self.assertEqual(res.per_class.set_index("label").loc["c", "recall"], 0.0)

    def test_brier(self) -> None:
        classes = ["a", "b"]
        self.assertEqual(multiclass_brier(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]), classes), 0.0)
        self.assertEqual(multiclass_brier(["a"], np.array([[0.0, 1.0]]), classes), 2.0)

    def test_bootstrap_ci(self) -> None:
        vals = np.r_[np.ones(70), np.zeros(30)]
        mean, lo, hi = bootstrap_mean_ci(vals, seed=1)
        self.assertAlmostEqual(mean, 0.7)
        self.assertTrue(lo < 0.7 < hi)
        self.assertEqual((mean, lo, hi), bootstrap_mean_ci(vals, seed=1))
        self.assertTrue(math.isnan(bootstrap_mean_ci(np.array([math.nan]))[0]))


class TestOODGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sets = {name: generate_evaluation_set(spec, tracks_per_class=4, base_seed=11)
                    for name, spec in SHIFT_PRESETS.items()}

    @unittest.skipUnless(V1_PROVENANCE.is_file(), "v1 provenance not present")
    def test_bounds_match_provenance(self) -> None:
        recorded = json.loads(V1_PROVENANCE.read_text(encoding="utf-8"))["known_facts"]["observed_parameter_bounds"]
        for key, bounds in V1_EMPIRICAL_BOUNDS.items():
            self.assertEqual(tuple(recorded[key]), tuple(bounds), msg=key)

    def test_deterministic_and_labels_separate(self) -> None:
        obs, labels = self.sets["sim_id"]
        obs2, labels2 = generate_evaluation_set(SHIFT_PRESETS["sim_id"], tracks_per_class=4, base_seed=11)
        pd.testing.assert_frame_equal(obs, obs2)
        self.assertEqual(list(obs.columns), ["track_id", "frame", "x", "y", "time"])
        self.assertEqual(labels.motion_model.value_counts().tolist(), [4] * 5)

    def test_spatial_scale_is_exact_rescaling(self) -> None:
        base, _ = self.sets["sim_id"]
        scaled, _ = self.sets["sim_spatial_scale_x2"]
        np.testing.assert_array_equal(base.frame, scaled.frame)
        np.testing.assert_allclose(scaled.x, 2.0 * base.x, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(scaled.y, 2.0 * base.y, rtol=1e-9, atol=1e-12)

    def test_diffusion_shift_is_paired(self) -> None:
        base, lab_b = self.sets["sim_id"]
        shifted, lab_s = self.sets["sim_diffusion_x4"]
        self.assertEqual(base.groupby("track_id").size().tolist(), shifted.groupby("track_id").size().tolist())
        pd.testing.assert_series_equal(lab_b.motion_model, lab_s.motion_model)
        self.assertFalse(np.allclose(base.x, shifted.x))


if __name__ == "__main__":
    unittest.main()
