"""Unit tests for chronological temporal-window feature extraction."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.baselines import select_observable_features
from src.features import (
    TEMPORAL_FEATURE_COLUMNS,
    TemporalWindowConfig,
    compute_single_track_temporal_features,
    extract_temporal_window_features,
)


class TestTemporalWindowFeatures(unittest.TestCase):
    """Tests for windowing, missing frames, short tracks, and chronological order."""

    def test_chronological_ordering_and_half_diff_sign(self) -> None:
        # First 10 observations: small steps (dx=1.0).
        # Next 10 observations: large steps (dx=4.0).
        # Provide rows intentionally shuffled to verify frame sorting before windowing.
        frames = np.arange(20, dtype=np.int64)
        xs = np.concatenate([np.arange(10, dtype=float), 10.0 + 4.0 * np.arange(10, dtype=float)])
        ys = np.zeros(20, dtype=float)

        perm = np.random.default_rng(7).permutation(20)
        cfg = TemporalWindowConfig(window_size=10, stride=10, min_window_observations=5)
        row = compute_single_track_temporal_features(
            track_id="chron",
            frames=frames[perm],
            positions=np.column_stack([xs[perm], ys[perm]]),
            config=cfg,
        )

        # Window 0 (frames 0..9): mean step = 1.0
        # Window 1 (frames 10..19): mean step = 34/9? Wait: x[10]=10, x[9]=9 (cross-window),
        # inside window 1 x=[10, 14, 18, ..., 46], all 9 steps = 4.0!
        self.assertAlmostEqual(row["local_mean_step_length_min"], 1.0)
        self.assertAlmostEqual(row["local_mean_step_length_max"], 4.0)
        self.assertAlmostEqual(row["local_mean_step_length_mean"], 2.5)
        self.assertAlmostEqual(row["local_mean_step_length_half_diff"], 3.0)

        # Reverse step profile (first half 4.0, second half 1.0) -> half_diff flips sign.
        xs_rev = np.concatenate([4.0 * np.arange(10, dtype=float), 40.0 + np.arange(10, dtype=float)])
        row_rev = compute_single_track_temporal_features(
            track_id="chron_rev",
            frames=frames,
            positions=np.column_stack([xs_rev, ys]),
            config=cfg,
        )
        self.assertAlmostEqual(row_rev["local_mean_step_length_half_diff"], -3.0)

    def test_missing_frames_inside_windows_not_interpolated(self) -> None:
        # Window 0: frames [0, 1, 3, 4, 5] -> steps (0->1:1.0), (1->3:gap=100.0 excluded!), (3->4:1.0), (4->5:1.0)
        # Window 1: frames [10, 12, 14, 16, 18] -> zero consecutive pairs -> all local metrics NaN
        frames = np.array([0, 1, 3, 4, 5, 10, 12, 14, 16, 18], dtype=np.int64)
        positions = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [101.0, 0.0],
                [102.0, 0.0],
                [103.0, 0.0],
                [200.0, 0.0],
                [210.0, 0.0],
                [220.0, 0.0],
                [230.0, 0.0],
                [240.0, 0.0],
            ]
        )
        cfg = TemporalWindowConfig(
            window_size=5, stride=5, min_window_observations=5, min_autocorr_pairs=3
        )
        row = compute_single_track_temporal_features(
            track_id="gapped",
            frames=frames,
            positions=positions,
            config=cfg,
        )
        # Only window 0 has consecutive pairs (all of length 1.0); window 1 has NaN.
        self.assertAlmostEqual(row["local_mean_step_length_mean"], 1.0)
        self.assertTrue(math.isnan(row["local_mean_step_length_std"]))
        self.assertTrue(math.isnan(row["local_mean_step_length_half_diff"]))
        # Window 0 only has 1 adjacent consecutive pair (3->4->5), < min_autocorr_pairs=3.
        self.assertTrue(math.isnan(row["local_displacement_autocorrelation_lag1_mean"]))

    def test_short_tracks_and_incomplete_trailing_windows(self) -> None:
        cfg = TemporalWindowConfig(window_size=10, stride=10, min_window_observations=5)

        # Too short (< 5 observations): all temporal features NaN.
        short_4 = compute_single_track_temporal_features(
            track_id="s4",
            frames=np.arange(4),
            positions=np.column_stack([np.arange(4, dtype=float), np.zeros(4)]),
            config=cfg,
        )
        for col in TEMPORAL_FEATURE_COLUMNS:
            self.assertTrue(math.isnan(short_4[col]), msg=f"{col} should be NaN")

        # Single window (6 observations): mean/min/max finite, std/half_diff NaN.
        short_6 = compute_single_track_temporal_features(
            track_id="s6",
            frames=np.arange(6),
            positions=np.column_stack([np.arange(6, dtype=float), np.zeros(6)]),
            config=cfg,
        )
        self.assertAlmostEqual(short_6["local_mean_step_length_mean"], 1.0)
        self.assertTrue(math.isnan(short_6["local_mean_step_length_std"]))
        self.assertTrue(math.isnan(short_6["local_mean_step_length_half_diff"]))

        # 12 observations -> window 0 [0:10], trailing stub [10:12] (len 2 < 5) excluded.
        # Put huge jump in trailing stub [10:12] and verify it is excluded.
        xs_12 = np.concatenate([np.arange(10, dtype=float), [100.0, 200.0]])
        row_12 = compute_single_track_temporal_features(
            track_id="s12",
            frames=np.arange(12),
            positions=np.column_stack([xs_12, np.zeros(12)]),
            config=cfg,
        )
        self.assertAlmostEqual(row_12["local_mean_step_length_max"], 1.0)
        self.assertTrue(math.isnan(row_12["local_mean_step_length_std"]))

    def test_dataframe_extractor_and_leakage_safety(self) -> None:
        df = pd.DataFrame(
            {
                "track_id": [1] * 15 + [2] * 3,
                "frame": list(range(15)) + [0, 1, 2],
                "x": list(np.arange(15, dtype=float)) + [0.0, 1.0, 2.0],
                "y": [0.0] * 18,
            }
        )
        out = extract_temporal_window_features(df)
        self.assertEqual(list(out.columns), ["track_id", *TEMPORAL_FEATURE_COLUMNS])
        self.assertEqual(len(out), 2)
        selected = select_observable_features(out, feature_columns=TEMPORAL_FEATURE_COLUMNS)
        self.assertEqual(selected, list(TEMPORAL_FEATURE_COLUMNS))


if __name__ == "__main__":
    unittest.main()
