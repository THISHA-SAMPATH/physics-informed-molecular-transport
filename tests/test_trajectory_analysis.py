"""Unit tests for Phase 1 coordinate-unit trajectory displacement analysis.

All test inputs in this file are programmatic software test fixtures and do not
represent experimental biological observations.
"""

from __future__ import annotations

import io
import math
import unittest

import pandas as pd

from src.data import (
    compute_frame_displacements,
    load_trajectory_csv,
    summarize_tracks,
    summarize_trajectories,
)


class TestTrajectoryAnalysis(unittest.TestCase):
    """Tests for frame-to-frame displacements, track summaries, and statistics."""

    def test_multiple_tracks_and_missing_frames_analysis(self) -> None:
        csv_text = (
            "track_id,frame,x,y,time\n"
            "A,0,0.0,0.0,0.0\n"
            "A,1,3.0,4.0,1.0\n"
            "A,3,3.0,10.0,3.0\n"
            "B,0,1.0,1.0,0.0\n"
            "B,1,1.0,3.0,1.0\n"
            "C,2,5.0,5.0,2.0\n"
        )
        dataset = load_trajectory_csv(io.StringIO(csv_text))
        summary = summarize_trajectories(dataset)

        disp = summary.displacements
        self.assertEqual(len(disp), 3)
        self.assertIn("dt", disp.columns)

        # Track A has 2 observed steps: (0->1: dist 5.0, delta_frame=1) and (1->3: dist 6.0, delta_frame=2).
        track_a_disp = disp.loc[disp["track_id"] == "A"].reset_index(drop=True)
        self.assertAlmostEqual(track_a_disp.loc[0, "displacement"], 5.0)
        self.assertTrue(bool(track_a_disp.loc[0, "is_consecutive_frame"]))
        self.assertAlmostEqual(track_a_disp.loc[1, "displacement"], 6.0)
        self.assertFalse(bool(track_a_disp.loc[1, "is_consecutive_frame"]))
        self.assertEqual(int(track_a_disp.loc[1, "delta_frame"]), 2)
        self.assertAlmostEqual(track_a_disp.loc[1, "dt"], 2.0)

        track_table = summary.track_summary.set_index("track_id")
        # Track A summary
        self.assertEqual(int(track_table.loc["A", "num_observations"]), 3)
        self.assertEqual(int(track_table.loc["A", "num_displacements"]), 2)
        self.assertEqual(int(track_table.loc["A", "frame_span"]), 4)
        self.assertEqual(int(track_table.loc["A", "num_missing_frames"]), 1)
        self.assertEqual(int(track_table.loc["A", "num_consecutive_steps"]), 1)
        self.assertAlmostEqual(float(track_table.loc["A", "mean_displacement"]), 5.5)
        self.assertAlmostEqual(
            float(track_table.loc["A", "mean_consecutive_displacement"]), 5.0
        )
        self.assertAlmostEqual(float(track_table.loc["A", "total_path_length"]), 11.0)
        self.assertAlmostEqual(
            float(track_table.loc["A", "net_displacement"]), math.hypot(3.0, 10.0)
        )

        # Track B summary
        self.assertEqual(int(track_table.loc["B", "num_observations"]), 2)
        self.assertAlmostEqual(float(track_table.loc["B", "mean_displacement"]), 2.0)

        # Single-observation Track C summary
        self.assertEqual(int(track_table.loc["C", "num_observations"]), 1)
        self.assertEqual(int(track_table.loc["C", "num_displacements"]), 0)
        self.assertEqual(int(track_table.loc["C", "num_missing_frames"]), 0)
        self.assertTrue(math.isnan(float(track_table.loc["C", "mean_displacement"])))
        self.assertAlmostEqual(float(track_table.loc["C", "total_path_length"]), 0.0)
        self.assertAlmostEqual(float(track_table.loc["C", "net_displacement"]), 0.0)

        # Track-length statistics across [3, 2, 1]
        stats = summary.length_statistics
        self.assertEqual(stats.num_tracks, 3)
        self.assertEqual(stats.total_observations, 6)
        self.assertEqual(stats.num_single_observation_tracks, 1)
        self.assertEqual(stats.min_length, 1)
        self.assertEqual(stats.max_length, 3)
        self.assertAlmostEqual(stats.mean_length, 2.0)
        self.assertAlmostEqual(stats.median_length, 2.0)
        self.assertAlmostEqual(stats.std_length, 1.0)

        self.assertIn("coordinate units", summary.units_note.lower())

    def test_single_observation_dataset_only(self) -> None:
        df = pd.DataFrame(
            {"track_id": [10, 20], "frame": [0, 3], "x": [1.0, 2.0], "y": [1.0, 4.0]}
        )
        disp = compute_frame_displacements(df)
        self.assertTrue(disp.empty)
        self.assertIn("displacement", disp.columns)

        track_summary = summarize_tracks(df)
        self.assertEqual(len(track_summary), 2)
        self.assertTrue((track_summary["num_displacements"] == 0).all())
        self.assertTrue((track_summary["total_path_length"] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
