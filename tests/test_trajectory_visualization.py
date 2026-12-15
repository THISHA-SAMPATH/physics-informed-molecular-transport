"""Unit tests for Phase 1 Matplotlib trajectory visualizations.

All test inputs in this file are programmatic software test fixtures and do not
represent experimental biological observations.
"""

from __future__ import annotations

import io
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import (
    load_trajectory_csv,
    plot_displacement_vs_frame,
    plot_multiple_tracks,
    plot_xy_trajectory,
)


class TestTrajectoryVisualization(unittest.TestCase):
    """Tests for Matplotlib x-y, multi-track, and displacement-vs-frame plots."""

    def setUp(self) -> None:
        self.single_track = load_trajectory_csv(
            io.StringIO(
                "track_id,frame,x,y\n"
                "1,0,0.0,0.0\n"
                "1,1,1.0,1.0\n"
                "1,2,2.0,0.5\n"
            )
        )
        self.multi_track = load_trajectory_csv(
            io.StringIO(
                "track_id,frame,x,y\n"
                "1,0,0.0,0.0\n"
                "1,1,1.0,0.0\n"
                "1,3,3.0,0.0\n"
                "2,0,0.0,2.0\n"
                "2,1,0.5,3.0\n"
            )
        )

    def test_plot_xy_trajectory_single_and_selected_track(self) -> None:
        fig, ax = plot_xy_trajectory(self.single_track)
        try:
            self.assertEqual(len(ax.lines), 1)
            self.assertIn("coordinate units", ax.get_xlabel())
            self.assertIn("coordinate units", ax.get_ylabel())
            self.assertIsNotNone(ax.get_legend())
        finally:
            plt.close(fig)

        # Multi-track requires track_id unless plot_multiple_tracks is used.
        with self.assertRaises(ValueError):
            plot_xy_trajectory(self.multi_track)

        fig2, ax2 = plot_xy_trajectory(self.multi_track, track_id=2)
        try:
            self.assertEqual(len(ax2.lines), 1)
        finally:
            plt.close(fig2)

    def test_plot_multiple_tracks(self) -> None:
        fig, ax = plot_multiple_tracks(self.multi_track)
        try:
            self.assertEqual(len(ax.lines), 2)
            legend = ax.get_legend()
            self.assertIsNotNone(legend)
            labels = [text.get_text() for text in legend.get_texts()]
            self.assertEqual(labels, ["Track 1", "Track 2"])
        finally:
            plt.close(fig)

    def test_plot_displacement_vs_frame(self) -> None:
        fig, ax = plot_displacement_vs_frame(self.multi_track)
        try:
            self.assertEqual(len(ax.lines), 2)
            self.assertEqual(ax.get_xlabel(), "End frame index")
            self.assertIn("Step displacement", ax.get_ylabel())
            self.assertIsNotNone(ax.get_legend())
        finally:
            plt.close(fig)

    def test_plot_displacement_vs_frame_single_observation_only(self) -> None:
        single_obs = load_trajectory_csv(
            io.StringIO("track_id,frame,x,y\n1,0,0.0,0.0\n")
        )
        fig, ax = plot_displacement_vs_frame(single_obs)
        try:
            self.assertEqual(len(ax.lines), 0)
            self.assertGreater(len(ax.texts), 0)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
