"""Unit tests for SPT trajectory CSV loading and validation.

All test inputs in this file are programmatic software test fixtures and do not
represent experimental biological observations.
"""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data import (
    TrajectoryMetadata,
    TrajectoryValidationError,
    load_trajectory_csv,
    validate_trajectory_dataframe,
)


class TestTrajectoryLoaderAndValidation(unittest.TestCase):
    """Tests for CSV loading and structural/numeric trajectory validation."""

    def test_valid_csv_without_time_column(self) -> None:
        csv_text = (
            "track_id,frame,x,y\n"
            "2,1,1.0,2.0\n"
            "1,0,0.0,0.0\n"
            "1,1,3.0,4.0\n"
            "2,0,0.0,1.0\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "fixture_valid.csv"
            csv_path.write_text(csv_text, encoding="utf-8")

            dataset = load_trajectory_csv(csv_path)

        self.assertEqual(dataset.report.num_tracks, 2)
        self.assertEqual(dataset.report.num_observations, 4)
        self.assertEqual(dataset.report.track_lengths, {1: 2, 2: 2})
        self.assertEqual(dataset.report.track_frame_spans, {1: 2, 2: 2})
        self.assertEqual(dataset.report.total_missing_frames, 0)
        self.assertFalse(dataset.report.has_time_column)
        self.assertIsNone(dataset.metadata.coordinate_units)
        self.assertIsNone(dataset.metadata.frame_interval)
        self.assertFalse(dataset.metadata.has_physical_scale)
        # Verify deterministic sorting by (track_id, frame).
        self.assertEqual(dataset.data["track_id"].tolist(), [1, 1, 2, 2])
        self.assertEqual(dataset.data["frame"].tolist(), [0, 1, 0, 1])

    def test_valid_csv_with_optional_time_column_and_metadata(self) -> None:
        csv_text = (
            "track_id,frame,x,y,time\n"
            "particle_a,0,0.0,0.0,0.0\n"
            "particle_a,1,1.5,2.0,0.1\n"
        )
        meta = TrajectoryMetadata(
            coordinate_units="um", time_units="s", frame_interval=0.1
        )
        dataset = load_trajectory_csv(io.StringIO(csv_text), metadata=meta)

        self.assertTrue(dataset.report.has_time_column)
        self.assertTrue(dataset.metadata.has_physical_scale)
        self.assertEqual(dataset.report.num_tracks, 1)
        self.assertEqual(dataset.report.num_observations, 2)

    def test_missing_required_columns_raises(self) -> None:
        csv_text = "track_id,frame,x\n1,0,0.0\n1,1,1.0\n"
        with self.assertRaises(TrajectoryValidationError) as ctx:
            load_trajectory_csv(io.StringIO(csv_text))
        self.assertIn("y", str(ctx.exception))

    def test_invalid_coordinates_rejected(self) -> None:
        cases = [
            "track_id,frame,x,y\n1,0,abc,1.0\n",
            "track_id,frame,x,y\n1,0,1.0,nan\n",
            "track_id,frame,x,y\n1,0,inf,1.0\n",
            "track_id,frame,x,y\n1,0,1.0,-inf\n",
            "track_id,frame,x,y\n1,0,,1.0\n",
        ]
        for csv_text in cases:
            with self.subTest(csv_text=csv_text):
                with self.assertRaises(TrajectoryValidationError):
                    load_trajectory_csv(io.StringIO(csv_text))

    def test_boolean_and_non_integer_frame_rejected(self) -> None:
        bool_df = pd.DataFrame(
            {"track_id": [1, 1], "frame": [0, 1], "x": [True, False], "y": [0.0, 1.0]}
        )
        with self.assertRaises(TrajectoryValidationError):
            validate_trajectory_dataframe(bool_df)

        float_frame_csv = "track_id,frame,x,y\n1,0,0.0,0.0\n1,1.5,1.0,1.0\n"
        with self.assertRaises(TrajectoryValidationError) as ctx:
            load_trajectory_csv(io.StringIO(float_frame_csv))
        self.assertIn("frame", str(ctx.exception))

    def test_decreasing_time_within_track_rejected(self) -> None:
        csv_text = (
            "track_id,frame,x,y,time\n"
            "1,0,0.0,0.0,0.2\n"
            "1,1,1.0,1.0,0.1\n"
        )
        with self.assertRaises(TrajectoryValidationError) as ctx:
            load_trajectory_csv(io.StringIO(csv_text))
        self.assertIn("time", str(ctx.exception))

    def test_duplicate_observations_rejected_and_detectable(self) -> None:
        csv_text = (
            "track_id,frame,x,y\n"
            "1,0,0.0,0.0\n"
            "1,1,1.0,1.0\n"
            "1,1,1.2,0.9\n"
        )
        with self.assertRaises(TrajectoryValidationError) as ctx:
            load_trajectory_csv(io.StringIO(csv_text))
        self.assertIn("duplicate", str(ctx.exception).lower())

        dataset = load_trajectory_csv(
            io.StringIO(csv_text), allow_duplicates=True
        )
        self.assertEqual(dataset.report.duplicate_observations, [(1, 1)])
        self.assertTrue(
            any("duplicate" in w.lower() for w in dataset.report.warnings)
        )

    def test_missing_frame_indices_identified(self) -> None:
        csv_text = (
            "track_id,frame,x,y\n"
            "1,0,0.0,0.0\n"
            "1,1,1.0,0.0\n"
            "1,4,4.0,0.0\n"
            "2,10,0.0,1.0\n"
            "2,12,0.0,3.0\n"
        )
        dataset = load_trajectory_csv(io.StringIO(csv_text))

        self.assertEqual(dataset.report.missing_frames_by_track[1], [2, 3])
        self.assertEqual(dataset.report.missing_frames_by_track[2], [11])
        self.assertEqual(dataset.report.total_missing_frames, 3)
        self.assertEqual(dataset.report.tracks_with_missing_frames, [1, 2])
        self.assertEqual(dataset.report.track_lengths, {1: 3, 2: 2})
        self.assertEqual(dataset.report.track_frame_spans, {1: 5, 2: 3})

    def test_single_observation_track_valid(self) -> None:
        csv_text = "track_id,frame,x,y\n42,5,3.5,-2.0\n"
        dataset = load_trajectory_csv(io.StringIO(csv_text))

        self.assertEqual(dataset.report.num_tracks, 1)
        self.assertEqual(dataset.report.num_observations, 1)
        self.assertEqual(dataset.report.track_lengths, {42: 1})
        self.assertEqual(dataset.report.track_frame_spans, {42: 1})
        self.assertEqual(dataset.report.missing_frames_by_track, {42: []})

    def test_empty_inputs_raise(self) -> None:
        # Completely empty file
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.csv"
            empty_path.write_text("", encoding="utf-8")
            with self.assertRaises(TrajectoryValidationError):
                load_trajectory_csv(empty_path)

        # Header-only CSV (0 rows)
        header_only = "track_id,frame,x,y\n"
        with self.assertRaises(TrajectoryValidationError):
            load_trajectory_csv(io.StringIO(header_only))

        # Empty DataFrame with required columns
        empty_df = pd.DataFrame(columns=["track_id", "frame", "x", "y"])
        with self.assertRaises(TrajectoryValidationError):
            validate_trajectory_dataframe(empty_df)

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_trajectory_csv(Path("nonexistent_fixture_file.csv"))

    def test_nan_inf_in_dataframe_rejected(self) -> None:
        bad_df = pd.DataFrame(
            {"track_id": [1, 1], "frame": [0, 1], "x": [0.0, np.inf], "y": [0.0, 1.0]}
        )
        with self.assertRaises(TrajectoryValidationError):
            validate_trajectory_dataframe(bad_df)


if __name__ == "__main__":
    unittest.main()
