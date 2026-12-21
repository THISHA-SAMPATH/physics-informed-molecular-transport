"""Tests for the Spot-On loader on a synthetic archive with the published layout (no real data needed)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import zipfile

from src.data.schema import TrajectoryValidationError
from src.data.spoton import list_files, load_cell, parse_name

GOOD = "U2OS_Halo-3xNLS_PA-JF549_1ms-561nm_100Hz_rep4_cell02.csv"
CSV = "frame,t,trajectory,x,y\n7,0.07,1,6.8,2.6\n30,0.3,4,6.38,10.77\n31,0.31,4,6.55,10.68\n33,0.33,4,6.20,10.70\n"


def _zip(tmp: Path, name: str, text: str) -> Path:
    p = tmp / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("/", "")
        z.writestr(name, text)
    return p


class TestSpotOn(unittest.TestCase):
    def test_parse_name(self) -> None:
        f = parse_name(GOOD)
        self.assertEqual((f.protein, f.excitation, f.rate_hz, f.replicate, f.cell), ("Halo-3xNLS", "1ms", 100, 4, 2))
        self.assertEqual(parse_name("U2OS_H2B-Halo-SNAP_PA-JF549_cont-561nm_100Hz_rep3_cell01.csv").excitation, "cont")
        with self.assertRaises(TrajectoryValidationError):
            parse_name("something_else.csv")

    def test_load_maps_schema_units_and_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            z = _zip(Path(d), GOOD, CSV)
            self.assertEqual([f.name for f in list_files(z)], [GOOD])
            df, meta, info = load_cell(z, GOOD)
        self.assertEqual(list(df.columns[:5]), ["track_id", "frame", "x", "y", "time"])
        self.assertEqual(df.track_id.nunique(), 2)
        self.assertTrue(df.track_id.str.startswith(info.stem + ":").all())
        self.assertEqual((meta.coordinate_units, meta.time_units, meta.frame_interval), ("um", "s", 0.01))
        t4 = df[df.track_id.str.endswith(":4")].frame.tolist()
        self.assertEqual(t4, [30, 31, 33])  # the gap is preserved, not filled

    def test_time_inconsistent_with_rate_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            z = _zip(Path(d), GOOD, CSV.replace("0.31", "0.32"))
            with self.assertRaises(TrajectoryValidationError):
                load_cell(z, GOOD)

    def test_unexpected_columns_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            z = _zip(Path(d), GOOD, CSV.replace("trajectory", "track"))
            with self.assertRaises(TrajectoryValidationError):
                load_cell(z, GOOD)


if __name__ == "__main__":
    unittest.main()
