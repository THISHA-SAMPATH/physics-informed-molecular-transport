"""A video without molecules must give no tracks and no intervals, and must not crash."""

import unittest
from unittest import mock

from examples import e5_finish_empty_video as fin, e5_run as r


class EmptyVideoTest(unittest.TestCase):
    def test_empty_video_gives_no_rows(self):
        cell = {**r.grid()[0], "density": 0}
        with self.assertRaises(IndexError):  # the frozen code, for the record; needs at least one false detection
            r.analyse_video(r.grid()[0], 23, r.E5_SEED)
        with mock.patch.object(r.v, "simulate_video", fin.simulate_video):
            for c, video in ((r.grid()[0], 23), (cell, 0)):
                rows, info = r.analyse_video(c, video, r.E5_SEED)
                self.assertEqual((rows, info["n_ideal"]), ([], 0))


if __name__ == "__main__":
    unittest.main()
