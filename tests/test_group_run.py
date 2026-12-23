import unittest

import numpy as np
import pandas as pd

from examples import group_data, group_run as r


class GroupRun(unittest.TestCase):
    def test_noise_free_removes_localization_noise(self):
        rng = np.random.default_rng(1)
        n = 4000  # random error of the estimate about 0.03 in ln
        p = np.cumsum(rng.normal(0, .3, (n, 30, 2)), axis=1) + rng.normal(0, .4, (n, 30, 2))
        d = pd.DataFrame({"track": np.repeat(np.arange(n), 30), "frame": np.tile(np.arange(30), n), "x": p[..., 0].ravel(), "y": p[..., 1].ravel()})
        self.assertAlmostEqual(r.noise_free(d), np.log(2 * .3 ** 2), delta=.1)

    def test_mrna_reader_handles_both_separators(self):
        head = ["Label", "ID", "TRACK_ID", "QUALITY", "POSITION_X", "POSITION_Y", "POSITION_T", "FRAME"]
        a = ",".join(head) + "\nID1,1,7,2,1.5,2.5,0.25,1\n"
        b = ";".join(head) + "\nID1;1;7;2;1,5;2,5;0,25;1\n"
        for text in (a, b):
            d = group_data.read_mrna(text.encode())
            self.assertEqual(d[["track", "frame", "x", "y", "t"]].values.tolist(), [[7, 1, 1.5, 2.5, .25]])

    def test_frame_interval_rules(self):
        k = lambda g, dt: group_data.keep({"data": "mrna", "group": g, "dt_file": dt})
        self.assertEqual([k("Tsr-24xMS2", .25), k("Tsr-24xMS2", 1.), k("CFP-24xMS2", .15), k("CFP-24xMS2", .25), k("noAUGTsr-24xMS2", .25), k("Tsr-24xMS2", np.nan)], [True, False, True, False, False, False])

    def test_repeats_and_control(self):
        rng = np.random.default_rng(2)
        ms = [{"group": g, "batch": b, "v": rng.normal(s, .1, 20)} for g, s in (("a", 0), ("b", 3)) for b in "12" for _ in range(4)]
        self.assertEqual(len(r.repeats(ms)), 2)
        self.assertTrue(r.control(ms, ("a", "b"))["pass"])


if __name__ == "__main__":
    unittest.main()
