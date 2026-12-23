import json
import unittest

import numpy as np
import pandas as pd

from examples import e5_run as run
from examples import e5_score as sc


class TestE5Score(unittest.TestCase):
    def data(self, crowded_hit):
        rng, rows, vids = np.random.default_rng(0), [], []
        for c in run.grid():
            for i in range(60):
                vids.append({**c, "video": i, "median_error_ratio": 1.0})
                for name, *_ in run.arms(c):
                    p = crowded_hit if c["density"] == 25 and name != "ideal_links" else 0.955
                    hit = rng.random(10) < p
                    rows.append(pd.DataFrame({**c, "video": i, "track": range(10), "method": name, "category": "identified", "log_D_true": 0.0,
                                              "lower": np.where(hit, -0.5, 0.1), "upper": 0.6, "n_owners": 1}))
        return sc.measure(pd.concat(rows, ignore_index=True)), pd.DataFrame(vids)

    def test_detects_loss_from_linking(self):
        res = sc.evaluate(*self.data(0.80))
        self.assertEqual(len(res), 10)
        for r in res:
            m = r["methods"]
            self.assertTrue(m["ideal_links"]["acceptable"] and r["noise_ok"])
            self.assertEqual(m["video"]["acceptable"], r["density"] == 5)
            self.assertEqual(r["linking_effect"][1] > 0.05, r["density"] == 25)
        json.dumps(res)

    def test_bootstrap_respects_video_clusters(self):
        # All tracks of a video share the outcome: the interval must be much wider than for independent tracks.
        g = pd.DataFrame({"cell": 0, "video": np.repeat(range(60), 10), "hit": np.repeat(np.arange(60) >= 6, 10)})
        p, lo, hi = sc.boot_share(g)
        self.assertAlmostEqual(p, 0.9)
        self.assertGreater(hi - lo, 0.12)

    def test_grid_has_no_blurred_confined_cells(self):
        self.assertEqual(len(run.grid()), 20)
        self.assertFalse([c for c in run.grid() if c["class"] == "confined" and c["exposure"] == 1.0])
        with self.assertRaises(SystemExit):
            run.check_freeze(None)


if __name__ == "__main__":
    unittest.main()
