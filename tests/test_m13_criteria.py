import unittest

import numpy as np
import pandas as pd

from examples.m12_compare_bootstrap import combine
from examples.m13_evaluate_criteria import evaluate


def rows(cls, n, x, k, method, cover, n_id, n_tot=200, cell=0):
    out = []
    for i in range(n_tot):
        ident = i < n_id
        hit = i < round(cover * n_id)
        out.append({"cell": cell, "class": cls, "n_frames": n, "reduced_noise": x, "peclet": 2.0 if cls == "directed" else np.nan,
                    "kappa_dt": k, "gaps": "none", "blur_r": 0.0, "track": i, "method": method, "log_D_true": 0.0,
                    "category": "identified" if ident else "not_identified", "lower": -1.0 if hit else 0.5, "upper": 1.0,
                    "lower_status": "crossed", "upper_status": "crossed"})
    return out


class TestCriteria(unittest.TestCase):
    def make(self, full_cover, plain_cover):
        r, cell = [], 0
        for n, bonus in ((15, 0), (45, 30), (90, 60)):
            for x, pen in ((0.3, 0), (2.0, 40)):
                for k, kp in ((0.1, 0), (0.6, 20)):
                    for m, c in (("full_known", full_cover), ("full_ext", full_cover), ("plain", plain_cover)):
                        r += rows("confined", n, x, k, m, c, 110 + bonus - pen - kp, cell=cell)
                    cell += 1
        return pd.DataFrame(r)

    def test_good_method_passes(self):
        res, failing = evaluate(self.make(0.95, 0.60))
        self.assertTrue(all(r["pass"] for r in res["S1"]))
        self.assertTrue(all(r["pass"] for r in res["S2"] if r["regime"] == "confined"))
        self.assertEqual(len(failing), 0)
        self.assertTrue(all(np.sign(r["rho"]) == r["expected_sign"] for r in res["S3"]))
        self.assertGreater(res["S4"]["n_not_eligible"], 0)

    def test_undercovering_method_fails_and_is_listed(self):
        res, failing = evaluate(self.make(0.80, 0.80))
        self.assertFalse(any(r["pass"] for r in res["S1"]))
        self.assertFalse(any(r["pass"] for r in res["S2"]))
        self.assertEqual(len(failing), sum(r["n_eligible"] for r in res["S1"]))

    def test_no_eligible_cells_is_not_a_pass(self):
        res, _ = evaluate(pd.DataFrame(rows("confined", 15, 2.0, 0.6, "full_known", 1.0, 50) + rows("confined", 15, 2.0, 0.6, "plain", 0.5, 50)))
        self.assertFalse(res["S1"][0]["pass"])

    def test_bootstrap_join_rejects_different_tracks(self):
        g = pd.DataFrame(rows("confined", 10, 1.0, 0.3, "plain", 0.9, 5, 5))
        b = g.assign(method="boot_percentile")
        self.assertEqual(len(combine(b, g)), 10)
        with self.assertRaises(ValueError):
            combine(b, g.assign(log_D_true=0.1))
        with self.assertRaises(ValueError):
            combine(b, g[g.track < 3])


if __name__ == "__main__":
    unittest.main()
