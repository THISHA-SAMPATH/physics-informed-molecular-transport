import math
import unittest

import numpy as np
import pandas as pd

from examples import e1_motion_type as e1, real_run as rr, real_score as rs
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track


def rows(psi, half, status="crossed", l=(0.0, 0.0, 0.0), m=20):
    return {c: {"model": c, "category": "identified", "log_d_hat": psi, "lower": psi - half, "upper": psi + half, "lower_status": status,
                "upper_status": status, "l_ml": v, "m_increments": m} for c, v in zip(rs.MODELS, l)}


class Fits(unittest.TestCase):
    def test_same_as_e1(self):
        inc, ext, _ = e1.simulate(e1.grid()[1], np.random.default_rng(3))
        cfg = MechanisticFitConfig()
        old = {(r["sigma_mode"], r["model"]): r for r in e1.analyse(inc, ext, cfg)}
        for mode in ("external", "free"):
            for r in rr.fit_classes(inc, mode, ext, cfg):
                for k in ("lower", "upper", "l_ml"):
                    self.assertAlmostEqual(r[k], old[mode, r["model"]][k], places=9)

    def test_rescaling_leaves_ratios_unchanged(self):
        x, y, _ = rr.control_track(0, 5, np.array([30]))
        cfg = MechanisticFitConfig()
        f = np.arange(15)
        a, b = (rr.fit_classes(increments_from_track(f, s * x[:15], s * y[:15], f * rr.STEP), "free", math.nan, cfg)[0] for s in (0.1, 0.16))
        for k in ("lower", "upper"):
            if a[k.replace("er", "er_status")] == "crossed":
                self.assertAlmostEqual(b[k] - a[k], 2 * math.log(1.6), places=2)


class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = list(rr.simulated_recordings(np.random.default_rng(1), count=1, seconds=15))
        cls.out, cls.info = rr.r1_tracks(cls.recs, 7, {300: 40, 100: 40})

    def test_reference_and_scaling(self):
        self.assertAlmostEqual(self.info[0]["D_ref"], 0.163, delta=0.012)
        self.assertAlmostEqual(rr.D_THEORY, 0.1636, delta=0.001)

    def test_pieces_avoid_jumps_and_reference_seconds(self):
        _, x, force = self.recs[0]
        pieces, _ = rr.quiet_pieces(x, force)
        centre = np.round(x + force / 0.0515).astype(int)
        hidden = [min((centre[a:b] == 0).sum(), (centre[a:b] != 0).sum()) for a, b in pieces]
        self.assertLess(max(hidden), 30)  # two jumps within 0.3 ms cannot be seen; they are rare
        self.assertLess(np.mean(np.array(hidden) > 0), 0.03)
        s = 100_000
        for a, b in rr.by_second(pieces, 1):
            self.assertTrue(a // s == (b - 1) // s and (a // s) % 2 == 1)
        self.assertTrue(all((a // s) % 2 == 0 for a, _ in rr.by_second(pieces, 0)))

    def test_no_data_used_twice(self):
        xy = self.out["xy_300_45"]
        first = xy[:, :, 0].ravel()
        self.assertEqual(first.size, np.unique(first).size)
        self.assertEqual(xy.shape[1:], (2, 45))


class Splits(unittest.TestCase):
    def test_parts(self):
        x, y = np.arange(65), 100 + np.arange(65)
        p = rr.split(x, y)
        self.assertTrue(all(a.size == b.size == 30 for a, b in p.values()))
        self.assertEqual((p["half_2"][0][0], p["half_2"][1][0]), (30, 130))
        self.assertEqual((p["cross_1"][0][0], p["cross_1"][1][0], p["cross_2"][0][0], p["cross_2"][1][0]), (0, 130, 100, 30))

    def test_disagreement_rule(self):
        a = rows(0.0, 1.0)["brownian"]
        self.assertFalse(rs.disagree(a, rows(1.40, 1.0)["brownian"]))
        self.assertTrue(rs.disagree(a, rows(1.42, 1.0)["brownian"]))
        self.assertTrue(rs.disagree(rows(1.42, 1.0)["brownian"], a))
        self.assertIsNone(rs.disagree(a, rows(9.0, 1.0, "open_at_bound")["brownian"]))

    def test_union_agrees_if_any_kept_pair_agrees(self):
        p1, p2 = rows(0.0, 0.5), rows(3.0, 0.5)
        self.assertTrue(rs.compare(p1, p2, "union"))
        p2["confined"] |= {"log_d_hat": 0.2, "lower": -0.3, "upper": 0.7}
        self.assertFalse(rs.compare(p1, p2, "union"))
        self.assertTrue(rs.compare(p1, p2, "brownian"))


class Verdicts(unittest.TestCase):
    def frame(self, se_factor, drift):
        rng, out = np.random.default_rng(2), []
        for group in ("control", "a"):
            f, d = (1.0, 0.0) if group == "control" else (se_factor, drift)
            for t in range(800):
                shift = rng.normal() * d
                z = rng.normal(size=4) * 0.3
                psi = {"half_1": z[0] - shift, "half_2": z[1] + shift, "cross_1": z[2], "cross_2": z[3]}
                for part, v in psi.items():
                    out += [{"group": group, "movie": t % 20, "track": t, "n": 60, "part": part, **r} for r in rows(v, 1.96 * 0.3 / f).values()]
        return {(r["method"], r["group"]): r for r in rs.r2_evaluate(rs.r2_pairs(pd.DataFrame(out)))}["brownian", "a"]

    def test_good_narrow_and_changing(self):
        good, narrow, change = self.frame(1.0, 0.0), self.frame(1.6, 0.0), self.frame(1.0, 0.6)
        self.assertEqual((good["R2a"], good["R2b_changes"]), ("consistent", False))
        self.assertAlmostEqual(good["expected"], 0.05, delta=0.02)
        self.assertEqual((narrow["R2a"], narrow["R2b_changes"]), ("too narrow", False))
        self.assertEqual((change["R2a"], change["R2b_changes"]), ("consistent", True))


if __name__ == "__main__":
    unittest.main()
