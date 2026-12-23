import json
import math
import unittest

import numpy as np
import pandas as pd

from examples import e1_motion_type as e1
from examples import e2_competitors as e2
from examples import e2_run as run
from examples import e2_score as sc
from src.physics.gaussian_models import MechanisticFitConfig
from src.uncertainty.global_profile import GlobalProfile, TrackSpectra, profile_global
from src.uncertainty.identifiable_intervals import IntervalSpec

CFG = MechanisticFitConfig()


def fitted(cls, n, x, extra=None, seed=5, mode="external"):
    cell = {"cell": 0, "class": cls, "n_frames": n, "reduced_noise": x, "peclet": extra, "kappa_dt": extra}
    inc, s, _ = e1.simulate(cell, np.random.default_rng(seed))
    spec = IntervalSpec(cls, sigma_mode=mode, cfg=CFG, **({"sigma_ext": s} if mode == "external" else {}))
    sp = TrackSpectra(inc, CFG)
    return GlobalProfile(inc, spec, sp), profile_global(inc, spec, sp)


class TestIntervals(unittest.TestCase):
    def test_wald_se_equals_profile_curvature(self):
        for args in (("brownian", 45, 0.3), ("directed", 45, 0.3, 3.0), ("confined", 45, 0.03, 0.6)):
            prof, r = fitted(*args)
            w = e2.wald_interval(prof, r.log_d_hat, r.log_kappa_hat, r.log_sigma_hat)
            h = 0.1
            curv = -(prof(r.log_d_hat + h) - 2 * prof(r.log_d_hat) + prof(r.log_d_hat - h)) / h**2
            self.assertAlmostEqual((w["upper"] - w["lower"]) / (2 * e2.Z95) * math.sqrt(curv), 1.0, delta=0.03)

    def test_bayes_matches_known_posterior(self):
        # Negligible noise, Brownian: the posterior of log D is that of a scaled inverse chi-square with 2m degrees of freedom.
        from scipy.stats import chi2
        cell = {"cell": 0, "class": "brownian", "n_frames": 45, "reduced_noise": 1e-7, "peclet": None, "kappa_dt": None}
        inc, s, _ = e1.simulate(cell, np.random.default_rng(1))
        spec = IntervalSpec("brownian", sigma_mode="external", sigma_ext=s, cfg=CFG)
        b = e2.bayes_intervals(GlobalProfile(inc, spec, TrackSpectra(inc, CFG)))["bayes_et"]
        rss = float(np.sum((inc.dx**2 + inc.dy**2) / (2 * inc.delta)))
        self.assertAlmostEqual(b["lower"], math.log(rss / chi2.ppf(0.975, 2 * inc.m)), delta=0.01)
        self.assertAlmostEqual(b["upper"], math.log(rss / chi2.ppf(0.025, 2 * inc.m)), delta=0.01)

    def test_long_quiet_track_all_methods_agree(self):
        prof, r = fitted("brownian", 90, 0.03)
        others = [e2.wald_interval(prof, r.log_d_hat, r.log_kappa_hat, r.log_sigma_hat), *e2.bayes_intervals(prof).values()]
        for o in others:
            self.assertAlmostEqual(o["lower"], r.lower, delta=0.03)
            self.assertAlmostEqual(o["upper"], r.upper, delta=0.03)

    def test_wald_at_bound_is_not_identified(self):
        prof, r = fitted("brownian", 15, 0.3)
        self.assertEqual(e2.wald_interval(prof, math.log(1e-6), math.nan, r.log_sigma_hat)["category"], "not_identified")

    def test_hpd_not_longer_than_equal_tailed(self):
        b = e2.bayes_intervals(fitted("directed", 15, 2.0, 3.0)[0])
        self.assertLessEqual(b["bayes_hpd"]["upper"] - b["bayes_hpd"]["lower"], b["bayes_et"]["upper"] - b["bayes_et"]["lower"] + 0.02)


class TestRunnerAndScorer(unittest.TestCase):
    def test_grid_chunks_and_seeds(self):
        self.assertEqual(len(run.grid()), 45)
        self.assertEqual(sorted(c["cell"] for i in range(1, 7) for c in run.chunk(run.grid(), i, 6)), list(range(45)))
        self.assertEqual(len({run.E2_SEED, run.SMOKE_SEED, e1.E1_SEED, e1.SMOKE_SEED}), 4)
        with self.assertRaises(SystemExit):
            run.check_freeze(None)

    def test_profile_row_is_the_frozen_method(self):
        inc, s, _ = e1.simulate(run.grid()[0], np.random.default_rng(2))
        rows = run.analyse(inc, "brownian", s, CFG)
        self.assertEqual([r["method"] for r in rows if r["sigma_mode"] == "external"], ["profile", "wald", "bayes_et", "bayes_hpd", "bayes_et_w", "profile_ml"])
        ref = profile_global(inc, IntervalSpec("brownian", sigma_mode="external", sigma_ext=s, cfg=CFG))
        self.assertEqual((rows[0]["lower"], rows[0]["upper"]), (ref.lower, ref.upper))

    def test_measure(self):
        d = pd.DataFrame({"category": ["identified", "not_identified", "not_computable", "identified"], "lower": [-1.0, -13.8, math.nan, 0.5],
                          "upper": [1.0, 6.9, math.nan, 1.0], "log_D_true": 0.0})
        m = sc.measure(d)
        self.assertEqual(m.hit.tolist(), [True, True, False, False])
        self.assertEqual(m.informative.tolist(), [True, False, False, True])
        self.assertAlmostEqual(m.cwidth[1], sc.W_HI - sc.W_LO)
        self.assertAlmostEqual(m.cwidth[2], sc.W_HI - sc.W_LO)

    def test_verdict_is_symmetric(self):
        up, down, zero = (0.03, 0.02, 0.04), (-0.03, -0.04, -0.02), (0.0, -0.01, 0.01)
        self.assertEqual(sc.verdict(True, False, up, zero, 1, 1), "profile better")
        self.assertEqual(sc.verdict(False, True, down, zero, 1, 1), "rival better")
        self.assertEqual(sc.verdict(True, False, zero, zero, 1, 1), "no clear difference")
        self.assertEqual(sc.verdict(False, False, up, down, 1, 2), "neither acceptable")
        self.assertEqual(sc.verdict(True, True, zero, down, 1.0, 1.2), "profile better")
        self.assertEqual(sc.verdict(True, True, zero, up, 1.2, 1.0), "rival better")
        self.assertEqual(sc.verdict(True, True, zero, down, 1.0, 1.03), "no clear difference")

    def test_evaluate_end_to_end(self):
        rng, rows = np.random.default_rng(0), []
        for c in run.grid():
            for m in sc.METHODS:
                miss = rng.permutation(120) < (24 if m == "wald" else 5)
                rows.append(pd.DataFrame({**c, "track": range(120), "method": m, "category": "identified", "log_D_true": 0.0, "seconds": 0.1,
                                          "lower": np.where(miss, 0.1, -0.5), "upper": 0.6 if m != "bayes_et" else 0.9}))
        out = sc.evaluate(sc.measure(pd.concat(rows, ignore_index=True)))
        v = {(r["class"], r["rival"]): r["verdict"] for r in out["verdicts"]}
        for c in sc.CLASSES:
            self.assertEqual([v[(c, r)] for r in sc.RIVALS], ["profile better", "profile better", "no clear difference"])
        json.dumps(out)


if __name__ == "__main__":
    unittest.main()
