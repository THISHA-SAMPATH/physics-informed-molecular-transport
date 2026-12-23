import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from examples import e1_motion_type as e1
from examples import e1_score as sc
from src.physics.gaussian_models import MechanisticFitConfig, gaussian_loglik, ou_increment_moments, brownian_covariance


def track(cls, n=15, x=0.3, seed=0, **kw):
    cell = {"cell": 0, "class": cls, "n_frames": n, "reduced_noise": x, "peclet": kw.get("peclet"), "kappa_dt": kw.get("kappa_dt")}
    return e1.simulate(cell, np.random.default_rng(seed))


def res(lo, hi, los="crossed", his="crossed", cat="identified"):
    return {"category": cat, "log_d_hat": 0.0, "lower": lo, "upper": hi, "lower_status": los, "upper_status": his}


class TestRunner(unittest.TestCase):
    def test_grid_and_chunks(self):
        self.assertEqual(len(e1.grid()), 72)
        self.assertEqual(sorted(c["cell"] for i in range(1, 7) for c in e1.chunk(e1.grid(), i, 6)), list(range(72)))

    def test_every_truth_simulates_and_truth_flags(self):
        for cls, e in e1.TRUTHS:
            inc, s_ext, truth = track(cls, peclet=e, kappa_dt=e)
            self.assertEqual(inc.m, 14)
            self.assertGreater(s_ext, 0)
            self.assertEqual(math.isnan(truth["log_D_true"]), cls in ("switch_d", "ctrw"))

    def test_external_sigma_spread(self):
        r = []
        for i in range(2000):
            _, s, t = track("brownian", n=3, seed=i)
            r.append(math.log(s / t["sigma_true"]))
        self.assertAlmostEqual(np.mean(r), 0.0, delta=0.02)
        self.assertAlmostEqual(np.std(r), e1.EXT_LOG_SD, delta=0.015)

    def test_confined_start_is_stationary(self):
        # Increment variance per axis for a stationary OU process: 2 (D/kappa)(1 - e^{-kappa dt}) + 2 sigma^2
        z = []
        for i in range(4000):
            inc, _, t = track("confined", n=3, kappa_dt=0.6, seed=i)
            d = math.exp(t["log_D_true"])
            z.append(inc.dx[0] ** 2 / (2 * d * e1.DT / 0.6 * (1 - math.exp(-0.6)) + 2 * t["sigma_true"] ** 2))
        self.assertAlmostEqual(np.mean(z), 1.0, delta=0.08)

    def test_confined_model_contains_directed(self):
        inc, _, _ = track("directed", n=45, peclet=3.0)
        cov, h = ou_increment_moments(inc, 0.3, 1e-3, 0.05)
        conf = gaussian_loglik(cov, (inc.dx, inc.dy), h)[0]
        dire = gaussian_loglik(brownian_covariance(inc, 0.3, 0.05), (inc.dx, inc.dy), inc.delta.reshape(-1, 1))[0]
        self.assertAlmostEqual(conf, dire, delta=0.02)

    def test_analysis_is_nested(self):
        inc, s, _ = track("brownian", seed=3)
        rows = e1.analyse(inc, s, MechanisticFitConfig())
        self.assertEqual(len(rows), 6)
        for mode in e1.SIGMA_MODES:
            ll = {r["model"]: r["l_ml"] for r in rows if r["sigma_mode"] == mode}
            self.assertLessEqual(ll["brownian"], ll["directed"] + 1e-6)
            self.assertLessEqual(ll["directed"], ll["confined"] + 0.02)

    def test_freeze_blocks_missing_and_changed_code(self):
        with self.assertRaises(SystemExit):
            e1.check_freeze(None)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "f.json"
            p.write_text(json.dumps({"source_sha256": e1.hashes()}))
            e1.check_freeze(p)
            p.write_text(json.dumps({"source_sha256": {**e1.hashes(), "examples/e1_score.py": "0"}}))
            with self.assertRaises(SystemExit):
                e1.check_freeze(p)


class TestScorer(unittest.TestCase):
    def test_choose(self):
        flat = sc.choose({"brownian": 0.0, "directed": 0.1, "confined": 0.2}, 14)
        self.assertEqual((flat["bic"], flat["aicc"], flat["union"]), ("brownian", "brownian", sc.MODELS))
        drift = sc.choose({"brownian": 0.0, "directed": 20.0, "confined": 20.1}, 14)
        self.assertEqual((drift["bic"], drift["union"]), ("directed", ("directed", "confined")))
        conf = sc.choose({"brownian": 0.0, "directed": 1.0, "confined": 30.0}, 14)
        self.assertEqual((conf["bic"], conf["union"]), ("confined", ("confined",)))
        self.assertIsNone(sc.choose({"brownian": 0.0, "directed": math.nan, "confined": 1.0}, 14)["bic"])

    def test_chi2_constants(self):
        from scipy.stats import chi2
        self.assertAlmostEqual(sc.REJECT["brownian"], chi2.ppf(0.99, 3), places=9)
        self.assertAlmostEqual(sc.REJECT["directed"], chi2.ppf(0.99, 1), places=9)

    def test_hull(self):
        h = sc.hull([res(-2, -1), res(-1.5, 0)])
        self.assertEqual((h["category"], h["lower"], h["upper"]), ("identified", -2, 0))
        h = sc.hull([res(-2, -1), res(-13.8, 0, los="open_at_kappa_bound", cat="bounded_one_side")])
        self.assertEqual((h["category"], h["lower_status"]), ("bounded_one_side", "open_at_bound"))
        self.assertEqual(sc.hull([res(-2, -1), res(0, 0, cat="not_computable")])["category"], "not_computable")

    def synthetic(self, brownian_hits_confined: bool):
        """Every class covers the truth, except that Brownian misses confined tracks unless told otherwise."""
        rows = []
        for c in e1.grid():
            for mode in e1.SIGMA_MODES:
                for m in sc.MODELS:
                    truth = math.nan if c["class"] in ("switch_d", "ctrw") else 0.0
                    bad = m == "brownian" and c["class"] in ("confined", "directed") and not brownian_hits_confined
                    rows.append({**c, "track": 0, "m_increments": 14, "sigma_mode": mode, "model": m, "log_D_true": truth,
                                 "l_ml": 0.0, **(res(1, 2) if bad else res(-1, 1))})
        one = sc.apply_rules(pd.DataFrame(rows))  # identical tracks: apply the rules once, then repeat
        return sc.score(pd.concat([one.assign(track=t) for t in range(120)], ignore_index=True))

    def test_criteria_detect_wrong_class(self):
        out = sc.evaluate(self.synthetic(False))
        self.assertTrue(out["C0"] and out["C3"] and out["C4"]["pass"])
        self.assertFalse(out["C2"])  # equal likelihoods: BIC picks Brownian, which misses
        self.assertEqual([r["supported"] for r in out["C1"]], [True, True, False])
        self.assertIn(out["recommended"], ("always_confined", "union"))
        json.dumps(out)

    def test_criteria_all_good(self):
        out = sc.evaluate(self.synthetic(True))
        self.assertTrue(out["C2"] and out["C3"])
        self.assertFalse(any(r["supported"] for r in out["C1"]))


if __name__ == "__main__":
    unittest.main()
