import unittest

import numpy as np
from scipy import stats

from examples import group_study as g


def movies(n, between, rng, tracks=80):
    out = []
    for _ in range(n):
        c = rng.normal(0, between)
        v = c + rng.normal(0, .5, tracks)
        out.append({"group": "a", "v": v, "steps": np.exp(np.repeat(v, 6) / 2) * rng.normal(size=6 * tracks)})
    return out


class GroupStudy(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_identical_movies_give_five_percent(self):
        r = g.split_rates(movies(400, 0, self.rng), 5, 1.0, (4., .003), self.rng, 1500)
        for t in ("tracks Welch", "tracks Mann-Whitney", "means Student", "weighted"):
            self.assertAlmostEqual(r[t], .05, delta=.025, msg=t)

    def test_movie_spread_misleads_track_tests_only(self):
        r = g.split_rates(movies(400, .3, self.rng), 5, 1.0, (4., .09), self.rng, 1500)
        self.assertGreater(min(r[t] for t in g.TRACK_TESTS), .15)  # three times the nominal rate
        self.assertAlmostEqual(r["means Student"], .05, delta=.025)

    def test_power_formula_matches_simulation(self):
        ms = movies(600, .25, self.rng)
        sd = np.std([m["v"].mean() for m in ms], ddof=1)
        r = g.split_rates(ms, 4, 1.5, (4., .06), self.rng, 2000)
        self.assertAlmostEqual(r["means Student"], g.power(sd, 4, 1.5), delta=.04)

    def test_fast_track_tests_equal_scipy(self):
        ms = movies(6, .3, self.rng)
        class One:  # fixed order; the bootstrap draw is irrelevant here
            permutation = staticmethod(lambda n: np.arange(n))
            integers = self.rng.integers
        got = {}
        for ratio in (1.0, 1.5):
            a, b = (np.concatenate([m["v"] for m in ms[s]]) for s in (slice(0, 3), slice(3, 6)))
            b = b + np.log(ratio)
            for name, p in (("tracks Welch", stats.ttest_ind(a, b, equal_var=False).pvalue), ("tracks Mann-Whitney", stats.mannwhitneyu(a, b, use_continuity=False, method="asymptotic").pvalue),
                            ("means permutation", stats.permutation_test(([m["v"].mean() for m in ms[:3]], [m["v"].mean() + np.log(ratio) for m in ms[3:]]), lambda x, y: np.mean(x) - np.mean(y)).pvalue),
                            ("steps KS", stats.ks_2samp(np.concatenate([m["steps"] for m in ms[:3]]), np.sqrt(ratio) * np.concatenate([m["steps"] for m in ms[3:]]), method="asymp").pvalue)):
                got[name] = p < .05
            r = g.split_rates(ms, 3, ratio, (4., .06), One, 1)
            for name, hit in got.items():
                self.assertEqual(bool(r[name]), hit, (name, ratio))

    def test_power_formula_matches_noncentral_t(self):
        for sd, k, ratio in ((.2, 3, 1.5), (.4, 5, 2.0), (.15, 4, 1.25), (.3, 3, 1.0)):
            df, c = 2 * k - 2, stats.t.ppf(.975, 2 * k - 2)
            nc = np.log(ratio) / (sd * np.sqrt(2 / k))
            self.assertAlmostEqual(g.power(sd, k, ratio), stats.nct.sf(c, df, nc) + stats.nct.cdf(-c, df, nc) if nc else .05, delta=.002)
        self.assertGreater(g.power(.12, 5, 2.0), .999)

    def test_movies_needed(self):
        self.assertEqual([g.movies_needed(.21, r) for r in (1.25, 1.5, 2)], [15, 6, 3])


if __name__ == "__main__":
    unittest.main()
