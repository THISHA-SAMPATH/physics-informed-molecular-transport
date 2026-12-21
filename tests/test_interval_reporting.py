"""Tests for src/evaluation/interval_reporting.py (Phase 3.3 report v2).

Each test builds a small hand-written frame whose correct categories, denominators,
coverage and widths are known exactly.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from src.evaluation.interval_reporting import (
    CATEGORIES, ReportingPolicy, classify, common_informative_mask, covered, summarize, width_sensitivity, wilson,
)

POL = ReportingPolicy()
LB, UB = POL.log_bounds  # log(1e-6), log(1e3)


def _row(**kw):
    base = dict(log_D_true=0.0, log_D_hat=0.0, saved_D_status="identified", fisher_status="closed",
                fisher_lower=-1.0, fisher_upper=1.0, profile_status="ok", profile_lower_status="crossed",
                profile_upper_status="crossed", profile_lower=-1.0, profile_upper=1.0, boot_status="ok",
                boot_lower=-1.0, boot_upper=1.0, boot_basic_lower=-1.0, boot_basic_upper=1.0, grp="a")
    base.update(kw)
    return base


def _df(rows):
    return pd.DataFrame(rows)


class TestClassification(unittest.TestCase):
    def test_fisher_categories(self):
        df = _df([
            _row(),                                                          # informative
            _row(saved_D_status="at_bound", fisher_lower=-5e4, fisher_upper=5e4),  # at bound -> uninformative
            _row(saved_D_status="at_bound", fisher_lower=-0.5, fisher_upper=0.5),  # at bound even if narrow
            _row(fisher_status="infinite_non_identifiable", fisher_lower=-math.inf, fisher_upper=math.inf,
                 saved_D_status="non_identifiable"),
            _row(fisher_status="not_computable", fisher_lower=math.nan, fisher_upper=math.nan),
            _row(fisher_lower=-15.0, fisher_upper=15.0),                     # wider than log(1e9) = 20.72
        ])
        cl = classify(df, "fisher_wald")
        self.assertEqual(cl.category.tolist(), ["informative_closed", "uninformative_closed", "uninformative_closed",
                                                "open_or_infinite", "not_computable", "uninformative_closed"])
        self.assertEqual(cl.reason.tolist(), ["", "fisher_at_bound", "fisher_at_bound", "fisher_infinite_se",
                                              "fisher_not_computable", "wider_than_parameter_space"])

    def test_width_rule_boundary_is_inclusive(self):
        w = POL.max_log_width
        df = _df([_row(fisher_lower=-w / 2, fisher_upper=w / 2), _row(fisher_lower=-w / 2, fisher_upper=w / 2 - 1e-9)])
        self.assertEqual(classify(df, "fisher_wald").category.tolist(), ["uninformative_closed", "informative_closed"])

    def test_profile_categories(self):
        df = _df([
            _row(),
            _row(profile_lower_status="open_at_bound", profile_lower=LB),
            _row(profile_upper_status="open_at_bound", profile_upper=UB),
            _row(profile_status="failed", profile_upper_status="failed", profile_upper=0.5),
            _row(profile_status="exception", profile_lower_status=None, profile_upper_status=None,
                 profile_lower=math.nan, profile_upper=math.nan),
        ])
        cl = classify(df, "profile")
        self.assertEqual(cl.category.tolist(), ["informative_closed", "open_or_infinite", "open_or_infinite",
                                                "not_computable", "not_computable"])
        self.assertEqual(cl.reason.tolist()[3:], ["profile_failed", "profile_exception"])

    def test_bootstrap_categories_and_shared_open_rule(self):
        df = _df([
            _row(),
            _row(boot_lower=LB + 5e-4),                       # within tolerance of the lower bound -> open
            _row(boot_lower=LB + 2e-3),                       # outside tolerance -> closed
            _row(boot_status="unreliable_failures"),          # still closed and informative
            _row(boot_status="not_computable", boot_lower=math.nan, boot_upper=math.nan,
                 boot_basic_lower=math.nan, boot_basic_upper=math.nan),
            _row(boot_status="simulation_failed", boot_lower=math.nan, boot_upper=math.nan,
                 boot_basic_lower=math.nan, boot_basic_upper=math.nan),
        ])
        pc = classify(df, "bootstrap_percentile").category.tolist()
        # LB + 2e-3 -> width about 15.8 < 20.7: informative
        self.assertEqual(pc, ["informative_closed", "open_or_infinite", "informative_closed", "informative_closed",
                              "not_computable", "not_computable"])
        # The basic interval inherits the open flag from the percentile ends.
        self.assertEqual(classify(df, "bootstrap_basic").category.tolist(), pc)

    def test_unknown_status_is_refused(self):
        with self.assertRaises(ValueError):
            classify(_df([_row(fisher_status="mystery")]), "fisher_wald")
        with self.assertRaises(ValueError):
            classify(_df([_row(boot_status="weird")]), "bootstrap_percentile")
        with self.assertRaises(ValueError):
            classify(_df([_row(profile_upper_status="failed")]), "profile")  # ok overall but a failed side
        with self.assertRaises(ValueError):
            classify(_df([_row(saved_D_status=None)]), "fisher_wald")

    def test_nonfinite_closed_interval_is_refused(self):
        with self.assertRaises(ValueError):
            classify(_df([_row(fisher_upper=math.nan)]), "fisher_wald")
        with self.assertRaises(ValueError):
            classify(_df([_row(profile_lower=1.0, profile_upper=-1.0)]), "profile")

    def test_every_row_gets_exactly_one_category(self):
        rng = np.random.default_rng(0)
        rows = []
        for _ in range(200):
            r = _row()
            if rng.random() < 0.2:
                r.update(saved_D_status="at_bound")
            if rng.random() < 0.1:
                r.update(fisher_status="infinite_non_identifiable", fisher_lower=-math.inf, fisher_upper=math.inf)
            if rng.random() < 0.2:
                r.update(profile_upper_status="open_at_bound", profile_upper=UB)
            if rng.random() < 0.1:
                r.update(profile_status="failed")
            rows.append(r)
        df = _df(rows)
        for m in ("fisher_wald", "profile", "bootstrap_percentile", "bootstrap_basic"):
            cat = classify(df, m).category
            self.assertTrue(cat.isin(CATEGORIES).all())
            self.assertEqual(len(cat), len(df))


class TestCoverageAndDenominators(unittest.TestCase):
    def test_coverage_counts_and_wilson(self):
        df = _df([
            _row(log_D_true=0.0),                                  # informative, covered
            _row(log_D_true=2.0),                                  # informative, miss above
            _row(log_D_true=-3.0),                                 # informative, miss below
            _row(log_D_true=0.5, saved_D_status="at_bound"),       # uninformative closed, covered
            _row(fisher_status="infinite_non_identifiable", fisher_lower=-math.inf, fisher_upper=math.inf),
            _row(fisher_status="not_computable", fisher_lower=math.nan, fisher_upper=math.nan),
        ])
        s = summarize(df, [], methods=("fisher_wald",)).iloc[0]
        self.assertEqual((s.n_tracks, s.n_informative_closed, s.n_uninformative_closed, s.n_open_or_infinite,
                          s.n_not_computable), (6, 3, 1, 1, 1))
        self.assertEqual(sum(s[f"n_{c}"] for c in CATEGORIES), s.n_tracks)  # no silent exclusion
        self.assertAlmostEqual(s.coverage_defined, 3 / 5)          # not_computable excluded from the denominator only
        self.assertAlmostEqual(s.coverage_informative, 1 / 3)
        self.assertAlmostEqual(s.coverage_open, 1.0)
        self.assertAlmostEqual(s.coverage_uninformative_closed, 1.0)
        self.assertEqual((s.n_miss_below, s.n_miss_above), (1, 1))
        self.assertAlmostEqual(s.miss_above_rate, 1 / 5)
        lo, hi = wilson(3, 5)
        self.assertAlmostEqual(s.coverage_defined_ci_low, lo)
        self.assertAlmostEqual(s.coverage_defined_ci_high, hi)

    def test_endpoints_inclusive_and_not_computable_nan(self):
        df = _df([_row(log_D_true=1.0), _row(log_D_true=-1.0),
                  _row(fisher_status="not_computable", fisher_lower=math.nan, fisher_upper=math.nan)])
        cat = classify(df, "fisher_wald").category
        cov = covered(df, "fisher_wald", cat)
        self.assertEqual(cov.iloc[:2].tolist(), [1.0, 1.0])
        self.assertTrue(math.isnan(cov.iloc[2]))

    def test_wilson_reference_values(self):
        # Reference values computed from the closed-form Wilson score interval with z = 1.959964.
        lo, hi = wilson(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=12)
        self.assertAlmostEqual(hi, 0.27753279, places=6)
        lo, hi = wilson(95, 100)
        self.assertAlmostEqual(lo, 0.88825, places=4)
        self.assertAlmostEqual(hi, 0.97846, places=4)
        self.assertTrue(all(math.isnan(x) for x in wilson(0, 0)))
        with self.assertRaises(ValueError):
            wilson(5, 3)

    def test_widths_use_informative_closed_only(self):
        df = _df([_row(fisher_lower=-1, fisher_upper=1), _row(fisher_lower=-2, fisher_upper=2),
                  _row(fisher_lower=-3, fisher_upper=3), _row(saved_D_status="at_bound", fisher_lower=-9e3, fisher_upper=9e3)])
        s = summarize(df, [], methods=("fisher_wald",)).iloc[0]
        self.assertAlmostEqual(s.width_informative_median, 4.0)
        self.assertAlmostEqual(s.width_informative_q25, 3.0)
        self.assertAlmostEqual(s.width_informative_q75, 5.0)

    def test_grouped_summary_and_empty_informative(self):
        df = _df([_row(grp="a"), _row(grp="b", saved_D_status="at_bound")])
        s = summarize(df, ["grp"], methods=("fisher_wald",)).set_index("grp")
        self.assertEqual(s.loc["a", "n_informative_closed"], 1)
        self.assertEqual(s.loc["b", "n_informative_closed"], 0)
        self.assertTrue(math.isnan(s.loc["b", "coverage_informative"]))
        self.assertTrue(math.isnan(s.loc["b", "width_informative_median"]))

    def test_common_informative_subset(self):
        df = _df([_row(), _row(saved_D_status="at_bound"), _row(profile_upper_status="open_at_bound", profile_upper=UB),
                  _row(boot_status="not_computable", boot_lower=math.nan, boot_upper=math.nan,
                       boot_basic_lower=math.nan, boot_basic_upper=math.nan)])
        self.assertEqual(common_informative_mask(df).tolist(), [True, False, False, False])

    def test_width_sensitivity_reports_exclusions(self):
        df = _df([_row(fisher_lower=-1, fisher_upper=1), _row(fisher_lower=-4, fisher_upper=4, log_D_true=3.5)])
        s = width_sensitivity(df, [], {"x10": math.log(10)}, methods=("fisher_wald",)).iloc[0]
        self.assertEqual((s.n_informative_closed, s.n_kept, s.n_excluded_by_threshold), (2, 1, 1))
        self.assertAlmostEqual(s.coverage_kept, 1.0)


if __name__ == "__main__":
    unittest.main()
