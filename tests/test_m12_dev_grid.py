"""Tests for the Milestone 12 development-grid runner and its scoring."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import m12_dev_grid as grid_mod  # noqa: E402
import m12_summarise as summ  # noqa: E402


class TestScoring(unittest.TestCase):
    def test_wilson_known_value(self) -> None:
        lo, hi = summ.wilson(95, 100)
        self.assertAlmostEqual(lo, 0.8882, places=3)
        self.assertAlmostEqual(hi, 0.9785, places=3)
        self.assertTrue(all(math.isnan(v) for v in summ.wilson(0, 0)))

    def test_one_sided_outputs_scored_and_identified_only_excludes_them(self) -> None:
        df = pd.DataFrame({
            "category": ["identified", "identified", "bounded_one_side", "bounded_one_side", "not_identified"],
            "lower": [-1.0, 0.5, -13.8, 0.2, -13.8], "upper": [1.0, 2.0, -0.5, 6.9, 6.9],
            "lower_status": ["crossed", "crossed", "open_at_bound", "crossed", "open_at_bound"],
            "upper_status": ["crossed", "crossed", "crossed", "open_at_bound", "open_at_bound"],
            "log_D_true": [0.0, 0.0, 0.0, 0.5, 0.0]})
        s = summ.score(df)
        self.assertEqual(s["covered"].tolist(), [True, False, False, False, False])
        self.assertEqual(s["miss_above"].tolist(), [False, True, False, False, False])
        self.assertEqual(s["covered_reported"].tolist(), [True, False, False, True, False])
        self.assertEqual(s["reported"].sum(), 4)


class TestGridAndSimulation(unittest.TestCase):
    def test_grid_shape_and_no_blur_for_confined(self) -> None:
        cells = grid_mod.grid()
        self.assertEqual(len(cells), 360)
        self.assertEqual([c["cell"] for c in cells], list(range(360)))
        self.assertTrue(all(c["blur_r"] == 0.0 for c in cells if c["class"] == "confined"))

    def test_simulation_is_seeded_and_noise_matches_reduced_noise(self) -> None:
        cell = next(c for c in grid_mod.grid() if c["class"] == "directed" and c["gaps"] == "gapped")
        a = grid_mod.simulate(cell, np.random.default_rng(np.random.SeedSequence([1, 2, 3])))
        b = grid_mod.simulate(cell, np.random.default_rng(np.random.SeedSequence([1, 2, 3])))
        np.testing.assert_array_equal(a[0].dx, b[0].dx)
        self.assertAlmostEqual(a[2] ** 2 / (a[1] * grid_mod.DT), cell["reduced_noise"], places=12)
        self.assertGreaterEqual(a[0].m, 2)


class TestWald(unittest.TestCase):
    CFG = grid_mod.MechanisticFitConfig()

    def _inc(self, cls):
        cell = next(c for c in grid_mod.grid() if c["class"] == cls and c["n_frames"] == 35 and c["gaps"] == "none")
        return grid_mod.simulate(cell, np.random.default_rng(5))[0]

    def test_se_matches_theory_when_noise_is_negligible(self) -> None:
        inc = self._inc("brownian")
        se, _ = grid_mod.wald_se(inc, "brownian", 0.3, 2e-5, math.nan, self.CFG)
        self.assertAlmostEqual(se, math.sqrt(1.0 / inc.m), places=3)  # information on log D is m for two axes

    def test_estimates_at_a_bound_give_no_interval(self) -> None:
        inc = self._inc("confined")
        for d in self.CFG.d_bounds:
            self.assertTrue(math.isnan(grid_mod.wald_se(inc, "confined", d, 0.05, 5.0, self.CFG)[0]))

    def test_wald_is_not_identified_when_wider_than_the_d_range(self) -> None:
        from unittest import mock
        plain = {"log_d_hat": 0.0, "log_sigma_hat": -3.0, "log_kappa_hat": math.nan}
        for se, cat in ((0.3, "identified"), (50.0, "not_identified"), (math.inf, "not_identified"), (math.nan, "not_computable")):
            with mock.patch.object(grid_mod, "wald_se", return_value=(se, "x")):
                self.assertEqual(grid_mod.wald(self._inc("brownian"), plain, self.CFG, "brownian")["category"], cat)


class TestChunkingAndBudget(unittest.TestCase):
    def test_chunks_partition_grid_and_balance_cost(self) -> None:
        g = grid_mod.grid()
        parts = [grid_mod.chunk_cells(g, i, 6) for i in range(1, 7)]
        self.assertEqual(sorted(c["cell"] for p in parts for c in p), list(range(360)))
        loads = [sum(grid_mod.CELL_COST[c["class"]][c["n_frames"]] for c in p) for p in parts]
        self.assertLess(max(loads) / min(loads), 1.01)
        self.assertEqual([c["cell"] for c in grid_mod.chunk_cells(g, 3, 6)],
                         [c["cell"] for c in grid_mod.chunk_cells(g, 3, 6)])
        with self.assertRaises(ValueError):
            grid_mod.chunk_cells(g, 0, 6)

    def test_past_deadline_defers_without_writing(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            msg = grid_mod.run_cell(grid_mod.grid()[0], 1, tmp, deadline=0.0)
            self.assertTrue(msg.startswith("deferred"))
            self.assertFalse((Path(tmp) / "shards").exists())


class TestTrackSubset(unittest.TestCase):
    def test_subset_reproduces_the_same_tracks_of_a_full_run(self) -> None:
        import tempfile
        cell = grid_mod.grid()[1]
        with tempfile.TemporaryDirectory() as tmp:
            grid_mod.run_cell(cell, 3, f"{tmp}/full")
            grid_mod.run_cell(cell, 3, f"{tmp}/part", track_ids=[2])
            name = f"shards/cell_{cell['cell']:04d}.csv"
            full, part = pd.read_csv(f"{tmp}/full/{name}"), pd.read_csv(f"{tmp}/part/{name}")
        full = full[full["track"] == 2].reset_index(drop=True)
        pd.testing.assert_frame_equal(full.drop(columns="track_seconds"), part.drop(columns="track_seconds"), check_dtype=False)


class TestKaggleBundle(unittest.TestCase):
    def test_bundle_is_code_only_and_includes_runner(self) -> None:
        import m12_make_kaggle_bundle as kb
        files = kb.bundle_files()
        self.assertTrue(all(f.endswith(".py") for f in files))
        self.assertIn("examples/m12_dev_grid.py", files)
        self.assertIn("src/uncertainty/identifiable_intervals.py", files)
        self.assertFalse(any("__pycache__" in f or f.startswith(("data/", "results/")) for f in files))


if __name__ == "__main__":
    unittest.main()
