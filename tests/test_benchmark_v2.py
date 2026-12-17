"""Tests for the shortcut-controlled benchmark v2 and the run-provenance shard store."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.run_provenance import ShardStore, collect_provenance
from src.simulation.benchmark_v2 import (
    OBSERVABLE_COLUMNS,
    BenchmarkV2Config,
    export_benchmark_v2,
    generate_benchmark_v2,
    nuisance_balance,
    observable_probe_features,
    sample_track_parameters,
    shortcut_probes,
)


class TestBenchmarkV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = BenchmarkV2Config(tracks_per_class=120)
        cls.obs, cls.gt = generate_benchmark_v2(cls.cfg)

    def test_deterministic(self) -> None:
        small = BenchmarkV2Config(tracks_per_class=5)
        a, ga = generate_benchmark_v2(small)
        b, gb = generate_benchmark_v2(small)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(ga, gb)
        c, _ = generate_benchmark_v2(BenchmarkV2Config(tracks_per_class=5, base_seed=small.base_seed + 1))
        self.assertFalse(a[["x", "y"]].equals(c[["x", "y"]]))

    def test_schema_and_no_leakage(self) -> None:
        self.assertEqual(tuple(self.obs.columns), OBSERVABLE_COLUMNS)
        self.assertEqual(set(self.obs.track_id), set(self.gt.track_id))
        self.assertTrue(self.obs.groupby("track_id").frame.apply(lambda f: f.is_monotonic_increasing).all())
        self.assertGreaterEqual(int(self.obs.groupby("track_id").size().min()), 3)
        feats = observable_probe_features(self.obs)
        for col in self.gt.columns:
            if col != "track_id":
                self.assertNotIn(col, feats.columns)

    def test_nuisance_draws_identical_across_classes(self) -> None:
        # Same seed gives the same nuisance draws for every class (the class regime is drawn after them).
        keys = ("n_frames", "D", "sigma", "reduced_noise", "p_missing")
        draws = {m: sample_track_parameters(m, self.cfg, np.random.default_rng(7)) for m in self.cfg.classes}
        ref = draws["brownian"]
        for m, p in draws.items():
            self.assertEqual(tuple(p[k] for k in keys), tuple(ref[k] for k in keys), m)

    def test_nuisance_balance_effect_sizes(self) -> None:
        bal = nuisance_balance(self.gt)
        # Effect-size check, not a significance test: with 120 per class, sampling KS
        # statistics stay well below 0.25 when the distributions are identical.
        self.assertLess(bal.ks_statistic.max(), 0.25)
        self.assertLess(bal.smd.abs().max(), 0.35)

    def test_design_and_length_probes_near_chance(self) -> None:
        labels = self.gt.set_index("track_id").nominal_label
        res = shortcut_probes(self.obs, labels, gt_nuisance=self.gt.set_index("track_id")).set_index(["probe", "classifier"])
        for probe in ("length_only", "design_nuisance_parameters"):
            self.assertLess(res.loc[probe].excess_over_chance.max(), 0.05, probe)

    def test_realised_labels(self) -> None:
        sw = self.gt[self.gt.nominal_label == "switching"]
        no_switch = sw[sw.realised_n_switches == 0]
        self.assertTrue(no_switch.realised_label.isin(["brownian", "directed"]).all())
        self.assertTrue((sw[sw.realised_n_switches > 0].realised_label == "switching").all())
        ct = self.gt[self.gt.nominal_label == "subdiffusion_ctrw"]
        self.assertTrue(((ct.ctrw_num_jumps == 0) == (ct.realised_label == "immobile_no_jump")).all())

    def test_regime_parameters(self) -> None:
        d = self.gt[self.gt.nominal_label == "directed"]
        np.testing.assert_allclose(d.v, 2 * d.peclet_track * np.sqrt(d.D / d.nominal_duration))
        c = self.gt[self.gt.nominal_label == "confined"]
        np.testing.assert_allclose(c.kappa * c.nominal_duration, c.kappa_T)
        np.testing.assert_allclose(self.gt.sigma**2, self.gt.reduced_noise * self.gt.D * self.cfg.dt)

    def test_invalid_config(self) -> None:
        with self.assertRaises(NotImplementedError):
            BenchmarkV2Config(realism=("blur",))
        with self.assertRaises(ValueError):
            BenchmarkV2Config(ctrw_alpha_range=(0.5, 1.0))

    def test_export_refuses_overwrite_and_records_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bv2"
            man = export_benchmark_v2(BenchmarkV2Config(tracks_per_class=2), out)
            self.assertEqual(set(man["files"]), {"trajectories.csv", "ground_truth_EVALUATION_ONLY.csv"})
            self.assertIn("src/simulation/benchmark_v2.py", man["provenance"]["source_sha256"])
            with self.assertRaises(FileExistsError):
                export_benchmark_v2(BenchmarkV2Config(tracks_per_class=2), out)


class TestShardStore(unittest.TestCase):
    def test_resume_and_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ShardStore(tmp, {"a": 1})
            store.write("s0", pd.DataFrame({"v": [1, 2]}))
            self.assertTrue(store.is_complete("s0"))
            with self.assertRaises(FileExistsError):
                store.write("s0", pd.DataFrame({"v": [3]}))
            # A partial or corrupted shard is not complete.
            (Path(tmp) / "shards" / "s1.csv").write_text("v\n9\n")
            self.assertFalse(store.is_complete("s1"))
            store2 = ShardStore(tmp, {"a": 1})
            self.assertEqual(store2.completed(), ["s0"])
            with open(Path(tmp) / "shards" / "s0.csv", "a") as fh:
                fh.write("99\n")
            self.assertEqual(store2.completed(), [])
            with self.assertRaises(ValueError):
                ShardStore(tmp, {"a": 2})
            with self.assertRaises(ValueError):
                store2.write("../x", pd.DataFrame())

    def test_provenance_fields(self) -> None:
        p = collect_provenance(["src/reliability/quality.py", "does/not/exist.py"])
        for k in ("git_head", "source_sha256", "python", "packages", "platform"):
            self.assertIn(k, p)
        self.assertEqual(len(p["source_sha256"]["src/reliability/quality.py"]), 64)
        self.assertIsNone(p["source_sha256"]["does/not/exist.py"])


if __name__ == "__main__":
    unittest.main()
