import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from examples import m12_confirmation_grid as cg
from examples import m12_dev_grid as dev
from src.physics.gaussian_models import noise_matrix


class TestConfirmationGrid(unittest.TestCase):
    def test_values_do_not_overlap_development_grid(self):
        cells = [c for c in cg.grid() if c["part"] == "confirmation"]
        self.assertEqual(len(cells), 108)
        self.assertEqual(len({json.dumps({k: v for k, v in c.items() if k != "cell"}, sort_keys=True) for c in cg.grid()}), len(cg.grid()))
        self.assertFalse({c["n_frames"] for c in cells} & set(dev.LENGTHS))
        self.assertFalse({c["reduced_noise"] for c in cells} & set(dev.NOISE))
        self.assertFalse({c["kappa_dt"] for c in cells} & set(dev.KAPPA_DT))
        self.assertNotIn(cg.PECLET, dev.PECLET)
        self.assertEqual(len({cg.CONFIRM_SEED, cg.SMOKE_SEED, dev.ROOT_SEED}), 3)

    def test_chunks_partition_the_grid(self):
        ids = [c["cell"] for i in range(1, 7) for c in cg.chunk(cg.grid(), i, 6)]
        self.assertEqual(sorted(ids), list(range(len(cg.grid()))))

    def test_freeze_blocks_missing_and_changed_code(self):
        with self.assertRaises(SystemExit):
            cg.check_freeze(None)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "f.json"
            p.write_text(json.dumps({"source_sha256": cg.hashes()}))
            cg.check_freeze(p)
            p.write_text(json.dumps({"source_sha256": {**cg.hashes(), cg.SOURCES[0]: "0"}}))
            with self.assertRaises(SystemExit):
                cg.check_freeze(p)

    def test_quarter_blur_matches_model_covariance(self):
        """Increment covariance must be 2 D dt I + (sigma^2 - 2 D R dt) B with R = 1/4."""
        cell = {"class": "brownian", "n_frames": 4, "reduced_noise": 0.3, "peclet": None, "kappa_dt": None, "gaps": "none", "blur_r": 0.25}
        z, rng = [], np.random.default_rng(5)
        for _ in range(20000):
            inc, d, _ = cg.simulate(cell, rng)
            z += [inc.dx / np.sqrt(d * dev.DT), inc.dy / np.sqrt(d * dev.DT)]
        emp = np.cov(np.array(z).T, bias=True)
        np.testing.assert_allclose(emp, 2 * np.eye(3) + (0.3 - 0.5) * noise_matrix(3), atol=0.05)

    def test_worker_uses_seed_and_restores_globals(self):
        cell = next(c for c in cg.grid() if c["class"] == "brownian" and c["n_frames"] == 15)
        before = dev.ROOT_SEED, dev.simulate
        with tempfile.TemporaryDirectory() as t:
            cg._worker(cell, 1, t, float("inf"), cg.SMOKE_SEED)
            df = pd.read_csv(next((Path(t) / "shards").glob("*.csv")))
        _, d, _ = dev.simulate(cell, np.random.default_rng(np.random.SeedSequence([cg.SMOKE_SEED, cell["cell"], 0])))
        self.assertAlmostEqual(df.log_D_true[0], np.log(d), places=10)
        self.assertEqual((dev.ROOT_SEED, dev.simulate), before)


if __name__ == "__main__":
    unittest.main()
