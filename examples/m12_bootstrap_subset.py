"""Milestone 12: parametric-bootstrap baselines on a fixed subset of the development grid (spec section 4).

Uses the same simulated tracks as ``m12_dev_grid.py`` (same root seed, cell numbers and track numbers), so rows can be joined to the
profile results by (cell, track). The bootstrap is the Milestone 4 implementation: plain ML fit (no REML, sigma free, no blur), B parametric
replicates refitted with the same code, then percentile and basic intervals for log D.

Subset, fixed before any result was seen: no gaps, no blur, n in {10, 35, 120}, reduced noise in {0.1, 1, 3}, every Pe and kappa*dt.

Statuses follow Phase 3.3: a bootstrap with more than 10% failed replicates is kept and marked ``unreliable_failures``.
Resumable: finished cells are skipped.

    .\\.venv\\Scripts\\python.exe examples\\m12_bootstrap_subset.py --out results\\m12_bootstrap_v1 --tracks 40 --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import m12_dev_grid as dev  # noqa: E402
from src.data.run_provenance import collect_provenance, write_json_atomic  # noqa: E402
from src.evaluation.profile_bootstrap import FITTERS, parametric_bootstrap  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402

SOURCES = ["examples/m12_bootstrap_subset.py", "src/evaluation/profile_bootstrap.py", *dev.SOURCES]
LENGTHS = (10, 35, 120)
NOISE = (0.1, 1.0, 3.0)
BOOT_STREAM = 777  # separates bootstrap seeds from the simulation seeds [ROOT_SEED, cell, track]


def subset() -> list[dict]:
    return [c for c in dev.grid() if c["gaps"] == "none" and c["blur_r"] == 0.0 and c["n_frames"] in LENGTHS
            and c["reduced_noise"] in NOISE]


def run_track(cell: dict, track: int, n_boot: int) -> list[dict]:
    cfg = MechanisticFitConfig()
    rng = np.random.default_rng(np.random.SeedSequence([dev.ROOT_SEED, cell["cell"], track]))
    inc, d, sigma = dev.simulate(cell, rng)
    t0 = time.time()
    base = {**cell, "track": track, "log_D_true": math.log(d), "sigma_true": sigma, "n_boot": n_boot}
    nan = {"lower": math.nan, "upper": math.nan}
    try:
        fit = FITTERS[cell["class"]](inc, cfg)
        seed = int(np.random.SeedSequence([dev.ROOT_SEED, BOOT_STREAM, cell["cell"], track]).generate_state(1)[0])
        res, _ = parametric_bootstrap(inc, cell["class"], dict(fit.params), n_boot, seed, cfg)
    except Exception as exc:  # recorded, never dropped
        return [{**base, "method": m, **nan, "status": "exception", "notes": repr(exc)[:160], "track_seconds": time.time() - t0}
                for m in ("boot_percentile", "boot_basic")]
    common = {**base, "log_d_hat": math.log(fit.params["D"]), "status": res.status, "n_success": res.n_success,
              "n_failed": res.n_failed, "n_D_at_lower_bound": res.n_D_at_lower_bound,
              "n_D_at_upper_bound": res.n_D_at_upper_bound, "median_log_d": res.median_log_d, "track_seconds": time.time() - t0}
    return [{**common, "method": "boot_percentile", "lower": res.lower, "upper": res.upper},
            {**common, "method": "boot_basic", "lower": res.basic_lower, "upper": res.basic_upper}]


def run_cell(cell: dict, tracks: int, n_boot: int, out_dir: str) -> str:
    shard = Path(out_dir) / "shards" / f"cell_{cell['cell']:04d}.csv"
    if shard.exists():
        return f"skip {cell['cell']}"
    t0 = time.time()
    df = pd.DataFrame([r for i in range(tracks) for r in run_track(cell, i, n_boot)])
    shard.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard.with_suffix(".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(shard)
    return f"cell {cell['cell']} ({cell['class']}, n={cell['n_frames']}) {time.time() - t0:.1f}s"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tracks", type=int, default=40)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = {"experiment": "m12_bootstrap_subset", "tracks": args.tracks, "n_boot": args.n_boot, "root_seed": dev.ROOT_SEED,
           "boot_stream": BOOT_STREAM, "cells": [c["cell"] for c in subset()]}
    path = args.out / "run_config.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != cfg:
            raise SystemExit("existing run has different settings; use a new --out")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, cfg)
    t0 = time.time()
    order = sorted(subset(), key=lambda c: (c["class"] != "confined", -c["n_frames"]))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for fut in as_completed([ex.submit(run_cell, c, args.tracks, args.n_boot, str(args.out)) for c in order]):
            print(fut.result(), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"seconds": time.time() - t0, "provenance": collect_provenance(SOURCES)}) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
