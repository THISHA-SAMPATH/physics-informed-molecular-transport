"""Finish the E5 cell that crashed on a video without molecules (deviation D1 in docs/e5_video/specification.md).

The frozen `match_truth` expects a (particles, frames) array, but `simulate_video` returns shape (0,) when the random number of
particles is zero. This script gives the empty arrays the shape (0, frames) and otherwise runs the frozen code unchanged. Frozen files
are not edited, and their hashes are checked first.

    --verify    recompute videos of finished cells and compare them with the saved rows; writes nothing
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import e5_run as r, e5_video as v  # noqa: E402
from src.data.run_provenance import collect_provenance  # noqa: E402

FREEZE = REPO_ROOT / "docs" / "e5_video" / "code_freeze.json"
_frozen_simulate = v.simulate_video


def simulate_video(**kw):
    images, truth = _frozen_simulate(**kw)
    if len(truth["on"]) == 0:
        n = kw["frames"]
        truth = {"x": np.empty((0, n)), "y": np.empty((0, n)), "on": np.empty((0, n), dtype=bool)}
    return images, truth


def verify(out: Path, cells: list[int], videos: int) -> None:
    for c in cells:
        saved = pd.read_csv(out / "shards" / f"cell_{c:04d}.csv")
        saved = saved[saved["video"] < videos].drop(columns="seconds").reset_index(drop=True)
        rows = [row for i in range(videos) for row in r.analyse_video(r.grid()[c], i, r.E5_SEED)[0]]
        new = pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False))).drop(columns="seconds")  # same text round trip as the shards
        num = saved.select_dtypes("number").columns
        a, b = saved[num].to_numpy(float), new[num].to_numpy(float)
        same = len(saved) == len(new) and np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True) and (saved["category"] == new["category"]).all()
        print(f"cell {c}: {len(new)} rows, {'identical' if same else 'DIFFERENT'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", type=int, nargs="*", metavar="CELL")
    ap.add_argument("--videos", type=int, default=4, help="videos per cell for --verify")
    args = ap.parse_args()
    r.check_freeze(FREEZE)
    cfg = {"experiment": "e5_video", "root_seed": r.E5_SEED, "videos_per_cell": r.VIDEOS, "grid": r.grid()}
    if json.loads((args.out / "run_config.json").read_text(encoding="utf-8")) != cfg:
        raise SystemExit("this folder does not hold the frozen E5 run")
    v.simulate_video = simulate_video
    if args.verify is not None:
        verify(args.out, args.verify, args.videos)
        return
    t0 = time.time()
    for cell in r.grid():
        print(r.run_cell(cell, r.VIDEOS, str(args.out), math.inf, r.E5_SEED), flush=True)
    with open(args.out / "provenance_runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"smoke": False, "finished_with": "examples/e5_finish_empty_video.py", "seconds": time.time() - t0,
                             "provenance": collect_provenance([*r.SOURCES, "examples/e5_finish_empty_video.py"])}) + "\n")
    print("all cells finished")


if __name__ == "__main__":
    main()
