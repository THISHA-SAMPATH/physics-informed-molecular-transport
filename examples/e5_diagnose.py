"""Why do intervals from video miss? Exploratory, practice videos only (docs/e5_diagnosis/plan.md). Never uses the E5 seed."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from examples import e5_run as r, e5_video as v  # noqa: E402
from examples.e5_finish_empty_video import simulate_video  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig  # noqa: E402

SEED = 99990006
NEAR = 0.7  # um
CELLS = [("brownian", 25, 1000.0, 0.2), ("brownian", 25, 200.0, 0.2), ("directed", 25, 1000.0, 0.2), ("brownian", 5, 1000.0, 0.2), ("brownian", 5, 1000.0, 1.0),
         ("confined", 25, 1000.0, 0.2)]


def neighbour_distance(loc: dict, owner: np.ndarray, truth: dict) -> np.ndarray:
    """Distance from each matched spot's true position to the nearest other emitting molecule (um)."""
    out = np.full(owner.size, np.inf)
    for i in np.flatnonzero(owner >= 0):
        f, k = loc["frame"][i], owner[i]
        others = np.flatnonzero(truth["on"][:, f])
        others = others[others != k]
        if others.size:
            out[i] = np.hypot(truth["x"][others, f] - truth["x"][k, f], truth["y"][others, f] - truth["y"][k, f]).min()
    return out


def one_video(job: tuple[int, int]) -> tuple[list[dict], pd.DataFrame]:
    c, video = job
    motion, density, photons, exposure = CELLS[c]
    cell = {"cell": c, "class": motion, "density": density, "photons": photons, "exposure": exposure}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, c, video]))
    d = float(math.exp(rng.uniform(*np.log(r.D_RANGE))))
    images, truth = simulate_video(motion=motion, d=d, density=density, photons=photons, exposure=exposure, frames=r.FRAMES, rng=rng, cam=r.CAM)
    loc = v.localise(images, r.CAM, r.TRACKER)
    owner = v.match_truth(loc, truth)
    good, near = owner >= 0, neighbour_distance(loc, owner, truth)
    true = {a: np.where(good, truth[a][np.maximum(owner, 0), loc["frame"]], np.nan) if len(truth["on"]) else np.full(owner.size, np.nan) for a in ("x", "y")}
    exact = {a: true[a] + loc["sd"] * rng.normal(size=owner.size) for a in ("x", "y")}
    close = near < NEAR
    arm = lambda m: {**loc, "x": np.where(m, exact["x"], loc["x"]), "y": np.where(m, exact["y"], loc["y"])}  # noqa: E731
    locs = {"base": loc, "exact_all": arm(good), "exact_near": arm(close), "exact_far": arm(good & ~close)}
    cfg, rows, tracks = MechanisticFitConfig(), [], v.true_links(loc, owner, r.TRACKER)
    for j in np.sort(rng.permutation(len(tracks))[:r.MAX_TRACKS]):
        t = tracks[j]
        keep = t[~close[t]]
        rand = np.sort(rng.permutation(t)[:keep.size])
        jobs = [(n, q, t) for n, q in locs.items()]
        if min(keep.size, rand.size) >= 5:
            jobs += [("drop_near", loc, keep), ("drop_random", loc, rand)]
        for name, q, idx in jobs:
            res = r.analyse_track(q, idx, cell, [(name, "ideal", "external", True)], cfg)[0]
            rows.append({**cell, "video": video, "track": int(j), "log_D_true": math.log(d), "near_share": float(close[t].mean()), **res})
    g = np.flatnonzero(good)
    spots = pd.DataFrame({"cell": c, "video": video, "near": near[g], "sd": loc["sd"][g], "photons": loc["photons"][g], "width": loc["width"][g],
                          "ex": loc["x"][g] - true["x"][g], "ey": loc["y"][g] - true["y"][g], "log_D_true": math.log(d)})
    return rows, spots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--videos", type=int, nargs=len(CELLS), required=True, help="videos per cell")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one_video, [(c, i) for c, n in enumerate(args.videos) for i in range(n)]))
    pd.DataFrame([x for rows, _ in res for x in rows]).to_csv(args.out / "tracks.csv", index=False, lineterminator="\n")
    pd.concat([s for _, s in res]).to_csv(args.out / "spots.csv", index=False, lineterminator="\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
