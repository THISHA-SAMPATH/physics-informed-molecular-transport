"""E5 development: tracking quality on practice videos for a few tracker settings. Interval coverage is deliberately not computed here."""
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from examples import e5_video as v  # noqa: E402

DEV_SEED = 99990004
CAM = v.Camera()


def one(job):
    motion, d, density, photons, exposure, rep = job
    rng = np.random.default_rng([DEV_SEED, int(d * 1000), density, int(photons), int(exposure * 10), rep, len(motion)])
    im, t = v.simulate_video(motion=motion, d=d, density=density, photons=photons, exposure=exposure, frames=100, rng=rng)
    out = []
    w = CAM.size * CAM.pixel
    inside = t["on"] & (t["x"] > .5) & (t["x"] < w - .5) & (t["y"] > .5) & (t["y"] < w - .5)
    for thr in (4.0, 5.0, 6.0):
        t0 = time.time()
        loc = v.localise(im, CAM, v.Tracker(threshold=thr))
        owner = v.match_truth(loc, t)
        good = owner >= 0
        err = np.concatenate([loc["x"][good] - t["x"][owner[good], loc["frame"][good]], loc["y"][good] - t["y"][owner[good], loc["frame"][good]]])
        sd = np.tile(loc["sd"][good], 2)
        seen = np.zeros_like(inside)
        seen[owner[good], loc["frame"][good]] = True
        sec = time.time() - t0
        for radius in (0.7, 0.9, 1.1):
            tr = v.Tracker(threshold=thr, radius=radius)
            tracks = v.link(loc, tr)
            pairs = [(owner[a], owner[b]) for k in tracks for a, b in zip(k, k[1:])]
            wrong = np.mean([a != b or a < 0 for a, b in pairs]) if pairs else np.nan
            mixed = np.mean([len(set(owner[k])) > 1 for k in tracks]) if tracks else np.nan
            out.append(dict(motion=motion, d=d, density=density, photons=photons, exposure=exposure, thr=thr, radius=radius,
                            recall=(seen & inside).sum() / max(inside.sum(), 1), false_share=1 - good.mean() if good.size else np.nan,
                            rms_err_nm=1000 * np.sqrt(np.mean(err**2)), median_err_ratio=np.median(np.abs(err)) / 0.6745 / np.median(sd),
                            rms_ratio=np.sqrt(np.mean(err**2) / np.mean(sd**2)), n_tracks=len(tracks), n_ideal=len(v.true_links(loc, owner, tr)),
                            med_len=np.median([len(k) for k in tracks]) if tracks else np.nan, wrong_links=wrong, mixed_tracks=mixed, sec=sec))
    return out


if __name__ == "__main__":
    jobs = [(m, d, k, p, e, r) for m, d, k, p, e, r in itertools.product(["brownian"], [0.03, 0.4], [5, 25], [200.0, 1000.0], [0.2, 1.0], range(2))]
    t0 = time.time()
    with ProcessPoolExecutor(5) as ex:
        df = pd.DataFrame([r for rows in ex.map(one, jobs) for r in rows])
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    num = ["recall", "false_share", "rms_err_nm", "median_err_ratio", "rms_ratio", "n_tracks", "n_ideal", "med_len", "wrong_links", "mixed_tracks", "sec"]
    print(df.groupby(["thr", "radius"])[["recall", "false_share", "wrong_links", "mixed_tracks", "n_tracks", "n_ideal"]].mean().round(3))
    print(df[(df.thr == 5) & (df.radius == .9)].groupby(["density", "photons", "exposure", "d"])[num].mean().round(3))
    print(df[(df.density == 25) & (df.thr == 5)].groupby(["d", "radius"])[["wrong_links", "mixed_tracks", "med_len"]].mean().round(3))
    print(f"{time.time() - t0:.0f}s")
