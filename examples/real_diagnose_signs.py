"""Exploratory (docs/real_diagnosis/plan.md): signs of each suspected cause in the real GEM tracks, against tracks simulated from each track's own fit."""

import glob
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RUN = Path("results/real_data_v1")
SEED = 99990008
MAXN = 60


def load():
    d = pd.read_csv(RUN / "r2_tracks.csv")
    return {(m, t): (g.group.iloc[0], g[["x", "y"]].to_numpy().T[:, :MAXN]) for (m, t), g in d.groupby(["movie", "Trajectory"])}


def fits():
    """Noise, D and kappa (per step, pixels) of each track: mean over its two halves of the frozen Brownian and confined fits."""
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(RUN / "shards/r2_*.csv"))])
    d = d[d.part.isin(["half_1", "half_2"])]
    return d


def null_track(xy, rng):
    """Brownian motion plus white noise with the track's own step variance and lag-1 covariance (moment estimates), equal in x and y."""
    s = np.diff(xy, axis=1)
    v, c = (s * s).mean(), (s[:, 1:] * s[:, :-1]).mean()
    noise = min(max(-c, 0.0), v / 2)
    step2 = max(v - 2 * noise, 1e-4 * v)
    n = xy.shape[1]
    return np.cumsum(math.sqrt(step2) * rng.normal(size=(2, n)), axis=1) + math.sqrt(noise) * rng.normal(size=(2, n))


def signs(xy):
    s = np.diff(xy, axis=1)
    v = (s * s).mean(axis=1)
    z = s / np.sqrt(v)[:, None]
    q = z * z - 1
    r = lambda k: float((z[:, k:] * z[:, :-k]).mean())  # noqa: E731
    h = xy.shape[1] // 2
    ratio = [math.log((np.diff(p[0]) ** 2).mean() / (np.diff(p[1]) ** 2).mean()) for p in (xy[:, :h], xy[:, h:2 * h])]
    r1 = [float((z[:, a + 1:b] * z[:, a:b - 1]).mean()) for a, b in ((0, h - 1), (h, 2 * h - 1))]
    return {"kurtosis": float((z ** 4).mean()), "largest_step": float(np.abs(z).max()), "sq_xy_same_time": float((q[0] * q[1]).mean()),
            "sq_lag1_other_axis": float((q[0, 1:] * q[1, :-1]).mean() + (q[1, 1:] * q[0, :-1]).mean()) / 2, "corr1": r(1), "corr2": r(2), "corr3": r(3), "corr5": r(5),
            "xy_corr": float((z[0] * z[1]).mean()), "log_xy_ratio_abs": abs(sum(ratio) / 2), "ratio_h1h2": ratio[0] * ratio[1],
            "logvar_change": abs(math.log((np.diff(xy[:, :h]) ** 2).mean() / (np.diff(xy[:, h:2 * h]) ** 2).mean())), "corr1_change": abs(r1[0] - r1[1]), "logvar": math.log(v.mean())}


if __name__ == "__main__":
    pairs = pd.read_csv(RUN / "scores/r2_pairs.csv")
    dis = {(r.movie, r.track): r.cross_disagree for r in pairs[pairs.method == "brownian"].itertuples() if r.group != "control"}
    rows = []
    for i, ((m, t), (g, xy)) in enumerate(load().items()):
        rng = np.random.default_rng([SEED, i])
        rows.append({"group": g, "movie": m, "track": t, "kind": "real", "cross": dis[(m, t)], **signs(xy)})
        for _ in range(3):
            rows.append({"group": g, "movie": m, "track": t, "kind": "null", "cross": None, **signs(null_track(xy, rng))})
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    num = [c for c in d.columns if c not in ("group", "movie", "track", "kind", "cross")]
    print(d.groupby(["group", "kind"])[num].mean().T.round(3).to_string())
    r = d[d.kind == "real"]
    print("\nreal tracks, crossed Brownian halves agree / disagree")
    print(r.groupby([r.group.str[:5], "cross"])[num].mean().T.round(3).to_string())
