"""Practice check (GEM and Spot-On only): can a classifier tell two FAKE groups of one condition apart when tracks of the same cell are in training and test data?

True accuracy is 0.5. Compared: tracks split at random against whole cells held out. Not a result; no criterion.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.group_comparison_check import SPOTON  # noqa: E402
from examples.real_run import GEM, gem_group  # noqa: E402

SEED, K, PER_CELL, REPEATS = 99990016, 5, 100, 5


def features(d: pd.DataFrame, minimum: int) -> np.ndarray:
    """Usual shape and mobility features of each track without gaps; no position, time or cell information."""
    out, d = [], d.sort_values(["track", "frame"])
    a = d.groupby("track").frame.agg(["size", "min", "max"])
    ok = a.index[(a["size"] >= minimum) & (a["max"] - a["min"] == a["size"] - 1)].to_numpy()
    ok = np.random.default_rng([SEED, len(d)]).permutation(ok)[:PER_CELL + 20]  # only a random sample of tracks is needed
    for _, g in d[d.track.isin(ok)].groupby("track"):
        f, p = g.frame.to_numpy(), g[["x", "y"]].to_numpy(float)
        if len(g) < minimum or f[-1] - f[0] != len(g) - 1:
            continue
        s = np.diff(p, axis=0)
        q = (s ** 2).sum(1)
        if q.min() <= 0:
            continue
        c = p - p.mean(0)
        e = np.linalg.eigvalsh(c.T @ c / len(p))
        m2 = ((p[2:] - p[:-2]) ** 2).sum(1).mean()
        out.append((np.log(q.mean()), np.log(m2 / q.mean()), (s[1:] * s[:-1]).sum(1).mean() / q.mean(), np.linalg.norm(p[-1] - p[0]) / np.sqrt(q).sum(), e[0] / e[1], np.log(e.sum()), np.log(q).std(), len(p)))
    return np.array(out)


def read(job: tuple) -> tuple | None:
    kind, a, b = job
    if kind == "GEM":
        d = pd.read_csv(a, usecols=["Trajectory", "Frame", "x", "y"]).rename(columns={"Trajectory": "track", "Frame": "frame"})
        group = gem_group(Path(a).stem)
    else:
        with zipfile.ZipFile(a) as z, z.open(b) as f:
            d = pd.read_csv(f, usecols=["trajectory", "frame", "x", "y"]).rename(columns={"trajectory": "track"})
        group = ("H2B " if "H2B" in b else "NLS ") + next(q for q in Path(b).stem.split("_") if q.endswith("561nm")).split("-")[0]
    x = features(d, 10 if kind == "GEM" else 5)
    return (kind, group, x) if len(x) >= 40 else None


def condition(job: tuple) -> list[dict]:
    kind, group, cells, seed = job
    rng, rows = np.random.default_rng([SEED, seed]), []
    for r in range(REPEATS):
        pick = [cells[i] for i in rng.permutation(len(cells))[:2 * K]]
        n = min(PER_CELL, min(map(len, pick)))
        X = np.concatenate([c[rng.permutation(len(c))[:n]] for c in pick])
        y, cell = np.repeat(np.arange(2 * K) >= K, n).astype(int), np.repeat(np.arange(2 * K), n)
        model = lambda: RandomForestClassifier(100, min_samples_leaf=3, random_state=r)  # noqa: E731
        t = np.zeros(len(y))
        for a, b in StratifiedKFold(K, shuffle=True, random_state=r).split(X, y):
            t[b] = model().fit(X[a], y[a]).predict(X[b]) == y[b]
        u = np.zeros(len(y))
        for f in range(K):  # one cell of each group is held out
            b = np.isin(cell, (f, f + K))
            u[b] = model().fit(X[~b], y[~b]).predict(X[b]) == y[b]
        rows.append({"data": kind, "group": group, "tracks": len(y), "tracks_split": t.mean(), "cells_held_out": u.mean()})
    return rows


def main() -> None:
    jobs = [("GEM", str(p), "") for p in sorted(GEM.glob("Traj*.csv"))]
    for p in sorted(SPOTON.glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            jobs += [("Spot-On", str(p), n) for n in sorted(z.namelist()) if n.endswith(".csv")]
    with ProcessPoolExecutor(3) as ex:
        cells = {}
        for r in filter(None, ex.map(read, jobs, chunksize=4)):
            cells.setdefault(r[:2], []).append(r[2])
        d = pd.DataFrame([q for rows in ex.map(condition, [(*k, v, i) for i, (k, v) in enumerate(sorted(cells.items())) if len(v) >= 2 * K]) for q in rows])
    se = .5 / np.sqrt(d.tracks)
    d["split_sig"], d["held_sig"] = d.tracks_split > .5 + 1.645 * se, d.cells_held_out > .5 + 1.645 * se
    print(d.groupby(["data", "group"]).mean().round(3).to_string())
    print(d.drop(columns="group").groupby("data").mean().round(3).to_string())
    print("largest accuracy on fake groups", d.tracks_split.max().round(3))


if __name__ == "__main__":
    main()
