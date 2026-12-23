"""Practice run for the warning (seed 99990009). Never use its numbers as evidence."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.e1_score import MODELS, choose, hull  # noqa: E402
from examples.motion_warning import DT, FIT, check, make_table, residuals, statistics  # noqa: E402
from examples.real_run import fit_classes  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402

SEED, D, LENGTHS = 99990009, 0.3, (30, 60)
NULLS = [("brownian", 0, .03), ("brownian", 0, 2.), ("directed", 1., .3), ("directed", 3., .3), ("confined", .1, .03), ("confined", .1, 2.), ("confined", .6, .03), ("confined", .6, 2.)]
ODD = [("bursts", 0, .3), ("switch_d", 0, .3), ("slow_d", 0, .3), ("subdiffusion", 0, .3), ("ctrw", 0, .3), ("stop_go", 0, .3), ("hela_like", 0, .3)]


def generate(kind: str, e: float, x: float, n: int, rng):
    """(positions with noise, time-averaged D)."""
    m, step2 = n - 1, 2 * D * DT
    z, w, extra = rng.normal(size=(2, m)), np.ones(m), 0.0
    if kind == "confined":
        a, var = math.exp(-e), step2 / (2 * e)
        p = np.empty((2, n))
        p[:, 0] = math.sqrt(var) * rng.normal(size=2)
        for j in range(m):
            p[:, j + 1] = a * p[:, j] + math.sqrt(var * (1 - a * a)) * z[:, j]
        return p + math.sqrt(x * step2 / 2) * rng.normal(size=p.shape), D
    two = lambda: (rng.random() + 0.0 < .5) ^ (np.cumsum(rng.random(m) < .05) % 2).astype(bool)  # noqa: E731
    if kind == "directed":
        v, a = 2 * e * math.sqrt(D / (m * DT)), rng.uniform(0, 2 * math.pi)
        extra = v * DT * np.array([[math.cos(a)], [math.sin(a)]])
    if kind == "stop_go":  # directed runs without change of D
        a = rng.uniform(0, 2 * math.pi)
        extra = 2 * 3 * math.sqrt(D / (m * DT)) * DT * np.array([[math.cos(a)], [math.sin(a)]]) * two()
    if kind == "switch_d":
        w = np.where(two(), 1.0, .1)
    if kind in ("bursts", "hela_like"):
        w = w * rng.gamma(1 / .6, .6, m)
    if kind in ("slow_d", "hela_like"):
        b = np.empty(m)
        b[0] = rng.normal()
        for j in range(1, m):
            b[j] = .9 * b[j - 1] + math.sqrt(1 - .81) * rng.normal()
        w = w * np.exp(.6 * b - .18)
    if kind in ("subdiffusion", "hela_like"):
        k = np.arange(m, dtype=float)
        c = .5 * ((k + 1) ** .84 - 2 * k ** .84 + np.abs(k - 1) ** .84)
        z = z @ np.linalg.cholesky(c[np.abs(np.subtract.outer(np.arange(m), np.arange(m)))]).T
    if kind == "ctrw":  # waits with a heavy tail: many frames without a step
        t = np.cumsum((rng.random(4 * m) ** (-1 / .7)) * .5)
        w = np.histogram(t, bins=np.arange(m + 1))[0].astype(float)
    p = np.concatenate([np.zeros((2, 1)), np.cumsum(np.sqrt(step2 * w) * z + extra, axis=1)], axis=1)
    return p + math.sqrt(x * step2 / 2) * rng.normal(size=p.shape), D * w.mean()


def null_stats(job):
    model, n, a, b = job
    out, cfg, f = [], MechanisticFitConfig(), np.arange(n)
    for i in range(a, b):
        rng = np.random.default_rng([SEED, 1, MODELS.index(model), n, i])
        x = math.exp(rng.uniform(math.log(.03), math.log(2)))
        e = {"brownian": 0, "directed": rng.uniform(1, 3), "confined": math.exp(rng.uniform(math.log(.1), math.log(.6)))}[model]
        p, _ = generate(model, e, x, n, rng)
        inc = increments_from_track(f, p[0], p[1], f * DT)
        out.append(statistics(residuals(inc, FIT[model](inc, cfg))))
    return (model, n), np.array(out)


def evaluate(job):
    c, n, a, b, tables, intervals = job
    kind, e, x = (NULLS + ODD)[c]
    rows = []
    for i in range(a, b):
        p, d = generate(kind, e, x, n, np.random.default_rng([SEED, 2, c, n, i]))
        row = {"kind": kind, "e": e, "x": x, "n": n, **check(p, tables)}
        if intervals:
            f = np.arange(n)
            inc = increments_from_track(f, p[0], p[1], f * DT)
            r = {q["model"]: q for q in fit_classes(inc, "free", math.nan, MechanisticFitConfig())}
            h = hull([r[k] for k in choose({k: r[k]["l_ml"] for k in MODELS}, inc.m)["union"]])
            row |= {"hit": h["lower"] <= math.log(max(d, 1e-12)) <= h["upper"], "width": h["upper"] - h["lower"]}
        rows.append(row)
    return rows


def real(job):
    group, tracks, tables = job
    return [{"group": group, "n": t.shape[1], **check(t, tables)} for t in tracks]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True)
    with ProcessPoolExecutor(3) as ex:
        acc = {}
        for k, s in ex.map(null_stats, [(m, n, a, a + 50) for m in MODELS for n in LENGTHS for a in range(0, 1000, 50)]):
            acc.setdefault(k, []).append(s)
        tables = {k: make_table(np.concatenate(v)) for k, v in acc.items()}
        print("tables ready", flush=True)
        jobs = [(c, n, a, a + 25, tables, False) for c in range(len(NULLS)) for n in LENGTHS for a in range(0, 150, 25)]
        jobs += [(c, n, a, a + 25, tables, n == 60 and a < 100) for c in range(len(NULLS), len(NULLS + ODD)) for n in LENGTHS for a in range(0, 150, 25)]
        d = pd.DataFrame([r for part in ex.map(evaluate, jobs) for r in part])
        d.to_csv(out / "simulated.csv", index=False)
        d["flag"] = d.p < .05
        print(d.groupby(["kind", "e", "x", "n"], sort=False).flag.mean().unstack().round(3).to_string(), flush=True)
        q = d.dropna(subset=["hit"]).copy()
        q["hit"] = q.hit.astype(float)
        print(q.groupby(["kind", "flag"], sort=False).hit.agg(["mean", "size"]).round(3).to_string())
        print(d[d.flag].groupby(["kind", "reason"]).size().unstack(fill_value=0).to_string())
        # real tracks, first 30 or 60 points
        run, work = Path("results/real_data_v1"), []
        with np.load(run / "r1_tracks.npz") as z:
            s = math.sqrt(DT / 3e-4)
            work.append(("bead_300us", [s * (t - t[:, :1])[:, :60] for t in z["xy_300_90"]]))
        g = pd.read_csv(run / "r2_tracks.csv")
        for grp, h in g.groupby("group"):
            tr = [.1 * t[["x", "y"]].to_numpy().T for _, t in h.groupby(["movie", "Trajectory"])]
            for n in LENGTHS:
                use = [t[:, :n] - t[:, :1] for t in tr if t.shape[1] >= n][::3]
                work.append((grp, use))
        r = pd.DataFrame([x for part in ex.map(real, [(g_, t[a:a + 20], tables) for g_, t in work for a in range(0, len(t), 20)]) for x in part])
        r.to_csv(out / "real.csv", index=False)
        print(r.assign(flag=r.p < .05).groupby(["group", "n"]).flag.agg(["mean", "size"]).round(3).to_string())


if __name__ == "__main__":
    main()
