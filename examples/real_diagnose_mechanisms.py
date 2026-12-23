"""Exploratory (docs/real_diagnosis/plan.md): simulated HeLa-like tracks with one or more suspected mechanisms.

Each simulated track copies the length, step variance and lag-1 covariance of one real HeLa track.
    --signs   compare the signs of step 1 with the real tracks (used to set the strengths); no interval
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.real_diagnose_signs import SEED, load, signs  # noqa: E402
from examples.real_diagnose_surrogates import analyse, report  # noqa: E402

FAST = 0.6  # variance of the per-frame factor on D (gamma, mean 1)
SLOW_SD, SLOW_PHI = 0.6, 0.9  # ln D along the track: sd and per-frame memory
HURST = 0.42
ELONGATION = 0.42  # ln ratio of step variance along and across the track's own random axis
KINDS = ("simple", "bursts", "bursts+slow", "subdiffusion", "elongated", "all")


def simulate(xy: np.ndarray, kind: str, rng) -> np.ndarray:
    s = np.diff(xy, axis=1)
    m, v = s.shape[1], (s * s).mean()
    noise = min(max(-(s[:, 1:] * s[:, :-1]).mean(), 0.0), v / 2)
    z = rng.normal(size=(2, m))
    if kind in ("subdiffusion", "all"):
        k = np.arange(m, dtype=float)
        c = 0.5 * ((k + 1) ** (2 * HURST) - 2 * k ** (2 * HURST) + np.abs(k - 1) ** (2 * HURST))
        z = z @ np.linalg.cholesky(c[np.abs(np.subtract.outer(np.arange(m), np.arange(m)))]).T
        noise = max(noise + c[1] * v, 0.0)  # part of the lag-1 correlation now comes from the motion
    if kind in ("elongated", "all"):
        a = rng.uniform(0, math.pi)
        turn = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        e = np.exp(np.array([ELONGATION, -ELONGATION]) / 4)
        z = turn @ (z * (e / math.sqrt((e ** 2).mean()))[:, None])
    w = np.ones(m)
    if kind in ("bursts", "bursts+slow", "all"):
        w = w * rng.gamma(1 / FAST, FAST, m)
    if kind in ("bursts+slow", "all"):
        b = np.empty(m)
        b[0] = rng.normal()
        for j in range(1, m):
            b[j] = SLOW_PHI * b[j - 1] + math.sqrt(1 - SLOW_PHI ** 2) * rng.normal()
        w = w * np.exp(SLOW_SD * b - SLOW_SD ** 2 / 2)
    step2 = max(v - 2 * noise, 1e-4 * v)
    p = np.concatenate([np.zeros((2, 1)), np.cumsum(np.sqrt(step2 * w) * z, axis=1)], axis=1)
    return p + math.sqrt(noise) * rng.normal(size=p.shape)


def work(job) -> list[dict]:
    items, kinds = job
    return [{"i": i, "movie": k[0], "track": k[1], "group": g, "version": v, **analyse(simulate(xy, v, np.random.default_rng([SEED, 3, KINDS.index(v), i])), False)}
            for i, k, g, xy in items for v in kinds]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--kinds", nargs="*", default=list(KINDS[1:]))
    args = ap.parse_args()
    items = [(i, k, g, xy) for i, (k, (g, xy)) in enumerate(load().items()) if g.startswith("hela")]
    if args.signs:
        rows = [{"kind": "0 real", **signs(xy)} for *_, xy in items]
        rows += [{"kind": k, **signs(simulate(xy, k, np.random.default_rng([SEED, 4, i])))} for i, _, _, xy in items for k in KINDS]
        print(pd.DataFrame(rows).groupby("kind").mean().T.round(3).to_string())
        return
    if args.out.exists():
        raise SystemExit("output exists")
    with ProcessPoolExecutor(args.workers) as ex:
        d = pd.DataFrame([r for part in ex.map(work, [(items[a:a + 20], args.kinds) for a in range(0, len(items), 20)]) for r in part])
    d.to_csv(args.out, index=False, lineterminator="\n")
    report(d)


if __name__ == "__main__":
    main()
