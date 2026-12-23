"""Exploratory (docs/real_diagnosis/plan.md): crossed and normal split rates for altered versions of the real GEM tracks.

    python examples/real_diagnose_surrogates.py --out <dir> --workers 3 [--union --per-group 60] [--versions ...]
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

from examples.real_diagnose_signs import SEED, load, null_track  # noqa: E402
from examples.real_run import PIXEL, STEP, fit_classes, split  # noqa: E402
from examples.real_score import cluster_ci, compare, disagree  # noqa: E402
from src.physics.gaussian_models import MechanisticFitConfig, increments_from_track  # noqa: E402
from src.uncertainty.global_profile import profile_global  # noqa: E402
from src.uncertainty.identifiable_intervals import IntervalSpec  # noqa: E402

VERSIONS = ("real", "matched", "shuffled", "rotated", "evened", "directions", "evened+directions")


def alter(xy: np.ndarray, version: str, rng) -> np.ndarray:
    s = np.diff(xy, axis=1)
    m = s.shape[1]
    if version == "matched":
        return null_track(xy, rng)
    if version == "shuffled":
        s = s[:, rng.permutation(m)]
    elif version == "rotated":
        a = rng.uniform(0, 2 * math.pi)
        s = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ s
    elif version == "evened+directions":  # sizes Gaussian, order of sizes kept, no directional memory
        return alter(alter(xy, "evened", rng), "directions", rng)
    elif version == "evened":
        length = np.hypot(*s)
        new = np.empty(m)
        new[np.argsort(length)] = np.sort(np.sqrt(rng.exponential(size=m)))  # Rayleigh lengths, same ranks
        s = s * new / np.maximum(length, 1e-12)
    elif version == "directions":
        a = rng.uniform(0, 2 * math.pi, m)
        s = np.hypot(*s) * np.array([np.cos(a), np.sin(a)])
    return np.concatenate([np.zeros((2, 1)), np.cumsum(s, axis=1)], axis=1)


def analyse(xy: np.ndarray, union: bool) -> dict:
    cfg, parts = MechanisticFitConfig(), {}
    for part, (a, b) in split(PIXEL * xy[0], PIXEL * xy[1]).items():
        f = np.arange(a.size)
        inc = increments_from_track(f, a, b, f * STEP)
        if union:
            parts[part] = {r["model"]: {"m_increments": inc.m, **r} for r in fit_classes(inc, "free", math.nan, cfg)}
        else:
            parts[part] = profile_global(inc, IntervalSpec("brownian", reml=True, sigma_mode="free", cfg=cfg)).as_dict()
    if union:
        return {k: compare(parts[f"{k}_1"], parts[f"{k}_2"], "union") is True for k in ("half", "cross")}
    return {k: disagree(parts[f"{k}_1"], parts[f"{k}_2"]) is True for k in ("half", "cross")}


def work(job) -> list[dict]:
    items, versions, union = job
    out = []
    for i, key, group, xy in items:
        for v in versions:
            z = xy if v == "real" else alter(xy, v, np.random.default_rng([SEED, 1, VERSIONS.index(v), i]))
            out.append({"i": i, "movie": key[0], "track": key[1], "group": group, "version": v, **analyse(z, union)})
    return out


def report(d: pd.DataFrame) -> None:
    f = lambda t: "%.3f (%.3f-%.3f)" % t  # noqa: E731
    d = pd.concat([d, d.assign(group=d.group.str[:5].str.strip("_") + " all")])
    for (g, v), q in d.groupby(["group", "version"], sort=False):
        print(g.ljust(11), v.ljust(11), len(q), "crossed", f(cluster_ci(q.cross, q.movie)), "normal", f(cluster_ci(q.half, q.movie)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--union", action="store_true")
    ap.add_argument("--per-group", type=int)
    ap.add_argument("--hela", action="store_true", help="HeLa tracks only")
    ap.add_argument("--versions", nargs="*", default=list(VERSIONS))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("output exists")
    items = [(i, k, g, xy) for i, (k, (g, xy)) in enumerate(load().items())]
    if args.hela:
        items = [t for t in items if t[2].startswith("hela")]
    if args.per_group:
        rng, keep = np.random.default_rng([SEED, 2]), []
        for g in sorted({t[2] for t in items}):
            sub = [t for t in items if t[2] == g]
            keep += [sub[j] for j in rng.permutation(len(sub))[:args.per_group]]
        items = keep
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for part in ex.map(work, [(items[a:a + 20], args.versions, args.union) for a in range(0, len(items), 20)]) for r in part]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(args.out, index=False, lineterminator="\n")
    report(d)


if __name__ == "__main__":
    main()
