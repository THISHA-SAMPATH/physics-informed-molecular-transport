"""Exploratory feasibility check: movies of ONE condition are split at random into two fake groups. How often does a test call them different (should be 5%)?

Per track: ln of the mean squared step (a simple measure of D plus noise; no interval method is used).
Data: GEM tracks (Zenodo 24546145, at least 10 points) and Spot-On ExpA (Zenodo 834781, at least 5 points; condition = protein and excitation, one file per cell).
"""

from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.real_run import GEM, gem_group  # noqa: E402

SEED, SPLITS = 99990010, 400


SPOTON = Path(__file__).resolve().parents[1] / "data/raw/spoton_834781/v1"
EDGES = np.r_[-np.inf, np.linspace(-1, 1, 4001), np.inf]  # bins for the pooled-step test, in units of a common scale


def per_movie(d: pd.DataFrame, minimum: int, meta: dict) -> dict | None:
    """d: columns track, frame, x, y of one movie or cell."""
    d = d.assign(track=pd.factorize(d.track)[0]).sort_values(["track", "frame"])
    ok = (d.track.diff() == 0) & (d.frame.diff() == 1)
    dx, dy = d.x.diff()[ok], d.y.diff()[ok]
    a = (dx ** 2 + dy ** 2).groupby(d.track[ok]).agg(["mean", "count"])
    a = a[(a["count"] >= minimum - 1) & (a["mean"] > 0)]
    return {**meta, "v": np.log(a["mean"].to_numpy()), "steps": np.concatenate([dx, dy])} if len(a) >= 10 else None


def gem() -> list[dict]:
    out = []
    for p in sorted(GEM.glob("Traj*.csv")):
        d = pd.read_csv(p, usecols=["Trajectory", "Frame", "x", "y"]).rename(columns={"Trajectory": "track", "Frame": "frame"})
        batch = "_".join(p.stem.split("_")[1:3]) if "Rep" in p.stem else "SaphHeLa" if "SaphHeLa" in p.stem else "well" if "well" in p.stem else "plain"
        out.append(per_movie(d, 10, {"data": "GEM", "group": gem_group(p.stem), "batch": batch}))
    return [m for m in out if m]


def spoton() -> list[dict]:
    """Read directly; the validating loader in src takes seconds per cell."""
    out = []
    for path in sorted(SPOTON.glob("*.zip")):
        with zipfile.ZipFile(path) as z:
            for n in sorted(i for i in z.namelist() if i.endswith(".csv")):
                parts = Path(n).stem.split("_")
                with z.open(n) as f:
                    d = pd.read_csv(f, usecols=["trajectory", "frame", "x", "y"]).rename(columns={"trajectory": "track"})
                exc = next(q for q in parts if q.endswith("561nm")).split("-")[0]
                out.append(per_movie(d, 5, {"data": "Spot-On", "group": f"{'H2B' if 'H2B' in n else 'NLS'} {exc}", "batch": next(q for q in parts if q.startswith("rep"))}))
    return [m for m in out if m]


def ks_p(h1: np.ndarray, h2: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov test from fine histograms (asymptotic)."""
    n1, n2 = h1.sum(), h2.sum()
    return float(stats.kstwobign.sf(np.abs(np.cumsum(h1) / n1 - np.cumsum(h2) / n2).max() * np.sqrt(n1 * n2 / (n1 + n2))))


def rates(ms: list[dict], per_side: int, rng) -> dict:
    scale = 8 * np.median([np.std(m["steps"]) for m in ms])
    hist = [np.histogram(m["steps"] / scale, EDGES)[0] for m in ms]
    hit = np.zeros((SPLITS, 4), bool)
    for s in range(SPLITS):
        o = rng.permutation(len(ms))[:2 * per_side]
        i, j = o[:per_side], o[per_side:]
        a, b = [ms[k]["v"] for k in i], [ms[k]["v"] for k in j]
        A, B = np.concatenate(a), np.concatenate(b)
        hit[s] = (ks_p(sum(hist[k] for k in i), sum(hist[k] for k in j)) < .05, stats.ttest_ind(A, B, equal_var=False).pvalue < .05,
                  stats.mannwhitneyu(A, B).pvalue < .05, stats.ttest_ind([x.mean() for x in a], [x.mean() for x in b]).pvalue < .05)
    return dict(zip(("steps_KS", "tracks_t", "tracks_MW", "movie_means_t"), hit.mean(axis=0)))


def main() -> None:
    t0, rows, rng = time.time(), [], np.random.default_rng(SEED)
    ms = {"gem": gem, "spoton": spoton}[sys.argv[1]]()
    print(f"loaded {len(ms)} movies in {time.time() - t0:.0f} s", flush=True)
    for group in sorted({m["group"] for m in ms}):
        g = [m for m in ms if m["group"] == group]
        k = 5 if len(g) >= 10 else 3
        if len(g) >= 2 * k:
            rows.append({"data": g[0]["data"], "group": group, "movies": len(g), "batches": len({m["batch"] for m in g}), "tracks": sum(len(m["v"]) for m in g),
                         "median_tracks": int(np.median([len(m["v"]) for m in g])), "per_side": k, **rates(g, k, rng)})
    print(pd.DataFrame(rows).round(3).to_string(), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
