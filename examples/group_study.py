"""Tests between two groups of movies: error rates, power, planning and criteria G1 to G4 (docs/group_comparison/specification.md).

Input: movies as dicts with "group" (condition), "v" (ln mean squared step per track) and "steps". Conditions are split at random;
a known change multiplies the squared steps of the second group by `ratio`. All rates are exact functions of per-movie summaries, so runs are fast.
"""

from __future__ import annotations

from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.group_methods_pilot import moderated_p, variance_prior, weighted_p  # noqa: E402

RATIOS, SIZES, SPLITS, BINS = (1.0, 1.25, 1.5, 2.0), (3, 4, 5), 2000, 2000
TRACK_TESTS, MOVIE_TESTS = ("steps KS", "tracks Welch", "tracks Mann-Whitney"), ("means Welch", "means Student", "means permutation", "weighted", "moderated", "bootstrap of movies")


def power(sd: float, k: int, ratio: float) -> float:
    """Chance that Student's test at 5% on k against k movie means finds a change of ln(ratio); sd = spread of the movie means."""
    df, nc = 2 * k - 2, abs(math.log(ratio)) / (sd * math.sqrt(2 / k))
    c = stats.t.ppf(.975, df)
    # average over the estimated spread; scipy's noncentral t returns NaN for some large nc
    s = np.sqrt(stats.chi2.ppf((np.arange(4000) + .5) / 4000, df) / df)
    return float(np.mean(stats.norm.sf(c * s - nc) + stats.norm.cdf(-c * s - nc)))


def movies_needed(sd: float, ratio: float, target: float = .8) -> int:
    return next(k for k in range(2, 100000) if power(sd, k, ratio) >= target)


def split_rates(ms: list[dict], k: int, ratio: float, prior, rng, splits: int = SPLITS) -> dict:
    """Share of splits with p < 0.05 for every test; ms are the movies of one condition."""
    n, add = len(ms), math.log(ratio)
    o = np.array([rng.permutation(n)[:2 * k] for _ in range(splits)])
    A, B = o[:, :k], o[:, k:]
    size, m = np.array([len(x["v"]) for x in ms]), np.array([x["v"].mean() for x in ms])
    var = np.array([x["v"].var(ddof=1) for x in ms])
    p = {}
    # steps: distribution functions on a common grid; the changed group is read at x / sqrt(ratio)
    grid = np.linspace(-1, 1, BINS + 1) * 8 * np.median([np.std(x["steps"]) for x in ms])
    srt, cnt = [np.sort(x["steps"]) for x in ms], np.array([len(x["steps"]) for x in ms])
    F = np.array([np.searchsorted(s, grid, "right") for s in srt], float)
    G = F if ratio == 1 else np.array([np.searchsorted(s, grid / math.sqrt(ratio), "right") for s in srt], float)
    n1, n2 = cnt[A].sum(1), cnt[B].sum(1)
    d = np.array([np.abs(F[a].sum(0) / x - G[b].sum(0) / y).max() for a, b, x, y in zip(A, B, n1, n2)])
    p["steps KS"] = stats.kstwobign.sf(d * np.sqrt(n1 * n2 / (n1 + n2)))
    # tracks: pooled mean and variance from per-movie sums
    def pooled(i):
        N, M = size[i].sum(1), (size[i] * m[i]).sum(1) / size[i].sum(1)
        return N, M, (((size[i] - 1) * var[i]).sum(1) + (size[i] * (m[i] - M[:, None]) ** 2).sum(1)) / (N - 1)
    (Na, Ma, Va), (Nb, Mb, Vb) = pooled(A), pooled(B)
    p["tracks Welch"] = stats.ttest_ind_from_stats(Ma, np.sqrt(Va), Na, Mb + add, np.sqrt(Vb), Nb, equal_var=False).pvalue
    vs = [np.sort(x["v"]) for x in ms]
    U = np.array([[np.searchsorted(vs[i], ms[j]["v"] + add).sum() if i != j else 0 for j in range(n)] for i in range(n)], float)
    u = np.array([U[np.ix_(a, b)].sum() for a, b in zip(A, B)])
    p["tracks Mann-Whitney"] = 2 * stats.norm.sf(np.abs(u - Na * Nb / 2) / np.sqrt(Na * Nb * (Na + Nb + 1.) / 12))
    # movies
    x, y = m[A], m[B] + add
    diff, s2 = y.mean(1) - x.mean(1), (x.var(1, ddof=1) + y.var(1, ddof=1)) / 2
    p["means Welch"] = stats.ttest_ind(x, y, axis=1, equal_var=False).pvalue
    p["means Student"] = stats.ttest_ind(x, y, axis=1).pvalue
    z = np.concatenate([x, y], axis=1)
    first = np.array(list(combinations(range(2 * k), k)))
    sums = z[:, first].sum(2)
    p["means permutation"] = (np.abs(2 * sums - z.sum(1)[:, None]) >= np.abs(diff * k)[:, None] - 1e-9).mean(1)
    p["weighted"] = weighted_p(z, (var / size)[o], k)
    p["moderated"] = moderated_p(diff, s2, k, prior)
    b = rng.integers(k, size=(1000, 2, k))
    lo, hi = np.quantile(y[:, b[:, 1]].mean(2) - x[:, b[:, 0]].mean(2), [.025, .975], axis=1)
    p["bootstrap of movies"] = np.where((lo > 0) | (hi < 0), 0., 1.)
    return {name: float((q < .05).mean()) for name, q in p.items()}


def spreads(ms: list[dict], minimum: int = 6) -> pd.DataFrame:
    g = pd.DataFrame({"group": [x["group"] for x in ms], "m": [x["v"].mean() for x in ms]}).groupby("group").m.agg(["std", "count"])
    return g[g["count"] >= minimum]


def condition_rows(job: tuple) -> list[dict]:
    c, group, q, prior, seed, splits = job
    rows = []
    for k in SIZES:
        for ratio in RATIOS:
            if len(q) >= 2 * k:
                r = split_rates(q, k, ratio, prior, np.random.default_rng([seed, c, k, int(100 * ratio)]), splits)
                rows += [{"group": group, "movies": len(q), "k": k, "ratio": ratio, "test": t, "rate": v} for t, v in r.items()]
    return rows


def table(ms: list[dict], development: list[dict], seed: int, splits: int = SPLITS, mapper=map) -> pd.DataFrame:
    """One row per condition, size, ratio and test. The moderated test borrows its prior from the development movies only."""
    dev = spreads(development)
    prior = variance_prior(dev["std"].to_numpy() ** 2, dev["count"].to_numpy() - 1)
    jobs = [(c, g, [x for x in ms if x["group"] == g], prior, seed, splits) for c, g in enumerate(spreads(ms).index)]
    return pd.DataFrame([r for rows in mapper(condition_rows, jobs) for r in rows])


def limits(x: np.ndarray, seed: int) -> tuple[float, float, float]:
    """Mean over conditions with 95% limits from resampling conditions."""
    x = np.asarray(x)
    b = x[np.random.default_rng(seed).integers(len(x), size=(10000, len(x)))].mean(1)
    return (float(x.mean()), *map(float, np.quantile(b, [.025, .975])))


def criteria(t: pd.DataFrame, development: list[dict], seed: int) -> dict:
    """G1 to G4 for one confirmation dataset."""
    big = t[t.k == t.groupby("group").k.transform("max")]
    null = big[big.ratio == 1].pivot(index="group", columns="test", values="rate")
    out = {"conditions": len(null)}
    m, lo, hi = limits(null["tracks Welch"], seed)
    out["G1"] = {"rate": m, "low": lo, "high": hi, "pass": lo > .20}
    m, lo, hi = limits(null["means Welch"], seed)
    out["G2"] = {"rate": m, "low": lo, "high": hi, "worst": float(null["means Welch"].max()), "pass": hi < .08 and null["means Welch"].max() <= .12}
    sd = spreads(development)["std"]
    cells = []
    for (k, ratio), q in t[(t.test == "means Student") & (t.ratio > 1)].groupby(["k", "ratio"]):
        cells.append({"k": k, "ratio": ratio, "observed": q.rate.mean(), "predicted": float(np.mean([power(s, k, ratio) for s in sd]))})
    c = pd.DataFrame(cells)
    out["G3"] = {"cells": cells, "largest_error": float((c.observed - c.predicted).abs().max()), "pass": bool(((c.observed - c.predicted).abs() <= .10).all())}
    three = t[(t.k == 3) & (t.ratio > 1)].groupby("test").rate.mean()
    gain = float(three["moderated"] - three["means Student"])
    out["G4"] = {"rate": float(null["moderated"].mean()), "worst": float(null["moderated"].max()), "gain_at_3": gain,
                 "pass": bool(null["moderated"].mean() <= .06 and null["moderated"].max() <= .10 and gain >= .05)}
    return out


def rehearse() -> None:
    """Practice data only: each dataset scored with the other as development data. Not a result."""
    from examples.group_comparison_check import gem, spoton
    data = {"GEM": gem(), "Spot-On": spoton()}
    for name, ms in data.items():
        dev = data["Spot-On" if name == "GEM" else "GEM"]
        t = table(ms, dev, 99990012, 1000)
        print(name, "\n", t.groupby(["test", "k", "ratio"]).rate.mean().unstack([1, 2]).round(2).to_string())
        for k, v in criteria(t, dev, 1).items():
            print(k, {a: b if not isinstance(b, float) else round(b, 3) for a, b in v.items() if a != "cells"} if isinstance(v, dict) else v)
            if k == "G3":
                print(pd.DataFrame(v["cells"]).round(2).to_string(index=False))


if __name__ == "__main__":
    rehearse()
