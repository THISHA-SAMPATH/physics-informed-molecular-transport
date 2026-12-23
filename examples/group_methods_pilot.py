"""Practice comparison of tests between two groups of movies (development data only: GEM and Spot-On ExpA). Never use its numbers as confirmation.

Real movies of one condition are split into two groups; a known difference is made by multiplying D of the second group (adding ln ratio to every track).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.group_comparison_check import gem, spoton  # noqa: E402

SEED, SPLITS, RATIOS, SIZES = 99990011, 2000, (1.0, 1.25, 1.5), (3, 4, 5)


def variance_prior(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """(d0, s0^2) of a scaled inverse chi-square prior for variances, by moments of ln s^2 (Smyth 2004)."""
    e = np.log(s2) - special.digamma(df / 2) + np.log(df / 2)
    extra = e.var(ddof=1) - special.polygamma(1, df / 2).mean()
    if extra <= 0:
        return math.inf, math.exp(e.mean())
    h = optimize.brentq(lambda a: special.polygamma(1, a) - extra, 1e-3, 1e6)
    return 2 * h, math.exp(e.mean() + special.digamma(h) - math.log(h))


def moderated_p(diff, s2, k, prior):
    """Two groups of k movies; pooled variance s2 with 2k-2 degrees of freedom, shrunk to the prior."""
    d0, s02 = prior
    df = 2 * k - 2
    post = s02 if math.isinf(d0) else (d0 * s02 + df * s2) / (d0 + df)
    t = np.abs(diff) / np.sqrt(2 * post / k)
    return 2 * (stats.norm.sf(t) if math.isinf(d0) else stats.t.sf(t, d0 + df))


def weighted_p(m, v, k):
    """Random-effects weights 1 / (between-movie variance + sampling variance), Hartung-Knapp test. m, v: (splits, 2k)."""
    g = np.repeat([0, 1], k)
    s2 = (m[:, g == 0].var(axis=1, ddof=1) + m[:, g == 1].var(axis=1, ddof=1)) / 2
    w = 1 / (np.maximum(s2 - v.mean(axis=1), 0)[:, None] + v)
    mu = np.stack([(w * m)[:, g == j].sum(axis=1) / w[:, g == j].sum(axis=1) for j in (0, 1)], axis=1)
    q = (w * (m - mu[:, g]) ** 2).sum(axis=1) / (2 * k - 2)
    se = np.sqrt(q * sum(1 / w[:, g == j].sum(axis=1) for j in (0, 1)))
    return 2 * stats.t.sf(np.abs(mu[:, 1] - mu[:, 0]) / se, 2 * k - 2)


def main() -> None:
    data = {"GEM": gem(), "Spot-On": spoton()}
    cond = {}
    for name, ms in data.items():
        for g in sorted({m["group"] for m in ms}):
            q = [m["v"] for m in ms if m["group"] == g]
            cond[name, g] = (np.array([x.mean() for x in q]), np.array([x.var(ddof=1) / len(x) for x in q]))
    var = {c: (m.var(ddof=1), len(m) - 1) for c, (m, _) in cond.items()}
    for c, (m, v) in cond.items():
        print(c, "movies", len(m), "sd of movie means %.3f" % m.std(ddof=1), "sampling sd %.3f" % math.sqrt(v.mean()))
    rng, rows = np.random.default_rng(SEED), []
    for c, (m, v) in cond.items():
        prior = {}
        for label, use in (("own dataset", [k for k in var if k != c and k[0] == c[0]]), ("other dataset", [k for k in var if k[0] != c[0]])):
            prior[label] = variance_prior(*map(np.array, zip(*[var[k] for k in use])))
        for k in SIZES:
            o = np.array([rng.permutation(len(m))[:2 * k] for _ in range(SPLITS)])
            for ratio in RATIOS:
                x = m[o] + np.repeat([0, math.log(ratio)], k)
                a, b = x[:, :k], x[:, k:]
                s2 = (a.var(axis=1, ddof=1) + b.var(axis=1, ddof=1)) / 2
                d = b.mean(axis=1) - a.mean(axis=1)
                p = {"Welch on means": stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue, "Student on means": stats.ttest_ind(a, b, axis=1).pvalue,
                     "weighted": weighted_p(x, v[o], k), "moderated, own dataset": moderated_p(d, s2, k, prior["own dataset"]),
                     "moderated, other dataset": moderated_p(d, s2, k, prior["other dataset"])}
                boot = rng.integers(k, size=(400, 2, k))
                bd = b[:, boot[:, 1]].mean(axis=2) - a[:, boot[:, 0]].mean(axis=2)
                lo, hi = np.quantile(bd, [.025, .975], axis=1)
                p["bootstrap of movies"] = np.where((lo > 0) | (hi < 0), 0.0, 1.0)
                rows += [{"data": c[0], "group": c[1], "k": k, "ratio": ratio, "method": n, "found": float((q < .05).mean())} for n, q in p.items()]
        print(c, {n: tuple(round(z, 3) for z in q) for n, q in prior.items()})
    d = pd.DataFrame(rows)
    print(d.groupby(["method", "k", "ratio"]).found.mean().unstack([1, 2]).round(3).to_string())
    print("largest false-difference rate over conditions\n", d[d.ratio == 1].groupby(["method", "k"]).found.max().unstack().round(3).to_string())
    print("by dataset, no difference\n", d[d.ratio == 1].groupby(["method", "data", "k"]).found.mean().unstack([1, 2]).round(3).to_string())


if __name__ == "__main__":
    main()
