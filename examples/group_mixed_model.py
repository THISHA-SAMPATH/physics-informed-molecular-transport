"""Mixed model against movie means: the confirmation splits again, and simulated groups (docs/group_comparison/mixed_model_plan.md; exploratory).

    python examples/group_mixed_model.py splits       # writes tables/mixed_model_rates.csv
    python examples/group_mixed_model.py simulate     # writes tables/simulation_rates.csv
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

T = Path(__file__).resolve().parents[1] / "docs/group_comparison/tables"
SEED, SEED_SIM = 99990013, 20261225
GRID = np.linspace(math.log(1e-7), math.log(1e3), 60)
TESTS = ("tracks Welch", "means Student", "means Welch", "mixed z", "mixed Satterthwaite")


def terms(l, n, y, k):
    """At ln(su2 / se2) = l: weighted residual sum, log determinants, 1/W1 + 1/W2 and the difference of the group means."""
    lam = np.exp(l)[:, None]
    w = n / (1 + n * lam)
    q, logs, inv, b = 0, np.log1p(n * lam).sum(1), 0, []
    for s in (slice(0, k), slice(k, None)):
        W = w[:, s].sum(1)
        m = (w[:, s] * y[:, s]).sum(1) / W
        q = q + (w[:, s] * (y[:, s] - m[:, None]) ** 2).sum(1)
        logs, inv = logs + np.log(W), inv + 1 / W
        b.append(m)
    return q, logs, inv, b[1] - b[0]


def mixed(n, y, v, k):
    """REML fit of a random movie effect; the first k columns are group 1. n tracks, mean y and variance v per movie, one experiment per row."""
    n = n.astype(float)
    N, ssw = n.sum(1), ((n - 1) * v).sum(1)

    def dev(l):
        q, logs, _, _ = terms(l, n, y, k)
        return (N - 2) * np.log(ssw + q) + logs

    full = np.array([dev(np.full(len(n), g)) for g in GRID])
    i = full.argmin(0)
    lo, hi = GRID[np.maximum(i - 1, 0)], GRID[np.minimum(i + 1, len(GRID) - 1)]
    r = (math.sqrt(5) - 1) / 2
    for _ in range(36):
        a, b = hi - r * (hi - lo), lo + r * (hi - lo)
        left = dev(a) < dev(b)
        lo, hi = np.where(left, lo, a), np.where(left, b, hi)
    l = (lo + hi) / 2
    zero = dev(np.full(len(n), -np.inf)) <= dev(l) + 1e-9
    l = np.where(zero, -np.inf, l)
    q, _, inv, d = terms(l, n, y, k)
    s2 = (ssw + q) / (N - 2)
    var = s2 * inv
    # Satterthwaite: covariance of (l, ln se2) from the Hessian of the REML deviance
    h, p = 1e-2, np.where(zero, 0., l)
    f = [terms(p + e, n, y, k) for e in (-h, 0, h)]
    g = [a[0] / s2 + a[1] for a in f]
    Hll, Hls, Hss = (g[0] - 2 * g[1] + g[2]) / h ** 2, -(f[2][0] - f[0][0]) / (2 * h) / s2, N - 2
    gl, gs = s2 * (f[2][2] - f[0][2]) / (2 * h), var
    with np.errstate(divide="ignore", invalid="ignore"):
        df = var ** 2 * (Hll * Hss - Hls ** 2) / (gl ** 2 * Hss - 2 * gl * gs * Hls + gs ** 2 * Hll)
    df = np.where(zero, N - 2, df)
    t = np.abs(d) / np.sqrt(var)
    return {"d": d, "se": np.sqrt(var), "ratio": np.exp(l), "zero": zero, "df": df, "z": 2 * stats.norm.sf(t), "t": 2 * stats.t.sf(t, df)}


def all_tests(n, y, v, k) -> dict:
    n = n.astype(float)
    def pooled(s):
        N = n[:, s].sum(1)
        M = (n[:, s] * y[:, s]).sum(1) / N
        return M, np.sqrt((((n[:, s] - 1) * v[:, s]).sum(1) + (n[:, s] * (y[:, s] - M[:, None]) ** 2).sum(1)) / (N - 1)), N
    a, b = slice(0, k), slice(k, None)
    f = mixed(n, y, v, k)
    p = {"tracks Welch": stats.ttest_ind_from_stats(*pooled(a), *pooled(b), equal_var=False).pvalue, "means Student": stats.ttest_ind(y[:, a], y[:, b], axis=1).pvalue,
         "means Welch": stats.ttest_ind(y[:, a], y[:, b], axis=1, equal_var=False).pvalue, "mixed z": f["z"], "mixed Satterthwaite": f["t"]}
    assert all(np.isfinite(q).all() for q in p.values())
    return {t: float((q < .05).mean()) for t, q in p.items()} | {"zero": float(f["zero"].mean())}


def condition(job) -> list[dict]:
    data, c, g, n, y, v = job
    rows = []
    for k in (3, 4, 5):
        for ratio in (1., 1.25, 1.5, 2.):
            if len(n) >= 2 * k:
                rng = np.random.default_rng([SEED, c, k, int(100 * ratio)])
                o = np.array([rng.permutation(len(n))[:2 * k] for _ in range(2000)])
                r = all_tests(n[o], y[o] + np.repeat([0, math.log(ratio)], k), v[o], k)
                rows.append({"data": data, "group": g, "k": k, "ratio": ratio, **r})
    return rows


def splits() -> None:
    jobs, saved = [], []
    for data, f in (("A", "proteins"), ("B", "other_laboratories")):
        m = pd.read_csv(T / f"{f}_movies.csv")
        saved.append(pd.read_csv(T / f"{f}_rates.csv").assign(data=data))
        size = m.groupby("group").size()
        for c, g in enumerate(size[size >= 6].index):
            q = m[m.group == g]
            jobs.append((data, c, g, q.tracks.to_numpy(), q["mean"].to_numpy(), (q.sampling_var * q.tracks).to_numpy()))
    with ProcessPoolExecutor(3) as ex:
        t = pd.DataFrame([r for rows in ex.map(condition, jobs) for r in rows])
    s = pd.concat(saved).pivot(index=["data", "group", "k", "ratio"], columns="test", values="rate")
    j = t.set_index(["data", "group", "k", "ratio"])
    for test in ("tracks Welch", "means Student", "means Welch"):
        print(f"largest difference from the confirmation run, {test}:", (j[test] - s[test]).abs().max())
    t.to_csv(T / "mixed_model_rates.csv", index=False, lineterminator="\n")
    big = t[t.k == t.groupby(["data", "group"]).k.transform("max")]
    for data, q in big[big.ratio == 1].groupby("data"):
        for test in (*TESTS, "zero"):
            x = q[test].to_numpy()
            b = x[np.random.default_rng(SEED).integers(len(x), size=(10000, len(x)))].mean(1)
            print(data, len(x), f"{test:20s} mean {100 * x.mean():5.1f}  limits {100 * np.quantile(b, .025):5.1f} {100 * np.quantile(b, .975):5.1f}  worst {100 * x.max():5.1f} {q.group.iloc[x.argmax()]}")
    print((100 * t.groupby(["data", "k", "ratio"])[[*TESTS, "zero"]].mean()).round(1).to_string())


def simulate_one(job) -> dict:
    i, k, n, rho, cv = job
    rng, S = np.random.default_rng([SEED_SIM, i]), 5000
    size = np.full((S, 2 * k), n)
    if cv:
        s2 = math.log1p(cv ** 2)
        size = np.maximum(2, np.rint(rng.lognormal(math.log(n) - s2 / 2, math.sqrt(s2), (S, 2 * k)))).astype(int)
    y = rng.normal(0, np.sqrt(rho + (1 - rho) / size))
    v = (1 - rho) * rng.chisquare(size - 1) / (size - 1)
    d = 1 + (n * (1 + cv ** 2) - 1) * rho
    return {"k": k, "tracks": n, "rho": rho, "cv": cv, "design_effect": d, "expected": 2 * stats.norm.sf(1.959964 / math.sqrt(d)), "real_cv": float((size.std(1, ddof=1) / size.mean(1)).mean()), **all_tests(size, y, v, k)}


def simulate() -> None:
    jobs = [(k, n, rho, cv) for k in (3, 5, 10, 20) for n in (10, 50, 100, 500, 1000) for rho in (0, .01, .05, .1, .2, .4) for cv in (0, 1)]
    with ProcessPoolExecutor(3) as ex:
        t = pd.DataFrame(ex.map(simulate_one, [(i, *j) for i, j in enumerate(jobs)], chunksize=4))
    t.to_csv(T / "simulation_rates.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    {"splits": splits, "simulate": simulate}[sys.argv[1]]()
