"""Prototype warning for motion that none of the three models describes (design: docs/motion_warning/specification.md).

Each kept model is fitted by maximum likelihood; its residuals, whitened with the fitted covariance, should be independent N(0, 1).
Five statistics are compared with a table made from simulated tracks that obey the model. A track is flagged only if every kept model is rejected.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular

from examples.e1_score import choose
from src.physics.gaussian_models import (MechanisticFitConfig, brownian_covariance, fit_brownian, fit_confined, fit_directed, increments_from_track,
                                         ou_increment_moments)

DT = 0.05
FIT = {"brownian": fit_brownian, "directed": fit_directed, "confined": fit_confined}
STATS = ("bursts", "clustering", "drift_of_size", "direction_memory", "memory_change")


def residuals(inc, fit) -> np.ndarray:
    """Whitened increments, shape (2, m)."""
    p = fit.params
    y = np.array([inc.dx, inc.dy])
    if fit.model == "confined":
        cov, h = ou_increment_moments(inc, p["D"], p["kappa"], p["sigma"])
        y = y - np.outer(p["a"], h.ravel())
    else:
        cov = brownian_covariance(inc, p["D"], p["sigma"])
        if fit.model == "directed":
            y = y - np.outer(p["v"], inc.delta)
    return solve_triangular(np.linalg.cholesky(cov), y.T, lower=True).T


def statistics(z: np.ndarray) -> np.ndarray:
    """Large values speak against the model."""
    m = z.shape[1]
    q = (z ** 2).sum(axis=0)
    q = q / q.mean() - 1
    z = z / math.sqrt((z ** 2).mean())
    c = np.cumsum(q)
    ac = lambda a, k: float((a[..., k:] * a[..., :-k]).mean())  # noqa: E731
    h = m // 2
    return np.array([(q * q).mean(), sum(ac(q, k) for k in (1, 2, 3)), np.abs(c).max() / math.sqrt(m), sum(ac(z, k) ** 2 for k in range(1, 6)),
                     abs(ac(z[:, :h], 1) - ac(z[:, h:], 1))])


def tail(sorted_null: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Share of null values at least as large, per statistic; never 0."""
    n = len(sorted_null)
    return np.array([(1 + n - np.searchsorted(sorted_null[:, j], value[j], side="left")) / (n + 1) for j in range(len(value))])


def make_table(null_stats: np.ndarray) -> dict:
    """Null distribution of each statistic and of the smallest of the five tail shares."""
    s = np.sort(null_stats, axis=0)
    return {"stats": s, "min": np.sort([tail(s, v).min() for v in null_stats])}


def combined_p(table: dict, stats: np.ndarray) -> tuple[float, np.ndarray]:
    each = tail(table["stats"], stats)
    return float((1 + np.searchsorted(table["min"], each.min(), side="right")) / (len(table["min"]) + 1)), each


def check(xy: np.ndarray, tables: dict, cfg=None) -> dict:
    """p-value of the best kept model. tables[(model, n)] must exist for the number of points n."""
    cfg, n = cfg or MechanisticFitConfig(), xy.shape[1]
    f = np.arange(n)
    inc = increments_from_track(f, xy[0], xy[1], f * DT)
    fits = {k: fn(inc, cfg) for k, fn in FIT.items()}
    kept = choose({k: v.loglik for k, v in fits.items()}, inc.m)["union"]
    res = {k: combined_p(tables[k, n], statistics(residuals(inc, fits[k]))) for k in kept}
    if not res:
        return {"p": math.nan, "model": "", "reason": ""}
    best = max(res, key=lambda k: res[k][0])
    return {"p": res[best][0], "model": best, "reason": STATS[int(res[best][1].argmin())]}
