"""E2 competitor intervals for log D: Wald and Bayesian, built on the same likelihood and noise information as the frozen profile interval.

All three use the frozen likelihood in ``src/uncertainty/global_profile.py`` (REML form, external-sigma penalty, same parameter bounds), so they
differ only in how the interval is made. See docs/e2_competitors/specification.md.

wald      estimate +- 1.96 SE. The SE comes from the observed information (numerical Hessian at the maximum) with kappa and sigma as nuisance
          parameters. A nuisance parameter at its bound is held fixed.
bayes     posterior of log D by numerical integration over (log kappa, log sigma). Priors: uniform in log D and log kappa over the bounds;
          log sigma normal around log sigma_ext (external) or uniform (free). The REML likelihood already integrates the drift or the OU offset.
          Equal-tailed and highest-density intervals.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

from src.uncertainty.global_profile import GlobalProfile

Z95 = 1.959963984540054
FINE = 0.005  # grid step of the interpolated log posterior
BOUND_TOL = 1e-2


def _result(category: str, psi: float, lower: float, upper: float, note: str = "") -> dict:
    s = {"identified": "crossed", "not_identified": "open_at_bound"}.get(category, "failed")
    return {"category": category, "log_d_hat": psi, "lower": lower, "upper": upper, "lower_status": s, "upper_status": s, "notes": note}


def joint_loglik(prof: GlobalProfile, psi: float, lk: float, ls: float, cache: dict) -> float:
    if prof.confined:
        if lk not in cache:
            cache[lk] = tuple(np.array([p]) for p in prof.sp.at_kappa(lk))
        parts = cache[lk]
    else:
        parts = prof.parts
    return float(prof._ll(parts, psi, np.array([[ls]]))[0, 0])


def wald_interval(prof: GlobalProfile, psi: float, log_kappa: float, log_sigma: float, h: float = 0.02) -> dict:
    """Wald interval at a given maximum (psi, log kappa, log sigma)."""
    lo, hi = float(prof.sp.psi_grid[0]), float(prof.sp.psi_grid[-1])
    x0, free, cache = [psi, log_kappa, log_sigma], [0], {}
    if min(psi - lo, hi - psi) < BOUND_TOL:
        return _result("not_identified", psi, lo, hi, "D estimate at a bound")
    if prof.confined and min(log_kappa - prof.lk[0], prof.lk[-1] - log_kappa) > BOUND_TOL + h:
        free.append(1)
    if min(log_sigma - prof.sig_lo, prof.sig_hi - log_sigma) > BOUND_TOL + h:
        free.append(2)

    def f(step: dict) -> float:
        x = [v + step.get(i, 0.0) for i, v in enumerate(x0)]
        return joint_loglik(prof, *x, cache)

    k, f0 = len(free), f({})
    info = np.empty((k, k))
    for a in range(k):
        i = free[a]
        info[a, a] = -(f({i: h}) - 2 * f0 + f({i: -h})) / h**2
        for b in range(a):
            j = free[b]
            info[a, b] = info[b, a] = -(f({i: h, j: h}) - f({i: h, j: -h}) - f({i: -h, j: h}) + f({i: -h, j: -h})) / (4 * h * h)
    if not np.isfinite(info).all() or np.linalg.eigvalsh(info)[0] <= 0:
        return _result("not_identified", psi, lo, hi, "information matrix not positive definite")
    se = math.sqrt(np.linalg.inv(info)[0, 0])
    if 2 * Z95 * se >= hi - lo:
        return _result("not_identified", psi, lo, hi, "wider than the D range")
    return _result("identified", psi, psi - Z95 * se, psi + Z95 * se)


def log_marginal(prof: GlobalProfile) -> np.ndarray:
    """Log posterior of log D (up to a constant) on the profile's log D grid; trapezoid rule over log kappa and log sigma."""
    t = prof.sp.table(prof.confined, prof.design, prof.blur)[prof.reml] + prof._penalty(prof.sp.sigma_grid)

    def lw(n: int) -> np.ndarray:
        w = np.ones(n)
        if n > 1:
            w[[0, -1]] = 0.5
        return np.log(w)

    return logsumexp(t + lw(t.shape[1])[None, :, None] + lw(t.shape[2])[None, None, :], axis=(1, 2))


def bayes_intervals(prof: GlobalProfile, level: float = 0.95) -> dict[str, dict]:
    if prof.known or prof.blur:
        raise NotImplementedError("E2 uses external or free sigma without blur")
    g = prof.sp.psi_grid
    x = np.linspace(g[0], g[-1], int(math.ceil((g[-1] - g[0]) / FINE)) + 1)
    lp = CubicSpline(g, log_marginal(prof))(x)
    p = np.exp(lp - lp.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]))])
    cdf /= cdf[-1]
    tail = 0.5 * (1 - level)
    lo, med, hi = (float(v) for v in np.interp([tail, 0.5, 1 - tail], cdf, x))
    order = np.argsort(-p, kind="stable")
    inside = order[: int(np.searchsorted(np.cumsum(p[order]) / p.sum(), level)) + 1]
    return {"bayes_et": _result("identified", med, lo, hi),
            "bayes_hpd": _result("identified", med, float(x[inside.min()]), float(x[inside.max()]))}
