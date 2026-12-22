"""Identifiability-aware profile intervals for log D (Milestone 10/11; see
docs/milestone10_contribution/method_specification.md).

SUPERSEDED SEARCH: ``fit`` and ``profile_identifiable`` optimise locally and can end an interval too early
(docs/milestone10_contribution/profiler_defect.md). Use ``src.uncertainty.global_profile.profile_global``. They are
kept to reproduce the v1 outputs. ``IntervalSpec`` and ``TrackLikelihood`` are still current.

Components, each switchable for ablation:
  * REML for linear mean parameters (drift; experimental for the OU offset),
  * sigma information: "free", "known" or "external" (log-normal penalty around sigma_ext),
  * motion blur (Brownian and directed only): noise term c = sigma^2 - 2 D R dt,
  * path-consistent cached profiler (same algorithm as ``profile_interval_robust``),
  * output categories: identified / bounded_one_side / not_identified / not_computable.

With reml=False, sigma_mode="free", blur_r=0 this reproduces ``profile_interval_robust`` (tested).
The method uses only observable increments plus acquisition constants (frame interval, R, sigma_ext);
ground truth is never an input.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, minimize

from src.evaluation.profile_bootstrap import CHI2_1_95
from src.physics.gaussian_models import (LOG_2PI, MechanisticFitConfig, TrackIncrements, brownian_covariance,
                                         noise_matrix, ou_increment_moments)

MULTIMODAL_TOL = 1e-3
CATEGORIES = ("identified", "bounded_one_side", "not_identified", "not_computable")


def gaussian_loglik_reml(cov: np.ndarray, data, design: np.ndarray | None, reml: bool) -> float:
    """Sum over independent axes of the Gaussian log-likelihood with GLS-profiled linear mean.

    reml=True uses the restricted likelihood (Harville form)
        l_R = l_ML(beta_hat) - 1/2 log|H' S^-1 H| + 1/2 log|H' H| + p/2 log(2 pi)   per axis.
    """
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return -math.inf
    diag = np.diag(chol)
    if np.any(diag <= 0.0) or not np.all(np.isfinite(diag)):
        return -math.inf
    logdet = 2.0 * float(np.sum(np.log(diag)))
    m = cov.shape[0]
    wd = solve_triangular(chol, design, lower=True) if design is not None else None
    corr = 0.0
    if reml and design is not None:
        p = design.shape[1]
        s1 = np.linalg.slogdet(wd.T @ wd)
        s0 = np.linalg.slogdet(design.T @ design)
        if s1[0] <= 0 or s0[0] <= 0:
            return -math.inf
        corr = -0.5 * s1[1] + 0.5 * s0[1] + 0.5 * p * LOG_2PI
    total = 0.0
    for vec in data:
        z = solve_triangular(chol, vec, lower=True)
        if wd is not None:
            beta, *_ = np.linalg.lstsq(wd, z, rcond=None)
            z = z - wd @ beta
        total += -0.5 * (m * LOG_2PI + logdet + float(z @ z)) + corr
    return total


@dataclass(frozen=True)
class IntervalSpec:
    model: str  # brownian | directed | confined
    reml: bool = True
    sigma_mode: str = "free"  # free | known | external
    sigma_ext: float | None = None
    sigma_ext_log_sd: float = 0.2
    blur_r: float = 0.0
    frame_interval: float | None = None
    cfg: MechanisticFitConfig = field(default_factory=MechanisticFitConfig)

    def __post_init__(self) -> None:
        if self.model not in ("brownian", "directed", "confined"):
            raise ValueError(self.model)
        if self.sigma_mode not in ("free", "known", "external"):
            raise ValueError(self.sigma_mode)
        if self.sigma_mode != "free" and not (self.sigma_ext and self.sigma_ext > 0):
            raise ValueError("sigma_ext > 0 required for sigma_mode known/external")
        if not 0.0 <= self.blur_r <= 0.25:
            raise ValueError("blur_r must lie in [0, 1/4]")
        if self.blur_r > 0 and self.model == "confined":
            raise NotImplementedError("motion blur is not supported for the confined (OU) model in v1")
        if self.blur_r > 0 and not (self.frame_interval and self.frame_interval > 0):
            raise ValueError("frame_interval required when blur_r > 0")


class TrackLikelihood:
    """l(psi, nuisance) for one track; nuisance = [log kappa]? + [log sigma]? depending on spec."""

    def __init__(self, inc: TrackIncrements, spec: IntervalSpec):
        self.inc, self.spec = inc, spec
        cfg = spec.cfg
        b = []
        if spec.model == "confined":
            b.append(tuple(math.log(v) for v in cfg.kappa_bounds))
        if spec.sigma_mode != "known":
            b.append(tuple(math.log(v) for v in cfg.sigma_bounds))
        self.bounds = b
        self.data = (inc.dx, inc.dy)

    def _sigma(self, nuis: np.ndarray) -> float:
        return self.spec.sigma_ext if self.spec.sigma_mode == "known" else math.exp(nuis[-1])

    def __call__(self, psi: float, nuis: np.ndarray) -> float:
        s, inc, spec = self._sigma(nuis), self.inc, self.spec
        d = math.exp(psi)
        if spec.model in ("brownian", "directed"):
            if spec.blur_r > 0:
                c = s * s - 2.0 * d * spec.blur_r * spec.frame_interval
                cov = np.diag(2.0 * d * inc.delta) + c * noise_matrix(inc.m)
            else:
                cov = brownian_covariance(inc, d, s)
            design = inc.delta.reshape(-1, 1) if spec.model == "directed" else None
        else:
            cov, design = ou_increment_moments(inc, d, math.exp(nuis[0]), s)
        val = gaussian_loglik_reml(cov, self.data, design, spec.reml and design is not None)
        if spec.sigma_mode == "external" and math.isfinite(val):
            val += -0.5 * ((math.log(s) - math.log(spec.sigma_ext)) / spec.sigma_ext_log_sd) ** 2
        return val

    def nuisance_starts(self, d0: float) -> list[np.ndarray]:
        dbar = self.inc.mean_frame_interval
        if self.spec.sigma_mode == "known":
            sig: list[float | None] = [None]
        elif self.spec.sigma_mode == "external":
            sig = [self.spec.sigma_ext]
        else:
            sig = [0.03 * math.sqrt(d0 * dbar), 0.5 * math.sqrt(d0 * dbar)]
        T = max(self.inc.duration, 1e-12)
        kap = [0.3 / T, 3.0 / T, 30.0 / T] if self.spec.model == "confined" else [None]
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        out = []
        for k in kap:
            for s0 in sig:
                v = ([math.log(k)] if k is not None else []) + ([math.log(s0)] if s0 is not None else [])
                out.append(np.clip(np.array(v, dtype=float), lo, hi) if v else np.array([]))
        return out


def _optimise(f, x0: np.ndarray, bounds, maxiter: int) -> tuple[float, np.ndarray]:
    if len(bounds) == 0:
        return f(np.array([])), np.array([])
    r = minimize(lambda th: -f(th) if math.isfinite(f(th)) else 1e300, x0, method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": maxiter})
    return (-float(r.fun) if float(r.fun) < 1e299 else -math.inf), np.array(r.x, dtype=float)


def fit(inc: TrackIncrements, spec: IntervalSpec) -> tuple[float, float, np.ndarray]:
    """Joint maximiser over (psi, nuisance). Returns (psi_hat, l_hat, nuis_hat)."""
    tl = TrackLikelihood(inc, spec)
    cfg = spec.cfg
    msd1 = float(np.mean((inc.dx**2 + inc.dy**2) / inc.gaps))
    d0 = min(max(msd1 / (4.0 * inc.mean_frame_interval), cfg.d_bounds[0] * 10), cfg.d_bounds[1] / 10)
    lb, ub = (math.log(v) for v in cfg.d_bounds)
    bounds = [(lb, ub), *tl.bounds]
    best = (-math.inf, None)
    for d_start in (d0, d0 * 0.1, d0 * 10):
        for n0 in tl.nuisance_starts(d_start):
            x0 = np.concatenate([[min(max(math.log(d_start), lb), ub)], n0])
            r = minimize(lambda th: (lambda v: -v if math.isfinite(v) else 1e300)(tl(th[0], th[1:])), x0,
                         method="L-BFGS-B", bounds=bounds, options={"maxiter": cfg.maxiter})
            if -float(r.fun) > best[0]:
                best = (-float(r.fun), np.array(r.x, dtype=float))
    if best[1] is None:
        return math.nan, -math.inf, np.array([])
    return float(best[1][0]), best[0], best[1][1:]


class _Profiler:
    def __init__(self, tl: TrackLikelihood, nuis0: np.ndarray, maxiter: int):
        self.tl, self.maxiter = tl, maxiter
        self.nuis0 = nuis0
        self._psis: list[float] = []
        self._store: dict[float, tuple[float, np.ndarray]] = {}
        self.n_evals = self.n_multimodal = 0

    def __call__(self, psi: float) -> float:
        psi = float(psi)
        if psi in self._store:
            return self._store[psi][0]
        self.n_evals += 1
        i = bisect_left(self._psis, psi)
        starts = [self.nuis0] + [self._store[self._psis[j]][1] for j in (i - 1, i) if 0 <= j < len(self._psis)]
        found = [_optimise(lambda th: self.tl(psi, th), x0, self.tl.bounds, self.maxiter) for x0 in starts]
        found = [f for f in found if math.isfinite(f[0])]
        if not found:
            return -math.inf
        vals = [v for v, _ in found]
        if max(vals) - min(vals) > MULTIMODAL_TOL:
            self.n_multimodal += 1
        best = max(found, key=lambda t: t[0])
        self._store[psi] = best
        self._psis.insert(i, psi)
        return best[0]


@dataclass
class IdentifiableInterval:
    category: str
    log_d_hat: float = math.nan
    lower: float = math.nan
    upper: float = math.nan
    lower_status: str = "failed"
    upper_status: str = "failed"
    l_hat: float = math.nan
    n_evals: int = 0
    n_multimodal: int = 0
    notes: list[str] = field(default_factory=list)
    lower_crossing: float = math.nan  # where the likelihood crosses the cutoff, before any kappa-bound rule
    upper_crossing: float = math.nan
    log_kappa_hat: float = math.nan
    log_sigma_hat: float = math.nan

    def as_dict(self) -> dict[str, Any]:
        return {k: (";".join(v) if isinstance(v, list) else v) for k, v in self.__dict__.items()}


def categorise(lower_status: str, upper_status: str) -> str:
    if "failed" in (lower_status, upper_status):
        return "not_computable"
    opens = (lower_status == "open_at_bound") + (upper_status == "open_at_bound")
    return ("identified", "bounded_one_side", "not_identified")[opens]


def profile_identifiable(inc: TrackIncrements, spec: IntervalSpec, psi_hat: float | None = None,
                         nuis_hat: np.ndarray | None = None, level_chi2: float = CHI2_1_95, step0: float = 0.05,
                         growth: float = 1.5, max_steps: int = 60, xtol: float = 1e-6) -> IdentifiableInterval:
    """Profile interval for log D with the same outward search and cutoff as ``profile_interval_robust``."""
    tl = TrackLikelihood(inc, spec)
    if psi_hat is None:
        psi_hat, _, nuis_hat = fit(inc, spec)
    out = IdentifiableInterval(category="not_computable", log_d_hat=psi_hat)
    if not math.isfinite(psi_hat):
        out.notes.append("fit failed")
        return out
    prof = _Profiler(tl, np.asarray(nuis_hat, dtype=float), spec.cfg.maxiter)
    l_fit = tl(psi_hat, np.asarray(nuis_hat, dtype=float))
    l0 = prof(psi_hat)
    out.l_hat = max(l0, l_fit)
    if not math.isfinite(out.l_hat):
        out.notes.append("non-finite likelihood at the estimate")
        return out
    lb, ub = (math.log(v) for v in spec.cfg.d_bounds)
    target = out.l_hat - level_chi2 / 2.0

    def search(direction: int) -> tuple[float, str]:
        prev, step = psi_hat, step0
        edge = lb if direction < 0 else ub
        for _ in range(max_steps):
            psi = prev + direction * step
            if (direction < 0 and psi <= edge) or (direction > 0 and psi >= edge):
                psi = edge
            lv = prof(psi)
            if not math.isfinite(lv):
                out.notes.append(f"non-finite profile at {psi:.4g}")
                return math.nan, "failed"
            if lv <= target:
                a, b = min(prev, psi), max(prev, psi)
                fa, fb = prof(a) - target, prof(b) - target
                if not (fa > 0 >= fb or fb > 0 >= fa):
                    out.notes.append(f"no sign change on [{a:.4g}, {b:.4g}]")
                    return psi, "failed"
                try:
                    return brentq(lambda p: prof(p) - target, a, b, xtol=xtol), "crossed"
                except (ValueError, RuntimeError) as exc:
                    out.notes.append(f"brentq {exc!r}"[:120])
                    return psi, "failed"
            if psi == edge:
                return edge, "open_at_bound"
            prev, step = psi, step * growth
        out.notes.append("max_steps")
        return prev, "failed"

    out.lower, out.lower_status = search(-1)
    out.upper, out.upper_status = search(+1)
    out.n_evals, out.n_multimodal = prof.n_evals, prof.n_multimodal
    out.category = categorise(out.lower_status, out.upper_status)
    return out
