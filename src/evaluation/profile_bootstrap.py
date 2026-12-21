"""Phase 3.3: profile-likelihood and parametric-bootstrap intervals for log D.

The Milestone 2/3 likelihood code is reused unchanged: ``gaussian_loglik``,
``brownian_covariance``, ``ou_increment_moments`` and ``fit_*``.

Profile likelihood (psi = log D):
    l_p(psi) = max_lambda l(psi, lambda), where lambda is
      M1: log sigma;  M2: log sigma (v GLS-profiled exactly);  M3: log kappa, log sigma (a GLS-profiled).
    95% interval = {psi : 2 [l_hat - l_p(psi)] <= chi2_1(0.95) = 3.841459}.
    Each end is found by an outward geometric search followed by Brent's method. If the D
    bound is reached first, the end is reported as ``open_at_bound`` (very wide), which is
    distinct from ``failed`` (no finite profile value).

Parametric bootstrap:
    The increments of each axis are simulated from the fitted model on the track's own
    time/gap pattern, d* = mu(theta_hat) + chol(Sigma(theta_hat)) z, and each replicate is
    refitted with the existing fit_* functions. Every replicate is recorded (failures and
    boundary hits are never dropped). Primary interval: 2.5/97.5 percentiles of log D*
    over successful replicates. Secondary: the basic interval 2 psi_hat - percentiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import numpy as np
from scipy.optimize import brentq, minimize

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    TrackIncrements,
    brownian_covariance,
    fit_brownian,
    fit_confined,
    fit_directed,
    gaussian_loglik,
    ou_increment_moments,
)

CHI2_1_95 = 3.841458820694124
FITTERS = {"brownian": fit_brownian, "directed": fit_directed, "confined": fit_confined}
BOUND_TOL_LOG = 1e-3
MIN_BOOT_SUCCESS = 20
MAX_BOOT_FAIL_FRAC = 0.10


# ---------------------------------------------------------------------------
# Log-likelihood at an explicit point (existing formulas)
# ---------------------------------------------------------------------------

def loglik(inc: TrackIncrements, model: str, log_d: float, nuis: np.ndarray) -> float:
    """Profile-ready log-likelihood with linear mean parameters GLS-profiled, as in fit_*."""
    d = math.exp(log_d)
    data = (inc.dx, inc.dy)
    if model == "brownian":
        return gaussian_loglik(brownian_covariance(inc, d, math.exp(nuis[0])), data)[0]
    if model == "directed":
        return gaussian_loglik(brownian_covariance(inc, d, math.exp(nuis[0])), data, inc.delta.reshape(-1, 1))[0]
    if model == "confined":
        cov, h = ou_increment_moments(inc, d, math.exp(nuis[0]), math.exp(nuis[1]))
        return gaussian_loglik(cov, data, h)[0]
    raise ValueError(model)


def nuisance_of(model: str, params: dict[str, Any]) -> np.ndarray:
    if model in ("brownian", "directed"):
        return np.array([math.log(params["sigma"])])
    return np.array([math.log(params["kappa"]), math.log(params["sigma"])])


def nuisance_bounds(model: str, cfg: MechanisticFitConfig) -> list[tuple[float, float]]:
    s = tuple(math.log(b) for b in cfg.sigma_bounds)
    if model in ("brownian", "directed"):
        return [s]
    return [tuple(math.log(b) for b in cfg.kappa_bounds), s]


# ---------------------------------------------------------------------------
# Profile likelihood
# ---------------------------------------------------------------------------

@dataclass
class ProfileResult:
    status: str  # ok | failed
    lower: float = math.nan  # log D
    upper: float = math.nan
    lower_status: str = "failed"  # crossed | open_at_bound | failed
    upper_status: str = "failed"
    l_hat: float = math.nan
    l_at_fitted: float = math.nan
    fit_suboptimal: bool = False
    n_evals: int = 0
    nonmonotone: bool = False


class _Profiler:
    def __init__(self, inc, model, nuis0, cfg):
        self.inc, self.model, self.cfg = inc, model, cfg
        self.bounds = nuisance_bounds(model, cfg)
        lo = np.array([b[0] for b in self.bounds])
        hi = np.array([b[1] for b in self.bounds])
        self.nuis0 = np.clip(nuis0, lo, hi)
        self.warm = self.nuis0.copy()
        self.n = 0

    def __call__(self, psi: float) -> float:
        self.n += 1
        best_v, best_x = -math.inf, None
        def negll(th: np.ndarray) -> float:
            v = loglik(self.inc, self.model, psi, th)
            return -v if math.isfinite(v) else 1e300

        for x0 in (self.warm, self.nuis0):  # warm start along the path, plus a restart at the fitted nuisance
            r = minimize(negll, x0, method="L-BFGS-B", bounds=self.bounds, options={"maxiter": self.cfg.maxiter})
            if float(r.fun) < 1e299 and -float(r.fun) > best_v:
                best_v, best_x = -float(r.fun), r.x
        if best_x is not None:
            self.warm = best_x
        return best_v


def profile_interval(inc: TrackIncrements, model: str, params: dict[str, Any],
                     cfg: MechanisticFitConfig | None = None, level_chi2: float = CHI2_1_95,
                     step0: float = 0.05, growth: float = 1.5, max_steps: int = 60) -> ProfileResult:
    cfg = cfg or MechanisticFitConfig()
    psi_hat = math.log(params["D"])
    prof = _Profiler(inc, model, nuisance_of(model, params), cfg)
    res = ProfileResult(status="failed")
    res.l_at_fitted = loglik(inc, model, psi_hat, nuisance_of(model, params))
    l0 = prof(psi_hat)
    if not math.isfinite(l0) and not math.isfinite(res.l_at_fitted):
        res.n_evals = prof.n
        return res
    res.l_hat = max(l0, res.l_at_fitted)
    res.fit_suboptimal = bool(l0 > res.l_at_fitted + 1e-6)
    lb, ub = (math.log(b) for b in cfg.d_bounds)
    target = res.l_hat - level_chi2 / 2.0

    def search(direction: int) -> tuple[float, str]:
        prof.warm = prof.nuis0.copy()
        prev_psi, prev_l, step = psi_hat, res.l_hat, step0
        for _ in range(max_steps):
            psi = prev_psi + direction * step
            edge = lb if direction < 0 else ub
            if (direction < 0 and psi <= edge) or (direction > 0 and psi >= edge):
                psi = edge
            l = prof(psi)
            if not math.isfinite(l):
                return math.nan, "failed"
            if l > prev_l + 1e-6:
                res.nonmonotone = True
            if l <= target:
                try:
                    root = brentq(lambda p: prof(p) - target, min(prev_psi, psi), max(prev_psi, psi), xtol=1e-6)
                    return root, "crossed"
                except (ValueError, RuntimeError):
                    return psi, "failed"
            if psi == edge:
                return edge, "open_at_bound"
            prev_psi, prev_l, step = psi, l, step * growth
        return prev_psi, "failed"

    res.lower, res.lower_status = search(-1)
    res.upper, res.upper_status = search(+1)
    res.n_evals = prof.n
    res.status = "ok" if "failed" not in (res.lower_status, res.upper_status) else "failed"
    return res


# ---------------------------------------------------------------------------
# Parametric bootstrap
# ---------------------------------------------------------------------------

def model_moments(inc: TrackIncrements, model: str, params: dict[str, Any]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Increment covariance and per-axis mean of the fitted model (existing formulas)."""
    if model == "brownian":
        cov = brownian_covariance(inc, params["D"], params["sigma"])
        return cov, [np.zeros(inc.m), np.zeros(inc.m)]
    if model == "directed":
        cov = brownian_covariance(inc, params["D"], params["sigma"])
        return cov, [params["v"][0] * inc.delta, params["v"][1] * inc.delta]
    cov, h = ou_increment_moments(inc, params["D"], params["kappa"], params["sigma"])
    return cov, [params["a"][0] * h.ravel(), params["a"][1] * h.ravel()]


def simulate_increments(inc: TrackIncrements, model: str, params: dict[str, Any], rng: np.random.Generator) -> TrackIncrements:
    cov, mean = model_moments(inc, model, params)
    chol = np.linalg.cholesky(cov)
    dx = mean[0] + chol @ rng.standard_normal(inc.m)
    dy = mean[1] + chol @ rng.standard_normal(inc.m)
    return TrackIncrements(dx=dx, dy=dy, delta=inc.delta, gaps=inc.gaps, tau=inc.tau)


@dataclass
class BootstrapResult:
    status: str  # ok | unreliable_failures | not_computable | simulation_failed
    n_requested: int
    n_success: int = 0
    n_failed: int = 0
    n_D_at_lower_bound: int = 0
    n_D_at_upper_bound: int = 0
    n_sigma_at_lower_bound: int = 0
    n_not_converged: int = 0
    lower: float = math.nan
    upper: float = math.nan
    basic_lower: float = math.nan
    basic_upper: float = math.nan
    median_log_d: float = math.nan
    failure_messages: list[str] = field(default_factory=list)
    # Per-replicate record (length n_requested): outcome is ok | exception | invalid_fit | simulation_failed.
    replicate_outcome: list[str] = field(default_factory=list)
    replicate_log_sigma: list[float] = field(default_factory=list)
    replicate_converged: list[bool] = field(default_factory=list)


def parametric_bootstrap(inc: TrackIncrements, model: str, params: dict[str, Any], n_boot: int, seed: int,
                         cfg: MechanisticFitConfig | None = None,
                         fitter: Callable | None = None) -> tuple[BootstrapResult, np.ndarray]:
    """Returns the summary and the per-replicate log D* array (NaN marks a failed replicate)."""
    cfg = cfg or MechanisticFitConfig()
    fitter = fitter or FITTERS[model]
    out = BootstrapResult(status="not_computable", n_requested=n_boot)
    rng = np.random.default_rng(seed)
    logd = np.full(n_boot, np.nan)
    lb, ub = (math.log(b) for b in cfg.d_bounds)
    ls_lo = math.log(cfg.sigma_bounds[0])
    try:
        model_moments(inc, model, params)
        np.linalg.cholesky(model_moments(inc, model, params)[0])
    except (np.linalg.LinAlgError, ValueError) as exc:
        # No replicate can be simulated. Every requested replicate is recorded as failed, with no
        # estimate (log D* and log sigma* stay NaN), so the per-replicate lists stay aligned with
        # n_requested and n_success + n_failed == n_requested.
        out.status = "simulation_failed"
        out.failure_messages.append(repr(exc)[:120])
        out.n_failed = n_boot
        out.replicate_outcome = ["simulation_failed"] * n_boot
        out.replicate_log_sigma = [math.nan] * n_boot
        out.replicate_converged = [False] * n_boot
        return out, logd
    for b in range(n_boot):
        sim = simulate_increments(inc, model, params, rng)
        try:
            fit = fitter(sim, cfg)
        except Exception as exc:  # recorded, never dropped silently
            out.n_failed += 1
            out.replicate_outcome.append("exception")
            out.replicate_log_sigma.append(math.nan)
            out.replicate_converged.append(False)
            if len(out.failure_messages) < 5:
                out.failure_messages.append(repr(exc)[:120])
            continue
        d = fit.params.get("D", math.nan)
        sig = fit.params.get("sigma", math.nan)
        out.replicate_log_sigma.append(math.log(sig) if sig and sig > 0 and math.isfinite(sig) else math.nan)
        out.replicate_converged.append(bool(fit.converged))
        if not (math.isfinite(fit.loglik) and d > 0 and math.isfinite(d)):
            out.n_failed += 1
            out.replicate_outcome.append("invalid_fit")
            continue
        out.replicate_outcome.append("ok")
        logd[b] = math.log(d)
        out.n_success += 1
        out.n_not_converged += int(not fit.converged)
        out.n_D_at_lower_bound += int(logd[b] <= lb + BOUND_TOL_LOG)
        out.n_D_at_upper_bound += int(logd[b] >= ub - BOUND_TOL_LOG)
        out.n_sigma_at_lower_bound += int(math.log(fit.params["sigma"]) <= ls_lo + BOUND_TOL_LOG)
    ok = logd[np.isfinite(logd)]
    if len(ok) >= MIN_BOOT_SUCCESS:
        lo, hi = np.quantile(ok, [0.025, 0.975])
        psi = math.log(params["D"])
        out.lower, out.upper = float(lo), float(hi)
        out.basic_lower, out.basic_upper = float(2 * psi - hi), float(2 * psi - lo)
        out.median_log_d = float(np.median(ok))
        out.status = "unreliable_failures" if out.n_failed / n_boot > MAX_BOOT_FAIL_FRAC else "ok"
    return out, logd
