"""Exact Gaussian likelihoods for Brownian, directed and confined (OU) motion.

Each model is written for the *observed increments* ``d_k = y_{k+1} - y_k`` of a
2-D track with static i.i.d. Gaussian localization noise
``y_k = x_k + eps_k``, ``eps_k ~ N(0, sigma^2 I)``. Axes are independent and
share parameters (isotropy). Times may be non-uniform (missing frames).

Models (see docs/milestone2/02_method_specification.md, section 4):

* M1 Brownian:   Sigma = diag(2 D Delta_k) + sigma^2 B,   mean 0.
* M2 Directed:   Sigma as M1, mean v Delta_k (v profiled by GLS per axis).
* M3 OU:         Sigma = A (C + sigma^2 I) A^T with the exact OU covariance
                 C_jk = (D/kappa) e^{-kappa|tau_j-tau_k|} (1 - e^{-2 kappa min}),
                 mean a * h_k, h_k = e^{-kappa tau_{k+1}} - e^{-kappa tau_k}
                 (a = x0 - c profiled by GLS per axis).

B = A A^T is tridiagonal (2 on the diagonal, -1 off it). Units: positions in the
recorded coordinate unit (um for v1), times in seconds; D in um^2/s,
sigma in um, kappa in 1/s, v in um/s. No units are inferred.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

LOG_2PI = math.log(2.0 * math.pi)


class MechanisticInputError(ValueError):
    """Raised for tracks that cannot be analysed (too short, non-finite, unordered)."""


@dataclass(frozen=True)
class MechanisticFitConfig:
    """Explicit configuration for mechanistic likelihood fitting.

    ``noise_aware=False`` is the noise-unaware ablation: sigma is fixed at
    ``sigma_bounds[0]`` (effectively zero) in every model.
    """

    noise_aware: bool = True
    d_bounds: tuple[float, float] = (1e-6, 1e3)
    sigma_bounds: tuple[float, float] = (1e-5, 10.0)
    kappa_bounds: tuple[float, float] = (1e-3, 1e3)
    p_bounds: tuple[float, float] = (1e-4, 0.5)
    velocity_bound: float = 1e2
    maxiter: int = 400
    min_observations: int = 3

    def __post_init__(self) -> None:
        for name in ("d_bounds", "sigma_bounds", "kappa_bounds", "p_bounds"):
            lo, hi = getattr(self, name)
            if not (0.0 < lo < hi and math.isfinite(hi)):
                raise ValueError(f"{name} must satisfy 0 < low < high < inf, got {(lo, hi)}.")
        if self.p_bounds[1] > 0.5:
            raise ValueError("p_bounds upper limit must be <= 0.5 per frame.")
        if self.min_observations < 3:
            raise ValueError("min_observations must be >= 3.")
        if self.maxiter < 1:
            raise ValueError("maxiter must be >= 1.")


@dataclass(frozen=True)
class TrackIncrements:
    """Observed increments of one track (observable data only)."""

    dx: np.ndarray
    dy: np.ndarray
    delta: np.ndarray  # time between consecutive observations, s
    gaps: np.ndarray  # frame gaps (>= 1)
    tau: np.ndarray  # observation times relative to the first, s (length n)

    @property
    def m(self) -> int:
        return int(self.dx.size)

    @property
    def mean_frame_interval(self) -> float:
        """Mean time per frame, s (Delta-bar in the specification)."""
        return float(self.delta.sum() / self.gaps.sum())

    @property
    def duration(self) -> float:
        return float(self.tau[-1])


def increments_from_track(
    frames: Sequence[int] | np.ndarray,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    times: Sequence[float] | np.ndarray,
    *,
    min_observations: int = 3,
) -> TrackIncrements:
    """Validate one track and return its increments.

    Requires strictly increasing frames and times, finite values and at least
    ``min_observations`` observations. Times are required (never inferred).
    """
    f = np.asarray(frames, dtype=np.int64)
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    ts = np.asarray(times, dtype=np.float64)
    n = f.size
    if not (xs.size == ys.size == ts.size == n):
        raise MechanisticInputError("frames, x, y and times must have equal length.")
    if n < min_observations:
        raise MechanisticInputError(f"track has {n} observations; at least {min_observations} required.")
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(ts))):
        raise MechanisticInputError("track contains non-finite coordinates or times.")
    gaps = np.diff(f)
    delta = np.diff(ts)
    if np.any(gaps < 1) or np.any(delta <= 0.0):
        raise MechanisticInputError("frames and times must be strictly increasing.")
    return TrackIncrements(
        dx=np.diff(xs), dy=np.diff(ys), delta=delta, gaps=gaps, tau=ts - ts[0]
    )


@dataclass(frozen=True)
class ModelFit:
    """Maximum-likelihood fit of one model to one track."""

    model: str
    loglik: float
    n_params: int
    params: dict[str, Any] = field(default_factory=dict)
    converged: bool = True
    message: str = ""

    def bic(self, n_scalar_observations: int) -> float:
        return -2.0 * self.loglik + self.n_params * math.log(n_scalar_observations)


# ---------------------------------------------------------------------------
# Gaussian log-likelihood with GLS-profiled linear mean parameters
# ---------------------------------------------------------------------------


def gaussian_loglik(
    cov: np.ndarray,
    data: Sequence[np.ndarray],
    design: np.ndarray | None = None,
) -> tuple[float, list[np.ndarray]]:
    """Log-likelihood of independent axes sharing ``cov``; GLS-profiles ``design``.

    Returns ``(-inf, [])`` if ``cov`` is not positive definite.
    """
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        return -math.inf, []
    diag = np.diag(chol)
    if np.any(diag <= 0.0) or not np.all(np.isfinite(diag)):
        return -math.inf, []
    logdet = 2.0 * float(np.sum(np.log(diag)))
    m = cov.shape[0]
    total = 0.0
    betas: list[np.ndarray] = []
    whitened_design = None
    if design is not None:
        whitened_design = solve_triangular(chol, design, lower=True)
    for vec in data:
        z = solve_triangular(chol, vec, lower=True)
        if whitened_design is not None:
            beta, *_ = np.linalg.lstsq(whitened_design, z, rcond=None)
            z = z - whitened_design @ beta
            betas.append(beta)
        total += -0.5 * (m * LOG_2PI + logdet + float(z @ z))
    return total, betas


def noise_matrix(m: int) -> np.ndarray:
    """B = A A^T: covariance of differenced i.i.d. unit-variance noise."""
    b = 2.0 * np.eye(m)
    if m > 1:
        idx = np.arange(m - 1)
        b[idx, idx + 1] = -1.0
        b[idx + 1, idx] = -1.0
    return b


def brownian_covariance(inc: TrackIncrements, d: float, sigma: float) -> np.ndarray:
    return np.diag(2.0 * d * inc.delta) + sigma * sigma * noise_matrix(inc.m)


def ou_position_covariance(tau: np.ndarray, d: float, kappa: float) -> np.ndarray:
    """Exact OU position covariance conditional on the initial position."""
    tj, tk = np.meshgrid(tau, tau, indexing="ij")
    return (d / kappa) * np.exp(-kappa * np.abs(tj - tk)) * (-np.expm1(-2.0 * kappa * np.minimum(tj, tk)))


def ou_increment_moments(inc: TrackIncrements, d: float, kappa: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Increment covariance A(C + sigma^2 I)A^T and mean design h for M3."""
    c = ou_position_covariance(inc.tau, d, kappa)
    cov = np.diff(np.diff(c, axis=0), axis=1) + sigma * sigma * noise_matrix(inc.m)
    h = np.diff(np.exp(-kappa * inc.tau))
    return cov, h.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _moment_starts(inc: TrackIncrements, cfg: MechanisticFitConfig) -> tuple[float, float]:
    dbar = inc.mean_frame_interval
    msd1 = float(np.mean((inc.dx**2 + inc.dy**2) / inc.gaps))
    d0 = min(max(msd1 / (4.0 * dbar), cfg.d_bounds[0] * 10), cfg.d_bounds[1] / 10)
    if inc.m >= 2:
        lag1 = float(np.mean(np.concatenate([inc.dx[:-1] * inc.dx[1:], inc.dy[:-1] * inc.dy[1:]])))
    else:
        lag1 = 0.0
    s2 = max(-lag1, 1e-2 * d0 * dbar)
    sigma0 = min(max(math.sqrt(s2), cfg.sigma_bounds[0] * 10), cfg.sigma_bounds[1] / 10)
    return d0, sigma0


def _maximize(
    negll: Callable[[np.ndarray], float],
    starts: Sequence[Sequence[float]],
    bounds: Sequence[tuple[float, float]],
    cfg: MechanisticFitConfig,
) -> tuple[np.ndarray, float, bool, str]:
    best_x, best_val, best_ok, best_msg = None, math.inf, False, "no start succeeded"
    for start in starts:
        x0 = np.clip(np.asarray(start, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
        res = minimize(negll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": cfg.maxiter})
        val = float(res.fun)
        if math.isfinite(val) and val < best_val:
            best_x, best_val, best_ok, best_msg = res.x, val, bool(res.success), str(res.message)
    if best_x is None:
        return np.asarray(starts[0], dtype=np.float64), math.inf, False, best_msg
    return best_x, best_val, best_ok, best_msg


def _safe(fn: Callable[[np.ndarray], float]) -> Callable[[np.ndarray], float]:
    def wrapped(theta: np.ndarray) -> float:
        val = fn(theta)
        return val if math.isfinite(val) else 1e300
    return wrapped


def fit_brownian(inc: TrackIncrements, cfg: MechanisticFitConfig) -> ModelFit:
    d0, s0 = _moment_starts(inc, cfg)
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    lb_s, ub_s = (math.log(b) for b in cfg.sigma_bounds)
    data = (inc.dx, inc.dy)
    if cfg.noise_aware:
        def negll(th: np.ndarray) -> float:
            ll, _ = gaussian_loglik(brownian_covariance(inc, math.exp(th[0]), math.exp(th[1])), data)
            return -ll
        starts = [(math.log(d0), math.log(s0)), (math.log(d0 * 0.5), math.log(max(s0 * 3, 1e-4)))]
        th, val, ok, msg = _maximize(_safe(negll), starts, [(lb_d, ub_d), (lb_s, ub_s)], cfg)
        d, s = math.exp(th[0]), math.exp(th[1])
        k = 2
    else:
        s = cfg.sigma_bounds[0]
        def negll(th: np.ndarray) -> float:
            ll, _ = gaussian_loglik(brownian_covariance(inc, math.exp(th[0]), s), data)
            return -ll
        th, val, ok, msg = _maximize(_safe(negll), [(math.log(d0),)], [(lb_d, ub_d)], cfg)
        d = math.exp(th[0])
        k = 1
    return ModelFit("brownian", -val, k, {"D": d, "sigma": s}, ok, msg)


def fit_directed(inc: TrackIncrements, cfg: MechanisticFitConfig) -> ModelFit:
    d0, s0 = _moment_starts(inc, cfg)
    design = inc.delta.reshape(-1, 1)
    data = (inc.dx, inc.dy)
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    lb_s, ub_s = (math.log(b) for b in cfg.sigma_bounds)

    def ll_at(d: float, s: float) -> tuple[float, list[np.ndarray]]:
        return gaussian_loglik(brownian_covariance(inc, d, s), data, design)

    if cfg.noise_aware:
        negll = lambda th: -ll_at(math.exp(th[0]), math.exp(th[1]))[0]  # noqa: E731
        starts = [(math.log(d0), math.log(s0)), (math.log(d0 * 0.25), math.log(s0))]
        th, val, ok, msg = _maximize(_safe(negll), starts, [(lb_d, ub_d), (lb_s, ub_s)], cfg)
        d, s = math.exp(th[0]), math.exp(th[1])
        k = 4
    else:
        s = cfg.sigma_bounds[0]
        negll = lambda th: -ll_at(math.exp(th[0]), s)[0]  # noqa: E731
        th, val, ok, msg = _maximize(
            _safe(negll), [(math.log(d0),), (math.log(d0 * 0.25),)], [(lb_d, ub_d)], cfg
        )
        d = math.exp(th[0])
        k = 3
    _, betas = ll_at(d, s)
    v = (float(betas[0][0]), float(betas[1][0])) if betas else (math.nan, math.nan)
    return ModelFit("directed", -val, k, {"D": d, "sigma": s, "v": v}, ok, msg)


def fit_confined(inc: TrackIncrements, cfg: MechanisticFitConfig) -> ModelFit:
    d0, s0 = _moment_starts(inc, cfg)
    data = (inc.dx, inc.dy)
    big_t = max(inc.duration, 1e-12)
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    lb_s, ub_s = (math.log(b) for b in cfg.sigma_bounds)
    lb_k, ub_k = (math.log(b) for b in cfg.kappa_bounds)
    kappa_starts = [min(max(c / big_t, cfg.kappa_bounds[0] * 2), cfg.kappa_bounds[1] / 2) for c in (0.3, 3.0, 30.0)]

    def ll_at(d: float, kappa: float, s: float) -> tuple[float, list[np.ndarray]]:
        cov, h = ou_increment_moments(inc, d, kappa, s)
        return gaussian_loglik(cov, data, h)

    if cfg.noise_aware:
        negll = lambda th: -ll_at(math.exp(th[0]), math.exp(th[1]), math.exp(th[2]))[0]  # noqa: E731
        starts = [(math.log(d0), math.log(k0), math.log(s0)) for k0 in kappa_starts]
        bounds = [(lb_d, ub_d), (lb_k, ub_k), (lb_s, ub_s)]
        th, val, ok, msg = _maximize(_safe(negll), starts, bounds, cfg)
        d, kappa, s = math.exp(th[0]), math.exp(th[1]), math.exp(th[2])
        k = 5
    else:
        s = cfg.sigma_bounds[0]
        negll = lambda th: -ll_at(math.exp(th[0]), math.exp(th[1]), s)[0]  # noqa: E731
        starts = [(math.log(d0), math.log(k0)) for k0 in kappa_starts]
        th, val, ok, msg = _maximize(_safe(negll), starts, [(lb_d, ub_d), (lb_k, ub_k)], cfg)
        d, kappa = math.exp(th[0]), math.exp(th[1])
        k = 4
    _, betas = ll_at(d, kappa, s)
    a = (float(betas[0][0]), float(betas[1][0])) if betas else (math.nan, math.nan)
    return ModelFit("confined", -val, k, {"D": d, "kappa": kappa, "sigma": s, "a": a}, ok, msg)
