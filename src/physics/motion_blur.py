"""Motion-blur-aware Brownian increment model (Berglund, Phys. Rev. E 82, 011917 (2010), Eqs. 6-10).

Observation model: the measured position in frame k is the shutter-weighted average of the true
position over that frame, plus i.i.d. Gaussian localisation noise of variance sigma^2. The blur coefficient is

    R = (1/dt) * integral_0^dt S(t) [1 - S(t)] dt,   S(t) = cumulative illumination fraction within the frame,

with 0 <= R <= 1/4. R = 1/6 for uniform illumination over the whole frame interval (Berglund 2010).
For one rectangular excitation pulse of length tau <= dt, S rises linearly over the pulse, so

    R = tau / (6 dt),   independent of where the pulse sits in the frame (derived here).

Increment covariance for regular frames (Berglund Eq. 8, per axis):
    Var(D_k) = 2 D dt - 2 (2 D R dt - sigma^2),  Cov(D_k, D_k+1) = 2 D R dt - sigma^2,  zero beyond lag 1.

Generalisation to gapped tracks (derived here, assuming every frame has the same illumination profile):
the blurred position covariance is 2D [min(tbar_i, tbar_j) - R dt delta_ij], where tbar is the illumination-
weighted mean time of each frame. Differencing gives

    Cov(increments) = diag(2 D delta_k) + (sigma^2 - 2 D R dt) B,

where B is the differenced-white-noise matrix. This reproduces Eq. 8 when all gaps are 1.

Consequence: blur enters only through the effective noise term c = sigma^2 - 2 D R dt. The no-blur model
constrains c >= 0, while the blur-aware model allows c >= -2 D R dt. In the interior both give the same
D-hat; they differ only when the data's lag-1 covariance is positive (blur-dominated), where the no-blur
model is pinned at sigma -> 0 and biased.
"""

from __future__ import annotations

import math

import numpy as np

from src.physics.gaussian_models import MechanisticFitConfig, ModelFit, TrackIncrements, gaussian_loglik, noise_matrix
from scipy.optimize import minimize


def blur_coefficient_rect_pulse(pulse_s: float, frame_interval_s: float) -> float:
    """R for one rectangular excitation pulse of length ``pulse_s`` within each frame interval."""
    if not (0.0 <= pulse_s <= frame_interval_s) or frame_interval_s <= 0:
        raise ValueError("require 0 <= pulse <= frame interval and frame interval > 0")
    return pulse_s / (6.0 * frame_interval_s)


def blur_coefficient_numeric(shutter: np.ndarray, frame_interval_s: float) -> float:
    """R from a sampled non-negative shutter profile s(t) on a uniform grid over one frame (Berglund Eq. 10)."""
    s = np.asarray(shutter, dtype=float)
    if s.ndim != 1 or s.size < 2 or np.any(s < 0) or s.sum() <= 0:
        raise ValueError("shutter must be a 1-D non-negative profile with positive total")
    cum = np.cumsum(s) / s.sum()
    mid = np.concatenate([[0.0], cum[:-1]]) * 0.5 + cum * 0.5  # S at bin centres
    return float(np.mean(mid * (1.0 - mid)))


def brownian_blur_covariance(inc: TrackIncrements, d: float, sigma: float, r: float, frame_interval_s: float) -> np.ndarray:
    c = sigma * sigma - 2.0 * d * r * frame_interval_s
    return np.diag(2.0 * d * inc.delta) + c * noise_matrix(inc.m)


def fit_brownian_blur(inc: TrackIncrements, r: float, frame_interval_s: float,
                      cfg: MechanisticFitConfig | None = None) -> ModelFit:
    """MLE of (D, sigma) for blurred Brownian motion with known R. sigma within cfg.sigma_bounds."""
    cfg = cfg or MechanisticFitConfig()
    data = (inc.dx, inc.dy)
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    lb_s, ub_s = (math.log(b) for b in cfg.sigma_bounds)

    def negll(th: np.ndarray) -> float:
        val, _ = gaussian_loglik(brownian_blur_covariance(inc, math.exp(th[0]), math.exp(th[1]), r, frame_interval_s), data)
        return -val if math.isfinite(val) else 1e300

    dbar = inc.mean_frame_interval
    msd1 = float(np.mean((inc.dx**2 + inc.dy**2) / inc.gaps))
    d0 = min(max(msd1 / (4.0 * dbar), cfg.d_bounds[0] * 10), cfg.d_bounds[1] / 10)
    best = None
    for s0 in (1e-3 * math.sqrt(d0 * dbar), 0.3 * math.sqrt(d0 * dbar), math.sqrt(d0 * dbar)):
        x0 = np.clip([math.log(d0), math.log(max(s0, cfg.sigma_bounds[0] * 2))], [lb_d, lb_s], [ub_d, ub_s])
        res = minimize(negll, x0, method="L-BFGS-B", bounds=[(lb_d, ub_d), (lb_s, ub_s)], options={"maxiter": cfg.maxiter})
        if best is None or res.fun < best.fun:
            best = res
    d, s = math.exp(best.x[0]), math.exp(best.x[1])
    return ModelFit("brownian_blur", -float(best.fun), 2, {"D": d, "sigma": s, "R": r}, bool(best.success), str(best.message))


def cve_moments(dx: np.ndarray, dy: np.ndarray, frame_interval_s: float, pair_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Covariance-based estimator (Vestergaard, Blainey & Flyvbjerg, PRE 89, 022726 (2014)) on consecutive increments.

    Returns (D_cve, c_hat) with c_hat = sigma^2 - 2 D R dt (the effective noise term), from
    per-axis mean square step m2 and lag-1 covariance m11: D = (m2 + 2 m11) / (2 dt), c = -m11.
    """
    m2 = float(np.mean(np.concatenate([dx**2, dy**2])))
    a, b = (dx[:-1] * dx[1:], dy[:-1] * dy[1:])
    if pair_mask is not None:
        a, b = a[pair_mask], b[pair_mask]
    m11 = float(np.mean(np.concatenate([a, b])))
    return (m2 + 2.0 * m11) / (2.0 * frame_interval_s), -m11
