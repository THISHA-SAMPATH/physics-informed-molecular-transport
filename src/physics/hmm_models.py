"""Approximate two-state hidden Markov models for switching and intermittent motion.

Both models work on observed increments with independent per-step Gaussian
emissions. They are **approximations** (see the method specification, section 4):

1. The MA(1) correlation that static localization noise induces between
   consecutive increments is ignored. Noise enters only as an additive
   variance ``2 sigma_hat^2``, where ``sigma_hat`` is a plug-in estimate
   (from the exact directed-model fit).
2. A hidden state is held constant across a multi-frame gap. Transitions over
   a gap of ``g`` frames use ``P**g``.

M4 switching:      state 0 diffusive  N(0,          2 D0 Delta_k + 2 s^2)
                   state 1 directed   N(v Delta_k,  2 D1 Delta_k + 2 s^2)
M5 intermittent:   state 0 immobile   N(0,          2 s^2)
                   state 1 mobile     N(0,          q g_k + 2 s^2)

The initial state distribution is uniform (fixed, not fitted). M5 is a Markov
surrogate for CTRW-like pausing. It does **not** model Pareto renewal waiting
times and does not estimate the CTRW waiting-time exponent.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    ModelFit,
    TrackIncrements,
    _maximize,
    _safe,
)


def _two_state_power(p01: float, p10: float, g: int) -> tuple[float, float, float, float]:
    """Entries (P00, P01, P10, P11) of P**g for P = [[1-p01, p01], [p10, 1-p10]]."""
    s = p01 + p10
    lam = (1.0 - s) ** g
    return (
        (p10 + p01 * lam) / s,
        (p01 - p01 * lam) / s,
        (p10 - p10 * lam) / s,
        (p01 + p10 * lam) / s,
    )


@dataclass(frozen=True)
class ForwardBackward:
    loglik: float
    posterior_state1: np.ndarray  # P(s_k = 1 | data), length m
    expected_transitions: float


def forward_backward(
    log_emission: np.ndarray, gaps: np.ndarray, p01: float, p10: float, *, posteriors: bool = True
) -> ForwardBackward:
    """Scaled forward(-backward) recursion for a 2-state HMM on m steps.

    ``log_emission`` has shape (m, 2). The initial distribution is uniform.
    """
    m = log_emission.shape[0]
    shift = log_emission.max(axis=1)
    em = np.exp(log_emission - shift[:, None])
    trans = [_two_state_power(p01, p10, int(g)) for g in gaps]
    alpha = np.empty((m, 2))
    scales = np.empty(m)
    a0, a1 = 0.5 * em[0, 0], 0.5 * em[0, 1]
    c = a0 + a1
    if not (c > 0.0 and math.isfinite(c)):
        return ForwardBackward(-math.inf, np.full(m, math.nan), math.nan)
    alpha[0] = (a0 / c, a1 / c)
    scales[0] = c
    for k in range(1, m):
        t00, t01, t10, t11 = trans[k - 1]  # gap preceding step k (state held over a gap)
        p0, p1 = alpha[k - 1]
        a0 = (p0 * t00 + p1 * t10) * em[k, 0]
        a1 = (p0 * t01 + p1 * t11) * em[k, 1]
        c = a0 + a1
        if not (c > 0.0 and math.isfinite(c)):
            return ForwardBackward(-math.inf, np.full(m, math.nan), math.nan)
        alpha[k] = (a0 / c, a1 / c)
        scales[k] = c
    loglik = float(np.sum(np.log(scales)) + np.sum(shift))
    if not posteriors:
        return ForwardBackward(loglik, np.full(m, math.nan), math.nan)
    beta = np.ones((m, 2))
    xi_switch = 0.0
    for k in range(m - 2, -1, -1):
        t00, t01, t10, t11 = trans[k]
        b0 = em[k + 1, 0] * beta[k + 1, 0]
        b1 = em[k + 1, 1] * beta[k + 1, 1]
        c = scales[k + 1]
        beta[k, 0] = (t00 * b0 + t01 * b1) / c
        beta[k, 1] = (t10 * b0 + t11 * b1) / c
        xi_switch += (alpha[k, 0] * t01 * b1 + alpha[k, 1] * t10 * b0) / c
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    return ForwardBackward(loglik, gamma[:, 1].copy(), float(xi_switch))


def _log_normal_2d(dx: np.ndarray, dy: np.ndarray, mx: np.ndarray | float, my: np.ndarray | float, var: np.ndarray) -> np.ndarray:
    """Log density of two independent axes with equal variance ``var``."""
    return -math.log(2.0 * math.pi) - np.log(var) - ((dx - mx) ** 2 + (dy - my) ** 2) / (2.0 * var)


def switching_log_emission(inc: TrackIncrements, d0: float, d1: float, v: tuple[float, float], sigma: float) -> np.ndarray:
    noise = 2.0 * sigma * sigma
    var0 = 2.0 * d0 * inc.delta + noise
    var1 = 2.0 * d1 * inc.delta + noise
    e0 = _log_normal_2d(inc.dx, inc.dy, 0.0, 0.0, var0)
    e1 = _log_normal_2d(inc.dx, inc.dy, v[0] * inc.delta, v[1] * inc.delta, var1)
    return np.column_stack([e0, e1])


def intermittent_log_emission(inc: TrackIncrements, q: float, sigma: float) -> np.ndarray:
    noise = 2.0 * sigma * sigma
    var0 = np.full(inc.m, noise)
    var1 = q * inc.gaps + noise
    e0 = _log_normal_2d(inc.dx, inc.dy, 0.0, 0.0, var0)
    e1 = _log_normal_2d(inc.dx, inc.dy, 0.0, 0.0, var1)
    return np.column_stack([e0, e1])


def fit_iid_brownian(inc: TrackIncrements, cfg: MechanisticFitConfig, *, sigma_hat: float) -> ModelFit:
    """M1-iid: Brownian under the same independent-increment approximation as M4/M5.

    Emissions N(0, 2 D Delta_k + 2 sigma_hat^2) per axis, independent across
    steps (k = 1). M4 and M5 both nest this model, so their likelihood ratios
    against it measure state structure only, not the ignored noise correlation.
    """
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    noise = 2.0 * sigma_hat * sigma_hat

    def negll(th: np.ndarray) -> float:
        var = 2.0 * math.exp(th[0]) * inc.delta + noise
        return -float(np.sum(_log_normal_2d(inc.dx, inc.dy, 0.0, 0.0, var)))

    per_axis = float(np.mean((inc.dx**2 + inc.dy**2) / 2.0))
    d0 = max((per_axis - noise) / (2.0 * inc.mean_frame_interval), cfg.d_bounds[0] * 10)
    d0 = min(d0, cfg.d_bounds[1] / 10)
    th, val, ok, msg = _maximize(_safe(negll), [(math.log(d0),)], [(lb_d, ub_d)], cfg)
    return ModelFit("brownian_iid", -val, 1, {"D": math.exp(th[0]), "sigma_plugin": sigma_hat}, ok, msg)


def fit_switching(
    inc: TrackIncrements,
    cfg: MechanisticFitConfig,
    *,
    sigma_hat: float,
    d_start: float,
    v_start: tuple[float, float],
) -> tuple[ModelFit, ForwardBackward]:
    """Fit M4 by maximum likelihood (L-BFGS-B over log D, scaled v, p).

    Parameters: D0, D1, vx, vy, p01, p10 (k = 6). ``sigma_hat`` is a plug-in.
    The velocity is optimised in units of the data-derived scale
    ``u = sqrt(2 d_start / Delta_bar)`` (um/s). That makes the optimisation
    equivariant under a spatial rescaling, because L-BFGS-B's finite-difference
    steps and tolerances are absolute.
    """
    lb_d, ub_d = (math.log(b) for b in cfg.d_bounds)
    pb = cfg.p_bounds
    d_ref = min(max(d_start, cfg.d_bounds[0] * 10), cfg.d_bounds[1] / 10)
    u = math.sqrt(2.0 * d_ref / inc.mean_frame_interval)
    vb = cfg.velocity_bound / u  # bound on the scaled velocity
    bounds = [(lb_d, ub_d), (lb_d, ub_d), (-vb, vb), (-vb, vb), pb, pb]

    def negll(th: np.ndarray) -> float:
        em = switching_log_emission(inc, math.exp(th[0]), math.exp(th[1]), (th[2] * u, th[3] * u), sigma_hat)
        return -forward_backward(em, inc.gaps, th[4], th[5], posteriors=False).loglik

    ld = math.log(d_ref)
    sx, sy = (float(np.clip(c / u, -vb, vb)) for c in v_start)
    starts = [
        (ld, ld, sx, sy, 0.1, 0.1),
        (ld, ld + math.log(0.5), 1.5 * sx, 1.5 * sy, 0.05, 0.05),
    ]
    th, val, ok, msg = _maximize(_safe(negll), starts, bounds, cfg)
    d0, d1 = math.exp(th[0]), math.exp(th[1])
    v = (float(th[2] * u), float(th[3] * u))
    fb = forward_backward(switching_log_emission(inc, d0, d1, v, sigma_hat), inc.gaps, th[4], th[5])
    fit = ModelFit(
        "switching", -val, 6,
        {"D0": d0, "D1": d1, "v": v, "p01": float(th[4]), "p10": float(th[5]), "sigma_plugin": sigma_hat},
        ok, msg,
    )
    return fit, fb


def fit_intermittent(
    inc: TrackIncrements,
    cfg: MechanisticFitConfig,
    *,
    sigma_hat: float,
) -> tuple[ModelFit, ForwardBackward]:
    """Fit M5 (immobile/mobile Markov surrogate). Parameters: q, p01, p10 (k = 3)."""
    lb_q, ub_q = math.log(cfg.d_bounds[0] * 1e-3), math.log(cfg.d_bounds[1])
    pb = cfg.p_bounds
    per_axis_var = float(np.mean((inc.dx**2 + inc.dy**2) / (2.0 * inc.gaps)))
    lq = math.log(min(max(per_axis_var, math.exp(lb_q) * 10), math.exp(ub_q) / 10))

    def negll(th: np.ndarray) -> float:
        em = intermittent_log_emission(inc, math.exp(th[0]), sigma_hat)
        return -forward_backward(em, inc.gaps, th[1], th[2], posteriors=False).loglik

    starts = [(lq, 0.2, 0.2), (lq + math.log(2.0), 0.05, 0.3)]
    th, val, ok, msg = _maximize(_safe(negll), starts, [(lb_q, ub_q), pb, pb], cfg)
    q = math.exp(th[0])
    fb = forward_backward(intermittent_log_emission(inc, q, sigma_hat), inc.gaps, th[1], th[2])
    fit = ModelFit(
        "intermittent", -val, 3,
        {"q": q, "p01": float(th[1]), "p10": float(th[2]), "sigma_plugin": sigma_hat},
        ok, msg,
    )
    return fit, fb
