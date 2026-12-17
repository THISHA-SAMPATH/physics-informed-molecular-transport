"""Local (Fisher-information) identifiability diagnostics for the exact Gaussian models.

The increments ``d`` of each axis are modelled as N(mu(theta), Sigma(theta)), with
axes independent and sharing Sigma (models M1-M3 in ``src.physics.gaussian_models``,
reused here without modification). The expected Fisher information is

    I_ij = sum_axes [ 1/2 tr(Sigma^-1 dSigma_i Sigma^-1 dSigma_j) + dmu_i^T Sigma^-1 dmu_j ]

This is the standard Gaussian formula; the tests check it by confirming that
Cov(score) = I by Monte Carlo. Scale parameters (D, sigma, kappa) are
parameterised by their logarithm, so SE(log theta) is a *relative* uncertainty and
does not depend on units. Linear mean parameters (velocity v, OU offset a) keep
their units and are summarised by relative SE = SE/|estimate|.

Limitations, stated explicitly:
* This is a *local, asymptotic* measure, evaluated at the estimate (plug-in).
  For short or misspecified tracks, estimate +/- 1.96 SE is **not** a calibrated
  confidence interval. Whether SE predicts realised error is the Milestone 3
  validation question.
* At a parameter bound the regularity conditions fail. Such parameters are
  flagged ``at_bound`` and their SE is not interpreted.
* Profile likelihood is not implemented (a planned extension).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    ModelFit,
    TrackIncrements,
    brownian_covariance,
    noise_matrix,
    ou_increment_moments,
)

LOG_KAPPA_STEP = 1e-4  # central-difference step in log(kappa); validated in tests
RCOND_SINGULAR = 1e-12
RCOND_ILL = 1e-8
SE_WEAK_THRESHOLD = 1.0  # SE(log theta) > 1  ->  1-sigma uncertainty above a factor e
BOUND_TOL_LOG = 1e-3
NULL_LOADING = 0.1


@dataclass(frozen=True)
class ParameterDiagnostic:
    name: str
    scale: str  # "log" or "linear"
    estimate: float
    se: float  # SE of log(theta) for "log"; SE in parameter units for "linear"
    relative_se: float  # = se for "log"; se/|estimate| for "linear"
    at_bound: bool
    status: str  # identified | weakly_identified | at_bound | non_identifiable | not_assessed
    conditional: bool = False  # SE computed with null-space parameters held fixed


@dataclass(frozen=True)
class IdentifiabilityResult:
    model: str
    fit_status: str  # ok | not_converged | fit_failed
    matrix_status: str  # ok | ill_conditioned | singular | nonfinite | not_computed
    condition_number: float
    param_names: tuple[str, ...]
    fisher: np.ndarray
    parameters: dict[str, ParameterDiagnostic] = field(default_factory=dict)

    def flat(self, prefix: str | None = None) -> dict[str, Any]:
        p = prefix or self.model
        row: dict[str, Any] = {
            f"{p}_fit_status": self.fit_status,
            f"{p}_matrix_status": self.matrix_status,
            f"{p}_condition_number": self.condition_number,
        }
        for name, d in self.parameters.items():
            row[f"{p}_{name}_estimate"] = d.estimate
            row[f"{p}_{name}_se"] = d.se
            row[f"{p}_{name}_relative_se"] = d.relative_se
            row[f"{p}_{name}_status"] = d.status
            row[f"{p}_{name}_conditional"] = d.conditional
        return row


# ---------------------------------------------------------------------------
# Core Gaussian Fisher information
# ---------------------------------------------------------------------------


def gaussian_fisher(
    cov: np.ndarray,
    dcov: list[np.ndarray | None],
    dmean: list[list[np.ndarray] | None],
    n_axes: int,
) -> np.ndarray:
    """Expected Fisher information of ``n_axes`` independent Gaussian vectors sharing ``cov``.

    ``dcov[i]``: dSigma/dtheta_i (or None if Sigma does not depend on theta_i).
    ``dmean[i]``: list over axes of dmu_axis/dtheta_i (or None if mu does not depend on theta_i).
    Raises ``np.linalg.LinAlgError`` if ``cov`` is not positive definite.
    """
    k = len(dcov)
    c = cho_factor(cov, lower=True)
    a = [cho_solve(c, dc) if dc is not None else None for dc in dcov]
    w = [[cho_solve(c, v) for v in dm] if dm is not None else None for dm in dmean]
    fim = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            val = 0.0
            if a[i] is not None and a[j] is not None:
                val += 0.5 * n_axes * float(np.sum(a[i] * a[j].T))  # tr(A_i A_j)
            if dmean[i] is not None and dmean[j] is not None:
                val += sum(float(dmean[i][ax] @ w[j][ax]) for ax in range(len(dmean[i])))
            fim[i, j] = fim[j, i] = val
    return fim


# ---------------------------------------------------------------------------
# Model-specific derivatives (log-parameterised scale parameters)
# ---------------------------------------------------------------------------


def brownian_fisher_terms(inc: TrackIncrements, d: float, sigma: float, noise_aware: bool):
    cov = brownian_covariance(inc, d, sigma)
    dcov = [np.diag(2.0 * d * inc.delta)]
    names = ["D"]
    if noise_aware:
        dcov.append(2.0 * sigma * sigma * noise_matrix(inc.m))
        names.append("sigma")
    return cov, dcov, [None] * len(dcov), names


def directed_fisher_terms(inc: TrackIncrements, d: float, sigma: float, noise_aware: bool):
    cov, dcov, dmean, names = brownian_fisher_terms(inc, d, sigma, noise_aware)
    zero = np.zeros(inc.m)
    dcov += [None, None]
    dmean += [[inc.delta, zero], [zero, inc.delta]]
    names += ["vx", "vy"]
    return cov, dcov, dmean, names


def confined_fisher_terms(
    inc: TrackIncrements, d: float, kappa: float, sigma: float, a: tuple[float, float], noise_aware: bool,
    log_kappa_step: float = LOG_KAPPA_STEP,
):
    cov, h = ou_increment_moments(inc, d, kappa, sigma)
    noise = sigma * sigma * noise_matrix(inc.m)
    ou_part = cov - noise  # proportional to D
    up, hu = ou_increment_moments(inc, d, kappa * math.exp(log_kappa_step), sigma)
    dn, hd = ou_increment_moments(inc, d, kappa * math.exp(-log_kappa_step), sigma)
    dcov_k = (up - dn) / (2.0 * log_kappa_step)
    dh_k = ((hu - hd) / (2.0 * log_kappa_step)).ravel()
    hv = h.ravel()
    zero = np.zeros(inc.m)
    dcov: list[np.ndarray | None] = [ou_part, dcov_k]
    dmean: list[list[np.ndarray] | None] = [None, [a[0] * dh_k, a[1] * dh_k]]
    names = ["D", "kappa"]
    if noise_aware:
        dcov.append(2.0 * noise)
        dmean.append(None)
        names.append("sigma")
    dcov += [None, None]
    dmean += [[hv, zero], [zero, hv]]
    names += ["ax", "ay"]
    return cov, dcov, dmean, names


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


def analyse_fisher(
    fim: np.ndarray, names: list[str], estimates: dict[str, float], scales: dict[str, str],
    at_bound: dict[str, bool], *, se_weak: float = SE_WEAK_THRESHOLD,
) -> tuple[str, float, dict[str, ParameterDiagnostic]]:
    """Stable eigen-analysis of a Fisher matrix; never inverts a (near-)singular matrix blindly."""
    out: dict[str, ParameterDiagnostic] = {}

    def diag(name, se, rel, status, conditional=False):
        out[name] = ParameterDiagnostic(name, scales[name], estimates[name], se, rel, at_bound[name], status, conditional)

    def judge(name, se_i, conditional):
        if scales[name] == "log":
            rel = float(se_i)
        else:
            est = estimates[name]
            rel = float(se_i / abs(est)) if est != 0 else math.inf
        if at_bound[name]:
            status = "at_bound"
        elif rel > se_weak:
            status = "weakly_identified"
        else:
            status = "identified"
        diag(name, float(se_i), rel, status, conditional)

    if not np.all(np.isfinite(fim)):
        for nm in names:
            diag(nm, math.nan, math.nan, "not_assessed")
        return "nonfinite", math.nan, out
    lam, vec = np.linalg.eigh(0.5 * (fim + fim.T))
    lmax = float(lam.max())
    if lmax <= 0:
        for nm in names:
            diag(nm, math.inf, math.inf, "non_identifiable")
        return "singular", math.inf, out
    rcond = float(lam.min()) / lmax
    cond = math.inf if rcond <= 0 else 1.0 / rcond
    if rcond <= RCOND_SINGULAR:
        # Parameters loading on the numerical null space are non-identifiable. The
        # remaining parameters are assessed on the reduced Fisher matrix, i.e.
        # conditional on the null-space parameters being held fixed (flagged).
        null = vec[:, lam <= RCOND_SINGULAR * lmax]
        loading = np.sqrt(np.sum(null**2, axis=1))
        keep = [i for i in range(len(names)) if loading[i] <= NULL_LOADING]
        for i, nm in enumerate(names):
            if i not in keep:
                diag(nm, math.inf, math.inf, "non_identifiable")
        if keep:
            sub = fim[np.ix_(keep, keep)]
            lam_s, vec_s = np.linalg.eigh(0.5 * (sub + sub.T))
            if lam_s.min() > RCOND_SINGULAR * lam_s.max() > 0:
                se_s = np.sqrt(np.clip(np.diag((vec_s / lam_s) @ vec_s.T), 0.0, None))
                for j, i in enumerate(keep):
                    judge(names[i], se_s[j], True)
            else:
                for i in keep:
                    diag(names[i], math.nan, math.nan, "not_assessed")
        return "singular", cond, out
    covm = (vec / lam) @ vec.T
    se = np.sqrt(np.clip(np.diag(covm), 0.0, None))
    for i, nm in enumerate(names):
        judge(nm, se[i], False)
    return ("ill_conditioned" if rcond < RCOND_ILL else "ok"), cond, out


def _log_at_bound(value: float, bounds: tuple[float, float]) -> bool:
    lv = math.log(value)
    return lv <= math.log(bounds[0]) + BOUND_TOL_LOG or lv >= math.log(bounds[1]) - BOUND_TOL_LOG


def assess_fit(inc: TrackIncrements, fit: ModelFit, cfg: MechanisticFitConfig | None = None) -> IdentifiabilityResult:
    """Identifiability diagnostics for one fitted exact Gaussian model (brownian, directed, confined)."""
    cfg = cfg or MechanisticFitConfig()
    if not math.isfinite(fit.loglik):
        return IdentifiabilityResult(fit.model, "fit_failed", "not_computed", math.nan, (), np.zeros((0, 0)))
    fit_status = "ok" if fit.converged else "not_converged"
    p = fit.params
    na = cfg.noise_aware
    if fit.model == "brownian":
        cov, dcov, dmean, names = brownian_fisher_terms(inc, p["D"], p["sigma"], na)
        est = {"D": p["D"], "sigma": p["sigma"]}
    elif fit.model == "directed":
        cov, dcov, dmean, names = directed_fisher_terms(inc, p["D"], p["sigma"], na)
        est = {"D": p["D"], "sigma": p["sigma"], "vx": p["v"][0], "vy": p["v"][1]}
    elif fit.model == "confined":
        cov, dcov, dmean, names = confined_fisher_terms(inc, p["D"], p["kappa"], p["sigma"], p["a"], na)
        est = {"D": p["D"], "kappa": p["kappa"], "sigma": p["sigma"], "ax": p["a"][0], "ay": p["a"][1]}
    else:
        raise ValueError(f"no Fisher derivatives for model {fit.model!r}")
    scales = {nm: ("log" if nm in ("D", "sigma", "kappa") else "linear") for nm in names}
    bounds = {"D": cfg.d_bounds, "sigma": cfg.sigma_bounds, "kappa": cfg.kappa_bounds}
    at_bound = {nm: (scales[nm] == "log" and _log_at_bound(est[nm], bounds[nm])) for nm in names}
    try:
        fim = gaussian_fisher(cov, dcov, dmean, n_axes=2)
    except np.linalg.LinAlgError:
        return IdentifiabilityResult(fit.model, fit_status, "nonfinite", math.nan, tuple(names), np.full((len(names),) * 2, np.nan))
    mstatus, cond, params = analyse_fisher(fim, names, {k: est[k] for k in names}, scales, at_bound)
    return IdentifiabilityResult(fit.model, fit_status, mstatus, cond, tuple(names), fim, params)
