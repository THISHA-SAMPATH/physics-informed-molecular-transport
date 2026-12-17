"""Phase 3.1 conditional reliability audit: helpers (pure functions, no I/O).

Question: does the Fisher SE(log D) predict the realised |log D_hat - log D_true|
better than simple quality diagnostics, on held-out tracks and within conditions?

Scale model (one family for every predictor set, settings fixed in advance):
    e = log D_hat - log D_true  ~  N(0, s(x)^2),   log s(x) = b0 + x^T b
fitted by penalised maximum likelihood (ridge ``RIDGE`` on the standardised slopes),
on calibration tracks only.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

RIDGE = 1e-3
ALPHA = 0.05
FORBIDDEN_PREFIXES = ("truth_",)
FORBIDDEN_COLUMNS = ("condition", "replicate", "split", "track_id")

QUALITY_FEATURES = ("log_n_obs", "gap_fraction", "log_max_gap", "log_kurtosis", "cve_ok", "log_cve_reduced_noise")
FISHER_FEATURES = ("log_fisher_se",)
FEATURE_SETS = {"quality": QUALITY_FEATURES, "fisher": FISHER_FEATURES, "quality_fisher": QUALITY_FEATURES + FISHER_FEATURES}


def assert_observable(columns: Iterable[str]) -> None:
    for c in columns:
        if c.startswith(FORBIDDEN_PREFIXES) or c in FORBIDDEN_COLUMNS:
            raise ValueError(f"column {c!r} is not an observable predictor")


def build_observable_features(raw: pd.DataFrame, model: str) -> pd.DataFrame:
    """Predictor columns from observed-data diagnostics only (q_* and the matched model's D SE)."""
    src = [c for c in raw.columns if c.startswith("q_") or c == f"{model}_D_se"]
    assert_observable(src)
    q = raw[src]
    out = pd.DataFrame(index=raw.index)
    out["log_n_obs"] = np.log(q["q_n_observations"].astype(float))
    out["gap_fraction"] = q["q_gap_fraction"].astype(float)
    out["log_max_gap"] = np.log(q["q_max_gap_frames"].astype(float))
    k = q["q_step_kurtosis"].astype(float)
    out["log_kurtosis"] = np.log(k.where(k > 0))
    ok = q["q_cve_status"].eq("ok") & (q["q_cve_reduced_noise"].astype(float) > 0)
    out["cve_ok"] = ok.astype(float)
    out["log_cve_reduced_noise"] = np.log(q["q_cve_reduced_noise"].astype(float).where(ok))
    se = q[f"{model}_D_se"].astype(float)
    out["log_fisher_se"] = np.log(se.where(np.isfinite(se) & (se > 0)))
    return out


class ScaleModel:
    """Heteroscedastic Gaussian scale regression; imputation and standardisation fitted on calibration."""

    def __init__(self, features: tuple[str, ...], ridge: float = RIDGE):
        self.features = features
        self.ridge = ridge

    def _design(self, x: pd.DataFrame) -> np.ndarray:
        z = x[list(self.features)].astype(float).fillna(self.medians_)
        return np.column_stack([np.ones(len(z)), ((z - self.mu_) / self.sd_).to_numpy()])

    def fit(self, x: pd.DataFrame, e: np.ndarray) -> "ScaleModel":
        assert_observable(self.features)
        xf = x[list(self.features)].astype(float)
        self.medians_ = xf.median()
        xf = xf.fillna(self.medians_)
        self.mu_ = xf.mean()
        self.sd_ = xf.std(ddof=0).replace(0.0, 1.0)
        a = self._design(x)
        e2 = np.asarray(e, float) ** 2
        p = a.shape[1]

        def f(b):
            ls = a @ b
            pen = self.ridge * float(b[1:] @ b[1:])
            return float(np.sum(ls + 0.5 * e2 * np.exp(-2 * ls))) / len(e2) + pen, (
                a.T @ (1.0 - e2 * np.exp(-2 * ls)) / len(e2) + np.r_[0.0, 2 * self.ridge * b[1:]])

        b0 = np.zeros(p)
        b0[0] = 0.5 * math.log(max(float(np.mean(e2)), 1e-300))
        res = minimize(f, b0, jac=True, method="L-BFGS-B")
        self.coef_ = res.x
        self.converged_ = bool(res.success)
        return self

    def predict_scale(self, x: pd.DataFrame) -> np.ndarray:
        return np.exp(self._design(x) @ self.coef_)


def gaussian_nll(e: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.log(s) + 0.5 * (e / s) ** 2 + 0.5 * math.log(2 * math.pi)


def conformal_multiplier(abs_e: np.ndarray, s: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile of |e|/s with the finite-sample correction ceil((n+1)(1-alpha))/n."""
    r = np.sort(np.asarray(abs_e, float) / np.asarray(s, float))
    n = len(r)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(r[k - 1])


def spearman(a: np.ndarray, b: np.ndarray, min_n: int = 8) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < min_n or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(spearmanr(a, b).statistic)


def within_group_mean_rho(df: pd.DataFrame, score: str, target: str, group: str) -> float:
    vals = [spearman(g[score].to_numpy(), g[target].to_numpy()) for _, g in df.groupby(group)]
    vals = [v for v in vals if math.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def stratified_bootstrap_indices(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample rows with replacement within each group (keeps the condition design fixed)."""
    out = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(out)
