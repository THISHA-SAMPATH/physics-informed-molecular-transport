"""Anomalous diffusion power-law MSD(tau) ~ K_alpha * tau^alpha diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from src.features.msd import MSDResult


@dataclass(frozen=True)
class AnomalousDiffusionResult:
    """Power-law MSD fit parameters and diagnostic warnings.

    Note that an anomalous exponent ``alpha`` characterizes empirical MSD
    scaling only; distinct physical mechanisms (for example, CTRW vs.
    fractional Brownian motion) can yield similar ``alpha`` values.
    """

    alpha: float
    k_alpha: float
    alpha_std_error: float
    r_squared: float
    rmse_log: float
    num_lags_used: int
    time_basis: str
    interpretation_note: str
    warnings: tuple[str, ...] = ()


def estimate_anomalous_diffusion(
    msd_result: MSDResult,
    *,
    min_lag_frame: int = 1,
    max_lag_frame: int | None = None,
    min_usable_lags: int = 3,
    min_r2_warning: float = 0.75,
    localization_noise_std: float | None = None,
    weighted: bool = False,
) -> AnomalousDiffusionResult:
    """Fit log(MSD(tau)) = log(K_alpha) + alpha * log(tau) over positive lags.

    Parameters
    ----------
    msd_result:
        Time-averaged or ensemble MSD result.
    min_lag_frame:
        Minimum frame lag to include (e.g., set > 1 to reduce short-lag
        localization noise bias).
    max_lag_frame:
        Optional maximum frame lag to include. Defaults to all lags if ``None``.
    min_usable_lags:
        Threshold below which a short-track / few-lags diagnostic warning is
        emitted (fitting still requires at least 2 positive lags).
    min_r2_warning:
        R-squared threshold below which a poor-power-law-fit warning is emitted.
    localization_noise_std:
        Optional known localization precision used only for diagnostic warnings
        about noise-dominated short lags.
    weighted:
        If ``True``, weights log-log OLS residuals by contributing pair counts.
    """
    interpretation_note = (
        "Anomalous exponent alpha summarizes empirical MSD scaling and does not "
        "uniquely identify a physical mechanism (e.g., CTRW vs. fBM)."
    )
    warnings_list: list[str] = []

    if msd_result.has_physical_time:
        taus = msd_result.lag_time.astype(np.float64)
        time_basis = "physical_time"
    else:
        taus = msd_result.lag_frames.astype(np.float64)
        time_basis = "frame_index"
        warnings_list.append(
            "No physical time scale available; K_alpha is expressed per frame^alpha."
        )

    lag_mask = msd_result.lag_frames >= int(min_lag_frame)
    if max_lag_frame is not None:
        lag_mask = lag_mask & (msd_result.lag_frames <= int(max_lag_frame))

    usable = (
        lag_mask
        & np.isfinite(taus)
        & (taus > 0.0)
        & np.isfinite(msd_result.msd)
        & (msd_result.msd > 0.0)
        & (msd_result.num_pairs > 0)
    )

    excluded_non_pos = int(
        np.sum(
            lag_mask
            & np.isfinite(msd_result.msd)
            & (msd_result.num_pairs > 0)
            & (msd_result.msd <= 0.0)
        )
    )
    if excluded_non_pos > 0:
        warnings_list.append(
            f"Excluded {excluded_non_pos} non-positive MSD lag(s) from log-log fit."
        )

    n_usable = int(np.sum(usable))
    if n_usable < 2:
        warnings_list.append(
            f"Too few usable positive MSD lags ({n_usable} < 2) for power-law fit."
        )
        return AnomalousDiffusionResult(
            alpha=float("nan"),
            k_alpha=float("nan"),
            alpha_std_error=float("nan"),
            r_squared=float("nan"),
            rmse_log=float("nan"),
            num_lags_used=n_usable,
            time_basis=time_basis,
            interpretation_note=interpretation_note,
            warnings=tuple(dict.fromkeys(warnings_list)),
        )

    if n_usable < min_usable_lags:
        warnings_list.append(
            f"Short track / few usable lags ({n_usable} < {min_usable_lags}); "
            "anomalous exponent estimate may have high variance."
        )

    x_log = np.log(taus[usable])
    y_log = np.log(msd_result.msd[usable])
    msd_usable = msd_result.msd[usable]
    weights = (
        msd_result.num_pairs[usable].astype(np.float64)
        if weighted
        else np.ones(n_usable, dtype=np.float64)
    )
    weights = weights / np.mean(weights)

    if localization_noise_std is not None and localization_noise_std > 0.0:
        noise_offset = 4.0 * (float(localization_noise_std) ** 2)
        if noise_offset >= 0.25 * float(msd_usable[0]):
            warnings_list.append(
                "Short-lag MSD may be localization-noise-dominated "
                f"(4*sigma_loc^2 = {noise_offset:.4g} vs MSD_min = {msd_usable[0]:.4g})."
            )
    elif n_usable >= 3:
        # Heuristic diagnostic when noise std is unknown: flattening at shortest lag.
        local_slopes = np.diff(y_log) / np.diff(x_log)
        if local_slopes[0] < 0.25 and np.median(local_slopes[1:]) > 0.6:
            warnings_list.append(
                "Shortest lag exhibits a flat slope relative to later lags, which "
                "can indicate localization-noise dominance at short lags."
            )

    design = np.column_stack([x_log, np.ones_like(x_log)])
    w_sqrt = np.sqrt(weights)
    xw = design * w_sqrt[:, None]
    yw = y_log * w_sqrt
    beta, _, _, _ = np.linalg.lstsq(xw, yw, rcond=None)
    alpha = float(beta[0])
    log_k = float(beta[1])
    k_alpha = math.exp(log_k) if log_k < 700.0 else float("inf")

    y_pred = alpha * x_log + log_k
    residuals = y_log - y_pred
    rss_w = float(np.sum(weights * residuals * residuals))
    y_mean_w = float(np.average(y_log, weights=weights))
    tss_w = float(np.sum(weights * (y_log - y_mean_w) ** 2))
    r2 = float(1.0 - rss_w / tss_w) if tss_w > 0.0 else float("nan")
    rmse_log = math.sqrt(float(np.mean(residuals * residuals)))

    dof = n_usable - 2
    if dof >= 1:
        s2 = rss_w / dof
        xtx_inv = np.linalg.pinv(xw.T @ xw)
        alpha_se = math.sqrt(max(float(s2 * xtx_inv[0, 0]), 0.0))
    else:
        alpha_se = float("nan")

    if math.isfinite(r2) and r2 < min_r2_warning:
        warnings_list.append(
            f"Poor log-log power-law fit (R^2 = {r2:.3f} < {min_r2_warning:.2f}); "
            "a single power law may not describe this trajectory."
        )
    elif rmse_log > 0.35:
        warnings_list.append(
            f"High log-log residual error (RMSE = {rmse_log:.3f}); "
            "trajectory may exhibit crossovers, confinement, or switching."
        )

    return AnomalousDiffusionResult(
        alpha=alpha,
        k_alpha=k_alpha,
        alpha_std_error=alpha_se,
        r_squared=r2,
        rmse_log=rmse_log,
        num_lags_used=n_usable,
        time_basis=time_basis,
        interpretation_note=interpretation_note,
        warnings=tuple(dict.fromkeys(warnings_list)),
    )
