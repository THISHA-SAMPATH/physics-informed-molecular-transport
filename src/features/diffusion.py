"""Physically interpretable 2D Brownian diffusion coefficient estimators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from src.data.analysis import compute_frame_displacements
from src.data.schema import TrajectoryDataset
from src.features.msd import MSDResult

ObservationBasis = Literal["noisy_observations", "noiseless_simulation", "unspecified"]


class DiffusionEstimationError(ValueError):
    """Raised when diffusion estimation lacks valid physical time metadata or data."""


@dataclass(frozen=True)
class DiffusionEstimate:
    """Result of a 2D Brownian diffusion coefficient estimation."""

    diffusion_coefficient: float
    standard_error: float
    ci_95_low: float
    ci_95_high: float
    method: str
    observation_basis: ObservationBasis
    intercept: float | None
    r_squared: float | None
    num_samples_used: int
    coordinate_units: str | None
    time_units: str | None
    warnings: tuple[str, ...] = ()


def _validate_physical_units_and_time(
    *,
    dt: float | None,
    has_physical_time: bool,
    coordinate_units: str | None,
    time_units: str | None,
) -> list[str]:
    """Validate physical time scaling and warn on missing unit labels."""
    warnings_list: list[str] = []
    if dt is not None:
        if not math.isfinite(dt) or dt <= 0.0:
            raise DiffusionEstimationError(
                f"Frame interval 'dt' must be finite and > 0, got {dt!r}."
            )
    elif not has_physical_time:
        raise DiffusionEstimationError(
            "Cannot estimate a physical diffusion coefficient without valid "
            "physical time scaling ('dt' or a uniform 'time' column)."
        )

    if coordinate_units is None or time_units is None:
        warnings_list.append(
            "Physical unit labels (coordinate_units and/or time_units) are unspecified; "
            "diffusion coefficient is expressed in raw coordinate^2 / time_unit."
        )
    return warnings_list


def _check_regime_warning(assumed_regime: str | None) -> list[str]:
    """Warn if Brownian estimators are applied to non-Brownian trajectories."""
    if assumed_regime is None:
        return []
    normalized = assumed_regime.strip().lower()
    if normalized in {"confined", "directed", "subdiffusion", "subdiffusion_ctrw", "ctrw", "switching", "anomalous"}:
        return [
            f"Brownian estimator assumes unconfined, drift-free 2D Brownian motion "
            f"(MSD = 4*D*tau) and may be severely biased for {assumed_regime!r} motion."
        ]
    return []


def estimate_diffusion_msd_linear(
    msd_result: MSDResult,
    *,
    dt: float | None = None,
    max_fit_lags: int | None = None,
    include_intercept: bool = True,
    weighted: bool = True,
    observation_basis: ObservationBasis = "unspecified",
    assumed_regime: str | None = None,
) -> DiffusionEstimate:
    """Estimate 2D diffusion coefficient D by fitting MSD(tau) = 4*D*tau (+ c).

    Parameters
    ----------
    msd_result:
        Output from :func:`compute_time_averaged_msd` or
        :func:`compute_ensemble_msd`.
    dt:
        Optional frame interval override. Required if ``msd_result`` does not
        already carry ``lag_time``.
    max_fit_lags:
        Number of initial valid lags to include in the linear fit. If omitted,
        uses ``min(len(valid), max(3, len(valid) // 4))`` when at least 3 valid
        lags exist (or all valid lags if 2 exist).
    include_intercept:
        If ``True`` (recommended for noisy experimental/simulated SPT data), fits
        ``MSD(tau) = 4*D*tau + c`` so static localization error shifts ``c``
        rather than biasing ``D``. If ``False`` (e.g., noiseless Brownian),
        fits through the origin ``MSD(tau) = 4*D*tau``.
    weighted:
        If ``True``, weights each lag by its contributing pair count.
    observation_basis:
        Explicitly documents whether input positions are noisy observations or
        noiseless simulation coordinates.
    assumed_regime:
        Optional regime tag; emits a warning if non-Brownian.
    """
    warnings_list = _validate_physical_units_and_time(
        dt=dt,
        has_physical_time=msd_result.has_physical_time,
        coordinate_units=msd_result.coordinate_units,
        time_units=msd_result.time_units,
    )
    warnings_list.extend(_check_regime_warning(assumed_regime))

    if observation_basis == "noisy_observations" and not include_intercept:
        warnings_list.append(
            "Zero-intercept fit on noisy observations can bias D upward due to "
            "localization noise offset 4*sigma_loc^2."
        )

    taus = (
        msd_result.lag_frames.astype(np.float64) * float(dt)
        if dt is not None
        else msd_result.lag_time.astype(np.float64)
    )
    valid = (
        np.isfinite(taus)
        & (taus > 0.0)
        & np.isfinite(msd_result.msd)
        & (msd_result.num_pairs > 0)
    )
    taus_valid = taus[valid]
    msd_valid = msd_result.msd[valid]
    pairs_valid = msd_result.num_pairs[valid].astype(np.float64)

    min_required = 2 if include_intercept else 1
    if len(taus_valid) < min_required:
        raise DiffusionEstimationError(
            f"Need at least {min_required} valid lag point(s) for MSD linear fit, "
            f"got {len(taus_valid)}."
        )

    if max_fit_lags is None:
        if len(taus_valid) >= 3:
            n_fit = min(len(taus_valid), max(3, len(taus_valid) // 4))
        else:
            n_fit = len(taus_valid)
    else:
        if max_fit_lags < min_required:
            raise ValueError(
                f"max_fit_lags must be >= {min_required}, got {max_fit_lags}."
            )
        n_fit = min(int(max_fit_lags), len(taus_valid))

    x = taus_valid[:n_fit]
    y = msd_valid[:n_fit]
    w = pairs_valid[:n_fit] if weighted else np.ones(n_fit, dtype=np.float64)
    w = w / np.mean(w)

    if include_intercept:
        design = np.column_stack([x, np.ones_like(x)])
        w_sqrt = np.sqrt(w)
        xw = design * w_sqrt[:, None]
        yw = y * w_sqrt
        beta, _, _, _ = np.linalg.lstsq(xw, yw, rcond=None)
        slope = float(beta[0])
        intercept = float(beta[1])
        y_pred = slope * x + intercept
        dof = n_fit - 2
    else:
        w_sqrt = np.sqrt(w)
        xw = x[:, None] * w_sqrt[:, None]
        yw = y * w_sqrt
        beta, _, _, _ = np.linalg.lstsq(xw, yw, rcond=None)
        slope = float(beta[0])
        intercept = 0.0
        y_pred = slope * x
        dof = n_fit - 1

    d_hat = slope / 4.0

    # Weighted R^2 around weighted mean (when intercept present) or 0 (origin fit).
    residuals = y - y_pred
    rss_w = float(np.sum(w * residuals * residuals))
    if include_intercept:
        y_mean_w = float(np.average(y, weights=w))
        tss_w = float(np.sum(w * (y - y_mean_w) ** 2))
    else:
        tss_w = float(np.sum(w * y * y))
    r2 = float(1.0 - rss_w / tss_w) if tss_w > 0.0 else float("nan")

    if dof >= 1:
        s2 = rss_w / dof
        xtx_inv = np.linalg.pinv(xw.T @ xw)
        slope_se = math.sqrt(max(float(s2 * xtx_inv[0, 0]), 0.0))
        d_se = slope_se / 4.0
        t_crit = float(stats.t.ppf(0.975, df=dof))
        ci_low = d_hat - t_crit * d_se
        ci_high = d_hat + t_crit * d_se
    else:
        d_se = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
        warnings_list.append(
            "Insufficient degrees of freedom for MSD regression confidence interval."
        )

    if d_hat < 0.0:
        warnings_list.append(
            f"Estimated diffusion coefficient is negative ({d_hat:.4g}); "
            "this can occur on short, noisy, or strongly confined trajectories."
        )

    return DiffusionEstimate(
        diffusion_coefficient=d_hat,
        standard_error=d_se,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        method="msd_linear_fit_with_intercept" if include_intercept else "msd_linear_fit_origin",
        observation_basis=observation_basis,
        intercept=intercept,
        r_squared=r2,
        num_samples_used=n_fit,
        coordinate_units=msd_result.coordinate_units,
        time_units=msd_result.time_units,
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


def estimate_diffusion_displacement(
    data: pd.DataFrame | TrajectoryDataset,
    *,
    dt: float | None = None,
    coordinate_units: str | None = None,
    time_units: str | None = None,
    observation_basis: ObservationBasis = "unspecified",
    assumed_regime: str | None = None,
) -> DiffusionEstimate:
    """Estimate 2D Brownian D from consecutive (delta_frame == 1) step squared lengths.

    Uses ``D_hat = mean(||dr||^2) / (4 * dt)``. Unlike the intercept MSD fit,
    this estimator does not separate static localization variance ``4*sigma_loc^2``.
    """
    if isinstance(data, TrajectoryDataset):
        resolved_dt = dt if dt is not None else data.metadata.frame_interval
        resolved_coord_units = (
            coordinate_units
            if coordinate_units is not None
            else data.metadata.coordinate_units
        )
        resolved_time_units = (
            time_units if time_units is not None else data.metadata.time_units
        )
        disp_df = compute_frame_displacements(data)
    else:
        resolved_dt = dt
        resolved_coord_units = coordinate_units
        resolved_time_units = time_units
        disp_df = compute_frame_displacements(data)

    if disp_df.empty:
        raise DiffusionEstimationError(
            "No frame-to-frame displacements available to estimate diffusion."
        )

    consec = disp_df.loc[disp_df["is_consecutive_frame"]]
    if consec.empty:
        raise DiffusionEstimationError(
            "No consecutive-frame steps (delta_frame == 1) available for displacement estimator."
        )

    has_time_col = "dt" in consec.columns
    if resolved_dt is None and has_time_col:
        dt_vals = consec["dt"].to_numpy(dtype=np.float64)
        if np.all(dt_vals > 0) and np.allclose(dt_vals, dt_vals[0], rtol=1e-4, atol=1e-9):
            resolved_dt = float(np.median(dt_vals))

    warnings_list = _validate_physical_units_and_time(
        dt=resolved_dt,
        has_physical_time=resolved_dt is not None,
        coordinate_units=resolved_coord_units,
        time_units=resolved_time_units,
    )
    warnings_list.extend(_check_regime_warning(assumed_regime))
    if observation_basis == "noisy_observations":
        warnings_list.append(
            "Displacement estimator does not subtract localization noise variance "
            "and may overestimate D on noisy observations."
        )

    assert resolved_dt is not None  # guaranteed by _validate_physical_units_and_time
    sq_steps = consec["displacement"].to_numpy(dtype=np.float64) ** 2
    n_steps = len(sq_steps)
    d_hat = float(np.mean(sq_steps) / (4.0 * resolved_dt))

    if n_steps >= 2:
        d_se = float(np.std(sq_steps, ddof=1) / (4.0 * resolved_dt * math.sqrt(n_steps)))
        t_crit = float(stats.t.ppf(0.975, df=n_steps - 1))
        ci_low = d_hat - t_crit * d_se
        ci_high = d_hat + t_crit * d_se
    else:
        d_se = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
        warnings_list.append(
            "Only 1 consecutive step available; confidence interval cannot be computed."
        )

    return DiffusionEstimate(
        diffusion_coefficient=d_hat,
        standard_error=d_se,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        method="consecutive_displacement_mle",
        observation_basis=observation_basis,
        intercept=None,
        r_squared=None,
        num_samples_used=n_steps,
        coordinate_units=resolved_coord_units,
        time_units=resolved_time_units,
        warnings=tuple(dict.fromkeys(warnings_list)),
    )
