"""Observable per-track quality diagnostics.

Every estimated quantity comes with a ``*_status`` field. A value is reported
only when its status is ``"ok"``; otherwise it is NaN and the status says why.
Nothing is clipped or imputed.

Localization-noise indicator (covariance-based, no motion blur)
--------------------------------------------------------------
Derivation for one axis. Observations are ``y_k = x_k + e_k``, the true motion
``x`` is Brownian with diffusion coefficient D, and ``e_k ~ N(0, s^2)`` is i.i.d.
static noise. Over consecutive frames with a constant interval dt:

    E[dy_n^2]          = 2 D dt + 2 s^2
    E[dy_n dy_{n+1}]   = -s^2            (shared noise term e_{n+1})

which gives the moment estimators

    D_hat   = <dy_n^2> / (2 dt) + <dy_n dy_{n+1}> / dt
    s2_hat  = -<dy_n dy_{n+1}>

These coincide with the covariance-based estimator of Vestergaard, Blainey and
Flyvbjerg (PRE 89, 022726, 2014) for the case without motion blur. That
reference includes a blur coefficient R; blur is **not** handled here, so the
estimator is only valid for instantaneous/stroboscopic localization.

Applicability rules:
* Only increments spanning exactly one frame are used, and only adjacent pairs
  of such increments sharing a middle observation. Each pair term keeps its
  expectation under gaps, so gapped tracks are supported.
* The one-frame time interval must be constant (relative spread
  <= ``MAX_DT_REL_SPREAD``); otherwise the status is ``unsupported_irregular_sampling``.
* The estimator assumes Brownian motion plus white noise. For other motion
  (drift, confinement, CTRW) it is a *diagnostic indicator*, not a valid
  estimate of D or s. A drift, for example, biases the lag-1 covariance.
* A non-positive ``s2_hat`` or ``D_hat`` is reported as such
  (``nonpositive_estimate``), never clipped.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

OBSERVABLE_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")
MAX_DT_REL_SPREAD = 1e-6
MIN_SINGLE_FRAME_INCREMENTS = 8
MIN_ADJACENT_PAIRS = 6


@dataclass(frozen=True)
class QualityConfig:
    max_dt_rel_spread: float = MAX_DT_REL_SPREAD
    min_single_frame_increments: int = MIN_SINGLE_FRAME_INCREMENTS
    min_adjacent_pairs: int = MIN_ADJACENT_PAIRS

    def __post_init__(self) -> None:
        if not self.max_dt_rel_spread >= 0:
            raise ValueError("max_dt_rel_spread must be >= 0")
        if self.min_single_frame_increments < 2 or self.min_adjacent_pairs < 1:
            raise ValueError("minimum counts too small")


def track_quality(
    frames: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    config: QualityConfig | None = None,
) -> dict[str, Any]:
    """Quality diagnostics for one track (observed data only).

    Lengths are in the recorded coordinate unit and times in the recorded time
    unit; no unit is inferred.
    """
    cfg = config or QualityConfig()
    f = np.asarray(frames, dtype=np.int64)
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    ts = np.asarray(times, dtype=np.float64)
    n = int(f.size)
    out: dict[str, Any] = {"n_observations": n}

    if not (xs.size == ys.size == ts.size == n):
        out["track_status"] = "invalid_length_mismatch"
        return out
    if n < 2:
        out["track_status"] = "insufficient_observations"
        out["n_increments"] = max(n - 1, 0)
        return out
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)) and np.all(np.isfinite(ts))):
        out["track_status"] = "invalid_nonfinite"
        return out
    gaps = np.diff(f)
    dts = np.diff(ts)
    if np.any(gaps < 1) or np.any(dts <= 0):
        out["track_status"] = "invalid_unordered"
        return out
    out["track_status"] = "ok"

    m = n - 1
    span = int(f[-1] - f[0] + 1)
    out.update(
        n_increments=m,
        duration=float(ts[-1] - ts[0]),
        frame_span=span,
        n_missing_frames=span - n,
        gap_fraction=(span - n) / span,
        max_gap_frames=int(gaps.max()),
        mean_sampling_interval=float(dts.mean()),
    )
    per_frame = dts / gaps
    mpf = float(per_frame.mean())
    out["mean_time_per_frame"] = mpf
    out["sampling_irregularity"] = float(per_frame.std() / mpf) if m >= 2 else 0.0

    # Step statistics: per-frame normalised increments (Brownian scaling), pooled over axes.
    dx, dy = np.diff(xs), np.diff(ys)
    norm = np.concatenate([dx / np.sqrt(gaps), dy / np.sqrt(gaps)])
    rms = float(np.sqrt(np.mean(norm**2)))
    out["step_rms_per_frame"] = rms  # coordinate units
    if m >= 4 and rms > 0:
        z = norm / rms
        out["step_kurtosis"] = float(np.mean(z**4))  # 3 for Gaussian increments
        out["step_kurtosis_status"] = "ok"
    else:
        out["step_kurtosis"] = math.nan
        out["step_kurtosis_status"] = "insufficient_data" if m < 4 else "zero_motion"

    out.update(_covariance_noise_indicator(gaps, dts, dx, dy, cfg))
    return out


def _covariance_noise_indicator(
    gaps: np.ndarray, dts: np.ndarray, dx: np.ndarray, dy: np.ndarray, cfg: QualityConfig
) -> dict[str, Any]:
    names = ["cve_D", "cve_sigma2", "cve_reduced_noise", "cve_n_increments", "cve_n_pairs"]
    res: dict[str, Any] = {k: math.nan for k in names}
    one = gaps == 1
    n_one = int(one.sum())
    pair = one[:-1] & one[1:]
    n_pair = int(pair.sum())
    res["cve_n_increments"] = n_one
    res["cve_n_pairs"] = n_pair
    if n_one < cfg.min_single_frame_increments or n_pair < cfg.min_adjacent_pairs:
        res["cve_status"] = "insufficient_data"
        return res
    dt1 = dts[one]
    dt = float(dt1.mean())
    if dt <= 0 or float(np.ptp(dt1)) / dt > cfg.max_dt_rel_spread:
        res["cve_status"] = "unsupported_irregular_sampling"
        return res
    sq = float(np.mean(np.concatenate([dx[one] ** 2, dy[one] ** 2])))
    cov = float(np.mean(np.concatenate([dx[:-1][pair] * dx[1:][pair], dy[:-1][pair] * dy[1:][pair]])))
    d_hat = sq / (2.0 * dt) + cov / dt
    s2_hat = -cov
    res["cve_D"] = d_hat
    res["cve_sigma2"] = s2_hat
    if not (d_hat > 0 and s2_hat > 0):
        res["cve_status"] = "nonpositive_estimate"
        return res
    res["cve_reduced_noise"] = s2_hat / (d_hat * dt)  # dimensionless x = s^2 / (D dt)
    res["cve_status"] = "ok"
    return res


def extract_quality(observations: pd.DataFrame, config: QualityConfig | None = None) -> pd.DataFrame:
    """Quality diagnostics for every track; reads only the observable columns."""
    missing = [c for c in OBSERVABLE_COLUMNS if c not in observations.columns]
    if missing:
        raise ValueError(f"observations lack required columns {missing} (time is never inferred).")
    obs = observations[list(OBSERVABLE_COLUMNS)].sort_values(["track_id", "frame"], kind="mergesort")
    rows = []
    for tid, g in obs.groupby("track_id", sort=True):
        row = track_quality(g["frame"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy(), g["time"].to_numpy(), config)
        rows.append({"track_id": tid, **row})
    return pd.DataFrame(rows)
