"""Noise-aware mechanistic likelihood features (MLF) for trajectory classification.

For each track, the five mechanistic models (M1 Brownian, M2 directed,
M3 OU/confined, M4 diffusive<->directed switching HMM, M5 intermittent HMM)
are fitted by maximum likelihood, and only **dimensionless** statistics are
returned as classifier features (``MLF_FEATURE_COLUMNS``). Absolute scales
(D, sigma, v) are kept in ``diag_*`` diagnostic columns, which must never be
used as classifier inputs.

Only observable columns (``track_id``, ``frame``, ``x``, ``y``, ``time``) are
read. No ground-truth field is accessed. See
``docs/milestone2/02_method_specification.md``.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.physics.gaussian_models import (
    MechanisticFitConfig,
    MechanisticInputError,
    ModelFit,
    TrackIncrements,
    fit_brownian,
    fit_confined,
    fit_directed,
    increments_from_track,
)
from src.physics.hmm_models import fit_iid_brownian, fit_intermittent, fit_switching

LOG_FEATURE_CLIP: tuple[float, float] = (-4.0, 4.0)
"""All log10 ratio features are clipped to this range (bounds make extremes unresolvable)."""

MODEL_TO_CLASS: dict[str, str] = {
    "brownian": "brownian",
    "directed": "directed",
    "confined": "confined",
    "switching": "switching",
    "intermittent": "subdiffusion_ctrw",
}
MODEL_ORDER: tuple[str, ...] = tuple(MODEL_TO_CLASS)

MLF_FEATURE_COLUMNS: tuple[str, ...] = (
    "mlf_dll_directed",
    "mlf_dll_confined",
    "mlf_dll_switching",
    "mlf_dll_intermittent",
    "mlf_dbic_best_minus_brownian",
    "mlf_noise_ratio",
    "mlf_peclet",
    "mlf_kappa_T",
    "mlf_sw_directed_fraction",
    "mlf_sw_transition_rate",
    "mlf_sw_peclet",
    "mlf_sw_diffusivity_ratio",
    "mlf_int_immobile_fraction",
    "mlf_int_variance_ratio",
    "mlf_num_increments",
)
OBSERVABLE_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")


@dataclass(frozen=True)
class TrackFits:
    track_id: Any
    increments: TrackIncrements
    fits: dict[str, ModelFit]
    iid_reference: ModelFit  # M1-iid, the reference for the approximate HMMs
    switching_posterior: np.ndarray  # P(directed state) per increment (M4)
    switching_expected_transitions: float
    intermittent_posterior_mobile: np.ndarray

    @property
    def n_scalar(self) -> int:
        return 2 * self.increments.m

    def effective_loglik(self, name: str) -> tuple[float, int]:
        """Log-likelihood and parameter count on a common scale for model comparison.

        Exact models (M1-M3) are used as they are. For an approximate HMM (M4, M5)
        the likelihood ratio against M1-iid (same approximation) is transferred
        onto the exact Brownian likelihood:
        l_eff = l_M1 + (l_M - l_M1iid), k_eff = k_M1 + (k_M - k_M1iid).
        """
        fit = self.fits[name]
        if name in ("switching", "intermittent"):
            m1 = self.fits["brownian"]
            ref = self.iid_reference
            return m1.loglik + (fit.loglik - ref.loglik), m1.n_params + (fit.n_params - ref.n_params)
        return fit.loglik, fit.n_params

    def bic(self) -> dict[str, float]:
        out = {}
        for name in self.fits:
            ll, k = self.effective_loglik(name)
            out[name] = -2.0 * ll + k * math.log(self.n_scalar)
        return out

    def bic_prediction(self) -> str:
        """Pure mechanistic selection: class of the minimum-BIC model."""
        bics = self.bic()
        return MODEL_TO_CLASS[min(MODEL_ORDER, key=lambda name: bics[name])]


def fit_track(
    track_id: Any,
    frames: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    config: MechanisticFitConfig | None = None,
) -> TrackFits:
    """Fit all five mechanistic models to one track (deterministic)."""
    cfg = config or MechanisticFitConfig()
    inc = increments_from_track(frames, x, y, times, min_observations=cfg.min_observations)
    m1 = fit_brownian(inc, cfg)
    m2 = fit_directed(inc, cfg)
    m3 = fit_confined(inc, cfg)
    sigma_hat = m2.params["sigma"] if cfg.noise_aware else cfg.sigma_bounds[0]
    iid = fit_iid_brownian(inc, cfg, sigma_hat=sigma_hat)
    m4, fb4 = fit_switching(inc, cfg, sigma_hat=sigma_hat, d_start=iid.params["D"], v_start=m2.params["v"])
    m5, fb5 = fit_intermittent(inc, cfg, sigma_hat=sigma_hat)
    # M4 nests M1-iid exactly (D0 = D1, v = 0), so a lower optimum can only be an
    # optimizer failure: clamp it and flag it. M5 does NOT nest M1-iid exactly
    # (fixed immobile variance and a uniform initial state cost up to ln 2), so it
    # is never clamped.
    if m4.loglik < iid.loglik:
        m4 = ModelFit(m4.model, iid.loglik, m4.n_params, m4.params, False, "clamped to nested M1-iid optimum")
    return TrackFits(
        track_id=track_id,
        increments=inc,
        fits={"brownian": m1, "directed": m2, "confined": m3, "switching": m4, "intermittent": m5},
        iid_reference=iid,
        switching_posterior=fb4.posterior_state1,
        switching_expected_transitions=fb4.expected_transitions,
        intermittent_posterior_mobile=fb5.posterior_state1,
    )


def _log10_ratio(num: float, den: float) -> float:
    """log10(num/den) clipped to ``LOG_FEATURE_CLIP``; NaN if undefined."""
    if not (num >= 0.0 and den > 0.0 and math.isfinite(num) and math.isfinite(den)):
        return math.nan
    if num == 0.0:
        return LOG_FEATURE_CLIP[0]
    return float(min(max(math.log10(num / den), LOG_FEATURE_CLIP[0]), LOG_FEATURE_CLIP[1]))


def features_from_fits(tf: TrackFits) -> dict[str, Any]:
    """Dimensionless MLF features plus ``diag_*`` diagnostics (not features)."""
    inc = tf.increments
    m = inc.m
    dbar = inc.mean_frame_interval
    f = tf.fits
    ll1 = f["brownian"].loglik
    ll_iid = tf.iid_reference.loglik
    bics = tf.bic()
    m1, m2, m3, m4, m5 = (f[name] for name in MODEL_ORDER)
    v2 = m2.params["v"]
    v4 = m4.params["v"]
    sig_p = m4.params["sigma_plugin"]
    row: dict[str, Any] = {
        "track_id": tf.track_id,
        "mlf_dll_directed": (m2.loglik - ll1) / m,
        "mlf_dll_confined": (m3.loglik - ll1) / m,
        # Approximate HMMs are compared with M1-iid under the same approximation.
        "mlf_dll_switching": (m4.loglik - ll_iid) / m,
        "mlf_dll_intermittent": (m5.loglik - ll_iid) / m,
        "mlf_dbic_best_minus_brownian": (min(bics.values()) - bics["brownian"]) / m,
        "mlf_noise_ratio": _log10_ratio(m1.params["sigma"] ** 2, m1.params["D"] * dbar),
        "mlf_peclet": _log10_ratio((v2[0] ** 2 + v2[1] ** 2) * dbar, 2.0 * m2.params["D"]),
        "mlf_kappa_T": _log10_ratio(m3.params["kappa"] * inc.duration, 1.0),  # dimensionless
        "mlf_sw_directed_fraction": float(np.nanmean(tf.switching_posterior)),
        "mlf_sw_transition_rate": tf.switching_expected_transitions / max(m - 1, 1),
        "mlf_sw_peclet": _log10_ratio(
            (v4[0] ** 2 + v4[1] ** 2) * dbar, 2.0 * m4.params["D1"] + 2.0 * sig_p**2 / dbar
        ),
        "mlf_sw_diffusivity_ratio": _log10_ratio(m4.params["D1"], m4.params["D0"]),
        "mlf_int_immobile_fraction": float(1.0 - np.nanmean(tf.intermittent_posterior_mobile)),
        "mlf_int_variance_ratio": _log10_ratio(m5.params["q"], 2.0 * sig_p**2),
        "mlf_num_increments": m,
        "diag_bic_prediction": tf.bic_prediction(),
        "diag_D_brownian": m1.params["D"],
        "diag_sigma_brownian": m1.params["sigma"],
        "diag_sigma_directed": m2.params["sigma"],
        "diag_speed_directed": math.hypot(*v2),
        "diag_kappa": m3.params["kappa"],
        "diag_all_converged": all(fit.converged for fit in f.values()),
    }
    for name in MODEL_ORDER:
        row[f"diag_bic_{name}"] = bics[name]
    return row


def _process_track(args: tuple) -> dict[str, Any]:
    track_id, frames, x, y, times, cfg = args
    try:
        return features_from_fits(fit_track(track_id, frames, x, y, times, cfg))
    except MechanisticInputError as exc:
        row: dict[str, Any] = {"track_id": track_id, "diag_error": str(exc)}
        row.update({col: math.nan for col in MLF_FEATURE_COLUMNS})
        return row


def _track_arrays(df: pd.DataFrame) -> Iterable[tuple]:
    missing = [c for c in OBSERVABLE_COLUMNS if c not in df.columns]
    if missing:
        raise MechanisticInputError(f"observations lack required columns {missing} (time is never inferred).")
    ordered = df.sort_values(["track_id", "frame"], kind="mergesort")
    for track_id, group in ordered.groupby("track_id", sort=True):
        yield (
            track_id,
            group["frame"].to_numpy(np.int64),
            group["x"].to_numpy(np.float64),
            group["y"].to_numpy(np.float64),
            group["time"].to_numpy(np.float64),
        )


def extract_mechanistic_features(
    observations: pd.DataFrame,
    config: MechanisticFitConfig | None = None,
    *,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Compute MLF features for every track (rows sorted by ``track_id``).

    Only ``track_id``, ``frame``, ``x``, ``y`` and ``time`` are read. The result
    is deterministic and independent of ``n_jobs``.
    """
    cfg = config or MechanisticFitConfig()
    missing = [c for c in OBSERVABLE_COLUMNS if c not in observations.columns]
    if missing:
        raise MechanisticInputError(f"observations lack required columns {missing} (time is never inferred).")
    tasks = [(*arrays, cfg) for arrays in _track_arrays(observations[list(OBSERVABLE_COLUMNS)])]
    if n_jobs <= 1:
        rows = [_process_track(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            rows = list(pool.map(_process_track, tasks, chunksize=4))
    out = pd.DataFrame(rows)
    for col in MLF_FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = math.nan
    return out.sort_values("track_id", kind="mergesort").reset_index(drop=True)
