"""Phase 3.2: Fisher SE(log D) evaluated at fitted versus oracle parameter points.

Diagnostic only. Oracle points use simulator ground truth and must never be used
as operational predictors.

Everything delegates to ``src.reliability.identifiability.assess_fit``, so the
Fisher formulas, parameterisation (log D, log sigma, log kappa; linear v and a),
singular-matrix handling and bounds are exactly those of Milestone 3. The only
thing that changes between variants is the parameter point:

* ``fitted``:   (D_hat, nuisance_hat), reproducing the Milestone 3 value.
* ``oracle_D``: (D_true, nuisance_hat). Only D is changed.
* ``full_oracle``: (D_true, nuisance_true). Kept separate; nuisance_true is
  sigma (all models), v (directed; the Fisher matrix does not depend on v) and
  kappa, a (confined; a = x0 - c).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from src.physics.gaussian_models import MechanisticFitConfig, ModelFit, TrackIncrements
from src.reliability.identifiability import IdentifiabilityResult, assess_fit

BOUND_RTOL = 1e-9

MODEL_PARAM_KEYS = {
    "brownian": ("D", "sigma"),
    "directed": ("D", "sigma", "v"),
    "confined": ("D", "kappa", "sigma", "a"),
}


@dataclass(frozen=True)
class FisherPoint:
    variant: str
    status: str  # ok | invalid_parameters | outside_bounds
    se_log_d: float
    d_status: str | None
    d_conditional: bool | None
    matrix_status: str | None
    condition_number: float
    params: dict[str, Any]


def _scalars(params: dict[str, Any]) -> list[float]:
    out: list[float] = []
    for v in params.values():
        out.extend(v if isinstance(v, (tuple, list)) else [v])
    return [float(x) for x in out]


def _within_bounds(model: str, params: dict[str, Any], cfg: MechanisticFitConfig) -> bool:
    checks = [("D", cfg.d_bounds), ("sigma", cfg.sigma_bounds)]
    if model == "confined":
        checks.append(("kappa", cfg.kappa_bounds))
    # Fitted values come from exp(bound in log space) and can sit one rounding step outside
    # the bound; BOUND_RTOL absorbs only that (no value is altered).
    return all(b[0] * (1 - BOUND_RTOL) <= params[k] <= b[1] * (1 + BOUND_RTOL) for k, b in checks)


def evaluate_fisher_at(
    inc: TrackIncrements, model: str, params: dict[str, Any], variant: str,
    cfg: MechanisticFitConfig | None = None, converged: bool = True,
) -> FisherPoint:
    """Fisher SE(log D) at an explicit parameter point (no fitting, no clipping)."""
    cfg = cfg or MechanisticFitConfig()
    keys = MODEL_PARAM_KEYS[model]
    if set(params) != set(keys):
        raise ValueError(f"{model} needs parameters {keys}, got {sorted(params)}")
    vals = _scalars(params)
    if not all(math.isfinite(x) for x in vals) or params["D"] <= 0 or params["sigma"] <= 0 or (
            model == "confined" and params["kappa"] <= 0):
        return FisherPoint(variant, "invalid_parameters", math.nan, None, None, None, math.nan, dict(params))
    if not _within_bounds(model, params, cfg):
        # Do not clip: the Fisher matrix would describe a different point.
        return FisherPoint(variant, "outside_bounds", math.nan, None, None, None, math.nan, dict(params))
    # loglik only needs to be finite for assess_fit to treat the fit as usable.
    res: IdentifiabilityResult = assess_fit(inc, ModelFit(model, 0.0, len(keys), dict(params), converged, ""), cfg)
    d = res.parameters.get("D")
    return FisherPoint(variant, "ok", d.se if d else math.nan, d.status if d else None,
                       d.conditional if d else None, res.matrix_status, res.condition_number, dict(params))


def substitute_d(params: dict[str, Any], d_true: float) -> dict[str, Any]:
    """Oracle-D point: identical nuisance parameters, only D replaced."""
    out = dict(params)
    out["D"] = float(d_true)
    return out
