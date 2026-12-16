"""Transparent rule-based baseline for coarse SPT motion categorization."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import pandas as pd

CATEGORY_BROWNIAN_LIKE = "brownian_like"
CATEGORY_DIRECTED_LIKE = "directed_like"
CATEGORY_CONFINED_LIKE = "confined_like"
CATEGORY_ANOMALOUS_AMBIGUOUS = "anomalous_or_ambiguous"

COARSE_MOTION_CATEGORIES: tuple[str, ...] = (
    CATEGORY_BROWNIAN_LIKE,
    CATEGORY_DIRECTED_LIKE,
    CATEGORY_CONFINED_LIKE,
    CATEGORY_ANOMALOUS_AMBIGUOUS,
)

MOTION_TO_COARSE_CATEGORY: dict[str, str] = {
    "brownian": CATEGORY_BROWNIAN_LIKE,
    "directed": CATEGORY_DIRECTED_LIKE,
    "confined": CATEGORY_CONFINED_LIKE,
    "subdiffusion_ctrw": CATEGORY_ANOMALOUS_AMBIGUOUS,
    "switching": CATEGORY_ANOMALOUS_AMBIGUOUS,
}

RULE_BASELINE_DISCLAIMER = (
    "Rule-based categories are approximate statistical summaries of trajectory "
    "kinematics and MSD scaling; they are not definitive physical mechanism proofs "
    "or biological interpretations."
)


@dataclass(frozen=True)
class RuleThresholds:
    """Configurable thresholds for coarse rule-based motion categorization."""

    min_observations_for_classification: int = 8
    min_r2_for_power_law: float = 0.5
    directed_min_alpha: float = 1.35
    directed_min_efficiency: float = 0.45
    directed_min_persistence: float = 0.25
    confined_max_alpha: float = 0.65
    confined_max_efficiency: float = 0.25
    confined_max_zero_step_fraction: float = 0.25
    brownian_alpha_min: float = 0.75
    brownian_alpha_max: float = 1.25
    brownian_max_efficiency: float = 0.45

    def __post_init__(self) -> None:
        if self.min_observations_for_classification < 2:
            raise ValueError("min_observations_for_classification must be >= 2.")
        if self.brownian_alpha_min >= self.brownian_alpha_max:
            raise ValueError("brownian_alpha_min must be < brownian_alpha_max.")
        if self.confined_max_alpha >= self.directed_min_alpha:
            raise ValueError("confined_max_alpha must be < directed_min_alpha.")


def map_ground_truth_to_coarse_category(motion_model: str) -> str:
    """Map a Phase 2 simulation motion_model string to a coarse rule category."""
    if motion_model not in MOTION_TO_COARSE_CATEGORY:
        return CATEGORY_ANOMALOUS_AMBIGUOUS
    return MOTION_TO_COARSE_CATEGORY[motion_model]


def classify_track_rule_based(
    features: Mapping[str, object],
    thresholds: RuleThresholds | None = None,
) -> str:
    """Assign an approximate coarse statistical motion category to one track."""
    cfg = thresholds or RuleThresholds()

    n_obs = float(features.get("num_observations", 0))
    alpha = float(features.get("anomalous_exponent_alpha", float("nan")))
    r2 = float(features.get("anomalous_fit_r2", float("nan")))
    efficiency = float(features.get("trajectory_efficiency", float("nan")))
    persistence = float(features.get("directional_persistence", float("nan")))
    zero_frac = float(features.get("zero_step_fraction", float("nan")))

    if (
        n_obs < cfg.min_observations_for_classification
        or not math.isfinite(alpha)
        or not math.isfinite(r2)
        or r2 < cfg.min_r2_for_power_law
    ):
        return CATEGORY_ANOMALOUS_AMBIGUOUS

    has_directed_geometry = (
        math.isfinite(efficiency) and efficiency >= cfg.directed_min_efficiency
    ) or (
        math.isfinite(persistence) and persistence >= cfg.directed_min_persistence
    )
    if alpha >= cfg.directed_min_alpha and has_directed_geometry:
        return CATEGORY_DIRECTED_LIKE

    low_zero_steps = (
        not math.isfinite(zero_frac) or zero_frac < cfg.confined_max_zero_step_fraction
    )
    if (
        alpha <= cfg.confined_max_alpha
        and math.isfinite(efficiency)
        and efficiency <= cfg.confined_max_efficiency
        and low_zero_steps
    ):
        return CATEGORY_CONFINED_LIKE

    if (
        cfg.brownian_alpha_min <= alpha <= cfg.brownian_alpha_max
        and (not math.isfinite(efficiency) or efficiency <= cfg.brownian_max_efficiency)
    ):
        return CATEGORY_BROWNIAN_LIKE

    return CATEGORY_ANOMALOUS_AMBIGUOUS


def classify_trajectories_rule_based(
    features_df: pd.DataFrame,
    thresholds: RuleThresholds | None = None,
) -> pd.Series:
    """Apply rule-based coarse categorization across a trajectory feature table."""
    cfg = thresholds or RuleThresholds()
    predictions = [
        classify_track_rule_based(row, cfg)
        for row in features_df.to_dict(orient="records")
    ]
    return pd.Series(predictions, index=features_df.index, name="rule_prediction")
