"""Single-factor observation perturbations and classification metrics.

Each perturbation changes exactly one property of the observed tracks and is
deterministic. Its random stream is derived from
``SeedSequence([base_seed, condition_code, track_id])``, so a track receives
the same perturbation whichever fold it falls in. Only observable columns
(``track_id``, ``frame``, ``x``, ``y``, ``time``) are produced. Ground truth is
used only by the metric functions, which receive labels separately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

OBSERVABLE_COLUMNS: tuple[str, ...] = ("track_id", "frame", "x", "y", "time")


def _track_rng(base_seed: int, condition_code: int, track_id: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(base_seed), int(condition_code), int(track_id)]))


def _check(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OBSERVABLE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"observations lack columns {missing}")
    return df[list(OBSERVABLE_COLUMNS)].sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)


def add_localization_noise(df: pd.DataFrame, sigma_add: float, *, base_seed: int, condition_code: int) -> pd.DataFrame:
    """Add independent N(0, sigma_add^2) noise to x and y (coordinate units).

    Total static noise becomes sqrt(sigma_0^2 + sigma_add^2). Nothing else changes.
    """
    if not (sigma_add >= 0.0 and math.isfinite(sigma_add)):
        raise ValueError("sigma_add must be finite and non-negative")
    out = _check(df).copy()
    for tid, idx in out.groupby("track_id", sort=True).groups.items():
        rng = _track_rng(base_seed, condition_code, tid)
        noise = rng.normal(0.0, sigma_add, size=(len(idx), 2))
        out.loc[idx, "x"] = out.loc[idx, "x"].to_numpy() + noise[:, 0]
        out.loc[idx, "y"] = out.loc[idx, "y"].to_numpy() + noise[:, 1]
    return out


def truncate_tracks(df: pd.DataFrame, n_keep: int) -> pd.DataFrame:
    """Keep only the first ``n_keep`` observations of every track (reduced count)."""
    if n_keep < 3:
        raise ValueError("n_keep must be >= 3")
    out = _check(df)
    return out.groupby("track_id", sort=True, group_keys=False).head(n_keep).reset_index(drop=True)


def drop_observations(df: pd.DataFrame, p_drop: float, *, base_seed: int, condition_code: int) -> pd.DataFrame:
    """Drop each interior observation independently with probability ``p_drop``.

    The first and last observations are always kept, and frame numbers and times
    are preserved, so the gaps are explicit. At least three observations remain.
    """
    if not (0.0 <= p_drop < 1.0):
        raise ValueError("p_drop must lie in [0, 1)")
    out = _check(df)
    keep_parts = []
    for tid, group in out.groupby("track_id", sort=True):
        rng = _track_rng(base_seed, condition_code, tid)
        n = len(group)
        keep = np.ones(n, dtype=bool)
        keep[1:-1] = rng.random(n - 2) >= p_drop
        if keep.sum() < 3:
            keep[1] = True
        keep_parts.append(group[keep])
    return pd.concat(keep_parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class: pd.DataFrame
    confusion: pd.DataFrame


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> ClassificationMetrics:
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0, average=None)
    per_class = pd.DataFrame({"label": labels, "precision": p, "recall": r, "f1": f, "support": s})
    cm = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=pd.Index(labels, name="true"),
        columns=pd.Index(labels, name="pred"),
    )
    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        per_class=per_class,
        confusion=cm,
    )


def multiclass_brier(y_true: Sequence[str], proba: np.ndarray, classes: Sequence[str]) -> float:
    """Mean over tracks of sum_c (p_c - 1[y = c])^2 (range 0-2; lower is better)."""
    classes = list(classes)
    onehot = np.zeros_like(proba, dtype=np.float64)
    for i, y in enumerate(y_true):
        onehot[i, classes.index(y)] = 1.0
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def bootstrap_mean_ci(
    values: np.ndarray, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI, resampling the first axis (tracks)."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(vals.mean()), float(lo), float(hi)
