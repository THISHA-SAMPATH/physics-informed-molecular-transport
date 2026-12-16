"""Evaluation metrics and leakage-safe benchmark helpers for baseline classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.baselines.classical_ml import (
    ClassicalMotionBaseline,
    TrajectorySplit,
    build_random_forest_baseline,
    build_svm_baseline,
    split_trajectories_train_test,
)
from src.baselines.rules import (
    COARSE_MOTION_CATEGORIES,
    RuleThresholds,
    classify_trajectories_rule_based,
    map_ground_truth_to_coarse_category,
)


@dataclass(frozen=True)
class ClassificationEvaluation:
    """Structured classification metrics including class-wise scores and confusion matrix."""

    model_name: str
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class_metrics: pd.DataFrame
    confusion_matrix: pd.DataFrame
    class_distribution: dict[str, int]
    num_samples: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Comparison across rule-based and classical ML baselines on a trajectory split."""

    split: TrajectorySplit
    evaluations: dict[str, ClassificationEvaluation]
    comparison_table: pd.DataFrame
    trained_models: dict[str, ClassicalMotionBaseline]


def evaluate_classification_predictions(
    y_true: Sequence[str] | pd.Series | np.ndarray,
    y_pred: Sequence[str] | pd.Series | np.ndarray,
    *,
    model_name: str,
    labels: Sequence[str] | None = None,
) -> ClassificationEvaluation:
    """Compute per-class precision/recall/F1, macro-F1, balanced accuracy, and confusion matrix."""
    y_true_arr = np.asarray(list(y_true), dtype=object)
    y_pred_arr = np.asarray(list(y_pred), dtype=object)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot evaluate empty predictions.")

    if labels is None:
        ordered_labels = sorted(
            set(y_true_arr.tolist()) | set(y_pred_arr.tolist()),
            key=str,
        )
    else:
        ordered_labels = list(labels)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=ordered_labels,
        zero_division=0,
    )
    per_class_df = pd.DataFrame(
        {
            "class": ordered_labels,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=ordered_labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true:{lbl}" for lbl in ordered_labels],
        columns=[f"pred:{lbl}" for lbl in ordered_labels],
    )

    counts = pd.Series(y_true_arr).value_counts().to_dict()
    class_dist = {str(k): int(v) for k, v in counts.items()}

    return ClassificationEvaluation(
        model_name=model_name,
        accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
        balanced_accuracy=float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        macro_f1=float(
            f1_score(
                y_true_arr,
                y_pred_arr,
                labels=ordered_labels,
                average="macro",
                zero_division=0,
            )
        ),
        per_class_metrics=per_class_df,
        confusion_matrix=cm_df,
        class_distribution=class_dist,
        num_samples=int(len(y_true_arr)),
    )


def build_comparison_table(
    evaluations: Mapping[str, ClassificationEvaluation],
) -> pd.DataFrame:
    """Create a concise summary DataFrame comparing multiple evaluated models."""
    rows = [
        {
            "model": ev.model_name,
            "num_samples": ev.num_samples,
            "accuracy": ev.accuracy,
            "balanced_accuracy": ev.balanced_accuracy,
            "macro_f1": ev.macro_f1,
        }
        for ev in evaluations.values()
    ]
    return pd.DataFrame(rows)


def run_trajectory_split_benchmark(
    features_df: pd.DataFrame,
    labels: pd.Series | Sequence[str],
    *,
    track_ids: pd.Series | Sequence[object] | None = None,
    feature_columns: Sequence[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    stratify: bool = True,
    rule_thresholds: RuleThresholds | None = None,
    include_rule_baseline: bool = True,
    map_labels_for_rules: bool = True,
) -> BenchmarkReport:
    """Split by trajectory and evaluate Random Forest, SVM, and Rule-Based baselines."""
    split = split_trajectories_train_test(
        features_df,
        labels,
        track_ids=track_ids,
        feature_columns=feature_columns,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    rf = build_random_forest_baseline(
        random_state=random_state,
        feature_columns=list(split.X_train.columns),
    ).fit(split.X_train, split.y_train)

    svm = build_svm_baseline(
        random_state=random_state,
        feature_columns=list(split.X_train.columns),
    ).fit(split.X_train, split.y_train)

    trained_models = {
        "random_forest": rf,
        "svm_rbf": svm,
    }

    evaluations: dict[str, ClassificationEvaluation] = {}
    all_labels = sorted(set(split.y_train.tolist()) | set(split.y_test.tolist()), key=str)

    for model_key, model in trained_models.items():
        preds = model.predict(split.X_test)
        evaluations[model_key] = evaluate_classification_predictions(
            split.y_test,
            preds,
            model_name=model_key,
            labels=all_labels,
        )

    if include_rule_baseline:
        rule_preds = classify_trajectories_rule_based(
            split.X_test, thresholds=rule_thresholds
        )
        if map_labels_for_rules:
            coarse_true = [
                lbl
                if lbl in COARSE_MOTION_CATEGORIES
                else map_ground_truth_to_coarse_category(str(lbl))
                for lbl in split.y_test.tolist()
            ]
            rule_eval_labels = list(COARSE_MOTION_CATEGORIES)
        else:
            coarse_true = split.y_test.tolist()
            rule_eval_labels = sorted(
                set(coarse_true) | set(rule_preds.tolist()), key=str
            )

        evaluations["rule_based_coarse"] = evaluate_classification_predictions(
            coarse_true,
            rule_preds.tolist(),
            model_name="rule_based_coarse",
            labels=rule_eval_labels,
        )

    comparison = build_comparison_table(evaluations)
    return BenchmarkReport(
        split=split,
        evaluations=evaluations,
        comparison_table=comparison,
        trained_models=trained_models,
    )


def evaluate_domain_shift_generalization(
    trained_models: Mapping[str, ClassicalMotionBaseline],
    shifted_features_df: pd.DataFrame,
    shifted_labels: pd.Series | Sequence[str],
    *,
    train_track_ids: Sequence[object] | None = None,
    shifted_track_ids: Sequence[object] | None = None,
    include_rule_baseline: bool = True,
    rule_thresholds: RuleThresholds | None = None,
    map_labels_for_rules: bool = True,
) -> dict[str, ClassificationEvaluation]:
    """Evaluate trained baselines on an independent out-of-distribution parameter set."""
    if train_track_ids is not None:
        if shifted_track_ids is not None:
            test_ids = set(shifted_track_ids)
        elif "track_id" in shifted_features_df.columns:
            test_ids = set(shifted_features_df["track_id"].tolist())
        else:
            test_ids = set()

        overlap = set(train_track_ids) & test_ids
        if overlap:
            raise ValueError(
                f"Detected {len(overlap)} overlapping track_id(s) between training "
                "and shifted evaluation sets."
            )

    y_true = list(shifted_labels)
    evaluations: dict[str, ClassificationEvaluation] = {}

    for name, model in trained_models.items():
        preds = model.predict(shifted_features_df)
        eval_labels = sorted(set(y_true) | set(preds.tolist()), key=str)
        evaluations[name] = evaluate_classification_predictions(
            y_true,
            preds,
            model_name=f"{name}_shifted",
            labels=eval_labels,
        )

    if include_rule_baseline:
        rule_preds = classify_trajectories_rule_based(
            shifted_features_df, thresholds=rule_thresholds
        )
        if map_labels_for_rules:
            coarse_true = [
                lbl
                if lbl in COARSE_MOTION_CATEGORIES
                else map_ground_truth_to_coarse_category(str(lbl))
                for lbl in y_true
            ]
            rule_labels = list(COARSE_MOTION_CATEGORIES)
        else:
            coarse_true = y_true
            rule_labels = sorted(set(coarse_true) | set(rule_preds.tolist()), key=str)

        evaluations["rule_based_coarse_shifted"] = evaluate_classification_predictions(
            coarse_true,
            rule_preds.tolist(),
            model_name="rule_based_coarse_shifted",
            labels=rule_labels,
        )

    return evaluations
