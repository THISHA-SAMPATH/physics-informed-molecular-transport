"""Statistical and classical machine-learning baselines for SPT trajectories (Phase 3)."""

from src.baselines.classical_ml import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    ClassicalMotionBaseline,
    TrajectorySplit,
    build_random_forest_baseline,
    build_svm_baseline,
    select_observable_features,
    split_trajectories_train_test,
)
from src.baselines.evaluation import (
    BenchmarkReport,
    ClassificationEvaluation,
    build_comparison_table,
    evaluate_classification_predictions,
    evaluate_domain_shift_generalization,
    run_trajectory_split_benchmark,
)
from src.baselines.rules import (
    CATEGORY_ANOMALOUS_AMBIGUOUS,
    CATEGORY_BROWNIAN_LIKE,
    CATEGORY_CONFINED_LIKE,
    CATEGORY_DIRECTED_LIKE,
    COARSE_MOTION_CATEGORIES,
    MOTION_TO_COARSE_CATEGORY,
    RULE_BASELINE_DISCLAIMER,
    RuleThresholds,
    classify_track_rule_based,
    classify_trajectories_rule_based,
    map_ground_truth_to_coarse_category,
)

__all__ = [
    "BenchmarkReport",
    "CATEGORY_ANOMALOUS_AMBIGUOUS",
    "CATEGORY_BROWNIAN_LIKE",
    "CATEGORY_CONFINED_LIKE",
    "CATEGORY_DIRECTED_LIKE",
    "COARSE_MOTION_CATEGORIES",
    "ClassificationEvaluation",
    "ClassicalMotionBaseline",
    "FORBIDDEN_LEAKAGE_COLUMNS",
    "MOTION_TO_COARSE_CATEGORY",
    "RULE_BASELINE_DISCLAIMER",
    "RuleThresholds",
    "TrajectorySplit",
    "build_comparison_table",
    "build_random_forest_baseline",
    "build_svm_baseline",
    "classify_track_rule_based",
    "classify_trajectories_rule_based",
    "evaluate_classification_predictions",
    "evaluate_domain_shift_generalization",
    "map_ground_truth_to_coarse_category",
    "run_trajectory_split_benchmark",
    "select_observable_features",
    "split_trajectories_train_test",
]
