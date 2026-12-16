"""Evaluation, classical baseline comparison, and experiment tracking."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.baselines.classical_ml import (
    build_random_forest_baseline,
    build_svm_baseline,
    select_observable_features,
)
from src.baselines.evaluation import (
    ClassificationEvaluation,
    build_comparison_table,
    evaluate_classification_predictions,
)
from src.deep_learning.config import (
    INDEX_TO_CLASS,
    MOTION_CLASSES,
    SequenceConfig,
    TemporalCNNConfig,
    TrainingConfig,
)
from src.deep_learning.dataset import SequenceSplits, TrajectorySequenceDataset
from src.deep_learning.models import TORCH_AVAILABLE, TemporalCNN, require_torch
from src.deep_learning.preprocessing import SequenceScaler
from src.deep_learning.training import make_dataloader, resolve_device

if TORCH_AVAILABLE:
    import torch


def predict_temporal_cnn(
    model: TemporalCNN,
    dataset: TrajectorySequenceDataset,
    *,
    batch_size: int = 32,
    device: str = "cpu",
) -> tuple[list[str], np.ndarray]:
    """Run inference with a trained TemporalCNN on a sequence dataset."""
    require_torch()
    if len(dataset) == 0:
        raise ValueError("Cannot predict on an empty dataset.")

    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    model.eval()

    loader = make_dataloader(dataset, batch_size=batch_size, shuffle=False)
    probs_batches: list[np.ndarray] = []

    with torch.no_grad():
        for x_batch, mask_batch, _, _ in loader:
            logits = model(x_batch.to(resolved_device), mask_batch.to(resolved_device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_batches.append(probs)

    prob_matrix = np.vstack(probs_batches)
    pred_indices = np.argmax(prob_matrix, axis=1)
    pred_labels = [INDEX_TO_CLASS[int(idx)] for idx in pred_indices]
    return pred_labels, prob_matrix


def evaluate_temporal_cnn(
    model: TemporalCNN,
    dataset: TrajectorySequenceDataset,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    model_name: str = "temporal_cnn",
    labels: Sequence[str] | None = None,
) -> ClassificationEvaluation:
    """Evaluate a TemporalCNN using the Phase 3 classification metrics suite."""
    pred_labels, _ = predict_temporal_cnn(
        model, dataset, batch_size=batch_size, device=device
    )
    eval_labels = list(labels) if labels is not None else list(MOTION_CLASSES)
    return evaluate_classification_predictions(
        dataset.labels,
        pred_labels,
        model_name=model_name,
        labels=eval_labels,
    )


def compare_cnn_with_classical_baselines(
    cnn_evaluation: ClassificationEvaluation,
    features_df: pd.DataFrame,
    labels_by_track: dict[Any, str] | pd.Series,
    splits: SequenceSplits,
    *,
    random_state: int = 42,
) -> tuple[dict[str, ClassificationEvaluation], pd.DataFrame]:
    """Compare Temporal CNN against Random Forest and SVM on the exact same test tracks.

    Classical baselines are fitted strictly on ``splits.train_track_ids`` and
    evaluated on ``splits.test_track_ids``, guaranteeing zero track leakage.
    """
    if "track_id" not in features_df.columns:
        raise ValueError("features_df must contain a 'track_id' column.")

    train_set = set(splits.train_track_ids)
    test_set = set(splits.test_track_ids)
    if not train_set.isdisjoint(test_set):
        raise ValueError("Train and test track_ids must be disjoint.")

    feature_cols = select_observable_features(features_df)
    indexed = features_df.set_index("track_id", drop=False)

    train_ids_ordered = [tid for tid in splits.train_track_ids if tid in indexed.index]
    test_ids_ordered = [tid for tid in splits.test_track_ids if tid in indexed.index]

    X_train = indexed.loc[train_ids_ordered, feature_cols]
    X_test = indexed.loc[test_ids_ordered, feature_cols]

    if isinstance(labels_by_track, pd.Series):
        label_lookup = labels_by_track.to_dict()
    else:
        label_lookup = labels_by_track

    y_train = [label_lookup[tid] for tid in train_ids_ordered]
    y_test = [label_lookup[tid] for tid in test_ids_ordered]

    rf = build_random_forest_baseline(
        random_state=random_state, feature_columns=feature_cols
    ).fit(X_train, y_train)
    svm = build_svm_baseline(
        random_state=random_state, feature_columns=feature_cols
    ).fit(X_train, y_train)

    evaluations: dict[str, ClassificationEvaluation] = {
        cnn_evaluation.model_name: cnn_evaluation,
        "random_forest": evaluate_classification_predictions(
            y_test,
            rf.predict(X_test),
            model_name="random_forest",
            labels=list(MOTION_CLASSES),
        ),
        "svm_rbf": evaluate_classification_predictions(
            y_test,
            svm.predict(X_test),
            model_name="svm_rbf",
            labels=list(MOTION_CLASSES),
        ),
    }
    return evaluations, build_comparison_table(evaluations)


def _evaluation_to_json_dict(ev: ClassificationEvaluation) -> dict[str, Any]:
    """Convert a ClassificationEvaluation object into a JSON-serializable dict."""
    return {
        "model_name": ev.model_name,
        "num_samples": ev.num_samples,
        "accuracy": ev.accuracy,
        "balanced_accuracy": ev.balanced_accuracy,
        "macro_f1": ev.macro_f1,
        "class_distribution": ev.class_distribution,
        "per_class_metrics": ev.per_class_metrics.to_dict(orient="records"),
        "confusion_matrix": ev.confusion_matrix.to_dict(),
    }


def _json_safe_track_id(tid: Any) -> int | str:
    """Convert NumPy integer track IDs to standard Python primitives for JSON."""
    if isinstance(tid, np.integer):
        return int(tid)
    return tid if isinstance(tid, (int, str)) else str(tid)


def save_experiment_artifacts(
    experiment_dir: str | Path,
    *,
    sequence_config: SequenceConfig,
    model_config: TemporalCNNConfig,
    training_config: TrainingConfig,
    scaler: SequenceScaler,
    splits: SequenceSplits,
    history: Sequence[dict[str, float]],
    best_epoch: int,
    best_val_loss: float,
    best_val_accuracy: float,
    test_evaluation: ClassificationEvaluation,
    best_state_dict: dict[str, Any] | None = None,
    comparison_table: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Persist configuration, normalization, splits, history, metrics, and checkpoint."""
    out_dir = Path(experiment_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    config_path = out_dir / "config.json"
    config_payload = {
        "seed": training_config.seed,
        "sequence_config": asdict(sequence_config),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
    }
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    saved["config_json"] = config_path

    class_map_path = out_dir / "class_mapping.json"
    class_map_path.write_text(
        json.dumps(splits.train.class_to_index, indent=2), encoding="utf-8"
    )
    saved["class_mapping_json"] = class_map_path

    norm_path = out_dir / "normalization_params.json"
    norm_path.write_text(json.dumps(scaler.to_dict(), indent=2), encoding="utf-8")
    saved["normalization_json"] = norm_path

    partitions_path = out_dir / "partition_track_ids.json"
    partitions_payload = {
        "was_stratified": splits.was_stratified,
        "train_track_ids": [_json_safe_track_id(t) for t in splits.train_track_ids],
        "val_track_ids": [_json_safe_track_id(t) for t in splits.val_track_ids],
        "test_track_ids": [_json_safe_track_id(t) for t in splits.test_track_ids],
    }
    partitions_path.write_text(
        json.dumps(partitions_payload, indent=2), encoding="utf-8"
    )
    saved["partitions_json"] = partitions_path

    history_json_path = out_dir / "training_history.json"
    history_json_path.write_text(json.dumps(list(history), indent=2), encoding="utf-8")
    saved["training_history_json"] = history_json_path

    history_csv_path = out_dir / "training_history.csv"
    pd.DataFrame(history).to_csv(history_csv_path, index=False)
    saved["training_history_csv"] = history_csv_path

    val_path = out_dir / "validation_results.json"
    val_payload = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_accuracy": best_val_accuracy,
    }
    val_path.write_text(json.dumps(val_payload, indent=2), encoding="utf-8")
    saved["validation_results_json"] = val_path

    test_json_path = out_dir / "test_metrics.json"
    test_json_path.write_text(
        json.dumps(_evaluation_to_json_dict(test_evaluation), indent=2),
        encoding="utf-8",
    )
    saved["test_metrics_json"] = test_json_path

    per_class_path = out_dir / "test_per_class_metrics.csv"
    test_evaluation.per_class_metrics.to_csv(per_class_path, index=False)
    saved["test_per_class_csv"] = per_class_path

    cm_path = out_dir / "test_confusion_matrix.csv"
    test_evaluation.confusion_matrix.to_csv(cm_path)
    saved["test_confusion_matrix_csv"] = cm_path

    if comparison_table is not None:
        cmp_path = out_dir / "baseline_comparison.csv"
        comparison_table.to_csv(cmp_path, index=False)
        saved["baseline_comparison_csv"] = cmp_path

    if best_state_dict is not None and TORCH_AVAILABLE:
        ckpt_path = out_dir / "best_model.pt"
        torch.save(
            {
                "epoch": best_epoch,
                "val_loss": best_val_loss,
                "val_accuracy": best_val_accuracy,
                "model_state_dict": best_state_dict,
                "model_config": asdict(model_config),
            },
            ckpt_path,
        )
        saved["checkpoint_pt"] = ckpt_path

    return saved
