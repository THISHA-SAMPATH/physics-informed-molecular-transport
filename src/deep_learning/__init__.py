"""Temporal deep-learning package for SPT motion classification (Phase 4)."""

from src.deep_learning.config import (
    CLASS_TO_INDEX,
    INDEX_TO_CLASS,
    MOTION_CLASSES,
    SequenceConfig,
    TemporalCNNConfig,
    TrainingConfig,
)
from src.deep_learning.dataset import (
    SequenceSplits,
    TrajectorySequenceDataset,
    TrajectorySequenceSample,
    build_trajectory_sequences,
    pad_sequence_batch,
    resolve_labels_by_track,
    split_sequences_train_val_test,
)
from src.deep_learning.evaluation import (
    compare_cnn_with_classical_baselines,
    evaluate_temporal_cnn,
    predict_temporal_cnn,
    save_experiment_artifacts,
)
from src.deep_learning.models import (
    PYTORCH_CPU_INSTALL_CMD,
    TORCH_AVAILABLE,
    TemporalCNN,
    build_temporal_cnn,
    count_trainable_parameters,
    require_torch,
)
from src.deep_learning.preprocessing import SequenceScaler
from src.deep_learning.training import (
    TrainingResult,
    collate_trajectory_batch,
    make_dataloader,
    resolve_device,
    set_reproducible_seed,
    train_temporal_cnn,
)

__all__ = [
    "CLASS_TO_INDEX",
    "INDEX_TO_CLASS",
    "MOTION_CLASSES",
    "PYTORCH_CPU_INSTALL_CMD",
    "SequenceConfig",
    "SequenceScaler",
    "SequenceSplits",
    "TORCH_AVAILABLE",
    "TemporalCNN",
    "TemporalCNNConfig",
    "TrainingConfig",
    "TrainingResult",
    "TrajectorySequenceDataset",
    "TrajectorySequenceSample",
    "build_temporal_cnn",
    "build_trajectory_sequences",
    "collate_trajectory_batch",
    "compare_cnn_with_classical_baselines",
    "count_trainable_parameters",
    "evaluate_temporal_cnn",
    "make_dataloader",
    "pad_sequence_batch",
    "predict_temporal_cnn",
    "require_torch",
    "resolve_device",
    "resolve_labels_by_track",
    "save_experiment_artifacts",
    "set_reproducible_seed",
    "split_sequences_train_val_test",
    "train_temporal_cnn",
]
