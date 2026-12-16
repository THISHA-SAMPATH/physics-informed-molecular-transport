"""Physics-based feature extraction and MSD analysis package (Phase 3)."""

from src.features.anomalous_diffusion import (
    AnomalousDiffusionResult,
    estimate_anomalous_diffusion,
)
from src.features.diffusion import (
    DiffusionEstimate,
    DiffusionEstimationError,
    estimate_diffusion_displacement,
    estimate_diffusion_msd_linear,
)
from src.features.directionality import (
    DirectionalityMetrics,
    compute_directionality_metrics,
    compute_trajectory_efficiency,
)
from src.features.feature_extraction import (
    OBSERVABLE_FEATURE_COLUMNS,
    extract_trajectory_features,
)
from src.features.msd import (
    MSDResult,
    compute_ensemble_msd,
    compute_time_averaged_msd,
    diagnose_msd,
    plot_msd,
)
from src.features.trajectory_features import (
    compute_radius_of_gyration,
    compute_single_track_kinematic_features,
)
from src.features.temporal_features import (
    LOCAL_WINDOW_FEATURE_NAMES,
    TEMPORAL_FEATURE_COLUMNS,
    TemporalWindowConfig,
    WINDOW_AGGREGATIONS,
    compute_single_track_temporal_features,
    extract_temporal_window_features,
)

__all__ = [
    "AnomalousDiffusionResult",
    "DiffusionEstimate",
    "DiffusionEstimationError",
    "DirectionalityMetrics",
    "LOCAL_WINDOW_FEATURE_NAMES",
    "MSDResult",
    "OBSERVABLE_FEATURE_COLUMNS",
    "TEMPORAL_FEATURE_COLUMNS",
    "TemporalWindowConfig",
    "WINDOW_AGGREGATIONS",
    "compute_directionality_metrics",
    "compute_ensemble_msd",
    "compute_radius_of_gyration",
    "compute_single_track_kinematic_features",
    "compute_single_track_temporal_features",
    "compute_time_averaged_msd",
    "compute_trajectory_efficiency",
    "diagnose_msd",
    "estimate_anomalous_diffusion",
    "estimate_diffusion_displacement",
    "estimate_diffusion_msd_linear",
    "extract_temporal_window_features",
    "extract_trajectory_features",
    "plot_msd",
]
