"""Phase 1 single-particle tracking (SPT) data loading, validation, analysis, and plots."""

from src.data.analysis import (
    TrackLengthStatistics,
    TrajectoryAnalysisSummary,
    compute_frame_displacements,
    compute_track_length_statistics,
    summarize_tracks,
    summarize_trajectories,
)
from src.data.loader import load_trajectory_csv
from src.data.schema import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    TrajectoryDataset,
    TrajectoryMetadata,
    TrajectoryValidationError,
    ValidationReport,
)
from src.data.validation import (
    detect_duplicate_observations,
    find_missing_frames,
    validate_trajectory_dataframe,
)
from src.data.visualization import (
    plot_displacement_vs_frame,
    plot_multiple_tracks,
    plot_xy_trajectory,
)

__all__ = [
    "OPTIONAL_COLUMNS",
    "REQUIRED_COLUMNS",
    "TrackLengthStatistics",
    "TrajectoryAnalysisSummary",
    "TrajectoryDataset",
    "TrajectoryMetadata",
    "TrajectoryValidationError",
    "ValidationReport",
    "compute_frame_displacements",
    "compute_track_length_statistics",
    "detect_duplicate_observations",
    "find_missing_frames",
    "load_trajectory_csv",
    "plot_displacement_vs_frame",
    "plot_multiple_tracks",
    "plot_xy_trajectory",
    "summarize_tracks",
    "summarize_trajectories",
    "validate_trajectory_dataframe",
]
