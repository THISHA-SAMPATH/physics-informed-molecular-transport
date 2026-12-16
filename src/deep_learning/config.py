"""Configuration dataclasses and class definitions for Phase 4 Temporal CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MOTION_CLASSES: tuple[str, ...] = (
    "brownian",
    "directed",
    "confined",
    "subdiffusion_ctrw",
    "switching",
)

CLASS_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(MOTION_CLASSES)
}
INDEX_TO_CLASS: dict[int, str] = {
    idx: name for idx, name in enumerate(MOTION_CLASSES)
}


@dataclass(frozen=True)
class SequenceConfig:
    """Configuration for converting observed trajectories to step sequences."""

    include_time_delta: bool = False
    handle_frame_gaps: Literal["mask", "reject"] = "mask"
    min_sequence_steps: int = 1

    def __post_init__(self) -> None:
        if self.handle_frame_gaps not in ("mask", "reject"):
            raise ValueError(
                f"handle_frame_gaps must be 'mask' or 'reject', got {self.handle_frame_gaps!r}."
            )
        if self.min_sequence_steps < 1:
            raise ValueError(
                f"min_sequence_steps must be >= 1, got {self.min_sequence_steps}."
            )

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Ordered observable input channel names."""
        if self.include_time_delta:
            return ("dx", "dy", "step_magnitude", "dt")
        return ("dx", "dy", "step_magnitude")

    @property
    def num_channels(self) -> int:
        """Number of observable input channels per time step."""
        return len(self.channel_names)


@dataclass(frozen=True)
class TemporalCNNConfig:
    """Architecture hyperparameters for the compact 1D Temporal CNN."""

    in_channels: int = 3
    num_classes: int = len(MOTION_CLASSES)
    conv_channels: tuple[int, ...] = (32, 64)
    kernel_sizes: tuple[int, ...] = (3, 3)
    dropout: float = 0.2
    use_batch_norm: bool = True
    hidden_dim: int = 64

    def __post_init__(self) -> None:
        if self.in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {self.in_channels}.")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}.")
        if not self.conv_channels:
            raise ValueError("conv_channels must contain at least one conv layer width.")
        if any(c < 1 for c in self.conv_channels):
            raise ValueError("All conv_channels entries must be >= 1.")

        if isinstance(self.kernel_sizes, int):
            kernels = tuple(self.kernel_sizes for _ in self.conv_channels)
            object.__setattr__(self, "kernel_sizes", kernels)
        else:
            kernels = tuple(self.kernel_sizes)
            object.__setattr__(self, "kernel_sizes", kernels)

        if len(kernels) != len(self.conv_channels):
            raise ValueError(
                f"kernel_sizes length ({len(kernels)}) must match "
                f"conv_channels length ({len(self.conv_channels)})."
            )
        if any(k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError(
                "Each kernel size must be a positive odd integer for symmetric padding."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must lie in [0.0, 1.0), got {self.dropout}.")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}.")


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization, early stopping, and device settings for Temporal CNN training."""

    learning_rate: float = 1e-3
    batch_size: int = 16
    max_epochs: int = 50
    early_stopping_patience: int = 8
    min_delta: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}.")
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be >= 1, got {self.early_stopping_patience}."
            )
        if self.min_delta < 0.0:
            raise ValueError(f"min_delta must be >= 0, got {self.min_delta}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}.")
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError(
                f"device must be 'cpu', 'cuda', or 'auto', got {self.device!r}."
            )
