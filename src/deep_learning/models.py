"""Compact mask-aware 1D Temporal CNN architecture for SPT trajectories."""

from __future__ import annotations

from typing import Any

from src.deep_learning.config import TemporalCNNConfig

PYTORCH_CPU_INSTALL_CMD = (
    r".\.venv\Scripts\python.exe -m pip install torch "
    r"--index-url https://download.pytorch.org/whl/cpu"
)

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when PyTorch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def require_torch() -> Any:
    """Ensure PyTorch is available or raise an actionable CPU install message."""
    if not TORCH_AVAILABLE:
        raise ImportError(
            "PyTorch is required for TemporalCNN model construction and training, "
            "but 'torch' is not installed in the current environment.\n"
            "Install CPU-only PyTorch on Windows using:\n"
            f"    {PYTORCH_CPU_INSTALL_CMD}"
        )
    return torch


if TORCH_AVAILABLE:

    class TemporalCNN(nn.Module):
        """Lightweight 1D Temporal CNN with mask-aware temporal pooling.

        Processes padded trajectory step sequences ``(B, C, T)`` alongside an
        explicit boolean validity mask ``(B, T)`` so padded/gap positions never
        contaminate pooled trajectory representations.
        """

        def __init__(self, config: TemporalCNNConfig) -> None:
            super().__init__()
            self.config = config

            blocks: list[nn.Module] = []
            in_ch = config.in_channels
            for out_ch, k_size in zip(config.conv_channels, config.kernel_sizes):
                layers: list[nn.Module] = [
                    nn.Conv1d(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=k_size,
                        padding=k_size // 2,
                        bias=not config.use_batch_norm,
                    )
                ]
                if config.use_batch_norm:
                    layers.append(nn.BatchNorm1d(out_ch))
                layers.append(nn.ReLU())
                if config.dropout > 0.0:
                    layers.append(nn.Dropout(p=config.dropout))
                blocks.append(nn.Sequential(*layers))
                in_ch = out_ch

            self.conv_blocks = nn.ModuleList(blocks)

            head_layers: list[nn.Module] = [
                nn.Linear(2 * in_ch, config.hidden_dim),
                nn.ReLU(),
            ]
            if config.dropout > 0.0:
                head_layers.append(nn.Dropout(p=config.dropout))
            head_layers.append(nn.Linear(config.hidden_dim, config.num_classes))
            self.classifier = nn.Sequential(*head_layers)

        def forward(
            self,
            x: torch.Tensor,
            mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            """Compute 5-class logits for trajectory sequences ``x`` ``(B, C, T)``."""
            if x.ndim != 3:
                raise ValueError(
                    f"Expected input tensor of shape (B, C, T), got {tuple(x.shape)}."
                )

            if mask is None:
                mask_bool = torch.ones(
                    (x.shape[0], x.shape[2]), dtype=torch.bool, device=x.device
                )
            else:
                if mask.shape != (x.shape[0], x.shape[2]):
                    raise ValueError(
                        f"Expected mask shape {(x.shape[0], x.shape[2])}, "
                        f"got {tuple(mask.shape)}."
                    )
                mask_bool = mask.bool()

            mask_f = mask_bool.unsqueeze(1).to(dtype=x.dtype)
            h = x * mask_f

            for block in self.conv_blocks:
                h = block(h) * mask_f

            # Mask-aware global average + max pooling over the temporal dimension.
            valid_counts = mask_f.sum(dim=-1).clamp(min=1.0)
            mean_pool = (h * mask_f).sum(dim=-1) / valid_counts

            neg_fill = torch.finfo(h.dtype).min
            h_for_max = h.masked_fill(~mask_bool.unsqueeze(1), neg_fill)
            max_pool = h_for_max.max(dim=-1).values
            has_valid = (mask_bool.sum(dim=-1, keepdim=True) > 0).to(dtype=h.dtype)
            max_pool = max_pool * has_valid

            pooled = torch.cat([mean_pool, max_pool], dim=1)
            return self.classifier(pooled)

else:

    class TemporalCNN:  # type: ignore[no-redef]
        """Placeholder raising an informative ImportError when PyTorch is absent."""

        def __init__(self, config: TemporalCNNConfig) -> None:
            require_torch()


def build_temporal_cnn(config: TemporalCNNConfig | None = None) -> TemporalCNN:
    """Instantiate a TemporalCNN after verifying PyTorch availability."""
    require_torch()
    cfg = config or TemporalCNNConfig()
    return TemporalCNN(cfg)


def count_trainable_parameters(model: Any) -> int:
    """Return total number of trainable scalar parameters in a PyTorch model."""
    require_torch()
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
