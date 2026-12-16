"""CPU-first training loop with early stopping and checkpointing for TemporalCNN."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any
import warnings

import numpy as np

from src.deep_learning.config import TrainingConfig
from src.deep_learning.dataset import (
    TrajectorySequenceDataset,
    TrajectorySequenceSample,
    pad_sequence_batch,
)
from src.deep_learning.models import TORCH_AVAILABLE, TemporalCNN, require_torch

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    class _SequenceTorchDataset(Dataset):
        """Lightweight PyTorch Dataset wrapper around TrajectorySequenceDataset."""

        def __init__(self, seq_dataset: TrajectorySequenceDataset) -> None:
            self._samples = seq_dataset.samples

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, idx: int) -> TrajectorySequenceSample:
            return self._samples[idx]


@dataclass(frozen=True)
class TrainingResult:
    """Outputs of TemporalCNN training including history and best checkpoint."""

    model: TemporalCNN
    history: list[dict[str, float]]
    best_epoch: int
    best_val_loss: float
    best_val_accuracy: float
    stopped_early: bool
    device_used: str
    checkpoint_path: Path | None
    best_state_dict: dict[str, Any]


def resolve_device(requested_device: str = "cpu") -> str:
    """Resolve execution device, defaulting to CPU and guarding CUDA availability."""
    require_torch()
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested device='cuda', but CUDA is not available in this environment."
            )
        return "cuda"
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported device string: {requested_device!r}.")


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_trajectory_batch(
    samples: list[TrajectorySequenceSample],
) -> tuple[Any, Any, Any, Any]:
    """Collate variable-length sequence samples into padded PyTorch tensors."""
    require_torch()
    x_np, mask_np, y_np, len_np = pad_sequence_batch(samples)
    return (
        torch.from_numpy(x_np),
        torch.from_numpy(mask_np),
        torch.from_numpy(y_np),
        torch.from_numpy(len_np),
    )


def make_dataloader(
    dataset: TrajectorySequenceDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
    drop_last: bool = False,
) -> Any:
    """Construct a CPU-friendly PyTorch DataLoader for trajectory sequences."""
    require_torch()
    torch_ds = _SequenceTorchDataset(dataset)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        torch_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        collate_fn=collate_trajectory_batch,
        generator=generator,
        num_workers=0,
    )


def _evaluate_loss_and_accuracy(
    model: TemporalCNN,
    loader: Any,
    criterion: Any,
    device: str,
) -> tuple[float, float]:
    """Evaluate average cross-entropy loss and accuracy over a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for x_batch, mask_batch, y_batch, _ in loader:
            x_batch = x_batch.to(device)
            mask_batch = mask_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch, mask_batch)
            loss = criterion(logits, y_batch)

            batch_n = int(y_batch.shape[0])
            total_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            total_correct += int((preds == y_batch).sum().item())
            total_count += batch_n

    if total_count == 0:
        return float("nan"), float("nan")
    return total_loss / total_count, total_correct / total_count


def train_temporal_cnn(
    model: TemporalCNN,
    train_dataset: TrajectorySequenceDataset,
    val_dataset: TrajectorySequenceDataset,
    config: TrainingConfig | None = None,
    *,
    checkpoint_path: str | Path | None = None,
) -> TrainingResult:
    """Train ``TemporalCNN`` with Adam, validation early stopping, and checkpointing."""
    require_torch()
    cfg = config or TrainingConfig()
    if len(train_dataset) == 0:
        raise ValueError("train_dataset cannot be empty.")
    if len(val_dataset) == 0:
        raise ValueError("val_dataset cannot be empty.")

    set_reproducible_seed(cfg.seed)
    device = resolve_device(cfg.device)
    model = model.to(device)

    use_bn = bool(getattr(model.config, "use_batch_norm", False))
    drop_last_train = (
        use_bn
        and len(train_dataset) > cfg.batch_size
        and (len(train_dataset) % cfg.batch_size == 1)
    )
    if drop_last_train:
        warnings.warn(
            "Dropping final 1-sample training batch so BatchNorm1d stays valid.",
            RuntimeWarning,
            stacklevel=2,
        )

    train_loader = make_dataloader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        seed=cfg.seed,
        drop_last=drop_last_train,
    )
    val_loader = make_dataloader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    resolved_ckpt: Path | None = None
    if checkpoint_path is not None:
        resolved_ckpt = Path(checkpoint_path)
        resolved_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0

        for x_batch, mask_batch, y_batch, _ in train_loader:
            x_batch = x_batch.to(device)
            mask_batch = mask_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch, mask_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            batch_n = int(y_batch.shape[0])
            running_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            running_correct += int((preds == y_batch).sum().item())
            running_count += batch_n

        train_loss = running_loss / max(running_count, 1)
        train_acc = running_correct / max(running_count, 1)
        val_loss, val_acc = _evaluate_loss_and_accuracy(
            model, val_loader, criterion, device
        )

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "train_accuracy": float(train_acc),
                "val_loss": float(val_loss),
                "val_accuracy": float(val_acc),
            }
        )

        if val_loss < (best_val_loss - cfg.min_delta):
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = int(epoch)
            epochs_without_improvement = 0
            best_state = copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )
            if resolved_ckpt is not None:
                torch.save(
                    {
                        "epoch": best_epoch,
                        "val_loss": best_val_loss,
                        "val_accuracy": best_val_acc,
                        "model_state_dict": best_state,
                        "model_config": vars(model.config),
                    },
                    resolved_ckpt,
                )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                stopped_early = True
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_val_accuracy=best_val_acc,
        stopped_early=stopped_early,
        device_used=device,
        checkpoint_path=resolved_ckpt,
        best_state_dict=best_state,
    )
