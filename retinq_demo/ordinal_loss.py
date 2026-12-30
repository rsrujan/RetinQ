"""Experiment H. Four cumulative thresholds for five ordered DR grades."""
import torch
from torch.nn import functional as F


def ordinal_targets(grades: torch.Tensor) -> torch.Tensor:
    """Convert integer grades [B] into float targets [B, 4]."""
    if grades.ndim != 1 or grades.numel() == 0:
        raise ValueError("Expected a nonempty vector of grades")
    if grades.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("Grades must be integers")
    if ((grades < 0) | (grades > 4)).any():
        raise ValueError("Grades must be between 0 and 4")
    thresholds = torch.arange(4, device=grades.device)
    return (grades.unsqueeze(1) > thresholds).float()


def ordinal_loss(logits: torch.Tensor, grades: torch.Tensor) -> torch.Tensor:
    """Sum four binary losses per image, then average across the batch.

    Pass raw logits from the shared-weight ordinal head, without sigmoid.
    Each threshold has equal weight. The head handles threshold ordering.
    """
    targets = ordinal_targets(grades)
    if logits.shape != targets.shape:
        raise ValueError(f"Expected logits of shape {tuple(targets.shape)}")
    if not logits.is_floating_point():
        raise TypeError("Logits must be floating point")
    if logits.device != grades.device:
        raise ValueError("Logits and grades must be on the same device")
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return losses.sum(dim=1).mean()
